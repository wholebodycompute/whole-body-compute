import AppKit
import CoreGraphics
import Foundation
import os.lock

/// Thread-safe global Kill Switch and telemetry counter state for `Whole Body Compute.app`.
///
/// Tracks independent organ pause states:
/// - `isPaused` (Eyes & Hands - `AXUIElement` DOM & `CGEvent` actuation)
/// - `isEarsPaused` (Ears - Hold-Fn dictation & `AVAudioEngine` microphone)
///
/// Pausing is controlled strictly via explicit menu-bar actions (or test-only socket hooks);
/// global keyboard shortcuts are intentionally not registered so normal developer keystrokes
/// (such as Escape) can never accidentally latch the Kill Switch.
public final class KillSwitch: @unchecked Sendable {
    public static let shared = KillSwitch()

    public struct Snapshot: Sendable, Equatable {
        public let isPaused: Bool
        public let isEarsPaused: Bool
        public let requestsServed: UInt64
        public let requestsBlocked: UInt64
        public let lastCallerSummary: String
        public let pauseReason: String?
        public let pausedAt: Date?
        public let lastUpdated: Date
    }

    private var lock = os_unfair_lock_s()
    private var _isPaused: Bool = false
    private var _isEarsPaused: Bool = false
    private var _requestsServed: UInt64 = 0
    private var _requestsBlocked: UInt64 = 0
    private var _lastCallerSummary: String = "None"
    private var _pauseReason: String? = nil
    private var _pausedAt: Date? = nil
    private var _lastUpdated: Date = Date()
    private var observers: [UUID: @Sendable (Snapshot) -> Void] = [:]

    public init(initiallyPaused: Bool = false, initiallyEarsPaused: Bool = false) {
        self._isPaused = initiallyPaused
        self._isEarsPaused = initiallyEarsPaused || EarsEngine.isEarsPausedOnDisk()
        if initiallyPaused {
            self._pauseReason = "init"
            self._pausedAt = Date()
        }
    }

    public var isPaused: Bool {
        os_unfair_lock_lock(&lock)
        let val = _isPaused
        os_unfair_lock_unlock(&lock)
        return val
    }

    public var isEarsPaused: Bool {
        os_unfair_lock_lock(&lock)
        let val = _isEarsPaused
        os_unfair_lock_unlock(&lock)
        return val
    }

    private func makeUnlockedSnapshot() -> Snapshot {
        Snapshot(
            isPaused: _isPaused,
            isEarsPaused: _isEarsPaused,
            requestsServed: _requestsServed,
            requestsBlocked: _requestsBlocked,
            lastCallerSummary: _lastCallerSummary,
            pauseReason: _pauseReason,
            pausedAt: _pausedAt,
            lastUpdated: _lastUpdated
        )
    }

    public func snapshot() -> Snapshot {
        os_unfair_lock_lock(&lock)
        let snap = makeUnlockedSnapshot()
        os_unfair_lock_unlock(&lock)
        return snap
    }

    public static func transitionLogPath(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: String = NSHomeDirectory()
    ) -> String {
        let baseDir: String
        if let explicit = environment["WBC_DATA_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty
        {
            baseDir = (explicit as NSString).expandingTildeInPath
        } else {
            baseDir = (homeDirectory as NSString).appendingPathComponent(".whole_body_compute")
        }
        return ((baseDir as NSString).appendingPathComponent("logs") as NSString)
            .appendingPathComponent("kill_switch.log")
    }

    public static func appendTransitionLog(
        _ reason: String,
        eyesPaused: Bool,
        earsPaused: Bool,
        persisted: Bool,
        logPath: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        if logPath == nil && (environment["WBC_TESTING"] == "1" || environment["WBC_HEADLESS"] == "1") {
            return
        }
        let targetPath = logPath ?? transitionLogPath(environment: environment)
        let iso = ISO8601DateFormatter().string(from: Date())
        let line = "[\(iso)] KillSwitch transition (\(reason)): eyes_paused=\(eyesPaused) ears_paused=\(earsPaused) persisted=\(persisted)\n"
        guard let data = line.data(using: .utf8) else { return }

        let parentDir = (targetPath as NSString).deletingLastPathComponent
        let fm = FileManager.default
        if !fm.fileExists(atPath: parentDir) {
            try? fm.createDirectory(atPath: parentDir, withIntermediateDirectories: true)
        }
        if !fm.fileExists(atPath: targetPath) {
            fm.createFile(atPath: targetPath, contents: data)
            return
        }
        if let fh = FileHandle(forWritingAtPath: targetPath) {
            defer { try? fh.close() }
            _ = try? fh.seekToEnd()
            try? fh.write(contentsOf: data)
        }
    }

    private func logPauseTransition(_ reason: String, eyesPaused: Bool, earsPaused: Bool, persisted: Bool) {
        Self.appendTransitionLog(
            reason,
            eyesPaused: eyesPaused,
            earsPaused: earsPaused,
            persisted: persisted
        )
    }

    @discardableResult
    public func setPaused(_ paused: Bool, reason: String = "setPaused") -> Snapshot {
        var cbs: [@Sendable (Snapshot) -> Void] = []
        let snap: Snapshot
        let now = Date()
        os_unfair_lock_lock(&lock)
        _isPaused = paused
        if paused {
            _pauseReason = reason
            _pausedAt = now
        } else {
            _pauseReason = nil
            _pausedAt = nil
        }
        _lastUpdated = now
        snap = makeUnlockedSnapshot()
        cbs = Array(observers.values)
        os_unfair_lock_unlock(&lock)
        logPauseTransition(reason, eyesPaused: snap.isPaused, earsPaused: snap.isEarsPaused, persisted: false)
        for cb in cbs { cb(snap) }
        return snap
    }

    @discardableResult
    public func setEarsPaused(_ paused: Bool, persist: Bool = true, reason: String = "setEarsPaused") -> Snapshot {
        if persist {
            EarsEngine.persistEarsPausedState(paused)
        }
        var cbs: [@Sendable (Snapshot) -> Void] = []
        let snap: Snapshot
        os_unfair_lock_lock(&lock)
        _isEarsPaused = paused
        _lastUpdated = Date()
        snap = makeUnlockedSnapshot()
        cbs = Array(observers.values)
        os_unfair_lock_unlock(&lock)
        logPauseTransition(reason, eyesPaused: snap.isPaused, earsPaused: snap.isEarsPaused, persisted: persist)
        for cb in cbs { cb(snap) }
        return snap
    }

    @discardableResult
    public func toggle(reason: String = "menu_bar_toggle_eyes") -> Snapshot {
        setPaused(!isPaused, reason: reason)
    }

    @discardableResult
    public func toggleEars(persist: Bool = true, reason: String = "menu_bar_toggle_ears") -> Snapshot {
        setEarsPaused(!isEarsPaused, persist: persist, reason: reason)
    }

    @discardableResult
    public func pauseAll(callerSummary: String? = nil, persist: Bool = false) -> Snapshot {
        if persist {
            EarsEngine.persistEarsPausedState(true)
        }
        var cbs: [@Sendable (Snapshot) -> Void] = []
        let snap: Snapshot
        let now = Date()
        let reason = (callerSummary?.isEmpty == false) ? callerSummary! : "pauseAll"
        os_unfair_lock_lock(&lock)
        _isPaused = true
        _isEarsPaused = true
        _pauseReason = reason
        _pausedAt = now
        if let callerSummary, !callerSummary.isEmpty {
            _lastCallerSummary = callerSummary
        }
        _lastUpdated = now
        snap = makeUnlockedSnapshot()
        cbs = Array(observers.values)
        os_unfair_lock_unlock(&lock)
        logPauseTransition(reason, eyesPaused: snap.isPaused, earsPaused: snap.isEarsPaused, persisted: persist)
        for cb in cbs { cb(snap) }
        return snap
    }

    @discardableResult
    public func toggleAll(persist: Bool = true, reason: String = "menu_bar_toggle_all") -> Snapshot {
        let shouldPauseAll = !(isPaused && isEarsPaused)
        if persist {
            EarsEngine.persistEarsPausedState(shouldPauseAll)
        }
        var cbs: [@Sendable (Snapshot) -> Void] = []
        let snap: Snapshot
        let now = Date()
        os_unfair_lock_lock(&lock)
        _isPaused = shouldPauseAll
        _isEarsPaused = shouldPauseAll
        if shouldPauseAll {
            _pauseReason = reason
            _pausedAt = now
        } else {
            _pauseReason = nil
            _pausedAt = nil
        }
        _lastUpdated = now
        snap = makeUnlockedSnapshot()
        cbs = Array(observers.values)
        os_unfair_lock_unlock(&lock)
        logPauseTransition(reason, eyesPaused: snap.isPaused, earsPaused: snap.isEarsPaused, persisted: persist)
        for cb in cbs { cb(snap) }
        return snap
    }

    public func recordServed(callerSummary: String) {
        var cbs: [@Sendable (Snapshot) -> Void] = []
        let snap: Snapshot
        os_unfair_lock_lock(&lock)
        _requestsServed &+= 1
        _lastCallerSummary = callerSummary
        _lastUpdated = Date()
        snap = makeUnlockedSnapshot()
        cbs = Array(observers.values)
        os_unfair_lock_unlock(&lock)
        for cb in cbs { cb(snap) }
    }

    public func recordBlocked(callerSummary: String? = nil) {
        var cbs: [@Sendable (Snapshot) -> Void] = []
        let snap: Snapshot
        os_unfair_lock_lock(&lock)
        _requestsBlocked &+= 1
        if let callerSummary, !callerSummary.isEmpty {
            _lastCallerSummary = callerSummary
        }
        _lastUpdated = Date()
        snap = makeUnlockedSnapshot()
        cbs = Array(observers.values)
        os_unfair_lock_unlock(&lock)
        for cb in cbs { cb(snap) }
    }

    @discardableResult
    public func addObserver(_ observer: @escaping @Sendable (Snapshot) -> Void) -> UUID {
        let id = UUID()
        os_unfair_lock_lock(&lock)
        observers[id] = observer
        os_unfair_lock_unlock(&lock)
        return id
    }

    public func removeObserver(_ id: UUID) {
        os_unfair_lock_lock(&lock)
        observers.removeValue(forKey: id)
        os_unfair_lock_unlock(&lock)
    }
}
