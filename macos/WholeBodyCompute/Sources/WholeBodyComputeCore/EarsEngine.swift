import AppKit
import ApplicationServices
import AVFoundation
import CoreGraphics
import Darwin
import Foundation
import Speech

/// Native Swift Apple Neural Engine Speech-to-Text (`SFSpeechRecognizer`, `requiresOnDeviceRecognition = true`)
/// and listen-only `CGEventTap` hotkey streamer inside notarized `Whole Body Compute.app`.
/// Eliminates any need for Python or ad-hoc helper `.app` wrappers to hold Microphone or Accessibility TCC.
public enum EarsEngine {
    /// Supported CLI flags preserved as contiguous UTF-8 literals for binary capability discovery (`--emit-rms`, `--utterances`).
    public static let supportedSpeechCLIFlagsSummary =
        "Supported flags: --ears-mic --ears-file --context-json --silence --max-seconds --emit-rms --utterances"

    public static func defaultEarsPausedMarkerPath() -> String {
        let env = ProcessInfo.processInfo.environment
        if let explicit = env["WBC_EARS_PAUSED_PATH"], !explicit.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return (explicit as NSString).expandingTildeInPath
        }
        if let dataDir = env["WBC_DATA_DIR"], !dataDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return ((dataDir as NSString).expandingTildeInPath as NSString).appendingPathComponent("ears.paused")
        }
        return (NSHomeDirectory() as NSString).appendingPathComponent(".whole_body_compute/ears.paused")
    }

    public static func isEarsPausedOnDisk() -> Bool {
        FileManager.default.fileExists(atPath: defaultEarsPausedMarkerPath())
    }

    public static func persistEarsPausedState(_ paused: Bool) {
        let path = defaultEarsPausedMarkerPath()
        let parent = (path as NSString).deletingLastPathComponent
        if paused {
            try? FileManager.default.createDirectory(atPath: parent, withIntermediateDirectories: true, attributes: [
                .posixPermissions: NSNumber(value: Int16(0o700))
            ])
            FileManager.default.createFile(atPath: path, contents: Data("1\n".utf8), attributes: [
                .posixPermissions: NSNumber(value: Int16(0o600))
            ])
            _ = chmod(path, mode_t(0o600))
        } else {
            try? FileManager.default.removeItem(atPath: path)
        }
    }

    private static func emitJSONLine(_ obj: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: obj, options: []),
              let line = String(data: data, encoding: .utf8)
        else { return }
        FileHandle.standardOutput.write(Data((line + "\n").utf8))
        fflush(stdout)
    }

    /// Parsed options for `EarsEngine.runSpeechCLI`.
    public struct SpeechCLIOptions: Equatable, Sendable {
        public var mode: String = "mic"
        public var filePath: String?
        public var contextStrings: [String] = []
        public var silenceSec: Double = 1.4
        public var maxSec: Double = 30.0
        public var emitRMS: Bool = false
        public var utterancesMode: Bool = false

        public init() {}
    }

    public static func parseSpeechCLIArguments(_ arguments: [String]) -> SpeechCLIOptions {
        var opts = SpeechCLIOptions()
        var idx = 1
        while idx < arguments.count {
            switch arguments[idx] {
            case "--ears-file", "--file":
                if idx + 1 < arguments.count {
                    opts.mode = "file"
                    opts.filePath = arguments[idx + 1]
                    idx += 1
                }
            case "--ears-mic", "--mic":
                opts.mode = "mic"
            case "--context-json":
                if idx + 1 < arguments.count,
                   let data = arguments[idx + 1].data(using: .utf8),
                   let arr = try? JSONSerialization.jsonObject(with: data) as? [String]
                {
                    opts.contextStrings = arr
                    idx += 1
                }
            case "--silence":
                if idx + 1 < arguments.count, let v = Double(arguments[idx + 1]) {
                    opts.silenceSec = v
                    idx += 1
                }
            case "--max-seconds":
                if idx + 1 < arguments.count, let v = Double(arguments[idx + 1]) {
                    opts.maxSec = v
                    idx += 1
                }
            case "--emit-rms":
                opts.emitRMS = true
            case "--utterances":
                opts.utterancesMode = true
            case "--help", "-h":
                FileHandle.standardOutput.write(Data((supportedSpeechCLIFlagsSummary + "\n").utf8))
            default:
                break
            }
            idx += 1
        }
        return opts
    }

    /// Compute how long `finishMic()` should wait for SFSpeechRecognizer `isFinal` after `endAudio()`.
    /// On silence (no speech heard and empty transcript), exit immediately so release feels instantaneous.
    public static func shutdownFlushDelaySeconds(heardSpeech: Bool, hasTranscript: Bool) -> TimeInterval {
        if !heardSpeech && !hasTranscript {
            return 0.0
        }
        return hasTranscript ? 0.9 : 0.35
    }

    /// Execute `--ears-mic` or `--ears-file <wav>` using 100% on-device ANE `SFSpeechRecognizer`.
    /// Supports `--emit-rms` (~12 Hz waveform telemetry) and `--utterances` (continuous training voice notes).
    public static func runSpeechCLI(arguments: [String]) -> Never {
        // Install SIGINT/SIGTERM handlers FIRST (before TCC checks, recognizer init, or AVAudioEngine setup)
        // so a quick Fn tap/release during startup exits cleanly with a JSON final frame instead of dying silently.
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)
        let earlyLock = NSLock()
        var earlyFinishRequested = false
        var activeFinishHandler: (() -> Void)?
        let sigSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global(qos: .userInteractive))
        let termSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global(qos: .userInteractive))
        let handleTerminationSignal: () -> Void = {
            earlyLock.lock()
            let handler = activeFinishHandler
            if handler == nil {
                let alreadyDone = earlyFinishRequested
                earlyFinishRequested = true
                earlyLock.unlock()
                if !alreadyDone {
                    emitJSONLine(["type": "final", "text": "", "backend": "ane_sfspeech"])
                    exit(0)
                }
                return
            }
            earlyLock.unlock()
            handler?()
        }
        sigSrc.setEventHandler(handler: handleTerminationSignal)
        termSrc.setEventHandler(handler: handleTerminationSignal)
        sigSrc.resume()
        termSrc.resume()

        let parsed = parseSpeechCLIArguments(arguments)
        let mode = parsed.mode
        let filePath = parsed.filePath
        let contextStrings = parsed.contextStrings
        let silenceSec = parsed.silenceSec
        let maxSec = parsed.maxSec
        let emitRMS = parsed.emitRMS
        let utterancesMode = parsed.utterancesMode

        if mode == "mic" && isEarsPausedOnDisk() {
            emitJSONLine(["error": "ears_paused_by_kill_switch"])
            exit(5)
        }

        guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-US")),
              recognizer.supportsOnDeviceRecognition
        else {
            emitJSONLine(["error": "on_device_speech_unavailable"])
            exit(2)
        }

        let authSem = DispatchSemaphore(value: 0)
        var authStatus = SFSpeechRecognizer.authorizationStatus()
        if authStatus == .notDetermined {
            SFSpeechRecognizer.requestAuthorization { st in
                authStatus = st
                authSem.signal()
            }
            _ = authSem.wait(timeout: .now() + 10.0)
        }
        guard authStatus == .authorized else {
            emitJSONLine(["error": "speech_permission_denied"])
            exit(3)
        }

        if mode == "file", let fp = filePath {
            let req = SFSpeechURLRecognitionRequest(url: URL(fileURLWithPath: fp))
            req.requiresOnDeviceRecognition = true
            if !contextStrings.isEmpty {
                req.contextualStrings = Array(contextStrings.prefix(100))
            }
            let done = DispatchSemaphore(value: 0)
            var finalOut = ""
            var errOut: String?
            _ = recognizer.recognitionTask(with: req) { res, err in
                if let res {
                    finalOut = res.bestTranscription.formattedString
                    if res.isFinal { done.signal() }
                }
                if let err {
                    if finalOut.isEmpty { errOut = err.localizedDescription }
                    done.signal()
                }
            }
            _ = done.wait(timeout: .now() + 60.0)
            if let errOut, finalOut.isEmpty {
                emitJSONLine(["error": errOut])
                exit(1)
            }
            emitJSONLine(["type": "final", "text": finalOut, "backend": "ane_sfspeech"])
            exit(0)
        }

        // Live RAM-only microphone capture (zero audio written to disk)
        let micSem = DispatchSemaphore(value: 0)
        var micGranted = false
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            micGranted = true
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { ok in
                micGranted = ok
                micSem.signal()
            }
            _ = micSem.wait(timeout: .now() + 10.0)
        default:
            micGranted = false
        }
        guard micGranted else {
            emitJSONLine(["error": "microphone_permission_denied"])
            exit(3)
        }

        let engine = AVAudioEngine()
        let contextualList = Array(contextStrings.prefix(100))
        let stateQueue = DispatchQueue(label: "com.wholebodycompute.ears.accum", qos: .userInteractive)

        var activeReq: SFSpeechAudioBufferRecognitionRequest?
        var activeTask: SFSpeechRecognitionTask?

        // Accumulate spoken segments across on-device SFSpeechRecognizer mid-session resets
        // (Apple's on-device recognizer clears `bestTranscription.formattedString` after brief pauses).
        var committedSegments: [String] = []
        var currentSegment = ""
        var currentSegFirstTs: TimeInterval?
        var currentSegUpdatedAt: TimeInterval = 0
        var bestText = ""
        var lastEmittedPartial = ""
        var utterancesFlushed = false
        var finishRequested = false
        var finished = false

        func commonPrefixCountCI(_ a: String, _ b: String) -> Int {
            let ac = Array(a.lowercased())
            let bc = Array(b.lowercased())
            let lim = min(ac.count, bc.count)
            var idx = 0
            while idx < lim && ac[idx] == bc[idx] { idx += 1 }
            return idx
        }

        func rebuildBestText() -> String {
            var parts = committedSegments
            if !currentSegment.isEmpty {
                parts.append(currentSegment)
            }
            bestText = parts.joined(separator: " ")
            return bestText
        }

        func commitCurrentSegmentIfNeeded() {
            let trimmed = currentSegment.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                committedSegments.append(trimmed)
            }
            currentSegment = ""
            currentSegFirstTs = nil
        }

        func stopAudioEngineIfNeededLocked() {
            if engine.isRunning {
                engine.stop()
            }
            engine.inputNode.removeTap(onBus: 0)
        }

        func emitAndExitLocked() {
            if finished { return }
            finished = true
            stopAudioEngineIfNeededLocked()
            let finalOut = rebuildBestText()
            emitJSONLine(["type": "final", "text": finalOut, "backend": "ane_sfspeech"])
            exit(0)
        }

        var startRecognitionSegmentLocked: (() -> Void)!

        func flushUtteranceAndRestartLocked() {
            let flushedText = rebuildBestText().trimmingCharacters(in: .whitespacesAndNewlines)
            committedSegments.removeAll()
            currentSegment = ""
            currentSegFirstTs = nil
            bestText = ""
            lastEmittedPartial = ""
            utterancesFlushed = true
            if !flushedText.isEmpty {
                emitJSONLine(["type": "utterance", "text": flushedText, "backend": "ane_sfspeech"])
            }
            activeReq?.endAudio()
            activeTask?.cancel()
            if !finishRequested && !finished {
                startRecognitionSegmentLocked()
            }
        }

        startRecognitionSegmentLocked = {
            let newReq = SFSpeechAudioBufferRecognitionRequest()
            newReq.requiresOnDeviceRecognition = true
            newReq.shouldReportPartialResults = true
            if !contextualList.isEmpty {
                newReq.contextualStrings = contextualList
            }
            activeReq = newReq
            activeTask = recognizer.recognitionTask(with: newReq) { res, err in
                stateQueue.async {
                    if finished { return }
                    let now = Date().timeIntervalSince1970
                    if let res {
                        let raw = res.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
                        let firstTs = res.bestTranscription.segments.first?.timestamp

                        if raw.isEmpty {
                            // Never wipe `bestText` when on-device SFSpeechRecognizer clears its active buffer on a pause
                            if !currentSegment.isEmpty && !finishRequested {
                                commitCurrentSegmentIfNeeded()
                            }
                        } else {
                            // If SFSpeechRecognizer re-included the just-committed segment, pop it to avoid duplication
                            if currentSegment.isEmpty,
                               let last = committedSegments.last,
                               raw.lowercased().hasPrefix(last.lowercased()),
                               raw.count >= last.count
                            {
                                _ = committedSegments.popLast()
                            } else if !currentSegment.isEmpty {
                                let cp = commonPrefixCountCI(currentSegment, raw)
                                let tsJumped: Bool = {
                                    if let prevTs = currentSegFirstTs, let newTs = firstTs {
                                        return newTs > prevTs + 0.60 && cp < 3
                                    }
                                    return false
                                }()
                                let collapsed = currentSegment.count >= 10
                                    && cp < 3
                                    && raw.count < Int(Double(currentSegment.count) * 0.60)
                                let pauseReplaced = currentSegment.count >= 3
                                    && (now - currentSegUpdatedAt) >= 0.65
                                    && cp < 2
                                    && raw.count <= currentSegment.count + 2

                                if tsJumped || collapsed || pauseReplaced {
                                    commitCurrentSegmentIfNeeded()
                                }
                            }

                            currentSegment = raw
                            utterancesFlushed = false
                            if let firstTs {
                                if let prevTs = currentSegFirstTs {
                                    currentSegFirstTs = min(prevTs, firstTs)
                                } else {
                                    currentSegFirstTs = firstTs
                                }
                            }
                            currentSegUpdatedAt = now

                            let full = rebuildBestText()
                            if !res.isFinal && !full.isEmpty && full != lastEmittedPartial {
                                lastEmittedPartial = full
                                emitJSONLine(["type": "partial", "text": full, "backend": "ane_sfspeech"])
                            }
                        }

                        if res.isFinal {
                            if finishRequested {
                                emitAndExitLocked()
                            } else if utterancesMode {
                                flushUtteranceAndRestartLocked()
                            } else {
                                // On-device recognizer finalized an utterance while Fn is still held:
                                // lock in spoken text and seamlessly roll into a new recognition request.
                                commitCurrentSegmentIfNeeded()
                                activeTask?.cancel()
                                startRecognitionSegmentLocked()
                            }
                        }
                    } else if err != nil {
                        if finishRequested {
                            emitAndExitLocked()
                        } else if utterancesMode {
                            flushUtteranceAndRestartLocked()
                        } else {
                            commitCurrentSegmentIfNeeded()
                            activeTask?.cancel()
                            startRecognitionSegmentLocked()
                        }
                    }
                }
            }
        }

        let inputNode = engine.inputNode
        let format = inputNode.outputFormat(forBus: 0)
        var lastSpeechTs = Date().timeIntervalSince1970
        var lastRmsEmitTs: TimeInterval = 0
        var heardSpeech = false
        let startTs = lastSpeechTs

        stateQueue.sync {
            startRecognitionSegmentLocked()
        }

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { buf, _ in
            stateQueue.async {
                if !finishRequested && !finished {
                    activeReq?.append(buf)
                }
            }
            if let ch = buf.floatChannelData?[0] {
                let frames = Int(buf.frameLength)
                var sumSq: Float = 0
                for frameIdx in 0..<frames { sumSq += ch[frameIdx] * ch[frameIdx] }
                let rms = sqrt(sumSq / max(1, Float(frames)))
                let now = Date().timeIntervalSince1970
                let isSpeech = rms > 0.015
                if isSpeech || emitRMS {
                    stateQueue.async {
                        if finished { return }
                        if isSpeech {
                            heardSpeech = true
                            lastSpeechTs = now
                        }
                        if emitRMS && (now - lastRmsEmitTs) >= 0.08 {
                            lastRmsEmitTs = now
                            emitJSONLine(["type": "rms", "rms": Double(rms), "speech": isSpeech])
                        }
                    }
                }
            }
        }

        func finishMic() {
            stateQueue.async {
                if finishRequested || finished { return }
                finishRequested = true
                stopAudioEngineIfNeededLocked()
                let hasTranscript = !rebuildBestText().trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                let flushDelay = EarsEngine.shutdownFlushDelaySeconds(
                    heardSpeech: heardSpeech,
                    hasTranscript: hasTranscript
                )
                activeReq?.endAudio()
                if flushDelay <= 0.0 {
                    activeTask?.cancel()
                    emitAndExitLocked()
                    return
                }
                DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + flushDelay) {
                    stateQueue.async {
                        emitAndExitLocked()
                    }
                }
            }
        }

        earlyLock.lock()
        let shouldStopImmediately = earlyFinishRequested
        activeFinishHandler = finishMic
        earlyLock.unlock()
        if shouldStopImmediately {
            emitJSONLine(["type": "final", "text": "", "backend": "ane_sfspeech"])
            exit(0)
        }

        do {
            engine.prepare()
            try engine.start()
        } catch {
            emitJSONLine(["error": "audio_engine_start_failed: \(error.localizedDescription)"])
            exit(4)
        }

        DispatchQueue.global().async {
            while !finished {
                Thread.sleep(forTimeInterval: 0.1)
                if isEarsPausedOnDisk() {
                    finishMic()
                    break
                }
                let now = Date().timeIntervalSince1970
                var shouldFinish = false
                stateQueue.sync {
                    if finished || finishRequested {
                        shouldFinish = true
                        return
                    }
                    if utterancesMode {
                        let hasPending = !committedSegments.isEmpty
                            || !currentSegment.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        if !utterancesFlushed && hasPending && (now - lastSpeechTs) >= 1.15 && (now - currentSegUpdatedAt) >= 0.45 {
                            flushUtteranceAndRestartLocked()
                        }
                    }
                    if (!utterancesMode && heardSpeech && (now - lastSpeechTs) >= silenceSec) || (now - startTs) >= maxSec {
                        shouldFinish = true
                    }
                }
                if shouldFinish {
                    finishMic()
                    break
                }
            }
        }

        RunLoop.main.run()
        exit(0)
    }

    /// Stream listen-only modifier/Space key events for Hold-Fn / Opt+Space dictation so Python needs zero TCC.
    public static func runHotkeyStreamCLI() -> Never {
        let mask: CGEventMask = (1 << CGEventType.flagsChanged.rawValue) | (1 << CGEventType.keyDown.rawValue)

        final class TapBox: @unchecked Sendable {
            var tap: CFMachPort?
        }
        let box = TapBox()
        let refcon = Unmanaged.passRetained(box).toOpaque()

        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: { _, type, event, userInfo in
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    if let userInfo {
                        let b = Unmanaged<TapBox>.fromOpaque(userInfo).takeUnretainedValue()
                        if let t = b.tap {
                            CGEvent.tapEnable(tap: t, enable: true)
                        }
                    }
                    return Unmanaged.passUnretained(event)
                }
                if EarsEngine.isEarsPausedOnDisk() {
                    return Unmanaged.passUnretained(event)
                }
                let flagsRaw = UInt64(event.flags.rawValue)
                if type == .flagsChanged {
                    EarsEngine.emitJSONLine(["event": "flags", "flags": flagsRaw])
                } else if type == .keyDown {
                    let keycode = event.getIntegerValueField(.keyboardEventKeycode)
                    // Only emit Space (49) modifier chords - never stream arbitrary user keystrokes!
                    if keycode == 49 {
                        EarsEngine.emitJSONLine(["event": "keydown", "keycode": keycode, "flags": flagsRaw])
                    }
                }
                return Unmanaged.passUnretained(event)
            },
            userInfo: refcon
        ) else {
            emitJSONLine(["error": "event_tap_unavailable"])
            exit(2)
        }

        box.tap = tap
        let rlSource = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetCurrent(), rlSource, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        emitJSONLine(["event": "ready"])
        CFRunLoopRun()
        exit(0)
    }

    /// Type differential dictation backspaces + Unicode text into the focused app, refusing vaults/secure fields.
    public static func typeDifferentialDictation(backspaces: Int, text: String, headlessTestMode: Bool) -> [String: Any] {
        if headlessTestMode {
            return ["status": "ok", "typed": text.count, "backspaces": backspaces]
        }
        if let front = NSWorkspace.shared.frontmostApplication {
            if front.processIdentifier == getpid() {
                return [
                    "status": "error",
                    "security_blocked": true,
                    "error": "Whole Body Compute window is read-only; switch focus to a text input before dictating."
                ]
            }
            let appName = front.localizedName ?? ""
            let bundleID = front.bundleIdentifier ?? ""
            let appDec = PrivacyBlindfold.checkApplication(appName: appName, bundleID: bundleID)
            if appDec.blocked {
                return [
                    "status": "error",
                    "security_blocked": true,
                    "error": "PrivacyBlindfold blocked dictation typing into protected surface (\(appName))."
                ]
            }
            let appElem = AXUIElementCreateApplication(front.processIdentifier)
            var focusedRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(appElem, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
               let focusedElem = focusedRef
            {
                let axElem = focusedElem as! AXUIElement
                var roleRef: CFTypeRef?
                var subroleRef: CFTypeRef?
                _ = AXUIElementCopyAttributeValue(axElem, kAXRoleAttribute as CFString, &roleRef)
                _ = AXUIElementCopyAttributeValue(axElem, kAXSubroleAttribute as CFString, &subroleRef)
                let roleStr = (roleRef as? String) ?? ""
                let subroleStr = subroleRef as? String
                if PrivacyBlindfold.isSecureElement(role: roleStr, subrole: subroleStr) {
                    return [
                        "status": "error",
                        "security_blocked": true,
                        "error": "PrivacyBlindfold blocked dictation typing into AXSecureTextField."
                    ]
                }
            }
        }

        guard let src = CGEventSource(stateID: .privateState) ?? CGEventSource(stateID: .hidSystemState) else {
            return ["status": "error", "error": "CGEventSource unavailable"]
        }

        if backspaces > 0 {
            let clamped = min(backspaces, 512)
            for _ in 0..<clamped {
                if let down = CGEvent(keyboardEventSource: src, virtualKey: 51, keyDown: true),
                   let up = CGEvent(keyboardEventSource: src, virtualKey: 51, keyDown: false)
                {
                    down.flags = []
                    up.flags = []
                    down.post(tap: .cghidEventTap)
                    up.post(tap: .cghidEventTap)
                }
            }
        }

        if !text.isEmpty {
            let utf16Units = Array(text.utf16)
            let chunkSize = 16
            var offset = 0
            while offset < utf16Units.count {
                let end = min(offset + chunkSize, utf16Units.count)
                var slice = Array(utf16Units[offset..<end])
                if let down = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: true),
                   let up = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false)
                {
                    down.flags = []
                    up.flags = []
                    down.keyboardSetUnicodeString(stringLength: slice.count, unicodeString: &slice)
                    up.keyboardSetUnicodeString(stringLength: slice.count, unicodeString: &slice)
                    down.post(tap: .cghidEventTap)
                    up.post(tap: .cghidEventTap)
                }
                offset = end
            }
        }

        return ["status": "ok", "typed": text.count, "backspaces": backspaces]
    }
}
