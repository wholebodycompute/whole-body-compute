import AppKit
import ApplicationServices
import AVFoundation
import Darwin
import Foundation

public struct FinOpsPulseState: Equatable, Sendable {
    public var hasUnread: Bool
    public var checkinID: String?
    public var menuTitle: String
    public var score: Int
    public var liftVsDay0Pct: Double
    public var streakDays: Int
    public var realisticSavedUSD: Double

    public init(
        hasUnread: Bool = false,
        checkinID: String? = nil,
        menuTitle: String = "",
        score: Int = 0,
        liftVsDay0Pct: Double = 0.0,
        streakDays: Int = 0,
        realisticSavedUSD: Double = 0.0
    ) {
        self.hasUnread = hasUnread
        self.checkinID = checkinID
        self.menuTitle = menuTitle
        self.score = score
        self.liftVsDay0Pct = liftVsDay0Pct
        self.streakDays = streakDays
        self.realisticSavedUSD = realisticSavedUSD
    }
}

/// Unified `Whole Body Compute.app` menu-bar `NSStatusItem` controller displaying live
/// Eyes & Hands + Ears status with 1-click Kill Switches (`⌥`-click pauses/resumes all organs).
@MainActor
public final class StatusBarController: NSObject {
    private let statusItem: NSStatusItem
    private let killSwitch: KillSwitch
    private let menu = NSMenu()

    private let toggleEyesMenuItem = NSMenuItem()
    private let toggleEarsMenuItem = NSMenuItem()
    private let toggleAllMenuItem = NSMenuItem()
    private let eyesStateItem = NSMenuItem()
    private let earsStateItem = NSMenuItem()
    private let grantAXMenuItem = NSMenuItem()
    private let statsMenuItem = NSMenuItem()
    private let lastCallerMenuItem = NSMenuItem()
    private let checkInMenuItem = NSMenuItem()
    private let openBBBMenuItem = NSMenuItem()
    private let openDashboardMenuItem = NSMenuItem()
    private let openTrainingMenuItem = NSMenuItem()
    private let openSettingsMenuItem = NSMenuItem()

    private var observerID: UUID?
    private var axPollTimer: Timer?
    private var lastAccessibilityTrusted: Bool?
    private var finopsPulse = FinOpsPulseState()
    private var lastPulseFetchAt: Date = .distantPast
    private var pulseFetchInFlight = false
    private var didTriggerUnlinkedSelfHeal = false

    private nonisolated static let earsKickLock = NSLock()
    private nonisolated(unsafe) static var lastEarsKickAt: Date = .distantPast

    public static let statusItemAutosaveName = "com.wholebodycompute.statusitem"
    public static let defaultPreferredMenuBarPosition: Double = 360.0

    public init(killSwitch: KillSwitch = .shared) {
        self.killSwitch = killSwitch
        UserDefaults.standard.register(defaults: [
            "NSStatusItem Preferred Position \(Self.statusItemAutosaveName)": Self.defaultPreferredMenuBarPosition,
            "NSStatusItem Visible \(Self.statusItemAutosaveName)": true,
        ])
        self.statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        self.statusItem.autosaveName = Self.statusItemAutosaveName
        self.statusItem.isVisible = true
        super.init()
        configureStatusButton()
        configureMenu()
        refreshUI(snapshot: killSwitch.snapshot())

        observerID = killSwitch.addObserver { [weak self] snap in
            Task { @MainActor in
                self?.refreshUI(snapshot: snap)
            }
        }

        axPollTimer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                if !self.didTriggerUnlinkedSelfHeal
                    && Self.shouldSelfHealUnlinkedExecutable(headlessMode: false)
                {
                    self.didTriggerUnlinkedSelfHeal = true
                    DispatchQueue.global(qos: .utility).async {
                        Self.relaunchFromUnlinkedExecutable()
                    }
                    return
                }
                self.refreshUI(snapshot: self.killSwitch.snapshot())
                self.refreshFinOpsPulseIfNeeded()
            }
        }

        Task { @MainActor [weak self] in
            self?.refreshFinOpsPulseIfNeeded(force: true)
        }
    }

    private func configureStatusButton() {
        guard let button = statusItem.button else { return }
        button.imagePosition = .imageLeading
        button.target = self
        button.action = #selector(handleStatusBarButtonClick(_:))
        button.sendAction(on: [.leftMouseUp, .rightMouseUp])
        button.toolTip = "Whole Body Compute (Option-click for 1-Click Kill Switch)"
    }

    private func configureMenu() {
        toggleAllMenuItem.target = self
        toggleAllMenuItem.action = #selector(toggleAllOrgans(_:))
        menu.addItem(toggleAllMenuItem)

        menu.addItem(.separator())

        toggleEyesMenuItem.target = self
        toggleEyesMenuItem.action = #selector(toggleEyes(_:))
        toggleEyesMenuItem.keyEquivalent = "k"
        toggleEyesMenuItem.keyEquivalentModifierMask = [.command, .shift]
        menu.addItem(toggleEyesMenuItem)

        toggleEarsMenuItem.target = self
        toggleEarsMenuItem.action = #selector(toggleEars(_:))
        toggleEarsMenuItem.keyEquivalent = "m"
        toggleEarsMenuItem.keyEquivalentModifierMask = [.command, .shift]
        menu.addItem(toggleEarsMenuItem)

        menu.addItem(.separator())

        eyesStateItem.isEnabled = false
        menu.addItem(eyesStateItem)

        earsStateItem.isEnabled = false
        menu.addItem(earsStateItem)

        grantAXMenuItem.title = "Grant Accessibility Permission..."
        grantAXMenuItem.target = self
        grantAXMenuItem.action = #selector(promptAccessibilityPermission(_:))
        menu.addItem(grantAXMenuItem)

        menu.addItem(.separator())

        statsMenuItem.isEnabled = false
        menu.addItem(statsMenuItem)

        lastCallerMenuItem.isEnabled = false
        menu.addItem(lastCallerMenuItem)

        menu.addItem(.separator())

        checkInMenuItem.title = "Open Spend & Conditioning..."
        checkInMenuItem.target = self
        checkInMenuItem.action = #selector(openCheckIn(_:))
        menu.addItem(checkInMenuItem)

        openBBBMenuItem.title = "Open Live Savings"
        openBBBMenuItem.target = self
        openBBBMenuItem.action = #selector(openBBB(_:))
        openBBBMenuItem.keyEquivalent = "b"
        openBBBMenuItem.keyEquivalentModifierMask = [.command, .shift]
        menu.addItem(openBBBMenuItem)

        openDashboardMenuItem.title = "Open Dashboard"
        openDashboardMenuItem.target = self
        openDashboardMenuItem.action = #selector(openDashboard(_:))
        menu.addItem(openDashboardMenuItem)

        openTrainingMenuItem.title = "Open Training"
        openTrainingMenuItem.keyEquivalent = ""
        openTrainingMenuItem.target = self
        openTrainingMenuItem.action = #selector(openTraining(_:))
        menu.addItem(openTrainingMenuItem)

        openSettingsMenuItem.title = "Open Settings & Account..."
        openSettingsMenuItem.keyEquivalent = ","
        openSettingsMenuItem.keyEquivalentModifierMask = [.command]
        openSettingsMenuItem.target = self
        openSettingsMenuItem.action = #selector(openSettings(_:))
        menu.addItem(openSettingsMenuItem)

        menu.addItem(.separator())

        let uninstallItem = NSMenuItem(
            title: "Stop & Uninstall Background Services...",
            action: #selector(uninstallBackgroundServices(_:)),
            keyEquivalent: ""
        )
        uninstallItem.target = self
        menu.addItem(uninstallItem)

        let quitItem = NSMenuItem(title: "Quit Whole Body Compute", action: #selector(quitApp(_:)), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)
    }

    @objc private func handleStatusBarButtonClick(_ sender: NSStatusBarButton) {
        let event = NSApp.currentEvent
        let isOptionClick = event?.modifierFlags.contains(.option) == true
        if isOptionClick {
            _ = killSwitch.toggleAll(reason: "menu_bar_option_click")
            return
        }
        refreshUI(snapshot: killSwitch.snapshot())
        refreshFinOpsPulseIfNeeded()
        statusItem.menu = menu
        statusItem.button?.performClick(nil)
        statusItem.menu = nil
    }

    @objc private func toggleAllOrgans(_ sender: Any?) {
        _ = killSwitch.toggleAll(reason: "menu_bar_toggle_all")
    }

    @objc private func toggleEyes(_ sender: Any?) {
        _ = killSwitch.toggle(reason: "menu_bar_toggle_eyes")
    }

    @objc private func toggleEars(_ sender: Any?) {
        _ = killSwitch.toggleEars(reason: "menu_bar_toggle_ears")
    }

    /// Returns the kernel-resolved executable path for the current process via `proc_pidpath`,
    /// or `nil` when the running binary's inode has been unlinked (e.g. `.app` replaced in place).
    /// On macOS 26+, an unlinked executable causes ControlCenter to ignore the `NSStatusItem`
    /// (`Ignoring host with no bundle id or path`) and `tccd` to reject Accessibility checks.
    public nonisolated static func currentProcessExecutablePath(pid: pid_t = getpid()) -> String? {
        var buf = [CChar](repeating: 0, count: 4096)
        let len = Darwin.proc_pidpath(pid, &buf, UInt32(buf.count))
        guard len > 0 else { return nil }
        let path = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
        return path.isEmpty ? nil : path
    }

    /// Returns `true` when this `.app` process is running from an unlinked binary inode while
    /// a replacement executable exists on disk at `executableURL` (so relaunching restores
    /// ControlCenter menu-bar registration and TCC identity).
    public nonisolated static func shouldSelfHealUnlinkedExecutable(
        procPath: String? = currentProcessExecutablePath(),
        bundleURL: URL = Bundle.main.bundleURL,
        executableURL: URL? = Bundle.main.executableURL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        headlessMode: Bool = false
    ) -> Bool {
        if headlessMode
            || environment["WBC_TESTING"] == "1"
            || environment["WBC_HEADLESS"] == "1"
            || environment["WBC_EYES_HEADLESS"] == "1"
        {
            return false
        }
        guard bundleURL.pathExtension.lowercased() == "app" else {
            return false
        }
        if let procPath, !procPath.isEmpty {
            return false
        }
        guard let execURL = executableURL else {
            return false
        }
        return FileManager.default.isExecutableFile(atPath: execURL.path)
    }

    /// Cleanly relaunches the fresh `.app` binary after a brief settle delay so any in-flight
    /// bundle replacement completes before `launchd` / LaunchServices respawns the process.
    public nonisolated static func relaunchFromUnlinkedExecutable(
        bundleURL: URL = Bundle.main.bundleURL,
        uid: uid_t = getuid()
    ) -> Never {
        Thread.sleep(forTimeInterval: 0.35)
        let plistPath = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/com.wholebodycompute.foveal.plist")
            .path
        if FileManager.default.fileExists(atPath: plistPath) {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/bin/launchctl")
            proc.arguments = ["kickstart", "-k", "gui/\(uid)/com.wholebodycompute.foveal"]
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            try? proc.run()
        } else {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
            proc.arguments = ["-n", bundleURL.path]
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            try? proc.run()
        }
        exit(0)
    }

    /// Request macOS Accessibility permission from the bundled `Whole Body Compute.app`
    /// process so System Settings displays "Whole Body Compute" + AppIcon instead of "Python".
    @discardableResult
    public static func requestAccessibilityPermission(openSettings: Bool = true) -> Bool {
        let opts = ["AXTrustedCheckOptionPrompt": kCFBooleanTrue!] as CFDictionary
        let trusted = AXIsProcessTrustedWithOptions(opts)
        if openSettings, !trusted,
           let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
        return trusted
    }

    /// Restart the background `com.wholebodycompute.ears` LaunchAgent when macOS Accessibility
    /// permission transitions from denied -> granted so Hold-Fn dictation attaches immediately
    /// without requiring the user to quit and reopen the app.
    @discardableResult
    public nonisolated static func kickEarsDaemonAfterAccessibilityGrant(
        launchAgentsDir: URL? = nil,
        uid: uid_t = getuid(),
        cooldownSeconds: TimeInterval = 3.0,
        now: Date = Date(),
        runner: ((String, [String]) -> Void)? = nil
    ) -> Bool {
        let agentsDir = launchAgentsDir ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents", isDirectory: true)
        let plistURL = agentsDir.appendingPathComponent("com.wholebodycompute.ears.plist")
        guard FileManager.default.fileExists(atPath: plistURL.path) else {
            return false
        }

        if cooldownSeconds > 0 {
            earsKickLock.lock()
            let elapsed = now.timeIntervalSince(lastEarsKickAt)
            if elapsed < cooldownSeconds {
                earsKickLock.unlock()
                return false
            }
            lastEarsKickAt = now
            earsKickLock.unlock()
        }

        let target = "gui/\(uid)/com.wholebodycompute.ears"
        let executable = "/bin/launchctl"
        let arguments = ["kickstart", "-k", target]

        if let runner {
            runner(executable, arguments)
            return true
        }

        DispatchQueue.global(qos: .utility).async {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: executable)
            proc.arguments = arguments
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            try? proc.run()
            proc.waitUntilExit()
        }
        return true
    }

    @objc private func promptAccessibilityPermission(_ sender: Any?) {
        _ = Self.requestAccessibilityPermission(openSettings: true)
    }

    @objc private func openCheckIn(_ sender: Any?) {
        let deepLink = finopsPulse.hasUnread ? "/?tab=coach#checkin" : "/?tab=spend"
        Self.openDashboardWindow(deepLink: deepLink)
    }

    @objc private func openBBB(_ sender: Any?) {
        BBBWindowController.shared.showWindow()
    }

    @objc private func openDashboard(_ sender: Any?) {
        Self.openDashboardWindow()
    }

    public nonisolated static func resolveDashboardURL(
        deepLink: String? = nil,
        portsFileURL: URL? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        let baseURL = DashboardWindowController.resolveTelemetryDashboardURL(
            portsFileURL: portsFileURL,
            environment: environment
        )
        guard let raw = deepLink?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return baseURL
        }
        return URL(string: raw, relativeTo: baseURL)?.absoluteURL ?? baseURL
    }

    public static func openDashboardWindow(deepLink: String? = nil) {
        let initialBaseURL = DashboardWindowController.resolveTelemetryDashboardURL()
        Task.detached(priority: .userInitiated) {
            var liveBaseURL = initialBaseURL
            let isUp = await Self.isDashboardReachable(url: liveBaseURL)
            if !isUp {
                Self.launchDashboardServer()
                for _ in 0..<40 {
                    try? await Task.sleep(nanoseconds: 150_000_000)
                    // Re-read ports.json in case body hud bound a UID-stepped port on a multi-user Mac
                    liveBaseURL = DashboardWindowController.resolveTelemetryDashboardURL()
                    if await Self.isDashboardReachable(url: liveBaseURL) {
                        break
                    }
                }
            }
            let finalTargetURL = Self.resolveDashboardURL(deepLink: deepLink)
            await MainActor.run {
                DashboardWindowController.shared.onRetryRequested = {
                    Self.openDashboardWindow(deepLink: deepLink)
                }
                DashboardWindowController.shared.showWindow(url: finalTargetURL)
            }
        }
    }

    public nonisolated static func parseFinOpsPulse(from data: Data) -> FinOpsPulseState? {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        let pulseContainer = (root["finops_pulse"] as? [String: Any]) ?? root
        let menuPulse = (pulseContainer["menu_bar_pulse"] as? [String: Any])
            ?? ((pulseContainer["checkins"] as? [String: Any])?["menu_bar_pulse"] as? [String: Any])
            ?? [:]
        let conditioning = (pulseContainer["conditioning"] as? [String: Any]) ?? [:]
        let savingsRange = (pulseContainer["savings_range"] as? [String: Any]) ?? [:]

        let hasUnread = (menuPulse["has_unread"] as? Bool) ?? false
        let checkinID = menuPulse["checkin_id"] as? String
        let menuTitle = (menuPulse["menu_title"] as? String) ?? ""
        let pulseScore = (menuPulse["score"] as? NSNumber)?.intValue
        let condScore = (conditioning["score"] as? NSNumber)?.intValue
        let score = pulseScore ?? condScore ?? 0
        let liftPct = (menuPulse["lift_vs_day0_pct"] as? NSNumber)?.doubleValue
            ?? (pulseContainer["day0_lift_pct"] as? NSNumber)?.doubleValue
            ?? 0.0
        let streakDays = (conditioning["clean_context_streak_days"] as? NSNumber)?.intValue ?? 0
        let realisticUSD = (savingsRange["realistic_usd"] as? NSNumber)?.doubleValue ?? 0.0

        return FinOpsPulseState(
            hasUnread: hasUnread,
            checkinID: checkinID,
            menuTitle: menuTitle,
            score: score,
            liftVsDay0Pct: liftPct,
            streakDays: streakDays,
            realisticSavedUSD: realisticUSD
        )
    }

    private nonisolated static func formatLiftPct(_ lift: Double) -> String {
        let rounded = Int(lift.rounded())
        return rounded >= 0 ? "+\(rounded)%" : "\(rounded)%"
    }

    private nonisolated static func fetchFinOpsPulse(from vitalsURL: URL) async -> FinOpsPulseState? {
        var req = URLRequest(url: vitalsURL)
        req.timeoutInterval = 1.0
        guard let (data, response) = try? await URLSession.shared.data(for: req),
              let http = response as? HTTPURLResponse,
              (200..<300).contains(http.statusCode) else {
            return nil
        }
        return Self.parseFinOpsPulse(from: data)
    }

    private func refreshFinOpsPulseIfNeeded(force: Bool = false) {
        let now = Date()
        if pulseFetchInFlight { return }
        if !force && now.timeIntervalSince(lastPulseFetchAt) < 15.0 { return }

        pulseFetchInFlight = true
        lastPulseFetchAt = now
        let vitalsURL = DashboardWindowController.resolveTelemetryDashboardURL().appendingPathComponent("api/vitals")
        Task { [weak self] in
            let parsed = await Self.fetchFinOpsPulse(from: vitalsURL)
            guard let self else { return }
            self.pulseFetchInFlight = false
            if let parsed {
                self.finopsPulse = parsed
                self.refreshUI(snapshot: self.killSwitch.snapshot())
            }
        }
    }

    @objc private func openTraining(_ sender: Any?) {
        Task.detached(priority: .userInitiated) {
            Self.launchTrainingSession()
        }
    }

    @objc private func openSettings(_ sender: Any?) {
        FirstRunCoordinator.shared.showSettingsPanel(expandSignInIfFree: true)
    }

    /// Resolve the preferred `body` CLI executable (`WBC_BODY_BIN`, active repo `.venv/bin/body` if newer,
    /// `~/.local/bin/body`, `/opt/homebrew/bin/body`, `/usr/local/bin/body`, or `/usr/bin/env body`).
    public nonisolated static func resolveBodyExecutable(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: String = FileManager.default.homeDirectoryForCurrentUser.path
    ) -> (executable: String, prefixArguments: [String]) {
        if let explicit = environment["WBC_BODY_BIN"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty
        {
            let expanded = (explicit as NSString).expandingTildeInPath
            if FileManager.default.isExecutableFile(atPath: expanded) {
                return (expanded, [])
            }
        }

        let devVenvBody = "\(homeDirectory)/Projects/Whole Body Compute/.venv/bin/body"
        let candidates = [
            devVenvBody,
            "\(homeDirectory)/.local/bin/body",
            "\(homeDirectory)/.local/share/uv/tools/whole-body-compute/bin/body",
            "\(homeDirectory)/.pyenv/shims/body",
            "\(homeDirectory)/.cargo/bin/body",
            "/opt/homebrew/bin/body",
            "/usr/local/bin/body",
        ]
        if let found = candidates.first(where: { FileManager.default.isExecutableFile(atPath: $0) }) {
            return (found, [])
        }
        return ("/usr/bin/env", ["body"])
    }

    public nonisolated static func isTrainingRecordingOnDisk(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: String = FileManager.default.homeDirectoryForCurrentUser.path
    ) -> Bool {
        let baseDir: String
        if let explicit = environment["WBC_DATA_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty
        {
            baseDir = (explicit as NSString).expandingTildeInPath
        } else {
            baseDir = "\(homeDirectory)/.whole_body_compute"
        }
        let journalPath = (baseDir as NSString).appendingPathComponent("active_training.json")
        guard let data = FileManager.default.contents(atPath: journalPath),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let active = obj["active"] as? Bool
        else {
            return false
        }
        return active
    }

    private nonisolated static func launchBodyCommand(_ subcommandArgs: [String], logFileName: String? = nil) {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let env = ProcessInfo.processInfo.environment
        let resolved = resolveBodyExecutable(environment: env, homeDirectory: home)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: resolved.executable)
        proc.arguments = resolved.prefixArguments + subcommandArgs

        var childEnv = env
        let extraPath = "\(home)/.local/bin:\(home)/.local/share/uv/tools/whole-body-compute/bin:\(home)/.pyenv/shims:\(home)/.cargo/bin:/opt/homebrew/bin:/usr/local/bin"
        childEnv["PATH"] = extraPath + ":" + (childEnv["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin")
        proc.environment = childEnv
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = FileHandle.nullDevice
        if let logName = logFileName {
            let logDir = URL(fileURLWithPath: "\(home)/.whole_body_compute/logs", isDirectory: true)
            try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
            let logURL = logDir.appendingPathComponent(logName)
            if !FileManager.default.fileExists(atPath: logURL.path) {
                FileManager.default.createFile(atPath: logURL.path, contents: nil)
            }
            if let handle = try? FileHandle(forWritingTo: logURL) {
                _ = try? handle.seekToEnd()
                proc.standardError = handle
            } else {
                proc.standardError = FileHandle.nullDevice
            }
        } else {
            proc.standardError = FileHandle.nullDevice
        }
        try? proc.run()
    }

    private nonisolated static func launchTrainingSession() {
        launchBodyCommand(["train"])
    }

    private nonisolated static func isDashboardReachable(url: URL) async -> Bool {
        var req = URLRequest(url: url)
        req.timeoutInterval = 0.5
        do {
            let (_, response) = try await URLSession.shared.data(for: req)
            if let http = response as? HTTPURLResponse {
                return (200..<500).contains(http.statusCode)
            }
            return true
        } catch {
            return false
        }
    }

    private nonisolated static func launchDashboardServer() {
        launchBodyCommand(["hud"], logFileName: "hud_launch.log")
    }

    /// Re-bootstrap existing `com.wholebodycompute.*` LaunchAgents on app launch so
    /// daemons stopped during a previous normal Quit come back online automatically.
    public nonisolated static func bootstrapBackgroundLaunchAgents() {
        DaemonSupervisor.bootstrapBackgroundLaunchAgents()
    }

    /// Boot out `com.wholebodycompute.*` LaunchAgents so quitting the app actually
    /// stops all supervised helpers (allowing `/Applications/Whole Body Compute.app`
    /// to be dragged to the Trash without `launchd` respawning it).
    public nonisolated static func stopBackgroundLaunchAgents(removePlists: Bool) {
        DaemonSupervisor.stopBackgroundLaunchAgents(removePlists: removePlists)
    }

    @objc private func uninstallBackgroundServices(_ sender: Any?) {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Stop & Uninstall Background Services?"
        alert.informativeText =
            "This stops all Whole Body Compute background daemons, removes their LaunchAgents, and quits the app so you can cleanly move Whole Body Compute.app to the Trash."
        alert.addButton(withTitle: "Stop & Quit")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        Self.stopBackgroundLaunchAgents(removePlists: true)
        NSApp.terminate(nil)
    }

    @objc private func quitApp(_ sender: Any?) {
        Self.stopBackgroundLaunchAgents(removePlists: false)
        NSApp.terminate(nil)
    }

    public func refreshUI(snapshot: KillSwitch.Snapshot) {
        let axTrusted = AXIsProcessTrusted()
        if let prev = lastAccessibilityTrusted, !prev, axTrusted {
            Self.kickEarsDaemonAfterAccessibilityGrant()
        }
        lastAccessibilityTrusted = axTrusted
        let micAuthorized = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        let anyPaused = snapshot.isPaused || snapshot.isEarsPaused
        let bothPaused = snapshot.isPaused && snapshot.isEarsPaused

        if !statusItem.isVisible {
            statusItem.isVisible = true
        }
        if let button = statusItem.button {
            button.image = Self.makeMenuBarIcon(
                paused: anyPaused,
                needsAttention: (!axTrusted || finopsPulse.hasUnread) && !anyPaused
            )
            // Keep the menu-bar item compact (icon-only) so paused states never expand
            // the status item behind the MacBook notch.
            button.title = ""
            let pauseNote: String
            if bothPaused {
                pauseNote = "Paused"
            } else if snapshot.isPaused {
                pauseNote = "Eyes Off"
            } else if snapshot.isEarsPaused {
                pauseNote = "Mic Off"
            } else {
                pauseNote = ""
            }
            if !pauseNote.isEmpty {
                button.toolTip = "Whole Body Compute (\(pauseNote)) — Option-click to toggle"
            } else if finopsPulse.hasUnread {
                let pulseLabel = !finopsPulse.menuTitle.isEmpty
                    ? finopsPulse.menuTitle
                    : "Weekly Check-In Ready · Score \(finopsPulse.score) (\(Self.formatLiftPct(finopsPulse.liftVsDay0Pct)) vs Day 0)"
                button.toolTip = "Whole Body Compute — \(pulseLabel) (Option-click for 1-Click Kill Switch)"
            } else {
                button.toolTip = "Whole Body Compute (Option-click for 1-Click Kill Switch)"
            }
        }

        toggleAllMenuItem.title = bothPaused
            ? "Resume All Organs (Option-Click Icon)"
            : (anyPaused ? "Pause All Organs (Option-Click Icon)" : "Pause All Organs - 1-Click Kill Switch")

        toggleEyesMenuItem.title = snapshot.isPaused
            ? "Resume Eyes & Hands (Paused)"
            : "Pause Eyes & Hands"

        toggleEarsMenuItem.title = snapshot.isEarsPaused
            ? "Resume Ears - Hold-Fn Dictation (Paused)"
            : "Pause Ears - Hold-Fn Dictation"

        if snapshot.isPaused {
            eyesStateItem.title = "Eyes & Hands: PAUSED - Refusing AX & Clicks"
        } else if axTrusted {
            eyesStateItem.title = "Eyes & Hands: Active"
        } else {
            eyesStateItem.title = "Eyes & Hands: Accessibility Permission Required"
        }

        if snapshot.isEarsPaused {
            earsStateItem.title = "Ears (Hold-Fn): PAUSED - Microphone Disabled"
        } else if micAuthorized {
            earsStateItem.title = "Ears (Hold-Fn): Ready (100% Local ANE)"
        } else {
            earsStateItem.title = "Ears (Hold-Fn): Standby (Prompts Mic on First Use)"
        }

        grantAXMenuItem.isHidden = axTrusted
        statsMenuItem.title = "Requests Served: \(snapshot.requestsServed)  •  Blocked: \(snapshot.requestsBlocked)"
        lastCallerMenuItem.title = "Last Caller: \(snapshot.lastCallerSummary)"
        if finopsPulse.hasUnread {
            let cleanedTitle = Self.stripLeadingStatusEmoji(finopsPulse.menuTitle)
            checkInMenuItem.title = !cleanedTitle.isEmpty
                ? cleanedTitle
                : "Weekly Check-In Ready · Score \(finopsPulse.score) (\(Self.formatLiftPct(finopsPulse.liftVsDay0Pct)) vs Day 0)"
            checkInMenuItem.image = Self.makeCheckInMenuItemIcon()
        } else if finopsPulse.score > 0 || finopsPulse.realisticSavedUSD > 0 {
            let savedLabel = String(format: "$%.0f", finopsPulse.realisticSavedUSD)
            checkInMenuItem.title = "Compute Conditioning · Score \(finopsPulse.score) · \(savedLabel) Saved..."
            checkInMenuItem.image = nil
        } else {
            checkInMenuItem.title = "Open Spend & Conditioning..."
            checkInMenuItem.image = nil
        }
        openTrainingMenuItem.title = Self.isTrainingRecordingOnDisk()
            ? "Open Training (Recording...)"
            : "Open Training"
        openSettingsMenuItem.title = LicenseActivator.hasActiveLicense()
            ? "Open Settings & Account..."
            : "Open Settings & Activate Pro..."
    }

    /// Renders the canonical Whole Body Compute monochrome menu-bar icon (`assets/wbc-menu-bar-icon.svg`).
    public static func makeMenuBarIcon(paused: Bool, needsAttention: Bool = false) -> NSImage {
        let size = NSSize(width: 18, height: 18)
        let image = NSImage(size: size, flipped: true) { rect in
            let scale = min(rect.width / 512.0, rect.height / 512.0)
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            ctx.saveGState()
            ctx.scaleBy(x: scale, y: scale)
            ctx.setStrokeColor(NSColor.black.withAlphaComponent(paused ? 0.45 : 1.0).cgColor)
            ctx.setLineCap(.round)
            ctx.setLineJoin(.round)

            func strokeLine(_ x1: CGFloat, _ y1: CGFloat, _ x2: CGFloat, _ y2: CGFloat, width: CGFloat) {
                ctx.setLineWidth(width)
                ctx.beginPath()
                ctx.move(to: CGPoint(x: x1, y: y1))
                ctx.addLine(to: CGPoint(x: x2, y: y2))
                ctx.strokePath()
            }

            // Broadcast crown arcs
            for (r, cy, w): (CGFloat, CGFloat, CGFloat) in [(94, 152, 22), (63, 172, 20), (35, 192, 19)] {
                ctx.setLineWidth(w)
                ctx.beginPath()
                ctx.addArc(center: CGPoint(x: 256, y: cy), radius: r, startAngle: .pi * 1.15, endAngle: .pi * 1.85, clockwise: false)
                ctx.strokePath()
            }

            // Cyber slit eyes
            strokeLine(208, 220, 238, 220, width: 18)
            strokeLine(274, 220, 304, 220, width: 18)

            // Studio head U-cradle
            ctx.setLineWidth(22)
            ctx.beginPath()
            ctx.move(to: CGPoint(x: 146, y: 186))
            ctx.addCurve(to: CGPoint(x: 256, y: 304), control1: CGPoint(x: 146, y: 282), control2: CGPoint(x: 188, y: 304))
            ctx.addCurve(to: CGPoint(x: 366, y: 186), control1: CGPoint(x: 324, y: 304), control2: CGPoint(x: 366, y: 282))
            ctx.strokePath()

            // Neck & rounded torso
            strokeLine(256, 304, 256, 326, width: 22)
            let torso = CGRect(x: 180, y: 326, width: 152, height: 104)
            let torsoPath = CGPath(roundedRect: torso, cornerWidth: 28, cornerHeight: 28, transform: nil)
            ctx.setLineWidth(22)
            ctx.addPath(torsoPath)
            ctx.strokePath()

            // Direct chest ECG waveform
            ctx.setLineWidth(18)
            ctx.beginPath()
            ctx.move(to: CGPoint(x: 204, y: 378))
            for pt in [CGPoint(x: 232, y: 378), CGPoint(x: 245, y: 346), CGPoint(x: 258, y: 410), CGPoint(x: 271, y: 360), CGPoint(x: 282, y: 378), CGPoint(x: 308, y: 378)] {
                ctx.addLine(to: pt)
            }
            ctx.strokePath()

            // Arms & legs
            strokeLine(180, 356, 132, 412, width: 20)
            strokeLine(332, 356, 380, 412, width: 20)
            strokeLine(222, 430, 222, 466, width: 20)
            strokeLine(290, 430, 290, 466, width: 20)
            strokeLine(184, 466, 244, 466, width: 20)
            strokeLine(268, 466, 328, 466, width: 20)

            // Diagonal slash overlay when Kill Switch is paused
            if paused {
                ctx.setStrokeColor(NSColor.black.cgColor)
                strokeLine(76, 436, 436, 76, width: 34)
            } else if needsAttention {
                // Crisp 4-point sparkle badge in the top-right corner
                ctx.setFillColor(NSColor.black.cgColor)
                let cx: CGFloat = 434
                let cy: CGFloat = 88
                let outer: CGFloat = 68
                let inner: CGFloat = 19
                ctx.beginPath()
                ctx.move(to: CGPoint(x: cx, y: cy - outer))
                ctx.addQuadCurve(to: CGPoint(x: cx + outer, y: cy), control: CGPoint(x: cx + inner, y: cy - inner))
                ctx.addQuadCurve(to: CGPoint(x: cx, y: cy + outer), control: CGPoint(x: cx + inner, y: cy + inner))
                ctx.addQuadCurve(to: CGPoint(x: cx - outer, y: cy), control: CGPoint(x: cx - inner, y: cy + inner))
                ctx.addQuadCurve(to: CGPoint(x: cx, y: cy - outer), control: CGPoint(x: cx - inner, y: cy - inner))
                ctx.closePath()
                ctx.fillPath()
            }

            ctx.restoreGState()
            return true
        }
        image.isTemplate = true
        return image
    }

    /// Strips legacy leading status-dot emojis (e.g. `🟢 `) from backend pulse titles so the
    /// native SF Symbol `NSMenuItem.image` owns the icon slot cleanly.
    public nonisolated static func stripLeadingStatusEmoji(_ raw: String) -> String {
        var trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        for prefix in ["🟢", "🟡", "🔴", "⚪", "•"] {
            if trimmed.hasPrefix(prefix) {
                trimmed = String(trimmed.dropFirst(prefix.count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        return trimmed
    }

    /// Native emerald ECG SF Symbol for unread Weekly Check-In menu items.
    private static func makeCheckInMenuItemIcon() -> NSImage? {
        guard let base = NSImage(
            systemSymbolName: "waveform.path.ecg",
            accessibilityDescription: "Weekly Check-In Ready"
        ) else {
            return nil
        }
        let emerald = NSColor(red: 0.18, green: 0.88, blue: 0.47, alpha: 1.0)
        let config = NSImage.SymbolConfiguration(pointSize: 13, weight: .semibold)
            .applying(NSImage.SymbolConfiguration(paletteColors: [emerald]))
        let styled = base.withSymbolConfiguration(config) ?? base
        styled.isTemplate = false
        return styled
    }
}
