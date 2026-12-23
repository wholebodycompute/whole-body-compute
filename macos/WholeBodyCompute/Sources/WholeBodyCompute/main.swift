import AppKit
import Foundation
import WholeBodyComputeCore

final class WholeBodyComputeAppDelegate: NSObject, NSApplicationDelegate {
    private var socketServer: SocketServer?
    private var statusBarController: StatusBarController?
    private var sigtermSource: DispatchSourceSignal?
    private var sigintSource: DispatchSourceSignal?
    private var servicesStarted = false
    private var pendingURLs: [URL] = []

    private let socketPathOverride: String?
    private let headlessMode: Bool
    private let headlessTestMode: Bool

    init(socketPathOverride: String?, headlessMode: Bool, headlessTestMode: Bool) {
        self.socketPathOverride = socketPathOverride
        self.headlessMode = headlessMode
        self.headlessTestMode = headlessTestMode
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        startServices()
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        guard servicesStarted else {
            pendingURLs.append(contentsOf: urls)
            return
        }
        handleIncomingURLs(urls)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            if let minimized = sender.windows.first(where: { $0.isMiniaturized }) {
                minimized.deminiaturize(nil)
                minimized.makeKeyAndOrderFront(nil)
            } else {
                MainActor.assumeIsolated {
                    StatusBarController.openDashboardWindow()
                }
            }
        }
        sender.activate(ignoringOtherApps: true)
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        FirstRunCoordinator.clearSetupHostPIDIfOwned()
        socketServer?.stop()
        if !headlessMode {
            let bundleID = Bundle.main.bundleIdentifier ?? "com.wholebodycompute.app"
            let currentPID = ProcessInfo.processInfo.processIdentifier
            let hasSiblingInstance = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
                .contains { $0.processIdentifier != currentPID && !$0.isTerminated }
            if !hasSiblingInstance {
                StatusBarController.stopBackgroundLaunchAgents(removePlists: false)
            }
        }
    }

    func startServices() {
        if !headlessMode {
            if StatusBarController.shouldSelfHealUnlinkedExecutable(headlessMode: headlessMode) {
                StatusBarController.relaunchFromUnlinkedExecutable()
            }
            let blocked = MainActor.assumeIsolated {
                FirstRunCoordinator.enforceApplicationsInstallIfNeeded(headlessMode: headlessMode)
            }
            if blocked {
                exit(0)
            }
            if socketPathOverride == nil {
                if yieldToActiveSetupHostIfNeeded() {
                    exit(0)
                }
                terminateOlderInstances()
            }
        }

        do {
            try FirstRunCoordinator.ensureStateDirectory()
            let server = try SocketServer(
                socketPath: socketPathOverride,
                killSwitch: .shared,
                headlessTestMode: headlessTestMode
            )
            try server.start()
            self.socketServer = server
            FileHandle.standardOutput.write(
                Data("Whole Body Compute listening on \(server.socketPath) (token: \(server.authenticator.tokenPath))\n".utf8)
            )
        } catch {
            FileHandle.standardError.write(
                Data("Whole Body Compute fatal socket startup error: \(error.localizedDescription)\n".utf8)
            )
            exit(1)
        }

        if !headlessMode {
            DispatchQueue.global(qos: .utility).async {
                StatusBarController.bootstrapBackgroundLaunchAgents()
            }
            EarsHighlightOverlay.shared.installKillSwitchObserver(killSwitch: .shared)
            MainActor.assumeIsolated {
                let statusBar = StatusBarController(killSwitch: .shared)
                self.statusBarController = statusBar
                AppUpdater.shared.attachMenuItems(to: statusBar)
                FirstRunCoordinator.shared.showSetupPanelIfNeeded(headlessMode: headlessMode)
            }
        }

        installSignalHandlers()
        servicesStarted = true

        if !pendingURLs.isEmpty {
            let queued = pendingURLs
            pendingURLs.removeAll()
            handleIncomingURLs(queued)
        }

        if !headlessMode {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
                guard let self else { return }
                MainActor.assumeIsolated {
                    LicenseActivator.shared.checkClipboardForLicenseOnLaunch(headlessMode: self.headlessMode)
                }
                FirstRunCoordinator.reconcileWiringAfterUpgradeIfNeeded(headlessMode: self.headlessMode)
            }
        }
    }

    private func handleIncomingURLs(_ urls: [URL]) {
        for url in urls {
            if let key = LicenseActivator.parseActivationKey(from: url) {
                MainActor.assumeIsolated {
                    LicenseActivator.shared.markDeepLinkHandled()
                    LicenseActivator.shared.activate(key: key, source: "deep_link")
                }
                break
            }
        }
    }

    private func yieldToActiveSetupHostIfNeeded() -> Bool {
        let currentPID = ProcessInfo.processInfo.processIdentifier
        guard let hostPID = FirstRunCoordinator.activeSetupHostPID(excluding: currentPID) else {
            return false
        }
        let bundleID = Bundle.main.bundleIdentifier ?? "com.wholebodycompute.app"
        guard let hostApp = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
            .first(where: { $0.processIdentifier == hostPID && !$0.isTerminated })
        else {
            return false
        }
        // Only yield when the existing Setup host is the exact same app bundle binary;
        // upgrading from /Volumes or a new Sparkle path should still replace the older instance.
        if let myExec = Bundle.main.executableURL?.standardizedFileURL,
           let hostExec = hostApp.executableURL?.standardizedFileURL,
           myExec != hostExec
        {
            return false
        }
        hostApp.activate()
        return true
    }

    private func terminateOlderInstances() {
        let bundleID = Bundle.main.bundleIdentifier ?? "com.wholebodycompute.app"
        let currentPID = ProcessInfo.processInfo.processIdentifier
        let others = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
            .filter { $0.processIdentifier != currentPID }
        guard !others.isEmpty else { return }

        for app in others {
            app.terminate()
        }
        // Wait briefly for older instances to exit before binding the Unix socket
        // so their applicationWillTerminate() does not unlink our new socket.
        let deadline = Date().addingTimeInterval(0.75)
        while Date() < deadline && others.contains(where: { !$0.isTerminated }) {
            Thread.sleep(forTimeInterval: 0.05)
        }
    }

    private func installSignalHandlers() {
        signal(SIGTERM, SIG_IGN)
        signal(SIGINT, SIG_IGN)

        let termSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        termSrc.setEventHandler { [weak self] in
            self?.socketServer?.stop()
            exit(0)
        }
        termSrc.resume()
        self.sigtermSource = termSrc

        let intSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        intSrc.setEventHandler { [weak self] in
            self?.socketServer?.stop()
            exit(0)
        }
        intSrc.resume()
        self.sigintSource = intSrc
    }
}

// MARK: - Entrypoint

// Ignore SIGPIPE process-wide so peer disconnects on foveal.sock or closed stdio pipes
// return EPIPE instead of killing the menu-bar app with signal -13.
signal(SIGPIPE, SIG_IGN)

let args = CommandLine.arguments
if args.contains("--supervise-daemon") {
    DaemonSupervisor.runCLI(arguments: args)
}

if args.contains("--version") {
    let version = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String)
        .flatMap { $0.isEmpty ? nil : $0 } ?? "0.1.11"
    print("Whole Body Compute \(version)")
    exit(0)
}

if args.contains("--request-accessibility") {
    let trusted = MainActor.assumeIsolated {
        StatusBarController.requestAccessibilityPermission(openSettings: true)
    }
    exit(trusted ? 0 : 0)
}

if args.contains("--ears-mic") || args.contains("--ears-file") || args.contains("--mic") || args.contains("--file") {
    EarsEngine.runSpeechCLI(arguments: args)
}

if args.contains("--meeting-tap") {
    MeetingTapEngine.runCLI(arguments: args)
}

if args.contains("--ears-hotkey-stream") {
    EarsEngine.runHotkeyStreamCLI()
}

if args.contains("--train-tap") {
    TrainTapEngine.runTrainTapCLI(arguments: args)
}

var socketOverride: String?
var i = 1
while i < args.count {
    if args[i] == "--socket", i + 1 < args.count {
        socketOverride = args[i + 1]
        i += 2
        continue
    }
    i += 1
}

let env = ProcessInfo.processInfo.environment
let headlessTestMode = args.contains("--headless-test-mode")
let headlessMode = headlessTestMode || args.contains("--headless") || env["WBC_EYES_HEADLESS"] == "1"

let delegate = WholeBodyComputeAppDelegate(
    socketPathOverride: socketOverride,
    headlessMode: headlessMode,
    headlessTestMode: headlessTestMode
)

if headlessMode {
    delegate.startServices()
    RunLoop.main.run()
} else {
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)
    MainActor.assumeIsolated {
        FirstRunCoordinator.installStandardMainMenuIfNeeded(on: app)
    }
    app.delegate = delegate
    app.run()
}
