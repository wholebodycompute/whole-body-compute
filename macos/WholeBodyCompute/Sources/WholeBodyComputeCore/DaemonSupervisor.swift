import Darwin
import Foundation

/// Supervises a child daemon process under `Whole Body Compute.app` so macOS TCC
/// attributes permissions (Local Network, Files & Folders, etc.) to the signed
/// `.app` bundle instead of an unlabeled `python3.12` / `python3.14` interpreter.
public enum DaemonSupervisor {
    public static let managedLaunchAgentLabels: [String] = [
        "com.wholebodycompute.foveal-memory",
        "com.wholebodycompute.ears",
        "com.wholebodycompute.proxy",
        "com.wholebodycompute.telemetry",
        "com.wholebodycompute.remsleep",
        "com.wholebodycompute.hermes-observer",
        "com.wholebodycompute.hermes-mlx-ondemand",
        "com.wholebodycompute.foveal",
    ]

    public static func parseTargetArguments(from arguments: [String]) -> (executable: String, arguments: [String])? {
        guard let idx = arguments.firstIndex(of: "--supervise-daemon") else {
            return nil
        }
        let tail = Array(arguments.dropFirst(idx + 1))
        guard let first = tail.first, !first.isEmpty else {
            return nil
        }
        let rest = Array(tail.dropFirst())
        if first.hasPrefix("/") {
            return (first, rest)
        }
        return ("/usr/bin/env", [first] + rest)
    }

    /// Returns true if an `.app` bundle binary that started outside Trash has been moved
    /// into `/.Trash/` or removed from its original path.
    public static func isBundleTrashedOrRemoved(
        initialPath: String,
        livePath: String?,
        fileExistsAtInitialPath: Bool
    ) -> Bool {
        guard initialPath.contains(".app/Contents/MacOS/") else {
            return false
        }
        if let live = livePath, live.contains("/.Trash/") && !initialPath.contains("/.Trash/") {
            return true
        }
        return !fileExistsAtInitialPath
    }

    /// Bootstrap any existing `com.wholebodycompute.*` LaunchAgent plists that were booted out
    /// on a previous Quit, so reopening `Whole Body Compute.app` restores background daemons
    /// (including `com.wholebodycompute.telemetry` for the dashboard).
    public static func bootstrapBackgroundLaunchAgents(
        agentsDirectory: URL? = nil,
        launchctlRunner: (([String]) -> Void)? = nil
    ) {
        let uid = getuid()
        let agentsDir = agentsDirectory ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents", isDirectory: true)
        let runLaunchctl: ([String]) -> Void = launchctlRunner ?? { args in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/bin/launchctl")
            proc.arguments = args
            proc.standardInput = FileHandle.nullDevice
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            try? proc.run()
            proc.waitUntilExit()
        }
        for label in managedLaunchAgentLabels {
            let plistURL = agentsDir.appendingPathComponent("\(label).plist")
            guard FileManager.default.fileExists(atPath: plistURL.path) else {
                continue
            }
            runLaunchctl(["bootstrap", "gui/\(uid)", plistURL.path])
        }
    }

    /// Boot out `com.wholebodycompute.*` LaunchAgents (and optionally remove their plists)
    /// so quitting or trashing `Whole Body Compute.app` leaves zero orphan daemons or locked files.
    public static func stopBackgroundLaunchAgents(removePlists: Bool, excludingLabel: String? = nil) {
        let uid = getuid()
        let agentsDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents", isDirectory: true)
        for label in managedLaunchAgentLabels {
            if removePlists {
                let plistURL = agentsDir.appendingPathComponent("\(label).plist")
                try? FileManager.default.removeItem(at: plistURL)
            }
            if label == excludingLabel {
                continue
            }
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/bin/launchctl")
            proc.arguments = ["bootout", "gui/\(uid)/\(label)"]
            proc.standardInput = FileHandle.nullDevice
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            try? proc.run()
            proc.waitUntilExit()
        }
        if let selfLabel = excludingLabel {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/bin/launchctl")
            proc.arguments = ["bootout", "gui/\(uid)/\(selfLabel)"]
            proc.standardInput = FileHandle.nullDevice
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            try? proc.run()
        }
    }

    private static func resolveLivePath(fd: Int32) -> String? {
        guard fd >= 0 else { return nil }
        var buf = [CChar](repeating: 0, count: Int(MAXPATHLEN))
        guard fcntl(fd, F_GETPATH, &buf) == 0 else { return nil }
        return String(cString: buf)
    }

    public static func runProcess(
        executable: String,
        arguments: [String],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int32 {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments
        proc.environment = environment
        proc.standardInput = FileHandle.standardInput
        proc.standardOutput = FileHandle.standardOutput
        proc.standardError = FileHandle.standardError

        let sigQueue = DispatchQueue(label: "com.wholebodycompute.daemon-supervisor.signals")
        signal(SIGTERM, SIG_IGN)
        signal(SIGINT, SIG_IGN)

        let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: sigQueue)
        termSource.setEventHandler {
            if proc.isRunning {
                proc.terminate()
            }
        }
        termSource.resume()

        let intSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: sigQueue)
        intSource.setEventHandler {
            if proc.isRunning {
                proc.terminate()
            }
        }
        intSource.resume()

        let initialExecPath = Bundle.main.executablePath ?? ProcessInfo.processInfo.arguments.first ?? ""
        let execFD: Int32 = initialExecPath.contains(".app/Contents/MacOS/")
            ? open(initialExecPath, O_RDONLY | O_CLOEXEC)
            : -1
        let cleanupLock = NSLock()
        var cleaningUpAfterTrash = false
        var trashWatchdog: DispatchSourceTimer?
        if initialExecPath.contains(".app/Contents/MacOS/") {
            let timer = DispatchSource.makeTimerSource(queue: sigQueue)
            timer.schedule(deadline: .now() + 3.0, repeating: 3.0, leeway: .milliseconds(500))
            timer.setEventHandler {
                let livePath = resolveLivePath(fd: execFD)
                let existsAtInitial = FileManager.default.fileExists(atPath: initialExecPath)
                if isBundleTrashedOrRemoved(
                    initialPath: initialExecPath,
                    livePath: livePath,
                    fileExistsAtInitialPath: existsAtInitial
                ) {
                    timer.cancel()
                    cleanupLock.lock()
                    cleaningUpAfterTrash = true
                    cleanupLock.unlock()

                    // Remove all LaunchAgent plists first so launchd cannot respawn anything
                    let agentsDir = FileManager.default.homeDirectoryForCurrentUser
                        .appendingPathComponent("Library/LaunchAgents", isDirectory: true)
                    for label in managedLaunchAgentLabels {
                        let plistURL = agentsDir.appendingPathComponent("\(label).plist")
                        try? FileManager.default.removeItem(at: plistURL)
                    }

                    if proc.isRunning {
                        proc.terminate()
                        let deadline = Date().addingTimeInterval(2.0)
                        while proc.isRunning && Date() < deadline {
                            Thread.sleep(forTimeInterval: 0.05)
                        }
                        if proc.isRunning {
                            kill(proc.processIdentifier, SIGKILL)
                        }
                    }

                    // Boot out all managed LaunchAgents via a short detached shell so even
                    // booting out our own job completes cleanly after we exit.
                    let uid = getuid()
                    let labelsArg = managedLaunchAgentLabels.joined(separator: " ")
                    let cleaner = Process()
                    cleaner.executableURL = URL(fileURLWithPath: "/bin/sh")
                    cleaner.arguments = [
                        "-c",
                        "for lbl in \(labelsArg); do /bin/launchctl bootout gui/\(uid)/\"$lbl\" 2>/dev/null || true; done",
                    ]
                    cleaner.standardInput = FileHandle.nullDevice
                    cleaner.standardOutput = FileHandle.nullDevice
                    cleaner.standardError = FileHandle.nullDevice
                    try? cleaner.run()
                    _exit(0)
                }
            }
            timer.resume()
            trashWatchdog = timer
        }

        defer {
            trashWatchdog?.cancel()
            if execFD >= 0 {
                close(execFD)
            }
            termSource.cancel()
            intSource.cancel()
        }

        do {
            try proc.run()
            proc.waitUntilExit()
            cleanupLock.lock()
            let waitForTrashCleanup = cleaningUpAfterTrash
            cleanupLock.unlock()
            if waitForTrashCleanup {
                // Let the Trash watchdog finish removing plists and booting out LaunchAgents.
                Thread.sleep(forTimeInterval: 5.0)
                return 0
            }
            return proc.terminationStatus
        } catch {
            FileHandle.standardError.write(
                Data("WholeBodyCompute --supervise-daemon failed to launch \(executable): \(error.localizedDescription)\n".utf8)
            )
            return 1
        }
    }

    public static func runCLI(arguments: [String]) -> Never {
        guard let target = parseTargetArguments(from: arguments) else {
            FileHandle.standardError.write(
                Data("Usage: WholeBodyCompute --supervise-daemon <executable> [args...]\n".utf8)
            )
            exit(2)
        }
        let code = runProcess(executable: target.executable, arguments: target.arguments)
        exit(code)
    }
}
