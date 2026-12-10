import Foundation

/// Supervises a child daemon process under `Whole Body Compute.app` so macOS TCC
/// attributes permissions (Local Network, Files & Folders, etc.) to the signed
/// `.app` bundle instead of an unlabeled `python3.12` / `python3.14` interpreter.
public enum DaemonSupervisor {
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

        defer {
            termSource.cancel()
            intSource.cancel()
        }

        do {
            try proc.run()
            proc.waitUntilExit()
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
