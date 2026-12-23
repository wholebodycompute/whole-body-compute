import XCTest
@testable import WholeBodyComputeCore

final class DaemonSupervisorTests: XCTestCase {
    func testParseTargetArgumentsAbsolutePath() {
        let parsed = DaemonSupervisor.parseTargetArguments(
            from: ["/Applications/Whole Body Compute.app/Contents/MacOS/WholeBodyCompute", "--supervise-daemon", "/opt/homebrew/bin/body", "ears", "--daemon"]
        )
        XCTAssertEqual(parsed?.executable, "/opt/homebrew/bin/body")
        XCTAssertEqual(parsed?.arguments, ["ears", "--daemon"])
    }

    func testParseTargetArgumentsBareCommandUsesEnv() {
        let parsed = DaemonSupervisor.parseTargetArguments(
            from: ["WholeBodyCompute", "--supervise-daemon", "body", "hud", "--port", "9383"]
        )
        XCTAssertEqual(parsed?.executable, "/usr/bin/env")
        XCTAssertEqual(parsed?.arguments, ["body", "hud", "--port", "9383"])
    }

    func testParseTargetArgumentsMissingTargetReturnsNil() {
        XCTAssertNil(DaemonSupervisor.parseTargetArguments(from: ["WholeBodyCompute", "--supervise-daemon"]))
        XCTAssertNil(DaemonSupervisor.parseTargetArguments(from: ["WholeBodyCompute"]))
    }

    func testRunProcessReturnsChildExitCode() {
        let exitZero = DaemonSupervisor.runProcess(executable: "/usr/bin/true", arguments: [])
        XCTAssertEqual(exitZero, 0)

        let exitOne = DaemonSupervisor.runProcess(executable: "/usr/bin/false", arguments: [])
        XCTAssertEqual(exitOne, 1)
    }

    func testRunProcessMissingExecutableReturnsOne() {
        let exitCode = DaemonSupervisor.runProcess(
            executable: "/nonexistent/path/with spaces/missing-bin",
            arguments: ["--version"]
        )
        XCTAssertEqual(exitCode, 1)
    }

    func testRunProcessPreservesSpacesInArguments() {
        let exitCode = DaemonSupervisor.runProcess(
            executable: "/bin/sh",
            arguments: ["-c", "test \"$1\" = \"hello world\"", "--", "hello world"]
        )
        XCTAssertEqual(exitCode, 0)
    }

    func testParseTargetArgumentsPreservesSpacesInExecutableAndArgs() {
        let parsed = DaemonSupervisor.parseTargetArguments(
            from: [
                "/Applications/Whole Body Compute.app/Contents/MacOS/WholeBodyCompute",
                "--supervise-daemon",
                "/path/with spaces/body",
                "--file",
                "my recording.wav",
            ]
        )
        XCTAssertEqual(parsed?.executable, "/path/with spaces/body")
        XCTAssertEqual(parsed?.arguments, ["--file", "my recording.wav"])
    }

    func testIsBundleTrashedOrRemoved() {
        let appBin = "/Applications/Whole Body Compute.app/Contents/MacOS/WholeBodyCompute"
        let trashBin = "/Users/demo/.Trash/Whole Body Compute.app/Contents/MacOS/WholeBodyCompute"

        XCTAssertFalse(
            DaemonSupervisor.isBundleTrashedOrRemoved(
                initialPath: appBin,
                livePath: appBin,
                fileExistsAtInitialPath: true
            )
        )
        XCTAssertTrue(
            DaemonSupervisor.isBundleTrashedOrRemoved(
                initialPath: appBin,
                livePath: trashBin,
                fileExistsAtInitialPath: true
            )
        )
        XCTAssertTrue(
            DaemonSupervisor.isBundleTrashedOrRemoved(
                initialPath: appBin,
                livePath: appBin,
                fileExistsAtInitialPath: false
            )
        )
        XCTAssertFalse(
            DaemonSupervisor.isBundleTrashedOrRemoved(
                initialPath: "/usr/local/bin/WholeBodyCompute",
                livePath: nil,
                fileExistsAtInitialPath: false
            )
        )
    }

    func testBootstrapBackgroundLaunchAgentsOnlyExistingManagedPlists() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("wbc-launchagents-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let telemetryPlist = tmpDir.appendingPathComponent("com.wholebodycompute.telemetry.plist")
        let unrelatedPlist = tmpDir.appendingPathComponent("com.example.other.plist")
        try Data("<plist/>".utf8).write(to: telemetryPlist)
        try Data("<plist/>".utf8).write(to: unrelatedPlist)

        var calls: [[String]] = []
        DaemonSupervisor.bootstrapBackgroundLaunchAgents(agentsDirectory: tmpDir) { args in
            calls.append(args)
        }

        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls.first, ["bootstrap", "gui/\(getuid())", telemetryPlist.path])
    }
}
