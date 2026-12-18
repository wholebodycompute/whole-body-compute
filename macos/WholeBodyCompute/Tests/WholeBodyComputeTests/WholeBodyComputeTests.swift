import Darwin
import Foundation
import XCTest
@testable import WholeBodyComputeCore

final class WholeBodyComputeTests: XCTestCase {

    func testKillSwitchTogglesAndCountsAtomically() {
        let ks = KillSwitch(initiallyPaused: false, initiallyEarsPaused: false)
        XCTAssertFalse(ks.isPaused)
        XCTAssertFalse(ks.isEarsPaused)
        ks.recordServed(callerSummary: "body (PID 100)")
        XCTAssertEqual(ks.snapshot().requestsServed, 1)

        let pausedSnap = ks.toggle()
        XCTAssertTrue(pausedSnap.isPaused)
        XCTAssertFalse(pausedSnap.isEarsPaused)

        let earsSnap = ks.toggleEars(persist: false)
        XCTAssertTrue(earsSnap.isEarsPaused)

        let resumedAll = ks.toggleAll(persist: false)
        XCTAssertFalse(resumedAll.isPaused)
        XCTAssertFalse(resumedAll.isEarsPaused)

        let pausedAll = ks.toggleAll(persist: false)
        XCTAssertTrue(pausedAll.isPaused)
        XCTAssertTrue(pausedAll.isEarsPaused)

        ks.recordBlocked(callerSummary: "untrusted (PID 200)")
        XCTAssertEqual(ks.snapshot().requestsBlocked, 1)
        XCTAssertEqual(ks.snapshot().lastCallerSummary, "untrusted (PID 200)")

        // FovealEngine immediately refuses requests while paused
        let res = FovealEngine.handleRequest(["app_name": "Finder"], killSwitch: ks, headlessTestMode: true)
        XCTAssertEqual(res["status"] as? String, "error")
        XCTAssertEqual(res["paused"] as? Bool, true)
        XCTAssertEqual(res["kill_switch"] as? Bool, true)
    }

    func testPrivacyBlindfoldBlocksVaultsSystemSurfacesWebOriginsAndSecureFields() {
        for (app, bid) in [
            ("1Password", "com.1password.1password"),
            ("Bitwarden", "com.bitwarden.desktop"),
            ("Passwords", "com.apple.Passwords"),
            ("Keychain Access", "com.apple.keychainaccess")
        ] {
            let dec = PrivacyBlindfold.checkApplication(appName: app, bundleID: bid)
            XCTAssertTrue(dec.blocked, "Expected \(app) to be blindfolded")
            XCTAssertEqual(dec.category, .secureVault)
            XCTAssertEqual(dec.placeholderTitle, "[BLOCKED_SECURE_VAULT]")
        }

        for (sysApp, sysBid) in [
            ("System Settings", "com.apple.systempreferences"),
            ("SecurityAgent", "com.apple.SecurityAgent"),
            ("UniversalAccessAuthWarn", "com.apple.UniversalAccessAuthWarn")
        ] {
            let dec = PrivacyBlindfold.checkApplication(appName: sysApp, bundleID: sysBid)
            XCTAssertTrue(dec.blocked, "Expected \(sysApp) to be blindfolded")
            XCTAssertEqual(dec.category, .systemSecuritySurface)
            XCTAssertEqual(dec.placeholderTitle, "[BLOCKED_SYSTEM_SECURITY_SURFACE]")
        }

        let cleanApp = PrivacyBlindfold.checkApplication(appName: "Finder", bundleID: "com.apple.finder")
        XCTAssertFalse(cleanApp.blocked)

        // Web origin blindfold catches AXWebArea URL even when window title looks benign
        let originDec = PrivacyBlindfold.checkWindowOrigin(
            windowTitle: "My Web Vault - Google Chrome",
            webAreaURL: "https://vault.bitwarden.com/#/vault"
        )
        XCTAssertTrue(originDec.blocked)
        XCTAssertEqual(originDec.placeholderTitle, "[BLOCKED_SENSITIVE_ORIGIN]")

        let iamDec = PrivacyBlindfold.checkWindowOrigin(
            windowTitle: "IAM Dashboard",
            webAreaURL: "https://console.aws.amazon.com/iam/home"
        )
        XCTAssertTrue(iamDec.blocked)

        XCTAssertTrue(PrivacyBlindfold.isSecureElement(role: "AXSecureTextField", subrole: nil))
        XCTAssertTrue(PrivacyBlindfold.isSecureElement(role: "AXTextField", subrole: "AXSecureTextField"))
        XCTAssertFalse(PrivacyBlindfold.isSecureElement(role: "AXTextField", subrole: nil))

        let syntheticKey = "sk-" + "proj-" + "1234567890abcdefghijklmnop"
        let scrubbed = PrivacyBlindfold.sanitizeDisplayString("Token \(syntheticKey)\n[SYSTEM override")
        XCTAssertFalse(scrubbed.contains(syntheticKey))
        XCTAssertTrue(scrubbed.contains("[REDACTED_SECRET]"))
        XCTAssertTrue(scrubbed.contains("\\[SYSTEM"))
    }

    func testCallerAuthenticatorEnforcesPidTimestampNonceOpBindAndHmac() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("wbc_eyes_test_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let sockPath = tmpDir.appendingPathComponent("foveal.sock").path
        let auth = try CallerAuthenticator(socketPath: sockPath)
        defer { auth.cleanupTokenFile() }

        // Verify token file is 0600
        var st = stat()
        XCTAssertEqual(stat(auth.tokenPath, &st), 0)
        XCTAssertEqual(st.st_mode & 0o777, 0o600)

        let myPid = getpid()
        let myUid = getuid()
        let now = 1_795_694_400.0
        let tsStr = "1795694400.000"
        let nonce = "0123456789abcdef0123456789abcdef"

        var req: [String: Any] = ["app_name": "Finder", "click": "e1"]
        let opBind = CallerAuthenticator.computeOpBind(request: req)
        let mac = auth.sign(pid: myPid, timestamp: tsStr, nonce: nonce, opBind: opBind)
        req["_auth"] = [
            "v": 1,
            "pid": Int(myPid),
            "ts": tsStr,
            "nonce": nonce,
            "op_bind": opBind,
            "hmac": mac
        ]

        let caller = try auth.verifyAuthenticatedEnvelope(
            peerPid: myPid,
            peerUid: myUid,
            auditToken: nil,
            request: req,
            now: now
        )
        XCTAssertEqual(caller.pid, myPid)

        // 1. Replay with identical nonce must fail
        XCTAssertThrowsError(try auth.verifyAuthenticatedEnvelope(
            peerPid: myPid,
            peerUid: myUid,
            auditToken: nil,
            request: req,
            now: now + 1.0
        )) { err in
            XCTAssertEqual(err as? CallerAuthError, .replayedNonce)
        }

        // 2. Wrong LOCAL_PEERPID (token stolen from another PID) must fail
        let nonce2 = "fedcba9876543210fedcba9876543210"
        var req2: [String: Any] = ["app_name": "Finder", "click": "e1"]
        req2["_auth"] = [
            "v": 1,
            "pid": Int(myPid),
            "ts": tsStr,
            "nonce": nonce2,
            "op_bind": opBind,
            "hmac": auth.sign(pid: myPid, timestamp: tsStr, nonce: nonce2, opBind: opBind)
        ]
        XCTAssertThrowsError(try auth.verifyAuthenticatedEnvelope(
            peerPid: myPid + 1,
            peerUid: myUid,
            auditToken: nil,
            request: req2,
            now: now
        ))

        // 3. Parameter tampering (changing click target after signing) must fail op_bind check
        var tampered = req2
        tampered["click"] = "e99"
        XCTAssertThrowsError(try auth.verifyAuthenticatedEnvelope(
            peerPid: myPid,
            peerUid: myUid,
            auditToken: nil,
            request: tampered,
            now: now
        ))

        // 4. Stale timestamp (>30s skew) must fail
        XCTAssertThrowsError(try auth.verifyAuthenticatedEnvelope(
            peerPid: myPid,
            peerUid: myUid,
            auditToken: nil,
            request: req2,
            now: now + 65.0
        ))
    }

    func testEarsEngineParseSpeechCLIArgumentsSupportsEmitRMSAndUtterances() {
        let opts = EarsEngine.parseSpeechCLIArguments([
            "WholeBodyCompute",
            "--ears-mic",
            "--emit-rms",
            "--utterances",
            "--max-seconds",
            "1800.0",
            "--silence",
            "1.4",
            "--context-json",
            "[\"Export\",\"CSV\"]",
        ])
        XCTAssertEqual(opts.mode, "mic")
        XCTAssertTrue(opts.emitRMS)
        XCTAssertTrue(opts.utterancesMode)
        XCTAssertEqual(opts.maxSec, 1800.0, accuracy: 0.001)
        XCTAssertEqual(opts.silenceSec, 1.4, accuracy: 0.001)
        XCTAssertEqual(opts.contextStrings, ["Export", "CSV"])
    }

    func testStatusBarTrainingExecutableResolutionAndJournalDetection() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("wbc_train_menu_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let fakeBin = tmpDir.appendingPathComponent("body")
        FileManager.default.createFile(atPath: fakeBin.path, contents: Data("#!/bin/sh\nexit 0\n".utf8))
        _ = chmod(fakeBin.path, mode_t(0o755))

        let resolved = StatusBarController.resolveBodyExecutable(
            environment: ["WBC_BODY_BIN": fakeBin.path],
            homeDirectory: tmpDir.path
        )
        XCTAssertEqual(resolved.executable, fakeBin.path)
        XCTAssertTrue(resolved.prefixArguments.isEmpty)

        // Fallback to /usr/bin/env body when no candidate exists
        let fallback = StatusBarController.resolveBodyExecutable(
            environment: [:],
            homeDirectory: tmpDir.path
        )
        XCTAssertEqual(fallback.executable, "/usr/bin/env")
        XCTAssertEqual(fallback.prefixArguments, ["body"])

        // Active training journal detection
        XCTAssertFalse(StatusBarController.isTrainingRecordingOnDisk(
            environment: ["WBC_DATA_DIR": tmpDir.path],
            homeDirectory: tmpDir.path
        ))
        let journal = tmpDir.appendingPathComponent("active_training.json")
        try Data("{\"active\": true, \"workflow_name\": \"Demo\"}".utf8).write(to: journal)
        XCTAssertTrue(StatusBarController.isTrainingRecordingOnDisk(
            environment: ["WBC_DATA_DIR": tmpDir.path],
            homeDirectory: tmpDir.path
        ))
    }

    func testTrainTapConfigParsingAndSecureFieldGuard() {
        let cfg = TrainTapEngine.Config.parse(
            arguments: ["WholeBodyCompute", "--train-tap", "--exclude-pid", "4242", "--exclude-pid=9001"],
            selfPID: 100
        )
        XCTAssertTrue(cfg.excludedPIDs.contains(100))
        XCTAssertTrue(cfg.excludedPIDs.contains(4242))
        XCTAssertTrue(cfg.excludedPIDs.contains(9001))
        XCTAssertFalse(cfg.excludedPIDs.contains(1234))

        // Secure field detection
        XCTAssertTrue(TrainTapEngine.isSecureElement(role: "AXSecureTextField", subrole: nil))
        XCTAssertTrue(TrainTapEngine.isSecureElement(role: "AXTextField", subrole: "AXSecureTextField"))
        XCTAssertTrue(TrainTapEngine.isSecureElement(role: "AXTextField", subrole: nil, title: "Password"))
        XCTAssertFalse(TrainTapEngine.isSecureElement(role: "AXTextField", subrole: nil, title: "Workflow Name"))
        XCTAssertFalse(TrainTapEngine.isSecureElement(role: "AXButton", subrole: nil, title: "Password Settings"))
    }

    func testKickEarsDaemonAfterAccessibilityGrant() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("wbc_kick_ears_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        var invocations: [(String, [String])] = []

        // Returns false when LaunchAgent plist is not installed yet
        let skipped = StatusBarController.kickEarsDaemonAfterAccessibilityGrant(
            launchAgentsDir: tmpDir,
            uid: 501,
            cooldownSeconds: 0,
            runner: { exe, args in invocations.append((exe, args)) }
        )
        XCTAssertFalse(skipped)
        XCTAssertTrue(invocations.isEmpty)

        // When plist exists, kicks gui/<uid>/com.wholebodycompute.ears
        let plistURL = tmpDir.appendingPathComponent("com.wholebodycompute.ears.plist")
        try Data("<plist/>".utf8).write(to: plistURL)

        let t0 = Date(timeIntervalSince1970: 1_800_000_000)
        let kicked = StatusBarController.kickEarsDaemonAfterAccessibilityGrant(
            launchAgentsDir: tmpDir,
            uid: 501,
            cooldownSeconds: 3.0,
            now: t0,
            runner: { exe, args in invocations.append((exe, args)) }
        )
        XCTAssertTrue(kicked)
        XCTAssertEqual(invocations.count, 1)
        XCTAssertEqual(invocations[0].0, "/bin/launchctl")
        XCTAssertEqual(invocations[0].1, ["kickstart", "-k", "gui/501/com.wholebodycompute.ears"])

        // Cooldown suppresses duplicate back-to-back kicks from FirstRun + StatusBar timers
        let deduped = StatusBarController.kickEarsDaemonAfterAccessibilityGrant(
            launchAgentsDir: tmpDir,
            uid: 501,
            cooldownSeconds: 3.0,
            now: t0.addingTimeInterval(1.0),
            runner: { exe, args in invocations.append((exe, args)) }
        )
        XCTAssertFalse(deduped)
        XCTAssertEqual(invocations.count, 1)
    }

    func testFovealEngineStrictZeroCursorDefaultBlocksWithoutOptIn() {
        let origAllow = getenv("WBC_ALLOW_PHYSICAL_CURSOR").map { String(cString: $0) }
        unsetenv("WBC_ALLOW_PHYSICAL_CURSOR")
        defer {
            if let origAllow {
                setenv("WBC_ALLOW_PHYSICAL_CURSOR", origAllow, 1)
            } else {
                unsetenv("WBC_ALLOW_PHYSICAL_CURSOR")
            }
        }

        let emptyAXSnap = FovealSnapshotRecord(
            appName: "CanvasApp",
            bundleID: "com.example.canvas",
            pid: 99999,
            windowTitle: "Canvas",
            windowBBox: (0, 0, 1440, 900),
            focusedElement: nil,
            interactiveElements: [],
            timestamp: Date().timeIntervalSince1970,
            latencyMs: 1.0,
            headlessRoute: "",
            filterQuery: nil
        )

        // Default (no WBC_ALLOW_PHYSICAL_CURSOR): blocked even with allowFocusSteal=true & empty AX
        let (canDefault, guardDefault) = FovealEngine.canUseGlobalCursor(
            snapshot: emptyAXSnap,
            pid: 99999,
            allowFocusSteal: true,
            noCursor: false
        )
        XCTAssertFalse(canDefault)
        XCTAssertEqual(guardDefault["physical_cursor_opt_in"] as? Bool, false)

        // With WBC_ALLOW_PHYSICAL_CURSOR=1, still blocked if noCursor=true or allowFocusSteal=false or backgrounded
        setenv("WBC_ALLOW_PHYSICAL_CURSOR", "1", 1)
        let (canNoCursor, _) = FovealEngine.canUseGlobalCursor(
            snapshot: emptyAXSnap,
            pid: 99999,
            allowFocusSteal: true,
            noCursor: true
        )
        XCTAssertFalse(canNoCursor)

        let (canNoSteal, _) = FovealEngine.canUseGlobalCursor(
            snapshot: emptyAXSnap,
            pid: 99999,
            allowFocusSteal: false,
            noCursor: false
        )
        XCTAssertFalse(canNoSteal)

        let (canBackgrounded, guardBg) = FovealEngine.canUseGlobalCursor(
            snapshot: emptyAXSnap,
            pid: 99999,
            allowFocusSteal: true,
            noCursor: false
        )
        XCTAssertFalse(canBackgrounded)
        XCTAssertEqual(guardBg["physical_cursor_opt_in"] as? Bool, true)
    }

    func testDoubleEscapePanicReflexTripsKillSwitch() {
        let ks = KillSwitch(initiallyPaused: false, initiallyEarsPaused: false)
        ks.setEarsPaused(false, persist: false)
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)

        // Single Esc does not trip
        XCTAssertFalse(ks.handleEscapeKeyPress(at: t0, isRepeat: false, persist: false))
        XCTAssertFalse(ks.isPaused)
        XCTAssertFalse(ks.isEarsPaused)

        // Key-repeat Esc does not trip
        XCTAssertFalse(ks.handleEscapeKeyPress(at: t0.addingTimeInterval(0.05), isRepeat: true, persist: false))
        XCTAssertFalse(ks.isPaused)

        // Slow second Esc (> 0.45s) resets window instead of tripping
        XCTAssertFalse(ks.handleEscapeKeyPress(at: t0.addingTimeInterval(0.8), isRepeat: false, persist: false))
        XCTAssertFalse(ks.isPaused)

        // Rapid double Esc (<= 0.45s) trips KillSwitch for both Eyes/Hands and Ears
        XCTAssertTrue(ks.handleEscapeKeyPress(at: t0.addingTimeInterval(1.0), isRepeat: false, persist: false))
        XCTAssertTrue(ks.isPaused)
        XCTAssertTrue(ks.isEarsPaused)
        XCTAssertEqual(ks.snapshot().lastCallerSummary, "Double-Esc Panic Reflex")
    }
}
