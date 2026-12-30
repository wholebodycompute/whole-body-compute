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

    func testKillSwitchPauseReasonForensicsAndTransitionLog() throws {
        let ks = KillSwitch(initiallyPaused: false, initiallyEarsPaused: false)
        ks.setEarsPaused(false, persist: false)
        XCTAssertNil(ks.snapshot().pauseReason)
        XCTAssertNil(ks.snapshot().pausedAt)

        // Menu-bar pause sets pauseReason + pausedAt and survives subsequent recordBlocked() calls
        _ = ks.toggle(reason: "menu_bar_toggle_eyes")
        XCTAssertTrue(ks.isPaused)
        XCTAssertEqual(ks.snapshot().pauseReason, "menu_bar_toggle_eyes")
        XCTAssertNotNil(ks.snapshot().pausedAt)

        ks.recordBlocked(callerSummary: "python3.12 (PID 12345)")
        XCTAssertEqual(ks.snapshot().lastCallerSummary, "python3.12 (PID 12345)")
        XCTAssertEqual(ks.snapshot().pauseReason, "menu_bar_toggle_eyes")

        let errPayload = FovealEngine.killSwitchErrorPayload(killSwitch: ks)
        XCTAssertEqual(errPayload["pause_reason"] as? String, "menu_bar_toggle_eyes")
        XCTAssertTrue((errPayload["error"] as? String)?.contains("menu_bar_toggle_eyes") == true)

        // Resuming clears pauseReason and pausedAt
        _ = ks.toggle(reason: "menu_bar_toggle_eyes")
        XCTAssertFalse(ks.isPaused)
        XCTAssertNil(ks.snapshot().pauseReason)
        XCTAssertNil(ks.snapshot().pausedAt)

        // Persistent transition log appends cleanly to explicit path
        let tmpDir = URL(fileURLWithPath: "/tmp/wbc_ks_log_\(UUID().uuidString.prefix(8))", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let logPath = tmpDir.appendingPathComponent("logs/kill_switch.log").path
        KillSwitch.appendTransitionLog(
            "menu_bar_toggle_all",
            eyesPaused: true,
            earsPaused: true,
            persisted: true,
            logPath: logPath
        )
        let logContent = try String(contentsOfFile: logPath, encoding: .utf8)
        XCTAssertTrue(logContent.contains("KillSwitch transition (menu_bar_toggle_all): eyes_paused=true ears_paused=true persisted=true"))
    }

    func testPassiveReadClassificationAndKillSwitchConcurrencyPressure() {
        // Any read-only request with zero actuation keys is passive (with or without explicit "passive": true),
        // while any actuation key or submit=true is non-passive.
        XCTAssertTrue(SocketServer.isPassiveReadRequest(["app_name": "Antigravity", "max_elements": 14, "passive": true]))
        XCTAssertTrue(SocketServer.isPassiveReadRequest(["app_name": "Antigravity", "max_elements": 14]))
        XCTAssertFalse(SocketServer.isPassiveReadRequest(["app_name": "Antigravity", "click_label": "Send", "passive": true]))
        XCTAssertFalse(SocketServer.isPassiveReadRequest(["app_name": "Antigravity", "submit": true, "passive": true]))
        XCTAssertFalse(SocketServer.isPassiveReadRequest(["app_name": "Antigravity", "type_text": "hi", "passive": true]))

        // Multi-threaded pressure test: 8 concurrent queues hammering KillSwitch
        let stressKS = KillSwitch(initiallyPaused: false, initiallyEarsPaused: false)
        stressKS.setEarsPaused(false, persist: false)
        let group = DispatchGroup()
        let queue = DispatchQueue(label: "wbc.killswitch.pressure", attributes: .concurrent)
        for worker in 0..<8 {
            group.enter()
            queue.async {
                for _ in 0..<250 {
                    if worker % 2 == 0 {
                        stressKS.recordServed(callerSummary: "worker-\(worker)")
                    } else {
                        stressKS.recordBlocked(callerSummary: "blocked-\(worker)")
                        _ = stressKS.snapshot()
                    }
                }
                group.leave()
            }
        }
        XCTAssertEqual(group.wait(timeout: .now() + 10.0), .success)
        XCTAssertEqual(stressKS.snapshot().requestsServed, 4 * 250)
        XCTAssertEqual(stressKS.snapshot().requestsBlocked, 4 * 250)

        // StatusBar menu-bar defaults & compact icon invariants
        MainActor.assumeIsolated {
            XCTAssertGreaterThanOrEqual(StatusBarController.defaultPreferredMenuBarPosition, 200.0)
            XCTAssertEqual(StatusBarController.makeMenuBarIcon(paused: true).size, NSSize(width: 18, height: 18))
            XCTAssertEqual(StatusBarController.makeMenuBarIcon(paused: false).size, NSSize(width: 18, height: 18))
        }
    }

    func testUnlinkedExecutableSelfHealDetection() throws {
        let currentPath = StatusBarController.currentProcessExecutablePath()
        XCTAssertNotNil(currentPath)
        XCTAssertFalse(currentPath?.isEmpty ?? true)

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("wbc-unlinked-test-\(UUID().uuidString)", isDirectory: true)
        let appURL = tmpDir.appendingPathComponent("Whole Body Compute.app", isDirectory: true)
        let macOSDir = appURL.appendingPathComponent("Contents/MacOS", isDirectory: true)
        let execURL = macOSDir.appendingPathComponent("WholeBodyCompute")
        try FileManager.default.createDirectory(at: macOSDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: execURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: execURL.path)

        // Linked process does not self-heal
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: execURL.path,
                bundleURL: appURL,
                executableURL: execURL,
                environment: [:],
                headlessMode: false
            )
        )

        // Unlinked process with fresh replacement binary on disk triggers self-heal
        XCTAssertTrue(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: appURL,
                executableURL: execURL,
                environment: [:],
                headlessMode: false
            )
        )

        // Headless or test mode never self-heals
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: appURL,
                executableURL: execURL,
                environment: ["WBC_TESTING": "1"],
                headlessMode: false
            )
        )
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: appURL,
                executableURL: execURL,
                environment: [:],
                headlessMode: true
            )
        )

        // Non-.app CLI binary never self-heals
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: tmpDir,
                executableURL: execURL,
                environment: [:],
                headlessMode: false
            )
        )

        // Deleted app (e.g. dragged to Trash) does not self-heal
        try FileManager.default.removeItem(at: execURL)
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: appURL,
                executableURL: execURL,
                environment: [:],
                headlessMode: false
            )
        )
    }

    func testUserDefaultsMenuBarPositionRespectsManualDragAndCompactIcons() {
        let suiteName = "com.wholebodycompute.tests.menubar.\(UUID().uuidString)"
        guard let defaults = UserDefaults(suiteName: suiteName) else {
            XCTFail("Failed to create isolated UserDefaults suite")
            return
        }
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let posKey = "NSStatusItem Preferred Position \(StatusBarController.statusItemAutosaveName)"
        let visKey = "NSStatusItem Visible \(StatusBarController.statusItemAutosaveName)"
        let registered: [String: Any] = [
            posKey: StatusBarController.defaultPreferredMenuBarPosition,
            visKey: true,
        ]

        // Fresh install defaults to 360.0 and visible=true
        defaults.register(defaults: registered)
        XCTAssertEqual(defaults.double(forKey: posKey), 360.0, accuracy: 0.001)
        XCTAssertTrue(defaults.bool(forKey: visKey))

        // Manual Command-drag persists user position and is never clobbered by re-registering defaults
        defaults.set(512.5, forKey: posKey)
        defaults.register(defaults: registered)
        XCTAssertEqual(defaults.double(forKey: posKey), 512.5, accuracy: 0.001)

        // All icon states (active, paused, unread FinOps pulse / needsAttention) remain 18x18 template icons
        MainActor.assumeIsolated {
            for (paused, attention) in [(false, false), (false, true), (true, false), (true, true)] {
                let img = StatusBarController.makeMenuBarIcon(paused: paused, needsAttention: attention)
                XCTAssertEqual(img.size, NSSize(width: 18, height: 18))
                XCTAssertTrue(img.isTemplate)
            }
        }
    }

    func testUnlinkedExecutableSelfHealSymlinkAndEnvGuardEdgeCases() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("wbc-selfheal-edge-\(UUID().uuidString)", isDirectory: true)
        let realAppURL = tmpDir.appendingPathComponent("Real.app", isDirectory: true)
        let macOSDir = realAppURL.appendingPathComponent("Contents/MacOS", isDirectory: true)
        let realExecURL = macOSDir.appendingPathComponent("WholeBodyCompute")
        try FileManager.default.createDirectory(at: macOSDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: realExecURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: realExecURL.path)

        // Symlinked .app bundle
        let symAppURL = tmpDir.appendingPathComponent("Symlink.app", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: symAppURL, withDestinationURL: realAppURL)
        let symExecURL = symAppURL.appendingPathComponent("Contents/MacOS/WholeBodyCompute")

        // Running normally via symlink: proc_pidpath returns resolved real path -> no self-heal
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: realExecURL.path,
                bundleURL: symAppURL,
                executableURL: symExecURL,
                environment: [:],
                headlessMode: false
            )
        )

        // Unlinked behind symlink with fresh executable present -> triggers self-heal
        XCTAssertTrue(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: symAppURL,
                executableURL: symExecURL,
                environment: [:],
                headlessMode: false
            )
        )

        // Empty procPath behaves identically to nil
        XCTAssertTrue(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: "",
                bundleURL: symAppURL,
                executableURL: symExecURL,
                environment: [:],
                headlessMode: false
            )
        )

        // Additional headless env guards
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: symAppURL,
                executableURL: symExecURL,
                environment: ["WBC_HEADLESS": "1"],
                headlessMode: false
            )
        )
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: symAppURL,
                executableURL: symExecURL,
                environment: ["WBC_EYES_HEADLESS": "1"],
                headlessMode: false
            )
        )

        // Nil executableURL never self-heals
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: symAppURL,
                executableURL: nil,
                environment: [:],
                headlessMode: false
            )
        )

        // Non-executable replacement binary does not trigger self-heal
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: realExecURL.path)
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: symAppURL,
                executableURL: symExecURL,
                environment: [:],
                headlessMode: false
            )
        )

        // Dangling symlink (real bundle deleted) does not trigger self-heal
        try FileManager.default.removeItem(at: realAppURL)
        XCTAssertFalse(
            StatusBarController.shouldSelfHealUnlinkedExecutable(
                procPath: nil,
                bundleURL: symAppURL,
                executableURL: symExecURL,
                environment: [:],
                headlessMode: false
            )
        )
    }

    private func sendRawUnixLine(socketPath: String, data: Data, expectResponse: Bool = true) throws -> [String: Any]? {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        defer { close(fd) }

        var noSigPipe: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
        var tv = timeval(tv_sec: 3, tv_usec: 0)
        _ = setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathUTF8 = socketPath.utf8CString
        withUnsafeMutablePointer(to: &addr.sun_path) { sunPtr in
            let rawPtr = UnsafeMutableRawPointer(sunPtr).assumingMemoryBound(to: CChar.self)
            pathUTF8.withUnsafeBufferPointer { src in
                _ = memcpy(rawPtr, src.baseAddress!, src.count)
            }
        }
        let rc = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                connect(fd, saPtr, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard rc == 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }

        if !data.isEmpty {
            data.withUnsafeBytes { rawBuf in
                guard let base = rawBuf.baseAddress else { return }
                var sent = 0
                while sent < rawBuf.count {
                    let n = write(fd, base.advanced(by: sent), rawBuf.count - sent)
                    if n <= 0 { break }
                    sent += n
                }
            }
        }

        guard expectResponse else { return nil }
        var resp = Data()
        var chunk = [UInt8](repeating: 0, count: 4096)
        while true {
            let n = read(fd, &chunk, chunk.count)
            if n <= 0 { break }
            resp.append(chunk, count: n)
            if chunk[0..<n].contains(0x0A) { break }
        }
        guard !resp.isEmpty else { return nil }
        return try JSONSerialization.jsonObject(with: resp) as? [String: Any]
    }

    private func signSocketRequest(_ req: [String: Any], authenticator: CallerAuthenticator) -> Data {
        var mutable = req
        let myPid = getpid()
        let tsStr = String(format: "%.3f", Date().timeIntervalSince1970)
        let nonce = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let opBind = CallerAuthenticator.computeOpBind(request: mutable)
        let mac = authenticator.sign(pid: myPid, timestamp: tsStr, nonce: nonce, opBind: opBind)
        mutable["_auth"] = [
            "v": 1,
            "pid": Int(myPid),
            "ts": tsStr,
            "nonce": nonce,
            "op_bind": opBind,
            "hmac": mac,
        ]
        var bytes = (try? JSONSerialization.data(withJSONObject: mutable, options: [])) ?? Data()
        bytes.append(0x0A)
        return bytes
    }

    func testSocketServerStatusExposesPauseReasonAcrossBlockedRequests() throws {
        let shortID = String(UUID().uuidString.prefix(8))
        let tmpDir = URL(fileURLWithPath: "/tmp/wbc_ks_\(shortID)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let sockPath = tmpDir.appendingPathComponent("foveal.sock").path
        let ks = KillSwitch(initiallyPaused: false, initiallyEarsPaused: false)
        let server = try SocketServer(socketPath: sockPath, killSwitch: ks, headlessTestMode: true)
        try server.start()
        defer { server.stop() }

        let initialStatus = try sendRawUnixLine(
            socketPath: sockPath,
            data: signSocketRequest(["op": "status"], authenticator: server.authenticator)
        )
        XCTAssertEqual(initialStatus?["paused"] as? Bool, false)
        XCTAssertEqual(initialStatus?["pause_reason"] as? String, "")

        _ = ks.setPaused(true, reason: "menu_bar_toggle_eyes")
        let blockedResp = try sendRawUnixLine(
            socketPath: sockPath,
            data: signSocketRequest(["app_name": "Antigravity", "max_elements": 8], authenticator: server.authenticator)
        )
        XCTAssertEqual(blockedResp?["kill_switch"] as? Bool, true)
        XCTAssertEqual(blockedResp?["pause_reason"] as? String, "menu_bar_toggle_eyes")

        let pausedStatus = try sendRawUnixLine(
            socketPath: sockPath,
            data: signSocketRequest(["op": "status"], authenticator: server.authenticator)
        )
        XCTAssertEqual(pausedStatus?["paused"] as? Bool, true)
        XCTAssertEqual(pausedStatus?["pause_reason"] as? String, "menu_bar_toggle_eyes")

        _ = ks.setPaused(false, reason: "menu_bar_toggle_eyes")
        let resumedStatus = try sendRawUnixLine(
            socketPath: sockPath,
            data: signSocketRequest(["op": "status"], authenticator: server.authenticator)
        )
        XCTAssertEqual(resumedStatus?["paused"] as? Bool, false)
        XCTAssertEqual(resumedStatus?["pause_reason"] as? String, "")
    }

    func testSocketServerConcurrentAdversarialHammerAndSIGPIPEImmunity() throws {
        signal(SIGPIPE, SIG_IGN)
        let shortID = String(UUID().uuidString.prefix(8))
        let tmpDir = URL(fileURLWithPath: "/tmp/wbc_ham_\(shortID)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let sockPath = tmpDir.appendingPathComponent("foveal.sock").path
        let ks = KillSwitch(initiallyPaused: false, initiallyEarsPaused: false)
        ks.setEarsPaused(false, persist: false)
        let server = try SocketServer(socketPath: sockPath, killSwitch: ks, headlessTestMode: true)
        try server.start()
        defer { server.stop() }

        let group = DispatchGroup()
        let queue = DispatchQueue(label: "wbc.socket.hammer", attributes: .concurrent)
        let lock = NSLock()
        var validCount = 0
        var hmacRejectedCount = 0
        var oversizeRejectedCount = 0
        var truncRejectedCount = 0
        var unexpectedErrors: [String] = []

        // 16 valid concurrent status requests
        for _ in 0..<16 {
            group.enter()
            queue.async {
                defer { group.leave() }
                do {
                    let payload = self.signSocketRequest(["op": "status"], authenticator: server.authenticator)
                    if let resp = try self.sendRawUnixLine(socketPath: sockPath, data: payload),
                       (resp["status"] as? String) == "ok",
                       (resp["pong"] as? Bool) == true,
                       let ver = resp["version"] as? String, !ver.isEmpty
                    {
                        lock.lock(); validCount += 1; lock.unlock()
                    } else {
                        lock.lock(); unexpectedErrors.append("bad valid status response"); lock.unlock()
                    }
                } catch {
                    lock.lock(); unexpectedErrors.append("valid status err: \(error)"); lock.unlock()
                }
            }
        }

        // 8 invalid HMAC requests
        for _ in 0..<8 {
            group.enter()
            queue.async {
                defer { group.leave() }
                let bad = Data("{\"op\":\"status\",\"_auth\":{\"v\":1,\"pid\":\(getpid()),\"ts\":\"\(Date().timeIntervalSince1970)\",\"nonce\":\"00112233445566778899aabbccddeeff\",\"op_bind\":\"bad\",\"hmac\":\"00\"}}\n".utf8)
                if let resp = try? self.sendRawUnixLine(socketPath: sockPath, data: bad),
                   (resp["auth_failed"] as? Bool) == true
                {
                    lock.lock(); hmacRejectedCount += 1; lock.unlock()
                }
            }
        }

        // 4 oversized payloads (> 64 KiB without newline)
        for _ in 0..<4 {
            group.enter()
            queue.async {
                defer { group.leave() }
                let big = Data(("{\"op\":\"status\",\"pad\":\"" + String(repeating: "A", count: 70_000)).utf8)
                if let resp = try? self.sendRawUnixLine(socketPath: sockPath, data: big),
                   let err = resp["error"] as? String, err.contains("64 KiB")
                {
                    lock.lock(); oversizeRejectedCount += 1; lock.unlock()
                }
            }
        }

        // 4 truncated JSON payloads
        for _ in 0..<4 {
            group.enter()
            queue.async {
                defer { group.leave() }
                let bad = Data("{\"op\":\"status\",\"broken\":\n".utf8)
                if let resp = try? self.sendRawUnixLine(socketPath: sockPath, data: bad),
                   let err = resp["error"] as? String, err.contains("Invalid JSON")
                {
                    lock.lock(); truncRejectedCount += 1; lock.unlock()
                }
            }
        }

        // 12 rapid connect/disconnect clients for SIGPIPE immunity
        for i in 0..<12 {
            group.enter()
            queue.async {
                defer { group.leave() }
                let data = (i % 2 == 0) ? Data() : Data("{\"op\":\"status\"}\n".utf8)
                _ = try? self.sendRawUnixLine(socketPath: sockPath, data: data, expectResponse: false)
            }
        }

        XCTAssertEqual(group.wait(timeout: .now() + 15.0), .success)
        XCTAssertTrue(unexpectedErrors.isEmpty, "Unexpected errors: \(unexpectedErrors)")
        XCTAssertEqual(validCount, 16)
        XCTAssertEqual(hmacRejectedCount, 8)
        XCTAssertEqual(oversizeRejectedCount, 4)
        XCTAssertEqual(truncRejectedCount, 4)
        XCTAssertGreaterThanOrEqual(ks.snapshot().requestsBlocked, 8)

        // Post-hammer health check
        let finalResp = try sendRawUnixLine(
            socketPath: sockPath,
            data: signSocketRequest(["op": "status"], authenticator: server.authenticator)
        )
        XCTAssertEqual(finalResp?["status"] as? String, "ok")
        XCTAssertEqual(finalResp?["paused"] as? Bool, false)
        XCTAssertEqual(finalResp?["ears_paused"] as? Bool, false)
    }

    func testSocketServerNoHeadOfLineBlockingAndInodeSafeStop() throws {
        let shortID = String(UUID().uuidString.prefix(8))
        let tmpDir = URL(fileURLWithPath: "/tmp/wbc_hol_\(shortID)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let sockPath = tmpDir.appendingPathComponent("foveal.sock").path
        let ks = KillSwitch(initiallyPaused: false, initiallyEarsPaused: false)
        ks.setEarsPaused(false, persist: false)
        let server1 = try SocketServer(socketPath: sockPath, killSwitch: ks, headlessTestMode: true)
        try server1.start()

        // 1. Connect a slow client that sends partial bytes without '\n' and holds open for 0.6s
        let slowReady = DispatchSemaphore(value: 0)
        let slowDone = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .userInitiated).async {
            let fd = socket(AF_UNIX, SOCK_STREAM, 0)
            guard fd >= 0 else {
                slowReady.signal()
                slowDone.signal()
                return
            }
            defer {
                close(fd)
                slowDone.signal()
            }
            var addr = sockaddr_un()
            addr.sun_family = sa_family_t(AF_UNIX)
            let pathUTF8 = sockPath.utf8CString
            withUnsafeMutablePointer(to: &addr.sun_path) { sunPtr in
                let rawPtr = UnsafeMutableRawPointer(sunPtr).assumingMemoryBound(to: CChar.self)
                pathUTF8.withUnsafeBufferPointer { src in
                    _ = memcpy(rawPtr, src.baseAddress!, src.count)
                }
            }
            let rc = withUnsafePointer(to: &addr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                    connect(fd, saPtr, socklen_t(MemoryLayout<sockaddr_un>.size))
                }
            }
            if rc == 0 {
                let partial = Data("{\"op\":".utf8)
                partial.withUnsafeBytes { rawBuf in
                    if let base = rawBuf.baseAddress {
                        _ = write(fd, base, rawBuf.count)
                    }
                }
            }
            slowReady.signal()
            Thread.sleep(forTimeInterval: 0.6)
        }

        XCTAssertEqual(slowReady.wait(timeout: .now() + 2.0), .success)
        Thread.sleep(forTimeInterval: 0.05)

        // Concurrent valid status request must complete immediately (< 0.25s), NOT stall behind slow client
        let tStart = Date()
        let resp = try sendRawUnixLine(
            socketPath: sockPath,
            data: signSocketRequest(["op": "status"], authenticator: server1.authenticator)
        )
        let elapsed = Date().timeIntervalSince(tStart)
        XCTAssertEqual(resp?["status"] as? String, "ok")
        XCTAssertLessThan(elapsed, 0.25, "Status request suffered head-of-line blocking (\(elapsed)s)")
        _ = slowDone.wait(timeout: .now() + 2.0)

        // 2. Inode-safe stop(): if a replacement server rebinds socketPath, stopping the older server
        // must NOT unlink the replacement server's socket or token file.
        let server2 = try SocketServer(socketPath: sockPath, killSwitch: ks, headlessTestMode: true)
        try server2.start()
        defer { server2.stop() }

        server1.stop()
        XCTAssertTrue(FileManager.default.fileExists(atPath: sockPath), "Older server.stop() unlinked newer socket")
        XCTAssertTrue(FileManager.default.fileExists(atPath: server2.authenticator.tokenPath), "Older server.stop() deleted newer token")

        let resp2 = try sendRawUnixLine(
            socketPath: sockPath,
            data: signSocketRequest(["op": "status"], authenticator: server2.authenticator)
        )
        XCTAssertEqual(resp2?["status"] as? String, "ok")
    }

    func testFovealOpBindSyncCodeSignDefaultAndSocketLstatHardening() throws {
        // 1. op_bind includes click_label, type_into, and double_click
        let bindStr = CallerAuthenticator.computeOpBind(request: [
            "op": "actuate",
            "app_name": "Notes",
            "pid": 4242,
            "click_label": "Send",
            "type_into": ["e1", "hello"],
            "double_click": "e2",
        ])
        XCTAssertTrue(bindStr.contains("click_label=Send"))
        XCTAssertTrue(bindStr.contains("double_click=e2"))
        XCTAssertTrue(bindStr.contains("type_into="))
        XCTAssertTrue(SocketServer.isPassiveReadRequest(["app_name": "Notes", "submit": false]))

        // 2. Allowlist non-empty defaults requireCodeSign = true unless WBC_EYES_REQUIRE_CODESIGN=0
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("wbc-sec08-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let authWithTeam = try CallerAuthenticator(
            socketPath: tmpDir.appendingPathComponent("team.sock").path,
            explicitSecretBytes: Data(repeating: 0x11, count: 32),
            allowedTeamIDs: ["TEAM123456"]
        )
        XCTAssertTrue(authWithTeam.requireCodeSign)

        let origReqCS = getenv("WBC_EYES_REQUIRE_CODESIGN").map { String(cString: $0) }
        setenv("WBC_EYES_REQUIRE_CODESIGN", "0", 1)
        defer {
            if let origReqCS {
                setenv("WBC_EYES_REQUIRE_CODESIGN", origReqCS, 1)
            } else {
                unsetenv("WBC_EYES_REQUIRE_CODESIGN")
            }
        }
        let authOptOut = try CallerAuthenticator(
            socketPath: tmpDir.appendingPathComponent("optout.sock").path,
            explicitSecretBytes: Data(repeating: 0x22, count: 32),
            allowedTeamIDs: ["TEAM123456"]
        )
        XCTAssertFalse(authOptOut.requireCodeSign)

        // 3. SocketServer.start() rejects symlinked parent directory & non-socket existing path
        let realParent = tmpDir.appendingPathComponent("real_dir", isDirectory: true)
        try FileManager.default.createDirectory(at: realParent, withIntermediateDirectories: true)
        let symParent = tmpDir.appendingPathComponent("sym_dir", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: symParent, withDestinationURL: realParent)

        let symSockServer = try SocketServer(
            socketPath: symParent.appendingPathComponent("foveal.sock").path,
            killSwitch: KillSwitch(initiallyPaused: false, initiallyEarsPaused: false),
            headlessTestMode: true
        )
        XCTAssertThrowsError(try symSockServer.start())

        let regFileSockPath = realParent.appendingPathComponent("not_a_socket.sock").path
        FileManager.default.createFile(atPath: regFileSockPath, contents: Data("trap".utf8))
        let trapServer = try SocketServer(
            socketPath: regFileSockPath,
            killSwitch: KillSwitch(initiallyPaused: false, initiallyEarsPaused: false),
            headlessTestMode: true
        )
        XCTAssertThrowsError(try trapServer.start())
        XCTAssertTrue(FileManager.default.fileExists(atPath: regFileSockPath))
    }
}
