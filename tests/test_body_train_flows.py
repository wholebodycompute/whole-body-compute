"""Headless unit and CLI integration tests for `body train` v1 (`compile`, `run`, `list`, `--heal-capsule`)."""

from __future__ import annotations

import ast
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from whole_body_compute.cli import main as cli_main
from whole_body_compute.train_flows import (
    SSHControlMasterTarget,
    TrainLicenseGateError,
    _default_secret_paste_fn,
    compile_trace,
    export_flow_python,
    list_flows,
    load_flow,
    load_train_flow_ledger,
    record_train_flow_usage,
    render_flow_python,
    render_templates,
    resolve_flow_path,
    run_flow,
    save_flow,
    slugify_flow_name,
    validate_ssh_host,
)

if TYPE_CHECKING:
    from typing_extensions import Self


@pytest.fixture(autouse=True)
def _isolate_train_flow_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep all unit tests isolated from the host's ~/.whole_body_compute/train_flow_ledger.json."""
    monkeypatch.setenv("WBC_TRAIN_LEDGER_PATH", str(tmp_path / "_isolated_train_ledger.json"))


class _StaticTierLicenseManager:
    def __init__(self, tier: str) -> None:
        self._tier = tier

    def get_active_tier(self) -> str:
        return self._tier

EMAIL_OTP_FLOW: dict[str, Any] = {
    "name": "email-otp",
    "app": "WholeBodyCompute",
    "steps": [
        {"op": "assert_visible", "text": "Email sign-in links this Mac's anonymous usage cohort"},
        {"op": "click_label", "label": "Use license key", "role": "AXButton"},
        {"op": "assert_hidden", "text": "Email sign-in links this Mac's anonymous usage cohort"},
        {"op": "click_label", "label": "Use email", "role": "AXButton"},
        {"op": "hotkey", "key": "tab"},
        {
            "op": "chain",
            "value": "hotkey:cmd+a,hotkey:backspace,paste:uat-trial@wholebodycompute.test",
        },
        {"op": "click_label", "label": "Send Code", "role": "AXButton"},
        {
            "op": "http_get",
            "url": "{{base_url}}/mock-inbox?email=uat-trial@wholebodycompute.test",
            "capture": {"otp_code": "code"},
        },
        {"op": "wait_for", "role": "AXButton", "text": "Verify"},
        {"op": "hotkey", "key": "tab"},
        {"op": "chain", "value": "hotkey:cmd+a,hotkey:backspace,paste:{{otp_code}}"},
        {"op": "click_label", "label": "Verify", "role": "AXButton"},
        {"op": "assert_visible", "text": "No active Pro/Team license found"},
    ],
}


class TestSlugAndTemplates:
    def test_slugify_and_resolve(self, tmp_path: Path):
        assert slugify_flow_name("Email OTP!") == "email-otp"
        assert slugify_flow_name("  My_Flow 2 ") == "my_flow-2"
        with pytest.raises(ValueError):
            slugify_flow_name("   ")
        with pytest.raises(ValueError):
            slugify_flow_name("../escape")

        resolved = resolve_flow_path("Email OTP", flows_dir=tmp_path)
        assert resolved == tmp_path / "email-otp.json"

        explicit = tmp_path / "custom.json"
        assert resolve_flow_path(str(explicit), flows_dir=tmp_path) == explicit

    def test_render_templates_preserves_unresolved(self):
        step = {
            "op": "http_get",
            "url": "{{base_url}}/inbox?user={{email}}&keep={{missing}}",
            "nested": ["{{email}}"],
        }
        rendered = render_templates(step, {"base_url": "http://127.0.0.1:9000", "email": "a@b.test"})
        assert rendered["url"] == "http://127.0.0.1:9000/inbox?user=a@b.test&keep={{missing}}"
        assert rendered["nested"] == ["a@b.test"]


class TestCompileTrace:
    def test_compile_plain_text_shell_log(self, tmp_path: Path):
        log = tmp_path / "run.log"
        log.write_text(
            "# Agent discovery log\n"
            "$ body eyes --app WholeBodyCompute --json\n"
            "body hands --app WholeBodyCompute --click-label 'Use license key' --role AXButton && "
            "body hands --app WholeBodyCompute --hotkey tab\n"
            "body hands --app WholeBodyCompute --chain 'hotkey:cmd+a,paste:hi@test.com'; "
            "curl -s http://127.0.0.1:8765/mock-inbox?email=hi@test.com\n"
            "body hands --app WholeBodyCompute --click el_42\n"
            "body hands --app WholeBodyCompute --paste 'hello' --type 'world'\n",
            encoding="utf-8",
        )
        flows_dir = tmp_path / "flows"
        receipt = compile_trace(log, name="Email OTP", flows_dir=flows_dir)

        assert receipt["ok"] is True
        assert receipt["name"] == "email-otp"
        assert receipt["app"] == "WholeBodyCompute"
        assert receipt["steps_count"] == 7
        assert Path(receipt["output_path"]).is_file()

        flow = load_flow(Path(receipt["output_path"]))
        assert flow["vars"]["base_url"] == "http://127.0.0.1:8765"
        assert flow["steps"] == [
            {"op": "click_label", "label": "Use license key", "role": "AXButton"},
            {"op": "hotkey", "key": "tab"},
            {"op": "chain", "value": "hotkey:cmd+a,paste:hi@test.com"},
            {"op": "http_get", "url": "{{base_url}}/mock-inbox?email=hi@test.com"},
            {"op": "click_id", "id": "el_42"},
            {"op": "paste", "text": "hello"},
            {"op": "type", "text": "world"},
        ]

    def test_compile_jsonl_agent_transcript(self, tmp_path: Path):
        transcript = tmp_path / "transcript.jsonl"
        rows = [
            {"type": "tool_use", "input": {"CommandLine": "body eyes --app Notes --max-elements 40 --json"}},
            {
                "type": "tool_use",
                "input": {"command": 'uv run body hands --app Notes --click-label "New Note" --role AXButton'},
            },
            {"type": "tool_use", "input": {"cmd": "body hands --app Notes --paste 'Meeting notes'"}},
            {"type": "text", "content": "Checking inbox: curl http://localhost:4321/api/code"},
        ]
        transcript.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        out_path = tmp_path / "notes_flow.json"
        receipt = compile_trace(transcript, name="notes-capture", out_path=out_path)
        assert receipt["ok"] is True
        assert receipt["app"] == "Notes"
        assert receipt["steps_count"] == 3
        assert receipt["ops_summary"] == {"click_label": 1, "paste": 1, "http_get": 1}

        flow = load_flow(out_path)
        assert flow["vars"] == {"base_url": "http://localhost:4321"}
        assert flow["steps"][0] == {"op": "click_label", "label": "New Note", "role": "AXButton"}
        assert flow["steps"][1] == {"op": "paste", "text": "Meeting notes"}
        assert flow["steps"][2] == {"op": "http_get", "url": "{{base_url}}/api/code"}

    def test_compile_pal_workflow_yaml(self, tmp_path: Path):
        wf_yaml = tmp_path / "export_csv.yaml"
        wf_yaml.write_text(
            "name: Export CSV\n"
            "steps:\n"
            "  - action: switch_app\n"
            "    app: Numbers\n"
            "  - action: click\n"
            "    element:\n"
            "      title: Export To\n"
            "      role: AXMenuItem\n"
            "  - action: hotkey\n"
            "    key: cmd+s\n"
            "  - action: paste\n"
            "    text: report-2026.csv\n"
            "  - action: type\n"
            "    text: final\n",
            encoding="utf-8",
        )
        receipt = compile_trace(wf_yaml, name="export-csv", flows_dir=tmp_path / "flows")
        assert receipt["ok"] is True
        assert receipt["app"] == "Numbers"
        assert receipt["flow"]["steps"] == [
            {"op": "click_label", "label": "Export To", "role": "AXMenuItem"},
            {"op": "hotkey", "key": "cmd+s"},
            {"op": "paste", "text": "report-2026.csv"},
            {"op": "type", "text": "final"},
        ]

    def test_compile_empty_raises(self, tmp_path: Path):
        empty = tmp_path / "empty.log"
        empty.write_text("echo hello world\n", encoding="utf-8")
        with pytest.raises(ValueError, match="No compilable steps"):
            compile_trace(empty, name="empty-flow", flows_dir=tmp_path / "flows")


class TestRunFlowAndHealCapsule:
    def test_run_full_13_step_email_otp_flow(self, tmp_path: Path):
        flow_path = save_flow(EMAIL_OTP_FLOW, tmp_path / "email-otp.json")

        # Simulated UI state machine driven by hands_fn calls
        ui_state = {"mode": "email", "otp_sent": False, "verified": False}
        hands_calls: list[tuple[list[str], str, int | None]] = []
        http_calls: list[str] = []

        def fake_eyes(app: str, pid: int | None) -> list[dict[str, Any]]:
            assert app == "WholeBodyCompute"
            if ui_state["verified"]:
                return [{"id": "s1", "role": "AXStaticText", "title": "No active Pro/Team license found"}]
            if ui_state["otp_sent"]:
                return [
                    {"id": "b_ver", "role": "AXButton", "title": "Verify"},
                    {"id": "tf_otp", "role": "AXTextField", "label": "Code"},
                ]
            if ui_state["mode"] == "license":
                return [{"id": "b_email", "role": "AXButton", "title": "Use email"}]
            return [
                {
                    "id": "s_disc",
                    "role": "AXStaticText",
                    "value": "Email sign-in links this Mac's anonymous usage cohort",
                },
                {"id": "b_lic", "role": "AXButton", "title": "Use license key"},
                {"id": "b_send", "role": "AXButton", "title": "Send Code"},
            ]

        def fake_hands(args: list[str], app: str, pid: int | None) -> str:
            hands_calls.append((list(args), app, pid))
            if args[:2] == ["--click-label", "Use license key"]:
                ui_state["mode"] = "license"
            elif args[:2] == ["--click-label", "Use email"]:
                ui_state["mode"] = "email"
            elif args[:2] == ["--click-label", "Send Code"]:
                ui_state["otp_sent"] = True
            elif args[:2] == ["--click-label", "Verify"]:
                ui_state["verified"] = True
            return "ok"

        def fake_http_get(url: str, timeout: float) -> dict[str, Any]:
            http_calls.append(url)
            return {"code": "482913"}

        result = run_flow(
            str(flow_path),
            variables={"base_url": "http://127.0.0.1:8765"},
            eyes_fn=fake_eyes,
            hands_fn=fake_hands,
            http_get_fn=fake_http_get,
            sleep_fn=lambda _: None,
        )

        assert result["ok"] is True
        assert result["steps_total"] == 13
        assert result["steps_completed"] == 13
        assert result["llm_turns"] == 0
        assert result["total_tokens"] == 0
        assert result["total_cost_usd"] == 0.0
        assert result["captures"] == {"otp_code": "482913"}
        assert http_calls == ["http://127.0.0.1:8765/mock-inbox?email=uat-trial@wholebodycompute.test"]

        # Verify exact hands call sequence (8 actuation steps)
        assert [c[0] for c in hands_calls] == [
            ["--click-label", "Use license key", "--role", "AXButton", "--allow-focus-steal"],
            ["--click-label", "Use email", "--role", "AXButton", "--allow-focus-steal"],
            ["--hotkey", "tab", "--allow-focus-steal"],
            [
                "--chain",
                "hotkey:cmd+a,hotkey:backspace,paste:uat-trial@wholebodycompute.test",
                "--allow-focus-steal",
            ],
            ["--click-label", "Send Code", "--role", "AXButton", "--allow-focus-steal"],
            ["--hotkey", "tab", "--allow-focus-steal"],
            ["--chain", "hotkey:cmd+a,hotkey:backspace,paste:482913", "--allow-focus-steal"],
            ["--click-label", "Verify", "--role", "AXButton", "--allow-focus-steal"],
        ]

    def test_http_get_dotted_capture_and_unresolved_url_fails_cleanly(self, tmp_path: Path):
        flow_dotted = save_flow(
            {
                "name": "nested-capture",
                "app": "Demo",
                "steps": [
                    {
                        "op": "http_get",
                        "url": "{{base_url}}/inbox",
                        "capture": {"token": "payload.auth.code"},
                    },
                    {"op": "paste", "text": "{{token}}"},
                    {"op": "sleep", "seconds": 0.05},
                    {"op": "type", "text": "done"},
                    {"op": "click_id", "id": "btn_1"},
                ],
            },
            tmp_path / "nested.json",
        )
        seen_hands: list[list[str]] = []
        slept: list[float] = []
        res = run_flow(
            str(flow_dotted),
            variables={"base_url": "http://127.0.0.1:9999"},
            eyes_fn=lambda _a, _p: [],
            hands_fn=lambda args, _a, _p: (seen_hands.append(args), "ok")[1],
            http_get_fn=lambda _u, _t: {"payload": {"auth": {"code": "XYZ789"}}},
            sleep_fn=lambda s: slept.append(s),
        )
        assert res["ok"] is True
        assert res["captures"] == {"token": "XYZ789"}
        assert seen_hands == [
            ["--paste", "XYZ789", "--allow-focus-steal"],
            ["--type", "done", "--allow-focus-steal"],
            ["--click", "btn_1", "--allow-focus-steal"],
        ]
        assert slept == [0.05]

        # Missing base_url -> fails cleanly with unresolved template error
        res_missing = run_flow(
            str(flow_dotted),
            eyes_fn=lambda _a, _p: [],
            hands_fn=lambda _args, _a, _p: "ok",
            http_get_fn=lambda _u, _t: {},
            sleep_fn=lambda _: None,
        )
        assert res_missing["ok"] is False
        assert "Unresolved template variable(s)" in res_missing["failed_step"]["error"]
        assert "base_url" in res_missing["failed_step"]["error"]

    def test_heal_capsule_ranks_drifted_selector_first(self, tmp_path: Path):
        flow_path = save_flow(EMAIL_OTP_FLOW, tmp_path / "email-otp.json")

        live_elements = [
            {"id": "el_1", "role": "AXStaticText", "title": "Welcome", "value": ""},
            {"id": "el_2", "role": "AXButton", "title": "Cancel", "label": ""},
            {"id": "el_3", "role": "AXButton", "title": "Send Verification Code", "label": "Send Verification Code"},
            {"id": "el_4", "role": "AXTextField", "label": "Email address"},
        ]

        def fake_eyes(app: str, pid: int | None) -> list[dict[str, Any]]:
            # On initial steps, return elements that pass assert_visible/assert_hidden;
            # on snapshot for heal capsule, return the drifted button list.
            return live_elements

        def fake_hands(args: list[str], app: str, pid: int | None) -> str:
            if args[:2] == ["--click-label", "Send Code"]:
                raise RuntimeError("No AXButton matching label 'Send Code'")
            return "ok"

        # Use a shorter flow so assert_visible doesn't fail before Send Code
        drift_flow = {
            "name": "email-otp",
            "app": "WholeBodyCompute",
            "steps": [
                {"op": "hotkey", "key": "tab"},
                {"op": "click_label", "label": "Send Code", "role": "AXButton"},
                {"op": "click_label", "label": "Verify", "role": "AXButton"},
            ],
        }
        save_flow(drift_flow, flow_path)

        res = run_flow(
            str(flow_path),
            heal_capsule=True,
            eyes_fn=fake_eyes,
            hands_fn=fake_hands,
            sleep_fn=lambda _: None,
        )

        assert res["ok"] is False
        assert res["failed_step"]["index"] == 1
        capsule = res["heal_capsule"]
        assert capsule["flow_name"] == "email-otp"
        assert capsule["failed_step_index"] == 1
        assert len(capsule["completed_steps"]) == 1
        assert len(capsule["remaining_steps"]) == 1
        assert capsule["candidate_elements"][0]["title"] == "Send Verification Code"
        assert "value" not in capsule["candidate_elements"][0]
        assert "Send Verification Code" in capsule["repair_hint"]

    def test_heal_capsule_tolerates_eyes_error(self, tmp_path: Path):
        flow_path = save_flow(
            {
                "name": "broken-eyes",
                "app": "MissingApp",
                "steps": [{"op": "click_label", "label": "Submit", "role": "AXButton"}],
            },
            tmp_path / "broken.json",
        )

        def boom_eyes(_a: str, _p: int | None) -> list[dict[str, Any]]:
            raise RuntimeError("AX permission denied")

        def boom_hands(_args: list[str], _a: str, _p: int | None) -> str:
            raise RuntimeError("Button not found")

        res = run_flow(
            str(flow_path),
            heal_capsule=True,
            eyes_fn=boom_eyes,
            hands_fn=boom_hands,
            sleep_fn=lambda _: None,
        )
        assert res["ok"] is False
        assert res["heal_capsule"]["candidate_elements"] == []
        assert "AX permission denied" in res["heal_capsule"]["snapshot_error"]


class TestListFlowsAndCLI:
    def test_list_flows_empty_and_populated_with_invalid(self, tmp_path: Path):
        missing_dir = tmp_path / "does_not_exist"
        assert list_flows(missing_dir) == []

        flows_dir = tmp_path / "flows"
        save_flow(EMAIL_OTP_FLOW, flows_dir / "email-otp.json")
        (flows_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")

        entries = list_flows(flows_dir)
        assert [e["name"] for e in entries] == ["corrupt", "email-otp"]
        assert entries[0]["valid"] is False
        assert entries[0]["error"] is not None
        assert entries[1]["valid"] is True
        assert entries[1]["steps_count"] == 13
        assert entries[1]["app"] == "WholeBodyCompute"

    def test_cli_compile_list_run_and_errors(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
        flows_dir = tmp_path / "flows"

        # 1. `body train list` on empty dir (human + json)
        rc = cli_main(["train", "list", "--flows-dir", str(flows_dir)])
        assert rc == 0
        assert "No compiled flows found" in capsys.readouterr().out

        # 2. `body train compile` missing args -> exit 2
        rc = cli_main(["train", "compile", "--json"])
        assert rc == 2
        err_payload = json.loads(capsys.readouterr().out)
        assert err_payload["ok"] is False

        # 3. `body train compile` valid log -> exit 0
        log_path = tmp_path / "trace.log"
        log_path.write_text(
            "body hands --app DemoApp --click-label 'Send Code' --role AXButton\n",
            encoding="utf-8",
        )
        rc = cli_main(
            [
                "train",
                "compile",
                str(log_path),
                "--name",
                "demo-flow",
                "--flows-dir",
                str(flows_dir),
                "--json",
            ]
        )
        assert rc == 0
        compiled = json.loads(capsys.readouterr().out)
        assert compiled["ok"] is True
        assert compiled["name"] == "demo-flow"

        # 4. `body train list --json` -> exit 0
        rc = cli_main(["train", "list", "--flows-dir", str(flows_dir), "--json"])
        assert rc == 0
        listed = json.loads(capsys.readouterr().out)
        assert listed["ok"] is True
        assert len(listed["flows"]) == 1
        assert listed["flows"][0]["name"] == "demo-flow"

        # 5. `body train run` missing target / bad --var -> exit 2
        rc = cli_main(["train", "run", "--json"])
        assert rc == 2
        capsys.readouterr()

        rc = cli_main(["train", "run", "demo-flow", "--var", "BADFORMAT", "--json"])
        assert rc == 2
        assert "expected key=value" in json.loads(capsys.readouterr().out)["error"]

        # 6. `body train run` success -> exit 0
        with patch("whole_body_compute.train_flows.run_flow") as mock_run:
            mock_run.return_value = {
                "ok": True,
                "name": "demo-flow",
                "steps_completed": 1,
                "steps_total": 1,
                "duration_s": 0.12,
                "llm_turns": 0,
                "total_tokens": 0,
                "total_cost_usd": 0.0,
            }
            rc = cli_main(
                [
                    "train",
                    "run",
                    "demo-flow",
                    "--flows-dir",
                    str(flows_dir),
                    "--var",
                    "base_url=http://127.0.0.1:8765",
                    "--json",
                ]
            )
            assert rc == 0
            out = json.loads(capsys.readouterr().out)
            assert out["ok"] is True
            mock_run.assert_called_once()
            assert mock_run.call_args.kwargs["variables"] == {"base_url": "http://127.0.0.1:8765"}

        # 7. `body train run --heal-capsule` failure -> exit 1
        with patch("whole_body_compute.train_flows.run_flow") as mock_run:
            mock_run.return_value = {
                "ok": False,
                "name": "demo-flow",
                "steps_completed": 0,
                "steps_total": 1,
                "duration_s": 0.1,
                "failed_step": {"index": 0, "step": {"op": "click_label"}, "error": "not found"},
                "heal_capsule": {
                    "flow_name": "demo-flow",
                    "candidate_elements": [{"role": "AXButton", "title": "Send Verification Code"}],
                    "repair_hint": "Update step 0",
                },
            }
            rc = cli_main(
                [
                    "train",
                    "run",
                    "demo-flow",
                    "--flows-dir",
                    str(flows_dir),
                    "--heal-capsule",
                    "--json",
                ]
            )
            assert rc == 1
            out = json.loads(capsys.readouterr().out)
            assert out["ok"] is False
            assert out["heal_capsule"]["candidate_elements"][0]["title"] == "Send Verification Code"

        # 8. Backward compatibility: `body train --status --json` still works
        rc = cli_main(["train", "--status", "--json"])
        assert rc == 0
        status_payload = json.loads(capsys.readouterr().out)
        assert "state" in status_payload


class TestSafetyAndValidationGuards:
    def test_http_get_rejects_file_and_non_http_schemes(self, tmp_path: Path):
        from whole_body_compute.train_flows import _default_http_get_fn

        secret = tmp_path / "secret.json"
        secret.write_text(json.dumps({"token": "super-secret"}), encoding="utf-8")

        with pytest.raises(ValueError, match="http:// or https://"):
            _default_http_get_fn(f"file://{secret}", 1.0)

        flow_path = save_flow(
            {
                "name": "ssrf-check",
                "app": "DemoApp",
                "steps": [
                    {
                        "op": "http_get",
                        "url": f"file://{secret}",
                        "capture": {"tok": "token"},
                    }
                ],
            },
            tmp_path / "ssrf.json",
        )
        res = run_flow(str(flow_path), sleep_fn=lambda _: None)
        assert res["ok"] is False
        assert "http:// or https://" in res["failed_step"]["error"]

    def test_unresolved_template_fails_in_actuation_and_assertion_steps(self, tmp_path: Path):
        hands_called: list[list[str]] = []
        flow_path = save_flow(
            {
                "name": "missing-var",
                "app": "DemoApp",
                "steps": [
                    {"op": "chain", "value": "hotkey:cmd+a,paste:{{otp_code}}"},
                ],
            },
            tmp_path / "missing_var.json",
        )
        res = run_flow(
            str(flow_path),
            hands_fn=lambda args, _a, _p: (hands_called.append(args) or ""),
            sleep_fn=lambda _: None,
        )
        assert res["ok"] is False
        assert "otp_code" in res["failed_step"]["error"]
        assert hands_called == []

    def test_gui_ops_require_non_empty_app(self, tmp_path: Path):
        eyes_called = False
        flow_path = save_flow(
            {
                "name": "no-app",
                "steps": [{"op": "assert_visible", "text": "Hello"}],
            },
            tmp_path / "no_app.json",
        )

        def fake_eyes(_a: str, _p: int | None) -> list[dict[str, Any]]:
            nonlocal eyes_called
            eyes_called = True
            return []

        res = run_flow(str(flow_path), eyes_fn=fake_eyes, sleep_fn=lambda _: None)
        assert res["ok"] is False
        assert "requires non-empty 'app'" in res["failed_step"]["error"]
        assert eyes_called is False


class TestPass2Upgrades:
    def test_chain_with_secret_paste_splits_and_rejects_argv_exposed_ops(self, tmp_path: Path):
        flow_path = save_flow(
            {
                "name": "secret-chain",
                "app": "WholeBodyCompute",
                "steps": [
                    {
                        "op": "chain",
                        "value": "hotkey:cmd+a,hotkey:backspace,paste:{{otp_code}},hotkey:return",
                    },
                    {"op": "paste", "text": "{{license_key}}"},
                ],
            },
            tmp_path / "secret_chain.json",
        )
        hands_calls: list[list[str]] = []
        secret_pastes: list[tuple[str, str, int | None]] = []

        res = run_flow(
            str(flow_path),
            pid=4242,
            secret_variables={"otp_code": "884422", "license_key": "WBC-PRO-SECRET"},
            hands_fn=lambda args, _a, _p: (hands_calls.append(list(args)) or "ok"),
            secret_paste_fn=lambda sec, app, pid: secret_pastes.append((sec, app, pid)),
            sleep_fn=lambda _: None,
        )
        assert res["ok"] is True
        assert hands_calls == [
            ["--chain", "hotkey:cmd+a,hotkey:backspace", "--allow-focus-steal"],
            ["--chain", "hotkey:return", "--allow-focus-steal"],
        ]
        flat_argv = " ".join(tok for call in hands_calls for tok in call)
        assert "884422" not in flat_argv
        assert "WBC-PRO-SECRET" not in flat_argv
        assert secret_pastes == [
            ("884422", "WholeBodyCompute", 4242),
            ("WBC-PRO-SECRET", "WholeBodyCompute", 4242),
        ]

        # `type:{{secret}}` inside `chain` and standalone `type` op are rejected
        bad_chain = save_flow(
            {
                "name": "bad-chain",
                "app": "WholeBodyCompute",
                "steps": [{"op": "chain", "value": "hotkey:cmd+a,type:{{otp_code}}"}],
            },
            tmp_path / "bad_chain.json",
        )
        bad_res = run_flow(
            str(bad_chain),
            secret_variables={"otp_code": "884422"},
            hands_fn=lambda _args, _a, _p: "ok",
            sleep_fn=lambda _: None,
        )
        assert bad_res["ok"] is False
        assert "cannot be used in argv-exposed op" in bad_res["failed_step"]["error"]
        assert "884422" not in json.dumps(bad_res)

        bad_type = save_flow(
            {
                "name": "bad-type",
                "app": "WholeBodyCompute",
                "steps": [{"op": "type", "text": "{{otp_code}}"}],
            },
            tmp_path / "bad_type.json",
        )
        bad_type_res = run_flow(
            str(bad_type),
            secret_variables={"otp_code": "884422"},
            hands_fn=lambda _args, _a, _p: "ok",
            sleep_fn=lambda _: None,
        )
        assert bad_type_res["ok"] is False
        assert "cannot be used in argv-exposed op 'type'" in bad_type_res["failed_step"]["error"]
        assert "884422" not in json.dumps(bad_type_res)

    def test_default_concealed_clipboard_paste_and_restore_on_failure(self):
        argv_calls: list[tuple[list[str], str | None]] = []
        hands_calls: list[list[str]] = []
        sleeps: list[float] = []

        class FakeTarget:
            def __enter__(self) -> Self:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def resolve_body_cmd(self) -> list[str]:
                return ["body"]

            def wake_display(self) -> None:
                return None

            def run_argv(
                self,
                argv: list[str],
                *,
                input_text: str | None = None,
                timeout: float = 15.0,
            ) -> subprocess.CompletedProcess[str]:
                argv_calls.append((list(argv), input_text))
                if argv == ["pbpaste"]:
                    return subprocess.CompletedProcess(argv, 0, stdout="prior-user-clip", stderr="")
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        target = FakeTarget()
        paste_helper = _default_secret_paste_fn(
            target,
            hands=lambda args, _a, _p: (hands_calls.append(list(args)) or "ok"),
            sleep_fn=lambda s: sleeps.append(s),
        )
        paste_helper("TOP-SECRET-OTP", "WholeBodyCompute", 99)

        # Secret is never in any argv token
        for argv, _stdin in argv_calls:
            assert all("TOP-SECRET-OTP" not in tok for tok in argv)

        assert argv_calls[0] == (["pbpaste"], None)
        assert argv_calls[1][0][:3] == ["osascript", "-l", "JavaScript"]
        assert "org.nspasteboard.ConcealedType" in argv_calls[1][0][4]
        assert "org.nspasteboard.TransientType" in argv_calls[1][0][4]
        assert argv_calls[1][1] == "TOP-SECRET-OTP"
        assert hands_calls == [["--hotkey", "cmd+v", "--allow-focus-steal"]]
        assert sleeps == [0.15]
        assert argv_calls[2] == (["pbcopy"], "prior-user-clip")

        # Even if `hands` cmd+v raises, `finally:` still restores prior clipboard
        argv_calls.clear()
        failing_paste = _default_secret_paste_fn(
            target,
            hands=lambda _args, _a, _p: (_ for _ in ()).throw(RuntimeError("cmd+v failed")),
            sleep_fn=lambda _s: None,
        )
        with pytest.raises(RuntimeError, match="cmd\\+v failed"):
            failing_paste("TOP-SECRET-OTP", "WholeBodyCompute", 99)
        assert argv_calls[-1] == (["pbcopy"], "prior-user-clip")

    def test_whole_receipt_redaction_including_http_get_secret_vars_and_heal_capsule(
        self, tmp_path: Path
    ):
        flow_path = save_flow(
            {
                "name": "redacted-otp",
                "app": "WholeBodyCompute",
                "secret_vars": ["otp_code"],
                "steps": [
                    {
                        "op": "http_get",
                        "url": "http://127.0.0.1:8765/inbox",
                        "capture": {"otp_code": "code"},
                    },
                    {"op": "paste", "text": "{{otp_code}}"},
                    {"op": "click_label", "label": "Verify", "role": "AXButton"},
                ],
            },
            tmp_path / "redacted.json",
        )

        # 1. Passing run scrubs `captures["otp_code"]`
        ok_res = run_flow(
            str(flow_path),
            eyes_fn=lambda _a, _p: [],
            hands_fn=lambda _args, _a, _p: "ok",
            http_get_fn=lambda _u, _t: {"code": "739104"},
            secret_paste_fn=lambda _s, _a, _p: None,
            sleep_fn=lambda _: None,
        )
        assert ok_res["ok"] is True
        assert ok_res["captures"] == {"otp_code": "***"}
        assert "739104" not in json.dumps(ok_res)

        # 2. Failing run with --heal-capsule scrubs captures, failed_step, error, AND live AXTextField value
        def leaky_hands(args: list[str], _a: str, _p: int | None) -> str:
            if args[:2] == ["--click-label", "Verify"]:
                raise RuntimeError("Verify rejected code 739104 and key LIC-999-KEY")
            return "ok"

        fail_res = run_flow(
            str(flow_path),
            secret_variables={"license_key": "LIC-999-KEY"},
            heal_capsule=True,
            eyes_fn=lambda _a, _p: [
                {"id": "tf_1", "role": "AXTextField", "label": "Code", "value": "739104"},
                {"id": "tf_2", "role": "AXTextField", "label": "License", "value": "LIC-999-KEY"},
            ],
            hands_fn=leaky_hands,
            http_get_fn=lambda _u, _t: {"code": "739104"},
            secret_paste_fn=lambda _s, _a, _p: None,
            sleep_fn=lambda _: None,
        )
        assert fail_res["ok"] is False
        serialized = json.dumps(fail_res)
        assert "739104" not in serialized
        assert "LIC-999-KEY" not in serialized
        assert fail_res["captures"]["otp_code"] == "***"
        assert "***" in fail_res["failed_step"]["error"]
        cand_vals = [c.get("value") for c in fail_res["heal_capsule"]["candidate_elements"]]
        assert cand_vals == ["***", "***"]

    def test_click_label_postcondition_until_hidden_retries_with_activate(self, tmp_path: Path):
        flow_path = save_flow(
            {
                "name": "focus-retry",
                "app": "WholeBodyCompute",
                "steps": [
                    {
                        "op": "click_label",
                        "label": "Use license key",
                        "role": "AXButton",
                        "until_hidden": "Email sign-in links",
                        "retries": 1,
                        "retry_timeout_s": 0.01,
                    }
                ],
            },
            tmp_path / "focus_retry.json",
        )

        state = {"active": False, "hidden": False}
        activations: list[tuple[str, int | None]] = []
        clicks = 0

        def fake_activate(app: str, pid: int | None) -> None:
            activations.append((app, pid))
            state["active"] = True

        def fake_hands(args: list[str], _a: str, _p: int | None) -> str:
            nonlocal clicks
            assert args == ["--click-label", "Use license key", "--role", "AXButton", "--allow-focus-steal"]
            clicks += 1
            # Attempt 0 swallowed because window was inactive; attempt 1 succeeds after activate_fn!
            if state["active"]:
                state["hidden"] = True
            return "ok"

        def fake_eyes(_a: str, _p: int | None) -> list[dict[str, Any]]:
            if state["hidden"]:
                return [{"id": "b1", "role": "AXButton", "title": "Use email"}]
            return [{"id": "s1", "role": "AXStaticText", "value": "Email sign-in links"}]

        res = run_flow(
            str(flow_path),
            pid=777,
            eyes_fn=fake_eyes,
            hands_fn=fake_hands,
            activate_fn=fake_activate,
            sleep_fn=lambda _: None,
        )
        assert res["ok"] is True
        assert clicks == 2
        assert activations == [("WholeBodyCompute", 777)]

    def test_activate_app_op_and_flag_pid_vs_name(self, tmp_path: Path):
        argv_log: list[list[str]] = []

        class FakeTarget:
            def __enter__(self) -> Self:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def resolve_body_cmd(self) -> list[str]:
                return ["body"]

            def wake_display(self) -> None:
                return None

            def run_argv(
                self,
                argv: list[str],
                *,
                input_text: str | None = None,
                timeout: float = 15.0,
            ) -> subprocess.CompletedProcess[str]:
                argv_log.append(list(argv))
                # Simulate JXA app-name lookup failing so fallback `open -a` triggers
                if len(argv) >= 5 and argv[0] == "osascript" and argv[-1] == "FallbackApp":
                    return subprocess.CompletedProcess(argv, 1, stdout="", stderr="not running")
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        flow_path = save_flow(
            {
                "name": "activate-demo",
                "app": "WholeBodyCompute",
                "steps": [{"op": "activate_app", "app": "FallbackApp", "settle_s": 0.1}],
            },
            tmp_path / "activate.json",
        )

        # 1. With --pid: both `--activate` pre-step and `activate_app` step use PID-based JXA
        res_pid = run_flow(
            str(flow_path),
            pid=31337,
            activate=True,
            target=FakeTarget(),
            eyes_fn=lambda _a, _p: [],
            hands_fn=lambda _args, _a, _p: "ok",
            sleep_fn=lambda _: None,
        )
        assert res_pid["ok"] is True
        assert len(argv_log) == 2
        assert "runningApplicationWithProcessIdentifier(31337)" in argv_log[0][4]
        assert "runningApplicationWithProcessIdentifier(31337)" in argv_log[1][4]

        # 2. Without --pid: `--activate` uses JXA by name; `FallbackApp` falls back to `open -a`
        argv_log.clear()
        res_name = run_flow(
            str(flow_path),
            activate=True,
            target=FakeTarget(),
            eyes_fn=lambda _a, _p: [],
            hands_fn=lambda _args, _a, _p: "ok",
            sleep_fn=lambda _: None,
        )
        assert res_name["ok"] is True
        assert argv_log[0][:3] == ["osascript", "-l", "JavaScript"]
        assert argv_log[0][-1] == "WholeBodyCompute"
        assert argv_log[1][:3] == ["osascript", "-l", "JavaScript"]
        assert argv_log[1][-1] == "FallbackApp"
        assert argv_log[2] == ["open", "-a", "FallbackApp"]

    def test_ssh_control_master_target_validation_quoting_remote_http_and_teardown(
        self, tmp_path: Path
    ):
        with pytest.raises(ValueError, match="Invalid SSH host"):
            validate_ssh_host("-oProxyCommand=evil")
        with pytest.raises(ValueError, match="Invalid SSH host"):
            SSHControlMasterTarget("  -oProxyCommand=sh  ")
        with pytest.raises(ValueError, match="Invalid SSH host"):
            SSHControlMasterTarget("bad host")

        ssh_calls: list[list[str]] = []

        def fake_subproc_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            ssh_calls.append(list(cmd))
            remote_arg = cmd[-1]
            if remote_arg == "true" or cmd[1:3] == ["-O", "exit"] or "caffeinate" in remote_arg:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "command -v body" in remote_arg:
                return subprocess.CompletedProcess(cmd, 0, stdout="/Users/test/.local/bin/body\n", stderr="")
            if "urllib.request.urlopen" in remote_arg:
                return subprocess.CompletedProcess(cmd, 0, stdout='{"code": "654321"}\n', stderr="")
            if " hands " in remote_arg:
                return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout='{"elements": []}', stderr="")

        flow_path = save_flow(
            {
                "name": "remote-ssh",
                "app": "WholeBodyCompute",
                "steps": [
                    {
                        "op": "click_label",
                        "label": "Jake's Button",
                        "role": "AXButton",
                    },
                    {
                        "op": "http_get",
                        "url": "http://127.0.0.1:8765/remote-inbox",
                        "capture": {"remote_code": "code"},
                    },
                    {
                        "op": "http_get",
                        "url": "http://127.0.0.1:8765/local-inbox",
                        "local": True,
                        "capture": {"local_code": "code"},
                    },
                ],
            },
            tmp_path / "remote_ssh.json",
        )

        with (
            patch("whole_body_compute.train_flows.subprocess.run", side_effect=fake_subproc_run),
            patch(
                "whole_body_compute.train_flows._default_http_get_fn",
                return_value={"code": "LOCAL-111"},
            ) as mock_local_http,
        ):
            res = run_flow(
                str(flow_path),
                host="old-laptop",
                sleep_fn=lambda _: None,
                license_manager=_StaticTierLicenseManager("pro"),
            )

        assert res["ok"] is True
        assert res["captures"] == {"remote_code": "654321", "local_code": "LOCAL-111"}
        mock_local_http.assert_called_once()
        assert mock_local_http.call_args.args[0] == "http://127.0.0.1:8765/local-inbox"

        # Master opened first, caffeinate wake fired, apostrophe safely quoted, and socket exited last
        assert "ControlMaster=auto" in ssh_calls[0]
        assert any("caffeinate" in c[-1] for c in ssh_calls)
        hands_ssh = [c[-1] for c in ssh_calls if "hands" in c[-1]]
        assert len(hands_ssh) == 1
        assert "'Jake'\"'\"'s Button'" in hands_ssh[0]
        assert any("urllib.request.urlopen" in c[-1] and "remote-inbox" in c[-1] for c in ssh_calls)
        assert not any("local-inbox" in c[-1] for c in ssh_calls)
        assert ssh_calls[-1][1:3] == ["-O", "exit"]

    def test_cli_var_env_wiring_and_missing_env_exit_2(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ):
        flows_dir = tmp_path / "flows"
        save_flow(
            {"name": "env-flow", "app": "DemoApp", "steps": [{"op": "paste", "text": "{{lic}}"}]},
            flows_dir / "env-flow.json",
        )

        # Missing env var -> exit 2, clean message
        monkeypatch.delenv("WBC_MISSING_SECRET", raising=False)
        rc = cli_main(
            [
                "train",
                "run",
                "env-flow",
                "--flows-dir",
                str(flows_dir),
                "--var-env",
                "lic=WBC_MISSING_SECRET",
                "--json",
            ]
        )
        assert rc == 2
        err_out = json.loads(capsys.readouterr().out)
        assert err_out["ok"] is False
        assert "WBC_MISSING_SECRET" in err_out["error"]

        # Present env vars (both key=ENV_NAME and bare ENV_NAME) + --host / --activate / --no-wake / --body-bin
        monkeypatch.setenv("WBC_TEST_LIC", "SUPER-SECRET-VAL")
        monkeypatch.setenv("WBC_RAW_ENV", "RAW-SECRET-VAL")
        with patch("whole_body_compute.train_flows.run_flow") as mock_run:
            mock_run.return_value = {
                "ok": True,
                "name": "env-flow",
                "steps_completed": 1,
                "steps_total": 1,
                "duration_s": 0.05,
                "llm_turns": 0,
                "total_tokens": 0,
                "total_cost_usd": 0.0,
            }
            rc = cli_main(
                [
                    "train",
                    "run",
                    "env-flow",
                    "--flows-dir",
                    str(flows_dir),
                    "--var-env",
                    "lic=WBC_TEST_LIC",
                    "--var-env",
                    "WBC_RAW_ENV",
                    "--host",
                    "old-laptop",
                    "--no-wake",
                    "--activate",
                    "--body-bin",
                    "/opt/homebrew/bin/body",
                    "--json",
                ]
            )
            assert rc == 0
            capsys.readouterr()
            kwargs = mock_run.call_args.kwargs
            assert kwargs["secret_variables"] == {
                "lic": "SUPER-SECRET-VAL",
                "WBC_RAW_ENV": "RAW-SECRET-VAL",
            }
            assert kwargs["host"] == "old-laptop"
            assert kwargs["wake"] is False
            assert kwargs["activate"] is True
            assert kwargs["body_bin"] == "/opt/homebrew/bin/body"


class TestExportStandalonePythonAndPLGGates:
    def test_export_standalone_python_ast_and_e2e_subprocess_with_fake_body(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ):
        # Ensure paid tier for testing exporter mechanics in isolation
        monkeypatch.delenv("WBC_FORCE_COMMUNITY", raising=False)
        flows_dir = tmp_path / "flows"

        tricky_label = """Jake's "Verify" \\ '''triple'''\nLine2"""
        flow_spec: dict[str, Any] = {
            "name": "email-otp",
            "app": "WholeBodyCompute",
            "secret_vars": ["otp_code"],
            "steps": [
                {"op": "assert_visible", "text": tricky_label},
                {
                    "op": "click_label",
                    "label": "Send Code",
                    "role": "AXButton",
                    "until_visible": "Enter OTP",
                    "retries": 0,
                },
                {
                    "op": "http_get",
                    "url": "{{base_url}}/mock-inbox",
                    "capture": {"otp_code": "nested.code"},
                },
                {
                    "op": "chain",
                    "value": "hotkey:cmd+a,hotkey:backspace,paste:{{otp_code}}",
                },
                {"op": "paste", "text": "{{env_tok}}"},
                {"op": "click_label", "label": "Verify", "role": "AXButton"},
            ],
        }
        flow_path = save_flow(flow_spec, flows_dir / "email-otp.json")

        # Verify render_flow_python produces valid AST and zero whole_body_compute runtime imports
        rendered_src = render_flow_python(flow_spec)
        tree = ast.parse(rendered_src)
        imported_modules = [
            node.name
            for stmt in ast.walk(tree)
            if isinstance(stmt, ast.Import)
            for node in stmt.names
        ] + [
            stmt.module or ""
            for stmt in ast.walk(tree)
            if isinstance(stmt, ast.ImportFrom)
        ]
        assert all(not mod.startswith("whole_body_compute") for mod in imported_modules)

        # CLI --dry-run preview check (default output path scripts/flow_email_otp.py, no file written)
        dry_res = export_flow_python("email-otp", flows_dir=flows_dir, dry_run=True)
        assert dry_res["ok"] is True
        assert dry_res["dry_run"] is True
        assert dry_res["output_path"] == str(Path("scripts") / "flow_email_otp.py")
        assert "FLOW_SPEC" in dry_res["script_preview"]

        # CLI export to explicit -o path (using Pro license manager so it works in Open-Core export too)
        exported_py = tmp_path / "exported" / "flow_email_otp.py"
        with patch(
            "whole_body_compute.license.LicenseManager.get_active_tier",
            return_value="pro",
        ):
            rc = cli_main(
                [
                    "train",
                    "export",
                    str(flow_path),
                    "-o",
                    str(exported_py),
                    "--json",
                ]
            )
        assert rc == 0
        export_receipt = json.loads(capsys.readouterr().out)
        assert export_receipt["ok"] is True
        assert export_receipt["output_path"] == str(exported_py)
        assert exported_py.is_file()
        assert os.access(exported_py, os.X_OK)

        # Create fake `body` binary that logs argv + stdin and simulates UI transitions
        calls_log = tmp_path / "fake_body_calls.jsonl"
        state_file = tmp_path / "fake_ui_state.json"
        state_file.write_text(json.dumps({"sent": False}), encoding="utf-8")
        fake_body = tmp_path / "fake_body"
        fake_body.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            f"calls_log = pathlib.Path({str(calls_log)!r})\n"
            f"state_file = pathlib.Path({str(state_file)!r})\n"
            f"tricky = {tricky_label!r}\n"
            "argv = sys.argv[1:]\n"
            "stdin_data = sys.stdin.read() if '--paste-stdin' in argv else ''\n"
            "with calls_log.open('a', encoding='utf-8') as fh:\n"
            "    fh.write(json.dumps({'argv': argv, 'stdin': stdin_data}) + '\\n')\n"
            "state = json.loads(state_file.read_text(encoding='utf-8'))\n"
            "if argv and argv[0] == 'eyes':\n"
            "    els = [{'id': 'e1', 'role': 'AXStaticText', 'title': tricky}]\n"
            "    if state.get('sent'):\n"
            "        els.append({'id': 'e2', 'role': 'AXStaticText', 'title': 'Enter OTP'})\n"
            "    print(json.dumps({'elements': els}))\n"
            "    raise SystemExit(0)\n"
            "if argv and argv[0] == 'hands':\n"
            "    if '--click-label' in argv and 'Send Code' in argv:\n"
            "        state['sent'] = True\n"
            "        state_file.write_text(json.dumps(state), encoding='utf-8')\n"
            "    print(json.dumps({'actuation': {'status': 'ok'}}))\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit(2)\n",
            encoding="utf-8",
        )
        fake_body.chmod(0o755)

        # Start local HTTP inbox server returning secret OTP
        class _InboxHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps({"nested": {"code": "OTP-SECRET-998877"}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _InboxHandler)
        port = server.server_address[1]
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        try:
            sub_env = {
                k: v
                for k, v in os.environ.items()
                if k != "PYTHONPATH"
            }
            sub_env["WBC_EXPORT_ENV_TOK"] = "ENV-SECRET-445566"
            sub_env["WBC_DISABLE_TTS"] = "1"
            sub_env["VOICEFI_DISABLE_TTS"] = "1"
            sub_env["VOICEFI_MOCK_AUDIO"] = "1"

            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(exported_py),
                    "--body-bin",
                    str(fake_body),
                    "--var",
                    f"base_url=http://127.0.0.1:{port}",
                    "--var-env",
                    "env_tok=WBC_EXPORT_ENV_TOK",
                    "--json",
                ],
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
        finally:
            server.shutdown()
            server.server_close()

        assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"
        assert "OTP-SECRET-998877" not in proc.stdout
        assert "OTP-SECRET-998877" not in proc.stderr
        assert "ENV-SECRET-445566" not in proc.stdout
        assert "ENV-SECRET-445566" not in proc.stderr

        run_receipt = json.loads(proc.stdout)
        assert run_receipt["ok"] is True
        assert run_receipt["steps_completed"] == 6
        assert run_receipt["captures"] == {"otp_code": "***"}

        logged_calls = [
            json.loads(line)
            for line in calls_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Zero secret leak in any subprocess argv
        for entry in logged_calls:
            for tok in entry["argv"]:
                assert "OTP-SECRET-998877" not in tok
                assert "ENV-SECRET-445566" not in tok

        paste_stdin_calls = [c for c in logged_calls if "--paste-stdin" in c["argv"]]
        assert [c["stdin"] for c in paste_stdin_calls] == [
            "OTP-SECRET-998877",
            "ENV-SECRET-445566",
        ]
        chain_calls = [c["argv"] for c in logged_calls if "--chain" in c["argv"]]
        assert chain_calls == [
            [
                "hands",
                "--app",
                "WholeBodyCompute",
                "--chain",
                "hotkey:cmd+a,hotkey:backspace",
                "--allow-focus-steal",
                "--json",
            ]
        ]

        # Bad CLI args (--var without '=') -> exit 2
        bad_arg_proc = subprocess.run(
            [sys.executable, str(exported_py), "--var", "BROKEN", "--json"],
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        assert bad_arg_proc.returncode == 2
        assert json.loads(bad_arg_proc.stdout)["ok"] is False

        # Reject secret in `type` op -> exit 1 with "***" scrubbing
        bad_secret_flow = {
            "name": "bad-type-export",
            "app": "WholeBodyCompute",
            "steps": [{"op": "type", "text": "{{env_tok}}"}],
        }
        bad_py = tmp_path / "bad_type_flow.py"
        bad_py.write_text(render_flow_python(bad_secret_flow), encoding="utf-8")
        bad_run = subprocess.run(
            [
                sys.executable,
                str(bad_py),
                "--body-bin",
                str(fake_body),
                "--var-env",
                "env_tok=WBC_EXPORT_ENV_TOK",
                "--json",
            ],
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        assert bad_run.returncode == 1
        assert "ENV-SECRET-445566" not in bad_run.stdout
        assert "cannot be used in argv-exposed op 'type'" in json.loads(bad_run.stdout)["failed_step"]["error"]

    def test_plg_tier_gates_community_vs_pro_and_enterprise(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ):
        ledger_file = tmp_path / "community_train_ledger.json"
        monkeypatch.setenv("WBC_TRAIN_LEDGER_PATH", str(ledger_file))
        monkeypatch.setenv("WBC_FORCE_COMMUNITY", "1")
        monkeypatch.setenv("VOICEFI_LICENSE_PATH", str(tmp_path / "nonexistent_license.json"))

        flows_dir = tmp_path / "flows"
        trace_log = tmp_path / "agent.log"
        trace_log.write_text(
            "body hands --app DemoApp --click-label 'Continue' --role AXButton\n",
            encoding="utf-8",
        )

        # 0. Failed compile on empty trace does NOT burn the 1 free Community compile
        empty_log = tmp_path / "empty.log"
        empty_log.write_text("echo nothing\n", encoding="utf-8")
        rc_empty = cli_main(
            ["train", "compile", str(empty_log), "--name", "nope", "--flows-dir", str(flows_dir), "--json"]
        )
        assert rc_empty == 1
        capsys.readouterr()
        assert load_train_flow_ledger(ledger_file)["compiles_used"] == 0

        # 1. Community: 1st `compile` succeeds (compiles_used -> 1)
        rc1 = cli_main(
            [
                "train",
                "compile",
                str(trace_log),
                "--name",
                "flow-one",
                "--flows-dir",
                str(flows_dir),
                "--json",
            ]
        )
        assert rc1 == 0
        c1 = json.loads(capsys.readouterr().out)
        assert c1["ok"] is True
        assert c1["dry_run"] is False
        assert load_train_flow_ledger(ledger_file)["compiles_used"] == 1

        # 2. Community: 2nd `compile` gates cleanly with exit 1, gated_by_license, checkout_url
        rc2 = cli_main(
            [
                "train",
                "compile",
                str(trace_log),
                "--name",
                "flow-two",
                "--flows-dir",
                str(flows_dir),
                "--json",
            ]
        )
        assert rc2 == 1
        gate_c2 = json.loads(capsys.readouterr().out)
        assert gate_c2["ok"] is False
        assert gate_c2["gated_by_license"] is True
        assert gate_c2["feature"] == "train_compile"
        assert gate_c2["current_tier"] == "community"
        assert gate_c2["required_tier"] == "pro"
        assert gate_c2["free_used"] == 1
        assert gate_c2["free_limit"] == 1
        assert "checkout/pro" in gate_c2["checkout_url"]
        assert "utm_medium=cli_train" in gate_c2["checkout_url"]
        assert not (flows_dir / "flow-two.json").exists()

        # Non-JSON stderr output also includes checkout URL
        rc2_txt = cli_main(
            ["train", "compile", str(trace_log), "--name", "flow-two", "--flows-dir", str(flows_dir)]
        )
        assert rc2_txt == 1
        err_txt = capsys.readouterr().err
        assert "checkout/pro" in err_txt

        # 3. Community: `--dry-run` compile STILL succeeds after quota is exhausted!
        rc_dry = cli_main(
            [
                "train",
                "compile",
                str(trace_log),
                "--name",
                "flow-dry",
                "--flows-dir",
                str(flows_dir),
                "--dry-run",
                "--json",
            ]
        )
        assert rc_dry == 0
        dry_c = json.loads(capsys.readouterr().out)
        assert dry_c["ok"] is True
        assert dry_c["dry_run"] is True
        assert not (flows_dir / "flow-dry.json").exists()
        assert load_train_flow_ledger(ledger_file)["compiles_used"] == 1

        # 4. Community: 1st `export` succeeds, 2nd `export` gates cleanly, `--dry-run` still succeeds
        out_py_1 = tmp_path / "exp1.py"
        out_py_2 = tmp_path / "exp2.py"
        rc_exp1 = cli_main(
            [
                "train",
                "export",
                "flow-one",
                "--flows-dir",
                str(flows_dir),
                "-o",
                str(out_py_1),
                "--json",
            ]
        )
        assert rc_exp1 == 0
        exp1 = json.loads(capsys.readouterr().out)
        assert exp1["ok"] is True
        assert out_py_1.is_file()
        assert load_train_flow_ledger(ledger_file)["exports_used"] == 1

        rc_exp2 = cli_main(
            [
                "train",
                "export",
                "flow-one",
                "--flows-dir",
                str(flows_dir),
                "-o",
                str(out_py_2),
                "--json",
            ]
        )
        assert rc_exp2 == 1
        gate_exp2 = json.loads(capsys.readouterr().out)
        assert gate_exp2["ok"] is False
        assert gate_exp2["gated_by_license"] is True
        assert gate_exp2["feature"] == "train_export"
        assert gate_exp2["free_used"] == 1
        assert gate_exp2["free_limit"] == 1
        assert "checkout/pro" in gate_exp2["checkout_url"]
        assert not out_py_2.exists()

        rc_exp_dry = cli_main(
            [
                "train",
                "export",
                "flow-one",
                "--flows-dir",
                str(flows_dir),
                "--dry-run",
                "--json",
            ]
        )
        assert rc_exp_dry == 0
        exp_dry = json.loads(capsys.readouterr().out)
        assert exp_dry["ok"] is True
        assert exp_dry["dry_run"] is True
        assert "script_preview" in exp_dry

        # 5. Community: local `run` (including --heal-capsule) & `list` stay unlimited & free
        for _ in range(3):
            local_res = run_flow(
                "flow-one",
                flows_dir=flows_dir,
                heal_capsule=True,
                eyes_fn=lambda _a, _p: [],
                hands_fn=lambda _args, _a, _p: "ok",
                sleep_fn=lambda _: None,
            )
            assert local_res["ok"] is True
        assert len(list_flows(flows_dir)) == 1

        # 6. Community: remote `run --host old-laptop` gates cleanly without opening SSH
        with patch("whole_body_compute.train_flows.subprocess.run") as mock_ssh:
            rc_remote = cli_main(
                [
                    "train",
                    "run",
                    "flow-one",
                    "--flows-dir",
                    str(flows_dir),
                    "--host",
                    "old-laptop",
                    "--json",
                ]
            )
        assert rc_remote == 1
        mock_ssh.assert_not_called()
        gate_remote = json.loads(capsys.readouterr().out)
        assert gate_remote["ok"] is False
        assert gate_remote["gated_by_license"] is True
        assert gate_remote["feature"] == "remote_ssh_host"
        assert gate_remote["current_tier"] == "community"
        assert gate_remote["required_tier"] == "pro"
        assert "checkout/pro" in gate_remote["checkout_url"]

        # 7. Pro & Enterprise: unlimited compile + export even when ledger already has >=1 used
        for paid_tier in ("pro", "team", "enterprise"):
            paid_mgr = _StaticTierLicenseManager(paid_tier)
            c_paid = compile_trace(
                trace_log,
                name=f"paid-{paid_tier}",
                flows_dir=flows_dir,
                license_manager=paid_mgr,
                ledger_path=ledger_file,
            )
            assert c_paid["ok"] is True
            e_paid = export_flow_python(
                f"paid-{paid_tier}",
                flows_dir=flows_dir,
                out_path=tmp_path / f"paid_{paid_tier}.py",
                license_manager=paid_mgr,
                ledger_path=ledger_file,
            )
            assert e_paid["ok"] is True

        # 8. Ledger history capped at <= 50 entries
        cap_ledger = tmp_path / "cap_ledger.json"
        for i in range(55):
            record_train_flow_usage(
                "compile",
                flow_name=f"flow-{i}",
                output_path=tmp_path / f"f_{i}.json",
                ledger_path=cap_ledger,
            )
        loaded_cap = load_train_flow_ledger(cap_ledger)
        assert loaded_cap["compiles_used"] == 55
        assert len(loaded_cap["history"]) == 50
        assert loaded_cap["history"][-1]["name"] == "flow-54"
        assert isinstance(TrainLicenseGateError("x", {"ok": False}), RuntimeError)



