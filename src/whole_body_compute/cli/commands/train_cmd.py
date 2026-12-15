"""Pal workflow training (`body train`) command handlers."""

from __future__ import annotations

import argparse
import json
import os
import sys


def _cmd_train(args: argparse.Namespace) -> int:
    """Dispatch `body train` flows (`compile`, `export`, `run`, `list`) and Teach-by-Showing sessions."""
    as_json = bool(getattr(args, "json", False))
    subcmd = getattr(args, "workflow_name", None)

    if subcmd in ("list", "compile", "run", "export"):
        from pathlib import Path

        from whole_body_compute.train_flows import (
            DEFAULT_FLOWS_DIR,
            TrainLicenseGateError,
            compile_trace,
            export_flow_python,
            list_flows,
            run_flow,
        )

        def _emit_gate_error(exc: TrainLicenseGateError) -> int:
            if as_json:
                print(json.dumps(exc.gate_receipt, indent=2))
            else:
                nudge = exc.gate_receipt.get("upgrade_nudge") or str(exc)
                checkout_url = exc.gate_receipt.get("checkout_url")
                print(f"Error: {nudge}", file=sys.stderr)
                if checkout_url:
                    print(f"Upgrade: {checkout_url}", file=sys.stderr)
            return 1

        flows_dir_arg = getattr(args, "flows_dir", None)
        flows_dir = Path(flows_dir_arg) if flows_dir_arg else None
        is_dry_run = bool(getattr(args, "dry_run", False))

        if subcmd == "list":
            entries = list_flows(flows_dir=flows_dir)
            if as_json:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "flows_dir": str(flows_dir or DEFAULT_FLOWS_DIR),
                            "flows": entries,
                        },
                        indent=2,
                    )
                )
            elif not entries:
                target_dir = flows_dir or DEFAULT_FLOWS_DIR
                print(
                    f"○ No compiled flows found in {target_dir} "
                    "(run `body train compile <transcript_or_log> --name <flow>`)"
                )
            else:
                for entry in entries:
                    if entry["valid"]:
                        app_tag = f" [{entry['app']}]" if entry["app"] else ""
                        print(f"● {entry['name']}{app_tag} - {entry['steps_count']} step(s) ({entry['path']})")
                    else:
                        print(f"✗ {entry['name']} - invalid ({entry['error']}) ({entry['path']})")
            return 0

        if subcmd == "compile":
            target = getattr(args, "target", None)
            flow_name = getattr(args, "name", None)
            if not target or not flow_name:
                err_msg = "Usage: body train compile <transcript_or_log> --name <flow_name> [-o <out.json>] [--dry-run]"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            out_arg = getattr(args, "out", None)
            try:
                receipt = compile_trace(
                    Path(target),
                    name=flow_name,
                    app=getattr(args, "app", None),
                    out_path=Path(out_arg) if out_arg else None,
                    flows_dir=flows_dir,
                    dry_run=is_dry_run,
                )
            except TrainLicenseGateError as exc:
                return _emit_gate_error(exc)
            except Exception as exc:  # noqa: BLE001
                if as_json:
                    print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                else:
                    print(f"Error: {exc}", file=sys.stderr)
                return 1
            if as_json:
                print(json.dumps(receipt, indent=2))
            else:
                ops_str = ", ".join(f"{k}:{v}" for k, v in receipt["ops_summary"].items())
                app_tag = f" for {receipt['app']}" if receipt["app"] else ""
                prefix = "✓ [dry-run] Validated" if receipt.get("dry_run") else "✓ Compiled"
                print(
                    f"{prefix} '{receipt['name']}'{app_tag} "
                    f"({receipt['steps_count']} step(s): {ops_str}) -> {receipt['output_path']}"
                )
            return 0

        if subcmd == "export":
            target = getattr(args, "target", None)
            if not target:
                err_msg = "Usage: body train export <flow_name_or_path> [-o <out.py>] [--dry-run] [--json]"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            out_arg = getattr(args, "out", None)
            try:
                receipt = export_flow_python(
                    target,
                    out_path=Path(out_arg) if out_arg else None,
                    flows_dir=flows_dir,
                    dry_run=is_dry_run,
                )
            except TrainLicenseGateError as exc:
                return _emit_gate_error(exc)
            except Exception as exc:  # noqa: BLE001
                if as_json:
                    print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                else:
                    print(f"Error: {exc}", file=sys.stderr)
                return 1
            if as_json:
                print(json.dumps(receipt, indent=2))
            elif receipt.get("dry_run"):
                print(
                    f"✓ [dry-run] Previewed '{receipt['name']}' "
                    f"({receipt['steps_count']} step(s)) -> {receipt['output_path']}"
                )
            else:
                print(
                    f"✓ Exported '{receipt['name']}' "
                    f"({receipt['steps_count']} step(s)) -> {receipt['output_path']}"
                )
            return 0

        # subcmd == "run"
        target = getattr(args, "target", None)
        if not target:
            err_msg = (
                "Usage: body train run <flow_name_or_path> [--var key=value] "
                "[--var-env ENV_NAME|key=ENV_NAME] [--host <ssh_host>] [--heal-capsule] [--json]"
            )
            if as_json:
                print(json.dumps({"ok": False, "error": err_msg}, indent=2))
            else:
                print(f"Error: {err_msg}", file=sys.stderr)
            return 2

        variables: dict[str, str] = {}
        for raw_var in getattr(args, "var", None) or []:
            if "=" not in raw_var:
                err_msg = f"Invalid --var {raw_var!r}: expected key=value"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            key, val = raw_var.split("=", 1)
            key = key.strip()
            if not key:
                err_msg = f"Invalid --var {raw_var!r}: empty key"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            variables[key] = val

        secret_variables: dict[str, str] = {}
        for raw_ve in getattr(args, "var_env", None) or []:
            if "=" in raw_ve:
                flow_key, env_name = raw_ve.split("=", 1)
                flow_key = flow_key.strip()
                env_name = env_name.strip()
            else:
                env_name = raw_ve.strip()
                flow_key = env_name
            if not flow_key or not env_name:
                err_msg = f"Invalid --var-env {raw_ve!r}: expected ENV_NAME or key=ENV_NAME"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            env_val = os.environ.get(env_name, "")
            if not env_val:
                err_msg = f"Missing or empty environment variable {env_name!r} for --var-env"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            secret_variables[flow_key] = env_val

        heal = bool(getattr(args, "heal_capsule", False))
        try:
            result = run_flow(
                target,
                app_override=getattr(args, "app", None),
                pid=getattr(args, "pid", None),
                variables=variables or None,
                secret_variables=secret_variables or None,
                flows_dir=flows_dir,
                heal_capsule=heal,
                default_timeout_s=float(getattr(args, "timeout", 5.0)),
                host=getattr(args, "host", None),
                wake=getattr(args, "wake", None),
                activate=bool(getattr(args, "activate", False)),
                body_bin=getattr(args, "body_bin", None),
            )
        except TrainLicenseGateError as exc:
            return _emit_gate_error(exc)
        except Exception as exc:  # noqa: BLE001
            from whole_body_compute.train_flows import _redact_secrets

            safe_err = _redact_secrets(str(exc), set(secret_variables.values()))
            if as_json:
                print(json.dumps({"ok": False, "error": safe_err}, indent=2))
            else:
                print(f"Error: {safe_err}", file=sys.stderr)
            return 1

        if as_json:
            print(json.dumps(result, indent=2))
        elif result["ok"]:
            print(
                f"✓ Flow '{result['name']}' passed "
                f"({result['steps_completed']}/{result['steps_total']} steps in {result['duration_s']}s, "
                f"0 tokens, $0.00)"
            )
        else:
            failed = result.get("failed_step") or {}
            print(
                f"✗ Flow '{result['name']}' failed at step {failed.get('index')} "
                f"({(failed.get('step') or {}).get('op')}): {failed.get('error')}",
                file=sys.stderr,
            )
            capsule = result.get("heal_capsule")
            if capsule:
                print("\n--- HEAL CAPSULE ---", file=sys.stderr)
                print(json.dumps(capsule, indent=2), file=sys.stderr)
        return 0 if result["ok"] else 1

    import time

    from whole_body_compute.integrations.pal_harness import PalHarness
    from whole_body_compute.integrations.pal_trainer import PalTrainer
    from whole_body_compute.integrations.pal_training_session import (
        read_running_training_pid,
        run_standalone_training_app,
        signal_standalone_training_process,
    )
    from whole_body_compute.procedural_telemetry import get_wbc_data_dir

    if getattr(args, "status", False):
        journal = PalTrainer.load_journal()
        ui_pid = read_running_training_pid()
        recording = bool(journal and journal.get("active"))
        lobby_open = bool(ui_pid is not None and not recording)
        steps = list(journal.get("steps") or []) if isinstance(journal, dict) else []
        voice_notes = list(journal.get("voice_notes") or []) if isinstance(journal, dict) else []
        wf_name = str(journal.get("workflow_name") or "") if isinstance(journal, dict) else ""
        wf_slug = str(journal.get("workflow_slug") or "") if isinstance(journal, dict) else ""
        auth_paused = bool(journal.get("auth_paused")) if isinstance(journal, dict) else False
        payload = {
            "active": bool(recording or lobby_open),
            "state": "recording" if recording else ("lobby" if lobby_open else "idle"),
            "ui_pid": ui_pid,
            "workflow_name": wf_name or None,
            "workflow_slug": wf_slug or None,
            "steps_count": len(steps),
            "voice_notes_count": len(voice_notes),
            "auth_paused": auth_paused,
        }
        if as_json:
            print(json.dumps(payload, indent=2))
        elif recording:
            pause_tag = " [AUTH PAUSED]" if auth_paused else ""
            pid_tag = f" (PID {ui_pid})" if ui_pid else ""
            print(
                f"● Recording '{wf_name}'{pid_tag}{pause_tag} - "
                f"{len(steps)} step(s), {len(voice_notes)} voice note(s)"
            )
        elif lobby_open:
            print(f"○ Training Notepad open in Ready lobby (PID {ui_pid})")
        else:
            print("○ No active training session (run `body train` to open Training Notepad)")
        return 0

    if getattr(args, "stop", False):
        prior_journal = PalTrainer.load_journal()
        prior_name = str((prior_journal or {}).get("workflow_name") or "")
        prior_slug = str((prior_journal or {}).get("workflow_slug") or "")
        prior_steps = len((prior_journal or {}).get("steps") or [])

        res = signal_standalone_training_process("stop", wait_timeout=2.5)
        if res is not None:
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline and PalTrainer.load_journal() is not None:
                time.sleep(0.08)
            if PalTrainer.load_journal() is not None:
                res = PalHarness.stop_training(_local_only=True)
        else:
            res = PalHarness.stop_training()

        saved_path: str | None = None
        if prior_slug:
            candidate = get_wbc_data_dir() / "workflows" / f"{prior_slug}.yaml"
            if candidate.is_file():
                saved_path = str(candidate)

        out = {
            "success": bool(res.success),
            "action_type": res.action_type,
            "workflow_name": prior_name or None,
            "steps_count": prior_steps,
            "saved_path": saved_path,
            "details": res.details,
        }
        if as_json:
            print(json.dumps(out, indent=2))
        elif res.success:
            if saved_path:
                print(f"✓ Saved workflow '{prior_name or prior_slug}' ({prior_steps} step(s)) -> {saved_path}")
            else:
                print(f"✓ {res.details}")
        else:
            print(f"○ {res.details}")
        return 0

    if getattr(args, "cancel", False):
        res = signal_standalone_training_process("cancel", wait_timeout=2.5)
        if res is None:
            res = PalHarness.cancel_training()
        out = {
            "success": bool(res.success),
            "action_type": res.action_type,
            "details": res.details,
        }
        if as_json:
            print(json.dumps(out, indent=2))
        else:
            print(f"○ {res.details}")
        return 0

    # Default:
    #   - `body train` -> opens Ready lobby (`default_name="New Workflow"`, `auto_start=False`)
    #   - `body train "Export CSV"` -> opens Ready lobby pre-filled with "Export CSV" (`auto_start=False`)
    #   - `body train "Export CSV" --start` (or `body train --start`) -> starts recording immediately (`auto_start=True`)
    workflow_name = getattr(args, "workflow_name", None)
    auto_start = bool(getattr(args, "start", False))
    return run_standalone_training_app(workflow_name=workflow_name, auto_start=auto_start)
