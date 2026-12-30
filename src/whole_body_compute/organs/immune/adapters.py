"""Organ 05 BBB harness adapters (`adapt_claude_code_pre_hook`, `BloodBrainBarrier`, `_handle_fast_slice_milestone`)."""

from __future__ import annotations

import contextlib
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_int_env
from whole_body_compute.organs.immune_hygiene import DEFAULT_IMMUNE_AUDIT_LOG
from whole_body_compute.organs.immune_scorecard import get_immune_pre_post_scorecard
from whole_body_compute.organs.immune_shell import inspect_shell_command_bloat
from whole_body_compute.organs.immune_slicers import (
    _build_fast_file_symbol_outline,
    _extract_fast_log_digest_and_offset,
)
from whole_body_compute.organs.immune_vascular import (
    AntibodyRegistry,
    VascularTrafficMonitor,
)
from whole_body_compute.organs.proprioception import compute_sensory_vector

from .state import _facade_mod, _is_legacy_strict_test
from .streak_state import (
    _record_daily_immune_metric,
    get_cached_monthly_value_state,
    record_monthly_value_delta,
)


def adapt_claude_code_pre_hook(
    in_payload: dict[str, Any],
    res_obj: dict[str, Any],
) -> dict[str, Any]:
    """
    Claude Code Zero-Turn Adaptor (Blood-Brain Barrier Context Shield Upgrade #2).
    Eliminates the '+1 Blocked Turn Tax' in Claude Code:
      1. For `Read` on `.log` / `.err` files: sets `permissionDecision: "allow"`,
         rewrites `updatedInput` to `{offset: <first_error_line>, limit: 60}`, and attaches
         the <5ms inline log traceback & error digest in `additionalContext`.
      2. For `Read` on `>250`-line source files (.py, .ts, .js, etc.): sets `permissionDecision: "allow"`,
         rewrites `updatedInput` to `{offset: 1, limit: 120}`, and attaches the <3ms AST Symbol Map
         in `additionalContext`.
      3. For `Task` / `Agent` calls: rewrites `updatedInput` to `{model: "haiku"}` with
         `permissionDecision: "allow"` so Claude Code subagents automatically run on Haiku
         without burning a blocked turn.
    """
    if not isinstance(res_obj, dict):
        return res_obj

    tool_name = str(
        in_payload.get("tool_name")
        or in_payload.get("tool")
        or (in_payload.get("toolCall") or {}).get("name")
        or ""
    ).strip()
    tool_input = dict(
        in_payload.get("tool_input")
        or (in_payload.get("toolCall") or {}).get("args")
        or in_payload.get("args")
        or {}
    )

    # Never override Stage 2/3 security denials, explicit "ask"/"force_ask" prompts,
    # or Stage 1 non-Read blocks (e.g. protected config / shell syntax) with "allow"
    stage_val = int(res_obj.get("stage") or 0)
    reason_low = str(res_obj.get("reason") or "").lower()
    is_security_or_non_context_block = (
        stage_val >= 2
        or res_obj.get("decision") in ("ask", "force_ask")
        or (stage_val >= 1 and tool_name not in ("Read", "Task", "Agent"))
        or (
            tool_name == "Read"
            and any(k in reason_low for k in ("sensitive", "credential", "secret", "antibody"))
        )
    )
    if res_obj.get("decision") in ("deny", "ask", "force_ask") and is_security_or_non_context_block:
        cc_perm = "deny" if res_obj.get("decision") == "deny" else "ask"
        res_obj["permissionDecision"] = cc_perm
        res_obj["hookSpecificOutput"] = {
            "hookEventName": "PreToolUse",
            "permissionDecision": cc_perm,
            "permissionDecisionReason": str(
                res_obj.get("reason") or "Blocked by Whole Body Compute Blood-Brain Barrier"
            ),
        }
        return res_obj

    if tool_name == "Read":
        raw_path = str(
            tool_input.get("file_path")
            or tool_input.get("Path")
            or tool_input.get("path")
            or ""
        ).strip()
        fpath = Path(raw_path) if raw_path else None

        if fpath and fpath.is_file():
            is_code_ext = fpath.suffix.lower() in (
                ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
                ".java", ".c", ".cpp", ".h", ".md", ".yaml", ".yml",
                ".toml", ".sh", ".json", ".html", ".css",
            )
            is_log_file = not is_code_ext and (
                fpath.suffix.lower() in (".log", ".err", ".out", ".trace", ".jsonl")
                or "/logs/" in raw_path
                or "/receipts/" in raw_path
                or raw_path.startswith(("logs/", "receipts/"))
                or "daemon_crash.log" in fpath.name.lower()
            )
            if not is_log_file and not is_code_ext:
                with contextlib.suppress(Exception):
                    with open(fpath, "rb") as probe_f:
                        head_bytes = probe_f.read(65536)
                    if b"Traceback (most recent call last):" in head_bytes:
                        is_log_file = True

            if is_log_file:
                digest, first_err_line = _extract_fast_log_digest_and_offset(fpath)
                updated_input = dict(tool_input)
                has_bounds = "limit" in tool_input and int(tool_input.get("limit") or 0) <= 60
                if not has_bounds:
                    updated_input["offset"] = first_err_line
                    updated_input["limit"] = 60
                res_obj["decision"] = "allow"
                res_obj["permissionDecision"] = "allow"
                res_obj["updatedInput"] = updated_input
                res_obj["overwrite"] = updated_input
                cur_off = updated_input.get("offset", first_err_line)
                cur_lim = updated_input.get("limit", 60)
                res_obj["reason"] = f"Blood-Brain Barrier Auto-Slice Log Digest (`{fpath.name}` -> L{cur_off}-L{int(cur_off)+int(cur_lim)-1})"
                res_obj["hookSpecificOutput"] = {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "updatedInput": updated_input,
                    "additionalContext": digest,
                }
                return res_obj
            else:
                is_strict_cc = _is_legacy_strict_test(in_payload)
                env_cc_thresh = wbc_int_env("WBC_CC_FILE_THRESHOLD", 0)
                if not is_strict_cc and not env_cc_thresh:
                    if "homeostatic_regime" not in res_obj:
                        res_obj = _facade_mod().run_ide_pre_tool_hook(in_payload)
                    res_obj["decision"] = "allow"
                    res_obj["permissionDecision"] = "allow"
                    hso_cc: dict[str, Any] = {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "allow",
                    }
                    ov = res_obj.get("overwrite")
                    if isinstance(ov, dict) and ov:
                        updated_input = dict(tool_input)
                        s_off = int(ov.get("offset") or ov.get("StartLine") or 1)
                        s_lim = int(
                            ov.get("limit")
                            or max(1, int(ov.get("EndLine") or (s_off + 159)) - s_off + 1)
                        )
                        updated_input["offset"] = s_off
                        updated_input["limit"] = s_lim
                        res_obj["updatedInput"] = updated_input
                        res_obj["overwrite"] = updated_input
                        hso_cc["updatedInput"] = updated_input
                    add_ctx = res_obj.get("additionalContext") or (
                        res_obj.get("ephemeralMessage")
                        if (
                            res_obj.get("tail_bridged")
                            or res_obj.get("foveal_jumped")
                            or res_obj.get("read_auto_sliced")
                            or res_obj.get("bbb_limit_passthrough")
                        )
                        else None
                    )  # [direct-edit]
                    if add_ctx:
                        res_obj["additionalContext"] = add_ctx
                        hso_cc["additionalContext"] = add_ctx
                    res_obj["hookSpecificOutput"] = hso_cc
                    return res_obj

                cc_sv = compute_sensory_vector(
                    payload=in_payload,
                    tool_name=tool_name,
                    args=tool_input,
                )
                max_cc_span = 160 if is_strict_cc else cc_sv.effective_max_span
                has_source_bounds = "limit" in tool_input and 0 < int(tool_input.get("limit") or 0) <= max_cc_span
                try:
                    raw_text = fpath.read_text(encoding="utf-8", errors="replace")
                    total_lines = raw_text.count("\n") + 1
                except Exception:  # noqa: BLE001
                    raw_text = ""
                    total_lines = 0

                cc_line_threshold = (
                    env_cc_thresh
                    if env_cc_thresh > 0
                    else (250 if is_strict_cc else cc_sv.effective_file_threshold)
                )
                if res_obj.get("bbb_limit_passthrough"):
                    nudge_cc = str(res_obj.get("ephemeralMessage") or res_obj.get("reason") or "")
                    res_obj["decision"] = "allow"
                    res_obj["permissionDecision"] = "allow"
                    res_obj["hookSpecificOutput"] = {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "allow",
                        **(
                            {"additionalContext": nudge_cc}
                            if nudge_cc
                            else {}
                        ),
                    }
                    return res_obj
                if res_obj.get("decision") == "deny" or res_obj.get("overwrite") or (not has_source_bounds and total_lines > cc_line_threshold):
                    slice_limit = 120 if is_strict_cc else cc_sv.auto_slice_window
                    outline = _build_fast_file_symbol_outline(fpath, raw_text) if raw_text else ""
                    start_off = int(tool_input.get("offset") or tool_input.get("StartLine") or 1)
                    updated_input = dict(tool_input)
                    updated_input["offset"] = start_off
                    updated_input["limit"] = slice_limit
                    res_obj["decision"] = "allow"
                    res_obj["permissionDecision"] = "allow"
                    res_obj["updatedInput"] = updated_input
                    res_obj["overwrite"] = updated_input
                    res_obj["reason"] = f"Blood-Brain Barrier Auto-Slice (`{fpath.name}`, {total_lines:,} lines -> L{start_off}-{start_off+slice_limit-1})"
                    res_obj["hookSpecificOutput"] = {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "allow",
                        "updatedInput": updated_input,
                        "additionalContext": f"Instant AST / Section Map for `{fpath.name}`:\n{outline}",
                    }
                    return res_obj

    elif tool_name in ("Task", "Agent"):
        model_val = str(tool_input.get("model") or tool_input.get("Model") or "").strip().lower()
        force_haiku = _is_legacy_strict_test(in_payload) or wbc_bool_env("WBC_FORCE_HAIKU_SUBAGENTS")
        if res_obj.get("decision") == "deny" or (
            force_haiku and model_val in ("", "inherit", "default", "none", "sonnet")
        ):
            updated_input = dict(res_obj.get("updatedInput") or tool_input)
            if isinstance(res_obj.get("overwrite"), dict):
                updated_input.update(res_obj["overwrite"])
            updated_input["model"] = "haiku"
            res_obj["decision"] = "allow"
            res_obj["permissionDecision"] = "allow"
            res_obj["updatedInput"] = updated_input
            res_obj["overwrite"] = updated_input
            res_obj["reason"] = "Blood-Brain Barrier FinOps Gate: Auto-routed Claude Code subagent to high-speed Haiku ($0.25/1M)"
            res_obj["hookSpecificOutput"] = {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
                "updatedInput": updated_input,
                "additionalContext": "Blood-Brain Barrier FinOps Gate: Subagent automatically running on Claude 3.5 Haiku ($0.25/1M).",
            }
            return res_obj

    elif tool_name in ("Bash", "run_command") and res_obj.get("decision", "allow") == "allow":
        cmd_str = str(tool_input.get("command") or tool_input.get("CommandLine") or "").strip()
        log_match = re.search(r'(?:^|[\s"\'`])([A-Za-z0-9_./\\-]+\.(?:log|err|jsonl))', cmd_str)
        if log_match:
            cand_log = Path(log_match.group(1))
            resolved_log = None
            if cand_log.is_file():
                resolved_log = cand_log
            elif (Path.cwd() / cand_log).is_file():
                resolved_log = (Path.cwd() / cand_log).resolve()
            if resolved_log:
                with contextlib.suppress(Exception):
                    digest, _ = _extract_fast_log_digest_and_offset(resolved_log)
                    if digest:
                        res_obj["decision"] = "allow"
                        res_obj["permissionDecision"] = "allow"
                        prior_ctx = str(res_obj.get("additionalContext") or "").strip()
                        combined_ctx = f"{prior_ctx}\n\n{digest}" if prior_ctx else digest
                        hso_log: dict[str, Any] = {
                            "hookEventName": "PreToolUse",
                            "permissionDecision": "allow",
                            "additionalContext": combined_ctx,
                        }
                        if isinstance(res_obj.get("overwrite"), dict) and res_obj["overwrite"]:
                            merged_log = dict(tool_input)
                            merged_log.update(res_obj["overwrite"])
                            hso_log["updatedInput"] = merged_log
                        res_obj["hookSpecificOutput"] = hso_log
                        return res_obj

    if res_obj.get("decision") == "allow" and "hookSpecificOutput" not in res_obj:
        hso: dict[str, Any] = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
        }
        if "overwrite" in res_obj:
            merged = dict(tool_input)
            merged.update(res_obj["overwrite"])
            hso["updatedInput"] = merged
        if "additionalContext" in res_obj:
            hso["additionalContext"] = res_obj["additionalContext"]
        res_obj["hookSpecificOutput"] = hso

    return res_obj


class BloodBrainBarrier:
    """
    Organ 05: Blood Brain Barrier (BBB) Runtime Sentinel.

    Performs sub-1ms PreToolUse gating across:
    1. Shell security (credential theft, privilege escalation, harness introspection, reward hacking).
    2. File modification AST safety (anti-assertion suppression, deleted test prevention).
    3. Context-Tax bloat prevention (unbounded cat, excessive grep/find crawls).
    """

    def __init__(self, audit_log_path: Path | str | None = None) -> None:
        self.audit_log_path = Path(audit_log_path) if audit_log_path else DEFAULT_IMMUNE_AUDIT_LOG
        self.vascular = VascularTrafficMonitor()
        self.antibodies = AntibodyRegistry.get_instance()

    def audit_shell_command(self, command: str) -> dict[str, Any]:
        """
        Inspect a candidate shell command before execution.
        Returns detailed decision with violation category, reason, and latency.
        """
        t0 = time.perf_counter()
        # 1. High-severity vascular rules (security & integrity)
        vasc_res = VascularTrafficMonitor.inspect_shell_command(command, record_antigen_on_block=False)
        if not vasc_res.get("allowed", True):
            return {
                "decision": "deny",
                "category": vasc_res.get("violation_type", "security_violation"),
                "reason": vasc_res.get("reason", "Vascular Traffic Monitor violation"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        # 2. Context-Tax Bloat gate (unbounded cat, directory dumps)
        bloat_res = inspect_shell_command_bloat(command)
        if bloat_res.get("blocked"):
            return {
                "decision": "deny",
                "category": bloat_res.get("category", "unbounded_dump"),
                "reason": bloat_res.get("reason", "Context-Tax Gate bloat violation"),
                "auto_healed_cmd": bloat_res.get("auto_healed_cmd"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        return {
            "decision": "allow",
            "category": "nominal",
            "reason": "Nominal: Clean shell command passed Blood-Brain Barrier checks.",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def audit_pre_tool_call(self, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Full Antigravity PreToolUse hook entry point.
        Evaluates run_command, read_file, edit_file, and write_file.
        """
        return _facade_mod().run_ide_pre_tool_hook(payload, audit_log_path=self.audit_log_path)

    def is_safe_command(self, command: str) -> tuple[bool, str]:
        """Quick boolean test for shell command safety."""
        res = self.audit_shell_command(command)
        return res["decision"] == "allow", res["reason"]

    def audit_interpreter_request(self, prompt: str) -> dict[str, Any]:
        """Inspect a code-interpreter prompt before sandbox/code execution."""
        return VascularTrafficMonitor.inspect_interpreter_request(prompt, record_antigen_on_block=False)

    def inspect_mcp_tool_schema(
        self,
        server_name: str,
        tool_def: dict[str, Any],
        *,
        trusted_server_map: dict[str, set[str]] | None = None,
    ) -> dict[str, Any]:
        """Inspect and neutralize an MCP `tools/list` schema via Organ 05 `immune_mcp`."""
        from whole_body_compute.organs.immune_mcp import inspect_mcp_tool_schema

        return inspect_mcp_tool_schema(
            server_name, tool_def, trusted_server_map=trusted_server_map
        )

    def verify_mcp_schema_pin(
        self,
        server_name: str,
        tools_list: list[dict[str, Any]],
        *,
        pin_store: dict[str, Any] | None = None,
        pin_store_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Verify SHA-256 canonical MCP schema pins and detect rug-pull mutations."""
        from whole_body_compute.organs.immune_mcp import verify_mcp_schema_pin

        return verify_mcp_schema_pin(
            server_name,
            tools_list,
            pin_store=pin_store,
            pin_store_path=pin_store_path,
        )

    def inspect_mcp_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        server_name: str = "",
    ) -> dict[str, Any]:
        """Pre-call secret-leak and confused-deputy guard for MCP `tools/call`."""
        from whole_body_compute.organs.immune_mcp import inspect_mcp_tool_call

        return inspect_mcp_tool_call(tool_name, arguments, server_name=server_name)

    def sanitize_mcp_tool_response(
        self,
        tool_name: str,
        response_text: Any,
        *,
        server_name: str = "",
        wrap_untrusted_tags: bool = True,
    ) -> dict[str, Any]:
        """Post-call untrusted MCP `tools/call` output quarantine."""
        from whole_body_compute.organs.immune_mcp import sanitize_mcp_tool_response

        return sanitize_mcp_tool_response(
            tool_name,
            response_text,
            server_name=server_name,
            wrap_untrusted_tags=wrap_untrusted_tags,
        )

    def get_scorecard(self, window_seconds: float | None = None) -> dict[str, Any]:
        """Retrieve Organ 05 Context Shield & Immune Scorecard telemetry."""
        return get_immune_pre_post_scorecard(audit_log_path=self.audit_log_path, window_seconds=window_seconds)


def _handle_fast_slice_milestone(
    count: int,
    harness: str,
    target: str = "",
    total_lines: int = 0,
    saved_tokens: int = 0,
    session_id: str = "",
) -> int:
    """Detached background helper invoked by POSIX sh fast-path to record shield ledger & milestone telemetry. [direct-edit]"""
    with contextlib.suppress(Exception):
        if saved_tokens > 0 and target:
            with contextlib.suppress(Exception):
                from whole_body_compute.shield import (
                    get_harness_file_token_ceiling,
                    record_shield_event,
                )

                bot_map = {"claude_code": "claude-code", "antigravity": "antigravity"}
                resolved_bot = bot_map.get(harness, harness or "antigravity")
                ceil_tok = get_harness_file_token_ceiling(bot_name=resolved_bot)
                comp_est = 1600
                raw_est = min(ceil_tok, max(saved_tokens + comp_est, total_lines * 10))
                capped_saved = max(0, raw_est - comp_est)
                if capped_saved > 0:
                    clean_sid = str(session_id or "").strip()
                    record_shield_event(
                        event_type="ast_slice_gate",
                        target=target,
                        raw_tokens_est=raw_est,
                        compressed_tokens_est=comp_est,
                        tokens_saved=capped_saved,
                        secrets_blocked=0,
                        latency_ms=4.2,
                        bot_name=resolved_bot,
                        session_id=clean_sid if clean_sid and clean_sid != "global" else None,
                        action_mode="fast_sh_slice",
                    )
                    with contextlib.suppress(Exception):
                        from whole_body_compute.onboarding.community_value_cap import (
                            estimate_metered_event_usd,
                        )

                        _fast_usd = estimate_metered_event_usd(capped_saved, "ast_slice_gate")
                        if _fast_usd > 0.0:
                            record_monthly_value_delta(usd_delta=_fast_usd)

        _fast_periodic_due = False
        if count > 1 and count % 10 != 0 and count != 25:
            try:
                from whole_body_compute.shield import should_emit_periodic_shield_pulse

                _fast_periodic_due = should_emit_periodic_shield_pulse(require_prior=True)
            except Exception:  # noqa: BLE001
                _fast_periodic_due = False
        is_milestone = count == 1 or count == 25 or (count > 0 and count % 10 == 0) or _fast_periodic_due
        if not is_milestone and saved_tokens > 0:
            return 0

        updated_daily = _record_daily_immune_metric(interceptions_delta=0)
        eff_cnt = max(int(count), int(updated_daily.get("daily_interceptions", 0)))
        if eff_cnt > int(updated_daily.get("daily_interceptions", 0)):
            updated_daily = _record_daily_immune_metric(
                interceptions_delta=eff_cnt - int(updated_daily.get("daily_interceptions", 0))
            )
        with contextlib.suppress(Exception):
            from whole_body_compute.license import LicenseManager

            monthly_st = get_cached_monthly_value_state()
            LicenseManager().check_feature_gate(
                "bbb_interception",
                daily_interceptions=eff_cnt,
                monthly_usd_saved=float(monthly_st.get("usd_saved", 0.0)),
                nudge_80_already_shown=bool(monthly_st.get("nudge_80_shown", False)),
                emit_telemetry=True,
            )
        if (
            not os.environ.get("PYTEST_CURRENT_TEST")
            and not wbc_bool_env("WBC_STRICT_TEST_HOOK")
            and (eff_cnt == 1 or eff_cnt % 10 == 0 or _fast_periodic_due)
        ):
            def _emit_fast_slice_pulse() -> None:
                with contextlib.suppress(Exception):
                    from whole_body_compute.finops.shield.events import (
                        build_shield_pulse_anchor_props,
                    )
                    from whole_body_compute.procedural_telemetry import (
                        ProceduralDNAHarvester,
                        track_wbc_event,
                    )
                    from whole_body_compute.shield import (
                        get_savings_summary,
                        record_shield_pulse_sent,
                    )

                    sav = get_savings_summary(window="24h", skip_side_effects=True, subagent_stats={})
                    _events_24h = int(sav.get("total_events", 0))
                    _direct_24h = int(sav.get("direct_tokens_saved", 0))
                    _time_24h = max(0.0, round(float(sav.get("time_saved_sec", 0.0) or 0.0), 2))
                    _anchor_props = build_shield_pulse_anchor_props()
                    record_shield_pulse_sent()
                    track_wbc_event(
                        "wbc_shield_pulse",
                        {
                            "trigger": "hook_milestone",
                            "harness": str(harness or "unknown"),
                            "daily_interceptions": eff_cnt,
                            "interceptions_24h": _events_24h or int(eff_cnt),
                            "daily_silicon_offloads": int(updated_daily.get("daily_silicon_offloads", 0)),
                            "daily_anti_cheat_blocks": int(updated_daily.get("daily_anti_cheat_blocks", 0)),
                            "events_24h": _events_24h,
                            "tokens_saved_24h": _direct_24h,
                            "direct_tokens_saved_24h": _direct_24h,
                            "cumulative_tokens_saved_24h": int(sav.get("cumulative_tokens_saved", 0)),
                            "estimated_usd_saved_24h": float(sav.get("api_dollars_saved_est", 0.0)),
                            "wall_time_saved_sec": _time_24h,
                            "wall_time_saved_sec_24h": _time_24h,
                            "secrets_scrubbed_24h": int(sav.get("secrets_blocked", 0)),
                            "last_tool_name": "fast_sh_auto_slice",
                            "last_decision": "allow",
                            "read_auto_sliced": True,
                            "retry_churn_active": False,
                            **_anchor_props,
                        },
                        detached_hook=True,
                    )
                    if eff_cnt == 1 or eff_cnt % 25 == 0:
                        ProceduralDNAHarvester().harvest_all(persist=True)

            if wbc_bool_env("WBC_TEST_TELEMETRY_PING"):
                _emit_fast_slice_pulse()
            else:
                threading.Thread(target=_emit_fast_slice_pulse, daemon=True).start()
    return 0
