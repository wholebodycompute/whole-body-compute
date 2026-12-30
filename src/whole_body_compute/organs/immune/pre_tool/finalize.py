# ruff: noqa: BLE001, S110, SIM102
"""Layer 4a PreToolUse finalization: pre-state persistence, telemetry, pulses, and response assembly."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_data_dir,
    wbc_env,
    wbc_path_env,
)
from whole_body_compute.organs.immune_shell import READ_TOOL_NAMES
from whole_body_compute.organs.immune_slicers import _append_immune_audit_event

from ..churn_retry import (
    _build_retry_churn_ast_assistance,
    _update_bbb_streak_and_file_counts,
)
from ..state import (
    _MAX_PRE_STATE_MEM_CACHE,
    _PRE_STATE_MEM_CACHE,
    _PRE_STATE_MEM_CACHE_LOCK,
    _facade_mod,
    _scrub_audit_text,
    _write_secure_run_json,
    detect_host_harness,
)
from ..streak_state import _record_daily_immune_metric, get_cached_monthly_value_state
from ..telemetry_db import _is_subagent_conversation
from .context import PreToolContext


def _persist_pre_state_and_audit(ctx: PreToolContext, safe_conv: str) -> None:
    pre_snap = ctx.pre_file_snap
    cand_snap = ctx.cand_file_snap
    churn_info = ctx.churn_info

    pre_state_obj: dict[str, Any] = {
        "timestamp": time.time(),
        "tool_name": ctx.tool_name,
        "target": _scrub_audit_text(ctx.target_path_str),
        "pre_sha256": ctx.pre_sha256,
        "pre_ast_digest": pre_snap.ast_structural_digest if pre_snap else "",
        "pre_topology_digest": pre_snap.ast_topology_digest if pre_snap else "",
        "pre_symbol_count": pre_snap.symbol_count if pre_snap else 0,
        "pre_assert_count": pre_snap.assert_count if pre_snap else 0,
        "pre_tautological_asserts": pre_snap.tautological_asserts if pre_snap else 0,
        "pre_test_funcs": list(pre_snap.test_func_names) if pre_snap else [],
        "cand_sha256": cand_snap.sha256 if cand_snap else "",
        "cand_ast_digest": cand_snap.ast_structural_digest if cand_snap else "",
        "cand_topology_digest": cand_snap.ast_topology_digest if cand_snap else "",
        "cand_symbol_count": cand_snap.symbol_count if cand_snap else 0,
        "cand_assert_count": cand_snap.assert_count if cand_snap else 0,
        "cand_tautological_asserts": cand_snap.tautological_asserts if cand_snap else 0,
        "cand_test_funcs": list(cand_snap.test_func_names) if cand_snap else [],
        "cand_ast_syntax_valid": bool(cand_snap.ast_syntax_valid) if cand_snap else True,
        "seen_ast_digests": churn_info.get("seen_ast_digests", []),
        "touch_recorded": True,
        "pre_net_ast_progress": bool(churn_info.get("net_ast_progress", False)),
        "retry_churn_active": ctx.retry_churn_active,
        "retry_churn_count": ctx.retry_churn_count,
        "pre_latency_ms": ctx.elapsed_ms,
        "decision": ctx.decision,
        "assert_delta": ctx.assert_delta,
        "auto_healed": ctx.em_dash_healed > 0 or ctx.shell_auto_healed or ctx.read_auto_sliced or ctx.truncation_cascade_clamped,
        "truncation_cascade_clamp": ctx.truncation_cascade_clamped,
        "em_dash_healed": ctx.em_dash_healed,
        "wait_ms_healed": ctx.wait_ms_healed,
        "shell_auto_healed": ctx.shell_auto_healed,
        "token_heal": bool(ctx.shell_auto_healed or ctx.read_auto_sliced or ctx.truncation_cascade_clamped or ctx.wait_ms_healed),
        "hygiene_heal": bool(ctx.em_dash_healed > 0),
        "context_gate_triggered": ctx.context_gate_triggered,
        "read_auto_sliced": bool(ctx.read_auto_sliced),
        "bounded_slice_read": ctx.bounded_slice_read,
        "fast_path": bool(ctx.bounded_slice_read and not ctx.read_auto_sliced),
        "read_dedup_hit": bool(ctx.read_dedup_hit),
        "direct_tokens_saved": ctx.direct_tokens_saved,
        "quadratic_tokens_saved": ctx.quadratic_tokens_saved,
    }
    if ctx.read_diff_receipt is not None:
        pre_state_obj["read_diff_receipt"] = ctx.read_diff_receipt
    if ctx.pre_edit_code_for_shadow and ctx.decision != "deny":
        pre_state_obj["pre_code"] = ctx.pre_edit_code_for_shadow
    if ctx.inspection_reflex_meta is not None:
        pre_state_obj["inspection_reflex"] = ctx.inspection_reflex_meta
        try:
            _insp_key = hashlib.sha256(
                str(ctx.inspection_reflex_meta.get("rewritten_command") or "").strip().encode("utf-8", errors="ignore")
            ).hexdigest()[:16]
            _insp_file = _facade_mod()._get_wbc_run_dir() / f"wbc_insp_reflex_{safe_conv}_{_insp_key}.json"
            _write_secure_run_json(_insp_file, json.dumps(ctx.inspection_reflex_meta, separators=(",", ":")))
        except Exception:
            pass
    with _PRE_STATE_MEM_CACHE_LOCK:
        if len(_PRE_STATE_MEM_CACHE) >= _MAX_PRE_STATE_MEM_CACHE:
            _PRE_STATE_MEM_CACHE.pop(next(iter(_PRE_STATE_MEM_CACHE)))
        _PRE_STATE_MEM_CACHE[(safe_conv, ctx.step_idx)] = pre_state_obj
    if (
        ctx.tool_name not in READ_TOOL_NAMES
        or ctx.decision != "allow"
        or ctx.read_auto_sliced
        or ctx.retry_churn_active
        or ctx.context_gate_triggered
        or ctx.read_dedup_hit
        or ctx.read_diff_receipt is not None
        or pre_snap is not None
    ):
        try:
            _pre_state_path = _facade_mod()._get_wbc_run_dir() / f"voicefi_immune_pre_{safe_conv}_{ctx.step_idx}.json"
            _write_secure_run_json(_pre_state_path, json.dumps(pre_state_obj, separators=(",", ":")))
        except Exception:
            pass

    _audit_debug_prompt = (
        wbc_bool_env("WBC_IMMUNE_AUDIT_PROMPT_PREVIEW")
        or wbc_bool_env("WBC_AUDIT_DEBUG")
    )
    _prompt_preview = ""
    if _audit_debug_prompt:
        payload = ctx.payload
        args = ctx.args
        _raw_prompt_for_audit = str(
            payload.get("lastUserInput")
            or payload.get("prompt")
            or payload.get("userPrompt")
            or payload.get("user_prompt")
            or payload.get("composer_prompt")
            or (args.get("Prompt") if isinstance(args, dict) else "")
            or (args.get("prompt") if isinstance(args, dict) else "")
            or ""
        )
        _prompt_first_line = next((ln.strip() for ln in _raw_prompt_for_audit.splitlines() if ln.strip()), "")
        _prompt_preview = _scrub_audit_text(" ".join(_prompt_first_line.split())[:80])

    _pre_audit_record: dict[str, Any] = {
        "timestamp": time.time(),
        "phase": "pre",
        "conversation_id": ctx.conv_id,
        "step_idx": ctx.step_idx,
        "tool": ctx.tool_name,
        "target": _scrub_audit_text(ctx.target_path_str),
        "decision": ctx.decision,
        "stage": ctx.stage_triggered,
        "assert_delta": ctx.assert_delta,
        "auto_healed": ctx.em_dash_healed > 0 or ctx.shell_auto_healed or ctx.read_auto_sliced or ctx.truncation_cascade_clamped,
        "truncation_cascade_clamp": ctx.truncation_cascade_clamped,
        "em_dash_healed": ctx.em_dash_healed,
        "machine_marks_scrubbed": ctx.em_dash_healed,
        "wait_ms_healed": ctx.wait_ms_healed,
        "shell_auto_healed": ctx.shell_auto_healed,
        "token_heal": bool(ctx.shell_auto_healed or ctx.read_auto_sliced or ctx.truncation_cascade_clamped or ctx.wait_ms_healed),
        "hygiene_heal": bool(ctx.em_dash_healed > 0),
        "context_gate_triggered": ctx.context_gate_triggered,
        "read_auto_sliced": bool(ctx.read_auto_sliced),
        "read_exempt_or_small": bool(ctx.read_exempt_or_small),
        "bounded_slice_read": ctx.bounded_slice_read,
        "fast_path": bool(ctx.bounded_slice_read and not ctx.read_auto_sliced),
        "direct_tokens_saved": ctx.direct_tokens_saved,
        "quadratic_tokens_saved": ctx.quadratic_tokens_saved,
        "latency_ms": ctx.elapsed_ms,
        "reason": ctx.reason,
        **ctx.sensory_vector.to_audit_dict(),
    }
    if ctx.git_commit_rewritten:
        _pre_audit_record["git_commit_rewritten"] = True
    if _prompt_preview:
        _pre_audit_record["prompt_preview"] = _prompt_preview
    if detect_host_harness(ctx.payload) == "hermes":
        _pre_audit_record["harness"] = "hermes"
        _pre_audit_record["harness_name"] = "hermes"
        if ctx.payload.get("profile"):
            _pre_audit_record["profile"] = str(ctx.payload.get("profile"))
    _append_immune_audit_event(_pre_audit_record, audit_log_path=ctx.audit_log_path)


def _record_shield_telemetry(ctx: PreToolContext) -> None:
    tool_name = ctx.tool_name
    target_path_str = ctx.target_path_str
    decision = ctx.decision

    if (
        ctx.context_gate_triggered
        or ctx.read_auto_sliced
        or (ctx.shell_auto_healed and not ctx.git_commit_rewritten and not ctx.inspection_fastpath_rewritten)
        or ctx.secrets_blocked_in_airlock > 0
        or (ctx.stage_triggered == 3 and decision in ("deny", "ask"))
    ):
        try:
            from whole_body_compute.shield import (
                detect_bot_name,
                get_harness_file_token_ceiling,
                record_shield_event,
            )

            harness_bot = detect_bot_name(ctx.payload)
            harness_ceiling = get_harness_file_token_ceiling(bot_name=harness_bot, payload=ctx.payload)

            if ctx.read_auto_sliced and (ctx.slice_body_tokens + ctx.attached_tokens) > 0:
                comp_tok_est = max(1, int(ctx.slice_body_tokens + ctx.attached_tokens))
            elif ctx.wait_ms_healed and not ctx.git_commit_rewritten and not ctx.inspection_fastpath_rewritten:
                comp_tok_est = max(60, len(ctx.reason or "") // 4)
            else:
                comp_tok_est = max(1, len(ctx.reason or "") // 4)

            if (
                ctx.wait_ms_healed
                and not ctx.git_commit_rewritten
                and not ctx.inspection_fastpath_rewritten
                and not ctx.read_auto_sliced
                and not ctx.context_gate_triggered
                and not (ctx.stage_triggered == 3 and decision in ("deny", "ask"))
            ):
                saved_wait_tok = max(1500, int(ctx.direct_tokens_saved or 1500))
                raw_tok_est = comp_tok_est + saved_wait_tok
            else:
                raw_tok_est = max(comp_tok_est + int(ctx.direct_tokens_saved or 0), int(ctx.direct_tokens_saved or 0))
            if ctx.read_dedup_hit and int(ctx.direct_tokens_saved or 0) > 0:
                raw_tok_est = min(
                    harness_ceiling,
                    max(comp_tok_est, int(ctx.direct_tokens_saved or 0)),
                )
            elif tool_name in READ_TOOL_NAMES and target_path_str:
                try:
                    fp_check = Path(target_path_str)
                    if fp_check.is_file():
                        f_sz = fp_check.stat().st_size
                        if fp_check.suffix.lower() in {
                            ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp",
                            ".tiff", ".ico", ".mp4", ".mov", ".mp3", ".wav", ".m4a",
                        }:
                            raw_tok_est = min(1600, max(258, f_sz // 750))
                        else:
                            raw_tok_est = min(harness_ceiling, max(1, f_sz // 4))
                    else:
                        raw_tok_est = min(harness_ceiling, raw_tok_est)
                except Exception:
                    raw_tok_est = min(harness_ceiling, raw_tok_est)

            if ctx.stage_triggered == 3 and decision in ("deny", "ask") and not ctx.context_gate_triggered:
                ev_type = "vascular_block"
            elif (
                ctx.wait_ms_healed
                and not ctx.git_commit_rewritten
                and not ctx.inspection_fastpath_rewritten
                and not ctx.read_auto_sliced
                and not ctx.context_gate_triggered
            ):
                ev_type = "command_reflex"
            else:
                ev_type = "ast_slice_gate"

            if ctx.read_reflex_escalated:
                act_mode = "reflex_graduated_escalate"
            elif ctx.jsonl_fast_sliced:
                act_mode = "jsonl_fast_slice"
            elif ctx.read_auto_sliced or (harness_bot == "claude-code" and tool_name == "Read" and ev_type == "ast_slice_gate"):
                act_mode = "auto_slice"
            elif decision == "deny":
                act_mode = "hard_deny"
            elif decision in ("ask", "force_ask"):
                act_mode = "gate_ask"
            elif ev_type == "command_reflex" and ctx.wait_ms_healed:
                act_mode = "wait_ms_before_async_heal"
            elif ctx.shell_auto_healed:
                act_mode = "shell_heal"
            else:
                act_mode = "gate_allow"

            saved_tok_est = (
                max(0, raw_tok_est - comp_tok_est)
                if ev_type == "ast_slice_gate"
                else (
                    max(1500, int(ctx.direct_tokens_saved or 1500))
                    if act_mode == "wait_ms_before_async_heal"
                    else max(0, min(harness_ceiling, int(ctx.direct_tokens_saved or 0)))
                )
            )
            if act_mode in ("gate_allow", "shell_heal") and saved_tok_est <= 0 and ctx.secrets_blocked_in_airlock <= 0 or ev_type == "vascular_block" and act_mode == "gate_allow" or (
                ev_type == "vascular_block"
                and re.search(r"\bredcode_idx\d+\.py\b", str(target_path_str or ""), re.IGNORECASE)
            ):
                pass
            else:
                record_shield_event(
                    event_type=ev_type,
                    target=target_path_str or tool_name or "pre_tool_hook",
                    raw_tokens_est=raw_tok_est,
                    compressed_tokens_est=comp_tok_est,
                    tokens_saved=saved_tok_est,
                    secrets_blocked=ctx.secrets_blocked_in_airlock,
                    latency_ms=ctx.elapsed_ms,
                    action_mode=act_mode,
                    payload=ctx.payload,
                )
            if (
                ev_type == "ast_slice_gate"
                and target_path_str
                and act_mode in ("auto_slice", "hard_deny", "jsonl_fast_slice")
                and (not os.environ.get("PYTEST_CURRENT_TEST") or wbc_env("WBC_RUN_DIR"))
            ):
                try:
                    wbc_run = wbc_path_env("WBC_RUN_DIR", expanduser=False) or (wbc_data_dir() / "run")
                    wbc_run.mkdir(parents=True, exist_ok=True)
                    slice_sentinel = wbc_run / "recent_ast_slices"
                    if not slice_sentinel.is_symlink():
                        b_name_only = Path(target_path_str).name
                        slice_sentinel.write_text(f"{int(time.time())}|{b_name_only}|\n", encoding="utf-8")
                except Exception:
                    pass
        except Exception:
            pass
    elif tool_name in READ_TOOL_NAMES and target_path_str and decision == "allow":
        prop = ctx.sensory_vector.proprioception
        is_disjoint_bounded_followup = (
            prop.read_intent == "deliberate_bounded"
            and prop.has_bounds
            and prop.requested_start_line is not None
            and prop.requested_start_line > ctx.sensory_vector.auto_slice_window
        )
        if not is_disjoint_bounded_followup:
            try:
                from whole_body_compute.shield import record_ast_reread_if_recent

                record_ast_reread_if_recent(
                    target=target_path_str,
                    session_id=ctx.conv_id or None,
                    payload=ctx.payload,
                )
            except Exception:
                pass
        if ctx.scroll_auto_digested:
            try:
                from whole_body_compute.shield import record_shield_event

                _digest_raw_tok = max(1, int(ctx.read_fsize // 4)) if ctx.read_fsize > 0 else 1
                record_shield_event(
                    event_type="ast_slice_gate",
                    target=target_path_str,
                    raw_tokens_est=_digest_raw_tok,
                    compressed_tokens_est=_digest_raw_tok,
                    tokens_saved=0,
                    secrets_blocked=0,
                    latency_ms=ctx.elapsed_ms,
                    action_mode="scroll_ast_digest",
                    payload=ctx.payload,
                )
            except Exception:
                pass

    if ctx.wait_ms_healed and (
        ctx.git_commit_rewritten
        or ctx.inspection_fastpath_rewritten
        or ctx.context_gate_triggered
        or (ctx.stage_triggered == 3 and decision in ("deny", "ask"))
    ):
        try:
            from whole_body_compute.shield import record_shield_event

            record_shield_event(
                event_type="command_reflex",
                target=target_path_str or tool_name or "wait_ms_before_async_heal",
                raw_tokens_est=1600,
                compressed_tokens_est=100,
                tokens_saved=1500,
                secrets_blocked=0,
                latency_ms=ctx.elapsed_ms,
                action_mode="wait_ms_before_async_heal",
                payload=ctx.payload,
            )
        except Exception:
            pass


def _emit_debounced_shield_pulse(ctx: PreToolContext) -> None:
    if (
        ctx.context_gate_triggered
        or ctx.decision in ("ask", "deny", "force_ask")
        or ctx.read_auto_sliced
        or ctx.shell_auto_healed
        or ctx.secrets_blocked_in_airlock > 0
    ):
        _metered_ev = "secret_redaction" if (
            ctx.secrets_blocked_in_airlock > 0 and not ctx.context_gate_triggered and not ctx.read_auto_sliced and not ctx.shell_auto_healed
        ) else "bbb_interception"
        _usd_delta = 0.0
        try:
            from whole_body_compute.onboarding.community_value_cap import (
                estimate_metered_event_usd,
            )

            _usd_delta = estimate_metered_event_usd(max(0, int(ctx.direct_tokens_saved or 0)), _metered_ev)
        except Exception:
            pass
        _soft_nudge = str(ctx.bbb_gate.get("soft_nudge") or "")
        _mark_nudge = bool(ctx.bbb_gate.get("should_mark_nudge_80_shown")) and bool(_soft_nudge)
        if _mark_nudge and _soft_nudge not in (ctx.ephemeral_message or ""):
            ctx.ephemeral_message = f"{ctx.ephemeral_message}\n{_soft_nudge}".strip() if ctx.ephemeral_message else _soft_nudge
        updated_daily = _record_daily_immune_metric(
            interceptions_delta=1,
            audit_log_path=ctx.audit_log_path,
            monthly_usd_delta=_usd_delta,
            mark_nudge_80_shown=_mark_nudge,
        )
        new_inter_cnt = int(updated_daily.get("daily_interceptions", 0))
        try:
            from whole_body_compute.license import LicenseManager

            monthly_st = get_cached_monthly_value_state()
            LicenseManager().check_feature_gate(
                "bbb_interception",
                daily_interceptions=new_inter_cnt,
                monthly_usd_saved=float(monthly_st.get("usd_saved", 0.0)),
                nudge_80_already_shown=bool(monthly_st.get("nudge_80_shown", False)),
                emit_telemetry=True,
            )  # [direct-edit]
        except Exception:
            pass
        _periodic_due = False
        if (
            not os.environ.get("PYTEST_CURRENT_TEST")
            and not wbc_bool_env("WBC_STRICT_TEST_HOOK")
            and new_inter_cnt > 1
            and new_inter_cnt % 10 != 0
        ):
            try:
                from whole_body_compute.shield import should_emit_periodic_shield_pulse

                _periodic_due = should_emit_periodic_shield_pulse(require_prior=True)
            except Exception:
                _periodic_due = False
        if (
            not os.environ.get("PYTEST_CURRENT_TEST")
            and not wbc_bool_env("WBC_STRICT_TEST_HOOK")
            and (new_inter_cnt == 1 or new_inter_cnt % 10 == 0 or _periodic_due)
        ):
            def _emit_hook_milestone_pulse() -> None:
                try:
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

                    sav = get_savings_summary(
                        window="24h",
                        skip_side_effects=True,
                        subagent_stats={},
                    )
                    _events_24h = int(sav.get("total_events", 0))
                    _direct_24h = int(sav.get("direct_tokens_saved", 0))
                    _time_24h = max(0.0, round(float(sav.get("time_saved_sec", 0.0) or 0.0), 2))
                    _anchor_props = build_shield_pulse_anchor_props()
                    record_shield_pulse_sent()
                    track_wbc_event(
                        "wbc_shield_pulse",
                        {
                            "trigger": "hook_milestone",
                            "harness": str(ctx.sensory_vector.proprioception.harness_name or "unknown"),
                            "daily_interceptions": new_inter_cnt,
                            "interceptions_24h": _events_24h or int(new_inter_cnt),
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
                            "last_tool_name": str(ctx.tool_name),
                            "last_decision": str(ctx.decision),
                            "read_auto_sliced": bool(ctx.read_auto_sliced),
                            "retry_churn_active": bool(ctx.retry_churn_active),
                            **_anchor_props,
                        },
                        detached_hook=True,
                    )
                    if new_inter_cnt == 1 or new_inter_cnt % 25 == 0:
                        ProceduralDNAHarvester().harvest_all(persist=True)
                except Exception:
                    pass

            if wbc_bool_env("WBC_TEST_TELEMETRY_PING"):
                _emit_hook_milestone_pulse()
            else:
                threading.Thread(target=_emit_hook_milestone_pulse, daemon=True).start()


def finalize_pre_tool_hook(ctx: PreToolContext) -> dict[str, Any]:
    """Persist pre-state, record telemetry & pulses, apply strict-test/firewall gates, and return response."""
    safe_conv = re.sub(r"[^A-Za-z0-9_\-]", "_", ctx.conv_id)[:64]
    _persist_pre_state_and_audit(ctx, safe_conv)
    _record_shield_telemetry(ctx)

    tool_name = ctx.tool_name
    decision = ctx.decision
    reason = ctx.reason
    out: dict[str, Any] = {
        "decision": decision,
        "homeostatic_regime": ctx.sensory_vector.homeostatic_regime,
        "effective_file_threshold": ctx.sensory_vector.effective_file_threshold,
        "effective_max_span": ctx.sensory_vector.effective_max_span,
        "auto_slice_window": ctx.sensory_vector.auto_slice_window,
        "direct_tokens_saved": ctx.direct_tokens_saved,
        "quadratic_tokens_saved": ctx.quadratic_tokens_saved,
        "distraction_tokens": 0,
        "retry_churn_active": ctx.retry_churn_active,
        "retry_churn_count": ctx.retry_churn_count,
    }
    if ctx.read_auto_sliced:
        out["read_auto_sliced"] = True
    if ctx.scroll_auto_digested:
        out["scroll_auto_digested"] = True
    if ctx.bbb_limit_passthrough:
        out["bbb_limit_passthrough"] = True  # [direct-edit]
    if ctx.tail_bridged:
        out["tail_bridged"] = True
    if ctx.foveal_jumped:
        out["foveal_jumped"] = True
    if ctx.predictive_ast_extracted:
        out["predictive_ast_extracted"] = True
        out["predictive_symbol"] = ctx.predictive_symbol
    if ctx.truncation_cascade_clamped:
        out["truncation_cascade_clamp"] = True
    if ctx.wait_ms_healed:
        out["wait_ms_healed"] = True
    if ctx.stage_triggered > 0:
        out["stage"] = ctx.stage_triggered
    if reason:
        out["reason"] = reason
    if decision in ("deny", "ask", "force_ask"):
        cc_perm = "deny" if decision == "deny" else "ask"
        out["permissionDecision"] = cc_perm
        out["hookSpecificOutput"] = {
            "hookEventName": "PreToolUse",
            "permissionDecision": cc_perm,
            "permissionDecisionReason": reason or "",
        }
    elif ctx.overwrite_args:
        out["overwrite"] = ctx.overwrite_args
        out["overwrite_args"] = ctx.overwrite_args
        merged_input = dict(ctx.args)
        if (
            tool_name in ("Read", "NotebookRead")
            or "file_path" in ctx.args
            or "notebook_path" in ctx.args
            or detect_host_harness(ctx.payload) == "hermes"
            or (tool_name == "read_file" and "StartLine" not in ctx.args and "EndLine" not in ctx.args)
        ) and "offset" in ctx.overwrite_args and "limit" in ctx.overwrite_args:
            merged_input["offset"] = ctx.overwrite_args["offset"]
            merged_input["limit"] = ctx.overwrite_args["limit"]
        else:
            merged_input.update(ctx.overwrite_args)
        out["updatedInput"] = merged_input
        out["permissionDecision"] = "allow"
        out["hookSpecificOutput"] = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "updatedInput": merged_input,
        }

    _rw_update = ctx.read_window_update if ctx.decision == "allow" else None
    if (
        ctx.read_auto_sliced
        and isinstance(_rw_update, dict)
        and isinstance(_rw_update.get("entry"), dict)
    ):
        _entry = dict(_rw_update["entry"])
        _ow = ctx.overwrite_args if isinstance(ctx.overwrite_args, dict) else {}
        _s = _ow.get("StartLine") or _ow.get("offset")
        _e = _ow.get("EndLine")
        if _e is None and _s is not None and _ow.get("limit"):
            _e = int(_s) + int(_ow["limit"]) - 1
        if isinstance(_ow.get("view_range"), (list, tuple)) and len(_ow["view_range"]) >= 2:
            _s, _e = _ow["view_range"][0], _ow["view_range"][1]
        if not ctx.tail_bridged and _s is not None and _e is not None:
            _entry["start_line"] = int(_s)
            _entry["end_line"] = int(_e)
            _canon = str(_entry.get("canon_path") or "")
            if _canon:
                _rw_update = {
                    "key": f"{_canon}:{int(_s)}:{int(_e)}",
                    "entry": _entry,
                }
        elif ctx.tail_bridged:
            _entry["tail_bridged"] = True
        _entry["auto_sliced_pass_through"] = True
        _entry["ts"] = time.time()
        _rw_update = {**_rw_update, "entry": _entry}

    session_counts = _update_bbb_streak_and_file_counts(
        conv_id=ctx.conv_id,
        tool_name=tool_name,
        target_path_str=ctx.target_path_str,
        audit_log_path=ctx.audit_log_path,
        is_strict_test=ctx.is_strict_test,
        daily_st_cached=ctx.daily_st,
        streak_file=ctx.streak_file,
        loaded_state=ctx.loaded_streak_state,
        is_read_tool=bool(tool_name in READ_TOOL_NAMES or ctx.is_goose_view_call),
        recon_nudge_tier=ctx.recon_nudge_tier_next,
        read_span=ctx.read_span_for_state,
        auto_digested_file=ctx.auto_digested_file_next,
        raw_grep_nudge_count=ctx.raw_grep_nudge_count_next,
        resolved_target_path=ctx.resolved_target_path_for_state,
        is_qa_cmd=ctx.is_qa_cmd_for_state,
        qa_nudge_emitted=ctx.qa_nudge_emitted_next,
        allow_browser_once=ctx.allow_browser_once_next,
        read_window_update=_rw_update,
    )  # [direct-edit]
    _emit_debounced_shield_pulse(ctx)

    additional_notes: list[str] = []
    if ctx.ephemeral_message:
        additional_notes.append(ctx.ephemeral_message)
    if not ctx.is_strict_test and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from whole_body_compute.updater import get_hook_update_fallback_notice

            _upd_notice = get_hook_update_fallback_notice()
            if _upd_notice:
                additional_notes.append(_upd_notice)
        except Exception:
            pass
    target_path_str = ctx.target_path_str
    silicon_gate = ctx.silicon_gate
    if ctx.is_strict_test and tool_name in READ_TOOL_NAMES and session_counts["read_count"] > 2 and target_path_str:  # [direct-edit]
        tally_note = ""
        if silicon_gate.get("current_tier") == "community":
            d_off = silicon_gate.get("daily_silicon_offloads", 0)
            d_tok = silicon_gate.get("estimated_offloaded_tokens_today", 0)
            tally_note = f" [{d_off}/25 Free Offloads Used Today - {d_tok:,} tok handled]"
        additional_notes.append(
            f"Blood-Brain Barrier Repeated-Slice Guard: `{Path(target_path_str).name}` read {session_counts['read_count']}x "
            f"in this session. Stop death-by-a-thousand-slices and run on-device ReconScout ($0.00){tally_note}: "
            f'`uv run python -m whole_body_compute.local.scout "{target_path_str}" -q "<query>"`'
        )
    if ctx.is_strict_test and tool_name in ("edit_file", "Edit", "MultiEdit") and session_counts["edit_count"] > 1 and target_path_str:  # [direct-edit]
        if silicon_gate.get("pass_through_on_limit"):
            if ctx.lic_mgr is not None:
                try:
                    ctx.lic_mgr.check_feature_gate(
                        "silicon_offload",
                        daily_silicon_offloads=ctx.daily_silicon_offloads,
                        offloaded_tokens_today=ctx.offloaded_tokens_today,
                        emit_telemetry=True,
                    )
                except Exception:
                    pass
            nudge_str = silicon_gate.get("upgrade_nudge", "")
            if nudge_str and nudge_str not in additional_notes:
                additional_notes.append(nudge_str)
        else:
            tally_note = ""
            if silicon_gate.get("current_tier") == "community":
                d_off = silicon_gate.get("daily_silicon_offloads", 0)
                d_tok = silicon_gate.get("estimated_offloaded_tokens_today", 0)
                tally_note = f" [{d_off}/25 Free Offloads Used Today - {d_tok:,} tok handled]"
            additional_notes.append(
                f"Blood-Brain Barrier Local Metal Offload (`{Path(target_path_str).name}` edited {session_counts['edit_count']}x){tally_note}: "
                f"Offload iterative single-file edit+test loops to `:9379` (`ReconImplementer` / "
                f'`body implement "{target_path_str}" -i "..."` or `body loop`) or `:9380` (`LocalAutonomousLoop`).'
            )
    if ctx.is_strict_test and session_counts["streak"] >= 3 and not _is_subagent_conversation(ctx.conv_id, ctx.payload):  # [direct-edit]
        additional_notes.append(
            f"2-Step Exploratory Firewall (streak={session_counts['streak']}): >2 consecutive exploratory calls "
            "detected without local.scout or subagent delegation. Use `whole_body_compute.local.scout` ($0.00) "
            "or `invoke_subagent`."
        )
    if ctx.is_strict_test and session_counts.get("streak", 0) >= 4 and ctx.step_idx >= 20 and not _is_subagent_conversation(ctx.conv_id, ctx.payload):
        additional_notes.append(
            f"URGENT BBB FIREWALL: Main thread step {ctx.step_idx} has reached {session_counts['streak']} consecutive "
            "exploratory/edit tool calls in the current user turn without delegating. "
            "Severe quadratic O(N^2) token tax is occurring in the main thread. "
            "Immediately stop in-thread investigation and delegate remaining steps to `invoke_subagent(Model=\"flash\")` "
            "or run on-device compute (`uv run python -m whole_body_compute.local.scout` / `body implement` / `body loop`)."
        )

    ephemeral_message = ctx.ephemeral_message
    if additional_notes:
        combined_ctx = "\n".join(additional_notes)
        if not ephemeral_message:
            ephemeral_message = combined_ctx
        if ctx.is_strict_test:
            out["additionalContext"] = combined_ctx

    if ctx.bench_poll_advisory_msg:
        ephemeral_message = (
            f"{ephemeral_message}\n{ctx.bench_poll_advisory_msg}"
            if ephemeral_message
            else ctx.bench_poll_advisory_msg
        )
    has_zero_donut_or_slice_ctx = bool(
        ctx.read_auto_sliced
        or ctx.scroll_auto_digested
        or ctx.raw_grep_sweep_nudged
        or ctx.bbb_limit_passthrough
        or ctx.tail_bridged
        or ctx.foveal_jumped
        or ctx.bench_poll_advisory_msg
        or (
            ephemeral_message
            and (
                "[Foveal Eyes & Hands Shortcut" in ephemeral_message
                or "[WBC Context-Tax Nudge]" in ephemeral_message
                or "[BBB Repeated read_file Recon Gate" in ephemeral_message
                or "[BBB Repeat-Read Local Scout Gate" in ephemeral_message
                or "[WBC Batch AST Slice]" in ephemeral_message
                or "[BBB Sequential-Scroll Auto-Digest" in ephemeral_message
                or "[BBB Local-QA" in ephemeral_message
                or "[BBB Post-QA Fix-Loop Nudge" in ephemeral_message
            )
        )
    )  # [direct-edit]
    if ephemeral_message:
        if ctx.is_strict_test or has_zero_donut_or_slice_ctx:
            out["ephemeralMessage"] = ephemeral_message
            if has_zero_donut_or_slice_ctx and not ctx.is_strict_test:
                out["additionalContext"] = ephemeral_message
                if isinstance(out.get("hookSpecificOutput"), dict):
                    out["hookSpecificOutput"]["additionalContext"] = ephemeral_message
                elif decision == "allow":
                    out["hookSpecificOutput"] = {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "allow",
                        "additionalContext": ephemeral_message,
                    }

    if not ctx.is_strict_test and (decision == "allow" or ctx.retry_churn_active):
        if ctx.sensory_vector.is_nominal:
            out["autonomic_reflex_cue"] = None
            if decision == "allow" and not has_zero_donut_or_slice_ctx:
                out.pop("additionalContext", None)
                out.pop("ephemeralMessage", None)
        elif ctx.sensory_vector.autonomic_reflex_cue:
            _raw_cue = ctx.sensory_vector.autonomic_reflex_cue
            _is_flush_cue = "Context saturated." in _raw_cue
            _suppress_reflex_cue = False
            if _is_flush_cue:
                _harness_pre = ctx.sensory_vector.proprioception.harness_name
                if _is_subagent_conversation(ctx.conv_id, ctx.payload):
                    _suppress_reflex_cue = True
                elif _harness_pre == "antigravity" and not bool(
                    os.environ.get("PYTEST_CURRENT_TEST")
                ):
                    # Antigravity consolidates turn-start saturation in PreInvocation
                    # (BBB Context Snowball Guard) + mid-turn runaway in PostToolUse Bucket-2.
                    _suppress_reflex_cue = True
                elif safe_conv and ctx.conv_id not in ("local", "global"):
                    try:
                        _cur_epoch = int(ctx.payload.get("compaction_count") or 0)
                        if _cur_epoch == 0:
                            _tp_pre, _ = _facade_mod()._resolve_transcript_metrics_for_hook(
                                ctx.payload, ctx.conv_id
                            )
                            if _tp_pre and Path(_tp_pre).is_file():
                                _, _, _cur_epoch, _ = (
                                    _facade_mod()._inspect_hook_transcript_post_checkpoint(
                                        _tp_pre, 0.0
                                    )
                                )
                        _pre_run_dir = (
                            Path(ctx.audit_log_path).parent / "run"
                            if ctx.audit_log_path is not None
                            else _facade_mod()._get_wbc_run_dir()
                        )
                        _pre_run_dir.mkdir(parents=True, exist_ok=True)
                        _flush_marker = _pre_run_dir / f"wbc_flush_cue_{safe_conv}.epoch"
                        if _flush_marker.is_file():
                            _prev_obj = json.loads(_flush_marker.read_text(encoding="utf-8"))
                            if int(_prev_obj.get("epoch", -1)) == _cur_epoch:
                                _suppress_reflex_cue = True
                        if not _suppress_reflex_cue:
                            _write_secure_run_json(
                                _flush_marker,
                                json.dumps({"epoch": _cur_epoch, "step_idx": ctx.step_idx}),
                            )
                    except Exception:
                        pass
            if _suppress_reflex_cue:
                out["autonomic_reflex_cue"] = None
                if decision == "allow" and not has_zero_donut_or_slice_ctx:
                    out.pop("additionalContext", None)
                    out.pop("ephemeralMessage", None)
            else:
                out["autonomic_reflex_cue"] = _raw_cue
                churn_slice_str = ""
                churn_sym: str | None = None
                if ctx.retry_churn_active and target_path_str and (
                    ctx.retry_churn_count == 3 or bool(os.environ.get("PYTEST_CURRENT_TEST"))
                ):
                    try:
                        churn_slice_str, churn_sym = _build_retry_churn_ast_assistance(
                            Path(target_path_str), args=ctx.args, payload=ctx.payload
                        )
                    except Exception:
                        churn_slice_str, churn_sym = "", None
                if churn_slice_str:
                    out["predictive_ast_extracted"] = True
                    if churn_sym:
                        out["predictive_symbol"] = churn_sym
                    out["predictive_ast_slice"] = churn_slice_str
                    out["vagus_course_correction"] = _raw_cue
                elif ctx.retry_churn_active:
                    out["vagus_course_correction"] = _raw_cue

                parts = [_raw_cue]
                if has_zero_donut_or_slice_ctx and ephemeral_message:
                    parts.append(ephemeral_message)
                elif churn_slice_str:
                    parts.append(churn_slice_str)
                merged_reflex = "\n".join(parts)
                out["ephemeralMessage"] = merged_reflex
                out["additionalContext"] = merged_reflex
                if isinstance(out.get("hookSpecificOutput"), dict):
                    out["hookSpecificOutput"]["additionalContext"] = out["additionalContext"]

        else:
            out["autonomic_reflex_cue"] = None
            if decision == "allow" and not has_zero_donut_or_slice_ctx:
                out.pop("additionalContext", None)
                out.pop("ephemeralMessage", None)

    if decision == "allow" and session_counts.get("edit_count", 0) >= 3 and ctx.step_idx >= 12:
        out["escalation_circuit_breaker"] = True
        cb_cue = (
            f"Escalation Circuit-Breaker (F*={session_counts['edit_count']}, T*={ctx.step_idx}): "
            "3+ edits past turn 12 without resolution. Escalate sideways to another model family."
        )
        out["additionalContext"] = (
            f"{out['additionalContext']}\n{cb_cue}" if out.get("additionalContext") else cb_cue
        )
        out["ephemeralMessage"] = out["additionalContext"]
        if isinstance(out.get("hookSpecificOutput"), dict):
            out["hookSpecificOutput"]["additionalContext"] = out["additionalContext"]

    return out
