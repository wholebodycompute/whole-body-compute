# ruff: noqa: BLE001, S110
"""Layer 3: PreInvocation hook handler and deterministic verification gate recorder."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env, wbc_str_env
from whole_body_compute.organs.immune_slicers import _append_immune_audit_event

from .airlock import _build_preinv_url_reflex, _pop_preinv_context
from .state import (
    _compute_exploratory_streak,
    _facade_mod,
    _get_wbc_run_dir,
    _is_mlx_implementer_online,
    _read_tail_lines,
    _scrub_audit_text,
    detect_host_harness,
)
from .streak_state import _record_qa_failure_in_streak
from .telemetry_db import (
    _fast_upsert_session_context_telemetry,
    _is_subagent_conversation,
)
from .transcript_csi import (
    _check_and_mark_csi_bucket,
    _inspect_hook_transcript_post_checkpoint,
    _inspect_preinv_user_turn_state,
    _inspect_root_snowball_metrics,
    _is_btw_side_thread,
    _resolve_transcript_metrics_for_hook,
)

_PLAN_INTENT_RE = lazy_compile(
    r'(?:^|[\s\'"])/plan\b|\b(?:implementation\s+plan|(?:create|design|make|write|draft|build)\s+(?:a\s+)?plan|plan\s+(?:for|out)|architect)\b',
    re.IGNORECASE,
)


def run_ide_pre_invocation_hook(
    payload: dict[str, Any],
    audit_log_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Antigravity `PreInvocation` Hook Handler.
    Checks conversation step count, transcript footprint, and exploratory tool streak
    before the model runs and injects zero-footprint `ephemeralMessage` / `systemMessage` shields.
    """
    t0 = time.perf_counter()
    conv_id = str(
        payload.get("conversationId")
        or payload.get("conversation_id")
        or payload.get("session_id")
        or "local"
    )
    steps = int(payload.get("initialNumSteps", payload.get("stepIdx", 0)) or 0)
    transcript_path_str, transcript_kb = _resolve_transcript_metrics_for_hook(payload, conv_id)

    explicit_streak = int(
        payload.get("exploratory_streak") or payload.get("exploratoryStreak") or 0
    )
    computed_streak = _compute_exploratory_streak(
        conv_id=conv_id,
        audit_log_path=audit_log_path,
        transcript_path_str=transcript_path_str,
    )
    exploratory_streak = max(explicit_streak, computed_streak)
    is_strict_test = bool(  # [direct-edit]
        os.environ.get("PYTEST_CURRENT_TEST")
        or wbc_bool_env("WBC_STRICT_TEST_HOOK")
    ) and not (
        wbc_bool_env("WBC_SUBCONSCIOUS_FIREWALL")
        or bool(payload.get("subconscious_firewall"))
    )
    is_subagent = _is_subagent_conversation(conv_id, payload)  # [direct-edit]
    if not is_subagent and not is_strict_test:
        agy_conv_id = str(
            os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
            or payload.get("conversationId")
            or payload.get("conversation_id")
            or ""
        ).strip()
        detected_harness = detect_host_harness(payload)
        is_agy_harness = (
            detected_harness in ("antigravity", "generic")
            and detected_harness not in ("claude_code", "cursor", "hermes", "grok")
            and (
                "conversationId" in payload
                or bool(os.environ.get("ANTIGRAVITY_CONVERSATION_ID"))
                or bool(os.environ.get("ANTIGRAVITY_CSRF_TOKEN"))
            )
        )
        if (
            is_agy_harness
            and agy_conv_id
            and agy_conv_id.lower() not in ("local", "global")
            and not _is_btw_side_thread(payload, transcript_kb=transcript_kb, raw_initial_steps=steps)
        ):
            with contextlib.suppress(Exception):
                from whole_body_compute.organs.thread_focus_sync import (
                    record_hook_thread_event,
                )

                record_hook_thread_event(agy_conv_id, "pre_invocation")

    subagent_escalation_nudge = is_strict_test and exploratory_streak > 2 and not is_subagent

    csi_est = round(max(steps / 85.0, transcript_kb / 400.0), 2)
    inject_steps: list[dict[str, Any]] = []
    nudge_emitted = False
    msg_parts: list[str] = []

    if is_strict_test and subagent_escalation_nudge:
        nudge_emitted = True
        msg_parts.append(
            f"[2-STEP SUBAGENT FIREWALL TRIGGERED: {exploratory_streak} consecutive exploratory "
            "tool calls detected without subagent or local scout delegation. Immediately delegate "
            "further multi-step exploration to `invoke_subagent(Model=\"flash\")` or "
            "`uv run python -m whole_body_compute.local.scout <path> -q '...'` (`qwen2.5-coder:1.5b`) "
            "to prevent main-thread O(N^2) context bloat.]"
        )

    if is_strict_test and steps >= 20 and exploratory_streak >= 4 and not is_subagent:
        nudge_emitted = True
        msg_parts.append(
            f"[URGENT BBB FIREWALL: Main thread turn {steps} has reached {exploratory_streak} consecutive "
            "exploratory/edit tool calls in the current user turn without delegating. "
            "Severe quadratic O(N^2) token tax is occurring in the main thread. "
            "Immediately stop in-thread investigation and delegate remaining steps to `invoke_subagent(Model=\"flash\")` "
            "or run on-device compute (`uv run python -m whole_body_compute.local.scout` / `vifi implement`).]"
        )

    if is_strict_test and (steps >= 20 or transcript_kb >= 250.0):
        nudge_emitted = True
        if is_subagent:
            msg_parts.append(
                "[Organ 01c/10 Context Shield Reminder: Always pass StartLine/EndLine (<=160 lines) "
                "to read_file and use `uv run python -m whole_body_compute.local.scout <path> -q '...'` for logs/receipts.]"
            )
        else:
            msg_parts.append(
                f"[Organ 01c/10 Context Shield Telemetry: step={steps}, "
                f"transcript={transcript_kb:.1f}KB, est_CSI={csi_est:.2f}. "
                "Enforce 3-Layer Context Shield: (1) Always pass StartLine/EndLine (<=160 lines) "
                "to read_file or use `uv run python -m whole_body_compute.local.scout <path> -q '...'`; "
                "(2) Offload single-file edits/tests to local Metal (:9379 ReconImplementer / :9380 LocalAutonomousLoop); "
                "(3) Delegate multi-step cloud work (>2 tool calls) to an ephemeral `flash` or `inherit` subagent "
                "to avoid main-thread quadratic turn re-ingestion.]"
            )

    run_dir_fn = getattr(_facade_mod(), "_get_wbc_run_dir", _get_wbc_run_dir)
    snowball_fn = getattr(_facade_mod(), "_inspect_root_snowball_metrics", _inspect_root_snowball_metrics)

    if not is_subagent:
        inv_raw = payload.get("invocationNum")
        is_midturn_inv = (
            inv_raw is not None
            and not isinstance(inv_raw, bool)
            and str(inv_raw).strip().isdigit()
            and int(inv_raw) >= 1
        )
        if not is_midturn_inv:
            raw_steps = steps
            compaction_count = 0
            active_kb = transcript_kb
            has_side_q = False
            if transcript_path_str and Path(transcript_path_str).is_file():
                tp_active_steps, tp_active_kb, compaction_count, has_side_q = (
                    _inspect_hook_transcript_post_checkpoint(transcript_path_str, transcript_kb)
                )
                eff_steps = tp_active_steps
                active_kb = tp_active_kb
            else:
                eff_steps = raw_steps

            is_btw = _is_btw_side_thread(
                payload,
                transcript_kb=transcript_kb,
                raw_initial_steps=raw_steps,
                has_side_question_in_tp=has_side_q,
            )
            _ccg_harness = detect_host_harness(payload)
            _is_root_agy_inv0 = (
                (
                    inv_raw is None
                    or (
                        not isinstance(inv_raw, bool)
                        and str(inv_raw).strip().isdigit()
                        and int(str(inv_raw).strip()) == 0
                    )
                )
                and _ccg_harness in ("antigravity", "generic")
                and _ccg_harness not in ("claude_code", "cursor", "hermes", "grok")
                and (
                    "conversationId" in payload
                    or bool(os.environ.get("ANTIGRAVITY_CONVERSATION_ID"))
                    or bool(os.environ.get("ANTIGRAVITY_CSRF_TOKEN"))
                )
                and not is_btw
            )
            if _is_root_agy_inv0:
                try:
                    from .cold_cache_guard import (
                        evaluate_cold_cache_guard,
                        is_cold_cache_guard_enabled,
                    )

                    if is_cold_cache_guard_enabled():
                        ccg_res = evaluate_cold_cache_guard(
                            payload,
                            conv_id=conv_id,
                            transcript_path_str=transcript_path_str,
                        )
                        if isinstance(ccg_res, dict) and ccg_res.get("handled"):
                            if ccg_res.get("termination_behavior") == "terminate":
                                inject_steps.append(
                                    {
                                        "systemMessage": {
                                            "systemMessage": str(ccg_res.get("system_message") or ""),
                                            "metadata": {
                                                "user_markdown": str(ccg_res.get("user_markdown") or ""),
                                            },
                                        }
                                    }
                                )
                                _append_immune_audit_event(
                                    {
                                        "timestamp": time.time(),
                                        "phase": "pre_invocation",
                                        "conversation_id": conv_id,
                                        "step_idx": steps,
                                        "tool": "cold_cache_guard",
                                        "target": conv_id,
                                        "decision": str(ccg_res.get("reason") or "terminate"),
                                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                                        "reason": f"WBC Cold-Cache Guard ({ccg_res.get('reason')})",
                                    },
                                    audit_log_path=audit_log_path,
                                )
                                return {
                                    "decision": "allow",
                                    "injectSteps": inject_steps,
                                    "terminationBehavior": "terminate",
                                    "subagent_escalation_nudge": subagent_escalation_nudge,
                                    "exploratory_streak": exploratory_streak,
                                }
                            if ccg_res.get("system_message"):
                                inject_steps.append(
                                    {"systemMessage": {"systemMessage": str(ccg_res["system_message"])}}
                                )
                except Exception as exc:
                    _append_immune_audit_event(
                        {
                            "timestamp": time.time(),
                            "phase": "pre_invocation",
                            "conversation_id": conv_id,
                            "step_idx": steps,
                            "tool": "cold_cache_guard",
                            "target": conv_id,
                            "decision": "cold_cache_error",
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "reason": f"WBC Cold-Cache Guard error ({type(exc).__name__}: {str(exc)[:240]})",
                        },
                        audit_log_path=audit_log_path,
                    )
            turn_state = _inspect_preinv_user_turn_state(payload, transcript_path_str)
            is_fresh_user_turn = bool(turn_state.get("is_fresh_user_turn"))
            is_slash_skip = bool(turn_state.get("is_slash_skip"))

            snowball_metrics: dict[str, Any] | None = None
            observed_live_ctx = 0
            if not is_btw:
                snowball_metrics = snowball_fn(transcript_path_str, active_kb)
                compaction_count = max(
                    compaction_count, int(snowball_metrics.get("compaction_count") or 0)
                )
                if int(snowball_metrics.get("max_ctx") or 0) > 0:
                    observed_live_ctx = int(snowball_metrics.get("latest_ctx") or 0)

            if not is_btw and not is_strict_test:
                # Keep `wbc_csi_warned_` bucket marker synchronized for POSIX sh fast-path
                # without emitting a separate Organ 04 banner.
                _check_and_mark_csi_bucket(
                    conv_id,
                    active_kb,
                    steps=eff_steps,
                    min_bucket=1,
                    compaction_count=compaction_count,
                    live_ctx_tokens=observed_live_ctx,
                )

            if not is_btw and snowball_metrics is not None:
                safe_marker = re.sub(r"[^a-zA-Z0-9._-]+", "_", conv_id or "local")[:80]
                pending_sb_file = run_dir_fn() / f"wbc_snowball_pending_{safe_marker}.json"
                sb_repo_key = "__global__"
                cur_ctx_sb = int(snowball_metrics.get("latest_ctx") or 0)
                cur_turns_sb = int(snowball_metrics.get("active_planner_turns") or 0)
                cur_subs_sb = int(snowball_metrics.get("subagent_calls") or 0)
                cur_churn_sb = int(snowball_metrics.get("same_file_edit_churn") or 0)
                cur_dctx_sb = int(snowball_metrics.get("dctx_3t") or 0)
                cur_model_sb = str(snowball_metrics.get("active_model") or "")
                cur_max_ctx_sb = int(snowball_metrics.get("max_ctx") or 0)
                cur_over_100k_sb = int(snowball_metrics.get("turns_over_100k") or 0)
                try:
                    from whole_body_compute.local.reflex_gate import (
                        evaluate_context_snowball_guard,
                        record_context_snowball_outcome,
                        resolve_repo_key,
                    )

                    ws_hint = str(
                        payload.get("workspacePath")
                        or payload.get("workspace_path")
                        or payload.get("cwd")
                        or ""
                    ).strip()
                    if ws_hint:
                        sb_repo_key = resolve_repo_key(ws_hint) or "__global__"

                    if pending_sb_file.is_file():
                        try:
                            prev_sb = json.loads(pending_sb_file.read_text(encoding="utf-8"))
                            if isinstance(prev_sb, dict):
                                prev_ctx = int(prev_sb.get("latest_ctx", 0) or 0)
                                prev_turns = int(prev_sb.get("active_turns", 0) or 0)
                                prev_subs = int(prev_sb.get("subagent_calls", 0) or 0)
                                prev_comp = int(prev_sb.get("compaction_count", 0) or 0)
                                prev_repo = str(prev_sb.get("repo_key") or sb_repo_key or "__global__")
                                mitigated_outcome: bool | None = None
                                if (
                                    compaction_count > prev_comp
                                    or cur_subs_sb > prev_subs
                                    or (prev_ctx > 0 and cur_ctx_sb <= int(prev_ctx * 0.85))
                                ):
                                    mitigated_outcome = True
                                elif (
                                    cur_turns_sb >= prev_turns + 3
                                    or cur_ctx_sb >= prev_ctx + 15_000
                                ):
                                    mitigated_outcome = False
                                if mitigated_outcome is not None:
                                    record_context_snowball_outcome(
                                        latest_ctx=prev_ctx,
                                        active_turns=prev_turns,
                                        subagent_calls=prev_subs,
                                        mitigated=mitigated_outcome,
                                        repo_key=prev_repo,
                                    )
                                    if mitigated_outcome is True and prev_ctx > 0 and cur_ctx_sb > 0 and cur_ctx_sb < prev_ctx:
                                        try:
                                            from whole_body_compute.shield import (
                                                record_shield_event,
                                            )

                                            _sb_saved = prev_ctx - cur_ctx_sb
                                            record_shield_event(
                                                event_type="context_snowball_guard",
                                                target=f"snowball:{prev_repo}",
                                                raw_tokens_est=prev_ctx,
                                                compressed_tokens_est=cur_ctx_sb,
                                                tokens_saved=_sb_saved,
                                                secrets_blocked=0,
                                                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                                action_mode="snowball_mitigated",
                                                payload=payload,
                                            )
                                        except Exception:
                                            pass
                                    pending_sb_file.unlink(missing_ok=True)
                        except Exception:
                            pass

                    sb_res = evaluate_context_snowball_guard(
                        latest_ctx=cur_ctx_sb,
                        active_turns=cur_turns_sb,
                        subagent_calls=cur_subs_sb,
                        active_model=cur_model_sb,
                        same_file_edit_churn=cur_churn_sb,
                        dctx_3t=cur_dctx_sb,
                        is_subagent=is_subagent,
                        is_btw=bool(is_btw or is_slash_skip),
                        repo_key=sb_repo_key,
                        observe_teacher=is_fresh_user_turn,
                    )
                except Exception:
                    sb_res = {"fire": False}

                _preinv_harness = detect_host_harness(payload)
                sb_nudges_delta = 0
                can_emit_sb = is_fresh_user_turn and not is_slash_skip
                sb_verbose = os.environ.get("WBC_SNOWBALL_NUDGE_VERBOSE", "").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                )
                sb_critical_saturation = (cur_ctx_sb >= 175_000) or (
                    cur_turns_sb >= 70 and cur_dctx_sb > 15_000
                )
                sb_gate_allows = (
                    bool(sb_res.get("fire") or sb_res.get("should_fire"))
                    if sb_verbose
                    else (
                        bool(sb_res.get("fire") or sb_res.get("should_fire"))
                        and sb_critical_saturation
                    )
                )
                if can_emit_sb and sb_gate_allows:
                    sb_tier = int(sb_res.get("tier") or 0)
                    if sb_tier <= 0:
                        sb_tier = (
                            2
                            if (cur_ctx_sb >= 175_000 or cur_turns_sb >= 70)
                            else 1
                        )
                    if not sb_verbose and sb_critical_saturation:
                        sb_tier = max(sb_tier, 2)
                    warn_file = run_dir_fn() / f"wbc_snowball_warned_{safe_marker}"
                    epoch_key = f"{compaction_count}:{sb_tier}:{cur_turns_sb}"
                    prev_epoch = ""
                    if warn_file.is_file():
                        try:
                            prev_epoch = warn_file.read_text(encoding="utf-8").strip()
                        except Exception:
                            prev_epoch = ""
                    should_emit_sb = False
                    if not prev_epoch:
                        should_emit_sb = True
                    else:
                        _ep_parts = prev_epoch.split(":")
                        try:
                            _prev_comp = int(_ep_parts[0])
                            _prev_tier = int(_ep_parts[1]) if len(_ep_parts) >= 2 else 0
                            _prev_fired_turn = int(_ep_parts[2]) if len(_ep_parts) >= 3 else 0
                        except ValueError:
                            _prev_comp, _prev_tier, _prev_fired_turn = -1, 0, 0
                        if sb_verbose:
                            if (
                                compaction_count != _prev_comp
                                or sb_tier > _prev_tier
                                or (sb_tier >= 2 and cur_turns_sb >= _prev_fired_turn + 25)
                            ):
                                should_emit_sb = True
                        elif compaction_count != _prev_comp:
                            should_emit_sb = True
                    if should_emit_sb:
                        try:
                            warn_file.write_text(epoch_key, encoding="utf-8")
                            pending_sb_file.write_text(
                                json.dumps(
                                    {
                                        "latest_ctx": cur_ctx_sb,
                                        "active_turns": cur_turns_sb,
                                        "subagent_calls": cur_subs_sb,
                                        "compaction_count": int(compaction_count),
                                        "snowball_nudge_epoch": int(compaction_count),
                                        "tier": int(sb_tier),
                                        "repo_key": sb_repo_key,
                                        "ts": time.time(),
                                    }
                                ),
                                encoding="utf-8",
                            )
                        except Exception:
                            pass
                        from whole_body_compute.finops_audit import calculate_csi

                        canon_csi, canon_tier = calculate_csi(
                            steps=eff_steps,
                            full_size_kb=active_kb,
                            compaction_count=compaction_count,
                        )
                        csi_est = round(canon_csi, 2)
                        next_u = float(sb_res.get("next_msg_uncached_usd") or 0.0)
                        next_c = float(sb_res.get("next_msg_cached_usd") or 0.0)
                        fresh_u = float(sb_res.get("fresh_msg_uncached_usd") or 0.0)
                        fresh_mult = float(sb_res.get("fresh_multiplier") or 0.0)
                        save_10 = float(sb_res.get("save_10_msgs_uncached_usd") or 0.0)
                        if next_u <= 0.0 and cur_ctx_sb > 0:
                            try:
                                from whole_body_compute.local.reflex_gate.policy_guards import (
                                    compute_marginal_turn_cost,
                                )

                                _m = compute_marginal_turn_cost(cur_ctx_sb, cur_model_sb)
                                next_u = float(_m["next_msg_uncached_usd"])
                                next_c = float(_m["next_msg_cached_usd"])
                                fresh_u = float(_m["fresh_msg_uncached_usd"])
                                fresh_mult = float(_m["fresh_multiplier"])
                                save_10 = float(_m["save_10_msgs_uncached_usd"])
                            except Exception:
                                pass
                        carry_usd = float(sb_res.get("carry_usd") or 0.0)
                        if next_u > 0.0:
                            _u_lbl = "<$0.01" if next_u < 0.01 else f"~${next_u:.2f}"
                            _c_lbl = "<$0.01" if next_c < 0.01 else f"${next_c:.3f}"
                            _f_lbl = "<$0.01" if fresh_u < 0.01 else f"${fresh_u:.2f}"
                            _mult_lbl = f" ({fresh_mult:.0f}x)" if fresh_mult >= 2.0 else ""
                            _cost_tag = f"Next msg {_u_lbl} uncached / {_c_lbl} cached vs {_f_lbl} fresh{_mult_lbl}"
                            _save_cta = f" (save ~${save_10:.2f} uncached over next 10 msgs)" if save_10 >= 0.05 else ""
                        else:
                            _cost_tag = f"carry=${carry_usd:.3f}/t"
                            _save_cta = ""
                        nudge_emitted = True
                        sb_nudges_delta = 1
                        conv_flag = (
                            f" --conv-id {shlex.quote(conv_id)}"
                            if conv_id and conv_id not in ("local", "global")
                            else ""
                        )
                        csi_tag = (
                            f"CSI={canon_csi:.2f} {canon_tier}, "
                            f"transcript={active_kb:.0f}KB, steps={eff_steps}"
                        )
                        if sb_tier >= 2:
                            _flush_cmd = (
                                f"`/compact` (or `body flush --auto{conv_flag}`)"
                                if _preinv_harness == "claude_code"
                                else f"`body flush --auto --spawn{conv_flag}`"
                            )
                            msg_parts.append(
                                f"[BBB Context Snowball Tier 2 Alert ({csi_tag}, ctx={cur_ctx_sb:,} tok, turns={cur_turns_sb}, {_cost_tag})]: "
                                f"Pre-cliff / marathon threshold reached{_save_cta}. Finish this step and offer {_flush_cmd} immediately."
                            )
                        else:
                            _delegate_hint = (
                                "Delegate next phase via a subagent (`Agent`/`Task`)"
                                if _preinv_harness == "claude_code"
                                else 'Delegate next phase via `invoke_subagent(TypeName="wbc-builder", Model="flash")`'
                            )
                            msg_parts.append(
                                f"[BBB Context Snowball Guard ({csi_tag}, ctx={cur_ctx_sb:,} tok, turns={cur_turns_sb}, subagents={cur_subs_sb}, {_cost_tag})]: "
                                f'{_delegate_hint} or run `body flush --auto{conv_flag} --goal "..." --milestone "..." --next-step "..."` (or `/compact`){_save_cta}.'
                            )
                try:
                    _fast_upsert_session_context_telemetry(
                        conv_id,
                        harness=_preinv_harness,
                        active_model=cur_model_sb,
                        is_subagent=False,
                        planner_turns=cur_turns_sb,
                        active_steps=eff_steps,
                        max_ctx=cur_max_ctx_sb,
                        latest_ctx=cur_ctx_sb,
                        turns_over_100k=cur_over_100k_sb,
                        subagent_calls=cur_subs_sb,
                        compaction_count=compaction_count,
                        snowball_nudges_delta=sb_nudges_delta,
                    )
                except Exception:
                    pass

    stashed_preinv = _pop_preinv_context(conv_id)
    if stashed_preinv:
        deduped_preinv = "\n".join(dict.fromkeys(ln for ln in stashed_preinv.splitlines() if ln.strip()))
        if deduped_preinv:
            inject_steps.append({"systemMessage": {"systemMessage": deduped_preinv}})

    termination_behavior = ""
    cmd_reflex_res: dict[str, Any] = {}
    if not is_subagent:
        url_reflex = _build_preinv_url_reflex(
            transcript_path_str,
            payload=payload,
            conv_id=conv_id,
            audit_log_path=audit_log_path,
        )
        if url_reflex:
            inject_steps.append({"systemMessage": {"systemMessage": url_reflex}})
        try:
            from whole_body_compute.organs.command_reflex import (
                evaluate_preinvocation_command_reflex,
            )

            cmd_reflex_res = evaluate_preinvocation_command_reflex(
                payload,
                transcript_path_str=transcript_path_str,
                transcript_kb=transcript_kb,
            )
            if cmd_reflex_res.get("matched"):
                if cmd_reflex_res.get("termination_behavior") == "terminate" and cmd_reflex_res.get("user_markdown"):
                    term_mode = wbc_str_env("WBC_SPINAL_TERMINATION_MODE", "receipt").lower()
                    if term_mode == "error_terminate":
                        termination_behavior = "terminate"
                        inject_steps.append(
                            {"errorMessage": {"userMessage": str(cmd_reflex_res["user_markdown"])}}
                        )
                    elif term_mode == "metadata_terminate":
                        termination_behavior = "terminate"
                        inject_steps.append(
                            {
                                "systemMessage": {
                                    "systemMessage": str(cmd_reflex_res.get("system_message") or ""),
                                    "metadata": {"user_markdown": str(cmd_reflex_res["user_markdown"])},
                                }
                            }
                        )
                    else:
                        receipt_txt = str(
                            cmd_reflex_res.get("system_message") or cmd_reflex_res["user_markdown"]
                        )
                        inject_steps.append({"systemMessage": {"systemMessage": receipt_txt}})
                elif cmd_reflex_res.get("system_message"):
                    sys_msg_txt = str(cmd_reflex_res["system_message"])
                    if not (url_reflex and "Foveal Eyes & Hands" in url_reflex and "Foveal Eyes & Hands" in sys_msg_txt):
                        inject_steps.append({"systemMessage": {"systemMessage": sys_msg_txt}})
                _append_immune_audit_event(
                    {
                        "timestamp": time.time(),
                        "phase": "pre_invocation",
                        "conversation_id": conv_id,
                        "step_idx": steps,
                        "tool": "command_reflex",
                        "target": str(cmd_reflex_res.get("target") or "command_reflex"),
                        "decision": str(cmd_reflex_res.get("action_mode") or "reflex"),
                        "direct_tokens_saved": int(cmd_reflex_res.get("tokens_saved") or 0),
                        "latency_ms": float(cmd_reflex_res.get("latency_ms") or 0.0),
                        "reason": f"WBC Command Reflex ({cmd_reflex_res.get('action_mode')} -> {cmd_reflex_res.get('target')})",
                    },
                    audit_log_path=audit_log_path,
                )
        except Exception:
            pass

        if termination_behavior != "terminate":
            try:
                from whole_body_compute.organs.customer_reflex import (
                    evaluate_preinvocation_customer_reflex,
                )

                cust_reflex_res = evaluate_preinvocation_customer_reflex(
                    payload,
                    transcript_path_str=transcript_path_str,
                )
                if cust_reflex_res.get("matched") and cust_reflex_res.get("system_message"):
                    inject_steps.append(
                        {"systemMessage": {"systemMessage": str(cust_reflex_res["system_message"])}}
                    )
                    _cust_slugs = ",".join(cust_reflex_res.get("slugs") or [])
                    _cust_modes = ",".join(cust_reflex_res.get("trigger_modes") or [])
                    _append_immune_audit_event(
                        {
                            "timestamp": time.time(),
                            "phase": "pre_invocation",
                            "conversation_id": conv_id,
                            "step_idx": steps,
                            "tool": "customer_reflex",
                            "target": f"customer:{_cust_slugs}",
                            "decision": f"customer_{_cust_modes or 'match'}",
                            "direct_tokens_saved": int(cust_reflex_res.get("tokens_saved") or 0),
                            "latency_ms": float(cust_reflex_res.get("latency_ms") or 0.0),
                            "reason": f"WBC Customer Brief injected ({_cust_slugs})",
                        },
                        audit_log_path=audit_log_path,
                    )
            except Exception:
                pass

        if termination_behavior != "terminate":
            try:
                from whole_body_compute.organs.today_reflex import (
                    evaluate_preinvocation_today_reflex,
                )

                today_reflex_res = evaluate_preinvocation_today_reflex(
                    payload,
                    transcript_path_str=transcript_path_str,
                )
                if today_reflex_res.get("matched") and today_reflex_res.get("system_message"):
                    inject_steps.append(
                        {"systemMessage": {"systemMessage": str(today_reflex_res["system_message"])}}
                    )
                    _append_immune_audit_event(
                        {
                            "timestamp": time.time(),
                            "phase": "pre_invocation",
                            "conversation_id": conv_id,
                            "step_idx": steps,
                            "tool": "today_reflex",
                            "target": "telemetry:today",
                            "decision": f"today_{today_reflex_res.get('trigger_mode') or 'match'}",
                            "direct_tokens_saved": int(today_reflex_res.get("tokens_saved") or 0),
                            "latency_ms": float(today_reflex_res.get("latency_ms") or 0.0),
                            "reason": f"WBC Live Today Snapshot injected ({today_reflex_res.get('thread_count', 0)} threads)",
                        },
                        audit_log_path=audit_log_path,
                    )
            except Exception:
                pass

        if termination_behavior != "terminate":
            try:
                from whole_body_compute.organs.roadmap_reflex import (
                    evaluate_preinvocation_roadmap_reflex,
                )

                roadmap_reflex_res = evaluate_preinvocation_roadmap_reflex(
                    payload,
                    transcript_path_str=transcript_path_str,
                )
                if roadmap_reflex_res.get("matched") and roadmap_reflex_res.get("system_message"):
                    inject_steps.append(
                        {"systemMessage": {"systemMessage": str(roadmap_reflex_res["system_message"])}}
                    )
                    _append_immune_audit_event(
                        {
                            "timestamp": time.time(),
                            "phase": "pre_invocation",
                            "conversation_id": conv_id,
                            "step_idx": steps,
                            "tool": "roadmap_reflex",
                            "target": "roadmap:state.db",
                            "decision": f"roadmap_{roadmap_reflex_res.get('trigger_mode') or 'match'}",
                            "direct_tokens_saved": int(roadmap_reflex_res.get("tokens_saved") or 0),
                            "latency_ms": float(roadmap_reflex_res.get("latency_ms") or 0.0),
                            "reason": f"WBC Roadmap Snapshot injected ({roadmap_reflex_res.get('item_count', 0)} items)",
                        },
                        audit_log_path=audit_log_path,
                    )
            except Exception:
                pass

    if (
        not is_strict_test
        and not is_subagent
        and termination_behavior != "terminate"
        and steps <= 6
        and wbc_bool_env("WBC_PREINV_MEMORY_RECALL", default=True)
    ):
        try:
            _mem_marker_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", conv_id or "local")[:80]
            _mem_marker = run_dir_fn() / f"wbc_mem_recall_{_mem_marker_id}"
            _mem_retry_marker = run_dir_fn() / f"wbc_mem_retry_{_mem_marker_id}"
            if not _mem_marker.exists():
                _user_prompt = str(
                    payload.get("lastUserInput")
                    or payload.get("prompt")
                    or payload.get("userPrompt")
                    or payload.get("user_prompt")
                    or payload.get("composer_prompt")
                    or ""
                ).strip()
                if not _user_prompt and transcript_path_str and Path(transcript_path_str).is_file():
                    for _ln in reversed(_read_tail_lines(Path(transcript_path_str), max_lines=40, max_bytes=65536)):
                        if "USER_INPUT" in _ln:
                            try:
                                _ev = json.loads(_ln)
                                _cand_p = str(
                                    _ev.get("userInput", {}).get("text")
                                    or _ev.get("text")
                                    or _ev.get("content")
                                    or ""
                                ).strip()
                                if _cand_p:
                                    _user_prompt = _cand_p
                                    break
                            except Exception:
                                pass
                if _user_prompt:
                    from whole_body_compute.local.dot_memory import get_dot_store

                    _dot_store = get_dot_store()
                    _t_mem0 = time.perf_counter()
                    _use_vec = wbc_bool_env("WBC_PREINV_MEMORY_EMBED", default=True)
                    _mem_ctx = _dot_store.build_context_injection(
                        _user_prompt,
                        top_k=3,
                        min_score=0.28,
                        use_embeddings=_use_vec,
                        conv_id=conv_id,
                        max_chars=750,
                        allow_fallback=False,
                        embed_timeout=0.25,
                        semantic_min_score=0.52,
                    )
                    _mem_lat_ms = (time.perf_counter() - _t_mem0) * 1000.0
                    _prompt_words = len(_user_prompt.split())
                    _had_retry = _mem_retry_marker.exists()
                    if not _mem_ctx and _prompt_words < 5 and not _had_retry:
                        try:
                            _fd_r = os.open(str(_mem_retry_marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                            os.close(_fd_r)
                        except FileExistsError:
                            pass
                    else:
                        try:
                            _fd = os.open(str(_mem_marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                            os.close(_fd)
                        except FileExistsError:
                            pass
                        _prompt_tok_est = 0
                        for _rf in ("AGENTS.md", "CLAUDE.md"):
                            _rp = Path.cwd() / _rf
                            try:
                                if _rp.is_file():
                                    _prompt_tok_est = max(1, _rp.stat().st_size // 4)
                                    break
                            except OSError:
                                continue
                        _mem_bullets = sum(1 for _ln in _mem_ctx.splitlines() if _ln.startswith("- [")) if _mem_ctx else 0
                        _dot_store.record_memory_prompt_session(
                            conv_id=conv_id,
                            prompt_tokens_est=_prompt_tok_est,
                            memory_injected_tokens_est=(len(_mem_ctx) // 4) if _mem_ctx else 0,
                            memories_injected_count=_mem_bullets,
                            recall_hit=bool(_mem_ctx),
                            latency_ms=_mem_lat_ms,
                        )
                    if _mem_ctx:
                        msg_parts.append(_mem_ctx)
                        nudge_emitted = True
        except Exception:
            pass

    if not is_subagent and termination_behavior != "terminate":
        try:
            _plan_prompt = str(
                payload.get("lastUserInput")
                or payload.get("prompt")
                or payload.get("userPrompt")
                or payload.get("user_prompt")
                or payload.get("composer_prompt")
                or ""
            ).strip()
            if not _plan_prompt and transcript_path_str and Path(transcript_path_str).is_file():
                for _ln in reversed(_read_tail_lines(Path(transcript_path_str), max_lines=40, max_bytes=65536)):
                    if "USER_INPUT" in _ln:
                        try:
                            _ev = json.loads(_ln)
                            _cand_p = str(
                                _ev.get("userInput", {}).get("text")
                                or _ev.get("text")
                                or _ev.get("content")
                                or ""
                            ).strip()
                            if _cand_p:
                                _plan_prompt = _cand_p
                                break
                        except Exception:
                            pass
            if _plan_prompt and _PLAN_INTENT_RE.search(_plan_prompt):
                _plan_marker_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", conv_id or "local")[:80]
                _plan_marker = run_dir_fn() / f"wbc_plan_reflex_{_plan_marker_id}"
                if not _plan_marker.exists():
                    try:
                        _fd_p = os.open(str(_plan_marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                        os.close(_fd_p)
                    except FileExistsError:
                        _plan_marker = None
                    if _plan_marker is not None:
                        _dirty_cnt = 0
                        try:
                            _git_cwd = str(
                                payload.get("workspacePath")
                                or payload.get("workspace_path")
                                or payload.get("cwd")
                                or ""
                            ).strip() or None
                            _gp = subprocess.run(
                                ["git", "status", "--porcelain"],
                                cwd=_git_cwd,
                                capture_output=True,
                                text=True,
                                timeout=0.5,
                                check=False,
                            )
                            if _gp.returncode == 0:
                                _dirty_cnt = sum(1 for _ln in _gp.stdout.splitlines() if _ln.strip())
                        except Exception:
                            _dirty_cnt = 0
                        _tree_note = (
                            f'dirty tree ({_dirty_cnt}) -> use Workspace: "inherit" + disjoint files'
                            if _dirty_cnt > 0
                            else 'clean tree -> Workspace: "share" OK'
                        )
                        _m9379 = "online" if _is_mlx_implementer_online(port=9379) else "offline"
                        _m8080 = "online" if _is_mlx_implementer_online(port=8080) else "offline"
                        msg_parts.append(
                            f"[wbc-plan Reflex (CSI={csi_est:.2f})]: "
                            "Right-size plan: T0 direct, T1 1-3 files, T2 4-8 files, T3 9+ files/3+ phases "
                            "(T2/T3 require Tier, Phase/Subagent/Model/Allowed-Files table, Verification, Flush Policy). "
                            f"Git: {_tree_note}. Metal: :9379={_m9379}, :8080={_m8080}."
                        )
                        nudge_emitted = True
        except Exception:
            pass

    _rec_prompt_text = str(
        payload.get("lastUserInput")
        or payload.get("prompt")
        or payload.get("userPrompt")
        or payload.get("user_prompt")
        or payload.get("composer_prompt")
        or ""
    )
    if (
        "[wbc-rec:" not in _rec_prompt_text
        and not is_subagent
        and transcript_path_str
        and Path(transcript_path_str).is_file()
    ):
        with contextlib.suppress(Exception):
            _tp = Path(transcript_path_str)
            # Check line 0 first (initial prompt of the thread stays tagged at head).
            with _tp.open("r", encoding="utf-8", errors="ignore") as _fh:
                _head_line = _fh.readline(32768)
            if "[wbc-rec:" in _head_line:
                _ev = json.loads(_head_line)
                _cand = str(
                    _ev.get("userInput", {}).get("text")
                    or _ev.get("text")
                    or _ev.get("content")
                    or ""
                ).strip()
                if "[wbc-rec:" in _cand:
                    _rec_prompt_text = _cand
            if "[wbc-rec:" not in _rec_prompt_text:
                for _ln in reversed(
                    _read_tail_lines(_tp, max_lines=20, max_bytes=65536)
                ):
                    if "[wbc-rec:" not in _ln:
                        continue
                    if '"USER_INPUT"' not in _ln and '"user"' not in _ln:
                        continue
                    _ev = json.loads(_ln)
                    _cand = str(
                        _ev.get("userInput", {}).get("text")
                        or _ev.get("text")
                        or _ev.get("content")
                        or ""
                    ).strip()
                    if "[wbc-rec:" in _cand:
                        _rec_prompt_text = _cand
                        break
    if "[wbc-rec:" in _rec_prompt_text and not is_subagent:
        with contextlib.suppress(Exception):
            from whole_body_compute.daily_coach.rec_tracker import (
                record_rec_prompt_used,
            )

            _rec_harness = detect_host_harness(payload)
            _rec_hit = record_rec_prompt_used(
                _rec_prompt_text,
                conv_id=conv_id,
                harness=_rec_harness,
            )
            if _rec_hit and _rec_hit.get("found") and not _rec_hit.get("deduped"):
                _rec_tid = _rec_hit["tracking_id"]
                _rec_state = _rec_hit["status"]
                msg_parts.append(
                    f"[WBC Rec Tracker: Linked to Roadmap item `{_rec_tid}` "
                    f"(status={_rec_state}, harness={_rec_harness}); "
                    f"when verified run `body plan done {_rec_tid}`.]"
                )
                nudge_emitted = True

    combined_ephemeral = "\n".join(msg_parts)
    if combined_ephemeral and termination_behavior != "terminate":
        inject_steps.append({"ephemeralMessage": combined_ephemeral})

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    _pinv_debug_preview = (
        wbc_bool_env("WBC_IMMUNE_AUDIT_PROMPT_PREVIEW")
        or wbc_bool_env("WBC_AUDIT_DEBUG")
    )
    _pinv_preview = ""
    if _pinv_debug_preview:
        _pinv_raw_prompt = str(
            payload.get("lastUserInput")
            or payload.get("prompt")
            or payload.get("userPrompt")
            or payload.get("user_prompt")
            or payload.get("composer_prompt")
            or ""
        )
        _pinv_first_line = next((ln.strip() for ln in _pinv_raw_prompt.splitlines() if ln.strip()), "")
        _pinv_preview = _scrub_audit_text(" ".join(_pinv_first_line.split())[:80])
    _pinv_record: dict[str, Any] = {
        "timestamp": time.time(),
        "phase": "pre_invocation",
        "conversation_id": conv_id,
        "step_idx": steps,
        "tool": "pre_invocation" if nudge_emitted else "prompt",
        "target": _pinv_preview or f"steps={steps},kb={transcript_kb},csi={csi_est},streak={exploratory_streak}",
        "decision": "ephemeral_nudge" if nudge_emitted else "allow",
        "nudge_emitted": bool(nudge_emitted),
        "subagent_escalation_nudge": subagent_escalation_nudge,
        "exploratory_streak": exploratory_streak,
        "csi_est": csi_est,
        "estimated_csi": csi_est,
        "latency_ms": elapsed_ms,
        "reason": (
            "[2-STEP SUBAGENT FIREWALL TRIGGERED] Injected subagent escalation nudge"
            if subagent_escalation_nudge
            else (
                "Injected zero-footprint ephemeralMessage routing shield"
                if nudge_emitted
                else "User prompt submitted"
            )
        ),
    }
    if _pinv_preview:
        _pinv_record["prompt_preview"] = _pinv_preview
    _append_immune_audit_event(_pinv_record, audit_log_path=audit_log_path)

    ret: dict[str, Any] = {
        "decision": "allow",
        "injectSteps": inject_steps,
        "terminationBehavior": termination_behavior,
        "subagent_escalation_nudge": subagent_escalation_nudge,
        "exploratory_streak": exploratory_streak,
    }
    if combined_ephemeral:
        ret["ephemeralMessage"] = combined_ephemeral
    return ret


_DETERMINISTIC_GATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("preflight_nfe_gate", lazy_compile(r"\bpreflight_nfe_gate(?:\.py)?\b", re.IGNORECASE)),
    ("nfe_clone_audit", lazy_compile(r"\bnfe_clone_audit(?:\.py)?\b", re.IGNORECASE)),
    ("pytest", lazy_compile(r"(?:^|[;&|]\s*|\buv\s+run\s+|\bpython3?\s+-m\s+)pytest\b", re.IGNORECASE)),
    ("ruff", lazy_compile(r"(?:^|[;&|]\s*|\buv\s+run\s+)ruff\s+check\b", re.IGNORECASE)),
    ("mypy", lazy_compile(r"(?:^|[;&|]\s*|\buv\s+run\s+)mypy\b", re.IGNORECASE)),
)


def _detect_and_record_deterministic_gate(
    tool_name: str,
    args: dict[str, Any],
    tool_resp: Any,
    conv_id: str,
    step_idx: int = 0,
) -> dict[str, Any] | None:
    """Detect execution of deterministic verification gates in PostToolUse and record FTR outcome."""
    if tool_name not in ("run_command", "Bash", "bash", "execute_command"):
        return None
    cmd_str = str(
        args.get("CommandLine") or args.get("command") or args.get("cmd") or ""
    ).strip()
    if not cmd_str or "--help" in cmd_str or "--collect-only" in cmd_str:
        return None

    matched_gates: list[str] = [
        gname for gname, pat in _DETERMINISTIC_GATE_PATTERNS if pat.search(cmd_str)
    ]
    if not matched_gates:
        return None

    passed: bool | None = None
    if isinstance(tool_resp, dict):
        if "exitCode" in tool_resp or "exit_code" in tool_resp or "returncode" in tool_resp:
            rc = tool_resp.get("exitCode", tool_resp.get("exit_code", tool_resp.get("returncode")))
            if rc is not None:
                passed = int(rc) == 0
        out_text = str(
            tool_resp.get("output")
            or tool_resp.get("stdout")
            or tool_resp.get("stderr")
            or json.dumps(tool_resp)
        )
    else:
        out_text = str(tool_resp or "")

    if passed is None:
        m_rc = re.search(r"Command exited with code\s+(-?\d+)", out_text)
        if m_rc:
            passed = int(m_rc.group(1)) == 0
        elif re.search(r"\b(?:FAILED|ERRORS|Traceback \(most recent call last\))\b", out_text):
            passed = False
        elif re.search(r"\b\d+\s+passed\b|\bAll checks passed\b|\bPASS\b", out_text):
            passed = True
        else:
            return None

    if any(g in ("pytest", "ruff") for g in matched_gates) or re.search(r"\b(?:pytest|ruff)\b", cmd_str):
        _record_qa_failure_in_streak(conv_id=conv_id, passed=bool(passed))

    with contextlib.suppress(Exception):
        from .stop_truth_gate import record_stop_truth_test_run

        record_stop_truth_test_run(conv_id=conv_id, command=cmd_str, passed=bool(passed))

    try:
        from whole_body_compute.local.dot_memory import get_dot_store

        ds = get_dot_store()
        last_rec: dict[str, Any] | None = None
        for gname in matched_gates:
            last_rec = ds.record_deterministic_gate_run(
                conv_id=conv_id,
                gate_name=gname,
                command=cmd_str,
                passed=bool(passed),
                step_idx=int(step_idx or 0),
            )
        return last_rec
    except Exception:
        return None
