# ruff: noqa: BLE001, PIE810, S110
"""Layer 4a PreToolUse dispatcher: normalization, circuit breakers, and stage routing."""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env, wbc_env, wbc_int_env, wbc_str_env
from whole_body_compute.organs.immune_shell import (
    DB_RESOURCE_WEB_BROWSER_TOOL_NAMES,
    READ_TOOL_NAMES,
    SEARCH_DIR_TOOL_NAMES,
    SHELL_TOOL_NAMES,
    SUBAGENT_TOOL_NAMES,
)
from whole_body_compute.organs.proprioception import compute_sensory_vector

from ..airlock import _get_truncation_cascade_offenders, _reflex_db_has_pending
from ..state import (
    WRITE_EDIT_TOOL_NAMES,
    _facade_mod,
    _is_legacy_strict_test,
    detect_host_harness,
)
from ..streak_state import (
    _get_bbb_streak_file,
    _get_daily_immune_state,
    _load_streak_state_dict,
    get_cached_monthly_value_state,
)
from ..telemetry_db import _is_subagent_conversation, _resolve_subagent_type
from .context import PreToolContext
from .exec_gate import handle_db_browser_gate, handle_search_dir_gate, handle_shell_gate
from .file_mutation import handle_file_mutation
from .finalize import finalize_pre_tool_hook
from .read_gate import handle_read_gate
from .write_mcp import (
    handle_goose_text_editor,
    handle_manage_task,
    handle_mcp_call,
    handle_send_or_ask,
    handle_slack_or_mcp_prefix,
    handle_subagent_call,
    run_post_dispatch_churn_and_timing,
)

_HEAVY_ROOT_MODEL_RE = lazy_compile(
    r"(carbon|hydrogen|pro|opus|sonnet|gpt-5)",
    re.IGNORECASE,
)
_LIGHT_MODEL_RE = lazy_compile(
    r"(?:flash[-_ ]?lite|\bflash\b|\bneon\b|\bhelium\b|\bhaiku\b|(?:^|[-_ ./])(?:mini|nano)(?:$|[-_ ./0-9]))",
    re.IGNORECASE,
)


def _init_license_gates(ctx: PreToolContext) -> None:
    """Populate license manager and feature gate status on `ctx`."""
    try:
        from whole_body_compute.license import LicenseManager

        lic_mgr = LicenseManager()
        _active_tier = lic_mgr.get_active_tier()
        ctx.lic_mgr = lic_mgr
        ctx.silicon_gate = lic_mgr.check_feature_gate(
            "silicon_offload",
            daily_silicon_offloads=ctx.daily_silicon_offloads,
            offloaded_tokens_today=ctx.offloaded_tokens_today,
            emit_telemetry=False,
            active_tier=_active_tier,
        )
        ctx.anti_cheat_gate = lic_mgr.check_feature_gate(
            "anti_cheat_guard",
            daily_anti_cheat_blocks=ctx.daily_anti_cheat_blocks,
            emit_telemetry=False,
            active_tier=_active_tier,
        )
        monthly_st = get_cached_monthly_value_state()
        ctx.bbb_gate = lic_mgr.check_feature_gate(
            "bbb_interception",
            daily_interceptions=ctx.daily_interceptions,
            monthly_usd_saved=float(monthly_st.get("usd_saved", 0.0)),
            nudge_80_already_shown=bool(monthly_st.get("nudge_80_shown", False)),
            emit_telemetry=False,
            active_tier=_active_tier,
        )
    except Exception:
        ctx.silicon_gate = {
            "allowed": True,
            "pass_through_on_limit": False,
            "upgrade_nudge": "",
            "current_tier": "enterprise",
            "daily_silicon_offloads": ctx.daily_silicon_offloads,
            "estimated_offloaded_tokens_today": ctx.offloaded_tokens_today,
        }
        ctx.anti_cheat_gate = {
            "allowed": True,
            "pass_through_on_limit": False,
            "upgrade_nudge": "",
            "current_tier": "enterprise",
            "daily_anti_cheat_blocks": ctx.daily_anti_cheat_blocks,
        }
        ctx.bbb_gate = {
            "allowed": True,
            "pass_through_on_limit": False,
            "upgrade_nudge": "",
            "current_tier": "enterprise",
            "daily_interceptions": ctx.daily_interceptions,
        }  # [direct-edit]


def _apply_runaway_thread_circuit_breaker(ctx: PreToolContext) -> None:
    """Soft warning at step >= 45, hard block at >= 150 (or >= 90 if not recovery)."""
    cmd_raw = str(ctx.args.get("CommandLine") or ctx.args.get("command") or "")
    is_recovery_cmd = any(rec in cmd_raw for rec in ("body flush", "git status", "body doctor", "/compact"))
    if (
        ctx.is_strict_test
        and (ctx.step_idx >= 150 or (ctx.step_idx >= 90 and not is_recovery_cmd))
        and not wbc_bool_env("WBC_DISABLE_STEP_BREAKER")
        and wbc_bool_env("WBC_STRICT_SLICE_GATE", default=True)
        and not _is_subagent_conversation(ctx.conv_id, ctx.payload)
        and ctx.tool_name in ("run_command", "read_file", "edit_file", "write_file", "Bash", "Read", "Edit", "Write")
    ):
        ctx.decision = "deny"
        ctx.stage_triggered = 1
        ctx.context_gate_triggered = True
        ctx.direct_tokens_saved = 50000
        remaining_turns = max(1, 25 - ctx.step_idx)
        ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * remaining_turns
        limit_val = 150 if ctx.step_idx >= 150 else 90
        ctx.reason = (
            f"Blood-Brain Barrier Runaway Thread Circuit Breaker: Conversation stepIdx={ctx.step_idx} "
            f"exceeds the {limit_val}-step Prefrontal Cortex limit (O(N^2) context saturation). "
            "Delegate work via invoke_subagent(TypeName='wbc-builder', Model='flash') or ask the user to /compact or start a fresh thread."
        )
    elif (
        ctx.is_strict_test
        and ctx.step_idx >= 45
        and not is_recovery_cmd
        and not _is_subagent_conversation(ctx.conv_id, ctx.payload)
        and ctx.tool_name in ("run_command", "read_file", "view_file", "grep_search", "find_by_name", "edit_file", "write_file", "Bash")
    ):
        soft_step_warning = (
            f"[WARN Blood-Brain Barrier Context Saturation Warning: Step {ctx.step_idx} >= 45 in main thread. "
            "Quadratic context re-ingestion tax is compounding. Delegate remaining exploratory work to "
            "`invoke_subagent(Model=\"flash\")` or run `body flush --auto --goal \"...\" --milestone \"...\" --next-step \"...\"` to purge context.]"
        )
        ctx.ephemeral_message = (
            f"{ctx.ephemeral_message}\n{soft_step_warning}" if ctx.ephemeral_message else soft_step_warning
        )


def _count_transcript_planner_turns(tp: Path) -> int:
    """Count Antigravity `PLANNER_RESPONSE` entries in a transcript file in O(1) memory."""
    count = 0
    try:
        with open(tp, "rb") as fh:
            for line in fh:
                if b'"PLANNER_RESPONSE"' in line:
                    count += 1
    except OSError:
        return 0
    return count


def _resolve_subagent_transcript_path(conv_id: str, payload: dict[str, Any] | None) -> Path | None:
    """Return an existing transcript file path from hook payload or Antigravity brain logs."""
    if isinstance(payload, dict):
        tp_raw = str(payload.get("transcriptPath") or payload.get("transcript_path") or "").strip()
        if tp_raw:
            tp = Path(tp_raw)
            if tp.is_file():
                return tp
    cid = str(conv_id or "").strip()
    if cid and cid not in ("local", "global"):
        env_brain = os.environ.get("AGY_BRAIN_DIR") or os.environ.get("ANTIGRAVITY_BRAIN_DIR")
        brain_dir = Path(env_brain).expanduser() if env_brain else (Path.home() / ".gemini" / "antigravity" / "brain")
        logs_dir = brain_dir / cid / ".system_generated" / "logs"
        for name in ("transcript_full.jsonl", "transcript.jsonl"):
            cand = logs_dir / name
            if cand.is_file():
                return cand
    return None


def _apply_subagent_turn_circuit_breaker(ctx: PreToolContext) -> None:
    """Planner-turn cap for subagents (25 for wbc-scout/wbc-bench, 80 for wbc-builder) forcing synthesis or warning."""
    if (
        not ctx.hook_is_subagent
        or wbc_bool_env("WBC_DISABLE_STEP_BREAKER")
        or not wbc_bool_env("WBC_STRICT_SLICE_GATE", default=True)
    ):
        return
    gated_tools = (
        set(READ_TOOL_NAMES)
        | set(SHELL_TOOL_NAMES)
        | set(SEARCH_DIR_TOOL_NAMES)
        | {"terminal", "call_mcp_tool"}
    )
    if ctx.tool_name not in gated_tools and not ctx.is_goose_view_call:
        return
    subagent_type = _resolve_subagent_type(ctx.conv_id, ctx.payload, ctx.audit_log_path)
    if ctx.tool_name in set(SHELL_TOOL_NAMES) | {"terminal"}:
        cmd_raw = str(ctx.args.get("CommandLine") or ctx.args.get("command") or ctx.args.get("cmd") or "")
        if "body flush" in cmd_raw:
            return
        if subagent_type == "wbc-bench" and any(
            flag in cmd_raw
            for flag in ("--evaluate", "--compile-map", "--cleanup", "--verify-clean")
        ):
            return
    is_scout_role = "scout" in subagent_type or "research" in subagent_type
    if subagent_type == "wbc-bench":
        turn_cap = wbc_int_env("WBC_SUBAGENT_TURN_CAP_BENCH", 25)
    elif is_scout_role:
        turn_cap = wbc_int_env("WBC_SUBAGENT_TURN_CAP_SCOUT", 25)
    else:
        turn_cap = wbc_int_env("WBC_SUBAGENT_TURN_CAP_BUILDER", 80)

    intero = getattr(ctx.sensory_vector, "interoception", None)
    planner_turns = int(getattr(intero, "planner_turns", 0) or 0)
    if planner_turns > 0:
        effective_turn = planner_turns
    else:
        tp = _resolve_subagent_transcript_path(ctx.conv_id, ctx.payload)
        counted = _count_transcript_planner_turns(tp) if tp is not None else 0
        if counted > 0:
            effective_turn = counted
        else:
            effective_turn = max(int(ctx.step_idx or 0), int(ctx.c_state.get("total_tool_turns", 0) or 0) + 1)

    if effective_turn >= turn_cap:
        mode = str(wbc_env("WBC_SUBAGENT_TURN_CAP_MODE") or "deny").strip().lower()
        if mode in ("warn", "soft"):
            soft_cap_warning = (
                f"[WARN] Subagent Turn Notice: `{subagent_type}` reached turn {effective_turn} >= {turn_cap}. "
                "Finish the current slice and run `body flush` or return your receipt at the next phase boundary."
            )
            ctx.ephemeral_message = (
                f"{ctx.ephemeral_message}\n{soft_cap_warning}" if ctx.ephemeral_message else soft_cap_warning
            )
            return
        ctx.decision = "deny"
        ctx.stage_triggered = 1
        ctx.context_gate_triggered = True
        ctx.reason = (
            f"Blood-Brain Barrier Subagent Turn Circuit Breaker: `{subagent_type}` reached turn "
            f"{effective_turn} >= {turn_cap} hard cap. Further file reads and shell commands are blocked. "
            "Synthesize your findings and return your receipt immediately."
        )


def _replay_fast_read_gate(ctx: PreToolContext) -> None:
    """Zero-AST, zero-content-read replay gate for read_file/view_file/Read."""
    args = ctx.args
    start = args.get("StartLine") if args.get("StartLine") is not None else args.get("offset")
    end = args.get("EndLine")
    limit = args.get("limit")
    if start is not None and end is not None:
        try:
            if int(end) - int(start) + 1 <= 250:
                ctx.bounded_slice_read = True
                return
        except (TypeError, ValueError):
            pass
    elif limit is not None:
        try:
            if int(limit) <= 250:
                ctx.bounded_slice_read = True
                return
        except (TypeError, ValueError):
            pass

    size_bytes = 0
    raw_bytes = ctx.payload.get("payload_bytes")
    if raw_bytes is not None:
        try:
            size_bytes = max(0, int(raw_bytes))
        except (TypeError, ValueError):
            size_bytes = 0
    if size_bytes == 0:
        path_str = str(
            args.get("Path")
            or args.get("AbsolutePath")
            or args.get("file_path")
            or args.get("target_file")
            or args.get("notebook_path")
            or args.get("path")
            or ""
        ).strip()
        if path_str:
            try:
                size_bytes = os.stat(path_str).st_size
            except OSError:
                size_bytes = 0

    file_lines = 0
    raw_lines = ctx.payload.get("file_lines")
    if raw_lines is not None:
        try:
            file_lines = max(0, int(raw_lines))
        except (TypeError, ValueError):
            file_lines = 0

    if size_bytes >= 24_000 or file_lines >= 500:
        ctx.decision = "rewrite"
        ctx.read_auto_sliced = True
        ctx.stage_triggered = 1
        ctx.context_gate_triggered = True
        ctx.direct_tokens_saved = max(500, (size_bytes - 6_000) // 4) if size_bytes > 6_000 else 1_200
        ctx.reason = "replay_fast_path: unbounded large file read"


def _observe_reflex_gate_turns(ctx: PreToolContext) -> None:
    """Resolve pending reflex gate scouts and observe read/shell tool turns."""
    try:
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        _rg_db_path = get_wbc_data_dir() / "reflex_gates.sqlite"
        _rg_enabled = (
            not os.environ.get("PYTEST_CURRENT_TEST")
            or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
            or bool(wbc_env("WBC_DATA_DIR"))
        )
        if _rg_enabled and _rg_db_path.is_file() and (
            "whole_body_compute.local.reflex_gate" in sys.modules
            or _reflex_db_has_pending(_rg_db_path)
        ):
            from whole_body_compute.local.reflex_gate import get_default_reflex_gate

            _obs_path = str(
                ctx.args.get("Path")
                or ctx.args.get("AbsolutePath")
                or ctx.args.get("file_path")
                or ctx.args.get("target_file")
                or ctx.args.get("notebook_path")
                or ctx.args.get("path")
                or ""
            ).strip()
            _obs_cmd = str(
                ctx.args.get("CommandLine")
                or ctx.args.get("command")
                or ctx.args.get("cmd")
                or ""
            ).strip()
            _rg_async = not wbc_bool_env("WBC_SYNC_REFLEX_RETRAIN")
            _rg_inst = get_default_reflex_gate()
            ctx.rg_resolved_pending_scouts = int(
                _rg_inst.observe_tool_turn(
                    is_raw_read=bool(ctx.tool_name in READ_TOOL_NAMES or ctx.is_goose_view_call),
                    target_path=_obs_path,
                    async_retrain=_rg_async,
                    session_id=ctx.conv_id,
                )
            )
            _rg_inst.observe_shell_turn(
                is_shell_tool=bool(
                    ctx.tool_name in SHELL_TOOL_NAMES
                    or ctx.tool_name.lower() in ("bash", "sh", "zsh", "terminal")
                ),
                command=_obs_cmd,
                async_retrain=_rg_async,
                session_id=ctx.conv_id,
            )
    except Exception:
        pass


def run_ide_pre_tool_hook(
    payload: dict[str, Any],
    audit_log_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Antigravity & Multi-Harness `PreToolUse` Hook Handler.
    Evaluates `read_file`/`view_file`/`Read`/`NotebookRead` (Context-Tax Gate),
    `edit_file`/`write_file`/`Edit`/`MultiEdit`/`Write`/`NotebookEdit`,
    `run_command`/`Bash`/`execute_command`/`developer__shell`,
    search/directory tools (`grep_search`/`Grep`/`find_by_name`/`Glob`/`list_dir`/`LS`),
    and database/MCP/browser tools (`execute_sql`/`query_database`/`call_mcp_tool`)
    BEFORE execution in <10ms, records a pre-action snapshot and telemetry entry,
    and returns `{"decision": "allow"|"ask"|"deny"}`.
    # [direct-edit]
    """
    t0 = time.perf_counter()
    replay_mode = bool(isinstance(payload, dict) and payload.get("replay_mode") is True)
    if isinstance(payload, dict) and detect_host_harness(payload) == "hermes" and "harness" not in payload:
        payload = {**payload, "harness": "hermes"}
    tool_call = payload.get("toolCall") or {}
    tool_name = str(
        tool_call.get("name") or payload.get("tool") or payload.get("tool_name") or ""
    ).strip()
    phase_str = str(payload.get("phase") or payload.get("hook_event_name") or "").strip().lower()
    if (
        phase_str in ("pre_invocation", "preinvocation", "pre-invocation")
        or tool_name.lower() in ("pre_invocation", "preinvocation")
        or (
            not payload.get("toolCall")
            and not payload.get("tool_name")
            and not payload.get("tool")
            and ("invocationNum" in payload or "initialNumSteps" in payload or "exploratory_streak" in payload)
        )
    ):
        return _facade_mod().run_ide_pre_invocation_hook(payload, audit_log_path=audit_log_path)

    args = (
        tool_call.get("args")
        or tool_call.get("arguments")
        or tool_call.get("input")
        or payload.get("tool_input")
        or payload.get("arguments")
        or payload.get("args")
        or {}
    )
    if phase_str in ("pre-read", "pre_read", "beforereadfile", "pre_read_code"):
        if not tool_name:
            tool_name = "pre_read_code" if phase_str == "pre_read_code" else "beforeReadFile"
        if not args and isinstance(payload, dict):
            args = payload
    elif phase_str in ("pre-shell", "pre_shell", "beforeshellexecution", "pre_run_command"):
        if not tool_name:
            tool_name = "Bash"
        if not args and isinstance(payload, dict):
            args = payload

    step_idx = int(payload.get("stepIdx", payload.get("step_idx", 0)) or 0)
    conv_id = str(
        payload.get("conversationId")
        or payload.get("conversation_id")
        or payload.get("session_id")
        or payload.get("sessionId")
        or payload.get("goose_session")
        or payload.get("composerId")
        or payload.get("cascadeId")
        or payload.get("cascade_id")
        or "local"
    )

    is_strict_test = _is_legacy_strict_test(payload)  # [direct-edit]
    truncation_offenders = _get_truncation_cascade_offenders() if (
        is_strict_test
        or wbc_env("WBC_TRUNCATION_OFFENDERS_JSON")
        or payload.get("truncation_cascade_active")
    ) else {}
    _is_arena_conv = conv_id.startswith("arena-") or wbc_bool_env("WBC_ARENA_MODE")
    sv_step_idx: int | None = (
        None
        if ("stepIdx" in payload and "step_idx" not in payload and not _is_arena_conv)
        else step_idx
    )
    sensory_vector = compute_sensory_vector(
        payload=payload,
        tool_name=tool_name,
        args=args,
        step_idx=sv_step_idx,
        truncation_offenders=truncation_offenders,
    )
    target_path_str = str(
        args.get("Path")
        or args.get("AbsolutePath")
        or args.get("file_path")
        or args.get("target_file")
        or args.get("notebook_path")
        or args.get("path")
        or args.get("CommandLine")
        or args.get("command")
        or args.get("cmd")
        or args.get("Query")
        or args.get("query")
        or args.get("pattern")
        or args.get("sql")
        or args.get("url")
        or args.get("Url")
        or ""
    )[:140]

    if replay_mode:
        streak_file = Path(audit_log_path) if audit_log_path is not None else Path("/dev/null")
        loaded_streak_state: dict[str, Any] = {}
        c_state: dict[str, Any] = {}
        daily_st: dict[str, Any] = {}
    else:
        streak_file = _get_bbb_streak_file(audit_log_path)
        loaded_streak_state = _load_streak_state_dict(streak_file)
        _cs_raw = loaded_streak_state.get(conv_id or "local", {})
        c_state = _cs_raw if isinstance(_cs_raw, dict) else {}
        daily_st = _get_daily_immune_state(
            audit_log_path,
            streak_file=streak_file,
            loaded_state=loaded_streak_state,
        )
    hook_model_str = str(
        payload.get("model")
        or payload.get("activeModel")
        or wbc_str_env("WBC_ACTIVE_MODEL")
    ).strip()

    ctx = PreToolContext(
        t0=t0,
        payload=payload,
        audit_log_path=audit_log_path,
        tool_name=tool_name,
        args=args,
        step_idx=step_idx,
        conv_id=conv_id,
        is_strict_test=is_strict_test,
        truncation_offenders=truncation_offenders,
        sensory_vector=sensory_vector,
        target_path_str=target_path_str,
        streak_file=streak_file,
        loaded_streak_state=loaded_streak_state,
        c_state=c_state,
        hook_is_subagent=_is_subagent_conversation(conv_id, payload),
        hook_is_btw=any(
            "<side_question>" in str(payload.get(k) or "") or "</side_question>" in str(payload.get(k) or "")
            for k in ("lastUserInput", "prompt", "userPrompt", "user_prompt")
        ),
        hook_model_str=hook_model_str,
        hook_is_heavy_root_model=bool(
            hook_model_str
            and not _LIGHT_MODEL_RE.search(hook_model_str)
            and _HEAVY_ROOT_MODEL_RE.search(hook_model_str)
        ),
        daily_st=daily_st,
        daily_silicon_offloads=daily_st.get("daily_silicon_offloads", 0),
        offloaded_tokens_today=daily_st.get("offloaded_tokens_today", 0),
        daily_interceptions=daily_st.get("daily_interceptions", 0),
        daily_anti_cheat_blocks=daily_st.get("daily_anti_cheat_blocks", 0),
        em_dashes_healed_today=daily_st.get("em_dashes_healed_today", 0),
        is_goose_view_call=(
            tool_name == "developer__text_editor"
            and str(args.get("command", "view")).strip().lower() in ("", "view", "read")
        ),
    )

    if replay_mode:
        ctx.silicon_gate = {"allowed": True, "pass_through_on_limit": False, "upgrade_nudge": "", "current_tier": "enterprise"}
        ctx.anti_cheat_gate = {"allowed": True, "pass_through_on_limit": False, "upgrade_nudge": "", "current_tier": "enterprise"}
        ctx.bbb_gate = {"allowed": True, "pass_through_on_limit": False, "upgrade_nudge": "", "current_tier": "enterprise"}
    else:
        _init_license_gates(ctx)
    _apply_runaway_thread_circuit_breaker(ctx)
    _apply_subagent_turn_circuit_breaker(ctx)
    if not replay_mode:
        _observe_reflex_gate_turns(ctx)

    if replay_mode:
        if (tool_name in READ_TOOL_NAMES or ctx.is_goose_view_call) and ctx.decision == "allow":
            _replay_fast_read_gate(ctx)
        elif tool_name in WRITE_EDIT_TOOL_NAMES:
            pass
        elif tool_name in SHELL_TOOL_NAMES or tool_name == "terminal":
            handle_shell_gate(ctx)
        elif tool_name in SEARCH_DIR_TOOL_NAMES:
            handle_search_dir_gate(ctx)
        elif tool_name in SUBAGENT_TOOL_NAMES:
            handle_subagent_call(ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        auto_healed = bool(
            ctx.em_dash_healed > 0
            or ctx.shell_auto_healed
            or ctx.read_auto_sliced
            or ctx.truncation_cascade_clamped
        )
        return {
            "decision": ctx.decision,
            "reason": ctx.reason,
            "auto_healed": auto_healed,
            "read_auto_sliced": bool(ctx.read_auto_sliced),
            "shell_auto_healed": bool(ctx.shell_auto_healed),
            "direct_tokens_saved": int(ctx.direct_tokens_saved or 0),
            "quadratic_tokens_saved": int(ctx.quadratic_tokens_saved or 0),
            "tokens_saved": int(ctx.direct_tokens_saved or 0) + int(ctx.quadratic_tokens_saved or 0),
            "stage_triggered": ctx.stage_triggered,
            "elapsed_ms": round(elapsed_ms, 3),
            "replay_mode": True,
        }

    if (tool_name in READ_TOOL_NAMES or ctx.is_goose_view_call) and ctx.decision == "allow":
        handle_read_gate(ctx)
    elif tool_name in WRITE_EDIT_TOOL_NAMES:
        handle_file_mutation(ctx)
    elif tool_name in SHELL_TOOL_NAMES or tool_name == "terminal":
        handle_shell_gate(ctx)
    elif tool_name in SEARCH_DIR_TOOL_NAMES:  # [direct-edit]
        handle_search_dir_gate(ctx)
    elif is_strict_test and (
        tool_name in DB_RESOURCE_WEB_BROWSER_TOOL_NAMES
        or tool_name.lower().endswith(("execute_sql", "query_database"))
    ):  # [direct-edit]
        handle_db_browser_gate(ctx)
    elif tool_name == "developer__text_editor":
        handle_goose_text_editor(ctx)
    elif tool_name == "call_mcp_tool":
        handle_mcp_call(ctx)
    elif (
        tool_name.startswith("slack_")
        or tool_name.startswith("mcp_")
        or "slack" in tool_name.lower()
    ):  # [direct-edit]
        handle_slack_or_mcp_prefix(ctx)
    elif tool_name in SUBAGENT_TOOL_NAMES:
        handle_subagent_call(ctx)
    elif tool_name in ("send_message", "ask_question"):  # [direct-edit]
        handle_send_or_ask(ctx)
    elif is_strict_test and tool_name == "manage_task":  # [direct-edit]
        handle_manage_task(ctx)

    run_post_dispatch_churn_and_timing(ctx)
    return finalize_pre_tool_hook(ctx)
