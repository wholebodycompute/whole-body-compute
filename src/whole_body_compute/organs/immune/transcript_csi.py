# ruff: noqa: BLE001, S110, SIM103
"""Layer 2b: Transcript CSI saturation tracking, root snowball metrics, and benchmark polling advisory."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile

from . import airlock as _airlock  # noqa: F401
from .state import _BENCH_POLL_STATE, _facade_mod, _get_wbc_run_dir

CSI_WARN_BUCKET_KB = 320.0

_BENCH_WORKLOAD_RE = lazy_compile(
    r"(benchmarks/|swe[-_]?bench|agentdojo|cyberseceval|os[-_]?harm|"
    r"qlora|lora|mlx_lm|shadow[-_]?suite|gauntlet|pareto|localbench|muse_benchmark)",
    re.IGNORECASE,
)
_HEAVY_ROOT_MODEL_RE = lazy_compile(
    r"(carbon|hydrogen|pro|opus|sonnet|gpt-5)",
    re.IGNORECASE,
)
_LIGHT_MODEL_RE = lazy_compile(
    r"(?:flash[-_ ]?lite|\bflash\b|\bneon\b|\bhelium\b|\bhaiku\b|(?:^|[-_ ./])(?:mini|nano)(?:$|[-_ ./0-9]))",
    re.IGNORECASE,
)


def _resolve_transcript_metrics_for_hook(
    payload: dict[str, Any],
    conv_id: str,
) -> tuple[str, float]:
    """Resolve `(transcript_path_str, transcript_kb)` from hook payload or conversation logs."""
    transcript_path_str = str(payload.get("transcriptPath") or payload.get("transcript_path") or "").strip()
    if not transcript_path_str and conv_id and conv_id not in ("local", "global"):
        env_brain = os.environ.get("AGY_BRAIN_DIR") or os.environ.get("ANTIGRAVITY_BRAIN_DIR")
        base_brain = Path(env_brain).expanduser() if env_brain else (Path.home() / ".gemini" / "antigravity" / "brain")
        logs_dir = base_brain / conv_id / ".system_generated" / "logs"
        cand_full = logs_dir / "transcript_full.jsonl"
        cand_tp = logs_dir / "transcript.jsonl"
        if cand_full.is_file() and not cand_full.is_symlink():
            transcript_path_str = str(cand_full)
        elif cand_tp.is_file() and not cand_tp.is_symlink():
            transcript_path_str = str(cand_tp)
    elif transcript_path_str:
        tp_cand = Path(transcript_path_str)
        if tp_cand.name == "transcript.jsonl":
            sibling_full = tp_cand.with_name("transcript_full.jsonl")
            if sibling_full.is_file() and not sibling_full.is_symlink():
                transcript_path_str = str(sibling_full)
    transcript_kb = 0.0
    if transcript_path_str:
        tp = Path(transcript_path_str)
        if tp.is_file():
            try:
                transcript_kb = round(tp.stat().st_size / 1024.0, 1)
            except Exception:
                pass
    if transcript_kb <= 0.0:
        try:
            transcript_kb = float(payload.get("transcript_kb") or payload.get("transcriptKb") or 0.0)
        except (TypeError, ValueError):
            transcript_kb = 0.0
    return (transcript_path_str, transcript_kb)


def _inspect_hook_transcript_post_checkpoint(
    transcript_path_str: str,
    fallback_kb: float,
) -> tuple[int, float, int, bool]:
    """
    Stream transcript line-by-line to compute `(active_steps, active_kb, compaction_count, has_side_question)`.
    Only counts a line as a compaction boundary when `json.loads(line).get("type") == "CHECKPOINT"`,
    preventing tool outputs mentioning `"CHECKPOINT"` from spoofing a compaction reset.
    """
    if not transcript_path_str:
        return (0, fallback_kb, 0, False)
    tp = Path(transcript_path_str)
    if not tp.is_file():
        return (0, fallback_kb, 0, False)

    total_steps = 0
    total_bytes = 0
    compaction_count = 0
    active_steps = 0
    active_bytes = 0
    has_side_question = False

    try:
        with open(tp, "rb") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                line_len = len(raw_line)
                total_steps += 1
                total_bytes += line_len

                if not has_side_question and (
                    b"<side_question>" in stripped or b"</side_question>" in stripped
                ):
                    try:
                        sq_obj = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(sq_obj, dict) and sq_obj.get("type") in (
                            "USER_INPUT",
                            "SYSTEM",
                            "SYSTEM_MESSAGE",
                            "user",
                            None,
                        ):
                            has_side_question = True
                    except Exception:
                        if total_steps <= 10:
                            has_side_question = True

                is_cp = False
                if b"CHECKPOINT" in stripped and b"type" in stripped:
                    try:
                        cp_obj = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(cp_obj, dict) and cp_obj.get("type") == "CHECKPOINT":
                            is_cp = True
                    except Exception:
                        is_cp = False
                elif b"compact_boundary" in stripped:
                    try:
                        cc_cp = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(cc_cp, dict) and cc_cp.get("subtype") == "compact_boundary":
                            is_cp = True
                    except Exception:
                        is_cp = False

                if is_cp:
                    compaction_count += 1
                    active_steps = 1
                    active_bytes = line_len
                else:
                    active_steps += 1
                    active_bytes += line_len
    except Exception:
        return (0, fallback_kb, 0, False)

    if compaction_count > 0:
        active_kb = round(active_bytes / 1024.0, 1)
    else:
        active_kb = fallback_kb if fallback_kb > 0.0 else round(total_bytes / 1024.0, 1)
    return (active_steps, active_kb, compaction_count, has_side_question)


_SUBAGENT_TOOL_NAMES: frozenset[str] = frozenset({"invoke_subagent", "Task", "Agent"})
_EDIT_TOOL_NAMES: frozenset[str] = frozenset({
    "edit_file",
    "replace_file_content",
    "multi_replace_file_content",
    "write_to_file",
    "Edit",
    "MultiEdit",
    "Write",
    "NotebookEdit",
})
_SLASH_SKIP_RE = lazy_compile(r"^\s*/(?:compact|btw)(?:\b|$)", re.IGNORECASE)
_USER_REQ_INNER_RE = lazy_compile(
    r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>",
    re.DOTALL | re.IGNORECASE,
)


def _extract_tool_call_name(tc: dict[str, Any]) -> str:
    fn = tc.get("function")
    fn_name = fn.get("name") if isinstance(fn, dict) else ""
    return str(tc.get("name") or tc.get("tool") or tc.get("toolName") or fn_name or "").strip()


def _extract_tool_call_args(tc: dict[str, Any]) -> dict[str, Any]:
    raw_args = tc.get("args")
    if raw_args is None:
        raw_args = tc.get("input")
    if raw_args is None:
        raw_args = tc.get("arguments")
    if raw_args is None and isinstance(tc.get("function"), dict):
        raw_args = tc["function"].get("arguments")
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except Exception:
            raw_args = {}
    return raw_args if isinstance(raw_args, dict) else {}


def _extract_edit_file_path_from_args(args: dict[str, Any]) -> str:
    for key in ("TargetFile", "file_path", "AbsolutePath", "target_file", "path", "Path", "notebook_path"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return os.path.normpath(val.strip())
    return ""


def _extract_edit_file_paths(obj: dict[str, Any]) -> list[str]:
    """Extract normalized target file paths from structured edit/write tool calls."""
    paths: list[str] = []
    if str(obj.get("type") or "").strip() == "TOOL_CALL":
        tc_inner = obj.get("toolCall")
        tc_inner_dict = tc_inner if isinstance(tc_inner, dict) else {}
        t_name = str(obj.get("toolName") or obj.get("name") or tc_inner_dict.get("name") or "").strip()
        if t_name in _EDIT_TOOL_NAMES:
            args = _extract_tool_call_args(tc_inner_dict or obj)
            ep = _extract_edit_file_path_from_args(args)
            if ep:
                paths.append(ep)

    msg_obj = obj.get("message")
    containers: tuple[dict[str, Any], ...] = (obj, msg_obj) if isinstance(msg_obj, dict) else (obj,)
    for container in containers:
        raw_tcs = container.get("tool_calls")
        if isinstance(raw_tcs, list):
            for tc in raw_tcs:
                if isinstance(tc, dict) and _extract_tool_call_name(tc) in _EDIT_TOOL_NAMES:
                    ep = _extract_edit_file_path_from_args(_extract_tool_call_args(tc))
                    if ep:
                        paths.append(ep)
        content_blocks = container.get("content")
        if isinstance(content_blocks, list):
            for blk in content_blocks:
                if (
                    isinstance(blk, dict)
                    and blk.get("type") == "tool_use"
                    and str(blk.get("name") or "").strip() in _EDIT_TOOL_NAMES
                ):
                    raw_in = blk.get("input")
                    if isinstance(raw_in, dict):
                        ep = _extract_edit_file_path_from_args(raw_in)
                        if ep:
                            paths.append(ep)
    return paths


def _count_structured_subagent_calls(obj: dict[str, Any]) -> int:
    """Count structured subagent calls from AGY/OpenAI `tool_calls`, `TOOL_CALL`, or Claude `tool_use` blocks."""
    count = 0
    if str(obj.get("type") or "").strip() == "TOOL_CALL":
        tc_inner = obj.get("toolCall")
        tc_inner_name = tc_inner.get("name") if isinstance(tc_inner, dict) else ""
        t_name = str(obj.get("toolName") or obj.get("name") or tc_inner_name or "").strip()
        if t_name in _SUBAGENT_TOOL_NAMES:
            count += 1

    msg_obj = obj.get("message")
    containers: tuple[dict[str, Any], ...] = (obj, msg_obj) if isinstance(msg_obj, dict) else (obj,)
    for container in containers:
        raw_tcs = container.get("tool_calls")
        if isinstance(raw_tcs, list):
            for tc in raw_tcs:
                if isinstance(tc, dict) and _extract_tool_call_name(tc) in _SUBAGENT_TOOL_NAMES:
                    count += 1
        content_blocks = container.get("content")
        if isinstance(content_blocks, list):
            for blk in content_blocks:
                if (
                    isinstance(blk, dict)
                    and blk.get("type") == "tool_use"
                    and str(blk.get("name") or "").strip() in _SUBAGENT_TOOL_NAMES
                ):
                    count += 1
    return count


def _inspect_root_snowball_metrics(
    transcript_path_str: str,
    fallback_kb: float,
) -> dict[str, Any]:
    """Single-pass byte-filtered transcript scanner for root snowball metrics (<3ms on 1MB)."""
    metrics: dict[str, Any] = {
        "active_planner_turns": 0,
        "latest_ctx": int((fallback_kb * 1024) / 4) if fallback_kb > 0.0 else 0,
        "max_ctx": 0,
        "turns_over_100k": 0,
        "subagent_calls": 0,
        "same_file_edit_churn": 0,
        "dctx_3t": 0,
        "active_model": "",
        "compaction_count": 0,
    }
    if not transcript_path_str:
        return metrics
    tp = Path(transcript_path_str)
    if not tp.is_file():
        return metrics

    active_bytes = 0
    seen_assistant_msg_ids: set[str] = set()
    file_edit_counts: dict[str, int] = {}
    ctx_history: list[int] = []
    try:
        with open(tp, "rb") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                active_bytes += len(raw_line)
                if b"CHECKPOINT" in stripped and b"type" in stripped:
                    try:
                        cp_obj = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(cp_obj, dict) and cp_obj.get("type") == "CHECKPOINT":
                            metrics["compaction_count"] += 1
                            metrics["active_planner_turns"] = 0
                            metrics["latest_ctx"] = 0
                            metrics["subagent_calls"] = 0
                            metrics["same_file_edit_churn"] = 0
                            metrics["dctx_3t"] = 0
                            seen_assistant_msg_ids.clear()
                            file_edit_counts.clear()
                            ctx_history.clear()
                            active_bytes = len(raw_line)
                            continue
                    except Exception:
                        pass
                elif b"compact_boundary" in stripped:
                    try:
                        cc_cp = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(cc_cp, dict) and cc_cp.get("subtype") == "compact_boundary":
                            metrics["compaction_count"] += 1
                            metrics["active_planner_turns"] = 0
                            metrics["latest_ctx"] = 0
                            metrics["subagent_calls"] = 0
                            metrics["same_file_edit_churn"] = 0
                            metrics["dctx_3t"] = 0
                            seen_assistant_msg_ids.clear()
                            file_edit_counts.clear()
                            ctx_history.clear()
                            active_bytes = len(raw_line)
                            continue
                    except Exception:
                        pass

                parsed_obj: dict[str, Any] | None = None
                if b"PLANNER_RESPONSE" in stripped:
                    try:
                        step = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(step, dict):
                            parsed_obj = step
                            if step.get("type") == "PLANNER_RESPONSE":
                                metrics["active_planner_turns"] += 1
                                in_tok = int(step.get("input_tokens") or 0)
                                cache_tok = int(step.get("cache_read_tokens") or 0)
                                ctx_tok = (
                                    in_tok + cache_tok
                                    if (in_tok + cache_tok) > 0
                                    else int(active_bytes / 4)
                                )
                                metrics["latest_ctx"] = ctx_tok
                                metrics["max_ctx"] = max(metrics["max_ctx"], ctx_tok)
                                ctx_history.append(ctx_tok)
                                if ctx_tok > 100_000:
                                    metrics["turns_over_100k"] += 1
                                if step.get("model"):
                                    metrics["active_model"] = str(step["model"])
                    except Exception:
                        pass
                elif b'"assistant"' in stripped and b'"usage"' in stripped:
                    try:
                        cc_step = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(cc_step, dict):
                            parsed_obj = cc_step
                            if cc_step.get("type") == "assistant":
                                msg_obj = cc_step.get("message")
                                if isinstance(msg_obj, dict):
                                    usage_obj = msg_obj.get("usage")
                                    if isinstance(usage_obj, dict):
                                        msg_id = str(msg_obj.get("id") or "").strip()
                                        is_new_turn = not msg_id or msg_id not in seen_assistant_msg_ids
                                        if msg_id:
                                            seen_assistant_msg_ids.add(msg_id)
                                        in_tok = int(usage_obj.get("input_tokens") or 0)
                                        cache_read = int(usage_obj.get("cache_read_input_tokens") or 0)
                                        cache_create = int(usage_obj.get("cache_creation_input_tokens") or 0)
                                        ctx_tok = (
                                            in_tok + cache_read + cache_create
                                            if (in_tok + cache_read + cache_create) > 0
                                            else int(active_bytes / 4)
                                        )
                                        metrics["latest_ctx"] = ctx_tok
                                        metrics["max_ctx"] = max(metrics["max_ctx"], ctx_tok)
                                        if is_new_turn:
                                            metrics["active_planner_turns"] += 1
                                            ctx_history.append(ctx_tok)
                                            if ctx_tok > 100_000:
                                                metrics["turns_over_100k"] += 1
                                        if msg_obj.get("model"):
                                            metrics["active_model"] = str(msg_obj["model"])
                    except Exception:
                        pass
                elif b"Model Selection" in stripped:
                    try:
                        obj = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(obj, dict):
                            parsed_obj = obj
                            if obj.get("model"):
                                metrics["active_model"] = str(obj["model"])
                    except Exception:
                        pass

                if parsed_obj is None and (
                    b"invoke_subagent" in stripped
                    or b'"Task"' in stripped
                    or b'"Agent"' in stripped
                    or b"edit_file" in stripped
                    or b"replace_file_content" in stripped
                    or b"multi_replace_file_content" in stripped
                    or b"write_to_file" in stripped
                    or b'"Edit"' in stripped
                    or b'"MultiEdit"' in stripped
                    or b'"Write"' in stripped
                    or b'"NotebookEdit"' in stripped
                ):
                    try:
                        cand_obj = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(cand_obj, dict):
                            parsed_obj = cand_obj
                    except Exception:
                        parsed_obj = None

                if parsed_obj is not None:
                    metrics["subagent_calls"] += _count_structured_subagent_calls(parsed_obj)
                    for edit_path in _extract_edit_file_paths(parsed_obj):
                        file_edit_counts[edit_path] = file_edit_counts.get(edit_path, 0) + 1
    except Exception:
        return metrics
    metrics["same_file_edit_churn"] = max(file_edit_counts.values(), default=0)
    if len(ctx_history) >= 4:
        metrics["dctx_3t"] = ctx_history[-1] - ctx_history[-4]
    elif len(ctx_history) >= 2:
        metrics["dctx_3t"] = ctx_history[-1] - ctx_history[0]
    return metrics


def _evaluate_bench_polling_advisory(
    *,
    conv_id: str,
    tool_name: str,
    args: dict[str, Any],
    payload: dict[str, Any],
    is_subagent: bool,
) -> str:
    """Detect root carbon/hydrogen benchmark polling loops and return a soft advisory."""
    if is_subagent:
        return ""
    model_str = str(
        payload.get("model")
        or payload.get("activeModel")
        or os.environ.get("WBC_ACTIVE_MODEL", "")
    ).strip()
    if not model_str or _LIGHT_MODEL_RE.search(model_str) or not _HEAVY_ROOT_MODEL_RE.search(model_str):
        return ""

    state = _BENCH_POLL_STATE.setdefault(conv_id, {})

    args_text = json.dumps(args, ensure_ascii=False)
    matches_bench = bool(_BENCH_WORKLOAD_RE.search(args_text))

    if tool_name in ("run_command", "Bash", "execute_command", "developer__shell"):
        wait_ms = args.get("WaitMsBeforeAsync")
        notif_sec = args.get("NotificationTimeoutSeconds")
        is_async = (wait_ms is not None and int(wait_ms) <= 2000) or (notif_sec is not None)
        if is_async and matches_bench:
            state["bench_task_active"] = True
            return ""
        cmd_str = str(args.get("CommandLine") or args.get("command") or "").strip()
        is_probe = bool(re.match(r"^\s*(ps|pgrep|tail|wc\s+-l|ls\s+-l|cat)\b", cmd_str))
        if not (is_probe and (state.get("bench_task_active") or matches_bench)):
            return ""
    elif tool_name == "manage_task":
        action_val = str(args.get("Action") or args.get("action") or "").strip().lower()
        if action_val not in ("status", "list"):
            return ""
        if not (state.get("bench_task_active") or matches_bench):
            return ""
    elif tool_name == "schedule":
        if not (state.get("bench_task_active") or matches_bench):
            return ""
    else:
        return ""

    poll_count = int(state.get("bench_poll_count", 0)) + 1
    state["bench_poll_count"] = poll_count
    if poll_count not in (2, 5, 10):
        return ""

    return (
        f"[🏎️ BBB Benchmark Polling Advisory (poll #{poll_count} on {model_str})]: "
        "Root carbon/hydrogen turns re-ingest full context on every timer/task poll. "
        "Stop polling via schedule/manage_task and delegate single-flight benchmark, eval, or training runs to "
        'invoke_subagent(TypeName="wbc-bench", Model="flash_lite", Workspace="inherit") for a <=300-token scorecard.'
    )


def _unwrap_user_prompt_text(raw: str) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return ""
    m = _USER_REQ_INNER_RE.search(txt)
    return m.group(1).strip() if m else txt


def _is_claude_user_prompt_entry(obj: dict[str, Any]) -> bool:
    if obj.get("type") != "user":
        return False
    msg = obj.get("message")
    content = msg.get("content") if isinstance(msg, dict) else obj.get("content")
    if isinstance(content, list):
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return False
        return any(isinstance(b, dict) and b.get("type") == "text" for b in content)
    return isinstance(content, str) and bool(content.strip())


def _extract_user_entry_text(obj: dict[str, Any]) -> str:
    ui = obj.get("userInput")
    if isinstance(ui, dict) and ui.get("text"):
        return _unwrap_user_prompt_text(str(ui["text"]))
    msg = obj.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        if isinstance(content, str):
            return _unwrap_user_prompt_text(content)
        if isinstance(content, list):
            parts = [
                str(b.get("text") or "")
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            return _unwrap_user_prompt_text(" ".join(p for p in parts if p))
    return _unwrap_user_prompt_text(str(obj.get("text") or obj.get("content") or ""))


def _inspect_preinv_user_turn_state(
    payload: dict[str, Any],
    transcript_path_str: str = "",
) -> dict[str, Any]:
    """
    Determine whether the current PreInvocation/UserPromptSubmit call is a fresh `USER_INPUT` turn
    (not mid-loop `>0` steps after `USER_INPUT`) and whether it is a `/compact` or `/btw` slash command.
    """
    raw_payload_prompt = str(
        payload.get("lastUserInput")
        or payload.get("prompt")
        or payload.get("userPrompt")
        or payload.get("user_prompt")
        or payload.get("composer_prompt")
        or ""
    ).strip()
    clean_payload_prompt = _unwrap_user_prompt_text(raw_payload_prompt)

    inv_raw = payload.get("invocationNum")
    inv_int: int | None = None
    if inv_raw is not None and not isinstance(inv_raw, bool):
        s_inv = str(inv_raw).strip()
        if s_inv.isdigit():
            inv_int = int(s_inv)

    if inv_int is not None and inv_int >= 1:
        return {
            "is_fresh_user_turn": False,
            "is_slash_skip": bool(_SLASH_SKIP_RE.match(clean_payload_prompt)),
            "user_prompt": clean_payload_prompt,
            "steps_since_user_input": 1,
        }

    hook_event = str(
        payload.get("hook_event_name") or payload.get("hookEventName") or ""
    ).strip()
    if hook_event == "UserPromptSubmit":
        return {
            "is_fresh_user_turn": True,
            "is_slash_skip": bool(_SLASH_SKIP_RE.match(clean_payload_prompt)),
            "user_prompt": clean_payload_prompt,
            "steps_since_user_input": 0,
        }

    tp_str = (
        transcript_path_str
        or str(payload.get("transcriptPath") or payload.get("transcript_path") or "").strip()
    )
    if tp_str:
        tp = Path(tp_str)
        if tp.is_file():
            try:
                size = tp.stat().st_size
                with tp.open("rb") as fh:
                    if size > 65536:
                        fh.seek(size - 65536)
                    tail_lines = fh.read().decode("utf-8", errors="replace").splitlines()
                if size > 65536 and tail_lines:
                    tail_lines = tail_lines[1:]

                has_tp_user_input = False
                last_tp_user_text = ""
                steps_since_user_input = 0
                for raw_ln in reversed(tail_lines):
                    s_ln = raw_ln.strip()
                    if not s_ln:
                        continue
                    try:
                        obj = json.loads(s_ln)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    etype = str(obj.get("type") or "").strip()
                    if etype in ("SYSTEM_MESSAGE", "CHECKPOINT", "summary") or (
                        obj.get("subtype") == "compact_boundary"
                    ):
                        continue
                    if etype == "USER_INPUT" or _is_claude_user_prompt_entry(obj):
                        has_tp_user_input = True
                        last_tp_user_text = _extract_user_entry_text(obj)
                        break
                    steps_since_user_input += 1

                if has_tp_user_input and steps_since_user_input == 0:
                    is_fresh = True
                elif steps_since_user_input >= 1:
                    is_fresh = bool(
                        clean_payload_prompt
                        and (not has_tp_user_input or clean_payload_prompt != last_tp_user_text)
                    )
                else:
                    is_fresh = bool(clean_payload_prompt or inv_int == 0)

                eff_prompt = clean_payload_prompt or last_tp_user_text
                return {
                    "is_fresh_user_turn": is_fresh,
                    "is_slash_skip": bool(_SLASH_SKIP_RE.match(eff_prompt)),
                    "user_prompt": eff_prompt,
                    "steps_since_user_input": steps_since_user_input,
                }
            except Exception:
                pass

    is_fresh = bool(clean_payload_prompt or inv_int == 0)
    return {
        "is_fresh_user_turn": is_fresh,
        "is_slash_skip": bool(_SLASH_SKIP_RE.match(clean_payload_prompt)),
        "user_prompt": clean_payload_prompt,
        "steps_since_user_input": 0,
    }


def _is_btw_side_thread(
    payload: dict[str, Any],
    transcript_kb: float,
    raw_initial_steps: int,
    has_side_question_in_tp: bool = False,
) -> bool:
    """Detect ephemeral `/btw` side-question threads so Organ 04 flush nudges never misfire."""
    if has_side_question_in_tp:
        return True
    prompt_str = str(
        payload.get("lastUserInput")
        or payload.get("prompt")
        or payload.get("userPrompt")
        or ""
    )
    if "<side_question>" in prompt_str or "</side_question>" in prompt_str:
        return True
    has_explicit_tp = bool(payload.get("transcriptPath") or payload.get("transcript_path"))
    if raw_initial_steps >= 100 and (
        0.0 < transcript_kb < 32.0 or (has_explicit_tp and transcript_kb < 32.0)
    ):
        return True
    return False


def _parse_csi_watermark(raw: str) -> tuple[int, int]:
    """Parse `<epoch>:<bucket>` or legacy `<bucket>` watermark content into `(epoch, bucket)`."""
    s = (raw or "").strip()
    if not s:
        return (0, 0)
    if ":" in s:
        ep_s, bk_s = s.split(":", 1)
        try:
            return (max(0, int(ep_s.strip() or "0")), max(0, int(bk_s.strip() or "0")))
        except ValueError:
            return (0, 0)
    try:
        return (0, max(0, int(s)))
    except ValueError:
        return (0, 0)


def _check_and_mark_csi_bucket(
    conv_id: str,
    transcript_kb: float,
    bucket_kb: float = CSI_WARN_BUCKET_KB,
    *,
    steps: int = 0,
    min_bucket: int = 1,
    compaction_count: int = 0,
    live_ctx_tokens: int = 0,
) -> int:
    """Return new 320KB/step/token saturation bucket index (>=min_bucket) once per compaction-epoch crossing."""
    byte_bucket = int(transcript_kb // bucket_kb) if transcript_kb >= bucket_kb else 0
    step_bucket = 3 if steps >= 350 else (2 if steps >= 280 else (1 if steps >= 150 else 0))
    tok_bucket = (
        3
        if live_ctx_tokens >= 180_000
        else (2 if live_ctx_tokens >= 140_000 else (1 if live_ctx_tokens >= 80_000 else 0))
    )
    csi_bucket = max(byte_bucket, step_bucket, tok_bucket)
    if csi_bucket < min_bucket:
        return 0
    cur_epoch = max(0, int(compaction_count))
    safe_conv_marker = re.sub(r"[^A-Za-z0-9_-]", "", str(conv_id or "global"))[:64] or "global"
    run_dir_fn = getattr(_facade_mod(), "_get_wbc_run_dir", _get_wbc_run_dir)
    marker_path = run_dir_fn() / f"wbc_csi_warned_{safe_conv_marker}"
    last_epoch = 0
    last_bucket = 0
    try:
        if marker_path.is_file():
            last_epoch, last_bucket = _parse_csi_watermark(
                marker_path.read_text(encoding="utf-8")
            )
    except Exception:
        last_epoch, last_bucket = (0, 0)
    if cur_epoch > last_epoch:
        last_bucket = 0
    elif cur_epoch < last_epoch:
        return 0
    if csi_bucket <= last_bucket:
        return 0
    try:
        marker_val = f"{cur_epoch}:{csi_bucket}" if cur_epoch > 0 else str(csi_bucket)
        marker_path.write_text(marker_val, encoding="utf-8")
    except Exception:
        pass
    return csi_bucket
