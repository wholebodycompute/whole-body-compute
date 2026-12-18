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
    r"(flash_lite|flash|neon|haiku|mini|nano)",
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
                            seen_assistant_msg_ids.clear()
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
                            seen_assistant_msg_ids.clear()
                            active_bytes = len(raw_line)
                            continue
                    except Exception:
                        pass

                cc_step_parsed: dict[str, Any] | None = None
                if b"PLANNER_RESPONSE" in stripped:
                    try:
                        step = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(step, dict) and step.get("type") == "PLANNER_RESPONSE":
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
                            if ctx_tok > 100_000:
                                metrics["turns_over_100k"] += 1
                            if step.get("model"):
                                metrics["active_model"] = str(step["model"])
                    except Exception:
                        pass
                elif b'"assistant"' in stripped and b'"usage"' in stripped:
                    try:
                        cc_step = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(cc_step, dict) and cc_step.get("type") == "assistant":
                            cc_step_parsed = cc_step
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
                                        if ctx_tok > 100_000:
                                            metrics["turns_over_100k"] += 1
                                    if msg_obj.get("model"):
                                        metrics["active_model"] = str(msg_obj["model"])
                    except Exception:
                        pass
                elif b"Model Selection" in stripped:
                    try:
                        obj = json.loads(stripped.decode("utf-8", errors="replace"))
                        if isinstance(obj, dict) and obj.get("model"):
                            metrics["active_model"] = str(obj["model"])
                    except Exception:
                        pass

                if cc_step_parsed is not None:
                    content_blocks = (cc_step_parsed.get("message") or {}).get("content")
                    if isinstance(content_blocks, list):
                        for blk in content_blocks:
                            if (
                                isinstance(blk, dict)
                                and blk.get("type") == "tool_use"
                                and blk.get("name") in ("Task", "Agent")
                            ):
                                metrics["subagent_calls"] += 1
                elif b"invoke_subagent" in stripped or b'"Task"' in stripped or b'"Agent"' in stripped:
                    metrics["subagent_calls"] += 1
    except Exception:
        return metrics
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
