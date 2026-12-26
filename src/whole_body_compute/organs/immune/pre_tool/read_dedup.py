# ruff: noqa: BLE001, S110
"""Options-aware SHA-256 Read-Cache & Diff-Receipt evaluation for Layer 4a `read_gate`."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_path_env

from ..tactile_churn import build_read_diff_receipt, compute_read_window_sha256
from .context import PreToolContext, ReadGateState
from .read_slice import _is_agent_terminal_log

_READ_OPTION_KEYS: tuple[str, ...] = (
    "ByteOffset",
    "SpreadsheetOptions",
    "DocumentOptions",
    "ImageOptions",
    "AudioOptions",
    "VideoOptions",
)

_READ_OPTION_ALIASES: tuple[tuple[str, str], ...] = (
    ("ByteOffset", "byte_offset"),
    ("SpreadsheetOptions", "spreadsheet_options"),
    ("DocumentOptions", "document_options"),
    ("ImageOptions", "image_options"),
    ("AudioOptions", "audio_options"),
    ("VideoOptions", "video_options"),
)


def build_read_options_signature(args: dict[str, Any] | None) -> str:
    """Serialize non-empty non-line `read_file` view selectors into a deterministic JSON string."""
    if not isinstance(args, dict):
        return ""
    present: dict[str, Any] = {}
    for canon_key, snake_key in _READ_OPTION_ALIASES:
        val = args.get(canon_key)
        if val is None or val == {} or val == []:
            val = args.get(snake_key)
        if val is not None and val != {} and val != []:
            present[canon_key] = val
    if not present:
        return ""
    return json.dumps(present, sort_keys=True, separators=(",", ":"))


def build_read_window_key(
    canon_path: str,
    start_line: int,
    end_line: int,
    opts_sig: str = "",
) -> str:
    """Build deterministic cache key scoping line window and optional view selectors."""
    base = f"{canon_path}:{start_line}:{end_line}"
    if opts_sig:
        opt_hash = hashlib.sha256(opts_sig.encode("utf-8")).hexdigest()[:12]
        return f"{base}:opt={opt_hash}"
    return base


def _has_force_read_flag(ctx: PreToolContext) -> bool:
    for container in (ctx.args, ctx.payload):
        if not isinstance(container, dict):
            continue
        for k in ("hint", "query", "reason", "prompt", "user_prompt", "lastUserInput"):
            val = container.get(k)
            if isinstance(val, str) and "[force-read]" in val.lower():
                return True
    return False


def _evaluate_sha256_read_dedup(
    ctx: PreToolContext,
    rs: ReadGateState,
    raw_bytes: bytes | None,
    raw_text: str | None,
) -> bool:
    """Check SHA-256 read-window cache; return True on unchanged dedup hit, or attach diff receipt on change."""
    if (
        not ctx.conv_id
        or ctx.conv_id == "global"
        or rs.is_raw_log
        or rs.fpath.suffix.lower() in (".log", ".out", ".err")
        or wbc_bool_env("WBC_READ_DEDUP_DISABLED")
    ):
        return False
    fpath = rs.fpath
    canon_path = ctx.resolved_read_path or str(fpath.resolve() if fpath.exists() else fpath)
    if _is_agent_terminal_log(canon_path) or _is_agent_terminal_log(rs.raw_path):
        return False
    eff_start = int(rs.start_line or 1) if rs.has_bounds else 1
    eff_end = int(rs.end_line or rs.total_lines) if rs.has_bounds else max(1, int(rs.total_lines or 1))
    file_sha256, window_sha256 = compute_read_window_sha256(
        fpath,
        raw_bytes=raw_bytes,
        start_line=eff_start,
        end_line=eff_end,
    )
    if not file_sha256:
        return False

    opts_sig = build_read_options_signature(ctx.args)
    win_key = build_read_window_key(canon_path, eff_start, eff_end, opts_sig)
    rw_cache = ctx.c_state.get("read_window_cache")
    if not isinstance(rw_cache, dict):
        rw_cache = {}

    prev_entry = rw_cache.get(win_key)
    if not isinstance(prev_entry, dict):
        for entry in rw_cache.values():
            if (
                isinstance(entry, dict)
                and entry.get("canon_path") == canon_path
                and str(entry.get("opts_sig") or "") == opts_sig
                and entry.get("sha256") == file_sha256
                and int(entry.get("start_line", 0)) <= eff_start <= eff_end <= int(entry.get("end_line", 0))
            ):
                prev_entry = entry
                break

    latest_for_file: dict[str, Any] | None = None
    for entry in rw_cache.values():
        if (
            isinstance(entry, dict)
            and entry.get("canon_path") == canon_path
            and (
                latest_for_file is None
                or int(entry.get("step_idx", 0)) >= int(latest_for_file.get("step_idx", 0))
            )
        ):
            latest_for_file = entry

    ctx.read_window_update = {
        "key": win_key,
        "entry": {
            "step_idx": int(ctx.step_idx),
            "sha256": file_sha256,
            "window_sha256": window_sha256,
            "start_line": eff_start,
            "end_line": eff_end,
            "total_lines": int(rs.total_lines or 1),
            "canon_path": canon_path,
            "opts_sig": opts_sig,
        },
    }

    force_read = _has_force_read_flag(ctx)
    _is_auto_slice_redispatch = bool(
        isinstance(prev_entry, dict)
        and prev_entry.get("auto_sliced_pass_through")
        and (time.time() - float(prev_entry.get("ts") or 0.0)) < 10.0
        and (
            rs.has_bounds
            or (
                int(ctx.step_idx) != 0
                and int(ctx.step_idx) == int(prev_entry.get("step_idx", -1))
            )
        )
    )
    if (
        not force_read
        and not _is_auto_slice_redispatch
        and isinstance(prev_entry, dict)
        and str(prev_entry.get("opts_sig") or "") == opts_sig
        and (
            prev_entry.get("sha256") == file_sha256
            or prev_entry.get("window_sha256") == window_sha256
        )
    ):
        prev_step = int(prev_entry.get("step_idx", 0))
        span_count = max(1, eff_end - eff_start + 1)
        est_tokens = min(
            rs.full_tokens_est or 200,
            max(20, int((max(1, rs.fsize) // 4) * (span_count / max(1, int(rs.total_lines or 1))))),
        )
        receipt = (
            f"♻️ [WBC Read-Cache Hit (Re-Read Nudge): `{fpath.name}` L{eff_start}-{eff_end} "
            f"(sha256:{file_sha256[:12]}) unchanged since Step {prev_step}]\n"
            f"Reuse prior context from Step {prev_step} (pass `[force-read]` in prompt/hint if re-ingestion is required)."
        )
        ctx.read_dedup_hit = True
        ctx.direct_tokens_saved = est_tokens
        ctx.quadratic_tokens_saved = est_tokens * max(1, 25 - ctx.step_idx)
        ctx.ephemeral_message = receipt
        ctx.reason = receipt
        if not wbc_bool_env("WBC_READ_DEDUP_ALLOW_ONLY"):
            ctx.decision = "deny"
            ctx.stage_triggered = 1
            ctx.context_gate_triggered = True
        return True

    try:
        _snap_dir = (
            (wbc_path_env("WBC_DIR", expanduser=False) or (Path.home() / ".whole_body_compute"))
            / "run"
            / "read_snapshots"
        )
        _curr_snap = _snap_dir / f"{file_sha256[:24]}.txt"
        _need_diff = (
            not force_read
            and not opts_sig
            and isinstance(latest_for_file, dict)
            and latest_for_file.get("sha256") != file_sha256
            and rs.fsize <= 262_144
        )
        _need_write = rs.fsize <= 262_144 and not _curr_snap.is_file()
        if _need_diff or _need_write:
            curr_text = raw_text
            if curr_text is None:
                curr_text = (
                    raw_bytes.decode("utf-8", errors="replace")
                    if raw_bytes is not None
                    else fpath.read_text(encoding="utf-8", errors="replace")
                )
            if _need_diff and curr_text is not None:
                _prev_sha = str(latest_for_file.get("sha256") or "")
                _prev_snap = _snap_dir / f"{_prev_sha[:24]}.txt" if _prev_sha else None
                if _prev_snap is not None and _prev_snap.is_file() and _prev_snap.stat().st_size <= 262_144:
                    prev_text = _prev_snap.read_text(encoding="utf-8", errors="replace")
                    diff_receipt = build_read_diff_receipt(
                        prev_text,
                        curr_text,
                        file_name=fpath.name,
                        prev_step=int(latest_for_file.get("step_idx", 0)),
                        curr_step=int(ctx.step_idx),
                    )
                    if diff_receipt is not None:
                        d_saved = max(0, diff_receipt["prev_tokens_est"] - diff_receipt["diff_tokens_est"])
                        diff_receipt["direct_tokens_saved"] = d_saved
                        diff_receipt["quadratic_tokens_saved"] = d_saved * max(1, 25 - ctx.step_idx)
                        ctx.read_diff_receipt = diff_receipt
            if _need_write and curr_text is not None:
                try:
                    _curr_snap.write_text(curr_text, encoding="utf-8")
                except FileNotFoundError:
                    _snap_dir.mkdir(parents=True, exist_ok=True)
                    _curr_snap.write_text(curr_text, encoding="utf-8")
    except Exception:
        pass
    return False


def record_post_read_window_cache(
    *,
    target_path_str: str,
    args: dict[str, Any],
    step_idx: int,
    post_c_state: dict[str, Any],
) -> bool:
    """Record PostToolUse read-window SHA-256 + options signature into `post_c_state`."""
    rw_fpath = Path(target_path_str)
    if not rw_fpath.is_file() or rw_fpath.is_symlink():
        return False
    rw_raw_bytes = rw_fpath.read_bytes()
    rw_total_lines = max(1, rw_raw_bytes.decode("utf-8", errors="replace").count("\n") + 1)
    rw_start = int(args.get("StartLine") or args.get("start_line") or args.get("offset") or 1)
    if args.get("EndLine") or args.get("end_line"):
        rw_end = int(args.get("EndLine") or args.get("end_line"))
    elif args.get("limit"):
        rw_end = rw_start + int(args["limit"]) - 1
    else:
        rw_end = rw_total_lines
    rw_end = max(rw_start, min(rw_end, rw_total_lines))
    rw_canon = str(rw_fpath.resolve())
    rw_fsha, rw_wsha = compute_read_window_sha256(
        rw_fpath, raw_bytes=rw_raw_bytes, start_line=rw_start, end_line=rw_end
    )
    if not rw_fsha:
        return False

    dirty = False
    rw_cache = post_c_state.get("read_window_cache")
    if not isinstance(rw_cache, dict):
        rw_cache = {}
    rw_opts_sig = build_read_options_signature(args)
    rw_key = build_read_window_key(rw_canon, rw_start, rw_end, rw_opts_sig)
    rw_prev = rw_cache.get(rw_key)
    if not (
        isinstance(rw_prev, dict)
        and rw_prev.get("sha256") == rw_fsha
        and rw_prev.get("window_sha256") == rw_wsha
        and str(rw_prev.get("opts_sig") or "") == rw_opts_sig
    ):
        rw_cache.pop(rw_key, None)
        rw_cache[rw_key] = {
            "step_idx": int(step_idx or 0),
            "sha256": rw_fsha,
            "window_sha256": rw_wsha,
            "start_line": rw_start,
            "end_line": rw_end,
            "total_lines": rw_total_lines,
            "canon_path": rw_canon,
            "opts_sig": rw_opts_sig,
        }
        if len(rw_cache) > 64:
            for old_k in list(rw_cache.keys())[: len(rw_cache) - 64]:
                rw_cache.pop(old_k, None)
        post_c_state["read_window_cache"] = rw_cache
        dirty = True

    if len(rw_raw_bytes) <= 262_144:
        rw_snap_dir = (
            (wbc_path_env("WBC_DIR", expanduser=False) or (Path.home() / ".whole_body_compute"))
            / "run"
            / "read_snapshots"
        )
        rw_snap_file = rw_snap_dir / f"{rw_fsha[:24]}.txt"
        if not rw_snap_file.is_file():
            text = rw_raw_bytes.decode("utf-8", errors="replace")
            try:
                rw_snap_file.write_text(text, encoding="utf-8")
            except FileNotFoundError:
                rw_snap_dir.mkdir(parents=True, exist_ok=True)
                rw_snap_file.write_text(text, encoding="utf-8")
    return dirty
