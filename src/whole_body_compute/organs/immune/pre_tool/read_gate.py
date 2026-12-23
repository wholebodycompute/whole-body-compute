# ruff: noqa: BLE001, PIE810, S110
"""Layer 4a Read Context-Tax Gate (Part 1): bounds, secret blindfold, exemptions, and bounded fast-path."""

from __future__ import annotations

import ast
import json
import os
import stat
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_int_env,
    wbc_path_env,
    wbc_str_env,
)
from whole_body_compute.organs.immune_slicers import (
    BINARY_MEDIA_EXTENSIONS,
    _build_fast_file_symbol_outline,
    is_jsonl_path,
    is_markdown_path,
)

from ..churn_retry import _render_pyi_skeleton_fallback
from ..state import (
    _ALL_PATH_ALIAS_KEYS,
    _CC_PATH_ALIAS_KEYS,
    _FILE_LINE_COUNT_CACHE,
    _FILE_LINE_COUNT_CACHE_LOCK,
    _MAX_FILE_LINE_COUNT_CACHE,
    _is_sensitive_credential_path,
)
from ..streak_state import _fast_resolve_path_and_lstat, _record_daily_immune_metric
from ..tactile_churn import build_read_diff_receipt, compute_read_window_sha256
from .context import PreToolContext, ReadGateState, stash_preinv_context
from .read_deny_recon import apply_strict_slice_denial, evaluate_read_recon_gate
from .read_slice import _is_agent_terminal_log, handle_large_file_read

_CODE_AND_TEXT_SUFFIXES = (
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".astro", ".rs", ".go",
    ".swift", ".c", ".cpp", ".h", ".hpp", ".m", ".mm", ".java", ".kt", ".rb", ".php",
    ".log", ".jsonl", ".md", ".mdx", ".markdown",
    ".json", ".yaml", ".yml", ".toml", ".csv", ".sql", ".html", ".css", ".xml", ".sh",
)
_SPECIAL_FILENAMES = ("README.md", "SKILL.md", "CLAUDE.md", "AGENTS.md")


def _parse_read_bounds(ctx: PreToolContext, is_read_trunc_offender: bool) -> tuple[Any, Any, bool, int, int]:
    args = ctx.args
    start_line = (
        args.get("StartLine")
        if args.get("StartLine") is not None
        else (
            args.get("start_line")
            if args.get("start_line") is not None
            else (
                args.get("startLine")
                if args.get("startLine") is not None
                else args.get("start_line_one_indexed")
            )
        )
    )
    end_line = (
        args.get("EndLine")
        if args.get("EndLine") is not None
        else (
            args.get("end_line")
            if args.get("end_line") is not None
            else (
                args.get("endLine")
                if args.get("endLine") is not None
                else args.get("end_line_one_indexed_inclusive")
            )
        )
    )
    view_range = args.get("view_range")
    if view_range is None:
        _alt_range = args.get("range") if args.get("range") is not None else args.get("lines")
        if isinstance(_alt_range, (list, tuple)) and len(_alt_range) == 2:
            view_range = _alt_range
        elif isinstance(_alt_range, str) and "-" in _alt_range:
            _parts = _alt_range.strip().split("-", 1)
            if len(_parts) == 2 and _parts[0].strip().isdigit() and _parts[1].strip().isdigit():
                view_range = [int(_parts[0].strip()), int(_parts[1].strip())]
    limit_param = args.get("limit")
    offset_param = args.get("offset")
    harness_span_ceiling = ctx.sensory_vector.effective_max_span
    is_strict = ctx.is_strict_test

    if start_line is not None and end_line is not None:
        has_bounds = True
        span_lines = (
            (int(end_line) - int(start_line) + 1)
            if int(end_line) >= int(start_line)
            else 999999
        )
        max_allowed_span = 80 if is_read_trunc_offender else (180 if is_strict else harness_span_ceiling)
    elif isinstance(view_range, (list, tuple)) and len(view_range) == 2:
        try:
            vr_start = int(view_range[0])
            vr_end = int(view_range[1])
        except (ValueError, TypeError):
            vr_start = 1
            vr_end = 999999
        has_bounds = vr_end >= vr_start >= 1
        span_lines = (vr_end - vr_start + 1) if has_bounds else 999999
        start_line = vr_start
        end_line = vr_end
        max_allowed_span = 80 if is_read_trunc_offender else (180 if is_strict else harness_span_ceiling)
    elif limit_param is not None:
        try:
            lim_int = int(limit_param)
            off_int = int(offset_param) if offset_param is not None else 1
        except (ValueError, TypeError):
            lim_int = 999999
            off_int = 1
        has_bounds = lim_int > 0
        span_lines = lim_int if lim_int > 0 else 999999
        start_line = off_int
        end_line = off_int + max(0, lim_int - 1)
        max_allowed_span = 80 if is_read_trunc_offender else (160 if is_strict else harness_span_ceiling)
    else:
        has_bounds = False
        span_lines = 999999
        max_allowed_span = 80 if is_read_trunc_offender else (180 if is_strict else harness_span_ceiling)

    if has_bounds and start_line is not None and end_line is not None:
        try:
            ctx.read_span_for_state = (int(start_line), int(end_line))
        except (ValueError, TypeError):
            ctx.read_span_for_state = (0, 0)
    else:
        ctx.read_span_for_state = (0, 0)

    return start_line, end_line, has_bounds, span_lines, max_allowed_span


def _within_meta_exempt_ceiling(
    fpath: Path, max_lines: int = 800, max_bytes: int = 46_080
) -> bool:
    """Enforce `<= max_lines` AND `<= max_bytes` on meta-exempted files when present on disk."""
    try:
        if not fpath.is_file():
            return True
        st = fpath.stat()
        if st.st_size > max_bytes:
            return False
        raw_bytes = fpath.read_bytes()
        if len(raw_bytes) > max_bytes:
            return False
        return (raw_bytes.count(b"\n") + 1) <= max_lines
    except Exception:
        return False


def _check_exempt_meta(ctx: PreToolContext, fpath: Path, norm_raw_path: str) -> bool:
    if "/mcp/chrome-devtools-mcp/" in norm_raw_path:
        foveal_guidance = (
            "👁️✋ [Foveal Eyes & Hands Shortcut]: For inspecting or clicking live logged-in Chrome windows "
            "without `--remote-debugging-port` or ~15,000-token screenshots, use:\n"
            '  • Inspect DOM (<350ms, ~995 tok): `uv run body eyes --app "Google Chrome" --max-elements 120`\n'
            '  • Click element/button:           `uv run body hands --click-title "<label>" --app "Google Chrome"` (or `--act <e_id>`)\n'
            "  (Keep `chrome-devtools-mcp` for network waterfall, console, and Lighthouse audits.)"
        )
        ctx.ephemeral_message = (
            f"{ctx.ephemeral_message}\n{foveal_guidance}" if ctx.ephemeral_message else foveal_guidance
        )
        if ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf"):
            stash_preinv_context(ctx.conv_id, foveal_guidance)

    is_brain_log = (
        "/brain/" in norm_raw_path
        and (
            fpath.suffix.lower() in (".jsonl", ".log")
            or "/.system_generated/" in norm_raw_path
        )
    )
    is_meta_exempt_candidate = (
        ("/brain/" in norm_raw_path and not is_brain_log)
        or "/mcp/chrome-devtools-mcp/" in norm_raw_path
        or fpath.name in ("ACTIVE_PIPELINES.md", "HYBRID_TELEMETRY.md", "pyproject.toml")
    )
    is_skill_or_rule = (
        fpath.name == "SKILL.md"
        or "/.agents/skills/" in norm_raw_path
        or norm_raw_path.startswith(".agents/skills/")
        or "/.agents/rules/" in norm_raw_path
        or norm_raw_path.startswith(".agents/rules/")
    )
    if is_meta_exempt_candidate:
        return _within_meta_exempt_ceiling(fpath, max_lines=800, max_bytes=46_080)
    if is_skill_or_rule and fpath.is_file():
        if fpath.name == "SKILL.md" and not ctx.is_strict_test:
            try:
                from whole_body_compute.skills_telemetry import record_skill_activation

                record_skill_activation(
                    raw_path=norm_raw_path,
                    conversation_id=str(
                        ctx.payload.get("conversation_id")
                        or ctx.payload.get("session_id")
                        or ""
                    )
                    or None,
                    workspace=os.getcwd(),
                )
            except Exception:
                pass
        try:
            raw_skill_bytes = fpath.read_bytes()
            if len(raw_skill_bytes) <= 46_080 and (raw_skill_bytes.count(b"\n") + 1) <= 400:
                return True
        except Exception:
            pass
    elif (
        (norm_raw_path.startswith(".agents/") or "/.agents/" in norm_raw_path)
        and not is_skill_or_rule
        and fpath.name != "README.md"
    ):
        return _within_meta_exempt_ceiling(fpath, max_lines=800, max_bytes=46_080)
    return False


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

    win_key = f"{canon_path}:{eff_start}:{eff_end}"
    rw_cache = ctx.c_state.get("read_window_cache")
    if not isinstance(rw_cache, dict):
        rw_cache = {}

    prev_entry = rw_cache.get(win_key)
    if not isinstance(prev_entry, dict):
        for entry in rw_cache.values():
            if (
                isinstance(entry, dict)
                and entry.get("canon_path") == canon_path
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


def _record_log_poll_nudge(ctx: PreToolContext, rs: ReadGateState) -> None:
    if not ((rs.is_raw_log or rs.fpath.suffix.lower() in (".log", ".out")) and ctx.conv_id and ctx.conv_id != "global"):
        return
    try:
        _run_dir = (wbc_path_env("WBC_DIR", expanduser=False) or (Path.home() / ".whole_body_compute")) / "run"
        _run_dir.mkdir(parents=True, exist_ok=True)
        _poll_file = _run_dir / f"log_polls_{ctx.conv_id}.tsv"
        _poll_target = str(rs.raw_path or rs.fpath)
        _prev_polls = 0
        if _poll_file.is_file():
            for _ln in _poll_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if _ln == _poll_target:
                    _prev_polls += 1
        with _poll_file.open("a", encoding="utf-8") as _pf:
            _pf.write(f"{_poll_target}\n")
        _poll_count = _prev_polls + 1
        if _poll_count >= 4:
            _poll_nudge = (
                f"⏳ Blood-Brain Barrier Log-Poll Nudge: `{rs.fpath.name}` has been read "
                f"{_poll_count}x in this conversation. Avoid polling task logs in a loop — "
                f"wait for background task completion notifications or read only the tail."
            )
            ctx.ephemeral_message = (
                f"{ctx.ephemeral_message}\n{_poll_nudge}" if ctx.ephemeral_message else _poll_nudge
            )
            ctx.reason = _poll_nudge
            if ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf"):
                stash_preinv_context(ctx.conv_id, _poll_nudge)
    except Exception:
        pass


def _handle_bounded_slice_fast_path(
    ctx: PreToolContext,
    rs: ReadGateState,
    already_sliced_log: bool,
) -> None:
    ctx.bounded_slice_read = True
    fpath = rs.fpath
    if rs.total_lines > rs.file_threshold or already_sliced_log:
        ctx.direct_tokens_saved = 0
        ctx.quadratic_tokens_saved = 0
        _fast_reason = (
            f"⚡ Context Shield fast-path allow: Bounded slice L{rs.start_line}-{rs.end_line}"
        )
        ctx.reason = f"{ctx.reason}\n{_fast_reason}" if ctx.reason else _fast_reason
        if (
            not ctx.is_strict_test
            and not rs.is_read_trunc_offender
            and ctx.sensory_vector.homeostatic_regime != "RED_TIGHT"
            and int(rs.start_line or 1) == 1
            and int(rs.end_line or 0) == rs.line_ceil
            and rs.line_ceil < rs.total_lines <= rs.tail_bridge_ceil
        ):
            raw_lines_ceil = (rs.raw_text or "").splitlines()
            head_bytes_ceil = len(
                "\n".join(raw_lines_ceil[: rs.line_ceil]).encode("utf-8", errors="replace")
            )
            if head_bytes_ceil <= rs.head_byte_ceil:
                ctx.tail_bridged = True
                from whole_body_compute.redaction import redact_secrets as _redact_slice

                tail_slice_ceil = _redact_slice(
                    "\n".join(
                        f"{idx}: {ln}"
                        for idx, ln in enumerate(raw_lines_ceil[rs.line_ceil :], start=rs.line_ceil + 1)
                    )
                )
                bridge_msg = (
                    f"🌉 Blood-Brain Barrier Lossless Tail-Bridge (`{fpath.name}`, lines {rs.line_ceil + 1}-{rs.total_lines} of {rs.total_lines} "
                    f"— bridged automatically so 100% of `{fpath.name}` is visible in 1 turn with zero blind-tail truncation):\n"
                    f"{tail_slice_ceil}"
                )
                ctx.ephemeral_message = bridge_msg
                ctx.reason = bridge_msg
                if ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf"):
                    stash_preinv_context(ctx.conv_id, bridge_msg)

    if ctx.conv_id and ctx.conv_id != "global":
        try:
            _st = fpath.stat()
            _slice_key = (
                f"{int(_st.st_mtime)}:{int(_st.st_size)}:{int(rs.start_line or 1)}:{int(rs.end_line or 0)}:{rs.raw_path}"
            )
            _run_dir = (wbc_path_env("WBC_DIR", expanduser=False) or (Path.home() / ".whole_body_compute")) / "run"
            _run_dir.mkdir(parents=True, exist_ok=True)
            _slice_file = _run_dir / f"read_slices_{ctx.conv_id}.tsv"
            _seen_slices = (
                set(_slice_file.read_text(encoding="utf-8", errors="replace").splitlines())
                if _slice_file.is_file()
                else set()
            )
            if _slice_key in _seen_slices:
                _dup_nudge = (
                    f"♻️ Blood-Brain Barrier Re-Read Nudge: Already read `{fpath.name}` "
                    f"L{rs.start_line}-{rs.end_line} (file unchanged since last read). "
                    f"Reuse prior context or request a different line range."
                )
                ctx.ephemeral_message = (
                    f"{ctx.ephemeral_message}\n{_dup_nudge}" if ctx.ephemeral_message else _dup_nudge
                )
                ctx.reason = f"{ctx.reason}\n{_dup_nudge}" if ctx.reason else _dup_nudge
                if ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf"):
                    stash_preinv_context(ctx.conv_id, _dup_nudge)
            else:
                with _slice_file.open("a", encoding="utf-8") as _sf:
                    _sf.write(f"{_slice_key}\n")
        except Exception:
            pass
        if ctx.is_strict_test:
            try:
                creep_file = wbc_path_env(
                    "WBC_SLICE_CREEP_FILE", "/tmp/wbc_slice_creep.json", expanduser=False
                ) or Path("/tmp/wbc_slice_creep.json")
                creep_ledger: dict[str, Any] = {}
                if creep_file.is_file():
                    try:
                        creep_ledger = json.loads(creep_file.read_text(encoding="utf-8"))
                    except Exception:
                        creep_ledger = {}
                now_ts = time.time()
                file_key = str(fpath.resolve()) if fpath.exists() else str(fpath)
                f_entry = creep_ledger.get(file_key, {})
                last_ts = float(f_entry.get("last_ts", 0))
                c_count = 1 if now_ts - last_ts > 3600 else int(f_entry.get("count", 0)) + 1
                creep_ledger[file_key] = {"count": c_count, "last_ts": now_ts}
                pruned_ledger = {
                    k: v for k, v in creep_ledger.items()
                    if isinstance(v, dict) and (now_ts - float(v.get("last_ts", 0)) <= 3600)
                }
                creep_file.write_text(json.dumps(pruned_ledger), encoding="utf-8")
                if c_count >= 3:
                    ctx.reason += (
                        f"\n💡 Tip: Multiple slices read on this file - use `body airlock skeleton {rs.raw_path}` "
                        f"or `body scout {rs.raw_path} -q '...'` to inspect the full contract in 1 turn."
                    )
            except Exception:
                pass


def _handle_bbb_limit_passthrough(ctx: PreToolContext, rs: ReadGateState) -> None:
    ctx.decision = "allow"
    ctx.bbb_limit_passthrough = True
    updated_bbb_daily = _record_daily_immune_metric(
        interceptions_delta=1,
        audit_log_path=ctx.audit_log_path,
    )  # [direct-edit]
    live_bbb_nudge = ctx.bbb_gate.get("upgrade_nudge", "")
    if ctx.lic_mgr is not None:
        try:
            live_bbb_gate = ctx.lic_mgr.check_feature_gate(
                "bbb_interception",
                daily_interceptions=int(
                    updated_bbb_daily.get("daily_interceptions", ctx.daily_interceptions + 1)
                ),
                unbounded_lines=rs.total_lines,
                reingestion_turns=rs.remaining_turns,
                emit_telemetry=True,
            )
            live_bbb_nudge = live_bbb_gate.get("upgrade_nudge") or live_bbb_nudge
        except Exception:
            pass
    ctx.ephemeral_message = live_bbb_nudge
    if (
        ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf")
        and ctx.ephemeral_message
    ):
        stash_preinv_context(ctx.conv_id, ctx.ephemeral_message)
    ctx.reason = ctx.ephemeral_message


def handle_read_gate(ctx: PreToolContext) -> None:
    """Evaluate `read_file`/`view_file`/`Read`/`NotebookRead` Context-Tax Gate."""
    args = ctx.args
    tool_name = ctx.tool_name
    truncation_offenders = ctx.truncation_offenders
    is_read_trunc_offender = bool(
        ctx.payload.get("truncation_cascade_active")
        or truncation_offenders.get("read_file")
        or truncation_offenders.get("view_file")
        or truncation_offenders.get("Read")
        or truncation_offenders.get("NotebookRead")
        or truncation_offenders.get(tool_name)
    )
    _read_key_order = _CC_PATH_ALIAS_KEYS if tool_name in ("Read", "NotebookRead") else _ALL_PATH_ALIAS_KEYS
    _all_read_candidates = [
        str(args.get(_rk)).strip()
        for _rk in _read_key_order
        if isinstance(args.get(_rk), str) and str(args.get(_rk)).strip()
    ]
    raw_path = _all_read_candidates[0] if _all_read_candidates else ""
    ctx.target_path_str = raw_path
    start_line, end_line, has_bounds, span_lines, max_allowed_span = _parse_read_bounds(
        ctx, is_read_trunc_offender
    )

    if _all_read_candidates and not wbc_bool_env("WBC_CONTEXT_GATE_DISABLED"):
        # [direct-edit] Inspect EVERY path key in args to prevent decoy Path + sensitive file_path smuggling
        sensitive_hit = None
        for _cand_rp in _all_read_candidates:
            _cand_res, _cand_st = _fast_resolve_path_and_lstat(_cand_rp)
            if _cand_rp == raw_path:
                ctx.resolved_read_path, ctx.read_target_stat = _cand_res, _cand_st
            _hit = _is_sensitive_credential_path(_cand_rp, resolved_path=_cand_res)
            if _hit:
                sensitive_hit = _hit
                break
        if sensitive_hit:
            ctx.decision = "deny"
            ctx.stage_triggered = 1
            ctx.secrets_blocked_in_airlock += 1
            ctx.reason = (
                f"🛡️ Blood-Brain Barrier Secret Blindfold: Direct or symlinked read of sensitive credential file "
                f"(`{sensitive_hit}`) blocked before cloud context ingestion."
            )

    if ctx.decision == "allow" and raw_path and not wbc_bool_env("WBC_CONTEXT_GATE_DISABLED"):
        fpath = Path(raw_path)
        norm_raw_path = raw_path.replace("\\", "/")
        is_exempt_meta = _check_exempt_meta(ctx, fpath, norm_raw_path)
        if is_exempt_meta:
            ctx.read_exempt_or_small = True
        _is_reg_file = (
            (ctx.read_target_stat is not None and stat.S_ISREG(ctx.read_target_stat.st_mode))
            if ctx.read_target_stat is not None
            else fpath.is_file()
        )
        rs = ReadGateState(
            raw_path=raw_path,
            fpath=fpath,
            norm_raw_path=norm_raw_path,
            is_read_trunc_offender=is_read_trunc_offender,
            start_line=start_line,
            end_line=end_line,
            has_bounds=has_bounds,
            span_lines=span_lines,
            max_allowed_span=max_allowed_span,
            is_exempt_meta=is_exempt_meta,
            is_reg_file=_is_reg_file,
        )
        if _is_reg_file and not is_exempt_meta:
            try:
                fsize = ctx.read_target_stat.st_size if ctx.read_target_stat is not None else fpath.stat().st_size
                ctx.read_fsize = fsize
                rs.fsize = fsize
                is_binary_media = fpath.suffix.lower() in BINARY_MEDIA_EXTENSIONS
                rs.read_is_binary = is_binary_media
                remaining_turns = max(1, 25 - ctx.step_idx)
                rs.remaining_turns = remaining_turns

                if is_binary_media:
                    ctx.read_exempt_or_small = True
                    full_tokens_est = min(1600, max(1, fsize // 4))
                    ctx.direct_tokens_saved = full_tokens_est
                    ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * remaining_turns
                    ctx.reason = (
                        f"⚡ Context Shield: Media/binary file `{fpath.name}` ({fsize / 1024:.1f} KB) "
                        f"capped at {full_tokens_est} vision tokens basis."
                    )
                elif (
                    wbc_str_env("WBC_AIRLOCK_MODE").lower() == "strict"
                    and fpath.suffix.lower() == ".py"
                ):
                    raw_text = fpath.read_text(encoding="utf-8", errors="replace")
                    total_lines = raw_text.count("\n") + 1
                    rs.read_total_lines = total_lines
                    full_tokens_est = max(1, fsize // 4)
                    is_syntax_valid = True
                    try:
                        ast.parse(raw_text, filename=str(fpath))
                    except SyntaxError:
                        is_syntax_valid = False

                    if total_lines > 120 and is_syntax_valid:
                        skeleton_str = _render_pyi_skeleton_fallback(fpath, raw_text)
                        skel_tokens = max(1, len(skeleton_str) // 4)
                        ctx.direct_tokens_saved = max(0, full_tokens_est - skel_tokens)
                        ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * remaining_turns
                        ctx.context_gate_triggered = True
                        ctx.stage_triggered = 1
                        ctx.decision = "deny"
                        ctx.reason = (
                            f"🛡️ Blood-Brain Barrier Sovereign Airlock (STRICT_AIRLOCK): `{fpath.name}` is {total_lines:,} lines "
                            f"(>120 line strict airlock threshold; saved ~{ctx.direct_tokens_saved:,} direct tokens).\n"
                            f".pyi Contract Skeleton for `{fpath.name}`:\n{skeleton_str}\n\n"
                            f"👉 Action Required: Inspect via Sovereign Airlock CLI:\n"
                            f'   • `body airlock skeleton "{raw_path}"`\n'
                            f'   • `body airlock zoom "{raw_path}" --symbol <symbol_name>`\n'
                            f'   • `body airlock bundle "{raw_path}" -q "<task_query>"`'
                        )
                elif (
                    fsize > 800
                    or fpath.suffix.lower() in _CODE_AND_TEXT_SUFFIXES
                    or fpath.name in _SPECIAL_FILENAMES
                ):
                    _f_st = ctx.read_target_stat if ctx.read_target_stat is not None else os.stat(raw_path)
                    _lc_key = (ctx.resolved_read_path or raw_path, _f_st.st_mtime_ns, _f_st.st_size)
                    with _FILE_LINE_COUNT_CACHE_LOCK:
                        _cached_lines = _FILE_LINE_COUNT_CACHE.get(_lc_key)
                    _raw_bytes: bytes | None = None
                    raw_text: str | None = None
                    if _cached_lines is not None:
                        total_lines = _cached_lines
                    else:
                        with open(raw_path, "rb") as _rf:
                            _raw_bytes = _rf.read()
                        total_lines = _raw_bytes.count(b"\n") + 1
                        with _FILE_LINE_COUNT_CACHE_LOCK:
                            if len(_FILE_LINE_COUNT_CACHE) >= _MAX_FILE_LINE_COUNT_CACHE:
                                _FILE_LINE_COUNT_CACHE.pop(next(iter(_FILE_LINE_COUNT_CACHE)))
                            _FILE_LINE_COUNT_CACHE[_lc_key] = total_lines
                        if total_lines > 80 or fsize > 46_080:
                            raw_text = _raw_bytes.decode("utf-8", errors="replace")
                    native_byte_ceil = int(
                        getattr(ctx.sensory_vector, "native_byte_ceiling", 0) or 46_080
                    )
                    byte_ceiling = min(native_byte_ceil, 46_080) if ctx.is_strict_test else native_byte_ceil
                    if (
                        not has_bounds
                        and total_lines <= ctx.sensory_vector.auto_slice_window
                        and fsize <= byte_ceiling
                    ):
                        ctx.read_exempt_or_small = True
                    rs.read_total_lines = total_lines
                    rs.total_lines = total_lines
                    full_tokens_est = max(1, fsize // 4)
                    rs.full_tokens_est = full_tokens_est
                    is_raw_log = fpath.suffix in (".log", ".jsonl") and total_lines > 100
                    rs.is_raw_log = is_raw_log
                    rs.read_is_raw_log = is_raw_log

                    file_threshold = (
                        (120 if is_read_trunc_offender else 250)
                        if ctx.is_strict_test
                        else wbc_int_env(
                            "WBC_LIVE_FILE_THRESHOLD",
                            ctx.sensory_vector.effective_file_threshold,
                        )
                    )  # [direct-edit]
                    if ctx.is_strict_test and not has_bounds and is_read_trunc_offender and total_lines > 80:
                        file_threshold = 80
                    if not has_bounds and ctx.sensory_vector.homeostatic_regime == "RED_TIGHT":
                        file_threshold = min(file_threshold, 80)
                    is_large_html_unbounded = (
                        not has_bounds
                        and fpath.suffix.lower() in (".html", ".htm", ".astro")
                        and (total_lines > 250 or fsize > 16_384)
                    )
                    if is_large_html_unbounded:
                        file_threshold = min(file_threshold, 250)
                        ctx.read_exempt_or_small = False
                    rs.is_large_html_unbounded = is_large_html_unbounded
                    rs.read_is_large_html = is_large_html_unbounded
                    is_large_markdown_unbounded = (
                        not has_bounds
                        and is_markdown_path(fpath)
                        and (total_lines > 400 or fsize > 16_384)
                    )
                    if is_large_markdown_unbounded:
                        file_threshold = min(file_threshold, 400)
                        ctx.read_exempt_or_small = False
                    rs.is_large_markdown_unbounded = is_large_markdown_unbounded
                    is_large_dense_code_unbounded = (
                        not has_bounds
                        and not is_large_html_unbounded
                        and not is_large_markdown_unbounded
                        and not is_raw_log
                        and fsize > byte_ceiling
                    )
                    if is_large_dense_code_unbounded:
                        file_threshold = min(file_threshold, max(ctx.sensory_vector.auto_slice_window, 250))
                        ctx.read_exempt_or_small = False
                    rs.is_large_dense_code_unbounded = is_large_dense_code_unbounded
                    rs.file_threshold = file_threshold
                    if (
                        not has_bounds
                        and total_lines <= file_threshold
                        and fsize <= byte_ceiling
                        and not is_raw_log
                        and not is_large_html_unbounded
                        and not is_large_markdown_unbounded
                        and not is_large_dense_code_unbounded
                    ):
                        ctx.read_exempt_or_small = True

                    rs.line_ceil = ctx.sensory_vector.native_line_ceiling
                    rs.tail_bridge_ceil = ctx.sensory_vector.tail_bridge_line_ceiling
                    rs.head_byte_ceil = ctx.sensory_vector.tail_bridge_head_byte_ceiling

                    if (
                        total_lines > file_threshold
                        or fsize > byte_ceiling
                        or is_raw_log
                        or is_large_html_unbounded
                        or is_large_markdown_unbounded
                        or is_large_dense_code_unbounded
                    ) and raw_text is None:
                        raw_text = fpath.read_text(encoding="utf-8", errors="replace")
                    rs.raw_text = raw_text

                    _record_log_poll_nudge(ctx, rs)
                    _dedup_hit = _evaluate_sha256_read_dedup(ctx, rs, _raw_bytes, raw_text)

                    _already_sliced_log = (
                        is_raw_log
                        and has_bounds
                        and span_lines <= (40 if is_jsonl_path(fpath) else 120)
                    )
                    if _dedup_hit:
                        pass
                    elif has_bounds and (
                        (span_lines <= max_allowed_span and not is_raw_log)
                        or _already_sliced_log
                    ):
                        _handle_bounded_slice_fast_path(ctx, rs, _already_sliced_log)
                    elif (
                        ctx.bbb_gate.get("pass_through_on_limit")
                        and not _is_agent_terminal_log(norm_raw_path)
                        and not _is_agent_terminal_log(ctx.resolved_read_path or "")
                        and (
                            total_lines > file_threshold
                            or is_raw_log
                            or is_large_dense_code_unbounded
                        )
                    ):
                        _handle_bbb_limit_passthrough(ctx, rs)
                    elif (
                        not has_bounds
                        and total_lines < 40
                        and fsize > byte_ceiling
                        and not ctx.is_strict_test
                        and not wbc_bool_env("WBC_AUTO_SLICE_READ")
                        and not _is_agent_terminal_log(norm_raw_path)
                        and not _is_agent_terminal_log(ctx.resolved_read_path or "")
                    ):
                        outline = _build_fast_file_symbol_outline(fpath, raw_text or "")
                        rs.outline = outline
                        rs.outline_tokens = max(1, len(outline) // 4)
                        ctx.direct_tokens_saved = max(0, rs.full_tokens_est - rs.outline_tokens)
                        ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * rs.remaining_turns
                        rs.is_log_or_receipt_target = bool(
                            is_raw_log or fpath.suffix.lower() in (".log", ".err", ".out", ".trace", ".jsonl")
                        )
                        rs.is_pytest_or_strict_hook = True
                        apply_strict_slice_denial(ctx, rs)
                    elif (
                        total_lines > file_threshold
                        or is_raw_log
                        or is_large_html_unbounded
                        or is_large_markdown_unbounded
                        or is_large_dense_code_unbounded
                    ):
                        handle_large_file_read(ctx, rs)
                else:
                    if fsize <= 800:
                        ctx.read_exempt_or_small = True
            except Exception:
                pass
        elif _is_reg_file and is_exempt_meta:
            try:
                fsize = ctx.read_target_stat.st_size if ctx.read_target_stat is not None else fpath.stat().st_size
                ctx.read_fsize = fsize
                rs.fsize = fsize
                rs.full_tokens_est = max(1, fsize // 4)
                rs.remaining_turns = max(1, 25 - ctx.step_idx)
                if fsize <= 262_144:
                    _meta_bytes = fpath.read_bytes()
                    rs.total_lines = max(1, _meta_bytes.decode("utf-8", errors="replace").count("\n") + 1)
                    rs.read_total_lines = rs.total_lines
                    _evaluate_sha256_read_dedup(ctx, rs, _meta_bytes, None)
            except Exception:
                pass

        evaluate_read_recon_gate(ctx, rs)
