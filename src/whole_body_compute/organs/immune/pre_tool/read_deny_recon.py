# ruff: noqa: BLE001, S110
"""Layer 4a Read Context-Tax Gate (Part 3): strict denial formatting & post-read recon gate."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from whole_body_compute.core.env import wbc_bool_env
from whole_body_compute.organs.immune_polyglot import fence_language_for_path
from whole_body_compute.organs.immune_slicers import (
    _extract_fast_log_digest,
    _extract_predictive_ast_slice,
    extract_fast_jsonl_slice,
    get_monolith_outline_cache,
    is_jsonl_path,
    make_monolith_cache_key,
    slice_markdown_monster_file,
)

from ..churn_retry import (
    _build_compact_scroll_ast_digest,
    _canonical_file_key,
    _render_pyi_skeleton_fallback,
)
from ..streak_state import _warm_silicon_scout_steer
from ..telemetry_db import _fast_upsert_session_context_telemetry
from .context import PreToolContext, ReadGateState, stash_preinv_context

_MODULARIZED_HTML_BUNDLES: dict[str, dict[str, str]] = {
    "index.html": {
        "src_dir_name": "index_src",
        "src_rel": "site/index_src/",
        "build_cmd": "uv run python scripts/build_index_ui.py",
        "check_cmd": "uv run python scripts/build_index_ui.py --check",
    },
    "body_telemetry.html": {
        "src_dir_name": "telemetry_src",
        "src_rel": "site/telemetry_src/",
        "build_cmd": "uv run python scripts/build_telemetry_ui.py",
        "check_cmd": "uv run python scripts/smoke_telemetry_ui.py",
    },
}


def _match_modularized_bundle(
    fpath: Path, resolved_path: str | None
) -> tuple[Path, dict[str, str]] | None:
    cfg = _MODULARIZED_HTML_BUNDLES.get(fpath.name)
    if cfg is None:
        return None
    for cand in (fpath, Path(resolved_path) if resolved_path else None):
        if cand is None or cand.parent.name != "site":
            continue
        src_dir = cand.parent / cfg["src_dir_name"]
        if src_dir.is_dir():
            return src_dir, cfg
    return None


def handle_modularized_bundle_redirect(
    ctx: PreToolContext, rs: ReadGateState, *, force_read: bool = False
) -> bool:
    """Block reads/slices of compiled `site/*.html` bundles and redirect to `site/*_src/` partials."""
    if force_read or not wbc_bool_env("WBC_STRICT_SLICE_GATE", default=True):
        return False
    matched = _match_modularized_bundle(rs.fpath, ctx.resolved_read_path)
    if matched is None:
        return False
    src_dir, cfg = matched
    src_rel = cfg["src_rel"]
    partials: list[str] = []
    manifest_path = src_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            raw_partials = manifest.get("partials") if isinstance(manifest, dict) else None
            if isinstance(raw_partials, list):
                partials = [f"{src_rel}{p}" for p in raw_partials if isinstance(p, str)]
        except Exception:
            partials = []

    partial_preview = (
        ", ".join(partials[:10]) + (f", +{len(partials) - 10} more" if len(partials) > 10 else "")
        if partials
        else f"{src_rel}*"
    )
    ctx.context_gate_triggered = True
    ctx.stage_triggered = 1
    ctx.decision = "deny"
    ctx.direct_tokens_saved = max(0, rs.full_tokens_est)
    ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * rs.remaining_turns
    reason = (
        f"Blood-Brain Barrier Modularized Bundle Guard: `{rs.fpath.name}` ({rs.total_lines:,} lines, "
        f"{rs.fsize / 1024:.1f} KB) is a generated build artifact modularized under `{src_rel}`.\n"
        f"Read or edit the source partials under `{src_rel}` instead of slicing `{rs.fpath.name}`:\n"
        f"  • Manifest: `{src_rel}manifest.json`\n"
        f"  • Partials: {partial_preview}\n"
        f"  • Rebuild & verify: `{cfg['build_cmd']}` && `{cfg['check_cmd']}`\n"
        f"(Pass `[force-read]` in query/hint only when inspecting the compiled bundle directly.)"
    )
    ctx.reason = reason
    ctx.ephemeral_message = reason
    return True


def apply_strict_slice_denial(ctx: PreToolContext, rs: ReadGateState) -> None:
    """Format strict-mode read denial with deterministic log airlock, AST preview, and markdown map."""
    fpath = rs.fpath
    raw_text = rs.raw_text or ""
    total_lines = rs.total_lines
    fsize = rs.fsize
    args = ctx.args

    ctx.context_gate_triggered = True
    ctx.stage_triggered = 1
    strict_slice_gate = wbc_bool_env("WBC_STRICT_SLICE_GATE", default=True)
    ctx.decision = "deny" if strict_slice_gate else "allow"
    if rs.is_read_trunc_offender:
        ctx.truncation_cascade_clamped = True

    log_tag = "Raw log/receipt dump: " if rs.is_log_or_receipt_target else ""
    log_airlock_block = ""
    if rs.is_log_or_receipt_target:
        if is_jsonl_path(fpath):
            ctx.jsonl_fast_sliced = True
            try:
                fast_jsonl = extract_fast_jsonl_slice(fpath, raw_text=raw_text)
                if fast_jsonl:
                    log_airlock_block = f"\n{fast_jsonl}\n"
            except Exception:
                pass
        else:
            try:
                fast_digest = _extract_fast_log_digest(fpath)
                if fast_digest:
                    log_airlock_block = f"\n{fast_digest}\n"
            except Exception:
                pass
            if not log_airlock_block:
                _scout_cache = get_monolith_outline_cache()
                _scout_cache_key = make_monolith_cache_key(
                    fpath,
                    ("recon_log_chunks", "error traceback exception", 3500),
                )
                _cached_scout_block = (
                    _scout_cache.get(_scout_cache_key)
                    if _scout_cache_key is not None
                    else None
                )
                if isinstance(_cached_scout_block, tuple) and len(_cached_scout_block) == 2:
                    log_airlock_block = str(_cached_scout_block[0])
                    ctx.secrets_blocked_in_airlock += int(_cached_scout_block[1])
                else:
                    try:
                        from whole_body_compute.local.scout import ReconScout
                        from whole_body_compute.redaction import redact_secrets

                        scout_helper = ReconScout()
                        if len(raw_text) > 32768:
                            try:
                                from whole_body_compute.local.metal_accel import (
                                    stage_context_in_shared_slab,
                                )

                                stage_context_in_shared_slab(raw_text[: 1024 * 1024])
                            except Exception:
                                pass
                        log_chunks, _, _markers = scout_helper.select_deterministic_chunks(
                            raw_text, str(fpath), query="error traceback exception", max_chars=3500
                        )
                        _scout_secrets_delta = 0
                        if log_chunks and len(log_chunks.strip()) > 0:
                            scrubbed_chunks = redact_secrets(log_chunks)
                            if scrubbed_chunks != log_chunks:
                                _scout_secrets_delta = max(
                                    1,
                                    scrubbed_chunks.lower().count("[redacted]")
                                    - log_chunks.lower().count("[redacted]"),
                                )
                                ctx.secrets_blocked_in_airlock += _scout_secrets_delta
                            log_airlock_block = (
                                f"\nZero-Turn Deterministic Error Windows & Frames (Reverse-Tail Airlock):\n"
                                f"```\n{scrubbed_chunks}\n```\n"
                            )
                        if _scout_cache_key is not None:
                            _scout_cache.set(
                                _scout_cache_key,
                                (log_airlock_block, _scout_secrets_delta),
                            )
                    except Exception:
                        pass

    predict_slice = _extract_predictive_ast_slice(
        fpath,
        raw_text,
        hint_text=(
            f"{args.get('query', '')} {args.get('symbol', '')} {args.get('hint', '')} "
            f"{ctx.payload.get('prompt', '')} {ctx.payload.get('user_prompt', '')}"
        ),
        max_lines=80,
    )
    predict_slice_block = ""
    if predict_slice:
        ps_name, ps_start, ps_end, ps_code = predict_slice
        try:
            from whole_body_compute.redaction import redact_secrets

            ps_code = redact_secrets(ps_code)
        except Exception:
            pass
        ps_fence = fence_language_for_path(fpath) or "python"
        predict_slice_block = (
            f"\n[AUTO-FUSED PREDICTIVE AST SLICE ({ps_name} L{ps_start}-L{ps_end})]:\n"
            f"```{ps_fence}\n{ps_code}\n```\n"
        )

    pyi_skeleton_block = ""
    if fpath.suffix.lower() == ".py" and not rs.is_raw_log:
        try:
            pyi_skel = _render_pyi_skeleton_fallback(fpath, raw_text, max_lines=45)
            if pyi_skel and pyi_skel.strip():
                pyi_skeleton_block = (
                    f"\n.pyi Contract Signatures (Zero-Turn Interface Preview):\n"
                    f"```python\n{pyi_skel}\n```\n"
                )
        except Exception:
            pass

    if rs.is_read_trunc_offender:
        reason = (
            f"Blood-Brain Barrier Truncation-Cascade Auto-Clamp: `{fpath.name}` has {total_lines:,} lines "
            f"and requested span is {rs.span_lines if rs.has_bounds else 'unbounded'} lines (>80 line clamp threshold; "
            f"recent truncation cascades triggered stricter slice clamping <= 80 lines).\n"
            f"{predict_slice_block}"
            f"{pyi_skeleton_block}"
            f"{log_airlock_block}"
            f"Instant AST / Section Map for `{fpath.name}`:\n{rs.outline}\n"
            f"Action Required: Re-call `{ctx.tool_name}` with `StartLine` and `EndLine` (<=80 line window) "
            f"or `offset`/`limit` (limit<=80) targeting the exact symbol above, OR run local on-device scout ($0.00):\n"
            f'   body scout "{rs.raw_path}" -q "<your question>"  (or: uv run python -m whole_body_compute.local.scout "{rs.raw_path}" -q "<your question>")'
        )
    elif rs.is_large_markdown_unbounded:
        md_slice = slice_markdown_monster_file(fpath, raw_text)
        if md_slice and md_slice.get("content"):
            ctx.direct_tokens_saved = int(md_slice.get("direct_tokens_saved", ctx.direct_tokens_saved))
            ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * rs.remaining_turns
            reason = str(md_slice["content"])
            if ctx.sensory_vector.proprioception.harness_name in ("claude_code", "antigravity") and (
                total_lines > 800 or fsize > 24_576
            ):
                _warm_steer = _warm_silicon_scout_steer(
                    fpath.name,
                    harness_name=ctx.sensory_vector.proprioception.harness_name,
                )
                if _warm_steer:
                    reason = f"{reason}\n{_warm_steer}"
        else:
            reason = (
                f"Blood-Brain Barrier Markdown Heading Map (`{fpath.name}`, {total_lines:,} lines, "
                f"{fsize / 1024:.1f} KB):\n"
                f"Instant Markdown Heading Map for `{fpath.name}`:\n{rs.outline}\n"
                f"Re-read only the needed `Lstart-Lend` line range (`StartLine`/`EndLine` or `offset`/`limit`) "
                f"or query Foveal Memory (`body memory recall`)."
            )
    else:
        _cached_deny_block = ""
        if total_lines > 800 or fsize > 8_192:
            try:
                from whole_body_compute.shield import serve_cached_scout_digest_for_read

                _deny_cached = serve_cached_scout_digest_for_read(
                    fpath,
                    total_lines=total_lines,
                    file_size=fsize,
                    bot_name=ctx.sensory_vector.proprioception.harness_name,
                    session_id=ctx.conv_id,
                )
                if _deny_cached and _deny_cached.get("directive"):
                    _cached_deny_block = f"\n{_deny_cached['directive']}\n"
            except Exception:
                _cached_deny_block = ""
        reason = (
            f"Blood-Brain Barrier Context-Tax Gate: {log_tag}`{fpath.name}` is {total_lines:,} lines "
            f"({fsize / 1024:.1f} KB / ~{rs.full_tokens_est:,} tokens). Unbounded read blocked "
            f"(saved ~{ctx.direct_tokens_saved:,} direct tokens / ~{ctx.quadratic_tokens_saved:,} quadratic turn-reingestion tokens).\n"
            f"{_cached_deny_block}"
            f"{predict_slice_block}"
            f"{pyi_skeleton_block}"
            f"{log_airlock_block}"
            f"Instant AST / Section Map for `{fpath.name}`:\n{rs.outline}\n"
            f"Action Required: Re-call `{ctx.tool_name}` with `StartLine` and `EndLine` (<=160 line window) "
            f"or `offset`/`limit` (limit<=160) targeting the exact symbol above, OR run local on-device scout ($0.00):\n"
            f'   body scout "{rs.raw_path}" -q "<your question>"  (or: uv run python -m whole_body_compute.local.scout "{rs.raw_path}" -q "<your question>")'
        )
    if ctx.read_diff_receipt and isinstance(ctx.read_diff_receipt, dict) and ctx.read_diff_receipt.get("diff_text"):
        _dr = ctx.read_diff_receipt
        _diff_block = (
            f"\n[WBC Read-Diff Receipt: `{fpath.name}` changed since Step {_dr.get('prev_step', 0)} "
            f"({_dr.get('line_shift', '')})]:\n```diff\n{_dr['diff_text']}\n```\n"
        )
        reason = f"{reason}\n{_diff_block}"
    try:
        from whole_body_compute.redaction import contains_secret, redact_secrets

        if contains_secret(reason):
            reason = redact_secrets(reason)
    except Exception:
        pass
    ctx.reason = reason

    # Speculative background pre-scouting on ast_slice_gate denials # [direct-edit]
    if ctx.is_strict_test and not is_jsonl_path(fpath):
        _prescout_cache = get_monolith_outline_cache()
        _prescout_key = make_monolith_cache_key(fpath, ("speculative_prescout",))
        if _prescout_key is None or _prescout_cache.get(_prescout_key) is None:
            try:
                from whole_body_compute.local.scout import speculative_prescout

                speculative_prescout(rs.raw_path)
                if _prescout_key is not None:
                    _prescout_cache.set(_prescout_key, True)
            except Exception:
                pass


def evaluate_read_recon_gate(ctx: PreToolContext, rs: ReadGateState) -> None:
    """Evaluate repeated read recon nudges, sequential scroll auto-digest, and step-output scout."""
    if not (
        ctx.decision == "allow"
        and not rs.is_exempt_meta
        and not rs.read_is_binary
        and not ctx.hook_is_btw
    ):
        return

    c_state = ctx.c_state
    fpath = rs.fpath
    raw_path = rs.raw_path
    _cur_session_reads = int(c_state.get("total_read_count", 0)) + 1
    _prev_recon_tier = int(c_state.get("recon_nudge_tier", 0))
    try:
        from whole_body_compute.local.reflex_gate import (
            evaluate_monolith_read_recon_gate,
        )

        _recon_res = evaluate_monolith_read_recon_gate(
            session_read_count=_cur_session_reads,
            file_lines=rs.read_total_lines if rs.is_reg_file else 0,
            requested_span_lines=rs.span_lines,
            has_bounds=rs.has_bounds,
            is_subagent=ctx.hook_is_subagent,
            is_btw=ctx.hook_is_btw,
            is_exempt_meta=rs.is_exempt_meta,
            is_heavy_root_model=ctx.hook_is_heavy_root_model,
            step_idx=ctx.step_idx,
            homeostatic_regime=ctx.sensory_vector.homeostatic_regime,
            target_path=raw_path,
            observe_teacher=not ctx.read_auto_sliced and ctx.rg_resolved_pending_scouts == 0,
        )
    except Exception:
        _recon_res = {"fire": False, "repeated_reads": False, "monolith_read": False}

    _recon_msgs: list[str] = []
    if _recon_res.get("repeated_reads") and not ctx.hook_is_subagent:
        _new_recon_tier = 2 if _cur_session_reads >= 60 else (1 if _cur_session_reads >= 30 else 0)
        if _new_recon_tier > _prev_recon_tier:
            ctx.recon_nudge_tier_next = _new_recon_tier
            _recon_msgs.append(
                f"[BBB Repeated read_file Recon Gate ({_cur_session_reads} reads)]: "
                f'Slice symbols (<3ms, $0) via `body scout --slice "{raw_path}:<Sym>"` or `wbc-scout`.'
            )

    if rs.is_reg_file and rs.read_total_lines > 160:
        ctx.resolved_target_path_for_state = ctx.resolved_read_path
        _canon_read_key = _canonical_file_key(ctx.target_path_str, ctx.resolved_read_path)
        _reads_by_cnt = c_state.get("file_read_counts") or c_state.get("reads") or {}
        _spans_by_file = (
            c_state.get("file_read_spans")
            if isinstance(c_state.get("file_read_spans"), dict)
            else {}
        )
        _prev_file_reads = max(
            int(_reads_by_cnt.get(ctx.target_path_str, 0)),
            int(_reads_by_cnt.get(_canon_read_key, 0)),
            len(_spans_by_file.get(_canon_read_key, []))
            if isinstance(_spans_by_file.get(_canon_read_key), list)
            else 0,
        )
        _edited_files_set = (
            set(c_state.get("edited_files") or [])
            if isinstance(c_state.get("edited_files"), list)
            else set()
        )
        _edits_by_file = c_state.get("edits") if isinstance(c_state.get("edits"), dict) else {}
        _file_has_edits = bool(
            _canon_read_key in _edited_files_set
            or ctx.target_path_str in _edited_files_set
            or _edits_by_file.get(ctx.target_path_str, 0)
            or _edits_by_file.get(_canon_read_key, 0)
        )
        _auto_digested_set = (
            set(c_state.get("auto_digested_files") or [])
            if isinstance(c_state.get("auto_digested_files"), list)
            else set()
        )
        _already_auto_digested = (
            _canon_read_key in _auto_digested_set
            or ctx.target_path_str in _auto_digested_set
        )
        if (
            _prev_file_reads >= 2
            and rs.read_total_lines > 350
            and not _file_has_edits
            and not _already_auto_digested
            and not rs.read_is_raw_log
            and not rs.read_is_large_html
        ):
            _scroll_digest = _build_compact_scroll_ast_digest(
                fpath,
                total_lines=rs.read_total_lines,
                read_num=_prev_file_reads + 1,
                max_chars=3200,
            )
            if _scroll_digest:
                ctx.scroll_auto_digested = True
                ctx.auto_digested_file_next = _canon_read_key
                _recon_msgs.append(_scroll_digest)
    _is_step_output = bool(re.search(r"/\.system_generated/steps/[^/]+/output\.txt$", raw_path))
    _is_plain_text_doc = fpath.suffix.lower() in (".txt", ".log", ".out", ".tsv", ".csv")
    if (
        rs.is_reg_file
        and rs.read_total_lines > 50
        and not _is_step_output
        and not _is_plain_text_doc
    ):
        _prev_file_reads_safe = locals().get("_prev_file_reads", 0)
        _file_has_edits_safe = locals().get("_file_has_edits", False)
        if _prev_file_reads_safe >= 1:
            try:
                _rel_slice_path = str(fpath.relative_to(Path.cwd()))
            except Exception:
                _rel_slice_path = raw_path
            if _prev_file_reads_safe >= 4 and (_prev_file_reads_safe - 4) % 5 == 0 and rs.read_total_lines > 600 and not _file_has_edits_safe:
                _recon_msgs.append(
                    f'[BBB Repeat-Read Local Scout Gate (`{fpath.name}`, read #{_prev_file_reads_safe + 1}, {rs.read_total_lines:,}L)]: '
                    f'Slice via `body scout --slice "{_rel_slice_path}:<Sym1>"` or `body scout "{_rel_slice_path}" -q "..."`.'
                )
            elif _prev_file_reads_safe == 1 and rs.read_total_lines > 500 and not _file_has_edits_safe:
                _recon_msgs.append(
                    f'[WBC Batch AST Slice]: `{fpath.name}` ({rs.read_total_lines:,}L) — '
                    f'`body scout --slice "{_rel_slice_path}:<Sym1>" "{_rel_slice_path}:<Sym2>"`.'
                )

    if rs.is_reg_file and rs.read_total_lines > 200 and _is_step_output:
        _recon_msgs.append(
            f'[WBC Step-Output Scout]: Large step output (`{rs.read_total_lines:,}` lines) - digest on-device ($0) via `uv run body scout "{raw_path}" -q "<question>"` (or `body bbb --blob <id>` if an Airlock blob exists).'
        )

    if _recon_msgs:
        _recon_msgs = list(dict.fromkeys(_recon_msgs))
        _recon_block = "\n".join(_recon_msgs)
        ctx.ephemeral_message = (
            f"{ctx.ephemeral_message}\n{_recon_block}" if ctx.ephemeral_message else _recon_block
        )
        if ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf"):
            stash_preinv_context(ctx.conv_id, _recon_block)

    if _recon_msgs or _recon_res.get("fire"):
        try:
            _fast_upsert_session_context_telemetry(
                ctx.conv_id,
                harness=getattr(getattr(ctx.sensory_vector, "proprioception", None), "harness_name", "") or "",
                active_model=ctx.hook_model_str,
                read_file_calls=_cur_session_reads,
                recon_nudges_delta=1 if _recon_msgs else 0,
            )
        except (ImportError, OSError, sqlite3.Error, ValueError, RuntimeError):
            pass
