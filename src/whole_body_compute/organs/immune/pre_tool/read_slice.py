# ruff: noqa: BLE001, S110
"""Layer 4a Read Context-Tax Gate (Part 2): symbol outline, auto-slice overwrite, and live Zero-Donut slicing."""

from __future__ import annotations

import os

from whole_body_compute.core.env import wbc_bool_env, wbc_env
from whole_body_compute.organs.immune_polyglot import fence_language_for_path
from whole_body_compute.organs.immune_slicers import (
    _build_fast_file_symbol_outline,
    _extract_fast_log_digest,
    _extract_predictive_ast_slice,
    extract_autoslice_context_header,
    extract_fast_jsonl_slice,
    get_monolith_outline_cache,
    is_jsonl_path,
    make_monolith_cache_key,
)

from ..airlock import _extract_recent_transcript_hint, _resolve_foveal_ast_jump
from ..state import detect_host_harness
from ..streak_state import _get_bbb_streak_file, _warm_silicon_scout_steer
from .context import PreToolContext, ReadGateState, stash_preinv_context
from .read_deny_recon import apply_strict_slice_denial


def _is_agent_terminal_log(path_str: str) -> bool:
    """Return True for ephemeral Grok Build / Cursor agent terminal and tool logs."""
    if not path_str:
        return False
    norm = str(path_str).replace("\\", "/")
    if "/.grok/agent-host-daemon/" in norm and "/terminals/" in norm:
        return True
    return bool("/.cursor/" in norm and ("/terminals/" in norm or "/agent-tools/" in norm))


def _serve_cached_or_prescout(
    ctx: PreToolContext,
    rs: ReadGateState,
    ephemeral_message: str,
) -> str:
    fpath = rs.fpath
    total_lines = rs.total_lines
    fsize = rs.fsize
    _served_cached_digest = None
    if total_lines > 800 or fsize > 8_192:
        try:
            from whole_body_compute.shield import serve_cached_scout_digest_for_read

            _served_cached_digest = serve_cached_scout_digest_for_read(
                fpath,
                total_lines=total_lines,
                file_size=fsize,
                bot_name=ctx.sensory_vector.proprioception.harness_name,
                session_id=ctx.conv_id,
            )
        except Exception:
            _served_cached_digest = None
    if _served_cached_digest and _served_cached_digest.get("directive"):
        ephemeral_message = f"{ephemeral_message}\n{_served_cached_digest['directive']}"
    elif ctx.sensory_vector.proprioception.harness_name in ("claude_code", "antigravity") and (
        total_lines > 800 or fsize > 24_576
    ):
        _warm_steer = _warm_silicon_scout_steer(
            fpath.name,
            harness_name=ctx.sensory_vector.proprioception.harness_name,
        )
        if _warm_steer:
            ephemeral_message = f"{ephemeral_message}\n{_warm_steer}"
    if not _served_cached_digest and (total_lines > 800 or fsize > 24_576) and not is_jsonl_path(fpath):
        try:
            from whole_body_compute.shield import is_scout_warm

            if is_scout_warm():
                _prescout_cache = get_monolith_outline_cache()
                _prescout_key = make_monolith_cache_key(fpath, ("speculative_prescout",))
                if _prescout_key is None or _prescout_cache.get(_prescout_key) is None:
                    from whole_body_compute.local.scout import speculative_prescout

                    speculative_prescout(str(fpath))
                    if _prescout_key is not None:
                        _prescout_cache.set(_prescout_key, True)
        except Exception:
            pass
    return ephemeral_message


def _apply_auto_slice_overwrite_env(ctx: PreToolContext, rs: ReadGateState) -> None:
    fpath = rs.fpath
    total_lines = rs.total_lines
    args = ctx.args
    tool_name = ctx.tool_name
    ctx.decision = "allow"
    ctx.read_auto_sliced = True
    ctx.bounded_slice_read = True
    if rs.is_read_trunc_offender:
        ctx.truncation_cascade_clamped = True
        clamped_start = int(rs.start_line or 1)
        clamped_end = (
            clamped_start + min(rs.span_lines, 80) - 1
            if rs.has_bounds
            else (clamped_start + 79)
        )
        if tool_name == "developer__text_editor" or "view_range" in args:
            ctx.overwrite_args["view_range"] = [clamped_start, clamped_end]
        elif detect_host_harness(ctx.payload) == "hermes":
            ctx.overwrite_args["offset"] = clamped_start
            ctx.overwrite_args["limit"] = 80
        elif tool_name in ("Read", "NotebookRead") or "file_path" in args or "notebook_path" in args:
            ctx.overwrite_args["offset"] = clamped_start
            ctx.overwrite_args["limit"] = 80
            ctx.overwrite_args["StartLine"] = clamped_start
            ctx.overwrite_args["EndLine"] = clamped_end
        else:
            ctx.overwrite_args["StartLine"] = clamped_start
            ctx.overwrite_args["EndLine"] = clamped_end
        ephemeral_message = (
            f"🛡️ Blood-Brain Barrier Truncation-Cascade Auto-Clamp (`{fpath.name}`, {total_lines:,} lines -> L{clamped_start}-{clamped_end}):\n"
            f"Recent truncation cascades triggered stricter slice clamping (<= 80 lines).\n"
            f"Instant AST / Section Map for `{fpath.name}`:\n{rs.outline}"
        )
    else:
        if tool_name == "developer__text_editor" or "view_range" in args:
            ctx.overwrite_args["view_range"] = [1, 120]
        elif detect_host_harness(ctx.payload) == "hermes":
            ctx.overwrite_args["offset"] = 1
            ctx.overwrite_args["limit"] = 120
        elif tool_name in ("Read", "NotebookRead") or "file_path" in args or "notebook_path" in args:
            ctx.overwrite_args["offset"] = 1
            ctx.overwrite_args["limit"] = 120
            ctx.overwrite_args["StartLine"] = 1
            ctx.overwrite_args["EndLine"] = 120
        else:
            ctx.overwrite_args["StartLine"] = 1
            ctx.overwrite_args["EndLine"] = 120
        ephemeral_message = (
            f"🩹 Blood-Brain Barrier Auto-Slice (`{fpath.name}`, {total_lines:,} lines -> L1-120):\n"
            f"Instant AST / Section Map for `{fpath.name}`:\n{rs.outline}"
        )

    ephemeral_message = _serve_cached_or_prescout(ctx, rs, ephemeral_message)
    eff_sliced_lines = 80 if rs.is_read_trunc_offender else min(total_lines, 120)
    ctx.slice_body_tokens = max(
        1, int(rs.full_tokens_est * (eff_sliced_lines / max(1, total_lines)))
    )
    ctx.attached_tokens = rs.outline_tokens
    ctx.ephemeral_message = ephemeral_message
    ctx.reason = ephemeral_message


def _evaluate_reflex_gate_escalation(
    ctx: PreToolContext,
    rs: ReadGateState,
    clamp_win: int,
) -> int:
    fpath = rs.fpath
    raw_text = rs.raw_text or ""
    try:
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        if (
            not os.environ.get("PYTEST_CURRENT_TEST")
            or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
            or bool(wbc_env("WBC_DATA_DIR"))
            or (get_wbc_data_dir() / "reflex_gates.sqlite").is_file()
        ):
            from whole_body_compute.local.reflex_gate import (
                build_structural_signals,
                embed_for_reflex_gate,
                get_default_reflex_gate,
                get_last_embed_backend,
                resolve_repo_key,
                scope_gate_id_for_backend,
            )

            args = ctx.args
            payload = ctx.payload
            _rg_hint = (
                f"{args.get('query', '')} {args.get('Query', '')} "
                f"{args.get('symbol', '')} {args.get('Symbol', '')} "
                f"{args.get('hint', '')} {args.get('pattern', '')} "
                f"{payload.get('query', '')} {payload.get('symbol', '')} "
                f"{payload.get('prompt', '')} {payload.get('user_prompt', '')} "
                f"{payload.get('composer_prompt', '')} {payload.get('lastUserInput', '')}"
            ).strip()
            _rg_is_test = bool(
                rs.is_log_or_receipt_target
                or fpath.name.lower().startswith("test_")
                or fpath.name.lower().endswith(("_test.py", ".test.ts", ".test.tsx", ".spec.ts", ".spec.js"))
                or "/tests/" in rs.norm_raw_path.lower()
                or rs.norm_raw_path.lower().startswith("tests/")
            )
            _rg_sig = build_structural_signals(
                target_path=fpath,
                raw_content=raw_text,
                query_or_hint=_rg_hint,
                file_lines=rs.total_lines,
                is_test_or_log=_rg_is_test,
                turn_depth=int(ctx.step_idx or 0),
                session_state=ctx.c_state if ctx.c_state else None,
                conv_id=ctx.conv_id,
                streak_file=_get_bbb_streak_file(ctx.audit_log_path),
                thermal_override=ctx.sensory_vector.thermal_state,
            )
            _rg_text = (
                f"{fpath.suffix} | {fpath.name} | {_rg_hint[:240]}"
                if _rg_hint
                else f"{fpath.suffix} | {fpath.name}"
            )
            _rg_vec = embed_for_reflex_gate(_rg_text, signals=_rg_sig)
            _rg_scoped_gid = scope_gate_id_for_backend(
                "read_autoslice_window",
                get_last_embed_backend(),
            )
            _rg_dec = get_default_reflex_gate().record_pending_scout(
                target_path=str(fpath),
                features=_rg_vec,
                repo_key=resolve_repo_key(str(fpath)),
                gate_id=_rg_scoped_gid,
                session_id=ctx.conv_id,
            )
            if _rg_dec.reason == "graduated_escalate":
                _warm_first_touch_monster = False
                if rs.total_lines > rs.tail_bridge_ceil:
                    _rmap_ge = (ctx.c_state.get("reads") or {}) if isinstance(ctx.c_state, dict) else {}
                    try:
                        _prior_reads_ge = max(
                            int(_rmap_ge.get(k, 0) or 0)
                            for k in (ctx.target_path_str, str(fpath), rs.raw_path)
                        )
                    except Exception:
                        _prior_reads_ge = 0
                    if _prior_reads_ge == 0:
                        try:
                            from whole_body_compute.shield import is_scout_warm

                            _warm_first_touch_monster = bool(is_scout_warm())
                        except Exception:
                            _warm_first_touch_monster = False
                if _warm_first_touch_monster:
                    clamp_win = max(clamp_win, min(rs.line_ceil, 240))
                else:
                    clamp_win = max(clamp_win, rs.line_ceil)
                ctx.read_reflex_escalated = True
    except Exception:
        pass
    return clamp_win


def _apply_live_auto_slice(ctx: PreToolContext, rs: ReadGateState) -> None:
    fpath = rs.fpath
    raw_text = rs.raw_text or ""
    total_lines = rs.total_lines
    args = ctx.args
    payload = ctx.payload
    tool_name = ctx.tool_name

    ctx.decision = "allow"
    ctx.read_auto_sliced = True
    ctx.bounded_slice_read = True
    if rs.is_read_trunc_offender:
        ctx.truncation_cascade_clamped = True
    s_line = max(1, int(rs.start_line or 1))
    e_line = min(total_lines, s_line)
    clamp_win = 80 if rs.is_read_trunc_offender else ctx.sensory_vector.auto_slice_window
    preinv_stash_text = ""

    if rs.is_log_or_receipt_target:
        if is_jsonl_path(fpath):
            ctx.jsonl_fast_sliced = True
            log_win = min(40, clamp_win)
            if not rs.has_bounds:
                s_line = max(1, total_lines - log_win + 1)
            e_line = min(total_lines, s_line + log_win - 1)
            fast_jsonl_digest = ""
            try:
                fast_jsonl_digest = extract_fast_jsonl_slice(fpath, raw_text=raw_text)
            except Exception:
                fast_jsonl_digest = ""
            preinv_stash_text = (
                f"🩹 Blood-Brain Barrier JSONL Fast-Slice (`{fpath.name}`, {total_lines:,} lines -> L{s_line}-{e_line}):\n"
                + (f"{fast_jsonl_digest}\n" if fast_jsonl_digest else "")
                + f"Instant Section Map for `{fpath.name}`:\n{rs.outline}"
            )
        else:
            log_win = min(120, clamp_win)
            if not rs.has_bounds:
                s_line = max(1, total_lines - log_win + 1)
            e_line = min(total_lines, s_line + log_win - 1)
            fast_log_digest = ""
            try:
                fast_log_digest = _extract_fast_log_digest(fpath)
            except Exception:
                fast_log_digest = ""
            preinv_stash_text = (
                f"🩹 Blood-Brain Barrier Log Tail Auto-Slice (`{fpath.name}`, {total_lines:,} lines -> L{s_line}-{e_line}):\n"
                + (f"{fast_log_digest}\n" if fast_log_digest else "")
                + f"Instant Section Map for `{fpath.name}`:\n{rs.outline}"
            )
    elif not rs.is_read_trunc_offender:
        clamp_win = _evaluate_reflex_gate_escalation(ctx, rs, clamp_win)

    if not rs.is_log_or_receipt_target:
        e_line = min(total_lines, s_line + clamp_win - 1)
        if (
            rs.is_large_markdown_unbounded
            or rs.is_large_html_unbounded
            or rs.is_large_dense_code_unbounded
        ) and not rs.has_bounds and raw_text:
            _dense_lines = raw_text.splitlines()
            _byte_cap_limit = 16_384 if rs.is_large_dense_code_unbounded else 12_288
            _byte_acc = 0
            _byte_cap_line = s_line
            for _li in range(s_line, e_line + 1):
                if _li - 1 >= len(_dense_lines):
                    break
                _byte_acc += len(_dense_lines[_li - 1].encode("utf-8", errors="replace")) + 1
                _byte_cap_line = _li
                if _byte_acc >= _byte_cap_limit and (_li - s_line + 1) >= 40:
                    break
            e_line = min(e_line, _byte_cap_line)

    is_zero_donut_unbounded = (
        not rs.has_bounds
        and not rs.is_log_or_receipt_target
        and not rs.is_read_trunc_offender
        and ctx.sensory_vector.homeostatic_regime != "RED_TIGHT"
    )

    raw_lines_cache = raw_text.splitlines()
    if is_zero_donut_unbounded and rs.line_ceil < total_lines <= rs.tail_bridge_ceil:
        head_bytes = len(
            "\n".join(raw_lines_cache[: rs.line_ceil]).encode("utf-8", errors="replace")
        )
        if head_bytes <= rs.head_byte_ceil:
            ctx.tail_bridged = True
            s_line = 1
            e_line = rs.line_ceil
            from whole_body_compute.redaction import redact_secrets as _redact_slice

            tail_slice = _redact_slice(
                "\n".join(
                    f"{idx}: {ln}"
                    for idx, ln in enumerate(raw_lines_cache[rs.line_ceil :], start=rs.line_ceil + 1)
                )
            )
            preinv_stash_text = (
                f"🌉 Blood-Brain Barrier Lossless Tail-Bridge (`{fpath.name}`, lines {rs.line_ceil + 1}-{total_lines} of {total_lines} "
                f"— bridged automatically so 100% of `{fpath.name}` is visible in 1 turn with zero blind-tail truncation):\n"
                f"{tail_slice}"
            )

    if is_zero_donut_unbounded and not ctx.tail_bridged and total_lines > rs.line_ceil:
        rich_hint = (
            f"{args.get('query', '')} {args.get('Query', '')} "
            f"{args.get('symbol', '')} {args.get('Symbol', '')} "
            f"{args.get('hint', '')} {args.get('pattern', '')} "
            f"{payload.get('query', '')} {payload.get('symbol', '')} "
            f"{payload.get('prompt', '')} {payload.get('user_prompt', '')} "
            f"{payload.get('composer_prompt', '')} {payload.get('lastUserInput', '')} "
            f"{_extract_recent_transcript_hint(payload, ctx.conv_id)}"
        )
        jump_res = _resolve_foveal_ast_jump(fpath, raw_text, rich_hint, clamp_win)
        if jump_res is not None:
            from whole_body_compute.redaction import redact_secrets as _redact_slice

            j_sym, j_start, j_end, header_imports = jump_res
            header_imports = _redact_slice(header_imports)
            enclosing_sig_hdr = extract_autoslice_context_header(
                fpath,
                raw_text,
                slice_start=j_start,
                slice_end=j_end,
                max_chars=800,
                include_imports=False,
                include_enclosing=True,
            )
            enclosing_sig_block = ""
            if enclosing_sig_hdr:
                enclosing_sig_hdr = _redact_slice(enclosing_sig_hdr)
                enclosing_sig_block = (
                    f"[🧭 Enclosing Scope Signatures]:\n"
                    f"```{fence_language_for_path(fpath) or 'python'}\n{enclosing_sig_hdr}\n```\n"
                )
            ctx.foveal_jumped = True
            ctx.predictive_ast_extracted = True
            ctx.predictive_symbol = j_sym
            s_line = j_start
            e_line = j_end
            fence_lang = fence_language_for_path(fpath) or "python"
            preinv_stash_text = (
                f"🎯 Blood-Brain Barrier Foveal AST Jump (`{fpath.name}`, {total_lines:,} lines -> jumped directly to `{j_sym}` at L{j_start}-L{j_end}):\n"
                f"[📌 Top-of-File Imports & Globals (L1-L{min(55, max(1, j_start - 1))}) — attached to prevent import donuts]:\n"
                f"```{fence_lang}\n{header_imports}\n```\n"
                f"{enclosing_sig_block}"
                f"Instant AST / Section Map for `{fpath.name}`:\n{rs.outline}"
            )
        elif (
            ctx.sensory_vector.homeostatic_regime == "GREEN_ELASTIC"
            and not ctx.read_reflex_escalated
            and not rs.is_large_html_unbounded
            and not rs.is_large_dense_code_unbounded
        ):
            _live_cs = (
                ctx.loaded_streak_state.get(ctx.conv_id or "local", {})
                if isinstance(ctx.loaded_streak_state, dict)
                else {}
            )
            _rmap = (_live_cs.get("reads") or {}) if isinstance(_live_cs, dict) else {}
            prior_reads_cnt = max(
                int(_rmap.get(ctx.target_path_str, 0)),
                int(_rmap.get(str(fpath), 0)),
                int(_rmap.get(rs.raw_path, 0)),
            )
            live_user_prompt = str(
                payload.get("lastUserInput")
                or payload.get("prompt")
                or payload.get("user_prompt")
                or payload.get("composer_prompt")
                or ""
            ).strip()
            if prior_reads_cnt >= 1:
                clamp_win = max(clamp_win, rs.line_ceil)
                e_line = min(total_lines, s_line + clamp_win - 1)
            elif ctx.step_idx <= 8 and live_user_prompt:
                _warm_monster_cap = False
                if total_lines > rs.tail_bridge_ceil:
                    try:
                        from whole_body_compute.shield import is_scout_warm

                        _warm_monster_cap = bool(is_scout_warm())
                    except Exception:
                        _warm_monster_cap = False
                clamp_win = max(
                    clamp_win,
                    min(rs.line_ceil, 240) if _warm_monster_cap else min(rs.line_ceil, 400),
                )
                e_line = min(total_lines, s_line + clamp_win - 1)

    if tool_name == "developer__text_editor" or "view_range" in args:
        ctx.overwrite_args["view_range"] = [s_line, e_line]
    elif "target_file" in args or "start_line_one_indexed" in args:
        ctx.overwrite_args["start_line_one_indexed"] = s_line
        ctx.overwrite_args["end_line_one_indexed_inclusive"] = e_line
    elif "start_line" in args or "end_line" in args:
        ctx.overwrite_args["start_line"] = s_line
        ctx.overwrite_args["end_line"] = e_line
    elif detect_host_harness(payload) == "hermes":
        ctx.overwrite_args["offset"] = s_line
        ctx.overwrite_args["limit"] = max(1, e_line - s_line + 1)
    elif (
        tool_name in ("Read", "NotebookRead", "beforeReadFile")
        or "file_path" in args
        or "notebook_path" in args
        or "offset" in args
        or "limit" in args
    ):
        ctx.overwrite_args["offset"] = s_line
        ctx.overwrite_args["limit"] = max(1, e_line - s_line + 1)
        ctx.overwrite_args["StartLine"] = s_line
        ctx.overwrite_args["EndLine"] = e_line
    else:
        ctx.overwrite_args["StartLine"] = s_line
        ctx.overwrite_args["EndLine"] = e_line

    predict_slice_block = ""
    ps_start: int | None = None
    ps_end: int | None = None
    if ctx.sensory_vector.predictive_ast_enabled and not ctx.tail_bridged and not ctx.foveal_jumped:
        hint_str = (
            f"{args.get('query', '')} {args.get('Query', '')} "
            f"{args.get('symbol', '')} {args.get('Symbol', '')} "
            f"{args.get('hint', '')} {args.get('pattern', '')} "
            f"{payload.get('query', '')} {payload.get('symbol', '')} "
            f"{payload.get('prompt', '')} {payload.get('user_prompt', '')} "
            f"{payload.get('lastUserInput', '')}"
        )
        predict_slice = _extract_predictive_ast_slice(
            fpath,
            raw_text,
            hint_text=hint_str,
            max_lines=clamp_win,
        )
        if predict_slice:
            ps_name, ps_start, ps_end, ps_code = predict_slice
            try:
                from whole_body_compute.redaction import redact_secrets

                ps_code = redact_secrets(ps_code)
            except Exception:
                pass
            ctx.predictive_ast_extracted = True
            ctx.predictive_symbol = ps_name
            ps_fence = fence_language_for_path(fpath) or "python"
            predict_slice_block = (
                f"\n[⚡ AUTO-FUSED PREDICTIVE AST SLICE ({ps_name} L{ps_start}-L{ps_end})]:\n"
                f"```{ps_fence}\n{ps_code}\n```"
            )

    autoslice_ctx_block = ""
    if not ctx.tail_bridged and not ctx.foveal_jumped:
        _ctx_s = s_line
        _ctx_e = e_line
        if predict_slice_block and ps_start is not None and ps_end is not None:
            _ctx_s = ps_start
            _ctx_e = ps_end
        _ctx_hdr = extract_autoslice_context_header(
            fpath,
            raw_text,
            slice_start=_ctx_s,
            slice_end=_ctx_e,
            max_chars=1600,
        )
        if _ctx_hdr:
            try:
                from whole_body_compute.redaction import redact_secrets

                _ctx_hdr = redact_secrets(_ctx_hdr)
            except Exception:
                pass
            _ctx_fence = fence_language_for_path(fpath) or "python"
            autoslice_ctx_block = (
                f"\n[📌 Auto-Slice Context Header (Imports & Enclosing Signatures)]:\n"
                f"```{_ctx_fence}\n{_ctx_hdr}\n```"
            )

    _raw_byte_ceil = int(
        getattr(ctx.sensory_vector, "native_byte_ceiling", 0)
        or (100_000 if (rs.line_ceil >= 2000 or tool_name == "Read") else 46_080)
    )
    _native_tok_ceil = max(1, _raw_byte_ceil // 4)
    if rs.has_bounds and rs.start_line is not None and rs.end_line is not None:
        _req_s = max(1, int(rs.start_line))
        _req_e = min(len(raw_lines_cache), int(rs.end_line))
        _requested_bytes = len(
            "\n".join(raw_lines_cache[_req_s - 1 : _req_e]).encode("utf-8", errors="replace")
        )
        _baseline_tokens_est = min(_native_tok_ceil, max(1, _requested_bytes // 4))
    else:
        _baseline_tokens_est = min(_native_tok_ceil, rs.full_tokens_est)

    _sliced_bytes = len(
        "\n".join(raw_lines_cache[s_line - 1 : e_line]).encode("utf-8", errors="replace")
    )
    ctx.slice_body_tokens = min(_native_tok_ceil, max(1, _sliced_bytes // 4))
    ctx.attached_tokens = (
        rs.outline_tokens
        + (len(predict_slice_block) // 4 if predict_slice_block else 0)
        + (len(autoslice_ctx_block) // 4 if autoslice_ctx_block else 0)
    )
    ctx.direct_tokens_saved = max(
        0, _baseline_tokens_est - (ctx.slice_body_tokens + ctx.attached_tokens)
    )
    ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * rs.remaining_turns

    ephemeral_message = preinv_stash_text or (
        f"🩹 Blood-Brain Barrier Auto-Slice (`{fpath.name}`, {total_lines:,} lines -> L{s_line}-{e_line}):\n"
        f"Instant AST / Section Map for `{fpath.name}`:\n{rs.outline}"
        f"{autoslice_ctx_block}"
        f"{predict_slice_block}"
    )
    ephemeral_message = _serve_cached_or_prescout(ctx, rs, ephemeral_message)
    if ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf") and ephemeral_message:
        stash_preinv_context(ctx.conv_id, ephemeral_message)
    ctx.ephemeral_message = ephemeral_message
    ctx.reason = ephemeral_message
    if not ctx.tail_bridged and isinstance(ctx.read_window_update, dict):
        _rw_entry = ctx.read_window_update.get("entry")
        if isinstance(_rw_entry, dict):
            import hashlib as _hashlib

            _cpath = str(_rw_entry.get("canon_path") or ctx.resolved_read_path or fpath)
            _rw_entry["start_line"] = int(s_line)
            _rw_entry["end_line"] = int(e_line)
            _rw_entry["window_sha256"] = _hashlib.sha256(
                "\n".join(raw_lines_cache[s_line - 1 : e_line]).encode("utf-8", errors="replace")
            ).hexdigest()
            ctx.read_window_update["key"] = f"{_cpath}:{int(s_line)}:{int(e_line)}"


def handle_large_file_read(ctx: PreToolContext, rs: ReadGateState) -> None:
    """Handle unbounded reads exceeding threshold (`outline`, auto-slice, or strict denial)."""
    if _is_agent_terminal_log(rs.norm_raw_path) or _is_agent_terminal_log(
        ctx.resolved_read_path or ""
    ):
        ctx.decision = "allow"
        ctx.read_exempt_or_small = True
        return

    fpath = rs.fpath
    raw_text = rs.raw_text or ""
    outline = _build_fast_file_symbol_outline(fpath, raw_text)
    rs.outline = outline
    rs.outline_tokens = max(1, len(outline) // 4)
    ctx.direct_tokens_saved = max(0, rs.full_tokens_est - rs.outline_tokens)
    ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * rs.remaining_turns

    is_code_ext = fpath.suffix.lower() in (
        ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".astro", ".rs", ".go",
        ".java", ".c", ".cpp", ".h", ".md", ".mdx", ".markdown",
        ".yaml", ".yml", ".toml", ".sh", ".json", ".html", ".css", ".xml",
    )
    rs.is_log_or_receipt_target = bool(
        rs.is_raw_log
        or fpath.suffix.lower() in (".log", ".err", ".out", ".trace", ".jsonl")
        or (not is_code_ext and "Traceback (most recent call last):" in raw_text)
        or "/receipts/" in rs.norm_raw_path
        or "/logs/" in rs.norm_raw_path
        or rs.norm_raw_path.startswith(("receipts/", "logs/"))
        or (
            ("/exports/" in rs.norm_raw_path or rs.norm_raw_path.startswith("exports/"))
            and fpath.suffix.lower() == ".csv"
        )
        or fpath.suffix == ".log"
    )
    rs.is_pytest_or_strict_hook = ctx.is_strict_test
    rs.is_non_python_slice_skip = fpath.suffix.lower() in (".kt", ".kts", ".md", ".mdx", ".markdown")

    if (
        wbc_bool_env("WBC_AUTO_SLICE_READ", legacy_name="VOICEFI_AUTO_SLICE_OVERWRITE")
        or wbc_bool_env("WBC_AUTO_SLICE_READ")
    ) and not rs.is_raw_log and not rs.is_non_python_slice_skip:
        _apply_auto_slice_overwrite_env(ctx, rs)
    elif not rs.is_pytest_or_strict_hook and not rs.is_non_python_slice_skip:  # [direct-edit]
        _apply_live_auto_slice(ctx, rs)
    else:
        apply_strict_slice_denial(ctx, rs)
