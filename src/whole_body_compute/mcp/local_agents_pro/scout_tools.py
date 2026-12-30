"""In-process local scout and batch AST symbol slicing handlers."""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from whole_body_compute.local.run_events import _sanitize_text
from whole_body_compute.mcp.local_agents_pro.constants import (
    DEFAULT_SCOUT_QUERY,
    MAX_INLINE_SLICE_CHARS,
    MAX_INLINE_SLICE_LINES,
    MAX_SCOUT_PAYLOAD_BYTES,
    SCOUT_VALID_BUDGETS,
    _run_async,
)
from whole_body_compute.mcp.local_agents_pro.security import _resolve_mcp_shield_session

_WARM_RECON_SCOUT: Any | None = None


def _get_warm_recon_scout() -> Any:
    """Return a module-level warm ReconScout instance to keep MCP scout calls <30ms."""
    global _WARM_RECON_SCOUT
    if _WARM_RECON_SCOUT is None:
        from whole_body_compute.local.scout import ReconScout

        _WARM_RECON_SCOUT = ReconScout()
    return _WARM_RECON_SCOUT


class ScoutToolsMixin:
    """Model-visible `local_scout` dispatch, digest caching, and batch AST slicing."""

    _recon_scout: Any | None

    if TYPE_CHECKING:
        def _get_allowed_scout_roots(self) -> tuple[Path, ...]: ...

        def _validate_scout_path(self, raw_path: str) -> tuple[Path | None, str | None, str | None]: ...

        def _run_mcp_sbfl_request(
            self,
            args: dict[str, Any],
            *,
            pytest_only: bool,
        ) -> dict[str, Any]: ...

        @staticmethod
        def _fit_scout_payload(
            text_output: str,
            structured: dict[str, Any],
            *,
            max_bytes: int = MAX_SCOUT_PAYLOAD_BYTES,
            is_error: bool = False,
        ) -> dict[str, Any]: ...

    def _tool_local_scout(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_slices = args.get("slices")
        slices: list[str] = []
        if isinstance(raw_slices, (list, tuple)):
            slices = [str(item).strip() for item in raw_slices if str(item).strip()]
        elif isinstance(raw_slices, str) and raw_slices.strip():
            slices = [raw_slices.strip()]

        raw_target = str(args.get("target") or "").strip()
        localize_cmd = str(args.get("localize_cmd") or "").strip()
        query = str(args.get("query") or "").strip() or DEFAULT_SCOUT_QUERY
        raw_budget = str(args.get("budget") or "auto").strip().lower()
        budget = raw_budget if raw_budget in SCOUT_VALID_BUDGETS else "auto"

        if localize_cmd:
            return self._run_mcp_sbfl_request(args, pytest_only=False)

        max_tokens: int | None = None
        if args.get("max_tokens") is not None:
            try:
                max_tokens = max(100, min(16_000, int(args["max_tokens"])))
            except (TypeError, ValueError):
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": "Invalid max_tokens: expected integer."}],
                    "structuredContent": {"error": "invalid_max_tokens"},
                }

        if slices:
            result = self._tool_local_scout_slices(slices, max_tokens=max_tokens)
            if raw_target and isinstance(result.get("structuredContent"), dict):
                result["structuredContent"]["note"] = (
                    "Provided `target`/`query` was skipped because `slices` takes precedence."
                )
            return result

        if not raw_target:
            return {
                "isError": True,
                "content": [
                    {
                        "type": "text",
                        "text": "Missing required argument: provide `target`, `slices`, or `localize_cmd`.",
                    }
                ],
                "structuredContent": {"error": "missing_target_or_slices"},
            }

        docker_tmp_root: Path | None = None
        from whole_body_compute.local.docker_scout import (
            is_docker_uri,
            stage_docker_target,
        )

        if is_docker_uri(raw_target):
            resolved_target, docker_tmp_root, err_code, err_msg = stage_docker_target(raw_target)
        else:
            resolved_target, err_code, err_msg = self._validate_scout_path(raw_target)

        if err_code or resolved_target is None:
            if docker_tmp_root is not None:
                shutil.rmtree(docker_tmp_root, ignore_errors=True)
            return {
                "isError": True,
                "content": [{"type": "text", "text": err_msg or "Invalid target path."}],
                "structuredContent": {"error": err_code or "invalid_path"},
            }

        try:
            return self._tool_local_scout_resolved(
                resolved_target=resolved_target,
                display_target=raw_target if docker_tmp_root is not None else str(resolved_target),
                query=query,
                budget=budget,
                max_tokens=max_tokens,
                skip_path_cache=docker_tmp_root is not None,
            )
        finally:
            if docker_tmp_root is not None:
                shutil.rmtree(docker_tmp_root, ignore_errors=True)

    def _tool_local_scout_resolved(
        self,
        *,
        resolved_target: Path,
        display_target: str,
        query: str,
        budget: str,
        max_tokens: int | None,
        skip_path_cache: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        # Zero-read path+mtime+size digest cache check BEFORE reading target file bytes
        if not skip_path_cache and resolved_target.is_file():
            try:
                from whole_body_compute.local.scout import (
                    _normalize_scout_query_scope,
                    get_fresh_file_digest,
                )

                norm_scope = _normalize_scout_query_scope(query)
                cached_digest = get_fresh_file_digest(resolved_target, query_scope=norm_scope)
                if cached_digest is not None and str(cached_digest.get("findings") or "").strip():
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    raw_tok = int(cached_digest.get("input_tokens_est") or 0)
                    out_tok = int(cached_digest.get("output_tokens") or 0)
                    saved_tok = int(cached_digest.get("tokens_saved") or max(0, raw_tok - out_tok))
                    savings_pct = round((saved_tok / raw_tok) * 100.0, 1) if raw_tok > 0 else 0.0
                    base_model = str(cached_digest.get("model_name") or "local_scout").replace(" [path-cache]", "")
                    try:
                        from whole_body_compute.shield import record_shield_event

                        mcp_bot, mcp_sid = _resolve_mcp_shield_session()
                        record_shield_event(
                            event_type="scout_path_cache_served",
                            target=str(resolved_target),
                            raw_tokens_est=raw_tok,
                            compressed_tokens_est=out_tok,
                            tokens_saved=saved_tok,
                            latency_ms=latency_ms,
                            bot_name=mcp_bot,
                            session_id=mcp_sid,
                            model_name=base_model,
                            action_mode="mcp_path_cache_hit",
                        )
                    except Exception as exc:  # noqa: BLE001
                        logging.getLogger(__name__).debug(
                            "local_scout path-cache telemetry skipped: %s", exc
                        )
                    structured = {
                        "mode": "scout",
                        "target": str(resolved_target),
                        "query": query,
                        "budget": budget,
                        "model_name": f"{base_model} [path-cache]",
                        "ingress_mode": "scout_path_cache_served",
                        "is_local": True,
                        "cache_hit": True,
                        "latency_ms": latency_ms,
                        "input_tokens_est": raw_tok,
                        "output_tokens": out_tok,
                        "tokens_saved": saved_tok,
                        "savings_pct": savings_pct,
                        "truncated": False,
                    }
                    return self._fit_scout_payload(
                        str(cached_digest["findings"]),
                        structured,
                        max_bytes=MAX_SCOUT_PAYLOAD_BYTES,
                    )
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug(
                    "local_scout path-cache lookup skipped: %s", exc
                )

        scout = self._recon_scout if self._recon_scout is not None else _get_warm_recon_scout()
        try:
            res = _run_async(
                scout.scout(
                    resolved_target,
                    query=query,
                    budget=budget,
                    max_tokens=max_tokens,
                )
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            safe_err = _sanitize_text(f"{type(exc).__name__}: {exc}")
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"local_scout failed: {safe_err}"}],
                "structuredContent": {"error": "scout_exception", "detail": safe_err},
            }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if getattr(res, "error", None):
            safe_err = _sanitize_text(str(res.error))
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"local_scout error: {safe_err}"}],
                "structuredContent": {
                    "error": "scout_error",
                    "detail": safe_err,
                    "target": str(resolved_target),
                    "latency_ms": latency_ms,
                },
            }

        structured = {
            "mode": "scout",
            "target": display_target,
            "query": query,
            "budget": getattr(res, "budget", budget),
            "model_name": getattr(res, "model_name", "local_scout"),
            "ingress_mode": getattr(res, "ingress_mode", "unified_ram"),
            "is_local": bool(getattr(res, "is_local", True)),
            "latency_ms": latency_ms,
            "input_tokens_est": int(getattr(res, "input_tokens_est", 0) or 0),
            "output_tokens": int(getattr(res, "output_tokens", 0) or 0),
            "tokens_saved": int(getattr(res, "tokens_saved", 0) or 0),
            "savings_pct": float(getattr(res, "savings_pct", 0.0) or 0.0),
            "truncated": False,
        }
        return self._fit_scout_payload(
            str(getattr(res, "findings", "") or ""),
            structured,
            max_bytes=MAX_SCOUT_PAYLOAD_BYTES,
        )

    def _tool_local_scout_slices(
        self,
        slices: list[str],
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        roots = self._get_allowed_scout_roots()
        base_root = roots[0] if roots else Path.cwd().resolve()

        from whole_body_compute.local.docker_scout import (
            is_docker_uri,
            stage_docker_target,
        )

        validated_specs: list[str] = []
        unique_files: dict[Path, Path] = {}
        per_file_display: dict[Path, str] = {}
        per_file_raw_tok: dict[Path, int] = {}
        docker_tmp_roots: list[Path] = []
        docker_stage_cache: dict[str, Path] = {}
        try:
            for spec in slices:
                if ":" not in spec:
                    # Gracefully accept bare file paths as a bounded top-of-file slice
                    # instead of failing with invalid_slice_spec and wasting a turn.
                    if is_docker_uri(spec):
                        resolved_bare, tmp_root, bare_err, _bare_msg = stage_docker_target(spec)
                        if tmp_root is not None:
                            docker_tmp_roots.append(tmp_root)
                    else:
                        resolved_bare, bare_err, _bare_msg = self._validate_scout_path(spec)
                    if not bare_err and resolved_bare is not None and resolved_bare.is_file():
                        unique_files[resolved_bare] = resolved_bare
                        per_file_display.setdefault(resolved_bare, spec)
                        validated_specs.append(f"{resolved_bare}:1-160")
                        continue
                    safe_spec = _sanitize_text(spec)
                    return {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": f"Invalid slice spec '{safe_spec}'. Expected 'file:Symbol' or 'file:start-end'.",
                            }
                        ],
                        "structuredContent": {"error": "invalid_slice_spec", "spec": safe_spec},
                    }
                file_part, target_part = spec.rsplit(":", 1)
                if is_docker_uri(file_part):
                    if file_part in docker_stage_cache:
                        resolved_file = docker_stage_cache[file_part]
                        err_code, err_msg = None, None
                    else:
                        resolved_file, tmp_root, err_code, err_msg = stage_docker_target(file_part)
                        if tmp_root is not None:
                            docker_tmp_roots.append(tmp_root)
                        if resolved_file is not None and not err_code:
                            docker_stage_cache[file_part] = resolved_file
                else:
                    resolved_file, err_code, err_msg = self._validate_scout_path(file_part)
                if err_code or resolved_file is None:
                    return {
                        "isError": True,
                        "content": [{"type": "text", "text": err_msg or "Invalid slice path."}],
                        "structuredContent": {"error": err_code or "invalid_path"},
                    }
                if not resolved_file.is_file():
                    safe_p = _sanitize_text(file_part)
                    return {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Slice target is not a file: {safe_p}"}],
                        "structuredContent": {"error": "not_a_file"},
                    }
                unique_files[resolved_file] = resolved_file
                per_file_display.setdefault(resolved_file, file_part)
                validated_specs.append(f"{resolved_file}:{target_part}")

            from whole_body_compute.local.symbols import extract_batch_symbol_slices

            eff_char_cap = (
                min(MAX_INLINE_SLICE_CHARS, max(400, max_tokens * 4))
                if max_tokens is not None
                else MAX_INLINE_SLICE_CHARS
            )
            t0 = time.perf_counter()
            res = extract_batch_symbol_slices(
                validated_specs,
                root_dir=base_root,
                max_total_chars=eff_char_cap,
                max_total_lines=MAX_INLINE_SLICE_LINES,
            )
            slice_dur_ms = max(1, int((time.perf_counter() - t0) * 1000))
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            raw_file_tok = 0
            for fpath in unique_files.values():
                try:
                    f_raw = max(1, fpath.stat().st_size // 4)
                    per_file_raw_tok[fpath] = f_raw
                    raw_file_tok += f_raw
                except OSError:
                    pass
        finally:
            for tmp_root in docker_tmp_roots:
                shutil.rmtree(tmp_root, ignore_errors=True)

        formatted = str(res.get("formatted", "") or "")
        truncated = bool(res.get("truncated", False))
        if len(formatted) > eff_char_cap:
            note = "\n... [truncated to inline budget]"
            formatted = formatted[: max(0, eff_char_cap - len(note))].rstrip() + note
            truncated = True

        out_tok = max(1, len(formatted) // 4) if formatted else 0
        raw_tok = max(out_tok, raw_file_tok)
        saved_tok = max(0, raw_tok - out_tok)
        sav_pct = round((saved_tok / raw_tok) * 100.0, 1) if raw_tok > 0 else 0.0

        slice_entries = res.get("slices") if isinstance(res.get("slices"), dict) else {}
        any_ok = any(
            isinstance(v, dict) and v.get("status") == "ok"
            for v in slice_entries.values()
        )
        slice_success = bool(any_ok or not slice_entries)

        try:
            from whole_body_compute.local.telemetry import record_hybrid_step

            record_hybrid_step(
                stage="local_scout",
                model_name="deterministic-ast-slice [sub-5ms]",
                is_local=True,
                duration_ms=slice_dur_ms,
                input_tokens=raw_tok,
                output_tokens=out_tok,
                tokens_saved=saved_tok,
                savings_pct=sav_pct,
                ingress_latency_ms=float(slice_dur_ms),
                success=slice_success,
                target=",".join(slices)[:120],
                notes="mcp:local_scout",
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logging.getLogger("whole_body_compute.mcp.local_agents_server").debug(
                "local_scout slice telemetry skipped: %s", exc
            )

        if slice_success:
            try:
                from whole_body_compute.finops.shield.constants import (
                    HARNESS_FILE_TOKEN_CEILINGS,
                )
                from whole_body_compute.shield import record_shield_event

                mcp_bot, mcp_sid = _resolve_mcp_shield_session()
                file_ceiling = int(HARNESS_FILE_TOKEN_CEILINGS.get(mcp_bot, 11_520))
                ok_file_strs = {
                    spec_k.rsplit(":", 1)[0]
                    for spec_k, info in slice_entries.items()
                    if isinstance(info, dict) and info.get("status") == "ok" and ":" in spec_k
                }
                eligible_files = (
                    {fp: raw for fp, raw in per_file_raw_tok.items() if str(fp) in ok_file_strs}
                    if ok_file_strs
                    else per_file_raw_tok
                )
                if eligible_files:
                    n_files = len(eligible_files)
                    base_out, rem_out = divmod(out_tok, n_files)
                    for idx_f, (fpath, f_raw) in enumerate(eligible_files.items()):
                        f_out = base_out + (1 if idx_f < rem_out else 0)
                        f_raw_eff = max(f_out, min(f_raw, file_ceiling))
                        f_saved = max(0, f_raw_eff - f_out)
                        f_target = per_file_display.get(fpath) or str(fpath)
                        record_shield_event(
                            event_type="ast_slice_gate",
                            target=f_target,
                            raw_tokens_est=f_raw_eff,
                            compressed_tokens_est=f_out,
                            tokens_saved=f_saved,
                            secrets_blocked=0,
                            latency_ms=float(slice_dur_ms),
                            bot_name=mcp_bot,
                            session_id=mcp_sid,
                            action_mode="mcp_batch_slice",
                        )
                else:
                    shield_target = str(slices[0]) if len(slices) == 1 else ",".join(slices)[:120]
                    fb_raw_eff = max(out_tok, min(raw_tok, file_ceiling * max(1, len(per_file_raw_tok))))
                    fb_saved = max(0, fb_raw_eff - out_tok)
                    record_shield_event(
                        event_type="ast_slice_gate",
                        target=shield_target,
                        raw_tokens_est=fb_raw_eff,
                        compressed_tokens_est=out_tok,
                        tokens_saved=fb_saved,
                        secrets_blocked=0,
                        latency_ms=float(slice_dur_ms),
                        bot_name=mcp_bot,
                        session_id=mcp_sid,
                        action_mode="mcp_batch_slice",
                    )
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                logging.getLogger("whole_body_compute.mcp.local_agents_server").debug(
                    "local_scout shield_event skipped: %s", exc
                )

        compact_slices: list[dict[str, Any]] = []
        for spec_key, info in slice_entries.items():
            if not isinstance(info, dict):
                continue
            compact_slices.append(
                {
                    "spec": spec_key,
                    "status": info.get("status"),
                    "type": info.get("type"),
                    "symbol": info.get("symbol"),
                    "start_line": info.get("start_line"),
                    "end_line": info.get("end_line"),
                    "line_count": info.get("line_count"),
                    "reason": info.get("reason"),
                }
            )

        structured = {
            "mode": "slices",
            "count": int(res.get("count", len(compact_slices)) or 0),
            "total_lines": int(res.get("total_lines", 0) or 0),
            "slices": compact_slices,
            "model_name": "deterministic-ast-slice [sub-5ms]",
            "is_local": True,
            "latency_ms": latency_ms,
            "input_tokens_est": raw_tok,
            "output_tokens": out_tok,
            "tokens_saved": saved_tok,
            "savings_pct": sav_pct,
            "truncated": truncated,
        }
        return self._fit_scout_payload(
            formatted,
            structured,
            max_bytes=MAX_SCOUT_PAYLOAD_BYTES,
        )
