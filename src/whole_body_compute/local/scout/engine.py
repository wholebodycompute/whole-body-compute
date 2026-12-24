# ruff: noqa: BLE001, S110
"""
Core ReconScout orchestration engine: preflight, fast-paths, and backend dispatch.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_env
from whole_body_compute.local.engine import LocalModelEngine
from whole_body_compute.local.symbols import LocalSymbolIndex

from .backends import ReconScoutBackendsMixin
from .chunking import ReconScoutChunkingMixin
from .docker_and_slices import (
    _fetch_docker_target_via_exec,
    build_reflex_features_impl,
    finalize_scout_result_impl,
    find_similar_files_impl,
    read_target_content_impl,
    scout_slices,
)
from .localize_and_logs import build_jsonl_digest
from .models_and_budget import (
    _DEFAULT_STRUCTURAL_QUERIES,
    _STRUCTURED_CODE_EXTS,
    DEFAULT_SCOUT_INSTRUCTIONS,
    ScoutResult,
    _build_scout_cache_key,
    _pkg_attr,
    estimate_tokens,
    lookup_warm_digest_cache,
    make_savings_result,
    resolve_scout_budget,
    store_warm_digest_cache,
)


class ReconScout(ReconScoutChunkingMixin, ReconScoutBackendsMixin):
    """
    On-device scout that reads large local files/logs and extracts concise,
    actionable insights for Antigravity and Claude Code with zero Donut-Hole truncation.
    """

    DEFAULT_SCOUT_INSTRUCTIONS = DEFAULT_SCOUT_INSTRUCTIONS

    def __init__(
        self,
        engine: LocalModelEngine | None = None,
        symbol_index: LocalSymbolIndex | None = None,
    ):
        self.engine = engine or LocalModelEngine()
        self.symbol_index = symbol_index or LocalSymbolIndex()

    def read_target_content(
        self,
        target_path: str | Path,
        max_bytes: int = 500_000,
        query: str = "",
    ) -> tuple[str, int, bool]:
        """Read target file, glob, or directory content safely up to max_bytes."""
        return read_target_content_impl(target_path, max_bytes=max_bytes, query=query)

    def _find_similar_files(self, missing_path: str | Path, max_matches: int = 5) -> list[str]:
        """Search workspace for files with similar names or stem tokens when a target file is not found."""
        return find_similar_files_impl(missing_path, max_matches=max_matches)

    @staticmethod
    def _build_jsonl_digest(content: str, target_path: str, *, max_chars: int = 10_000) -> str:
        return build_jsonl_digest(content, target_path, max_chars=max_chars)

    def _get_mem_cache(self) -> dict[str, dict[str, Any]]:
        mem_cache = getattr(self.__class__, "_WARM_DIGEST_CACHE", None)
        if mem_cache is None:
            mem_cache = {}
            self.__class__._WARM_DIGEST_CACHE = mem_cache
        return mem_cache

    def _build_ast_airlock_result(
        self,
        *,
        raw_content: str,
        target_path: str,
        query: str,
        selected_content: str,
        selected_markers: list[str],
        input_tokens: int,
        resolved_budget: str,
        resolved_max_chars: int,
        read_latency_ms: float,
        start_time: float,
    ) -> ScoutResult:
        if selected_content:
            ast_header = (
                f"### Recon Diagnosis for `{Path(target_path).name}`\n"
                f"- Matched Symbols/Frames: {', '.join(selected_markers[:8]) if selected_markers else 'Full scan'}\n\n"
            )
            ast_body_cap = max(200, resolved_max_chars - len(ast_header))
            ast_findings = f"{ast_header}{selected_content[:ast_body_cap]}"
        else:
            ast_findings = self._heuristic_extract(
                raw_content, target_path, query, max_chars=resolved_max_chars, budget=resolved_budget
            )
        return make_savings_result(
            target=target_path,
            query=query,
            findings=ast_findings,
            input_tokens=input_tokens,
            start_time=start_time,
            model_name="deterministic-ast-airlock [sub-10ms]",
            is_local=True,
            read_latency_ms=read_latency_ms,
            ingress_mode="airlock_ast_prefilter",
        )

    async def scout(
        self,
        target_path: str | Path,
        query: str = "Analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        max_bytes: int = 500_000,
        record_shield: bool = True,
        budget: str = "auto",
        max_tokens: int | None = None,
    ) -> ScoutResult:
        """Execute an on-device scout run on the target file/directory."""
        start_time = time.perf_counter()
        run_id = ""
        run_ended = False
        try:
            from whole_body_compute.local.run_events import record_local_run_start

            initial_model = str(
                getattr(self, "model_name", None)
                or getattr(getattr(self, "engine", None), "model_name", "local_scout")
            )
            run_id = record_local_run_start(
                role="Prose/Log Scout",
                task_type="scout",
                model=initial_model,
                engine="local_scout",
                mode="live",
                summary=f"Scout {Path(str(target_path)).name}",
                workspace=str(target_path),
            )
        except Exception:
            run_id = ""

        def _end_run_once(
            *,
            status: str,
            latency_ms: float,
            valid_guardrail: bool,
            tokens_saved_est: int,
            detail_ref: dict[str, Any],
            model: str | None = None,
        ) -> None:
            nonlocal run_ended
            if not run_id or run_ended:
                return
            run_ended = True
            try:
                from whole_body_compute.local.run_events import record_local_run_end

                record_local_run_end(
                    run_id, status=status, latency_ms=latency_ms,
                    valid_guardrail=valid_guardrail, tokens_saved_est=tokens_saved_est,
                    model=model, detail_ref=detail_ref,
                )
            except Exception:
                pass

        docker_tmp_root: Path | None = None
        effective_target: str | Path = target_path
        is_docker_target = isinstance(target_path, str) and target_path.strip().startswith("docker://")
        if is_docker_target:
            fetch_fn = _pkg_attr("_fetch_docker_target_via_exec", _fetch_docker_target_via_exec)
            staged_path, docker_tmp_root, docker_err_code, docker_err_msg, is_docker_dir = fetch_fn(str(target_path))
            if docker_err_code or staged_path is None:
                err_text = docker_err_msg or f"Docker scout failed ({docker_err_code})"
                _end_run_once(
                    status="error",
                    latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
                    valid_guardrail=False,
                    tokens_saved_est=0,
                    detail_ref={
                        "target": str(target_path), "model": "local_scout",
                        "ingress_mode": "docker_error", "findings_preview": "", "error": err_text,
                    },
                )
                return ScoutResult(
                    target=str(target_path), query=query, findings="",
                    input_tokens_est=0, output_tokens=0, tokens_saved=0, savings_pct=0.0,
                    duration_seconds=round(time.perf_counter() - start_time, 3),
                    model_name="local_scout", is_local=True, error=err_text, budget=budget,
                )
            if is_docker_dir:
                try:
                    listing_text = staged_path.read_text(encoding="utf-8", errors="replace")
                    in_tok = max(1, estimate_tokens(listing_text))
                    dir_findings = f"### Container Directory Listing (`{target_path}`)\n{listing_text}"
                    res_dir = make_savings_result(
                        target=str(target_path), query=query, findings=dir_findings,
                        input_tokens=in_tok, start_time=start_time,
                        model_name="deterministic-docker-dir [sub-15ms]", is_local=True,
                        read_latency_ms=0.0, ingress_mode="docker_exec_find",
                    )
                    res_dir.budget = budget
                    _end_run_once(
                        status="pass",
                        latency_ms=round(res_dir.duration_seconds * 1000.0, 2),
                        valid_guardrail=True,
                        tokens_saved_est=res_dir.tokens_saved,
                        model="deterministic-docker-dir [sub-15ms]",
                        detail_ref={
                            "target": str(target_path),
                            "model": "deterministic-docker-dir [sub-15ms]",
                            "ingress_mode": "docker_exec_find",
                            "findings_preview": dir_findings[:240],
                        },
                    )
                    return res_dir
                finally:
                    if docker_tmp_root is not None:
                        shutil.rmtree(docker_tmp_root, ignore_errors=True)
            effective_target = staged_path

        try:
            res = await self._scout_impl(
                target_path=effective_target, query=query, max_bytes=max_bytes,
                record_shield=record_shield, budget=budget, max_tokens=max_tokens,
                _end_run_cb=_end_run_once,
            )
            if is_docker_target:
                res.target = str(target_path)
                try:
                    from whole_body_compute.redaction import redact_secrets

                    if res.findings:
                        res.findings = redact_secrets(res.findings)
                except Exception:
                    pass
            return res
        except Exception as exc:
            _end_run_once(
                status="error",
                latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
                valid_guardrail=False,
                tokens_saved_est=0,
                detail_ref={
                    "target": str(target_path),
                    "model": str(
                        getattr(self, "model_name", None)
                        or getattr(getattr(self, "engine", None), "model_name", "local_scout")
                    ),
                    "ingress_mode": "exception",
                    "findings_preview": "",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            raise
        finally:
            if docker_tmp_root is not None:
                shutil.rmtree(docker_tmp_root, ignore_errors=True)

    async def _scout_impl(
        self,
        target_path: str | Path,
        query: str = "Analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        max_bytes: int = 500_000,
        record_shield: bool = True,
        budget: str = "auto",
        max_tokens: int | None = None,
        _end_run_cb: Any = None,
    ) -> ScoutResult:
        """Inner implementation for `scout`."""
        start_time = time.perf_counter()
        resolved_budget, resolved_max_chars = resolve_scout_budget(
            target_path, query, budget=budget, max_tokens=max_tokens
        )
        rg_cache: dict[str, Any] = {}
        raw_content = ""

        def _fin(res: ScoutResult) -> ScoutResult:
            return finalize_scout_result_impl(
                res, target_path=target_path, query=query, raw_content=raw_content,
                is_log_or_trace=self._is_log_or_trace(raw_content[:2048] if raw_content else "", str(target_path)),
                resolved_budget=resolved_budget, resolved_max_chars=resolved_max_chars,
                max_tokens=max_tokens, record_shield=record_shield,
                end_run_cb=_end_run_cb, rg_cache=rg_cache,
            )

        read_start = time.perf_counter()
        try:
            raw_content, file_size, truncated = self.read_target_content(
                target_path, max_bytes=max_bytes, query=query
            )
            read_latency_ms = round((time.perf_counter() - read_start) * 1000.0, 3)
        except FileNotFoundError:
            suggestions = self._find_similar_files(target_path)
            err_msg = f"[Error] File not found: {target_path} (Target path does not exist)"
            findings_lines = [err_msg]
            if suggestions:
                findings_lines.append("Did you mean one of these existing files?")
                findings_lines.extend(f"  - {s}" for s in suggestions)
            findings_text = "\n".join(findings_lines)
            return _fin(ScoutResult(
                target=str(target_path), query=query, findings=findings_text,
                input_tokens_est=0, output_tokens=estimate_tokens(findings_text),
                tokens_saved=0, savings_pct=0.0,
                duration_seconds=round(time.perf_counter() - start_time, 3),
                model_name=self.engine.model_name, is_local=False,
                read_latency_ms=0.0, error=err_msg,
            ))
        except Exception as e:
            err_msg = f"[Error] {e}"
            return _fin(ScoutResult(
                target=str(target_path), query=query, findings=err_msg,
                input_tokens_est=0, output_tokens=estimate_tokens(err_msg),
                tokens_saved=0, savings_pct=0.0,
                duration_seconds=round(time.perf_counter() - start_time, 3),
                model_name=self.engine.model_name, is_local=False,
                read_latency_ms=0.0, error=err_msg,
            ))

        raw_input_tokens = estimate_tokens(raw_content)
        target_suffix = Path(str(target_path)).suffix.lower()

        if (
            raw_content.strip()
            and raw_input_tokens <= 400
            and target_suffix in {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env", ".csv", ".txt", ".md"}
            and not self._is_log_or_trace(raw_content, str(target_path))
            and not wbc_bool_env("WBC_DISABLE_TINY_SCOUT_BYPASS")
        ):
            compact_body = (
                f"### Direct File Pass-Through (`{Path(str(target_path)).name}`, {raw_input_tokens} tok)"
                f"\n```\n{raw_content.strip()}\n```"
            )
            return _fin(make_savings_result(
                target=str(target_path), query=query, findings=compact_body,
                input_tokens=raw_input_tokens, start_time=start_time,
                model_name="deterministic-tiny-bypass [sub-1ms]", is_local=True,
                read_latency_ms=read_latency_ms, ingress_mode="tiny_file_bypass",
                zero_savings=True,
            ))

        mem_cache = self._get_mem_cache()
        cache_key = _build_scout_cache_key(raw_content, query, resolved_budget, resolved_max_chars)
        def_cache_key = _build_scout_cache_key(raw_content, "::default", resolved_budget, resolved_max_chars)
        skip_jsonl_log_airlock = self._is_jsonl_semantic_query(str(target_path), query)
        is_log = self._is_log_or_trace(raw_content, str(target_path))

        warm_res = lookup_warm_digest_cache(
            mem_cache, raw_content=raw_content, target_path=target_path, query=query,
            cache_key=cache_key, def_cache_key=def_cache_key,
            skip_jsonl_log_airlock=skip_jsonl_log_airlock, is_log_or_trace=is_log,
            read_latency_ms=read_latency_ms, start_time=start_time,
        )
        if warm_res is not None:
            return _fin(warm_res)

        def _cache_and_fin(res: ScoutResult) -> ScoutResult:
            store_warm_digest_cache(
                mem_cache, res, target_path=target_path, query=query,
                cache_key=cache_key, def_cache_key=def_cache_key,
            )
            return _fin(res)

        target_name_low = Path(str(target_path)).name.lower()
        if (
            raw_content.strip()
            and target_suffix == ".jsonl"
            and ("transcript" in target_name_low or not skip_jsonl_log_airlock)
        ):
            jsonl_digest = self._build_jsonl_digest(
                raw_content, str(target_path), max_chars=min(resolved_max_chars, 10_000)
            )
            return _cache_and_fin(make_savings_result(
                target=str(target_path), query=query, findings=jsonl_digest,
                input_tokens=raw_input_tokens, start_time=start_time,
                model_name="deterministic-jsonl-digest [sub-5ms]", is_local=True,
                read_latency_ms=read_latency_ms, ingress_mode="airlock_jsonl_digest",
            ))

        selected_content, chunk_truncated, selected_markers = self.select_deterministic_chunks(
            raw_content, str(target_path), query,
            max_chars=resolved_max_chars, budget=resolved_budget,
        )
        truncated = truncated or chunk_truncated
        input_tokens = max(raw_input_tokens, estimate_tokens(selected_content))

        if raw_content.strip() and is_log and not skip_jsonl_log_airlock:
            return _cache_and_fin(make_savings_result(
                target=str(target_path), query=query, findings=selected_content,
                input_tokens=input_tokens, start_time=start_time,
                model_name="deterministic-log-airlock [sub-5ms]", is_local=True,
                read_latency_ms=read_latency_ms, ingress_mode="airlock_log_prefilter",
            ))

        if self._is_thermally_throttled():
            return _fin(make_savings_result(
                target=str(target_path), query=query, findings=selected_content,
                input_tokens=input_tokens, start_time=start_time,
                model_name=self._classify_airlock_bypass_tag(), is_local=True,
                read_latency_ms=read_latency_ms, ingress_mode="airlock_deterministic",
            ))

        try:
            from whole_body_compute.procedural_telemetry import get_wbc_data_dir

            if (
                not os.environ.get("PYTEST_CURRENT_TEST")
                or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
                or wbc_env("WBC_DATA_DIR", strip=True) is not None
            ) and (get_wbc_data_dir() / "reflex_gates.sqlite").is_file():
                from whole_body_compute.local.reflex_gate import (
                    get_default_reflex_gate,
                    resolve_repo_key,
                )

                t_str = str(target_path)
                rg_sigs, rg_feats = build_reflex_features_impl(
                    is_log_or_trace=self._is_log_or_trace(raw_content[:2048] if raw_content else "", t_str),
                    target_path=target_path, raw_content=raw_content, query=query,
                    fallback_lines=max(1, raw_content.count("\n") + 1),
                )
                rg_cache["signals"], rg_cache["feats"] = rg_sigs, rg_feats
                rg_dec = get_default_reflex_gate().predict(
                    "recon_scout_sufficiency", rg_feats,
                    repo_key=resolve_repo_key(t_str), sample_key=t_str,
                )
                if rg_dec.reason == "graduated_escalate":
                    rg_max_chars = (
                        resolved_max_chars
                        if (resolved_budget == "compact" or max_tokens is not None)
                        else max(resolved_max_chars, 24_000)
                    )
                    expanded_chunks, _, _ = self.select_deterministic_chunks(
                        raw_content, t_str, query, max_chars=rg_max_chars, budget=resolved_budget
                    )
                    return _fin(make_savings_result(
                        target=t_str, query=query, findings=expanded_chunks,
                        input_tokens=input_tokens, start_time=start_time,
                        model_name="deterministic-airlock [reflex-gate-escalate]", is_local=True,
                        read_latency_ms=read_latency_ms, ingress_mode="airlock_reflex_escalate",
                    ))
        except Exception:
            pass

        if (
            query.strip().lower() in _DEFAULT_STRUCTURAL_QUERIES
            and target_suffix in _STRUCTURED_CODE_EXTS
            and not wbc_bool_env("WBC_SCOUT_FORCE_LLM")
            and not wbc_bool_env("WBC_SCOUT_FORCE_OLLAMA")
        ):
            return _cache_and_fin(self._build_ast_airlock_result(
                raw_content=raw_content, target_path=str(target_path), query=query,
                selected_content=selected_content, selected_markers=selected_markers,
                input_tokens=input_tokens, resolved_budget=resolved_budget,
                resolved_max_chars=resolved_max_chars, read_latency_ms=read_latency_ms,
                start_time=start_time,
            ))

        _any_metal_warm = (
            self._is_port_open("127.0.0.1", 9379, timeout=0.015)
            or self._is_port_open("127.0.0.1", 9380, timeout=0.015)
        )
        if (
            not _any_metal_warm
            and not wbc_bool_env("WBC_SCOUT_SYNTHESIZE")
            and not wbc_bool_env("WBC_SCOUT_FORCE_LLM")
            and not wbc_bool_env("WBC_SCOUT_FORCE_OLLAMA")
            and os.environ.get("PYTEST_CURRENT_TEST") is None
            and raw_content.strip()
        ):
            ane_findings = self._ane_amx_semantic_rank_windows(
                raw_content=raw_content, target_path=str(target_path), query=query,
                selected_content=selected_content, selected_markers=selected_markers,
                top_k=2 if resolved_budget == "compact" else 4, max_chars=resolved_max_chars,
            )
            if ane_findings:
                return _cache_and_fin(make_savings_result(
                    target=str(target_path), query=query, findings=ane_findings,
                    input_tokens=input_tokens, start_time=start_time,
                    model_name="apple-silicon-ane-amx [sub-10ms]", is_local=True,
                    read_latency_ms=read_latency_ms, ingress_mode="ane_amx_zero_llm",
                ))

        truncation_note = " [Airlock selective slice]" if truncated else ""
        resolved_path = Path(os.path.expanduser(str(target_path))).resolve()
        budget_hint = (
            f" Keep output compact (<= ~{max(100, resolved_max_chars // 4)} tokens) with exact Symbol [Lstart-Lend] anchors."
            if resolved_budget == "compact"
            else ""
        )
        prompt = (
            f"Objective: {query}\n\n"
            f"Target: {resolved_path}{truncation_note} ({file_size} bytes, ~{input_tokens} tokens)\n\n"
            f"```\n{selected_content}\n```\n\n"
            "Provide:\n"
            "1) Direct Summary / Answer to Objective (answer directly from the code; do NOT echo or paraphrase the Objective line)\n"
            "2) Key Symbols & Line Ranges (only real symbols and exact [Lstart-Lend] ranges shown above; NO invented names or numeric scores)\n"
            "3) Concrete Findings & Details (do not invent errors or bugs if none exist)."
            f"{budget_hint}"
        )

        return _cache_and_fin(await self._dispatch_llm_backends(
            prompt=prompt, raw_content=raw_content, target_path=str(target_path),
            query=query, selected_content=selected_content, selected_markers=selected_markers,
            raw_input_tokens=raw_input_tokens, input_tokens=input_tokens,
            target_suffix=target_suffix, resolved_budget=resolved_budget,
            resolved_max_chars=resolved_max_chars, max_tokens=max_tokens,
            read_latency_ms=read_latency_ms, start_time=start_time,
        ))

    def slice(
        self,
        slices: list[str],
        *,
        root_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Extract batch AST symbol/line slices, supporting both local paths and `docker://` URIs."""
        return _pkg_attr("scout_slices", scout_slices)(slices, root_dir=root_dir)

    async def scout_many(
        self,
        target_paths: list[str | Path],
        query: str = "Analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        max_bytes: int = 500_000,
        budget: str = "auto",
        max_tokens: int | None = None,
    ) -> list[ScoutResult]:
        """Execute concurrent on-device scout runs across multiple files/directories in a single turn."""
        if not target_paths:
            return []
        tasks = [
            self.scout(p, query=query, max_bytes=max_bytes, budget=budget, max_tokens=max_tokens)
            for p in target_paths
        ]
        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        results: list[ScoutResult] = []
        for p, res in zip(target_paths, gathered):
            if isinstance(res, Exception):
                err_msg = f"[Error] {type(res).__name__}: {res}"
                results.append(ScoutResult(
                    target=str(p), query=query, findings=err_msg,
                    input_tokens_est=0, output_tokens=estimate_tokens(err_msg),
                    tokens_saved=0, savings_pct=0.0, duration_seconds=0.0,
                    model_name=getattr(self.engine, "model_name", "local_scout"),
                    is_local=False, read_latency_ms=0.0, error=err_msg,
                ))
            else:
                results.append(res)
        return results
