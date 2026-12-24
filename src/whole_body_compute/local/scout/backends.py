# ruff: noqa: BLE001, S110
"""
Local Metal daemon (:9379 / :9380), Ollama, ANE+AMX, thermal/swap guards, and prewarm backends.
"""

from __future__ import annotations

import inspect
import json
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_float_env, wbc_is_testing
from whole_body_compute.local.shadow_ledger import (
    is_external_models_drive_mounted,
    strip_llm_fences_and_thoughts,
)
from whole_body_compute.local.supervisor import default_supervisor

from .models_and_budget import (
    _PREWARM_LOCK,
    _SCOUT_PROSE_LOG_CTX,
    _STRUCTURED_CODE_EXTS,
    ScoutResult,
    _clear_daemon_circuit_breaker,
    _is_backend_error_response,
    _is_daemon_circuit_open,
    _pkg_attr,
    _trip_daemon_circuit_breaker,
    logger,
    make_savings_result,
)


class ReconScoutBackendsMixin:
    """Mixin providing thermal/swap guards, Metal/Ollama/ANE+AMX backends, and prewarm."""

    @staticmethod
    def _swap_bypass_threshold_gb() -> float:
        return max(1.0, wbc_float_env("WBC_SCOUT_SWAP_BYPASS_GB", default=8.0))

    def _is_swap_pressured(self, health: Any) -> bool:
        """Return True when swap pressure would cause local LLM weights to thrash (>10s latency)."""
        try:
            if isinstance(health, dict):
                swap_gb = float(health.get("swap_used_gb", 0.0) or 0.0)
                free_gb = float(health.get("free_ram_gb", 0.0) or 0.0)
                total_gb = float(health.get("total_ram_gb", 0.0) or 0.0)
                swap_state = str(health.get("swap_state", "") or "").strip().lower()
            else:
                swap_gb = float(getattr(health, "swap_used_gb", 0.0) or 0.0)
                free_gb = float(getattr(health, "free_ram_gb", 0.0) or 0.0)
                total_gb = float(getattr(health, "total_ram_gb", 0.0) or 0.0)
                swap_state = str(getattr(health, "swap_state", "") or "").strip().lower()
        except (TypeError, ValueError):
            return False

        if swap_state in ("elevated", "thrashing"):
            return True
        threshold_gb = self._swap_bypass_threshold_gb()
        if swap_gb < threshold_gb:
            return False
        headroom_gb = max(10.0, total_gb * 0.25) if total_gb > 0 else 10.0
        return free_gb <= 0.0 or free_gb < headroom_gb

    def _read_supervisor_health(self) -> Any:
        """Read health from check_health() (if present/mocked) or ThermalSupervisor.get_telemetry()."""
        sup = _pkg_attr("default_supervisor", default_supervisor)
        chk = getattr(sup, "check_health", None)
        if callable(chk):
            if wbc_is_testing() and getattr(chk, "__qualname__", "") == "ThermalSupervisor.check_health":
                return None
            return chk()
        get_telem = getattr(sup, "get_telemetry", None)
        if callable(get_telem):
            if wbc_is_testing() and getattr(get_telem, "__qualname__", "") == "ThermalSupervisor.get_telemetry":
                return None
            return get_telem()
        return None

    def _is_thermally_throttled(self) -> bool:
        """Check if ThermalSupervisor reports active thermal throttling or high swap pressure."""
        try:
            health = self._read_supervisor_health()
            if health is None:
                return False
            if isinstance(health, dict):
                if "should_throttle" in health:
                    if bool(health["should_throttle"]):
                        return True
                elif not bool(health.get("healthy", health.get("is_safe", True))):
                    return True
                return self._is_swap_pressured(health)
            if bool(getattr(health, "should_throttle", not getattr(health, "is_safe", True))):
                return True
            return self._is_swap_pressured(health)
        except Exception:
            return False

    def _classify_airlock_bypass_tag(self) -> str:
        """Distinguish thermal throttling, swap pressure, and local LLM offline when bypassing LLM prose."""
        health: Any = None
        thermal_state = ""
        try:
            health = self._read_supervisor_health()
            if isinstance(health, dict):
                thermal_state = str(health.get("thermal_state", "") or "").strip().lower()
            elif health is not None:
                thermal_state = str(getattr(health, "thermal_state", "") or "").strip().lower()
        except Exception:
            thermal_state = ""

        is_nominal_thermal = thermal_state in ("nominal", "normal", "ok", "clean")
        if is_nominal_thermal and health is not None and self._is_swap_pressured(health):
            return "deterministic-airlock [swap-pressure-bypass]"

        local_llm_online = (
            self._is_port_open("127.0.0.1", 9379, timeout=0.025)
            or self._is_port_open("127.0.0.1", 11434, timeout=0.025)
        )
        if is_nominal_thermal and not local_llm_online:
            return "deterministic-airlock [local-llm-offline]"
        return "deterministic-airlock [thermal-throttle-bypass]"

    @staticmethod
    def _is_port_open(host: str, port: int, timeout: float = 0.025) -> bool:
        """Fast <25ms TCP socket check before issuing HTTP requests to local daemons."""
        import socket

        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except Exception:
            return False

    def _query_local_metal_daemons(
        self,
        prompt: str,
        system_prompt: str,
        is_prose_or_log: bool | None = None,
        *,
        budget: str = "auto",
        max_tokens: int | None = None,
    ) -> tuple[str | None, str | None]:
        """Query Local Metal Daemons on :9379 (body-coder-mlx) and :9380 (gemma4-26b/specialist)."""
        prose_or_log = (
            self._infer_prose_or_log_from_prompt(prompt)
            if is_prose_or_log is None
            else bool(is_prose_or_log)
        )
        norm_budget = (budget or "auto").strip().lower()
        if norm_budget == "compact":
            max_toks, timeout_9379, timeout_9380 = 450, 3.2, 2.2
        elif norm_budget == "deep":
            max_toks, timeout_9379, timeout_9380 = 1500, 8.5, 5.5
        else:
            max_toks, timeout_9379, timeout_9380 = 900, 5.5, 3.5

        if max_tokens is not None and int(max_tokens) > 0:
            max_toks = max(160, min(2048, int(max_tokens)))

        model_9380 = (
            "gemma4-26b"
            if is_external_models_drive_mounted()
            else "localbench-specialist-router"
        )
        live_prose_opt_in = wbc_bool_env("WBC_SCOUT_PROSE_ROUTER") and prose_or_log
        if live_prose_opt_in:
            daemons = [
                ("localbench-specialist-router", 9380, "http://127.0.0.1:9380/v1/chat/completions", timeout_9380, max_toks),
                ("body-coder-mlx", 9379, "http://127.0.0.1:9379/v1/chat/completions", timeout_9379, max_toks),
            ]
        else:
            daemons = [
                ("body-coder-mlx", 9379, "http://127.0.0.1:9379/v1/chat/completions", timeout_9379, max_toks),
                (model_9380, 9380, "http://127.0.0.1:9380/v1/chat/completions", timeout_9380, max_toks),
            ]

        shared_slab_ref: dict[str, Any] | None = None
        slab_staged_attempted = False
        urllib_mod = _pkg_attr("urllib", urllib)

        for model_id, port, endpoint, timeout_sec, max_toks in daemons:
            if _is_daemon_circuit_open(model_id):
                continue
            if not self._is_port_open("127.0.0.1", port, timeout=0.025):
                continue
            if not slab_staged_attempted:
                slab_staged_attempted = True
                if len(prompt.encode("utf-8", errors="replace")) > 32768 and not wbc_bool_env("WBC_DISABLE_ZERO_COPY_SLAB"):
                    try:
                        from whole_body_compute.local.metal_accel import (
                            stage_context_in_shared_slab,
                        )

                        shared_slab_ref = stage_context_in_shared_slab(prompt)
                    except Exception:
                        shared_slab_ref = None

            wire_prompt = "[WBC_ZERO_COPY_SLAB_ATTACHED]" if shared_slab_ref is not None else prompt
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": wire_prompt},
                ],
                "temperature": 0.15,
                "max_tokens": max_toks,
                "repetition_penalty": 1.15,
                "repeat_penalty": 1.15,
                "frequency_penalty": 0.35,
                "presence_penalty": 0.15,
                "stop": ["\n### 4)", "\n4) ", "\n\n\n\n"],
                "stream": False,
                "kv_bits": 4,
                "kv_group_size": 64,
            }
            if shared_slab_ref is not None:
                payload["x_wbc_zero_copy_slab"] = shared_slab_ref
            try:
                req = urllib_mod.request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib_mod.request.urlopen(req, timeout=timeout_sec) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        choices = data.get("choices", [])
                        if choices:
                            msg = choices[0].get("message", {})
                            content = strip_llm_fences_and_thoughts((msg.get("content") or "").strip())
                            if content:
                                if _is_backend_error_response(content):
                                    logger.debug(
                                        f"Local Metal daemon {model_id} ({endpoint}) returned backend error payload: {content[:160]}"
                                    )
                                    continue
                                _clear_daemon_circuit_breaker(model_id)
                                return model_id, content
            except Exception as e:
                _trip_daemon_circuit_breaker(model_id)
                logger.debug(f"Local Metal daemon {model_id} ({endpoint}) tripped circuit breaker: {e}")

        return None, None

    def _query_ollama(self, prompt: str, system_prompt: str) -> tuple[str | None, str | None]:
        """Query local Ollama instance with auto-discovery and thermal safety guard."""
        if self._is_thermally_throttled():
            return None, None
        if not self._is_port_open("127.0.0.1", 11434, timeout=0.025):
            return None, None

        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        preferred = [
            "body-coder:1.5b", "voicefi-coder:1.5b", "qwen2.5-coder:1.5b",
            "tev1:0.8b", "gemma2:2b", "llama3.2:1b", "tev1:latest", "nimble:latest",
        ]
        try:
            from whole_body_compute.local.router import default_router

            route = default_router.resolve_model("scout")
            if route and route.is_local and route.selected_model:
                approved_model = route.selected_model.replace("ollama/", "").strip()
                if approved_model in preferred:
                    preferred.remove(approved_model)
                preferred.insert(0, approved_model)
        except Exception:
            pass

        urllib_mod = _pkg_attr("urllib", urllib)
        selected_model = None
        try:
            req = urllib_mod.request.Request(f"{base_url}/api/tags")
            with urllib_mod.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode())
                installed = [
                    m.get("name", "")
                    for m in data.get("models", [])
                    if "embed" not in m.get("name", "").lower()
                ]
                for p in preferred:
                    if p in installed:
                        selected_model = p
                        break
                if not selected_model and installed:
                    selected_model = installed[0]
        except Exception:
            return None, None

        if not selected_model:
            return None, None

        sup = _pkg_attr("default_supervisor", default_supervisor)
        keep_alive_val: int | str = "30m"
        try:
            keep_alive_val = sup.get_adaptive_keep_alive(selected_model).get(
                "recommended_keep_alive", "30m"
            )
        except Exception:
            keep_alive_val = "5m"

        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "keep_alive": keep_alive_val,
            "options": {
                "temperature": 0.15,
                "num_predict": 220,
                "repeat_penalty": 1.15,
                "frequency_penalty": 0.35,
                "presence_penalty": 0.15,
            },
        }
        if "tev1" in selected_model.lower() or "qwen3" in selected_model.lower():
            payload["think"] = False
        try:
            req = urllib_mod.request.Request(
                f"{base_url}/api/chat",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib_mod.request.urlopen(req, timeout=3.5) as resp:
                if resp.status == 200:
                    res = json.loads(resp.read().decode())
                    if "load_duration" in res:
                        try:
                            sup.record_model_load_telemetry(
                                model_name=selected_model,
                                load_duration_ms=res["load_duration"] / 1e6,
                                total_duration_ms=res.get("total_duration", 0) / 1e6,
                                runtime="ollama",
                            )
                        except Exception:
                            pass
                    content = res.get("message", {}).get("content", "").strip()
                    if content:
                        return selected_model, content
        except Exception as e:
            logger.debug(f"Ollama scout query error: {e}")
        return None, None

    def _ane_amx_semantic_rank_windows(
        self,
        raw_content: str,
        target_path: str,
        query: str,
        selected_content: str = "",
        selected_markers: list[str] | None = None,
        window_lines: int = 45,
        stride_lines: int = 30,
        top_k: int = 4,
        max_chars: int = 14_000,
    ) -> str | None:
        """Zero-LLM Apple Silicon ANE (NLEmbedding) + AMX (Accelerate) semantic window retriever."""
        try:
            import numpy as np

            from whole_body_compute.local.metal_accel import (
                batch_cosine_similarity,
                get_ane_embedder,
            )
            from whole_body_compute.redaction import redact_secrets

            embedder = get_ane_embedder()
            if embedder is None or not getattr(embedder, "available", False):
                return None

            q_vec = embedder.embed_text(query)
            if q_vec is None:
                return None

            lines = raw_content.splitlines()
            total_lines = len(lines)
            if total_lines == 0:
                return None

            windows: list[tuple[int, int, str]] = []
            for start_idx in range(0, total_lines, max(10, stride_lines)):
                end_idx = min(total_lines, start_idx + window_lines)
                snippet = "\n".join(lines[start_idx:end_idx]).strip()
                if snippet:
                    windows.append((start_idx + 1, end_idx, snippet))
                if len(windows) >= 96 or end_idx >= total_lines:
                    break
            if not windows:
                return None

            row_vecs = []
            valid_windows: list[tuple[int, int, str]] = []
            for s_ln, e_ln, snip in windows:
                v = embedder.embed_text(snip[:900])
                if v is not None:
                    row_vecs.append(v)
                    valid_windows.append((s_ln, e_ln, snip))
            if not valid_windows:
                return None

            mat = np.vstack(row_vecs).astype(np.float32, copy=False)
            scores = batch_cosine_similarity(mat, np.asarray(q_vec, dtype=np.float32))
            ranked_indices = list(np.argsort(-scores)[: max(1, top_k)])

            out_blocks = [
                f"### Zero-LLM ANE+AMX Semantic Scout (`{Path(target_path).name}`, {total_lines:,} lines)",
                f"- Query: `{query}`",
            ]
            if selected_markers:
                out_blocks.append(f"- AST/Lexical Anchors: {', '.join(selected_markers[:8])}")
            out_blocks.append("")

            seen_spans: list[tuple[int, int]] = []
            for r_idx in ranked_indices:
                idx_int = int(r_idx)
                s_ln, e_ln, _ = valid_windows[idx_int]
                if any(not (e_ln < ps or s_ln > pe) for ps, pe in seen_spans):
                    continue
                seen_spans.append((s_ln, e_ln))
                numbered = "\n".join(f"L{ln_no}: {lines[ln_no - 1]}" for ln_no in range(s_ln, e_ln + 1))
                out_blocks.append(
                    f"#### Top Window `L{s_ln}-L{e_ln}` (ANE/AMX cosine `{float(scores[idx_int]):.3f}`)\n"
                    f"```\n{redact_secrets(numbered)}\n```"
                )

            if selected_content and len(seen_spans) < 2:
                out_blocks.append(f"#### Structural Context\n{redact_secrets(selected_content[:4000])}")
            return "\n\n".join(out_blocks)[:max_chars]
        except Exception as exc:
            logger.debug("ANE+AMX semantic scout fallback notice: %s", exc)
            return None

    def _heuristic_extract(
        self,
        content: str,
        path: str,
        query: str,
        max_chars: int = 12_000,
        budget: str | None = None,
    ) -> str:
        """Fast deterministic AST / trace_parser extractor when model weights or daemons are unavailable."""
        chunked, _, markers = self.select_deterministic_chunks(
            content, path, query, max_chars=max_chars, budget=budget
        )
        if chunked:
            header = (
                f"### Recon Diagnosis for `{Path(path).name}`\n"
                f"- Matched Symbols/Frames: {', '.join(markers[:8]) if markers else 'Full scan'}\n\n"
            )
            body_cap = max(200, max_chars - len(header))
            return f"{header}{chunked[:body_cap]}"

        lines = content.splitlines()
        return (
            f"### Recon Summary for `{Path(path).name}`\n"
            f"- Scanned {len(lines)} lines ({len(content)} characters).\n"
            f"- Ready for task: {query}"
        )

    def prewarm(
        self,
        background: bool = True,
        *,
        warm_ollama: bool | None = None,
    ) -> dict[str, Any]:
        """Prewarm the on-device scout engine in Apple Silicon Unified RAM."""
        if self._is_thermally_throttled():
            return {"prewarmed": False, "reason": "thermally_throttled"}

        if warm_ollama is None:
            warm_ollama = wbc_bool_env("WBC_PREWARM_OLLAMA")

        urllib_mod = _pkg_attr("urllib", urllib)

        def _do_prewarm() -> dict[str, Any]:
            results: dict[str, Any] = {"metal_daemons": {}, "ollama": {}}
            model_9380 = (
                "gemma4-26b"
                if is_external_models_drive_mounted()
                else "localbench-specialist-router"
            )
            for model_id, endpoint in [
                ("body-coder-mlx", "http://127.0.0.1:9379"),
                (model_9380, "http://127.0.0.1:9380"),
            ]:
                try:
                    req = urllib_mod.request.Request(
                        f"{endpoint}/health",
                        headers={"User-Agent": "scout-prewarm"},
                    )
                    with urllib_mod.request.urlopen(req, timeout=0.6) as resp:
                        ok_9379 = resp.status == 200
                        results["metal_daemons"][model_id] = ok_9379
                        if model_id == "body-coder-mlx":
                            results["metal_daemons"]["voicefi-coder-mlx"] = ok_9379
                except Exception:
                    results["metal_daemons"][model_id] = False
                    if model_id == "body-coder-mlx":
                        results["metal_daemons"]["voicefi-coder-mlx"] = False

            if not warm_ollama:
                results["ollama"] = {"skipped": True, "reason": "opt_in_required"}
                return results

            try:
                base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
                req_tags = urllib_mod.request.Request(f"{base_url}/api/tags")
                with urllib_mod.request.urlopen(req_tags, timeout=1.0) as resp:
                    if resp.status == 200:
                        tags_data = json.loads(resp.read().decode())
                        installed = [
                            m.get("name", "")
                            for m in tags_data.get("models", [])
                            if "embed" not in m.get("name", "").lower()
                        ]
                        target_model = None
                        for pref in ("body-coder:1.5b", "voicefi-coder:1.5b", "qwen2.5-coder:1.5b", "gemma2:2b"):
                            if pref in installed:
                                target_model = pref
                                break
                        if not target_model:
                            results["ollama"] = {"skipped": True, "reason": "no_wbc_scout_model_installed"}
                        else:
                            ping_payload: dict[str, Any] = {"model": target_model, "messages": []}
                            env_keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE", "").strip()
                            if env_keep_alive:
                                ping_payload["keep_alive"] = env_keep_alive
                            ping_req = urllib_mod.request.Request(
                                f"{base_url}/api/chat",
                                data=json.dumps(ping_payload).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            with urllib_mod.request.urlopen(ping_req, timeout=5.0) as ping_resp:
                                results["ollama"]["pinned_model"] = target_model
                                results["ollama"]["status"] = ping_resp.status == 200
            except Exception as e:
                results["ollama"]["error"] = str(e)

            return results

        if background:
            if not _PREWARM_LOCK.acquire(blocking=False):
                return {"prewarmed": False, "mode": "background", "reason": "already_running"}

            def _bg_prewarm() -> None:
                try:
                    _do_prewarm()
                finally:
                    _PREWARM_LOCK.release()

            t = threading.Thread(target=_bg_prewarm, name="scout-prewarm", daemon=True)
            t.start()
            return {"prewarmed": True, "mode": "background"}
        with _PREWARM_LOCK:
            return _do_prewarm()

    async def _dispatch_llm_backends(
        self,
        *,
        prompt: str,
        raw_content: str,
        target_path: str,
        query: str,
        selected_content: str,
        selected_markers: list[str],
        raw_input_tokens: int,
        input_tokens: int,
        target_suffix: str,
        resolved_budget: str,
        resolved_max_chars: int,
        max_tokens: int | None,
        read_latency_ms: float,
        start_time: float,
    ) -> ScoutResult:
        _prose_log_flag = self._is_prose_or_log_target(raw_content or selected_content, target_path)
        _ctx_tok = _SCOUT_PROSE_LOG_CTX.set(_prose_log_flag)
        try:
            metal_params = inspect.signature(self._query_local_metal_daemons).parameters
            accepts_budget_kw = (
                ("budget" in metal_params and "max_tokens" in metal_params)
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in metal_params.values())
            )
        except (TypeError, ValueError):
            accepts_budget_kw = False
        try:
            if accepts_budget_kw:
                metal_model, metal_findings = self._query_local_metal_daemons(
                    prompt, self.DEFAULT_SCOUT_INSTRUCTIONS,
                    budget=resolved_budget, max_tokens=max_tokens,
                )
            else:
                metal_model, metal_findings = self._query_local_metal_daemons(
                    prompt, self.DEFAULT_SCOUT_INSTRUCTIONS
                )
        finally:
            _SCOUT_PROSE_LOG_CTX.reset(_ctx_tok)

        if metal_findings:
            from .grounding import sanitize_and_ground_scout_output

            grounded_findings = sanitize_and_ground_scout_output(
                metal_findings,
                raw_content=raw_content,
                target_path=target_path,
                query=query,
                resolved_budget=resolved_budget,
                resolved_max_chars=resolved_max_chars,
                symbol_index=getattr(self, "symbol_index", None),
            )
            return make_savings_result(
                target=target_path, query=query, findings=grounded_findings,
                input_tokens=input_tokens, start_time=start_time,
                model_name=f"metal/{metal_model}", is_local=True,
                read_latency_ms=read_latency_ms, ingress_mode="unified_ram",
                duration_ndigits=2,
            )

        if not wbc_bool_env("WBC_SCOUT_FORCE_OLLAMA") and (
            raw_input_tokens <= 600 or target_suffix in _STRUCTURED_CODE_EXTS
        ):
            return self._build_ast_airlock_result(
                raw_content=raw_content, target_path=target_path, query=query,
                selected_content=selected_content, selected_markers=selected_markers,
                input_tokens=input_tokens, resolved_budget=resolved_budget,
                resolved_max_chars=resolved_max_chars, read_latency_ms=read_latency_ms,
                start_time=start_time,
            )

        ollama_model, ollama_findings = self._query_ollama(prompt, self.DEFAULT_SCOUT_INSTRUCTIONS)
        if ollama_findings:
            from .grounding import sanitize_and_ground_scout_output

            grounded_ollama = sanitize_and_ground_scout_output(
                ollama_findings,
                raw_content=raw_content,
                target_path=target_path,
                query=query,
                resolved_budget=resolved_budget,
                resolved_max_chars=resolved_max_chars,
                symbol_index=getattr(self, "symbol_index", None),
            )
            return make_savings_result(
                target=target_path, query=query, findings=grounded_ollama,
                input_tokens=input_tokens, start_time=start_time,
                model_name=f"ollama/{ollama_model}", is_local=True,
                read_latency_ms=read_latency_ms, ingress_mode="unified_ram",
                duration_ndigits=2,
            )

        if self.engine.is_installed and self.engine.model_exists:
            try:
                from .grounding import sanitize_and_ground_scout_output

                findings = await self.engine.chat_text(
                    prompt=prompt, system_instructions=self.DEFAULT_SCOUT_INSTRUCTIONS, tools=[],
                )
                grounded_local = sanitize_and_ground_scout_output(
                    findings,
                    raw_content=raw_content,
                    target_path=target_path,
                    query=query,
                    resolved_budget=resolved_budget,
                    resolved_max_chars=resolved_max_chars,
                    symbol_index=getattr(self, "symbol_index", None),
                )
                return make_savings_result(
                    target=target_path, query=query, findings=grounded_local,
                    input_tokens=input_tokens, start_time=start_time,
                    model_name=self.engine.model_name, is_local=True,
                    read_latency_ms=read_latency_ms, ingress_mode="unified_ram",
                    duration_ndigits=2,
                )
            except Exception as e:
                logger.warning(f"Local scout execution error: {e}. Falling back to heuristic extraction.")

        simulated_findings = self._heuristic_extract(
            raw_content, target_path, query,
            max_chars=resolved_max_chars, budget=resolved_budget,
        )
        note = ""
        if not self.engine.model_exists:
            note = f"\n(Heuristic mode: model weights not found at {self.engine.model_path})"
        return make_savings_result(
            target=target_path, query=query, findings=simulated_findings + note,
            input_tokens=input_tokens, start_time=start_time,
            model_name=f"{self.engine.model_name} [heuristic]", is_local=False,
            read_latency_ms=read_latency_ms, ingress_mode="unified_ram",
            duration_ndigits=3,
        )


def prewarm_scout(
    background: bool = True,
    *,
    warm_ollama: bool | None = None,
) -> dict[str, Any]:
    """Module-level helper to trigger non-blocking scout prewarm. # [direct-edit]"""
    from .engine import ReconScout

    scout_cls = _pkg_attr("ReconScout", ReconScout)
    return scout_cls().prewarm(background=background, warm_ollama=warm_ollama)
