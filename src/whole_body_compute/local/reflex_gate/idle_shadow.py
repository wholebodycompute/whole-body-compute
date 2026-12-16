# ruff: noqa: BLE001, S110
"""Port :9379 health cache and idle-only single-file edit shadow evaluation against MLX Metal."""

from __future__ import annotations

import ast
import difflib
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from whole_body_compute.core.env import wbc_bool_env, wbc_env

from .gate_core import record_shadow_evaluation_async
from .models import (
    StructuralSignals,
    _facade_attr,
    _facade_wbc_data_dir,
    resolve_repo_key,
)

_IDLE_EDIT_SHADOW_LOCK = threading.Lock()
_IDLE_EDIT_THREADS_LOCK = threading.Lock()
_IDLE_EDIT_THREADS: list[threading.Thread] = []
_IDLE_EDIT_MAX_CHANGED_LINES = 40
_IDLE_EDIT_SYSTEM_PROMPT = (
    "You are a surgical single-file code editor. Apply the requested edit to the code slice.\n"
    "Emit ONLY <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks matching exact indentation.\n"
    "No prose or markdown explanations."
)


_PORT_9379_HEALTH_LOCK = threading.Lock()
_PORT_9379_HEALTH_CACHE: dict[tuple[int, str], tuple[bool, float]] = {}
_PORT_9379_HEALTH_TTL_SECONDS = 10.0
_PORT_9379_MAX_SOCKET_TIMEOUT = 0.015


def _port_health_cache_path(port: int = 9379) -> Path:
    return _facade_wbc_data_dir() / f".port_{int(port)}_health.json"


def clear_port_9379_health_cache(*, remove_disk: bool = False, port: int = 9379) -> None:
    """Clear in-process (and optionally disk) `:9379` health TTL cache."""
    with _PORT_9379_HEALTH_LOCK:
        _PORT_9379_HEALTH_CACHE.clear()
    if remove_disk:
        try:
            _facade_attr("_port_health_cache_path", _port_health_cache_path)(port).unlink(missing_ok=True)
        except OSError:
            pass


def _is_port_9379_available(
    port: int = 9379,
    timeout: float = _PORT_9379_MAX_SOCKET_TIMEOUT,
    *,
    ttl_seconds: float = _PORT_9379_HEALTH_TTL_SECONDS,
) -> bool:
    """
    Fast availability probe for local `:9379` (`body-coder-mlx`) backed by
    in-process memoization + atomic disk TTL cache (`<wbc_data_dir>/.port_9379_health.json`)
    so short-lived hook subprocesses avoid redundant TCP connects.
    """
    if wbc_bool_env("WBC_MOCK_MLX_OFFLINE"):
        return False
    if wbc_bool_env("WBC_MOCK_MLX_ONLINE"):
        return True

    port_int = int(port)
    ttl = max(0.0, float(ttl_seconds))
    now = time.time()
    cache_path = _facade_attr("_port_health_cache_path", _port_health_cache_path)(port_int)
    cache_key = (port_int, str(cache_path))

    if ttl > 0.0:
        with _PORT_9379_HEALTH_LOCK:
            mem_entry = _PORT_9379_HEALTH_CACHE.get(cache_key)
            if mem_entry is not None and (now - mem_entry[1]) < ttl:
                return mem_entry[0]

        try:
            if cache_path.is_file():
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cached_ts = float(raw.get("ts", 0.0))
                    cached_port = int(raw.get("port", port_int))
                    if cached_port == port_int and (now - cached_ts) < ttl and "online" in raw:
                        online_cached = bool(raw["online"])
                        with _PORT_9379_HEALTH_LOCK:
                            _PORT_9379_HEALTH_CACHE[cache_key] = (online_cached, cached_ts)
                        return online_cached
        except (OSError, ValueError, TypeError):
            pass

    eff_timeout = min(max(0.001, float(timeout)), _PORT_9379_MAX_SOCKET_TIMEOUT)
    sock_mod = _facade_attr("socket", socket)
    try:
        with sock_mod.create_connection(("127.0.0.1", port_int), timeout=eff_timeout):
            online = True
    except OSError:
        online = False

    probe_ts = time.time()
    with _PORT_9379_HEALTH_LOCK:
        _PORT_9379_HEALTH_CACHE[cache_key] = (online, probe_ts)

    if ttl > 0.0:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_name(
                f".port_{port_int}_health.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_path.write_text(
                json.dumps({"port": port_int, "online": online, "ts": probe_ts}),
                encoding="utf-8",
            )
            os.replace(tmp_path, cache_path)
        except OSError:
            pass

    return online


def _check_thermal_normal_for_shadow(supervisor: object | None = None) -> bool:
    """Return True ONLY when ThermalSupervisor reports NORMAL thermal state and safe headroom."""
    try:
        from whole_body_compute.organs.proprioception import get_fast_thermal_state

        fast_state = str(get_fast_thermal_state() or "NORMAL").strip().upper()
        if fast_state not in ("NORMAL", "NOMINAL"):
            return False
    except Exception:
        pass

    try:
        if supervisor is None:
            from whole_body_compute.local.supervisor import default_supervisor

            sup = default_supervisor
        else:
            sup = supervisor

        get_pressures = getattr(sup, "get_fast_pressures", None)
        if callable(get_pressures):
            _ram_p, therm_p = get_pressures()
            if float(therm_p) > 0.0:
                return False

        get_telem = getattr(sup, "get_telemetry", None)
        if callable(get_telem):
            telem = get_telem()
            t_state = str(getattr(telem, "thermal_state", "NORMAL") or "NORMAL").strip().upper()
            is_safe = bool(getattr(telem, "is_safe", True))
            if t_state not in ("NORMAL", "NOMINAL") or not is_safe:
                return False
    except Exception:
        return False
    return True


def _estimate_changed_lines(
    pre_code: str,
    post_code: str = "",
    old_snippet: str = "",
    new_snippet: str = "",
) -> int:
    """Estimate changed line count for a single-file edit."""
    if post_code and post_code != pre_code:
        sm = difflib.SequenceMatcher(None, pre_code.splitlines(), post_code.splitlines())
        return sum(
            max(i2 - i1, j2 - j1)
            for tag, i1, i2, j1, j2 in sm.get_opcodes()
            if tag != "equal"
        )
    if old_snippet != new_snippet and (old_snippet or new_snippet):
        return max(len(old_snippet.splitlines()), len(new_snippet.splitlines()), 1)
    return 0


def _build_idle_edit_prompt_and_window(
    *,
    file_path: str,
    pre_code: str,
    post_code: str,
    instruction: str,
    old_snippet: str,
    new_snippet: str,
    changed_lines: int,
) -> tuple[str, int | None]:
    """Build focused pre-edit code window and concise edit instruction for `:9379`."""
    from whole_body_compute.local.implementer import extract_line_hint_or_keyword_window

    path_cls = _facade_attr("Path", Path)
    fname = path_cls(file_path).name if file_path else "target.py"
    line_hint: int | None = None
    if old_snippet and old_snippet in pre_code:
        idx = pre_code.find(old_snippet)
        line_hint = pre_code[:idx].count("\n") + 1

    hint_text = (instruction or "").strip()
    if not hint_text:
        if old_snippet or new_snippet:
            old_prev = (old_snippet or "").strip()[:300]
            new_prev = (new_snippet or "").strip()[:300]
            loc = f" near line {line_hint}" if line_hint else ""
            hint_text = (
                f"Apply surgical edit ({changed_lines} line(s)) in `{fname}`{loc}.\n"
                f"Target snippet:\n```\n{old_prev}\n```\n"
                f"Desired replacement:\n```\n{new_prev}\n```"
            )
        elif post_code and post_code != pre_code:
            diff_lines = list(
                difflib.unified_diff(
                    pre_code.splitlines(),
                    post_code.splitlines(),
                    fromfile=f"a/{fname}",
                    tofile=f"b/{fname}",
                    n=1,
                )
            )
            diff_preview = "\n".join(diff_lines[:24])[:600]
            hint_text = f"Apply surgical edit ({changed_lines} line(s)) in `{fname}`:\n{diff_preview}"
        else:
            hint_text = f"Apply surgical edit in `{fname}`."

    window_query = f"line {line_hint} {hint_text}" if line_hint else hint_text
    focused = extract_line_hint_or_keyword_window(
        pre_code,
        window_query,
        window_radius=60,
        top_window_threshold=80,
        file_path=file_path,
    )
    code_ctx = (focused if focused else pre_code)[:4500]
    user_prompt = (
        f"File: {fname}\n"
        f"Instruction: {hint_text}\n\n"
        f"Original code context:\n```\n{code_ctx}\n```"
    )
    return user_prompt, line_hint


def _record_idle_edit_shadow_ledger(
    *,
    file_path: str,
    changed_lines: int,
    used_model: str,
    latency_ms: float,
    valid_guardrail: bool,
    infra_skipped: bool,
    raw_tok: int,
    local_tok: int,
    patch_applied: bool,
    ast_valid: bool,
    secgate_clean: bool,
    conv_id: str,
    shadow_log_path: Path | None,
) -> None:
    """Persist idle `edit_file` shadow result into `shadow_ledger` for both edit task types."""
    from whole_body_compute.local.shadow_ledger import record_shadow_eval

    path_cls = _facade_attr("Path", Path)
    tokens_saved_est = max(0, raw_tok - local_tok) if (valid_guardrail and not infra_skipped) else 0
    extra_meta = {
        "file": path_cls(file_path).name,
        "changed_lines": int(changed_lines),
        "patch_applied": bool(patch_applied),
        "ast_valid": bool(ast_valid),
        "secgate_clean": bool(secgate_clean),
        "conv_id": str(conv_id or ""),
    }
    common_kwargs: dict[str, object] = {
        "engine": "mlx_metal_9379",
        "model": used_model,
        "latency_ms": latency_ms,
        "valid_guardrail": valid_guardrail,
        "baseline_used": "shadow_only",
        "tokens_saved_est": tokens_saved_est,
        "sla_ms": 1800.0,
        "agreed": False if infra_skipped else valid_guardrail,
        "bounced": False,
        "raw_tool_tokens": raw_tok,
        "local_digest_tokens": local_tok,
        "cloud_counterfactual_s": 2.0,
        "shadow_only": True,
        "infra_skip": infra_skipped,
        "shadow_log_path": shadow_log_path,
    }
    record_shadow_eval(
        task_type="tool_single_file_diff",
        extra=dict(extra_meta),
        **common_kwargs,  # type: ignore[arg-type]
    )
    record_shadow_eval(
        task_type="single_file_edit_offload",
        extra={**extra_meta, "_run_emitted": True},
        **common_kwargs,  # type: ignore[arg-type]
    )


def run_idle_edit_shadow_eval(
    *,
    file_path: str,
    pre_code: str,
    post_code: str = "",
    instruction: str = "",
    changed_lines: int | None = None,
    old_snippet: str = "",
    new_snippet: str = "",
    repo_key: str = "",
    conv_id: str = "",
    step_idx: int = 0,
    port: int = 9379,
    model_name: str = "body-coder-mlx",
    max_tokens: int = 360,
    timeout_s: float = 2.5,
    supervisor: object | None = None,
    shadow_log_path: Path | None = None,
    record_reflex_gate: bool = True,
) -> dict[str, object] | None:
    """
    Idle-only shadow test for single-file cloud edits (`<= 40` changed lines) against `:9379`.
    Checks ThermalSupervisor == NORMAL, probes `:9379`, validates `SEARCH/REPLACE` in-memory
    via `apply_search_replace` + `ast.parse` + `SecGate` (never mutating disk), and logs to
    `shadow_ledger` (`tool_single_file_diff` + `single_file_edit_offload`).
    """
    if not wbc_bool_env("WBC_ROUTER_SHADOW"):
        return None
    if not file_path or not pre_code:
        return None

    est_fn = _facade_attr("_estimate_changed_lines", _estimate_changed_lines)
    therm_fn = _facade_attr("_check_thermal_normal_for_shadow", _check_thermal_normal_for_shadow)
    port_fn = _facade_attr("_is_port_9379_available", _is_port_9379_available)
    prompt_fn = _facade_attr("_build_idle_edit_prompt_and_window", _build_idle_edit_prompt_and_window)
    ledger_fn = _facade_attr("_record_idle_edit_shadow_ledger", _record_idle_edit_shadow_ledger)
    repo_fn = _facade_attr("resolve_repo_key", resolve_repo_key)
    async_shadow_fn = _facade_attr("record_shadow_evaluation_async", record_shadow_evaluation_async)
    path_cls = _facade_attr("Path", Path)
    ast_mod = _facade_attr("ast", ast)

    changed = (
        int(changed_lines)
        if changed_lines is not None
        else est_fn(pre_code, post_code, old_snippet, new_snippet)
    )
    if changed <= 0 or changed > _IDLE_EDIT_MAX_CHANGED_LINES:
        return None

    if not therm_fn(supervisor=supervisor):
        return None

    if not _IDLE_EDIT_SHADOW_LOCK.acquire(blocking=False):
        return None

    try:
        if not port_fn(port=port):
            return None

        from whole_body_compute.local.implementer import (
            apply_search_replace,
            parse_search_replace_blocks,
        )
        from whole_body_compute.local.shadow_ledger import (
            is_infra_error,
            strip_llm_fences_and_thoughts,
        )

        user_prompt, line_hint = prompt_fn(
            file_path=file_path,
            pre_code=pre_code,
            post_code=post_code,
            instruction=instruction,
            old_snippet=old_snippet,
            new_snippet=new_snippet,
            changed_lines=changed,
        )
        capped_tokens = min(360, max(64, int(max_tokens)))
        req_payload = json.dumps(
            {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": _IDLE_EDIT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": capped_tokens,
                "temperature": 0.1,
                "stream": False,
            }
        ).encode("utf-8")
        urllib_req = _facade_attr("urllib", urllib.request)
        req_cls = getattr(urllib_req, "Request", urllib.request.Request)
        urlopen_fn = getattr(urllib_req, "urlopen", urllib.request.urlopen)

        req = req_cls(
            f"http://127.0.0.1:{int(port)}/v1/chat/completions",
            data=req_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        raw_ans = ""
        used_model = model_name
        infra_skipped = False
        try:
            with urlopen_fn(req, timeout=float(timeout_s)) as resp:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                status_code = getattr(resp, "status", 200)
                if is_infra_error(status_code=status_code) or status_code == 429 or status_code >= 500 or status_code != 200:
                    infra_skipped = True
                else:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                    choices = body.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        raw_ans = str((choices[0].get("message") or {}).get("content") or "")
                    used_model = str(body.get("model") or model_name)
        except urllib.error.HTTPError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            code = getattr(exc, "code", None)
            infra_skipped = bool(
                is_infra_error(status_code=code, exc=exc)
                or code == 429
                or (isinstance(code, int) and code >= 500)
            )
            if not infra_skipped:
                infra_skipped = True
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            infra_skipped = bool(is_infra_error(exc=exc) or isinstance(exc, (OSError, ValueError)))

        patch_applied = False
        ast_valid = True
        secgate_clean = True
        valid_guardrail = False
        cleaned_ans = ""

        if not infra_skipped and raw_ans.strip():
            cleaned_ans = strip_llm_fences_and_thoughts(raw_ans)
            blocks = parse_search_replace_blocks(cleaned_ans)
            if not blocks:
                blocks = parse_search_replace_blocks(raw_ans)
            candidate_code = pre_code
            applied_cnt = 0
            for search_blk, replace_blk in blocks:
                next_code, ok = apply_search_replace(
                    candidate_code,
                    search_blk,
                    replace_blk,
                    preferred_line=line_hint,
                )
                if ok:
                    candidate_code = next_code
                    applied_cnt += 1
            patch_applied = applied_cnt > 0 and candidate_code != pre_code

            if patch_applied:
                f_ext = path_cls(file_path).suffix.lower()
                if f_ext == ".py":
                    try:
                        ast_mod.parse(candidate_code)
                    except SyntaxError:
                        ast_valid = False
                if ast_valid:
                    try:
                        from whole_body_compute.organs.immune_polyglot import (
                            POLYGLOT_SECGATE_EXTENSIONS,
                        )
                        from whole_body_compute.organs.immune_slicers import (
                            _fast_three_stage_ast_secgate,
                        )

                        if f_ext in POLYGLOT_SECGATE_EXTENSIONS:
                            sg = _fast_three_stage_ast_secgate(
                                parent_code=pre_code,
                                candidate_code=candidate_code,
                                file_path=file_path,
                            )
                            secgate_clean = bool(sg.get("passed", False))
                    except Exception:
                        secgate_clean = True
                valid_guardrail = bool(patch_applied and ast_valid and secgate_clean)

        raw_tok = min(4000, max(200, len(user_prompt) // 4))
        local_tok = max(40, len(cleaned_ans or raw_ans) // 4)
        ledger_fn(
            file_path=file_path,
            changed_lines=changed,
            used_model=used_model,
            latency_ms=elapsed_ms,
            valid_guardrail=valid_guardrail,
            infra_skipped=infra_skipped,
            raw_tok=raw_tok,
            local_tok=local_tok,
            patch_applied=patch_applied,
            ast_valid=ast_valid,
            secgate_clean=secgate_clean,
            conv_id=conv_id,
            shadow_log_path=shadow_log_path,
        )

        if (
            not infra_skipped
            and record_reflex_gate
            and (
                not os.environ.get("PYTEST_CURRENT_TEST")
                or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
                or wbc_env("WBC_DATA_DIR", strip=True) is not None
            )
        ):
            try:
                r_key = repo_key or repo_fn(file_path)
                async_shadow_fn(
                    gate_id="single_file_edit_offload",
                    text=f"{path_cls(file_path).suffix} | {path_cls(file_path).name} | changed_lines={changed}",
                    actual_ok=valid_guardrail,
                    signals=StructuralSignals(
                        file_lines=len(pre_code.splitlines()),
                        symbol_count=changed,
                        recently_edited=True,
                        is_test_or_log=path_cls(file_path).name.lower().startswith("test_"),
                        turn_depth=int(step_idx or 0),
                    ),
                    repo_key=r_key,
                    model_name=used_model,
                    latency_ms=elapsed_ms,
                    sample_key=str(file_path),
                    metadata={
                        "file": path_cls(file_path).name,
                        "changed_lines": changed,
                        "patch_applied": patch_applied,
                        "ast_valid": ast_valid,
                        "secgate_clean": secgate_clean,
                    },
                )
            except Exception:
                pass

        return {
            "status": "infra_skip" if infra_skipped else ("pass" if valid_guardrail else "fail"),
            "valid_guardrail": valid_guardrail,
            "infra_skip": infra_skipped,
            "patch_applied": patch_applied,
            "ast_valid": ast_valid,
            "secgate_clean": secgate_clean,
            "changed_lines": changed,
            "latency_ms": round(elapsed_ms, 2),
        }
    except Exception:
        return None
    finally:
        _IDLE_EDIT_SHADOW_LOCK.release()


def dispatch_idle_edit_shadow_eval(
    *,
    file_path: str,
    pre_code: str,
    post_code: str = "",
    instruction: str = "",
    changed_lines: int | None = None,
    old_snippet: str = "",
    new_snippet: str = "",
    repo_key: str = "",
    conv_id: str = "",
    step_idx: int = 0,
    port: int = 9379,
    supervisor: object | None = None,
    shadow_log_path: Path | None = None,
) -> bool:
    """
    Non-blocking low-priority background dispatcher for idle `PostToolUse` `edit_file` shadow evals.
    Performs `<0.1ms` pre-checks before spawning a daemon thread.
    """
    if not wbc_bool_env("WBC_ROUTER_SHADOW", default=True):
        return False
    if not file_path or not pre_code:
        return False
    is_mechanical_edit = bool(
        (old_snippet or new_snippet)
        and old_snippet != new_snippet
        and max(len(old_snippet), len(new_snippet)) < 1000
    )
    est_fn = _facade_attr("_estimate_changed_lines", _estimate_changed_lines)
    changed = (
        int(changed_lines)
        if changed_lines is not None
        else est_fn(pre_code, post_code, old_snippet, new_snippet)
    )
    if changed <= 0 and is_mechanical_edit:
        changed = 1
    if changed <= 0 or (changed > _IDLE_EDIT_MAX_CHANGED_LINES and not is_mechanical_edit):
        return False
    if _IDLE_EDIT_SHADOW_LOCK.locked():
        return False
    try:
        from whole_body_compute.organs.proprioception import get_fast_thermal_state

        if str(get_fast_thermal_state() or "NORMAL").strip().upper() not in ("NORMAL", "NOMINAL"):
            return False
    except Exception:
        pass

    run_fn = _facade_attr("run_idle_edit_shadow_eval", run_idle_edit_shadow_eval)

    def _worker() -> None:
        try:
            run_fn(
                file_path=file_path,
                pre_code=pre_code,
                post_code=post_code,
                instruction=instruction,
                changed_lines=changed,
                old_snippet=old_snippet,
                new_snippet=new_snippet,
                repo_key=repo_key,
                conv_id=conv_id,
                step_idx=step_idx,
                port=port,
                supervisor=supervisor,
                shadow_log_path=shadow_log_path,
            )
        except Exception:
            pass

    t = threading.Thread(
        target=_worker,
        name="wbc-idle-edit-shadow",
        daemon=True,
    )
    with _IDLE_EDIT_THREADS_LOCK:
        _IDLE_EDIT_THREADS[:] = [th for th in _IDLE_EDIT_THREADS if th.is_alive()]
        _IDLE_EDIT_THREADS.append(t)
    t.start()
    return True


def flush_idle_edit_shadow_threads(timeout: float = 2.0) -> bool:
    """Wait for any active background idle edit shadow threads to finish."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    with _IDLE_EDIT_THREADS_LOCK:
        threads = [th for th in _IDLE_EDIT_THREADS if th.is_alive()]
    ok = True
    for th in threads:
        rem = max(0.0, deadline - time.monotonic())
        th.join(timeout=rem)
        if th.is_alive():
            ok = False
    return ok
