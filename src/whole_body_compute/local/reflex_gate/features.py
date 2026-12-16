# ruff: noqa: BLE001, RUF046, S110
"""Fast structural signal extraction, hybrid embeddings, and bounce shadow ledger mirroring."""

from __future__ import annotations

import functools
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_int_env,
    wbc_path_env,
    wbc_str_env,
)

from .models import (
    _REFLEX_SHADOW_DEFAULTS,
    _REFLEX_SHADOW_TASK_MAP,
    DEFAULT_EMBED_DIM,
    NUM_STRUCTURAL_FEATURES,
    StructuralSignals,
    _assert_non_security_gate,
    _facade_attr,
    _facade_wbc_data_dir,
    build_hybrid_features,
    np,
)

_FAST_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FAST_QUERY_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_GENERIC_SYMBOL_STOPWORDS = frozenset(
    {
        "__init__",
        "__repr__",
        "__str__",
        "__eq__",
        "__enter__",
        "__exit__",
        "main",
        "run",
        "get",
        "set",
        "read",
        "write",
        "close",
        "open",
        "to_dict",
        "from_dict",
        "test",
        "setup",
        "teardown",
    }
)
_TEST_OR_LOG_SUFFIXES = frozenset({".log", ".err", ".out", ".trace", ".jsonl"})
_SESSION_STATE_CACHE_LOCK = threading.Lock()
_SESSION_STATE_CACHE: dict[str, tuple[float, dict]] = {}
_SYMBOL_SCAN_CACHE_LOCK = threading.Lock()
_SYMBOL_SCAN_CACHE: dict[tuple[str, int, str, str, str], frozenset[str]] = {}
_EMBED_ENGINE_LOCK = threading.Lock()
_DEFAULT_EMBED_ENGINE: object | None = None
_EMBED_THREAD_LOCAL = threading.local()


def get_last_embed_backend() -> str:
    """Return the embedding backend tag recorded by the most recent `embed_for_reflex_gate*` call on this thread."""
    return str(getattr(_EMBED_THREAD_LOCAL, "last_backend", "hash") or "hash")


@functools.lru_cache(maxsize=512)
def _cached_realpath(path_str: str) -> str:
    try:
        return os.path.realpath(path_str)
    except OSError:
        return path_str


def _get_shared_embed_engine():
    global _DEFAULT_EMBED_ENGINE
    facade = sys.modules.get("whole_body_compute.local.reflex_gate")
    if facade is not None and "_DEFAULT_EMBED_ENGINE" in facade.__dict__:
        cur = facade.__dict__["_DEFAULT_EMBED_ENGINE"]
        if cur is not None:
            _DEFAULT_EMBED_ENGINE = cur
            return cur
    if _DEFAULT_EMBED_ENGINE is None or (
        facade is not None and "_DEFAULT_EMBED_ENGINE" in facade.__dict__ and facade.__dict__["_DEFAULT_EMBED_ENGINE"] is None
    ):
        with _EMBED_ENGINE_LOCK:
            if _DEFAULT_EMBED_ENGINE is None or (
                facade is not None and "_DEFAULT_EMBED_ENGINE" in facade.__dict__ and facade.__dict__["_DEFAULT_EMBED_ENGINE"] is None
            ):
                from whole_body_compute.local.embed import EmbeddingEngine

                _DEFAULT_EMBED_ENGINE = EmbeddingEngine()
                if facade is not None:
                    facade.__dict__["_DEFAULT_EMBED_ENGINE"] = _DEFAULT_EMBED_ENGINE
    return _DEFAULT_EMBED_ENGINE


def fast_extract_symbol_names(raw_content: str, suffix: str = "") -> set[str]:
    """
    Extract top-level & member symbol identifiers in <0.25ms using C-accelerated `str.find`
    without full `ast.parse` or tree-sitter allocations on the PreToolUse hot path.
    """
    if not raw_content:
        return set()

    ext = (suffix or "").lower()
    mid = len(raw_content) // 2
    cache_sig = (ext, len(raw_content), raw_content[:64], raw_content[mid : mid + 64], raw_content[-64:])
    with _SYMBOL_SCAN_CACHE_LOCK:
        cached_syms = _SYMBOL_SCAN_CACHE.get(cache_sig)
    if cached_syms is not None:
        return set(cached_syms)

    syms: set[str] = set()
    nl = "\n"

    if ext in (".md", ".markdown"):
        pos = 0
        while True:
            idx = raw_content.find("\n#", pos)
            if idx == -1:
                break
            end_nl = raw_content.find(nl, idx + 1)
            heading = raw_content[idx + 1 : end_nl if end_nl != -1 else len(raw_content)].lstrip("#").strip()
            if heading:
                for tok in _FAST_QUERY_TOKEN_RE.findall(heading[:80]):
                    if len(tok) >= 4:
                        syms.add(tok)
            pos = idx + 2
        if raw_content.startswith("#"):
            end_nl = raw_content.find(nl)
            heading = raw_content[: end_nl if end_nl != -1 else len(raw_content)].lstrip("#").strip()
            if heading:
                for tok in _FAST_QUERY_TOKEN_RE.findall(heading[:80]):
                    if len(tok) >= 4:
                        syms.add(tok)
        with _SYMBOL_SCAN_CACHE_LOCK:
            if len(_SYMBOL_SCAN_CACHE) >= 256:
                _SYMBOL_SCAN_CACHE.clear()
            _SYMBOL_SCAN_CACHE[cache_sig] = frozenset(syms)
        return syms

    if ext in (".py", ".pyi"):
        kws: tuple[str, ...] = ("def ", "class ")
        valid_prefixes: frozenset[str] | None = frozenset({"", "async"})
    elif ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".astro"):
        kws = ("function ", "class ", "interface ", "type ", "const ")
        valid_prefixes = frozenset(
            {"", "export", "export default", "async", "export async", "declare", "export declare"}
        )
    elif ext == ".rs":
        kws = ("fn ", "struct ", "enum ", "trait ", "impl ")
        valid_prefixes = frozenset({"", "pub", "pub(crate)", "pub(super)", "async", "pub async"})
    elif ext == ".go":
        kws = ("func ", "type ")
        valid_prefixes = None
    else:
        kws = ("def ", "class ", "function ", "fn ", "func ", "struct ", "interface ")
        valid_prefixes = None

    for kw in kws:
        pos = 0
        kw_len = len(kw)
        while True:
            idx = raw_content.find(kw, pos)
            if idx == -1:
                break
            line_start = raw_content.rfind(nl, 0, idx) + 1
            prefix = raw_content[line_start:idx].strip()
            if valid_prefixes is None or prefix in valid_prefixes:
                m = _FAST_IDENT_RE.match(raw_content, idx + kw_len)
                if m:
                    syms.add(m.group(0))
            pos = idx + kw_len
    with _SYMBOL_SCAN_CACHE_LOCK:
        if len(_SYMBOL_SCAN_CACHE) >= 256:
            _SYMBOL_SCAN_CACHE.clear()
        _SYMBOL_SCAN_CACHE[cache_sig] = frozenset(syms)
    return syms


def _load_cached_session_state(state_path: Path) -> dict:
    key = str(state_path)
    try:
        st = state_path.stat()
    except OSError:
        return {}
    mtime = st.st_mtime
    with _SESSION_STATE_CACHE_LOCK:
        cached = _SESSION_STATE_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    try:
        parsed = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            parsed = {}
    except Exception:
        parsed = {}
    with _SESSION_STATE_CACHE_LOCK:
        _SESSION_STATE_CACHE[key] = (mtime, parsed)
    return parsed


def _resolve_session_state_entry(
    conv_id: str | None = None,
    streak_file: Path | str | None = None,
) -> dict:
    path_cls = _facade_attr("Path", Path)
    if streak_file is not None:
        sf_path = path_cls(streak_file)
    else:
        env_streak = wbc_path_env("WBC_BBB_STREAK_PATH", expanduser=False)
        if env_streak is not None:
            sf_path = env_streak
        else:
            env_audit = wbc_path_env("WBC_IMMUNE_AUDIT_PATH", expanduser=False)
            if env_audit is not None:
                sf_path = env_audit.parent / "vifi_bbb_streak.json"
            elif os.environ.get("PYTEST_CURRENT_TEST") or wbc_bool_env("WBC_STRICT_TEST_HOOK"):
                sf_path = path_cls("/tmp/vifi_bbb_streak.json")
            else:
                sf_path = _facade_wbc_data_dir() / "bbb_streak_state.json"

    all_state = _load_cached_session_state(sf_path)
    if not all_state:
        return {}

    resolved_conv = (
        conv_id
        or wbc_str_env("WBC_CONVERSATION_ID")
        or os.environ.get("AGY_CONVERSATION_ID")
        or ""
    ).strip()
    if resolved_conv and isinstance(all_state.get(resolved_conv), dict):
        return all_state[resolved_conv]
    if isinstance(all_state.get("local"), dict):
        return all_state["local"]
    for val in all_state.values():
        if isinstance(val, dict) and ("edits" in val or "py_file_edits" in val or "tactile_churn" in val):
            return val
    return {}


def _check_recently_edited_in_session(
    target_path: str,
    c_state: dict,
    recent_mtime_window_sec: float = 900.0,
) -> bool:
    if not target_path:
        return False

    candidates = {target_path}
    real_p = _cached_realpath(target_path)
    if real_p:
        candidates.add(real_p)

    if c_state:
        for map_key in ("edits", "py_file_edits"):
            emap = c_state.get(map_key)
            if isinstance(emap, dict):
                for cand in candidates:
                    if int(emap.get(cand, 0) or 0) > 0:
                        return True
        churn_map = c_state.get("tactile_churn")
        if isinstance(churn_map, dict):
            for cand in candidates:
                entry = churn_map.get(cand)
                if isinstance(entry, dict) and (
                    int(entry.get("same_topology_edits", 0) or 0) > 0
                    or len(entry.get("seen_ast_digests") or []) > 1
                ):
                    return True

    if recent_mtime_window_sec > 0.0 and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            st = os.stat(target_path)
            if (time.time() - st.st_mtime) <= recent_mtime_window_sec:
                return True
        except OSError:
            pass
    return False


def build_structural_signals(
    target_path: str | Path = "",
    raw_content: str = "",
    query_or_hint: str = "",
    *,
    file_lines: int | None = None,
    symbol_names: set[str] | list[str] | tuple[str, ...] | None = None,
    symbol_count: int | None = None,
    is_test_or_log: bool | None = None,
    recently_edited: bool | None = None,
    turn_depth: int | None = None,
    session_state: dict | None = None,
    conv_id: str | None = None,
    streak_file: Path | str | None = None,
    thermal_override: str | None = None,
    supervisor: object | None = None,
) -> StructuralSignals:
    """
    Populate all 8 `StructuralSignals` in <0.5ms using zero-subprocess hardware pressure,
    mtime-cached session edit state, and C-accelerated symbol scanning.
    """
    path_cls = _facade_attr("Path", Path)
    t_str = str(target_path or "")
    p = path_cls(t_str) if t_str else path_cls()
    suffix = p.suffix.lower()
    name_low = p.name.lower()

    # 1. file_lines
    resolved_lines = (
        int(file_lines)
        if file_lines is not None
        else (max(1, raw_content.count("\n") + 1) if raw_content else 0)
    )

    # 2 & 3. symbol_count & exact_symbol_mention
    extract_fn = _facade_attr("fast_extract_symbol_names", fast_extract_symbol_names)
    if symbol_names is not None:
        syms_set = set(symbol_names)
    elif raw_content:
        syms_set = extract_fn(raw_content, suffix=suffix)
    else:
        syms_set = set()

    resolved_sym_count = int(symbol_count) if symbol_count is not None else len(syms_set)

    exact_mention = False
    if query_or_hint and syms_set:
        q_tokens = set(_FAST_QUERY_TOKEN_RE.findall(query_or_hint))
        matched = (syms_set & q_tokens) - _GENERIC_SYMBOL_STOPWORDS
        if matched:
            exact_mention = True
        else:
            q_low = {t.lower() for t in q_tokens if len(t) >= 5}
            for s in syms_set:
                if len(s) >= 5 and s.lower() not in _GENERIC_SYMBOL_STOPWORDS and s.lower() in q_low:
                    exact_mention = True
                    break

    # 4 & 8. session_state -> recently_edited & turn_depth
    resolve_sess_fn = _facade_attr("_resolve_session_state_entry", _resolve_session_state_entry)
    check_edited_fn = _facade_attr("_check_recently_edited_in_session", _check_recently_edited_in_session)
    c_state = (
        session_state
        if session_state is not None
        else resolve_sess_fn(conv_id=conv_id, streak_file=streak_file)
    )

    if recently_edited is not None:
        resolved_edited = bool(recently_edited)
    else:
        resolved_edited = check_edited_fn(
            t_str,
            c_state,
            recent_mtime_window_sec=0.0 if session_state is not None else 900.0,
        )

    if turn_depth is not None:
        resolved_turn_depth = max(0, int(turn_depth))
    else:
        env_step = os.environ.get("WBC_STEP_IDX", "").strip() or os.environ.get("VOICEFI_STEP_IDX", "").strip()
        if env_step:
            resolved_turn_depth = max(0, wbc_int_env("WBC_STEP_IDX", default=0))
        elif c_state:
            reads_map = c_state.get("reads") if isinstance(c_state.get("reads"), dict) else {}
            edits_map = c_state.get("edits") if isinstance(c_state.get("edits"), dict) else {}
            resolved_turn_depth = max(
                int(c_state.get("streak", 0) or 0),
                sum(int(v or 0) for v in reads_map.values()) + sum(int(v or 0) for v in edits_map.values()),
            )
        else:
            resolved_turn_depth = 0

    # 5. is_test_or_log
    if is_test_or_log is not None:
        resolved_test_or_log = bool(is_test_or_log)
    else:
        norm_p = t_str.replace("\\", "/").lower()
        resolved_test_or_log = bool(
            suffix in _TEST_OR_LOG_SUFFIXES
            or name_low.startswith("test_")
            or name_low.endswith(("_test.py", ".test.ts", ".test.tsx", ".spec.ts", ".spec.js"))
            or "/tests/" in norm_p
            or "/logs/" in norm_p
            or norm_p.startswith(("tests/", "logs/"))
            or "/receipts/" in norm_p
            or ("Traceback (most recent call last):" in raw_content[:2048] if raw_content else False)
        )

    # 6 & 7. ram_pressure & thermal_pressure from ThermalSupervisor (<0.05ms)
    try:
        from whole_body_compute.local.supervisor import default_supervisor

        sup = supervisor or default_supervisor
        ram_p, therm_p = sup.get_fast_pressures(thermal_override=thermal_override)
    except Exception:
        ram_p, therm_p = 0.0, 0.0

    return StructuralSignals(
        file_lines=resolved_lines,
        symbol_count=resolved_sym_count,
        exact_symbol_mention=exact_mention,
        recently_edited=resolved_edited,
        is_test_or_log=resolved_test_or_log,
        ram_pressure=ram_p,
        thermal_pressure=therm_p,
        turn_depth=resolved_turn_depth,
    )


def embed_for_reflex_gate_with_backend(
    text: str,
    signals: StructuralSignals | None = None,
    *,
    prefer_semantic: bool | None = None,
    engine: object | None = None,
) -> tuple[np.ndarray, str]:
    """
    Generate `(776-d hybrid feature vector, backend_tag)` where `backend_tag` is one of
    `"litert_gemma2"`, `"mlx_uds"`, `"apple_ane"`, or `"hash"`.
    """
    from whole_body_compute.local.embed import DEFAULT_MLX_UDS_PATH
    from whole_body_compute.redaction import redact_secrets

    get_eng_fn = _facade_attr("_get_shared_embed_engine", _get_shared_embed_engine)
    build_fn = _facade_attr("build_hybrid_features", build_hybrid_features)
    eng = engine if engine is not None else get_eng_fn()
    if not text or not text.strip():
        _EMBED_THREAD_LOCAL.last_backend = "hash"
        return (
            build_fn(np.zeros(DEFAULT_EMBED_DIM, dtype=np.float32), signals=signals),
            "hash",
        )

    safe_text = redact_secrets(text.strip())
    use_semantic = (
        prefer_semantic
        if prefer_semantic is not None
        else (not bool(os.environ.get("PYTEST_CURRENT_TEST")))
    )

    vec: np.ndarray | None = None
    backend = "hash"
    if use_semantic:
        # 1. Warm in-process LiteRT EmbeddingGemma 2 runner
        litert_runner = getattr(eng, "_litert_runner", None)
        if litert_runner is not None:
            try:
                raw_v = litert_runner.embed(f"task: search target | {safe_text}")
                arr = np.asarray(raw_v, dtype=np.float32).ravel()
                if arr.shape[0] == DEFAULT_EMBED_DIM:
                    vec = arr
                    backend = "litert_gemma2"
            except Exception:
                vec = None

        # 2. Warm MLX Unix Domain Socket (sub-ms IPC, never blocks on cold TCP timeouts)
        uds_path = getattr(eng, "uds_path", DEFAULT_MLX_UDS_PATH)
        if vec is None and uds_path and os.path.exists(uds_path):
            try:
                svc_v = eng._embed_via_service(f"task: search target | {safe_text}")
                if svc_v is not None and svc_v.shape[0] == DEFAULT_EMBED_DIM:
                    vec = svc_v
                    backend = "mlx_uds"
            except Exception:
                vec = None

        # 3. Warm Apple Silicon ANE / CoreML NaturalLanguage zero-GPU-contention embedder
        #    (Only called if NLEmbedding is already warm in-process or WBC_ALLOW_COLD_ANE_EMBED=1,
        #     preventing a ~15ms first-call Objective-C framework load inside PreToolUse hooks.)
        if vec is None:
            try:
                from whole_body_compute.local.metal_accel import get_ane_embedder

                ane = get_ane_embedder()
                if (
                    getattr(ane, "_init_done", False)
                    or wbc_bool_env("WBC_ALLOW_COLD_ANE_EMBED")
                    or prefer_semantic is True
                ) and ane.is_available():
                    ane_v = ane.embed(safe_text)
                    if ane_v is not None and ane_v.shape[0] == DEFAULT_EMBED_DIM:
                        vec = ane_v
                        backend = "apple_ane"
            except Exception:
                vec = None

    if vec is None:
        vec = eng._heuristic_embed(safe_text)
        backend = "hash"
    _EMBED_THREAD_LOCAL.last_backend = backend
    return build_fn(vec, signals=signals), backend


def scope_gate_id_for_backend(gate_id: str, backend: str) -> str:
    """
    Namespace `gate_id` by embedding backend (`hash` keeps the canonical un-suffixed name;
    semantic backends like `litert_gemma2`, `mlx_uds`, `apple_ane` isolate their 768-d basis
    so offline hash vectors and semantic vectors never mix in the same logistic regression).
    """
    g_id = _assert_non_security_gate(gate_id)
    b_norm = (backend or "hash").strip().lower()
    if b_norm in ("", "hash"):
        return g_id
    return f"{g_id}@{b_norm}"


def embed_for_reflex_gate(
    text: str,
    signals: StructuralSignals | None = None,
    *,
    prefer_semantic: bool | None = None,
    engine: object | None = None,
) -> np.ndarray:
    """
    Generate a 776-d hybrid feature vector without blocking on cold HTTP/UDS timeouts:
      1. Warm in-process LiteRT `EmbeddingGemma 2` runner (`engine._litert_runner`), if loaded.
      2. Warm MLX Unix Domain Socket (`DEFAULT_MLX_UDS_PATH`), if online.
      3. Warm Apple Silicon ANE / CoreML `NaturalLanguage` sentence embedder (`get_ane_embedder()`), if available.
      4. Fast deterministic lexical multi-hash fallback (`_heuristic_embed`).
    """
    fn = _facade_attr("embed_for_reflex_gate_with_backend", embed_for_reflex_gate_with_backend)
    feat, _ = fn(
        text,
        signals=signals,
        prefer_semantic=prefer_semantic,
        engine=engine,
    )
    return feat


def _mirror_bounce_outcomes_to_shadow_ledger(
    events: list[tuple[str, bool, np.ndarray, str]],
) -> None:
    """Mirror resolved 2-turn SpinalReflexGate bounce outcomes into `shadow_ledger`."""
    if not events or os.environ.get("WBC_ROUTER_SHADOW") != "1":
        return
    try:
        from whole_body_compute.local.shadow_ledger import record_shadow_eval
    except Exception:
        return

    for gate_id, actual_ok, feat, repo_key in events:
        base_gid = str(gate_id).split("@", 1)[0]
        task_type = _REFLEX_SHADOW_TASK_MAP.get(base_gid)
        if not task_type:
            continue
        cfg = _REFLEX_SHADOW_DEFAULTS[task_type]
        raw_tok = int(cfg["default_raw_tokens"])
        try:
            if isinstance(feat, np.ndarray) and feat.shape[0] >= NUM_STRUCTURAL_FEATURES:
                log_lines = float(feat[-NUM_STRUCTURAL_FEATURES])
                if 0.0 < log_lines <= 1.0:
                    est_lines = max(1, int(round(math.expm1(log_lines * 10.0))))
                    raw_tok = max(400, min(32000, est_lines * 10))
        except Exception:
            pass
        digest_tok = min(int(cfg["digest_tokens"]), max(80, raw_tok // 2))
        raw_tok = max(raw_tok, digest_tok + 100)
        bounced = not bool(actual_ok)
        agreed = not bounced
        try:
            record_shadow_eval(
                task_type=task_type,
                engine="spinal_reflex_gate",
                model="spinal-reflex-logistic",
                latency_ms=float(cfg["latency_ms"]),
                valid_guardrail=agreed,
                baseline_used="shadow",
                tokens_saved_est=max(0, raw_tok - digest_tok),
                sla_ms=float(cfg["sla_ms"]),
                agreed=agreed,
                bounced=bounced,
                raw_tool_tokens=raw_tok,
                local_digest_tokens=digest_tok,
                cloud_counterfactual_s=float(cfg["cloud_counterfactual_s"]),
                retry_penalty_s=float(cfg["retry_penalty_s"]),
                shadow_only=False,
                extra={
                    "gate_id": str(gate_id),
                    "repo_key": str(repo_key),
                    "_run_emitted": True,
                },
            )
        except Exception:
            pass
