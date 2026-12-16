"""
SpinalReflexGate: Clean-Room Online Teacher-Distillation Gate for Whole Body Compute.

In plain English:
  When an AI agent inspects a large file or long shell output, Whole Body Compute can
  either return a cheap short summary/compaction or hand over the exact raw code/logs.
  `SpinalReflexGate` is a tiny local "muscle-memory" model that watches what the agent
  actually does next - if it immediately re-reads the raw file or re-runs a command with
  `-vv`, the gate learns to skip the summary and deliver exact detail right away next
  time. It checks 8 fast clues (file size, symbol count, exact symbol mention, recent
  edits, test/log type, RAM/thermal pressure, turn depth) in <0.5ms, stays silent until
  it proves >=95% accuracy, and never touches security rules.

Architectural guarantees:
1. Pure NumPy + stdlib SQLite WAL (~3 KB weights per gate, <0.05 ms inference).
2. Hybrid representation: normalized 768-d EmbeddingGemma 2 / Apple ANE / hash vector
   (namespaced by backend) + 8 structural scalars populated in <0.5ms.
3. Prior-anchored regularization (global baseline -> repo-scoped adaptation) so new
   repos start warm without catastrophic forgetting.
4. 3-state safety lifecycle: SHADOW -> GRADUATED (>=95% 5-fold CV) -> TRIPPED
   (3-strike consecutive-miss circuit breaker + 5% canary audit).
5. Constitutional Firewall: strictly forbidden for security gates (SecGate,
   secret redaction, APFS CoW, destructive shell guards).
"""

from __future__ import annotations

import importlib
from typing import Any

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "whole_body_compute.local.reflex_gate.models": (
        "DEFAULT_EMBED_DIM", "FORBIDDEN_SECURITY_GATE_TOKENS", "FOVEAL_HANDS_CHAIN_EVENT_TYPES",
        "GateMetrics", "NUM_STRUCTURAL_FEATURES", "REFLEX_GATE_LEDGER_ATTRIBUTION",
        "REGISTERED_REFLEX_GATES", "ReflexDecision", "SOFT_GATE_CV_THRESHOLDS",
        "SQLITE_BUSY_TIMEOUT_MS", "STATE_GRADUATED", "STATE_SHADOW", "STATE_TRIPPED",
        "STDOUT_SHADOW_AUDIT_INTERVAL", "SURGICAL_POST_SCOUT_MAX_LINES", "StructuralSignals",
        "TOTAL_FEATURE_DIM", "_AIRLOCK_BLOB_CMD_RE", "_EPHEMERAL_PATH_PREFIXES",
        "_LazyNumpy", "_MAX_LOCK_RETRIES", "_NUMPY_LOAD_LOCK", "_REFLEX_SHADOW_DEFAULTS",
        "_REFLEX_SHADOW_TASK_MAP", "_STRIP_SHELL_FLAGS_TOKENS", "_TEST_REPO_KEY_RE",
        "_VERBOSE_FLAG_RE", "_assert_non_security_gate", "_ensure_numpy_site_packages",
        "_is_ephemeral_repo_key", "_resolve_repo_key_for_dir", "_scalar_sigmoid", "_sigmoid",
        "build_hybrid_features", "extract_airlock_blob_id", "get_reflex_gate_ledger_attribution",
        "has_verbose_shell_flags", "logger", "normalize_shell_command_signature", "np",
        "resolve_repo_key",
    ),
    "whole_body_compute.local.reflex_gate.ml_fitting": (
        "SpinalReflexGateRetrainMixin", "_fit_prior_anchored_logistic", "_stratified_kfold_cv",
        "_unpack_sample_rows", "compute_model_fit", "effective_cv_threshold",
    ),
    "whole_body_compute.local.reflex_gate.gate_storage": ("SpinalReflexGateStorageMixin",),
    "whole_body_compute.local.reflex_gate.gate_observe": ("SpinalReflexGateObserveMixin",),
    "whole_body_compute.local.reflex_gate.gate_core": (
        "SpinalReflexGate", "_DEFAULT_GATE_LOCK", "_DEFAULT_REFLEX_GATE",
        "get_default_reflex_gate", "record_shadow_evaluation_async",
    ),
    "whole_body_compute.local.reflex_gate.features": (
        "_DEFAULT_EMBED_ENGINE", "_EMBED_ENGINE_LOCK", "_EMBED_THREAD_LOCAL",
        "_FAST_IDENT_RE", "_FAST_QUERY_TOKEN_RE", "_GENERIC_SYMBOL_STOPWORDS",
        "_SESSION_STATE_CACHE", "_SESSION_STATE_CACHE_LOCK", "_SYMBOL_SCAN_CACHE",
        "_SYMBOL_SCAN_CACHE_LOCK", "_TEST_OR_LOG_SUFFIXES", "_cached_realpath",
        "_check_recently_edited_in_session", "_get_shared_embed_engine",
        "_load_cached_session_state", "_mirror_bounce_outcomes_to_shadow_ledger",
        "_resolve_session_state_entry", "build_structural_signals",
        "embed_for_reflex_gate", "embed_for_reflex_gate_with_backend",
        "fast_extract_symbol_names", "get_last_embed_backend", "scope_gate_id_for_backend",
    ),
    "whole_body_compute.local.reflex_gate.idle_shadow": (
        "_IDLE_EDIT_MAX_CHANGED_LINES", "_IDLE_EDIT_SHADOW_LOCK", "_IDLE_EDIT_SYSTEM_PROMPT",
        "_IDLE_EDIT_THREADS", "_IDLE_EDIT_THREADS_LOCK", "_PORT_9379_HEALTH_CACHE",
        "_PORT_9379_HEALTH_LOCK", "_PORT_9379_HEALTH_TTL_SECONDS",
        "_PORT_9379_MAX_SOCKET_TIMEOUT", "_build_idle_edit_prompt_and_window",
        "_check_thermal_normal_for_shadow", "_estimate_changed_lines",
        "_is_port_9379_available", "_port_health_cache_path",
        "_record_idle_edit_shadow_ledger", "clear_port_9379_health_cache",
        "dispatch_idle_edit_shadow_eval", "flush_idle_edit_shadow_threads",
        "run_idle_edit_shadow_eval",
    ),
    "whole_body_compute.local.reflex_gate.policy_guards": (
        "_QA_LOOP_CMD_RE", "build_context_snowball_features",
        "evaluate_context_snowball_guard", "evaluate_local_edit_test_promotion_gate",
        "evaluate_monolith_read_recon_gate", "format_reflex_gate_status_lines",
        "get_reflex_gate_status_summary", "record_context_snowball_outcome",
        "record_foveal_hands_chain_observation",
    ),
    "whole_body_compute.local.reflex_gate.bootstrap": (
        "_is_raw_shell_file_dump", "_parse_scout_shell_command",
        "_thermal_str_to_pressure", "bootstrap_reflex_gates_from_logs",
        "build_reflex_stats_report", "format_reflex_stats_table",
    ),
}

_LAZY_ATTR_MAP: dict[str, str] = {
    sym: mod for mod, syms in _MODULE_EXPORTS.items() for sym in syms
}

_STDLIB_LAZY_MODULES = frozenset({
    "ast", "json", "os", "re", "shlex", "socket", "sqlite3", "subprocess", "sys", "threading", "time",
})

__all__ = (
    "DEFAULT_EMBED_DIM",
    "FORBIDDEN_SECURITY_GATE_TOKENS",
    "FOVEAL_HANDS_CHAIN_EVENT_TYPES",
    "NUM_STRUCTURAL_FEATURES",
    "REFLEX_GATE_LEDGER_ATTRIBUTION",
    "REGISTERED_REFLEX_GATES",
    "SOFT_GATE_CV_THRESHOLDS",
    "SQLITE_BUSY_TIMEOUT_MS",
    "STATE_GRADUATED",
    "STATE_SHADOW",
    "STATE_TRIPPED",
    "STDOUT_SHADOW_AUDIT_INTERVAL",
    "SURGICAL_POST_SCOUT_MAX_LINES",
    "TOTAL_FEATURE_DIM",
    "_AIRLOCK_BLOB_CMD_RE",
    "_DEFAULT_EMBED_ENGINE",
    "_DEFAULT_GATE_LOCK",
    "_DEFAULT_REFLEX_GATE",
    "_EMBED_ENGINE_LOCK",
    "_EMBED_THREAD_LOCAL",
    "_EPHEMERAL_PATH_PREFIXES",
    "_FAST_IDENT_RE",
    "_FAST_QUERY_TOKEN_RE",
    "_GENERIC_SYMBOL_STOPWORDS",
    "_IDLE_EDIT_MAX_CHANGED_LINES",
    "_IDLE_EDIT_SHADOW_LOCK",
    "_IDLE_EDIT_SYSTEM_PROMPT",
    "_IDLE_EDIT_THREADS",
    "_IDLE_EDIT_THREADS_LOCK",
    "_MAX_LOCK_RETRIES",
    "_NUMPY_LOAD_LOCK",
    "_PORT_9379_HEALTH_CACHE",
    "_PORT_9379_HEALTH_LOCK",
    "_PORT_9379_HEALTH_TTL_SECONDS",
    "_PORT_9379_MAX_SOCKET_TIMEOUT",
    "_QA_LOOP_CMD_RE",
    "_REFLEX_SHADOW_DEFAULTS",
    "_REFLEX_SHADOW_TASK_MAP",
    "_SESSION_STATE_CACHE",
    "_SESSION_STATE_CACHE_LOCK",
    "_STRIP_SHELL_FLAGS_TOKENS",
    "_SYMBOL_SCAN_CACHE",
    "_SYMBOL_SCAN_CACHE_LOCK",
    "_TEST_OR_LOG_SUFFIXES",
    "_TEST_REPO_KEY_RE",
    "_VERBOSE_FLAG_RE",
    "GateMetrics",
    "ReflexDecision",
    "SpinalReflexGate",
    "StructuralSignals",
    "_LazyNumpy",
    "_assert_non_security_gate",
    "_build_idle_edit_prompt_and_window",
    "_cached_realpath",
    "_check_recently_edited_in_session",
    "_check_thermal_normal_for_shadow",
    "_ensure_numpy_site_packages",
    "_estimate_changed_lines",
    "_fit_prior_anchored_logistic",
    "_get_shared_embed_engine",
    "_is_ephemeral_repo_key",
    "_is_port_9379_available",
    "_is_raw_shell_file_dump",
    "_load_cached_session_state",
    "_mirror_bounce_outcomes_to_shadow_ledger",
    "_parse_scout_shell_command",
    "_port_health_cache_path",
    "_record_idle_edit_shadow_ledger",
    "_resolve_repo_key_for_dir",
    "_resolve_session_state_entry",
    "_scalar_sigmoid",
    "_sigmoid",
    "_stratified_kfold_cv",
    "_thermal_str_to_pressure",
    "_unpack_sample_rows",
    "bootstrap_reflex_gates_from_logs",
    "build_context_snowball_features",
    "build_hybrid_features",
    "build_reflex_stats_report",
    "build_structural_signals",
    "clear_port_9379_health_cache",
    "dispatch_idle_edit_shadow_eval",
    "embed_for_reflex_gate",
    "embed_for_reflex_gate_with_backend",
    "evaluate_context_snowball_guard",
    "evaluate_local_edit_test_promotion_gate",
    "evaluate_monolith_read_recon_gate",
    "extract_airlock_blob_id",
    "fast_extract_symbol_names",
    "flush_idle_edit_shadow_threads",
    "format_reflex_gate_status_lines",
    "format_reflex_stats_table",
    "get_default_reflex_gate",
    "get_last_embed_backend",
    "get_reflex_gate_ledger_attribution",
    "get_reflex_gate_status_summary",
    "has_verbose_shell_flags",
    "logger",
    "normalize_shell_command_signature",
    "np",
    "record_context_snowball_outcome",
    "record_foveal_hands_chain_observation",
    "record_shadow_evaluation_async",
    "resolve_repo_key",
    "run_idle_edit_shadow_eval",
    "scope_gate_id_for_backend",
)


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_ATTR_MAP.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name == "Path":
        from pathlib import Path

        globals()[name] = Path
        return Path
    if name == "get_wbc_data_dir":
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        globals()[name] = get_wbc_data_dir
        return get_wbc_data_dir
    if name == "urllib":
        importlib.import_module("urllib.error")
        importlib.import_module("urllib.request")
        val = importlib.import_module("urllib")
        globals()[name] = val
        return val
    if name in _STDLIB_LAZY_MODULES:
        val = importlib.import_module(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_ATTR_MAP))
