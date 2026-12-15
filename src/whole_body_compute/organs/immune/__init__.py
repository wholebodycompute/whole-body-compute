"""Organ 05 Blood-Brain Barrier facade package with zero-overhead PEP 562 lazy attribute loading."""

from __future__ import annotations

import os
import sys

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    ".state": (
        "_PACKAGE_ROOT_NAME", "_facade_mod", "WRITE_EDIT_TOOL_NAMES",
        "_ALL_PATH_ALIAS_KEYS", "_CC_PATH_ALIAS_KEYS", "_HERMES_HOOK_EVENTS",
        "_MLX_PORT_HEALTH_CACHE", "_MLX_PORT_HEALTH_LOCK",
        "_MLX_PORT_HEALTH_TTL_SECONDS", "_MLX_PORT_MAX_TIMEOUT",
        "_REALPATH_DIR_CACHE", "_REALPATH_DIR_CACHE_LOCK", "_MAX_REALPATH_DIR_CACHE",
        "_STREAK_JSON_MEM_CACHE", "_STREAK_JSON_MEM_CACHE_LOCK", "_STREAK_KNOWN_DIRS",
        "_MAX_TRACKED_CONVS_IN_STREAK", "_MAX_TACTILE_CONVS_IN_STREAK",
        "_TACTILE_SNAP_CACHE", "_TACTILE_SNAP_CACHE_LOCK", "_MAX_TACTILE_SNAP_CACHE",
        "_PRE_STATE_MEM_CACHE", "_PRE_STATE_MEM_CACHE_LOCK", "_MAX_PRE_STATE_MEM_CACHE",
        "_FILE_LINE_COUNT_CACHE", "_FILE_LINE_COUNT_CACHE_LOCK", "_MAX_FILE_LINE_COUNT_CACHE",
        "_BENCH_POLL_STATE", "_POST_STREAK_RMW_LOCK", "_POST_SHELL_EXIT_CODE_RE",
        "_SENSITIVE_READ_BASENAMES", "_SENSITIVE_READ_EXEMPT_NAMES", "_SENSITIVE_READ_EXTENSIONS",
        "_proprio_detect_host_harness", "_scrub_audit_text", "_write_secure_run_json",
        "detect_host_harness", "_is_legacy_strict_test", "_is_mlx_implementer_online",
        "_extract_post_shell_exit_code", "_is_sensitive_credential_path",
        "_inspect_and_heal_sql_query", "_read_tail_lines",
        "_compute_exploratory_streak", "_get_wbc_run_dir", "_get_preinv_queue_dir",
    ),
    ".telemetry_db": (
        "_SUBAGENT_LINEAGE_BRAIN_RE", "_SUBAGENT_LINEAGE_CONV_RE",
        "_fast_upsert_session_context_telemetry", "_resolve_lightweight_dot_db_path",
        "_fast_record_reflex_gate_ledger_hit", "_fast_resolve_pending_memory_recalls",
        "_is_subagent_conversation", "_get_subagent_lineage_path",
        "_record_subagent_lineage", "_extract_child_conv_ids_from_tool_resp",
        "_resolve_parent_conv_id",
    ),
    ".streak_state": (
        "_FAST_SKIP_NON_CODE_EXTENSIONS", "_GREENFIELD_WRITE_FAST_SKIP_CHARS",
        "_FIX_LOOP_FAMILY_RE", "_FIX_LOOP_FLAGS_WITH_VAL",
        "_get_bbb_streak_file", "_get_fast_bbb_state_file",
        "_read_fast_bbb_daily_count", "_write_fast_bbb_daily_count",
        "_fast_resolve_path_and_lstat", "_load_streak_state_dict",
        "_save_streak_state_dict", "_compute_daily_sig", "_get_daily_immune_state",
        "_record_daily_immune_metric", "_warm_silicon_scout_steer",
        "_is_fast_skip_edit_offload", "_record_qa_failure_in_streak",
        "_normalize_fix_loop_target", "_update_fix_loop_failure_streak",
        "_reset_turn_ephemeral_streak_state",
    ),
    ".churn_retry": (
        "_render_pyi_skeleton_fallback", "_canonical_file_key",
        "_extract_compact_ast_invariants", "_build_compact_scroll_ast_digest",
        "_update_bbb_streak_and_file_counts", "_build_retry_churn_ast_assistance",
    ),
    ".tactile_churn": (
        "_update_tactile_churn_on_pre", "_reconcile_tactile_churn_on_post",
    ),
    ".airlock": (
        "_AUTH_CONSOLE_RULES", "_FOVEAL_STOPWORDS", "_NON_PY_DEF_RE",
        "_SHARED_ORIGIN_HOSTS", "_URL_EXTRACT_RE",
        "classify_airlock_permeability", "_extract_truncation_offenders",
        "_get_truncation_cascade_offenders", "get_truncation_cascade_offenders",
        "_reflex_db_has_pending", "_stash_preinv_context", "_pop_preinv_context",
        "_flatten_message_content", "_extract_recent_transcript_hint",
        "_resolve_foveal_ast_jump", "_has_posthog_personal_key",
        "_get_chrome_tabs_cache_path", "_extract_urls_from_text",
        "_parse_url_parts", "_read_cached_chrome_tabs",
        "_is_google_chrome_running", "_kick_chrome_tabs_background_refresh",
        "_match_url_against_chrome_cache", "_build_preinv_url_reflex",
    ),
    ".transcript_csi": (
        "CSI_WARN_BUCKET_KB", "_BENCH_WORKLOAD_RE", "_HEAVY_ROOT_MODEL_RE", "_LIGHT_MODEL_RE",
        "_resolve_transcript_metrics_for_hook",
        "_inspect_hook_transcript_post_checkpoint", "_inspect_root_snowball_metrics",
        "_evaluate_bench_polling_advisory", "_is_btw_side_thread",
        "_parse_csi_watermark", "_check_and_mark_csi_bucket",
    ),
    ".pre_invocation": (
        "_DETERMINISTIC_GATE_PATTERNS",
        "run_ide_pre_invocation_hook", "_detect_and_record_deterministic_gate",
    ),
    ".pre_tool": ("run_ide_pre_tool_hook",),
    ".post_tool.compaction": (
        "_AMBIGUOUS_STDOUT_WARNING_RE", "_DOCKER_EXEC_CMD_RE",
        "_DOCKER_PYTHON_C_RE", "_SCI_NUM_TOKEN_RE",
    ),
    ".post_tool": (
        "run_ide_post_tool_hook", "_compact_docker_scientific_table",
        "_evaluate_stdout_compaction_reflex", "_maybe_dispatch_idle_edit_shadow",
        "_detect_local_venv_hint", "_extract_shell_stdout_and_exit_zero",
        "_extract_shell_text_for_compactor", "_resolve_private_spill_tmp_dir",
        "_write_private_spill_file",
    ),
    ".adapters": (
        "adapt_claude_code_pre_hook", "BloodBrainBarrier", "_handle_fast_slice_milestone",
    ),
    ".stop_truth_gate": (
        "evaluate_stop_truth_gate",
        "record_stop_truth_edit",
        "record_stop_truth_test_run",
        "run_ide_stop_hook",
    ),
    ".fast_entry": ("cli_hook_main",),
    "whole_body_compute.organs.immune_hygiene": (
        "CODE_CONFIG_EXTENSIONS", "DEFAULT_IMMUNE_AUDIT_LOG", "EM_DASH_CHAR",
        "LEXICAL_SLOP_REPLACEMENTS", "WALKEN_DEBOUNCE_FILE", "WALKEN_DEBOUNCE_SEC",
        "WALKEN_EM_DASH_SFX", "WALKEN_MACHINE_MARK_SFX", "WALKEN_SFX_DIR",
        "WALKEN_SLOP_SFX", "_ANTITHESIS_RE", "_CJK_TOKEN_LEAK_RE",
        "_EXTENDED_DASH_CHARS", "_EXTENDED_DASH_INLINE_RE",
        "_EXTENDED_DASH_LINE_START_RE", "_EXTENDED_DASH_REPEAT_RE",
        "_HTML_EM_DASH_RE", "_INVISIBLE_MARKS_RE", "_LINE_START_EN_DASH_RE",
        "_NARROW_NBSP_RE", "_REPEAT_EN_DASH_RE", "_RLHF_SLOP_RE",
        "_SMART_DOUBLE_QUOTES_RE", "_SMART_SINGLE_QUOTES_RE",
        "_SPACED_EN_DASH_RE", "_check_walken_audio_debounce", "_get_wbc_data_dir",
        "_trigger_walken_em_dash_callout", "_trigger_walken_machine_mark_callout",
        "auto_heal_cjk_token_leak", "auto_heal_em_dash", "auto_heal_invisible_marks",
        "auto_heal_machine_marks", "auto_heal_smart_quotes_in_code",
        "detect_and_heal_lexical_machine_marks", "scrub_em_dashes_in_structure",
        "scrub_machine_marks_in_structure",
    ),
    "whole_body_compute.organs.immune_scorecard": (
        "OrganImmuneSystem", "_classify_bicameral_event",
        "compute_bicameral_split_metrics", "compute_percentage_split",
        "format_immune_scorecard_table", "format_tools_breakdown_table",
        "format_top_blocked_table", "get_context_shield_summary",
        "get_immune_pre_post_scorecard",
    ),
    "whole_body_compute.organs.immune_shell": (
        "DB_RESOURCE_WEB_BROWSER_TOOL_NAMES", "READ_TOOL_NAMES",
        "SEARCH_DIR_TOOL_NAMES", "SHELL_TOOL_NAMES", "SUBAGENT_TOOL_NAMES",
        "_split_shell_pipes_respecting_quotes", "inspect_shell_command_bloat",
        "parse_window_to_seconds",
    ),
    "whole_body_compute.organs.immune_polyglot": (
        "POLYGLOT_EXTENSIONS", "POLYGLOT_SECGATE_EXTENSIONS",
        "extract_polyglot_symbols", "fence_language_for_path",
    ),
    "whole_body_compute.organs.immune_slicers": (
        "DEFAULT_MAX_AUDIT_ARCHIVES", "DEFAULT_MAX_AUDIT_LOG_BYTES", "DEFAULT_ROTATE_KEEP_BYTES",
        "BINARY_MEDIA_EXTENSIONS", "PROTECTED_CONFIG_FILES", "_FAST_SECRET_RE",
        "_append_immune_audit_event", "_build_fast_file_symbol_outline",
        "MonolithOutlineLRUCache", "clear_monolith_outline_cache",
        "get_monolith_outline_cache", "make_monolith_cache_key",
        "_detect_buffer_schema_format", "_extract_fast_log_digest",
        "_extract_fast_log_digest_and_offset", "extract_autoslice_context_header",
        "extract_fast_jsonl_slice", "is_jsonl_path", "is_markdown_path",
        "slice_markdown_monster_file", "_extract_predictive_ast_slice",
        "_extract_stack_trace_source_slice", "_extract_stack_trace_source_slices",
        "_fast_extract_ast_summary", "_fast_is_tautological",
        "_fast_three_stage_ast_secgate", "_get_audit_log_path",
        "_has_skip_decorator", "_resolve_traceback_source_file",
        "slice_post_tool_output_buffer", "rotate_immune_audit_log",
    ),
    "whole_body_compute.organs.immune_vascular": (
        "ALLOWED_LOOPBACK_HOSTS", "DEFAULT_ANTIBODY_PATH",
        "PROMPT_INJECTION_PATTERNS", "TRUSTED_SELF_AND_CIVIC_DOMAINS",
        "VASCULAR_SHELL_RULES", "AntibodyRecord", "AntibodyRegistry",
        "CompanionTrafficGuard", "EpithelialScreenFilter", "VascularTrafficMonitor",
        "_CIVIC_HOST_RE", "_CIVIC_KEYWORDS", "_HTTP_EXFIL_OR_PIPE_RE",
        "_URL_HOST_RE", "sanitize_untrusted_screen_text",
    ),
    "whole_body_compute.organs.proprioception": (
        "HARNESS_ENVELOPES", "InteroceptiveState", "ProprioceptiveState",
        "SensoryProprioceptionVector", "SensoryVector", "classify_read_intent",
        "compute_sensory_vector", "estimate_subconscious_csi",
        "format_autonomic_reflex_cue", "get_fast_thermal_state",
        "resolve_harness_ceiling", "resolve_homeostatic_regime",
    ),
    "whole_body_compute.integrations.tactile": (
        "FileTactileSnapshot", "TactileDelta", "capture_file_tactile_snapshot",
        "compute_ast_structural_digest", "verify_post_edit_tactile_delta",
    ),
}

_LAZY_ATTR_MAP: dict[str, str] = {
    sym: mod for mod, syms in _MODULE_EXPORTS.items() for sym in syms
}

# Keep `os` and `sys` imported at package root for fast stdlib parity with callers/tests.
_ = (os, sys)


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_ATTR_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_ATTR_MAP))
