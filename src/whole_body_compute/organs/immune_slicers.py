# ruff: noqa: F822
"""Blood-Brain Barrier (Organ 05) facade: AST SecGate, Predictive AST Slicer, Log/JSONL/CLI Digests, & Audit Rotation."""

from __future__ import annotations

import ast
import os
import sys

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "whole_body_compute.organs.slicers": (
        "_detect_buffer_schema_format", "_detect_cli_stdout_schema", "slice_post_tool_output_buffer",
    ),
    "whole_body_compute.organs.slicers.ast_summary": (
        "PROTECTED_CONFIG_FILES", "_PARENT_AST_SUMMARY_CACHE", "_PARENT_AST_SUMMARY_LOCK",
        "_build_scoped_changed_module", "_fast_extract_ast_summary", "_fast_is_tautological",
        "_fast_three_stage_ast_secgate", "_has_skip_decorator", "_render_ast_call_span",
    ),
    "whole_body_compute.organs.slicers.audit_rotation": (
        "BINARY_MEDIA_EXTENSIONS", "DEFAULT_MAX_AUDIT_ARCHIVES", "DEFAULT_MAX_AUDIT_LOG_BYTES",
        "DEFAULT_ROTATE_KEEP_BYTES", "_AUDIT_KNOWN_DIRS", "_FAST_SECRET_RE",
        "_append_immune_audit_event", "_get_audit_log_path", "_resolve_audit_rotation_thresholds",
        "append_immune_audit_event", "rotate_immune_audit_log",
    ),
    "whole_body_compute.organs.slicers.markdown_imports": (
        "MARKDOWN_EXTENSIONS", "_IMPORT_FOOTER_CACHE", "_IMPORT_FOOTER_CACHE_MAXSIZE",
        "_IMPORT_FOOTER_LOCK", "_JS_TS_IMPORT_EXTENSIONS", "_JS_TS_IMPORT_SPEC_RE",
        "_JS_TS_SOURCE_EXTENSIONS", "_MD_FENCE_RE", "_MD_HEADING_RE", "_STDLIB_MODULES",
        "_WORKSPACE_ROOTS_CACHE", "_collect_top_level_py_import_nodes",
        "_discover_workspace_and_search_roots", "_probe_js_ts_specifier",
        "_probe_py_module_path", "_resolve_workspace_imports_footer",
        "extract_markdown_heading_map", "format_markdown_heading_map", "is_markdown_path",
        "slice_markdown_monster_file",
    ),
    "whole_body_compute.organs.slicers.outline_cache": (
        "MONOLITH_OUTLINE_CACHE_MAXSIZE", "MonolithOutlineLRUCache", "_MONOLITH_OUTLINE_CACHE",
        "_OUTLINE_MMAP_LOCK", "_OUTLINE_MMAP_MEM_CACHE", "_build_fast_file_symbol_outline",
        "_extract_predictive_ast_slice", "_get_outline_slab_path", "_read_outline_mmap_slab",
        "_write_outline_mmap_slab", "clear_monolith_outline_cache",
        "extract_autoslice_context_header", "get_monolith_outline_cache", "make_monolith_cache_key",
    ),
    "whole_body_compute.organs.slicers.traceback_slicer": (
        "_PY_ERROR_LINE_RE", "_build_python_inline_digest", "_build_python_repr_outline",
        "_extract_defaultdict_body", "_extract_stack_trace_source_slice",
        "_extract_stack_trace_source_slices", "_resolve_traceback_source_file",
    ),
    "whole_body_compute.organs.slicers.log_jsonl": (
        "_CARGO_ITEM_RE", "_FAILURE_SECTION_START_RE", "_FAILURE_SECTION_STOP_RE",
        "_FINAL_TEST_SUMMARY_RE", "_GO_PKG_OK_RE", "_GO_RESULT_RE", "_GO_RUN_RE",
        "_JEST_FAIL_RE", "_JEST_PASS_RE", "_JSONL_SUMMARY_KEYS", "_JSONL_TAG_KEYS",
        "_PYTEST_DOT_PROGRESS_RE", "_PYTEST_ITEM_RE", "_build_test_suite_stdout_digest",
        "_compact_jsonl_value", "_extract_fast_jsonl_slice", "_extract_fast_log_digest",
        "_extract_fast_log_digest_and_offset", "_summarize_jsonl_record",
        "extract_fast_jsonl_slice", "is_jsonl_path",
    ),
    "whole_body_compute.organs.slicers.cli_digests": (
        "_GIT_PORCELAIN_LINE_RE", "_GREP_LINE_RE", "_HARNESS_SHELL_WRAPPER_PREFIXES",
        "_LINTER_ARROW_RE", "_LINTER_DIAG_RE", "_LS_LONG_LINE_RE", "_RG_HEADING_LINE_RE",
        "_RUFF_CRITICAL_CODE_RE", "_RUFF_FULL_HEAD_RE", "_SHELL_CD_CHAIN_RE",
        "_SHELL_CMD_GIT_DIFF_RE", "_SHELL_CMD_LS_RE", "_SHELL_CMD_PYTEST_RE",
        "_SHELL_CMD_PY_INLINE_RE", "_SHELL_CMD_RG_RE", "_SHELL_CMD_RUFF_RE",
        "_SHELL_CMD_SWIFT_RE", "_SHELL_ENV_ASSIGN_RE", "_SHELL_OUTPUT_TOOL_NAMES",
        "_SHELL_PY_MOD_RE", "_SHELL_UV_RUN_RE", "_SWIFT_DIAG_RE", "_SWIFT_PROGRESS_RE",
        "_SWIFT_SUMMARY_RE", "_build_git_diff_status_digest",
        "_build_grep_grouped_stdout_digest", "_build_linter_diagnostics_digest",
        "_build_swift_build_digest", "_classify_shell_command_compactor",
        "_looks_like_grep_file_token", "_strip_harness_shell_wrapper_lines",
        "_unwrap_shell_command_prefix",
    ),
}

_LAZY_ATTR_MAP: dict[str, str] = {
    sym: mod for mod, syms in _MODULE_EXPORTS.items() for sym in syms
}

__all__ = (
    "BINARY_MEDIA_EXTENSIONS", "DEFAULT_MAX_AUDIT_ARCHIVES", "DEFAULT_MAX_AUDIT_LOG_BYTES", "DEFAULT_ROTATE_KEEP_BYTES",
    "MARKDOWN_EXTENSIONS", "MONOLITH_OUTLINE_CACHE_MAXSIZE", "PROTECTED_CONFIG_FILES", "_AUDIT_KNOWN_DIRS",
    "_CARGO_ITEM_RE", "_FAILURE_SECTION_START_RE", "_FAILURE_SECTION_STOP_RE", "_FAST_SECRET_RE",
    "_FINAL_TEST_SUMMARY_RE", "_GIT_PORCELAIN_LINE_RE", "_GO_PKG_OK_RE", "_GO_RESULT_RE",
    "_GO_RUN_RE", "_GREP_LINE_RE", "_HARNESS_SHELL_WRAPPER_PREFIXES", "_IMPORT_FOOTER_CACHE",
    "_IMPORT_FOOTER_CACHE_MAXSIZE", "_IMPORT_FOOTER_LOCK", "_JEST_FAIL_RE", "_JEST_PASS_RE",
    "_JSONL_SUMMARY_KEYS", "_JSONL_TAG_KEYS", "_JS_TS_IMPORT_EXTENSIONS", "_JS_TS_IMPORT_SPEC_RE",
    "_JS_TS_SOURCE_EXTENSIONS", "_LINTER_ARROW_RE", "_LINTER_DIAG_RE", "_LS_LONG_LINE_RE",
    "_MD_FENCE_RE", "_MD_HEADING_RE", "_MONOLITH_OUTLINE_CACHE", "_OUTLINE_MMAP_LOCK",
    "_OUTLINE_MMAP_MEM_CACHE", "_PARENT_AST_SUMMARY_CACHE", "_PARENT_AST_SUMMARY_LOCK", "_PYTEST_DOT_PROGRESS_RE",
    "_PYTEST_ITEM_RE", "_PY_ERROR_LINE_RE", "_RG_HEADING_LINE_RE", "_RUFF_CRITICAL_CODE_RE",
    "_RUFF_FULL_HEAD_RE", "_SHELL_CD_CHAIN_RE", "_SHELL_CMD_GIT_DIFF_RE", "_SHELL_CMD_LS_RE",
    "_SHELL_CMD_PYTEST_RE", "_SHELL_CMD_PY_INLINE_RE", "_SHELL_CMD_RG_RE", "_SHELL_CMD_RUFF_RE",
    "_SHELL_CMD_SWIFT_RE", "_SHELL_ENV_ASSIGN_RE", "_SHELL_OUTPUT_TOOL_NAMES", "_SHELL_PY_MOD_RE",
    "_SHELL_UV_RUN_RE", "_STDLIB_MODULES", "_SWIFT_DIAG_RE", "_SWIFT_PROGRESS_RE",
    "_SWIFT_SUMMARY_RE", "_WORKSPACE_ROOTS_CACHE", "MonolithOutlineLRUCache", "_append_immune_audit_event",
    "_build_fast_file_symbol_outline", "_build_git_diff_status_digest", "_build_grep_grouped_stdout_digest", "_build_linter_diagnostics_digest",
    "_build_python_inline_digest", "_build_python_repr_outline", "_build_scoped_changed_module", "_build_swift_build_digest",
    "_build_test_suite_stdout_digest", "_classify_shell_command_compactor", "_collect_top_level_py_import_nodes", "_compact_jsonl_value",
    "_detect_buffer_schema_format", "_detect_cli_stdout_schema", "_discover_workspace_and_search_roots", "_extract_defaultdict_body",
    "_extract_fast_jsonl_slice", "_extract_fast_log_digest", "_extract_fast_log_digest_and_offset", "_extract_predictive_ast_slice",
    "_extract_stack_trace_source_slice", "_extract_stack_trace_source_slices", "_fast_extract_ast_summary", "_fast_is_tautological",
    "_fast_three_stage_ast_secgate", "_get_audit_log_path", "_get_outline_slab_path", "_has_skip_decorator",
    "_looks_like_grep_file_token", "_probe_js_ts_specifier", "_probe_py_module_path", "_read_outline_mmap_slab",
    "_render_ast_call_span", "_resolve_audit_rotation_thresholds", "_resolve_traceback_source_file", "_resolve_workspace_imports_footer",
    "_strip_harness_shell_wrapper_lines", "_summarize_jsonl_record", "_unwrap_shell_command_prefix", "_write_outline_mmap_slab",
    "append_immune_audit_event", "clear_monolith_outline_cache", "extract_autoslice_context_header", "extract_fast_jsonl_slice",
    "extract_markdown_heading_map", "format_markdown_heading_map", "get_monolith_outline_cache", "is_jsonl_path",
    "is_markdown_path", "make_monolith_cache_key", "rotate_immune_audit_log", "slice_markdown_monster_file",
    "slice_post_tool_output_buffer",
)

# Keep `ast`, `os`, `sys` directly bound for monkeypatch & lightweight stdlib access.
_ = (ast, os, sys)


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_ATTR_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_ATTR_MAP))
