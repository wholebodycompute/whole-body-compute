"""Organ 05 BBB PostToolUse handlers and stdout/table compaction utilities."""

from __future__ import annotations

from .compaction import (
    _compact_docker_scientific_table,
    _detect_local_venv_hint,
    _evaluate_stdout_compaction_reflex,
    _extract_shell_stdout_and_exit_zero,
    _extract_shell_text_for_compactor,
    _maybe_dispatch_idle_edit_shadow,
    _resolve_private_spill_tmp_dir,
    _write_private_spill_file,
)
from .post_tool import PostToolContext, run_ide_post_tool_hook

__all__ = [
    "PostToolContext",
    "_compact_docker_scientific_table",
    "_detect_local_venv_hint",
    "_evaluate_stdout_compaction_reflex",
    "_extract_shell_stdout_and_exit_zero",
    "_extract_shell_text_for_compactor",
    "_maybe_dispatch_idle_edit_shadow",
    "_resolve_private_spill_tmp_dir",
    "_write_private_spill_file",
    "run_ide_post_tool_hook",
]
