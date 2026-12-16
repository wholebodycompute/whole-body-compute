"""
Whole Body Compute - On-Demand Command Reflex Engine (`PreInvocation` + `PreToolUse`).

Provides a configurable 2-layer reflex system (`WBC_COMMAND_REFLEX_MODE=hybrid|guided|off`
or `~/.whole_body_compute/reflex_config.json`) with SQLite WAL telemetry in
`shield_savings_ledger` (`event_type='command_reflex'`):

1. Layer 1 (`PreInvocation` / `UserPromptSubmit`):
   - `spinal_short_circuit` (active in `hybrid` mode on strict standalone imperatives
     like `"commit"`, `"commit this"`, `"wip"`, `"checkpoint"`): executes `run_fast_commit`
     (`no_llm=True`) or `run_checkpoint` in-process in ~50-250ms and returns
     `terminationBehavior: "terminate"` + inline `metadata.user_markdown` (`0` cloud tokens).
     If a lint, syntax, secret, or multi-agent collision error occurs, automatically
     **fails through** (`spinal_failthrough`) to the LLM with the exact error context so
     the agent self-heals on Turn 1.
   - `preinv_directive` (active in `hybrid` and `guided` modes): injects a 1-line
     `systemMessage` contract for nuanced `body commit`, `body checkpoint`, `body flush --auto`,
     `body eyes`/`body hands`, `body memory`, and `body doctor`/`savings`/`context`/`scorecard`
     requests, paying `0` tokens on non-matching turns.

2. Layer 2 (`PreToolUse` Shell Auto-Rewrite):
   - `pretool_git_rewrite`: intercepts raw `git commit` / `git add ... && git commit`
     commands emitted mid-task by any coding agent and rewrites `overwrite` / `updatedInput`
     to `body commit` (preserving `-m`, `-a`, explicit paths, and trailing `&&` stages),
     guaranteeing shadow-index concurrency safety, secret/AST/ruff gates, and `dot_memory.db`
     persistence while leaving `--amend`, `--allow-empty`, rebase/merge, and `/tmp` sandboxes untouched.
"""

from __future__ import annotations

from typing import Any

from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _DQUOTED_SINGLE_QUOTED_HEREDOC_RE as _DQUOTED_SINGLE_QUOTED_HEREDOC_RE,
)
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _UNQUOTED_SINGLE_QUOTED_HEREDOC_RE as _UNQUOTED_SINGLE_QUOTED_HEREDOC_RE,
)
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _can_run_spinal_short_circuit as _can_run_spinal_short_circuit,
)
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _claim_preinv_reflex_turn_slot as _claim_preinv_reflex_turn_slot,
)
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _extract_cd_target as _extract_cd_target,
)
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _load_repo_reflex_config as _load_repo_reflex_config,
)
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _replace_single_quoted_heredoc_subs as _replace_single_quoted_heredoc_subs,
)
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _resolve_body_cli_prefix as _resolve_body_cli_prefix,
)
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _split_and_validate_commit_chain as _split_and_validate_commit_chain,
)
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    check_repo_commit_zones,
    rewrite_body_commit_flush_json,
    rewrite_git_commit_to_body_commit,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _ENV_PREFIX_RE as _ENV_PREFIX_RE,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _UV_PASSTHROUGH_FLAGS as _UV_PASSTHROUGH_FLAGS,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    VALID_REFLEX_MODES,
    get_command_reflex_telemetry_breakdown,
    resolve_command_reflex_mode,
    rewrite_read_only_inspection_command,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _estimate_avoided_commit_tokens as _estimate_avoided_commit_tokens,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _estimate_spinal_failthrough_tokens as _estimate_spinal_failthrough_tokens,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _format_env_prefix as _format_env_prefix,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _get_wbc_data_dir as _get_wbc_data_dir,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _has_short_flag_char as _has_short_flag_char,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _has_unquoted_shell_control as _has_unquoted_shell_control,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _join_cmd_tokens as _join_cmd_tokens,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _record_reflex_telemetry as _record_reflex_telemetry,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _resolve_live_context_tokens as _resolve_live_context_tokens,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _resolve_repo_cwd as _resolve_repo_cwd,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _LEADING_CD_CHAIN_RE as _LEADING_CD_CHAIN_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _LEADING_ENV_ASSIGN_RE as _LEADING_ENV_ASSIGN_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _LEADING_UV_RUN_RE as _LEADING_UV_RUN_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _PY_MODULE_PREFIX_RE as _PY_MODULE_PREFIX_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _RUFF_CRITICAL_LINE_RE as _RUFF_CRITICAL_LINE_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _SWIFT_DIAG_LINE_RE as _SWIFT_DIAG_LINE_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _SWIFT_PROGRESS_LINE_RE as _SWIFT_PROGRESS_LINE_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _SWIFT_SUMMARY_LINE_RE as _SWIFT_SUMMARY_LINE_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_ADB_RE as _TRIM_ADB_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_ERROR_LINE_RE as _TRIM_ERROR_LINE_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_GIT_DIFF_RE as _TRIM_GIT_DIFF_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_GIT_STATUS_RE as _TRIM_GIT_STATUS_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_LS_RE as _TRIM_LS_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_PY_INLINE_RE as _TRIM_PY_INLINE_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_PYTEST_RE as _TRIM_PYTEST_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_RG_RE as _TRIM_RG_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_RUFF_RE as _TRIM_RUFF_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _TRIM_SWIFT_RE as _TRIM_SWIFT_RE,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _trim_adb_output as _trim_adb_output,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _trim_git_diff_output as _trim_git_diff_output,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _trim_git_status_output as _trim_git_status_output,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _trim_ls_output as _trim_ls_output,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _trim_pytest_output as _trim_pytest_output,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _trim_python_inline_output as _trim_python_inline_output,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _trim_rg_output as _trim_rg_output,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _trim_ruff_output as _trim_ruff_output,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    _trim_swift_output as _trim_swift_output,
)
from whole_body_compute.organs.command_reflex.output_trimming import (
    normalize_command_prefix,
    trim_command_output,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _COMMIT_PROSE_EXCLUSION_RE as _COMMIT_PROSE_EXCLUSION_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _DIAG_INTENT_RE as _DIAG_INTENT_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _DISCUSSION_PREFIX_RE as _DISCUSSION_PREFIX_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _EYES_HANDS_INTENT_RE as _EYES_HANDS_INTENT_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _FLUSH_INTENT_RE as _FLUSH_INTENT_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _FLUSH_PROSE_EXCLUSION_RE as _FLUSH_PROSE_EXCLUSION_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _LEADING_QUOTE_PREFIX_RE as _LEADING_QUOTE_PREFIX_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _MEMORY_INTENT_RE as _MEMORY_INTENT_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _NUANCED_CHECKPOINT_RE as _NUANCED_CHECKPOINT_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _NUANCED_COMMIT_RE as _NUANCED_COMMIT_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _POLITE_COMMIT_DISQUALIFIER_RE as _POLITE_COMMIT_DISQUALIFIER_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _POLITE_COMMIT_QUESTION_RE as _POLITE_COMMIT_QUESTION_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _STANDALONE_CHECKPOINT_RE as _STANDALONE_CHECKPOINT_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _STANDALONE_COMMIT_RE as _STANDALONE_COMMIT_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _STANDALONE_EXPLICIT_FLUSH_RE as _STANDALONE_EXPLICIT_FLUSH_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _STANDALONE_WIP_RE as _STANDALONE_WIP_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _STANDALONE_ZONE_COMMIT_RE as _STANDALONE_ZONE_COMMIT_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _USER_NAMED_BODY_RE as _USER_NAMED_BODY_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    _USER_REQUEST_RE as _USER_REQUEST_RE,
)
from whole_body_compute.organs.command_reflex.prompt_and_eval import (
    evaluate_preinvocation_command_reflex,
    extract_clean_user_prompt,
)

__all__ = [
    "VALID_REFLEX_MODES",
    "check_repo_commit_zones",
    "evaluate_preinvocation_command_reflex",
    "extract_clean_user_prompt",
    "get_command_reflex_telemetry_breakdown",
    "normalize_command_prefix",
    "resolve_command_reflex_mode",
    "rewrite_body_commit_flush_json",
    "rewrite_git_commit_to_body_commit",
    "rewrite_read_only_inspection_command",
    "trim_command_output",
]

_SUBMODULES = (
    "prompt_and_eval",
    "commit_rewrite",
    "inspection_and_telemetry",
    "output_trimming",
)


def __getattr__(name: str) -> Any:
    import importlib

    for sub in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{sub}")
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
