"""
Whole Body Compute - 60-Second Workspace Awakening (`body begin` / `init` / `awaken` / `start`).

Wires The Blood-Brain Barrier (`PreInvocation` + `PreToolUse` AST Slicer,
Shell Anti-Bloat Shield, and Vascular Traffic Monitor), installs the Bicameral Compute
Context-Shield rule, checks core physiological organs, runs a live `<5ms` reflex self-test,
and delivers an instant 30-day retroactive FinOps ROI receipt.

Submodule Map (`onboarding/begin_flow/`):
- `hook_core.py`: BBB Shield rule markers/rendering, persistent hook binary resolution, `.git/info/exclude`.
- `claude_and_antigravity.py`: Claude Code, Claude Desktop MCP Quota Bouncer, and global Antigravity hooks.
- `harnesses_and_secgate.py`: OpenCode, Windsurf, Goose, Codex installers, and Git Pre-Commit AST SecGate.
- `hermes.py`: `~/.hermes` integration setup, atomic `0600` backups/writes, and Hermes banner.
- `ci_and_scorecard.py`: Headless CI awakening (`_run_body_begin_ci`), `<5ms` reflex demo, before/after scorecard.
- `workspace_and_cursor.py`: Cursor hooks schema pruning/wiring and `wire_workspace_hooks` orchestrator.
- `grok_and_cursor_mcp.py`: Grok Build native/bot installers, global Cursor MCP, and `install_multi_harness_hooks`.
- `runner.py`: Main `run_body_begin` awakening workflow and legacy aliases (`run_begin`, `run_begin_awakening`).
- `banner_and_cli.py`: ASCII/CI report banners (`format_body_begin_banner`) and `whole_body_compute.begin` CLI `main()`.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ in (None, ""):
    _src_root = str(Path(__file__).resolve().parents[2])
    if _src_root not in sys.path:
        sys.path.insert(0, _src_root)
    importlib.import_module("whole_body_compute.onboarding")
    __package__ = "whole_body_compute.onboarding"

from whole_body_compute.bundled import get_bundled_immune_hook_path
from whole_body_compute.doctor import (
    check_organ_brainstem,
    check_organ_heart,
    check_organ_immune_system,
)
from whole_body_compute.finops_audit import audit_historical_spend
from whole_body_compute.redaction import redact_secrets

from .begin_flow.banner_and_cli import (
    _format_ci_begin_banner,
    format_begin_report,
    format_body_begin_banner,
    main,
)
from .begin_flow.ci_and_scorecard import (
    _detect_ci_mode,
    _is_safe_workspace_target,
    _run_body_begin_ci,
    _run_ci_mcp_prune,
    _sanitize_ci_text,
    _sanitize_ci_value,
    compute_before_after_scorecard,
    format_before_after_scorecard_table,
    run_instant_reflex_demo,
    scan_antigravity_brain,
)
from .begin_flow.claude_and_antigravity import (
    _hook_entries_contain_wbc,
    _hook_entries_match_exact_wbc,
    _merge_claude_settings_hooks,
    _prune_duplicate_local_claude_hooks,
    install_claude_code_local_agents_mcp,
    install_claude_desktop_bouncer,
    install_claude_hooks,
    install_global_antigravity_hooks,
    install_global_claude_hooks,
)
from .begin_flow.grok_and_cursor_mcp import (
    _GROK_BOT_WBC_MCP_INSTRUCTIONS,
    _GROK_BUILD_WBC_SKILLS,
    detect_grok_build,
    install_cursor_hooks,
    install_global_cursor_mcp,
    install_grok_bot_settings,
    install_grok_build_native_wiring,
    install_multi_harness_hooks,
)
from .begin_flow.harnesses_and_secgate import (
    evaluate_staged_files_secgate,
    install_codex_hooks,
    install_git_precommit_secgate,
    install_goose_hooks,
    install_opencode_config,
    install_windsurf_hooks,
    run_git_precommit_cli,
)
from .begin_flow.hermes import (
    _HERMES_WBC_HOOK_MARKERS,
    _create_timestamped_backup,
    _is_wbc_hermes_hook_cmd,
    _resolve_hook_script_mtime_iso,
    _write_json_atomic_0600,
    format_hermes_begin_banner,
    setup_hermes_integration,
)
from .begin_flow.hook_core import (
    BBB_SHIELD_END_MARKER,
    BBB_SHIELD_MARKER,
    BUNDLED_HOOK_SCRIPT,
    DEFAULT_HOOK_SCRIPT,
    FALLBACK_AGENT_EFFICIENCY_RULE,
    MULTI_HARNESS_TOOL_MATCHER,
    WBC_REPO_ROOT,
    _ensure_git_info_excludes,
    _find_persistent_binary,
    _is_ephemeral_uvx_path,
    _is_wbc_source_repo,
    _load_bbb_rule_body,
    _quote_hook_path,
    _resolve_git_info_exclude,
    _upsert_marked_rule_file,
    build_immune_gate_config,
    resolve_hook_command,
)
from .begin_flow.runner import (
    run_begin,
    run_begin_awakening,
    run_body_begin,
)
from .begin_flow.workspace_and_cursor import (
    _CURSOR_LEGACY_TOP_KEYS,
    _CURSORRULES_AGENTS_POINTER_BODY,
    _WBC_HOOK_CMD_MARKERS,
    _cursor_list_has_wbc,
    _filter_non_wbc_cursor_entries,
    _global_cursor_hooks_has_wbc,
    _is_wbc_cursor_hook_entry,
    _prune_legacy_cursor_wbc_keys,
    _wire_cursor_hooks_file,
    wire_workspace_hooks,
)

# Keep stdlib & external monkeypatch targets directly bound on the facade namespace.
_ = (
    Any,
    Path,
    Sequence,
    ast,
    audit_historical_spend,
    check_organ_brainstem,
    check_organ_heart,
    check_organ_immune_system,
    get_bundled_immune_hook_path,
    hashlib,
    json,
    os,
    redact_secrets,
    shutil,
    stat,
    subprocess,
    sys,
    tempfile,
    time,
)

__all__ = (
    "BBB_SHIELD_END_MARKER",
    "BBB_SHIELD_MARKER",
    "BUNDLED_HOOK_SCRIPT",
    "DEFAULT_HOOK_SCRIPT",
    "FALLBACK_AGENT_EFFICIENCY_RULE",
    "MULTI_HARNESS_TOOL_MATCHER",
    "WBC_REPO_ROOT",
    "_CURSORRULES_AGENTS_POINTER_BODY",
    "_CURSOR_LEGACY_TOP_KEYS",
    "_GROK_BOT_WBC_MCP_INSTRUCTIONS",
    "_GROK_BUILD_WBC_SKILLS",
    "_HERMES_WBC_HOOK_MARKERS",
    "_WBC_HOOK_CMD_MARKERS",
    "_create_timestamped_backup",
    "_cursor_list_has_wbc",
    "_detect_ci_mode",
    "_ensure_git_info_excludes",
    "_filter_non_wbc_cursor_entries",
    "_find_persistent_binary",
    "_format_ci_begin_banner",
    "_global_cursor_hooks_has_wbc",
    "_hook_entries_contain_wbc",
    "_hook_entries_match_exact_wbc",
    "_is_ephemeral_uvx_path",
    "_is_safe_workspace_target",
    "_is_wbc_cursor_hook_entry",
    "_is_wbc_hermes_hook_cmd",
    "_is_wbc_source_repo",
    "_load_bbb_rule_body",
    "_merge_claude_settings_hooks",
    "_prune_duplicate_local_claude_hooks",
    "_prune_legacy_cursor_wbc_keys",
    "_quote_hook_path",
    "_resolve_git_info_exclude",
    "_resolve_hook_script_mtime_iso",
    "_run_body_begin_ci",
    "_run_ci_mcp_prune",
    "_sanitize_ci_text",
    "_sanitize_ci_value",
    "_upsert_marked_rule_file",
    "_wire_cursor_hooks_file",
    "_write_json_atomic_0600",
    "build_immune_gate_config",
    "compute_before_after_scorecard",
    "detect_grok_build",
    "evaluate_staged_files_secgate",
    "format_before_after_scorecard_table",
    "format_begin_report",
    "format_body_begin_banner",
    "format_hermes_begin_banner",
    "install_claude_code_local_agents_mcp",
    "install_claude_desktop_bouncer",
    "install_claude_hooks",
    "install_codex_hooks",
    "install_cursor_hooks",
    "install_git_precommit_secgate",
    "install_global_antigravity_hooks",
    "install_global_claude_hooks",
    "install_global_cursor_mcp",
    "install_goose_hooks",
    "install_grok_bot_settings",
    "install_grok_build_native_wiring",
    "install_multi_harness_hooks",
    "install_opencode_config",
    "install_windsurf_hooks",
    "main",
    "resolve_hook_command",
    "run_begin",
    "run_begin_awakening",
    "run_body_begin",
    "run_git_precommit_cli",
    "run_instant_reflex_demo",
    "scan_antigravity_brain",
    "setup_hermes_integration",
    "wire_workspace_hooks",
)


if __name__ == "__main__":
    raise SystemExit(main())
