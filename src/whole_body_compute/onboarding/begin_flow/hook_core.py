# ruff: noqa: BLE001, S110
"""Core Blood-Brain Barrier rule rendering, persistent hook command resolution, and git exclude helpers."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from whole_body_compute.bundled import get_bundled_immune_hook_path

from . import _fg

WBC_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_HOOK_SCRIPT = WBC_REPO_ROOT / "bin" / "body-immune-hook"
BUNDLED_HOOK_SCRIPT = get_bundled_immune_hook_path()

MULTI_HARNESS_TOOL_MATCHER = (
    "read_file|view_file|Read|NotebookRead|developer__text_editor|beforeReadFile|pre_read_code|"
    "edit_file|write_file|Edit|MultiEdit|Write|NotebookEdit|invoke_subagent|send_message|ask_question|Task|Agent|"
    "run_command|manage_task|Bash|execute_command|developer__shell|"
    "grep_search|Grep|find_by_name|Glob|list_dir|LS|read_url_content|WebFetch|"
    "list_resources|read_resource|execute_sql|query_database|call_mcp_tool|mcp_.*|slack_.*"
)
BBB_SHIELD_MARKER = "<!-- WBC-BBB-SHIELD -->"
BBB_SHIELD_END_MARKER = "<!-- /WBC-BBB-SHIELD -->"

FALLBACK_AGENT_EFFICIENCY_RULE = """# Whole Body Compute: Bicameral Compute & Blood-Brain Barrier (`body-immune-hook`)

- **Shell & Polling:** Never poll background tasks; use `WaitMsBeforeAsync: 10000` for fast sync commands. Bound output (`rg -m 50`, `git diff --stat`, `git log -n 10 --oneline`, `ls -la | head -n 60`, `uv run ruff check --output-format=concise`, `uv run pytest <target> -q --tb=short`).
- **Reading & Triage:** Read files `<= 800 lines` (Antigravity) / `<= 2,000 lines` (Claude Code) directly. For larger files, multi-file sweeps, or logs, use `local_scout` MCP (`slices` for `<3ms` AST symbols; `target`+`query` for `:9379` digest) or `body scout`, then `read_file` only the exact `<=160L` edit window.
- **Symbols, Vitals & Git:** Prefer `body memory --where <sym>` over raw `rg`. Use `body doctor` / `body savings` / `body coach` for vitals. Edit natively (`edit_file`/`write_file`). Never run destructive git (`reset --hard`, `checkout --`, `clean -fd`) without confirmation.
"""


def _is_wbc_source_repo(workspace: Path | None) -> bool:
    """Return True only when `workspace` is the Whole Body Compute repository itself."""
    if workspace is None:
        return False
    try:
        if workspace.resolve() == _fg('WBC_REPO_ROOT', WBC_REPO_ROOT).resolve() and (_fg('WBC_REPO_ROOT', WBC_REPO_ROOT) / "src" / "whole_body_compute").is_dir():
            return True
        pyproj = workspace / "pyproject.toml"
        if pyproj.is_file():
            txt = pyproj.read_text(encoding="utf-8", errors="ignore")
            return 'name = "whole-body-compute"' in txt
    except Exception:
        pass
    return False


def _load_bbb_rule_body(workspace: Path | None = None, max_chars: int = 2200) -> str:
    """Return the BBB Context Shield rule content for harnesses that rely on markdown hints."""
    base_rule = FALLBACK_AGENT_EFFICIENCY_RULE.strip()
    if workspace is not None:
        try:
            from whole_body_compute.local.hot_map import (
                has_meaningful_repo_sources,
                render_hot_map_block,
            )

            if has_meaningful_repo_sources(workspace):
                hot_map = render_hot_map_block(repo_root=workspace, max_chars=max_chars)
                if hot_map and hot_map.strip():
                    return f"{base_rule}\n\n{hot_map.strip()}"
        except Exception:
            pass
    return base_rule


def _upsert_marked_rule_file(
    target_path: Path,
    rule_body: str,
    dry_run: bool = False,
    force_rules: bool = False,
) -> str:
    """
    Create or update a harness instruction file with a `<!-- WBC-BBB-SHIELD -->` block,
    preserving any existing user instructions outside the marker.
    """
    marked_block = f"{BBB_SHIELD_MARKER}\n{rule_body}\n{BBB_SHIELD_END_MARKER}\n"
    if not target_path.exists():
        if not dry_run:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(marked_block, encoding="utf-8")
        return "created"

    try:
        existing = target_path.read_text(encoding="utf-8")
    except Exception:
        existing = ""

    if BBB_SHIELD_MARKER in existing:
        if not force_rules:
            return "verified"
        start_idx = existing.find(BBB_SHIELD_MARKER)
        end_idx = existing.find(BBB_SHIELD_END_MARKER)
        prefix = existing[:start_idx].rstrip()
        suffix = (
            existing[end_idx + len(BBB_SHIELD_END_MARKER) :].lstrip("\n")
            if end_idx != -1
            else ""
        )
        parts = [p for p in (prefix, marked_block.rstrip(), suffix.rstrip()) if p]
        updated = "\n\n".join(parts) + "\n"
        if not dry_run:
            target_path.write_text(updated, encoding="utf-8")
        return "updated"

    sep = "\n\n" if existing.strip() else ""
    updated = existing.rstrip() + sep + marked_block if existing.strip() else marked_block
    if not dry_run:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(updated, encoding="utf-8")
    return "updated"


def _is_ephemeral_uvx_path(p: str) -> bool:
    """Detect disposable `uvx` / `pipx run` cache paths that should not be persisted into IDE hooks."""
    norm = p.replace("\\", "/")
    return ("/uv/archive-v0/" in norm) or ("/pipx/.cache/" in norm)


def _find_persistent_binary(names: Sequence[str]) -> str | None:
    """Locate a persistent (non-ephemeral `uvx`) binary across standard user/Homebrew/Windows paths."""
    home = Path.home()
    search_dirs = [
        str(home / ".local" / "bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
    ]
    if os.name == "nt":
        for win_dir in (
            home / "AppData" / "Local" / "Programs" / "Python",
            home / "AppData" / "Roaming" / "Python",
            home / ".cargo" / "bin",
        ):
            if win_dir.exists():
                search_dirs.append(str(win_dir))
    path_env = os.environ.get("PATH", "")
    for d in path_env.split(os.pathsep):
        if d and not _fg('_is_ephemeral_uvx_path', _is_ephemeral_uvx_path)(d) and d not in search_dirs:
            search_dirs.append(d)
    clean_path = os.pathsep.join(search_dirs)
    for name in names:
        found = _fg('shutil', shutil).which(name, path=clean_path)
        if found and not _fg('_is_ephemeral_uvx_path', _is_ephemeral_uvx_path)(found):
            return found
    return None


def _quote_hook_path(path_str: str) -> str:
    """Quote a binary path safely for the active OS shell (`"..."` on Windows, POSIX `shlex.quote` on Unix)."""
    if os.name == "nt":
        clean_nt = str(path_str).replace('"', "")
        return f'"{clean_nt}"' if " " in clean_nt else clean_nt
    import shlex

    quoted = shlex.quote(str(path_str))
    return quoted if quoted.startswith("'") else f"'{quoted}'"


def resolve_hook_command() -> str:
    """Resolve the fastest persistent executable command for the Organ 05 PreToolUse hook."""
    # Native Windows (`os.name == "nt"`): POSIX `/bin/sh` scripts cannot execute directly without sh;
    # prefer the native `body-immune-hook` or `body` console_scripts `.exe` entrypoint.
    if os.name == "nt":
        hook_bin = _fg('_find_persistent_binary', _find_persistent_binary)(("body-immune-hook", "body-immune-hook.exe"))
        if hook_bin:
            return _fg('_quote_hook_path', _quote_hook_path)(hook_bin)
        body_bin = _fg('_find_persistent_binary', _find_persistent_binary)(("body", "body.exe"))
        if body_bin:
            return f"{_quote_hook_path(body_bin)} immune-hook"
        if sys.executable and not _fg('_is_ephemeral_uvx_path', _is_ephemeral_uvx_path)(sys.executable):
            return f"{_quote_hook_path(sys.executable)} -m whole_body_compute.organs.immune"
        return "body-immune-hook"

    # 1. Source checkout fast-path POSIX sh hook
    if _fg('DEFAULT_HOOK_SCRIPT', DEFAULT_HOOK_SCRIPT).is_file() and not _fg('_is_ephemeral_uvx_path', _is_ephemeral_uvx_path)(str(_fg('DEFAULT_HOOK_SCRIPT', DEFAULT_HOOK_SCRIPT))):
        return _fg('_quote_hook_path', _quote_hook_path)(str(_fg('DEFAULT_HOOK_SCRIPT', DEFAULT_HOOK_SCRIPT)))

    # 2. Bundled <2ms POSIX sh hook inside a persistent wheel / Homebrew / uv tool install
    if _fg('BUNDLED_HOOK_SCRIPT', BUNDLED_HOOK_SCRIPT).is_file() and not _fg('_is_ephemeral_uvx_path', _is_ephemeral_uvx_path)(str(_fg('BUNDLED_HOOK_SCRIPT', BUNDLED_HOOK_SCRIPT))):
        try:
            if not os.access(_fg('BUNDLED_HOOK_SCRIPT', BUNDLED_HOOK_SCRIPT), os.X_OK):
                _fg('BUNDLED_HOOK_SCRIPT', BUNDLED_HOOK_SCRIPT).chmod(0o755)
        except Exception:
            pass
        if os.access(_fg('BUNDLED_HOOK_SCRIPT', BUNDLED_HOOK_SCRIPT), os.X_OK):
            return _fg('_quote_hook_path', _quote_hook_path)(str(_fg('BUNDLED_HOOK_SCRIPT', BUNDLED_HOOK_SCRIPT)))

    # 3. Persistent global CLI binary (`body-immune-hook` or `body`)
    hook_bin = _fg('_find_persistent_binary', _find_persistent_binary)(("body-immune-hook",))
    if hook_bin:
        return _fg('_quote_hook_path', _quote_hook_path)(hook_bin)
    body_bin = _fg('_find_persistent_binary', _find_persistent_binary)(("body",))
    if body_bin:
        return f"{_quote_hook_path(body_bin)} immune-hook"

    # 4. Fallback (e.g., if running inside `uvx` with no global install yet, use `body immune-hook` so installing later heals it)
    return "body immune-hook"


def build_immune_gate_config(hook_cmd: str | None = None) -> dict[str, Any]:
    """Construct the `.agents/hooks.json` entry for `whole-body-immune-gate`."""
    resolved = hook_cmd or _fg('resolve_hook_command', resolve_hook_command)()
    return {
        "enabled": True,
        "PreInvocation": [
            {
                "type": "command",
                "command": f"{resolved} --phase pre-invocation",
                "timeout": 5,
            }
        ],
        "UserPromptSubmit": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{resolved} --phase pre-invocation",
                        "timeout": 5,
                    }
                ],
            }
        ],
        "PreToolUse": [
            {
                "matcher": _fg('MULTI_HARNESS_TOOL_MATCHER', MULTI_HARNESS_TOOL_MATCHER),
                "hooks": [
                    {
                        "type": "command",
                        "command": resolved,
                        "timeout": 10,
                    }
                ],
            }
        ],
        "PostToolUse": [
            {
                "matcher": _fg('MULTI_HARNESS_TOOL_MATCHER', MULTI_HARNESS_TOOL_MATCHER),
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{resolved} --phase post",
                        "timeout": 10,
                    }
                ],
            }
        ],
        "Stop": [
            {
                "type": "command",
                "command": f"{resolved} --phase stop",
                "timeout": 5,
            }
        ],
    }


def _resolve_git_info_exclude(workspace: Path) -> Path | None:
    """Locate `.git/info/exclude` for standard repos and git worktrees."""
    git_entry = workspace / ".git"
    if not git_entry.exists():
        return None
    if git_entry.is_file():
        try:
            content = git_entry.read_text(encoding="utf-8").strip()
            if content.startswith("gitdir:"):
                git_dir = Path(content[len("gitdir:") :].strip())
                if not git_dir.is_absolute():
                    git_dir = (workspace / git_dir).resolve()
                return git_dir / "info" / "exclude"
        except Exception:
            return None
    return git_entry / "info" / "exclude"


def _ensure_git_info_excludes(
    workspace: Path,
    candidate_rel_paths: Sequence[str],
    dry_run: bool = False,
) -> list[str]:
    """
    Add newly-created local WBC harness configs to `.git/info/exclude` (never dirtying
    tracked `.gitignore`) so `git status` stays completely clean after `body begin`.
    Files already tracked in git index continue to work normally.
    """
    if dry_run or _fg('_is_wbc_source_repo', _is_wbc_source_repo)(workspace):
        return []
    exclude_path = _resolve_git_info_exclude(workspace)
    if exclude_path is None:
        return []
    try:
        existing = exclude_path.read_text(encoding="utf-8", errors="ignore") if exclude_path.exists() else ""
        existing_lines = {ln.strip() for ln in existing.splitlines() if ln.strip() and not ln.strip().startswith("#")}
        added = [p for p in candidate_rel_paths if p not in existing_lines]
        if not added:
            return []
        exclude_path.parent.mkdir(parents=True, exist_ok=True)
        header = "\n# WBC-LOCAL-HARNESS-EXCLUDES (keeps git status clean)\n" if "# WBC-LOCAL-HARNESS-EXCLUDES" not in existing else "\n"
        payload = existing.rstrip() + header + "\n".join(added) + "\n"
        exclude_path.write_text(payload.lstrip("\n"), encoding="utf-8")
        return added
    except Exception:
        return []
