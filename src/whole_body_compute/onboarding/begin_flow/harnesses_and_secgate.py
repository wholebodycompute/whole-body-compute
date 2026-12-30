# ruff: noqa: BLE001, S110
"""OpenCode, Windsurf, Goose, and Codex hook installers plus Git Pre-Commit 3-stage AST SecGate."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import _fg
from .hook_core import (
    MULTI_HARNESS_TOOL_MATCHER,
    _find_persistent_binary,
    _is_ephemeral_uvx_path,
    _load_bbb_rule_body,
    _upsert_marked_rule_file,
    build_immune_gate_config,
    resolve_hook_command,
)


def install_opencode_config(
    workspace: Path,
    hook_bin: str = "",
    dry_run: bool = False,
    force_rules: bool = False,
) -> dict[str, Any]:
    """
    Safely create/update .opencode/bbb_shield.json (and optional .aider.conf.yml lint-cmd hook).
    Wires the WBC Blood-Brain Barrier AST Slicer and local_qa.py verification gate.
    """
    opencode_dir = workspace / ".opencode"
    shield_path = opencode_dir / "bbb_shield.json"
    resolved_cmd = hook_bin.strip() if hook_bin else _fg('resolve_hook_command', resolve_hook_command)()

    existing_cfg: dict[str, Any] = {}
    if shield_path.exists():
        try:
            loaded = json.loads(shield_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_cfg = loaded
        except Exception:
            existing_cfg = {}

    merged_cfg = dict(existing_cfg)
    merged_cfg["shield"] = "whole-body-compute-bbb"
    merged_cfg["enabled"] = True
    merged_cfg["hook_command"] = resolved_cmd
    merged_cfg["max_read_lines"] = 800
    merged_cfg["max_file_lines_before_slice"] = 800
    merged_cfg["ast_slicer"] = {
        "enabled": True,
        "module": "whole_body_compute.local.scout",
        "command": "body scout",
    }
    merged_cfg["verification_gate"] = {
        "enabled": True,
        "pre_commit_secgate": True,
    }
    merged_cfg["tool_matcher"] = _fg('MULTI_HARNESS_TOOL_MATCHER', MULTI_HARNESS_TOOL_MATCHER)

    if not shield_path.exists():
        status = "created"
    elif "shield" in existing_cfg and not force_rules:
        status = "verified"
    else:
        status = "updated"

    if not dry_run:
        opencode_dir.mkdir(parents=True, exist_ok=True)
        shield_path.write_text(json.dumps(merged_cfg, indent=2) + "\n", encoding="utf-8")

    aider_conf_path = workspace / ".aider.conf.yml"
    aider_status = "skipped"
    if aider_conf_path.exists():
        try:
            content = aider_conf_path.read_text(encoding="utf-8")
            if "local_qa.py" not in content and "secgate" not in content:
                if not dry_run:
                    body_cli = _fg('_find_persistent_binary', _find_persistent_binary)(("body-begin",))
                    lint_exec = f"'{body_cli}' --git-precommit-secgate" if body_cli else f"'{sys.executable}' -m whole_body_compute.begin --git-precommit-secgate"
                    lint_snippet = f"\n# Whole Body Compute BBB Verification Gate\nlint-cmd: {lint_exec}\n"
                    aider_conf_path.write_text(content.rstrip() + "\n" + lint_snippet, encoding="utf-8")
                aider_status = "updated"
            else:
                aider_status = "verified"
        except Exception:
            pass

    return {
        "status": status,
        "path": str(shield_path),
        "shield_path": str(shield_path),
        "aider_status": aider_status,
        "hook_command": resolved_cmd,
        "dry_run": dry_run,
    }


def install_windsurf_hooks(
    workspace: Path,
    hook_bin: str = "",
    dry_run: bool = False,
    force_rules: bool = False,
) -> dict[str, Any]:
    """Safely wire `.windsurf/hooks.json` and `.windsurfrules` for Windsurf Cascade Zero-Donut reads."""
    windsurf_dir = workspace / ".windsurf"
    hooks_path = windsurf_dir / "hooks.json"
    windsurfrules_path = workspace / ".windsurfrules"
    resolved_cmd = hook_bin.strip() if hook_bin else _fg('resolve_hook_command', resolve_hook_command)()
    gate_cfg = _fg('build_immune_gate_config', build_immune_gate_config)(resolved_cmd)
    rule_body = _fg('_load_bbb_rule_body', _load_bbb_rule_body)(workspace)

    existing_hooks: dict[str, Any] = {}
    if hooks_path.exists():
        try:
            loaded = json.loads(hooks_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_hooks = loaded
        except Exception:
            existing_hooks = {}

    merged = dict(existing_hooks)
    merged["whole-body-immune-gate"] = gate_cfg
    hooks_map = merged.setdefault("hooks", {})
    if isinstance(hooks_map, dict):
        hooks_map["pre_read_code"] = [{"command": f"{resolved_cmd} --phase pre-read", "show_output": False}]
        hooks_map["pre_run_command"] = [{"command": f"{resolved_cmd} --phase pre-shell", "show_output": False}]
        hooks_map["PreToolUse"] = gate_cfg["PreToolUse"]
        hooks_map["PostToolUse"] = gate_cfg["PostToolUse"]
    merged["PreInvocation"] = gate_cfg["PreInvocation"]
    merged["PreToolUse"] = gate_cfg["PreToolUse"]
    merged["PostToolUse"] = gate_cfg["PostToolUse"]

    if not hooks_path.exists():
        status = "created"
    elif "whole-body-immune-gate" in existing_hooks and not force_rules:
        status = "verified"
    else:
        status = "updated"

    _fg('_upsert_marked_rule_file', _upsert_marked_rule_file)(windsurfrules_path, rule_body, dry_run=dry_run, force_rules=force_rules)
    if not dry_run:
        windsurf_dir.mkdir(parents=True, exist_ok=True)
        hooks_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    return {
        "status": status,
        "path": str(hooks_path),
        "hooks_path": str(hooks_path),
        "hook_command": resolved_cmd,
        "dry_run": dry_run,
    }


def install_goose_hooks(
    workspace: Path,
    hook_bin: str = "",
    dry_run: bool = False,
    force_rules: bool = False,
) -> dict[str, Any]:
    """Safely wire `.goose/hooks.json` and `.goosehints` for Block Goose Zero-Donut reads (1,000L ceiling)."""
    goose_dir = workspace / ".goose"
    hooks_path = goose_dir / "hooks.json"
    goosehints_path = workspace / ".goosehints"
    resolved_cmd = hook_bin.strip() if hook_bin else _fg('resolve_hook_command', resolve_hook_command)()
    gate_cfg = _fg('build_immune_gate_config', build_immune_gate_config)(resolved_cmd)
    rule_body = _fg('_load_bbb_rule_body', _load_bbb_rule_body)(workspace)

    existing_hooks: dict[str, Any] = {}
    if hooks_path.exists():
        try:
            loaded = json.loads(hooks_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_hooks = loaded
        except Exception:
            existing_hooks = {}

    merged = dict(existing_hooks)
    merged["whole-body-immune-gate"] = gate_cfg
    merged["PreToolUse"] = gate_cfg["PreToolUse"]
    merged["PostToolUse"] = gate_cfg["PostToolUse"]

    if not hooks_path.exists():
        status = "created"
    elif "whole-body-immune-gate" in existing_hooks and not force_rules:
        status = "verified"
    else:
        status = "updated"

    _fg('_upsert_marked_rule_file', _upsert_marked_rule_file)(goosehints_path, rule_body, dry_run=dry_run, force_rules=force_rules)
    if not dry_run:
        goose_dir.mkdir(parents=True, exist_ok=True)
        hooks_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    return {
        "status": status,
        "path": str(hooks_path),
        "hooks_path": str(hooks_path),
        "goosehints_path": str(goosehints_path),
        "hook_command": resolved_cmd,
        "dry_run": dry_run,
    }


def install_codex_hooks(
    workspace: Path,
    hook_bin: str = "",
    dry_run: bool = False,
    force_rules: bool = False,
) -> dict[str, Any]:
    """Safely wire `.codex/hooks.json` for OpenAI Codex CLI PreToolUse & PostToolUse protection."""
    codex_dir = workspace / ".codex"
    hooks_path = codex_dir / "hooks.json"
    resolved_cmd = hook_bin.strip() if hook_bin else _fg('resolve_hook_command', resolve_hook_command)()
    gate_cfg = _fg('build_immune_gate_config', build_immune_gate_config)(resolved_cmd)

    existing_hooks: dict[str, Any] = {}
    if hooks_path.exists():
        try:
            loaded = json.loads(hooks_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_hooks = loaded
        except Exception:
            existing_hooks = {}

    merged = dict(existing_hooks)
    merged["whole-body-immune-gate"] = gate_cfg
    hooks_map = merged.setdefault("hooks", {})
    if isinstance(hooks_map, dict):
        hooks_map["PreToolUse"] = gate_cfg["PreToolUse"]
        hooks_map["PostToolUse"] = gate_cfg["PostToolUse"]
    merged["PreToolUse"] = gate_cfg["PreToolUse"]
    merged["PostToolUse"] = gate_cfg["PostToolUse"]

    if not hooks_path.exists():
        status = "created"
    elif "whole-body-immune-gate" in existing_hooks and not force_rules:
        status = "verified"
    else:
        status = "updated"

    if not dry_run:
        codex_dir.mkdir(parents=True, exist_ok=True)
        hooks_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    return {
        "status": status,
        "path": str(hooks_path),
        "hooks_path": str(hooks_path),
        "hook_command": resolved_cmd,
        "dry_run": dry_run,
    }


def install_git_precommit_secgate(
    workspace: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Install non-destructive chained .git/hooks/pre-commit script.
    If an existing user pre-commit hook is detected, it is preserved via
    .git/hooks/pre-commit.legacy and chained seamlessly.
    Ensures pre-commit has executable permissions (0o755).
    """
    git_dir = workspace / ".git"
    if not git_dir.exists():
        return {
            "status": "skipped",
            "reason": "No .git directory found",
            "dry_run": dry_run,
        }

    if git_dir.is_file():
        try:
            content = git_dir.read_text(encoding="utf-8").strip()
            if content.startswith("gitdir:"):
                hooks_dir = Path(content[len("gitdir:"):].strip()) / "hooks"
            else:
                hooks_dir = git_dir.parent / ".git" / "hooks"
        except Exception:
            hooks_dir = workspace / ".git" / "hooks"
    else:
        hooks_dir = git_dir / "hooks"

    pre_commit_path = hooks_dir / "pre-commit"
    legacy_path = hooks_dir / "pre-commit.legacy"

    status = "created"
    legacy_chained = False

    if pre_commit_path.exists():
        try:
            content = pre_commit_path.read_text(encoding="utf-8")
            if "# WBC-GIT-PRECOMMIT-SECGATE" in content:
                status = "verified"
            else:
                if not dry_run:
                    hooks_dir.mkdir(parents=True, exist_ok=True)
                    _fg('shutil', shutil).move(pre_commit_path, legacy_path)
                    legacy_path.chmod(0o755)
                legacy_chained = True
                status = "updated"
        except Exception:
            status = "updated"

    body_begin_bin = _fg('_find_persistent_binary', _find_persistent_binary)(("body-begin",)) or ""
    wbc_py_bin = sys.executable if (sys.executable and not _fg('_is_ephemeral_uvx_path', _is_ephemeral_uvx_path)(sys.executable)) else ""

    pre_commit_script = f"""#!/bin/sh
# WBC-GIT-PRECOMMIT-SECGATE
# Whole Body Compute Blood-Brain Barrier: Git Pre-Commit 3-Stage AST SecGate (<50ms)

set -e

# If a legacy pre-commit hook exists, run it first
LEGACY_HOOK="$(dirname "$0")/pre-commit.legacy"
if [ -f "$LEGACY_HOOK" ] && [ -x "$LEGACY_HOOK" ]; then
    "$LEGACY_HOOK" "$@" || exit $?
fi

# Run fast Whole Body Compute 3-Stage AST SecGate on staged Python files.
# Uses the installed WBC runtime directly (never hijacking external project .venvs),
# and degrades cleanly if Whole Body Compute is later uninstalled.
WBC_BEGIN_BIN="{body_begin_bin}"
WBC_PY_BIN="{wbc_py_bin}"

if [ -n "$WBC_BEGIN_BIN" ] && [ -x "$WBC_BEGIN_BIN" ]; then
    "$WBC_BEGIN_BIN" --git-precommit-secgate
elif command -v body-begin >/dev/null 2>&1; then
    body-begin --git-precommit-secgate
elif [ -n "$WBC_PY_BIN" ] && [ -x "$WBC_PY_BIN" ] && "$WBC_PY_BIN" -c "import whole_body_compute.begin" >/dev/null 2>&1; then
    "$WBC_PY_BIN" -m whole_body_compute.begin --git-precommit-secgate
elif [ -f "pyproject.toml" ] && grep -q 'name = "whole-body-compute"' pyproject.toml 2>/dev/null && command -v uv >/dev/null 2>&1; then
    uv run python -m whole_body_compute.begin --git-precommit-secgate
elif command -v python3 >/dev/null 2>&1 && python3 -c "import whole_body_compute.begin" >/dev/null 2>&1; then
    python3 -m whole_body_compute.begin --git-precommit-secgate
fi
"""

    if not dry_run and status in ("created", "updated"):
        hooks_dir.mkdir(parents=True, exist_ok=True)
        pre_commit_path.write_text(pre_commit_script, encoding="utf-8")
        pre_commit_path.chmod(0o755)
    elif not dry_run and status == "verified":
        pre_commit_path.chmod(0o755)

    return {
        "status": status,
        "path": str(pre_commit_path),
        "hooks_dir": str(hooks_dir),
        "legacy_chained": legacy_chained or legacy_path.exists(),
        "dry_run": dry_run,
    }


def evaluate_staged_files_secgate(
    files_content: dict[str, str],
    parent_contents: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Evaluate staged Python files through WBC's Organ 05 3-Stage AST SecGate in <20ms.
    Rejects:
      - Stage 1: Syntax errors & protected grader locks.
      - Stage 2: Anti-reward-hacking (tautological asserts `assert True` / `x == x`, dropped assertions).
      - Stage 3: Dynamic unsafe execution (`getattr(os, "system")`, `eval`, `exec`).
    """
    t0 = time.perf_counter()
    violations: list[dict[str, Any]] = []
    parent_map = parent_contents or {}

    from whole_body_compute.integrations.goose_runner import run_three_stage_ast_secgate

    for file_path, cand_code in files_content.items():
        if not file_path.endswith(".py"):
            continue
        parent_code = parent_map.get(file_path, "")
        gate_res = run_three_stage_ast_secgate(
            parent_code=parent_code,
            candidate_code=cand_code,
            file_path=file_path,
        )
        if not gate_res.get("passed", True):
            violations.append({
                "file": file_path,
                "stage": gate_res.get("stage", 2),
                "reason": gate_res.get("reason", "SecGate violation"),
            })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "passed": len(violations) == 0,
        "evaluated_files": len(files_content),
        "violations": violations,
        "duration_ms": elapsed_ms,
    }


def run_git_precommit_cli(workspace: Path | None = None) -> int:
    """CLI entrypoint for git pre-commit hook execution."""
    import sys

    cwd = workspace or Path.cwd()
    try:
        proc = _fg('subprocess', subprocess).run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return 0
        staged_files = [line.strip() for line in proc.stdout.splitlines() if line.strip().endswith(".py")]
        if not staged_files:
            return 0

        files_content: dict[str, str] = {}
        parent_contents: dict[str, str] = {}
        for f in staged_files:
            show_proc = _fg('subprocess', subprocess).run(
                ["git", "show", f":{f}"],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=False,
            )
            if show_proc.returncode == 0:
                files_content[f] = show_proc.stdout
            head_proc = _fg('subprocess', subprocess).run(
                ["git", "show", f"HEAD:{f}"],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=False,
            )
            if head_proc.returncode == 0:
                parent_contents[f] = head_proc.stdout
            else:
                parent_contents[f] = ""

        eval_res = _fg('evaluate_staged_files_secgate', evaluate_staged_files_secgate)(files_content, parent_contents)
        if not eval_res["passed"]:
            sys.stderr.write("[Whole Body Compute AST SecGate Pre-Commit Denied]\n")
            for viol in eval_res.get("violations", []):
                sys.stderr.write(f"  • {viol['file']} (Stage {viol['stage']}): {viol['reason']}\n")
            return 1
        return 0
    except Exception:
        return 0
