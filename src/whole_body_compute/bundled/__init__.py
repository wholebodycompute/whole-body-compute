"""
Bundled runtime assets shipped inside the `whole-body-compute` wheel so Homebrew,
`uv tool`, PyPI, and Open-Core GitHub installations never depend on repo-external paths.
"""

from __future__ import annotations

from pathlib import Path

BUNDLED_DIR = Path(__file__).resolve().parent


def get_bundled_audit_script_path() -> Path:
    """Return the bundled stdlib-only 10-harness FinOps audit script path."""
    if len(BUNDLED_DIR.parents) > 2:
        repo_audit = BUNDLED_DIR.parents[2] / "docs" / "audit.py"
        if repo_audit.is_file():
            return repo_audit
    return BUNDLED_DIR / "standalone_audit.py"


def get_bundled_immune_hook_path() -> Path:
    """Return the bundled <2ms POSIX sh Blood-Brain Barrier PreToolUse hook script path."""
    bundled = BUNDLED_DIR / "body_immune_hook.sh"
    if bundled.is_file():
        return bundled
    if len(BUNDLED_DIR.parents) > 2:
        repo_hook = BUNDLED_DIR.parents[2] / "bin" / "body-immune-hook"
        if repo_hook.is_file():
            return repo_hook
    return bundled
