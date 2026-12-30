#!/usr/bin/env python3
"""Enforce <=750L size ratchet on net-new modules and Phase 5A/5B split packages."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_MAX_LINES = 750
SRC_PREFIX = "src/whole_body_compute/"
SPLIT_DIRS: tuple[str, ...] = (
    "src/whole_body_compute/organs/slicers",
    "src/whole_body_compute/organs/command_reflex",
    "src/whole_body_compute/local/dot_memory_pro",
    "src/whole_body_compute/organs/cognitive_capsules_pro",
    "src/whole_body_compute/local/reflex_gate",
    "src/whole_body_compute/local/scout",
    "src/whole_body_compute/integrations/foveal_vision",
    "src/whole_body_compute/onboarding/begin_flow",
    "scripts/export_open_core_lib",
)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def count_lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8", errors="replace").splitlines())


def _resolve_explicit_paths(root: Path, raw_paths: list[str]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_paths:
        cand = root / raw
        if not cand.exists() and Path(raw).exists():
            cand = Path(raw)
        cand = cand.resolve()
        if cand.is_file() and cand.suffix == ".py" and cand not in seen:
            seen.add(cand)
            resolved.append(cand)
    return resolved


def _git_added_python_files(root: Path, base: str) -> tuple[list[Path], bool]:
    """Return net-new .py files under src/whole_body_compute/ relative to `base`."""
    try:
        proc = subprocess.run(
            ["git", "diff", "--diff-filter=A", "--name-only", base, "--", SRC_PREFIX],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return [], False
    if proc.returncode != 0:
        return [], False

    files: list[Path] = []
    for line in proc.stdout.splitlines():
        rel = line.strip()
        if not rel or not rel.endswith(".py"):
            continue
        cand = (root / rel).resolve()
        if cand.is_file():
            files.append(cand)
    return files, True


def _collect_split_dir_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for rel_dir in SPLIT_DIRS:
        target = root / rel_dir
        if target.is_dir():
            files.extend(sorted(p.resolve() for p in target.rglob("*.py") if p.is_file()))
    return files


def collect_target_files(
    root: Path,
    base: str,
    paths: list[str] | None,
) -> tuple[list[Path], str]:
    if paths is not None:
        return _resolve_explicit_paths(root, paths), "paths"

    added, git_ok = _git_added_python_files(root, base)
    split_files = _collect_split_dir_files(root)
    merged: list[Path] = []
    seen: set[Path] = set()
    for cand in [*added, *split_files]:
        if cand not in seen:
            seen.add(cand)
            merged.append(cand)
    mode = f"base:{base}" if git_ok else f"fallback(no-ref:{base})"
    return merged, mode


def check_ratchet(
    root: Path,
    base: str = "main",
    paths: list[str] | None = None,
    max_lines: int = DEFAULT_MAX_LINES,
) -> tuple[int, list[tuple[Path, int]], list[Path], str]:
    targets, mode = collect_target_files(root, base, paths)
    violations: list[tuple[Path, int]] = []
    for path in targets:
        n_lines = count_lines(path)
        if n_lines > max_lines:
            violations.append((path, n_lines))
    return (1 if violations else 0), violations, targets, mode


def _rel_display(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check <=750L module size ratchet for net-new & split Python files.",
    )
    parser.add_argument("--base", default="main", help="Git base ref for net-new files.")
    parser.add_argument("--paths", nargs="*", default=None, help="Explicit .py paths to check.")
    parser.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES, help="Max lines.")
    parser.add_argument("--root", default=None, help="Repository root directory.")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else default_repo_root()
    rc, violations, targets, mode = check_ratchet(
        root=root,
        base=args.base,
        paths=args.paths,
        max_lines=args.max_lines,
    )
    if violations:
        print(
            f"FAIL [{mode}]: {len(violations)} file(s) exceed {args.max_lines} lines:",
            file=sys.stderr,
        )
        for path, n_lines in violations:
            print(f"  - {_rel_display(path, root)}: {n_lines}L (> {args.max_lines}L)", file=sys.stderr)
        return rc

    print(f"PASS [{mode}]: checked {len(targets)} Python file(s), all <= {args.max_lines}L.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
