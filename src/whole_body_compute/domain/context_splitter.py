"""Deterministic Markdown / CLAUDE.md context splitter.

Splits oversized Markdown context files (e.g. ``CLAUDE.md``, ``AGENTS.md``)
along top-level ``## `` H2 headings into individual files under ``docs/context/``
and replaces the source file with its verbatim preamble plus a compact index
table. Pure Python stdlib - zero LLM calls, zero external dependencies.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

CONTEXT_INDEX_MARKER = "<!-- WBC:CONTEXT-INDEX -->"
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
_H2_HEADING_RE = re.compile(r"^##[ \t]+(.+?)(?:[ \t]+#+[ \t]*)?$")
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_MAX_SLUG_LEN = 60


def _make_slug(title: str, seen: dict[str, int]) -> str:
    """Generate a deterministic, collision-free slug (``a-z0-9-``, max 60 chars)."""
    base = _SLUG_NON_ALNUM_RE.sub("-", title.lower()).strip("-")
    if not base:
        base = "section"
    base = base[:_MAX_SLUG_LEN].rstrip("-") or "section"

    if base not in seen:
        seen[base] = 1
        return base

    counter = seen[base] + 1
    while True:
        suffix = f"-{counter}"
        trimmed_base = base[: _MAX_SLUG_LEN - len(suffix)].rstrip("-") or "section"
        candidate = f"{trimmed_base}{suffix}"
        if candidate not in seen:
            seen[base] = counter
            seen[candidate] = 1
            return candidate
        counter += 1


def _parse_markdown_sections(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Split Markdown text into preamble and top-level H2 sections.

    Strictly ignores ``## `` lines that appear inside fenced code blocks
    delimited by backticks (`````) or tildes (``~~~``).
    """
    lines = text.splitlines(keepends=True)
    preamble_lines: list[str] = []
    raw_sections: list[dict[str, Any]] = []

    in_fence = False
    fence_char = ""
    fence_len = 0

    current: dict[str, Any] | None = None

    for idx, line in enumerate(lines, start=1):
        line_no_nl = line.rstrip("\r\n")

        if in_fence:
            close_re = re.compile(
                rf"^[ ]{{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$"
            )
            if close_re.match(line_no_nl):
                in_fence = False
                fence_char = ""
                fence_len = 0
        else:
            fence_match = _FENCE_OPEN_RE.match(line_no_nl)
            if fence_match:
                marker, info = fence_match.group(1), fence_match.group(2)
                # CommonMark: info strings for backtick fences cannot contain backticks.
                if marker[0] == "~" or "`" not in info:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)

        if not in_fence:
            h2_match = _H2_HEADING_RE.match(line_no_nl)
            if h2_match:
                if current is not None:
                    current["end_line"] = idx - 1
                    raw_sections.append(current)
                current = {
                    "title": h2_match.group(1).strip(),
                    "start_line": idx,
                    "end_line": idx,
                    "lines": [line],
                }
                continue

        if current is None:
            preamble_lines.append(line)
        else:
            current["lines"].append(line)

    if current is not None:
        current["end_line"] = len(lines)
        raw_sections.append(current)

    seen_slugs: dict[str, int] = {}
    sections: list[dict[str, Any]] = []
    for sec in raw_sections:
        content = "".join(sec["lines"])
        slug = _make_slug(sec["title"], seen_slugs)
        sections.append(
            {
                "title": sec["title"],
                "start_line": sec["start_line"],
                "end_line": sec["end_line"],
                "content": content,
                "bytes": len(content.encode("utf-8")),
                "slug": slug,
            }
        )

    return "".join(preamble_lines), sections


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _atomic_write_text(target: Path, content: str) -> None:
    """Write UTF-8 text atomically via a temp file in the same directory."""
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked file: {target}")
    existing_mode = (target.stat().st_mode & 0o777) if target.exists() else 0o644
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, existing_mode)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _create_git_branch(repo_dir: Path, branch: str) -> None:
    """Verify ``repo_dir`` is a clean git worktree and create ``branch``."""
    if not branch or branch.startswith("-"):
        raise ValueError(
            f"Invalid git branch name {branch!r}: must be non-empty and cannot start with '-'"
        )
    ref_check = subprocess.run(
        ["git", "check-ref-format", "--branch", branch],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if ref_check.returncode != 0:
        raise ValueError(f"Invalid git branch name {branch!r}: {ref_check.stderr.strip()}")

    check_repo = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if check_repo.returncode != 0 or check_repo.stdout.strip() != "true":
        raise RuntimeError(f"Directory is not inside a git repository: {repo_dir}")

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0:
        raise RuntimeError(f"Failed to check git status: {status.stderr.strip()}")
    if status.stdout.strip():
        raise RuntimeError(
            "Git working tree is dirty; commit or stash before using --branch"
        )

    checkout = subprocess.run(
        ["git", "checkout", "-b", branch],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if checkout.returncode != 0:
        raise RuntimeError(
            f"Failed to create git branch '{branch}': {checkout.stderr.strip()}"
        )


def _build_index_document(
    preamble: str,
    sections: list[dict[str, Any]],
    rel_out_dir_posix: str,
) -> str:
    """Build the slim index Markdown file preserving the verbatim preamble."""
    rows: list[str] = [
        CONTEXT_INDEX_MARKER,
        (
            f"*Never append new feature specs or runbooks directly to this file; "
            f"add a file under `{rel_out_dir_posix}/` and add one row to the index below.*"
        ),
        "",
        "| Section | Size | File |",
        "| --- | ---: | --- |",
    ]

    for sec in sections:
        escaped_title = sec["title"].replace("|", "\\|")
        size_str = _format_size(sec["bytes"])
        rel_file = f"{rel_out_dir_posix}/{sec['slug']}.md"
        rows.append(f"| {escaped_title} | {size_str} | [{rel_file}]({rel_file}) |")

    index_block = "\n".join(rows) + "\n"

    if not preamble:
        return index_block
    if preamble.endswith("\n\n"):
        return preamble + index_block
    if preamble.endswith("\n"):
        return preamble + "\n" + index_block
    return preamble + "\n\n" + index_block


def analyze_context_file(
    path: Path | str,
    *,
    max_kb: float = 15.0,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Analyze a Markdown context file and produce a deterministic split plan."""
    source_path = Path(path)
    resolved_out_dir = (
        Path(out_dir) if out_dir is not None else source_path.parent / "docs" / "context"
    )

    text = source_path.read_text(encoding="utf-8", errors="replace")
    size_bytes = len(text.encode("utf-8"))
    max_bytes = int(max_kb * 1024)

    preamble, sections = _parse_markdown_sections(text)
    preamble_bytes = len(preamble.encode("utf-8"))
    needs_split = size_bytes > max_bytes and len(sections) > 0

    return {
        "source_path": str(source_path),
        "size_bytes": size_bytes,
        "max_bytes": max_bytes,
        "needs_split": needs_split,
        "preamble_bytes": preamble_bytes,
        "section_count": len(sections),
        "out_dir": str(resolved_out_dir),
        "sections": sections,
    }


def split_context_file(
    path: Path | str,
    *,
    out_dir: Path | str | None = None,
    max_kb: float = 15.0,
    dry_run: bool = False,
    branch: str | None = None,
) -> dict[str, Any]:
    """Split an oversized Markdown context file into per-section docs + index."""
    source_path = Path(path)
    resolved_out_dir = (
        Path(out_dir) if out_dir is not None else source_path.parent / "docs" / "context"
    )

    text = source_path.read_text(encoding="utf-8", errors="replace")
    bytes_before = len(text.encode("utf-8"))
    max_bytes = int(max_kb * 1024)

    preamble, sections = _parse_markdown_sections(text)
    already_indexed_and_small = (
        CONTEXT_INDEX_MARKER in text and bytes_before <= max_bytes
    )
    needs_split = (
        not already_indexed_and_small
        and bytes_before > max_bytes
        and len(sections) > 0
    )

    if not needs_split:
        return {
            "changed": False,
            "dry_run": dry_run,
            "source_path": str(source_path),
            "out_dir": str(resolved_out_dir),
            "branch": branch,
            "bytes_before": bytes_before,
            "bytes_after": bytes_before,
            "bytes_saved": 0,
            "tokens_saved_per_turn": 0,
            "sections_extracted": 0,
            "extracted_files": [],
        }

    rel_out_dir = Path(
        os.path.relpath(resolved_out_dir.resolve(), source_path.resolve().parent)
    ).as_posix()

    new_index_text = _build_index_document(preamble, sections, rel_out_dir)
    bytes_after = len(new_index_text.encode("utf-8"))
    bytes_saved = max(0, bytes_before - bytes_after)
    tokens_saved_per_turn = max(0, (bytes_before - bytes_after) // 4)

    extracted_files: list[dict[str, Any]] = []
    for sec in sections:
        dest_file = resolved_out_dir / f"{sec['slug']}.md"
        extracted_files.append(
            {
                "title": sec["title"],
                "path": str(dest_file),
                "bytes": sec["bytes"],
            }
        )

    if not dry_run:
        if source_path.is_symlink():
            raise ValueError(f"Refusing to overwrite symlinked source file: {source_path}")
        if resolved_out_dir.is_symlink():
            raise ValueError(f"Refusing to write into symlinked output directory: {resolved_out_dir}")
        for sec in sections:
            dest_file = resolved_out_dir / f"{sec['slug']}.md"
            if dest_file.is_symlink():
                raise ValueError(f"Refusing to overwrite symlinked output file: {dest_file}")

        if branch:
            _create_git_branch(source_path.resolve().parent, branch)

        resolved_out_dir.mkdir(parents=True, exist_ok=True)
        for sec in sections:
            dest_file = resolved_out_dir / f"{sec['slug']}.md"
            _atomic_write_text(dest_file, sec["content"])

        _atomic_write_text(source_path, new_index_text)

    return {
        "changed": not dry_run,
        "dry_run": dry_run,
        "source_path": str(source_path),
        "out_dir": str(resolved_out_dir),
        "branch": branch,
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "bytes_saved": bytes_saved,
        "tokens_saved_per_turn": tokens_saved_per_turn,
        "sections_extracted": len(sections),
        "extracted_files": extracted_files,
    }


def render_split_report(receipt: dict[str, Any]) -> str:
    """Render a concise, readable CLI summary from a split receipt."""
    source_path = receipt.get("source_path", "")
    out_dir = receipt.get("out_dir", "")
    bytes_before = int(receipt.get("bytes_before", 0))
    bytes_after = int(receipt.get("bytes_after", 0))
    bytes_saved = int(receipt.get("bytes_saved", 0))
    tokens_saved = int(receipt.get("tokens_saved_per_turn", 0))
    sections_extracted = int(receipt.get("sections_extracted", 0))
    branch = receipt.get("branch")

    if receipt.get("dry_run") and sections_extracted > 0:
        status = "DRY-RUN (no files written)"
    elif receipt.get("changed"):
        status = "SPLIT COMPLETE"
    else:
        status = "NO-OP (already within budget)"

    lines = [
        f"Context Split [{status}]: {source_path}",
        (
            f"  Size: {_format_size(bytes_before)} -> {_format_size(bytes_after)} "
            f"(saved {_format_size(bytes_saved)}, ~{tokens_saved} tokens/turn)"
        ),
        f"  Sections extracted: {sections_extracted} -> {out_dir}",
    ]
    if branch:
        lines.append(f"  Branch: {branch}")
    return "\n".join(lines)
