# ruff: noqa: UP006, UP035, UP045
"""
Blood-Brain Barrier (Organ 05): Zero-Index Workspace Imports Footer & Markdown Heading Slicer.
"""

from __future__ import annotations

import ast
import os
import re
import stat
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from whole_body_compute._lazy_regex import lazy_compile


def _facade_ast() -> Any:
    facade = sys.modules.get("whole_body_compute.organs.immune_slicers")
    if facade is not None:
        mod_ast = facade.__dict__.get("ast")
        if mod_ast is not None:
            return mod_ast
    return ast


_JS_TS_IMPORT_EXTENSIONS: Tuple[str, ...] = (
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".astro",
    ".d.ts",
)

_JS_TS_SOURCE_EXTENSIONS: Tuple[str, ...] = (
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".astro",
)

_JS_TS_IMPORT_SPEC_RE = lazy_compile(
    r"""(?:^\s*(?:import|export)\s+(?:type\s+)?(?:[^'"\n;]*?\s+from\s+)?|import\s*\(\s*|require\s*\(\s*)['"]([^'"\n]+)['"]""",
    re.MULTILINE,
)

_STDLIB_MODULES: frozenset[str] = frozenset(getattr(sys, "stdlib_module_names", ()))


_IMPORT_FOOTER_CACHE_MAXSIZE = 256
_IMPORT_FOOTER_CACHE: Dict[Tuple[Any, ...], str] = {}
_IMPORT_FOOTER_LOCK = threading.Lock()
_WORKSPACE_ROOTS_CACHE: Dict[Tuple[str, int], Tuple[Path, List[Path]]] = {}


def _probe_py_module_path(base_dir: Path, parts: List[str]) -> Optional[Path]:
    """Probe `<base>/<parts>.py` or `<base>/<parts>/__init__.py` with bounded stat calls."""
    base_str = str(base_dir)
    if not parts:
        init_s = os.path.join(base_str, "__init__.py")
        return Path(init_s) if os.path.isfile(init_s) else None
    target_s = os.path.join(base_str, *parts)
    py_s = f"{target_s}.py"
    if os.path.isfile(py_s):
        return Path(py_s)
    pyi_s = f"{target_s}.pyi"
    if os.path.isfile(pyi_s):
        return Path(pyi_s)
    init_s = os.path.join(target_s, "__init__.py")
    if os.path.isfile(init_s):
        return Path(init_s)
    return None


def _probe_js_ts_specifier(candidate_base: Path) -> Optional[Path]:
    """Resolve a JS/TS module path on disk including ESM `.js -> .ts/.tsx` and `/index.*`."""
    cand_str = str(candidate_base)
    suffix = candidate_base.suffix
    if suffix in _JS_TS_IMPORT_EXTENSIONS:
        if os.path.isfile(cand_str):
            return candidate_base
        if suffix in (".js", ".jsx", ".mjs", ".cjs"):
            stem_str = cand_str[: -len(suffix)]
            for ts_ext in (".ts", ".tsx", ".d.ts"):
                remapped_s = f"{stem_str}{ts_ext}"
                if os.path.isfile(remapped_s):
                    return Path(remapped_s)
        return None

    for ext in _JS_TS_IMPORT_EXTENSIONS:
        with_ext_s = f"{cand_str}{ext}"
        if os.path.isfile(with_ext_s):
            return Path(with_ext_s)

    if os.path.isdir(cand_str):
        for ext in _JS_TS_IMPORT_EXTENSIONS:
            idx_s = os.path.join(cand_str, f"index{ext}")
            if os.path.isfile(idx_s):
                return Path(idx_s)
    return None


def _discover_workspace_and_search_roots(resolved_file: Path) -> Tuple[Path, List[Path]]:
    """
    Walk upward at most 8 ancestor levels (O(1) stat checks, zero directory traversal)
    to identify the workspace root and Python/TS import roots.
    """
    file_dir = resolved_file.parent
    dir_str = str(file_dir)
    dir_mtime_ns = 0
    try:
        dir_mtime_ns = os.stat(dir_str).st_mtime_ns
    except OSError:
        pass
    cache_key = (dir_str, dir_mtime_ns)
    with _IMPORT_FOOTER_LOCK:
        cached_roots = _WORKSPACE_ROOTS_CACHE.get(cache_key)
    if cached_roots is not None:
        return cached_roots

    workspace_root = file_dir
    search_roots: List[Path] = [file_dir]

    cur = file_dir
    for _ in range(8):
        cur_s = str(cur)
        if os.path.isfile(os.path.join(cur_s, "__init__.py")):
            parent_root = cur.parent
            if parent_root not in search_roots:
                search_roots.append(parent_root)
        if any(
            os.path.exists(os.path.join(cur_s, marker))
            for marker in ("pyproject.toml", "tsconfig.json", "package.json", ".git", "setup.py")
        ):
            workspace_root = cur
            src_s = os.path.join(cur_s, "src")
            if os.path.isdir(src_s):
                src_dir = Path(src_s)
                if src_dir not in search_roots:
                    search_roots.append(src_dir)
            if cur not in search_roots:
                search_roots.append(cur)
            break
        if cur.parent == cur:
            break
        cur = cur.parent

    result = (workspace_root, search_roots)
    with _IMPORT_FOOTER_LOCK:
        if len(_WORKSPACE_ROOTS_CACHE) >= _IMPORT_FOOTER_CACHE_MAXSIZE:
            _WORKSPACE_ROOTS_CACHE.pop(next(iter(_WORKSPACE_ROOTS_CACHE)))
        _WORKSPACE_ROOTS_CACHE[cache_key] = result
    return result


def _collect_top_level_py_import_nodes(tree: ast.Module) -> List[ast.AST]:
    """Extract top-level `import` / `from ... import` nodes (including `if TYPE_CHECKING:`)."""
    nodes: List[ast.AST] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            nodes.append(stmt)
        elif isinstance(stmt, (ast.If, ast.Try)):
            sub_body = list(stmt.body) + list(getattr(stmt, "orelse", []))
            for sub in sub_body:
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    nodes.append(sub)
        if len(nodes) >= 48:
            break
    return nodes


def _resolve_workspace_imports_footer(
    fpath: Path,
    raw_text: str,
    parsed_py_tree: Optional[ast.Module] = None,
    max_files: int = 8,
    max_chars: int = 520,
) -> str:
    """
    Zero-Index Local Import Footer (Organ 05 Phase 3):
    Resolve top-level `.py` and `.ts`/`.tsx`/`.js`/`.jsx` workspace imports directly
    against disk with zero cold-start index, zero SQLite graph, `<= 150` tokens, and `<1ms` latency.
    """
    if not raw_text:
        return ""
    ext = fpath.suffix.lower()
    if ext != ".py" and ext not in _JS_TS_SOURCE_EXTENSIONS:
        return ""
    try:
        abs_self = os.path.abspath(fpath)
        self_st = os.stat(abs_self)
        if not stat.S_ISREG(self_st.st_mode):
            return ""
        parent_dir_s = os.path.dirname(abs_self)
        parent_mtime_ns = os.stat(parent_dir_s).st_mtime_ns
    except OSError:
        return ""

    footer_cache_key = (
        abs_self,
        self_st.st_mtime_ns,
        self_st.st_size,
        parent_mtime_ns,
        len(raw_text),
        hash(raw_text),
        max_files,
        max_chars,
    )
    with _IMPORT_FOOTER_LOCK:
        cached_footer = _IMPORT_FOOTER_CACHE.get(footer_cache_key)
    if cached_footer is not None:
        return cached_footer

    resolved_self = Path(abs_self)
    workspace_root, search_roots = _discover_workspace_and_search_roots(resolved_self)
    resolved_targets: List[Path] = []
    seen_targets: Set[str] = {os.path.normpath(abs_self)}

    def _record(candidate: Optional[Path]) -> None:
        if candidate is None:
            return
        norm_s = os.path.normpath(str(candidate))
        if norm_s not in seen_targets:
            seen_targets.add(norm_s)
            resolved_targets.append(Path(norm_s))

    if ext == ".py":
        tree = parsed_py_tree
        if tree is None:
            try:
                tree = _facade_ast().parse(raw_text)
            except SyntaxError:
                tree = None
        if tree is not None:
            for node in _collect_top_level_py_import_nodes(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = [p for p in alias.name.split(".") if p]
                        if not parts:
                            continue
                        if parts[0] in _STDLIB_MODULES and not os.path.isfile(os.path.join(parent_dir_s, f"{parts[0]}.py")):
                            continue
                        for root in search_roots:
                            hit = _probe_py_module_path(root, parts)
                            if hit is not None:
                                _record(hit)
                                break
                elif isinstance(node, ast.ImportFrom):
                    mod_parts = [p for p in (node.module or "").split(".") if p]
                    if node.level and node.level >= 1:
                        rel_base = resolved_self.parent
                        valid_rel = True
                        for _ in range(node.level - 1):
                            if rel_base.parent == rel_base:
                                valid_rel = False
                                break
                            rel_base = rel_base.parent
                        if not valid_rel:
                            continue
                        mod_hit = _probe_py_module_path(rel_base, mod_parts) if mod_parts else None
                        if mod_hit is not None and mod_hit.name != "__init__.py":
                            _record(mod_hit)
                        else:
                            matched_sub = False
                            for alias in node.names[:16]:
                                if alias.name == "*":
                                    continue
                                sub_hit = _probe_py_module_path(rel_base, [*mod_parts, alias.name])
                                if sub_hit is not None:
                                    _record(sub_hit)
                                    matched_sub = True
                            if not matched_sub and mod_hit is not None:
                                _record(mod_hit)
                    elif mod_parts:
                        if mod_parts[0] in _STDLIB_MODULES and not os.path.isfile(os.path.join(parent_dir_s, f"{mod_parts[0]}.py")):
                            continue
                        for root in search_roots:
                            mod_hit = _probe_py_module_path(root, mod_parts)
                            if mod_hit is not None and mod_hit.name != "__init__.py":
                                _record(mod_hit)
                                break
                            pkg_dir_s = os.path.join(str(root), *mod_parts)
                            if os.path.isdir(pkg_dir_s):
                                matched_sub = False
                                for alias in node.names[:16]:
                                    if alias.name == "*":
                                        continue
                                    sub_hit = _probe_py_module_path(root, [*mod_parts, alias.name])
                                    if sub_hit is not None:
                                        _record(sub_hit)
                                        matched_sub = True
                                if matched_sub:
                                    break
                            if mod_hit is not None:
                                _record(mod_hit)
                                break

    elif ext in _JS_TS_SOURCE_EXTENSIONS:
        scan_window = raw_text[:65536]
        file_dir = resolved_self.parent
        alias_roots = [workspace_root / "src", workspace_root]
        for match in _JS_TS_IMPORT_SPEC_RE.finditer(scan_window):
            spec = match.group(1).strip()
            if not spec:
                continue
            if spec.startswith(("./", "../")):
                _record(_probe_js_ts_specifier(file_dir / spec))
            elif spec.startswith(("@/", "~/")):
                rel_spec = spec[2:]
                for a_root in alias_roots:
                    hit = _probe_js_ts_specifier(a_root / rel_spec)
                    if hit is not None:
                        _record(hit)
                        break

    if not resolved_targets:
        out_footer = ""
    else:
        total_found = len(resolved_targets)
        rel_labels: List[str] = []
        running_chars = 42  # Header prefix allowance
        for target_p in resolved_targets[: max(1, max_files)]:
            try:
                label = target_p.relative_to(workspace_root).as_posix()
            except ValueError:
                try:
                    label = os.path.relpath(target_p, workspace_root).replace("\\", "/")
                except ValueError:
                    label = target_p.name
            next_cost = len(label) + (2 if rel_labels else 0)
            if rel_labels and (running_chars + next_cost) > max_chars:
                break
            rel_labels.append(label)
            running_chars += next_cost

        omitted = total_found - len(rel_labels)
        noun = "file" if total_found == 1 else "files"
        suffix = f" (+{omitted} more)" if omitted > 0 else ""
        out_footer = f"  [Resolved Workspace Imports ({total_found} {noun})]: {', '.join(rel_labels)}{suffix}"

    with _IMPORT_FOOTER_LOCK:
        if len(_IMPORT_FOOTER_CACHE) >= _IMPORT_FOOTER_CACHE_MAXSIZE:
            _IMPORT_FOOTER_CACHE.pop(next(iter(_IMPORT_FOOTER_CACHE)))
        _IMPORT_FOOTER_CACHE[footer_cache_key] = out_footer
    return out_footer


MARKDOWN_EXTENSIONS = frozenset({".md", ".mdx", ".markdown"})
_MD_HEADING_RE = lazy_compile(r"^\s{0,3}(#{1,3})[ \t]+(.+)$")
_MD_FENCE_RE = lazy_compile(r"^\s*(`{3,}|~{3,})(.*)$")


def is_markdown_path(fpath: Path | str) -> bool:
    """Return True if *fpath* has a Markdown extension (`.md`, `.mdx`, `.markdown`)."""
    try:
        return Path(fpath).suffix.lower() in MARKDOWN_EXTENSIONS
    except (TypeError, ValueError):
        return False


def extract_markdown_heading_map(
    text: str,
    *,
    max_level: int = 3,
) -> list[dict[str, Any]]:
    """
    Single-pass `<3ms` Markdown heading extractor for H1/H2/H3 with exact `Lstart-Lend`
    line ranges (1-based inclusive). Strictly respects fenced code blocks (```` ``` ```` and `~~~`)
    so `#` comments inside code fences are ignored.
    """
    if not text:
        return []
    lines = text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return []

    headings: list[dict[str, Any]] = []
    open_stack: list[int] = []
    fence_char: str | None = None
    fence_len = 0
    heading_re = _MD_HEADING_RE
    fence_re = _MD_FENCE_RE

    for idx, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if not stripped:
            continue
        c0 = stripped[0]
        if fence_char is not None:
            if c0 == fence_char:
                m_close = fence_re.match(line)
                if (
                    m_close
                    and m_close.group(1)[0] == fence_char
                    and len(m_close.group(1)) >= fence_len
                    and not m_close.group(2).strip()
                ):
                    fence_char = None
                    fence_len = 0
            continue

        if c0 == "`" or c0 == "~":
            m_open = fence_re.match(line)
            if m_open:
                marker = m_open.group(1)
                rest = m_open.group(2)
                # Backtick fenced code blocks cannot contain backticks in the info string
                if not (marker[0] == "`" and "`" in rest):
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue

        if c0 != "#":
            continue

        m_hdr = heading_re.match(line)
        if not m_hdr:
            continue
        level = len(m_hdr.group(1))
        if level > max_level:
            continue
        title = m_hdr.group(2).strip()
        if title.endswith("#"):
            without_hashes = title.rstrip("#")
            if not without_hashes or without_hashes[-1] in (" ", "\t"):
                title = without_hashes.rstrip(" \t")
        if not title:
            continue

        while open_stack and headings[open_stack[-1]]["level"] >= level:
            prev_idx = open_stack.pop()
            headings[prev_idx]["end_line"] = idx - 1

        headings.append(
            {
                "level": level,
                "title": title,
                "start_line": idx,
                "end_line": total_lines,
            }
        )
        open_stack.append(len(headings) - 1)

    return headings


def format_markdown_heading_map(
    headings: list[dict[str, Any]],
    *,
    max_items: int = 40,
) -> str:
    """Render extracted Markdown headings as a compact indented `Lstart-Lend` TOC."""
    if not headings:
        return ""
    out: list[str] = []
    limit = max(1, int(max_items))
    for h in headings[:limit]:
        level = int(h["level"])
        indent = "  " * (level - 1)
        hashes = "#" * level
        title = str(h["title"])[:76]
        out.append(f"  - {indent}{hashes} {title} (L{h['start_line']}-L{h['end_line']})")
    if len(headings) > limit:
        out.append(f"  - ... (+{len(headings) - limit} more headings)")
    return "\n".join(out)


def slice_markdown_monster_file(
    fpath: Path | str,
    raw_text: str,
    *,
    line_threshold: int = 400,
    byte_threshold: int = 16_384,
    head_lines: int = 40,
    max_headings: int = 40,
) -> dict[str, Any] | None:
    """
    Slice an oversized `.md`/`.mdx` file (`>400` lines or `>16 KB`) into a compact
    Markdown Heading Map (`H1`/`H2`/`H3` titles + exact `Lstart-Lend` ranges + intro head)
    with a 1-line pointer to read only the needed line range or query Foveal Memory.
    Returns `None` if the file is below both thresholds.
    """
    lines = raw_text.splitlines()
    total_lines = len(lines)
    byte_len = len(raw_text.encode("utf-8", errors="replace"))
    if total_lines <= line_threshold and byte_len <= byte_threshold:
        return None

    p = Path(fpath)
    headings = extract_markdown_heading_map(raw_text)
    heading_map = format_markdown_heading_map(headings, max_items=max_headings)
    if not heading_map:
        heading_map = "  (No H1-H3 headings detected; read bounded 120-line windows)"

    head_n = min(total_lines, max(1, int(head_lines)))
    head_buf: list[str] = []
    head_chars = 0
    for ln in lines[:head_n]:
        clipped = (ln[:200] + "...[truncated]") if len(ln) > 200 else ln
        if head_chars + len(clipped) + 1 > 2000 and head_buf:
            break
        head_buf.append(clipped)
        head_chars += len(clipped) + 1
    actual_head_n = len(head_buf)
    head_preview = "\n".join(head_buf)

    content = (
        f"🛡️ Blood-Brain Barrier Context-Tax Gate - Markdown Heading Map (`{p.name}`, {total_lines:,} lines, "
        f"{byte_len / 1024:.1f} KB, {len(headings)} H1-H3 sections):\n"
        f"--- [MARKDOWN HEADING MAP (H1-H3)] ---\n"
        f"{heading_map}\n"
        f"--- [INTRO HEAD (L1-L{actual_head_n})] ---\n"
        f"{head_preview}\n"
        f"👉 Re-read only the needed `Lstart-Lend` line range (`StartLine`/`EndLine` or `offset`/`limit`) "
        f"or query Foveal Memory (`body memory recall`)."
    )
    full_tokens = max(1, byte_len // 4)
    sliced_tokens = max(1, len(content.encode("utf-8", errors="replace")) // 4)
    return {
        "sliced": True,
        "path": str(p),
        "original_lines": total_lines,
        "original_bytes": byte_len,
        "headings": headings,
        "heading_map": heading_map,
        "content": content,
        "direct_tokens_saved": max(0, full_tokens - sliced_tokens),
    }
