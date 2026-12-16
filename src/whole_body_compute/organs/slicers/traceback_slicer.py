# ruff: noqa: BLE001, S110, SIM102, UP006, UP035, UP045
"""
Blood-Brain Barrier (Organ 05): Traceback Source Slicer & Python Inline/Repr Digests.
"""

from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path
from typing import Any, List, Optional, Set, Tuple

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.organs.immune_polyglot import (
    POLYGLOT_EXTENSIONS,
    extract_polyglot_symbols,
    fence_language_for_path,
)


def _facade_ast() -> Any:
    facade = sys.modules.get("whole_body_compute.organs.immune_slicers")
    return facade.__dict__.get("ast", ast) if facade is not None else ast


def _facade_get(name: str, default: Any) -> Any:
    facade = sys.modules.get("whole_body_compute.organs.immune_slicers")
    return facade.__dict__.get(name, default) if facade is not None else default


def _resolve_traceback_source_file(
    raw_path: str,
    log_path: Optional[Path] = None,
) -> Optional[Path]:
    """
    Resolve a source file path referenced in a stack trace or log line to a local filesystem Path.
    Handles absolute paths, relative paths, project-relative suffixes (e.g. src/...),
    and fast basename lookups across project source roots in <0.5ms.
    """
    if not raw_path or raw_path.startswith("<"):
        return None

    raw_clean = raw_path.strip().strip("'\"")
    if not raw_clean:
        return None

    lower_path = raw_clean.lower()
    is_external = any(
        x in lower_path
        for x in ("site-packages", "/lib/python", "/.venv/", "/venv/", "virtualenvs")
    )
    if is_external:
        return None

    p_raw = Path(raw_clean)
    cwd = Path.cwd()

    try:
        if p_raw.is_absolute() and p_raw.is_file():
            return p_raw.resolve()
    except Exception:
        pass

    if log_path:
        try:
            p_log = log_path.parent / raw_clean
            if p_log.is_file():
                return p_log.resolve()
        except Exception:
            pass

    try:
        p_cwd = cwd / raw_clean
        if p_cwd.is_file():
            return p_cwd.resolve()
    except Exception:
        pass

    for anchor in ("src/", "lib/", "tests/"):
        if anchor in raw_clean:
            sub = raw_clean[raw_clean.index(anchor):]
            if log_path:
                try:
                    p_log_sub = log_path.parent / sub
                    if p_log_sub.is_file():
                        return p_log_sub.resolve()
                except Exception:
                    pass
            try:
                p_sub = cwd / sub
                if p_sub.is_file():
                    return p_sub.resolve()
            except Exception:
                pass

    target_name = p_raw.name
    if target_name and "." in target_name:
        ignore_dirs = {
            ".git", ".venv", "venv", "node_modules", "__pycache__",
            ".cache", "dist", "build", ".tox", ".idea", ".vscode",
        }
        search_roots = [cwd]
        if log_path and log_path.parent not in search_roots:
            search_roots.append(log_path.parent)
            if log_path.parent.parent not in search_roots:
                search_roots.append(log_path.parent.parent)

        for base_dir in search_roots:
            if not base_dir.is_dir():
                continue
            for root_prefix in ("src", "lib", "tests", "."):
                check_root = base_dir / root_prefix if root_prefix != "." else base_dir
                if not check_root.is_dir():
                    continue
                for root, dirs, files in os.walk(check_root):
                    dirs[:] = [d for d in dirs if d not in ignore_dirs and not d.startswith(".")]
                    if target_name in files:
                        cand = Path(root) / target_name
                        if cand.is_file():
                            return cand.resolve()

    return None


def _extract_stack_trace_source_slice(
    target_path: Path,
    target_line: int,
    func_name: Optional[str] = None,
    code_expr: Optional[str] = None,
    log_path: Optional[Path] = None,
) -> Optional[str]:
    """
    Extract the exact referenced source code function slice (±20 lines) from target_path,
    enriched with AST symbol detection and the crash frame marked at line L<n>.
    """
    try:
        source_text = target_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    lines = source_text.splitlines()
    n_lines = len(lines)
    if n_lines == 0:
        return None

    target_line = max(1, min(target_line, n_lines))

    func_start: Optional[int] = None
    func_end: Optional[int] = None
    qual_name = func_name or ""
    parent_class: Optional[str] = None

    if target_path.suffix.lower() == ".py":
        try:
            tree = _facade_ast().parse(source_text, filename=str(target_path))
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    c_end = getattr(node, "end_lineno", node.lineno)
                    if node.lineno <= target_line <= c_end:
                        parent_class = node.name
                        for m in node.body:
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                m_end = getattr(m, "end_lineno", m.lineno)
                                if m.lineno <= target_line <= m_end:
                                    func_start = m.lineno
                                    func_end = m_end
                                    qual_name = f"{parent_class}.{m.name}"
                                    break
                        if func_start:
                            break
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    f_end = getattr(node, "end_lineno", node.lineno)
                    if node.lineno <= target_line <= f_end:
                        func_start = node.lineno
                        func_end = f_end
                        qual_name = node.name
                        break

            matched_by_line = qual_name.split(".")[-1] if qual_name else ""
            if func_name and matched_by_line != func_name:
                drift_match = None
                drift_parent = None
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        for m in node.body:
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == func_name:
                                drift_match = m
                                drift_parent = node.name
                                break
                        if drift_match:
                            break
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
                        drift_match = node
                        break

                if drift_match:
                    func_start = drift_match.lineno
                    func_end = getattr(drift_match, "end_lineno", drift_match.lineno)
                    parent_class = drift_parent
                    qual_name = f"{parent_class}.{drift_match.name}" if drift_parent else drift_match.name
                    target_line = func_start
        except Exception:
            pass
    elif target_path.suffix.lower() in POLYGLOT_EXTENSIONS:
        try:
            poly_syms, _ = extract_polyglot_symbols(target_path, source_text, prefer_treesitter=True, include_details=False)
            for s in poly_syms:
                is_multiline_handler = s.kind == "constant" and (s.end_line - s.start_line) >= 5
                if (
                    s.kind not in ("class", "interface", "struct", "enum", "trait", "impl", "object", "type", "constant")
                    or is_multiline_handler
                ):
                    if s.start_line <= target_line <= s.end_line:
                        func_start = s.start_line
                        func_end = s.end_line
                        qual_name = f"{s.parent_class}.{s.name}" if s.parent_class else s.name
                        break
            if func_start is None and func_name:
                short_fn = func_name.split(".")[-1].split("::")[-1]
                for s in poly_syms:
                    if s.name == short_fn and s.kind not in ("class", "interface", "struct", "enum", "trait", "impl"):
                        func_start = s.start_line
                        func_end = s.end_line
                        qual_name = f"{s.parent_class}.{s.name}" if s.parent_class else s.name
                        target_line = func_start
                        break
        except Exception:
            pass

    # Universal statement drift reconciliation:
    if code_expr and code_expr.strip():
        clean_expr = code_expr.strip()
        cur_line = lines[target_line - 1] if 0 <= target_line - 1 < n_lines else ""
        if clean_expr not in cur_line:
            search_min = max(1, target_line - 30)
            search_max = min(n_lines, target_line + 30)
            if func_start and func_end:
                search_min = max(1, min(search_min, func_start))
                search_max = min(n_lines, max(search_max, func_end))

            found = False
            for l_idx in range(search_min, search_max + 1):
                if clean_expr in lines[l_idx - 1]:
                    target_line = l_idx
                    found = True
                    break
            if not found:
                tokens = [
                    t for t in re.findall(r"[A-Za-z0-9_]+", clean_expr)
                    if len(t) >= 3 and t.lower() not in (
                        "self", "def", "return", "true", "false", "none", "function",
                        "const", "let", "var", "async", "await", "import", "export"
                    )
                ]
                if tokens:
                    best_score = 0
                    best_idx = target_line
                    for l_idx in range(search_min, search_max + 1):
                        score = sum(1 for tok in tokens if tok in lines[l_idx - 1])
                        if score > best_score:
                            best_score = score
                            best_idx = l_idx
                    if best_score >= 1:
                        target_line = best_idx

    slice_start = max(1, target_line - 20)
    slice_end = min(n_lines, target_line + 20)

    if func_start is not None and func_start >= target_line - 28:
        slice_start = min(slice_start, func_start)
    if func_end is not None and func_end <= target_line + 28:
        slice_end = max(slice_end, func_end)

    if slice_end - slice_start > 50:
        slice_start = max(1, target_line - 20)
        slice_end = min(n_lines, target_line + 20)

    formatted_lines: List[str] = []
    for l_idx in range(slice_start, slice_end + 1):
        code_line = lines[l_idx - 1]
        if l_idx == target_line:
            formatted_lines.append(f"L{l_idx}: {code_line}  # <--- [CRASH FRAME: L{l_idx}]")
        else:
            formatted_lines.append(f"L{l_idx}: {code_line}")

    rel_path = None
    candidate_roots = [Path.cwd()]
    if log_path:
        candidate_roots.append(log_path.parent)
        if log_path.parent != log_path.parent.parent:
            candidate_roots.append(log_path.parent.parent)

    for root_dir in candidate_roots:
        try:
            rel_path = target_path.relative_to(root_dir)
            break
        except Exception:
            pass

    if rel_path is None:
        rel_path = target_path.name

    fence_lang = fence_language_for_path(target_path)

    header = f"📍 {rel_path}:{target_line}"
    if qual_name:
        header += f" (in `{qual_name}`)"
    header += f" [L{slice_start}-L{slice_end}]:"

    return f"{header}\n```{fence_lang}\n" + "\n".join(formatted_lines) + "\n```"


def _extract_stack_trace_source_slices(
    traceback_blocks: List[str],
    error_lines: List[str],
    log_path: Optional[Path] = None,
    max_slices: int = 2,
) -> List[str]:
    """
    Extract referenced source code slices for frames in traceback_blocks and error_lines.
    Prioritizes innermost (deepest) project frames in reverse call order across
    Python, Node.js/TypeScript, Rust, and Go crash signatures.
    """
    tb_python_pattern = lazy_compile(
        r'File\s+["\'](?P<path>[^"\']+)["\'],\s+line\s+(?P<line>\d+)(?:,\s+in\s+(?P<func>[A-Za-z0-9_<>.]+))?'
    )
    pytest_pattern = lazy_compile(
        r'^(?:L\d+:\s+)?(?P<path>[A-Za-z0-9_./\\-]+\.[a-zA-Z0-9_]+):(?P<line>\d+):\s+in\s+(?P<func>[A-Za-z0-9_<>.]+)'
    )
    node_pattern = lazy_compile(
        r'^\s*(?:L\d+:\s+)?at\s+(?:(?P<func>[A-Za-z0-9_$.<>]+)\s+\((?P<path>[^:\n\r\t()]+):(?P<line>\d+)(?::\d+)?\)|(?P<path_anon>[^:\n\r\t()]+):(?P<line_anon>\d+)(?::\d+)?)'
    )
    rust_pattern = lazy_compile(
        r'(?:panicked at [^,]+,\s+|-->\s+|\d+:\s+)?(?P<path>[A-Za-z0-9_./\\-]+\.rs):(?P<line>\d+)(?::(?P<col>\d+))?(?:\s+-\s+(?P<func>[A-Za-z0-9_:<>]+))?'
    )
    go_pattern = lazy_compile(
        r'^\s*(?:L\d+:\s+)?(?P<path>[A-Za-z0-9_./\\-]+\.go):(?P<line>\d+)(?:\s+\+0x[0-9a-fA-F]+)?'
    )
    generic_bracket_pattern = lazy_compile(
        r'[\(\[](?P<path>[A-Za-z0-9_./\\-]+\.(?:py|ts|tsx|js|jsx|rs|go|c|cpp|h)):(?P<line>\d+)[\)\]]'
    )
    generic_colon_pattern = lazy_compile(
        r'(?:^|\s)(?P<path>[A-Za-z0-9_./\\-]+\.(?:py|ts|tsx|js|jsx|rs|go|c|cpp|h)):(?P<line>\d+)(?::\d+)?'
    )

    candidate_frames: List[Tuple[str, int, Optional[str], Optional[str]]] = []

    for tb_block in traceback_blocks:
        tb_lines = tb_block.splitlines()
        for idx, raw_l in enumerate(tb_lines):
            tb_line = re.sub(r"^L\d+:\s+", "", raw_l)

            m_tb = tb_python_pattern.search(tb_line)
            if m_tb:
                next_expr = None
                if idx + 1 < len(tb_lines):
                    cand = re.sub(r"^L\d+:\s+", "", tb_lines[idx + 1]).strip()
                    if not cand.startswith("File ") and not cand.startswith("Traceback") and not any(cand.startswith(k) for k in ("Error:", "Exception:", "TypeError:", "ValueError:", "OperationalError:")):
                        next_expr = cand
                candidate_frames.append(
                    (m_tb.group("path"), int(m_tb.group("line")), m_tb.group("func"), next_expr)
                )
                continue

            m_py = pytest_pattern.search(tb_line)
            if m_py:
                candidate_frames.append(
                    (m_py.group("path"), int(m_py.group("line")), m_py.group("func"), None)
                )
                continue

            m_node = node_pattern.search(tb_line)
            if m_node:
                p_node = m_node.group("path") or m_node.group("path_anon")
                l_node = m_node.group("line") or m_node.group("line_anon")
                f_node = m_node.group("func")
                if p_node and l_node:
                    candidate_frames.append((p_node, int(l_node), f_node, None))
                    continue

            m_rust = rust_pattern.search(tb_line)
            if m_rust:
                p_rs = m_rust.group("path")
                l_rs = m_rust.group("line")
                f_rs = m_rust.group("func")
                if p_rs and l_rs:
                    candidate_frames.append((p_rs, int(l_rs), f_rs, None))
                    continue

            m_go = go_pattern.search(tb_line)
            if m_go:
                p_go = m_go.group("path")
                l_go = m_go.group("line")
                f_go = None
                if idx > 0:
                    prev = re.sub(r"^L\d+:\s+", "", tb_lines[idx - 1]).strip()
                    if "(" in prev and not prev.startswith(("panic:", "goroutine ", "created by ")):
                        f_go = prev.split("(")[0].strip()
                if p_go and l_go:
                    candidate_frames.append((p_go, int(l_go), f_go, None))
                    continue

    for err_line in error_lines:
        clean_err = re.sub(r"^L\d+:\s+", "", err_line).strip()
        m_node = node_pattern.search(clean_err)
        if m_node:
            p_node = m_node.group("path") or m_node.group("path_anon")
            l_node = m_node.group("line") or m_node.group("line_anon")
            f_node = m_node.group("func")
            if p_node and l_node:
                candidate_frames.append((p_node, int(l_node), f_node, None))
                continue

        m_rust = rust_pattern.search(clean_err)
        if m_rust:
            p_rs = m_rust.group("path")
            l_rs = m_rust.group("line")
            f_rs = m_rust.group("func")
            if p_rs and l_rs:
                candidate_frames.append((p_rs, int(l_rs), f_rs, None))
                continue

        m_go = go_pattern.search(clean_err)
        if m_go:
            p_go = m_go.group("path")
            l_go = m_go.group("line")
            if p_go and l_go:
                candidate_frames.append((p_go, int(l_go), None, None))
                continue

        m_brk = generic_bracket_pattern.search(clean_err)
        if m_brk:
            candidate_frames.append((m_brk.group("path"), int(m_brk.group("line")), None, None))
            continue

        m_col = generic_colon_pattern.search(clean_err)
        if m_col:
            candidate_frames.append((m_col.group("path"), int(m_col.group("line")), None, None))
            continue

    if not candidate_frames:
        return []

    def _is_runtime_path(p: Path) -> bool:
        s = str(p).replace("\\", "/")
        return any(
            ign in s
            for ign in (
                "/.venv/", "/venv/", "/site-packages/", "/node_modules/", "/lib/python",
                "/rustlib/", "/usr/lib/", "/usr/local/Cellar/", "/System/Library/",
            )
        )

    resolved_candidates: List[Tuple[Path, int, Optional[str], Optional[str]]] = []
    seen_targets: Set[Tuple[str, int]] = set()

    resolve_fn = _facade_get("_resolve_traceback_source_file", _resolve_traceback_source_file)
    for path_str, line_num, func_name, code_expr in reversed(candidate_frames):
        resolved = resolve_fn(path_str, log_path=log_path)
        if not resolved:
            continue

        target_key = (str(resolved), line_num)
        if target_key in seen_targets:
            continue
        seen_targets.add(target_key)
        resolved_candidates.append((resolved, line_num, func_name, code_expr))

    project_candidates = [c for c in resolved_candidates if not _is_runtime_path(c[0])]
    ordered_candidates = project_candidates if project_candidates else resolved_candidates

    slice_fn = _facade_get("_extract_stack_trace_source_slice", _extract_stack_trace_source_slice)
    slices: List[str] = []
    for target_path, line_num, func_name, code_expr in ordered_candidates:
        slice_text = slice_fn(
            target_path,
            line_num,
            func_name=func_name,
            code_expr=code_expr,
            log_path=log_path,
        )
        if slice_text:
            slices.append(slice_text)
            if len(slices) >= max_slices:
                break

    return slices


_PY_ERROR_LINE_RE = lazy_compile(
    r"^(?:[A-Za-z_][\w.]*(?:Error|Exception):|SyntaxError:|Command exited with code \d+)"
)


def _build_python_inline_digest(lines: List[str], raw_text: str, max_bytes: int = 8000) -> str:
    """
    Deterministic `python_inline_stdout` digest for `python3 -c` / `uv run python -c`:
    preserves all `Traceback` / error blocks verbatim; otherwise compacts middle lines
    keeping head + tail + line-count marker.
    """
    total_lines = len(lines)
    total_chars = len(raw_text)
    if total_lines <= 1 and total_chars > 6000:
        head_chars = min(1200, max(400, max_bytes // 4))
        tail_chars = min(800, max(300, max_bytes // 6))
        omitted_chars = max(0, total_chars - head_chars - tail_chars)
        return (
            f"{raw_text[:head_chars]}\n"
            f"... [{omitted_chars:,} middle chars omitted; 1 line, {total_chars:,} chars total] ...\n"
            f"{raw_text[-tail_chars:]}"
        )

    # Locate Traceback blocks and preserve them verbatim
    tb_ranges: List[Tuple[int, int]] = []
    idx = 0
    while idx < total_lines:
        if lines[idx].strip().startswith("Traceback (most recent call last):"):
            start = idx
            end = idx + 1
            while end < total_lines:
                s = lines[end].strip()
                if not s:
                    end += 1
                    continue
                if lines[end].startswith((" ", "\t")):
                    end += 1
                    continue
                if s.startswith((
                    "During handling of the above exception",
                    "The above exception was the direct cause",
                    "Traceback (most recent call last):",
                )):
                    end += 1
                    continue
                # Exception line ends this traceback frame
                end += 1
                if end < total_lines and lines[end].strip().startswith((
                    "During handling of the above exception",
                    "The above exception was the direct cause",
                )):
                    continue
                break
            tb_ranges.append((start, end))
            idx = end
        else:
            idx += 1

    if tb_ranges:
        first_tb_start = tb_ranges[0][0]
        head_n = min(10, first_tb_start)
        parts: List[str] = [ln[:240] for ln in lines[:head_n]]
        if first_tb_start > head_n:
            parts.append(f"... [{first_tb_start - head_n:,} preceding lines omitted] ...")
        prev_end = first_tb_start
        for t_start, t_end in tb_ranges:
            if t_start > prev_end:
                parts.append(f"... [{t_start - prev_end:,} intermediate lines omitted] ...")
            parts.extend(lines[t_start:t_end])
            prev_end = t_end
        if prev_end < total_lines:
            rem = total_lines - prev_end
            if rem <= 8:
                parts.extend(ln[:240] for ln in lines[prev_end:])
            else:
                parts.append(f"... [{rem - 5:,} trailing lines omitted] ...")
                parts.extend(ln[:240] for ln in lines[-5:])
        return "\n".join(parts)

    # No traceback: keep head + any standalone error lines in middle + tail + line-count marker
    head_n = min(20, max(8, total_lines // 5))
    tail_n = min(15, max(6, total_lines // 6))
    if head_n + tail_n >= total_lines:
        head_n = max(1, total_lines // 2)
        tail_n = max(0, total_lines - head_n)

    mid_start = head_n
    mid_end = max(mid_start, total_lines - tail_n)
    mid_errors = [
        f"  [L{i + 1}] {lines[i][:240]}"
        for i in range(mid_start, mid_end)
        if _PY_ERROR_LINE_RE.match(lines[i].strip())
    ]
    omitted_lines = max(0, mid_end - mid_start - len(mid_errors))
    out_parts: List[str] = [ln[:240] for ln in lines[:head_n]]
    if omitted_lines > 0:
        out_parts.append(
            f"... [{omitted_lines:,} middle lines omitted; {total_lines:,} lines, {total_chars:,} chars total] ..."
        )
    if mid_errors:
        out_parts.extend(mid_errors[:12])
        if len(mid_errors) > 12:
            out_parts.append(f"... (+{len(mid_errors) - 12} more error lines omitted)")
    if tail_n > 0:
        out_parts.extend(ln[:240] for ln in lines[-tail_n:])
    return "\n".join(out_parts)


def _extract_defaultdict_body(stripped: str) -> Optional[str]:
    """Extract the dict literal argument from a `defaultdict(<factory>, {...})` repr."""
    inner = stripped[len("defaultdict(") : -1]
    depth = 0
    angle_depth = 0
    in_quote: Optional[str] = None
    escaped = False
    for idx, ch in enumerate(inner):
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
        elif ch == "<":
            angle_depth += 1
        elif ch == ">":
            angle_depth = max(0, angle_depth - 1)
        elif ch == "," and depth == 0 and angle_depth == 0:
            return inner[idx + 1 :].strip()
    return None


def _build_python_repr_outline(raw_text: str, max_items: int = 24) -> str:
    """Summarize large Python `repr()` dumps (dict, list, Counter, defaultdict) from `python3 -c`."""
    stripped = raw_text.strip()
    items: List[str] = []
    eval_src = stripped
    wrapper_name = ""
    m_wrap = re.match(r"^(Counter|OrderedDict)\((.*)\)$", stripped, re.DOTALL)
    if m_wrap:
        wrapper_name = m_wrap.group(1)
        eval_src = m_wrap.group(2).strip()
    elif stripped.startswith("defaultdict(") and stripped.endswith(")"):
        body = _extract_defaultdict_body(stripped)
        if body is not None:
            wrapper_name = "defaultdict"
            eval_src = body

    if len(eval_src) <= 524_288:
        try:
            obj = _facade_ast().literal_eval(eval_src)
            kind = wrapper_name or type(obj).__name__
            if isinstance(obj, dict):
                items.append(f"  - Python {kind}: {len(obj):,} key(s)")
                for k in list(obj.keys())[:max_items]:
                    v = obj[k]
                    v_desc = f"{type(v).__name__}({len(v)})" if isinstance(v, (dict, list, tuple, set)) else repr(v)[:48]
                    items.append(f"  - key {repr(k)[:48]} -> {v_desc}")
            elif isinstance(obj, (list, tuple, set)):
                items.append(f"  - Python {kind}: {len(obj):,} element(s)")
                for idx, elem in enumerate(list(obj)[: min(8, max_items)]):
                    items.append(f"  - [{idx}]: {repr(elem)[:90]}")
        except Exception:
            pass

    if not items:
        seen_keys: set[str] = set()
        for m_k in re.finditer(r"['\"]([A-Za-z0-9_.\-:]{1,64})['\"]\s*:", raw_text[:65536]):
            k_str = m_k.group(1)
            if k_str not in seen_keys:
                seen_keys.add(k_str)
                items.append(f"  - key '{k_str}'")
                if len(items) >= max_items:
                    break
    return "\n".join(items) if items else "  (Python literal/repr collection output)"
