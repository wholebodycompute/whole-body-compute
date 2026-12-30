# ruff: noqa: BLE001, S110, S112, SIM118, UP006, UP035, UP037, UP045
"""
Blood-Brain Barrier (Organ 05): Monolith Outline LRU/Mmap Cache & Predictive AST Slicer.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_data_dir, wbc_path_env
from whole_body_compute.organs.immune_polyglot import (
    POLYGLOT_EXTENSIONS,
    extract_polyglot_predictive_slice,
    format_polyglot_symbol_outline,
)
from whole_body_compute.organs.slicers.markdown_imports import (
    MARKDOWN_EXTENSIONS,
    _resolve_workspace_imports_footer,
    extract_markdown_heading_map,
    format_markdown_heading_map,
)


def _facade_ast() -> Any:
    facade = sys.modules.get("whole_body_compute.organs.immune_slicers")
    return facade.__dict__.get("ast", ast) if facade is not None else ast


def _facade_get(name: str, default: Any) -> Any:
    facade = sys.modules.get("whole_body_compute.organs.immune_slicers")
    return facade.__dict__.get(name, default) if facade is not None else default


MONOLITH_OUTLINE_CACHE_MAXSIZE = 128

_OUTLINE_MMAP_MEM_CACHE: Dict[Tuple[str, int, int, int, int], str] = {}
_OUTLINE_MMAP_LOCK = threading.Lock()


class MonolithOutlineLRUCache:
    """Thread-safe bounded LRU cache keyed by `(realpath, st_mtime_ns, st_size, discriminator)`."""

    def __init__(self, maxsize: int = MONOLITH_OUTLINE_CACHE_MAXSIZE) -> None:
        self._maxsize = max(1, int(maxsize))
        self._store: "OrderedDict[Tuple[Any, ...], Any]" = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def get(self, key: Tuple[Any, ...]) -> Any:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._hits += 1
                return self._store[key]
            self._misses += 1
            return None

    def set(self, key: Tuple[Any, ...], value: Any) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = value
                return
            self._store[key] = value
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"hits": self._hits, "misses": self._misses, "size": len(self._store), "maxsize": self._maxsize}


_MONOLITH_OUTLINE_CACHE = MonolithOutlineLRUCache(maxsize=MONOLITH_OUTLINE_CACHE_MAXSIZE)


def get_monolith_outline_cache() -> MonolithOutlineLRUCache:
    """Return the process-wide bounded LRU cache for hot monolith outlines and scout digests."""
    return _MONOLITH_OUTLINE_CACHE


def clear_monolith_outline_cache() -> None:
    """Clear the monolith outline LRU cache and in-memory mmap outline mirror."""
    _MONOLITH_OUTLINE_CACHE.clear()
    with _OUTLINE_MMAP_LOCK:
        _OUTLINE_MMAP_MEM_CACHE.clear()


def make_monolith_cache_key(
    path: str | Path,
    discriminator: Any = "outline",
    *,
    stat_result: Optional[os.stat_result] = None,
) -> Optional[Tuple[str, int, int, Any]]:
    """Build `(os.path.realpath(path), st_mtime_ns, st_size, discriminator)` cache key."""
    try:
        real_path = os.path.realpath(str(path))
        st = stat_result if stat_result is not None else os.stat(real_path)
        return (real_path, int(st.st_mtime_ns), int(st.st_size), discriminator)
    except Exception:
        return None


def _get_outline_slab_path(fpath: Path, st_ino: int, max_items: int) -> Optional[Path]:
    try:
        base_dir = (
            wbc_path_env("WBC_RUN_DIR", expanduser=False) or (wbc_data_dir() / "run")
        ) / "ast_outline_slabs"
        key_digest = hashlib.sha256(f"{fpath}:{st_ino}:{max_items}".encode("utf-8", errors="replace")).hexdigest()[:20]
        return base_dir / f"{key_digest}.slab"
    except Exception:
        return None


def _read_outline_mmap_slab(slab_path: Path, st_ino: int, st_mtime_ns: int, st_size: int) -> Optional[str]:
    """Read 16KB page-aligned mmap AST outline cache in <0.1ms without re-parsing large source files."""
    import mmap
    import struct

    try:
        if not slab_path.is_file() or slab_path.is_symlink():
            return None
        fd = os.open(str(slab_path), os.O_RDONLY)
        try:
            f_len = os.fstat(fd).st_size
            if f_len < 32:
                return None
            with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as mm:
                magic, ver, c_ino, c_mtime, c_size, pay_len = struct.unpack("<4sIQQQI", mm[:36])
                if (
                    magic != b"WBCO"
                    or ver != 1
                    or c_ino != (st_ino & 0xFFFFFFFFFFFFFFFF)
                    or c_mtime != (st_mtime_ns & 0xFFFFFFFFFFFFFFFF)
                    or c_size != (st_size & 0xFFFFFFFFFFFFFFFF)
                    or pay_len <= 0
                    or (36 + pay_len) > f_len
                ):
                    return None
                return mm[36 : 36 + pay_len].decode("utf-8", errors="replace")
        finally:
            os.close(fd)
    except Exception:
        return None


def _write_outline_mmap_slab(slab_path: Path, st_ino: int, st_mtime_ns: int, st_size: int, outline_text: str) -> None:
    """Persist AST outline into a 16KB page-aligned file for zero-reparse cross-process mmap reads."""
    import struct

    try:
        payload_bytes = outline_text.encode("utf-8", errors="replace")
        if not payload_bytes or len(payload_bytes) > 256 * 1024:
            return
        slab_path.parent.mkdir(parents=True, exist_ok=True)
        hdr = struct.pack(
            "<4sIQQQI", b"WBCO", 1,
            st_ino & 0xFFFFFFFFFFFFFFFF, st_mtime_ns & 0xFFFFFFFFFFFFFFFF,
            st_size & 0xFFFFFFFFFFFFFFFF, len(payload_bytes),
        )
        raw_total = len(hdr) + len(payload_bytes)
        aligned_total = ((raw_total + 16383) // 16384) * 16384
        pad_len = aligned_total - raw_total
        tmp_p = slab_path.parent / f".{slab_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        fd = os.open(str(tmp_p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(hdr)
                fh.write(payload_bytes)
                if pad_len > 0:
                    fh.write(b"\x00" * pad_len)
                fh.flush()
            os.replace(str(tmp_p), str(slab_path))
        except Exception:
            try:
                tmp_p.unlink(missing_ok=True)
            except Exception:
                pass
    except Exception:
        pass


def _build_fast_file_symbol_outline(
    fpath: Path,
    raw_text: str,
    max_items: int = 26,
) -> str:
    """
    Generate a <3ms zero-LLM AST Symbol Map (for .py) or Section/Heading/Key Outline
    (for .json, .csv, .md, .sql, .yaml, .html, .ts, .js, .log, .jsonl) so agents can
    re-call read_file with exact StartLine/EndLine bounds or run whole_body_compute.local.scout.
    Uses a 16KB page-aligned cross-process `mmap` slab cache keyed by `(st_ino, st_mtime_ns, st_size)`
    on files >= 16KB so ephemeral hook processes never re-parse large ASTs.
    """
    st_sig: Optional[Tuple[int, int, int]] = None
    slab_path: Optional[Path] = None
    lru_key: Optional[Tuple[str, int, int, Any]] = None
    try:
        real_fpath = os.path.realpath(str(fpath))
        st = os.stat(real_fpath)
        if st.st_size == len(raw_text.encode("utf-8", errors="replace")):
            lru_key = (real_fpath, int(st.st_mtime_ns), int(st.st_size), ("outline", int(max_items)))
            hit_lru = _MONOLITH_OUTLINE_CACHE.get(lru_key)
            if isinstance(hit_lru, str):
                return hit_lru
            if len(raw_text) >= 16384:
                st_sig = (int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))
                mem_key = (real_fpath, st_sig[0], st_sig[1], st_sig[2], int(max_items))
                with _OUTLINE_MMAP_LOCK:
                    hit_mem = _OUTLINE_MMAP_MEM_CACHE.get(mem_key)
                if hit_mem is not None:
                    _MONOLITH_OUTLINE_CACHE.set(lru_key, hit_mem)
                    return hit_mem
                if not os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WBC_RUN_DIR"):
                    slab_path = _get_outline_slab_path(fpath, st_sig[0], int(max_items))
                    if slab_path is not None:
                        hit_slab = _read_outline_mmap_slab(slab_path, st_sig[0], st_sig[1], st_sig[2])
                        if hit_slab is not None:
                            _MONOLITH_OUTLINE_CACHE.set(lru_key, hit_slab)
                            with _OUTLINE_MMAP_LOCK:
                                if len(_OUTLINE_MMAP_MEM_CACHE) >= 256:
                                    _OUTLINE_MMAP_MEM_CACHE.clear()
                                _OUTLINE_MMAP_MEM_CACHE[mem_key] = hit_slab
                            return hit_slab
    except Exception:
        st_sig = None
        lru_key = None

    items: List[str] = []
    ext = fpath.suffix.lower()
    parsed_py_tree: Optional[ast.Module] = None

    if ext == ".py":
        try:
            parsed_py_tree = _facade_ast().parse(raw_text)
            for node in parsed_py_tree.body:
                if isinstance(node, ast.ClassDef):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    methods = [
                        f"{m.name}(L{m.lineno}-{getattr(m, 'end_lineno', m.lineno)})"
                        for m in node.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    m_preview = ", ".join(methods[:5])
                    if len(methods) > 5:
                        m_preview += f", +{len(methods) - 5} more"
                    suffix_str = f" -> [{m_preview}]" if m_preview else ""
                    items.append(f"  - class {node.name} (L{node.lineno}-{end_ln}){suffix_str}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    items.append(f"  - def {node.name} (L{node.lineno}-{end_ln})")
                if len(items) >= max_items:
                    break
        except Exception:
            pass

    elif ext == ".json":
        lines = raw_text.splitlines()
        key_re = lazy_compile(r'^\s{1,8}"([^"]+)"\s*:\s*([\{\[\"\d]|true|false|null)')
        for idx, line in enumerate(lines, start=1):
            m = key_re.match(line)
            if m:
                items.append(f'  - L{idx}: key "{m.group(1)}"')
                if len(items) >= max_items:
                    break
        if not items:
            parsed_json: Any = None
            if len(raw_text) <= 2_000_000:
                try:
                    parsed_json = json.loads(raw_text)
                except Exception:
                    parsed_json = None
            if isinstance(parsed_json, dict):
                for k_idx, k_name in enumerate(parsed_json.keys(), start=1):
                    items.append(f'  - key "{k_name}"')
                    if len(items) >= max_items:
                        break
            elif isinstance(parsed_json, list):
                items.append(f"  - JSON Array: {len(parsed_json):,} elements")
                if parsed_json and isinstance(parsed_json[0], dict):
                    sample_keys = list(parsed_json[0].keys())[:10]
                    for sk in sample_keys:
                        items.append(f'  - element key "{sk}"')
                        if len(items) >= max_items:
                            break
            else:
                seen_keys: set[str] = set()
                for m_any in re.finditer(
                    r'"([A-Za-z0-9_.\-:]{1,64})"\s*:\s*(?:[\{\[\"\d\-]|true|false|null)',
                    raw_text[:65536],
                ):
                    k_str = m_any.group(1)
                    if k_str not in seen_keys:
                        seen_keys.add(k_str)
                        items.append(f'  - key "{k_str}"')
                        if len(items) >= max_items:
                            break
        if not items and lines:
            items.append(f"  - JSON Document: {len(lines):,} lines (starts: {lines[0][:60]}...)")

    elif ext == ".jsonl":
        lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        items.append(f"  - JSONL Stream: {len(lines):,} record(s)")
        seen_keys: list[str] = []
        seen_set: set[str] = set()
        for ln in lines[:12]:
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if isinstance(rec, dict):
                for k in rec.keys():
                    ks = str(k)
                    if ks not in seen_set:
                        seen_set.add(ks)
                        seen_keys.append(ks)
        if seen_keys:
            preview = ", ".join(seen_keys[:12])
            if len(seen_keys) > 12:
                preview += f", +{len(seen_keys) - 12} more"
            items.append(f"  - Record keys: {preview}")

    elif ext == ".csv":
        lines = raw_text.splitlines()
        if lines:
            header = lines[0].strip()[:90]
            items.append(f"  - CSV Schema (L1): {header}")
            items.append(f"  - Total Data Rows: {len(lines) - 1:,}")
            if len(lines) > 1:
                items.append(f"  - Sample Row 1 (L2): {lines[1].strip()[:90]}")
            try:
                import csv as _csv_mod
                import io as _io_mod

                reader = _csv_mod.reader(_io_mod.StringIO(raw_text[:262144]))
                raw_hdrs = [h.strip().lstrip("\ufeff").strip("\"'").lower() for h in next(reader, [])]
                if raw_hdrs:
                    apn_idx = next((i for i, h in enumerate(raw_hdrs) if h in ("parcel_id_main", "parcel_id", "apn", "account_number", "pin")), None)
                    debt_idx = next((i for i, h in enumerate(raw_hdrs) if h in ("amount_due_main", "total_due", "amount_due", "balance", "delinquent_balance")), None)
                    seen_apns: set[str] = set()
                    dup_apns = 0
                    qual_debt = 0
                    sampled_rows = 0
                    for r in reader:
                        if not r:
                            continue
                        sampled_rows += 1
                        if apn_idx is not None and apn_idx < len(r):
                            apn_v = re.sub(r"[^A-Z0-9]", "", str(r[apn_idx]).upper())
                            if apn_v:
                                if apn_v in seen_apns:
                                    dup_apns += 1
                                else:
                                    seen_apns.add(apn_v)
                        if debt_idx is not None and debt_idx < len(r):
                            try:
                                dv = float(str(r[debt_idx]).replace("$", "").replace(",", "").strip())
                                if dv >= 3500.0:
                                    qual_debt += 1
                            except Exception:
                                pass
                    if apn_idx is not None or debt_idx is not None:
                        canonical_ok = all(k in raw_hdrs for k in ("parcel_id_main", "owner_name_main", "address_main", "amount_due_main"))
                        items.append(
                            f"  - Stage-0 CSV Digest ({sampled_rows:,} rows sampled): "
                            f"Qualifying Debt (>=$3,500)={qual_debt:,}, Duplicate APNs={dup_apns:,}, Canonical Schema={'YES' if canonical_ok else 'NO'}"
                        )
            except Exception:
                pass

    elif ext in MARKDOWN_EXTENSIONS:
        headings = _facade_get("extract_markdown_heading_map", extract_markdown_heading_map)(raw_text)
        md_map = _facade_get("format_markdown_heading_map", format_markdown_heading_map)(headings, max_items=max_items)
        if md_map:
            items.extend(md_map.splitlines())

    elif ext == ".sql":
        lines = raw_text.splitlines()
        sql_re = lazy_compile(
            r"^\s*(CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+|UNIQUE\s+)?(?:TABLE|INDEX|VIEW|FUNCTION|TRIGGER)|ALTER\s+TABLE|DROP\s+TABLE|INSERT\s+INTO|UPDATE|SELECT|WITH)\b",
            re.IGNORECASE,
        )
        for idx, line in enumerate(lines, start=1):
            m = sql_re.match(line)
            if m:
                items.append(f"  - L{idx}: {line.strip()[:72]}")
                if len(items) >= max_items:
                    break

    elif ext in (".yaml", ".yml"):
        lines = raw_text.splitlines()
        yaml_re = lazy_compile(r"^([a-zA-Z0-9_\-]+)\s*:")
        for idx, line in enumerate(lines, start=1):
            m = yaml_re.match(line)
            if m:
                items.append(f'  - L{idx}: key "{m.group(1)}"')
                if len(items) >= max_items:
                    break

    elif ext in POLYGLOT_EXTENSIONS:
        poly_outline = format_polyglot_symbol_outline(fpath, raw_text, max_items=max_items)
        if poly_outline:
            items.extend(poly_outline.splitlines())

    elif ext in (".c", ".cpp", ".h", ".hpp"):
        lines = raw_text.splitlines()
        cst_re = lazy_compile(
            r"^\s*(?:export\s+)?(?:default\s+)?(?:pub\s+)?(?:async\s+)?"
            r"(class|interface|type|struct|enum|trait|impl|function|fn|func|def)\s+([A-Za-z0-9_<>]+)"
        )
        for idx, line in enumerate(lines, start=1):
            m_cst = cst_re.match(line)
            if m_cst:
                kind, sym_name = m_cst.group(1), m_cst.group(2)
                items.append(f"  - {kind} {sym_name} (L{idx})")
            if len(items) >= max_items:
                break

    if not items:
        lines = raw_text.splitlines()
        header_re = lazy_compile(
            r"^\s*(?:#{1,4}\s+.+|(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|struct|enum|fn|func|def)\s+[A-Za-z0-9_]+|<section\b[^>]*>|<div\s+id=[\"'][^\"']+[\"'])"
        )
        for idx, line in enumerate(lines, start=1):
            if header_re.match(line):
                items.append(f"  - L{idx}: {line.strip()[:76]}")
                if len(items) >= max_items:
                    break
        if not items and lines:
            step = max(1, len(lines) // 8)
            for idx in range(1, len(lines) + 1, step):
                items.append(f"  - L{idx}: {lines[idx - 1].strip()[:72]}")
                if len(items) >= 10:
                    break

    base_outline = (
        "\n".join(items)
        if items
        else "  (No top-level symbols indexed; slice 120-line windows)"
    )
    import_footer_fn = _facade_get("_resolve_workspace_imports_footer", _resolve_workspace_imports_footer)
    import_footer = import_footer_fn(
        fpath=fpath,
        raw_text=raw_text,
        parsed_py_tree=parsed_py_tree,
    )
    result_outline = f"{base_outline}\n{import_footer}" if import_footer else base_outline
    if lru_key is not None:
        _MONOLITH_OUTLINE_CACHE.set(lru_key, result_outline)
    if st_sig is not None:
        mem_key = (os.path.realpath(str(fpath)), st_sig[0], st_sig[1], st_sig[2], int(max_items))
        with _OUTLINE_MMAP_LOCK:
            if len(_OUTLINE_MMAP_MEM_CACHE) >= 256:
                _OUTLINE_MMAP_MEM_CACHE.clear()
            _OUTLINE_MMAP_MEM_CACHE[mem_key] = result_outline
        if slab_path is not None:
            _write_outline_mmap_slab(slab_path, st_sig[0], st_sig[1], st_sig[2], result_outline)
    return result_outline


def _extract_predictive_ast_slice(
    fpath: Path,
    raw_text: str,
    hint_text: str = "",
    max_lines: int = 80,
) -> Optional[Tuple[str, int, int, str]]:
    """
    Extract a high-relevance AST symbol slice (up to max_lines) from raw_text when an
    unbounded read_file is intercepted, matching against hint_text (or top symbol).
    Returns (symbol_name, start_line, end_line, slice_code).
    """
    if not raw_text:
        return None
    ext = fpath.suffix.lower()
    if ext in POLYGLOT_EXTENSIONS:
        return extract_polyglot_predictive_slice(
            fpath=fpath,
            raw_text=raw_text,
            hint_text=hint_text,
            max_lines=max_lines,
        )
    if ext != ".py":
        return None

    lines = raw_text.splitlines()
    if not lines:
        return None

    try:
        tree = _facade_ast().parse(raw_text, filename=str(fpath))
    except Exception:
        return None

    candidates: List[Tuple[str, int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            c_end = getattr(node, "end_lineno", node.lineno)
            candidates.append((node.name, node.lineno, c_end))
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_end = getattr(m, "end_lineno", m.lineno)
                    candidates.append((f"{node.name}.{m.name}", m.lineno, m_end))
                    candidates.append((m.name, m.lineno, m_end))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            f_end = getattr(node, "end_lineno", node.lineno)
            candidates.append((node.name, node.lineno, f_end))

    if not candidates:
        return None

    selected: Optional[Tuple[str, int, int]] = None

    if hint_text:
        hint_clean = hint_text.strip()
        for name, s_ln, e_ln in candidates:
            if re.search(rf"\b{re.escape(name)}\b", hint_clean, re.IGNORECASE):
                selected = (name, s_ln, e_ln)
                break
        if not selected:
            for name, s_ln, e_ln in candidates:
                if name.lower() in hint_clean.lower():
                    selected = (name, s_ln, e_ln)
                    break

    if not selected:
        stem = fpath.stem.lower().replace("_", "")
        for name, s_ln, e_ln in candidates:
            if name.lower().replace("_", "") in stem or stem in name.lower().replace("_", ""):
                selected = (name, s_ln, e_ln)
                break
        if not selected:
            selected = candidates[0]

    if not selected:
        return None

    sym_name, start_line, end_line = selected
    eff_end = min(end_line, start_line + max_lines - 1)
    slice_lines = lines[start_line - 1 : eff_end]
    slice_code = "\n".join(slice_lines)
    return (sym_name, start_line, eff_end, slice_code)


def extract_autoslice_context_header(
    fpath: Path,
    raw_text: str,
    *,
    slice_start: int,
    slice_end: int,
    max_chars: int = 1600,
    include_imports: bool = True,
    include_enclosing: bool = True,
) -> str:
    """
    Build a compact, budget-bounded Python context header for `read_autoslice_window`
    first-slice responses containing:
    1. Enclosing class/function signatures (when `slice_start` lands inside a scope).
    2. Top-level imports not already covered by `[slice_start, slice_end]`.

    Always enforces `len(result) <= max_chars` and returns `""` when nothing is needed
    or the budget is too tight to fit even a header line.
    """
    if not raw_text or max_chars <= 0 or fpath.suffix.lower() != ".py":
        return ""
    lines = raw_text.splitlines()
    if not lines:
        return ""
    try:
        tree = _facade_ast().parse(raw_text, filename=str(fpath))
    except Exception:
        return ""

    s_ln = max(1, int(slice_start))
    e_ln = max(s_ln, int(slice_end))

    enclosing_lines: List[str] = []
    if include_enclosing and s_ln > 1:
        def _walk_enclosing(body: List[ast.stmt]) -> None:
            for node in body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    n_start = int(getattr(node, "lineno", 0) or 0)
                    n_end = int(getattr(node, "end_lineno", n_start) or n_start)
                    if n_start < s_ln <= n_end:
                        first_body_ln = (
                            int(getattr(node.body[0], "lineno", n_start + 1) or (n_start + 1))
                            if node.body
                            else n_start + 1
                        )
                        sig_end = max(n_start, min(n_start + 5, first_body_ln - 1, len(lines)))
                        for idx in range(n_start, sig_end + 1):
                            enclosing_lines.append(f"{idx}: {lines[idx - 1]}")
                        _walk_enclosing(node.body)
                        break

        _walk_enclosing(tree.body)

    import_lines: List[str] = []
    if include_imports:
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                i_start = int(getattr(node, "lineno", 0) or 0)
                i_end = int(getattr(node, "end_lineno", i_start) or i_start)
                if i_start <= 0:
                    continue
                if s_ln <= i_start and i_end <= e_ln:
                    continue
                for idx in range(i_start, min(i_end, len(lines)) + 1):
                    import_lines.append(f"{idx}: {lines[idx - 1]}")

    if not enclosing_lines and not import_lines:
        return ""

    sections: List[str] = []
    remaining = max_chars

    def _fit_section(header: str, body_lines: List[str]) -> str:
        nonlocal remaining
        if not body_lines or remaining <= len(header) + 2:
            return ""
        sep_cost = 1 if sections else 0
        budget = remaining - sep_cost
        if budget <= len(header) + 2:
            return ""
        out_lines = [header]
        used = len(header)
        added = 0
        for ln in body_lines:
            cost = 1 + len(ln)
            if used + cost > budget:
                break
            out_lines.append(ln)
            used += cost
            added += 1
        if added == 0:
            return ""
        remaining -= sep_cost + used
        return "\n".join(out_lines)

    # Enclosing signatures first (small, highest disambiguation value)
    enc_block = _fit_section("# Enclosing signatures:", enclosing_lines)
    if enc_block:
        sections.append(enc_block)
    imp_block = _fit_section("# Top-level imports:", import_lines)
    if imp_block:
        sections.append(imp_block)

    result = "\n".join(sections)
    return result[:max_chars] if len(result) > max_chars else result
