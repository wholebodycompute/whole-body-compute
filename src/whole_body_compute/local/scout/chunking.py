# ruff: noqa: BLE001, S110
"""
Deterministic AST, .pyi skeleton, JSONL semantic, and trace/log chunking for ReconScout.
"""

from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

from whole_body_compute.core.env import wbc_env
from whole_body_compute.local.symbols import SymbolRecord, _tokenize_query
from whole_body_compute.local.trace_parser import (
    extract_error_line,
    extract_js_frames,
    extract_python_frames,
    parse_traceback,
)

from .models_and_budget import (
    _LOG_AIRLOCK_ERROR_QUERY_RE,
    _SCOUT_PROSE_LOG_CTX,
    CODE_EXTENSIONS,
    LOG_EXTENSIONS,
    SCOUT_BUDGET_CHARS,
    _normalize_scout_query_scope,
)


class ReconScoutChunkingMixin:
    """Mixin providing deterministic AST, .pyi skeleton, JSONL, and log chunk selection."""

    CODE_EXTENSIONS = CODE_EXTENSIONS
    LOG_EXTENSIONS = LOG_EXTENSIONS

    _JSONL_STOPWORDS = frozenset({
        "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
        "what", "when", "where", "which", "who", "how", "why", "did", "does",
        "can", "could", "would", "should", "have", "has", "had", "into", "about",
        "find", "show", "get", "list", "summarize", "file", "jsonl",
    })

    def _is_log_or_trace(self, content: str, target_path: str) -> bool:
        ext = Path(target_path).suffix.lower()
        if ext in self.LOG_EXTENSIONS:
            return True
        if ext in self.CODE_EXTENSIONS:
            return False
        if "Traceback (most recent call last):" in content:
            return True
        return bool(
            re.search(
                r"^(?:\d{4}-\d{2}-\d{2}|\[\d+|\w+\s+\d+\s+\d{2}:\d{2}:\d{2}).*\b(?:ERROR|CRITICAL|EXCEPTION|FATAL)\b",
                content,
                re.MULTILINE,
            )
        )

    def _is_prose_or_log_target(self, content: str, target_path: str) -> bool:
        """Return True for prose/documentation/crash-log targets suitable for specialist routing."""
        ext = Path(target_path).suffix.lower() if target_path else ""
        if ext in {".md", ".txt", ".rst", ".ips", ".log", ".jsonl"}:
            return True
        return self._is_log_or_trace(content, target_path)

    def _infer_prose_or_log_from_prompt(self, prompt: str) -> bool:
        ctx_val = _SCOUT_PROSE_LOG_CTX.get()
        if ctx_val is not None:
            return ctx_val
        m = re.search(r"^Target:\s*([^\n]+)", prompt, re.MULTILINE)
        target_line = m.group(1).strip() if m else ""
        if target_line:
            target_line = re.sub(r"\s+\(\d+\s+bytes,.*$", "", target_line)
            target_line = target_line.removesuffix(" [Airlock selective slice]").strip()
        return self._is_prose_or_log_target(prompt, target_line)

    def _render_in_memory_skeleton(
        self,
        content: str,
        target_path: str,
        symbols: list[SymbolRecord],
    ) -> str:
        """Render a deterministic .pyi skeleton directly from in-memory content & symbols."""
        p = Path(target_path)
        if not symbols and p.is_file():
            try:
                return self.symbol_index.render_skeleton(p)
            except Exception:
                pass

        sym_memories: dict[str, list[str]] = {}
        if not os.environ.get("PYTEST_CURRENT_TEST") or wbc_env("WBC_DATA_DIR", strip=True) is not None:
            try:
                from whole_body_compute.local.dot_memory import get_dot_store

                sym_memories = get_dot_store().get_symbol_memories(
                    str(target_path), [s.name for s in symbols]
                )
            except Exception:
                sym_memories = {}

        out_lines = [f"# .pyi Airlock Skeleton: {p.name}"]
        for file_lesson in sym_memories.get("__file__", []):
            out_lines.append(f"# memory [file]: {file_lesson}")
        for s in symbols:
            if s.kind == "constant":
                out_lines.append(f"{s.signature or s.name}  # [L{s.start_line}-L{s.end_line}]")
            elif s.kind == "class":
                out_lines.append(f"\n{s.signature or ('class ' + s.name)}:  # [L{s.start_line}-L{s.end_line}]")
                if s.docstring:
                    out_lines.append(f'    """{s.docstring}"""')
                for cls_l in sym_memories.get(s.name, []):
                    out_lines.append(f"    # memory: {cls_l}")
            elif s.parent_class:
                out_lines.append(f"    {s.signature or ('def ' + s.name)}: ...  # [L{s.start_line}-L{s.end_line}]")
                if s.callees:
                    out_lines.append(f"        # callees: {', '.join(s.callees)}")
                if s.invariants:
                    out_lines.append(f"        # invariants: {', '.join(s.invariants)}")
                qual_s = f"{s.parent_class}.{s.name}"
                m_lessons: list[str] = []
                for l_str in sym_memories.get(qual_s, []) + sym_memories.get(s.name, []):
                    if l_str not in m_lessons:
                        m_lessons.append(l_str)
                for m_l in m_lessons:
                    out_lines.append(f"        # memory: {m_l}")
            else:
                out_lines.append(f"\n{s.signature or ('def ' + s.name)}: ...  # [L{s.start_line}-L{s.end_line}]")
                if s.docstring:
                    out_lines.append(f'    """{s.docstring}"""')
                if s.callees:
                    out_lines.append(f"    # callees: {', '.join(s.callees)}")
                if s.invariants:
                    out_lines.append(f"    # invariants: {', '.join(s.invariants)}")
                for fn_l in sym_memories.get(s.name, []):
                    out_lines.append(f"    # memory: {fn_l}")
        return "\n".join(out_lines)

    def select_deterministic_chunks(
        self,
        content: str,
        target_path: str,
        query: str,
        max_chars: int = 16_000,
        symbols: list[SymbolRecord] | None = None,
        budget: str | None = None,
    ) -> tuple[str, bool, list[str]]:
        """Eliminate Donut-Hole truncation by deterministically selecting high-signal chunks."""
        if not content:
            return "", False, []

        if self._is_log_or_trace(content, target_path):
            if self._is_jsonl_semantic_query(target_path, query):
                return self._select_jsonl_semantic_chunks(
                    content, target_path, query, max_chars=max_chars
                )
            return self._select_log_chunks(content, target_path, query, max_chars=max_chars)

        return self._select_code_chunks(
            content, target_path, query, max_chars=max_chars, symbols=symbols, budget=budget
        )

    def _select_code_chunks(
        self,
        content: str,
        target_path: str,
        query: str,
        max_chars: int = 16_000,
        symbols: list[SymbolRecord] | None = None,
        budget: str | None = None,
    ) -> tuple[str, bool, list[str]]:
        p = Path(target_path)
        ext = p.suffix.lower()
        lines = content.splitlines()
        total_lines = len(lines)

        if symbols is None:
            symbols = []
            if ext == ".py" or not ext:
                try:
                    tree = ast.parse(content, filename=str(p))
                    symbols = self.symbol_index._extract_ast_symbols(p, tree)
                except SyntaxError as exc:
                    lineno = exc.lineno or 1
                    start_ln = max(1, lineno - 25)
                    end_ln = min(total_lines, lineno + 25)
                    window_lines = [
                        f"# [SYNTAX ERROR FAIL-OPEN WINDOW] {p.name}",
                        f"# SyntaxError at line {lineno}: {exc.msg}",
                        f"# Showing raw lines [L{start_ln}-L{end_ln}] around line {lineno}:",
                    ]
                    for idx in range(start_ln, end_ln + 1):
                        marker = ">>> " if idx == lineno else "    "
                        window_lines.append(f"{marker}L{idx}: {lines[idx - 1]}")
                    return "\n".join(window_lines)[:max_chars], True, [f"SyntaxError@L{lineno}"]
                except Exception:
                    symbols = []
            else:
                symbols = self.symbol_index._parse_regex_fallback(p, content)

        if not symbols:
            if len(content) <= max_chars:
                return content, False, []
            half = max_chars // 2 - 100
            return content[:half] + "\n... [truncated] ...\n" + content[-half:], True, []

        query_tokens = _tokenize_query(query)
        direct_scores: dict[int, float] = {}

        for idx, sym in enumerate(symbols):
            score = 0.0
            name_low = sym.name.lower()
            name_parts = set(name_low.split("_"))
            sig_low = sym.signature.lower()
            doc_low = sym.docstring.lower()
            inv_low = " ".join(sym.invariants).lower()
            callees_low = {c.lower() for c in sym.callees}

            s_start = max(1, sym.start_line)
            s_end = min(total_lines, max(s_start, sym.end_line))
            body_text = "\n".join(lines[s_start - 1 : s_end]).lower()

            for tok in query_tokens:
                if tok == name_low or tok in name_parts:
                    score += 15.0
                elif tok in name_low:
                    score += 8.0
                if sym.parent_class and tok in sym.parent_class.lower():
                    score += 3.5
                if tok in sig_low:
                    score += 4.0
                if tok in doc_low:
                    score += 3.5
                if tok in callees_low:
                    score += 3.0
                if tok in inv_low:
                    score += 2.5
                if tok in body_text:
                    score += 2.5

            if sym.kind == "class":
                score *= 0.3
            elif sym.kind == "constant":
                score *= 0.25
            direct_scores[idx] = score

        # 2-hop decayed callee / caller neighborhood propagation
        final_scores: dict[int, float] = dict(direct_scores)
        name_map: dict[str, list[int]] = {}
        for idx, sym in enumerate(symbols):
            name_map.setdefault(sym.name, []).append(idx)

        callers_map: dict[str, list[int]] = {}
        for caller_idx, other in enumerate(symbols):
            for c_name in other.callees:
                callers_map.setdefault(c_name, []).append(caller_idx)

        for idx, sym in enumerate(symbols):
            base = direct_scores.get(idx, 0.0)
            if base <= 0:
                continue
            hop1_callees: set[int] = set()
            hop1_callers: set[int] = set()
            for callee in sym.callees:
                for c_idx in name_map.get(callee, []):
                    if c_idx != idx:
                        hop1_callees.add(c_idx)
                        final_scores[c_idx] = final_scores.get(c_idx, 0.0) + (base * 0.30)
            for caller_idx in callers_map.get(sym.name, []):
                if caller_idx != idx:
                    hop1_callers.add(caller_idx)
                    final_scores[caller_idx] = final_scores.get(caller_idx, 0.0) + (base * 0.25)

            hop1_all = hop1_callees | hop1_callers
            hop2_seen_callees: set[int] = set()
            hop2_seen_callers: set[int] = set()
            for h_idx in hop1_all:
                h_sym = symbols[h_idx]
                for h_callee in h_sym.callees:
                    for c2_idx in name_map.get(h_callee, []):
                        if c2_idx != idx and c2_idx not in hop1_all and c2_idx not in hop2_seen_callees:
                            hop2_seen_callees.add(c2_idx)
                            final_scores[c2_idx] = final_scores.get(c2_idx, 0.0) + (base * 0.12)
                for r2_idx in callers_map.get(h_sym.name, []):
                    if r2_idx != idx and r2_idx not in hop1_all and r2_idx not in hop2_seen_callers:
                        hop2_seen_callers.add(r2_idx)
                        final_scores[r2_idx] = final_scores.get(r2_idx, 0.0) + (base * 0.10)

        ranked = sorted(
            range(len(symbols)),
            key=lambda i: (
                final_scores.get(i, 0.0),
                1 if symbols[i].kind not in ("class", "constant") else 0,
                -symbols[i].start_line,
            ),
            reverse=True,
        )

        is_compact = (budget == "compact") or (
            budget is None and max_chars <= SCOUT_BUDGET_CHARS["compact"]
        )

        if is_compact:
            positive_ranked = [i for i in ranked if final_scores.get(i, 0.0) > 0]
            outline_indices = positive_ranked[:6] if positive_ranked else ranked[:4]
            selected_idx_set: set[int] = set(outline_indices)
            needed_classes: set[str] = {
                symbols[i].parent_class for i in outline_indices if symbols[i].parent_class
            }
            if needed_classes:
                for idx, sym in enumerate(symbols):
                    if sym.kind == "class" and sym.name in needed_classes:
                        selected_idx_set.add(idx)
            outline_symbols = [symbols[i] for i in sorted(selected_idx_set)]
            skeleton = self._render_in_memory_skeleton(content, target_path, outline_symbols)
            if len(outline_symbols) < len(symbols):
                skeleton = (
                    f"# [compact outline: {len(outline_symbols)}/{len(symbols)} symbols]\n"
                    + skeleton
                )
            skel_budget = min(max(300, int(max_chars * 0.30)), 1_000)
        else:
            skeleton = self._render_in_memory_skeleton(content, target_path, symbols)
            skel_budget = max(600, int(max_chars * 0.35))

        if len(skeleton) > skel_budget:
            skeleton = skeleton[:skel_budget] + "\n# ... [.pyi skeleton condensed]"

        sections: list[str] = [
            "### .pyi Contract Header",
            skeleton,
            "### Highest-Scoring AST Slices",
        ]
        used_chars = sum(len(s) + 2 for s in sections)
        included_symbols: list[str] = []
        func_candidates = [
            i for i in ranked if symbols[i].kind not in ("class", "constant")
        ] or ranked
        max_slices = 2 if is_compact else len(func_candidates)

        for idx in func_candidates:
            if len(included_symbols) >= max_slices:
                break
            sym = symbols[idx]
            s_start = max(1, sym.start_line)
            s_end = min(total_lines, max(s_start, sym.end_line))
            qual_name = f"{sym.parent_class}.{sym.name}" if sym.parent_class else sym.name

            block_lines = [
                f"# AST Symbol: {qual_name} [L{s_start}-L{s_end}] (score={final_scores.get(idx, 0.0):.1f})"
            ]
            for ln in range(s_start, s_end + 1):
                block_lines.append(f"L{ln}: {lines[ln - 1]}")
            block_str = "\n".join(block_lines)

            if used_chars + len(block_str) + 2 > max_chars:
                if not included_symbols:
                    avail = max(200, max_chars - used_chars - 24)
                    if len(block_str) > avail:
                        trimmed_lines: list[str] = []
                        acc = 0
                        for bl in block_lines:
                            if trimmed_lines and acc + len(bl) + 1 > avail:
                                break
                            trimmed_lines.append(bl)
                            acc += len(bl) + 1
                        block_str = "\n".join(trimmed_lines)[:avail]
                    sections.append(block_str)
                    used_chars += len(block_str) + 2
                    included_symbols.append(sym.name)
                break

            sections.append(block_str)
            used_chars += len(block_str) + 2
            included_symbols.append(sym.name)
            if len(included_symbols) >= 6 and final_scores.get(idx, 0.0) <= 0:
                break

        chunked = "\n\n".join(sections)
        was_truncated = len(content) > max_chars or len(included_symbols) < len(func_candidates)
        return chunked[:max_chars], was_truncated, included_symbols

    @staticmethod
    def _is_jsonl_semantic_query(target_path: str, query: str) -> bool:
        if Path(str(target_path)).suffix.lower() != ".jsonl":
            return False
        if _normalize_scout_query_scope(query) == "default":
            return False
        return not _LOG_AIRLOCK_ERROR_QUERY_RE.search(query or "")

    def _select_jsonl_semantic_chunks(
        self,
        content: str,
        target_path: str,
        query: str,
        max_chars: int = 16_000,
    ) -> tuple[str, bool, list[str]]:
        """Select tail + query-keyword-matching JSONL lines for non-error semantic queries."""
        lines = content.splitlines()
        total_lines = len(lines)
        if not lines:
            return "", False, []

        raw_tokens = _tokenize_query(query)
        query_tokens = [
            t for t in raw_tokens if len(t) >= 3 and t not in self._JSONL_STOPWORDS
        ] or raw_tokens
        per_line_cap = max(280, max_chars // 3)

        def _fmt_line(ln_num: int, text: str) -> str:
            cleaned = text.strip()
            if len(cleaned) > per_line_cap:
                half = max(100, (per_line_cap - 15) // 2)
                cleaned = f"{cleaned[:half]} ... {cleaned[-half:]}"
            return f"L{ln_num}: {cleaned}"

        header = f"### JSONL Semantic Slices for `{Path(target_path).name}` ({total_lines} lines)"
        tail_budget = max(400, int((max_chars - len(header) - 120) * 0.5))
        tail_entries: list[tuple[int, str]] = []
        tail_chars = 0
        for idx in range(total_lines - 1, -1, -1):
            ln_num = idx + 1
            fmt = _fmt_line(ln_num, lines[idx])
            if tail_entries and tail_chars + len(fmt) + 1 > tail_budget:
                break
            if not tail_entries and len(fmt) > tail_budget:
                fmt = fmt[: max(120, tail_budget - 4)] + " ..."
            tail_entries.append((ln_num, fmt))
            tail_chars += len(fmt) + 1
            if len(tail_entries) >= 30:
                break
        tail_entries.reverse()
        tail_start_ln = tail_entries[0][0] if tail_entries else total_lines + 1

        markers: list[str] = []
        scored_earlier: list[tuple[int, int, str]] = []
        for idx, raw_ln in enumerate(lines):
            ln_num = idx + 1
            low_ln = raw_ln.lower()
            hits = sum(1 for tok in query_tokens if tok in low_ln) if query_tokens else 0
            if hits > 0:
                if ln_num >= tail_start_ln:
                    if len(markers) < 15:
                        markers.append(f"L{ln_num}")
                else:
                    scored_earlier.append((hits, ln_num, _fmt_line(ln_num, raw_ln)))

        scored_earlier.sort(key=lambda item: (item[0], item[1]), reverse=True)
        tail_section_header = f"### Tail JSONL Lines [L{tail_start_ln}-L{total_lines}]"
        tail_block = "\n".join([tail_section_header, *(fmt for _, fmt in tail_entries)])

        reserved_chars = len(header) + len(tail_block) + 48
        match_budget = max(0, max_chars - reserved_chars)
        chosen_matches: list[tuple[int, str]] = []
        match_chars = 0
        for _, ln_num, fmt in scored_earlier:
            if match_chars + len(fmt) + 1 > match_budget:
                continue
            chosen_matches.append((ln_num, fmt))
            match_chars += len(fmt) + 1
            if len(chosen_matches) >= 24:
                break
        chosen_matches.sort(key=lambda item: item[0])

        for ln_num, _ in chosen_matches:
            if len(markers) < 15:
                markers.append(f"L{ln_num}")

        if not chosen_matches and tail_start_ln > 1:
            spare_budget = max(0, max_chars - (len(header) + len(tail_block) + 32))
            extra_tail: list[tuple[int, str]] = []
            extra_chars = 0
            for idx in range(tail_start_ln - 2, -1, -1):
                ln_num = idx + 1
                fmt = _fmt_line(ln_num, lines[idx])
                if extra_chars + len(fmt) + 1 > spare_budget:
                    break
                extra_tail.append((ln_num, fmt))
                extra_chars += len(fmt) + 1
                if len(extra_tail) >= 30:
                    break
            if extra_tail:
                extra_tail.reverse()
                tail_entries = extra_tail + tail_entries
                tail_start_ln = tail_entries[0][0]
                tail_block = "\n".join(
                    [f"### Tail JSONL Lines [L{tail_start_ln}-L{total_lines}]", *(fmt for _, fmt in tail_entries)]
                )

        sections = [header]
        if chosen_matches:
            sections.append(
                "\n".join(["### Query-Matched JSONL Lines", *(fmt for _, fmt in chosen_matches)])
            )
        sections.append(tail_block)

        out_text = "\n\n".join(sections)
        included_count = len(chosen_matches) + len(tail_entries)
        was_truncated = len(content) > max_chars or included_count < total_lines
        return out_text[:max_chars], was_truncated, markers

    def _select_log_chunks(
        self,
        content: str,
        target_path: str,
        query: str,
        max_chars: int = 16_000,
    ) -> tuple[str, bool, list[str]]:
        """Use trace_parser + reverse-tail sliding-window deduplication across the entire file."""
        lines = content.splitlines()
        total_lines = len(lines)
        parsed = parse_traceback(content, fallback_target=target_path)
        py_frames = extract_python_frames(content)
        js_frames = extract_js_frames(content)
        err_type, err_msg = extract_error_line(content)

        markers: list[str] = []
        header_lines = [f"### Trace & Log Digest for `{Path(target_path).name}` ({total_lines} lines)"]
        if err_type or parsed.error_type:
            et = err_type or parsed.error_type
            em = err_msg or parsed.error_message or ""
            header_lines.append(f"- Primary Error: `{et}: {em}`")
            markers.append(f"{et}: {em}"[:80])
        if parsed.target_file:
            loc = f"{parsed.target_file}:{parsed.line_number}" if parsed.line_number else parsed.target_file
            header_lines.append(f"- Deepest User Target: `{loc}`")
            markers.append(loc)
        if parsed.instruction:
            header_lines.append(f"- Actionable Instruction: {parsed.instruction}")

        unique_frames: list[str] = []
        seen_frames: set[tuple[str, int]] = set()
        for fp, ln in reversed(py_frames + js_frames):
            if (fp, ln) not in seen_frames:
                seen_frames.add((fp, ln))
                unique_frames.append(f"{fp}:L{ln}")
                if f"{Path(fp).name}:L{ln}" not in markers:
                    markers.append(f"{Path(fp).name}:L{ln}")
                if len(unique_frames) >= 12:
                    break
        if unique_frames:
            header_lines.append("- Unique Stack Frames (tail-first): " + ", ".join(unique_frames))

        incident_meta: dict[str, str] = {}
        verbatim_errors: list[str] = []
        seen_verbatim_sigs: set[str] = set()
        high_sev_markers = (
            "[error]", " error ", "error:", "[critical]", "[fatal]", "panic",
            "zerodivisionerror", "valueerror", "typeerror", "keyerror", "runtimeerror",
            "attributeerror", "connectionrefusederror", "permissionerror", "assertionerror",
            "unhandled exception",
        )
        for idx_ln, raw_l in enumerate(lines):
            low_l = raw_l.lower()
            if any(m in low_l for m in high_sev_markers):
                if not incident_meta.get("request_id"):
                    req_m = re.search(r"\b(req_[a-zA-Z0-9_-]+)\b", raw_l) or re.search(r"request_id[=:]\s*([a-zA-Z0-9_-]+)", raw_l)
                    if req_m:
                        incident_meta["request_id"] = req_m.group(1)
                if not incident_meta.get("account_id"):
                    acct_m = re.search(r"\b(acct_[a-zA-Z0-9_-]+)\b", raw_l) or re.search(r"account(?:_id)?[=:]\s*([a-zA-Z0-9_-]+)", raw_l)
                    if acct_m:
                        incident_meta["account_id"] = acct_m.group(1)
                if not incident_meta.get("exception"):
                    exc_m = re.search(r"\b([A-Za-z0-9_]*(?:Error|Exception))\b", raw_l)
                    if exc_m:
                        incident_meta["exception"] = exc_m.group(1)
                if not incident_meta.get("function"):
                    fn_m = re.search(r"\bin\s+([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+)\b", raw_l)
                    if fn_m:
                        incident_meta["function"] = fn_m.group(1)
                if not incident_meta.get("location"):
                    loc_m = re.search(r"\b([A-Za-z0-9_./-]+\.py:\d+)\b", raw_l)
                    if loc_m:
                        incident_meta["location"] = loc_m.group(1)

                v_sig = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", low_l.strip())[:100]
                if v_sig not in seen_verbatim_sigs and len(verbatim_errors) < 8:
                    seen_verbatim_sigs.add(v_sig)
                    verbatim_errors.append(f"L{idx_ln + 1}: {raw_l.strip()}")

        if incident_meta:
            header_lines.append("- Extracted Incident Metadata: `" + json.dumps(incident_meta) + "`")
        if verbatim_errors:
            header_lines.append("### Verbatim High-Severity Error Lines")
            header_lines.extend(verbatim_errors)

        query_tokens = [
            t for t in _tokenize_query(query)
            if t not in {"find", "line", "lines", "extract", "type", "name", "function", "file", "log", "show", "get"}
        ]
        error_keywords = ("traceback", "error", "exception", "critical", "fatal", "panic", "failed", "assert")
        seen_signatures: set[str] = set()
        windows: list[tuple[int, int, str]] = []
        covered_lines: set[int] = set()

        for pass_num in (1, 2):
            if len(windows) >= 10:
                break
            for idx in range(total_lines - 1, -1, -1):
                line = lines[idx]
                low = line.lower()
                is_err = any(k in low for k in error_keywords)
                is_q = any(t in low for t in query_tokens) if query_tokens else False
                if pass_num == 1 and not is_err:
                    continue
                if pass_num == 2 and (is_err or not is_q):
                    continue
                ln_num = idx + 1
                if ln_num in covered_lines:
                    continue
                norm_sig = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", low.strip())[:100]
                if norm_sig in seen_signatures:
                    continue
                seen_signatures.add(norm_sig)
                w_start = max(1, ln_num - 20)
                w_end = min(total_lines, ln_num + 10)
                for covered in range(w_start, w_end + 1):
                    covered_lines.add(covered)
                    cov_sig = re.sub(
                        r"0x[0-9a-fA-F]+|\d+", "#", lines[covered - 1].lower().strip()
                    )[:100]
                    seen_signatures.add(cov_sig)
                label = line.strip()[:100]
                windows.append((w_start, w_end, label))
                if label not in markers and len(markers) < 15:
                    markers.append(label)
                if len(windows) >= 10:
                    break

        sections = ["\n".join(header_lines)]
        used_chars = len(sections[0])

        if windows:
            sections.append("### Deduplicated Error Windows [-20, +10] (Reverse-Tail Order)")
            used_chars += len(sections[-1]) + 2
            for w_start, w_end, label in windows:
                win_lines = [f"# Window [L{w_start}-L{w_end}]: {label}"]
                prev_sig = None
                repeat_count = 0
                for ln in range(w_start, w_end + 1):
                    raw_ln = lines[ln - 1]
                    cur_sig = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", raw_ln.lower().strip())[:100]
                    if cur_sig and cur_sig == prev_sig:
                        repeat_count += 1
                        if repeat_count <= 2:
                            win_lines.append(f"L{ln}: {raw_ln}")
                        elif repeat_count == 3:
                            win_lines.append("    ... [repeated similar log lines collapsed] ...")
                    else:
                        prev_sig = cur_sig
                        repeat_count = 1
                        win_lines.append(f"L{ln}: {raw_ln}")
                win_block = "\n".join(win_lines)
                if used_chars + len(win_block) + 2 > max_chars:
                    break
                sections.append(win_block)
                used_chars += len(win_block) + 2
        else:
            tail_start = max(1, total_lines - 60)
            tail_lines = [f"# Log Tail [L{tail_start}-L{total_lines}]"]
            for ln in range(tail_start, total_lines + 1):
                tail_lines.append(f"L{ln}: {lines[ln - 1]}")
            sections.append("\n".join(tail_lines))

        out_text = "\n\n".join(sections)
        was_truncated = len(content) > max_chars or len(out_text) < len(content)
        return out_text[:max_chars], was_truncated, markers
