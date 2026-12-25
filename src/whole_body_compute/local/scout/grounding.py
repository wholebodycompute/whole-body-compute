# ruff: noqa: BLE001
"""
Deterministic AST grounding, query-echo protection, repetition loop breaking,
and hallucinated-symbol sanitization for ReconScout LLM outputs.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from whole_body_compute.local.symbols import LocalSymbolIndex, SymbolRecord

from .models_and_budget import _STRUCTURED_CODE_EXTS

# Match explicit `(score=72.8)` / `(score=72)` or trailing decimal float `(72.8)` - NOT `(200)` / `(404)`!
_FAKE_SCORE_RE = re.compile(
    r"\s*\(\s*(?:score\s*=\s*\d+(?:\.\d+)?|\d{1,3}\.\d+)\s*\)",
    re.IGNORECASE,
)
_RUNAWAY_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{71,}\b")
_CAMEL_WORD_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")
_SECTION_HEADER_RE = re.compile(
    r"^\s*(?:#{1,4}\s*|\*{1,2})?\s*([123])\s*[.)]\s*(.+?)\s*(?:\*{1,2})?\s*$",
)
_UNNUMBERED_HEADER_RE = re.compile(
    r"^\s*#{1,4}\s*(direct\s+summary(?:\s*/\s*answer\s+to\s+objective)?|"
    r"key\s+symbols\s*(?:&|and)\s*line\s+ranges|"
    r"concrete\s+findings\s*(?:&|and)\s*details)\s*:?\s*$",
    re.IGNORECASE,
)
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")
_BULLET_SYMBOL_RE = re.compile(
    r"^\s*(?:[-*+]|\d+\.)\s+"
    r"(?:\*\*(?:Symbol[^:]*:\s*)?\*\*|"
    r"(?:Symbol[^:]*:\s*))?"
    r"(?:`|\*\*|')?"
    r"(?:(?:async\s+)?def\s+|class\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)"
    r"(?:\s*\([^)]*\))?(?:`|\*\*|')?",
)
_LINE_RANGE_RE = re.compile(r"\bL\d+(?:\s*-\s*L?\d+)?\b")
_BACKTICK_IDENT_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)`")
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

_KNOWN_FILE_EXTS = frozenset({
    "py", "pyi", "ts", "tsx", "js", "jsx", "rs", "go", "swift",
    "c", "cpp", "h", "hpp", "java", "kt", "json", "jsonl",
    "yaml", "yml", "toml", "ini", "cfg", "sql", "sh", "bash", "zsh",
    "md", "txt", "rst", "log", "err", "out", "csv", "html", "css", "xml",
})

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "what", "when", "where", "which", "who", "how", "why", "all", "into",
    "about", "file", "code", "map", "list", "show", "find", "give",
    "please", "extract", "analyze", "summarize", "summary", "objective",
    "including", "line", "lines", "range", "ranges",
})


def extract_code_symbols(
    content: str,
    target_path: str | Path,
    symbol_index: LocalSymbolIndex | None = None,
) -> list[SymbolRecord]:
    """Extract real AST (or regex-fallback) symbols for supported source files."""
    if not content or not content.strip():
        return []
    p = Path(str(target_path))
    ext = p.suffix.lower()
    if ext and ext not in _STRUCTURED_CODE_EXTS:
        return []
    idx = symbol_index or LocalSymbolIndex()
    if ext == ".py" or not ext:
        try:
            tree = ast.parse(content, filename=str(p))
            return idx._extract_ast_symbols(p, tree)
        except Exception:
            return []
    try:
        return idx._parse_regex_fallback(p, content)
    except Exception:
        return []


def build_valid_symbol_names(symbols: list[SymbolRecord]) -> set[str]:
    """Return the exact set of real symbol names (short + qualified) from an AST outline."""
    valid: set[str] = set()
    for sym in symbols:
        if sym.name:
            valid.add(sym.name)
        if sym.parent_class:
            valid.add(sym.parent_class)
            if sym.name:
                valid.add(f"{sym.parent_class}.{sym.name}")
    return valid


def _extract_source_identifiers(raw_content: str) -> set[str]:
    """Collect real identifier tokens present in `raw_content` to prevent prose false-positive drops."""
    if not raw_content:
        return set()
    return set(_IDENT_TOKEN_RE.findall(raw_content))


def _is_known_filename(token: str) -> bool:
    if "." not in token:
        return False
    ext = token.rsplit(".", 1)[-1].lower()
    return ext in _KNOWN_FILE_EXTS


def _has_repeated_ngram(ident: str) -> bool:
    """Detect runaway snake_case or CamelCase hallucinations with repeated word bigrams."""
    if "_" in ident:
        parts = [p for p in ident.lower().split("_") if p]
    else:
        parts = [p.lower() for p in _CAMEL_WORD_RE.findall(ident) if p]
    if len(parts) < 8:
        return False
    bigrams: dict[tuple[str, str], int] = {}
    for i in range(len(parts) - 1):
        bg = (parts[i], parts[i + 1])
        bigrams[bg] = bigrams.get(bg, 0) + 1
        if bigrams[bg] >= 2:
            return True
    return False


def _normalize_line_for_dedup(line: str, *, mask_digits: bool = False) -> str:
    """Normalize a line for repetition detection (strips scores, line numbers, whitespace)."""
    cleaned = _FAKE_SCORE_RE.sub("", line.lower())
    cleaned = _LINE_RANGE_RE.sub("", cleaned)
    if mask_digits:
        cleaned = re.sub(r"\d+", "#", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -*+`:.,;")
    return cleaned


def detect_and_break_repetition_loop(text: str) -> tuple[str, bool]:
    """Strip fake float/score tags, runaway identifiers, exact repeats, and 2-line/template loops."""
    if not text:
        return "", False

    modified = False
    out_lines: list[str] = []
    seen_norms: dict[str, int] = {}
    seen_templates: dict[str, int] = {}
    recent_norms: list[str] = []
    last_norm = ""
    consecutive_same = 0

    for raw_line in text.splitlines():
        line = _FAKE_SCORE_RE.sub("", raw_line)
        if line != raw_line:
            modified = True

        # Detect runaway elongated snake_case / CamelCase identifier hallucinations
        if any(_has_repeated_ngram(m.group(0)) for m in _RUNAWAY_IDENT_RE.finditer(line)):
            modified = True
            break

        stripped = line.strip()
        if not stripped:
            if out_lines and out_lines[-1] == "":
                continue
            out_lines.append("")
            continue

        norm = _normalize_line_for_dedup(stripped)
        if norm and len(norm) >= 4:
            # Consecutive exact repeat guard (catches short loops like `- bad loop` x10)
            if norm == last_norm:
                consecutive_same += 1
            else:
                last_norm = norm
                consecutive_same = 1
            if consecutive_same >= 3:
                modified = True
                break

            # Alternating 2-line cycle guard (`A / B / A / B / A`)
            if (
                len(recent_norms) >= 3
                and norm == recent_norms[-2]
                and recent_norms[-1] == recent_norms[-3]
                and norm != recent_norms[-1]
            ):
                modified = True
                break

            seen_count = seen_norms.get(norm, 0) + 1
            seen_norms[norm] = seen_count
            if seen_count >= 3:
                modified = True
                continue

            # Sequential template loop guard (e.g. `- _gen_1 [L1-L2]` .. `- _gen_30 [L59-L60]`)
            tmpl = _normalize_line_for_dedup(stripped, mask_digits=True)
            if tmpl and "#" in tmpl and len(tmpl) >= 8:
                tmpl_count = seen_templates.get(tmpl, 0) + 1
                seen_templates[tmpl] = tmpl_count
                if tmpl_count >= 5:
                    modified = True
                    break

            recent_norms.append(norm)
            if len(recent_norms) > 8:
                recent_norms.pop(0)

        out_lines.append(line.rstrip())

    while out_lines and out_lines[-1] == "":
        out_lines.pop()

    return "\n".join(out_lines), modified


def _tokenize_for_echo(text: str) -> list[str]:
    norm = re.sub(r"[^a-z0-9_]+", " ", text.lower())
    return [t for t in norm.split() if len(t) >= 3 and t not in _STOPWORDS]


def is_query_echo(summary_text: str, query: str) -> bool:
    """Return True if Section 1 merely echoes the user query instead of answering it."""
    s_clean = re.sub(r"^(?:objective|query|task)\s*:\s*", "", (summary_text or "").strip(), flags=re.IGNORECASE)
    s_norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_ ]+", " ", s_clean.lower())).strip()
    if not s_norm:
        return True

    q_norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_ ]+", " ", (query or "").lower())).strip()
    if not q_norm:
        return False

    if s_norm == q_norm:
        return True
    if len(q_norm) >= 30 and q_norm in s_norm and len(s_norm) <= len(q_norm) + 45:
        return True

    q_toks = set(_tokenize_for_echo(q_norm))
    s_toks = set(_tokenize_for_echo(s_norm))
    if len(q_toks) >= 5 and s_toks:
        overlap = len(q_toks & s_toks)
        q_cov = overlap / len(q_toks)
        new_toks = len(s_toks - q_toks)
        if q_cov >= 0.80 and new_toks <= 3:
            return True
        if len(s_toks) >= 4 and (overlap / len(s_toks)) >= 0.85 and new_toks <= 2:
            return True
    return False


def build_grounded_summary_fallback(
    target_path: str | Path,
    content: str,
    symbols: list[SymbolRecord],
) -> str:
    """Build a concise, factual Section 1 directly from source content and AST symbols."""
    p = Path(str(target_path))
    total_lines = len(content.splitlines()) if content else 0
    doc_lead = ""
    syntax_err_note = ""
    if (p.suffix.lower() == ".py" or not p.suffix) and content.strip():
        try:
            tree = ast.parse(content, filename=str(p))
            mod_doc = (ast.get_docstring(tree) or "").strip()
            if mod_doc:
                first_para = mod_doc.split("\n\n", 1)[0].replace("\n", " ").strip()
                doc_lead = re.sub(r"\s+", " ", first_para)[:240]
        except SyntaxError as exc:
            syntax_err_note = f"SyntaxError at line {exc.lineno or 1}: {exc.msg}."
        except Exception:
            doc_lead = ""

    if syntax_err_note:
        return f"`{p.name}` ({total_lines:,} lines): {syntax_err_note}"

    classes = [s.name for s in symbols if s.kind == "class"]
    funcs = [s.name for s in symbols if s.kind in ("function", "async_function") and not s.parent_class]
    methods = [s for s in symbols if s.parent_class and s.kind in ("function", "async_function", "method")]
    consts = [s.name for s in symbols if s.kind == "constant"]

    parts: list[str] = []
    if doc_lead:
        parts.append(f"`{p.name}` ({total_lines:,} lines): {doc_lead}")
    else:
        parts.append(f"`{p.name}` spans {total_lines:,} lines.")

    if symbols:
        counts: list[str] = []
        if classes:
            counts.append(f"{len(classes)} class{'es' if len(classes) != 1 else ''}")
        if funcs:
            counts.append(f"{len(funcs)} top-level function{'s' if len(funcs) != 1 else ''}")
        if methods:
            counts.append(f"{len(methods)} method{'s' if len(methods) != 1 else ''}")
        if consts:
            counts.append(f"{len(consts)} constant{'s' if len(consts) != 1 else ''}")
        if counts:
            parts.append("AST inventory: " + ", ".join(counts) + ".")
        highlights = classes[:3] + funcs[:5]
        if highlights:
            parts.append("Key entrypoints: " + ", ".join(f"`{name}`" for name in highlights) + ".")
    return " ".join(parts)


def render_ast_symbol_section(
    symbols: list[SymbolRecord],
    *,
    max_chars: int = 1_600,
    max_items: int = 28,
) -> str:
    """Render a deterministic Section 2 grounded exclusively in real AST symbols and line ranges."""
    lines = ["### 2) Key Symbols & Line Ranges"]
    if not symbols:
        lines.append("- No AST symbols extracted for this target.")
        return "\n".join(lines)

    used_chars = len(lines[0])
    emitted = 0
    unique_keys: set[tuple[str, int, int]] = set()
    ordered = sorted(
        symbols,
        key=lambda s: (
            0 if s.kind == "class" else (1 if not s.parent_class and s.kind != "constant" else (2 if s.kind != "constant" else 3)),
            s.start_line,
            s.name,
        ),
    )

    deduped: list[tuple[str, SymbolRecord]] = []
    for sym in ordered:
        qual = f"{sym.parent_class}.{sym.name}" if sym.parent_class else sym.name
        dedup_key = (qual, sym.start_line, sym.end_line)
        if dedup_key in unique_keys:
            continue
        unique_keys.add(dedup_key)
        deduped.append((qual, sym))

    for qual, sym in deduped:
        if emitted >= max_items:
            break
        kind_label = sym.kind or "symbol"
        bullet = f"- `{qual}` [L{sym.start_line}-L{sym.end_line}] ({kind_label})"
        if used_chars + len(bullet) + 1 > max_chars:
            break
        lines.append(bullet)
        used_chars += len(bullet) + 1
        emitted += 1

    omitted = len(deduped) - emitted
    if omitted > 0:
        lines.append(f"- ... (+{omitted} more AST symbols omitted for budget)")
    return "\n".join(lines)


def _is_snake_or_symbol_like(token: str) -> bool:
    """Heuristic for identifiers that are clearly code symbols rather than prose words."""
    if "_" in token or "." in token:
        return True
    return bool(re.search(r"[a-z][A-Z]", token))


def _token_is_grounded(token: str, valid_symbols: set[str], source_idents: set[str]) -> bool:
    """Return True if a code token is grounded in the AST outline, filename exts, or source text."""
    if token.startswith("__") or _is_known_filename(token):
        return True
    if token in valid_symbols or token in source_idents:
        return True
    if "." in token:
        tail = token.rsplit(".", 1)[-1]
        head = token.split(".", 1)[0]
        if tail in valid_symbols:
            return True
        if head in source_idents and tail in source_idents:
            return True
        # Common stdlib / dotted module calls when the head module or symbol exists in source
        if head in source_idents:
            return True
    return False


def drop_hallucinated_symbols_from_text(
    text: str,
    valid_symbols: set[str],
    source_identifiers: set[str] | None = None,
) -> tuple[str, int]:
    """Drop bullet lines in LLM prose that declare or cite hallucinated code symbol names."""
    if not text or not valid_symbols:
        return text, 0

    src_idents = source_identifiers or set()
    kept: list[str] = []
    dropped = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append(line)
            continue

        if re.match(r"^(?:[-*+]|\d+\.)\s+", stripped):
            m = _BULLET_SYMBOL_RE.match(stripped)
            if m:
                cand = m.group(1)
                if _is_snake_or_symbol_like(cand) and not _token_is_grounded(cand, valid_symbols, src_idents):
                    dropped += 1
                    continue

            bad_bt = False
            for bt_m in _BACKTICK_IDENT_RE.finditer(stripped):
                bt_sym = bt_m.group(1)
                if _is_snake_or_symbol_like(bt_sym) and not _token_is_grounded(bt_sym, valid_symbols, src_idents):
                    bad_bt = True
                    break
            if bad_bt:
                dropped += 1
                continue

        kept.append(line)

    return "\n".join(kept).strip(), dropped


def _split_scout_sections(text: str) -> dict[str, str]:
    """Split a scout response into `1`, `2`, `3` buckets, respecting fenced code blocks."""
    sections: dict[str, list[str]] = {"preamble": [], "1": [], "2": [], "3": []}
    current = "preamble"
    found_numbered = False
    in_fence = False

    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            sections[current].append(line)
            continue

        if not in_fence:
            m = _SECTION_HEADER_RE.match(line)
            if m:
                current = m.group(1)
                found_numbered = True
                continue
            um = _UNNUMBERED_HEADER_RE.match(line)
            if um:
                h_low = um.group(1).lower()
                if "direct summary" in h_low:
                    current = "1"
                elif "key symbols" in h_low:
                    current = "2"
                elif "concrete findings" in h_low:
                    current = "3"
                found_numbered = True
                continue

        sections[current].append(line)

    if not found_numbered:
        return {"preamble": "", "1": text.strip(), "2": "", "3": ""}
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def sanitize_and_ground_scout_output(
    findings: str,
    *,
    raw_content: str,
    target_path: str | Path,
    query: str,
    resolved_budget: str = "auto",
    resolved_max_chars: int = 8_000,
    symbols: list[SymbolRecord] | None = None,
    symbol_index: LocalSymbolIndex | None = None,
) -> str:
    """Apply repetition breaker, query-echo guard, deterministic AST Section 2, and symbol sanitizer."""
    if not findings or not findings.strip():
        return findings

    if symbols is None:
        symbols = extract_code_symbols(raw_content, target_path, symbol_index=symbol_index)
    valid_symbols = build_valid_symbol_names(symbols)
    source_idents = _extract_source_identifiers(raw_content) if symbols else set()

    sections = _split_scout_sections(findings)

    sec1_raw = sections["1"] or sections["preamble"]
    sec1, _ = detect_and_break_repetition_loop(sec1_raw)
    if valid_symbols:
        sec1, _ = drop_hallucinated_symbols_from_text(sec1, valid_symbols, source_idents)
    if is_query_echo(sec1, query):
        sec1 = build_grounded_summary_fallback(target_path, raw_content, symbols)

    sec3, _ = detect_and_break_repetition_loop(sections["3"])
    if valid_symbols and sec3:
        sec3, _ = drop_hallucinated_symbols_from_text(sec3, valid_symbols, source_idents)

    # Respect tiny explicit max_tokens budgets without overflowing Section 2
    is_compact = (resolved_budget or "").strip().lower() == "compact"
    sec2_max_items = 20 if is_compact else 36
    if resolved_max_chars < 800:
        sec2_max_chars = max(120, int(resolved_max_chars * 0.50))
    elif is_compact:
        sec2_max_chars = min(max(400, int(resolved_max_chars * 0.45)), 1_600)
    else:
        sec2_max_chars = min(max(800, int(resolved_max_chars * 0.45)), 3_600)

    if symbols:
        sec2_block = render_ast_symbol_section(
            symbols, max_chars=sec2_max_chars, max_items=sec2_max_items
        )
        out_parts = [f"### 1) Direct Summary / Answer to Objective\n{sec1}", sec2_block]
        if sec3:
            out_parts.append(f"### 3) Concrete Findings & Details\n{sec3}")
        result = "\n\n".join(out_parts)
    else:
        # Non-code / SyntaxError files: preserve cleaned output without clobbering syntax diagnostics
        if "SyntaxError" in findings and "SyntaxError" not in sec1:
            sec1_fallback = build_grounded_summary_fallback(target_path, raw_content, symbols)
            sec1 = f"{sec1_fallback}\n{sec1}".strip()
        sec2_clean, _ = detect_and_break_repetition_loop(sections["2"])
        if sec2_clean or sec3:
            out_parts = [f"### 1) Direct Summary / Answer to Objective\n{sec1}"]
            if sec2_clean:
                out_parts.append(f"### 2) Key Symbols & Line Ranges\n{sec2_clean}")
            if sec3:
                out_parts.append(f"### 3) Concrete Findings & Details\n{sec3}")
            result = "\n\n".join(out_parts)
        else:
            result = sec1

    if len(result) > resolved_max_chars:
        result = result[:resolved_max_chars].rstrip()
        if "\n" in result[-120:]:
            result = result.rsplit("\n", 1)[0].rstrip()
    return result
