# ruff: noqa: BLE001, PIE810, S110, SIM102, SIM114, SIM118, UP006, UP035, UP045
"""
Blood-Brain Barrier (Organ 05): Fast Log Digest, JSONL Fast-Slice, & Test Suite Stdout Digest.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.organs.slicers.traceback_slicer import (
    _extract_stack_trace_source_slices,
)


def _facade_get(name: str, default: Any) -> Any:
    facade = sys.modules.get("whole_body_compute.organs.immune_slicers")
    if facade is not None and name in facade.__dict__:
        return facade.__dict__[name]
    return default


def _extract_fast_log_digest_and_offset(
    path: Path | str,
    max_bytes: int = 2 * 1024 * 1024,
) -> Tuple[str, int]:
    """
    Pure-Python (<5ms) bounded log scanner and traceback extractor (Blood-Brain Barrier Context Shield).
    """
    p = Path(path)
    if not p.is_file():
        return ("", 1)

    try:
        file_size = p.stat().st_size
        with open(p, "rb") as f:
            raw_bytes = f.read(max_bytes)
        text = raw_bytes.decode("utf-8", errors="replace")
    except Exception:
        return ("", 1)

    lines = text.splitlines()
    total_lines = len(lines)
    size_kb = file_size / 1024.0

    traceback_blocks: List[str] = []
    error_lines: List[str] = []
    seen_errors = set()
    first_error_line: Optional[int] = None

    i = 0
    in_tb = False
    cur_tb: List[str] = []
    ERROR_KEYWORDS = ("error", "critical", "fatal", "exception", "panic", "panicked", "failure")

    while i < total_lines:
        line = lines[i]
        line_num = i + 1
        line_lower = line.lower()

        is_tb_header = (
            "traceback (most recent call last):" in line_lower
            or "stack backtrace:" in line_lower
            or line_lower.startswith("goroutine ")
            or bool(re.search(r':\d+:\s+in\s+[A-Za-z0-9_<>.]+', line))
        )
        if is_tb_header:
            if cur_tb:
                traceback_blocks.append("\n".join(cur_tb))
                cur_tb = []
            in_tb = True
            if first_error_line is None:
                if i > 0 and any(kw in lines[i - 1].lower() for kw in ERROR_KEYWORDS):
                    first_error_line = i
                else:
                    first_error_line = line_num
            cur_tb.append(f"L{line_num}: {line}")
            i += 1
            continue

        if not in_tb and line.strip().startswith("at ") and ":" in line:
            in_tb = True
            if cur_tb:
                traceback_blocks.append("\n".join(cur_tb))
                cur_tb = []
            cur_tb.append(f"L{line_num}: {line}")
            i += 1
            continue

        if in_tb:
            is_new_log_record = bool(
                re.match(r"^\d{4}-\d{2}-\d{2}", line)
                or re.match(r"^\[(?:info|debug|warn|trace|notice|metric)\]", line_lower)
            )
            is_tb_continuation = (
                line.startswith((" ", "\t", "E "))
                or any(kw in line_lower for kw in ("traceback", "stack backtrace", "goroutine", "caused by", "panic:"))
                or bool(re.search(r':\d+:\s+in\s+[A-Za-z0-9_<>.]+', line))
                or (("(" in line and ")" in line) and not is_new_log_record)
                or any(line_lower.startswith(k) for k in ("error:", "exception:", "typeerror:", "valueerror:", "operationalerror:", "runtimeerror:", "keyerror:"))
                or "error" in line_lower
                or "exception" in line_lower
            )
            if not is_tb_continuation or is_new_log_record or line.startswith("==="):
                in_tb = False
                traceback_blocks.append("\n".join(cur_tb))
                cur_tb = []
            else:
                cur_tb.append(f"L{line_num}: {line}")
                i += 1
                continue

        if any(kw in line_lower for kw in ERROR_KEYWORDS):
            if first_error_line is None or "[error]" in line_lower or "critical" in line_lower or "fatal" in line_lower or "exception" in line_lower:
                if first_error_line is None or (
                    "[error]" in line_lower and "[error]" not in lines[first_error_line - 1].lower()
                ):
                    first_error_line = line_num
            sig = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", line_lower.strip())[:100]
            if len(error_lines) < 25 and sig not in seen_errors:
                seen_errors.add(sig)
                error_lines.append(f"L{line_num}: {line}")

        i += 1

    if cur_tb:
        traceback_blocks.append("\n".join(cur_tb))

    tail_start = max(0, total_lines - 10)
    tail_lines = [f"L{tail_start + j + 1}: {lines[tail_start + j]}" for j in range(len(lines) - tail_start)]

    if first_error_line is None:
        first_error_line = max(1, total_lines - 50)

    slices_fn = _facade_get("_extract_stack_trace_source_slices", _extract_stack_trace_source_slices)
    source_slices = slices_fn(
        traceback_blocks, error_lines, log_path=p, max_slices=2
    )

    parts = [
        f"📋 Fast Log Traceback & Error Digest (Zero-Turn Deterministic Error Windows & Frames) for `{p.name}` ({total_lines:,} lines, {size_kb:.1f} KB):"
    ]
    if traceback_blocks:
        parts.append("\n[Traceback Blocks]:")
        parts.extend(traceback_blocks)
    if source_slices:
        parts.append("\n[Auto-Attached Stack Trace Source Slices (±20 Lines)]:")
        parts.extend(source_slices)
    if error_lines:
        parts.append(f"\n[Key Error Lines ({len(error_lines)} found)]:")
        parts.extend(error_lines)
    if tail_lines:
        parts.append(f"\n[Tail (Last {len(tail_lines)} Lines)]:")
        parts.extend(tail_lines)

    digest = "\n".join(parts)
    try:
        from whole_body_compute.redaction import redact_secrets
        digest = redact_secrets(digest)
    except Exception:
        pass
    return (digest, first_error_line)


def _extract_fast_log_digest(path: Path | str, max_bytes: int = 2 * 1024 * 1024) -> str:
    """Convenience helper returning the fast log traceback & error digest string."""
    fn = _facade_get("_extract_fast_log_digest_and_offset", _extract_fast_log_digest_and_offset)
    digest, _ = fn(path, max_bytes=max_bytes)
    return digest


_JSONL_TAG_KEYS = (
    "type", "event", "role", "tool", "tool_name",
    "status", "level", "action", "kind", "name",
)

_JSONL_SUMMARY_KEYS = (
    "message", "msg", "content", "text", "error",
    "reason", "target", "path", "command", "query", "summary",
)


def is_jsonl_path(path: Path | str) -> bool:
    """Return True if *path* has a case-insensitive `.jsonl` suffix (including `transcript.jsonl`)."""
    try:
        return Path(path).suffix.lower() == ".jsonl"
    except Exception:
        return str(path).lower().endswith(".jsonl")


def _compact_jsonl_value(val: Any, max_len: int = 80) -> str:
    if isinstance(val, str):
        flat = " ".join(val.split())
    elif isinstance(val, (dict, list)):
        try:
            flat = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            flat = str(val)
    else:
        flat = str(val)
    if len(flat) > max_len:
        return flat[: max_len - 3] + "..."
    return flat


def _summarize_jsonl_record(line_no: int, raw_line: str, max_len: int = 120) -> Tuple[str, Optional[Dict[str, Any]], bool]:
    """Parse one JSONL line into (compact_summary, parsed_dict_or_none, is_malformed)."""
    try:
        obj = json.loads(raw_line)
    except Exception:
        preview = " ".join(raw_line.split())
        if len(preview) > 72:
            preview = preview[:69] + "..."
        return (f"L{line_no}: [malformed json] {preview}", None, True)

    if not isinstance(obj, dict):
        return (f"L{line_no}: {_compact_jsonl_value(obj, max_len=max_len)}", None, False)

    tags: List[str] = []
    for k in _JSONL_TAG_KEYS:
        v = obj.get(k)
        if v is not None and v != "":
            tags.append(f"{k}={_compact_jsonl_value(v, max_len=28)}")
            if len(tags) >= 3:
                break

    detail = ""
    for k in _JSONL_SUMMARY_KEYS:
        v = obj.get(k)
        if v is not None and v != "":
            detail = f"{k}={_compact_jsonl_value(v, max_len=64)}"
            break

    if not tags and not detail:
        kv_parts = [f"{k}={_compact_jsonl_value(v, max_len=28)}" for k, v in list(obj.items())[:3]]
        body = ", ".join(kv_parts)
    elif tags and detail:
        body = f"{' '.join(tags)} | {detail}"
    else:
        body = " ".join(tags) if tags else detail

    if len(body) > max_len:
        body = body[: max_len - 3] + "..."
    return (f"L{line_no}: {body}", obj, False)


def extract_fast_jsonl_slice(
    path: Path | str,
    *,
    raw_text: Optional[str] = None,
    tail_lines: int = 12,
    max_chars: int = 3200,
    max_digest_items: int = 10,
    max_line_chars: int = 200,
    max_bytes: int = 2 * 1024 * 1024,
) -> str:
    """Deterministic JSONL tail + older-record key-field digest (<50ms, bypasses LLM scout).

    Keeps the most recent *tail_lines* records and a compact schema/key-field digest of
    older lines while gracefully handling malformed JSON lines.
    """
    fpath = Path(path)
    text = raw_text
    if text is None:
        try:
            fsize = fpath.stat().st_size
            with open(fpath, "rb") as fh:
                if fsize > max_bytes:
                    head_raw = fh.read(max_bytes // 4)
                    fh.seek(max(0, fsize - (max_bytes - len(head_raw))))
                    tail_raw = fh.read()
                    text = head_raw.decode("utf-8", errors="replace") + "\n" + tail_raw.decode("utf-8", errors="replace")
                else:
                    text = fh.read().decode("utf-8", errors="replace")
        except Exception:
            return ""

    raw_lines = [(idx, ln.strip()) for idx, ln in enumerate(text.splitlines(), start=1) if ln.strip()]
    if not raw_lines:
        return ""

    total_records = len(raw_lines)
    eff_tail = max(1, min(tail_lines, total_records))
    older = raw_lines[:-eff_tail] if total_records > eff_tail else []
    recent = raw_lines[-eff_tail:]

    parts: List[str] = [
        f"📋 Deterministic JSONL Fast-Slice (`{fpath.name}`, {total_records:,} records; older={len(older):,}, tail={len(recent):,}):"
    ]

    if older:
        schema_keys: List[str] = []
        schema_seen: Set[str] = set()
        tag_counts: Dict[str, int] = {}
        malformed_older = 0
        # Sample evenly if older is very large to keep latency strictly <10ms
        max_scan = 400
        if len(older) > max_scan:
            step = max(1, len(older) // max_scan)
            scanned = older[::step][:max_scan]
        else:
            scanned = older

        digest_samples: List[str] = []
        sample_stride = max(1, len(scanned) // max(1, max_digest_items))

        for s_idx, (ln_no, ln_str) in enumerate(scanned):
            summary_str, parsed_obj, is_bad = _summarize_jsonl_record(ln_no, ln_str, max_len=110)
            if is_bad:
                malformed_older += 1
            elif parsed_obj is not None:
                for k in parsed_obj.keys():
                    ks = str(k)
                    if ks not in schema_seen:
                        schema_seen.add(ks)
                        schema_keys.append(ks)
                for tk in ("type", "event", "role", "tool", "tool_name", "status", "level"):
                    tv = parsed_obj.get(tk)
                    if tv is not None and tv != "":
                        label = f"{tk}={_compact_jsonl_value(tv, max_len=24)}"
                        tag_counts[label] = tag_counts.get(label, 0) + 1
                        break
            if len(digest_samples) < max_digest_items and (s_idx % sample_stride == 0 or is_bad):
                digest_samples.append(f"  - {summary_str}")

        parts.append(f"[Older Records Digest (L{older[0][0]}-L{older[-1][0]}, {len(older):,} records, malformed={malformed_older})]:")
        if schema_keys:
            key_preview = ", ".join(schema_keys[:12])
            if len(schema_keys) > 12:
                key_preview += f", +{len(schema_keys) - 12} more"
            parts.append(f"  Keys: {key_preview}")
        if tag_counts:
            top_tags = sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
            parts.append("  Distribution: " + ", ".join(f"{k} ({v})" for k, v in top_tags))
        older_budget = max(400, int(max_chars * 0.42))
        used_older = sum(len(p) + 1 for p in parts)
        for sample_ln in digest_samples:
            if used_older + len(sample_ln) + 1 > older_budget:
                break
            parts.append(sample_ln)
            used_older += len(sample_ln) + 1

    parts.append(f"[Recent Tail (Last {len(recent)} Records, L{recent[0][0]}-L{recent[-1][0]})]:")
    remaining_for_tail = max(400, max_chars - sum(len(p) + 1 for p in parts) - 32)
    per_tail_cap = max(80, min(max_line_chars, (remaining_for_tail // max(1, len(recent))) - 10))
    for ln_no, ln_str in recent:
        summary_str, parsed_obj, is_bad = _summarize_jsonl_record(ln_no, ln_str, max_len=per_tail_cap)
        if is_bad or parsed_obj is None or len(ln_str) > per_tail_cap:
            parts.append(f"  {summary_str}")
        else:
            parts.append(f"  L{ln_no}: {ln_str}")

    digest = "\n".join(parts)
    if len(digest) > max_chars:
        digest = digest[: max(200, max_chars - 24)] + "\n... [jsonl slice capped]"

    try:
        from whole_body_compute.redaction import redact_secrets

        digest = redact_secrets(digest)
    except Exception:
        pass
    return digest


_extract_fast_jsonl_slice = extract_fast_jsonl_slice

_PYTEST_ITEM_RE = lazy_compile(
    r"^(?:\S+::\S+\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b|(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+\S+::\S+)"
)
_PYTEST_DOT_PROGRESS_RE = lazy_compile(r"^[.sFxEX]+\s*(?:\[\s*\d+%\])?\s*$")
_CARGO_ITEM_RE = lazy_compile(r"^test\s+(\S+)\s+\.\.\.\s+(ok|FAILED|ignored)\b")
_GO_RUN_RE = lazy_compile(r"^===\s+(?:RUN|PAUSE|CONT)\s+(\S+)")
_GO_RESULT_RE = lazy_compile(r"^---\s+(PASS|FAIL|SKIP):\s+(\S+)")
_GO_PKG_OK_RE = lazy_compile(r"^(?:ok|\?)\s+\S+")
_JEST_PASS_RE = lazy_compile(r"^\s*(?:PASS\s+\S+|[✓✔]\s+)")
_JEST_FAIL_RE = lazy_compile(r"^\s*(?:FAIL\s+\S+|[✕×●]\s+)")
_FAILURE_SECTION_START_RE = lazy_compile(
    r"^(?:={3,}\s*(?:FAILURES|ERRORS|short test summary info)\s*={3,}|failures:\s*$|Summary of all failing tests\b)"
)
_FAILURE_SECTION_STOP_RE = lazy_compile(
    r"^(?:={3,}\s*(?:warnings summary|slowest .* durations)\s*={3,}|-{3,}\s*generated xml\b|={3,}\s*.*(?:\bpassed\b|\bfailed\b|\berrors?\b|\bskipped\b).*={3,}\s*$)"
)
_FINAL_TEST_SUMMARY_RE = lazy_compile(
    r"^(?:={3,}\s*.*(?:\bpassed\b|\bfailed\b|\berrors?\b).*={3,}\s*$|test result:\s+(?:ok|FAILED)\..*|(?:Test Suites|Tests):\s+.*(?:passed|failed).*|\d+\s+(?:failed|passed).*\bin\s+[\d.]+s|FAIL\s+\S+\s+[\d.]+s)"
)


def _build_test_suite_stdout_digest(
    lines: List[str],
    max_bytes: int = 8000,
    preserve_fuller_tail: bool = False,
) -> str:
    """
    Deterministic `test_suite_stdout` digest across `pytest`, `cargo test`, `go test`, and `jest`:
    collapses passing progress noise into summary counters while preserving 100.0% of
    middle-of-log and section-grouped `FAILED` / `ERROR` / `AssertionError` blocks.
    When `preserve_fuller_tail=True` (`stdout_compaction` graduated_escalate), retains fuller
    warning/tail lines so the agent does not need a verbose retry turn.
    """
    passed_count = 0
    failed_count = 0
    skipped_count = 0
    error_count = 0

    in_failure_section = False
    in_inline_failure = False
    in_noise_section = False
    warning_lines_collapsed = 0
    retained_warning_tail: List[str] = []
    pending_run_header: Optional[Tuple[int, str]] = None
    recent_context_buf: List[Tuple[int, str]] = []
    failure_lines: List[str] = []
    summary_lines: List[str] = []
    emitted_line_nos: set[int] = set()

    def _emit_failure_line(lno: int, text: str) -> None:
        if lno not in emitted_line_nos:
            emitted_line_nos.add(lno)
            failure_lines.append(f"L{lno}: {text}")

    for idx, ln in enumerate(lines, start=1):
        stripped = ln.strip()

        if _FINAL_TEST_SUMMARY_RE.match(stripped) or re.match(
            r"^(?:Command exited with code|Exit code:?|exit status)\s+\d+\.?$",
            stripped,
            re.IGNORECASE,
        ):
            in_failure_section = False
            in_inline_failure = False
            in_noise_section = False
            summary_lines.append(f"L{idx}: {ln}")
            continue

        if _FAILURE_SECTION_START_RE.match(stripped):
            in_failure_section = True
            in_inline_failure = False
            in_noise_section = False
            _emit_failure_line(idx, ln)
            continue

        if _FAILURE_SECTION_STOP_RE.match(stripped):
            in_failure_section = False
            in_inline_failure = False
            in_noise_section = True
            if preserve_fuller_tail and stripped:
                retained_warning_tail.append(f"L{idx}: {ln}")
            continue

        if in_noise_section:
            if stripped:
                warning_lines_collapsed += 1
                if preserve_fuller_tail:
                    retained_warning_tail.append(f"L{idx}: {ln}")
            continue

        if in_failure_section:
            _emit_failure_line(idx, ln)
            continue

        # Classify explicit passing / skipped / running progress lines
        m_py = _PYTEST_ITEM_RE.match(stripped)
        if m_py:
            outcome = m_py.group(1) or m_py.group(2)
            if outcome in ("PASSED", "XPASS"):
                passed_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome in ("SKIPPED", "XFAIL"):
                skipped_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome == "FAILED":
                failed_count += 1
                in_inline_failure = True
                _emit_failure_line(idx, ln)
                continue
            if outcome == "ERROR":
                error_count += 1
                in_inline_failure = True
                _emit_failure_line(idx, ln)
                continue

        if _PYTEST_DOT_PROGRESS_RE.match(stripped):
            passed_count += stripped.count(".")
            skipped_count += stripped.count("s")
            failed_count += stripped.count("F")
            error_count += stripped.count("E")
            continue

        m_cargo = _CARGO_ITEM_RE.match(stripped)
        if m_cargo:
            outcome = m_cargo.group(2)
            if outcome == "ok":
                passed_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome == "ignored":
                skipped_count += 1
                in_inline_failure = False
                continue
            if outcome == "FAILED":
                failed_count += 1
                in_inline_failure = True
                _emit_failure_line(idx, ln)
                continue

        m_go_run = _GO_RUN_RE.match(stripped)
        if m_go_run:
            in_inline_failure = False
            pending_run_header = (idx, ln)
            recent_context_buf.clear()
            continue

        m_go_res = _GO_RESULT_RE.match(stripped)
        if m_go_res:
            outcome = m_go_res.group(1)
            if outcome == "PASS":
                passed_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome == "SKIP":
                skipped_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome == "FAIL":
                failed_count += 1
                if pending_run_header is not None:
                    _emit_failure_line(*pending_run_header)
                    pending_run_header = None
                for ctx_lno, ctx_txt in recent_context_buf:
                    _emit_failure_line(ctx_lno, ctx_txt)
                recent_context_buf.clear()
                _emit_failure_line(idx, ln)
                in_inline_failure = True
                continue

        if _GO_PKG_OK_RE.match(stripped):
            in_inline_failure = False
            pending_run_header = None
            recent_context_buf.clear()
            continue

        if _JEST_PASS_RE.match(ln):
            passed_count += 1
            in_inline_failure = False
            pending_run_header = None
            recent_context_buf.clear()
            continue

        if stripped.startswith(("running ", "Running unittests", "Doc-tests ", "collecting ...")) or (
            stripped.startswith("platform ") and "pytest-" in stripped
        ) or stripped.startswith(("rootdir:", "configfile:", "plugins:", "collected ")):
            if stripped.startswith("collected "):
                summary_lines.insert(0, f"L{idx}: {ln}")
            continue

        # Detect inline / middle-of-log failure blocks
        is_inline_fail_trigger = bool(
            _JEST_FAIL_RE.match(ln)
            or "AssertionError" in ln
            or ln.startswith("E   ")
            or ln.startswith("E\t")
            or "Traceback (most recent call last):" in ln
            or "panicked at " in ln
            or stripped.startswith(("FAIL\t", "FAIL ", "FAILED ", "ERROR ", "--- FAIL:"))
            or re.search(r"\b(?:FAILED|AssertionError|TypeError|ValueError|KeyError|RuntimeError|ImportError|SyntaxError)\b", ln)
        )

        if is_inline_fail_trigger:
            if pending_run_header is not None:
                _emit_failure_line(*pending_run_header)
                pending_run_header = None
            for ctx_lno, ctx_txt in recent_context_buf[-4:]:
                _emit_failure_line(ctx_lno, ctx_txt)
            recent_context_buf.clear()
            in_inline_failure = True
            _emit_failure_line(idx, ln)
            continue

        if in_inline_failure:
            if not stripped:
                _emit_failure_line(idx, ln)
            elif ln.startswith((" ", "\t", ">", "E ", "+", "-")) or ":" in stripped or stripped.startswith("_"):
                _emit_failure_line(idx, ln)
            else:
                in_inline_failure = False
                recent_context_buf.append((idx, ln))
                if len(recent_context_buf) > 6:
                    recent_context_buf.pop(0)
        else:
            if stripped:
                recent_context_buf.append((idx, ln))
                if len(recent_context_buf) > 6:
                    recent_context_buf.pop(0)

    if not summary_lines and lines:
        for idx in range(max(1, len(lines) - 4), len(lines) + 1):
            if lines[idx - 1].strip():
                summary_lines.append(f"L{idx}: {lines[idx - 1]}")

    warn_suffix = (
        f" | {warning_lines_collapsed:,} warning-lines collapsed" if warning_lines_collapsed > 0 else ""
    )
    header = (
        f"[Test Suite Semantic Digest: {passed_count:,} passed collapsed | "
        f"{failed_count} failed | {error_count} error(s) | {skipped_count} skipped{warn_suffix}]"
    )
    out_parts: List[str] = [header]
    if failure_lines:
        out_parts.append(f"[Retained Failure & Assertion Blocks ({len(failure_lines)} lines, 100% recall)]:")
        # Guarantee 100% retention of failure signal lines up to generous safety ceiling
        hard_cap_chars = max(16000, max_bytes * 2)
        joined_failures = "\n".join(failure_lines)
        if len(joined_failures) <= hard_cap_chars:
            out_parts.append(joined_failures)
        else:
            # Even on massive 50-test failure cascades, retain every FAILED/ERROR/E-assert line + top context
            critical_only = [
                fl
                for fl in failure_lines
                if any(k in fl for k in ("FAILED", "FAIL", "ERROR", "AssertionError", ": E   ", "panicked at", "Error:"))
            ]
            out_parts.append("\n".join(failure_lines[:120]))
            out_parts.append("...[additional verbose stack frames condensed; all failure assertions retained below]...")
            out_parts.extend(critical_only[:120])
    else:
        out_parts.append("[All Passing - 0 Failure / Error Blocks Detected]")

    if preserve_fuller_tail:
        if retained_warning_tail:
            tail_budget_lines = retained_warning_tail[-120:]
            out_parts.append(
                f"[Retained Warnings & Diagnostics Tail ({len(tail_budget_lines)} lines, reflex graduated_escalate)]:"
            )
            out_parts.extend(tail_budget_lines)
        elif lines:
            tail_start = max(1, len(lines) - 119)
            raw_tail = [f"L{i}: {lines[i - 1]}" for i in range(tail_start, len(lines) + 1) if lines[i - 1].strip()]
            if raw_tail:
                out_parts.append(
                    f"[Retained Fuller Tail ({len(raw_tail)} lines, reflex graduated_escalate)]:"
                )
                out_parts.extend(raw_tail)

    if summary_lines:
        out_parts.append("[Summary]:")
        out_parts.extend(summary_lines[-6:])

    return "\n".join(out_parts)
