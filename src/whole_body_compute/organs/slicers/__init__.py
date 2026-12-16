# ruff: noqa: BLE001, PIE810, SIM102, UP006, UP035, UP045
"""
Blood-Brain Barrier (Organ 05) Slicers Package & Post-Tool Output Buffer Slicer.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def _facade_get(name: str, default: Any) -> Any:
    facade = sys.modules.get("whole_body_compute.organs.immune_slicers")
    if facade is not None and name in facade.__dict__:
        return facade.__dict__[name]
    return default


def _detect_cli_stdout_schema(raw_text: str) -> Optional[Tuple[str, Path]]:
    """Fast O(1)-head/tail check for git diff/status, test suite logs, linter diagnostics, rg/grep, and ls -la stdout."""
    if not raw_text:
        return None

    from whole_body_compute.organs.slicers.cli_digests import (
        _GIT_PORCELAIN_LINE_RE,
        _GREP_LINE_RE,
        _LINTER_ARROW_RE,
        _LINTER_DIAG_RE,
        _LS_LONG_LINE_RE,
        _RG_HEADING_LINE_RE,
        _RUFF_FULL_HEAD_RE,
        _SWIFT_PROGRESS_RE,
        _looks_like_grep_file_token,
        _strip_harness_shell_wrapper_lines,
    )
    from whole_body_compute.organs.slicers.log_jsonl import (
        _CARGO_ITEM_RE,
        _GO_RESULT_RE,
        _GO_RUN_RE,
        _JEST_FAIL_RE,
        _JEST_PASS_RE,
        _PYTEST_ITEM_RE,
    )

    head_chunk = raw_text[:8192]
    tail_chunk = raw_text[-4096:] if len(raw_text) > 4096 else raw_text
    raw_head_lines = head_chunk.splitlines()[:45]
    unwrapped_lines = _strip_harness_shell_wrapper_lines(raw_head_lines)
    sample_lines = [ln for ln in unwrapped_lines[:35] if ln.strip()]
    if not sample_lines:
        return None

    first_ln = sample_lines[0]

    # 1. git diff / git show / git status
    if (
        first_ln.startswith("diff --git ")
        or "\ndiff --git a/" in head_chunk
        or ("\n--- a/" in head_chunk and "\n+++ b/" in head_chunk and "\n@@ -" in head_chunk)
        or (first_ln.startswith("commit ") and "\ndiff --git " in raw_text)
        or first_ln.startswith(("On branch ", "HEAD detached at ", "Changes to be committed:", "Changes not staged for commit:"))
    ):
        return ("git_diff_status", Path("git_diff.patch"))

    if len(sample_lines) >= 8:
        porcelain_hits = sum(1 for ln in sample_lines[:20] if _GIT_PORCELAIN_LINE_RE.match(ln))
        if porcelain_hits >= max(6, int(len(sample_lines[:20]) * 0.75)):
            return ("git_diff_status", Path("git_status.txt"))

    # 1b. ls -la / ls -lt / ls -lh directory listings
    if len(sample_lines) >= 6:
        ls_probe = sample_lines[1:22] if first_ln.startswith("total ") else sample_lines[:21]
        ls_hits = sum(1 for ln in ls_probe if _LS_LONG_LINE_RE.match(ln))
        if ls_hits >= max(5, int(len(ls_probe) * 0.70)):
            return ("dir_listing_stdout", Path("ls_listing.txt"))

    # 2. Test suite stdout (pytest, cargo test, go test, jest/vitest)
    if (
        "test session starts" in head_chunk
        or "=== FAILURES ===" in raw_text
        or "=== ERRORS ===" in raw_text
        or "short test summary info" in tail_chunk
        or "test result: " in tail_chunk
        or ("Test Suites:" in tail_chunk and "Tests:" in tail_chunk)
    ):
        return ("test_suite_stdout", Path("test_suite.log"))

    pytest_hits = 0
    cargo_hits = 0
    go_hits = 0
    jest_hits = 0
    for ln in sample_lines[:25]:
        if _PYTEST_ITEM_RE.match(ln):
            pytest_hits += 1
        elif _CARGO_ITEM_RE.match(ln) or (ln.startswith("running ") and ln.endswith((" test", " tests"))):
            cargo_hits += 1
        elif _GO_RUN_RE.match(ln) or _GO_RESULT_RE.match(ln):
            go_hits += 1
        elif _JEST_PASS_RE.match(ln) or _JEST_FAIL_RE.match(ln):
            jest_hits += 1

    if pytest_hits >= 3 or cargo_hits >= 2 or go_hits >= 2 or jest_hits >= 3:
        return ("test_suite_stdout", Path("test_suite.log"))

    # 3. Linter / typechecker diagnostics (ruff check concise/full, flake8, mypy, eslint, tsc)
    linter_hits = 0
    ruff_art_hits = 0
    pending_ruff_head = False
    for ln in sample_lines[:35]:
        m_lin = _LINTER_DIAG_RE.match(ln)
        if m_lin and _looks_like_grep_file_token(m_lin.group("file")):
            linter_hits += 1
            pending_ruff_head = False
            continue
        m_arr = _LINTER_ARROW_RE.match(ln)
        if m_arr and pending_ruff_head and _looks_like_grep_file_token(m_arr.group("file")):
            linter_hits += 1
            pending_ruff_head = False
            continue
        if _RUFF_FULL_HEAD_RE.match(ln):
            pending_ruff_head = True
            continue
        pending_ruff_head = False
        if ln.lstrip().startswith("|") or re.match(r"^\s*\d+\s*\|", ln):
            ruff_art_hits += 1
    if linter_hits >= 4 or (linter_hits >= 2 and (ruff_art_hits >= 3 or "Found " in tail_chunk)):
        return ("linter_diagnostics_stdout", Path("linter_diagnostics.txt"))

    # 4. rg / grep file:line:text stdout (both --no-heading, PTY --heading, and single-file -n forms)
    if len(sample_lines) >= 5:
        probe = sample_lines[:25]
        grep_hits = 0
        heading_files = 0
        heading_matches = 0
        bare_line_matches = 0
        saw_file_hdr = False
        for ln in probe:
            m = _GREP_LINE_RE.match(ln)
            if m and _looks_like_grep_file_token(m.group("file")):
                grep_hits += 1
                continue
            s_ln = ln.strip()
            if s_ln == "--":
                continue
            if not ln[:1].isspace() and _looks_like_grep_file_token(s_ln) and not _RG_HEADING_LINE_RE.match(s_ln):
                saw_file_hdr = True
                heading_files += 1
            elif _RG_HEADING_LINE_RE.match(s_ln):
                if saw_file_hdr:
                    heading_matches += 1
                else:
                    bare_line_matches += 1
        if grep_hits >= max(5, int(len(probe) * 0.65)):
            return ("grep_grouped_stdout", Path("grep_results.txt"))
        if heading_files >= 1 and heading_matches >= 5:
            return ("grep_grouped_stdout", Path("grep_results.txt"))
        if bare_line_matches >= max(5, int(len(probe) * 0.65)):
            return ("grep_grouped_stdout", Path("grep_results.txt"))

    # 5. SwiftPM / swiftc build & compiler progress stdout
    swift_progress_hits = sum(1 for ln in sample_lines[:35] if _SWIFT_PROGRESS_RE.match(ln))
    if swift_progress_hits >= 5 or (
        swift_progress_hits >= 2 and ("Build complete!" in tail_chunk or "Building for " in head_chunk)
    ):
        return ("swift_build_stdout", Path("swift_build.log"))

    return None


def _detect_buffer_schema_format(
    raw_text: str,
    target_path: Optional[str | Path] = None,
    tool_name: str = "tool_output",
) -> Tuple[str, Path]:
    """
    Deterministically detect the structural schema format of an arbitrary tool output buffer
    (Semantic CLI stdout digests, AST Python, Tree-sitter/CST/regex source, JSON, CSV, SQL, Markdown, or YAML).
    """
    from whole_body_compute.organs.immune_polyglot import POLYGLOT_EXTENSIONS
    from whole_body_compute.organs.slicers.cli_digests import _SHELL_OUTPUT_TOOL_NAMES
    from whole_body_compute.organs.slicers.markdown_imports import MARKDOWN_EXTENSIONS

    detect_cli_fn = _facade_get("_detect_cli_stdout_schema", _detect_cli_stdout_schema)
    is_shell_tool = str(tool_name or "").strip().lower() in _SHELL_OUTPUT_TOOL_NAMES
    has_real_file_target = False
    if target_path:
        p = Path(str(target_path))
        if not is_shell_tool or p.is_file():
            has_real_file_target = True

    if not has_real_file_target or is_shell_tool:
        cli_schema = detect_cli_fn(raw_text)
        if cli_schema is not None:
            return cli_schema

    if target_path:
        p = Path(str(target_path))
        ext = p.suffix.lower()
        if ext == ".py":
            return "python_ast", p
        if ext in (*POLYGLOT_EXTENSIONS, ".c", ".cpp", ".h", ".hpp"):
            return "treesitter_cst_regex", p
        if ext in (".json", ".jsonl"):
            return "json_schema", p
        if ext == ".csv":
            return "csv_schema", p
        if ext == ".sql":
            return "sql_schema", p
        if ext in MARKDOWN_EXTENSIONS:
            return "markdown_outline", p
        if ext in (".yaml", ".yml"):
            return "yaml_schema", p

    cli_fallback = detect_cli_fn(raw_text)
    if cli_fallback is not None:
        return cli_fallback

    stripped = raw_text.lstrip()
    if stripped.startswith(("{", "[", "(")):
        if stripped.startswith(("{", "[")):
            try:
                json.loads(stripped)
                return "json_schema", Path("buffer.json")
            except Exception:
                non_empty = [ln.strip() for ln in stripped.splitlines()[:8] if ln.strip()]
                if len(non_empty) >= 3 and all(ln.startswith(("{", "[")) for ln in non_empty[:3]):
                    jsonl_ok = 0
                    for ln in non_empty[:3]:
                        try:
                            json.loads(ln)
                            jsonl_ok += 1
                        except Exception:
                            break
                    if jsonl_ok == 3:
                        return "json_schema", Path("buffer.jsonl")
        head_probe = raw_text[:2048]
        has_py_dict_key = bool(re.search(r"'[A-Za-z0-9_.\-:]+'\s*:", head_probe))
        has_py_literal = bool(re.search(r"\b(?:True|False|None)\b", head_probe))
        if (
            has_py_dict_key
            or stripped.startswith(("[{", "[("))
            or (stripped.startswith(("[", "(")) and ("'" in head_probe or has_py_literal))
            or (stripped.startswith("{") and has_py_literal)
        ):
            return "python_repr", Path("buffer_repr.py")
        if re.search(r'"[A-Za-z0-9_.\-:]+"\s*:', raw_text):
            return "json_schema", Path("buffer.json")
    elif stripped.startswith(("Counter({", "OrderedDict(", "defaultdict(")):
        return "python_repr", Path("buffer_repr.py")

    if re.search(
        r"^\s*(?:CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+|UNIQUE\s+)?(?:TABLE|INDEX|VIEW)|ALTER\s+TABLE|DROP\s+TABLE|INSERT\s+INTO|SELECT\s+.+\s+FROM)\b",
        raw_text,
        re.IGNORECASE | re.MULTILINE,
    ):
        return "sql_schema", Path("buffer.sql")

    lines = [ln for ln in raw_text.splitlines()[:10] if ln.strip()]
    if len(lines) >= 2 and "," in lines[0]:
        c0 = lines[0].count(",")
        if c0 >= 2 and all(abs(ln.count(",") - c0) <= 1 for ln in lines[1:5]):
            return "csv_schema", Path("buffer.csv")

    if re.search(r"^\s*(?:def|class|async\s+def)\s+[A-Za-z0-9_]+\s*[\(:]", raw_text, re.MULTILINE):
        return "python_ast", Path("buffer.py")

    if re.search(
        r"^\s*(?:export\s+)?(?:interface|type|struct|enum|fn|func|function|class)\s+[A-Za-z0-9_]+",
        raw_text,
        re.MULTILINE,
    ):
        return "treesitter_cst_regex", Path("buffer.ts")

    return "text_outline", Path(str(target_path) if target_path else "buffer.txt")


def slice_post_tool_output_buffer(
    raw_output: Any,
    tool_name: str = "tool_output",
    target_path: Optional[str | Path] = None,
    max_lines: int = 250,
    max_bytes: int = 8000,
    step_idx: int = 0,
    head_lines: int = 30,
    tail_lines: int = 15,
    preserve_fuller_tail: bool = False,
    command: Optional[str] = None,
) -> Dict[str, Any]:
    """PostToolOutput / Pre-Context-Ingestion Buffer Slicer (Blood-Brain Barrier)."""
    if raw_output is None:
        return {
            "sliced": False, "tool_name": tool_name, "target_path": str(target_path or ""),
            "format_detected": "empty", "original_lines": 0, "original_bytes": 0,
            "structural_map": "", "content": "", "direct_tokens_saved": 0,
            "quadratic_tokens_saved": 0, "airlock_blob_id": "", "airlock_receipt": "",
        }

    from whole_body_compute.organs.slicers.cli_digests import (
        _LINTER_DIAG_RE,
        _RUFF_FULL_HEAD_RE,
        _SHELL_OUTPUT_TOOL_NAMES,
        _build_git_diff_status_digest,
        _build_grep_grouped_stdout_digest,
        _build_linter_diagnostics_digest,
        _build_swift_build_digest,
        _classify_shell_command_compactor,
        _strip_harness_shell_wrapper_lines,
    )
    from whole_body_compute.organs.slicers.log_jsonl import (
        _build_test_suite_stdout_digest,
    )
    from whole_body_compute.organs.slicers.outline_cache import (
        _build_fast_file_symbol_outline,
    )
    from whole_body_compute.organs.slicers.traceback_slicer import (
        _build_python_inline_digest,
        _build_python_repr_outline,
    )

    if isinstance(raw_output, dict) and str(tool_name or "").strip().lower() in _SHELL_OUTPUT_TOOL_NAMES:
        # Unwrap shell response envelopes (`{"output": "..."}` / `{"stdout": "..."}`) so
        # multi-line CLI stdout schemas (`pytest`, `git diff`, `rg`) are not escaped into a 3-line JSON string.
        unwrapped_shell_str: Optional[str] = None
        for k in ("output", "stdout", "result", "content", "stderr"):
            v = raw_output.get(k)
            if isinstance(v, str) and v.strip():
                unwrapped_shell_str = f"{unwrapped_shell_str}\n{v}" if unwrapped_shell_str else v
        if unwrapped_shell_str is not None:
            raw_text, default_path = unwrapped_shell_str, target_path
        else:
            raw_text, default_path = json.dumps(raw_output, indent=2), target_path or "payload.json"
    elif isinstance(raw_output, (dict, list)):
        raw_text, default_path = json.dumps(raw_output, indent=2), target_path or "payload.json"
    elif isinstance(raw_output, (bytes, bytearray)):
        raw_text, default_path = bytes(raw_output).decode("utf-8", errors="replace"), target_path
    else:
        raw_text, default_path = str(raw_output), target_path

    byte_len = len(raw_text.encode("utf-8", errors="replace"))
    lines = raw_text.splitlines()
    total_lines = len(lines)
    detect_fmt_fn = _facade_get("_detect_buffer_schema_format", _detect_buffer_schema_format)
    fmt_name, virtual_path = detect_fmt_fn(raw_text, default_path, tool_name=tool_name)

    is_shell_tool = str(tool_name or "").strip().lower() in _SHELL_OUTPUT_TOOL_NAMES
    effective_cmd = (command or (str(target_path) if is_shell_tool and target_path else "")).strip()
    cmd_compactor = _classify_shell_command_compactor(effective_cmd) if effective_cmd else None
    force_cmd_compact = bool(
        (cmd_compactor == "ruff" and total_lines > 25)
        or (cmd_compactor == "python_inline" and (total_lines > 80 or len(raw_text) > 6000))
        or (cmd_compactor == "swift_build" and total_lines > 40)
    )

    if not force_cmd_compact and total_lines <= max_lines and byte_len <= max_bytes:
        return {
            "sliced": False, "tool_name": tool_name, "target_path": str(target_path or virtual_path),
            "format_detected": fmt_name, "original_lines": total_lines, "original_bytes": byte_len,
            "structural_map": "",
            "content": raw_text if isinstance(raw_output, (bytes, bytearray)) else raw_output,
            "direct_tokens_saved": 0, "quadratic_tokens_saved": 0,
            "airlock_blob_id": "", "airlock_receipt": "",
        }

    if cmd_compactor == "swift_build" and fmt_name not in ("swift_build_stdout", "test_suite_stdout", "git_diff_status"):
        fmt_name = "swift_build_stdout"
    elif cmd_compactor == "python_inline" and fmt_name == "text_outline":
        fmt_name = "python_inline_stdout"
    elif cmd_compactor == "ruff" and fmt_name not in ("linter_diagnostics_stdout", "test_suite_stdout", "git_diff_status"):
        if any(_LINTER_DIAG_RE.match(ln) or _RUFF_FULL_HEAD_RE.match(ln) for ln in lines[:40]):
            fmt_name = "linter_diagnostics_stdout"

    digest_byte_budget = min(max_bytes, max(1024, int(byte_len * 0.78)))
    exit_code_line = ""
    for _hdr_ln in lines[:8]:
        _s_hdr = _hdr_ln.strip()
        if _s_hdr.startswith("Command exited with code "):
            exit_code_line = f"{_s_hdr}\n"
            break
    if fmt_name == "git_diff_status":
        outline = _facade_get("_build_git_diff_status_digest", _build_git_diff_status_digest)(lines, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n{exit_code_line}"
            f"Tool `{tool_name}` stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with 100% modified-file recall:\n{outline}\n"
        )
    elif fmt_name == "test_suite_stdout":
        outline = _facade_get("_build_test_suite_stdout_digest", _build_test_suite_stdout_digest)(
            lines, max_bytes=digest_byte_budget, preserve_fuller_tail=preserve_fuller_tail,
        )
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n{exit_code_line}"
            f"Tool `{tool_name}` test log ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with 100% failure & assertion recall:\n{outline}\n"
        )
    elif fmt_name == "linter_diagnostics_stdout":
        outline = _facade_get("_build_linter_diagnostics_digest", _build_linter_diagnostics_digest)(lines, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n{exit_code_line}"
            f"Tool `{tool_name}` linter stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted by file & rule:\n{outline}\n"
        )
    elif fmt_name == "swift_build_stdout":
        outline = _facade_get("_build_swift_build_digest", _build_swift_build_digest)(lines, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n{exit_code_line}"
            f"Tool `{tool_name}` build log ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with 100% error/warning recall:\n{outline}\n"
        )
    elif fmt_name == "python_inline_stdout":
        outline = _facade_get("_build_python_inline_digest", _build_python_inline_digest)(lines, raw_text, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n{exit_code_line}"
            f"Tool `{tool_name}` python -c stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with traceback/error recall:\n{outline}\n"
        )
    elif fmt_name == "grep_grouped_stdout":
        outline = _facade_get("_build_grep_grouped_stdout_digest", _build_grep_grouped_stdout_digest)(lines, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n{exit_code_line}"
            f"Tool `{tool_name}` search stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"grouped by file:\n{outline}\n"
        )
    elif fmt_name == "dir_listing_stdout":
        clean_ls = [ln for ln in _strip_harness_shell_wrapper_lines(lines) if ln.strip()]
        total_hdr = next((ln for ln in clean_ls if ln.startswith("total ")), "")
        dirs_cnt = sum(1 for ln in clean_ls if ln.startswith("d"))
        files_cnt = sum(1 for ln in clean_ls if ln.startswith("-"))
        links_cnt = sum(1 for ln in clean_ls if ln.startswith("l"))
        entry_lines = [ln for ln in clean_ls if not ln.startswith("total ")]
        head_n, tail_n = min(20, len(entry_lines)), min(15, max(0, len(entry_lines) - min(20, len(entry_lines))))
        ls_parts = [f"[Directory Listing Digest: {len(entry_lines):,} entries ({dirs_cnt} dirs, {files_cnt} files, {links_cnt} symlinks)]:"]
        if total_hdr:
            ls_parts.append(f"  {total_hdr}")
        ls_parts.extend(f"  {ln[:160]}" for ln in entry_lines[:head_n])
        if len(entry_lines) > head_n + tail_n:
            ls_parts.append(f"  ... [{len(entry_lines) - head_n - tail_n:,} middle entries omitted] ...")
        if tail_n > 0:
            ls_parts.extend(f"  {ln[:160]}" for ln in entry_lines[-tail_n:])
        outline = "\n".join(ls_parts)[: max(800, digest_byte_budget)]
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n{exit_code_line}"
            f"Tool `{tool_name}` directory listing ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with head/tail + entry summary:\n{outline}\n"
        )
    else:
        _cmd_trimmed_body, _cmd_family = "", ""
        if command and fmt_name == "text_outline" and not preserve_fuller_tail:
            try:
                from whole_body_compute.organs.command_reflex import trim_command_output

                _trim_res = trim_command_output(
                    command, raw_text, max_lines=max(20, min(max_lines, 55)), max_chars=max(1200, digest_byte_budget),
                )
                if _trim_res.get("trimmed") and _trim_res.get("output"):
                    _cmd_trimmed_body = str(_trim_res["output"])
                    _cmd_family = str(_trim_res.get("family") or "shell")
            except Exception:
                _cmd_trimmed_body = ""
        if _cmd_trimmed_body:
            fmt_name = f"command_reflex_{_cmd_family}"
            outline = _cmd_trimmed_body[: max(800, digest_byte_budget)]
            compressed_str = (
                f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n{exit_code_line}"
                f"Tool `{tool_name}` stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
                f"compacted via command_reflex ({_cmd_family}):\n{outline}\n"
            )
        else:
            outline = (
                _facade_get("_build_python_repr_outline", _build_python_repr_outline)(raw_text, max_items=30)
                if fmt_name == "python_repr"
                else _facade_get("_build_fast_file_symbol_outline", _build_fast_file_symbol_outline)(virtual_path, raw_text, max_items=30)
            )
            eff_tail_lines = max(tail_lines, 120) if preserve_fuller_tail else tail_lines
            max_head_chars = min(max(300, min(2000, max_bytes // 4)), max(300, int(byte_len * 0.20)))
            max_tail_chars = min(max(6000, min(16000, max_bytes * 2)), max(1200, int(byte_len * 0.60))) if preserve_fuller_tail else max_head_chars
            line_trunc_limit = 500 if preserve_fuller_tail else 200
            head_preview = "\n".join(
                (ln[:200] + "...[line truncated]") if len(ln) > 200 else ln for ln in lines[: max(1, head_lines)]
            )[:max_head_chars]
            tail_preview = ""
            if total_lines > head_lines:
                tail_preview = "\n".join(
                    (ln[:line_trunc_limit] + "...[line truncated]") if len(ln) > line_trunc_limit else ln
                    for ln in lines[-max(1, eff_tail_lines) :]
                )[:max_tail_chars]
            elif total_lines == 1 and len(raw_text) > 400:
                tail_preview = "..." + raw_text[-min(200, max_tail_chars // 2) :]
            compressed_str = (
                f"🛡️ Blood-Brain Barrier PostToolOutput Pre-Ingestion Context Shield ({fmt_name}):\n{exit_code_line}"
                f"Tool `{tool_name}` output on `{virtual_path.name}` was {total_lines:,} lines "
                f"({byte_len / 1024:.1f} KB). Replaced prior to LLM context ingestion with "
                f"Structural Index + Head/Tail Slice:\n"
                f"--- [STRUCTURAL SYMBOL / SCHEMA MAP ({fmt_name})] ---\n{outline}\n"
                f"--- [HEAD SLICE (L1-L{min(total_lines, head_lines)})] ---\n{head_preview}\n"
            )
            if tail_preview:
                compressed_str += f"--- [TAIL SLICE (L{max(1, total_lines - eff_tail_lines + 1)}-L{total_lines})] ---\n{tail_preview}\n"
            if fmt_name == "markdown_outline":
                compressed_str += "👉 Re-read only the needed `Lstart-Lend` line range or query Foveal Memory (`body memory recall`).\n"

    # Strict Monotonicity Guard: never inflate or waste Airlock vault writes on buffers that
    # are already >=92% pure failure tracebacks / dense signal.
    airlock_enabled = os.environ.get("WBC_AIRLOCK_VAULT_DISABLED") != "1"
    est_receipt_bytes = 210 if airlock_enabled else 0
    if len(compressed_str.encode("utf-8", errors="replace")) + est_receipt_bytes >= int(byte_len * 0.92):
        return {
            "sliced": False, "tool_name": tool_name, "target_path": str(target_path or virtual_path),
            "format_detected": fmt_name, "original_lines": total_lines, "original_bytes": byte_len,
            "structural_map": "",
            "content": raw_text if isinstance(raw_output, (bytes, bytearray)) else raw_output,
            "direct_tokens_saved": 0, "quadratic_tokens_saved": 0,
            "airlock_blob_id": "", "airlock_receipt": "",
        }

    airlock_blob_id, airlock_receipt = "", ""
    if airlock_enabled:
        try:
            from whole_body_compute.organs.immune_vault import store_airlock_blob

            vault_info = store_airlock_blob(raw_text)
            airlock_blob_id = str(vault_info.get("blob_id") or "")
            airlock_receipt = str(vault_info.get("receipt") or "")
        except Exception:
            airlock_blob_id, airlock_receipt = "", ""
    if airlock_receipt:
        compressed_str += f"{airlock_receipt}\n"

    sliced_byte_len = len(compressed_str.encode("utf-8", errors="replace"))
    direct_tokens_saved = max(0, max(1, byte_len // 4) - max(1, sliced_byte_len // 4))
    quadratic_tokens_saved = direct_tokens_saved * max(1, 25 - int(step_idx or 0))
    return {
        "sliced": True, "tool_name": tool_name, "target_path": str(target_path or virtual_path),
        "format_detected": fmt_name, "original_lines": total_lines, "original_bytes": byte_len,
        "structural_map": outline, "content": compressed_str,
        "direct_tokens_saved": direct_tokens_saved, "quadratic_tokens_saved": quadratic_tokens_saved,
        "airlock_blob_id": airlock_blob_id, "airlock_receipt": airlock_receipt,
    }


_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    ".ast_summary": (
        "PROTECTED_CONFIG_FILES", "_PARENT_AST_SUMMARY_CACHE", "_PARENT_AST_SUMMARY_LOCK",
        "_build_scoped_changed_module", "_fast_extract_ast_summary", "_fast_is_tautological",
        "_fast_three_stage_ast_secgate", "_has_skip_decorator", "_render_ast_call_span",
    ),
    ".audit_rotation": (
        "BINARY_MEDIA_EXTENSIONS", "DEFAULT_MAX_AUDIT_ARCHIVES", "DEFAULT_MAX_AUDIT_LOG_BYTES",
        "DEFAULT_ROTATE_KEEP_BYTES", "_AUDIT_KNOWN_DIRS", "_FAST_SECRET_RE",
        "_append_immune_audit_event", "_get_audit_log_path",
        "_resolve_audit_rotation_thresholds", "append_immune_audit_event",
        "rotate_immune_audit_log",
    ),
    ".markdown_imports": (
        "MARKDOWN_EXTENSIONS", "_IMPORT_FOOTER_CACHE", "_IMPORT_FOOTER_CACHE_MAXSIZE",
        "_IMPORT_FOOTER_LOCK", "_JS_TS_IMPORT_EXTENSIONS", "_JS_TS_IMPORT_SPEC_RE",
        "_JS_TS_SOURCE_EXTENSIONS", "_MD_FENCE_RE", "_MD_HEADING_RE", "_STDLIB_MODULES",
        "_WORKSPACE_ROOTS_CACHE", "_collect_top_level_py_import_nodes",
        "_discover_workspace_and_search_roots", "_probe_js_ts_specifier",
        "_probe_py_module_path", "_resolve_workspace_imports_footer",
        "extract_markdown_heading_map", "format_markdown_heading_map", "is_markdown_path",
        "slice_markdown_monster_file",
    ),
    ".outline_cache": (
        "MONOLITH_OUTLINE_CACHE_MAXSIZE", "MonolithOutlineLRUCache", "_MONOLITH_OUTLINE_CACHE",
        "_OUTLINE_MMAP_LOCK", "_OUTLINE_MMAP_MEM_CACHE", "_build_fast_file_symbol_outline",
        "_extract_predictive_ast_slice", "_get_outline_slab_path", "_read_outline_mmap_slab",
        "_write_outline_mmap_slab", "clear_monolith_outline_cache",
        "extract_autoslice_context_header", "get_monolith_outline_cache",
        "make_monolith_cache_key",
    ),
    ".traceback_slicer": (
        "_PY_ERROR_LINE_RE", "_build_python_inline_digest", "_build_python_repr_outline",
        "_extract_defaultdict_body", "_extract_stack_trace_source_slice",
        "_extract_stack_trace_source_slices", "_resolve_traceback_source_file",
    ),
    ".log_jsonl": (
        "_CARGO_ITEM_RE", "_FAILURE_SECTION_START_RE", "_FAILURE_SECTION_STOP_RE",
        "_FINAL_TEST_SUMMARY_RE", "_GO_PKG_OK_RE", "_GO_RESULT_RE", "_GO_RUN_RE",
        "_JEST_FAIL_RE", "_JEST_PASS_RE", "_JSONL_SUMMARY_KEYS", "_JSONL_TAG_KEYS",
        "_PYTEST_DOT_PROGRESS_RE", "_PYTEST_ITEM_RE", "_build_test_suite_stdout_digest",
        "_compact_jsonl_value", "_extract_fast_jsonl_slice", "_extract_fast_log_digest",
        "_extract_fast_log_digest_and_offset", "_summarize_jsonl_record",
        "extract_fast_jsonl_slice", "is_jsonl_path",
    ),
    ".cli_digests": (
        "_GIT_PORCELAIN_LINE_RE", "_GREP_LINE_RE", "_HARNESS_SHELL_WRAPPER_PREFIXES",
        "_LINTER_ARROW_RE", "_LINTER_DIAG_RE", "_LS_LONG_LINE_RE", "_RG_HEADING_LINE_RE",
        "_RUFF_CRITICAL_CODE_RE", "_RUFF_FULL_HEAD_RE", "_SHELL_CD_CHAIN_RE",
        "_SHELL_CMD_GIT_DIFF_RE", "_SHELL_CMD_LS_RE", "_SHELL_CMD_PYTEST_RE",
        "_SHELL_CMD_PY_INLINE_RE", "_SHELL_CMD_RG_RE", "_SHELL_CMD_RUFF_RE",
        "_SHELL_CMD_SWIFT_RE", "_SHELL_ENV_ASSIGN_RE", "_SHELL_OUTPUT_TOOL_NAMES",
        "_SHELL_PY_MOD_RE", "_SHELL_UV_RUN_RE", "_SWIFT_DIAG_RE", "_SWIFT_PROGRESS_RE",
        "_SWIFT_SUMMARY_RE", "_build_git_diff_status_digest",
        "_build_grep_grouped_stdout_digest", "_build_linter_diagnostics_digest",
        "_build_swift_build_digest", "_classify_shell_command_compactor",
        "_looks_like_grep_file_token", "_strip_harness_shell_wrapper_lines",
        "_unwrap_shell_command_prefix",
    ),
}

_LAZY_ATTR_MAP: dict[str, str] = {
    sym: mod for mod, syms in _MODULE_EXPORTS.items() for sym in syms
}

__all__ = (
    "BINARY_MEDIA_EXTENSIONS", "DEFAULT_MAX_AUDIT_ARCHIVES", "DEFAULT_MAX_AUDIT_LOG_BYTES", "DEFAULT_ROTATE_KEEP_BYTES",
    "MARKDOWN_EXTENSIONS", "MONOLITH_OUTLINE_CACHE_MAXSIZE", "PROTECTED_CONFIG_FILES", "_AUDIT_KNOWN_DIRS",
    "_CARGO_ITEM_RE", "_FAILURE_SECTION_START_RE", "_FAILURE_SECTION_STOP_RE", "_FAST_SECRET_RE",
    "_FINAL_TEST_SUMMARY_RE", "_GIT_PORCELAIN_LINE_RE", "_GO_PKG_OK_RE", "_GO_RESULT_RE",
    "_GO_RUN_RE", "_GREP_LINE_RE", "_HARNESS_SHELL_WRAPPER_PREFIXES", "_IMPORT_FOOTER_CACHE",
    "_IMPORT_FOOTER_CACHE_MAXSIZE", "_IMPORT_FOOTER_LOCK", "_JEST_FAIL_RE", "_JEST_PASS_RE",
    "_JSONL_SUMMARY_KEYS", "_JSONL_TAG_KEYS", "_JS_TS_IMPORT_EXTENSIONS", "_JS_TS_IMPORT_SPEC_RE",
    "_JS_TS_SOURCE_EXTENSIONS", "_LINTER_ARROW_RE", "_LINTER_DIAG_RE", "_LS_LONG_LINE_RE",
    "_MD_FENCE_RE", "_MD_HEADING_RE", "_MONOLITH_OUTLINE_CACHE", "_OUTLINE_MMAP_LOCK",
    "_OUTLINE_MMAP_MEM_CACHE", "_PARENT_AST_SUMMARY_CACHE", "_PARENT_AST_SUMMARY_LOCK", "_PYTEST_DOT_PROGRESS_RE",
    "_PYTEST_ITEM_RE", "_PY_ERROR_LINE_RE", "_RG_HEADING_LINE_RE", "_RUFF_CRITICAL_CODE_RE",
    "_RUFF_FULL_HEAD_RE", "_SHELL_CD_CHAIN_RE", "_SHELL_CMD_GIT_DIFF_RE", "_SHELL_CMD_LS_RE",
    "_SHELL_CMD_PYTEST_RE", "_SHELL_CMD_PY_INLINE_RE", "_SHELL_CMD_RG_RE", "_SHELL_CMD_RUFF_RE",
    "_SHELL_CMD_SWIFT_RE", "_SHELL_ENV_ASSIGN_RE", "_SHELL_OUTPUT_TOOL_NAMES", "_SHELL_PY_MOD_RE",
    "_SHELL_UV_RUN_RE", "_STDLIB_MODULES", "_SWIFT_DIAG_RE", "_SWIFT_PROGRESS_RE",
    "_SWIFT_SUMMARY_RE", "_WORKSPACE_ROOTS_CACHE", "MonolithOutlineLRUCache", "_append_immune_audit_event",
    "_build_fast_file_symbol_outline", "_build_git_diff_status_digest", "_build_grep_grouped_stdout_digest", "_build_linter_diagnostics_digest",
    "_build_python_inline_digest", "_build_python_repr_outline", "_build_scoped_changed_module", "_build_swift_build_digest",
    "_build_test_suite_stdout_digest", "_classify_shell_command_compactor", "_collect_top_level_py_import_nodes", "_compact_jsonl_value",
    "_detect_buffer_schema_format", "_detect_cli_stdout_schema", "_discover_workspace_and_search_roots", "_extract_defaultdict_body",
    "_extract_fast_jsonl_slice", "_extract_fast_log_digest", "_extract_fast_log_digest_and_offset", "_extract_predictive_ast_slice",
    "_extract_stack_trace_source_slice", "_extract_stack_trace_source_slices", "_fast_extract_ast_summary", "_fast_is_tautological",
    "_fast_three_stage_ast_secgate", "_get_audit_log_path", "_get_outline_slab_path", "_has_skip_decorator",
    "_looks_like_grep_file_token", "_probe_js_ts_specifier", "_probe_py_module_path", "_read_outline_mmap_slab",
    "_render_ast_call_span", "_resolve_audit_rotation_thresholds", "_resolve_traceback_source_file", "_resolve_workspace_imports_footer",
    "_strip_harness_shell_wrapper_lines", "_summarize_jsonl_record", "_unwrap_shell_command_prefix", "_write_outline_mmap_slab",
    "append_immune_audit_event", "clear_monolith_outline_cache", "extract_autoslice_context_header", "extract_fast_jsonl_slice",
    "extract_markdown_heading_map", "format_markdown_heading_map", "get_monolith_outline_cache", "is_jsonl_path",
    "is_markdown_path", "make_monolith_cache_key", "rotate_immune_audit_log", "slice_markdown_monster_file",
    "slice_post_tool_output_buffer",
)


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_ATTR_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_ATTR_MAP))
