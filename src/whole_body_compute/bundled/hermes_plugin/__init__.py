"""
Whole Body Compute Blood-Brain Barrier (`wbc-shield`) thin Hermes plugin.

Provides fail-open, <5ms in-place output compaction for:
  - `transform_tool_result`: large file-reading / search tool payloads (head + AST/symbol/error digest + tail)
  - `transform_terminal_output`: large terminal outputs (preserving Traceback/ERROR/FAILED/AssertionError blocks + head/tail)

Kill switch: set `WBC_HERMES_SHIELD_DISABLE=1` to bypass all transformations.
Zero-PII telemetry: appends compact numeric savings records (`0o600`) to
`~/.whole_body_compute/run/hermes_shield_events.jsonl`.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

_FILE_READ_TOOLS = frozenset(
    {
        "read_file",
        "view_file",
        "search_files",
        "grep",
        "grep_search",
        "find_by_name",
        "read",
        "file_read",
        "list_dir",
    }
)

_SYMBOL_LINE_RE = re.compile(
    r"^\s*(?:async\s+def|def|class|export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|interface|type)|"
    r"function|interface|struct|enum|impl|fn|pub\s+fn|type)\s+\w+"
)

_ERROR_LINE_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|\b(?:ERROR|FAILED|AssertionError|Exception|CRITICAL|FATAL|"
    r"SyntaxError|TypeError|ValueError|RuntimeError|KeyError|AttributeError|ImportError|ModuleNotFoundError)\b|panic:)"
)

_MARKDOWN_EXTENSIONS = frozenset({".md", ".mdx", ".markdown"})
_NON_MARKDOWN_EXTENSIONS = frozenset(
    {
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".astro",
        ".rs",
        ".go",
        ".java",
        ".kt",
        ".kts",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".rb",
        ".php",
        ".sh",
        ".bash",
        ".zsh",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".sql",
        ".csv",
        ".html",
        ".htm",
        ".css",
        ".xml",
        ".log",
    }
)
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,3})[ \t]+(.+)$")
_MD_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_HERMES_LINENO_RE = re.compile(r"^\d+\|")
_PROFILE_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]")

_TOOL_RESULT_MIN_CHARS = 16000
_TOOL_RESULT_MIN_LINES = 400
_TOOL_RESULT_MIN_SAVINGS_RATIO = 0.30

_TERMINAL_MIN_CHARS = 12000
_TERMINAL_MIN_LINES = 250
_TERMINAL_MIN_SAVINGS_RATIO = 0.20


def _is_disabled() -> bool:
    return os.environ.get("WBC_HERMES_SHIELD_DISABLE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _events_jsonl_path() -> Path:
    run_dir_env = os.environ.get("WBC_RUN_DIR", "").strip()
    if run_dir_env:
        return Path(run_dir_env) / "hermes_shield_events.jsonl"
    data_dir_env = os.environ.get("WBC_DATA_DIR", "").strip()
    base = Path(data_dir_env) if data_dir_env else (Path.home() / ".whole_body_compute")
    return base / "run" / "hermes_shield_events.jsonl"


def _resolve_profile(kwargs: dict[str, Any]) -> str:
    """Resolve the active Hermes profile from hook kwargs, env vars, or plugin file path."""
    explicit = kwargs.get("profile")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    env_prof = os.environ.get("HERMES_PROFILE", "").strip()
    if env_prof:
        return env_prof
    hermes_home = os.environ.get("HERMES_HOME", "").strip()
    if hermes_home:
        p = Path(hermes_home)
        if p.parent.name == "profiles" and p.name:
            return p.name
    try:
        parts = Path(__file__).resolve().parts
        for idx in range(len(parts) - 2):
            if parts[idx] == "profiles" and parts[idx + 2] == "plugins" and parts[idx + 1]:
                return parts[idx + 1]
    except Exception:  # noqa: BLE001, S110
        pass
    return "default"


def _log_shield_event(
    *,
    event: str,
    tool_name: str,
    profile: str,
    chars_before: int,
    chars_after: int,
    tokens_saved: int,
) -> None:
    """Append a zero-PII attribution record to `~/.whole_body_compute/run/hermes_shield_events.jsonl` (0o600)."""
    try:
        log_path = _events_jsonl_path()
        if log_path.is_symlink():
            return
        log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(log_path.parent, 0o700)
        except OSError:
            pass
        safe_profile = _PROFILE_SANITIZE_RE.sub("_", str(profile or "default"))[:64] or "default"
        record = {
            "ts": round(time.time(), 3),
            "event": str(event),
            "tool_name": str(tool_name),
            "profile": safe_profile,
            "chars_before": int(chars_before),
            "chars_after": int(chars_after),
            "tokens_saved": int(tokens_saved),
            "source": "wbc-shield-plugin",
        }
        line = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(log_path), flags, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
        try:
            os.chmod(log_path, 0o600)
        except OSError:
            pass
    except Exception:  # noqa: BLE001, S110
        pass


def _take_capped_lines(lines: list[str], max_chars: int) -> list[str]:
    out: list[str] = []
    total = 0
    for ln in lines:
        add = len(ln) + 1
        if total + add > max_chars and out:
            break
        out.append(ln)
        total += add
    return out


def _extract_arg_path(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    for key in ("path", "file_path", "TargetFile", "AbsolutePath", "filename", "file"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _strip_hermes_lineno(line: str) -> str:
    return _HERMES_LINENO_RE.sub("", line, count=1)


def _extract_markdown_headings(lines: list[str]) -> list[tuple[int, str, int, int]]:
    """Extract (level, title, start_line, end_line) for H1-H3 headings outside code fences."""
    total_lines = len(lines)
    if total_lines == 0:
        return []
    headings: list[list[Any]] = []
    open_stack: list[int] = []
    fence_char: str | None = None
    fence_len = 0

    for idx, raw_line in enumerate(lines, start=1):
        line = _strip_hermes_lineno(raw_line)
        stripped = line.lstrip()
        if not stripped:
            continue
        c0 = stripped[0]
        if fence_char is not None:
            if c0 == fence_char:
                m_close = _MD_FENCE_RE.match(line)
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
            m_open = _MD_FENCE_RE.match(line)
            if m_open:
                marker = m_open.group(1)
                rest = m_open.group(2)
                if not (marker[0] == "`" and "`" in rest):
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue

        if c0 != "#":
            continue

        m_hdr = _MD_HEADING_RE.match(line)
        if not m_hdr:
            continue
        level = len(m_hdr.group(1))
        title = m_hdr.group(2).strip()
        if title.endswith("#"):
            without_hashes = title.rstrip("#")
            if not without_hashes or without_hashes[-1] in (" ", "\t"):
                title = without_hashes.rstrip(" \t")
        if not title:
            continue

        while open_stack and headings[open_stack[-1]][0] >= level:
            prev_idx = open_stack.pop()
            headings[prev_idx][3] = idx - 1

        headings.append([level, title, idx, total_lines])
        open_stack.append(len(headings) - 1)

    return [(int(h[0]), str(h[1]), int(h[2]), int(h[3])) for h in headings]


def _is_markdown_payload(
    args: Any,
    lines: list[str],
    headings: list[tuple[int, str, int, int]],
) -> bool:
    arg_path = _extract_arg_path(args)
    if arg_path:
        p = Path(arg_path)
        suffix = p.suffix.lower()
        if suffix in _MARKDOWN_EXTENSIONS or p.name.upper() in (
            "CLAUDE.MD",
            "AGENTS.MD",
            "README.MD",
            "SKILL.MD",
        ):
            return True
        if suffix in _NON_MARKDOWN_EXTENSIONS:
            return False

    if len(headings) < 3:
        return False

    # Avoid misclassifying comment-heavy source code without a path argument
    code_sym_hits = 0
    fence_char: str | None = None
    fence_len = 0
    for raw_line in lines[:250]:
        line = _strip_hermes_lineno(raw_line)
        stripped = line.lstrip()
        if not stripped:
            continue
        c0 = stripped[0]
        if fence_char is not None:
            if c0 == fence_char:
                m_close = _MD_FENCE_RE.match(line)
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
            m_open = _MD_FENCE_RE.match(line)
            if m_open and not (m_open.group(1)[0] == "`" and "`" in m_open.group(2)):
                fence_char = m_open.group(1)[0]
                fence_len = len(m_open.group(1))
                continue
        if _SYMBOL_LINE_RE.match(line):
            code_sym_hits += 1
            if code_sym_hits >= 3 and code_sym_hits >= len(headings):
                return False
    return True


def _compact_markdown_result(
    text: str,
    lines: list[str],
    headings: list[tuple[int, str, int, int]],
    *,
    min_chars: int = _TOOL_RESULT_MIN_CHARS,
) -> str | None:
    n_lines = len(lines)
    if n_lines <= 120 and len(text) < min_chars:
        return None

    head_lines = _take_capped_lines(lines[:50], 3500)
    tail_count = min(25, max(10, n_lines // 20))
    tail_start_idx = max(len(head_lines), n_lines - tail_count)
    tail_slice = lines[tail_start_idx:]
    tail_lines = list(reversed(_take_capped_lines(list(reversed(tail_slice)), 1500))) if tail_slice else []

    mid_start = len(head_lines)
    mid_end = max(mid_start, n_lines - len(tail_lines))

    toc_lines: list[str] = []
    for level, title, s_ln, e_ln in headings[:80]:
        indent = "  " * (level - 1)
        hashes = "#" * level
        toc_lines.append(f"- {indent}{hashes} {title[:76]} (L{s_ln}-L{e_ln})")
    if len(headings) > 80:
        toc_lines.append(f"- ... (+{len(headings) - 80} more headings)")

    parts: list[str] = ["\n".join(head_lines)]
    if mid_end > mid_start:
        parts.append(f"... [omitted {mid_end - mid_start} middle lines (L{mid_start + 1}-L{mid_end})] ...")
    if toc_lines:
        parts.append(f"[Markdown Heading Map ({len(headings)} sections)]:\n" + "\n".join(toc_lines))
    else:
        parts.append("[Markdown Heading Map (0 sections)]:\n- (No H1-H3 headings detected)")
    if tail_lines:
        parts.append("\n".join(tail_lines))
    parts.append("Tip: Re-read only the needed Lstart-Lend section range or query Foveal Memory.")
    return "\n".join(parts)


def _compact_file_result(
    text: str,
    *,
    min_chars: int = _TOOL_RESULT_MIN_CHARS,
) -> str | None:
    lines = text.splitlines()
    n_lines = len(lines)
    if n_lines <= 120 and len(text) < min_chars:
        return None

    head_count = min(80, max(20, n_lines // 6))
    tail_count = min(40, max(15, n_lines // 10))
    if head_count + tail_count >= n_lines:
        # Very long lines with few newlines: slice head/tail by characters
        head_s = text[:4000]
        tail_s = text[-2000:]
        omitted_chars = max(0, len(text) - len(head_s) - len(tail_s))
        return f"{head_s}\n... [omitted {omitted_chars} chars] ...\n{tail_s}"

    head_lines = _take_capped_lines(lines[:head_count], 4000)
    tail_slice = lines[n_lines - tail_count :]
    tail_lines = list(reversed(_take_capped_lines(list(reversed(tail_slice)), 2000)))

    mid_start = len(head_lines)
    mid_end = max(mid_start, n_lines - len(tail_lines))
    mid_lines = lines[mid_start:mid_end]

    symbols: list[str] = []
    errors: list[str] = []
    for offset, ln in enumerate(mid_lines):
        lineno = mid_start + offset + 1
        clean_ln = _strip_hermes_lineno(ln)
        if len(symbols) < 60 and _SYMBOL_LINE_RE.match(clean_ln):
            symbols.append(f"L{lineno}: {clean_ln.strip()[:120]}")
        elif len(errors) < 30 and _ERROR_LINE_RE.search(clean_ln):
            errors.append(f"L{lineno}: {clean_ln.strip()[:140]}")

    parts: list[str] = ["\n".join(head_lines)]
    parts.append(f"... [omitted {len(mid_lines)} middle lines (L{mid_start + 1}-L{mid_end})] ...")
    if symbols:
        parts.append("[AST / Key Symbols]:\n" + "\n".join(symbols))
    if errors:
        parts.append("[Error / Traceback Highlights]:\n" + "\n".join(errors))
    if tail_lines:
        parts.append("\n".join(tail_lines))
    return "\n".join(parts)


def _compact_terminal_output(text: str) -> str | None:
    lines = text.splitlines()
    n_lines = len(lines)
    if n_lines <= 100 and len(text) < _TERMINAL_MIN_CHARS:
        return None

    head_count = min(40, max(15, n_lines // 8))
    tail_count = min(60, max(20, n_lines // 6))
    if head_count + tail_count >= n_lines:
        head_s = text[:2500]
        tail_s = text[-3500:]
        omitted_chars = max(0, len(text) - len(head_s) - len(tail_s))
        return f"{head_s}\n... [omitted {omitted_chars} chars] ...\n{tail_s}"

    head_lines = _take_capped_lines(lines[:head_count], 2500)
    tail_slice = lines[n_lines - tail_count :]
    tail_lines = list(reversed(_take_capped_lines(list(reversed(tail_slice)), 3500)))

    mid_start = len(head_lines)
    mid_end = max(mid_start, n_lines - len(tail_lines))

    kept_indices: set[int] = set()
    idx = mid_start
    while idx < mid_end and len(kept_indices) < 90:
        ln = lines[idx]
        if "Traceback (most recent call last):" in ln:
            tb_end = min(mid_end, idx + 14)
            last_tb = idx
            for j in range(idx, tb_end):
                kept_indices.add(j)
                last_tb = j
                if j > idx and re.match(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Exit)\b", lines[j]):
                    break
            idx = last_tb + 1
            continue
        if _ERROR_LINE_RE.search(ln):
            for j in range(max(mid_start, idx - 1), min(mid_end, idx + 2)):
                kept_indices.add(j)
        idx += 1

    parts: list[str] = ["\n".join(head_lines)]
    if kept_indices:
        sorted_idx = sorted(kept_indices)
        block_lines: list[str] = []
        prev_i = mid_start - 1
        for i in sorted_idx:
            if i > prev_i + 1:
                block_lines.append(f"... [omitted {i - prev_i - 1} lines] ...")
            block_lines.append(lines[i][:240])
            prev_i = i
        if prev_i + 1 < mid_end:
            block_lines.append(f"... [omitted {mid_end - prev_i - 1} lines] ...")
        parts.append("\n".join(block_lines))
    else:
        parts.append(f"... [omitted {mid_end - mid_start} repetitive middle lines] ...")

    if tail_lines:
        parts.append("\n".join(tail_lines))
    return "\n".join(parts)


def _with_footer(body: str, chars_before: int) -> tuple[str, int, int]:
    # Compute final char count including footer accurately
    provisional_after = len(body) + 72
    tokens_saved = max(1, (chars_before - provisional_after) // 4)
    footer = f"\n[WBC Shield: compacted {chars_before} -> {len(body)} chars (~{tokens_saved} tokens saved)]"
    final_text = body + footer
    chars_after = len(final_text)
    tokens_saved = max(1, (chars_before - chars_after) // 4)
    footer = f"\n[WBC Shield: compacted {chars_before} -> {chars_after} chars (~{tokens_saved} tokens saved)]"
    final_text = body + footer
    return final_text, len(final_text), tokens_saved


def _on_transform_tool_result(
    tool_name: str = "",
    args: Any = None,
    result: Any = None,
    **kwargs: Any,
) -> str | None:
    """Compact oversized file-reading tool results in-place (<5ms, fail-open)."""
    try:
        if _is_disabled():
            return None
        if not isinstance(result, str):
            return None
        norm_tool = str(tool_name or "").strip().lower()
        if norm_tool not in _FILE_READ_TOOLS:
            return None
        chars_before = len(result)
        parsed_obj: dict[str, Any] | None = None
        work_text = result
        if result.lstrip().startswith("{"):
            try:
                maybe_obj = json.loads(result)
                if isinstance(maybe_obj, dict) and isinstance(maybe_obj.get("content"), str):
                    parsed_obj = maybe_obj
                    work_text = maybe_obj["content"]
            except (ValueError, TypeError):
                parsed_obj = None

        line_count = work_text.count("\n") + 1
        if chars_before < _TOOL_RESULT_MIN_CHARS and line_count <= _TOOL_RESULT_MIN_LINES:
            return None

        arg_path = _extract_arg_path(args)
        if not arg_path and parsed_obj is not None:
            arg_path = _extract_arg_path(parsed_obj)
        arg_suffix = Path(arg_path).suffix.lower() if arg_path else ""
        md_args = args if _extract_arg_path(args) else (parsed_obj or args)
        compacted_body: str | None = None
        if arg_suffix not in _NON_MARKDOWN_EXTENSIONS:
            md_lines = work_text.splitlines()
            md_headings = _extract_markdown_headings(md_lines)
            if _is_markdown_payload(md_args, md_lines, md_headings):
                compacted_body = _compact_markdown_result(work_text, md_lines, md_headings, min_chars=0)
        if compacted_body is None:
            compacted_body = _compact_file_result(work_text, min_chars=0)
        if not compacted_body:
            return None

        if parsed_obj is not None:
            compacted_with_footer, _, _ = _with_footer(compacted_body, len(work_text))
            final_text = json.dumps(
                {**parsed_obj, "content": compacted_with_footer},
                separators=(",", ":"),
                ensure_ascii=False,
            )
            chars_after = len(final_text)
            if (
                chars_before <= 0
                or chars_after >= chars_before
                or (chars_before - chars_after) / chars_before < _TOOL_RESULT_MIN_SAVINGS_RATIO
            ):
                return None
            tokens_saved = max(1, (chars_before - chars_after) // 4)
        else:
            final_text, chars_after, tokens_saved = _with_footer(compacted_body, chars_before)
            if chars_before <= 0 or (chars_before - chars_after) / chars_before < _TOOL_RESULT_MIN_SAVINGS_RATIO:
                return None

        profile = _resolve_profile(kwargs)
        _log_shield_event(
            event="transform_tool_result",
            tool_name=norm_tool,
            profile=profile,
            chars_before=chars_before,
            chars_after=chars_after,
            tokens_saved=tokens_saved,
        )
        return final_text
    except Exception:  # noqa: BLE001
        return None


def _on_transform_terminal_output(
    command: str = "",
    output: str = "",
    returncode: int = 0,
    **kwargs: Any,
) -> str | None:
    """Compact oversized terminal outputs while preserving tracebacks/errors (<5ms, fail-open)."""
    try:
        if _is_disabled():
            return None
        if not isinstance(output, str):
            return None
        chars_before = len(output)
        line_count = output.count("\n") + 1
        if chars_before < _TERMINAL_MIN_CHARS and line_count <= _TERMINAL_MIN_LINES:
            return None

        compacted_body = _compact_terminal_output(output)
        if not compacted_body:
            return None

        final_text, chars_after, tokens_saved = _with_footer(compacted_body, chars_before)
        if chars_before <= 0 or (chars_before - chars_after) / chars_before < _TERMINAL_MIN_SAVINGS_RATIO:
            return None

        profile = _resolve_profile(kwargs)
        _log_shield_event(
            event="transform_terminal_output",
            tool_name="terminal",
            profile=profile,
            chars_before=chars_before,
            chars_after=chars_after,
            tokens_saved=tokens_saved,
        )
        return final_text
    except Exception:  # noqa: BLE001
        return None


def register(ctx: Any) -> None:
    """Register `wbc-shield` hooks with the Hermes plugin context (fail-open)."""
    try:
        if _is_disabled():
            return
        ctx.register_hook("transform_tool_result", _on_transform_tool_result)
        ctx.register_hook("transform_terminal_output", _on_transform_terminal_output)
    except Exception:  # noqa: BLE001
        return


__all__ = [
    "_on_transform_terminal_output",
    "_on_transform_tool_result",
    "register",
]
