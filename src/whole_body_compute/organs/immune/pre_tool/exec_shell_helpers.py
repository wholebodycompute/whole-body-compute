"""Shell segmentation, pytest auto-healing, and grep-bounding helpers for exec_gate."""

from __future__ import annotations

import re
from pathlib import Path

from whole_body_compute.organs.immune_shell import (
    _analyze_shell_structure,
    _extract_runner_subcommand,
    _find_unquoted_double_dash_rel_index,
    _inject_git_flags_before_double_dash,
    _iter_shell_token_spans,
)

_REDIR_TOKEN_RE = re.compile(
    r"^(?:\d*>>?|\d*<|&>>?|\d*>&\d+|\d*<&\d+)$"
)
_PYTEST_HELP_FLAGS = frozenset({"-h", "--help", "-V", "--version", "--collect-only", "--co"})
_PYTEST_OVERRIDE_FLAGS = frozenset({"-o", "--override-ini"})


def _split_shell_segments_with_seps(cmd_line: str) -> list[tuple[str, str]]:
    """Split a shell command on top-level unquoted control operators (`&&`, `||`, `;`, `|`, `&`, newline),
    preserving exact operators and surrounding whitespace as `(segment, separator)` pairs."""
    out: list[tuple[str, str]] = []
    stack: list[str] = []
    seg_start = 0
    i = 0
    n = len(cmd_line)
    while i < n:
        top = stack[-1] if stack else ""
        ch = cmd_line[i]
        if top == "single":
            if ch == "'":
                stack.pop()
            i += 1
            continue
        if ch == "\\":
            i += 2 if i + 1 < n else 1
            continue
        if top == "double":
            if ch == '"':
                stack.pop()
            elif ch == "$" and i + 1 < n and cmd_line[i + 1] == "(":
                stack.append("cmd_subst")
                i += 2
                continue
            elif ch == "`":
                stack.append("backtick")
            i += 1
            continue
        if top == "backtick":
            if ch == "`":
                stack.pop()
            elif ch == "'":
                stack.append("single")
            elif ch == '"':
                stack.append("double")
            i += 1
            continue
        if not stack:
            sep_len = 0
            if ch in (";", "\n"):
                sep_len = 1
            elif ch == "&":
                if i + 1 < n and cmd_line[i + 1] == "&":
                    sep_len = 2
                elif (i > 0 and cmd_line[i - 1] in (">", "<")) or (i + 1 < n and cmd_line[i + 1] == ">"):
                    i += 1
                    continue
                else:
                    sep_len = 1
            elif ch == "|":
                sep_len = 2 if (i + 1 < n and cmd_line[i + 1] == "|") else 1
            if sep_len:
                ws_l = i
                while ws_l > seg_start and cmd_line[ws_l - 1] in (" ", "\t"):
                    ws_l -= 1
                ws_r = i + sep_len
                while ws_r < n and cmd_line[ws_r] in (" ", "\t"):
                    ws_r += 1
                out.append((cmd_line[seg_start:ws_l], cmd_line[ws_l:ws_r]))
                seg_start = ws_r
                i = ws_r
                continue
        if ch == "'":
            stack.append("single")
        elif ch == '"':
            stack.append("double")
        elif ch == "`":
            stack.append("backtick")
        elif ch == "$" and i + 1 < n and cmd_line[i + 1] == "(":
            stack.append("cmd_subst")
            i += 2
            continue
        elif ch == "(":
            stack.append("paren")
        elif ch == ")" and top in ("paren", "cmd_subst"):
            stack.pop()
        i += 1
    out.append((cmd_line[seg_start:], ""))
    return out


def _split_trailing_redirection(seg: str) -> tuple[str, str]:
    """Separate trailing unquoted shell redirections (`>`, `>>`, `2>&1`, etc.) from a segment."""
    spans = _iter_shell_token_spans(seg)
    for tok_start, _tok_end, raw_tok, has_q in spans:
        if has_q:
            continue
        if _REDIR_TOKEN_RE.match(raw_tok) or raw_tok.startswith((">", "<", "&>", "1>", "2>")):
            return seg[:tok_start].rstrip(), seg[tok_start:].lstrip()
    return seg, ""


def _auto_heal_pytest_segment(seg: str) -> tuple[str, bool]:
    """Auto-heal a single shell segment invoking `uv run pytest` (or `pytest`).

    Returns `(segment_str, explicit_pytest_handled)`. When `explicit_pytest_handled` is True,
    the segment already has explicit pytest verbosity/config flags (e.g. `-q`, `-v`, `-r...`, `-o`)
    and should not have `-q` forced by fallback bloat rules.
    """
    stripped = seg.strip()
    if not stripped or "pytest" not in stripped:
        return seg, False
    struct = _analyze_shell_structure(stripped)
    if not struct["balanced"]:
        return seg, False
    if struct["is_outer_subshell"]:
        inner = stripped[1:-1].strip()
        healed_inner, inner_handled = _inspect_pytest_command(inner)
        if healed_inner:
            rebuilt = f"({healed_inner})"
            if _analyze_shell_structure(rebuilt)["balanced"]:
                return rebuilt, True
        return seg, inner_handled
    if struct["has_subshell_or_cmd_subst"]:
        return seg, False

    core_seg, redir_tail = _split_trailing_redirection(stripped)
    spans = _iter_shell_token_spans(core_seg)
    if not spans:
        return seg, False
    tokens = []
    for _s, _e, raw_tok, _hq in spans:
        tokens.append(
            raw_tok.strip("\"'")
            if raw_tok and raw_tok[0] in ("'", '"') and raw_tok[-1] == raw_tok[0]
            else raw_tok
        )

    cmd_idx = 0
    while cmd_idx < len(tokens):
        tok = tokens[cmd_idx]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
            cmd_idx += 1
            continue
        if tok in ("sudo", "nohup", "time"):
            cmd_idx += 1
            continue
        break
    if cmd_idx >= len(tokens):
        return seg, False

    base_cmd = Path(tokens[cmd_idx]).name.lower()
    rest_tokens = tokens[cmd_idx + 1 :]
    runner_tool, runner_args = _extract_runner_subcommand(base_cmd, rest_tokens)
    is_uv_pytest = base_cmd == "uv" and runner_tool == "pytest"
    is_pytest_cmd = base_cmd == "pytest" or runner_tool == "pytest"
    if not is_pytest_cmd:
        return seg, False

    raw_pytest_args = runner_args if runner_tool == "pytest" else rest_tokens
    args_offset = len(tokens) - len(raw_pytest_args)
    dd_idx = _find_unquoted_double_dash_rel_index(core_seg, tokens, args_offset)
    pytest_args = raw_pytest_args[:dd_idx] if dd_idx is not None else raw_pytest_args

    has_help = any(t in _PYTEST_HELP_FLAGS for t in pytest_args)
    if has_help:
        return seg, True

    has_quiet = any(
        t in ("-q", "--quiet") or (t.startswith("-") and not t.startswith("--") and "q" in t[1:])
        for t in pytest_args
    )
    has_verbose = any(
        t == "--verbose"
        or re.match(r"^-[vV]+$", t)
        or (t.startswith("-") and not t.startswith("--") and "v" in t[1:] and len(t) <= 4)
        for t in pytest_args
    )
    has_report_or_override = False
    override_has_tb = False
    skip_next = False
    for idx_p, pt in enumerate(pytest_args):
        if skip_next:
            if "--tb" in pt:
                override_has_tb = True
            skip_next = False
            continue
        if pt == "-r" or re.match(r"^-r[A-Za-z]+$", pt):
            has_report_or_override = True
            if pt == "-r":
                skip_next = idx_p + 1 < len(pytest_args)
            continue
        if pt in _PYTEST_OVERRIDE_FLAGS:
            has_report_or_override = True
            skip_next = idx_p + 1 < len(pytest_args)
            continue
        if pt.startswith(("-o=", "--override-ini=")):
            has_report_or_override = True
            if "--tb" in pt:
                override_has_tb = True
            continue

    # Preserve existing unbounded `pytest -vv` -> `pytest -q --tb=short` behavior in `inspect_shell_command_bloat`
    if (not is_uv_pytest) and has_verbose and not has_quiet:
        return seg, False

    has_tb = override_has_tb or any(t == "--tb" or t.startswith("--tb=") for t in pytest_args)
    add_flags: list[str] = []
    if not has_quiet and not has_verbose and not has_report_or_override:
        add_flags.append("-q")
    if not has_tb:
        add_flags.append("--tb=short")
    if not add_flags:
        return seg, True

    healed_core = _inject_git_flags_before_double_dash(core_seg, " ".join(add_flags))
    healed_full = f"{healed_core} {redir_tail}".strip() if redir_tail else healed_core
    return healed_full, (is_uv_pytest or has_verbose or has_report_or_override or has_quiet)


def _inspect_pytest_command(cmd_line: str) -> tuple[str | None, bool]:
    """Safely inject `-q` and/or `--tb=short` onto `uv run pytest` (and compatible `pytest`) segments."""
    if not cmd_line or "pytest" not in cmd_line or "<<" in cmd_line:
        return None, False
    if re.search(r"\bsleep\s+\d+", cmd_line):
        return None, False
    if not _analyze_shell_structure(cmd_line)["balanced"]:
        return None, False
    parts = _split_shell_segments_with_seps(cmd_line)
    changed = False
    all_pytest_handled = True
    saw_pytest_seg = False
    rebuilt: list[str] = []
    for seg, sep in parts:
        healed_seg, seg_handled = _auto_heal_pytest_segment(seg)
        if healed_seg != seg:
            changed = True
        if "pytest" in seg:
            saw_pytest_seg = True
            if not seg_handled:
                all_pytest_handled = False
        rebuilt.append(healed_seg)
        rebuilt.append(sep)
    explicit_handled = saw_pytest_seg and all_pytest_handled
    if not changed:
        return None, explicit_handled
    candidate = "".join(rebuilt).strip()
    if not candidate or not _analyze_shell_structure(candidate)["balanced"]:
        return None, False
    return candidate, explicit_handled


def _used_local_scout_recently(c_state: dict[str, object], window: int = 8) -> bool:
    """Return True if local_scout was invoked within the last `window` tool turns."""
    last_scout = int(c_state.get("last_local_scout_turn", 0) or 0)  # type: ignore[arg-type]
    if last_scout <= 0:
        return False
    cur_turns = int(c_state.get("total_tool_turns", 0) or 0)  # type: ignore[arg-type]
    return (cur_turns - last_scout) <= window


def _is_bounded_or_heredoc_grep(cmd_line: str) -> bool:
    """Return True if rg/grep is already bounded (-m/--max-count/head) or inside an inline python heredoc."""
    return bool(
        re.search(r"\bpython[0-9.]*\b[^\n]*<<", cmd_line)
        or re.search(r"(?:\s-m\s*\d+|\s--max-count(?:=|\s+)\d+|\|\s*head\s+(?:-c|-n|\d))", cmd_line)
    )
