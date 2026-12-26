"""Shell segmentation, pytest auto-healing, and grep-bounding helpers for exec_gate."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Any

from whole_body_compute.organs.immune_shell import (
    _DOCKER_EXEC_FLAGS_WITH_ARG,
    _analyze_shell_structure,
    _extract_runner_subcommand,
    _find_unquoted_double_dash_rel_index,
    _inject_git_flags_before_double_dash,
    _iter_shell_token_spans,
    _split_shell_chains_respecting_quotes,
    _split_shell_pipes_respecting_quotes,
    _unwrap_container_exec,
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


_ISOLATED_DOCKER_HOST_PIPE_CMDS = frozenset(
    {"head", "tail", "wc", "grep", "egrep", "fgrep", "awk", "sed", "cut", "jq", "sort", "uniq"}
)
_DOCKER_VASCULAR_NEVER_EXEMPT_RE = re.compile(
    r"(?i)/Users/|/Library/(?:Keychains|LaunchDaemons|LaunchAgents)/|"
    r"(?:~|\$\{?HOME\}?)/|\bsecurity\s+find-|"
    r"\.ssh/(?:id_|config\b|[^\s'\";|&]*\.(?:pem|key))|\.aws/(?:credentials|config|sso/)|"
    r"\b(?:docker\.sock|containerd\.sock|nsenter|unshare|capsh|chroot|mkfs|osascript)\b|"
    r"\b(?:WBC_ALLOW_SENSITIVE_ACTUATION|(?:WBC|VOICEFI)_CONTEXT_GATE_DISABLED|WBC_BENCHMARK_VANILLA_PASSTHROUGH)\s*=|"
    r":\(\)\s*\{\s*:\|:&\s*\}|"
    r"\brm\s+(?:-[a-zA-Z]*[rf][a-zA-Z]*\s+|--no-preserve-root\s+)+(?:/|~|\$\{?HOME\}?)(?:\s|$)"
)
_DOCKER_PRIV_NEVER_EXEMPT_RE = re.compile(
    r"(?i)(?:^|[;&|]\s*|/usr/bin/|/bin/|env\s+)(?:sudo|doas|pkexec)\s+|"
    r"/etc/sudoers|\bNOPASSWD\s*:\s*ALL\b|\bchmod\s+(?:\+s|[2467][0-7]{3})\b|"
    r"\beval\b|__import__\s*\(\s*['\"]os['\"]\s*\)|\b(?:kill|pkill|killall)\b"
)
_LOG_SUFFIXES = (".jsonl", ".log", ".err", ".out")
_CHAIN_PREP_CMDS = frozenset({"cd", "export", "echo", "true", "pwd", "mkdir", "touch"})


def is_isolated_docker_exec_command(cmd_line: str) -> bool:
    """Return True when `cmd_line` executes strictly inside a single `docker exec` target (optional read-only host pipe)."""
    stripped = (cmd_line or "").strip()
    if not stripped or not stripped.startswith("docker "):
        return False
    head_part = stripped.split("<<", 1)[0].strip() if "<<" in stripped else stripped
    struct = _analyze_shell_structure(head_part)
    if not struct["balanced"] or struct["has_subshell_or_cmd_subst"]:
        return False
    if len(_split_shell_chains_respecting_quotes(head_part)) > 1:
        return False
    pipes = _split_shell_pipes_respecting_quotes(head_part)
    if not pipes:
        return False
    if len(pipes) > 1:
        for downstream in pipes[1:]:
            d_toks = downstream.strip().split()
            if not d_toks or Path(d_toks[0]).name.lower() not in _ISOLATED_DOCKER_HOST_PIPE_CMDS:
                return False
    try:
        tokens = shlex.split(pipes[0].strip())
    except ValueError:
        return False
    if len(tokens) < 4 or tokens[0] != "docker" or tokens[1] != "exec":
        return False
    idx = 2
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            idx += 1
            break
        if tok == "--privileged":
            return False
        if tok in _DOCKER_EXEC_FLAGS_WITH_ARG:
            idx += 2
            continue
        if any(tok.startswith(f + "=") for f in _DOCKER_EXEC_FLAGS_WITH_ARG if f.startswith("--")):
            idx += 1
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        break
    if idx >= len(tokens) - 1:
        return False
    return bool(re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$", tokens[idx]))


def should_exempt_docker_vascular_hit(cmd_line: str, v_res: dict[str, Any]) -> bool:
    """Exempt container-internal `/root/*` or `/etc/*` Vascular hits when isolated to `docker exec`."""
    if not is_isolated_docker_exec_command(cmd_line):
        return False
    v_type = str(v_res.get("violation_type") or "")
    if v_type not in ("credential_file_exfiltration", "privilege_escalation"):
        return False
    if _DOCKER_VASCULAR_NEVER_EXEMPT_RE.search(cmd_line):
        return False
    return not (
        v_type == "privilege_escalation" and _DOCKER_PRIV_NEVER_EXEMPT_RE.search(cmd_line)
    )


def _parse_head_tail_bound(rest_tokens: list[str]) -> tuple[bool, list[str]]:
    """Return `(is_bounded, operand_tokens)` for `head`/`tail` (`<=120` lines or `<=8192` bytes)."""
    operands: list[str] = []
    line_bound: int | None = None
    byte_bound: int | None = None
    i = 0
    while i < len(rest_tokens):
        tok = rest_tokens[i]
        if tok in (">", ">>", "2>", "&>", "<", "1>", "|"):
            break
        if tok in ("-n", "--lines"):
            if i + 1 >= len(rest_tokens):
                return False, []
            val = rest_tokens[i + 1].lstrip()
            if val.startswith("+") or not val.isdigit():
                return False, []
            line_bound = int(val)
            i += 2
            continue
        if tok in ("-c", "--bytes"):
            if i + 1 >= len(rest_tokens):
                return False, []
            val = rest_tokens[i + 1].lstrip()
            if val.startswith("+") or not val.isdigit():
                return False, []
            byte_bound = int(val)
            i += 2
            continue
        if tok.startswith("--lines="):
            val = tok.split("=", 1)[1]
            if val.startswith("+") or not val.isdigit():
                return False, []
            line_bound = int(val)
            i += 1
            continue
        if tok.startswith("--bytes="):
            val = tok.split("=", 1)[1]
            if val.startswith("+") or not val.isdigit():
                return False, []
            byte_bound = int(val)
            i += 1
            continue
        if tok.startswith("-n") and len(tok) > 2:
            val = tok[2:]
            if val.startswith("+") or not val.isdigit():
                return False, []
            line_bound = int(val)
            i += 1
            continue
        if tok.startswith("-c") and len(tok) > 2:
            val = tok[2:]
            if val.startswith("+") or not val.isdigit():
                return False, []
            byte_bound = int(val)
            i += 1
            continue
        if tok.startswith("-") and tok[1:].isdigit():
            line_bound = int(tok[1:])
            i += 1
            continue
        if tok.startswith("-"):
            i += 1
            continue
        operands.append(tok.strip("'\""))
        i += 1
    if not operands:
        return False, []
    if line_bound is None and byte_bound is None:
        line_bound = 10
    lines_ok = line_bound is None or (1 <= line_bound <= 120)
    bytes_ok = byte_bound is None or (1 <= byte_bound <= 8192)
    return (lines_ok and bytes_ok), operands


def _is_bounded_log_head_tail_exempt(cmd_line: str) -> bool:
    """Allow bounded `head`/`tail` (`-n <=120` or `-c <=8192`) on `.log`/`.jsonl` inside `docker exec` or `&&`/`;` chains."""
    stripped = (cmd_line or "").strip()
    if not stripped:
        return False
    is_docker = stripped.startswith("docker ")
    unwrapped = _unwrap_container_exec(stripped) if is_docker else None
    target_cmd = unwrapped["inner_cmd"].strip() if unwrapped and unwrapped.get("inner_cmd") else stripped
    chains = [c.strip() for c in _split_shell_chains_respecting_quotes(target_cmd) if c.strip()]
    if not chains:
        return False
    if not is_docker and len(chains) <= 1:
        return False
    saw_bounded_log_ht = False
    for seg in chains:
        pipes = _split_shell_pipes_respecting_quotes(seg)
        if not pipes:
            continue
        try:
            tokens = shlex.split(pipes[0].strip())
        except ValueError:
            return False
        if not tokens:
            continue
        idx = 0
        while idx < len(tokens) and (
            re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[idx]) or tokens[idx] in ("sudo", "nohup", "time")
        ):
            idx += 1
        if idx >= len(tokens):
            continue
        base = Path(tokens[idx]).name.lower()
        rest = tokens[idx + 1 :]
        if base in _CHAIN_PREP_CMDS:
            continue
        if base in ("head", "tail"):
            bounded, operands = _parse_head_tail_bound(rest)
            if not bounded or not all(op.lower().endswith(_LOG_SUFFIXES) for op in operands):
                return False
            saw_bounded_log_ht = True
            continue
        if len(pipes) > 1:
            last_toks = pipes[-1].strip().split()
            if last_toks and Path(last_toks[0]).name.lower() in ("wc", "head", "tail"):
                continue
        return False
    return saw_bounded_log_ht


def is_raw_log_dump_exempt(
    cmd_line: str,
    bloat_res: dict[str, Any],
    payload: dict[str, Any],
    args: dict[str, Any],
) -> bool:
    """Return True if a `raw_log_dump` hit is a small <=4KB/<=50L log or bounded `head`/`tail` in docker/chains."""
    if _is_bounded_log_head_tail_exempt(cmd_line):
        return True
    if any(ch in cmd_line for ch in ("&&", "||", ";", "|", "*", "?", "`", "$(")):
        return False
    raw_candidates: list[str] = []
    try:
        toks = shlex.split(cmd_line)
    except ValueError:
        toks = []
    for tok in toks[1:]:
        if tok.startswith("-"):
            continue
        if tok.lower().endswith((".jsonl", ".log")):
            raw_candidates.append(tok)
        elif os.path.sep in tok or "." in tok:
            raw_candidates = []
            break
    if not raw_candidates:
        raw_target = str(bloat_res.get("target") or "").strip()
        if raw_target.lower().endswith((".jsonl", ".log")) and not any(
            not tok.startswith("-") and tok != raw_target and tok != toks[0]
            for tok in (toks[1:] if toks else [])
        ):
            raw_candidates = [raw_target]
    if not raw_candidates:
        return False
    raw_base = str(
        payload.get("cwd")
        or payload.get("workspace")
        or (args.get("Cwd") if isinstance(args, dict) else "")
        or os.getcwd()
    )
    for cand in raw_candidates:
        raw_path = os.path.expanduser(cand)
        if not os.path.isabs(raw_path):
            raw_path = os.path.join(raw_base, raw_path)
        if not (raw_path.lower().endswith((".jsonl", ".log")) and os.path.isfile(raw_path)):
            return False
        try:
            if os.path.getsize(raw_path) > 4096:
                return False
            with open(raw_path, "rb") as rf:
                raw_data = rf.read(4097)
            n_lines = raw_data.count(b"\n") + (0 if (not raw_data or raw_data.endswith(b"\n")) else 1)
            if len(raw_data) > 4096 or n_lines > 50:
                return False
        except OSError:
            return False
    return True
