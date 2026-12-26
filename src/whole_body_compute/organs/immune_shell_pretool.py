"""PreTool shell command compaction and 8KB Head+Tail spill filter for `immune_shell`."""

from __future__ import annotations

import contextlib
import os
import re
import shlex
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env

_PRETOOL_BOUNDING_PIPE_CMDS = frozenset(
    {"head", "tail", "wc", "rg", "grep", "egrep", "fgrep", "awk", "sed", "cut", "jq"}
)
_PRETOOL_PIPELINE_TAIL_CMDS = frozenset({"head", "tail", "wc"})
_PRETOOL_TRIVIAL_CMDS = frozenset(
    {
        "mkdir", "rm", "rmdir", "cp", "mv", "chmod", "chown", "ln",
        "touch", "echo", "pwd", "which", "true", "false", "sleep", "kill",
        "cd", "export", "unset", "test", "[",
    }
)
_PRETOOL_REPL_OR_SHELL_BINS = frozenset(
    {"bash", "sh", "zsh", "dash", "ksh", "python", "python3", "node", "irb", "sqlite3"}
)
_PRETOOL_INTERACTIVE_LONG_FLAGS = frozenset({"--tty", "--detach"})
_PRETOOL_INTERACTIVE_SHORT_RE = lazy_compile(r"^-[A-Za-z]*[td][A-Za-z]*$")


def _has_unquoted_redirect_or_heredoc(cmd_str: str) -> bool:
    """Return True if `cmd_str` contains top-level unquoted `>`, `>>`, or `<<`."""
    stack: list[str] = []
    i = 0
    n = len(cmd_str)
    while i < n:
        top = stack[-1] if stack else ""
        char = cmd_str[i]
        if top == "single":
            if char == "'":
                stack.pop()
            i += 1
            continue
        if char == "\\":
            i += 2 if i + 1 < n else 1
            continue
        if top == "double":
            if char == '"':
                stack.pop()
            elif char == "$" and i + 1 < n and cmd_str[i + 1] == "(":
                stack.append("cmd_subst")
                i += 2
                continue
            elif char == "`":
                stack.append("backtick")
            i += 1
            continue
        if top == "backtick":
            if char == "`":
                stack.pop()
            elif char == "'":
                stack.append("single")
            elif char == '"':
                stack.append("double")
            i += 1
            continue
        if not stack:
            if char == ">":
                return True
            if char == "<" and i + 1 < n and cmd_str[i + 1] == "<":
                return True
        if char == "'":
            stack.append("single")
        elif char == '"':
            stack.append("double")
        elif char == "`":
            stack.append("backtick")
        elif char == "$" and i + 1 < n and cmd_str[i + 1] == "(":
            stack.append("cmd_subst")
            i += 2
            continue
        elif char == "(":
            stack.append("paren")
        elif char == ")" and top in ("paren", "cmd_subst"):
            stack.pop()
        i += 1
    return False


def _has_stdout_file_redirect(seg: str) -> bool:
    """Return True if `seg` redirects stdout to a file (excluding `2>` / `>&1` / `>&2`)."""
    stack: list[str] = []
    i = 0
    n = len(seg)
    while i < n:
        top = stack[-1] if stack else ""
        char = seg[i]
        if top == "single":
            if char == "'":
                stack.pop()
            i += 1
            continue
        if char == "\\":
            i += 2 if i + 1 < n else 1
            continue
        if top == "double":
            if char == '"':
                stack.pop()
            elif char == "$" and i + 1 < n and seg[i + 1] == "(":
                stack.append("cmd_subst")
                i += 2
                continue
            elif char == "`":
                stack.append("backtick")
            i += 1
            continue
        if top == "backtick":
            if char == "`":
                stack.pop()
            elif char == "'":
                stack.append("single")
            elif char == '"':
                stack.append("double")
            i += 1
            continue
        if not stack and char == ">":
            prev_ch = seg[i - 1] if i > 0 else ""
            if prev_ch != "2" and seg[i : i + 3] not in (">&1", ">&2"):
                return True
        if char == "'":
            stack.append("single")
        elif char == '"':
            stack.append("double")
        elif char == "`":
            stack.append("backtick")
        elif char == "$" and i + 1 < n and seg[i + 1] == "(":
            stack.append("cmd_subst")
            i += 2
            continue
        elif char == "(":
            stack.append("paren")
        elif char == ")" and top in ("paren", "cmd_subst"):
            stack.pop()
        i += 1
    return False


def _is_segment_trivial_or_bounded(seg: str) -> bool:
    """Return True if a single shell chain segment is trivial or bounded (`| head`/`tail`/`wc` or `> file`)."""
    from .immune_shell import _split_shell_pipes_respecting_quotes

    stripped = seg.strip()
    if not stripped:
        return True
    if _has_stdout_file_redirect(stripped):
        return True
    pipes = _split_shell_pipes_respecting_quotes(stripped)
    if len(pipes) > 1:
        last_toks = pipes[-1].strip().split()
        if last_toks and Path(last_toks[0]).name.lower() in _PRETOOL_PIPELINE_TAIL_CMDS:
            return True
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        tokens = stripped.split()
    if not tokens:
        return True
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok) or tok in ("sudo", "nohup", "time"):
            idx += 1
            continue
        break
    if idx >= len(tokens):
        return True
    base = Path(tokens[idx]).name.lower()
    if base in _PRETOOL_TRIVIAL_CMDS:
        return True
    return base == "wc" and len(pipes) == 1


def _is_inner_cmd_trivial_or_bounded(inner_cmd: str) -> bool:
    """Return True when every chain segment in an inner shell command is trivial or bounded."""
    from .immune_shell import (
        _analyze_shell_structure,
        _split_shell_chains_respecting_quotes,
    )

    stripped = (inner_cmd or "").strip()
    if not stripped:
        return True
    if not _analyze_shell_structure(stripped)["balanced"]:
        return False
    chains = [c.strip() for c in _split_shell_chains_respecting_quotes(stripped) if c.strip()]
    if not chains:
        return True
    return all(_is_segment_trivial_or_bounded(seg) for seg in chains)


def _wrap_stdout_cap_64k(cmd_stripped: str) -> str:
    """Wrap command in `bash -o pipefail -c` capping stdout to 64 KiB without SIGPIPE/141."""
    inner = f"{cmd_stripped} 2>&1 | {{ head -c 65536; cat >/dev/null; }}"
    return f"bash -o pipefail -c {shlex.quote(inner)}"


def _wrap_stdout_head_tail_8k(cmd_stripped: str) -> str:
    """Wrap command in `bash -o pipefail -c` spilling output >10 KiB to 8 KiB inline (3.5KB head + 4.5KB tail)."""
    inner = (
        '_wbc_sp="/tmp/wbc_cmd_spill_$$_$(date +%s).txt"; '
        f"(\n{cmd_stripped}\n)"
        ' >"$_wbc_sp" 2>&1; '
        '_wbc_rc=$?; '
        '_wbc_sz=$(wc -c < "$_wbc_sp" | tr -d " "); '
        'if [ "${_wbc_sz:-0}" -le 10240 ]; then '
        'cat "$_wbc_sp"; rm -f "$_wbc_sp"; '
        'else '
        '_wbc_ln=$(wc -l < "$_wbc_sp" | tr -d " "); '
        'head -c 3584 "$_wbc_sp"; '
        "printf '\\n[WBC Shell Spill: %sB (%sL) -> Head 3.5KB + Tail 4.5KB shown; "
        "full log at %s (inspect via local_scout or read_file)]\\n' "
        '"$_wbc_sz" "$_wbc_ln" "$_wbc_sp"; '
        'tail -c 4608 "$_wbc_sp"; '
        'fi; '
        'exit "$_wbc_rc"'
    )
    return f"bash -o pipefail -c {shlex.quote(inner)}"


def _should_use_8k_spill(
    harness: str | None = None,
    payload: dict[str, Any] | None = None,
) -> bool:
    """Select 8KB Head+Tail spill wrapper on Antigravity; keep 64KB cap for other harnesses."""
    if harness is not None:
        h_norm = harness.strip().lower()
        if h_norm == "antigravity":
            return True
        if h_norm not in ("", "generic"):
            return False
    if isinstance(payload, dict) and payload:
        with contextlib.suppress(ImportError, AttributeError):
            from whole_body_compute.organs.proprioception import detect_host_harness

            if detect_host_harness(payload) == "antigravity":
                return True
    return bool(
        "PYTEST_CURRENT_TEST" not in os.environ
        and os.environ.get("ANTIGRAVITY_AGENT") == "1"
    )


def compact_shell_command_for_pretool(
    cmd_line: str,
    *,
    harness: str | None = None,
    payload: dict[str, Any] | None = None,
) -> str | None:
    """
    Compact unbounded non-interactive shell commands for PreToolUse `overwrite_args`.
    Returns rewritten command string, or None when bypassed/already bounded/unsafe.
    """
    if wbc_bool_env("WBC_BENCH_NO_REWRITE") or not cmd_line or not cmd_line.strip():
        return None
    from .immune_shell import (
        _DOCKER_EXEC_FLAGS_WITH_ARG,
        _analyze_shell_structure,
        _extract_runner_subcommand,
        _inject_git_flags_before_double_dash,
        _split_git_global_flags,
        _split_shell_chains_respecting_quotes,
        _split_shell_pipes_respecting_quotes,
    )

    cmd_stripped = cmd_line.strip()
    if "<<" in cmd_stripped or _has_unquoted_redirect_or_heredoc(cmd_stripped):
        return None
    struct = _analyze_shell_structure(cmd_stripped)
    if not struct["balanced"]:
        return None
    if len(_split_shell_chains_respecting_quotes(cmd_stripped)) > 1:
        return None

    pipe_stages = _split_shell_pipes_respecting_quotes(cmd_stripped)
    if not pipe_stages:
        return None
    if len(pipe_stages) > 1:
        for downstream in pipe_stages[1:]:
            d_tokens = downstream.split()
            if d_tokens and Path(d_tokens[0]).name.lower() in _PRETOOL_BOUNDING_PIPE_CMDS:
                return None

    try:
        tokens = shlex.split(cmd_stripped)
    except ValueError:
        return None
    if not tokens:
        return None
    if any(t in _PRETOOL_INTERACTIVE_LONG_FLAGS for t in tokens):
        return None

    cmd_idx = 0
    while cmd_idx < len(tokens):
        tok = tokens[cmd_idx]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok) or tok in ("sudo", "nohup", "time"):
            cmd_idx += 1
            continue
        break
    if cmd_idx >= len(tokens):
        return None

    base_cmd = Path(tokens[cmd_idx]).name.lower()
    rest_tokens = tokens[cmd_idx + 1 :]
    if base_cmd in _PRETOOL_TRIVIAL_CMDS:
        return None
    if base_cmd == "body" or (base_cmd == "bash" and "-o" in rest_tokens and "pipefail" in rest_tokens):
        return None

    wrap_fn = _wrap_stdout_head_tail_8k if _should_use_8k_spill(harness=harness, payload=payload) else _wrap_stdout_cap_64k

    # 1. `docker exec ...` (unbounded, non-TTY; allows non-TTY `-i`/`--interactive` when not reading stdin)
    if base_cmd == "docker" and len(rest_tokens) >= 3 and rest_tokens[0] == "exec":
        d_idx = 1
        while d_idx < len(rest_tokens):
            dt = rest_tokens[d_idx]
            if dt == "--":
                d_idx += 1
                break
            if dt in _DOCKER_EXEC_FLAGS_WITH_ARG:
                d_idx += 2
                continue
            if any(dt.startswith(f + "=") for f in _DOCKER_EXEC_FLAGS_WITH_ARG if f.startswith("--")):
                d_idx += 1
                continue
            if dt.startswith("-"):
                if _PRETOOL_INTERACTIVE_SHORT_RE.match(dt):
                    return None
                d_idx += 1
                continue
            break
        if d_idx >= len(rest_tokens) - 1:
            return None
        after_ctr = rest_tokens[d_idx + 1 :]
        if not after_ctr or "-" in after_ctr:
            return None
        inner_bin = Path(after_ctr[0]).name.lower()
        if inner_bin in _PRETOOL_TRIVIAL_CMDS:
            return None
        if inner_bin in ("bash", "sh", "zsh"):
            has_c_flag = False
            c_idx = -1
            for s_pos, st in enumerate(after_ctr[1:], start=1):
                if st in ("-c", "-lc", "-cl"):
                    has_c_flag = True
                    c_idx = s_pos
                    break
                if st.startswith("-") and (
                    _PRETOOL_INTERACTIVE_SHORT_RE.match(st) or "i" in st
                ):
                    return None
            if not has_c_flag:
                # Bare interactive shell (`docker exec -i ctr sh`) or scriptless invocation
                if len(after_ctr) == 1 or all(t.startswith("-") for t in after_ctr[1:]):
                    return None
            elif c_idx + 1 < len(after_ctr) and _is_inner_cmd_trivial_or_bounded(after_ctr[c_idx + 1]):
                return None
        else:
            if inner_bin in _PRETOOL_REPL_OR_SHELL_BINS and (
                len(after_ctr) == 1 or all(t.startswith("-") for t in after_ctr[1:])
            ):
                return None
            if _is_inner_cmd_trivial_or_bounded(" ".join(shlex.quote(t) for t in after_ctr)):
                return None
        return wrap_fn(cmd_stripped)

    if "--interactive" in tokens:
        return None

    # 2. `uv run ...`
    runner_tool, runner_args = _extract_runner_subcommand(base_cmd, rest_tokens)
    if base_cmd == "uv" and runner_tool:
        if runner_tool == "body" or runner_tool in _PRETOOL_TRIVIAL_CMDS:
            return None
        if runner_tool == "ruff" and len(runner_args) >= 1 and runner_args[0] == "check":
            ruff_flags = runner_args[1:]
            if any(
                t in ("--output-format", "-o", "--diff", "--statistics", "--show-fixes", "-h", "--help", "-V", "--version", "--watch", "-w")
                or t.startswith("--output-format=")
                for t in ruff_flags
            ):
                return None
            return _inject_git_flags_before_double_dash(cmd_stripped, "--output-format=concise")
        if runner_tool.startswith("python"):
            py_pre_args: list[str] = []
            for pt in runner_args:
                if pt in ("-c", "-m") or not pt.startswith("-"):
                    break
                py_pre_args.append(pt)
            if any(
                t in ("-h", "--help", "-V", "--version")
                or (t.startswith("-") and not t.startswith("--") and "i" in t)
                for t in py_pre_args
            ):
                return None
            if len(runner_args) >= 2 and runner_args[0] == "-m" and Path(runner_args[1]).name.lower() in ("body", "scout"):
                return None
            return wrap_fn(cmd_stripped)

    if len(pipe_stages) > 1:
        return None

    # 3. `rg` / `grep`
    if base_cmd == "rg":
        if any(
            t in ("-m", "--max-count", "-l", "--files-with-matches", "--files", "-c", "--count", "-h", "--help", "-V", "--version")
            or t.startswith("--max-count=")
            or (t.startswith("-m") and len(t) > 2 and t[2:].lstrip("=").isdigit())
            for t in rest_tokens
        ):
            return None
        return re.sub(
            r"^(\s*(?:(?:sudo|nohup|time|\w+=\S+)\s+)*[^\s]*\brg)\b",
            r"\1 --max-columns 300 --max-columns-preview -m 50",
            cmd_stripped,
            count=1,
        )

    if base_cmd in ("grep", "egrep", "fgrep"):
        if any(
            t in ("-m", "--max-count", "-l", "--files-with-matches", "-c", "--count", "-q", "--quiet", "--silent", "-h", "--help", "-V", "--version")
            or t.startswith("--max-count=")
            or (t.startswith("-m") and len(t) > 2 and t[2:].lstrip("=").isdigit())
            or (t.startswith("-") and not t.startswith("--") and ("l" in t or "c" in t or "q" in t))
            for t in rest_tokens
        ):
            return None
        return re.sub(
            r"^(\s*(?:(?:sudo|nohup|time|\w+=\S+)\s+)*[^\s]*\b(?:e|f)?grep)\b",
            r"\1 -m 60",
            cmd_stripped,
            count=1,
        )

    # 4. `git log` / `git diff`
    if base_cmd == "git" and rest_tokens:
        _git_globals, git_rem = _split_git_global_flags(rest_tokens)
        if not git_rem:
            return None
        git_sub = git_rem[0]
        git_args = git_rem[1:]
        if git_sub == "log":
            if any(
                t in ("-n", "--max-count", "--stat", "--shortstat", "--numstat", "--name-only", "--name-status", "--oneline", "-h", "--help", "-q", "--quiet")
                or t.startswith(("--max-count=", "--pretty=", "--format="))
                or (t.startswith("-n") and len(t) > 2 and t[2:].lstrip("=").isdigit())
                or bool(re.match(r"^-\d+$", t))
                for t in git_args
            ):
                return None
            return _inject_git_flags_before_double_dash(cmd_stripped, "-n 20 --oneline")
        if git_sub == "diff":
            if any(
                t in (
                    "--stat",
                    "--name-only",
                    "--name-status",
                    "--numstat",
                    "--shortstat",
                    "--check",
                    "-h",
                    "--help",
                    "-q",
                    "--quiet",
                    "-s",
                    "-p",
                    "--patch",
                    "-u",
                )
                or t.startswith("--unified")
                or (t.startswith("-U") and len(t) > 2 and t[2:].lstrip("=").isdigit())
                for t in git_args
            ):
                return None
            return _inject_git_flags_before_double_dash(cmd_stripped, "--stat")

    return None
