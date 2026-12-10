"""
Blood-Brain Barrier (Organ 05): Shell Command Bloat Inspector & Context-Tax Gate.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
from pathlib import Path
from typing import Any

READ_TOOL_NAMES = ("read_file", "view_file", "Read", "NotebookRead", "beforeReadFile", "pre_read_code")
WRITE_EDIT_TOOL_NAMES = ("edit_file", "write_file", "Edit", "MultiEdit", "Write", "NotebookEdit")
SHELL_TOOL_NAMES = ("run_command", "Bash", "execute_command", "developer__shell")
SEARCH_DIR_TOOL_NAMES = ("grep_search", "Grep", "find_by_name", "Glob", "list_dir", "LS")
SUBAGENT_TOOL_NAMES = ("invoke_subagent", "Task", "Agent", "subagent")
DB_RESOURCE_WEB_BROWSER_TOOL_NAMES = (
    "execute_sql",
    "query_database",
    "list_resources",
    "read_resource",
    "read_url_content",
    "WebFetch",
    "fetch_web_page",
    "mcp_chrome-devtools_take_snapshot",
)


def _build_auto_scout_cmd(
    clean_path: str,
    base_cmd: str = "cat",
    cwd: Path | None = None,
    question: str = "Summarize recent entries, errors, schema, and key anomalies",
) -> str:
    """Build a safe shlex-quoted local Metal `body scout` command for raw log auto-healing."""
    _ = base_cmd
    target = clean_path
    if cwd is not None and not Path(clean_path).is_absolute():
        cand = cwd / clean_path
        if cand.exists():
            target = str(cand)
    if shutil.which("body"):
        scout_prefix = "body scout"
    else:
        wbc_root = Path(__file__).resolve().parents[3]
        if (wbc_root / "pyproject.toml").is_file():
            scout_prefix = f"uv run --directory {shlex.quote(str(wbc_root))} body scout"
        else:
            scout_prefix = "uv run body scout"
    return f"{scout_prefix} {shlex.quote(target)} -q {shlex.quote(question)}"


def parse_window_to_seconds(window: str) -> float | None:
    """
    Parse a human-friendly time window string into seconds.
    Supports formats like '1h', '2h', '24h', '30m', '7d', 'all'.
    Returns None if window represents all time (e.g. 'all', '', 'none', '*').
    """
    if not window:
        return None
    w = str(window).strip().lower()
    if w in ("all", "none", "0", "*", "infinity", "inf"):
        return None
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([a-zA-Z]+)?$", w)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit in ("h", "hr", "hrs", "hour", "hours"):
        return val * 3600.0
    elif unit in ("m", "min", "mins", "minute", "minutes"):
        return val * 60.0
    elif unit in ("s", "sec", "secs", "second", "seconds"):
        return val
    elif unit in ("d", "day", "days"):
        return val * 86400.0
    elif unit in ("w", "wk", "wks", "week", "weeks"):
        return val * 7 * 86400.0
    elif not unit:
        if val <= 168:
            return val * 3600.0
        return val
    return None


def _split_shell_pipes_respecting_quotes(cmd_str: str) -> list[str]:
    """
    Split a shell command string by unquoted pipe characters ('|'), respecting:
    - single quotes ('...') where escapes are literal
    - double quotes ("...") where backslashes escape quotes
    - backslash escapes outside quotes
    - double pipes ('||' as logical OR - NOT pipeline split)
    """
    if not cmd_str:
        return []

    stages: list[str] = []
    current: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(cmd_str)

    while i < n:
        char = cmd_str[i]

        if escaped:
            current.append(char)
            escaped = False
            i += 1
            continue

        if char == "\\" and not in_single:
            escaped = True
            current.append(char)
            i += 1
            continue

        if char == "'" and not in_double:
            in_single = not in_single
            current.append(char)
            i += 1
            continue

        if char == '"' and not in_single:
            in_double = not in_double
            current.append(char)
            i += 1
            continue

        if not in_single and not in_double:
            if char == "|":
                if i + 1 < n and cmd_str[i + 1] == "|":
                    current.append("||")
                    i += 2
                    continue
                stage = "".join(current).strip()
                if stage:
                    stages.append(stage)
                current = []
                i += 1
                continue

        current.append(char)
        i += 1

    last_stage = "".join(current).strip()
    if last_stage:
        stages.append(last_stage)

    return stages


def _inject_git_flags_before_double_dash(stage_str: str, flags_str: str) -> str:
    """Insert git flags immediately before ` -- ` pathspecs when present."""
    if " -- " in stage_str:
        head, tail = stage_str.split(" -- ", 1)
        return f"{head} {flags_str} -- {tail}"
    return f"{stage_str} {flags_str}"


def _split_git_global_flags(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Unwrap leading git global flags (-C, --git-dir, --work-tree, -c, --no-pager) before subcommand."""
    global_flags: list[str] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok in ("-C", "--git-dir", "--work-tree", "-c"):
            if idx + 1 < n:
                global_flags.extend([tok, tokens[idx + 1]])
                idx += 2
                continue
            break
        if tok.startswith(("--git-dir=", "--work-tree=")) or tok == "--no-pager":
            global_flags.append(tok)
            idx += 1
            continue
        break
    return global_flags, tokens[idx:]


_DOCKER_EXEC_FLAGS_WITH_ARG = frozenset(
    {"-u", "--user", "-w", "--workdir", "-e", "--env", "--env-file", "--detach-keys"}
)
_DOCKER_EXEC_BOOL_FLAGS = frozenset(
    {"-d", "--detach", "-i", "--interactive", "-t", "--tty", "--privileged"}
)
_CONTAINER_SHELL_BINS = frozenset({"bash", "sh", "/bin/bash", "/bin/sh", "zsh", "/bin/zsh"})
_HOST_BOUNDING_PIPE_RE = re.compile(
    r"\|\s*(?:head|tail|wc|grep|rg|sed|awk|cut)\b",
    re.IGNORECASE,
)


def _unwrap_container_exec(raw_cmd: str) -> dict[str, str] | None:
    """Detect `docker exec [flags] <container> [bash|sh -lc/-c '<inner>' | <direct>]`.

    Returns a dict with keys `docker_prefix`, `container`, `shell_prefix`, `inner_cmd`
    or None if the command is not an unwrappable `docker exec` invocation (or already
    contains a host-side bounding pipe or heredoc).
    """
    stripped = raw_cmd.strip()
    if not stripped.startswith("docker "):
        return None
    # Do not unwrap heredocs (e.g. `docker exec -i c python3 - << 'EOF'`) or host-piped bounds
    if "<<" in stripped:
        return None
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        return None
    if len(tokens) < 4 or tokens[0] != "docker" or tokens[1] != "exec":
        return None

    # Check if there is a host-side pipe/chain outside quotes after `docker exec`
    # Split on top-level `|` (outside quotes) to see if host already caps stdout
    host_pipes = [
        p.strip()
        for p in re.split(r'\|(?=(?:[^"\']*["\'][^"\']*["\'])*[^"\']*$)', stripped)
        if p.strip()
    ]
    if len(host_pipes) > 1 and _HOST_BOUNDING_PIPE_RE.search("| " + " | ".join(host_pipes[1:])):
        return None
    if len(host_pipes) > 1:
        # Preserve complex host-side pipelines untouched for safety
        return None

    idx = 2
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            idx += 1
            break
        if tok in _DOCKER_EXEC_FLAGS_WITH_ARG:
            idx += 2
            continue
        if any(tok.startswith(f + "=") for f in _DOCKER_EXEC_FLAGS_WITH_ARG if f.startswith("--")):
            idx += 1
            continue
        if tok in _DOCKER_EXEC_BOOL_FLAGS or re.match(r"^-[dit]+$", tok):
            idx += 1
            continue
        if tok.startswith("-"):
            # Unknown flag - bail safely
            return None
        break

    if idx >= len(tokens) - 1:
        return None

    container = tokens[idx]
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$", container):
        return None

    docker_prefix = " ".join(shlex.quote(t) for t in tokens[: idx + 1])
    rest = tokens[idx + 1 :]
    if not rest:
        return None

    # Case A: `docker exec <c> bash -lc '<inner>'` (or `sh -c`, `bash -c`, etc.)
    if (
        len(rest) == 3
        and rest[0] in _CONTAINER_SHELL_BINS
        and re.match(r"^-[lc]+$", rest[1])
        and "c" in rest[1]
    ):
        return {
            "docker_prefix": docker_prefix,
            "container": container,
            "shell_prefix": f"{rest[0]} {rest[1]}",
            "inner_cmd": rest[2],
        }

    # Case B: `docker exec <c> ls -la /dir` (direct command without shell wrapper)
    direct_inner = " ".join(shlex.quote(t) for t in rest)
    return {
        "docker_prefix": docker_prefix,
        "container": container,
        "shell_prefix": "",
        "inner_cmd": direct_inner,
    }


def inspect_shell_command_bloat(cmd_line: str, *, _depth: int = 0) -> dict[str, Any]:
    """
    Context-Tax Gate: Intercept shell commands that attempt to bypass the read_file
    gate by running raw unbounded dumps on files >250 lines (e.g. cat <file>, cat -n <file>,
    head -n 1000 <file>) or unbounded verbose directory crawls / test floods without quiet flags.
    """
    # [direct-edit] Return healed_command on non-blocked commands
    if not cmd_line or not cmd_line.strip():
        return {"blocked": False, "healed_command": ""}

    raw_cmd = cmd_line.strip()
    is_strict_test = bool(  # [direct-edit]
        os.environ.get("PYTEST_CURRENT_TEST")
        or os.environ.get("VOICEFI_STRICT_TEST_HOOK") == "1"
    )

    # Blood-Brain Barrier Container Unwrapper: inspect inner commands of `docker exec`
    if _depth == 0 and raw_cmd.startswith("docker "):
        unwrapped = _unwrap_container_exec(raw_cmd)
        if unwrapped and unwrapped["inner_cmd"].strip():
            inner_res = inspect_shell_command_bloat(unwrapped["inner_cmd"], _depth=1)
            if inner_res.get("blocked"):
                healed_inner = (
                    inner_res.get("auto_heal_cmd")
                    or inner_res.get("auto_healed_cmd")
                    or inner_res.get("healed_command")
                    or ""
                )
                if healed_inner:
                    # If inner healed to host `body scout`, rewrite container path to `docker://<c>:<path>`
                    if "body scout " in healed_inner:
                        container = unwrapped["container"]
                        rewritten = re.sub(
                            r"(body scout\s+)(['\"]?)(/[^'\"\s]+)\2",
                            lambda m: f"{m.group(1)}{shlex.quote(f'docker://{container}:{m.group(3)}')}",
                            healed_inner,
                            count=1,
                        )
                        full_healed = rewritten
                    elif unwrapped["shell_prefix"]:
                        full_healed = (
                            f"{unwrapped['docker_prefix']} {unwrapped['shell_prefix']} "
                            f"{shlex.quote(healed_inner)}"
                        )
                    elif any(op in healed_inner for op in ("|", "&&", "||", ";", ">", "<")):
                        full_healed = (
                            f"{unwrapped['docker_prefix']} sh -c {shlex.quote(healed_inner)}"
                        )
                    else:
                        full_healed = f"{unwrapped['docker_prefix']} {healed_inner}"
                    inner_res["auto_heal_cmd"] = full_healed
                    inner_res["auto_healed_cmd"] = full_healed
                    inner_res["healed_command"] = full_healed
                return inner_res

    # Blood-Brain Barrier Anti-Polling Gate: Block standalone sleep <N>, or auto-heal compound commands with trailing sleep <N>
    if re.search(r"\bsleep\s+\d+", raw_cmd):
        if re.match(r"^\s*sleep\s+\d+\s*$", raw_cmd):
            return {
                "blocked": True,
                "category": "anti_polling",
                "target": raw_cmd[:120],
                "direct_tokens_saved": 2000,
                "reason": (
                    "🛡️ Blood-Brain Barrier Anti-Polling Gate: Active shell polling ('sleep N') is blocked to prevent O(N^2) context re-ingestion. "
                    "Use WaitMsBeforeAsync: 10000 for fast commands, or let long-running commands background automatically and wait for reactive wakeup (do not poll)."
                ),
                "remedy": "Use WaitMsBeforeAsync: 10000 or background task reactive wakeup",
            }
        else:
            stripped_cmd = re.sub(r"(?:\s*(?:&&|;)\s*sleep\s+\d+\s*)+$", "", raw_cmd).strip()
            if stripped_cmd != raw_cmd and stripped_cmd:
                return {
                    "blocked": True,
                    "category": "anti_polling_tail",
                    "target": raw_cmd[:120],
                    "direct_tokens_saved": 2000,
                    "reason": "auto_healed_strip_sleep",
                    "remedy": stripped_cmd,
                    "auto_heal_cmd": stripped_cmd,
                    "auto_healed_cmd": stripped_cmd,
                    "healed_command": stripped_cmd,
                }

    sub_commands = re.split(
        r'(?:\s*&&\s*|\s*\|\|\s*|\s*;\s*)(?=(?:[^"\']*["\'][^"\']*["\'])*[^"\']*$)',
        raw_cmd,
    )
    clean_subs = [s.strip() for s in sub_commands if s.strip()]
    single_sub = len(clean_subs) <= 1
    has_unsafe_chain = bool(
        re.search(
            r'(?:\|\||;|(?<![>&])&(?!&)|>)(?=(?:[^"\']*["\'][^"\']*["\'])*[^"\']*$)',
            raw_cmd,
        )
    )
    cd_dir: Path | None = None  # [direct-edit] track `cd <dir> && cat <file>` so relative paths resolve
    leading_prep_stages: list[str] = []
    all_prior_are_prep = True

    for clean_idx, sub in enumerate(clean_subs):

        _cd_m = re.match(r"^cd\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))\s*$", sub)
        if _cd_m:
            _tgt = Path(os.path.expanduser(_cd_m.group(1) or _cd_m.group(2) or _cd_m.group(3)))
            cd_dir = _tgt if _tgt.is_absolute() or cd_dir is None else cd_dir / _tgt
            if all_prior_are_prep:
                leading_prep_stages.append(sub)
            continue

        if re.match(r"^export\s+[A-Za-z_][A-Za-z0-9_]*=.*$", sub):
            if all_prior_are_prep:
                leading_prep_stages.append(sub)
            continue

        is_last_sub = clean_idx == len(clean_subs) - 1
        prior_were_prep = all_prior_are_prep
        can_auto_heal_raw_log = single_sub or (
            not has_unsafe_chain and prior_were_prep and is_last_sub
        )
        can_auto_heal_stage = single_sub or (not has_unsafe_chain)
        all_prior_are_prep = False

        # [direct-edit] Quote-aware pipe splitting so regex alternation "foo|bar" is not truncated
        pipe_stages = [
            p.strip()
            for p in re.split(r'\|(?=(?:[^"\']*["\'][^"\']*["\'])*[^"\']*$)', sub)
            if p.strip()
        ]
        if not pipe_stages:
            continue

        def _build_healed_response(
            category: str,
            target: str,
            tokens: int,
            reason: str,
            remedy: str,
            first_healed: str | None = None,
            _can_auto_heal_stage: bool = can_auto_heal_stage,
            _pipe_stages: list[str] = pipe_stages,
            _prior_were_prep: bool = prior_were_prep,
            _is_last_sub: bool = is_last_sub,
            _clean_idx: int = clean_idx,
        ) -> dict[str, Any]:
            res_obj = {
                "blocked": True,
                "category": category,
                "target": target[:120],
                "direct_tokens_saved": tokens,
                "reason": reason,
                "remedy": remedy,
            }
            if first_healed and _can_auto_heal_stage:
                tail = _pipe_stages[1:]
                full_stage = (
                    first_healed
                    if (tail and first_healed.endswith(" | " + " | ".join(tail)))
                    else (" | ".join([first_healed] + tail) if tail else first_healed)
                )
                if not single_sub and not (_prior_were_prep and _is_last_sub):
                    full_cmd = " && ".join(
                        clean_subs[:_clean_idx] + [full_stage] + clean_subs[_clean_idx + 1 :]
                    )
                else:
                    full_cmd = (
                        " && ".join(leading_prep_stages + [full_stage])
                        if (leading_prep_stages and not single_sub)
                        else full_stage
                    )
                res_obj["auto_heal_cmd"] = full_cmd
                res_obj["auto_healed_cmd"] = full_cmd
                res_obj["healed_command"] = full_cmd
            elif remedy:
                res_obj["healed_command"] = remedy
            return res_obj

        first_stage = pipe_stages[0]
        has_bounding_filter = False
        if len(pipe_stages) > 1:
            for downstream in pipe_stages[1:]:
                d_tokens = downstream.split()
                if not d_tokens:
                    continue
                d_base = Path(d_tokens[0]).name
                if d_base in ("grep", "egrep", "fgrep", "wc", "awk", "sed", "jq", "scout"):
                    has_bounding_filter = True
                    break
                elif d_base in ("head", "tail"):
                    limit_n = 10
                    for idx, tok in enumerate(d_tokens[1:], start=1):
                        clean_tok = tok.strip("\"'")
                        if clean_tok == "-n" and idx < len(d_tokens) - 1:
                            try:
                                limit_n = int(d_tokens[idx + 1].strip("\"'"))
                            except ValueError:
                                pass
                            break
                        elif clean_tok.startswith("-") and clean_tok[1:].isdigit():
                            limit_n = int(clean_tok[1:])
                            break
                    if limit_n <= (180 if is_strict_test else 800):
                        has_bounding_filter = True
                        break

        try:
            tokens = shlex.split(first_stage)
        except Exception:
            tokens = first_stage.split()

        if not tokens:
            continue

        if "<<" in first_stage or any(t.startswith("<<") for t in tokens):
            continue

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
            continue

        base_tok = tokens[cmd_idx]
        base_cmd = Path(base_tok).name.lower()
        rest_tokens = tokens[cmd_idx + 1 :]

        # 1. Pytest Test Floods without quiet flags (plus unbounded verbose `pytest -v/-vv` without file target in all sessions)
        is_pytest_cmd = (
            base_cmd == "pytest"
            or (base_cmd.startswith("python") and len(rest_tokens) >= 2 and rest_tokens[0] == "-m" and rest_tokens[1] == "pytest")
            or (base_cmd in ("uv", "poetry") and len(rest_tokens) >= 2 and rest_tokens[0] == "run" and Path(rest_tokens[1]).name == "pytest")
        )
        if is_pytest_cmd and not has_bounding_filter:
            pytest_args = (
                rest_tokens[2:]
                if (
                    (base_cmd.startswith("python") and len(rest_tokens) >= 2 and rest_tokens[0] == "-m")
                    or (base_cmd in ("uv", "poetry") and len(rest_tokens) >= 2 and rest_tokens[0] == "run")
                )
                else rest_tokens
            )
            has_quiet = any(t in ("-q", "--quiet") or (t.startswith("-") and not t.startswith("--") and "q" in t) for t in pytest_args)
            has_help = any(t in ("-h", "--help", "-V", "--version", "--collect-only", "--co") for t in pytest_args)
            has_verbose = any(
                t == "--verbose"
                or re.match(r"^-[vV]+$", t)
                or (t.startswith("-") and not t.startswith("--") and "v" in t and len(t) <= 4)
                for t in pytest_args
            )
            has_pytest_file_or_filter = False
            skip_next = False
            for idx_p, pt in enumerate(pytest_args):
                if skip_next:
                    skip_next = False
                    continue
                if pt in ("-k", "-m", "--maxfail", "-c", "-o", "--rootdir", "--confcutdir"):
                    if pt in ("-k", "--maxfail"):
                        has_pytest_file_or_filter = True
                    skip_next = idx_p + 1 < len(pytest_args)
                    continue
                if pt.startswith(("-k=", "--maxfail=")) or pt in ("-x", "--exitfirst"):
                    has_pytest_file_or_filter = True
                    continue
                if not pt.startswith("-"):
                    if (
                        "::" in pt
                        or pt.endswith(".py")
                        or "/" in pt
                        or "\\" in pt
                        or Path(pt).exists()
                    ):
                        has_pytest_file_or_filter = True
                        break

            is_unbounded_verbose_pytest = has_verbose and not has_pytest_file_or_filter
            has_tb_flag = any(t.startswith("--tb=") or t == "--tb" for t in pytest_args)
            has_single_node_target = any("::" in t for t in pytest_args if not t.startswith("-"))
            needs_strict_or_verbose_heal = (
                (is_strict_test and not has_quiet and not has_help)
                or (is_unbounded_verbose_pytest and not has_quiet and not has_help)
            )
            needs_live_tb_heal = not is_strict_test and not has_tb_flag and not has_help
            if needs_strict_or_verbose_heal or needs_live_tb_heal:
                if needs_strict_or_verbose_heal:
                    cleaned_stage = re.sub(r"(?<=\s)(?:--verbose|-[vV]+)(?=\s|$)", "", first_stage)
                    cleaned_stage = re.sub(
                        r"(?<=\s)-([A-Za-uw-z]+)[vV]+([A-Za-uw-z]*)(?=\s|$)",
                        r"-\1\2",
                        cleaned_stage,
                    )
                    cleaned_stage = re.sub(r"\s{2,}", " ", cleaned_stage).strip()
                    suffix = "-q" if has_tb_flag else "-q --tb=short"
                    healed_pytest = f"{cleaned_stage} {suffix}"
                else:
                    suffix = (
                        "--tb=short"
                        if (has_quiet or (has_verbose and has_single_node_target))
                        else "-q --tb=short"
                    )
                    healed_pytest = f"{first_stage} {suffix}"
                return _build_healed_response(
                    category="test_flood",
                    target=first_stage,
                    tokens=5000,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Verbose test execution without quiet flag blocked.\n"
                        "Running pytest without `-q` floods cloud context with verbose test progress and stack traces.\n"
                        "👉 Action Required: Pass `-q --tb=short` to protect context (e.g. `pytest -q --tb=short` or `uv run pytest -q --tb=short`)."
                    ),
                    remedy="pytest -q --tb=short",
                    first_healed=healed_pytest,
                )

        # 2. Directory Crawls (find, tree, ls -R)
        if is_strict_test and base_cmd == "find" and not has_bounding_filter:
            has_maxdepth = any(t in ("-maxdepth", "-depth") for t in rest_tokens)
            has_help = any(t in ("-h", "--help", "--version") for t in rest_tokens)
            if not has_maxdepth and not has_help:
                return {
                    "blocked": True,
                    "category": "directory_crawl",
                    "target": first_stage[:120],
                    "direct_tokens_saved": 4000,
                    "reason": (
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded directory crawl (`find` without `-maxdepth`) blocked.\n"
                        "Crawling unrestricted directory trees floods context with thousands of file paths.\n"
                        "👉 Action Required: Bound directory search depth with `-maxdepth 2` or pipe to `head -n 50`, e.g.:\n"
                        "   find . -maxdepth 2 -type f"
                    ),
                    "remedy": "find . -maxdepth 2 -type f",
                }

        if is_strict_test and base_cmd == "tree" and not has_bounding_filter:
            has_level = any(t in ("-L", "--level") for t in rest_tokens)
            has_help = any(t in ("-h", "--help", "--version") for t in rest_tokens)
            if not has_level and not has_help:
                return {
                    "blocked": True,
                    "category": "directory_crawl",
                    "target": first_stage[:120],
                    "direct_tokens_saved": 3000,
                    "reason": (
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded directory tree crawl (`tree` without `-L`) blocked.\n"
                        "👉 Action Required: Bound directory depth with `-L 2` or `-L 3` (e.g. `tree -L 2`)."
                    ),
                    "remedy": "tree -L 2",
                }

        if base_cmd == "ls" and not has_bounding_filter:
            is_recursive = any(t.startswith("-") and "R" in t and not t.startswith("--") for t in rest_tokens)
            if is_strict_test and is_recursive:
                return {
                    "blocked": True,
                    "category": "directory_crawl",
                    "target": first_stage[:120],
                    "direct_tokens_saved": 3000,
                    "reason": (
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded recursive directory listing (`ls -R`) blocked.\n"
                        "👉 Action Required: Inspect specific subdirectories directly or use `find . -maxdepth 2`."
                    ),
                    "remedy": "find . -maxdepth 2",
                }
            if not is_strict_test and len(pipe_stages) == 1 and not has_unsafe_chain:
                has_ls_help_or_dir_only = any(
                    t in ("-h", "--help", "--version", "-d", "--directory")
                    or (t.startswith("-") and not t.startswith("--") and "d" in t)
                    for t in rest_tokens
                )
                has_ls_long_or_all = is_recursive or any(
                    t.startswith("-") and not t.startswith("--") and any(c in t for c in ("l", "a", "1"))
                    for t in rest_tokens
                )
                ls_non_flags = [t for t in rest_tokens if not t.startswith("-")]
                is_single_file_stat = len(ls_non_flags) == 1 and Path(os.path.expanduser(ls_non_flags[0])).is_file()
                if has_ls_long_or_all and not has_ls_help_or_dir_only and not is_single_file_stat:
                    healed_ls = f"{first_stage} | head -n 80"
                    return _build_healed_response(
                        category="directory_crawl",
                        target=first_stage,
                        tokens=2500,
                        reason=(
                            "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `ls` listing auto-healed with `| head -n 80`.\n"
                            f"👉 Action Required: Bound directory listings (`{healed_ls}`)."
                        ),
                        remedy=healed_ls,
                        first_healed=healed_ls,
                    )

        # 3. Unbounded File Dumps (cat, bat, more, less, head -n >180, tail -n >180)
        is_dump_cmd = base_cmd in ("cat", "bat", "more", "less")
        is_head_tail = base_cmd in ("head", "tail")

        if (is_dump_cmd or is_head_tail) and not has_bounding_filter:
            for tok in rest_tokens:
                if tok.startswith("-"):
                    continue
                if tok in (">", ">>", "2>", "&>", "<", "1>", "|"):
                    break
                clean_path = tok.strip("'\"")
                is_raw_log_path = (
                    "/receipts/" in clean_path
                    or clean_path.startswith("receipts/")
                    or "/logs/" in clean_path
                    or clean_path.startswith("logs/")
                    or clean_path.endswith((".log", ".err", ".jsonl"))
                    or ".log." in clean_path
                    or ".log" in clean_path
                )
                if is_raw_log_path:
                    res: dict[str, Any] = {
                        "blocked": True,
                        "category": "raw_log_dump",
                        "target": clean_path[:120],
                        "direct_tokens_saved": 4000,
                        "reason": (
                            f"🛡️ Blood-Brain Barrier Context-Tax Gate: Raw log/receipt dump (`{clean_path}`) via `{base_cmd}` blocked.\n"
                            f"Inspecting raw logs or receipts directly with shell dumps floods context with high-entropy text.\n"
                            f"👉 Action Required: Run on-device Recon Scout ($0.00 local metal):\n"
                            f'   body scout "{clean_path}" -q "<question>"  (or: uv run python -m whole_body_compute.local.scout "{clean_path}" -q "<question>")'
                        ),
                        "remedy": f'body scout "{clean_path}" -q "<question>"',
                    }
                    is_single_stage_ro = (
                        can_auto_heal_raw_log
                        and not has_unsafe_chain
                        and len(pipe_stages) == 1
                        and base_cmd in ("cat", "head", "tail")
                        and not any(op in sub for op in ("|", ">", "<"))
                    )
                    if is_single_stage_ro:
                        scout_cmd = _build_auto_scout_cmd(
                            clean_path,
                            base_cmd,
                            cwd=cd_dir,
                        )
                        resolved_abs = Path(clean_path).is_absolute() or (
                            cd_dir is not None and (cd_dir / clean_path).exists()
                        )
                        if leading_prep_stages and not single_sub:
                            prep_stages = (
                                [s for s in leading_prep_stages if not re.match(r"^cd\s+", s)]
                                if (resolved_abs or scout_cmd.startswith("uv run "))
                                else leading_prep_stages
                            )
                            if prep_stages:
                                scout_cmd = " && ".join(prep_stages + [scout_cmd])
                        res["auto_heal_cmd"] = scout_cmd
                    return res

            head_n = None
            if is_head_tail:
                head_n = 10
                for idx, tok in enumerate(rest_tokens):
                    if tok == "-n" and idx < len(rest_tokens) - 1:
                        try:
                            head_n = int(rest_tokens[idx + 1])
                        except ValueError:
                            pass
                        break
                    elif tok.startswith("-") and tok[1:].isdigit():
                        head_n = int(tok[1:])
                        break
                if head_n <= (180 if is_strict_test else 800):
                    continue

            for tok in rest_tokens:
                if tok.startswith("-"):
                    continue
                if tok in (">", ">>", "2>", "&>", "<", "1>", "|"):
                    break
                clean_path = tok.strip("'\"")
                if not clean_path or "\n" in clean_path or len(clean_path) > 1024:
                    continue
                try:
                    fpath = Path(clean_path)
                    if cd_dir is not None and not fpath.is_absolute() and (cd_dir / clean_path).is_file():
                        fpath = cd_dir / clean_path
                    if not fpath.is_file() and not fpath.is_absolute():
                        alt = Path.cwd() / clean_path
                        if alt.is_file():
                            fpath = alt
                    is_target_file = fpath.is_file()
                except OSError:
                    continue

                if is_target_file:
                    is_exempt = (
                        "/brain/" in clean_path
                        or "/.agents/" in clean_path
                        or fpath.name in ("README.md", "SKILL.md", "ACTIVE_PIPELINES.md", "pyproject.toml")
                    )
                    if not is_exempt:
                        try:
                            fsize = fpath.stat().st_size
                            raw_text = fpath.read_text(encoding="utf-8", errors="replace")
                            total_lines = raw_text.count("\n") + 1
                            full_tokens_est = max(1, fsize // 4)
                            is_raw_log = fpath.suffix in (".log", ".err", ".jsonl") and total_lines > 100

                            is_large_source = (total_lines > 400 or fsize > 16_384) and fpath.suffix in (
                                ".py", ".js", ".ts", ".tsx", ".go", ".rs", ".java", ".c", ".cc", ".cpp", ".h",
                                ".md", ".html", ".htm", ".json", ".yaml", ".yml", ".sh", ".sql",
                            )
                            if (total_lines > 250 and is_strict_test) or is_raw_log or is_large_source:
                                n_info = f" ({base_cmd} -n {head_n})" if is_head_tail else ""
                                return {
                                    "blocked": True,
                                    "category": "unbounded_dump",
                                    "target": clean_path,
                                    "direct_tokens_saved": full_tokens_est,
                                    "reason": (
                                        f"🛡️ Blood-Brain Barrier Context-Tax Gate: Shell dump (`{fpath.name}`){n_info} blocked "
                                        f"({total_lines:,} lines / ~{full_tokens_est:,} tokens).\n"
                                        f"Running raw `{base_cmd}` on files >250 lines bypasses the slice-first context shield.\n"
                                        f"👉 Action Required: Use targeted `head -n 100 <file>` / `sed -n 'X,Yp' <file>`, "
                                        f"or run local on-device scout ($0.00):\n"
                                        f'   body scout "{clean_path}" -q "<your question>"  (or: uv run python -m whole_body_compute.local.scout "{clean_path}" -q "<your question>")'
                                    ),
                                    "remedy": f'body scout "{clean_path}" -q "<query>"',
                                }
                        except Exception:
                            pass

        # 4. Unbounded Git Patch/Diff Floods
        if base_cmd == "git" and len(rest_tokens) >= 1 and not has_bounding_filter:
            _git_global_flags, git_rem = _split_git_global_flags(rest_tokens)
            if not git_rem:
                continue
            git_sub = git_rem[0]
            git_args = git_rem[1:]
            has_compact_git_flag = any(
                t
                in (
                    "--stat",
                    "--shortstat",
                    "--numstat",
                    "--name-only",
                    "--name-status",
                    "--oneline",
                    "-s",
                    "--no-patch",
                    "-h",
                    "--help",
                )
                or t.startswith("--pretty=")
                or t.startswith("--format=")
                or t.startswith("-U")
                or t.startswith("--unified=")
                for t in git_args
            )
            has_patch_flag = any(t in ("-p", "--patch", "-u", "--full-index", "--binary") for t in git_args)
            has_log_count_bound = any(
                t in ("-n", "--max-count")
                or t.startswith("--max-count=")
                or (t.startswith("-n") and len(t) > 2 and t[2:].lstrip("=").isdigit())
                or bool(re.match(r"^-\d+$", t))
                for t in git_args
            )
            is_unbounded_git_diff = False
            is_bare_git_diff = False
            if git_sub == "diff" and not has_compact_git_flag:
                non_flag_args = [t for t in git_args if not t.startswith("-") and t != "--"]
                has_file_target = any(
                    Path(t).exists()
                    or Path(t).suffix in (".py", ".md", ".json", ".toml", ".yaml", ".yml", ".html", ".js", ".ts", ".sh", ".txt")
                    or t.startswith(("src/", "tests/", "docs/", "scripts/", "bin/", "benchmarks/", "./", "/"))
                    for t in non_flag_args
                )
                if not is_strict_test and not has_file_target and (not git_args or non_flag_args == ["HEAD"]):
                    is_bare_git_diff = True
                    is_unbounded_git_diff = True
                elif git_args:
                    has_cached_or_ref = has_patch_flag or any(
                        t in ("--cached", "--staged") for t in git_args
                    ) or (bool(non_flag_args) and not has_file_target)
                    if has_cached_or_ref and not has_file_target:
                        is_unbounded_git_diff = True

            if git_sub == "grep" and not has_bounding_filter:
                has_git_grep_bound = any(
                    t
                    in (
                        "-l",
                        "--files-with-matches",
                        "--name-only",
                        "-c",
                        "--count",
                        "-m",
                        "--max-count",
                        "-q",
                        "--quiet",
                        "-h",
                        "--help",
                    )
                    or t.startswith("--max-count=")
                    or (t.startswith("-m") and len(t) > 2 and t[2:].lstrip("=").isdigit())
                    or (t.startswith("-") and not t.startswith("--") and any(c in t for c in ("l", "c", "q")))
                    for t in git_args
                )
                if not has_git_grep_bound:
                    healed_git_grep = re.sub(
                        r"\b(git(?:\s+(?:-C|--git-dir|--work-tree|-c)\s+\S+|\s+--(?:git-dir|work-tree)=\S+|\s+--no-pager)*\s+grep)\b",
                        r"\1 --max-count=20",
                        first_stage,
                        count=1,
                    )
                    if len(pipe_stages) == 1 and not has_unsafe_chain:
                        healed_git_grep = f"{healed_git_grep} | head -n 80"
                    return _build_healed_response(
                        category="unbounded_search",
                        target=first_stage,
                        tokens=3500,
                        reason=(
                            "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `git grep` search auto-healed.\n"
                            f"👉 Action Required: Bound `git grep` with `--max-count=20` or `| head -n 80` (`{healed_git_grep}`)."
                        ),
                        remedy=healed_git_grep,
                        first_healed=healed_git_grep,
                    )

            if git_sub == "log" and not has_compact_git_flag and not has_log_count_bound and not has_patch_flag:
                remedy_cmd = _inject_git_flags_before_double_dash(first_stage, "--oneline -n 20")
                return _build_healed_response(
                    category="git_diff_flood",
                    target=first_stage,
                    tokens=4500,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `git log` without commit limit or `--oneline` blocked.\n"
                        "Running raw `git log` without `-n` or `--oneline` floods cloud context with commit history.\n"
                        f"👉 Action Required: Pass `--oneline -n 20` or `--stat` (e.g. `{remedy_cmd}`)."
                    ),
                    remedy=remedy_cmd,
                    first_healed=remedy_cmd,
                )

            if (
                (git_sub == "log" and has_patch_flag and not has_compact_git_flag)
                or (git_sub == "show" and not has_compact_git_flag)
                or is_unbounded_git_diff
            ):
                remedy_cmd = (
                    f"{first_stage} | head -n 160"
                    if is_bare_git_diff
                    else _inject_git_flags_before_double_dash(first_stage, "--stat")
                )
                auto_heal_git = (
                    f"{first_stage} | head -n 160"
                    if is_bare_git_diff
                    else (
                        f"{first_stage} | head -n 120"
                        if has_patch_flag
                        else _inject_git_flags_before_double_dash(first_stage, "--stat")
                    )
                )
                return _build_healed_response(
                    category="git_diff_flood",
                    target=first_stage,
                    tokens=4500,
                    reason=(
                        f"🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `git {git_sub}` patch flood blocked.\n"
                        f"Running raw `git {git_sub}` without `--stat` or line bounds dumps multi-file patches into cloud context.\n"
                        f"👉 Action Required: Pass `--stat`, `--name-only`, or pipe to `head -n 120` (e.g. `{remedy_cmd}`)."
                    ),
                    remedy=remedy_cmd,
                    first_healed=auto_heal_git,
                )

        # 5. Unbounded rg / grep -r / grep -R
        if base_cmd == "rg":
            has_rg_help_or_files = any(
                t in ("-l", "--files-with-matches", "--files", "-c", "--count", "-h", "--help", "-V", "--version")
                for t in rest_tokens
            )
            has_rg_bound = has_rg_help_or_files or any(
                t in ("-m", "--max-count")
                or t.startswith("--max-count=")
                or (t.startswith("-m") and len(t) > 2 and t[2:].lstrip("=").isdigit())
                for t in rest_tokens
            )
            if is_strict_test:
                if not has_bounding_filter and not has_rg_bound:
                    healed_rg = re.sub(
                        r"^(\s*(?:(?:sudo|nohup|time|\w+=\S+)\s+)*[^\s]*\brg)\b",
                        r"\1 --max-count=50 --max-columns=200",
                        first_stage,
                        count=1,
                    )
                    if len(pipe_stages) > 1:
                        healed_rg = " | ".join([healed_rg] + pipe_stages[1:])
                    return _build_healed_response(
                        category="unbounded_search",
                        target=first_stage,
                        tokens=3500,
                        reason=(
                            "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `rg` search without `--max-count` blocked.\n"
                            "👉 Action Required: Bound ripgrep with `--max-count=50 --max-columns=200`."
                        ),
                        remedy=healed_rg,
                        first_healed=healed_rg,
                    )
            elif not has_rg_help_or_files:
                has_rg_max_cols = any(
                    t in ("-M", "--max-columns")
                    or t.startswith("--max-columns=")
                    or (t.startswith("-M") and len(t) > 2 and t[2:].lstrip("=").isdigit())
                    for t in rest_tokens
                )
                rg_inject: list[str] = []
                if not has_bounding_filter and not has_rg_bound:
                    rg_inject.append("--max-count=50")
                if not has_rg_max_cols:
                    rg_inject.extend(["--max-columns=200", "--max-columns-preview"])
                if rg_inject:
                    rg_flags_str = " ".join(rg_inject)
                    healed_rg = re.sub(
                        r"^(\s*(?:(?:sudo|nohup|time|\w+=\S+)\s+)*[^\s]*\brg)\b",
                        rf"\1 {rg_flags_str}",
                        first_stage,
                        count=1,
                    )
                    if len(pipe_stages) > 1:
                        healed_rg = " | ".join([healed_rg] + pipe_stages[1:])
                    return _build_healed_response(
                        category="unbounded_search",
                        target=first_stage,
                        tokens=3500,
                        reason=(
                            "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `rg` search auto-healed.\n"
                            f"👉 Action Required: Bound ripgrep with `{rg_flags_str}`."
                        ),
                        remedy=healed_rg,
                        first_healed=healed_rg,
                    )

        if base_cmd in ("grep", "egrep", "fgrep") and not has_bounding_filter:
            is_recursive_grep = any(
                t in ("--recursive", "--dereference-recursive")
                or (t.startswith("-") and not t.startswith("--") and ("r" in t or "R" in t))
                for t in rest_tokens
            )
            has_grep_bound = any(
                t in ("-m", "--max-count", "-l", "--files-with-matches", "-c", "--count", "-q", "--quiet", "--silent", "-h", "--help", "-V", "--version")
                or t.startswith("--max-count=")
                or (t.startswith("-m") and len(t) > 2 and t[2:].lstrip("=").isdigit())
                or (t.startswith("-") and not t.startswith("--") and ("l" in t or "c" in t or "q" in t))
                for t in rest_tokens
            )
            if is_recursive_grep and not has_grep_bound:
                if is_strict_test:
                    return {
                        "blocked": True,
                        "category": "unbounded_search",
                        "target": first_stage[:120],
                        "direct_tokens_saved": 4000,
                        "reason": (
                            "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded recursive `grep -r` / `grep -R` blocked.\n"
                            "Recursive grep crawls `.git`, `.venv`, and `node_modules` without line or match bounds.\n"
                            "👉 Action Required: Use bounded `rg -n --max-count=50 <pattern>` or local on-device scout ($0.00)."
                        ),
                        "remedy": "rg -n --max-count=50 <pattern>",
                    }
                exclude_flags = (
                    "--exclude-dir=.git --exclude-dir=.venv "
                    "--exclude-dir=node_modules --exclude-dir=__pycache__"
                )
                healed_grep = re.sub(
                    r"^(\s*(?:(?:sudo|nohup|time|\w+=\S+)\s+)*[^\s]*\b(?:e|f)?grep)\b",
                    rf"\1 {exclude_flags}",
                    first_stage,
                    count=1,
                )
                if len(pipe_stages) == 1 and not has_unsafe_chain:
                    healed_grep = f"{healed_grep} | head -n 80"
                return _build_healed_response(
                    category="unbounded_search",
                    target=first_stage,
                    tokens=4000,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded recursive `grep -r` auto-healed.\n"
                        "👉 Action Required: Exclude vendor dirs and bound output."
                    ),
                    remedy=healed_grep,
                    first_healed=healed_grep,
                )
            elif not is_strict_test and not is_recursive_grep and not has_grep_bound:
                healed_grep = re.sub(
                    r"^(\s*(?:(?:sudo|nohup|time|\w+=\S+)\s+)*[^\s]*\b(?:e|f)?grep)\b",
                    r"\1 -m 60",
                    first_stage,
                    count=1,
                )
                return _build_healed_response(
                    category="unbounded_search",
                    target=first_stage,
                    tokens=2500,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `grep` auto-healed with `-m 60`.\n"
                        "👉 Action Required: Bound grep matches with `-m 60`."
                    ),
                    remedy=healed_grep,
                    first_healed=healed_grep,
                )

        # 6. Docker & Kubernetes Log Floods
        is_container_logs = (
            (base_cmd in ("docker", "docker-compose", "kubectl") and len(rest_tokens) >= 1 and rest_tokens[0] == "logs")
            or (base_cmd == "docker" and len(rest_tokens) >= 2 and rest_tokens[0] == "compose" and rest_tokens[1] == "logs")
        )
        if is_container_logs and not has_bounding_filter:
            has_log_bound = any(
                t in ("--tail", "--since", "-n", "-h", "--help")
                or t.startswith("--tail=")
                or t.startswith("--since=")
                for t in rest_tokens
            )
            if not has_log_bound:
                healed_logs = re.sub(r"\blogs\b", "logs --tail 100", first_stage, count=1)
                return _build_healed_response(
                    category="container_log_flood",
                    target=first_stage,
                    tokens=5000,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded container log dump (`docker logs` / `kubectl logs`) blocked.\n"
                        "👉 Action Required: Pass `--tail 100` or `--since 10m`."
                    ),
                    remedy=healed_logs,
                    first_healed=healed_logs,
                )

        # 7. JS/Rust/Go Test Floods
        is_cargo_test = base_cmd == "cargo" and len(rest_tokens) >= 1 and rest_tokens[0] == "test"
        if is_cargo_test and not has_bounding_filter:
            has_cargo_quiet = any(t in ("-q", "--quiet", "-h", "--help") for t in rest_tokens)
            if not has_cargo_quiet:
                healed_cargo = re.sub(r"\bcargo\s+test\b", "cargo test -q", first_stage, count=1)
                return _build_healed_response(
                    category="test_flood",
                    target=first_stage,
                    tokens=4500,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `cargo test` without `-q` blocked.\n"
                        "👉 Action Required: Pass `-q` / `--quiet` (`cargo test -q`)."
                    ),
                    remedy=healed_cargo,
                    first_healed=healed_cargo,
                )

        is_jest = base_cmd == "jest" or (
            base_cmd in ("npx", "pnpm", "yarn", "bunx") and len(rest_tokens) >= 1 and rest_tokens[0] == "jest"
        )
        if is_jest and not has_bounding_filter:
            has_jest_quiet = any(
                t in ("--silent", "--bail", "-b", "-h", "--help", "--version")
                or t.startswith("--bail=")
                for t in rest_tokens
            )
            if not has_jest_quiet:
                healed_jest = f"{first_stage} --silent"
                return _build_healed_response(
                    category="test_flood",
                    target=first_stage,
                    tokens=4500,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `jest` execution without `--silent` blocked.\n"
                        "👉 Action Required: Pass `--silent` or `--bail`."
                    ),
                    remedy=healed_jest,
                    first_healed=healed_jest,
                )

        is_vitest = base_cmd == "vitest" or (
            base_cmd in ("npx", "pnpm", "yarn", "bunx") and len(rest_tokens) >= 1 and rest_tokens[0] == "vitest"
        )
        if is_vitest and not has_bounding_filter:
            has_vitest_run = "run" in rest_tokens
            has_vitest_quiet = any(
                t in ("--silent", "--bail", "-h", "--help", "--version")
                or t.startswith("--bail=")
                or t.startswith("--reporter=")
                for t in rest_tokens
            )
            if not (has_vitest_run and has_vitest_quiet):
                healed_vitest = first_stage if has_vitest_run else re.sub(r"\bvitest\b", "vitest run", first_stage, count=1)
                if not has_vitest_quiet:
                    healed_vitest = f"{healed_vitest} --silent"
                return _build_healed_response(
                    category="test_flood",
                    target=first_stage,
                    tokens=4500,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `vitest` execution without `run --silent` blocked.\n"
                        "👉 Action Required: Run `vitest run --silent`."
                    ),
                    remedy=healed_vitest,
                    first_healed=healed_vitest,
                )

        is_go_test = base_cmd == "go" and len(rest_tokens) >= 1 and rest_tokens[0] == "test"
        if is_go_test and not has_bounding_filter:
            has_go_verbose = "-v" in rest_tokens
            has_go_bound = any(t in ("-short", "-failfast", "-h", "--help") for t in rest_tokens)
            if has_go_verbose and not has_go_bound:
                healed_go = re.sub(r"\s+-v\b", "", first_stage) + " -failfast"
                return _build_healed_response(
                    category="test_flood",
                    target=first_stage,
                    tokens=4000,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Verbose `go test -v` without bounds blocked.\n"
                        "👉 Action Required: Omit `-v` or pass `-failfast`."
                    ),
                    remedy=healed_go,
                    first_healed=healed_go,
                )

        # 7b. Verbose Ruff Lint Floods (`ruff check` -> `--output-format=concise` in live mode)
        is_ruff_check = (
            (base_cmd == "ruff" and len(rest_tokens) >= 1 and rest_tokens[0] == "check")
            or (
                base_cmd.startswith("python")
                and len(rest_tokens) >= 3
                and rest_tokens[0] == "-m"
                and rest_tokens[1] == "ruff"
                and rest_tokens[2] == "check"
            )
            or (
                base_cmd in ("uv", "poetry")
                and len(rest_tokens) >= 3
                and rest_tokens[0] == "run"
                and Path(rest_tokens[1]).name == "ruff"
                and rest_tokens[2] == "check"
            )
        )
        if not is_strict_test and is_ruff_check and not has_bounding_filter:
            ruff_args = (
                rest_tokens[3:]
                if (
                    (base_cmd.startswith("python") and len(rest_tokens) >= 3 and rest_tokens[0] == "-m")
                    or (base_cmd in ("uv", "poetry") and len(rest_tokens) >= 3 and rest_tokens[0] == "run")
                )
                else rest_tokens[1:]
            )
            has_ruff_format_or_special = any(
                t in ("--output-format", "-o", "--diff", "--statistics", "--show-fixes", "-h", "--help", "-V", "--version")
                or t.startswith("--output-format=")
                for t in ruff_args
            )
            ruff_targets = [t for t in ruff_args if not t.startswith("-")]
            is_broad_ruff = (
                single_sub
                or len(ruff_targets) != 1
                or any(t in (".", "./") or t.endswith("/") or Path(t).is_dir() for t in ruff_targets)
            )
            if not has_ruff_format_or_special and is_broad_ruff:
                healed_ruff = re.sub(
                    r"\bruff\s+check\b",
                    "ruff check --output-format=concise",
                    first_stage,
                    count=1,
                )
                return _build_healed_response(
                    category="lint_flood",
                    target=first_stage,
                    tokens=3000,
                    reason=(
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Verbose `ruff check` auto-healed with `--output-format=concise`.\n"
                        f"👉 Action Required: Use concise ruff output (`{healed_ruff}`)."
                    ),
                    remedy=healed_ruff,
                    first_healed=healed_ruff,
                )

        # 8. System Logs & SQLite CLI Dumps (block-only; gated to strict test mode)
        if not is_strict_test:
            continue
        is_log_show = base_cmd == "log" and len(rest_tokens) >= 1 and rest_tokens[0] == "show"
        is_journalctl = base_cmd == "journalctl"
        if (is_log_show or is_journalctl) and not has_bounding_filter:
            has_syslog_bound = any(
                t in ("--last", "-n", "--lines", "-S", "--since", "-U", "--until", "-h", "--help", "--version")
                or t.startswith("--last=")
                or t.startswith("--lines=")
                or t.startswith("--since=")
                or (t.startswith("-n") and len(t) > 2 and t[2:].isdigit())
                for t in rest_tokens
            )
            if not has_syslog_bound:
                remedy_syslog = "log show --last 5m | tail -n 100" if is_log_show else "journalctl -n 100 --no-pager"
                return {
                    "blocked": True,
                    "category": "system_log_flood",
                    "target": first_stage[:120],
                    "direct_tokens_saved": 6000,
                    "reason": (
                        f"🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded system log dump (`{base_cmd}`) blocked.\n"
                        f"👉 Action Required: Bound time/lines via `{remedy_syslog}`."
                    ),
                    "remedy": remedy_syslog,
                }

        if base_cmd == "sqlite3" and not has_bounding_filter:
            has_unbounded_sqlite = any(
                t == ".dump"
                or (
                    re.search(r"\bSELECT\b", t, re.IGNORECASE)
                    and not re.search(r"\bLIMIT\s+\d+", t, re.IGNORECASE)
                    and not re.search(r"\bCOUNT\s*\(", t, re.IGNORECASE)
                )
                for t in rest_tokens
            )
            if has_unbounded_sqlite:
                return {
                    "blocked": True,
                    "category": "sqlite_dump",
                    "target": first_stage[:120],
                    "direct_tokens_saved": 4000,
                    "reason": (
                        "🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `sqlite3` dump or `SELECT` without `LIMIT` blocked.\n"
                        "👉 Action Required: Append `LIMIT 100` to your SQL query or pipe to `head -n 100`."
                    ),
                    "remedy": 'sqlite3 <db> "SELECT ... LIMIT 100"',
                }

    return {"blocked": False, "healed_command": raw_cmd}


_CI_POLL_GH_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:[^\s/]+/)*gh\s+(pr\s+checks|run\s+(?:view|list|watch))\b(.*)$",
    re.IGNORECASE,
)


def detect_ci_polling_command(cmd_line: str) -> dict[str, Any] | None:
    """Detect repeated GitHub CLI CI/deploy polling commands (`gh pr checks`, `gh run view|list|watch`)."""
    if not cmd_line or not cmd_line.strip():
        return None
    for sub in re.split(r"(?:\s*&&\s*|\s*\|\|\s*|\s*;\s*|\s*\|\s*)", cmd_line.strip()):
        m = _CI_POLL_GH_RE.search(sub.strip())
        if not m:
            continue
        subcmd = " ".join(m.group(1).lower().split())
        tail = m.group(2) or ""
        if re.search(r"(?:^|\s)(?:-h|--help)\b", tail):
            continue
        # Exclude `gh pr checks --watch` (already using external wait)
        if subcmd == "pr checks" and re.search(r"(?:^|\s)(?:--watch|-w)\b", tail):
            continue
        return {"is_ci_poll": True, "subcommand": f"gh {subcmd}"}
    return None

