"""
Layer 2 (`PreToolUse`) commit/flush rewrites and repo zone/turn-slot guards.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import time
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _ENV_PREFIX_RE,
    _UV_PASSTHROUGH_FLAGS,
    _join_cmd_tokens,
    _record_reflex_telemetry,
    _resolve_repo_cwd,
    resolve_command_reflex_mode,
)


def _can_run_spinal_short_circuit(payload: dict[str, Any] | None, mode: str) -> bool:
    if mode != "hybrid":
        return False
    if wbc_bool_env("WBC_ENABLE_SPINAL_SHORT_CIRCUIT"):
        return True
    if os.environ.get("PYTEST_CURRENT_TEST") or wbc_bool_env("WBC_STRICT_TEST_HOOK"):
        # In unit tests, only execute live git commits when explicitly testing spinal short-circuit
        return False
    # Claude Code UserPromptSubmit does not use Antigravity's terminationBehavior+user_markdown contract
    return not (
        isinstance(payload, dict)
        and ("hook_event_name" in payload or payload.get("hookEventName") == "UserPromptSubmit")
    )


def _load_repo_reflex_config(repo_root: Path) -> dict[str, Any]:
    """Load optional repo-local `.wbc_reflex.json` (zones + blocked_paths) if present."""
    cfg_path = repo_root / ".wbc_reflex.json"
    if not cfg_path.is_file():
        return {}
    with contextlib.suppress(OSError, json.JSONDecodeError, TypeError, ValueError):
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {}


def check_repo_commit_zones(repo_root: Path, rel_paths: list[str]) -> tuple[bool, str]:
    """
    Validate candidate commit paths against optional repo-local `.wbc_reflex.json`.
    Returns `(ok, error_message)`. When no `.wbc_reflex.json` exists, always returns `(True, "")`.
    """
    cfg = _load_repo_reflex_config(repo_root)
    if not cfg or not rel_paths:
        return (True, "")

    blocked = [str(p).strip() for p in (cfg.get("blocked_paths") or []) if str(p).strip()]
    for rp in rel_paths:
        norm = rp.replace("\\", "/").lstrip("./")
        for bp in blocked:
            bp_norm = bp.replace("\\", "/").lstrip("./")
            if norm == bp_norm or norm.startswith(bp_norm.rstrip("/") + "/"):
                return (False, f"Blocked private path `{norm}` matches `.wbc_reflex.json` blocked_paths (`{bp}`).")

    zones_cfg = cfg.get("zones")
    if isinstance(zones_cfg, dict) and zones_cfg:
        hit_zones: dict[str, list[str]] = {}
        for rp in rel_paths:
            norm = rp.replace("\\", "/").lstrip("./")
            for z_name, prefixes in zones_cfg.items():
                if not isinstance(prefixes, list):
                    continue
                for pref in prefixes:
                    p_norm = str(pref).replace("\\", "/").lstrip("./")
                    if not p_norm:
                        continue
                    if norm == p_norm or (p_norm.endswith("/") and norm.startswith(p_norm)):
                        hit_zones.setdefault(str(z_name), []).append(norm)
                        break
        if len(hit_zones) > 1:
            summary = "; ".join(f"{z} ({len(fs)} files: {', '.join(fs[:3])})" for z, fs in hit_zones.items())
            return (
                False,
                (
                    f"Cross-zone commit guard triggered across {len(hit_zones)} zones ({summary}). "
                    "Commit each zone separately with explicit paths, e.g. `uv run body commit src/ tests/`."
                ),
            )
    return (True, "")


def _claim_preinv_reflex_turn_slot(
    payload: dict[str, Any] | None,
    prompt_text: str,
    ttl_sec: float = 5.0,
) -> bool:
    """Atomically claim a single PreInvocation reflex slot for (conv_id, invocationNum, prompt_hash).

    Returns True if this process won the slot (first hook invocation for this turn),
    or False if a duplicate hook process already claimed it within `ttl_sec`.
    """
    p = payload or {}
    conv_id = str(p.get("conversationId") or p.get("conversation_id") or "global").strip() or "global"
    inv_num = str(p.get("invocationNum") if p.get("invocationNum") is not None else p.get("invocation_num", "0"))
    key = hashlib.sha256(f"{conv_id}|{inv_num}|{prompt_text.strip()}".encode()).hexdigest()[:24]

    dedup_dir = Path.home() / ".whole_body_compute" / "runtime" / "preinv_reflex_dedup"
    try:
        dedup_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return True

    marker = dedup_dir / f"{key}.lock"
    now = time.time()
    try:
        fd = os.open(str(marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        return True
    except FileExistsError:
        try:
            age = now - marker.stat().st_mtime
            if age < ttl_sec:
                return False
            # Stale marker from an earlier turn with the same prompt: refresh and reclaim
            os.utime(str(marker), (now, now))
            return True
        except OSError:
            return True
    except OSError:
        return True


def _resolve_body_cli_prefix(cwd: Path | None = None, *, absolute: bool = False) -> str:
    """Resolve the cleanest executable prefix for `body` in shell rewrites."""
    work_dir = cwd or Path.cwd()
    venv_body = work_dir / ".venv" / "bin" / "body"
    if venv_body.is_file() and os.access(venv_body, os.X_OK):
        if absolute or " " in str(venv_body):
            return shlex.quote(str(venv_body.resolve()))
        return ".venv/bin/body"
    global_body = shutil.which("body")
    if global_body:
        return shlex.quote(global_body) if " " in global_body else "body"
    if (work_dir / "pyproject.toml").is_file() and shutil.which("uv"):
        return "uv run body"
    return "body"


def _extract_cd_target(cd_stage: str, base_cwd: Path) -> Path | None:
    """Resolve target directory of a leading `cd <dir>` stage if it is a concrete directory."""
    try:
        toks = shlex.split(cd_stage)
    except ValueError:
        return None
    if len(toks) < 2 or toks[0] != "cd":
        return None
    raw_dir = toks[-1]
    if raw_dir.startswith("-") or "$" in raw_dir:
        return None
    cand = Path(os.path.expanduser(raw_dir))
    if not cand.is_absolute():
        cand = base_cwd / cand
    return cand if cand.is_dir() else None


_UNQUOTED_SINGLE_QUOTED_HEREDOC_RE = lazy_compile(
    r"""\$\(\s*cat\s+<<(?P<strip>-?)[ \t]*'(?P<tag>[A-Za-z_][A-Za-z0-9_]*)'[ \t]*\n(?P<body>.*?)\n[ \t]*(?P=tag)[ \t]*\n?[ \t]*\)""",
    re.DOTALL,
)
_DQUOTED_SINGLE_QUOTED_HEREDOC_RE = lazy_compile(
    r'''"\$\(\s*cat\s+<<(?P<strip>-?)[ \t]*'(?P<tag>[A-Za-z_][A-Za-z0-9_]*)'[ \t]*\n(?P<body>.*?)\n[ \t]*(?P=tag)[ \t]*\n?[ \t]*\)"''',
    re.DOTALL,
)


def _replace_single_quoted_heredoc_subs(raw: str) -> str:
    """
    Quote-aware static replacement of standalone single-quoted heredoc command substitutions:
      - `"$(cat <<'EOF'\\n<body>\\nEOF\\n)"` (entire double-quoted token)
      - `$(cat <<'EOF'\\n<body>\\nEOF\\n)` (unquoted token)
    Replaces ONLY at top-level argument boundaries (never mid-quote) with `shlex.quote(body)`.
    """
    if "<<" not in raw or "$(" not in raw:
        return raw

    out: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    n = len(raw)
    i = 0

    while i < n:
        ch = raw[i]
        if escaped:
            out.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            out.append(ch)
            escaped = True
            i += 1
            continue

        if not in_single and not in_double and (i == 0 or raw[i - 1] in (" ", "\t", "=")):
            m: re.Match[str] | None = None
            if ch == '"':
                m = _DQUOTED_SINGLE_QUOTED_HEREDOC_RE.match(raw, i)
            elif ch == "$" and i + 1 < n and raw[i + 1] == "(":
                m = _UNQUOTED_SINGLE_QUOTED_HEREDOC_RE.match(raw, i)
            if m is not None and (m.end() == n or raw[m.end()] in (" ", "\t", "&")):
                body = m.group("body")
                if m.group("strip") == "-":
                    body = "\n".join(line.lstrip("\t") for line in body.split("\n"))
                out.append(shlex.quote(body))
                i = m.end()
                continue

        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double

        out.append(ch)
        i += 1

    return "".join(out)


def _split_and_validate_commit_chain(raw: str) -> list[str] | None:
    """
    Quote-aware `&&` stage splitter for `rewrite_git_commit_to_body_commit`.
    Returns `None` if quotes are unbalanced, if any unquoted `|` / `;` / `||` / `<` / `>` /
    `\n` / `\r` / single `&` appear, or if backticks or `$(` substitutions appear outside single quotes.
    """
    stages: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    start = 0
    n = len(raw)
    i = 0
    while i < n:
        ch = raw[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if not in_single:
            if ch == "`":
                return None
            if ch == "$" and i + 1 < n and raw[i + 1] == "(":
                return None
            if not in_double:
                if ch == "&":
                    if i + 1 < n and raw[i + 1] == "&" and (i + 2 == n or raw[i + 2] != "&"):
                        seg = raw[start:i].strip()
                        if not seg:
                            return None
                        stages.append(seg)
                        i += 2
                        start = i
                        continue
                    return None
                if ch in ("|", ";", "<", ">", "\n", "\r"):
                    return None
        i += 1

    if in_single or in_double or escaped:
        return None
    tail = raw[start:].strip()
    if not tail:
        return None
    stages.append(tail)
    return stages


def rewrite_git_commit_to_body_commit(
    cmd_line: str,
    *,
    payload: dict[str, Any] | None = None,
    record_telemetry: bool = True,
) -> dict[str, Any] | None:
    """
    Inspect a `PreToolUse` shell command (`run_command` / `Bash`) and rewrite standard
    `git commit` (or `git add ... && git commit ...`) calls into `body commit`.

    Preserves legitimate raw git plumbing escape hatches (`--amend`, `--allow-empty`,
    `--fixup`, `--squash`, `-C /tmp/...`, expanding heredocs, rebase/merge/cherry-pick).
    """
    if not cmd_line or "git" not in cmd_line or "commit" not in cmd_line:
        return None
    if "body commit" in cmd_line or "wbc commit" in cmd_line or "git_fastpath" in cmd_line:
        return None

    mode = resolve_command_reflex_mode()
    if mode == "off":
        return None

    # Do not rewrite synthetic unit-test git repo setup commands unless explicitly enabled
    if (
        (os.environ.get("PYTEST_CURRENT_TEST") or wbc_bool_env("WBC_STRICT_TEST_HOOK"))
        and not wbc_bool_env("WBC_INTERCEPT_GIT_COMMIT")
    ):
        return None

    orig_raw = cmd_line.strip()
    raw = _replace_single_quoted_heredoc_subs(orig_raw)
    if "<<" in raw:
        return None

    stages = _split_and_validate_commit_chain(raw)
    if not stages:
        return None

    t0 = time.perf_counter()
    cwd = _resolve_repo_cwd(payload)
    cwd_str = str(cwd).replace("\\", "/")
    if (
        cwd_str.startswith(("/tmp/", "/private/tmp/", "/var/folders/", "/private/var/folders/"))
        and os.environ.get("WBC_INTERCEPT_GIT_COMMIT") != "1"
    ):
        return None

    # Scan `stages` to locate the first `git commit` stage
    commit_idx: int | None = None
    for s_idx, st in enumerate(stages):
        try:
            toks = shlex.split(st)
        except ValueError:
            return None
        if len(toks) >= 2 and Path(toks[0]).name == "git" and toks[1] == "commit":
            commit_idx = s_idx
            break

    if commit_idx is None:
        return None

    # Partition preceding stages into `leading_non_git_stages` + immediately adjacent `git status`/`git add` prep stages
    prep_start = commit_idx
    while prep_start > 0:
        prev_st = stages[prep_start - 1]
        try:
            prev_toks = shlex.split(prev_st)
        except ValueError:
            return None
        if prev_toks and Path(prev_toks[0]).name == "git" and len(prev_toks) >= 2 and prev_toks[1] in ("status", "add"):
            prep_start -= 1
        else:
            break

    leading_non_git_stages = stages[:prep_start]
    prep_stages = stages[prep_start:commit_idx]

    cd_prefix: str | None = None
    for st in leading_non_git_stages:
        if re.match(r"^cd\s+", st):
            if (
                any(tmp_p in st for tmp_p in ("/tmp/", "/var/folders/"))
                and os.environ.get("WBC_INTERCEPT_GIT_COMMIT") != "1"
            ):
                return None
            cd_prefix = st

    staged_all = False
    explicit_paths: list[str] = []

    # Process immediately adjacent `git status` / `git add ...` prep stages before `git commit`
    for st in prep_stages:
        try:
            toks = shlex.split(st)
        except ValueError:
            return None
        if not toks or Path(toks[0]).name != "git" or len(toks) < 2:
            continue
        sub = toks[1]
        if sub == "status":
            continue
        if sub == "add":
            add_args = toks[2:]
            if any(f in add_args for f in ("-p", "--patch", "-i", "--interactive", "-e", "--edit")):
                return None
            for a in add_args:
                if a in ("-A", "--all", "-u", "--update", "."):
                    staged_all = True
                elif a == "--":
                    continue
                elif a.startswith("-"):
                    if a not in ("-f", "--force", "-v", "--verbose"):
                        return None
                else:
                    explicit_paths.append(a)

    commit_stage = stages[commit_idx]
    trailing_stages = stages[commit_idx + 1 :]
    try:
        c_toks = shlex.split(commit_stage)
    except ValueError:
        return None

    if len(c_toks) < 2 or Path(c_toks[0]).name != "git":
        return None
    # Reject `git -C ... commit` or `git -c ... commit` custom git flags
    if c_toks[1] != "commit":
        return None

    escape_flags = {
        "--amend",
        "--allow-empty",
        "--allow-empty-message",
        "--no-edit",
        "--fixup",
        "--squash",
        "-F",
        "--file",
        "-C",
        "--reuse-message",
        "-c",
        "--reedit-message",
        "--reset-author",
        "--author",
        "--date",
        "-S",
        "--gpg-sign",
    }

    messages: list[str] = []
    no_lint = False
    commit_paths: list[str] = []
    j = 2
    while j < len(c_toks):
        tok = c_toks[j]
        if tok in escape_flags or any(tok.startswith(ef + "=") for ef in escape_flags):
            return None
        if tok in ("-m", "--message"):
            if j + 1 >= len(c_toks):
                return None
            messages.append(c_toks[j + 1])
            j += 2
            continue
        if tok.startswith("--message="):
            messages.append(tok.split("=", 1)[1])
            j += 1
            continue
        if tok.startswith("-m") and len(tok) > 2:
            messages.append(tok[2:])
            j += 1
            continue
        if tok in ("-am", "-ma"):
            if j + 1 >= len(c_toks):
                return None
            staged_all = True
            messages.append(c_toks[j + 1])
            j += 2
            continue
        if tok in ("-a", "--all"):
            staged_all = True
            j += 1
            continue
        if tok in ("-n", "--no-verify"):
            no_lint = True
            j += 1
            continue
        if tok in ("-q", "--quiet", "-v", "--verbose", "-s", "--signoff"):
            j += 1
            continue
        if tok == "--":
            commit_paths.extend(c_toks[j + 1 :])
            break
        if tok.startswith("-"):
            return None
        commit_paths.append(tok)
        j += 1

    merged_paths: list[str] = []
    for p in explicit_paths + commit_paths:
        if p and p not in merged_paths:
            merged_paths.append(p)

    cd_target_dir = _extract_cd_target(cd_prefix, cwd) if cd_prefix else None
    if cd_target_dir is not None:
        # Prefer target repo's venv/global `body`, falling back to an absolute path to current workspace's `body`
        if (cd_target_dir / ".venv" / "bin" / "body").is_file():
            body_prefix = _resolve_body_cli_prefix(cd_target_dir, absolute=True)
        else:
            body_prefix = _resolve_body_cli_prefix(cwd, absolute=True)
    elif cd_prefix:
        body_prefix = _resolve_body_cli_prefix(cwd, absolute=True)
    else:
        body_prefix = _resolve_body_cli_prefix(cwd, absolute=False)
    parts: list[str] = [body_prefix, "commit"]
    if staged_all and not merged_paths:
        parts.append("-a")
    if no_lint:
        parts.append("--no-lint")
    if messages:
        full_msg = "\n\n".join(m for m in messages if m.strip())
        if full_msg:
            parts.extend(["-m", shlex.quote(full_msg)])
    for mp in merged_paths:
        parts.append(shlex.quote(mp))

    rewritten_core = " ".join(parts)
    chain: list[str] = [*leading_non_git_stages, rewritten_core, *trailing_stages]
    healed_cmd = " && ".join(chain)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if record_telemetry:
        _record_reflex_telemetry(
            action_mode="pretool_git_rewrite",
            target="body commit",
            raw_tokens_est=900,
            compressed_tokens_est=150,
            latency_ms=elapsed_ms,
            payload=payload,
        )
    return {
        "rewritten_command": healed_cmd,
        "original_command": orig_raw,
        "tokens_saved": 750,
        "latency_ms": elapsed_ms,
        "reason": (
            f"⚡ Blood-Brain Barrier Git Fast-Path Reflex: Upgraded raw `git commit` -> `{rewritten_core}` "
            "(isolated GIT_INDEX_FILE shadow index, multi-agent collision guard, secret + AST + ruff gates)."
        ),
    }


def rewrite_body_commit_flush_json(
    cmd_line: str,
    *,
    payload: dict[str, Any] | None = None,
    record_telemetry: bool = True,
) -> dict[str, Any] | None:
    """
    Inspect a `PreToolUse` shell command (`run_command` / `Bash`) and append `--json`
    to `body commit` / `body flush` stages when `--json` and `-h`/`--help` are absent.
    """
    if not cmd_line:
        return None
    if "body" not in cmd_line and "wbc" not in cmd_line:
        return None
    if "commit" not in cmd_line and "flush" not in cmd_line:
        return None

    mode = resolve_command_reflex_mode()
    if mode == "off":
        return None

    raw = cmd_line.strip()
    if "<<" in raw:
        return None

    # Normalize backslash-newline line continuations before splitting `&&` stages
    norm_raw = raw.replace("\\\r\n", " ").replace("\\\n", " ")
    stages = _split_and_validate_commit_chain(norm_raw)
    if not stages:
        return None

    t0 = time.perf_counter()
    rewritten_stages: list[str] = []
    matched_targets: list[str] = []

    for st in stages:
        try:
            tokens = shlex.split(st)
        except ValueError:
            return None
        if not tokens:
            rewritten_stages.append(st)
            continue

        idx = 0
        while idx < len(tokens) and _ENV_PREFIX_RE.match(tokens[idx]):
            idx += 1
        if idx >= len(tokens):
            rewritten_stages.append(st)
            continue

        # Locate `body` / `wbc` (optionally prefixed by `uv run [flags...]`)
        cmd_idx = idx
        if Path(tokens[cmd_idx]).name == "uv" and cmd_idx + 1 < len(tokens) and tokens[cmd_idx + 1] == "run":
            cmd_idx += 2
            while cmd_idx < len(tokens) and tokens[cmd_idx] in _UV_PASSTHROUGH_FLAGS:
                cmd_idx += 1

        if cmd_idx + 1 >= len(tokens):
            rewritten_stages.append(st)
            continue

        exe_name = Path(tokens[cmd_idx]).name
        subcmd = tokens[cmd_idx + 1]
        if exe_name not in ("body", "wbc") or subcmd not in ("commit", "flush"):
            rewritten_stages.append(st)
            continue

        rest = tokens[cmd_idx + 2 :]
        if any(flag in rest for flag in ("--json", "-h", "--help")):
            rewritten_stages.append(st)
            continue

        # Insert `--json` immediately after `commit` / `flush` so positional paths stay intact
        new_tokens = tokens[: cmd_idx + 2] + ["--json"] + rest
        rewritten_stages.append(_join_cmd_tokens(new_tokens[:idx], new_tokens[idx:]))
        matched_targets.append(f"body {subcmd}")

    if not matched_targets:
        return None

    rewritten = " && ".join(rewritten_stages)
    if rewritten == raw:
        return None

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    target_label = " + ".join(dict.fromkeys(matched_targets))
    raw_est = 320 * len(matched_targets)
    comp_est = 90 * len(matched_targets)
    tokens_saved = max(0, raw_est - comp_est)
    if record_telemetry:
        _record_reflex_telemetry(
            action_mode="pretool_json_rewrite",
            target=target_label,
            raw_tokens_est=raw_est,
            compressed_tokens_est=comp_est,
            latency_ms=elapsed_ms,
            payload=payload,
        )
    return {
        "rewritten_command": rewritten,
        "target": target_label,
        "tokens_saved": tokens_saved,
        "latency_ms": elapsed_ms,
        "reason": f"⚡ Blood-Brain Barrier Command Reflex: Appended `--json` to `{target_label}` for compact structured output.",
    }
