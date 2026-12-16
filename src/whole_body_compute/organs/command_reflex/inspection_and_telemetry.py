"""
Shared reflex mode/telemetry helpers, read-only inspection fast-path, and SQLite breakdown.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import sqlite3
import time
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_data_dir, wbc_str_env
from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.organs.command_reflex.output_trimming import (
    _LEADING_CD_CHAIN_RE,
)

VALID_REFLEX_MODES = ("hybrid", "guided", "off")

_ENV_PREFIX_RE = lazy_compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_UV_PASSTHROUGH_FLAGS = {
    "--no-sync",
    "--frozen",
    "--offline",
    "-q",
    "--quiet",
    "-s",
    "--no-project",
    "--no-dev",
    "--all-extras",
    "--active",
}


def _get_wbc_data_dir() -> Path:
    return wbc_data_dir(legacy_fallback=True)


def resolve_command_reflex_mode() -> str:
    """
    Resolve active command reflex mode:
      - `'hybrid'` (default): Spinal Short-Circuit (`0` LLM tokens) on standalone commit/wip/checkpoint
        with fail-through on error, plus 1-line `PreInvocation` directives & `PreToolUse` git rewrite.
      - `'guided'`: Never terminates early; emits 1-line `PreInvocation` directives + `PreToolUse` git rewrite.
      - `'off'`: Disables command reflexes.
    """
    env_mode = wbc_str_env("WBC_COMMAND_REFLEX_MODE").lower()
    if env_mode in VALID_REFLEX_MODES:
        return env_mode

    cfg_path = _get_wbc_data_dir() / "reflex_config.json"
    if cfg_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError, TypeError, ValueError):
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg_mode = str(data.get("mode") or data.get("command_reflex_mode") or "").strip().lower()
                if cfg_mode in VALID_REFLEX_MODES:
                    return cfg_mode
    return "hybrid"


def _resolve_live_context_tokens(
    transcript_path_str: str,
    transcript_kb: float,
) -> tuple[int, float]:
    """
    Resolve `(active_ctx_tokens, cache_ratio)` from the latest `PLANNER_RESPONSE` in `transcript.jsonl`
    (reflecting exact post-`/compact` active context and real prompt-cache split), falling back to
    `transcript_kb * 256` with an empirical 0.85 prompt-cache ratio when unavailable.
    """
    if transcript_path_str:
        tp = Path(transcript_path_str)
        if tp.is_file():
            with contextlib.suppress(OSError):
                size = tp.stat().st_size
                with tp.open("rb") as fh:
                    if size > 32768:
                        fh.seek(size - 32768)
                    tail_text = fh.read().decode("utf-8", errors="replace")
                for raw_ln in reversed(tail_text.splitlines()):
                    raw_ln = raw_ln.strip()
                    if not raw_ln or "PLANNER_RESPONSE" not in raw_ln:
                        continue
                    try:
                        obj = json.loads(raw_ln)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("type") == "PLANNER_RESPONSE":
                        in_tok = int(obj.get("input_tokens") or 0)
                        cache_tok = int(obj.get("cache_read_tokens") or 0)
                        total_ctx = in_tok + cache_tok
                        if total_ctx > 0:
                            clamped_ctx = max(2_500, min(120_000, total_ctx))
                            # If cache_read_tokens > 0 use observed ratio; otherwise default to 0.85
                            # for subsequent cached tool round-trips within the same turn.
                            c_ratio = min(0.95, cache_tok / total_ctx) if cache_tok > 0 else 0.85
                            return (clamped_ctx, c_ratio)
    fallback_ctx = (
        max(4_500, min(120_000, int((transcript_kb * 1024.0) / 4.0)))
        if transcript_kb > 0
        else 12_000
    )
    return (fallback_ctx, 0.85)


def _estimate_avoided_commit_tokens(
    transcript_kb: float,
    action_mode: str,
    *,
    transcript_path_str: str = "",
    user_named_body: bool = False,
) -> int:
    """
    Ground counterfactual token savings in the actual active context size, adjusted for
    prompt caching (cached reads billed at ~10% of uncached input tokens) and whether the
    user already explicitly named `body <cmd>`.
    """
    active_ctx, cache_ratio = _resolve_live_context_tokens(transcript_path_str, transcript_kb)
    # Effective uncached-equivalent cost of 1 avoided cached round-trip
    roundtrip_equiv = min(22_000, max(2_500, int(active_ctx * (1.0 - 0.90 * cache_ratio)) + 1_200))

    if action_mode == "spinal_short_circuit":
        # Conservative 1.2 avoided tool-prep round-trips (does not assume host halted Turn 1
        # if the harness still invokes a 1-line echo turn).
        return min(28_000, max(3_500, int(roundtrip_equiv * 1.25)))
    if action_mode == "preinv_directive":
        if user_named_body:
            # User already requested `body commit`; directive adds concise contract/flag guidance only.
            return min(4_500, max(1_200, int(roundtrip_equiv * 0.25)))
        # Bare imperative ("commit ..."): avoids ~0.85 exploratory git status/diff/add turn.
        return min(18_000, max(3_500, int(roundtrip_equiv * 0.85)))
    # pretool_git_rewrite: probabilistic expected retry avoidance (~15% collision/lint retry rate)
    return 900


def _estimate_spinal_failthrough_tokens(fail_msg: str, scoped_count: int) -> tuple[int, int, int]:
    """Ground counterfactual token savings for spinal commit/zone failthroughs."""
    comp_tok = max(40, len(fail_msg) // 4)
    raw_tok = max(comp_tok + 250, min(2_000, comp_tok + 350 + min(max(0, int(scoped_count)), 8) * 160))
    saved_tok = max(0, raw_tok - comp_tok)
    return raw_tok, comp_tok, saved_tok


def _record_reflex_telemetry(
    *,
    action_mode: str,
    target: str,
    raw_tokens_est: int,
    compressed_tokens_est: int,
    latency_ms: float,
    payload: dict[str, Any] | None = None,
) -> None:
    with contextlib.suppress(ImportError, OSError, sqlite3.Error, ValueError, TypeError):
        from whole_body_compute.shield import record_shield_event

        saved = max(0, int(raw_tokens_est) - int(compressed_tokens_est))
        record_shield_event(
            event_type="command_reflex",
            target=target,
            raw_tokens_est=int(raw_tokens_est),
            compressed_tokens_est=int(compressed_tokens_est),
            tokens_saved=saved,
            latency_ms=round(float(latency_ms), 3),
            action_mode=action_mode,
            payload=payload,
        )


def _resolve_repo_cwd(payload: dict[str, Any] | None) -> Path:
    if isinstance(payload, dict):
        cwd_val = str(payload.get("cwd") or "").strip()
        if cwd_val and Path(cwd_val).is_dir():
            return Path(cwd_val)
        ws = payload.get("workspacePaths")
        if isinstance(ws, list) and ws:
            first_ws = str(ws[0] or "").strip()
            if first_ws and Path(first_ws).is_dir():
                return Path(first_ws)
    return Path.cwd()


def _has_unquoted_shell_control(raw: str) -> bool:
    """Return True if `raw` contains shell pipes, redirects, chains, or command substitutions."""
    in_single = False
    in_double = False
    escaped = False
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
            if ch in ("`", "$"):
                return True
            if not in_double and ch in ("|", ">", "<", ";", "&", "\n"):
                return True
        i += 1
    return False


def _format_env_prefix(env_tokens: list[str]) -> str:
    formatted: list[str] = []
    for tok in env_tokens:
        k, v = tok.split("=", 1)
        if v == "" or any(c.isspace() or c in "\"'\\$`|&;<>()*" for c in v):
            formatted.append(f"{k}={shlex.quote(v)}")
        else:
            formatted.append(f"{k}={v}")
    return " ".join(formatted)


def _join_cmd_tokens(env_tokens: list[str], cmd_tokens: list[str]) -> str:
    core = " ".join(shlex.quote(t) for t in cmd_tokens)
    if not env_tokens:
        return core
    return f"{_format_env_prefix(env_tokens)} {core}"


def _has_short_flag_char(args: list[str], chars: set[str]) -> bool:
    for arg in args:
        if arg == "--":
            break
        if (
            arg.startswith("-")
            and not arg.startswith("--")
            and len(arg) > 1
            and any(c in chars for c in arg[1:])
        ):
            return True
    return False


def rewrite_read_only_inspection_command(
    cmd_line: str,
    *,
    payload: dict[str, Any] | None = None,
    record_telemetry: bool = True,
) -> dict[str, Any] | None:
    """
    Layer 2 (`PreToolUse` shell rewrite) fast-path for high-frequency read-only
    inspection, search, lint, and test commands (`git diff`, `git status`, `git show`,
    `ls -la`, `rg`, `grep`, `uv run pytest`, `uv run ruff check`) when emitted without
    explicit narrowing flags, unquoted pipes, redirects, or subshells.
    """
    if not cmd_line:
        return None
    if resolve_command_reflex_mode() == "off":
        return None

    raw = cmd_line.strip()
    if not raw:
        return None

    cd_prefix = ""
    raw_body = raw
    cd_m = _LEADING_CD_CHAIN_RE.match(raw_body)
    if cd_m:
        cd_prefix = cd_m.group(0)
        raw_body = raw_body[cd_m.end() :].strip()
    if not raw_body or _has_unquoted_shell_control(raw_body):
        return None

    try:
        toks = shlex.split(raw_body)
    except ValueError:
        return None
    if not toks:
        return None

    env_tokens: list[str] = []
    cmd_idx = 0
    while cmd_idx < len(toks) and _ENV_PREFIX_RE.match(toks[cmd_idx]):
        env_tokens.append(toks[cmd_idx])
        cmd_idx += 1
    core_toks = toks[cmd_idx:]
    if not core_toks:
        return None

    t0 = time.perf_counter()
    exe = Path(core_toks[0]).name
    uv_prefix: list[str] = []
    target_toks = core_toks
    if exe == "uv" and len(core_toks) >= 3 and core_toks[1] == "run":
        uv_idx = 2
        while uv_idx < len(core_toks) and core_toks[uv_idx] in _UV_PASSTHROUGH_FLAGS:
            uv_idx += 1
        if uv_idx < len(core_toks):
            uv_prefix = core_toks[:uv_idx]
            target_toks = core_toks[uv_idx:]

    inner_exe = Path(target_toks[0]).name
    healed_cmd: str | None = None
    target_label = ""
    tokens_saved = 0

    if not uv_prefix and inner_exe == "git" and len(target_toks) >= 2:
        git_global_flags: list[str] = []
        git_idx = 1
        while git_idx < len(target_toks):
            gtok = target_toks[git_idx]
            if gtok in ("-C", "--git-dir", "--work-tree", "-c"):
                if git_idx + 1 < len(target_toks):
                    git_global_flags.extend([gtok, target_toks[git_idx + 1]])
                    git_idx += 2
                    continue
                break
            if gtok.startswith(("--git-dir=", "--work-tree=")) or gtok == "--no-pager":
                git_global_flags.append(gtok)
                git_idx += 1
                continue
            break
        remaining = target_toks[git_idx:]
        if remaining:
            sub = remaining[0]
            args = remaining[1:]
            pre_dd = args[: args.index("--")] if "--" in args else args
            if sub == "diff" and not any(a.startswith("-") for a in pre_dd):
                healed_cmd = _join_cmd_tokens(env_tokens, ["git", *git_global_flags, "diff", "--stat", *args])
                target_label = "git diff --stat"
                tokens_saved = 600
            elif sub == "status" and not any(a.startswith("-") for a in pre_dd):
                healed_cmd = _join_cmd_tokens(env_tokens, ["git", *git_global_flags, "status", "--short", *args])
                target_label = "git status --short"
                tokens_saved = 250
            elif (
                sub == "show"
                and not any(a.startswith("-") for a in pre_dd)
                and not any(":" in a for a in pre_dd)
            ):
                # Preserve `git show rev:path` file-blob lookups where `--stat` suppresses content.
                healed_cmd = _join_cmd_tokens(env_tokens, ["git", *git_global_flags, "show", "--stat", *args])
                target_label = "git show --stat"
                tokens_saved = 600
            elif sub == "log" and not args:
                healed_cmd = _join_cmd_tokens(
                    env_tokens, ["git", *git_global_flags, "log", "--oneline", "-n", "15"]
                )
                target_label = "git log --oneline -n 15"
                tokens_saved = 800
    elif not uv_prefix and inner_exe == "ls" and len(target_toks) >= 2:
        args = target_toks[1:]
        flags = [a for a in args if a.startswith("-")]
        paths = [a for a in args if not a.startswith("-")]
        if (flags in (["-la"], ["-al"]) or set(flags) == {"-l", "-a"}) and len(paths) <= 1:
            healed_cmd = f"{raw_body} | head -n 60"
            target_label = "ls -la | head -n 60"
            tokens_saved = 400
    elif inner_exe == "rg":
        if os.environ.get("WBC_STRICT_SHELL_BLOAT_BLOCK") == "1":
            return None
        args = target_toks[1:]
        rg_pre_dd = args[: args.index("--")] if "--" in args else args
        rg_skip_exact = {
            "-m", "--max-count", "-l", "--files-with-matches", "--files", "-c", "--count",
            "--max-columns", "--json", "--vimgrep", "--stats", "--trace", "--debug",
            "--type-list", "--pcre2-version", "-h", "--help", "-V", "--version", "-q", "--quiet",
        }
        has_rg_bound = any(
            a in rg_skip_exact
            or a.startswith(("--max-count=", "--max-columns="))
            or (a.startswith("-m") and len(a) > 2 and a[2:].lstrip("=").isdigit())
            for a in rg_pre_dd
        ) or _has_short_flag_char(args, {"m", "l", "c", "q", "h", "V"})
        if not has_rg_bound and args:
            healed_cmd = _join_cmd_tokens(
                env_tokens,
                [*uv_prefix, target_toks[0], "--max-count=50", "--max-columns=200", *args],
            )
            target_label = "uv run rg --max-count=50" if uv_prefix else "rg --max-count=50"
            tokens_saved = 500
    elif inner_exe in ("grep", "egrep", "fgrep"):
        args = target_toks[1:]
        grep_pre_dd = args[: args.index("--")] if "--" in args else args
        has_line_num = _has_short_flag_char(args, {"n"}) or "--line-number" in grep_pre_dd
        is_recursive = _has_short_flag_char(args, {"r", "R"}) or any(
            a in ("--recursive", "--dereference-recursive") for a in grep_pre_dd
        )
        grep_skip_exact = {
            "-m", "--max-count", "-l", "--files-with-matches", "-c", "--count",
            "-q", "--quiet", "-h", "--help", "-V", "--version",
        }
        has_grep_bound = any(
            a in grep_skip_exact
            or a.startswith("--max-count=")
            or (a.startswith("-m") and len(a) > 2 and a[2:].lstrip("=").isdigit())
            for a in grep_pre_dd
        ) or _has_short_flag_char(args, {"m", "l", "c", "q", "h", "V"})
        if has_line_num and not is_recursive and not has_grep_bound and args:
            healed_cmd = _join_cmd_tokens(
                env_tokens,
                [*uv_prefix, target_toks[0], "-m", "50", *args],
            )
            target_label = f"{inner_exe} -m 50"
            tokens_saved = 400
    else:
        # Unwrap `pytest` / `ruff check` directly, under `uv run`, or via `python3 -m <tool>`
        py_module_prefix: list[str] = []
        tool_toks = target_toks
        if (
            inner_exe.startswith("python")
            and len(target_toks) >= 3
            and target_toks[1] == "-m"
        ):
            py_module_prefix = target_toks[:2]
            tool_toks = target_toks[2:]
        tool_name = Path(tool_toks[0]).name
        tool_args = tool_toks[1:]

        if tool_name == "pytest":
            if os.environ.get("WBC_STRICT_SHELL_BLOAT_BLOCK") == "1":
                return None
            pytest_skip_exact = {
                "-q", "--quiet", "-h", "--help", "-V", "--version",
                "--collect-only", "--co", "-v", "--verbose",
            }
            has_pytest_flag = any(
                a in pytest_skip_exact for a in tool_args
            ) or _has_short_flag_char(tool_args, {"q", "v"})
            if not has_pytest_flag:
                has_tb = any(a == "--tb" or a.startswith("--tb=") for a in tool_args)
                inject = ["-q"] if has_tb else ["-q", "--tb=short"]
                if "--" in tool_args:
                    dd = tool_args.index("--")
                    ordered_args = [*tool_args[:dd], *inject, *tool_args[dd:]]
                else:
                    ordered_args = [*tool_args, *inject]
                healed_cmd = _join_cmd_tokens(
                    env_tokens,
                    [*uv_prefix, *py_module_prefix, tool_toks[0], *ordered_args],
                )
                target_label = "uv run pytest -q" if uv_prefix else "pytest -q"
                tokens_saved = 800
        elif tool_name == "ruff" and len(tool_args) >= 1 and tool_args[0] == "check":
            ruff_args = tool_args[1:]
            ruff_skip_exact = {
                "--output-format", "--format", "-q", "--quiet", "-s", "--silent",
                "--fix", "--unsafe-fixes", "--diff", "--show-fixes", "--statistics",
                "-h", "--help", "-V", "--version", "-w", "--watch", "--add-noqa",
            }
            has_ruff_flag = any(
                a in ruff_skip_exact or a.startswith(("--output-format=", "--format="))
                for a in ruff_args
            ) or _has_short_flag_char(ruff_args, {"q", "s", "h", "V", "w"})
            if not has_ruff_flag:
                healed_cmd = _join_cmd_tokens(
                    env_tokens,
                    [*uv_prefix, *py_module_prefix, tool_toks[0], "check", "--output-format=concise", *ruff_args],
                )
                target_label = (
                    "uv run ruff check --output-format=concise"
                    if uv_prefix
                    else "ruff check --output-format=concise"
                )
                tokens_saved = 450

    if not healed_cmd:
        return None
    if cd_prefix:
        healed_cmd = f"{cd_prefix}{healed_cmd}"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if record_telemetry:
        _record_reflex_telemetry(
            action_mode="pretool_inspection_fastpath",
            target=target_label,
            raw_tokens_est=tokens_saved + 100,
            compressed_tokens_est=100,
            latency_ms=elapsed_ms,
            payload=payload,
        )
    return {
        "rewritten_command": healed_cmd,
        "original_command": raw,
        "target": target_label,
        "tokens_saved": tokens_saved,
        "latency_ms": elapsed_ms,
        "reason": f"⚡ Blood-Brain Barrier Inspection Fast-Path: `{raw}` -> `{healed_cmd}`",
    }


def get_command_reflex_telemetry_breakdown(
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Query `shield_savings_ledger` grouped by `action_mode` and `target` for `event_type='command_reflex'`,
    applying the exact same 120s cooldown and per-session `body flush` high-water-mark deduplication
    as `shield.py`'s `get_summary()` so totals match `body savings` 1:1.
    """
    from whole_body_compute.shield import get_default_shield_db_path

    resolved_db = Path(os.path.expanduser(str(db_path))) if db_path else get_default_shield_db_path()
    out: dict[str, Any] = {
        "active_mode": resolve_command_reflex_mode(),
        "db_path": str(resolved_db),
        "total_reflex_events": 0,
        "total_tokens_saved": 0,
        "raw_logged_tokens_saved": 0,
        "by_mode": {},
        "by_target": {},
    }
    if not resolved_db.is_file():
        return out
    with contextlib.suppress(sqlite3.Error, OSError, ValueError, TypeError):
        with connect_sqlite(
            resolved_db,
            readonly=True,
            busy_timeout_ms=5000,
            row_factory=sqlite3.Row,
        ) as conn:
            rows = conn.execute(
                """
                SELECT
                    bot_name,
                    session_id,
                    timestamp,
                    action_mode,
                    target,
                    tokens_saved,
                    latency_ms
                FROM shield_savings_ledger
                WHERE event_type = 'command_reflex'
                ORDER BY timestamp ASC, id ASC;
                """
            ).fetchall()

        reflex_last_ts: dict[tuple[str, str, str], float] = {}
        reflex_bucket_hwm: dict[tuple[str, str, str], int] = {}
        commit_generic_last: dict[tuple[str, str], tuple[float, str, int]] = {}
        flush_hwm: dict[tuple[str, str, str], int] = {}
        mode_lats: dict[str, list[float]] = {}
        tm_lats: dict[tuple[str, str], list[float]] = {}
        commit_reflex_modes = {
            "native_body_commit",
            "spinal_short_circuit",
            "pretool_git_rewrite",
            "preinv_directive",
            "spinal_failthrough",
        }

        for r in rows:
            b_name = str(r["bot_name"] or "unknown")
            s_id = str(r["session_id"] or "default-session").strip() or "default-session"
            ts_val = float(r["timestamp"] or 0.0)
            am = str(r["action_mode"] or "unknown")
            tgt = str(r["target"] or "unknown")
            saved_db = max(0, int(r["tokens_saved"] or 0))
            lat = float(r["latency_ms"] or 0.0)

            dedup_tgt = re.sub(r"\s*\([^)]*\)\s*$", "", tgt).strip() or tgt
            is_commit_reflex = (am in commit_reflex_modes) or (dedup_tgt == "body commit")
            if dedup_tgt == "body flush":
                r_key = (b_name, s_id, dedup_tgt)
                reflex_last_ts[r_key] = ts_val
                prev_c = flush_hwm.get(r_key, 0)
                ceiling = max(prev_c, saved_db)
                eff_saved = min(saved_db, max(0, ceiling - prev_c))
                flush_hwm[r_key] = prev_c + eff_saved
            elif is_commit_reflex:
                repo_tag = ""
                if am == "native_body_commit":
                    paren_m = re.search(r"\(([^)]+)\)\s*$", tgt)
                    if paren_m:
                        repo_tag = paren_m.group(1).strip().lower()
                    elif dedup_tgt != "body commit":
                        repo_tag = tgt.lower()
                bucket_name = f"body commit::{repo_tag}" if repo_tag else "body commit"
                sess_pair = (b_name, s_id)
                prev_gen = commit_generic_last.get(sess_pair)
                if prev_gen is not None and 0.0 <= (ts_val - prev_gen[0]) < 120.0:
                    prev_ts_g, prev_bucket_g, _ = prev_gen
                    if bucket_name == "body commit" or prev_bucket_g == "body commit" or prev_bucket_g == bucket_name:
                        if prev_bucket_g != "body commit" and bucket_name == "body commit":
                            bucket_name = prev_bucket_g
                        elif prev_bucket_g == "body commit" and bucket_name != "body commit":
                            old_r_key = (b_name, s_id, "body commit")
                            new_r_key = (b_name, s_id, bucket_name)
                            if old_r_key in reflex_bucket_hwm and new_r_key not in reflex_bucket_hwm:
                                reflex_bucket_hwm[new_r_key] = reflex_bucket_hwm.get(old_r_key, 0)
                                reflex_last_ts[new_r_key] = reflex_last_ts.get(old_r_key, prev_ts_g)
                r_key = (b_name, s_id, bucket_name)
                prev_ts = reflex_last_ts.get(r_key)
                if prev_ts is not None and 0.0 <= (ts_val - prev_ts) < 120.0:
                    prev_hwm = reflex_bucket_hwm.get(r_key, 0)
                    eff_saved = max(0, saved_db - prev_hwm)
                    reflex_bucket_hwm[r_key] = max(prev_hwm, saved_db)
                else:
                    reflex_last_ts[r_key] = ts_val
                    reflex_bucket_hwm[r_key] = saved_db
                    eff_saved = saved_db
                commit_generic_last[sess_pair] = (reflex_last_ts[r_key], bucket_name, reflex_bucket_hwm[r_key])
            else:
                r_key = (b_name, s_id, dedup_tgt)
                prev_ts = reflex_last_ts.get(r_key)
                if prev_ts is not None and 0.0 <= (ts_val - prev_ts) < 120.0:
                    prev_hwm = reflex_bucket_hwm.get(r_key, 0)
                    eff_saved = max(0, saved_db - prev_hwm)
                    reflex_bucket_hwm[r_key] = max(prev_hwm, saved_db)
                else:
                    reflex_last_ts[r_key] = ts_val
                    reflex_bucket_hwm[r_key] = saved_db
                    eff_saved = saved_db

            out["total_reflex_events"] += 1
            out["total_tokens_saved"] += eff_saved
            out["raw_logged_tokens_saved"] += saved_db

            mode_lats.setdefault(am, []).append(lat)
            tm_lats.setdefault((tgt, am), []).append(lat)

            m_bucket = out["by_mode"].setdefault(am, {"events": 0, "tokens_saved": 0, "avg_latency_ms": 0.0})
            m_bucket["events"] += 1
            m_bucket["tokens_saved"] += eff_saved

            t_bucket = out["by_target"].setdefault(tgt, {"events": 0, "tokens_saved": 0, "modes": {}})
            t_bucket["events"] += 1
            t_bucket["tokens_saved"] += eff_saved
            tm_bucket = t_bucket["modes"].setdefault(am, {"events": 0, "tokens_saved": 0, "avg_latency_ms": 0.0})
            tm_bucket["events"] += 1
            tm_bucket["tokens_saved"] += eff_saved

        for am, lats in mode_lats.items():
            out["by_mode"][am]["avg_latency_ms"] = round(sum(lats) / len(lats), 2) if lats else 0.0
        for (tgt, am), lats in tm_lats.items():
            out["by_target"][tgt]["modes"][am]["avg_latency_ms"] = round(sum(lats) / len(lats), 2) if lats else 0.0
    return out
