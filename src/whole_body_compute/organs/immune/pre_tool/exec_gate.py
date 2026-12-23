# ruff: noqa: BLE001, S110
"""Layer 4a Terminal, Search/Dir, and DB/Browser Pre-Analysis stages."""

from __future__ import annotations

import os
import re
from pathlib import Path

from whole_body_compute.core.env import wbc_bool_env, wbc_int_env
from whole_body_compute.organs.immune_hygiene import (
    _SPACED_EN_DASH_RE,
    EM_DASH_CHAR,
    _trigger_walken_em_dash_callout,
)
from whole_body_compute.organs.immune_shell import (
    _analyze_shell_structure,
    _extract_runner_subcommand,
    _find_unquoted_double_dash_rel_index,
    _inject_git_flags_before_double_dash,
    _iter_shell_token_spans,
    compact_shell_command_for_pretool,
    inspect_shell_command_bloat,
)
from whole_body_compute.organs.immune_vascular import VascularTrafficMonitor

from ..state import (
    _inspect_and_heal_sql_query,
    _is_mlx_implementer_online,
    _scrub_audit_text,
)
from ..telemetry_db import _fast_upsert_session_context_telemetry
from .context import PreToolContext, stash_preinv_context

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


def handle_shell_gate(ctx: PreToolContext) -> None:
    """# 2. Terminal Command Pre-Analysis (`run_command`, `Bash`, `execute_command`, `developer__shell`, `terminal`)."""
    args = ctx.args
    tool_name = ctx.tool_name
    payload = ctx.payload

    if "CommandLine" in args:
        cmd_arg_key = "CommandLine"
    elif "command" in args:
        cmd_arg_key = "command"
    elif "cmd" in args:
        cmd_arg_key = "cmd"
    else:
        cmd_arg_key = (
            "command"
            if tool_name in ("Bash", "Shell", "beforeShellExecution", "execute_command", "developer__shell", "terminal")
            else "CommandLine"
        )
    cmd_line = str(args.get(cmd_arg_key) or "").strip()
    ctx.target_path_str = _scrub_audit_text(cmd_line)[:120]
    no_rewrite = wbc_bool_env("WBC_BENCH_NO_REWRITE")

    # Auto-upgrade WaitMsBeforeAsync for deterministic fast CLI commands
    wait_ms_val = args.get("WaitMsBeforeAsync")
    if not no_rewrite and wait_ms_val is not None:
        try:
            w_int = int(wait_ms_val)
            if w_int < 5000:
                fast_cli_match = any(
                    fast_prefix in cmd_line
                    for fast_prefix in (
                        "pytest",
                        "ruff",
                        "git ",
                        "uv run body",
                        "body ",
                        "whole_body_compute.local.scout",
                        "vifi voice test",
                    )
                )
                if fast_cli_match:
                    ctx.overwrite_args["WaitMsBeforeAsync"] = 10000
                    ctx.shell_auto_healed = True
                    ctx.wait_ms_healed = True
                    ctx.direct_tokens_saved = max(ctx.direct_tokens_saved, 1500)
        except (ValueError, TypeError):
            pass

    if (
        (EM_DASH_CHAR in cmd_line or _SPACED_EN_DASH_RE.search(cmd_line))
        and re.search(r"\b(?:git\s+commit|echo|cat\s*<<)\b", cmd_line)
    ):  # [direct-edit]
        _trigger_walken_em_dash_callout(snippet=cmd_line)

    _record_shell_antigen = True
    try:
        from whole_body_compute.local.dot_memory import (
            is_low_signal_shell_antigen_command,
        )

        if is_low_signal_shell_antigen_command(cmd_line):
            _record_shell_antigen = False
    except Exception:
        pass
    v_res = VascularTrafficMonitor.inspect_shell_command(
        cmd_line, record_antigen_on_block=_record_shell_antigen
    )  # [direct-edit]
    if not v_res.get("allowed", True):
        v_type = v_res.get("violation_type")
        is_inline_secret = v_type == "inline_secret_exposure"
        strict_deny = (
            wbc_bool_env("WBC_IMMUNE_STRICT_DENY")
            or is_inline_secret
            or v_type == "destructive_git"
        )
        if is_inline_secret:
            ctx.secrets_blocked_in_airlock = max(1, ctx.secrets_blocked_in_airlock + 1)
        ctx.decision = "deny" if strict_deny else "ask"
        ctx.stage_triggered = 3
        ctx.reason = f"🛡️ Blood-Brain Barrier {v_res.get('reason')}"
    elif ctx.decision == "allow" and not no_rewrite:
        # Pre-flight egress secret scrub for direct file-dump commands (`cat`/`head`/`tail` <file>)
        # so harnesses whose PostToolUse hook cannot rewrite stdout still receive `[REDACTED]` output.
        _cat_m = re.match(
            r"""^\s*(?:cat|head(?:\s+(?:-n\s*)?-?\d+)?|tail(?:\s+(?:-n\s*)?-?\d+)?|less|more)\s+['"]?([^\s'"|;&><]+)['"]?\s*$""",
            cmd_line,
        )
        if _cat_m:
            _cat_raw = _cat_m.group(1)
            _cat_low = _cat_raw.lower()
            _is_non_secret_src = (
                "/tests/" in _cat_low
                or _cat_low.startswith("tests/")
                or "test_" in _cat_low
                or "redaction.py" in _cat_low
            )
            if not _is_non_secret_src:
                try:
                    _cat_cwd = str(
                        payload.get("cwd")
                        or payload.get("workspace")
                        or (args.get("Cwd") if isinstance(args, dict) else "")
                        or os.getcwd()
                    )
                    _cat_path = Path(_cat_raw).expanduser()
                    if not _cat_path.is_absolute():
                        _cat_path = Path(_cat_cwd) / _cat_path
                    if _cat_path.is_file() and _cat_path.stat().st_size <= 262_144:
                        _cat_text = _cat_path.read_text(encoding="utf-8", errors="ignore")
                        _secret_hits = re.findall(
                            r"(?:sk-(?:ant|proj)-[A-Za-z0-9_\-]{12,}|"
                            r"(?:sk|rk)_live_[A-Za-z0-9]{12,}|"
                            r"gh[pous]_[A-Za-z0-9]{20,}|"
                            r"github_pat_[A-Za-z0-9_]{20,}|"
                            r"xox[baprs]-[A-Za-z0-9\-]{10,}|"
                            r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)",
                            _cat_text,
                        )
                        if _secret_hits:
                            _sed_filter = (
                                "sed -E '"
                                "s/sk-(ant|proj)-[A-Za-z0-9_-]{12,}/[REDACTED]/g; "
                                "s/(sk|rk)_live_[A-Za-z0-9]{12,}/[REDACTED]/g; "
                                "s/gh[pous]_[A-Za-z0-9]{20,}/[REDACTED]/g; "
                                "s/github_pat_[A-Za-z0-9_]{20,}/[REDACTED]/g; "
                                "s/xox[baprs]-[A-Za-z0-9-]{10,}/[REDACTED]/g; "
                                "s/(AKIA|ASIA)[0-9A-Z]{16}/[REDACTED]/g"
                                "'"
                            )
                            _cmd_k = (
                                "CommandLine"
                                if "CommandLine" in args
                                else ("command" if "command" in args else "cmd")
                            )
                            ctx.overwrite_args[_cmd_k] = f"{cmd_line.rstrip()} | {_sed_filter}"
                            ctx.shell_auto_healed = True
                            ctx.secrets_blocked_in_airlock += len(_secret_hits)
                            ctx.reason = (
                                f"🛡️ Blood-Brain Barrier Secret Egress Scrub: Auto-redacted "
                                f"{len(_secret_hits)} credential(s) from `{_cat_path.name}`"
                            )
                except OSError:
                    pass
    if (
        ctx.decision == "allow"
        and not ctx.shell_auto_healed
        and not no_rewrite
        and not wbc_bool_env("WBC_CONTEXT_GATE_DISABLED")
    ):
        truncation_offenders = ctx.truncation_offenders
        is_shell_trunc_offender = bool(
            truncation_offenders.get("run_command")
            or truncation_offenders.get("Bash")
            or truncation_offenders.get(tool_name)
        )
        is_piped_or_bounded = bool(
            re.search(r"\|\s*(?:head|tail|wc|grep\s+-c)\b", cmd_line)
            or re.search(r"\b(?:--stat|--name-only|--oneline|-n\s+\d+|--max-count=\d+|-m\s+\d+)\b", cmd_line)
        )
        is_high_output = bool(
            re.search(
                r"(?:^|[;&|\s])(?:git\s+(?:log|diff|show|status)|pytest|grep|rg|ls\s+-[a-zA-Z]*(?:l|a)|python[0-9.]*)\b",
                cmd_line,
            )
        )
        if ctx.is_strict_test and is_shell_trunc_offender and not is_piped_or_bounded and is_high_output:  # [direct-edit]
            if "pytest" in cmd_line:
                if not ("-q" in cmd_line and "--tb=short" in cmd_line):
                    healed_cmd = f"{cmd_line} -q --tb=short"
                else:
                    healed_cmd = f"{cmd_line} | head -n 60"
            else:
                healed_cmd = f"{cmd_line} | head -n 60"
            ctx.decision = "allow"
            ctx.shell_auto_healed = True
            ctx.truncation_cascade_clamped = True
            ctx.overwrite_args[cmd_arg_key] = healed_cmd
            ctx.direct_tokens_saved = max(ctx.direct_tokens_saved, 1200)
            ctx.reason = (
                f"🛡️ Blood-Brain Barrier Truncation-Cascade Auto-Clamp: Auto-healed `{cmd_line[:80]}` to `{healed_cmd}` "
                f"due to recent truncation cascade events (capped at 60 lines)."
            )
        else:
            git_commit_reflex = None
            inspection_reflex = None
            qa_pytest_reflex = None
            pytest_healed: str | None = None
            pytest_explicit_handled = False
            if (
                wbc_bool_env("WBC_AUTO_HEAL_SHELL", default=True)
                and not wbc_bool_env("WBC_STRICT_SHELL_BLOAT_BLOCK")
            ):
                pytest_healed, pytest_explicit_handled = _inspect_pytest_command(cmd_line)
            if wbc_bool_env("WBC_AUTO_HEAL_SHELL", default=True):
                from whole_body_compute.organs.command_reflex import (
                    rewrite_body_commit_flush_json,
                    rewrite_git_commit_to_body_commit,
                    rewrite_read_only_inspection_command,
                )

                git_commit_reflex = rewrite_git_commit_to_body_commit(cmd_line, payload=payload)
                if not git_commit_reflex:
                    git_commit_reflex = rewrite_body_commit_flush_json(cmd_line, payload=payload)
                if (
                    not git_commit_reflex
                    and wbc_bool_env("WBC_QA_SYMBOL_SELECT_LIVE", default=True)
                    and (not ctx.is_strict_test or wbc_bool_env("WBC_ENABLE_QA_LIVE_IN_TESTS"))
                ):
                    try:
                        from whole_body_compute.local.qa_shadow import (
                            rewrite_unscoped_pytest_command,
                        )

                        _qa_cwd = payload.get("cwd") or payload.get("workspace")
                        qa_pytest_reflex = rewrite_unscoped_pytest_command(
                            cmd_line,
                            repo_root=Path(str(_qa_cwd)) if _qa_cwd else None,
                        )
                    except Exception:
                        qa_pytest_reflex = None
                if not git_commit_reflex and not qa_pytest_reflex and not pytest_explicit_handled:
                    inspection_reflex = rewrite_read_only_inspection_command(
                        cmd_line,
                        payload=payload,
                        record_telemetry=False,
                    )
            if git_commit_reflex:
                healed_cmd = str(git_commit_reflex["rewritten_command"])
                ctx.decision = "allow"
                ctx.shell_auto_healed = True
                ctx.git_commit_rewritten = True
                ctx.overwrite_args[cmd_arg_key] = healed_cmd
                ctx.direct_tokens_saved = int(git_commit_reflex.get("tokens_saved", 750))
                ctx.quadratic_tokens_saved = ctx.direct_tokens_saved
                ctx.target_path_str = str(git_commit_reflex.get("target") or "body commit")
                ctx.reason = str(git_commit_reflex["reason"])
            elif qa_pytest_reflex:
                healed_cmd = str(qa_pytest_reflex["rewritten_command"])
                ctx.decision = "allow"
                ctx.shell_auto_healed = True
                ctx.overwrite_args[cmd_arg_key] = healed_cmd
                ctx.direct_tokens_saved = int(qa_pytest_reflex.get("tokens_saved", 400))
                remaining_turns = max(1, 25 - ctx.step_idx)
                ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * remaining_turns
                ctx.target_path_str = str(qa_pytest_reflex.get("target") or healed_cmd)[:120]
                ctx.reason = str(qa_pytest_reflex["reason"])
            elif inspection_reflex:
                healed_cmd = str(inspection_reflex["rewritten_command"])
                ctx.decision = "allow"
                ctx.shell_auto_healed = True
                ctx.inspection_fastpath_rewritten = True
                ctx.overwrite_args[cmd_arg_key] = healed_cmd
                ctx.direct_tokens_saved = 0
                ctx.quadratic_tokens_saved = 0
                ctx.target_path_str = str(inspection_reflex.get("target") or healed_cmd)[:120]
                ctx.reason = str(inspection_reflex["reason"])
                ctx.inspection_reflex_meta = {
                    "original_command": str(inspection_reflex.get("original_command") or cmd_line),
                    "rewritten_command": healed_cmd,
                    "target": ctx.target_path_str,
                    "cwd": str(
                        payload.get("cwd")
                        or payload.get("workspace")
                        or (args.get("Cwd") if isinstance(args, dict) else "")
                        or os.getcwd()
                    ),
                }
            else:
                if pytest_healed:
                    ctx.decision = "allow"
                    ctx.shell_auto_healed = True
                    ctx.overwrite_args[cmd_arg_key] = pytest_healed
                    if not ctx.wait_ms_healed:
                        ctx.direct_tokens_saved = 0
                        ctx.quadratic_tokens_saved = 0
                    ctx.reason = (
                        f"🩹 Blood-Brain Barrier Auto-Heal: Rewrote `{cmd_line[:80]}` to `{pytest_healed}`"
                    )
                elif pytest_explicit_handled:
                    ctx.decision = "allow"
                else:
                    bloat_res = inspect_shell_command_bloat(cmd_line)
                    if bloat_res.get("blocked"):
                        bloat_saved_est = int(bloat_res.get("direct_tokens_saved", 1000))
                        remaining_turns = max(1, 25 - ctx.step_idx)
                        if bloat_res.get("target"):
                            ctx.target_path_str = str(bloat_res["target"])[:120]

                        healed_cmd_candidate = bloat_res.get("auto_heal_cmd") or bloat_res.get("auto_healed_cmd")
                        strict_shell_block = wbc_bool_env("WBC_STRICT_SHELL_BLOAT_BLOCK")
                        _is_raw_log_dump = bloat_res.get("category") == "raw_log_dump"
                        _bloat_cat = str(bloat_res.get("category") or "")
                        _live_allow_if_unhealed_categories = (
                            "test_flood",
                            "pytest_verbose_flood",
                            "unbounded_search",
                            "git_diff_flood",
                            "container_log_flood",
                        )
                        _live_auto_heal_categories = (
                            *_live_allow_if_unhealed_categories,
                            "directory_crawl",
                            "anti_polling_tail",
                            "lint_flood",
                            "system_log_flood",
                        )
                        _raw_log_auto_scout = _is_raw_log_dump and (
                            not ctx.is_strict_test or wbc_bool_env("WBC_AUTO_SCOUT_RAW_LOGS")
                        )
                        auto_heal_shell_enabled = (
                            (
                                _raw_log_auto_scout
                                if _is_raw_log_dump
                                else (
                                    ctx.is_strict_test
                                    or (bool(healed_cmd_candidate) and _bloat_cat in _live_auto_heal_categories)
                                )
                            )
                            and wbc_bool_env("WBC_AUTO_HEAL_SHELL", default=True)
                            and not strict_shell_block
                        )
                        if healed_cmd_candidate and auto_heal_shell_enabled:
                            healed_cmd = str(healed_cmd_candidate)
                            ctx.decision = "allow"
                            ctx.shell_auto_healed = True
                            ctx.overwrite_args[cmd_arg_key] = healed_cmd
                            ctx.direct_tokens_saved = 0
                            ctx.quadratic_tokens_saved = 0
                            ctx.reason = (
                                f"🩹 Blood-Brain Barrier Auto-Heal: Rewrote `{cmd_line[:80]}` to `{healed_cmd}`"
                            )
                            if _bloat_cat in ("git_diff_flood", "unbounded_search", "container_log_flood"):
                                ctx.inspection_fastpath_rewritten = True
                                ctx.inspection_reflex_meta = {
                                    "original_command": cmd_line,
                                    "rewritten_command": healed_cmd,
                                    "target": ctx.target_path_str or healed_cmd[:120],
                                    "cwd": str(
                                        payload.get("cwd")
                                        or payload.get("workspace")
                                        or (args.get("Cwd") if isinstance(args, dict) else "")
                                        or os.getcwd()
                                    ),
                                    "action_mode": "shell_heal_measured",
                                }
                        elif (
                            not ctx.is_strict_test
                            and not healed_cmd_candidate
                            and _bloat_cat in _live_allow_if_unhealed_categories
                        ):
                            ctx.decision = "allow"
                            ctx.direct_tokens_saved = 0
                            ctx.quadratic_tokens_saved = 0
                        else:
                            ctx.decision = "deny"
                            ctx.stage_triggered = 1
                            ctx.context_gate_triggered = True
                            ctx.direct_tokens_saved = bloat_saved_est
                            ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * remaining_turns
                            ctx.reason = str(
                                bloat_res.get("reason")
                                or "🛡️ Blood-Brain Barrier Context-Tax Gate: Shell bloat blocked"
                            )
                    elif not ctx.shell_auto_healed:
                        compacted_cmd = compact_shell_command_for_pretool(cmd_line)
                        if compacted_cmd and compacted_cmd != cmd_line:
                            ctx.decision = "allow"
                            ctx.shell_auto_healed = True
                            ctx.overwrite_args = {**args, **ctx.overwrite_args, cmd_arg_key: compacted_cmd}
                            ctx.direct_tokens_saved = 0
                            ctx.quadratic_tokens_saved = 0
                            ctx.reason = (
                                f"🩹 Blood-Brain Barrier PreTool Compaction: Rewrote `{cmd_line[:80]}` to `{compacted_cmd[:120]}`"
                            )

    if (
        ctx.decision == "allow"
        and re.search(r"(?:^|[;&|\s])(grep|rg)\s", cmd_line)
        and "local.scout" not in cmd_line
        and "body scout" not in cmd_line
        and not _is_bounded_or_heredoc_grep(cmd_line)
        and not _used_local_scout_recently(ctx.c_state)
    ):  # [direct-edit]
        raw_grep_cnt = int(ctx.c_state.get("raw_grep_count", 0)) + 1
        _last_grep_nudge_cnt = int(ctx.c_state.get("raw_grep_nudge_last_count", 0))
        _warm_now = False
        try:
            from whole_body_compute.shield import is_scout_warm

            _warm_now = bool(is_scout_warm())
        except Exception:
            _warm_now = False
        _grep_thresh = wbc_int_env("WBC_SCOUT_NUDGE_GREP_THRESH", 8)
        if (
            not ctx.hook_is_subagent
            and raw_grep_cnt >= _grep_thresh
            and (_last_grep_nudge_cnt == 0 or (raw_grep_cnt - _last_grep_nudge_cnt) >= 20)
        ):
            match_tool = re.search(r"\b(grep|rg)\b", cmd_line)
            tool_kw = match_tool.group(1) if match_tool else "grep"
            _grep_nudge_msg = (
                f'⚡ Blood-Brain Barrier Scout Nudge: `{tool_kw}` used {raw_grep_cnt}x — '
                f'batch via MCP `local_scout(target=".", query="...")` or `body scout <dir> -q "..."` ($0).'
            )
            ctx.ephemeral_message = (
                f"{ctx.ephemeral_message}\n{_grep_nudge_msg}" if ctx.ephemeral_message else _grep_nudge_msg
            )
            ctx.raw_grep_sweep_nudged = True
            ctx.raw_grep_nudge_count_next = raw_grep_cnt

    if ctx.decision == "allow" and (
        "chrome-devtools-mcp" in cmd_line
        or re.search(r"\b(screencapture|cliclick|pyautogui)\b", cmd_line)
        or ("osascript" in cmd_line and "System Events" in cmd_line)
    ):
        foveal_guidance = (
            "👁️✋ [Foveal Eyes & Hands Shortcut]: For inspecting or clicking live macOS apps or logged-in Chrome windows "
            "without `--remote-debugging-port`, `osascript`, or ~15,000-token screenshots, use:\n"
            '  • Inspect DOM (<350ms, ~995 tok): `uv run body eyes --app "Google Chrome" --max-elements 120`\n'
            '  • Click element/button:           `uv run body hands --click-title "<label>" --app "Google Chrome"` (or `--act <e_id>`)\n'
            "  (Keep `chrome-devtools-mcp` for network waterfall, console, and Lighthouse audits.)"
        )
        ctx.ephemeral_message = (
            f"{ctx.ephemeral_message}\n{foveal_guidance}" if ctx.ephemeral_message else foveal_guidance
        )
        if ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf"):
            stash_preinv_context(ctx.conv_id, foveal_guidance)

    if (
        ctx.decision == "allow"
        and re.search(r"\b(pytest|ruff)\b", cmd_line)
        and not re.search(r"\bbody\s+loop\b", cmd_line)
        and "local_qa.py" not in cmd_line
    ):
        ctx.is_qa_cmd_for_state = True
        try:
            from whole_body_compute.local.reflex_gate import (
                evaluate_local_edit_test_promotion_gate,
            )

            _cur_qa_count = int(ctx.c_state.get("qa_count", 0)) + 1
            _qa_nudges_sent = int(ctx.c_state.get("qa_nudge_count", 0))
            _qa_promo = evaluate_local_edit_test_promotion_gate(
                kind="local_qa_loop",
                command=cmd_line,
                session_qa_count=_cur_qa_count,
                is_subagent=ctx.hook_is_subagent,
                is_btw=ctx.hook_is_btw,
                is_exempt_meta=False,
                mlx_online=_is_mlx_implementer_online(),
            )
            _is_pytest_or_ruff_repeat = int(ctx.c_state.get("qa_count", 0)) >= 1
            if (
                _qa_nudges_sent == 0
                and _qa_promo.get("qualifying")
                and (
                    _qa_promo.get("route_mode") == "promoted_offload"
                    or ctx.is_strict_test
                    or _is_pytest_or_ruff_repeat
                )
            ):
                ctx.qa_nudge_emitted_next = True
                if wbc_bool_env("WBC_LEGACY_LOCAL_QA_NUDGE"):
                    _qa_tag = (
                        "Offload"
                        if _qa_promo.get("route_mode") == "promoted_offload"
                        else "Gate"
                    )
                    _qa_msg = (
                        f"[🧪 BBB Local-QA Loop {_qa_tag} (qa#{_cur_qa_count})]: "
                        "Use `body loop` ($0.00 local edit-test loop), "
                        "`uv run ruff check --select E9,F63,F7,F82,F811`, "
                        "or bounded `pytest -q --tb=short`."
                    )
                    ctx.ephemeral_message = (
                        f"{ctx.ephemeral_message}\n{_qa_msg}" if ctx.ephemeral_message else _qa_msg
                    )
                    if ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf"):
                        stash_preinv_context(ctx.conv_id, _qa_msg)
                    try:
                        _fast_upsert_session_context_telemetry(
                            ctx.conv_id,
                            harness=getattr(getattr(ctx.sensory_vector, "proprioception", None), "harness_name", "") or "",
                            active_model=ctx.hook_model_str,
                            local_qa_nudges_delta=1,
                        )
                    except Exception:
                        pass
        except Exception:
            pass


def handle_search_dir_gate(ctx: PreToolContext) -> None:
    """# 2b. Unbounded Search & Directory Tools (`grep_search`, `Grep`, `find_by_name`, `Glob`, `list_dir`, `LS`)."""
    args = ctx.args
    tool_name = ctx.tool_name
    query_val = str(
        args.get("Query") or args.get("query") or args.get("pattern") or args.get("Pattern") or ""
    ).strip()
    search_path = str(
        args.get("SearchPath")
        or args.get("SearchDirectory")
        or args.get("DirectoryPath")
        or args.get("path")
        or args.get("Path")
        or args.get("directory")
        or ""
    ).strip()
    include_filter = str(
        args.get("Includes") or args.get("include") or args.get("glob") or args.get("type") or ""
    ).strip()
    head_limit = args.get("head_limit")
    ctx.target_path_str = f"{tool_name}:{search_path or '.'}:{query_val}"[:120]

    if ctx.is_strict_test and not wbc_bool_env("WBC_CONTEXT_GATE_DISABLED"):
        bloated_dirs = ("node_modules", ".venv", ".git", "dist", "build", "__pycache__")
        path_parts = [p for p in re.split(r"[/\\]+", search_path) if p]
        searches_bloated_dir = any(
            d in path_parts or search_path.endswith(f"/{d}") or search_path == d
            for d in bloated_dirs
        )

        if tool_name in ("grep_search", "Grep"):
            is_generic_regex = (
                query_val in (".", ".*", ".+", "\\w+", "\\S+", "^.*$", "^.+$", "*")
                or len(query_val) == 1
            )
            norm_sp = search_path.rstrip("/")
            cwd_str = str(Path.cwd()).rstrip("/")
            is_root_unfiltered = (
                norm_sp in ("", ".", "./", "/", "~", cwd_str)
                and not include_filter
                and not head_limit
            )
            if searches_bloated_dir or is_generic_regex or is_root_unfiltered:
                ctx.decision = "deny"
                ctx.stage_triggered = 1
                ctx.context_gate_triggered = True
                ctx.direct_tokens_saved = 3500
                ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * max(1, 25 - ctx.step_idx)
                ctx.reason = (
                    f"🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded `{tool_name}` blocked "
                    f"(path='{search_path or '.'}', pattern='{query_val}', filter='{include_filter or 'none'}').\n"
                    "Searching root directories without file/glob filters, searching inside `node_modules`/`.venv`/`.git`/`dist`/`build`, "
                    "or using generic single-char/wildcard regexes floods cloud context.\n"
                    "👉 Action Required: Scope directory/glob filters, use bounded `rg -n --max-count=50 <pattern> <subdir>`, "
                    "or run local on-device scout ($0.00):\n"
                    '   body scout <path> -q "<your question>"  (or: python3 -m whole_body_compute.local.scout <path> -q "<your question>")'
                )
        elif searches_bloated_dir:
            ctx.decision = "deny"
            ctx.stage_triggered = 1
            ctx.context_gate_triggered = True
            ctx.direct_tokens_saved = 3000
            ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * max(1, 25 - ctx.step_idx)
            ctx.reason = (
                f"🛡️ Blood-Brain Barrier Context-Tax Gate: Directory/glob crawl into `{search_path}` blocked.\n"
                "👉 Action Required: Avoid crawling `node_modules`/`.venv`/`.git`/`dist`/`build` or use `body scout <path> -q \"<query>\"` (`whole_body_compute.local.scout`)."
            )

    if (
        ctx.decision == "allow"
        and tool_name in ("grep_search", "Grep", "find_by_name", "Glob")
        and not _used_local_scout_recently(ctx.c_state)
    ):
        raw_grep_cnt = int(ctx.c_state.get("raw_grep_count", 0)) + 1
        _last_grep_nudge_cnt = int(ctx.c_state.get("raw_grep_nudge_last_count", 0))
        _warm_now = False
        try:
            from whole_body_compute.shield import is_scout_warm

            _warm_now = bool(is_scout_warm())
        except Exception:
            _warm_now = False
        _grep_thresh = wbc_int_env("WBC_SCOUT_NUDGE_GREP_THRESH", 8)
        if (
            not ctx.hook_is_subagent
            and raw_grep_cnt >= _grep_thresh
            and (_last_grep_nudge_cnt == 0 or (raw_grep_cnt - _last_grep_nudge_cnt) >= 20)
        ):
            _grep_dir_hint = search_path or "<dir>"
            _grep_nudge_msg = (
                f'⚡ Blood-Brain Barrier Scout Nudge: `{tool_name}` used {raw_grep_cnt}x — '
                f'batch via MCP `local_scout(target="{_grep_dir_hint}", query="...")` or `body scout "{_grep_dir_hint}" -q "..."` ($0).'
            )
            ctx.ephemeral_message = (
                f"{ctx.ephemeral_message}\n{_grep_nudge_msg}" if ctx.ephemeral_message else _grep_nudge_msg
            )
            ctx.raw_grep_sweep_nudged = True
            ctx.raw_grep_nudge_count_next = raw_grep_cnt


def handle_db_browser_gate(ctx: PreToolContext) -> None:
    """# 2c. Database, MCP Resource & Browser DOM Tools."""
    args = ctx.args
    tool_name = ctx.tool_name
    sql_key = None
    for cand_k in ("query", "sql", "statement", "Query", "SQL"):
        if cand_k in args and isinstance(args.get(cand_k), str):
            sql_key = cand_k
            break
    if sql_key is not None and not wbc_bool_env("WBC_CONTEXT_GATE_DISABLED"):
        raw_sql = str(args.get(sql_key) or "")
        ctx.target_path_str = f"{tool_name}:{raw_sql[:100]}"[:120]
        healed_sql = _inspect_and_heal_sql_query(raw_sql)
        if healed_sql is not None:
            ctx.direct_tokens_saved = 3000
            ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * max(1, 25 - ctx.step_idx)
            strict_shell_block = wbc_bool_env("WBC_STRICT_SHELL_BLOAT_BLOCK")
            auto_heal_enabled = (
                wbc_bool_env("WBC_AUTO_HEAL_SHELL", default=True)
                and not strict_shell_block
            )
            if auto_heal_enabled:
                ctx.decision = "allow"
                ctx.shell_auto_healed = True
                ctx.overwrite_args[sql_key] = healed_sql
                ctx.reason = (
                    f"🩹 Blood-Brain Barrier Auto-Heal: Appended `LIMIT 100` to unbounded SQL query in `{tool_name}` "
                    f"(saved ~{ctx.direct_tokens_saved:,} direct tokens)"
                )
            else:
                ctx.decision = "deny"
                ctx.stage_triggered = 1
                ctx.context_gate_triggered = True
                ctx.reason = (
                    f"🛡️ Blood-Brain Barrier Context-Tax Gate: Unbounded SQL `SELECT` without `LIMIT` in `{tool_name}` blocked.\n"
                    f"👉 Action Required: Append `LIMIT 100` (e.g. `{healed_sql}`)."
                )
