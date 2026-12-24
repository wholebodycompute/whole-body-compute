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
from .exec_shell_helpers import (
    _PYTEST_HELP_FLAGS,
    _PYTEST_OVERRIDE_FLAGS,
    _REDIR_TOKEN_RE,
    _auto_heal_pytest_segment,
    _inspect_pytest_command,
    _is_bounded_or_heredoc_grep,
    _split_shell_segments_with_seps,
    _split_trailing_redirection,
    _used_local_scout_recently,
)

__all__ = [
    "_PYTEST_HELP_FLAGS",
    "_PYTEST_OVERRIDE_FLAGS",
    "_REDIR_TOKEN_RE",
    "_auto_heal_pytest_segment",
    "_inspect_pytest_command",
    "_is_bounded_or_heredoc_grep",
    "_split_shell_segments_with_seps",
    "_split_trailing_redirection",
    "_used_local_scout_recently",
    "handle_db_browser_gate",
    "handle_search_dir_gate",
    "handle_shell_gate",
]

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
                        _raw_log_small_exempt = False
                        if _is_raw_log_dump and not any(
                            ch in cmd_line for ch in ("&&", "||", ";", "|", "*", "?", "`", "$(")
                        ):
                            import shlex as _shlex

                            _raw_candidates: list[str] = []
                            try:
                                _toks = _shlex.split(cmd_line)
                            except ValueError:
                                _toks = []
                            for _tok in _toks[1:]:
                                if _tok.startswith("-"):
                                    continue
                                if _tok.lower().endswith((".jsonl", ".log")):
                                    _raw_candidates.append(_tok)
                                elif os.path.sep in _tok or "." in _tok:
                                    # Non-log operand (e.g. mixed file arg) disqualifies small-log exemption
                                    _raw_candidates = []
                                    break
                            if not _raw_candidates:
                                _raw_target = str(bloat_res.get("target") or "").strip()
                                if _raw_target.lower().endswith((".jsonl", ".log")) and not any(
                                    _tok.startswith("-") is False and _tok != _raw_target and _tok != _toks[0]
                                    for _tok in (_toks[1:] if _toks else [])
                                ):
                                    _raw_candidates = [_raw_target]
                            if _raw_candidates:
                                _raw_base = str(
                                    payload.get("cwd")
                                    or payload.get("workspace")
                                    or (args.get("Cwd") if isinstance(args, dict) else "")
                                    or os.getcwd()
                                )
                                _all_small = True
                                for _cand in _raw_candidates:
                                    _raw_path = os.path.expanduser(_cand)
                                    if not os.path.isabs(_raw_path):
                                        _raw_path = os.path.join(_raw_base, _raw_path)
                                    if not (
                                        _raw_path.lower().endswith((".jsonl", ".log")) and os.path.isfile(_raw_path)
                                    ):
                                        _all_small = False
                                        break
                                    try:
                                        if os.path.getsize(_raw_path) > 4096:
                                            _all_small = False
                                            break
                                        with open(_raw_path, "rb") as _rf:
                                            _raw_data = _rf.read(4097)
                                        if len(_raw_data) > 4096 or (
                                            _raw_data.count(b"\n")
                                            + (0 if (not _raw_data or _raw_data.endswith(b"\n")) else 1)
                                            > 50
                                        ):
                                            _all_small = False
                                            break
                                    except OSError:
                                        _all_small = False
                                        break
                                _raw_log_small_exempt = _all_small
                        if _raw_log_small_exempt:
                            ctx.decision = "allow"
                            ctx.direct_tokens_saved = 0
                            ctx.quadratic_tokens_saved = 0
                        elif healed_cmd_candidate and auto_heal_shell_enabled:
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
