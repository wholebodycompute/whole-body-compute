"""Second half of `run_ide_post_tool_hook`: audit write, response assembly, crash fusion, and guardrails."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from whole_body_compute.organs.immune_slicers import _append_immune_audit_event

from ..airlock import _stash_preinv_context
from ..churn_retry import _build_retry_churn_ast_assistance
from ..pre_invocation import _detect_and_record_deterministic_gate
from ..pre_tool.read_dedup import record_post_read_window_cache
from ..state import (
    _POST_STREAK_RMW_LOCK,
    READ_TOOL_NAMES,
    WRITE_EDIT_TOOL_NAMES,
    _facade_mod,
    detect_host_harness,
)
from ..streak_state import (
    _get_bbb_streak_file,
    _load_streak_state_dict,
    _record_daily_immune_metric,
    _save_streak_state_dict,
)
from ..telemetry_db import _is_subagent_conversation
from ..transcript_csi import (
    CSI_WARN_BUCKET_KB,
    _check_and_mark_csi_bucket,
    _inspect_hook_transcript_post_checkpoint,
    _is_btw_side_thread,
)
from .compaction import (
    _DOCKER_EXEC_CMD_RE,
    _DOCKER_PYTHON_C_RE,
    _detect_local_venv_hint,
    _maybe_dispatch_idle_edit_shadow,
)

if TYPE_CHECKING:
    from .post_tool import PostToolContext


_ORIG_STASH_PREINV = _stash_preinv_context
_SBFL_TEST_CMD_RE = re.compile(r"\b(?:pytest|py\.test|python3?|bash|sh|bats|unittest)\b", re.IGNORECASE)
_SBFL_SKIP_DIRS = frozenset(
    {
        ".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build",
        ".tox", ".pytest_cache", ".mypy_cache", ".ruff_cache", "site-packages",
    }
)


_CUE_DYNAMIC_NUM_RE = re.compile(
    r"\b(?:Step\s+\d+|CSI\s+\d+(?:\.\d+)?|\d+(?:\.\d+)?KB|\d+K\s+tok|\d+\s+turns|\d+x)\b"
)


def _maybe_stash_antigravity_post_cue(
    payload: dict[str, Any], conv_id: str, step_idx: int, audit_log_path: Path | str | None, cues: list[str]
) -> None:
    """Bridge high-signal Antigravity PostToolUse cues into PreInvocation queue with 60s/3-step cooldown."""
    clean_cues = [c.strip() for c in cues if isinstance(c, str) and c.strip()]
    if not clean_cues or detect_host_harness(payload) != "antigravity" or not conv_id or conv_id in ("local", "global"):
        return
    now_ts, cur_step, to_stash = time.time(), int(step_idx or 0), []
    streak_file = _get_bbb_streak_file(audit_log_path)
    with _POST_STREAK_RMW_LOCK:
        state = _load_streak_state_dict(streak_file)
        c_state: dict[str, Any] = dict(state.get(conv_id)) if isinstance(state.get(conv_id), dict) else {}
        cooldowns: dict[str, Any] = dict(c_state.get("preinv_cue_cooldowns") or {}) if isinstance(c_state.get("preinv_cue_cooldowns"), dict) else {}
        dirty = False
        for cue in clean_cues:
            cue_key = _CUE_DYNAMIC_NUM_RE.sub("#", cue)
            cue_hash = hashlib.sha256(cue_key.encode("utf-8")).hexdigest()[:16]
            prev = cooldowns.get(cue_hash)
            if isinstance(prev, dict) and (
                (now_ts - float(prev.get("ts", 0.0))) < 60.0
                or 0 <= (cur_step - int(prev.get("step", 0))) < 3
            ):
                continue
            cooldowns[cue_hash] = {"ts": now_ts, "step": cur_step}
            to_stash.append(cue)
            dirty = True
        if dirty:
            if len(cooldowns) > 16:
                top = sorted(cooldowns, key=lambda k: float((cooldowns.get(k) or {}).get("ts", 0.0)), reverse=True)[:16]
                cooldowns = {k: cooldowns[k] for k in top}
            c_state["preinv_cue_cooldowns"] = cooldowns
            state[conv_id] = c_state
            _save_streak_state_dict(streak_file, state)
    stash_fn = _stash_preinv_context
    if stash_fn is _ORIG_STASH_PREINV:
        stash_fn = getattr(_facade_mod(), "_stash_preinv_context", None) or _stash_preinv_context
    for cue in to_stash:
        with contextlib.suppress(Exception):
            stash_fn(conv_id, cue)


def _file_exceeds_lines(fpath: Path, threshold: int = 800) -> bool:
    """Return True if `fpath` is a readable source file with > `threshold` lines."""
    try:
        st = fpath.stat()
        if not fpath.is_file() or st.st_size < 16_000:
            return False
        with fpath.open("rb") as fh:
            count = 0
            for chunk in iter(lambda: fh.read(65536), b""):
                count += chunk.count(b"\n")
                if count > threshold:
                    return True
    except OSError:
        return False
    return False


def _repo_has_large_source_file(payload: dict[str, Any], raw_resp_text: str) -> bool:
    """Fast (<5ms) bounded check for >800L .py/.sh/.bash files in the active repo."""
    ws_raw = str(
        payload.get("cwd")
        or payload.get("workspacePath")
        or payload.get("workspace_path")
        or ((payload.get("workspacePaths") or [""])[0] if isinstance(payload.get("workspacePaths"), list) else "")
        or ""
    ).strip()
    ws_root = Path(ws_raw) if ws_raw else None

    for m in re.finditer(r"([A-Za-z0-9_./-]+\.(?:py|sh|bash))\b", raw_resp_text[-8000:]):
        cand = Path(m.group(1))
        if not cand.is_absolute() and ws_root is not None:
            cand = ws_root / cand
        if _file_exceeds_lines(cand):
            return True

    if ws_root is None or not ws_root.is_dir():
        return False

    checked = 0
    for root, dirs, files in os.walk(ws_root):
        dirs[:] = [d for d in dirs if d not in _SBFL_SKIP_DIRS]
        for fname in files:
            if not fname.endswith((".py", ".sh", ".bash")):
                continue
            checked += 1
            if _file_exceeds_lines(Path(root) / fname):
                return True
            if checked >= 400:
                return False
    return False


def _maybe_emit_adaptive_sbfl_nudge(
    *,
    payload: dict[str, Any],
    qa_shell_cmd: str,
    raw_resp_text: str,
    post_streak_file: Path,
    post_conv_key: str,
    out_dict: dict[str, Any],
) -> None:
    """Emit a one-time SBFL nudge on AssertionError or repeated test failures in >800L repos."""
    if os.environ.get("WBC_SBFL_NUDGE", "1") == "0":
        return
    cmd_low = qa_shell_cmd.lower()
    if "scout" in cmd_low or "sbfl" in cmd_low or not _SBFL_TEST_CMD_RE.search(qa_shell_cmd):
        return

    has_assertion_err = "AssertionError" in raw_resp_text
    has_test_fail = has_assertion_err or bool(
        re.search(r"\bFAILED\b|\bFAIL:\s|\bFAILURES\b|Command exited with code [1-9]", raw_resp_text)
    )
    if not has_test_fail:
        return

    should_check_repo = False
    test_fail_cnt = 0
    with _POST_STREAK_RMW_LOCK:
        state = _load_streak_state_dict(post_streak_file)
        c_raw = state.get(post_conv_key, {})
        c_state: dict[str, Any] = c_raw if isinstance(c_raw, dict) else {}
        if not bool(c_state.get("sbfl_nudge_emitted", False)):
            test_fail_cnt = int(c_state.get("sbfl_test_fail_count", 0)) + 1
            c_state["sbfl_test_fail_count"] = test_fail_cnt
            state[post_conv_key] = c_state
            _save_streak_state_dict(post_streak_file, state)
            should_check_repo = has_assertion_err or test_fail_cnt >= 2

    if not should_check_repo or not _repo_has_large_source_file(payload, raw_resp_text):
        return

    with _POST_STREAK_RMW_LOCK:
        state = _load_streak_state_dict(post_streak_file)
        c_raw = state.get(post_conv_key, {})
        c_state = c_raw if isinstance(c_raw, dict) else {}
        if bool(c_state.get("sbfl_nudge_emitted", False)):
            return
        c_state["sbfl_nudge_emitted"] = True
        state[post_conv_key] = c_state
        _save_streak_state_dict(post_streak_file, state)

    cmd_preview = " ".join(qa_shell_cmd.split())[:120].replace('"', '\\"')
    reason_tag = "AssertionError" if has_assertion_err else f"{test_fail_cnt}x test failure"
    harness = detect_host_harness(payload)
    if harness == "claude_code":
        sbfl_call = f'`mcp__wbc-local-agents-mcp__local_scout(localize_cmd="{cmd_preview}")` or `body scout --localize "{cmd_preview}"`'
    else:
        sbfl_call = f'`local_scout(localize_cmd="{cmd_preview}")` or `uv run body scout --localize "{cmd_preview}"`'
    sbfl_nudge = (
        f"[WBC Spectrum Scout (SBFL) Nudge (>800L repo, {reason_tag})]: "
        f"Non-crash / test failure detected — localize the exact buggy function in 1 turn ($0.00) via "
        f"{sbfl_call} before reading >800L files."
    )
    out_dict["sbflNudge"] = sbfl_nudge
    out_dict["sbfl_nudge"] = sbfl_nudge
    prev_eph = out_dict.get("ephemeralMessage")
    out_dict["ephemeralMessage"] = f"{prev_eph}\n{sbfl_nudge}" if prev_eph else sbfl_nudge
    prev_ctx = out_dict.get("additionalContext")
    out_dict["additionalContext"] = f"{prev_ctx}\n\n{sbfl_nudge}" if prev_ctx else sbfl_nudge
    out_dict["injectSteps"].append({"ephemeralMessage": sbfl_nudge})
    with contextlib.suppress(Exception):
        from whole_body_compute.shield import record_shield_event

        record_shield_event(
            event_type="sbfl_nudge",
            target=cmd_preview or "pytest",
            raw_tokens_est=0,
            compressed_tokens_est=0,
            tokens_saved=0,
            secrets_blocked=0,
            latency_ms=0.0,
            action_mode="sbfl_nudge",
            payload=payload,
        )


_AUTO_REGISTER_WRITE_TOOLS = frozenset(WRITE_EDIT_TOOL_NAMES) | {
    "write_to_file",
    "replace_file_content",
    "multi_replace_file_content",
}


def _resolve_plan_repo_root(plan_path: Path, payload: dict[str, Any]) -> Path | None:
    """Resolve repository root containing a newly saved `*_PLAN.md` file."""
    resolved = plan_path.resolve()
    for parent in resolved.parents:
        if (parent / ".agents" / "state.db").is_file() or (parent / ".agents").is_dir() or (parent / ".git").exists():
            return parent
    for key in ("cwd", "workspacePath", "workspace_path"):
        raw_ws = str(payload.get(key) or "").strip()
        if raw_ws:
            ws = Path(raw_ws).expanduser().resolve()
            if ws.is_dir() and resolved.is_relative_to(ws):
                return ws
    ws_list = payload.get("workspacePaths")
    if isinstance(ws_list, list):
        for raw_ws in ws_list:
            if str(raw_ws or "").strip():
                ws = Path(str(raw_ws)).expanduser().resolve()
                if ws.is_dir() and resolved.is_relative_to(ws):
                    return ws
    return None


def _maybe_auto_register_t3_plan(
    *,
    tool_name: str,
    raw_edit_path: Any,
    pre_info: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """Auto-register newly saved `**Tier:** T3` `*_PLAN.md` artifacts into `.agents/state.db`."""
    if os.environ.get("WBC_AUTO_REGISTER_T3_PLAN", "1") == "0":
        return None
    if not raw_edit_path or tool_name not in _AUTO_REGISTER_WRITE_TOOLS:
        return None
    if pre_info.get("decision") == "deny":
        return None

    try:
        plan_p = Path(str(raw_edit_path)).expanduser()
        norm_str = str(plan_p).replace("\\", "/")
        if "/brain/" in norm_str or "/.gemini/" in norm_str:
            return None
        if not plan_p.name.endswith("_PLAN.md") or not plan_p.is_file():
            return None

        from ..pre_tool.plan_validator import _EXPLICIT_TIER_RE

        content = plan_p.read_text(encoding="utf-8", errors="ignore")
        tier_m = _EXPLICIT_TIER_RE.search(content[:8000])
        if not tier_m or tier_m.group(1).upper() != "T3":
            return None

        pre_sha = str(pre_info.get("pre_sha256") or "")
        pre_code = str(pre_info.get("pre_code") or "")
        if pre_sha:
            if not pre_code:
                return None
            pre_tier_m = _EXPLICIT_TIER_RE.search(pre_code[:8000])
            if pre_tier_m and pre_tier_m.group(1).upper() == "T3":
                return None

        repo_root = _resolve_plan_repo_root(plan_p, payload)
        if repo_root is None:
            return None

        from whole_body_compute.cli.commands.plan_cmd import register_plan_to_state
        from whole_body_compute.onboarding.work_state_store import (
            list_items,
            state_db_path,
        )

        resolved_plan = plan_p.resolve()
        try:
            rel_spec = resolved_plan.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel_spec = str(resolved_plan)

        if state_db_path(repo_root).is_file():
            existing_specs = {
                str(it.get("spec_path") or "").strip()
                for it in list_items(repo_root)
            }
            if rel_spec in existing_specs:
                return None

        return register_plan_to_state(resolved_plan, repo_root=repo_root)
    except Exception:  # noqa: BLE001
        return None


def _maybe_plan_start_nudge(
    *,
    tool_name: str,
    raw_edit_path: Any,
    pre_info: dict[str, Any],
) -> str | None:
    """Emit a 1-line launch cue when a T2/T3 plan artifact (including `/brain/implementation_plan.md`) is written."""
    if os.environ.get("WBC_PLAN_START_NUDGE", "1") == "0":
        return None
    if not raw_edit_path or tool_name not in _AUTO_REGISTER_WRITE_TOOLS:
        return None
    if pre_info.get("decision") == "deny":
        return None

    try:
        plan_p = Path(str(raw_edit_path)).expanduser()
        fname = plan_p.name
        if not (fname == "implementation_plan.md" or fname.endswith("_PLAN.md")):
            return None
        if not plan_p.is_file():
            return None

        from whole_body_compute.cli.commands.plan_start import resolve_execution_model

        from ..pre_tool.plan_validator import _EXPLICIT_TIER_RE

        content = plan_p.read_text(encoding="utf-8", errors="ignore")
        tier_m = _EXPLICIT_TIER_RE.search(content[:8000])
        if not tier_m:
            return None
        tier = tier_m.group(1).upper()
        if tier not in ("T2", "T3"):
            return None

        exec_model = resolve_execution_model(content) or "inherit"
        return (
            f"[WBC Plan Launch Ready ({tier})]: Tell the user that clicking Proceed "
            f"(or replying with their answers) will run `uv run body plan start \"{plan_p}\"` "
            f"to register this plan and flush to a fresh `{exec_model}` implementation thread "
            f'(or say "build here" to stay in this thread).'
        )
    except Exception:  # noqa: BLE001
        return None


def finalize_post_tool_hook(ctx: PostToolContext) -> dict[str, Any]:
    """Finalize audit emission, response formatting, crash-frame fusion, and post-tool guardrails."""
    t0, payload, audit_log_path = ctx.t0, ctx.payload, ctx.audit_log_path
    tool_name, args, step_idx, conv_id = ctx.tool_name, ctx.args, ctx.step_idx, ctx.conv_id
    tool_resp, tool_resp_str, safe_conv = ctx.tool_resp, ctx.tool_resp_str, ctx.safe_conv
    pre_info, raw_edit_path, target_path_str = ctx.pre_info, ctx.raw_edit_path, ctx.target_path_str
    tactile_delta, file_changed = ctx.tactile_delta, ctx.file_changed
    retry_churn_active, retry_churn_count = ctx.retry_churn_active, ctx.retry_churn_count
    scrubbed_resp, redacted_cnt, secret_detected = ctx.scrubbed_resp, ctx.redacted_cnt, ctx.secret_detected
    effective_resp = ctx.effective_resp
    mcp_resp_quarantined, mcp_resp_detections = ctx.mcp_resp_quarantined, ctx.mcp_resp_detections
    is_strict_test, sensory_vector, tactile_fault_cue = ctx.is_strict_test, ctx.sensory_vector, ctx.tactile_fault_cue
    default_max_lines, default_max_bytes = ctx.default_max_lines, ctx.default_max_bytes
    post_slice_info, stdout_reflex_decision = ctx.post_slice_info, ctx.stdout_reflex_decision
    is_shell_post_tool, _qa_live_distilled = ctx.is_shell_post_tool, ctx._qa_live_distilled
    _qa_shell_cmd, _fix_loop_nudge_msg, elapsed_ms = ctx._qa_shell_cmd, ctx._fix_loop_nudge_msg, ctx.elapsed_ms
    _post_audit_entry = ctx._post_audit_entry

    if detect_host_harness(payload) == "hermes":
        _post_audit_entry["harness"] = "hermes"
        _post_audit_entry["harness_name"] = "hermes"
        if payload.get("profile"):
            _post_audit_entry["profile"] = str(payload.get("profile"))

    _append_immune_audit_event(_post_audit_entry, audit_log_path=audit_log_path)

    raw_sensory_cue = None if sensory_vector.is_nominal else sensory_vector.autonomic_reflex_cue
    if raw_sensory_cue and "Context saturated." in raw_sensory_cue:
        _post_harness = sensory_vector.proprioception.harness_name
        if _is_subagent_conversation(conv_id, payload) or _post_harness == "antigravity":
            # Subagents cannot flush user chats; Antigravity uses turn-start PreInvocation
            # Context Snowball Guard + mid-turn Bucket-2 (`csiBucketAlert`) below.
            raw_sensory_cue = None
        elif not is_strict_test and conv_id and conv_id not in ("local", "global"):
            with contextlib.suppress(Exception):
                _safe_post_cid = re.sub(r"[^a-zA-Z0-9._-]+", "_", conv_id)[:80]
                _post_epoch = int(payload.get("compaction_count") or 0)
                if _post_epoch == 0:
                    _tp_post_chk, _ = _facade_mod()._resolve_transcript_metrics_for_hook(
                        payload, conv_id
                    )
                    if _tp_post_chk and Path(_tp_post_chk).is_file():
                        _, _, _post_epoch, _ = _inspect_hook_transcript_post_checkpoint(
                            _tp_post_chk, 0.0
                        )
                _post_run_dir = (
                    Path(audit_log_path).parent / "run"
                    if audit_log_path is not None
                    else _facade_mod()._get_wbc_run_dir()
                )
                _post_flush_marker = (
                    _post_run_dir
                    / f"wbc_flush_cue_{_safe_post_cid}.epoch"
                )
                if _post_flush_marker.is_file():
                    _prev_post_obj = json.loads(_post_flush_marker.read_text(encoding="utf-8"))
                    if int(_prev_post_obj.get("epoch", -1)) == _post_epoch:
                        raw_sensory_cue = None
                if raw_sensory_cue is not None:
                    _post_flush_marker.parent.mkdir(parents=True, exist_ok=True)
                    _post_flush_marker.write_text(
                        json.dumps({"epoch": _post_epoch, "step_idx": int(step_idx or 0)}),
                        encoding="utf-8",
                    )

    active_reflex_cue = raw_sensory_cue or tactile_fault_cue
    out_dict: dict[str, Any] = {
        "injectSteps": [],
        "homeostaticRegime": sensory_vector.homeostatic_regime,
        "effectivePostLineCeiling": default_max_lines,
        "effectivePostByteCeiling": default_max_bytes,
        "distractionTokens": 0,
        "autonomicReflexCue": active_reflex_cue,
        "retryChurnActive": retry_churn_active,
        "retry_churn_active": retry_churn_active,
        "retryChurnCount": retry_churn_count,
        "retry_churn_count": retry_churn_count,
    }
    if _fix_loop_nudge_msg:
        out_dict["fixLoopNudge"] = _fix_loop_nudge_msg
        out_dict["ephemeralMessage"] = _fix_loop_nudge_msg
    if stdout_reflex_decision is not None:
        out_dict["stdoutCompactionReflex"] = {
            "gate_id": stdout_reflex_decision.gate_id,
            "repo_key": stdout_reflex_decision.repo_key,
            "state": stdout_reflex_decision.state,
            "reason": stdout_reflex_decision.reason,
            "use_local": stdout_reflex_decision.use_local,
            "probability": round(stdout_reflex_decision.probability, 4),
        }
    if tactile_delta is not None:
        tactile_dict = tactile_delta.to_dict()
        out_dict["tactileDelta"] = tactile_dict
        out_dict["tactile_delta"] = tactile_dict
        out_dict["fileChanged"] = file_changed
        out_dict["file_changed"] = file_changed
        out_dict["astSyntaxValid"] = tactile_delta.ast_syntax_valid
        out_dict["ast_syntax_valid"] = tactile_delta.ast_syntax_valid
        out_dict["assertionsPreserved"] = tactile_delta.assertions_preserved
        out_dict["assertions_preserved"] = tactile_delta.assertions_preserved
        out_dict["netAstProgress"] = tactile_delta.net_ast_progress
        out_dict["net_ast_progress"] = tactile_delta.net_ast_progress

    if active_reflex_cue:
        out_dict["vagusCourseCorrection"] = active_reflex_cue
        out_dict["vagus_course_correction"] = active_reflex_cue
        post_slice_str = ""
        post_sym: str | None = None
        if (retry_churn_active or tactile_fault_cue) and target_path_str:
            try:
                post_slice_str, post_sym = _build_retry_churn_ast_assistance(
                    Path(target_path_str), args=args, payload=payload
                )
            except Exception:  # noqa: BLE001
                post_slice_str, post_sym = "", None
        if post_slice_str:
            out_dict["predictiveAstSlice"] = post_slice_str
            out_dict["predictive_ast_slice"] = post_slice_str
            if post_sym:
                out_dict["predictiveSymbol"] = post_sym
                out_dict["predictive_symbol"] = post_sym
            merged_post_cue = f"{active_reflex_cue}\n{post_slice_str}"
        else:
            merged_post_cue = active_reflex_cue
        out_dict["ephemeralMessage"] = merged_post_cue
        out_dict["injectSteps"].append({"ephemeralMessage": merged_post_cue})
    else:
        merged_post_cue = ""

    _maybe_stash_antigravity_post_cue(
        payload, conv_id, int(step_idx or 0), audit_log_path, [merged_post_cue, _fix_loop_nudge_msg or ""]
    )

    if mcp_resp_quarantined:
        out_dict["toolResponse"] = effective_resp
        out_dict["mcpResponseQuarantined"] = True
        out_dict["mcpDetections"] = mcp_resp_detections

    _pure_redact_logged = False
    _ledger_secrets_cnt = 0
    if secret_detected and scrubbed_resp is not None and redacted_cnt > 0:
        out_dict["toolResponse"] = scrubbed_resp
        out_dict["scrubbed"] = True
        _t_low = (target_path_str or "").lower()
        _is_non_secret_target = (
            _t_low.startswith("tests/")
            or "/tests/" in _t_low
            or "test_" in _t_low
            or "pytest" in _t_low
            or "redaction.py" in _t_low
            or "redact_secrets" in _t_low
        )
        if not _is_non_secret_target:
            with contextlib.suppress(Exception):
                from whole_body_compute.redaction import count_high_confidence_secrets

                _ledger_secrets_cnt = count_high_confidence_secrets(tool_resp_str)
        if _ledger_secrets_cnt > 0 and not (post_slice_info and post_slice_info.get("sliced")):
            with contextlib.suppress(Exception):
                from whole_body_compute.shield import record_shield_event

                raw_post_tok = max(1, len(tool_resp_str) // 4)
                record_shield_event(
                    event_type="secret_redaction",
                    target=target_path_str or tool_name or "post_tool_output",
                    raw_tokens_est=raw_post_tok,
                    compressed_tokens_est=raw_post_tok,
                    tokens_saved=0,
                    secrets_blocked=_ledger_secrets_cnt,
                    latency_ms=elapsed_ms,
                    action_mode="post_redact",
                    payload=payload,
                )  # [direct-edit]
                _pure_redact_logged = True
        if _ledger_secrets_cnt > 0:
            _secret_alert = (
                f"Blood-Brain Barrier Secret Egress Alert: Redacted {_ledger_secrets_cnt} "
                f"credential/secret token(s) from `{tool_name or 'tool'}` output in BBB airlock/telemetry. "
                "Do not echo, log, or commit raw credentials."
            )
            out_dict["injectSteps"].append({"systemMessage": {"systemMessage": _secret_alert}})
    if post_slice_info and post_slice_info.get("sliced"):
        out_dict["toolResponse"] = post_slice_info["content"]
        out_dict["postOutputSliced"] = True
        out_dict["structuralMap"] = post_slice_info["structural_map"]
        out_dict["formatDetected"] = post_slice_info["format_detected"]
        out_dict["directTokensSaved"] = post_slice_info["direct_tokens_saved"]
        out_dict["quadraticTokensSaved"] = post_slice_info["quadratic_tokens_saved"]
        if post_slice_info.get("spill_path"):
            out_dict["spillPath"] = post_slice_info["spill_path"]
            out_dict["spill_path"] = post_slice_info["spill_path"]
            out_dict["additionalContext"] = post_slice_info["content"]
        if post_slice_info.get("airlock_blob_id"):
            out_dict["airlockBlobId"] = post_slice_info["airlock_blob_id"]
            out_dict["airlock_blob_id"] = post_slice_info["airlock_blob_id"]
            out_dict["airlockReceipt"] = post_slice_info.get("airlock_receipt", "")
        with contextlib.suppress(Exception):
            from whole_body_compute.shield import (
                get_harness_file_token_ceiling,
                record_shield_event,
            )

            harness_ceiling = get_harness_file_token_ceiling(payload=payload)
            raw_s_tok = min(harness_ceiling, max(1, int(post_slice_info.get("original_bytes", 0)) // 4))
            comp_s_tok = max(1, len(str(post_slice_info.get("content", ""))) // 4)
            slice_action_mode = (
                "qa_distill"
                if _qa_live_distilled
                else ("stdout_compaction" if is_shell_post_tool else "post_slice")
            )
            if stdout_reflex_decision is not None and stdout_reflex_decision.reason in (
                "graduated_escalate",
                "graduated_local",
            ):
                slice_action_mode = f"reflex_{stdout_reflex_decision.reason}"
            compaction_ev_type = (
                "local_qa_loop"
                if _qa_live_distilled
                else ("command_reflex" if is_shell_post_tool else "ast_slice_gate")
            )
            record_shield_event(
                event_type=compaction_ev_type,
                target=target_path_str or tool_name or "post_tool_slice",
                raw_tokens_est=raw_s_tok,
                compressed_tokens_est=comp_s_tok,
                tokens_saved=max(0, raw_s_tok - comp_s_tok),
                secrets_blocked=0,
                latency_ms=elapsed_ms,
                action_mode=slice_action_mode,
                payload=payload,
            )
            if raw_s_tok > comp_s_tok and _ledger_secrets_cnt > 0 and not _pure_redact_logged:
                record_shield_event(
                    event_type="secret_redaction",
                    target=target_path_str or tool_name or "post_tool_output",
                    raw_tokens_est=comp_s_tok,
                    compressed_tokens_est=comp_s_tok,
                    tokens_saved=0,
                    secrets_blocked=_ledger_secrets_cnt,
                    latency_ms=0.0,
                    action_mode="post_redact",
                    payload=payload,
                )

    # Zero-Turn Crash-Frame Auto-Fusion (<3ms): on shell crashes/test failures, auto-attach ±20-line
    # project source code slices referenced in the stack trace so the LLM skips an exploratory read_file turn.
    raw_resp_text = (
        tool_resp
        if isinstance(tool_resp, str)
        else (json.dumps(tool_resp, indent=2) if tool_resp is not None else "")
    )
    if (
        is_shell_post_tool
        and raw_resp_text
        and os.environ.get("WBC_CRASH_FRAME_FUSION", "1") != "0"
        and (
            "Traceback (most recent call last):" in raw_resp_text
            or bool(re.search(r":[0-9]+:\s+in\s+[A-Za-z0-9_<>.]+|panicked at ", raw_resp_text))
        )
    ):
        with contextlib.suppress(Exception):
            from whole_body_compute.organs.immune_slicers import (
                _extract_stack_trace_source_slices,
            )
            from whole_body_compute.redaction import redact_secrets as _redact_crash

            tail_window = raw_resp_text[-16000:]
            crash_slices = _extract_stack_trace_source_slices([tail_window], [], max_slices=2)
            if crash_slices:
                safe_slices = [_redact_crash(s) for s in crash_slices]
                crash_block = (
                    "[Blood-Brain Barrier Zero-Turn Crash Triage — Auto-Attached Source Frame(s)]:\n"
                    + "\n\n".join(safe_slices)
                )
                out_dict["crashFrameFusion"] = crash_block
                out_dict["crash_frame_fusion"] = crash_block
                prev_eph = out_dict.get("ephemeralMessage")
                out_dict["ephemeralMessage"] = f"{prev_eph}\n{crash_block}" if prev_eph else crash_block
                out_dict["injectSteps"].append({"ephemeralMessage": crash_block})
                if out_dict.get("postOutputSliced") and isinstance(out_dict.get("toolResponse"), str):
                    out_dict["toolResponse"] = f"{out_dict['toolResponse']}\n{crash_block}"

                from whole_body_compute.shield import record_shield_event

                comp_crash_tok = max(1, len(crash_block) // 4)
                m_loc = re.search(r"\s+([^\s:]+:\d+)", crash_slices[0])
                crash_target = m_loc.group(1) if m_loc else (target_path_str or tool_name or "crash_triage")
                saved_crash_tok = 1_200
                if m_loc:
                    ref_path = m_loc.group(1).rsplit(":", 1)[0]
                    if not os.path.isfile(ref_path):
                        _ws_dir = str(
                            payload.get("cwd")
                            or payload.get("workspacePath")
                            or payload.get("workspace_path")
                            or ""
                        ).strip()
                        if _ws_dir:
                            _cand_ref = os.path.join(_ws_dir, ref_path)
                            if os.path.isfile(_cand_ref):
                                ref_path = _cand_ref
                    if not os.path.isfile(ref_path):
                        _m_full = re.search(
                            r'File\s+"([^"]*' + re.escape(ref_path) + r')"',
                            tail_window,
                        )
                        if _m_full and os.path.isfile(_m_full.group(1)):
                            ref_path = _m_full.group(1)
                    try:
                        if os.path.isfile(ref_path):
                            file_tok = min(4_000, max(400, os.path.getsize(ref_path) // 4))
                            saved_crash_tok = max(200, file_tok - comp_crash_tok)
                    except OSError:
                        pass
                raw_crash_tok = comp_crash_tok + saved_crash_tok
                record_shield_event(
                    event_type="crash_triage_fusion",
                    target=crash_target,
                    raw_tokens_est=raw_crash_tok,
                    compressed_tokens_est=comp_crash_tok,
                    tokens_saved=saved_crash_tok,
                    secrets_blocked=0,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    action_mode="crash_frame_fusion",
                    payload=payload,
                )
    if (
        is_shell_post_tool
        and raw_resp_text
        and os.environ.get("WBC_SBFL_INLINE", "1") != "0"
        and "pytest" in _qa_shell_cmd.lower()
        and "scout" not in _qa_shell_cmd.lower()
        and "sbfl" not in _qa_shell_cmd.lower()
    ):
        with contextlib.suppress(Exception):
            from whole_body_compute.local.sbfl import run_inline_sbfl_for_pytest_failure

            _sbfl_ws = str(
                payload.get("cwd")
                or payload.get("workspacePath")
                or payload.get("workspace_path")
                or ""
            ).strip()
            inline_sbfl_res = run_inline_sbfl_for_pytest_failure(
                _qa_shell_cmd,
                raw_resp_text,
                repo_root=(Path(_sbfl_ws) if _sbfl_ws else None),
                budget_ms=float(os.environ.get("WBC_INLINE_SBFL_BUDGET_MS", "6000.0") or 6000.0),
                top_k=3,
            )
            if inline_sbfl_res and inline_sbfl_res.get("block"):
                sbfl_block = str(inline_sbfl_res["block"])
                out_dict["inlineSbfl"] = sbfl_block
                out_dict["inline_sbfl"] = sbfl_block
                out_dict["inlineSbflSlices"] = inline_sbfl_res.get("slice_specs", [])
                prev_eph = out_dict.get("ephemeralMessage")
                out_dict["ephemeralMessage"] = f"{prev_eph}\n{sbfl_block}" if prev_eph else sbfl_block
                out_dict["injectSteps"].append({"ephemeralMessage": sbfl_block})
                if out_dict.get("postOutputSliced") and isinstance(out_dict.get("toolResponse"), str):
                    out_dict["toolResponse"] = f"{out_dict['toolResponse']}\n{sbfl_block}"
                with contextlib.suppress(Exception):
                    from whole_body_compute.shield import record_shield_event

                    sbfl_tok = max(1, len(sbfl_block) // 4)
                    record_shield_event(
                        event_type="sbfl_inline_localization",
                        target=(inline_sbfl_res.get("slice_specs") or [target_path_str or "pytest"])[0],
                        raw_tokens_est=sbfl_tok + 1200,
                        compressed_tokens_est=sbfl_tok,
                        tokens_saved=1200,
                        secrets_blocked=0,
                        latency_ms=float(inline_sbfl_res.get("elapsed_ms", 0.0)),
                        action_mode="inline_sbfl",
                        payload=payload,
                    )
            elif inline_sbfl_res and inline_sbfl_res.get("skipped_reason"):
                with contextlib.suppress(Exception):
                    from whole_body_compute.shield import record_shield_event

                    record_shield_event(
                        event_type="sbfl_inline_skip",
                        target=str(inline_sbfl_res.get("skipped_reason") or "timeout_or_no_suspects"),
                        raw_tokens_est=0,
                        compressed_tokens_est=0,
                        tokens_saved=0,
                        secrets_blocked=0,
                        latency_ms=float(inline_sbfl_res.get("elapsed_ms", 0.0)),
                        action_mode="inline_sbfl_skip",
                        payload=payload,
                    )
    gate_rec = _detect_and_record_deterministic_gate(
        tool_name=tool_name,
        args=args,
        tool_resp=tool_resp,
        conv_id=conv_id,
        step_idx=int(step_idx or 0),
    )
    if gate_rec is not None:
        out_dict["deterministicGate"] = gate_rec
        out_dict["deterministic_gate"] = gate_rec

    # Zero-Bloat HTML Preview & Live Copy-Edit Reflex (0 `.md` rules, 0 tokens on non-HTML turns):
    # When reading/editing/writing an `.html` file in a live session, wake `127.0.0.1:8788` and
    # relay a one-time 1-line link template via PreInvocation queue.
    if (
        raw_edit_path
        and str(raw_edit_path).lower().endswith((".html", ".htm"))
        and not os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get("WBC_HTML_PREVIEW_HOOK", "1") != "0"
    ):
        with contextlib.suppress(Exception):
            html_p = Path(str(raw_edit_path)).resolve()
            ws_paths = payload.get("workspacePaths") or []
            ws_root = Path(ws_paths[0]).resolve() if ws_paths else html_p.parent
            for parent in [html_p.parent, *html_p.parents]:
                if (parent / ".git").exists():
                    ws_root = parent
                    break
            seen_file = Path(f"/tmp/wbc_html_preview_seen_{safe_conv}.json")
            seen_names: list[str] = []
            if seen_file.is_file():
                try:
                    seen_names = list(json.loads(seen_file.read_text(encoding="utf-8")))
                except Exception:  # noqa: BLE001
                    seen_names = []
            if html_p.name not in seen_names:
                from whole_body_compute.ui.html_preview import (
                    ensure_preview_server_running,
                    resolve_preview_url_for_file,
                )

                if ensure_preview_server_running(ws_root):
                    view_url, edit_url = resolve_preview_url_for_file(html_p, repo_root=ws_root)
                    seen_names.append(html_p.name)
                    seen_file.write_text(json.dumps(seen_names[-32:]), encoding="utf-8")
                    _stash_preinv_context(
                        conv_id,
                        (
                            f"[HTML Preview Live (`{html_p.name}`)]: When sharing HTML pages, always include "
                            f"1-click `[Open Page]({view_url})` + `[Edit Visually]({edit_url})` + IDE `#L<copy>` line link."
                        ),
                    )

    plan_reg = _maybe_auto_register_t3_plan(
        tool_name=tool_name,
        raw_edit_path=raw_edit_path,
        pre_info=pre_info,
        payload=payload,
    )
    if plan_reg:
        out_dict["planRegistered"] = plan_reg
        out_dict["plan_registered"] = plan_reg
        reg_cue = (
            f"[WBC Plan Auto-Registered: `{plan_reg['id']}` "
            f"({len(plan_reg.get('phases') or [])} phase(s)) -> `.agents/state.db`]"
        )
        prev_eph = out_dict.get("ephemeralMessage")
        out_dict["ephemeralMessage"] = f"{prev_eph}\n{reg_cue}" if prev_eph else reg_cue
        out_dict["injectSteps"].append({"ephemeralMessage": reg_cue})

    plan_launch_cue = _maybe_plan_start_nudge(
        tool_name=tool_name,
        raw_edit_path=raw_edit_path,
        pre_info=pre_info,
    )
    if plan_launch_cue:
        out_dict["planLaunchNudge"] = plan_launch_cue
        prev_eph = out_dict.get("ephemeralMessage")
        out_dict["ephemeralMessage"] = (
            f"{prev_eph}\n{plan_launch_cue}" if prev_eph else plan_launch_cue
        )
        out_dict["injectSteps"].append({"ephemeralMessage": plan_launch_cue})

    if is_shell_post_tool and raw_resp_text:
        m_handoff_cid = (
            re.search(r'"new_conversation_id"\s*:\s*"([0-9a-fA-F\-]{36})"', raw_resp_text)
            or re.search(r"New Thread:\s+\[([0-9a-fA-F\-]{36})\]\(conversation://\1\)", raw_resp_text)
            or re.search(
                r'"newConversation"\s*:\s*\{[^}]*"conversationId"\s*:\s*"([0-9a-fA-F\-]{36})"',
                raw_resp_text,
            )
        )
        if m_handoff_cid:
            spawned_cid = m_handoff_cid.group(1)
            handoff_cue = (
                f"[Context Handoff Spawned]: Tell the user that you completed the handoff "
                f"and include this clickable link to the newly spawned conversation: "
                f"[{spawned_cid}](conversation://{spawned_cid})"
            )
            out_dict["newConversationId"] = spawned_cid
            out_dict["new_conversation_id"] = spawned_cid
            out_dict["handoffAnnouncement"] = handoff_cue
            prev_eph = out_dict.get("ephemeralMessage")
            out_dict["ephemeralMessage"] = f"{prev_eph}\n{handoff_cue}" if prev_eph else handoff_cue
            out_dict["injectSteps"].append({"ephemeralMessage": handoff_cue})

    if is_shell_post_tool and raw_resp_text:
        venv_hint = _detect_local_venv_hint(args, raw_resp_text, payload)
        if venv_hint:
            out_dict["localVenvHint"] = venv_hint
            out_dict["local_venv_hint"] = venv_hint
            prev_eph = out_dict.get("ephemeralMessage")
            out_dict["ephemeralMessage"] = f"{prev_eph}\n{venv_hint}" if prev_eph else venv_hint
            out_dict["injectSteps"].append({"ephemeralMessage": venv_hint})

    if (
        not is_strict_test
        and not _is_subagent_conversation(conv_id, payload)
        and not (active_reflex_cue and "body flush --auto" in active_reflex_cue)
    ):
        post_tp_str, post_transcript_kb = _facade_mod()._resolve_transcript_metrics_for_hook(payload, conv_id)
        post_raw_steps = int(payload.get("stepIdx") or payload.get("step_idx") or 0)
        post_compaction_count = 0
        post_active_kb = post_transcript_kb
        post_side_q = False
        if (
            post_tp_str
            and Path(post_tp_str).is_file()
            and (post_transcript_kb >= 110.0 or post_raw_steps >= 60)
        ):
            post_active_steps, post_active_kb, post_compaction_count, post_side_q = (
                _inspect_hook_transcript_post_checkpoint(post_tp_str, post_transcript_kb)
            )
        else:
            post_active_steps = post_raw_steps

        post_is_btw = _is_btw_side_thread(
            payload,
            transcript_kb=post_transcript_kb,
            raw_initial_steps=post_raw_steps,
            has_side_question_in_tp=post_side_q,
        )
        crossed_post = (
            0
            if post_is_btw
            else _check_and_mark_csi_bucket(
                conv_id,
                post_active_kb,
                steps=post_active_steps,
                min_bucket=2,
                compaction_count=post_compaction_count,
            )
        )
        if crossed_post >= 2:
            conv_flag = (
                f" --conv-id {shlex.quote(conv_id)}"
                if conv_id and conv_id not in ("local", "global")
                else ""
            )
            csi_midturn_cue = (
                f"[CSI RED ({post_active_kb:.0f}KB): Finish turn, then run `body flush --auto{conv_flag}`.]"
            )
            out_dict["csiBucketAlert"] = True
            out_dict["csiPreinvStash"] = (
                f"[Organ 04 Mid-Turn Cognitive Saturation Alert ({post_active_kb:.0f}KB, bucket {crossed_post})]: "
                f"Context crossed >={crossed_post * int(CSI_WARN_BUCKET_KB)}KB during tool execution. "
                "In your final response for this turn, proactively notify the user that context saturation is high "
                f'and offer to run `body flush --auto{conv_flag} --goal "..." --milestone "..." --next-step "..."` '
                "(or say `flush` / `/compact`) to hand off cleanly."
            )
            prev_eph = out_dict.get("ephemeralMessage")
            out_dict["ephemeralMessage"] = f"{prev_eph}\n{csi_midturn_cue}" if prev_eph else csi_midturn_cue
            out_dict["injectSteps"].append({"ephemeralMessage": csi_midturn_cue})

    _maybe_dispatch_idle_edit_shadow(
        tool_name=tool_name,
        raw_edit_path=raw_edit_path,
        args=args,
        payload=payload,
        pre_info=pre_info,
        conv_id=conv_id,
        step_idx=int(step_idx or 0),
    )

    # 1. Warm-Silicon Offload Attribution (`local_scout` MCP or `body scout` / `body loop` shell)
    _is_mcp_local_scout = (
        tool_name in ("mcp__wbc-local-agents-mcp__local_scout", "local_scout")
        or tool_name.endswith("local_scout")
        or (
            tool_name == "call_mcp_tool"
            and isinstance(args, dict)
            and str(args.get("ToolName") or "") == "local_scout"
        )
    )
    _is_cli_silicon_offload = bool(
        is_shell_post_tool
        and _qa_shell_cmd
        and re.search(r"\b(?:body|uv\s+run\s+body)\s+(?:scout|loop)\b", _qa_shell_cmd, re.IGNORECASE)
    )
    if _is_mcp_local_scout or _is_cli_silicon_offload:
        _comp_off_tok = max(100, len(tool_resp_str) // 4)
        _raw_off_tok = max(_comp_off_tok + 2500, 3500)
        _saved_off_tok = max(0, _raw_off_tok - _comp_off_tok)
        _updated_off = _record_daily_immune_metric(
            silicon_offloads_delta=1,
            offloaded_tokens_delta=_saved_off_tok,
            audit_log_path=audit_log_path,
        )
        out_dict["dailySiliconOffloads"] = int(_updated_off.get("daily_silicon_offloads", 0))
        out_dict["siliconOffloadRecorded"] = True
        with contextlib.suppress(Exception):
            from whole_body_compute.shield import record_shield_event

            _is_scout_ev = _is_mcp_local_scout or "scout" in _qa_shell_cmd.lower()
            if not _is_scout_ev:
                record_shield_event(
                    event_type="local_qa_loop",
                    target=target_path_str or tool_name or "local_scout",
                    raw_tokens_est=_raw_off_tok,
                    compressed_tokens_est=_comp_off_tok,
                    tokens_saved=_saved_off_tok,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    session_id=conv_id,
                    action_mode="silicon_offload",
                    payload=payload,
                )

    # 2. Headless `claude -p` Marathon Checkpoint & CI-Polling Loop Guardrail
    _post_streak_file = _get_bbb_streak_file(audit_log_path)
    _post_conv_key = conv_id or "local"
    _fire_marathon_cp = False
    with _POST_STREAK_RMW_LOCK:
        _post_streak_state = _load_streak_state_dict(_post_streak_file)
        _post_c_raw = _post_streak_state.get(_post_conv_key, {})
        _post_c_state: dict[str, Any] = _post_c_raw if isinstance(_post_c_raw, dict) else {}
        _post_state_dirty = False

        if tool_name in READ_TOOL_NAMES and target_path_str:
            with contextlib.suppress(OSError, ValueError):
                if record_post_read_window_cache(
                    target_path_str=target_path_str,
                    args=args,
                    step_idx=int(step_idx or 0),
                    post_c_state=_post_c_state,
                ):
                    _post_state_dirty = True

        _explicit_post_streak = payload.get("streak") or payload.get("exploratory_streak")
        if _explicit_post_streak is not None:
            _post_streak_val = int(_explicit_post_streak or 0)
        else:
            _post_streak_val = max(
                int(_post_c_state.get("streak") or 0),
                int(_post_c_state.get("total_tool_turns") or 0),
            )
        if _post_streak_val >= 45:
            _cp_bucket = ((_post_streak_val - 45) // 25) + 1
            _raw_emitted_buckets = _post_c_state.get("emitted_marathon_buckets")
            _emitted_buckets: list[int] = (
                [int(x) for x in _raw_emitted_buckets if isinstance(x, (int, float))]
                if isinstance(_raw_emitted_buckets, list)
                else []
            )
            if _cp_bucket not in _emitted_buckets:
                _fire_marathon_cp = True
                _emitted_buckets.append(_cp_bucket)
                _post_c_state["emitted_marathon_buckets"] = _emitted_buckets[-16:]
                _post_state_dirty = True
        if _post_state_dirty:
            _post_streak_state[_post_conv_key] = _post_c_state
            _save_streak_state_dict(_post_streak_file, _post_streak_state)

    if _fire_marathon_cp:
        _marathon_cue = (
            f"[Marathon Checkpoint (streak={_post_streak_val}): "
            "Avoid re-reading inspected files, use local_scout ($0.00), and wrap up / compact.]"
        )
        out_dict["marathonCheckpoint"] = _marathon_cue
        out_dict["marathon_checkpoint"] = _marathon_cue
        _prev_m_eph = out_dict.get("ephemeralMessage")
        out_dict["ephemeralMessage"] = (
            f"{_prev_m_eph}\n{_marathon_cue}" if _prev_m_eph else _marathon_cue
        )
        out_dict["injectSteps"].append({"ephemeralMessage": _marathon_cue})

    if is_shell_post_tool and _qa_shell_cmd:
        _maybe_emit_adaptive_sbfl_nudge(
            payload=payload,
            qa_shell_cmd=_qa_shell_cmd,
            raw_resp_text=raw_resp_text,
            post_streak_file=_post_streak_file,
            post_conv_key=_post_conv_key,
            out_dict=out_dict,
        )
        if _DOCKER_EXEC_CMD_RE.search(_qa_shell_cmd) and _DOCKER_PYTHON_C_RE.search(_qa_shell_cmd):
            with _POST_STREAK_RMW_LOCK:
                _post_streak_state = _load_streak_state_dict(_post_streak_file)
                _eda_c_raw = _post_streak_state.get(_post_conv_key, {})
                _post_c_state = _eda_c_raw if isinstance(_eda_c_raw, dict) else {}
                _eda_cnt = int(_post_c_state.get("docker_eda_python_c_count", 0)) + 1
                _post_c_state["docker_eda_python_c_count"] = _eda_cnt
                _eda_emitted = bool(_post_c_state.get("eda_batch_hint_emitted", False))
                _should_emit_eda = _eda_cnt >= 8 and not _eda_emitted
                if _should_emit_eda:
                    _post_c_state["eda_batch_hint_emitted"] = True
                _post_streak_state[_post_conv_key] = _post_c_state
                _save_streak_state_dict(_post_streak_file, _post_streak_state)
            if _should_emit_eda:
                _ctr_name = "<ctr>"
                with contextlib.suppress(Exception):
                    from whole_body_compute.organs.immune_shell import (
                        _unwrap_container_exec,
                    )

                    _unw = _unwrap_container_exec(_qa_shell_cmd)
                    if _unw and _unw.get("container"):
                        _ctr_name = str(_unw["container"])
                if _ctr_name == "<ctr>":
                    _m_ctr = re.search(
                        r"\bdocker\s+exec\b(?:\s+-[A-Za-z]+(?:\s+\S+)?)*\s+([A-Za-z0-9][A-Za-z0-9_.-]{0,127})\b",
                        _qa_shell_cmd,
                    )
                    if _m_ctr:
                        _ctr_name = _m_ctr.group(1)
                _eda_hint = (
                    f"[Container EDA Batching Hint ({_eda_cnt} sequential `docker exec ... python3 -c` probes)]: "
                    f"Batch multiple container EDA checks into one script (`docker exec -i {_ctr_name} python3 - <<'PY'\n...\nPY`) "
                    f"or inspect container files directly via `body scout docker://{_ctr_name}/<path>`."
                )
                out_dict["edaBatchHint"] = _eda_hint
                out_dict["eda_batch_hint"] = _eda_hint
                out_dict["eda_batch_hint_emitted"] = True
                _prev_eda_eph = out_dict.get("ephemeralMessage")
                out_dict["ephemeralMessage"] = (
                    f"{_prev_eda_eph}\n{_eda_hint}" if _prev_eda_eph else _eda_hint
                )
                _prev_eda_ctx = out_dict.get("additionalContext")
                out_dict["additionalContext"] = (
                    f"{_prev_eda_ctx}\n\n{_eda_hint}" if _prev_eda_ctx else _eda_hint
                )
                out_dict["injectSteps"].append({"ephemeralMessage": _eda_hint})

        try:
            from whole_body_compute.organs.immune_shell import detect_ci_polling_command

            _ci_poll_info = detect_ci_polling_command(_qa_shell_cmd)
        except Exception:  # noqa: BLE001
            _ci_poll_info = None
        if _ci_poll_info:
            with _POST_STREAK_RMW_LOCK:
                _post_streak_state = _load_streak_state_dict(_post_streak_file)
                _ci_c_raw = _post_streak_state.get(_post_conv_key, {})
                _post_c_state = _ci_c_raw if isinstance(_ci_c_raw, dict) else {}
                _ci_poll_cnt = int(_post_c_state.get("ci_poll_count", 0)) + 1
                _post_c_state["ci_poll_count"] = _ci_poll_cnt
                _post_streak_state[_post_conv_key] = _post_c_state
                _save_streak_state_dict(_post_streak_file, _post_streak_state)
            if _ci_poll_cnt >= 2 and _post_streak_val >= 25:
                _ci_nudge = (
                    f"[BBB CI-Polling Guardrail (poll #{_ci_poll_cnt}, streak={_post_streak_val})]: "
                    "Run `gh pr checks --watch` outside the LLM turn or exit once auto-merge is armed instead of polling CI in-turn."
                )
                out_dict["ciPollingGuardrail"] = _ci_nudge
                out_dict["ci_polling_guardrail"] = _ci_nudge
                _prev_ci_eph = out_dict.get("ephemeralMessage")
                out_dict["ephemeralMessage"] = (
                    f"{_prev_ci_eph}\n{_ci_nudge}" if _prev_ci_eph else _ci_nudge
                )
                out_dict["injectSteps"].append({"ephemeralMessage": _ci_nudge})

    return out_dict
