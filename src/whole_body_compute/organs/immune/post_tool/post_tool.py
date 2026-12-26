"""First half of `run_ide_post_tool_hook` and `PostToolContext` delegation."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_env,
    wbc_is_testing,
    wbc_str_env,
)
from whole_body_compute.organs.immune_shell import (
    DB_RESOURCE_WEB_BROWSER_TOOL_NAMES,
    READ_TOOL_NAMES,
    SEARCH_DIR_TOOL_NAMES,
    SUBAGENT_TOOL_NAMES,
)
from whole_body_compute.organs.immune_slicers import (
    _FAST_SECRET_RE,
    slice_post_tool_output_buffer,
)
from whole_body_compute.organs.proprioception import compute_sensory_vector

from ..airlock import _get_truncation_cascade_offenders
from ..state import (
    _PRE_STATE_MEM_CACHE,
    _PRE_STATE_MEM_CACHE_LOCK,
    WRITE_EDIT_TOOL_NAMES,
    _extract_post_shell_exit_code,
    _facade_mod,
    _is_legacy_strict_test,
    _scrub_audit_text,
    detect_host_harness,
)
from ..streak_state import _update_fix_loop_failure_streak
from ..tactile_churn import _reconcile_tactile_churn_on_post
from ..telemetry_db import (
    _extract_child_conv_ids_from_tool_resp,
    _fast_resolve_pending_memory_recalls,
    _record_subagent_lineage,
    _resolve_parent_conv_id,
)
from .compaction import (
    _compact_docker_scientific_table,
    _evaluate_stdout_compaction_reflex,
)
from .inject_finalize import finalize_post_tool_hook


@dataclass
class PostToolContext:
    """State bundle passed from `run_ide_post_tool_hook` to `finalize_post_tool_hook`."""

    t0: float
    payload: dict[str, Any]
    audit_log_path: Path | str | None
    tool_name: str
    args: dict[str, Any]
    step_idx: Any
    conv_id: str
    tool_resp: Any
    tool_resp_str: str
    safe_conv: str
    pre_info: dict[str, Any]
    raw_edit_path: Any | None
    target_path_str: str
    tactile_delta: Any
    retry_churn_active: bool
    retry_churn_count: int
    file_changed: bool
    scrubbed_resp: Any
    redacted_cnt: int
    secret_detected: bool
    effective_resp: Any
    mcp_resp_quarantined: bool
    mcp_resp_detections: list[dict[str, Any]]
    is_strict_test: bool
    sensory_vector: Any
    tactile_fault_cue: str | None
    default_max_lines: int
    default_max_bytes: int
    post_slice_info: dict[str, Any] | None
    stdout_reflex_decision: Any | None
    is_shell_post_tool: bool
    _qa_live_distilled: bool
    _qa_shell_cmd: str
    _fix_loop_nudge_msg: str | None
    elapsed_ms: float
    _post_audit_entry: dict[str, Any]


def _is_duplicate_post_hook(
    conv_id: str,
    tool_name: str,
    target_str: str,
    step_idx: Any = 0,
    streak: Any = "",
    tool_call_id: str = "",
    window_s: float = 0.25,
) -> bool:
    """Return True if an identical post-tool hook fired within `window_s` across processes."""
    if window_s <= 0:
        return False
    try:
        run_dir = _facade_mod()._get_wbc_run_dir()
    except Exception:  # noqa: BLE001
        run_dir = Path(tempfile.gettempdir())
    dedup_file = run_dir / "post_hook_dedup.json"
    now = time.time()
    cur_pid = os.getpid()
    target_hash = hashlib.sha256(target_str.encode("utf-8", "replace")).hexdigest()[:16]
    key = f"{conv_id}|{tool_name}|{target_hash}|{step_idx}|{streak}|{tool_call_id}|post"
    data: dict[str, dict[str, float | int]] = {}
    with contextlib.suppress(Exception):
        if dedup_file.is_file() and not dedup_file.is_symlink():
            raw = json.loads(dedup_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict) and isinstance(v.get("ts"), (int, float)):
                        ts_val = float(v["ts"])
                        if (now - ts_val) <= 2.0:
                            data[str(k)] = {"ts": ts_val, "pid": int(v.get("pid", 0))}
                    elif isinstance(v, (int, float)) and (now - float(v)) <= 2.0:
                        data[str(k)] = {"ts": float(v), "pid": 0}
    prev = data.get(key)
    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    force_dedup = os.environ.get("WBC_POST_HOOK_DEDUP", "").strip().lower() in ("1", "true", "yes")
    if prev is not None and 0.0 <= (now - float(prev["ts"])) <= window_s:
        prev_pid = int(prev.get("pid", 0))
        if (not in_pytest) or force_dedup or (prev_pid != cur_pid):
            return True
    data[key] = {"ts": now, "pid": cur_pid}
    with contextlib.suppress(Exception):
        run_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = run_dir / f"post_hook_dedup.{cur_pid}.{time.monotonic_ns()}.tmp"
        tmp_file.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp_file, dedup_file)
    return False


def run_ide_post_tool_hook(
    payload: dict[str, Any],
    audit_log_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Antigravity & Multi-Harness `PostToolUse` Hook Handler.
    Measures post-action tactile file delta, scans tool output for accidental secret leaks,
    auto-slices oversized outputs elastically across Green/Yellow/Red homeostatic regimes
    from browser DOM, search, SQL, and resource tools, and pairs with the `PreToolUse` record
    in `~/.whole_body_compute/immune_audit.jsonl`.
    """
    t0 = time.perf_counter()
    if isinstance(payload, dict) and detect_host_harness(payload) == "hermes" and "harness" not in payload:
        payload = {**payload, "harness": "hermes"}
    if (
        not payload.get("toolCall")
        and not payload.get("tool_name")
        and not payload.get("tool")
        and ("invocationNum" in payload or "initialNumSteps" in payload)
    ):
        return _facade_mod().run_ide_pre_invocation_hook(payload, audit_log_path=audit_log_path)
    tool_call = payload.get("toolCall") or {}
    tool_name = str(
        tool_call.get("name") or payload.get("tool") or payload.get("tool_name") or ""
    ).strip()
    args = (
        tool_call.get("args")
        or tool_call.get("arguments")
        or tool_call.get("input")
        or payload.get("tool_input")
        or payload.get("arguments")
        or payload.get("args")
        or {}
    )
    step_idx = payload.get("stepIdx", payload.get("step_idx", 0))
    conv_id = str(
        payload.get("conversationId")
        or payload.get("conversation_id")
        or payload.get("session_id")
        or payload.get("sessionId")
        or payload.get("composerId")
        or payload.get("cascadeId")
        or payload.get("cascade_id")
        or "local"
    )
    raw_edit_path = (
        args.get("Path")
        or args.get("file_path")
        or args.get("notebook_path")
        or args.get("path")
        or args.get("TargetFile")
        or args.get("target_file")
    )
    dedup_target_str = _scrub_audit_text(
        str(
            raw_edit_path
            or args.get("CommandLine")
            or args.get("command")
            or args.get("cmd")
            or ""
        )
    )[:140]
    dedup_tool_call_id = str(
        payload.get("tool_use_id") or payload.get("toolCallId") or tool_call.get("id") or ""
    )
    if _is_duplicate_post_hook(
        conv_id,
        tool_name,
        dedup_target_str,
        step_idx=step_idx,
        streak=payload.get("streak", ""),
        tool_call_id=dedup_tool_call_id,
    ):
        return {
            "injectSteps": [],
            "distractionTokens": 0,
            "autonomicReflexCue": None,
            "retryChurnActive": False,
            "retry_churn_active": False,
            "retryChurnCount": 0,
            "retry_churn_count": 0,
            "postHookDedup": True,
        }
    tool_resp = None
    for resp_key in ("toolResponse", "tool_response", "toolResult", "tool_result", "output", "result", "response"):
        if resp_key in payload and payload.get(resp_key) is not None:
            tool_resp = payload.get(resp_key)
            break
    if tool_resp is None and isinstance(tool_call, dict):
        for resp_key in ("output", "result", "response", "toolResponse"):
            if resp_key in tool_call and tool_call.get(resp_key) is not None:
                tool_resp = tool_call.get(resp_key)
                break
    tool_resp_str = json.dumps(tool_resp or "")
    safe_conv = re.sub(r"[^A-Za-z0-9_\-]", "_", conv_id)[:64]

    with _PRE_STATE_MEM_CACHE_LOCK:
        pre_info: dict[str, Any] = _PRE_STATE_MEM_CACHE.pop((safe_conv, step_idx), None) or {}
    pre_state_file = _facade_mod()._get_wbc_run_dir() / f"voicefi_immune_pre_{safe_conv}_{step_idx}.json"
    with contextlib.suppress(Exception):
        if not pre_state_file.is_symlink() and pre_state_file.is_file():
            if not pre_info:
                pre_info = json.loads(pre_state_file.read_text(encoding="utf-8"))
            pre_state_file.unlink(missing_ok=True)

    if raw_edit_path and tool_name.lower() in ("read_file", "view_file", "read"):
        try:
            from whole_body_compute.organs.customer_reflex import (
                mark_customer_card_read,
            )

            mark_customer_card_read(conv_id, str(raw_edit_path))
        except (OSError, ImportError, ValueError):
            pass
    target_path_str = _scrub_audit_text(
        str(
            raw_edit_path
            or args.get("CommandLine")
            or args.get("command")
            or args.get("cmd")
            or pre_info.get("target")
            or ""
        )
    )[:140]
    tactile_delta, retry_churn_active, retry_churn_count = _reconcile_tactile_churn_on_post(
        conv_id=conv_id,
        tool_name=tool_name,
        target_path_str=str(raw_edit_path) if raw_edit_path else target_path_str,
        pre_info=pre_info,
        audit_log_path=audit_log_path,
        payload=payload,
    )
    post_sha256 = tactile_delta.post_sha256 if tactile_delta else ""
    file_changed = bool(tactile_delta.file_changed) if tactile_delta else False
    if tool_name in SUBAGENT_TOOL_NAMES and conv_id not in ("local", "global", "default", ""):
        child_cids = _extract_child_conv_ids_from_tool_resp(tool_resp)
        if child_cids:
            _sub_type = str(args.get("TypeName") or args.get("typeName") or "").strip() if isinstance(args, dict) else ""
            _record_subagent_lineage(conv_id, child_cids, audit_log_path=audit_log_path, subagent_type=_sub_type or None)
    if (
        file_changed
        and raw_edit_path
        and tool_name in WRITE_EDIT_TOOL_NAMES
        and conv_id not in ("local", "global", "")
    ):
        with contextlib.suppress(Exception):
            from ..stop_truth_gate import record_stop_truth_edit

            record_stop_truth_edit(conv_id, str(raw_edit_path))
        with contextlib.suppress(Exception):
            edit_p = Path(str(raw_edit_path)).expanduser()
            edit_str = str(edit_p).replace("\\", "/")
            if "/brain/" not in edit_str and "/.gemini/" not in edit_str and edit_p.exists():
                from whole_body_compute.local.git_fastpath import (
                    record_file_touch,
                    resolve_repo_root,
                )

                repo_rt = resolve_repo_root(edit_p.parent)
                if (repo_rt / ".git").exists() and edit_p.resolve().is_relative_to(repo_rt.resolve()):
                    parent_cid = _resolve_parent_conv_id(
                        conv_id, payload=payload, audit_log_path=audit_log_path
                    )
                    record_file_touch(
                        str(edit_p),
                        session_id=conv_id,
                        repo_root=repo_rt,
                        parent_session_id=parent_cid,
                    )

    from whole_body_compute.redaction import count_new_redactions, redact_secrets

    scrubbed_resp = None
    redacted_cnt = 0
    secret_detected = bool(_FAST_SECRET_RE.search(tool_resp_str))
    may_have_secret = secret_detected or (
        len(tool_resp_str) >= 16
        and (
            ":" in tool_resp_str
            or "=" in tool_resp_str
            or "-----" in tool_resp_str
            or " is " in tool_resp_str.lower()
            or bool(re.search(r"[A-Za-z0-9+/_\-.]{14,}", tool_resp_str))
        )
    )

    if isinstance(tool_resp, str):
        if may_have_secret:
            scrubbed_resp = redact_secrets(tool_resp)
            if scrubbed_resp != tool_resp:
                redacted_cnt = count_new_redactions(tool_resp, scrubbed_resp)
                secret_detected = redacted_cnt > 0
            if not secret_detected:
                scrubbed_resp = None
    elif isinstance(tool_resp, (dict, list)):
        if may_have_secret:
            from whole_body_compute.redaction import (
                _NON_CREDENTIAL_KEY_RE,
                _SECRET_KEYWORD,
                REDACTION_PLACEHOLDER,
            )

            _kw_key_re = lazy_compile(rf"(?i)^{_SECRET_KEYWORD}$|{_SECRET_KEYWORD}")

            def _redact_obj(obj: Any) -> tuple[Any, int]:
                if isinstance(obj, str):
                    sc = redact_secrets(obj)
                    return sc, count_new_redactions(obj, sc)
                if isinstance(obj, list):
                    out_list = []
                    tot = 0
                    for item in obj:
                        new_item, cnt = _redact_obj(item)
                        out_list.append(new_item)
                        tot += cnt
                    return out_list, tot
                if isinstance(obj, dict):
                    out_dict: dict[str, Any] = {}
                    tot = 0
                    for dk, dv in obj.items():
                        dk_str = str(dk)
                        if (
                            isinstance(dv, str)
                            and len(dv.strip()) >= 6
                            and _kw_key_re.search(dk_str)
                            and not _NON_CREDENTIAL_KEY_RE.match(dk_str)
                            and dv.strip().lower() not in ("true", "false", "null", "none", "yes", "no")
                        ):
                            out_dict[dk] = REDACTION_PLACEHOLDER
                            tot += 1
                        else:
                            new_v, cnt = _redact_obj(dv)
                            out_dict[dk] = new_v
                            tot += cnt
                    return out_dict, tot
                return obj, 0

            if secret_detected or redact_secrets(tool_resp_str) != tool_resp_str:
                scrubbed_obj, redacted_cnt = _redact_obj(tool_resp)
                secret_detected = redacted_cnt > 0
                if secret_detected:
                    scrubbed_resp = scrubbed_obj
    elif tool_resp is not None:
        raw_str = str(tool_resp)
        if may_have_secret:
            scrubbed_resp = redact_secrets(raw_str)
            if scrubbed_resp != raw_str:
                redacted_cnt = count_new_redactions(raw_str, scrubbed_resp)
                secret_detected = redacted_cnt > 0
            if not secret_detected:
                scrubbed_resp = None

    effective_resp = scrubbed_resp if (secret_detected and scrubbed_resp is not None) else tool_resp
    mcp_resp_quarantined = False
    mcp_resp_detections: list[dict[str, Any]] = []
    if (
        effective_resp is not None
        and (tool_name == "call_mcp_tool" or tool_name.startswith(("mcp__", "mcp_")))
    ):
        from whole_body_compute.organs.immune_mcp import sanitize_mcp_tool_response

        mcp_srv = str(args.get("ServerName") or "") if isinstance(args, dict) else ""
        mcp_t = str(args.get("ToolName") or tool_name) if isinstance(args, dict) else tool_name
        mcp_post = sanitize_mcp_tool_response(
            mcp_t,
            effective_resp,
            server_name=mcp_srv,
            wrap_untrusted_tags=True,
            record_antigen=False,
        )
        if mcp_post.get("poisoned"):
            mcp_resp_quarantined = True
            mcp_resp_detections = list(mcp_post.get("detections") or [])
            effective_resp = mcp_post.get("sanitized_response")
            scrubbed_resp = effective_resp
    is_strict_test = _is_legacy_strict_test(payload)
    truncation_offenders = _get_truncation_cascade_offenders() if (
        is_strict_test
        or wbc_env("WBC_TRUNCATION_OFFENDERS_JSON")
        or payload.get("truncation_cascade_active")
    ) else {}
    sv_post_step_idx: int | None = None if ("stepIdx" in payload and "step_idx" not in payload) else int(step_idx or 0)
    sensory_vector = compute_sensory_vector(
        payload=payload,
        tool_name=tool_name,
        args=args,
        step_idx=sv_post_step_idx,
        truncation_offenders=truncation_offenders,
        retry_churn_active=retry_churn_active,
        retry_churn_count=retry_churn_count,
    )
    insp_meta = pre_info.get("inspection_reflex")
    if not isinstance(insp_meta, dict):
        _post_cmd_raw = str(args.get("CommandLine") or args.get("command") or args.get("cmd") or "").strip()
        if _post_cmd_raw:
            try:
                _insp_key = hashlib.sha256(_post_cmd_raw.encode("utf-8", errors="ignore")).hexdigest()[:16]
                _insp_file = _facade_mod()._get_wbc_run_dir() / f"wbc_insp_reflex_{safe_conv}_{_insp_key}.json"
                if not _insp_file.is_symlink() and _insp_file.is_file():
                    insp_meta = json.loads(_insp_file.read_text(encoding="utf-8"))
                    _insp_file.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                insp_meta = None
    if isinstance(insp_meta, dict) and wbc_bool_env("WBC_MEASURE_REFLEX_ACTUALS", default=True):
        try:
            from whole_body_compute.organs.command_reflex_measure import (
                measure_and_record_actual_savings,
                should_measure_actual_savings,
                spawn_background_actuals_measurement,
            )

            _orig_cmd = str(insp_meta.get("original_command") or "")
            _rew_cmd = str(insp_meta.get("rewritten_command") or "")
            _insp_target = str(insp_meta.get("target") or target_path_str)
            if should_measure_actual_savings(
                original_command=_orig_cmd,
                rewritten_command=_rew_cmd,
                target=_insp_target,
                tool_resp=tool_resp,
            ):
                _measure_job: dict[str, Any] = {
                    "original_command": _orig_cmd,
                    "rewritten_command": _rew_cmd,
                    "target": _insp_target,
                    "cwd": str(insp_meta.get("cwd") or ""),
                    "bot_name": str(getattr(sensory_vector, "harness_name", "") or "antigravity"),
                    "conversation_id": conv_id,
                    "step_idx": int(step_idx or 0),
                    "tool": tool_name or "run_command",
                    "audit_log_path": str(audit_log_path) if audit_log_path else "",
                    "db_path": wbc_str_env("WBC_SHIELD_DB_PATH", strip=False),
                    "action_mode": str(insp_meta.get("action_mode") or "pretool_inspection_fastpath"),
                }
                if wbc_bool_env("WBC_MEASURE_REFLEX_ACTUALS_SYNC"):
                    measure_and_record_actual_savings(_measure_job)
                elif not wbc_is_testing():
                    spawn_background_actuals_measurement(_measure_job)
        except Exception:  # noqa: BLE001, S110
            pass
    tactile_fault_cue: str | None = None
    if tactile_delta is not None:
        if not tactile_delta.ast_syntax_valid:
            tactile_fault_cue = (
                "[⚠️ Vagus Tactile Fault: Post-edit AST SyntaxError detected. Repair syntax immediately.]"
            )
            _fast_resolve_pending_memory_recalls(passed=False, target_file=target_path_str, conv_id=conv_id)
        else:
            if tactile_delta.net_ast_progress:
                _fast_resolve_pending_memory_recalls(passed=True, target_file=target_path_str, conv_id=conv_id)
            if not tactile_delta.assertions_preserved:
                tactile_fault_cue = (
                    "[⚠️ Vagus Tactile Fault: Post-edit test assertion regression detected. Restore assertions.]"
                )

    default_max_lines = 250 if is_strict_test else sensory_vector.effective_post_line_ceiling
    default_max_bytes = 8000 if is_strict_test else sensory_vector.effective_post_byte_ceiling
    post_slice_info: dict[str, Any] | None = None
    stdout_reflex_decision: Any | None = None
    is_shell_post_tool = tool_name in ("run_command", "Bash", "execute_command", "developer__shell") or (
        tool_name.lower() in ("bash", "sh", "zsh")
    )
    _bound_keys = (
        "StartLine", "EndLine", "start_line", "end_line",
        "start_line_one_indexed", "end_line_one_indexed_inclusive",
        "offset", "limit", "view_range",
    )
    is_unbounded_read_post = bool(
        tool_name in READ_TOOL_NAMES
        and not pre_info.get("read_auto_sliced")
        and not pre_info.get("bounded_slice_read")
        and not any(args.get(_bk) is not None for _bk in _bound_keys)
    )
    auto_slice_tools = set(SEARCH_DIR_TOOL_NAMES + DB_RESOURCE_WEB_BROWSER_TOOL_NAMES) | {
        "call_mcp_tool", "take_snapshot", "browser_snapshot",
        "run_command", "Bash", "execute_command", "developer__shell",
    }
    should_slice_post = (
        wbc_bool_env("WBC_POST_OUTPUT_SLICE", default=True)
        and bool(
            payload.get("slicePostOutput")
            or payload.get("slice_post_output")
            or wbc_bool_env("WBC_POST_OUTPUT_SLICE")
            or tool_name in auto_slice_tools
            or is_shell_post_tool
            or is_unbounded_read_post
            or pre_info.get("read_dedup_hit")
            or pre_info.get("read_diff_receipt")
            or any(
                k in tool_name.lower()
                for k in ("snapshot", "execute_sql", "query_database", "read_resource", "list_resources", "webfetch", "fetch_web")
            )
        )
    )
    _qa_live_distilled = False
    _qa_shell_cmd = ""
    if is_shell_post_tool:
        _qa_shell_cmd = str(
            args.get("CommandLine") or args.get("command") or args.get("cmd") or pre_info.get("target") or ""
        ).strip()
    if effective_resp is not None and should_slice_post:
        shell_cmd_str = ""
        is_noisy_cli_cmd = False
        is_pytest_cmd = False
        if is_shell_post_tool:
            shell_cmd_str = _qa_shell_cmd
            if shell_cmd_str:
                from whole_body_compute.organs.command_reflex import (
                    normalize_command_prefix,
                )

                for _seg in re.split(r"\s*(?:&&|\|\||;|\|)\s*", shell_cmd_str):
                    _seg_raw = _seg.strip()
                    if not _seg_raw:
                        continue
                    _seg_uv = bool(re.search(r"(?:^|\s)(?:[^\s/]+/)*uv\s+run\b", _seg_raw))
                    _norm_seg = normalize_command_prefix(_seg_raw)
                    _cmd_toks = _norm_seg.split()
                    if not _cmd_toks:
                        continue
                    _c0 = Path(_cmd_toks[0]).name.lower()
                    _c1 = _cmd_toks[1].lower() if len(_cmd_toks) > 1 else ""
                    _is_py_inline = _c0.startswith("python") and any(
                        t in ("-c", "-") or (t.startswith("-") and not t.startswith("--") and "c" in t[1:])
                        for t in _cmd_toks[1:4]
                    )
                    if _c0 == "pytest":
                        is_pytest_cmd = True
                    elif (
                        _c0 in ("rg", "grep", "egrep", "fgrep", "ls", "find", "ruff", "adb")
                        or (_c0 == "git" and _c1 in ("diff", "status", "show", "log", "grep"))
                        or _is_py_inline
                        or _seg_uv
                    ):
                        is_noisy_cli_cmd = True
        # Noisy CLI commands (`rg`, `grep`, `git diff/status/show/log/grep`, `ls`, `ruff`, `python3 -c/-`, `uv run`)
        # compact above 45L / 3KB via semantic CLI digests; `pytest` / `uv run pytest` compacts above 60L / 4KB
        # (preserving 100% of failure tracebacks, exit codes, modified file paths, and file:line anchors);
        # other shell commands keep 250L / 8KB; whole-file `read_file` uses regime post ceilings.
        if is_pytest_cmd:
            _shell_line_target, _shell_byte_target = 60, 4000
        elif is_noisy_cli_cmd:
            _shell_line_target, _shell_byte_target = 45, 3000
        else:
            _shell_line_target, _shell_byte_target = 250, 8000
        eff_line_cap = (
            int(payload.get("maxLines", min(_shell_line_target, default_max_lines) if is_shell_post_tool else default_max_lines))
            if "maxLines" not in payload
            else int(payload.get("maxLines", default_max_lines) or default_max_lines)
        )
        eff_byte_cap = (
            int(payload.get("maxBytes", min(_shell_byte_target, default_max_bytes) if is_shell_post_tool else default_max_bytes))
            if "maxBytes" not in payload
            else int(payload.get("maxBytes", default_max_bytes) or default_max_bytes)
        )
        preserve_fuller_tail = False
        if (
            is_shell_post_tool
            and shell_cmd_str
            and (
                not os.environ.get("PYTEST_CURRENT_TEST")
                or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
                or bool(wbc_env("WBC_DATA_DIR"))
            )
        ):
            try:
                stdout_reflex_decision = _evaluate_stdout_compaction_reflex(
                    command=shell_cmd_str,
                    effective_resp=effective_resp,
                    payload=payload,
                    args=args,
                    eff_line_cap=eff_line_cap,
                    eff_byte_cap=eff_byte_cap,
                    step_idx=int(step_idx or 0),
                    conv_id=conv_id,
                    audit_log_path=audit_log_path,
                    thermal_state=sensory_vector.thermal_state,
                )
                if stdout_reflex_decision is not None and stdout_reflex_decision.reason == "graduated_escalate":
                    preserve_fuller_tail = True
            except Exception:  # noqa: BLE001
                stdout_reflex_decision = None
        if is_shell_post_tool and shell_cmd_str and post_slice_info is None:
            post_slice_info = _compact_docker_scientific_table(
                shell_cmd_str,
                effective_resp,
                tool_name=tool_name or "run_command",
                step_idx=int(step_idx or 0),
            )
        if (
            post_slice_info is None
            and is_shell_post_tool
            and shell_cmd_str
            and not preserve_fuller_tail
            and wbc_bool_env("WBC_QA_DISTILL_LIVE", default=True)
            and (not is_strict_test or wbc_bool_env("WBC_ENABLE_QA_LIVE_IN_TESTS"))
        ):
            try:
                from whole_body_compute.local.qa_shadow import (
                    distill_qa_post_tool_output,
                )

                post_slice_info = distill_qa_post_tool_output(
                    command=shell_cmd_str,
                    raw_output=effective_resp,
                    step_idx=int(step_idx or 0),
                    tool_name=tool_name or "post_tool",
                    target_path=target_path_str or None,
                    emit_shield_event=False,
                )
                if post_slice_info and post_slice_info.get("sliced"):
                    _qa_live_distilled = True
            except Exception:  # noqa: BLE001
                post_slice_info = None
        if tool_name in READ_TOOL_NAMES and post_slice_info is None:
            if pre_info.get("read_dedup_hit"):
                _orig_bytes = len(tool_resp_str.encode("utf-8", errors="replace"))
                _dedup_msg = (
                    f"♻️ [WBC Read-Cache Hit: `{Path(target_path_str).name or 'file'}` unchanged since prior read]\n"
                    f"Reuse prior context (pass `[force-read]` in prompt/hint if re-ingestion is required)."
                )
                post_slice_info = {
                    "sliced": True,
                    "content": _dedup_msg,
                    "structural_map": "read_cache_hit",
                    "format_detected": "read_cache_hit",
                    "original_bytes": _orig_bytes,
                    "direct_tokens_saved": int(pre_info.get("direct_tokens_saved") or max(1, _orig_bytes // 4)),
                    "quadratic_tokens_saved": int(pre_info.get("quadratic_tokens_saved") or max(1, _orig_bytes // 4) * 10),
                }
            elif isinstance(pre_info.get("read_diff_receipt"), dict) and pre_info["read_diff_receipt"].get("diff_text"):
                _dr = pre_info["read_diff_receipt"]
                _orig_bytes = len(tool_resp_str.encode("utf-8", errors="replace"))
                _diff_msg = (
                    f"📝 [WBC Read-Diff Receipt: `{Path(target_path_str).name or 'file'}` changed since Step "
                    f"{_dr.get('prev_step', 0)} ({_dr.get('line_shift', '')})]\n"
                    f"```diff\n{_dr['diff_text']}\n```"
                )
                post_slice_info = {
                    "sliced": True,
                    "content": _diff_msg,
                    "structural_map": f"read_diff:{_dr.get('line_shift', '')}",
                    "format_detected": "read_diff_receipt",
                    "original_bytes": _orig_bytes,
                    "direct_tokens_saved": int(_dr.get("direct_tokens_saved") or max(0, (_orig_bytes - len(_diff_msg)) // 4)),
                    "quadratic_tokens_saved": int(_dr.get("quadratic_tokens_saved") or 0),
                }
        if post_slice_info is None:
            post_slice_info = slice_post_tool_output_buffer(
                raw_output=effective_resp,
                tool_name=tool_name or "post_tool",
                target_path=target_path_str or None,
                max_lines=eff_line_cap,
                max_bytes=eff_byte_cap,
                step_idx=int(step_idx or 0),
                head_lines=(20 if (is_noisy_cli_cmd and not is_pytest_cmd) else (35 if is_shell_post_tool else 30)),
                tail_lines=(
                    140
                    if preserve_fuller_tail
                    else (20 if (is_noisy_cli_cmd and not is_pytest_cmd) else (45 if is_shell_post_tool else 15))
                ),
                preserve_fuller_tail=preserve_fuller_tail,
                command=shell_cmd_str or None,
            )
        if (
            stdout_reflex_decision is not None
            and post_slice_info
            and post_slice_info.get("airlock_blob_id")
            and shell_cmd_str
        ):
            with contextlib.suppress(Exception):
                from whole_body_compute.local.reflex_gate import get_default_reflex_gate

                get_default_reflex_gate().attach_pending_stdout_blob(
                    shell_cmd_str,
                    str(post_slice_info["airlock_blob_id"]),
                    session_id=conv_id,
                )
    _fix_loop_nudge_msg: str | None = None
    if is_shell_post_tool and _qa_shell_cmd:
        _shell_exit_code = _extract_post_shell_exit_code(
            payload, effective_resp if effective_resp is not None else tool_resp
        )
        if _shell_exit_code is not None:
            if re.search(r"\b(?:pytest|ruff)\b|\bbody\s+commit\b", _qa_shell_cmd):
                _fast_resolve_pending_memory_recalls(passed=(_shell_exit_code == 0), conv_id=conv_id)
            _fix_loop_nudge_msg = _update_fix_loop_failure_streak(
                conv_id=conv_id,
                cmd_line=_qa_shell_cmd,
                passed=(_shell_exit_code == 0),
                audit_log_path=audit_log_path,
                thermal_state=sensory_vector.thermal_state,
            )

    if is_shell_post_tool and _qa_shell_cmd and (
        not os.environ.get("PYTEST_CURRENT_TEST")
        or wbc_bool_env("WBC_ENABLE_QA_SHADOW_IN_TESTS")
    ):
        try:
            from whole_body_compute.local.qa_shadow import (
                evaluate_qa_shadows_on_post_tool,
            )

            evaluate_qa_shadows_on_post_tool(
                command=_qa_shell_cmd,
                raw_output=str(effective_resp or tool_resp_str or ""),
                skip_distill_shadow=_qa_live_distilled,
            )
        except Exception:  # noqa: BLE001, S110
            pass

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    _post_output_lines: int | None = None
    _post_output_bytes: int | None = None
    if is_shell_post_tool and effective_resp is not None:
        _post_out_text: str | None = None
        if isinstance(effective_resp, str):
            _post_out_text = effective_resp
        elif isinstance(effective_resp, dict):
            if "stdout" in effective_resp and isinstance(effective_resp.get("stdout"), str):
                _stdout_part = effective_resp.get("stdout") or ""
                _stderr_part = effective_resp.get("stderr") if isinstance(effective_resp.get("stderr"), str) else ""
                _post_out_text = f"{_stdout_part}\n{_stderr_part}".strip("\n") if _stderr_part else _stdout_part
            else:
                for _k in ("output", "content", "text", "result"):
                    _v = effective_resp.get(_k)
                    if isinstance(_v, str):
                        _post_out_text = _v
                        break
        if _post_out_text is not None:
            _post_output_lines = len(_post_out_text.splitlines()) if _post_out_text else 0
            _post_output_bytes = len(_post_out_text.encode("utf-8", errors="replace"))

    _post_audit_entry: dict[str, Any] = {
        "timestamp": time.time(),
        "phase": "post",
        "conversation_id": conv_id,
        "step_idx": step_idx,
        "tool": tool_name,
        "target": _scrub_audit_text(target_path_str),
        "file_changed": file_changed,
        "pre_sha256": tactile_delta.pre_sha256 if tactile_delta else pre_info.get("pre_sha256", ""),
        "post_sha256": post_sha256,
        "mechanical_noop": bool(tactile_delta.mechanical_noop) if tactile_delta else False,
        "ast_syntax_valid": bool(tactile_delta.ast_syntax_valid) if tactile_delta else True,
        "ast_mutated": bool(tactile_delta.ast_mutated) if tactile_delta else False,
        "assertions_preserved": bool(tactile_delta.assertions_preserved) if tactile_delta else True,
        "net_ast_progress": bool(tactile_delta.net_ast_progress) if tactile_delta else False,
        "tactile_latency_ms": float(tactile_delta.latency_ms) if tactile_delta else 0.0,
        "secret_in_output": secret_detected,
        "post_output_sliced": bool(post_slice_info and post_slice_info.get("sliced")),
        "direct_tokens_saved": int(post_slice_info.get("direct_tokens_saved", 0)) if post_slice_info else 0,
        "quadratic_tokens_saved": int(post_slice_info.get("quadratic_tokens_saved", 0)) if post_slice_info else 0,
        "pre_latency_ms": pre_info.get("pre_latency_ms", 0.0),
        "latency_ms": elapsed_ms,
        "assert_delta": int(tactile_delta.assert_delta) if tactile_delta else int(pre_info.get("assert_delta", 0)),
        **sensory_vector.to_audit_dict(),
    }
    if _post_output_lines is not None:
        _post_audit_entry["post_output_lines"] = _post_output_lines
        _post_audit_entry["post_output_bytes"] = _post_output_bytes
    return finalize_post_tool_hook(PostToolContext(
        t0=t0, payload=payload, audit_log_path=audit_log_path, tool_name=tool_name, args=args, step_idx=step_idx,
        conv_id=conv_id, tool_resp=tool_resp, tool_resp_str=tool_resp_str, safe_conv=safe_conv, pre_info=pre_info,
        raw_edit_path=raw_edit_path, target_path_str=target_path_str, tactile_delta=tactile_delta,
        retry_churn_active=retry_churn_active, retry_churn_count=retry_churn_count, file_changed=file_changed,
        scrubbed_resp=scrubbed_resp, redacted_cnt=redacted_cnt, secret_detected=secret_detected,
        effective_resp=effective_resp, mcp_resp_quarantined=mcp_resp_quarantined, mcp_resp_detections=mcp_resp_detections,
        is_strict_test=is_strict_test, sensory_vector=sensory_vector, tactile_fault_cue=tactile_fault_cue,
        default_max_lines=default_max_lines, default_max_bytes=default_max_bytes, post_slice_info=post_slice_info,
        stdout_reflex_decision=stdout_reflex_decision, is_shell_post_tool=is_shell_post_tool,
        _qa_live_distilled=_qa_live_distilled, _qa_shell_cmd=_qa_shell_cmd,
        _fix_loop_nudge_msg=_fix_loop_nudge_msg, elapsed_ms=elapsed_ms, _post_audit_entry=_post_audit_entry,
    ))
