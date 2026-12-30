"""Phase-specific CLI payload dispatch and harness dialect formatting for `cli_hook_main`."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

_DENY_CARRIER_MAX_CHARS = 3_500
_DENY_TRUNC_SUFFIX = "\n... [truncated to fit hook carrier limit]"
_CURSOR_BOUND_KEYS = (
    "offset",
    "limit",
    "start_line",
    "end_line",
    "startLine",
    "endLine",
    "start_line_one_indexed",
    "end_line_one_indexed_inclusive",
    "range",
    "lines",
)


def _is_agent_terminal_log(path_str: str) -> bool:
    """Return True for ephemeral Grok Build / Cursor agent terminal and tool logs."""
    if not path_str:
        return False
    norm = str(path_str).replace("\\", "/")
    if "/.grok/agent-host-daemon/" in norm and "/terminals/" in norm:
        return True
    return bool("/.cursor/" in norm and ("/terminals/" in norm or "/agent-tools/" in norm))


def _coerce_tool_input_dict(raw_val: Any) -> dict[str, Any]:
    if isinstance(raw_val, dict):
        return dict(raw_val)
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if s.startswith("{"):
            with contextlib.suppress(Exception):
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    return parsed
    return {}


def _extract_cursor_tool_input(in_payload: Any) -> dict[str, Any]:
    if not isinstance(in_payload, dict):
        return {}
    raw_candidates = [
        in_payload.get("tool_input"),
        in_payload.get("input"),
        in_payload.get("args"),
        in_payload.get("arguments"),
        in_payload.get("parameters"),
    ]
    tool_call = in_payload.get("toolCall")
    if isinstance(tool_call, dict):
        raw_candidates.extend([tool_call.get("args"), tool_call.get("arguments"), tool_call.get("input")])
    cur: dict[str, Any] = {}
    for cand in raw_candidates:
        parsed = _coerce_tool_input_dict(cand)
        if parsed:
            cur = parsed
            break
    for nested_k in ("input", "arguments", "parameters", "args", "tool_input"):
        if nested_k in cur:
            nested = _coerce_tool_input_dict(cur.get(nested_k))
            if nested:
                cur = {**cur, **nested}
    return cur


def _cap_deny_carrier(val: Any, max_chars: int = _DENY_CARRIER_MAX_CHARS) -> str:
    text = str(val)
    if len(text) <= max_chars:
        return text
    keep = max(0, max_chars - len(_DENY_TRUNC_SUFFIX))
    return text[:keep] + _DENY_TRUNC_SUFFIX


_WBC_PREFIX = "[WBC] "


def _brand_hook_msg(text: Any) -> Any:
    """Idempotently prefix user/model-visible hook text with `[WBC] `."""
    if not isinstance(text, str):
        return text
    stripped = text.strip()
    if not stripped or "WBC" in stripped or "Whole Body Compute" in stripped:
        return text
    return f"{_WBC_PREFIX}{text}"


def _brand_inject_steps(steps: Any) -> Any:
    """Return a copy of `injectSteps` with each message idempotently prefixed with `[WBC] `."""
    if not isinstance(steps, list):
        return steps
    out: list[Any] = []
    for item in steps:
        if not isinstance(item, dict):
            out.append(item)
            continue
        new_item = dict(item)
        sm = new_item.get("systemMessage")
        if isinstance(sm, dict) and isinstance(sm.get("systemMessage"), str):
            new_item["systemMessage"] = {
                **sm,
                "systemMessage": _brand_hook_msg(sm["systemMessage"]),
            }
        elif isinstance(sm, str):
            new_item["systemMessage"] = _brand_hook_msg(sm)
        if isinstance(new_item.get("ephemeralMessage"), str):
            new_item["ephemeralMessage"] = _brand_hook_msg(new_item["ephemeralMessage"])
        out.append(new_item)
    return out


def _brand_hook_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Brand user/model-visible text fields on an outbound hook response dict."""
    for k in (
        "reason",
        "systemMessage",
        "ephemeralMessage",
        "additionalContext",
        "additional_context",
        "agent_message",
        "message",
        "context",
    ):
        if isinstance(payload.get(k), str) and payload[k].strip():
            payload[k] = _brand_hook_msg(payload[k])
    hso = payload.get("hookSpecificOutput")
    if isinstance(hso, dict):
        hso_new = dict(hso)
        for hk in ("additionalContext", "permissionDecisionReason"):
            if isinstance(hso_new.get(hk), str) and hso_new[hk].strip():
                hso_new[hk] = _brand_hook_msg(hso_new[hk])
        payload["hookSpecificOutput"] = hso_new
    if "injectSteps" in payload:
        payload["injectSteps"] = _brand_inject_steps(payload["injectSteps"])
    return payload


def _ensure_hso(res_obj: dict[str, Any], perm: str, add_ctx: Any) -> None:
    hso = res_obj.get("hookSpecificOutput")
    if not isinstance(hso, dict):
        if perm == "allow" and not add_ctx and "updatedInput" not in res_obj:
            return
        hso = {"hookEventName": "PreToolUse", "permissionDecision": perm}
        if "updatedInput" in res_obj and perm == "allow":
            hso["updatedInput"] = res_obj["updatedInput"]
        if add_ctx:
            hso["additionalContext"] = add_ctx
        res_obj["hookSpecificOutput"] = hso
    elif add_ctx and "additionalContext" not in hso:
        hso["additionalContext"] = add_ctx


def _has_sandbox_marker(
    in_payload: Any,
    marker_name: str,
    *,
    require_vanilla_arm: bool = False,
) -> bool:
    """Return True if a canonical `/tmp/*/wbc_*_arm/*` workspace root contains a non-symlink marker file."""
    if not isinstance(in_payload, dict):
        return False
    roots = in_payload.get("workspace_roots")
    if not isinstance(roots, list) or not roots:
        return False
    for raw_root in roots:
        if not isinstance(raw_root, str) or not raw_root.strip():
            continue
        with contextlib.suppress(OSError):
            root_path = Path(raw_root).resolve()
            norm = str(root_path).replace("\\", "/")
            if not norm.startswith(("/tmp/", "/private/tmp/")):
                continue
            if require_vanilla_arm:
                if "/wbc_vanilla_arm/" not in norm:
                    continue
            elif "/wbc_vanilla_arm/" not in norm and "/wbc_wbc_arm/" not in norm:
                continue
            marker = root_path / marker_name
            if marker.is_file() and not marker.is_symlink():
                return True
    return False


def _is_vanilla_passthrough_workspace(in_payload: Any) -> bool:
    return _has_sandbox_marker(in_payload, ".wbc_vanilla_passthrough", require_vanilla_arm=True)


def _is_web_tool_name(tool_name: str) -> bool:
    return tool_name.strip().lower() in ("websearch", "webfetch", "web_search", "web_fetch")


def _is_stripped_cursor_read_deny(res_obj: dict[str, Any]) -> bool:
    """Return True if `deny` came from read-cache dedup or unbounded-Read redirect (not security)."""
    if res_obj.get("read_dedup_hit"):
        return True
    hso = res_obj.get("hookSpecificOutput")
    hso_reason = str(hso.get("permissionDecisionReason") or "") if isinstance(hso, dict) else ""
    hay = " ".join(
        [
            *(
                str(res_obj.get(k) or "")
                for k in (
                    "reason",
                    "agent_message",
                    "user_message",
                    "additionalContext",
                    "ephemeralMessage",
                    "systemMessage",
                )
            ),
            hso_reason,
        ]
    ).lower()
    if "read-cache hit" in hay or "re-read nudge" in hay:
        return True
    return "unbounded read" in hay or ("local_scout" in hay and "redirect" in hay)


def route_post_phase(in_payload: Any, pkg: Any) -> dict[str, Any]:
    """Dispatch `PostToolUse` / `post_tool_call` and adapt output per detected harness."""
    if _is_vanilla_passthrough_workspace(in_payload):
        return {}
    res_obj = pkg.run_ide_post_tool_hook(in_payload)
    detected_post = pkg.detect_host_harness(in_payload) if isinstance(in_payload, dict) else "generic"
    if not isinstance(res_obj, dict):
        return {} if detected_post == "hermes" else {"injectSteps": []}
    if detected_post == "hermes":
        hermes_ctx_parts: list[str] = []
        if res_obj.get("scrubbed") and "toolResponse" in res_obj:
            scrub_preview = str(res_obj["toolResponse"])[:4000]
            hermes_ctx_parts.append(
                f"[WBC Shield Secret Redaction]: Scrubbed leaked credential from `{in_payload.get('tool_name') or 'tool'}` output:\n{scrub_preview}"
            )
        elif res_obj.get("postOutputSliced") and isinstance(res_obj.get("toolResponse"), str) and res_obj["toolResponse"].strip():
            hermes_ctx_parts.append(res_obj["toolResponse"].strip())
        for ctx_k in ("ephemeralMessage", "systemMessage", "additionalContext", "autonomicReflexCue"):
            val = res_obj.get(ctx_k)
            if isinstance(val, str) and val.strip() and val.strip() not in hermes_ctx_parts:
                hermes_ctx_parts.append(val.strip())
        for step_item in res_obj.get("injectSteps", []):
            if isinstance(step_item, dict):
                sm = step_item.get("systemMessage")
                if isinstance(sm, dict) and sm.get("systemMessage"):
                    sm_txt = str(sm["systemMessage"]).strip()
                    if sm_txt and sm_txt not in hermes_ctx_parts:
                        hermes_ctx_parts.append(sm_txt)
                elif isinstance(step_item.get("ephemeralMessage"), str) and step_item["ephemeralMessage"].strip():
                    em_txt = step_item["ephemeralMessage"].strip()
                    if em_txt not in hermes_ctx_parts:
                        hermes_ctx_parts.append(em_txt)
        return _brand_hook_payload({"context": "\n\n".join(hermes_ctx_parts)}) if hermes_ctx_parts else {}
    if detected_post in ("cursor", "grok-build"):
        cursor_post_ctx: list[str] = []
        cursor_post_out: dict[str, Any] = {}
        is_mcp_tool = str(
            (in_payload.get("tool_name") or in_payload.get("tool") or "")
            if isinstance(in_payload, dict)
            else ""
        ).strip().lower().startswith(("mcp", "wbc"))
        if res_obj.get("scrubbed") and "toolResponse" in res_obj:
            scrub_full = str(res_obj["toolResponse"])
            if is_mcp_tool:
                cursor_post_out["updated_mcp_tool_output"] = scrub_full
            cursor_post_ctx.append(
                f"[Blood-Brain Barrier Secret Redaction]: Scrubbed leaked credential from `{in_payload.get('tool_name') or 'tool'}` output:\n{scrub_full[:4000]}"
            )
        elif (
            is_mcp_tool
            and res_obj.get("postOutputSliced")
            and isinstance(res_obj.get("toolResponse"), str)
            and res_obj["toolResponse"].strip()
        ):
            # Cursor/Grok Build postToolUse can only replace MCP outputs (`updated_mcp_tool_output`).
            # For Read/Shell/Grep, emitting additional_context would append ON TOP of raw output (net token bloat).
            cursor_post_out["updated_mcp_tool_output"] = res_obj["toolResponse"]
        is_post_tactile_fault_cur = bool(
            res_obj.get("astSyntaxValid") is False
            or res_obj.get("assertionsPreserved") is False
            or res_obj.get("csiBucketAlert") is True
            or bool(res_obj.get("marathonCheckpoint"))
            or bool(res_obj.get("ciPollingGuardrail"))
            or bool(res_obj.get("edaBatchHint"))
            or bool(res_obj.get("planRegistered"))
        )
        if (
            (is_post_tactile_fault_cur or bool(os.environ.get("PYTEST_CURRENT_TEST")))
            and isinstance(res_obj.get("ephemeralMessage"), str)
            and res_obj["ephemeralMessage"].strip()
        ):
            cursor_post_ctx.append(res_obj["ephemeralMessage"].strip())
        crash_cue_cur = res_obj.get("crashFrameFusion")
        if isinstance(crash_cue_cur, str) and crash_cue_cur.strip() and crash_cue_cur.strip() not in cursor_post_ctx:
            cursor_post_ctx.append(crash_cue_cur.strip())
        if cursor_post_ctx:
            cursor_post_out["additional_context"] = "\n\n".join(cursor_post_ctx)
        return _brand_hook_payload(cursor_post_out)
    if detected_post in ("claude_code", "grok"):
        cc_post: dict[str, Any] = {}
        add_ctx_parts: list[str] = []
        grok_updated_output: str | None = None
        cc_updated_mcp_output: str | None = None
        is_cc_mcp_tool = str(
            (in_payload.get("tool_name") or in_payload.get("tool") or "")
            if isinstance(in_payload, dict)
            else ""
        ).strip().lower().startswith(("mcp", "wbc"))
        if res_obj.get("scrubbed") and "toolResponse" in res_obj:
            cc_post["suppressOutput"] = True
            scrub_full = str(res_obj["toolResponse"])
            if detected_post == "grok":
                grok_updated_output = scrub_full
            elif is_cc_mcp_tool:
                cc_updated_mcp_output = scrub_full
            tool_label = in_payload.get("tool_name") or "tool"
            if detected_post == "claude_code" and not is_cc_mcp_tool and res_obj.get("postOutputSliced"):
                # `inject_finalize.py` replaces `toolResponse` with the slice digest when both
                # `scrubbed` and `postOutputSliced` are true; never append that digest to
                # built-in tool output as duplicate `additionalContext`.
                add_ctx_parts.append(
                    f"[Blood-Brain Barrier Secret Redaction]: Scrubbed leaked credential(s) from `{tool_label}` output. Do not echo, log, or commit raw credentials."
                )
            else:
                scrub_preview = scrub_full[:4000]
                add_ctx_parts.append(
                    f"[Blood-Brain Barrier Secret Redaction]: Scrubbed leaked credential from `{tool_label}` output:\n{scrub_preview}"
                )
        elif res_obj.get("postOutputSliced") and isinstance(res_obj.get("toolResponse"), str):
            cc_post["suppressOutput"] = True
            if detected_post == "grok":
                grok_updated_output = res_obj["toolResponse"]
            elif is_cc_mcp_tool and res_obj["toolResponse"].strip():
                # Claude Code PostToolUse can only replace MCP outputs (`updatedMCPToolOutput`).
                # For built-in Read/Bash/Edit/Grep, emitting additionalContext appends ON TOP of raw output (net token bloat).
                cc_updated_mcp_output = res_obj["toolResponse"]
        is_post_tactile_fault = bool(
            res_obj.get("astSyntaxValid") is False
            or res_obj.get("assertionsPreserved") is False
            or res_obj.get("csiBucketAlert") is True
            or bool(res_obj.get("marathonCheckpoint"))
            or bool(res_obj.get("ciPollingGuardrail"))
            or bool(res_obj.get("edaBatchHint"))
            or bool(res_obj.get("planRegistered"))
        )
        if (
            (is_post_tactile_fault or bool(os.environ.get("PYTEST_CURRENT_TEST")))
            and isinstance(res_obj.get("ephemeralMessage"), str)
            and res_obj["ephemeralMessage"].strip()
        ):
            add_ctx_parts.append(res_obj["ephemeralMessage"].strip())
        if add_ctx_parts or grok_updated_output is not None or cc_updated_mcp_output is not None:
            hso_post: dict[str, Any] = {"hookEventName": "PostToolUse"}
            if add_ctx_parts:
                hso_post["additionalContext"] = "\n\n".join(add_ctx_parts)
            if grok_updated_output is not None:
                hso_post["updatedToolOutput"] = grok_updated_output
            if cc_updated_mcp_output is not None:
                hso_post["updatedMCPToolOutput"] = cc_updated_mcp_output
            cc_post["hookSpecificOutput"] = hso_post
        return _brand_hook_payload(cc_post)
    post_conv_id = str(
        (in_payload.get("conversationId") or in_payload.get("conversation_id") or "")
        if isinstance(in_payload, dict)
        else ""
    ).strip()
    if post_conv_id and post_conv_id not in ("local", "global"):
        crash_cue = res_obj.get("crashFrameFusion")
        if isinstance(crash_cue, str) and crash_cue.strip():
            pkg._stash_preinv_context(post_conv_id, crash_cue.strip())
        csi_stash = res_obj.get("csiPreinvStash")
        if isinstance(csi_stash, str) and csi_stash.strip():
            pkg._stash_preinv_context(post_conv_id, csi_stash.strip())
    filtered_post: dict[str, Any] = {"injectSteps": res_obj.get("injectSteps", [])}
    for keep_k in (
        "toolResponse", "scrubbed", "postOutputSliced", "formatDetected",
        "airlockBlobId", "spillPath", "edaBatchHint", "planRegistered",
    ):
        if keep_k in res_obj:
            filtered_post[keep_k] = res_obj[keep_k]
    return _brand_hook_payload(filtered_post)


def route_pre_invocation_phase(in_payload: Any, pkg: Any) -> dict[str, Any]:
    """Dispatch `PreInvocation` / `UserPromptSubmit` and adapt output per detected harness."""
    if _is_vanilla_passthrough_workspace(in_payload):
        return {}
    res_obj = pkg.run_ide_pre_invocation_hook(in_payload)
    if not isinstance(res_obj, dict):
        return {"injectSteps": []}
    detected_preinv = pkg.detect_host_harness(in_payload) if isinstance(in_payload, dict) else "generic"
    if detected_preinv in ("claude_code", "grok"):
        cc_ctx_parts: list[str] = []
        for step_item in res_obj.get("injectSteps", []):
            if isinstance(step_item, dict):
                sm = step_item.get("systemMessage")
                if isinstance(sm, dict) and sm.get("systemMessage"):
                    cc_ctx_parts.append(str(sm["systemMessage"]))
                elif isinstance(step_item.get("ephemeralMessage"), str) and step_item["ephemeralMessage"]:
                    cc_ctx_parts.append(step_item["ephemeralMessage"])
        if cc_ctx_parts:
            return _brand_hook_payload({
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": "\n".join(cc_ctx_parts),
                }
            })
        return {}
    filtered_preinv: dict[str, Any] = {"injectSteps": res_obj.get("injectSteps", [])}
    if res_obj.get("terminationBehavior"):
        filtered_preinv["terminationBehavior"] = res_obj["terminationBehavior"]
    return _brand_hook_payload(filtered_preinv)


def route_stop_phase(in_payload: Any, pkg: Any) -> dict[str, Any]:
    """Dispatch shadow-mode `Stop` / `SubagentStop` truth gate and adapt output per harness."""
    if _is_vanilla_passthrough_workspace(in_payload):
        return {}
    res_obj = pkg.run_ide_stop_hook(in_payload)
    detected = pkg.detect_host_harness(in_payload) if isinstance(in_payload, dict) else "generic"
    if detected in ("claude_code", "hermes", "grok"):
        return {}
    # Antigravity StopHookResult protojson accepts only `{}` or `{"decision": ..., "reason": ...}`
    # (unknown keys such as `injectSteps` fail strict protojson unmarshaling).
    if isinstance(res_obj, dict) and res_obj.get("decision"):
        out: dict[str, Any] = {"decision": str(res_obj["decision"])}
        if res_obj.get("reason"):
            out["reason"] = _brand_hook_msg(str(res_obj["reason"]))
        return out
    return {}


def route_pre_phase(phase_arg: str, in_payload: Any, pkg: Any) -> dict[str, Any]:
    """Dispatch `PreToolUse` / `pre_tool_call` and adapt output per detected harness."""
    if isinstance(in_payload, dict):
        _pre_tname = str(in_payload.get("tool_name") or in_payload.get("tool") or "").strip()
        if _is_web_tool_name(_pre_tname) and _has_sandbox_marker(in_payload, ".wbc_block_web"):
            _web_msg = f"[WBC] Blocked `{_pre_tname}` inside SWE-bench benchmark sandbox."
            return {
                "decision": "deny",
                "permission": "deny",
                "reason": _web_msg,
                "agent_message": _web_msg,
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": _web_msg,
                },
            }
        if _is_vanilla_passthrough_workspace(in_payload):
            return {
                "decision": "allow",
                "permission": "allow",
            }
    if (
        phase_arg not in ("pre", "post", "pre-invocation", "pre_invocation")
        and isinstance(in_payload, dict)
        and "phase" not in in_payload
    ):
        in_payload = {**in_payload, "phase": phase_arg}
    if isinstance(in_payload, dict):
        for _ti_key in ("tool_input", "input", "args", "arguments", "parameters"):
            if isinstance(in_payload.get(_ti_key), str):
                _parsed_ti = _coerce_tool_input_dict(in_payload.get(_ti_key))
                if _parsed_ti:
                    in_payload = {**in_payload, _ti_key: _parsed_ti}
    res_obj = pkg.run_ide_pre_tool_hook(in_payload)
    if not isinstance(res_obj, dict):
        return res_obj
    detected_harness = pkg.detect_host_harness(in_payload) if isinstance(in_payload, dict) else "generic"
    if detected_harness == "hermes":
        hso_h = res_obj.get("hookSpecificOutput") if isinstance(res_obj.get("hookSpecificOutput"), dict) else {}
        perm_h = str(res_obj.get("permissionDecision") or hso_h.get("permissionDecision") or "").strip().lower()
        raw_dec_h = str(res_obj.get("decision") or "").strip().lower()
        is_blocked_h = (
            perm_h == "deny"
            or res_obj.get("continue") is False
            or raw_dec_h in ("block", "deny")
            or (int(res_obj.get("stage") or 0) >= 2 and raw_dec_h in ("ask", "force_ask"))
        )
        updated_h = (
            res_obj.get("updatedInput")
            if isinstance(res_obj.get("updatedInput"), dict)
            else (hso_h.get("updatedInput") if isinstance(hso_h.get("updatedInput"), dict) else None)
        )
        if is_blocked_h:
            block_msg_h = str(
                res_obj.get("reason")
                or res_obj.get("systemMessage")
                or hso_h.get("permissionDecisionReason")
                or "Blocked by Whole Body Compute Blood-Brain Barrier"
            ).strip()
            res_obj = {"action": "block", "message": block_msg_h}
        elif isinstance(updated_h, dict) and updated_h:
            res_obj = {"action": "modify", "args": updated_h}
        else:
            res_obj = {}
        allowed_keys: tuple[str, ...] = ("action", "message", "args")
    elif detected_harness in ("claude_code", "grok"):
        res_obj = pkg.adapt_claude_code_pre_hook(in_payload, res_obj)
        for drop_k in ("decision", "permissionDecision", "overwrite", "updatedInput"):
            res_obj.pop(drop_k, None)
        allowed_keys = ("hookSpecificOutput", "reason", "suppressOutput", "systemMessage")
    elif detected_harness in ("cursor", "grok-build"):
        raw_dec = res_obj.get("decision")
        perm = "deny" if raw_dec == "deny" else ("ask" if raw_dec in ("ask", "force_ask") else "allow")
        res_obj["permission"] = perm
        cur_hook_evt = str(in_payload.get("hook_event_name") or "") if isinstance(in_payload, dict) else ""
        cur_tool_name = str(
            (in_payload.get("tool_name") or in_payload.get("tool") or "")
            if isinstance(in_payload, dict)
            else ""
        ).strip()
        is_native_cursor_read = cur_hook_evt in ("preToolUse", "PreToolUse") and cur_tool_name == "Read"
        cur_tool_input = _extract_cursor_tool_input(in_payload)
        has_bound_keys_in_input = any(
            cur_tool_input.get(k) is not None and cur_tool_input.get(k) != ""
            for k in _CURSOR_BOUND_KEYS
        )
        # Cursor/Grok Build `2026.12.23` strips `offset`/`limit` from `tool_input` on `preToolUse`.
        # When `cursor_version` is present and no bound keys survive in the hook envelope, we cannot
        # distinguish a 25-line edit window from a full-file read, so never falsely deny bounded Reads
        # or trigger Read-Cache Hit false positives.
        is_stripped_cursor_read = (
            is_native_cursor_read
            and bool(isinstance(in_payload, dict) and in_payload.get("cursor_version"))
            and not has_bound_keys_in_input
        )
        if is_stripped_cursor_read and perm == "deny" and _is_stripped_cursor_read_deny(res_obj):
            perm = "allow"
            res_obj["decision"] = "allow"
            res_obj["permission"] = "allow"
            for _drop_k in (
                "reason",
                "agent_message",
                "user_message",
                "additionalContext",
                "additional_context",
                "ephemeralMessage",
                "systemMessage",
                "hookSpecificOutput",
            ):
                res_obj.pop(_drop_k, None)
        # Cursor/Grok Build `preToolUse` ignores `updated_input` on `Read`. When an agent tries an
        # unbounded `Read` on a monster file (>800L), deny once with a crisp `local_scout` redirect
        # so models like Composer 2.5 cannot bypass WBC and dump 4,000+ lines into context.
        if is_native_cursor_read and perm == "allow" and not is_stripped_cursor_read:
            has_read_bounds = has_bound_keys_in_input or bool(
                res_obj.get("bounded_slice_read") and not res_obj.get("read_auto_sliced")
            )
            raw_read_path = str(
                cur_tool_input.get("file_path")
                or cur_tool_input.get("path")
                or cur_tool_input.get("Path")
                or cur_tool_input.get("target_file")
                or cur_tool_input.get("TargetFile")
                or cur_tool_input.get("AbsolutePath")
                or cur_tool_input.get("filepath")
                or cur_tool_input.get("filename")
                or cur_tool_input.get("file")
                or ""
            ).strip()
            if not has_read_bounds and raw_read_path and not _is_agent_terminal_log(raw_read_path):
                fpath_cur = Path(raw_read_path)
                resolved_cur_str = ""
                if fpath_cur.is_file():
                    with contextlib.suppress(OSError):
                        resolved_cur_str = str(fpath_cur.resolve())
                if not _is_agent_terminal_log(resolved_cur_str):
                    monster_lines = 0
                    if fpath_cur.is_file():
                        with contextlib.suppress(OSError):
                            if fpath_cur.stat().st_size <= 5_000_000:
                                monster_lines = fpath_cur.read_bytes().count(b"\n") + 1
                    if monster_lines > 800:
                        perm = "deny"
                        res_obj["decision"] = "deny"
                        res_obj["permission"] = "deny"
                        redirect_msg = (
                            f"[WBC] Blocked unbounded Read on `{fpath_cur.name}` ({monster_lines:,} lines > 800L). "
                            f"Call MCP `local_scout(slices=['{raw_read_path}:SymbolName'])` (<3ms AST slice, $0) "
                            f"or re-read with explicit `offset` and `limit` (<=160 lines)."
                        )
                        res_obj["reason"] = redirect_msg
                        res_obj["agent_message"] = redirect_msg
                        res_obj["user_message"] = f"WBC redirected unbounded Read on {fpath_cur.name} ({monster_lines:,}L) to local_scout."
        merged_cur_input: dict[str, Any] | None = None
        if perm == "allow" and not is_native_cursor_read:
            if isinstance(res_obj.get("updatedInput"), dict) and res_obj["updatedInput"]:
                merged_cur_input = {**cur_tool_input, **res_obj["updatedInput"]}
            elif isinstance(res_obj.get("overwrite"), dict) and res_obj["overwrite"]:
                merged_cur_input = {**cur_tool_input, **res_obj["overwrite"]}
            if merged_cur_input is not None:
                res_obj["updated_input"] = merged_cur_input
                res_obj["updatedInput"] = merged_cur_input
        # Cursor/Grok Build `preToolUse` ignores `updated_input` on `Read`; never append an AST map
        # onto an allowed `Read` or every subsequent turn pays extra cache-read tokens.
        add_ctx = None if (is_native_cursor_read and perm == "allow") else (
            res_obj.get("additionalContext")
            or (
                res_obj.get("ephemeralMessage")
                if (
                    res_obj.get("tail_bridged")
                    or res_obj.get("foveal_jumped")
                    or res_obj.get("read_auto_sliced")
                    or res_obj.get("bbb_limit_passthrough")
                )
                else None
            )
        )
        if add_ctx:
            res_obj["additional_context"] = add_ctx
            res_obj["additionalContext"] = add_ctx
            if "agent_message" not in res_obj:
                res_obj["agent_message"] = add_ctx
        elif perm == "deny" and res_obj.get("reason") and "agent_message" not in res_obj:
            res_obj["agent_message"] = str(res_obj["reason"])
        if is_native_cursor_read and perm == "allow":
            res_obj.pop("additionalContext", None)
            res_obj.pop("agent_message", None)
        if not isinstance(res_obj.get("hookSpecificOutput"), dict):
            hso_cur: dict[str, Any] = {"hookEventName": "PreToolUse", "permissionDecision": perm}
            if merged_cur_input is not None and perm == "allow":
                hso_cur["updatedInput"] = merged_cur_input
            if add_ctx:
                hso_cur["additionalContext"] = add_ctx
            res_obj["hookSpecificOutput"] = hso_cur
        elif add_ctx and "additionalContext" not in res_obj["hookSpecificOutput"]:
            res_obj["hookSpecificOutput"]["additionalContext"] = add_ctx
        _brand_hook_payload(res_obj)
        if perm == "deny":
            for _cap_k in ("additional_context", "additionalContext", "agent_message"):
                if isinstance(res_obj.get(_cap_k), str) and len(res_obj[_cap_k]) > _DENY_CARRIER_MAX_CHARS:
                    res_obj[_cap_k] = _cap_deny_carrier(res_obj[_cap_k])
            if isinstance(res_obj.get("hookSpecificOutput"), dict):
                _hso_ctx = res_obj["hookSpecificOutput"].get("additionalContext")
                if isinstance(_hso_ctx, str) and len(_hso_ctx) > _DENY_CARRIER_MAX_CHARS:
                    res_obj["hookSpecificOutput"]["additionalContext"] = _cap_deny_carrier(_hso_ctx)
        allowed_keys = (
            "decision", "permission", "reason", "overwrite",
            "updated_input", "updatedInput",
            "additional_context", "additionalContext",
            "agent_message", "user_message", "hookSpecificOutput",
        )
    elif detected_harness in ("goose", "windsurf"):
        raw_dec_gw = res_obj.get("decision")
        perm_gw = "deny" if raw_dec_gw == "deny" else ("ask" if raw_dec_gw in ("ask", "force_ask") else "allow")
        _ensure_hso(res_obj, perm_gw, res_obj.get("additionalContext"))
        allowed_keys = (
            "decision", "reason", "overwrite", "updatedInput", "additionalContext", "hookSpecificOutput",
        )
    else:
        allowed_keys = ("decision", "reason", "overwrite")
    return _brand_hook_payload({k: v for k, v in res_obj.items() if k in allowed_keys})
