"""Phase-specific CLI payload dispatch and harness dialect formatting for `cli_hook_main`."""

from __future__ import annotations

import os
from typing import Any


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


def route_post_phase(in_payload: Any, pkg: Any) -> dict[str, Any]:
    """Dispatch `PostToolUse` / `post_tool_call` and adapt output per detected harness."""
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
        return {"context": "\n\n".join(hermes_ctx_parts)} if hermes_ctx_parts else {}
    if detected_post == "claude_code":
        cc_post: dict[str, Any] = {}
        add_ctx_parts: list[str] = []
        if res_obj.get("scrubbed") and "toolResponse" in res_obj:
            cc_post["suppressOutput"] = True
            scrub_preview = str(res_obj["toolResponse"])[:4000]
            add_ctx_parts.append(
                f"[🛡️ Blood-Brain Barrier Secret Redaction]: Scrubbed leaked credential from `{in_payload.get('tool_name') or 'tool'}` output:\n{scrub_preview}"
            )
        elif res_obj.get("postOutputSliced") and isinstance(res_obj.get("toolResponse"), str):
            cc_post["suppressOutput"] = True
            add_ctx_parts.append(res_obj["toolResponse"])
        is_post_tactile_fault = bool(
            res_obj.get("astSyntaxValid") is False
            or res_obj.get("assertionsPreserved") is False
            or res_obj.get("csiBucketAlert") is True
            or bool(res_obj.get("marathonCheckpoint"))
            or bool(res_obj.get("ciPollingGuardrail"))
            or bool(res_obj.get("edaBatchHint"))
        )
        if (
            (is_post_tactile_fault or bool(os.environ.get("PYTEST_CURRENT_TEST")))
            and isinstance(res_obj.get("ephemeralMessage"), str)
            and res_obj["ephemeralMessage"].strip()
        ):
            add_ctx_parts.append(res_obj["ephemeralMessage"].strip())
        if add_ctx_parts:
            cc_post["hookSpecificOutput"] = {
                "hookEventName": "PostToolUse",
                "additionalContext": "\n\n".join(add_ctx_parts),
            }
        return cc_post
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
        "airlockBlobId", "spillPath", "edaBatchHint",
    ):
        if keep_k in res_obj:
            filtered_post[keep_k] = res_obj[keep_k]
    return filtered_post


def route_pre_invocation_phase(in_payload: Any, pkg: Any) -> dict[str, Any]:
    """Dispatch `PreInvocation` / `UserPromptSubmit` and adapt output per detected harness."""
    res_obj = pkg.run_ide_pre_invocation_hook(in_payload)
    if not isinstance(res_obj, dict):
        return {"injectSteps": []}
    detected_preinv = pkg.detect_host_harness(in_payload) if isinstance(in_payload, dict) else "generic"
    if detected_preinv == "claude_code":
        cc_ctx_parts: list[str] = []
        for step_item in res_obj.get("injectSteps", []):
            if isinstance(step_item, dict):
                sm = step_item.get("systemMessage")
                if isinstance(sm, dict) and sm.get("systemMessage"):
                    cc_ctx_parts.append(str(sm["systemMessage"]))
                elif isinstance(step_item.get("ephemeralMessage"), str) and step_item["ephemeralMessage"]:
                    cc_ctx_parts.append(step_item["ephemeralMessage"])
        if cc_ctx_parts:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": "\n".join(cc_ctx_parts),
                }
            }
        return {}
    filtered_preinv: dict[str, Any] = {"injectSteps": res_obj.get("injectSteps", [])}
    if res_obj.get("terminationBehavior"):
        filtered_preinv["terminationBehavior"] = res_obj["terminationBehavior"]
    return filtered_preinv


def route_stop_phase(in_payload: Any, pkg: Any) -> dict[str, Any]:
    """Dispatch shadow-mode `Stop` / `SubagentStop` truth gate and adapt output per harness."""
    res_obj = pkg.run_ide_stop_hook(in_payload)
    detected = pkg.detect_host_harness(in_payload) if isinstance(in_payload, dict) else "generic"
    if detected in ("claude_code", "hermes"):
        return {}
    if isinstance(res_obj, dict) and "injectSteps" in res_obj:
        return {"injectSteps": res_obj["injectSteps"]}
    return {"injectSteps": []}


def route_pre_phase(phase_arg: str, in_payload: Any, pkg: Any) -> dict[str, Any]:
    """Dispatch `PreToolUse` / `pre_tool_call` and adapt output per detected harness."""
    if (
        phase_arg not in ("pre", "post", "pre-invocation", "pre_invocation")
        and isinstance(in_payload, dict)
        and "phase" not in in_payload
    ):
        in_payload = {**in_payload, "phase": phase_arg}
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
    elif detected_harness == "claude_code":
        res_obj = pkg.adapt_claude_code_pre_hook(in_payload, res_obj)
        for drop_k in ("decision", "permissionDecision", "overwrite", "updatedInput"):
            res_obj.pop(drop_k, None)
        allowed_keys = ("hookSpecificOutput", "reason", "suppressOutput", "systemMessage")
    elif detected_harness == "cursor":
        raw_dec = res_obj.get("decision")
        perm = "deny" if raw_dec == "deny" else ("ask" if raw_dec in ("ask", "force_ask") else "allow")
        res_obj["permission"] = perm
        add_ctx = res_obj.get("additionalContext")
        if add_ctx and "agent_message" not in res_obj:
            res_obj["agent_message"] = add_ctx
        if not isinstance(res_obj.get("hookSpecificOutput"), dict):
            hso_cur: dict[str, Any] = {"hookEventName": "PreToolUse", "permissionDecision": perm}
            if "updatedInput" in res_obj and perm == "allow":
                hso_cur["updatedInput"] = res_obj["updatedInput"]
            if add_ctx:
                hso_cur["additionalContext"] = add_ctx
            res_obj["hookSpecificOutput"] = hso_cur
        elif add_ctx and "additionalContext" not in res_obj["hookSpecificOutput"]:
            res_obj["hookSpecificOutput"]["additionalContext"] = add_ctx
        allowed_keys = (
            "decision", "permission", "reason", "overwrite",
            "updatedInput", "additionalContext", "agent_message", "hookSpecificOutput",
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
    return {k: v for k, v in res_obj.items() if k in allowed_keys}
