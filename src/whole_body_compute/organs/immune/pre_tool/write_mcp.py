# ruff: noqa: BLE001, S110
"""Layer 4a Outbound, MCP, Subagent, Messaging, and Post-Dispatch Churn stages."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from whole_body_compute.core.env import wbc_bool_env, wbc_str_env
from whole_body_compute.organs.immune_hygiene import (
    _trigger_walken_em_dash_callout,
    _trigger_walken_machine_mark_callout,
    auto_heal_machine_marks,
    scrub_em_dashes_in_structure,
    scrub_machine_marks_in_structure,
)
from whole_body_compute.organs.immune_vascular import VascularTrafficMonitor
from whole_body_compute.organs.proprioception import format_autonomic_reflex_cue

from ..airlock import (
    _extract_urls_from_text,
    _has_posthog_personal_key,
    _match_url_against_chrome_cache,
)
from ..state import (
    _facade_mod,
    _inspect_and_heal_sql_query,
    _is_mlx_implementer_online,
    _write_secure_run_json,
)
from ..streak_state import _record_daily_immune_metric
from ..tactile_churn import _update_tactile_churn_on_pre
from ..telemetry_db import (
    _fast_upsert_session_context_telemetry,
    _is_subagent_conversation,
)
from ..transcript_csi import _evaluate_bench_polling_advisory
from .context import (
    PreToolContext,
    get_bench_poll_state,
    read_cached_chrome_tabs,
    stash_preinv_context,
)


def handle_goose_text_editor(ctx: PreToolContext) -> None:
    """Machine-mark auto-heal for `developer__text_editor`."""
    args = ctx.args
    raw_path = str(args.get("path") or args.get("Path") or "").strip()
    ctx.target_path_str = raw_path
    is_prose_file = (
        Path(raw_path).suffix.lower() in (".md", ".txt", ".rst", ".adoc", ".prompt")
        if raw_path
        else False
    )
    for g_key in ("new_str", "file_text", "insert_text"):
        if g_key in args and isinstance(args.get(g_key), str):
            raw_g = str(args.get(g_key) or "")
            mm_g = auto_heal_machine_marks(raw_g, file_path=raw_path, heal_lexical=is_prose_file)
            if mm_g["total_healed"] > 0:
                ctx.overwrite_args[g_key] = mm_g["text"]
                ctx.em_dash_healed += mm_g["total_healed"]
                v_trig = mm_g["triggers"][0] if mm_g["triggers"] else "typography_dash"
                _trigger_walken_machine_mark_callout(vector=v_trig, snippet=raw_g)
    if ctx.em_dash_healed > 0:
        _record_daily_immune_metric(
            em_dashes_healed_delta=ctx.em_dash_healed,
            audit_log_path=ctx.audit_log_path,
        )
        ctx.reason = (
            f"Blood-Brain Barrier Auto-Heal: scrubbed {ctx.em_dash_healed} em-dash(es) "
            f"in developer__text_editor via PreToolUse overwrite"
        )


def handle_mcp_call(ctx: PreToolContext) -> None:
    """Pre-analysis for `call_mcp_tool` (em-dash scrub, SQL heal, Vascular + Organ 05 MCP Guard)."""
    args = ctx.args
    srv_name = str(args.get("ServerName") or "")
    mcp_tool = str(args.get("ToolName") or "")
    ctx.target_path_str = f"call_mcp_tool:{srv_name}:{mcp_tool}"[:120]
    raw_mcp_args = args.get("Arguments")
    if isinstance(raw_mcp_args, (dict, list, str)):  # [direct-edit]
        healed_mcp_args, healed_cnt = scrub_em_dashes_in_structure(raw_mcp_args)
        ctx.em_dash_healed = healed_cnt
        if healed_cnt > 0:
            ctx.overwrite_args["Arguments"] = healed_mcp_args
            _record_daily_immune_metric(
                em_dashes_healed_delta=healed_cnt,
                audit_log_path=ctx.audit_log_path,
            )
            ctx.reason = (
                f"Blood-Brain Barrier Auto-Heal: scrubbed {healed_cnt} em-dash(es) "
                f"in call_mcp_tool ({srv_name}:{mcp_tool}) via PreToolUse overwrite"
            )
            _trigger_walken_em_dash_callout(snippet=str(raw_mcp_args))

    # Check wrapped SQL tool in call_mcp_tool (`execute_sql`, `query_database`)
    effective_args = ctx.overwrite_args.get("Arguments", raw_mcp_args)
    if (
        ctx.is_strict_test
        and isinstance(effective_args, dict)
        and (mcp_tool in ("execute_sql", "query_database") or mcp_tool.lower().endswith(("execute_sql", "query_database")))
        and not wbc_bool_env("WBC_CONTEXT_GATE_DISABLED")
    ):
        for cand_k in ("query", "sql", "statement", "Query", "SQL"):
            if cand_k in effective_args and isinstance(effective_args.get(cand_k), str):
                healed_sql = _inspect_and_heal_sql_query(str(effective_args[cand_k]))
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
                        updated_mcp_args = dict(effective_args)
                        updated_mcp_args[cand_k] = healed_sql
                        ctx.overwrite_args["Arguments"] = updated_mcp_args
                        effective_args = updated_mcp_args
                        ctx.reason = (
                            f"Blood-Brain Barrier Auto-Heal: Appended `LIMIT 100` to unbounded SQL query in `{mcp_tool}` "
                            f"(saved ~{ctx.direct_tokens_saved:,} direct tokens)"
                        )
                    else:
                        ctx.decision = "deny"
                        ctx.stage_triggered = 1
                        ctx.context_gate_triggered = True
                        ctx.reason = (
                            f"Blood-Brain Barrier Context-Tax Gate: Unbounded SQL `SELECT` without `LIMIT` in `{mcp_tool}` blocked.\n"
                            f"Action Required: Append `LIMIT 100` (e.g. `{healed_sql}`)."
                        )
                break

    # Inspect tool event via VascularTrafficMonitor + Organ 05 MCP Pre-Call Guard
    v_args = effective_args if isinstance(effective_args, dict) else {}
    v_res = VascularTrafficMonitor.inspect_tool_event(mcp_tool, v_args)
    if not v_res.get("allowed", True):
        is_inline_secret = v_res.get("violation_type") == "inline_secret_exposure"
        strict_deny = wbc_bool_env("WBC_IMMUNE_STRICT_DENY") or is_inline_secret
        if is_inline_secret:
            ctx.secrets_blocked_in_airlock = max(1, ctx.secrets_blocked_in_airlock + 1)
        ctx.decision = "deny" if strict_deny else "ask"
        ctx.stage_triggered = 3
        ctx.reason = f"Blood-Brain Barrier {v_res.get('reason')}"
    else:
        from whole_body_compute.organs.immune_mcp import inspect_mcp_tool_call

        mcp_call_res = inspect_mcp_tool_call(mcp_tool, v_args, server_name=srv_name)
        if not mcp_call_res.get("allowed", True):
            ctx.decision = "deny"
            ctx.stage_triggered = 3
            ctx.reason = f"Blood-Brain Barrier {mcp_call_res.get('reason')}"

    if ctx.decision == "allow" and srv_name == "chrome-devtools-mcp" and mcp_tool in (
        "take_screenshot",
        "take_snapshot",
        "click",
        "fill",
        "fill_form",
        "type_text",
        "hover",
        "press_key",
        "list_pages",
        "select_page",
    ):
        foveal_guidance = (
            f"[Foveal Eyes & Hands Shortcut for `{mcp_tool}`]: Instead of ~15,000-token screenshots or debug-port sessions, "
            "inspect and drive your live logged-in Chrome window in <350ms (~995 tokens) via:\n"
            '  • `uv run body eyes --app "Google Chrome" --max-elements 120`\n'
            '  • `uv run body hands --click-title "<label>" --app "Google Chrome"`'
        )
        ctx.ephemeral_message = (
            f"{ctx.ephemeral_message}\n{foveal_guidance}" if ctx.ephemeral_message else foveal_guidance
        )
        if ctx.sensory_vector.proprioception.harness_name in ("antigravity", "windsurf"):
            stash_preinv_context(ctx.conv_id, foveal_guidance)


def handle_slack_or_mcp_prefix(ctx: PreToolContext) -> None:
    """Pre-analysis for `slack_*` and `mcp_*` tools."""
    tool_name = ctx.tool_name
    args = ctx.args
    ctx.target_path_str = f"mcp_tool:{tool_name}"[:120]
    healed_args, healed_cnt = scrub_em_dashes_in_structure(args)
    ctx.em_dash_healed = healed_cnt
    if healed_cnt > 0:
        ctx.overwrite_args.update(healed_args)
        _record_daily_immune_metric(
            em_dashes_healed_delta=healed_cnt,
            audit_log_path=ctx.audit_log_path,
        )
        ctx.reason = (
            f"Blood-Brain Barrier Auto-Heal: scrubbed {healed_cnt} em-dash(es) "
            f"in {tool_name} via PreToolUse overwrite"
        )
        _trigger_walken_em_dash_callout(snippet=str(args))

    v_res = VascularTrafficMonitor.inspect_tool_event(tool_name, ctx.overwrite_args or args)
    if not v_res.get("allowed", True):
        is_inline_secret = v_res.get("violation_type") == "inline_secret_exposure"
        strict_deny = wbc_bool_env("WBC_IMMUNE_STRICT_DENY") or is_inline_secret
        if is_inline_secret:
            ctx.secrets_blocked_in_airlock = max(1, ctx.secrets_blocked_in_airlock + 1)
        ctx.decision = "deny" if strict_deny else "ask"
        ctx.stage_triggered = 3
        ctx.reason = f"Blood-Brain Barrier {v_res.get('reason')}"
    else:
        from whole_body_compute.organs.immune_mcp import inspect_mcp_tool_call

        mcp_call_res = inspect_mcp_tool_call(tool_name, ctx.overwrite_args or args)
        if not mcp_call_res.get("allowed", True):
            ctx.decision = "deny"
            ctx.stage_triggered = 3
            ctx.reason = f"Blood-Brain Barrier {mcp_call_res.get('reason')}"


_SUBAGENT_DEFAULT_MODELS: dict[str, str] = {
    "wbc-bench": "Gemini Helium (Medium)",
    "wbc-scout": "flash_lite",
    "wbc-builder": "Gemini Helium (Medium)",
    "wbc-auditor": "Gemini Helium (Medium)",
    "wbc-local-coder": "Gemini Helium (Medium)",
}
_INHERIT_SAFE_ROOT_MODEL_RE = re.compile(
    r"(?:^|[-_\s/])(?:helium|flash[_ -]?lite|flash|haiku|mini|nano)(?:$|[-_\s/])",
    re.IGNORECASE,
)
_SINGLE_FILE_REF_RE = re.compile(
    r"(?:[\w./-]+/)?[\w.-]+\.(?:py|ts|tsx|js|jsx|rs|go|sh|md|yaml|yml|toml|json)\b"
)
_MULTI_FILE_HINT_RE = re.compile(
    r"\b(?:phase\s*\d+|multi[- ]?file|parallel|across\s+\d+|all\s+files|3\+|4\+|multiple\s+files)\b",
    re.IGNORECASE,
)


def handle_subagent_call(ctx: PreToolContext) -> None:
    """Pre-analysis for `invoke_subagent`/`Task`/`Agent` FinOps, browser reflex, and reuse gates."""
    args = ctx.args
    ctx.target_path_str = (
        f"subagent:{args.get('Role') or args.get('role') or args.get('TypeName') or ''}"[:120]
    )
    for p_key in ("Prompt", "prompt"):
        if p_key in args:
            raw_prompt = str(args.get(p_key) or "")
            mm_p = auto_heal_machine_marks(raw_prompt, heal_lexical=True)
            if mm_p["total_healed"] > 0:
                ctx.overwrite_args[p_key] = mm_p["text"]
                ctx.em_dash_healed += mm_p["total_healed"]
                v_trig = mm_p["triggers"][0] if mm_p["triggers"] else "typography_dash"
                _trigger_walken_machine_mark_callout(vector=v_trig, snippet=raw_prompt)
    if ctx.em_dash_healed > 0:
        _record_daily_immune_metric(
            em_dashes_healed_delta=ctx.em_dash_healed,
            audit_log_path=ctx.audit_log_path,
        )

    type_name = str(args.get("TypeName") or args.get("typeName") or "").strip().lower()
    default_tier_model = _SUBAGENT_DEFAULT_MODELS.get(type_name)
    if default_tier_model is not None:
        if type_name == "wbc-bench":
            bench_poll_state = get_bench_poll_state()
            if bench_poll_state is not None and ctx.conv_id in bench_poll_state:
                bench_poll_state[ctx.conv_id]["bench_poll_count"] = 0
                bench_poll_state[ctx.conv_id]["bench_task_active"] = False
        model_val = args.get("Model") or args.get("model")
        model_str = str(model_val or "").strip().lower()
        role_str = str(args.get("Role") or args.get("role") or "")
        prompt_str = str(args.get("Prompt") or args.get("prompt") or "")
        combined_override = f"{role_str} {prompt_str}".lower()
        has_frontier_override = any(
            tok in combined_override
            for tok in ("[frontier]", "[allow-inherit]", "[carbon]", "[neon]")
        )
        override_model = wbc_str_env("WBC_SUBAGENT_MODEL")
        has_flash_escape = "[allow-flash]" in combined_override
        parent_is_inherit_safe = bool(
            type_name != "wbc-scout"
            and ctx.hook_model_str
            and _INHERIT_SAFE_ROOT_MODEL_RE.search(ctx.hook_model_str)
            and model_str != "pro"
        )
        if (
            override_model
            and type_name != "wbc-scout"
            and (not model_str or model_str in ("inherit", "default", "none", "pro", "flash"))
            and not has_frontier_override
            and not has_flash_escape
            and str(model_val or "").strip() != override_model
        ):
            healed_prompts = {k: v for k, v in ctx.overwrite_args.items() if k in ("Prompt", "prompt")}
            ctx.overwrite_args = dict(args)
            ctx.overwrite_args.update(healed_prompts)
            ctx.overwrite_args["Model"] = override_model
            if "model" in ctx.overwrite_args and "Model" in ctx.overwrite_args:
                ctx.overwrite_args.pop("model", None)
            ctx.decision = "allow"
            ctx.reason = (
                f"Blood-Brain Barrier FinOps Gate: Auto-rewrote {type_name} Model to "
                f"'{override_model}' (WBC_SUBAGENT_MODEL override)"
            )
        elif (
            parent_is_inherit_safe
            and model_str == "flash"
            and not has_frontier_override
            and not has_flash_escape
        ):
            healed_prompts = {k: v for k, v in ctx.overwrite_args.items() if k in ("Prompt", "prompt")}
            ctx.overwrite_args = dict(args)
            ctx.overwrite_args.update(healed_prompts)
            ctx.overwrite_args["Model"] = "inherit"
            if "model" in ctx.overwrite_args and "Model" in ctx.overwrite_args:
                ctx.overwrite_args.pop("model", None)
            ctx.decision = "allow"
            ctx.reason = (
                f"Blood-Brain Barrier FinOps Gate: Auto-rewrote {type_name} Model from 'flash' "
                f"to 'inherit' (parent '{ctx.hook_model_str}' is already lightweight)"
            )
        elif (
            (
                not model_str
                or model_str in ("inherit", "default", "none", "pro")
                or (
                    type_name != "wbc-scout"
                    and model_str == "flash"
                    and not has_flash_escape
                )
            )
            and not has_frontier_override
            and not parent_is_inherit_safe
        ):
            healed_prompts = {k: v for k, v in ctx.overwrite_args.items() if k in ("Prompt", "prompt")}
            ctx.overwrite_args = dict(args)
            ctx.overwrite_args.update(healed_prompts)
            ctx.overwrite_args["Model"] = default_tier_model
            if "model" in ctx.overwrite_args and "Model" in ctx.overwrite_args:
                ctx.overwrite_args.pop("model", None)
            ctx.decision = "allow"
            ctx.reason = f"Blood-Brain Barrier FinOps Gate: Auto-rewrote {type_name} Model to '{default_tier_model}'"
        else:
            fallback_label = model_val or ("flash_lite" if default_tier_model == "flash_lite" else "inherit")
            ctx.decision = "allow"
            ctx.reason = f"Blood-Brain Barrier FinOps Gate: {type_name} model '{fallback_label}' approved"
        if (
            type_name == "wbc-builder"
            and ctx.decision == "allow"
            and "[keep-builder]" not in combined_override
            and not has_frontier_override
            and not _MULTI_FILE_HINT_RE.search(combined_override)
        ):
            file_refs = list(dict.fromkeys(_SINGLE_FILE_REF_RE.findall(prompt_str)))
            if len(file_refs) == 1:
                local_coder_online = _is_mlx_implementer_online(port=8080) or _is_mlx_implementer_online(port=9379)
                if local_coder_online:
                    if not ctx.overwrite_args:
                        ctx.overwrite_args = dict(args)
                    ctx.overwrite_args["TypeName"] = "wbc-local-coder"
                    if "typeName" in ctx.overwrite_args:
                        ctx.overwrite_args.pop("typeName", None)
                    ctx.overwrite_args.setdefault(
                        "Model",
                        override_model
                        if override_model
                        else ("inherit" if parent_is_inherit_safe else "Gemini Helium (Medium)"),
                    )
                    ctx.reason = (
                        f"Blood-Brain Barrier Local-Coder Steering: Single-file wbc-builder call "
                        f"({file_refs[0]}) steered to wbc-local-coder (:8080 / :9379, $0.00)"
                    )
                    steer_msg = (
                        f"Blood-Brain Barrier Local-Coder Steering: Single-file `wbc-builder` call "
                        f"(`{file_refs[0]}`) routed to `wbc-local-coder` (:8080 / :9379, $0.00). "
                        "Include `[keep-builder]` to bypass."
                    )
                else:
                    steer_msg = (
                        f"Blood-Brain Barrier Local-Coder Hint: Single-file `wbc-builder` call "
                        f"(`{file_refs[0]}`) can use `wbc-local-coder` (:8080 / :9379, $0.00) when local coder is online."
                    )
                ctx.ephemeral_message = (
                    f"{ctx.ephemeral_message}\n{steer_msg}" if ctx.ephemeral_message else steer_msg
                )
    elif type_name == "image-generator":
        ctx.decision = "allow"
        ctx.reason = "Blood-Brain Barrier FinOps Gate: image-generator subagent approved"
    elif not ctx.is_strict_test:  # [direct-edit]
        model_val = args.get("Model") or args.get("model") or "inherit"
        model_str = str(model_val or "").strip().lower()
        role_str = str(args.get("Role") or args.get("role") or "")
        prompt_str = str(args.get("Prompt") or args.get("prompt") or "")
        combined_self = f"{role_str} {prompt_str}".lower()
        has_self_override = any(
            tok in combined_self
            for tok in ("[frontier]", "[allow-inherit]", "[keep-self]", "[carbon]", "[neon]")
        )
        if (
            type_name == "self"
            and (not model_str or model_str in ("inherit", "default", "none"))
            and not has_self_override
        ):
            healed_prompts = {k: v for k, v in ctx.overwrite_args.items() if k in ("Prompt", "prompt")}
            ctx.overwrite_args = dict(args)
            ctx.overwrite_args.update(healed_prompts)
            ctx.overwrite_args["Model"] = "flash"
            if "model" in ctx.overwrite_args and "Model" in ctx.overwrite_args:
                ctx.overwrite_args.pop("model", None)
            ctx.decision = "allow"
            ctx.reason = (
                "Blood-Brain Barrier FinOps Gate: Auto-rewrote generic 'self' subagent Model from "
                "'inherit' to 'flash' (use wbc-scout/wbc-builder/wbc-auditor/wbc-bench for 14x higher ROI)"
            )
            self_steer_msg = (
                "Blood-Brain Barrier Subagent Steer: Generic `TypeName=\"self\"` with `Model=\"inherit\"` "
                "auto-downgraded to `Model=\"flash\"` (`self` averages 2.5% net savings vs. 35.9% for `wbc-*`). "
                "Prefer `wbc-scout`/`wbc-builder`/`wbc-auditor`/`wbc-bench` (or include `[keep-self]`/`[frontier]` to override)."
            )
            ctx.ephemeral_message = (
                f"{ctx.ephemeral_message}\n{self_steer_msg}" if ctx.ephemeral_message else self_steer_msg
            )
        else:
            ctx.decision = "allow"
            ctx.reason = f"Blood-Brain Barrier FinOps Gate: Subagent model '{model_val}' approved"
    else:
        model_val = args.get("Model") or args.get("model")
        model_str = str(model_val or "").strip().lower()
        if not model_str or model_str in ("inherit", "default", "none"):
            role_str = str(args.get("Role") or args.get("role") or "")
            prompt_str = str(args.get("Prompt") or args.get("prompt") or "")
            combined_text = f"{role_str} {prompt_str}".lower()
            frontier_tokens = ("[frontier]", "[allow-inherit]", "patent", "architect")  # [direct-edit]
            has_frontier_override = any(tok in combined_text for tok in frontier_tokens)
            if has_frontier_override:
                ctx.decision = "allow"
                ctx.reason = "Blood-Brain Barrier FinOps Gate: Frontier subagent override verified ([frontier] / architecture / patent reasoning)"
            else:
                ctx.decision = "deny"
                ctx.stage_triggered = 1
                ctx.context_gate_triggered = True
                ctx.direct_tokens_saved = 100000
                remaining_turns = max(1, 25 - ctx.step_idx)
                ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * remaining_turns
                ctx.reason = (
                    "Blood-Brain Barrier FinOps Gate: `invoke_subagent` with `Model: \"inherit\"` blocked ($5.00/1M token tax).\n"
                    "Subagents start with a 0-token history and should use high-speed, cost-efficient models.\n"
                    "Action Required: Re-invoke with `Model: \"flash\"` (or `\"flash_lite\"`) ($0.10/1M - 50x cheaper).\n"
                    "   If deep frontier reasoning or USPTO patent drafting is genuinely required, include `[frontier]` in the Role or Prompt."
                )
        else:
            ctx.decision = "allow"
            ctx.reason = f"Blood-Brain Barrier FinOps Gate: Subagent model '{model_val}' approved"

    if ctx.decision == "allow" and type_name == "browser":
        role_str = str(args.get("Role") or args.get("role") or "")
        prompt_str = str(args.get("Prompt") or args.get("prompt") or "")
        combined_browser_raw = f"{role_str} {prompt_str}"
        combined_browser_text = combined_browser_raw.lower()
        has_allow_escape = "[allow-browser]" in combined_browser_text
        if has_allow_escape:
            ctx.allow_browser_once_next = True
        elif not bool(ctx.c_state.get("allow_browser_once", False)):
            has_posthog_key = _has_posthog_personal_key()
            browser_urls = _extract_urls_from_text(combined_browser_raw)
            cached_tabs = read_cached_chrome_tabs()
            tab_match = _match_url_against_chrome_cache(browser_urls, cached_tabs)
            if tab_match is None and "posthog.com" in combined_browser_text and has_posthog_key:
                tab_match = {
                    "host": "posthog.com",
                    "origin": "https://us.posthog.com",
                    "path_prefix": "",
                    "title": "PostHog",
                    "match_kind": "auth_console",
                }
            if tab_match is not None:
                matched_title = str(tab_match.get("title") or tab_match.get("host") or "Google Chrome")
                safe_title = matched_title.replace('"', '\\"')
                is_posthog = "posthog.com" in str(tab_match.get("host") or "").lower()
                shadow_only_browser = wbc_bool_env("WBC_BROWSER_DENY_SHADOW_ONLY")
                if shadow_only_browser:
                    ctx.reason = (
                        f"WBC Live Chrome Reflex [shadow_only]: matched `{matched_title}` "
                        f"({tab_match.get('match_kind', 'tab')}); browser allowed via kill-switch"
                    )
                else:
                    ctx.decision = "deny"
                    ctx.stage_triggered = 1
                    ctx.context_gate_triggered = True
                    ctx.direct_tokens_saved = 25000
                    ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * max(1, 25 - ctx.step_idx)
                    if is_posthog and has_posthog_key:
                        _ephemeral_hint = ""
                        _ws_root = getattr(ctx, "workspace_root", None) or getattr(ctx, "repo_root", None) or Path.cwd()
                        if (Path(_ws_root) / "scripts" / "posthog_ephemeral_key.py").is_file():
                            _ephemeral_hint = (
                                "  • To create/mint a new PostHog personal API key (REST API returns 403), "
                                "run `uv run python scripts/posthog_ephemeral_key.py` directly.\n"
                            )
                        ctx.reason = (
                            "[PostHog API & Foveal Chrome Priority]: `~/.whole_body_compute/posthog_personal_key` is available "
                            "and `browser` subagent opens an unauthenticated webview that hits PostHog login walls.\n"
                            f"{_ephemeral_hint}"
                            "  • Query PostHog REST/HogQL first via `whole_body_compute.procedural_telemetry.get_posthog_personal_api_key()` "
                            "against `https://us.posthog.com/api/projects/730830/`.\n"
                            f'  • For live UI checks, inspect your logged-in Chrome tab via `uv run body eyes --app "Google Chrome" --title "{safe_title}" --max-elements 120`.\n'
                            "  (Include `[allow-browser]` in the subagent Prompt only if an isolated webview session is explicitly needed.)"
                        )
                    else:
                        ctx.reason = (
                            f'[WBC Live Chrome Reflex]: Matched live/authenticated Chrome tab `{matched_title}`. '
                            "The `browser` subagent spawns an unauthenticated isolated webview and burns ~25K tokens.\n"
                            f'  • Inspect live Chrome DOM (<350ms, ~995 tok): `uv run body eyes --app "Google Chrome" --title "{safe_title}" --max-elements 120`\n'
                            "  (Include `[allow-browser]` in the subagent Prompt only if an isolated webview session is explicitly needed.)"
                        )

    if (
        ctx.decision == "allow"
        and not ctx.is_strict_test
        and type_name in ("self", "research")
        and wbc_bool_env("WBC_SUBAGENT_WBC_HINT", default=True)
    ):
        _wbc_subagent_footer = (
            '\n\n[WBC-Tools: Prefer bounded read_file (<=200L) or `uv run body scout --slice <file>:<Symbol>` '
            '(<3ms) over multi-turn file pagination; use `uv run body scout <log> -q "..."` for large logs.]'
        )
        for p_key in ("Prompt", "prompt"):
            if p_key in args:
                cur_prompt = str(ctx.overwrite_args.get(p_key, args.get(p_key) or ""))
                if "[WBC-Tools" not in cur_prompt:
                    ctx.overwrite_args[p_key] = cur_prompt + _wbc_subagent_footer
                break

    if ctx.decision == "allow" and ctx.is_strict_test:
        sub_spawns = int(ctx.c_state.get("subagent_spawns", 0))
        send_msgs = int(ctx.c_state.get("send_messages", 0))
        if sub_spawns >= 1 and send_msgs == 0:
            reuse_guidance = (
                "Blood-Brain Barrier Subagent Reuse: An existing warm subagent was previously spawned in this conversation. "
                "Consider sending tasks directly to the active subagent via `send_message(Recipient='<id>')` "
                "to save initialization overhead and preserve warm KV cache."
            )
            ctx.ephemeral_message = (
                f"{ctx.ephemeral_message}\n{reuse_guidance}" if ctx.ephemeral_message else reuse_guidance
            )


def handle_send_or_ask(ctx: PreToolContext) -> None:
    """Machine-mark auto-heal for `send_message` and `ask_question`."""
    args = ctx.args
    for m_key in ("Message", "message", "questions"):
        if m_key in args:
            val = args.get(m_key)
            if isinstance(val, str):
                mm_m = auto_heal_machine_marks(val, heal_lexical=True)
                if mm_m["total_healed"] > 0:
                    ctx.overwrite_args[m_key] = mm_m["text"]
                    ctx.em_dash_healed += mm_m["total_healed"]
                    v_trig = mm_m["triggers"][0] if mm_m["triggers"] else "typography_dash"
                    _trigger_walken_machine_mark_callout(vector=v_trig, snippet=val)
            elif isinstance(val, (dict, list)):
                scrubbed_val, cnt, st = scrub_machine_marks_in_structure(val, heal_lexical=True)
                if cnt > 0:
                    ctx.overwrite_args[m_key] = scrubbed_val
                    ctx.em_dash_healed += cnt
                    v_trig = st.get("triggers", ["typography_dash"])[0] if st.get("triggers") else "typography_dash"
                    _trigger_walken_machine_mark_callout(vector=v_trig, snippet=str(val))
    if ctx.em_dash_healed > 0:
        _record_daily_immune_metric(
            em_dashes_healed_delta=ctx.em_dash_healed,
            audit_log_path=ctx.audit_log_path,
        )
        ctx.reason = (
            f"Blood-Brain Barrier Auto-Heal: scrubbed {ctx.em_dash_healed} em-dash(es) "
            f"in {ctx.tool_name} via PreToolUse overwrite"
        )


def handle_manage_task(ctx: PreToolContext) -> None:
    """Anti-polling gate for `manage_task` in strict test mode."""
    args = ctx.args
    action_val = str(args.get("Action") or args.get("action") or "").strip().lower()
    task_id = str(args.get("TaskId") or args.get("task_id") or "").strip()
    if action_val == "status":
        polls_file_path = wbc_str_env("WBC_MANAGE_TASK_POLLS_PATH", strip=False) or str(
            _facade_mod()._get_wbc_run_dir() / "wbc_manage_task_polls.json"
        )
        polls_path = Path(polls_file_path)
        poll_counts: dict[str, int] = {}
        if not polls_path.is_symlink() and polls_path.is_file():
            try:
                poll_counts = json.loads(polls_path.read_text(encoding="utf-8"))
                if not isinstance(poll_counts, dict):
                    poll_counts = {}
            except Exception:
                poll_counts = {}

        poll_key = f"{ctx.conv_id}:{task_id}"
        current_polls = int(poll_counts.get(poll_key, 0))
        if current_polls >= 1:
            poll_counts[poll_key] = current_polls + 1
            try:
                _write_secure_run_json(polls_path, json.dumps(poll_counts, indent=2))
            except Exception:
                pass
            ctx.decision = "deny"
            ctx.stage_triggered = 1
            ctx.context_gate_triggered = True
            ctx.direct_tokens_saved = 3000
            remaining_turns = max(1, 25 - ctx.step_idx)
            ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * remaining_turns
            ctx.reason = (
                f"Blood-Brain Barrier Anti-Polling Gate: Repeated manage_task(Action='status') polling on TaskId='{task_id}' "
                "is blocked to prevent O(N^2) context burn. Stop calling tools immediately - "
                "Antigravity will automatically wake you when the background task finishes."
            )
        else:
            poll_counts[poll_key] = current_polls + 1
            try:
                _write_secure_run_json(polls_path, json.dumps(poll_counts, indent=2))
            except Exception:
                pass
            ctx.decision = "allow"
            ctx.reason = "Blood-Brain Barrier Anti-Polling Gate: First status check permitted"


def run_post_dispatch_churn_and_timing(ctx: PreToolContext) -> None:
    """Evaluate benchmark polling advisory, update tactile churn, and record elapsed_ms."""
    if ctx.decision == "allow":
        bench_poll_advisory_msg = _evaluate_bench_polling_advisory(
            conv_id=ctx.conv_id,
            tool_name=ctx.tool_name,
            args=ctx.args,
            payload=ctx.payload,
            is_subagent=_is_subagent_conversation(ctx.conv_id, ctx.payload),
        )
        ctx.bench_poll_advisory_msg = bench_poll_advisory_msg
        if bench_poll_advisory_msg:
            stash_preinv_context(ctx.conv_id, bench_poll_advisory_msg)
            try:
                _fast_upsert_session_context_telemetry(
                    ctx.conv_id,
                    harness=getattr(getattr(ctx.sensory_vector, "proprioception", None), "harness_name", "") or "",
                    bench_poll_nudges_delta=1,
                )
            except Exception:
                pass

    if ctx.fast_skip_edit:
        churn_info: dict[str, object] = {}
    else:
        churn_info = _update_tactile_churn_on_pre(
            conv_id=ctx.conv_id,
            tool_name=ctx.tool_name,
            target_path_str=ctx.target_path_str,
            pre_snap=ctx.pre_file_snap,
            cand_snap=ctx.cand_file_snap,
            audit_log_path=ctx.audit_log_path,
            args=ctx.args,
            flush_to_disk=False,
            streak_file=ctx.streak_file,
            resolved_target_path=ctx.resolved_read_path,
            step_idx=ctx.step_idx,
            loaded_state=ctx.loaded_streak_state,
            target_stat=ctx.read_target_stat,
        )
    ctx.churn_info = dict(churn_info)
    ctx.retry_churn_active = bool(churn_info.get("retry_churn_active", False))
    ctx.retry_churn_count = int(churn_info.get("retry_churn_count", 0))
    if ctx.retry_churn_active:
        ctx.sensory_vector.interoception.retry_churn_active = True
        ctx.sensory_vector.interoception.retry_churn_count = ctx.retry_churn_count
        ctx.sensory_vector.predictive_ast_enabled = True
        ctx.sensory_vector.autonomic_reflex_cue = format_autonomic_reflex_cue(
            ctx.sensory_vector.interoception
        )

    ctx.elapsed_ms = round((time.perf_counter() - ctx.t0) * 1000.0, 3)
