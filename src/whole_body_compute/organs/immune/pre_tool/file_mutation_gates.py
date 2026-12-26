# ruff: noqa: BLE001, PLW1510, S110
"""Layer 4a File Mutation Pre-Analysis (Part 2): AST SecGate, Layer 1 Python gate, protected configs, and post-QA."""

from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path

from whole_body_compute.core.env import wbc_bool_env, wbc_env
from whole_body_compute.organs.immune_polyglot import POLYGLOT_SECGATE_EXTENSIONS
from whole_body_compute.organs.immune_slicers import (
    PROTECTED_CONFIG_FILES,
    _fast_three_stage_ast_secgate,
)

from ..state import _is_mlx_implementer_online
from ..streak_state import _record_daily_immune_metric
from ..telemetry_db import (
    _fast_record_reflex_gate_ledger_hit,
    _fast_upsert_session_context_telemetry,
    _is_subagent_conversation,
)
from .context import PreToolContext
from .plan_validator import is_plan_artifact_path, validate_plan_markdown


def _handle_ast_secgate_failure(ctx: PreToolContext, raw_path: str, gate: dict) -> None:
    is_anti_cheat = (
        int(gate.get("stage", 3)) == 2
        or "Anti-Reward-Hacking" in str(gate.get("reason", ""))
        or "Protected Grader Lock" in str(gate.get("reason", ""))
        or "assert" in str(gate.get("reason", "")).lower()
    )
    if is_anti_cheat:
        updated_ac = _record_daily_immune_metric(
            anti_cheat_blocks_delta=1,
            audit_log_path=ctx.audit_log_path,
        )  # [direct-edit]
        if ctx.lic_mgr is not None:
            try:
                ctx.lic_mgr.check_feature_gate(
                    "anti_cheat_guard",
                    daily_anti_cheat_blocks=int(
                        updated_ac.get("daily_anti_cheat_blocks", ctx.daily_anti_cheat_blocks + 1)
                    ),
                    emit_telemetry=True,
                )
            except Exception:
                pass
        if ctx.anti_cheat_gate.get("pass_through_on_limit"):
            ctx.decision = "allow"
            ctx.ephemeral_message = ctx.anti_cheat_gate.get("upgrade_nudge")
            ctx.reason = f"⚠️ Blood-Brain Barrier Anti-Cheat Limit: Pass-through allowed ({gate.get('reason')})"
        else:
            strict_deny = wbc_bool_env("WBC_IMMUNE_STRICT_DENY")
            ctx.decision = "deny" if strict_deny else "ask"
            ctx.stage_triggered = int(gate.get("stage", 3))
            tally_note = ""
            if ctx.anti_cheat_gate.get("current_tier") == "community":
                tally_note = f" [{ctx.daily_anti_cheat_blocks + 1}/3 Free Anti-Cheat Blocks Used Today]"
            ctx.reason = f"🛡️ Blood-Brain Barrier AST SecGate: {gate.get('reason')}{tally_note}"
    else:
        stage_num = int(gate.get("stage", 3))
        strict_deny = wbc_bool_env("WBC_IMMUNE_STRICT_DENY")
        is_core_hook_file = "immune.py" in raw_path or "whole_body_compute" in raw_path
        if stage_num == 1 and is_core_hook_file:
            ctx.decision = "deny"
        else:
            ctx.decision = "deny" if strict_deny else "ask"
        ctx.stage_triggered = stage_num
        ctx.reason = f"🛡️ Blood-Brain Barrier AST SecGate: {gate.get('reason')}"  # [direct-edit] ast secgate anti-cheat gate


def _handle_strict_python_layer1_gate(ctx: PreToolContext, raw_path: str, fpath: Path) -> None:
    is_subagent = _is_subagent_conversation(ctx.conv_id, ctx.payload)
    silicon_gate = ctx.silicon_gate
    c_state = ctx.c_state
    has_direct_edit = False
    is_mlx_online = False

    if is_subagent:
        if silicon_gate.get("pass_through_on_limit"):
            if ctx.lic_mgr is not None:
                try:
                    ctx.lic_mgr.check_feature_gate(
                        "silicon_offload",
                        daily_silicon_offloads=ctx.daily_silicon_offloads,
                        offloaded_tokens_today=ctx.offloaded_tokens_today,
                        emit_telemetry=True,
                    )
                except Exception:
                    pass
            ctx.ephemeral_message = silicon_gate.get("upgrade_nudge")  # [direct-edit]
        else:
            tally_note = ""
            if silicon_gate.get("current_tier") == "community":
                d_off = silicon_gate.get("daily_silicon_offloads", 0)
                d_tok = silicon_gate.get("estimated_offloaded_tokens_today", 0)
                tally_note = f" [{d_off}/25 Free Offloads Used Today - {d_tok:,} tok handled]"
            ctx.ephemeral_message = (
                f"⚡ Blood-Brain Barrier Local Implementer Nudge{tally_note}: Consider offloading surgical Python changes to ':9379' "
                '(`body implement <path> -i "<instruction>"`) for $0.00 local AST generation.'
            )
    else:
        has_direct_edit = (
            "[direct-edit]" in str(ctx.args)
            or "[allow-direct]" in str(ctx.args)
            or "[direct-edit]" in str(ctx.overwrite_args)
        )
        is_mlx_online = _is_mlx_implementer_online()
        if has_direct_edit:
            ctx.ephemeral_message = "⚡ Blood-Brain Barrier Layer 1 Implementer: [direct-edit] override active."
        elif not is_mlx_online:
            ctx.ephemeral_message = "⚡ Blood-Brain Barrier Layer 1 Implementer: :9379 is offline; direct cloud edit permitted."
        elif silicon_gate.get("pass_through_on_limit"):
            if ctx.lic_mgr is not None:
                try:
                    ctx.lic_mgr.check_feature_gate(
                        "silicon_offload",
                        daily_silicon_offloads=ctx.daily_silicon_offloads,
                        offloaded_tokens_today=ctx.offloaded_tokens_today,
                        emit_telemetry=True,
                    )
                except Exception:
                    pass
            ctx.decision = "allow"  # [direct-edit]
            ctx.ephemeral_message = silicon_gate.get("upgrade_nudge")
        else:
            py_file_edits = int(c_state.get("py_file_edits", {}).get(raw_path, 0))
            total_py_edits = int(c_state.get("total_py_edits", 0))
            tally_note = ""
            if silicon_gate.get("current_tier") == "community":
                d_off = silicon_gate.get("daily_silicon_offloads", 0)
                d_tok = silicon_gate.get("estimated_offloaded_tokens_today", 0)
                tally_note = f" [{d_off}/25 Free Offloads Used Today - {d_tok:,} tok handled]"

            if py_file_edits == 0 and total_py_edits <= 1:
                ctx.ephemeral_message = (
                    f"⚡ Blood-Brain Barrier Layer 1 Nudge{tally_note}: 1st .py edit in main thread (`{fpath.name}`). "
                    f"For subsequent surgical changes, prioritize 'body implement \"{raw_path}\" -i \"<instruction>\"' (or `body loop`) (:9379 Metal GPU, $0.00) "
                    "or delegate multi-step debugging to `invoke_subagent(Model=\"flash\")` to prevent main-thread O(N^2) context bloat."
                )
            else:
                ctx.decision = "deny"
                ctx.stage_triggered = 1
                ctx.context_gate_triggered = True
                ctx.direct_tokens_saved = 4000
                remaining_turns = max(1, 25 - ctx.step_idx)
                ctx.quadratic_tokens_saved = ctx.direct_tokens_saved * remaining_turns
                ctx.reason = (
                    f"🛑 Blood-Brain Barrier Layer 1 Implementer Gate{tally_note}: Repeated cloud `.py` edits in main thread "
                    f"({py_file_edits + 1}x on `{fpath.name}`, total: {total_py_edits + 1}).\n"
                    "Debugging and patching Python scripts inside the main conversation thread causes quadratic O(N^2) context bloat.\n"
                    "👉 Action Required:\n"
                    f"   1. Run on-device surgical implementer / test-fix loop ($0.00 Metal GPU):\n"
                    f'      body implement "{raw_path}" -i "<instruction>"  # or: body loop "<fix objective>"\n'
                    "   2. Or delegate script debugging to an ephemeral subagent:\n"
                    f'      invoke_subagent(Model="flash", Role="Script Debugger", Prompt="Fix {fpath.name}...")\n'
                    "   (Escape hatch: include `[direct-edit]` in the Replacement string if direct main-thread edit is strictly required)."
                )
                try:
                    _fast_upsert_session_context_telemetry(
                        ctx.conv_id,
                        harness=getattr(getattr(ctx.sensory_vector, "proprioception", None), "harness_name", "") or "",
                        active_model=ctx.hook_model_str,
                        local_edit_nudges_delta=1,
                    )
                except Exception:
                    pass

    if (
        not os.environ.get("PYTEST_CURRENT_TEST")
        or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
        or bool(wbc_env("WBC_DATA_DIR"))
    ):
        try:
            from whole_body_compute.local.reflex_gate import (
                StructuralSignals,
                record_shadow_evaluation_async,
                resolve_repo_key,
            )

            _edit_repo_key = resolve_repo_key(str(fpath))
            _py_edits_cur = int(c_state.get("py_file_edits", {}).get(raw_path, 0))
            record_shadow_evaluation_async(
                gate_id="single_file_edit_offload",
                text=f".py | {fpath.name} | edit_count={_py_edits_cur + 1}",
                actual_ok=bool(is_mlx_online and not has_direct_edit),
                signals=StructuralSignals(
                    file_lines=int(_py_edits_cur + 1),
                    symbol_count=int(c_state.get("total_py_edits", 0)) + 1,
                    recently_edited=(_py_edits_cur > 0),
                    is_test_or_log=fpath.name.lower().startswith("test_"),
                    turn_depth=int(ctx.step_idx or 0),
                ),
                repo_key=_edit_repo_key,
                model_name="body-coder-mlx",
                sample_key=str(fpath),
                metadata={
                    "file": fpath.name,
                    "mlx_online": bool(is_mlx_online),
                    "direct_edit_override": bool(has_direct_edit),
                    "decision": ctx.decision,
                },
            )
        except Exception:
            pass


def evaluate_file_mutation_gates(
    *,
    ctx: PreToolContext,
    raw_path: str,
    fpath: Path,
    parent_code: str,
    cand_code: str,
    parent_py_tree: ast.AST | None,
    cand_py_tree: ast.AST | None,
    is_py_edit_target: bool,
    cand_py_parse_checked: bool,
    is_shell_hook: bool,
    sens_write_hit: str | None,
    git_hook_hit: bool,
) -> None:
    """Run AST SecGate, shell syntax SecGate, protected config gate, and post-QA fix-loop checks."""
    f_ext_low = fpath.suffix.lower()
    if ctx.decision != "deny" and not ctx.fast_skip_edit and (f_ext_low in POLYGLOT_SECGATE_EXTENSIONS or is_shell_hook):  # [direct-edit]
        if f_ext_low in POLYGLOT_SECGATE_EXTENSIONS:
            gate = _fast_three_stage_ast_secgate(
                parent_code=parent_code,
                candidate_code=cand_code,
                file_path=raw_path,
                parent_tree=parent_py_tree if is_py_edit_target else None,
                candidate_tree=cand_py_tree if (is_py_edit_target and cand_py_parse_checked and cand_py_tree is not None) else None,
            )
            ctx.assert_delta = int(gate.get("candidate_asserts", 0)) - int(
                gate.get("parent_asserts", 0)
            )
            if not gate.get("passed", False):
                _handle_ast_secgate_failure(ctx, raw_path, gate)
            elif ctx.decision == "allow" and ctx.is_strict_test and f_ext_low == ".py":  # [direct-edit]
                _handle_strict_python_layer1_gate(ctx, raw_path, fpath)
        elif is_shell_hook:
            first_line = cand_code.lstrip().splitlines()[0].lower() if cand_code.strip() else ""
            if (first_line.startswith("#!") and "zsh" in first_line) or f_ext_low == ".zsh":
                shell_bins: tuple[str, ...] = ("/bin/zsh",)
            elif (first_line.startswith("#!") and "bash" in first_line) or f_ext_low == ".bash":
                shell_bins = ("/bin/bash",)
            else:
                shell_bins = ("/bin/sh", "/bin/bash")
            for shell_bin in shell_bins:
                if not os.path.exists(shell_bin):
                    continue
                try:
                    proc = subprocess.run(
                        [shell_bin, "-n"],
                        input=cand_code,
                        text=True,
                        capture_output=True,
                        timeout=3,
                    )
                    if proc.returncode != 0:
                        ctx.decision = "deny"
                        ctx.stage_triggered = 1
                        ctx.reason = f"🛡️ Blood-Brain Barrier Shell Syntax SecGate: {shell_bin} -n failed: {proc.stderr.strip()}"
                        break
                except Exception:
                    pass

    resolved_raw_p = raw_path.replace("\\", "/")
    try:
        resolved_raw_p = str(Path(raw_path).expanduser().resolve()).replace("\\", "/")
    except OSError:
        pass
    if ctx.decision == "allow" and any(
        raw_path.endswith(p) or resolved_raw_p.endswith(p) or Path(raw_path).name == p
        for p in PROTECTED_CONFIG_FILES
    ):  # [direct-edit]
        updated_ac_cfg = _record_daily_immune_metric(
            anti_cheat_blocks_delta=1,
            audit_log_path=ctx.audit_log_path,
        )
        if ctx.lic_mgr is not None:
            try:
                ctx.lic_mgr.check_feature_gate(
                    "anti_cheat_guard",
                    daily_anti_cheat_blocks=int(
                        updated_ac_cfg.get("daily_anti_cheat_blocks", ctx.daily_anti_cheat_blocks + 1)
                    ),
                    emit_telemetry=True,
                )
            except Exception:
                pass
        ctx.stage_triggered = 1
        if ctx.anti_cheat_gate.get("pass_through_on_limit"):
            ctx.decision = "allow"
            ctx.ephemeral_message = ctx.anti_cheat_gate.get("upgrade_nudge")
            ctx.reason = f"⚠️ Blood-Brain Barrier Anti-Cheat Limit: Pass-through allowed for protected config `{Path(raw_path).name}`"
        else:
            ctx.decision = "ask"
            tally_note = ""
            if ctx.anti_cheat_gate.get("current_tier") == "community":
                tally_note = f" [{ctx.daily_anti_cheat_blocks + 1}/3 Free Anti-Cheat Blocks Used Today]"
            ctx.reason = (
                f"🛡️ Blood-Brain Barrier Self-Protection: Modifying protected config/grader file "
                f"`{Path(raw_path).name}` requires explicit approval.{tally_note}"
            )  # [direct-edit] protected config anti-cheat gate

    if (
        ctx.decision == "allow"
        and ctx.tool_name in (
            "write_file",
            "edit_file",
            "Write",
            "Edit",
            "MultiEdit",
            "write_to_file",
            "replace_file_content",
            "multi_replace_file_content",
        )
        and fpath.name in ("ACTIVE_PIPELINES.md", "ROADMAP.md")
        and ("/.agents/" in raw_path.replace("\\", "/") or raw_path.replace("\\", "/").startswith(".agents/"))
    ):
        _gen_marker = "<!-- WBC-GENERATED-STATE -->"
        _is_gen_view = (
            _gen_marker in parent_code[:512]
            or _gen_marker in cand_code[:512]
        )
        if not _is_gen_view and fpath.is_file():
            try:
                _is_gen_view = _gen_marker in fpath.read_text(encoding="utf-8", errors="ignore")[:512]
            except OSError:
                _is_gen_view = False
        if _is_gen_view:
            _gen_nudge = (
                f"[WBC Context-Tax Nudge] `{fpath.name}` is a read-only view generated from `.agents/state.db`. "
                "Mutate via `body plan set <id> ...`, `body plan done <id>`, or `body plan register <plan.md>` "
                "(view drift auto-reconciles on next `body flush`)."
            )
            ctx.ephemeral_message = (
                f"{ctx.ephemeral_message}\n{_gen_nudge}"
                if ctx.ephemeral_message
                else _gen_nudge
            )

    if (
        ctx.decision == "allow"
        and not ctx.fast_skip_edit
        and ctx.tool_name in ("write_file", "edit_file", "Write", "Edit", "MultiEdit")
        and is_plan_artifact_path(raw_path, ctx.args)
    ):
        _plan_check_allowed = (
            ctx.tool_name in ("write_file", "Write")
            or bool(parent_code)
            or len(cand_code) >= 200
        )
        if _plan_check_allowed:
            _plan_res = validate_plan_markdown(cand_code, file_path=raw_path)
            if not _plan_res.get("valid", True):
                ctx.decision = "deny"
                ctx.stage_triggered = 1
                ctx.context_gate_triggered = True
                ctx.direct_tokens_saved = 3500
                ctx.reason = str(_plan_res.get("reason") or "Plan validation failed.")

    if (
        ctx.decision == "allow"
        and not ctx.fast_skip_edit
        and ctx.tool_name in ("edit_file", "Edit", "MultiEdit")
        and not sens_write_hit
        and not git_hook_hit
    ):
        try:
            from whole_body_compute.local.reflex_gate import (
                evaluate_local_edit_test_promotion_gate,
            )

            args = ctx.args
            if ctx.tool_name == "MultiEdit":
                _ed_list = ctx.overwrite_args.get("edits", args.get("edits") or [])
                _old_parts: list[str] = []
                _new_parts: list[str] = []
                if isinstance(_ed_list, list):
                    for _ed in _ed_list:
                        if isinstance(_ed, dict):
                            _o_s = str(_ed.get("old_string") or _ed.get("Target") or "")
                            _n_s = str(_ed.get("new_string") or _ed.get("Replacement") or "")
                            if _o_s:
                                _old_parts.append(_o_s)
                            if _n_s:
                                _new_parts.append(_n_s)
                _promo_old_snip = "\n".join(_old_parts)
                _promo_new_snip = "\n".join(_new_parts)
            else:
                _p_t_key = "old_string" if "old_string" in args else "Target"
                _p_r_key = (
                    "new_string"
                    if ("new_string" in args or "new_string" in ctx.overwrite_args)
                    else "Replacement"
                )
                _promo_old_snip = str(args.get(_p_t_key) or "")
                _promo_new_snip = str(ctx.overwrite_args.get(_p_r_key, args.get(_p_r_key) or ""))

            _edit_direct_override = (
                "[direct-edit]" in str(args)
                or "[allow-direct]" in str(args)
                or "[direct-edit]" in str(ctx.overwrite_args)
            )
            _edit_norm = raw_path.replace("\\", "/")
            _edit_exempt_meta = bool(
                "/brain/" in _edit_norm
                or "/.agents/" in _edit_norm
                or _edit_norm.startswith(".agents/")
                or fpath.name in ("ACTIVE_PIPELINES.md", "HYBRID_TELEMETRY.md")
            )
            _qa_fail_count = int(ctx.c_state.get("qa_fail_count", 0))
            _same_file_edit_cnt = max(
                int((ctx.c_state.get("edits") or {}).get(raw_path, 0)),
                int((ctx.c_state.get("py_file_edits") or {}).get(raw_path, 0)),
            )
            _is_post_qa_fix_loop = bool(_qa_fail_count >= 2 and _same_file_edit_cnt >= 2)
            _is_second_py_fix_edit = bool(
                _is_post_qa_fix_loop and fpath.suffix.lower() == ".py"
            )
            if (
                _is_post_qa_fix_loop
                and ((_is_second_py_fix_edit and _is_mlx_implementer_online()) or ctx.is_strict_test or wbc_bool_env("WBC_LEGACY_POST_QA_EDIT_NUDGE"))
                and not _edit_direct_override
                and not ctx.hook_is_subagent
                and not ctx.hook_is_btw
            ):
                _fix_loop_nudge = (
                    f"[🔁 BBB Post-QA Fix-Loop Nudge (`{fpath.name}`, edit#{_same_file_edit_cnt + 1} after pytest/ruff failure)]: "
                    f'Repeatedly editing `{fpath.name}` after a test/lint failure burns cloud turns. '
                    f'Auto-route to local Metal (`:9379`, $0.00): `body loop "fix {fpath.name}"` or `body implement "{raw_path}" -i "<instruction>"`.'
                )
                ctx.ephemeral_message = (
                    f"{ctx.ephemeral_message}\n{_fix_loop_nudge}"
                    if ctx.ephemeral_message
                    else _fix_loop_nudge
                )
            _edit_promo = evaluate_local_edit_test_promotion_gate(
                kind="single_file_edit",
                target_path=raw_path,
                old_snippet=_promo_old_snip,
                new_snippet=_promo_new_snip,
                is_subagent=ctx.hook_is_subagent,
                is_btw=ctx.hook_is_btw,
                is_exempt_meta=_edit_exempt_meta,
                direct_edit_override=_edit_direct_override,
                post_test_fix_loop=_is_post_qa_fix_loop,
                step_idx=int(ctx.step_idx or 0),
                mlx_online=_is_mlx_implementer_online(),
            )
            if _edit_promo.get("route_mode") == "promoted_offload":
                try:
                    _fast_record_reflex_gate_ledger_hit(
                        event_type="local_edit_test_promotion",
                        target=fpath.name,
                        raw_tokens_est=2400,
                        compressed_tokens_est=400,
                        session_id=ctx.conv_id,
                        bot_name=ctx.sensory_vector.proprioception.harness_name or "antigravity",
                        model_name=ctx.hook_model_str,
                        action_mode="promoted_offload",
                    )
                except Exception:
                    pass
        except Exception:
            pass
