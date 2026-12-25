"""Monolith-read recon and local-edit/test promotion gates for SpinalReflexGate."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_env, wbc_is_testing

from .features import embed_for_reflex_gate
from .gate_core import get_default_reflex_gate
from .idle_shadow import (
    _IDLE_EDIT_MAX_CHANGED_LINES,
    _estimate_changed_lines,
    _is_port_9379_available,
)
from .models import (
    StructuralSignals,
    _facade_attr,
    logger,
    resolve_repo_key,
)


def evaluate_monolith_read_recon_gate(
    *,
    session_read_count: int = 0,
    file_lines: int = 0,
    requested_span_lines: int = 0,
    has_bounds: bool = False,
    is_subagent: bool = False,
    is_btw: bool = False,
    is_exempt_meta: bool = False,
    is_heavy_root_model: bool = False,
    step_idx: int = 0,
    homeostatic_regime: str = "GREEN_ELASTIC",
    target_path: str = "",
    repo_key: str = "",
    observe_teacher: bool = True,
) -> dict[str, Any]:
    """
    Evaluate Phase 3 BBB/reflex gating for repeated `read_file` sessions (`>=10` reads)
    or monolith reads (`>300` lines), recommending `body scout` (local Metal, $0.00)
    or `wbc-scout` (`flash_lite`).
    """
    eligible = not is_subagent and not is_btw and not is_exempt_meta
    reads_n = max(0, int(session_read_count))
    repeated_reads = reads_n >= 10
    total_file_lines = max(0, int(file_lines))
    req_span = int(requested_span_lines)
    if total_file_lines <= 0:
        effective_lines = 0
    elif has_bounds and 0 < req_span < 999999:
        effective_lines = min(req_span, total_file_lines)
    else:
        effective_lines = total_file_lines
    monolith_raw = effective_lines > 300
    monolith_pressure = bool(
        is_heavy_root_model
        or homeostatic_regime != "GREEN_ELASTIC"
        or int(step_idx or 0) >= 6
        or repeated_reads
    )
    monolith_read = bool(monolith_raw and monolith_pressure)
    should_fire = bool(eligible and (repeated_reads or monolith_read))
    tier = 2 if (reads_n >= 25 or effective_lines > 800) else (1 if should_fire else 0)

    reasons: list[str] = []
    if repeated_reads:
        reasons.append(f"session_read_count={reads_n} >= 10")
    if monolith_read:
        reasons.append(f"effective_lines={effective_lines:,} > 300")
    reason = "; ".join(reasons)

    can_observe = bool(
        observe_teacher
        and eligible
        and (
            (not wbc_is_testing(include_pytest=True))
            or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
            or wbc_env("WBC_DATA_DIR", strip=True) is not None
        )
    )
    if can_observe:
        try:
            path_cls = _facade_attr("Path", Path)
            p = path_cls(target_path) if target_path else None
            suffix = p.suffix if p is not None else ".py"
            name = p.name if p is not None else "file"
            sig = StructuralSignals(
                file_lines=max(1, effective_lines),
                is_test_or_log=bool(
                    name.lower().startswith("test_")
                    or suffix.lower() in (".log", ".jsonl", ".err")
                ),
                thermal_pressure=1.0 if homeostatic_regime != "GREEN_ELASTIC" else 0.0,
                turn_depth=max(0, int(step_idx or 0)),
            )
            reads_bucket = "reads_ge_10" if repeated_reads else "reads_lt_10"
            lines_bucket = "lines_gt_300" if monolith_raw else "lines_le_300"
            pressure_bucket = "pressure_active" if monolith_pressure else "pressure_green"
            embed_fn = _facade_attr("embed_for_reflex_gate", embed_for_reflex_gate)
            get_gate_fn = _facade_attr("get_default_reflex_gate", get_default_reflex_gate)
            repo_fn = _facade_attr("resolve_repo_key", resolve_repo_key)
            feat = embed_fn(
                f"{suffix} | {name} | {reads_bucket} | {lines_bucket} | {pressure_bucket} | reads={reads_n}",
                signals=sig,
            )
            get_gate_fn().record_outcome(
                gate_id="monolith_read_recon_gate",
                features=feat,
                actual_local_ok=not should_fire,
                repo_key=repo_key or repo_fn(target_path) or "__global__",
                retrain=False,
            )
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            logger.debug("monolith_read_recon_gate observation skipped: %s", exc)

    return {
        "gate_id": "monolith_read_recon_gate",
        "fire": should_fire,
        "eligible": eligible,
        "repeated_reads": repeated_reads,
        "monolith_read": monolith_read,
        "effective_lines": effective_lines,
        "session_read_count": reads_n,
        "tier": tier,
        "reason": reason,
    }


_QA_LOOP_CMD_RE = re.compile(r"(?:^|[;&|\s/])(?:pytest|ruff)\b")


def evaluate_local_edit_test_promotion_gate(
    *,
    kind: str = "single_file_edit",
    target_path: str = "",
    changed_lines: int | None = None,
    old_snippet: str = "",
    new_snippet: str = "",
    command: str = "",
    session_qa_count: int = 0,
    is_subagent: bool = False,
    is_btw: bool = False,
    is_exempt_meta: bool = False,
    direct_edit_override: bool = False,
    post_test_fix_loop: bool = False,
    record_shadow: bool = True,
    step_idx: int = 0,
    mlx_online: bool | None = None,
    ledger_path: Path | None = None,
    shadow_log_path: Path | None = None,
) -> dict[str, Any]:
    """
    Evaluate Phase 4 Promotion Gate v2 routing for <=40L single-file edits (`local-dev`)
    and `pytest`/`ruff` verification runs (`local-qa`).
    """
    from whole_body_compute.local.shadow_ledger import is_task_promotion_eligible

    port_fn = _facade_attr("_is_port_9379_available", _is_port_9379_available)
    est_fn = _facade_attr("_estimate_changed_lines", _estimate_changed_lines)
    mlx_avail = port_fn() if mlx_online is None else bool(mlx_online)
    _can_record_shadow = bool(
        record_shadow
        and (
            (not wbc_is_testing(include_pytest=True))
            or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
            or wbc_env("WBC_DATA_DIR", strip=True) is not None
        )
    )

    if kind == "local_qa_loop":
        eligible = not is_subagent and not is_btw and not is_exempt_meta
        cmd = str(command or "").strip()
        already_local_qa = bool(
            re.search(r"\bbody\s+loop\b", cmd) or "local_qa.py" in cmd
        )
        qualifying = bool(
            eligible and cmd and _QA_LOOP_CMD_RE.search(cmd) and not already_local_qa
        )
        task_type = "tool_qa_log_triage"
        promotion_eligible = bool(
            is_task_promotion_eligible(
                task_type,
                ledger_path=ledger_path,
                shadow_log_path=shadow_log_path,
            )
        )
        if qualifying and promotion_eligible and mlx_avail:
            route_mode = "promoted_offload"
        elif qualifying:
            route_mode = "shadow_advisory"
        else:
            route_mode = "cloud_passthrough"
        return {
            "gate_id": "local_edit_test_promotion",
            "kind": "local_qa_loop",
            "qualifying": qualifying,
            "eligible": eligible,
            "changed_lines": 0,
            "max_lines": _IDLE_EDIT_MAX_CHANGED_LINES,
            "session_qa_count": max(0, int(session_qa_count)),
            "promotion_eligible": promotion_eligible,
            "mlx_online": mlx_avail,
            "route_mode": route_mode,
            "task_type": task_type,
            "recommended_command": "body loop" if qualifying else "",
        }

    eligible = (
        not is_subagent
        and not is_btw
        and not is_exempt_meta
        and not direct_edit_override
    )
    eff_changed_lines = (
        max(0, int(changed_lines))
        if changed_lines is not None
        else est_fn("", "", old_snippet, new_snippet)
    )
    is_mechanical_edit = bool(
        eligible
        and (old_snippet or new_snippet)
        and old_snippet != new_snippet
        and max(len(old_snippet), len(new_snippet)) < 1000
    )
    if eff_changed_lines == 0 and is_mechanical_edit:
        eff_changed_lines = 1
    qualifying = bool(
        eligible
        and (
            1 <= eff_changed_lines <= _IDLE_EDIT_MAX_CHANGED_LINES
            or (post_test_fix_loop and 1 <= eff_changed_lines <= _IDLE_EDIT_MAX_CHANGED_LINES * 2)
        )
    )

    diff_eligible = bool(
        is_task_promotion_eligible(
            "tool_single_file_diff",
            ledger_path=ledger_path,
            shadow_log_path=shadow_log_path,
            endpoint_tier="mlx_9379",
        )
    )
    offload_eligible = bool(
        is_task_promotion_eligible(
            "single_file_edit_offload",
            ledger_path=ledger_path,
            shadow_log_path=shadow_log_path,
            endpoint_tier="mlx_9379",
        )
    )
    # Demote cold single-file :9379 authoring out of promoted_offload: require an active
    # oracle-gated fix-loop plus post-epoch verified promotion on :9379.
    promotion_eligible = bool(post_test_fix_loop and (diff_eligible or offload_eligible))
    task_type = (
        "tool_single_file_diff"
        if (diff_eligible or not offload_eligible)
        else "single_file_edit_offload"
    )
    if qualifying and promotion_eligible and mlx_avail:
        route_mode = "promoted_offload"
    elif qualifying and post_test_fix_loop and mlx_avail:
        route_mode = "shadow_advisory"
    else:
        route_mode = "cloud_passthrough"

    # Never record fake port-open `actual_ok=bool(mlx_avail)` shadow evaluations on unverified
    # edit_file hooks; real single-file diff quality is measured via T3 polyglot oracles.
    _ = _can_record_shadow

    rec_cmd = (
        f'body loop "{target_path or "<file>"}"'
        if (qualifying and post_test_fix_loop)
        else ""
    )
    return {
        "gate_id": "local_edit_test_promotion",
        "kind": "single_file_edit",
        "qualifying": qualifying,
        "eligible": eligible,
        "changed_lines": eff_changed_lines,
        "max_lines": _IDLE_EDIT_MAX_CHANGED_LINES,
        "promotion_eligible": promotion_eligible,
        "mlx_online": mlx_avail,
        "route_mode": route_mode,
        "task_type": task_type,
        "recommended_command": rec_cmd,
    }
