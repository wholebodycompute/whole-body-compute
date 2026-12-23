# ruff: noqa: BLE001, S110, SIM102
"""Status summaries, CLI formatting, and BBB/promotion policy guards for SpinalReflexGate."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_env, wbc_is_testing

from .features import embed_for_reflex_gate
from .gate_core import (
    SpinalReflexGate,
    get_default_reflex_gate,
    record_shadow_evaluation_async,
)
from .idle_shadow import (
    _IDLE_EDIT_MAX_CHANGED_LINES,
    _estimate_changed_lines,
    _is_port_9379_available,
)
from .models import (
    FOVEAL_HANDS_CHAIN_EVENT_TYPES,
    REGISTERED_REFLEX_GATES,
    STATE_GRADUATED,
    STATE_SHADOW,
    StructuralSignals,
    _facade_attr,
    _facade_wbc_data_dir,
    _is_ephemeral_repo_key,
    logger,
    np,
    resolve_repo_key,
)


def record_foveal_hands_chain_observation(
    *,
    event_type: str,
    target: str = "",
    raw_tokens_est: int = 0,
    compressed_tokens_est: int = 0,
    latency_ms: float = 0.0,
    success: bool = True,
    repo_key: str = "__global__",
    session_id: str = "",
    dot_db_path: Path | str | None = None,
) -> bool:
    """Record a best-effort online shadow observation for `foveal_hands_chain`."""
    ev_type = str(event_type or "").strip()
    if ev_type not in FOVEAL_HANDS_CHAIN_EVENT_TYPES:
        return False

    in_test = wbc_is_testing(include_pytest=True)
    if (
        in_test
        and not wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
        and wbc_env("WBC_DATA_DIR", strip=True) is None
    ):
        return False

    try:
        raw_tok = max(0, int(raw_tokens_est or 0))
        comp_tok = max(0, int(compressed_tokens_est or 0))
        lat_ms = max(0.0, float(latency_ms or 0.0))
        clean_target = str(target or "unknown").strip()[:120]
        actual_ok = bool(success and (raw_tok >= comp_tok or raw_tok == 0))
        async_fn = _facade_attr("record_shadow_evaluation_async", record_shadow_evaluation_async)
        return async_fn(
            gate_id="foveal_hands_chain",
            text=f"{ev_type} | {clean_target}",
            actual_ok=actual_ok,
            signals=StructuralSignals(
                file_lines=max(1, raw_tok // 10) if raw_tok else 1,
                symbol_count=max(1, comp_tok // 10) if comp_tok else 1,
                exact_symbol_mention=(ev_type == "hands_ax_act"),
                recently_edited=(ev_type == "hands_tactile"),
                is_test_or_log=False,
            ),
            repo_key=str(repo_key or "__global__"),
            model_name="eyes+hands",
            latency_ms=lat_ms,
            sample_key=f"{ev_type}:{clean_target[:80]}",
            dot_db_path=dot_db_path,
            metadata={
                "event_type": ev_type,
                "target": clean_target,
                "raw_tokens_est": raw_tok,
                "compressed_tokens_est": comp_tok,
                "tokens_saved": max(0, raw_tok - comp_tok),
                "session_id": str(session_id or "")[:64],
            },
        )
    except Exception:
        return False


def get_reflex_gate_status_summary(
    db_path: Path | str | None = None,
    dot_db_path: Path | str | None = None,
) -> dict[str, object]:
    """
    Non-invasively inspect reflex_gates.sqlite and dot_memory.db shadow evaluations
    for `body shield` and `body doctor`. Does not create database files if absent.
    """
    path_cls = _facade_attr("Path", Path)
    shadow_evals: dict[str, object] = {"exists": False, "total_evaluations": 0, "gates": {}}
    try:
        from whole_body_compute.local.dot_memory import (
            get_shadow_evaluation_summary_readonly,
        )

        resolved_dot = path_cls(dot_db_path) if dot_db_path is not None else None
        shadow_evals = get_shadow_evaluation_summary_readonly(db_path=resolved_dot)
    except Exception:
        pass
    shadow_total = int(shadow_evals.get("total_evaluations", 0) or 0)

    resolved = path_cls(db_path) if db_path is not None else (_facade_wbc_data_dir() / "reflex_gates.sqlite")
    if not resolved.is_file():
        standby_tag = (
            f"reflex:standby (0/50 • {shadow_total} shadow)"
            if shadow_total > 0
            else "reflex:standby (0/50)"
        )
        return {
            "initialized": False,
            "pending_scouts": 0,
            "pending_stdout_compactions": 0,
            "gates": [],
            "shadow_evaluations": shadow_evals,
            "short_tag": standby_tag,
        }
    gate_cls = _facade_attr("SpinalReflexGate", SpinalReflexGate)
    gate = gate_cls(db_path=resolved, read_only=True)
    try:
        metrics = gate.list_all_metrics()
        pending = gate.count_pending_scouts()
        pending_stdout = gate.count_pending_stdout_compactions()
        min_samples = gate.min_samples
    finally:
        gate.close()

    graduated = len({m.gate_id for m in metrics if m.state == STATE_GRADUATED})
    total_samples = sum(m.sample_count for m in metrics)
    if graduated > 0:
        best_cv = max((m.cv_accuracy for m in metrics if m.state == STATE_GRADUATED), default=0.0)
        short_tag = f"reflex:{graduated} graduated ({best_cv * 100:.1f}% CV)"
    else:
        top_cnt = max((m.sample_count for m in metrics), default=0)
        short_tag = f"reflex:shadow ({top_cnt}/{min_samples})"
    if shadow_total > 0:
        short_tag = f"{short_tag} • {shadow_total} shadow"

    return {
        "initialized": True,
        "pending_scouts": pending,
        "pending_stdout_compactions": pending_stdout,
        "total_samples": total_samples,
        "min_samples": min_samples,
        "gates": [
            {
                "gate_id": m.gate_id,
                "repo_key": m.repo_key,
                "state": m.state,
                "sample_count": m.sample_count,
                "cv_accuracy": round(m.cv_accuracy, 4),
                "false_local_rate": round(m.false_local_rate, 4),
                "consecutive_misses": m.consecutive_misses,
            }
            for m in metrics
        ],
        "shadow_evaluations": shadow_evals,
        "short_tag": short_tag,
    }


def format_reflex_gate_status_lines(
    summary: dict | None = None,
    *,
    min_display_samples: int = 10,
    verbose: bool = False,
) -> list[str]:
    """Render a compact SpinalReflexGate status section for `body savings`, `body shield`, and `body doctor`."""
    summary_fn = _facade_attr("get_reflex_gate_status_summary", get_reflex_gate_status_summary)
    data = summary if summary is not None else summary_fn()
    gates = data.get("gates") or []
    shadow_evals = data.get("shadow_evaluations") or {}
    shadow_total = int(shadow_evals.get("total_evaluations", 0) or 0) if isinstance(shadow_evals, dict) else 0
    if not data.get("initialized") or not gates:
        if shadow_total > 0 and isinstance(shadow_evals, dict):
            s_gates = shadow_evals.get("gates") or {}
            parts = [
                f"{gid}={int(info.get('count', 0))} (agree {float(info.get('agreement_rate', 0.0)) * 100:.0f}%)"
                for gid, info in sorted(s_gates.items())
                if isinstance(info, dict)
            ]
            return [
                "🧠 SpinalReflexGate: standby (no graduated gates yet)",
                f"  • shadow_eval [dot_memory.db]: {', '.join(parts)}",
            ]
        return ["🧠 SpinalReflexGate: standby (no gates recorded yet)"]
    min_samples = int(data.get("min_samples", 50))
    lines = [f"🧠 SpinalReflexGate Status (min_samples={min_samples}):"]
    present_base_gate_ids = {str(g.get("gate_id", "")).split("@", 1)[0] for g in gates}
    hidden_low_sample = 0
    for g in gates:
        repo_key = str(g.get("repo_key", "__global__"))
        state = str(g.get("state", STATE_SHADOW))
        sample_count = int(g.get("sample_count", 0))
        if not verbose and repo_key != "__global__" and state == STATE_SHADOW:
            if _is_ephemeral_repo_key(repo_key) or sample_count < min_display_samples:
                hidden_low_sample += 1
                continue
        cv_pct = float(g.get("cv_accuracy", 0.0)) * 100.0
        lines.append(
            f"  • {g.get('gate_id', 'unknown')} [{repo_key}] | "
            f"{state} | {sample_count}/{min_samples} | "
            f"CV={cv_pct:.1f}% | misses={int(g.get('consecutive_misses', 0))}"
        )
    for reg_gate_id, _ in REGISTERED_REFLEX_GATES:
        if reg_gate_id not in present_base_gate_ids:
            lines.append(
                f"  • {reg_gate_id} [__global__] | {STATE_SHADOW} | 0/{min_samples} | CV=0.0% | misses=0"
            )
    if shadow_total > 0 and isinstance(shadow_evals, dict):
        s_gates = shadow_evals.get("gates") or {}
        if isinstance(s_gates, dict) and s_gates:
            parts = [
                f"{gid}={int(info.get('count', 0))} (agree {float(info.get('agreement_rate', 0.0)) * 100:.0f}%)"
                for gid, info in sorted(s_gates.items())
                if isinstance(info, dict)
            ]
            if parts:
                lines.append(f"  • shadow_eval [dot_memory.db]: {', '.join(parts)}")
    if hidden_low_sample > 0:
        lines.append(
            f"  • (+{hidden_low_sample} low-sample/ephemeral shadow repos < {min_display_samples} samples)"
        )
    return lines


def _normalize_snowball_model_slug(model: str) -> str:
    """Map bare Antigravity model tier names to canonical `proxy.pricing` slugs."""
    raw = str(model or "").strip()
    low = raw.lower()
    if low == "carbon":
        return "gemini-4-carbon"
    if low == "neon":
        return "gemini-4-neon"
    if low == "hydrogen":
        return "gemini-4-hydrogen"
    if low == "helium":
        return "gemini-4-helium"
    if low in ("flash", "flash_lite", "flash-lite"):
        return "gemini-3.5-flash-lite"
    return raw


FRESH_THREAD_BASELINE_TOKENS = 5_000


def compute_avoidable_carry_usd(
    latest_ctx: int = 0,
    active_model: str = "",
) -> float:
    """
    Compute per-turn avoidable cached-context carry cost in USD:
    `max(0, latest_ctx - 25_000) * cr_rate_cliff / 1_000_000`,
    applying the Anthropic `>200K` 2x long-context pricing cliff via `proxy/pricing.py`.
    """
    from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing

    ctx_tokens = max(0, int(latest_ctx or 0))
    if ctx_tokens <= 25_000:
        return 0.0
    norm_model = _normalize_snowball_model_slug(active_model)
    _, _, cr_rate_cliff, _ = lookup_proxy_model_pricing(
        norm_model,
        prompt_tokens=ctx_tokens,
        apply_long_context_cliff=True,
    )
    return max(0, ctx_tokens - 25_000) * float(cr_rate_cliff) / 1_000_000.0


def provider_cache_ttl_sec(model: str = "") -> int:
    """Return the typical prompt-cache warm TTL in seconds for `model`'s provider."""
    slug = str(model or "").strip().lower()
    if "gemini" in slug:
        return 600
    return 300


def estimate_cache_warmth(
    *,
    age_sec: float | None,
    model: str = "",
    last_turn_cache_read_tokens: int = 0,
    last_turn_input_tokens: int = 0,
    turn_count: int = 0,
) -> dict[str, Any]:
    """Determine whether the next turn on a thread is expected to hit prompt cache.

    Combines empirical last-turn cache telemetry (`last_turn_cache_read_tokens` /
    `last_turn_input_tokens`) with provider cache TTL vs thread idle `age_sec`.
    """
    ttl = provider_cache_ttl_sec(model)
    last_in = max(0, int(last_turn_input_tokens or 0))
    last_cr = max(0, int(last_turn_cache_read_tokens or 0))
    turns = max(0, int(turn_count or 0))
    verified = last_in > 0
    within_ttl = age_sec is not None and 0.0 <= float(age_sec) <= float(ttl)

    if verified:
        if last_cr > 0:
            is_warm = within_ttl
        elif turns >= 2:
            # Multi-turn thread whose latest API call got 0 cache hits -> treat as cold.
            is_warm = False
        else:
            # Turn 1 just seeded the cache; warm until TTL elapses.
            is_warm = within_ttl
    else:
        is_warm = within_ttl

    return {
        "cache_warm": bool(is_warm),
        "cache_state": "warm" if is_warm else "cold",
        "cache_verified": bool(verified),
        "cache_ttl_sec": int(ttl),
    }


def compute_marginal_turn_cost(
    latest_ctx: int = 0,
    active_model: str = "",
    *,
    fresh_ctx: int = FRESH_THREAD_BASELINE_TOKENS,
    cache_warm: bool | None = None,
) -> dict[str, float | int | bool]:
    """
    Compute marginal input cost of the next message at `latest_ctx` tokens vs a fresh thread
    (`fresh_ctx` tokens, default 5,000 when no empirical harness baseline is supplied),
    returning uncached (cold/cache-miss), cached (warm cache-read), and effective costs,
    multiplier vs fresh, and estimated 10-message savings.
    """
    from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing

    ctx_tokens = max(0, int(latest_ctx or 0))
    base_tokens = max(1, int(fresh_ctx or FRESH_THREAD_BASELINE_TOKENS))
    norm_model = _normalize_snowball_model_slug(active_model)
    in_rate, _, cr_rate, _ = lookup_proxy_model_pricing(
        norm_model,
        prompt_tokens=ctx_tokens,
        apply_long_context_cliff=True,
    )
    fresh_in_rate, _, fresh_cr_rate, _ = lookup_proxy_model_pricing(
        norm_model,
        prompt_tokens=base_tokens,
        apply_long_context_cliff=True,
    )
    next_uncached_usd = ctx_tokens * float(in_rate) / 1_000_000.0
    next_cached_usd = ctx_tokens * float(cr_rate) / 1_000_000.0
    fresh_uncached_usd = base_tokens * float(fresh_in_rate) / 1_000_000.0
    fresh_cached_usd = base_tokens * float(fresh_cr_rate) / 1_000_000.0
    if fresh_uncached_usd > 0.0:
        multiplier = next_uncached_usd / fresh_uncached_usd
    elif ctx_tokens > 0:
        multiplier = ctx_tokens / base_tokens
    else:
        multiplier = 1.0
    save_10_uncached_usd = max(0.0, (next_uncached_usd - fresh_uncached_usd) * 10.0)
    save_10_cached_usd = max(0.0, (next_cached_usd - fresh_cached_usd) * 10.0)
    is_warm = bool(cache_warm) if cache_warm is not None else False
    next_effective_usd = next_cached_usd if is_warm else next_uncached_usd
    fresh_effective_usd = fresh_cached_usd if is_warm else fresh_uncached_usd
    save_10_effective_usd = save_10_cached_usd if is_warm else save_10_uncached_usd
    return {
        "next_msg_uncached_usd": round(next_uncached_usd, 6),
        "next_msg_cached_usd": round(next_cached_usd, 6),
        "next_msg_effective_usd": round(next_effective_usd, 6),
        "fresh_msg_uncached_usd": round(fresh_uncached_usd, 6),
        "fresh_msg_cached_usd": round(fresh_cached_usd, 6),
        "fresh_msg_effective_usd": round(fresh_effective_usd, 6),
        "fresh_multiplier": round(multiplier, 1),
        "save_10_msgs_uncached_usd": round(save_10_uncached_usd, 4),
        "save_10_msgs_cached_usd": round(save_10_cached_usd, 4),
        "save_10_msgs_effective_usd": round(save_10_effective_usd, 4),
        "fresh_baseline_tokens": base_tokens,
        "cache_warm": is_warm,
    }


def build_context_snowball_features(
    *,
    latest_ctx: int = 0,
    active_turns: int = 0,
    subagent_calls: int = 0,
) -> np.ndarray:
    """Build the 136-dim feature vector for `context_snowball_guard`."""
    latest_ctx_int = max(0, int(latest_ctx))
    active_turns_int = max(0, int(active_turns))
    subagent_calls_int = max(0, int(subagent_calls))
    ctx_bucket = (
        "ctx_ge_150k"
        if latest_ctx_int >= 150_000
        else (
            "ctx_ge_100k"
            if latest_ctx_int >= 100_000
            else ("ctx_ge_60k" if latest_ctx_int >= 60_000 else "ctx_lt_60k")
        )
    )
    turns_bucket = (
        "turns_ge_45"
        if active_turns_int >= 45
        else (
            "turns_ge_30"
            if active_turns_int >= 30
            else ("turns_ge_15" if active_turns_int >= 15 else "turns_lt_15")
        )
    )
    subagent_bucket = "subagents_0" if subagent_calls_int == 0 else "subagents_ge_1"
    sig = StructuralSignals(
        file_lines=max(1, latest_ctx_int // 20),
        turn_depth=active_turns_int,
        thermal_pressure=(
            1.0 if latest_ctx_int >= 150_000 else (0.5 if latest_ctx_int >= 100_000 else 0.0)
        ),
    )
    embed_fn = _facade_attr("embed_for_reflex_gate", embed_for_reflex_gate)
    return embed_fn(
        f"context_snowball | {ctx_bucket} | {turns_bucket} | {subagent_bucket} "
        f"| ctx={latest_ctx_int // 1000}k | turns={active_turns_int} | subagents={subagent_calls_int}",
        signals=sig,
    )


def record_context_snowball_outcome(
    *,
    latest_ctx: int = 0,
    active_turns: int = 0,
    subagent_calls: int = 0,
    mitigated: bool,
    repo_key: str = "__global__",
    retrain: bool = False,
) -> bool:
    """
    Record a causal outcome observation for `context_snowball_guard` into `reflex_gates.sqlite`.
    `mitigated=True` means compaction or subagent delegation occurred after the guard fired;
    `mitigated=False` means root context bloat continued without mitigation.
    """
    can_observe = bool(
        (not wbc_is_testing(include_pytest=True))
        or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
        or wbc_env("WBC_DATA_DIR", strip=True) is not None
    )
    if not can_observe:
        return False
    try:
        feat_fn = _facade_attr("build_context_snowball_features", build_context_snowball_features)
        get_gate_fn = _facade_attr("get_default_reflex_gate", get_default_reflex_gate)
        feat = feat_fn(
            latest_ctx=latest_ctx,
            active_turns=active_turns,
            subagent_calls=subagent_calls,
        )
        get_gate_fn().record_outcome(
            gate_id="context_snowball_guard",
            features=feat,
            actual_local_ok=bool(mitigated),
            repo_key=(repo_key or "__global__").strip() or "__global__",
            retrain=retrain,
        )
        return True
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        logger.debug("context_snowball_guard outcome skipped: %s", exc)
        return False


def evaluate_context_snowball_guard(
    *,
    latest_ctx: int = 0,
    active_turns: int = 0,
    subagent_calls: int = 0,
    active_model: str = "",
    same_file_edit_churn: int = 0,
    dctx_3t: int = 0,
    is_subagent: bool = False,
    is_btw: bool = False,
    repo_key: str = "__global__",
    observe_teacher: bool = True,
) -> dict[str, Any]:
    """
    Evaluate Context Snowball Guard v2 deterministic thresholds for a root non-/btw session:
      - Tier 1 (Delegation Knee): `latest_ctx >= 100_000` AND (`carry_usd >= 0.045`
        OR `same_file_edit_churn >= 3` OR (`latest_ctx >= 140_000 and dctx_3t >= 800`)).
      - Tier 2 (Pre-Cliff & High-Carry Flush Gate): `latest_ctx >= 175_000`
        OR (`carry_usd >= 0.075 and latest_ctx >= 135_000`) OR `active_turns >= 70`.
    """
    eligible = not is_subagent and not is_btw
    ctx_i = max(0, int(latest_ctx or 0))
    turns_i = max(0, int(active_turns or 0))
    churn_i = max(0, int(same_file_edit_churn or 0))
    dctx_i = int(dctx_3t or 0)
    carry_usd = compute_avoidable_carry_usd(ctx_i, active_model)
    marginal = compute_marginal_turn_cost(ctx_i, active_model)

    tier2_ctx = ctx_i >= 175_000
    tier2_carry = carry_usd >= 0.075 and ctx_i >= 135_000
    tier2_turns = turns_i >= 70
    tier2_hit = bool(eligible and (tier2_ctx or tier2_carry or tier2_turns))

    tier1_carry = carry_usd >= 0.045
    tier1_churn = churn_i >= 3
    tier1_light_vel = ctx_i >= 140_000 and dctx_i >= 800
    tier1_hit = bool(
        eligible and ctx_i >= 100_000 and (tier1_carry or tier1_churn or tier1_light_vel)
    )

    tier = 2 if tier2_hit else (1 if tier1_hit else 0)
    should_fire = bool(tier > 0)
    over_ctx = bool(ctx_i >= 100_000 and (tier1_hit or tier2_ctx or tier2_carry))
    over_turns = bool(tier2_turns)

    reasons: list[str] = []
    if tier2_hit:
        if tier2_ctx:
            reasons.append(f"latest_ctx={ctx_i:,} >= 175,000")
        if tier2_carry:
            reasons.append(f"carry_usd=${carry_usd:.3f} >= $0.075 (ctx={ctx_i:,} >= 135,000)")
        if tier2_turns:
            reasons.append(f"active_turns={turns_i} >= 70")
    elif tier1_hit:
        if tier1_carry:
            reasons.append(f"carry_usd=${carry_usd:.3f} >= $0.045 (ctx={ctx_i:,} >= 100,000)")
        if tier1_churn:
            reasons.append(f"same_file_edit_churn={churn_i} >= 3 (ctx={ctx_i:,} >= 100,000)")
        if tier1_light_vel:
            reasons.append(f"ctx={ctx_i:,} >= 140,000 & dCtx_3t={dctx_i:,} >= 800")
    reason = "; ".join(reasons)

    # Phase 3 (Context Snowball Guard v2): Retire tautological
    # `actual_local_ok = not should_fire` writes to `context_snowball_guard` so the
    # deterministic guard never collides with causal mitigation outcomes logged by
    # `record_context_snowball_outcome(mitigated=...)`.
    _ = (observe_teacher, repo_key)

    return {
        "gate_id": "context_snowball_guard",
        "fire": should_fire,
        "tier": tier,
        "eligible": eligible,
        "over_ctx": over_ctx,
        "over_turns": over_turns,
        "carry_usd": round(carry_usd, 6),
        **marginal,
        "same_file_edit_churn": churn_i,
        "dctx_3t": dctx_i,
        "reason": reason,
    }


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
