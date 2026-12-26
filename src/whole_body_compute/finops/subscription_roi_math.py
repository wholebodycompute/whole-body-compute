"""
Open-Core Subscription ROI Math Engine (`Accepted Work / $100`).

Measures pytest-verified accepted tasks per `$100/mo` of subscription cost across
Claude Max (`claude_code`), Google AI Ultra (`antigravity`), and ChatGPT Business/Pro
(`codex`), decomposing API-equivalent dollar multiples into productive work vs.
`cache_read` snowball bloat, monster-file read bloat, and failed-rollout drag.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing


@dataclass(frozen=True)
class SubscriptionPlanQuotaSpec:
    """Quota envelope and normalization parameters for a flat-rate AI coding plan."""

    plan_id: str
    plan_label: str
    ecosystem: str
    harness: str
    monthly_usd: float
    cap_5h_api_equiv_usd: float
    cap_weekly_api_equiv_usd: float
    weeks_per_month: float = 4.33
    workweek_duty_cycle: float = 0.45

    @property
    def seats_per_100_usd(self) -> float:
        return (100.0 / self.monthly_usd) if self.monthly_usd > 0.0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seats_per_100_usd"] = round(self.seats_per_100_usd, 4)
        return data


DEFAULT_SUBSCRIPTION_PLANS: dict[str, SubscriptionPlanQuotaSpec] = {
    "claude_pro_20": SubscriptionPlanQuotaSpec(
        "claude_pro_20", "Claude Pro ($20/mo)", "claude_pro", "claude_code", 20.0, 6.25, 35.0
    ),
    "claude_max_5x_100": SubscriptionPlanQuotaSpec(
        "claude_max_5x_100", "Claude Max 5x ($100/mo)", "claude_max", "claude_code", 100.0, 35.0, 140.0
    ),
    "claude_max_20x_200": SubscriptionPlanQuotaSpec(
        "claude_max_20x_200", "Claude Max 20x ($200/mo)", "claude_max", "claude_code", 200.0, 140.0, 560.0
    ),
    "xai_supergrok_30": SubscriptionPlanQuotaSpec(
        "xai_supergrok_30", "SuperGrok ($30/mo, weekly-only)", "xai_supergrok", "grok_build", 30.0, 0.0, 62.5
    ),
    "google_ai_ultra_5x_100": SubscriptionPlanQuotaSpec(
        "google_ai_ultra_5x_100", "Google AI Ultra 5x ($100/mo)", "google_ai_ultra", "antigravity", 100.0, 40.0, 160.0
    ),
    "google_ai_ultra_20x_200": SubscriptionPlanQuotaSpec(
        "google_ai_ultra_20x_200", "Google AI Ultra 20x ($200/mo)", "google_ai_ultra", "antigravity", 200.0, 160.0, 640.0
    ),
    "chatgpt_business_codex_30": SubscriptionPlanQuotaSpec(
        "chatgpt_business_codex_30", "ChatGPT Business Codex ($30/seat, $100-pool)", "chatgpt_codex", "codex", 30.0, 15.0, 45.0
    ),
    "chatgpt_pro_codex_200": SubscriptionPlanQuotaSpec(
        "chatgpt_pro_codex_200", "ChatGPT Pro Codex ($200/mo)", "chatgpt_codex", "codex", 200.0, 120.0, 480.0
    ),
}


@dataclass(frozen=True)
class RolloutAttemptMetrics:
    """Single task rollout metrics with exact token conservation and API-equiv breakdown."""

    task_id: str
    instance_id: str
    arm_id: str
    model: str
    accepted: bool
    turns: int
    wall_seconds: float
    uncached_input_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    output_tokens: int
    total_tokens: int
    productive_tokens: int
    cache_read_snowball_tokens: int
    tool_and_read_bloat_tokens: int
    bloat_tokens: int
    bloat_share_pct: float
    cache_read_snowball_pct: float
    api_equiv_usd: float
    uncached_list_usd: float
    productive_api_equiv_usd: float
    bloat_api_equiv_usd: float
    failure_mode: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _allocate_productive_buckets(
    u_in: int, cw: int, cr: int, out: int,
    productive_tokens: int | None, prod_in: int, prod_cr: int, prod_out: int,
) -> tuple[int, int, int, int, int]:
    """Return `(prod_total, prod_u_in, prod_cw, prod_cr, prod_out)` conserving bounds."""
    total_tokens = u_in + cw + cr + out
    fresh_pool = u_in + cw
    has_hints = prod_in > 0 or prod_cr > 0 or prod_out > 0

    if productive_tokens is None:
        p_fresh = min(fresh_pool, max(0, int(prod_in)))
        p_u_in = min(u_in, p_fresh)
        p_cw = p_fresh - p_u_in
        p_cr, p_out = min(cr, max(0, int(prod_cr))), min(out, max(0, int(prod_out)))
        return p_u_in + p_cw + p_cr + p_out, p_u_in, p_cw, p_cr, p_out

    prod_tok = max(0, min(total_tokens, int(productive_tokens)))
    if prod_tok == 0 or total_tokens == 0:
        return 0, 0, 0, 0, 0
    if prod_tok == total_tokens:
        return total_tokens, u_in, cw, cr, out

    if has_hints:
        p_fresh, p_cr, p_out = min(fresh_pool, max(0, int(prod_in))), min(cr, max(0, int(prod_cr))), min(out, max(0, int(prod_out)))
        hint_sum = p_fresh + p_cr + p_out
        if hint_sum > prod_tok and hint_sum > 0:
            scale = prod_tok / hint_sum
            p_fresh = min(fresh_pool, int(p_fresh * scale))
            p_cr = min(cr, int(p_cr * scale))
            p_out = min(out, int(p_out * scale))
            rem = prod_tok - (p_fresh + p_cr + p_out)
            add_fresh = min(fresh_pool - p_fresh, rem)
            p_fresh += add_fresh
            rem -= add_fresh
            add_out = min(out - p_out, rem)
            p_out += add_out
            rem -= add_out
            p_cr = min(cr, p_cr + rem)
        elif hint_sum < prod_tok:
            rem = prod_tok - hint_sum
            add_fresh = min(fresh_pool - p_fresh, rem)
            p_fresh += add_fresh
            rem -= add_fresh
            add_out = min(out - p_out, rem)
            p_out += add_out
            p_cr = min(cr, p_cr + (rem - add_out))
        p_u_in = min(u_in, p_fresh)
        return p_u_in + (p_fresh - p_u_in) + p_cr + p_out, p_u_in, p_fresh - p_u_in, p_cr, p_out

    ratio = prod_tok / total_tokens
    caps = (u_in, cw, out, cr)
    buckets = [min(cap, int(cap * ratio)) for cap in caps]
    rem = prod_tok - sum(buckets)
    for idx, cap in enumerate(caps):
        if rem <= 0:
            break
        take = min(cap - buckets[idx], rem)
        buckets[idx] += take
        rem -= take
    p_u_in, p_cw, p_out, p_cr = buckets
    return p_u_in + p_cw + p_cr + p_out, p_u_in, p_cw, p_cr, p_out


def compute_rollout_attempt_metrics(
    *,
    task_id: str,
    instance_id: str,
    arm_id: str,
    model: str,
    accepted: bool,
    turns: int,
    wall_seconds: float,
    uncached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    output_tokens: int = 0,
    productive_input_tokens: int = 0,
    productive_cache_carry_tokens: int = 0,
    productive_output_tokens: int = 0,
    productive_tokens: int | None = None,
    per_turn_usage: Sequence[Mapping[str, int]] | None = None,
    failure_mode: str = "",
) -> RolloutAttemptMetrics:
    """Compute rollout token conservation and API-equivalent cost decomposition.

    When `per_turn_usage` is supplied (sequence of dicts with `uncached_input_tokens`,
    `cache_write_tokens`, `cache_read_tokens`, `output_tokens`), each turn is priced at
    its own prompt size so sessions that ramp across the >200K cliff are not diluted by
    averaging tokens across turns.
    """
    u_in, cw, cr, out = (
        max(0, int(uncached_input_tokens)),
        max(0, int(cache_write_tokens)),
        max(0, int(cache_read_tokens)),
        max(0, int(output_tokens)),
    )

    if per_turn_usage:
        raw_api_usd = 0.0
        raw_uncached_usd = 0.0
        u_cost = cw_cost = cr_cost = out_cost = 0.0
        u_tok_t = cw_tok_t = cr_tok_t = out_tok_t = 0
        for turn in per_turn_usage:
            t_u = max(0, int(turn.get("uncached_input_tokens") or 0))
            t_cw = max(0, int(turn.get("cache_write_tokens") or 0))
            t_cr = max(0, int(turn.get("cache_read_tokens") or 0))
            t_out = max(0, int(turn.get("output_tokens") or 0))
            t_prompt = t_u + t_cw + t_cr
            ti, tcw, tcr, to = lookup_proxy_model_pricing(model, prompt_tokens=t_prompt)
            tu_usd = (t_u * ti) / 1_000_000.0
            tcw_usd = (t_cw * tcw) / 1_000_000.0
            tcr_usd = (t_cr * tcr) / 1_000_000.0
            to_usd = (t_out * to) / 1_000_000.0
            raw_api_usd += tu_usd + tcw_usd + tcr_usd + to_usd
            raw_uncached_usd += (t_prompt * ti + t_out * to) / 1_000_000.0
            u_cost += tu_usd
            cw_cost += tcw_usd
            cr_cost += tcr_usd
            out_cost += to_usd
            u_tok_t += t_u
            cw_tok_t += t_cw
            cr_tok_t += t_cr
            out_tok_t += t_out
        if u_tok_t + cw_tok_t + cr_tok_t + out_tok_t > 0:
            u_in, cw, cr, out = u_tok_t, cw_tok_t, cr_tok_t, out_tok_t
        total_tokens = u_in + cw + cr + out
        prod_tok, p_u_in, p_cw, p_cr, p_out = _allocate_productive_buckets(
            u_in, cw, cr, out, productive_tokens, productive_input_tokens, productive_cache_carry_tokens, productive_output_tokens
        )
        api_equiv_usd = round(raw_api_usd, 6)
        uncached_list_usd = round(raw_uncached_usd, 6)
        if p_u_in == u_tok_t and p_cw == cw_tok_t and p_cr == cr_tok_t and p_out == out_tok_t:
            prod_api_raw = raw_api_usd
        else:
            prod_api_raw = (
                (p_u_in * (u_cost / u_tok_t) if u_tok_t > 0 else 0.0)
                + (p_cw * (cw_cost / cw_tok_t) if cw_tok_t > 0 else 0.0)
                + (p_cr * (cr_cost / cr_tok_t) if cr_tok_t > 0 else 0.0)
                + (p_out * (out_cost / out_tok_t) if out_tok_t > 0 else 0.0)
            )
        productive_api_equiv_usd = round(min(api_equiv_usd, prod_api_raw), 6)
        bloat_api_equiv_usd = round(max(0.0, api_equiv_usd - productive_api_equiv_usd), 6)
    else:
        total_tokens = u_in + cw + cr + out
        prod_tok, p_u_in, p_cw, p_cr, p_out = _allocate_productive_buckets(
            u_in, cw, cr, out, productive_tokens, productive_input_tokens, productive_cache_carry_tokens, productive_output_tokens
        )
        eff_prompt_tokens = (u_in + cw + cr) // max(1, int(turns))
        in_p, cw_p, cr_p, out_p = lookup_proxy_model_pricing(model, prompt_tokens=eff_prompt_tokens)
        api_equiv_usd = round((u_in * in_p + cw * cw_p + cr * cr_p + out * out_p) / 1_000_000.0, 6)
        uncached_list_usd = round(((u_in + cw + cr) * in_p + out * out_p) / 1_000_000.0, 6)
        prod_api_raw = (p_u_in * in_p + p_cw * cw_p + p_cr * cr_p + p_out * out_p) / 1_000_000.0
        productive_api_equiv_usd = round(min(api_equiv_usd, prod_api_raw), 6)
        bloat_api_equiv_usd = round(max(0.0, api_equiv_usd - productive_api_equiv_usd), 6)

    bloat_tokens = max(0, total_tokens - prod_tok)
    snowball_tokens = min(bloat_tokens, max(0, cr - p_cr))
    tool_and_read_bloat_tokens = bloat_tokens - snowball_tokens

    bloat_share_pct = round((bloat_tokens / total_tokens) * 100.0, 2) if total_tokens > 0 else 0.0
    snowball_pct = round((snowball_tokens / total_tokens) * 100.0, 2) if total_tokens > 0 else 0.0

    return RolloutAttemptMetrics(
        task_id=task_id, instance_id=instance_id, arm_id=arm_id, model=model,
        accepted=bool(accepted), turns=max(0, int(turns)),
        wall_seconds=round(max(0.0, float(wall_seconds)), 3),
        uncached_input_tokens=u_in, cache_write_tokens=cw, cache_read_tokens=cr, output_tokens=out,
        total_tokens=total_tokens, productive_tokens=prod_tok,
        cache_read_snowball_tokens=snowball_tokens, tool_and_read_bloat_tokens=tool_and_read_bloat_tokens,
        bloat_tokens=bloat_tokens, bloat_share_pct=bloat_share_pct, cache_read_snowball_pct=snowball_pct,
        api_equiv_usd=api_equiv_usd, uncached_list_usd=uncached_list_usd,
        productive_api_equiv_usd=productive_api_equiv_usd, bloat_api_equiv_usd=bloat_api_equiv_usd,
        failure_mode=failure_mode,
    )


@dataclass(frozen=True)
class PlanAcceptedWorkScorecard:
    """Plan-normalized accepted-work throughput, quota consumption, and vanity-multiple audit."""

    plan_id: str
    plan_label: str
    ecosystem: str
    harness: str
    arm_id: str
    model: str
    monthly_usd: float
    seats_per_100_usd: float
    cap_5h_api_equiv_usd: float
    cap_weekly_api_equiv_usd: float
    weeks_per_month: float
    workweek_duty_cycle: float
    total_tasks: int
    accepted_tasks: int
    failed_tasks: int
    acceptance_rate_pct: float
    zero_accepted: bool
    total_tokens: int
    productive_tokens: int
    bloat_tokens: int
    cache_read_snowball_tokens: int
    tool_and_read_bloat_tokens: int
    bloat_share_pct: float
    cache_read_snowball_pct: float
    total_api_equiv_usd: float
    total_uncached_list_usd: float
    productive_api_equiv_usd: float
    bloat_api_equiv_usd: float
    failed_rollout_drag_usd: float
    api_equiv_usd_per_attempted_task: float
    api_equiv_usd_per_accepted_task: float
    quota_5h_pct_per_accepted_task: float
    quota_weekly_pct_per_accepted_task: float
    accepted_tasks_per_5h_window: float
    accepted_tasks_per_weekly_window: float
    accepted_tasks_per_month_ceiling: float
    accepted_tasks_per_100_sub_month_ceiling: float
    accepted_tasks_per_100_sub_month_workweek: float
    effective_sub_usd_per_accepted_task_ceiling: float
    effective_sub_usd_per_accepted_task_workweek: float
    ceiling_api_equiv_multiple: float
    productive_value_multiple_ceiling: float
    vanity_multiple_inflation_factor: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_plan_accepted_work_roi(
    attempts: Sequence[RolloutAttemptMetrics],
    plan: SubscriptionPlanQuotaSpec,
    *,
    arm_id: str = "",
    model: str = "",
) -> PlanAcceptedWorkScorecard:
    """Aggregate rollout attempts into a plan-normalized Accepted Work / $100 scorecard."""
    total_tasks = len(attempts)
    accepted_tasks = sum(1 for a in attempts if a.accepted)
    failed_tasks = total_tasks - accepted_tasks
    zero_accepted = accepted_tasks == 0
    acceptance_rate_pct = round((accepted_tasks / total_tasks) * 100.0, 2) if total_tasks > 0 else 0.0

    total_tokens = sum(a.total_tokens for a in attempts)
    productive_tokens = sum(a.productive_tokens for a in attempts)
    bloat_tokens = sum(a.bloat_tokens for a in attempts)
    snowball_tokens = sum(a.cache_read_snowball_tokens for a in attempts)
    tool_bloat_tokens = sum(a.tool_and_read_bloat_tokens for a in attempts)
    bloat_share_pct = round((bloat_tokens / total_tokens) * 100.0, 2) if total_tokens > 0 else 0.0
    snowball_pct = round((snowball_tokens / total_tokens) * 100.0, 2) if total_tokens > 0 else 0.0

    total_api = sum(a.api_equiv_usd for a in attempts)
    total_uncached = sum(a.uncached_list_usd for a in attempts)
    prod_api = sum(a.productive_api_equiv_usd for a in attempts)
    bloat_api = sum(a.bloat_api_equiv_usd for a in attempts)
    failed_drag = sum(a.api_equiv_usd for a in attempts if not a.accepted)

    usd_per_attempted = (total_api / total_tasks) if total_tasks > 0 else 0.0
    usd_per_accepted = (total_api / accepted_tasks) if accepted_tasks > 0 else 0.0

    cap_5h, cap_wk = max(0.0, plan.cap_5h_api_equiv_usd), max(0.0, plan.cap_weekly_api_equiv_usd)
    q5h_pct = ((usd_per_accepted / cap_5h) * 100.0) if (not zero_accepted and cap_5h > 0.0) else 0.0
    qwk_pct = ((usd_per_accepted / cap_wk) * 100.0) if (not zero_accepted and cap_wk > 0.0) else 0.0

    tasks_5h = (cap_5h / usd_per_accepted) if (not zero_accepted and usd_per_accepted > 0.0) else 0.0
    tasks_wk = (cap_wk / usd_per_accepted) if (not zero_accepted and usd_per_accepted > 0.0) else 0.0
    tasks_mo_ceil = tasks_wk * plan.weeks_per_month
    tasks_100_ceil = ((tasks_mo_ceil / plan.monthly_usd) * 100.0) if plan.monthly_usd > 0.0 else 0.0
    tasks_100_ww = tasks_100_ceil * plan.workweek_duty_cycle
    eff_usd_ceil = (100.0 / tasks_100_ceil) if tasks_100_ceil > 0.0 else 0.0
    eff_usd_ww = (100.0 / tasks_100_ww) if tasks_100_ww > 0.0 else 0.0

    ceil_mult = ((cap_wk * plan.weeks_per_month) / plan.monthly_usd) if plan.monthly_usd > 0.0 else 0.0
    prod_mult = 0.0 if (zero_accepted or total_api <= 0.0) else ceil_mult * (prod_api / total_api)
    vanity_factor = (total_api / prod_api) if prod_api > 0.0 else 1.0

    return PlanAcceptedWorkScorecard(
        plan_id=plan.plan_id, plan_label=plan.plan_label, ecosystem=plan.ecosystem, harness=plan.harness,
        arm_id=arm_id or (attempts[0].arm_id if attempts else ""),
        model=model or (attempts[0].model if attempts else ""),
        monthly_usd=round(plan.monthly_usd, 2), seats_per_100_usd=round(plan.seats_per_100_usd, 4),
        cap_5h_api_equiv_usd=round(cap_5h, 2), cap_weekly_api_equiv_usd=round(cap_wk, 2),
        weeks_per_month=plan.weeks_per_month, workweek_duty_cycle=plan.workweek_duty_cycle,
        total_tasks=total_tasks, accepted_tasks=accepted_tasks, failed_tasks=failed_tasks,
        acceptance_rate_pct=acceptance_rate_pct, zero_accepted=zero_accepted,
        total_tokens=total_tokens, productive_tokens=productive_tokens, bloat_tokens=bloat_tokens,
        cache_read_snowball_tokens=snowball_tokens, tool_and_read_bloat_tokens=tool_bloat_tokens,
        bloat_share_pct=bloat_share_pct, cache_read_snowball_pct=snowball_pct,
        total_api_equiv_usd=round(total_api, 6), total_uncached_list_usd=round(total_uncached, 6),
        productive_api_equiv_usd=round(prod_api, 6), bloat_api_equiv_usd=round(bloat_api, 6),
        failed_rollout_drag_usd=round(failed_drag, 6),
        api_equiv_usd_per_attempted_task=round(usd_per_attempted, 6),
        api_equiv_usd_per_accepted_task=round(usd_per_accepted, 6),
        quota_5h_pct_per_accepted_task=round(q5h_pct, 2), quota_weekly_pct_per_accepted_task=round(qwk_pct, 2),
        accepted_tasks_per_5h_window=round(tasks_5h, 4), accepted_tasks_per_weekly_window=round(tasks_wk, 4),
        accepted_tasks_per_month_ceiling=round(tasks_mo_ceil, 2),
        accepted_tasks_per_100_sub_month_ceiling=round(tasks_100_ceil, 2),
        accepted_tasks_per_100_sub_month_workweek=round(tasks_100_ww, 2),
        effective_sub_usd_per_accepted_task_ceiling=round(eff_usd_ceil, 4),
        effective_sub_usd_per_accepted_task_workweek=round(eff_usd_ww, 4),
        ceiling_api_equiv_multiple=round(ceil_mult, 4),
        productive_value_multiple_ceiling=round(prod_mult, 4),
        vanity_multiple_inflation_factor=round(vanity_factor, 4),
    )


__all__ = [
    "DEFAULT_SUBSCRIPTION_PLANS",
    "PlanAcceptedWorkScorecard",
    "RolloutAttemptMetrics",
    "SubscriptionPlanQuotaSpec",
    "compute_plan_accepted_work_roi",
    "compute_rollout_attempt_metrics",
]
