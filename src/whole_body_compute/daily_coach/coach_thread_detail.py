"""Per-thread coach detail payloads, fresh baselines, and shield savings lookups."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

from .coach_recipes import (
    _build_thread_context_lines,
    _format_age_label,
    _overkill_prompt_and_cta,
)
from .spend_signals import (
    _estimate_spend_and_tokens,
    format_wbc_guidance_prompt,
)


def _compute_harness_fresh_baselines(sessions: list[dict[str, Any]]) -> dict[str, int]:
    """Compute empirical median Turn-1 token baseline per harness from real transcripts."""
    first_by_hid: dict[str, list[int]] = {}
    single_turn_by_hid: dict[str, list[int]] = {}
    seen_ids: set[str] = set()
    for sess in sessions:
        if sess.get("is_hardware"):
            continue
        hid = str(sess.get("harness_id") or "").strip()
        if not hid:
            continue
        sid = str(sess.get("id") or "")
        if sid and sid in seen_ids:
            continue
        if sid:
            seen_ids.add(sid)
        ft = int(sess.get("first_turn_tokens") or 0)
        if 500 <= ft <= 200_000:
            first_by_hid.setdefault(hid, []).append(ft)
        else:
            turns = int(sess.get("turns") or 0)
            live = int(sess.get("live_context_tokens") or 0)
            if turns == 1 and 500 <= live <= 200_000:
                single_turn_by_hid.setdefault(hid, []).append(live)

    baselines: dict[str, int] = {}
    for hid in set(first_by_hid) | set(single_turn_by_hid):
        vals = sorted(first_by_hid.get(hid) or single_turn_by_hid.get(hid) or [])
        if vals:
            median = vals[len(vals) // 2]
            baselines[hid] = max(1_000, min(100_000, int(median)))
    return baselines


def _load_quota_calibration_context() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load active subscriptions and persisted quota calibration profiles once per snapshot."""
    subs: list[dict[str, Any]] = []
    profiles: dict[str, Any] = {}
    try:
        from whole_body_compute.finops.universal_spend import load_subscriptions

        raw_subs = load_subscriptions()
        if isinstance(raw_subs, list):
            subs = [s for s in raw_subs if isinstance(s, dict)]
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        from whole_body_compute.finops.subscription_quota_calibration import (
            QuotaCalibrationProfile,
            load_calibration_store,
        )

        raw_profiles = load_calibration_store().get("profiles") or {}
        if isinstance(raw_profiles, dict):
            for pid, pdata in raw_profiles.items():
                if isinstance(pdata, dict):
                    try:
                        profiles[str(pid)] = QuotaCalibrationProfile(**pdata)
                    except TypeError:
                        pass
    except Exception:  # noqa: BLE001, S110
        pass
    return subs, profiles


def _match_active_subscription_plan_id(
    harness_id: str,
    subscriptions: list[dict[str, Any]] | None,
) -> str | None:
    """Resolve the canonical calibration plan_id matching an active user subscription."""
    if not subscriptions:
        return None
    norm_h = str(harness_id or "").strip().lower().replace("-", "_")
    if not norm_h:
        return None
    provider_by_harness = {
        "claude_code": "anthropic",
        "claude_desktop": "anthropic",
        "claude": "anthropic",
        "antigravity": "google",
        "agy": "google",
        "gemini": "google",
        "gemini_cli": "google",
        "grok_build": "xai",
        "grok": "xai",
        "grok_bot": "xai",
        "codex": "openai",
        "openai": "openai",
    }
    expected_prov = provider_by_harness.get(norm_h, "")
    matched: dict[str, Any] | None = None
    for sub in subscriptions:
        if not isinstance(sub, dict) or sub.get("active") is False:
            continue
        if float(sub.get("monthly_usd") or 0.0) <= 0.0:
            continue
        sub_harnesses = [
            str(h).strip().lower().replace("-", "_")
            for h in (sub.get("harnesses") or [])
            if str(h).strip()
        ]
        sub_prov = str(sub.get("provider") or "").strip().lower()
        if norm_h in sub_harnesses or (
            norm_h == "grok_build" and ("grok" in sub_harnesses or "grok_bot" in sub_harnesses)
        ):
            matched = sub
            break
        if matched is None and expected_prov and sub_prov == expected_prov:
            matched = sub
    if matched is None:
        return None
    from whole_body_compute.finops.subscription_quota_calibration import (
        resolve_plan_spec,
    )

    sid = str(matched.get("id") or "").strip().lower().replace("-", "_")
    usd = round(float(matched.get("monthly_usd") or 0.0))
    for candidate in (sid, f"{sid}_{usd}"):
        if not candidate:
            continue
        spec = resolve_plan_spec(candidate, harness=norm_h)
        if abs(float(spec.monthly_usd) - float(matched.get("monthly_usd") or 0.0)) < 1.0:
            return spec.plan_id
    return resolve_plan_spec(sid or None, harness=norm_h).plan_id


def _extract_quota_token_buckets(sess: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return `(uncached_in, cache_write, cache_read, output)` token counts from a session."""
    in_tok = max(0, int(sess.get("input_tokens") or 0))
    cw_tok = max(0, int(sess.get("cache_write_tokens") or 0))
    cr_tok = max(0, int(sess.get("cache_read_tokens") or 0))
    out_tok = max(0, int(sess.get("output_tokens") or 0))
    if sess.get("uncached_input_tokens") is not None:
        u_in = max(0, int(sess.get("uncached_input_tokens") or 0))
    else:
        u_in = max(0, in_tok - cw_tok - cr_tok)
    return u_in, cw_tok, cr_tok, out_tok


def _apply_shield_quota_savings(
    detail: dict[str, Any],
    saved_info: dict[str, Any],
    *,
    harness: str = "",
    active_subscriptions: list[dict[str, Any]] | None = None,
    calibration_profiles: dict[str, Any] | None = None,
) -> None:
    """Populate `saved_quota_5h_pct` and `saved_quota_weekly_pct` from BBB shield savings."""
    saved_usd = float(saved_info.get("cost_saved_usd") or 0.0)
    if saved_usd <= 0.0:
        return
    try:
        from whole_body_compute.finops.subscription_quota_calibration import (
            estimate_thread_subscription_quota,
            resolve_plan_spec,
        )

        plan_id = str(detail.get("quota_plan_id") or "") or _match_active_subscription_plan_id(
            harness, active_subscriptions
        )
        spec = resolve_plan_spec(plan_id or None, harness=harness or None)
        prof = (calibration_profiles or {}).get(spec.plan_id)
        est = estimate_thread_subscription_quota(
            plan_id=spec.plan_id,
            harness=harness or None,
            profile=prof,
            saved_api_equiv_usd=saved_usd,
        )
        detail["saved_quota_5h_pct"] = est["saved_quota_5h_pct"]
        detail["saved_quota_weekly_pct"] = est["saved_quota_weekly_pct"]
    except Exception:  # noqa: BLE001, S110
        pass


def _build_thread_detail(
    sess: dict[str, Any],
    *,
    res: dict[str, Any] | None = None,
    level: str = "ok",
    is_watching: bool = False,
    active_card: dict[str, Any] | None = None,
    now_ts: float = 0.0,
    fresh_baseline_tokens: int | None = None,
    ws_root: Path | None = None,
    active_subscriptions: list[dict[str, Any]] | None = None,
    calibration_profiles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build real, backwards-compatible per-thread detail without inventing missing fields."""
    if sess.get("is_hardware"):
        note = str(sess.get("note") or "warm")
        detail: dict[str, Any] = {"reason": f"Local Metal runtime is {note}"}
        model = str(sess.get("model") or "").strip()
        if model:
            detail["model"] = model
        return detail

    recipes = (res or {}).get("recipes") or {}
    sig_reasons = (res or {}).get("signal_reasons") or {}
    hints = list((res or {}).get("hints") or [])
    monster_file = str((res or {}).get("monster_file") or "")
    split_hint = (res or {}).get("split_hint")
    ka_path = (res or {}).get("key_area_path")
    hid = str(sess.get("harness_id") or "")
    ctx_raw = sess.get("ctx_pct")
    live_tokens = int(sess.get("live_context_tokens") or 0)
    csi = float(sess.get("csi") or 0.0)
    ctx_pct = max(0, min(100, int(ctx_raw))) if ctx_raw is not None else 0
    has_ctx = ctx_raw is not None and (ctx_pct > 0 or live_tokens > 0 or csi > 0.0)
    turns = int(sess.get("turns") or 0)
    model = str(sess.get("model") or "").strip()
    last_ts = float(sess.get("last_activity_ts") or 0.0)

    ordered_recipes = sorted(
        ((rname, rdata) for rname, rdata in recipes.items() if int(rdata.get("stack_size") or 0) > 0),
        key=lambda item: int(item[1].get("stack_size") or 0),
        reverse=True,
    )
    best_recipe = ordered_recipes[0][0] if ordered_recipes else ""
    overkill_data = recipes.get("overkill") or {}
    overkill_stack = int(overkill_data.get("stack_size") or 0)
    overkill_has_routine = "routine_scope" in set(overkill_data.get("signals") or [])
    phrases: list[str] = []
    seen_phrases: set[str] = set()
    for _, rdata in ordered_recipes:
        for sig in rdata.get("signals") or []:
            phrase = sig_reasons.get(sig) or sig.replace("_", " ")
            if phrase not in seen_phrases:
                seen_phrases.add(phrase)
                phrases.append(phrase)
    for h in hints:
        phrase = sig_reasons.get(h) or h.replace("_", " ")
        if phrase not in seen_phrases:
            seen_phrases.add(phrase)
            phrases.append(phrase)

    if active_card is not None:
        why = str(active_card.get("why") or "")
        reason = f"Watching after suggested action — {why}" if (is_watching and why) else (why or "Action recommended")
    elif is_watching:
        reason = f"Watching thread ({'; '.join(phrases[:2])})" if phrases else "Watching thread after suggested action"
    elif level == "chip":
        top_sigs = ordered_recipes[0][1].get("signals") or [] if ordered_recipes else []
        top_phrases = [sig_reasons.get(s) or s.replace("_", " ") for s in top_sigs]
        shown = top_phrases if top_phrases else phrases[:3]
        count = len(shown)
        reason = f"{count} stacked signals: {'; '.join(shown)}" if shown else "Multiple warning signals stacked"
    elif level == "dot":
        reason = f"1 signal: {phrases[0]}" if phrases else "1 warning signal active"
    elif has_ctx:
        reason = f"Healthy — {ctx_pct}% context used, no warning signals"
    else:
        reason = "Healthy — no warning signals"

    suggested_prompt: str | None = None
    if active_card is not None and active_card.get("prompt"):
        suggested_prompt = str(active_card["prompt"])
    elif (res or {}).get("cards"):
        suggested_prompt = str(res["cards"][0].get("prompt") or "") or None
    elif level != "ok" or (has_ctx and ctx_pct >= 65):
        drift_sigs = set((recipes.get("drift") or {}).get("signals") or [])
        h_name = str(sess.get("harness_name") or hid or "").strip()
        t_name = str(sess.get("name") or sess.get("id") or "").strip()
        detail_target = f"{h_name} · {t_name}" if (h_name and t_name) else (t_name or h_name)
        detail_ctx = _build_thread_context_lines(
            sess,
            ws_root=ws_root,
            now_ts=now_ts if now_ts > 0.0 else None,
        )
        if best_recipe == "overkill" and overkill_stack >= 2 and overkill_has_routine:
            suggested_prompt, _, _ = _overkill_prompt_and_cta(
                hid,
                model,
                target=detail_target,
                context_lines=detail_ctx,
            )
        elif "ctx_bloat" in drift_sigs or (has_ctx and ctx_pct >= 65):
            if hid == "antigravity":
                suggested_prompt = format_wbc_guidance_prompt(
                    "Summarize where we are in 5 bullets and start a fresh chat to drop stale context.",
                    "reset growing context bloat, cut per-turn token cost, and keep responses sharp",
                    context_lines=detail_ctx,
                )
            else:
                suggested_prompt = "/compact Preserve modified file paths, active decisions, and next test command."
        elif best_recipe == "drift":
            suggested_prompt = format_wbc_guidance_prompt(
                "Summarize current changes in 5 bullets, check git status, and commit clean work before switching tasks.",
                "checkpoint clean progress and prevent cross-task drift and messy diffs",
                context_lines=detail_ctx,
            )
        elif best_recipe == "blind":
            if ka_path:
                suggested_prompt = format_wbc_guidance_prompt(
                    f"Before editing {ka_path} further, run the targeted unit tests and lint on the current diff for {ka_path}, report any regressions or edge-case bugs in <=5 bullets, and only then continue.",
                    "catch regressions early on a high-impact file before additional edits compound the blast radius",
                    context_lines=detail_ctx,
                )
            else:
                suggested_prompt = format_wbc_guidance_prompt(
                    "Before editing further, run the targeted unit tests and lint on the current diff, report any regressions in <=5 bullets, and only then continue.",
                    "catch regressions early before additional edits compound the blast radius",
                    context_lines=detail_ctx,
                )
        elif best_recipe == "sunk":
            suggested_prompt = format_wbc_guidance_prompt(
                "Stop retrying the current fix. Summarize the last failures in 3 bullets, list the top 2 root causes, and propose a different approach.",
                "break the failing retry loop, avoid further edit churn, and save tokens by targeting the real root cause",
                context_lines=detail_ctx,
            )
        elif best_recipe == "file_collision":
            c_files = sess.get("colliding_files") or []
            if c_files:
                suggested_prompt = format_wbc_guidance_prompt(
                    f"Pause edits on {c_files[0]} until the overlapping thread finishes or ownership is split.",
                    "prevent merge conflicts and overwritten edits across concurrent threads",
                    context_lines=detail_ctx,
                )
        elif "green_seam_split" in hints and isinstance(split_hint, dict):
            sf = str(split_hint.get("file") or "")
            lc = int(split_hint.get("line_count") or 0)
            clusters = ", ".join(str(x) for x in (split_hint.get("top_symbols") or []))
            suggested_prompt = format_wbc_guidance_prompt(
                f"Tests are green on {sf} ({lc}L). Split its largest top-level symbol clusters "
                f"({clusters}) into <=500L submodules, keep backwards-compatible re-exports in "
                f"{Path(sf).name}, and re-run the targeted tests.",
                "shrink a high-churn monster file so future threads read fewer tokens and make safer, more isolated edits",
                context_lines=detail_ctx,
            )
        elif "untested_dirty" in hints:
            suggested_prompt = format_wbc_guidance_prompt(
                "Run targeted tests for our uncommitted changes before wrapping up or switching tasks.",
                "catch broken behavior while the diff is fresh and prevent shipping silent regressions",
                context_lines=detail_ctx,
            )
        elif "bloat_read" in hints and monster_file:
            suggested_prompt = format_wbc_guidance_prompt(
                f"Use local_scout slicing on {monster_file} (>800 lines) before further edits to save context.",
                "avoid loading an entire >800L file into cloud context, cutting token spend and keeping context clean",
                context_lines=detail_ctx,
            )

    detail: dict[str, Any] = {"reason": reason}
    if hints:
        detail["hints"] = hints
    if "green_seam_split" in hints and isinstance(split_hint, dict) and split_hint.get("file"):
        detail["split_hint"] = {
            "file": str(split_hint["file"]),
            "line_count": int(split_hint.get("line_count") or 0),
            "group_count": int(split_hint.get("group_count") or 0),
            "top_symbols": [str(x) for x in (split_hint.get("top_symbols") or [])],
        }
    if has_ctx:
        detail["context_pct"] = ctx_pct
        ctx_window_val = int(sess.get("ctx_window") or 0)
        if ctx_window_val > 0:
            detail["context_window"] = ctx_window_val
            from whole_body_compute.proxy.pricing import resolve_long_context_tier

            tier = resolve_long_context_tier(model, context_window=ctx_window_val)
            if tier is not None:
                detail["long_context_threshold_tokens"] = int(tier["threshold_tokens"])
                detail["long_context_threshold_pct"] = int(tier["threshold_pct"])
                detail["long_context_input_multiplier"] = float(tier["input_multiplier"])
                detail["long_context_output_multiplier"] = float(tier["output_multiplier"])
                detail["long_context_provider"] = str(tier["provider"])
    if last_ts > 0:
        detail["updated_at"] = round(last_ts, 3)
        if now_ts > 0:
            detail["age_label"] = _format_age_label(now_ts - last_ts)
    if live_tokens > 0:
        detail["tokens"] = live_tokens
        from whole_body_compute.local.reflex_gate.policy_guards import (
            FRESH_THREAD_BASELINE_TOKENS,
            compute_marginal_turn_cost,
            estimate_cache_warmth,
        )

        own_first = int(sess.get("first_turn_tokens") or 0)
        baseline_tok = (
            int(fresh_baseline_tokens)
            if (fresh_baseline_tokens is not None and int(fresh_baseline_tokens) > 0)
            else (own_first if own_first >= 500 else FRESH_THREAD_BASELINE_TOKENS)
        )
        age_sec = (now_ts - last_ts) if (now_ts > 0 and last_ts > 0) else None
        cache_info = estimate_cache_warmth(
            age_sec=age_sec,
            model=model,
            last_turn_cache_read_tokens=int(sess.get("last_turn_cache_read_tokens") or 0),
            last_turn_input_tokens=int(sess.get("last_turn_input_tokens") or 0),
            turn_count=turns,
            observed_cache_ttl_sec=int(sess.get("observed_cache_ttl_sec") or 0) or None,
        )
        marginal = compute_marginal_turn_cost(
            live_tokens,
            model,
            fresh_ctx=baseline_tok,
            cache_warm=bool(cache_info["cache_warm"]),
        )
        if float(marginal["next_msg_uncached_usd"]) > 0.0:
            detail["next_msg_uncached_usd"] = round(float(marginal["next_msg_uncached_usd"]), 4)
            detail["next_msg_cached_usd"] = round(float(marginal["next_msg_cached_usd"]), 4)
            detail["next_msg_effective_usd"] = round(float(marginal["next_msg_effective_usd"]), 4)
            detail["fresh_msg_uncached_usd"] = round(float(marginal["fresh_msg_uncached_usd"]), 4)
            detail["fresh_msg_cached_usd"] = round(float(marginal["fresh_msg_cached_usd"]), 4)
            detail["fresh_msg_effective_usd"] = round(float(marginal["fresh_msg_effective_usd"]), 4)
            detail["fresh_multiplier"] = round(float(marginal["fresh_multiplier"]), 1)
            detail["fresh_baseline_tokens"] = int(marginal["fresh_baseline_tokens"])
            detail["cache_state"] = str(cache_info["cache_state"])
            detail["cache_verified"] = bool(cache_info["cache_verified"])
            detail["cache_ttl_sec"] = int(cache_info["cache_ttl_sec"])
            detail["save_10_msgs_uncached_usd"] = round(float(marginal["save_10_msgs_uncached_usd"]), 2)
            detail["save_10_msgs_cached_usd"] = round(float(marginal["save_10_msgs_cached_usd"]), 2)
            detail["save_10_msgs_effective_usd"] = round(float(marginal["save_10_msgs_effective_usd"]), 2)
    cold_misses = int(sess.get("cold_cache_misses") or 0)
    if cold_misses > 0:
        detail["cold_cache_misses"] = cold_misses
        detail["cold_cache_tokens"] = int(sess.get("cold_cache_tokens") or 0)
    tot_in_metered = int(sess.get("input_tokens") or 0)
    tot_cr_metered = int(sess.get("cache_read_tokens") or 0)
    if tot_in_metered > 0 and tot_cr_metered >= 0:
        detail["cache_hit_pct"] = round(min(100.0, (100.0 * tot_cr_metered) / tot_in_metered), 1)
    ttl_misses = int(sess.get("cache_ttl_misses") or 0)
    prefix_misses = int(sess.get("cache_prefix_misses") or 0)
    if ttl_misses > 0:
        detail["cache_ttl_misses"] = ttl_misses
    if prefix_misses > 0:
        detail["cache_prefix_misses"] = prefix_misses
    drop_cause = str(sess.get("last_cache_drop_cause") or "")
    if not drop_cause and detail.get("cache_state") == "cold":
        ttl_s = int(detail.get("cache_ttl_sec") or 0)
        age_s = (now_ts - last_ts) if (now_ts > 0 and last_ts > 0) else None
        if ttl_s > 0 and age_s is not None and age_s > float(ttl_s):
            drop_cause = "ttl_expired"
        elif bool(detail.get("cache_verified")) and int(sess.get("last_turn_cache_read_tokens") or 0) == 0 and turns >= 2:
            drop_cause = "prefix_invalidated"
    if drop_cause:
        detail["cache_drop_cause"] = drop_cause
    top_tools = sess.get("top_tool_bloat")
    if isinstance(top_tools, list) and top_tools:
        detail["top_tool_bloat"] = top_tools[:3]
    if model:
        detail["model"] = model
    if turns > 0:
        detail["turn_count"] = turns
    spend_usd, _, _, _ = _estimate_spend_and_tokens(sess)
    if spend_usd > 0.0:
        if isinstance(sess.get("metered_exact"), bool):
            is_estimated = not sess["metered_exact"]
        else:
            exact_val = sess.get("exact_api_spend_usd")
            has_exact = (
                isinstance(exact_val, (int, float))
                and not isinstance(exact_val, bool)
                and float(exact_val) > 0.0
            )
            is_estimated = not has_exact
        detail["spend_usd"] = round(spend_usd, 4)
        detail["spend_estimated"] = is_estimated
    u_in, cw_tok, cr_tok, out_tok = _extract_quota_token_buckets(sess)
    total_tok = u_in + cw_tok + cr_tok + out_tok
    if total_tok > 0:
        detail["tokens_total"] = total_tok
        detail["uncached_input_tokens"] = u_in
        detail["cache_read_tokens"] = cr_tok
        detail["cache_write_tokens"] = cw_tok
        detail["output_tokens"] = out_tok
    cw_1h_tok = max(0, int(sess.get("cache_write_1h_tokens") or 0))
    if cw_1h_tok > 0:
        detail["cache_write_1h_tokens"] = cw_1h_tok
    if cw_tok > 0 and model:
        try:
            from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing

            _in_p, _cw_p, _cr_p, _out_p = lookup_proxy_model_pricing(
                model,
                prompt_tokens=max(live_tokens, u_in + cw_tok + cr_tok),
                apply_long_context_cliff=True,
            )
            cw_5m_tok = max(0, cw_tok - cw_1h_tok)
            cw_1h_rate = (2.0 * float(_in_p)) if float(_in_p) > 0.0 else float(_cw_p)
            cw_usd = (cw_5m_tok * float(_cw_p) + cw_1h_tok * cw_1h_rate) / 1_000_000.0
            if cw_usd > 0.0:
                detail["cache_write_usd"] = round(cw_usd, 4)
        except (ImportError, KeyError, TypeError, ValueError):
            detail.pop("cache_write_usd", None)
    if "cache_hit_pct" not in detail and (u_in + cw_tok + cr_tok) > 0:
        detail["cache_hit_pct"] = round(min(100.0, (100.0 * cr_tok) / (u_in + cw_tok + cr_tok)), 1)
    think_tok = max(0, int(sess.get("thinking_tokens") or 0))
    if think_tok > 0:
        detail["thinking_tokens"] = think_tok
    models_used = sess.get("models_used")
    if isinstance(models_used, list) and len(models_used) > 1:
        detail["models_used"] = [str(m) for m in models_used if str(m).strip()]
    compaction_cnt = max(0, int(sess.get("compaction_count") or 0))
    if compaction_cnt > 0:
        detail["compaction_count"] = compaction_cnt
    web_search_cnt = max(0, int(sess.get("web_search_requests") or 0))
    if web_search_cnt > 0:
        detail["web_search_requests"] = web_search_cnt
    sparkline = sess.get("turn_cost_sparkline")
    if isinstance(sparkline, list) and len(sparkline) >= 2:
        detail["turn_cost_sparkline"] = [round(float(x or 0.0), 4) for x in sparkline]
    inflections = sess.get("cost_inflections")
    if isinstance(inflections, list) and inflections:
        detail["cost_inflections"] = [dict(ev) for ev in inflections if isinstance(ev, dict)]
    if (
        turns >= 3
        and out_tok >= 4_000
        and think_tok >= 0.70 * out_tok
        and len(sess.get("edited_files") or ()) <= 1
        and "thinking_heavy" not in hints
    ):
        hints.append("thinking_heavy")
        detail["hints"] = hints
    if spend_usd > 0.0 or total_tok > 0 or live_tokens > 0:
        try:
            from whole_body_compute.finops.subscription_quota_calibration import (
                estimate_thread_subscription_quota,
                resolve_plan_spec,
            )

            matched_plan_id = _match_active_subscription_plan_id(hid, active_subscriptions)
            spec = resolve_plan_spec(matched_plan_id, harness=hid or None)
            prof = (calibration_profiles or {}).get(spec.plan_id)
            quota_est = estimate_thread_subscription_quota(
                plan_id=spec.plan_id,
                harness=hid or None,
                model=model or None,
                profile=prof,
                uncached_input_tokens=u_in,
                cache_write_tokens=cw_tok,
                cache_read_tokens=cr_tok,
                output_tokens=out_tok,
                api_equiv_usd=spend_usd if spend_usd > 0.0 else None,
                next_msg_prompt_tokens=live_tokens,
            )
            detail["quota_5h_pct"] = quota_est["quota_5h_pct"]
            detail["quota_weekly_pct"] = quota_est["quota_weekly_pct"]
            detail["saved_quota_5h_pct"] = quota_est["saved_quota_5h_pct"]
            detail["saved_quota_weekly_pct"] = quota_est["saved_quota_weekly_pct"]
            detail["real_sub_usd"] = quota_est["real_sub_usd"]
            detail["next_msg_quota_5h_pct"] = quota_est["next_msg_quota_5h_pct"]
            detail["next_msg_quota_weekly_pct"] = quota_est["next_msg_quota_weekly_pct"]
            detail["threads_per_window_est"] = quota_est["threads_per_window_est"]
            detail["quota_calibrated"] = quota_est["quota_calibrated"]
            detail["quota_plan_id"] = quota_est["plan_id"]
            detail["quota_plan_label"] = quota_est["plan_label"]
            detail["quota_monthly_usd"] = quota_est["monthly_usd"]
            if (detail.get("quota_5h_pct") or 0) >= 100.0 or (detail.get("quota_weekly_pct") or 0) >= 100.0:
                detail["quota_overage_risk"] = True
        except Exception:  # noqa: BLE001, S110
            pass
    if suggested_prompt and not sess.get("is_subagent"):
        detail["suggested_prompt"] = suggested_prompt
    show_overkill_cta = (
        (active_card is not None and active_card.get("recipe") == "overkill")
        or (active_card is None and best_recipe == "overkill" and overkill_stack >= 2 and overkill_has_routine)
    )
    if sess.get("is_side_question"):
        detail["is_side_question"] = True
        if parent_cid := str(sess.get("parent_conversation_id") or "").strip():
            detail["parent_conversation_id"] = parent_cid
    if sess.get("is_subagent"):
        detail["is_subagent"] = True
        if parent_cid := str(sess.get("parent_conversation_id") or "").strip():
            detail["parent_conversation_id"] = parent_cid
    if show_overkill_cta and not sess.get("is_subagent"):
        _, cta_action, cta_label = _overkill_prompt_and_cta(hid, model)
        detail["overkill_cta"] = {
            "action": cta_action,
            "label": cta_label,
            "model": model,
            "harness_id": hid,
            "thread_id": str(sess.get("id") or ""),
        }
    return detail


def _load_thread_shield_savings_map(
    session_ids: list[str],
    *,
    session_meta: dict[str, dict[str, Any]] | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load realized, deduped BBB shield savings per session_id from dot_memory.db."""
    unique_ids = list(dict.fromkeys(s.strip() for s in session_ids if s and s.strip()))
    if not unique_ids:
        return {}
    db_dir = Path(data_dir).expanduser() if data_dir else (Path.home() / ".whole_body_compute")
    db_path = db_dir / "dot_memory.db"
    if not db_path.exists():
        return {}
    try:
        import sqlite3

        from whole_body_compute.onboarding.pro_loader import load_pro_features_module

        feat_mod = load_pro_features_module()
        if feat_mod is None:
            return {}
        _query_shield_savings_for_session = feat_mod._query_shield_savings_for_session

        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
        conn.row_factory = sqlite3.Row
        try:
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shield_savings_ledger'"
            ).fetchone()
            if not has_table:
                return {}
            cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(shield_savings_ledger)").fetchall()
            }
            if "session_id" not in cols:
                return {}
            placeholders = ",".join("?" for _ in unique_ids)
            matching_ids = {
                str(r[0])
                for r in conn.execute(
                    f"SELECT DISTINCT session_id FROM shield_savings_ledger WHERE session_id IN ({placeholders})",
                    unique_ids,
                ).fetchall()
                if r and r[0]
            }
            if not matching_ids:
                return {}
            out: dict[str, dict[str, Any]] = {}
            meta_map = session_meta or {}
            for sid in unique_ids:
                if sid not in matching_ids:
                    continue
                meta = meta_map.get(sid) or {}
                info = _query_shield_savings_for_session(
                    conn,
                    sid,
                    model_override=str(meta.get("model") or ""),
                    context_tokens=int(meta.get("context_tokens") or 0),
                    turn_count=int(meta.get("turn_count") or 0),
                )
                if int(info.get("bbb_intercepts") or 0) > 0:
                    out[sid] = info
            return out
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        return {}


def _local_midnight_ts(now: float) -> float:
    """Return epoch timestamp of local 00:00:00 for the calendar day containing `now`."""
    return (
        datetime.datetime.fromtimestamp(now)
        .astimezone()
        .replace(hour=0, minute=0, second=0, microsecond=0)
        .timestamp()
    )


def _filter_recent_sessions(
    all_sessions: list[dict[str, Any]],
    *,
    hours: float | None = None,
    now: float,
    since_ts: float | None = None,
) -> list[dict[str, Any]]:
    if since_ts is not None:
        cutoff_h = float(since_ts)
    elif hours is not None and float(hours) >= 168.0:
        return list(all_sessions)
    else:
        cutoff_h = now - max(0.1, float(hours if hours is not None else 24.0)) * 3600.0
    return [
        s for s in all_sessions
        if s.get("is_hardware") or float(s.get("last_activity_ts") or 0.0) == 0.0 or float(s.get("last_activity_ts") or 0.0) >= cutoff_h
    ]
