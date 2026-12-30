"""Subscription ROI cards (Productive vs. Bloat, WBC Runway) & Delivery Efficiency (`$/commit`)."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_is_testing, wbc_path_env


def _thread_metrics(th: dict[str, Any], f_fn: Any) -> tuple[float, int, int, float, float]:
    spend = f_fn(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd"))
    tot_tok = max(0, int(th.get("actual_cumulative_input_tokens") or 0)) + max(0, int(th.get("output_tokens") or 0))
    if tot_tok == 0 and th.get("total_tokens"):
        tot_tok = max(0, int(th.get("total_tokens") or 0))
    w_tok = min(tot_tok, max(0, int(th.get("wasted_bloat_tokens") or 0))) if tot_tok > 0 else 0
    raw_saved = th.get("shield_saved_usd") if th.get("shield_saved_usd") is not None else th.get("saved_usd")
    return spend, tot_tok, w_tok, (spend * (w_tok / tot_tok) if tot_tok > 0 else 0.0), f_fn(raw_saved)


def _card_additive_fields(*, extracted: float, bloat_api_usd: float, total_tokens: int, wasted_tokens: int, wbc_saved: float) -> dict[str, Any]:
    prod_usd = round(max(0.0, extracted - bloat_api_usd), 2)
    saved_usd = round(max(0.0, wbc_saved), 2)
    return {
        "productive_api_equiv_usd": prod_usd,
        "bloat_api_equiv_usd": round(max(0.0, bloat_api_usd), 2),
        "bloat_share_pct": round(min(100.0, (wasted_tokens / total_tokens) * 100.0), 1) if total_tokens > 0 else 0.0,
        "wbc_saved_usd": saved_usd,
        "runway_mult": round((prod_usd + saved_usd) / prod_usd, 2) if prod_usd > 0.0 else 1.0,
    }


def _build_subscription_roi(
    *, threads: list[dict[str, Any]], proxy_rows: list[dict[str, Any]], net_api_buckets: list[dict[str, Any]],
    desktop_data: dict[str, Any], local_offload: dict[str, Any], subscriptions: list[dict[str, Any]],
    by_agent: dict[str, dict[str, Any]], window_days: int, sessions_30d_by_plan: dict[str, int] | None = None,
    direct_saved_usd: float = 0.0,
) -> list[dict[str, Any]]:
    from whole_body_compute.finops import spend_categories as _sc

    _f, _plan_pool, _resolve_thread_pool, _proxy_tokens, _pilot = _sc._f, _sc._plan_pool, _sc._resolve_thread_pool, _sc._proxy_tokens, _sc._PILOT_HARNESSES
    cards, scale, by_h = [], min(1.0, max(1.0, float(window_days)) / 30.0), {}
    for th in threads:
        hk = str(th.get("harness") or "antigravity").lower()
        _, t_tok, w_tok, b_usd, sav = _thread_metrics(th, _f)
        acc = by_h.setdefault(hk, [0, 0, 0.0, 0.0])
        acc[0] += t_tok
        acc[1] += w_tok
        acc[2] += b_usd
        acc[3] += sav

    for sub in (s for s in subscriptions if s.get("active", True)):
        pid, sub_h, monthly = _plan_pool(sub), {str(h).strip().lower() for h in (sub.get("harnesses") or []) if str(h).strip()}, round(_f(sub.get("monthly_usd")), 2)
        extracted = bloat_usd = wbc_saved = 0.0
        sessions = tot_tok = w_tok = 0
        for th in threads:
            hk = str(th.get("harness") or "antigravity").lower()
            if (hk in sub_h or (pid and pid != "other" and _resolve_thread_pool(th, by_agent) == pid)) and not (hk.replace("-", "_").replace(" ", "_") in _pilot and pid == "google"):
                sp, tt, wt, bu, sv = _thread_metrics(th, _f)
                sessions += 1
                extracted += sp
                tot_tok += tt
                w_tok += wt
                bloat_usd += bu
                wbc_saved += sv
        if ("claude_desktop" in sub_h or pid == "anthropic") and int(desktop_data.get("events", 0) or 0) > 0:
            sessions += max(1, int(desktop_data.get("threads", 0) or 0))
            extracted += _f(desktop_data.get("api_equiv_usd"))
            tot_tok += max(0, int(desktop_data.get("input_tokens", 0) or 0)) + max(0, int(desktop_data.get("output_tokens", 0) or 0))
        roi = round(extracted / (monthly * scale), 2) if monthly * scale > 0.0 else 0.0
        naive_zombie = sessions <= 3 or roi < 0.2
        s30 = None if (window_days > 3 or sessions_30d_by_plan is None) else sessions_30d_by_plan.get(str(sub.get("id") or pid), sessions_30d_by_plan.get(pid))
        verdict = "zombie" if ((s30 is not None and int(s30) <= 3) or (window_days > 3 and naive_zombie)) else ("underused" if roi < 1.0 else ("healthy" if (window_days <= 3 and naive_zombie) or roi < 3.0 else "high_roi"))
        cards.append({"id": str(sub.get("id") or pid), "name": str(sub.get("name") or sub.get("id") or "Subscription"), "kind": "subscription", "provider": str(sub.get("provider") or pid), "monthly_cost_usd": monthly, "api_equiv_extracted_usd": round(extracted, 2), "roi_mult": roi, "sessions_30d": sessions, "effective_cost_per_session_usd": round(monthly / sessions, 2) if sessions > 0 else monthly, "verdict": verdict, **_card_additive_fields(extracted=extracted, bloat_api_usd=bloat_usd, total_tokens=tot_tok, wasted_tokens=w_tok, wbc_saved=wbc_saved)})

    # If threads didn't carry per-thread shield_saved_usd, allocate window direct_saved_usd across active subs by cloud spend share.
    sub_cards = [c for c in cards if c.get("kind") == "subscription"]
    explicit_sub_saved = sum(_f(c.get("wbc_saved_usd")) for c in sub_cards)
    total_sub_extracted = sum(_f(c.get("api_equiv_extracted_usd")) for c in sub_cards)
    if direct_saved_usd > 0.0 and explicit_sub_saved <= 0.0 and total_sub_extracted > 0.0:
        for sc in sub_cards:
            share = _f(sc.get("api_equiv_extracted_usd")) / total_sub_extracted
            alloc_saved = round(max(0.0, direct_saved_usd * share), 2)
            prod = _f(sc.get("productive_api_equiv_usd"))
            sc["wbc_saved_usd"] = alloc_saved
            sc["runway_mult"] = round((prod + alloc_saved) / prod, 2) if prod > 0.0 else 1.0

    metered: dict[str, dict[str, Any]] = {}
    for ag_k, ag in by_agent.items():
        if ag_k not in ("local_metal", "body_proxy", "provider_api") and not ag.get("covered_by_sub") and _f(ag.get("actual_billed_usd")) > 0.0:
            ht, hw, hb, hs = by_h.get(ag_k, [0, 0, 0.0, 0.0])
            if ht == 0 and int(ag.get("tokens", 0) or 0) > 0:
                ht, hw = max(0, int(ag.get("tokens", 0) or 0)), max(0, int(ag.get("wasted_tokens", 0) or 0))
                hb = _f(ag.get("api_equiv_usd")) * (min(ht, hw) / ht) if ht > 0 else 0.0
            metered[ag_k] = {"id": f"metered_{ag_k}", "name": f"{ag.get('label') or ag_k} (Metered)", "kind": "metered", "provider": str(ag.get("quota_pool") or ag_k), "monthly_cost_usd": _f(ag.get("actual_billed_usd")), "api_equiv_extracted_usd": _f(ag.get("api_equiv_usd")), "sessions_30d": int(ag.get("threads", 0) or 0), "_ext": (int(ht), int(hw), float(hb), float(hs))}
    if proxy_rows:
        p_sav = sum(_f(r.get("shield_saved_usd") if r.get("shield_saved_usd") is not None else (r.get("saved_usd") if r.get("saved_usd") is not None else r.get("net_usd_saved"))) for r in proxy_rows)
        metered["body_proxy"] = {"id": "metered_body_proxy", "name": "body proxy Gateway (Metered)", "kind": "metered", "provider": "proxy", "monthly_cost_usd": sum(_f(r.get("actual_usd")) for r in proxy_rows), "api_equiv_extracted_usd": sum(_f(r.get("baseline_usd")) for r in proxy_rows), "sessions_30d": len(proxy_rows), "_ext": (sum(_proxy_tokens(r) for r in proxy_rows), 0, 0.0, p_sav)}
    for nb in net_api_buckets:
        prov, usd = str(nb.get("provider") or "api").lower(), _f(nb.get("net_usd"))
        ent = metered.setdefault(f"api_{prov}", {"id": f"metered_api_{prov}", "name": f"{prov.title()} Direct API", "kind": "metered", "provider": prov, "monthly_cost_usd": 0.0, "api_equiv_extracted_usd": 0.0, "sessions_30d": 0, "_ext": (0, 0, 0.0, 0.0)})
        ent["monthly_cost_usd"] += usd
        ent["api_equiv_extracted_usd"] += usd
        ent["sessions_30d"] += 1
        ent["_ext"] = (ent["_ext"][0] + max(0, int(nb.get("net_tokens", 0) or 0)), 0, 0.0, 0.0)
    for mc in metered.values():
        ht, hw, hb, hs = mc.pop("_ext")
        cost, raw_eq, sess = round(mc["monthly_cost_usd"], 2), mc["api_equiv_extracted_usd"], int(mc["sessions_30d"])
        eq = round(raw_eq, 2)
        cards.append({**mc, "monthly_cost_usd": cost, "api_equiv_extracted_usd": eq, "roi_mult": round(eq / cost, 2) if cost > 0.0 else 1.0, "effective_cost_per_session_usd": round(cost / sess, 2) if sess > 0 else cost, "verdict": "metered_spillover", **_card_additive_fields(extracted=raw_eq, bloat_api_usd=hb, total_tokens=ht, wasted_tokens=hw, wbc_saved=hs)})

    raw_loc_eq, loc_ev = _f(local_offload.get("api_equiv_usd")), int(local_offload.get("events", 0) or 0)
    loc_eq, (l_ht, l_hw, l_hb, l_hs) = round(raw_loc_eq, 2), by_h.get("local_metal", [0, 0, 0.0, 0.0])
    cards.append({"id": "local_metal", "name": "Local Metal (MLX / Ollama / :8080)", "kind": "local_metal", "provider": "apple_silicon", "monthly_cost_usd": 0.0, "api_equiv_extracted_usd": loc_eq, "roi_mult": round(loc_eq, 2) if loc_eq > 0 else 0.0, "sessions_30d": loc_ev, "effective_cost_per_session_usd": 0.0, "verdict": "high_roi" if (loc_ev > 0 or loc_eq > 0.0) else "healthy", **_card_additive_fields(extracted=raw_loc_eq, bloat_api_usd=float(l_hb), total_tokens=max(0, int(local_offload.get("tokens", 0) or 0)) + int(l_ht), wasted_tokens=int(l_hw), wbc_saved=float(l_hs) + raw_loc_eq)})
    return cards


def _resolve_dot_memory_db_path(dot_memory_db_path: Path | str | None = None) -> Path | None:
    if dot_memory_db_path is not None:
        p = Path(dot_memory_db_path).expanduser()
        p = p / "dot_memory.db" if p.is_dir() else p
        return p if p.is_file() else None
    env_finops, env_data = wbc_path_env("WBC_FINOPS_DIR"), wbc_path_env("WBC_DATA_DIR")
    if env_finops is not None or env_data is not None:
        return next((b / "dot_memory.db" for b in (env_finops, env_data) if b is not None and (b / "dot_memory.db").is_file()), None)
    cand = (Path(tempfile.gettempdir()) / f"wbc_test_finops_{os.getuid()}" if wbc_is_testing(include_pytest=True) else Path.home() / ".whole_body_compute") / "dot_memory.db"
    return cand if cand.is_file() else None


def _count_shipped_commits(db_path: Path | None, *, window_days: int, now_ts: float) -> int:
    if db_path is None or not db_path.is_file():
        return 0
    from whole_body_compute.finops.spend_categories import _parse_ts

    win_start, win_end = float(now_ts) - max(1, int(window_days)) * 86400.0, float(now_ts)
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
        try:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feature_events'").fetchone():
                return 0
            rows = conn.execute("SELECT DISTINCT source_id, created_at FROM feature_events WHERE source_kind = 'commit' AND source_id != ''").fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return 0
    return len({str(sid) for sid, raw_ts in rows if (ts := _parse_ts(raw_ts, -1.0)) > 0.0 and win_start <= ts <= win_end})


def build_delivery_efficiency_summary(
    *, subscriptions: list[dict[str, Any]], threads: list[dict[str, Any]], window_days: int, now_ts: float,
    dot_memory_db_path: Path | str | None = None, by_agent: dict[str, dict[str, Any]] | None = None,
    proxy_rows: list[dict[str, Any]] | None = None, net_api_buckets: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute window delivery efficiency (`$/commit` and `commits/$100`) from `dot_memory.db`."""
    from whole_body_compute.finops import spend_categories as _sc

    _f, _plan_pool, _resolve_thread_pool, _pilot = _sc._f, _sc._plan_pool, _sc._resolve_thread_pool, _sc._PILOT_HARNESSES
    eff_now, scale = time.time() if now_ts is None else float(now_ts), min(1.0, max(1.0, float(window_days)) / 30.0)
    active_pools = {_plan_pool(s) for s in subscriptions if s.get("active", True)}
    active_harnesses = {str(h).strip().lower() for s in subscriptions if s.get("active", True) for h in (s.get("harnesses") or []) if str(h).strip()}
    sub_cost, agent_map, metered_dev = sum(_f(s.get("monthly_usd")) * scale for s in subscriptions if s.get("active", True)), by_agent or {}, 0.0
    for th in threads:
        hk = str(th.get("harness") or "antigravity").lower()
        if th.get("scope") == "prod" or hk == "local_metal":
            continue
        pid = _resolve_thread_pool(th, agent_map)
        if not (bool((agent_map.get(hk) or {}).get("covered_by_sub")) or pid in active_pools or (hk in active_harnesses and not (hk.replace("-", "_").replace(" ", "_") in _pilot and pid == "google"))):
            metered_dev += _f(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd"))
    metered_dev += sum(_f(pr.get("actual_usd")) for pr in (proxy_rows or ()) if pr.get("scope") == "dev") + sum(_f(nb.get("net_usd")) for nb in (net_api_buckets or ()) if nb.get("scope") == "dev")
    dev_cost = round(sub_cost + metered_dev, 2)
    commits = _count_shipped_commits(_resolve_dot_memory_db_path(dot_memory_db_path), window_days=window_days, now_ts=eff_now)
    if commits <= 0:
        return {"shipped_commits": 0, "window_dev_cost_usd": dev_cost, "cost_per_commit_usd": None, "commits_per_100_usd": None}
    return {"shipped_commits": commits, "window_dev_cost_usd": dev_cost, "cost_per_commit_usd": round(dev_cost / commits, 2), "commits_per_100_usd": round((commits / dev_cost) * 100.0, 1) if dev_cost > 0.0 else None}


__all__ = ["_build_subscription_roi", "build_delivery_efficiency_summary"]
