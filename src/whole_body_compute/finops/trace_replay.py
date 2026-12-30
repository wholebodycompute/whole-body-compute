"""Deterministic offline trace replay for Day-0 counterfactual savings receipts.

Replays raw local transcripts (Claude Code, Antigravity, Codex, Hermes) at $0.00
CPU-only without requiring pre-installed WBC hooks, computing honest recoverable
savings across four non-overlapping levers:
  1. Prefix cache-bust prevention (`prefix_invalidated` drops within provider TTL)
  2. Oversized file-read slicing (`read_file` / `Read` / `view_file` > 16 KB)
  3. Unbounded shell stdout compaction (`run_command` / `Bash` / `shell` > 8 KB)
  4. `200K+` long-context pricing cliff carry (`body flush` break-even adjusted)
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from whole_body_compute.daily_coach.session_collectors import _classify_cache_drop
from whole_body_compute.finops.trace_replay_parsers import (
    _DEFAULT_MAX_SESSIONS,
    _READ_SLICE_THRESHOLD_BYTES,
    _SHELL_COMPACT_THRESHOLD_BYTES,
    TraceEpisode,
    TraceTurn,
    discover_trace_episodes,
    parse_antigravity_transcript,
    parse_claude_code_transcript,
    parse_generic_jsonl_transcript,
)
from whole_body_compute.local.reflex_gate.policy_guards import provider_cache_ttl_sec
from whole_body_compute.proxy.pricing import (
    compute_proxy_call_cost,
    lookup_proxy_model_pricing,
)

__all__ = [
    "DEFAULT_WINDOW",
    "LOOKAHEAD_HORIZON_TURNS",
    "TraceEpisode",
    "TraceTurn",
    "compute_turn_lookahead_recall",
    "discover_trace_episodes",
    "format_replay_receipt",
    "parse_antigravity_transcript",
    "parse_claude_code_transcript",
    "parse_generic_jsonl_transcript",
    "parse_window_hours",
    "replay_episode_counterfactual",
    "run_offline_trace_replay",
]

LOOKAHEAD_HORIZON_TURNS = 3
_LOOKAHEAD_PASS_MAX_REREAD = 0.25
_LOOKAHEAD_WARN_MAX_REREAD = 0.40
_LOOKAHEAD_MIN_SAMPLES = 3

DEFAULT_WINDOW = "7d"
WINDOW_HOURS_MAP: dict[str, float] = {
    "24h": 24.0,
    "1d": 24.0,
    "7d": 168.0,
    "14d": 336.0,
    "30d": 720.0,
    "all": 3650.0 * 24.0,
}

_BYTES_PER_TOKEN = 4.0
_READ_NET_REDUCTION = 0.725  # 85% slice compression minus 14.6% empirical re-read alpha
_READ_CARRY_TURNS_CAP = 12
_SHELL_NET_REDUCTION = 0.65
_SHELL_CARRY_TURNS_CAP = 10
_CLIFF_MIN_TURNS = 3
_FLUSH_RESET_CACHE_WRITE_TOKENS = 25_000
_FLUSH_RESET_OUTPUT_TOKENS = 1_200
_MAX_EPISODE_SAVINGS_RATIO = 0.85

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([hdw])\s*$", re.IGNORECASE)

_LEVER_LABELS: dict[str, str] = {
    "prefix_cache_bust": "Prefix Cache-Bust Prevention",
    "oversized_reads": "Oversized File Read Slicing (>16KB)",
    "unbounded_shell": "Unbounded Shell Output Compaction (>8KB)",
    "long_context_cliff": "200K+ Long-Context Cliff Carry",
}


def parse_window_hours(window: str | None = None, days: float | None = None) -> tuple[str, float]:
    """Resolve a window label ('24h', '7d', '30d', 'all', '12h') or `--days` into (label, hours)."""
    if days is not None:
        d = max(0.05, float(days))
        return (f"{int(d)}d" if d.is_integer() else f"{d:.1f}d"), d * 24.0
    raw = str(window or DEFAULT_WINDOW).strip().lower()
    if raw in WINDOW_HOURS_MAP:
        return raw, WINDOW_HOURS_MAP[raw]
    m = _DURATION_RE.match(raw)
    if m:
        qty = max(0.1, float(m.group(1)))
        unit = m.group(2).lower()
        mult = 1.0 if unit == "h" else (24.0 if unit == "d" else 168.0)
        return raw, qty * mult
    return DEFAULT_WINDOW, WINDOW_HOURS_MAP[DEFAULT_WINDOW]


def replay_episode_counterfactual(episode: TraceEpisode) -> dict[str, Any]:
    """Deterministically evaluate counterfactual WBC savings across a single TraceEpisode."""
    turns = episode.turns
    n_turns = len(turns)
    actual_usd = 0.0
    total_in = total_out = 0
    cb_cnt = cb_tok = rd_cnt = rd_tok = sh_cnt = sh_tok = cliff_cnt = 0
    cb_usd = rd_cons = rd_proj = sh_cons = sh_proj = cliff_surcharge = 0.0
    cliff_model = episode.model or (turns[-1].model if turns else "claude-sonnet-4-5")
    prev_ts: float | None = None
    prev_cr = 0

    for idx, turn in enumerate(turns):
        total_in += turn.input_tokens
        total_out += turn.output_tokens
        receipt = compute_proxy_call_cost(
            turn.model,
            uncached_input_tokens=turn.uncached_input_tokens,
            cache_write_tokens=turn.cache_write_tokens,
            cache_read_tokens=turn.cache_read_tokens,
            output_tokens=turn.output_tokens,
            apply_long_context_cliff=True,
            context_tokens=turn.input_tokens,
        )
        actual_usd += receipt.actual_billed_usd
        in_p, cw_p, cr_p, _ = lookup_proxy_model_pricing(
            turn.model, prompt_tokens=turn.input_tokens, apply_long_context_cliff=True
        )

        drop_kind = _classify_cache_drop(
            prev_ts=prev_ts,
            cur_ts=turn.ts,
            prev_cr=prev_cr,
            cur_cr=turn.cache_read_tokens,
            step_ctx=turn.input_tokens,
            ttl_sec=provider_cache_ttl_sec(turn.model),
        )
        if drop_kind == "prefix_invalidated":
            busted = max(0, min(prev_cr, turn.uncached_input_tokens + turn.cache_write_tokens))
            if busted > 0 and in_p > cr_p:
                eff_p = cw_p if turn.cache_write_tokens >= busted else in_p
                cb_cnt += 1
                cb_tok += busted
                cb_usd += (busted / 1_000_000.0) * max(0.0, eff_p - cr_p)

        rem = max(0, n_turns - idx - 1)
        if turn.read_unbounded_bytes >= _READ_SLICE_THRESHOLD_BYTES:
            saved = int((turn.read_unbounded_bytes / _BYTES_PER_TOKEN) * _READ_NET_REDUCTION)
            if saved > 0:
                rd_cnt += 1
                rd_tok += saved
                d_usd = (saved / 1_000_000.0) * in_p
                rd_cons += d_usd
                rd_proj += d_usd + (saved / 1_000_000.0) * cr_p * min(rem, _READ_CARRY_TURNS_CAP)

        if turn.shell_unbounded_bytes >= _SHELL_COMPACT_THRESHOLD_BYTES:
            saved = int((turn.shell_unbounded_bytes / _BYTES_PER_TOKEN) * _SHELL_NET_REDUCTION)
            if saved > 0:
                sh_cnt += 1
                sh_tok += saved
                d_usd = (saved / 1_000_000.0) * in_p
                sh_cons += d_usd
                sh_proj += d_usd + (saved / 1_000_000.0) * cr_p * min(rem, _SHELL_CARRY_TURNS_CAP)

        if receipt.long_context_cliff_applied:
            base = compute_proxy_call_cost(
                turn.model,
                uncached_input_tokens=turn.uncached_input_tokens,
                cache_write_tokens=turn.cache_write_tokens,
                cache_read_tokens=turn.cache_read_tokens,
                output_tokens=turn.output_tokens,
                apply_long_context_cliff=False,
                context_tokens=turn.input_tokens,
            )
            surcharge = max(0.0, receipt.actual_billed_usd - base.actual_billed_usd)
            if surcharge > 0.0:
                cliff_cnt += 1
                cliff_surcharge += surcharge
                cliff_model = turn.model

        if turn.ts is not None:
            prev_ts = turn.ts
        prev_cr = turn.cache_read_tokens

    cliff_net = 0.0
    if cliff_cnt >= _CLIFF_MIN_TURNS and cliff_surcharge > 0.0:
        _, base_cw_p, _, base_out_p = lookup_proxy_model_pricing(
            cliff_model, prompt_tokens=50_000, apply_long_context_cliff=False
        )
        flush_cost = (
            (_FLUSH_RESET_CACHE_WRITE_TOKENS / 1_000_000.0) * base_cw_p
            + (_FLUSH_RESET_OUTPUT_TOKENS / 1_000_000.0) * base_out_p
        )
        cliff_net = max(0.0, cliff_surcharge - flush_cost)

    raw_cons = cb_usd + rd_cons + sh_cons + cliff_net
    raw_proj = cb_usd + rd_proj + sh_proj + cliff_net
    cap = actual_usd * _MAX_EPISODE_SAVINGS_RATIO
    sc_proj = min(1.0, cap / raw_proj) if raw_proj > 0.0 else 1.0
    sc_cons = min(1.0, cap / raw_cons) if raw_cons > 0.0 else 1.0

    levers = {
        "prefix_cache_bust": {"events": cb_cnt, "tokens": cb_tok, "conservative_usd": round(cb_usd * sc_cons, 4), "projected_usd": round(cb_usd * sc_proj, 4)},
        "oversized_reads": {"events": rd_cnt, "tokens": rd_tok, "conservative_usd": round(rd_cons * sc_cons, 4), "projected_usd": round(rd_proj * sc_proj, 4)},
        "unbounded_shell": {"events": sh_cnt, "tokens": sh_tok, "conservative_usd": round(sh_cons * sc_cons, 4), "projected_usd": round(sh_proj * sc_proj, 4)},
        "long_context_cliff": {"events": cliff_cnt, "tokens": 0, "conservative_usd": round(cliff_net * sc_cons, 4), "projected_usd": round(cliff_net * sc_proj, 4)},
    }
    dom = max(levers.items(), key=lambda kv: kv[1]["projected_usd"])[0]
    if levers[dom]["projected_usd"] <= 0.0:
        dom = "none"

    return {
        "session_id": episode.session_id,
        "harness_id": episode.harness_id,
        "title": episode.title,
        "model": episode.model,
        "turns": n_turns,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "actual_usd": round(actual_usd, 4),
        "recoverable_conservative_usd": round(min(raw_cons, cap), 4),
        "recoverable_projected_usd": round(min(raw_proj, cap), 4),
        "dominant_lever": dom,
        "levers": levers,
    }


def run_offline_trace_replay(
    *,
    window: str = DEFAULT_WINDOW,
    days: float | None = None,
    harness: str | None = None,
    top: int = 5,
    max_sessions: int = _DEFAULT_MAX_SESSIONS,
    now_ts: float | None = None,
    claude_dir: str | Path | None = None,
    codex_dir: str | Path | None = None,
    hermes_dir: str | Path | None = None,
    brain_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run deterministic Day-0 counterfactual trace replay across local raw transcripts."""
    t0 = time.perf_counter()
    win_label, hours = parse_window_hours(window=window, days=days)
    episodes = discover_trace_episodes(
        hours=hours,
        now_ts=now_ts,
        harness_filter=harness,
        max_sessions=max_sessions,
        claude_dir=claude_dir,
        codex_dir=codex_dir,
        hermes_dir=hermes_dir,
        brain_dir=brain_dir,
    )
    lever_keys = ("prefix_cache_bust", "oversized_reads", "unbounded_shell", "long_context_cliff")
    totals_by_lever = {k: {"events": 0, "tokens": 0, "conservative_usd": 0.0, "projected_usd": 0.0} for k in lever_keys}
    by_harness: dict[str, dict[str, Any]] = {}
    scored: list[dict[str, Any]] = []
    total_turns = 0
    total_actual = total_cons = total_proj = 0.0

    for ep in episodes:
        res = replay_episode_counterfactual(ep)
        scored.append(res)
        total_turns += res["turns"]
        total_actual += res["actual_usd"]
        total_cons += res["recoverable_conservative_usd"]
        total_proj += res["recoverable_projected_usd"]
        h = by_harness.setdefault(res["harness_id"], {"episodes": 0, "turns": 0, "actual_usd": 0.0, "recoverable_projected_usd": 0.0})
        h["episodes"] += 1
        h["turns"] += res["turns"]
        h["actual_usd"] = round(h["actual_usd"] + res["actual_usd"], 4)
        h["recoverable_projected_usd"] = round(h["recoverable_projected_usd"] + res["recoverable_projected_usd"], 4)
        for k in lever_keys:
            src, dst = res["levers"][k], totals_by_lever[k]
            dst["events"] += src["events"]
            dst["tokens"] += src["tokens"]
            dst["conservative_usd"] = round(dst["conservative_usd"] + src["conservative_usd"], 4)
            dst["projected_usd"] = round(dst["projected_usd"] + src["projected_usd"], 4)

    scored.sort(key=lambda r: (r["recoverable_projected_usd"], r["actual_usd"]), reverse=True)
    top_threads = [
        {
            "session_id": r["session_id"],
            "harness_id": r["harness_id"],
            "title": r["title"],
            "turns": r["turns"],
            "actual_usd": r["actual_usd"],
            "recoverable_projected_usd": r["recoverable_projected_usd"],
            "dominant_lever": r["dominant_lever"],
        }
        for r in scored[: max(0, int(top))]
        if r["recoverable_projected_usd"] > 0.0
    ]
    savings_pct = (100.0 * total_proj / total_actual) if total_actual > 0.0 else 0.0
    return {
        "window": win_label,
        "hours": hours,
        "episodes_scanned": len(episodes),
        "turns_scanned": total_turns,
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "cloud_cost_usd": 0.0,
        "actual_usd": round(total_actual, 2),
        "shielded_usd": round(max(0.0, total_actual - total_proj), 2),
        "recoverable_conservative_usd": round(total_cons, 2),
        "recoverable_projected_usd": round(total_proj, 2),
        "recoverable_pct": round(savings_pct, 1),
        "by_lever": totals_by_lever,
        "by_harness": by_harness,
        "top_leaky_threads": top_threads,
    }


def format_replay_receipt(report: dict[str, Any]) -> str:
    """Format an offline trace replay report as a concise terminal receipt."""
    lines = [
        f"Whole Body Compute - Offline Trace Replay ({report['window']}, $0.00 local)",
        f"Scanned {report['episodes_scanned']} threads / {report['turns_scanned']:,} turns in {report['runtime_ms']} ms",
        "",
        f"  Estimated Unshielded Spend : ${report['actual_usd']:,.2f}",
        f"  Counterfactual WBC Spend   : ${report['shielded_usd']:,.2f}",
        (
            f"  Recoverable Savings        : ${report['recoverable_projected_usd']:,.2f} "
            f"({report['recoverable_pct']:.1f}% | conservative: ${report['recoverable_conservative_usd']:,.2f})"
        ),
        "",
        "Breakdown by Protection Lever:",
    ]
    for key, label in _LEVER_LABELS.items():
        lv = report["by_lever"].get(key) or {}
        lines.append(
            f"  - {label:<40} {int(lv.get('events') or 0):>4} events | "
            f"${float(lv.get('projected_usd') or 0.0):>7.2f} proj (${float(lv.get('conservative_usd') or 0.0):.2f} direct)"
        )
    top = report.get("top_leaky_threads") or []
    if top:
        lines.extend(["", "Top Recoverable Threads:"])
        for item in top:
            lines.append(
                f"  - [{item['harness_id']}] {item['title'][:40]:<40} "
                f"({item['turns']}t) -> ${item['recoverable_projected_usd']:.2f} ({item['dominant_lever']})"
            )
    if report["episodes_scanned"] == 0:
        lines.extend(["", "No raw harness transcripts found in this window."])
    elif report["recoverable_projected_usd"] > 0.0:
        lines.extend(["", "Next step: run `body begin` to enable Blood-Brain Barrier & prefix cache shields."])
    return "\n".join(lines)


def _lookahead_gate_status(interventions: int, reread_rate: float) -> str:
    if interventions < _LOOKAHEAD_MIN_SAMPLES:
        return "INSUFFICIENT_DATA"
    if reread_rate <= _LOOKAHEAD_PASS_MAX_REREAD:
        return "PASS"
    if reread_rate <= _LOOKAHEAD_WARN_MAX_REREAD:
        return "WARN"
    return "FAIL"


def _ranges_overlap(a: Any, b: Any) -> bool:
    if not (isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == 2 and len(b) == 2):
        return False
    try:
        a0, a1 = int(a[0]), int(a[1])
        b0, b1 = int(b[0]), int(b[1])
    except (TypeError, ValueError):
        return False
    return a0 <= b1 and b0 <= a1


def compute_turn_lookahead_recall(
    events: list[dict[str, Any]],
    *,
    horizon_turns: int = LOOKAHEAD_HORIZON_TURNS,
    min_dt_sec: float = 0.0,
    follow_up_cost_tokens: float = 300.0,
) -> dict[str, Any]:
    """Measure empirical t+1..t+k re-read / symbol-retention recall per rule.

    Evaluates whether intervened tool events (deny/rewrite/auto-slice) trigger a
    follow-up request for the same target, overlapping line range, or pruned
    symbol within the next ``horizon_turns`` steps of the same conversation.
    """
    horizon = max(1, int(horizon_turns))
    by_conv: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        conv_id = str(ev.get("conversation_id") or "")
        if not conv_id:
            continue
        by_conv.setdefault(conv_id, []).append(ev)

    rule_stats: dict[str, dict[str, Any]] = {}
    total_interventions = 0
    total_rereads = 0
    total_target_hits = 0
    total_symbol_hits = 0

    for conv_events in by_conv.values():
        ordered = sorted(
            conv_events,
            key=lambda e: (int(e.get("step_idx") or e.get("turn_index") or 0), float(e.get("ts") or 0.0)),
        )
        n = len(ordered)
        for i, ev in enumerate(ordered):
            intervened = bool(ev.get("intervened")) or str(ev.get("decision") or "") in ("deny", "rewrite")
            if not intervened:
                continue
            rule_id = str(ev.get("rule_id") or ev.get("decision") or "unknown").strip() or "unknown"
            step_t = int(ev.get("step_idx") or ev.get("turn_index") or 0)
            ts_t = ev.get("ts")
            target_t = str(ev.get("target") or "").strip()
            syms_t = {str(s).strip() for s in (ev.get("symbols") or ()) if str(s).strip()}
            range_t = ev.get("line_range")

            st = rule_stats.setdefault(
                rule_id,
                {"rule_id": rule_id, "interventions": 0, "rereads": 0, "target_hits": 0, "symbol_hits": 0},
            )
            st["interventions"] += 1
            total_interventions += 1

            hit_target = False
            hit_symbol = False
            for j in range(i + 1, n):
                nxt = ordered[j]
                step_n = int(nxt.get("step_idx") or nxt.get("turn_index") or 0)
                delta = step_n - step_t
                if delta <= 0:
                    continue
                if delta > horizon:
                    break
                if (
                    min_dt_sec > 0.0
                    and ts_t is not None
                    and nxt.get("ts") is not None
                    and (float(nxt["ts"]) - float(ts_t)) < min_dt_sec
                ):
                    continue
                target_n = str(nxt.get("target") or "").strip()
                syms_n = {str(s).strip() for s in (nxt.get("symbols") or ()) if str(s).strip()}
                if target_t and target_n and target_t == target_n:
                    hit_target = True
                if syms_t and syms_n and (syms_t & syms_n):
                    hit_symbol = True
                if target_t and target_n == target_t and _ranges_overlap(range_t, nxt.get("line_range")):
                    hit_symbol = True
                if hit_target or hit_symbol:
                    break

            if hit_target or hit_symbol:
                st["rereads"] += 1
                total_rereads += 1
                if hit_target:
                    st["target_hits"] += 1
                    total_target_hits += 1
                if hit_symbol:
                    st["symbol_hits"] += 1
                    total_symbol_hits += 1

    per_rule: list[dict[str, Any]] = []
    for rule_id, st in sorted(
        rule_stats.items(),
        key=lambda kv: (kv[1]["interventions"], kv[1]["rereads"]),
        reverse=True,
    ):
        cnt = int(st["interventions"])
        rr = int(st["rereads"])
        rate = round(rr / float(cnt), 4) if cnt > 0 else 0.0
        recall = round(max(0.0, 1.0 - rate), 4)
        per_rule.append(
            {
                "rule_id": rule_id,
                "interventions": cnt,
                "rereads": rr,
                "target_hits": int(st["target_hits"]),
                "symbol_hits": int(st["symbol_hits"]),
                "reread_rate": rate,
                "retention_recall": recall,
                "est_penalty_tokens": round(rr * float(follow_up_cost_tokens)),
                "gate_status": _lookahead_gate_status(cnt, rate),
            }
        )

    overall_rate = round(total_rereads / float(total_interventions), 4) if total_interventions > 0 else 0.0
    return {
        "horizon_turns": horizon,
        "min_dt_sec": float(min_dt_sec),
        "interventions": total_interventions,
        "rereads": total_rereads,
        "target_hits": total_target_hits,
        "symbol_hits": total_symbol_hits,
        "reread_rate": overall_rate,
        "retention_recall": round(max(0.0, 1.0 - overall_rate), 4),
        "est_penalty_tokens": round(total_rereads * float(follow_up_cost_tokens)),
        "gate_status": _lookahead_gate_status(total_interventions, overall_rate),
        "per_rule": per_rule,
    }
