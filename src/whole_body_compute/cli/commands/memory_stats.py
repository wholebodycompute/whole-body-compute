# ruff: noqa: BLE001
"""Unified Hippocampus & ROI memory statistics helpers."""

from __future__ import annotations

from typing import Any

from whole_body_compute.core.sqlite_db import connect_sqlite


def _format_age(ts: float | None, now: float) -> str:
    """Format a Unix timestamp into a compact relative age string."""
    if ts is None or ts <= 0:
        return "n/a"
    delta = max(0, int(now - ts))
    if delta < 60:
        return f"{delta}s ago"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86400}d ago"


def _safe_sqlite_table_counts(
    db_path: Any,
    tables: dict[str, str | None],
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Read file size, row counts, 24h deltas, and latest timestamp for SQLite tables (read-only)."""
    import sqlite3
    import time
    from pathlib import Path

    path = Path(db_path).expanduser()
    if not path.exists():
        return {"path": str(path), "exists": False, "size_mb": 0.0, "counts": {}, "last_24h": {}, "last_updated": None}
    ref_now = time.time() if now is None else now
    cutoff_24h = ref_now - 86400.0
    stat = path.stat()
    size_mb = round(stat.st_size / (1024 * 1024), 2)
    counts: dict[str, int] = {}
    last_24h: dict[str, int] = {}
    latest_ts: float = stat.st_mtime
    try:
        with connect_sqlite(path, readonly=True, busy_timeout_ms=1000) as conn:
            for tbl, ts_col in tables.items():
                try:
                    row = conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()
                    if row is not None:
                        counts[tbl] = int(row[0])
                    if ts_col:
                        r24 = conn.execute(
                            f'SELECT COUNT(*), MAX("{ts_col}") FROM "{tbl}" WHERE "{ts_col}" >= ?',
                            (cutoff_24h,),
                        ).fetchone()
                        if r24 is not None:
                            last_24h[tbl] = int(r24[0] or 0)
                            if r24[1] is not None:
                                latest_ts = max(latest_ts, float(r24[1]))
                except sqlite3.Error:
                    pass
    except sqlite3.Error:
        pass
    return {
        "path": str(path),
        "exists": True,
        "size_mb": size_mb,
        "counts": counts,
        "last_24h": last_24h,
        "last_updated": _format_age(latest_ts, ref_now),
    }


def _collect_unified_memory_stats() -> dict[str, Any]:
    """Collect unified read-only stats across Hippocampus DotMemory, symbols.db, and reflex_gates.sqlite."""
    import time
    from pathlib import Path

    from whole_body_compute.local.dot_memory import get_dot_store
    from whole_body_compute.local.symbols import _get_default_symbols_db

    now = time.time()
    store = get_dot_store()
    impact = store.get_memory_impact_summary()
    dot_stats = _safe_sqlite_table_counts(
        store.db_path,
        {
            "memories": "created_at",
            "state_capsules": "created_at",
            "episodic_timeline": "timestamp",
            "scout_digest_cache": "updated_at",
            "shield_savings_ledger": "timestamp",
            "memory_recall_events": "created_at",
        },
        now=now,
    )

    symbols_path = _get_default_symbols_db()
    symbols_stats = _safe_sqlite_table_counts(
        symbols_path,
        {"symbols": None, "file_meta": "mtime", "files_meta": "mtime"},
        now=now,
    )

    try:
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        reflex_path = (get_wbc_data_dir() / "reflex_gates.sqlite").expanduser()
    except Exception:
        reflex_path = Path.home() / ".whole_body_compute" / "reflex_gates.sqlite"
    reflex_stats = _safe_sqlite_table_counts(
        reflex_path,
        {"reflex_models": "updated_at", "reflex_samples": "created_at"},
        now=now,
    )

    roi_7d = store.get_memory_and_prompt_roi_scorecard(window_days=7.0)
    roi_24h = store.get_memory_and_prompt_roi_scorecard(window_days=1.0)

    return {
        "hippocampus": impact,
        "roi_scorecard_7d": roi_7d,
        "roi_scorecard_24h": roi_24h,
        "stores": {
            "dot_memory": dot_stats,
            "symbols": symbols_stats,
            "reflex_gates": reflex_stats,
        },
    }


def _print_hippocampus_scorecard(imp: dict[str, Any]) -> None:
    """Print the Hippocampus Recall & Outcome Scorecard."""
    hr = f"{imp['helpful_rate_pct']:.1f}%" if imp["helpful_rate_pct"] is not None else "calibrating (0 resolved)"
    print("[Hippocampus Recall & Outcome Scorecard]")
    print("─" * 84)
    art_suffix = (
        f" • {imp['structural_artifacts']} structural"
        if imp.get("structural_artifacts")
        else ""
    )
    print(
        f"  • Active Facts:      {imp['active_facts']} active "
        f"({imp['archived_facts']} archived/superseded{art_suffix})"
    )
    print(
        f"  • Embedded Coverage: {imp['embedded_active']}/{imp['active_facts']} "
        f"({imp['embedded_coverage_pct']:.1f}% Q4/vector indexed)"
    )
    print(
        f"  • Recall Utilization:{imp['utilized_active']}/{imp['active_facts']} "
        f"({imp['utilization_pct']:.1f}% recalled • {imp['total_recalls']} total hits)"
    )
    print(
        f"  • Causal Outcomes:   {imp['helpful_outcomes']} helpful / "
        f"{imp['harmful_outcomes']} harmful -> {hr}"
    )
    print("─" * 84)
    print()


def _print_roi_scorecard(roi_7d: dict[str, Any], roi_24h: dict[str, Any] | None = None) -> None:
    """Print the executive 7-metric Memory & Prompt ROI Scorecard."""
    m = roi_7d["memories"]
    u = roi_7d["usage"]
    a = roi_7d["accuracy"]
    f = roi_7d["failures"]
    c = roi_7d["cost"]
    s = roi_7d["savings"]

    acc_str = f"{a['accuracy_pct']:.1f}% ({a['helpful']} helpful / {a['harmful']} harmful)" if a["accuracy_pct"] is not None else "calibrating (0 graded)"
    roi_str = f"{s['roi_multiplier']:.1f}x ROI" if s["roi_multiplier"] is not None else "n/a"
    u24_suffix = ""
    if roi_24h:
        u24 = roi_24h["usage"]
        s24 = roi_24h["savings"]
        u24_suffix = f"  [24h: {u24['sessions_with_memory']}/{u24['sessions_observed']} sessions • ${s24['net_cost_saved_usd']:.2f} net]"

    print(f"[Memory & Prompt ROI Scorecard — Last 7 Days]{u24_suffix}")
    print("─" * 84)
    extras = []
    if m.get("structural_artifacts"):
        extras.append(f"{m['structural_artifacts']} structural")
    if m.get("meeting_notes"):
        extras.append(f"{m['meeting_notes']} meeting")
    extra_str = f" • {' • '.join(extras)}" if extras else ""
    print(f"  • Memories:          {m['active']} coding active ({m['used_active']} used, {m['unused_active']} unused) • {m['archived']} archived{extra_str}")
    print(f"  • Usage Rate:        {u['sessions_with_memory']}/{u['sessions_observed']} sessions ({u['usage_rate_pct']:.1f}%) • {u['total_recalls']} recalls")
    print(f"  • Accuracy:          {acc_str} • {a['pending']} ungraded ({a['ungraded_pct']:.0f}%)")
    print(f"  • Failures:          {f['memory_failures']} bad recalls • {f['rule_violation_retries']} rule-violation retries")
    print(
        f"  • Cost to Load:      ~{c['prompt_tokens_per_session']:,} tok/convo prompt + ~{c['avg_memory_tokens_per_hit']:,} tok/hit memory "
        f"-> ${c['est_load_cost_usd']:.2f} (${c['est_cached_load_cost_usd']:.2f} cached)"
    )
    print(
        f"  • Turns & Time:      ~{s['total_turns_saved']:,} turns saved ({s['memory_turns_saved']} memory + {s['shield_turns_saved']} shield) "
        f"• ~{s['est_time_saved_min']:.1f} min saved"
    )
    print(
        f"  • Net Savings:       ${s['gross_cost_saved_usd']:.2f} gross - ${c['est_load_cost_usd']:.2f} load = "
        f"${s['net_cost_saved_usd']:.2f} net ({roi_str})"
    )
    print("─" * 84)
    print()


def _print_unified_memory_stats(stats: dict[str, Any]) -> None:
    """Print unified stats for Hippocampus DotMemory and daily-active SQLite stores."""
    if stats.get("roi_scorecard_7d"):
        _print_roi_scorecard(stats["roi_scorecard_7d"], stats.get("roi_scorecard_24h"))
    _print_hippocampus_scorecard(stats["hippocampus"])

    stores = stats["stores"]
    dot = stores["dot_memory"]
    sym = stores["symbols"]
    ref = stores["reflex_gates"]

    dot_c = dot["counts"]
    dot_24 = dot.get("last_24h", {})
    sym_c = sym["counts"]
    sym_24 = sym.get("last_24h", {})
    ref_c = ref["counts"]
    ref_24 = ref.get("last_24h", {})

    print(" [Daily-Active Memory & Reflex Stores]")
    print("─" * 84)
    if dot["exists"]:
        print(
            f"  • dot_memory.db ({dot['size_mb']:.2f} MB • {dot.get('last_updated') or 'n/a'}): "
            f"{dot_c.get('state_capsules', 0):,} flush capsules (+{dot_24.get('state_capsules', 0):,} 24h) • "
            f"{dot_c.get('episodic_timeline', 0):,} timeline (+{dot_24.get('episodic_timeline', 0):,} 24h)"
        )
        print(
            f"    ↳ {dot_c.get('scout_digest_cache', 0):,} scout digests (+{dot_24.get('scout_digest_cache', 0):,} 24h) • "
            f"{dot_c.get('shield_savings_ledger', 0):,} shield events (+{dot_24.get('shield_savings_ledger', 0):,} 24h) • "
            f"+{dot_24.get('memory_recall_events', 0):,} recalls 24h"
        )
    else:
        print(f"  • dot_memory.db: not found ({dot['path']})")

    if sym["exists"]:
        files_cnt = sym_c.get("file_meta", sym_c.get("files_meta", 0))
        files_24 = sym_24.get("file_meta", sym_24.get("files_meta", 0))
        print(
            f"  • symbols.db ({sym['size_mb']:.2f} MB • {sym.get('last_updated') or 'n/a'}): "
            f"{sym_c.get('symbols', 0):,} AST symbols • "
            f"{files_cnt:,} indexed files (+{files_24:,} touched 24h)"
        )
    else:
        print(f"  • symbols.db: not found ({sym['path']})")

    if ref["exists"]:
        print(
            f"  • reflex_gates.sqlite ({ref['size_mb']:.2f} MB • {ref.get('last_updated') or 'n/a'}): "
            f"{ref_c.get('reflex_models', 0):,} trained gates • "
            f"{ref_c.get('reflex_samples', 0):,} reflex samples (+{ref_24.get('reflex_samples', 0):,} 24h)"
        )
    else:
        print(f"  • reflex_gates.sqlite: not found ({ref['path']})")
    print("─" * 84)
    print()
