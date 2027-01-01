# ruff: noqa: BLE001, S110
"""Cognitive Sentry (`context`), Glymphatic (`flush`), morning `brief`, and `scorecard` handlers."""

from __future__ import annotations

import argparse
import json

from whole_body_compute.cli.commands.local_git_spend import (
    _fmt_tok,
    _handle_by_model_leaderboard,
)
from whole_body_compute.cli.commands.pro_and_immune import (
    _is_community_pro_gated,
    _render_community_context_banner,
    _require_pro_cli_feature,
)


def _build_flush_savings_summary(
    res: dict[str, object],
    feat_attr: dict[str, object] | None,
) -> dict[str, object]:
    """Build projected per-flush and daily savings summary for `body flush`."""
    raw_shed = res.get("shed_tokens_at_flush")
    if isinstance(raw_shed, (int, float)):
        flush_tokens = max(0, int(raw_shed))
    else:
        kb = float(res.get("transcript_kb") or 0.0)
        flush_tokens = max(0, round(kb * 256.0) - 450)
    rate_per_tok = 3.00 / 1_000_000.0
    flush_usd = round(flush_tokens * rate_per_tok, 4)

    today_tokens = flush_tokens
    today_usd = flush_usd
    today_events = 1
    try:
        from whole_body_compute.finops.shield.savings import get_savings_summary

        s_today = get_savings_summary(window="today")
        if isinstance(s_today, dict):
            today_tokens = max(today_tokens, int(s_today.get("direct_tokens_saved") or 0))
            raw_usd = float(s_today.get("api_dollars_saved_est") or 0.0)
            if raw_usd > today_usd:
                today_usd = round(raw_usd, 4)
            today_events = max(today_events, int(s_today.get("total_events") or 0))
    except Exception:
        pass

    summary: dict[str, object] = {
        "estimated": True,
        "this_flush": {
            "tokens_saved": flush_tokens,
            "usd_saved": flush_usd,
        },
        "today_saved": {
            "tokens_saved": today_tokens,
            "usd_saved": today_usd,
            "events": today_events,
        },
        "today_saved_by_feature": [],
    }
    fkey = str((feat_attr or {}).get("feature_key") or "").strip()
    by_feat: dict[str, dict[str, object]] = {}
    try:
        from whole_body_compute.onboarding.pro_loader import load_pro_features_module

        feat_mod = load_pro_features_module()
        rows = feat_mod.get_all_feature_savings_today(limit=10) if feat_mod is not None else []
        for row in rows:
            rk = str(row.get("feature_key") or "").strip()
            if not rk:
                continue
            by_feat[rk] = {
                "feature": rk,
                "tokens_saved": int(row.get("tokens_saved") or 0),
                "events": int(row.get("events") or 0),
            }
    except Exception:
        pass
    if fkey:
        existing = by_feat.get(fkey)
        if existing is not None:
            existing["tokens_saved"] = max(flush_tokens, int(existing["tokens_saved"]))
            existing["events"] = max(int(existing.get("events") or 0), 1)
        else:
            by_feat[fkey] = {
                "feature": fkey,
                "tokens_saved": flush_tokens,
                "events": 1,
            }
    if by_feat:
        summary["today_saved_by_feature"] = sorted(
            by_feat.values(),
            key=lambda r: int(r["tokens_saved"]),
            reverse=True,
        )
    return summary


def _compact_flush_json_payload(res: dict[str, object]) -> dict[str, object]:
    """Return a minimal JSON receipt for spawned handoffs to avoid bloating the echo turn."""
    bridge = res.get("bridge") if isinstance(res.get("bridge"), dict) else {}
    spawn_details = bridge.get("spawn_details") if isinstance(bridge.get("spawn_details"), dict) else {}
    savings = res.get("savings_summary") if isinstance(res.get("savings_summary"), dict) else {}
    tf = savings.get("this_flush") if isinstance(savings.get("this_flush"), dict) else {}
    out: dict[str, object] = {
        "status": res.get("status", "flushed"),
        "capsule_id": res.get("capsule_id"),
        "conv_id": res.get("conv_id"),
        "new_conversation_id": res.get("new_conversation_id") or bridge.get("new_conversation_id"),
        "new_conversation_link": res.get("new_conversation_link") or bridge.get("new_conversation_link"),
        "shed_tokens_at_flush": res.get("shed_tokens_at_flush"),
        "usd_saved_est": tf.get("usd_saved"),
        "duration_ms": res.get("duration_ms"),
        "method": spawn_details.get("method"),
        "model": spawn_details.get("model"),
    }
    if res.get("feature_attribution"):
        out["feature_attribution"] = res["feature_attribution"]
    return out


def _print_flush_savings_summary(summary: dict[str, object]) -> None:
    """Print the concise habit-loop savings receipt for `body flush`."""
    tf = summary["this_flush"]
    td = summary["today_saved"]
    assert isinstance(tf, dict) and isinstance(td, dict)
    print(
        f"  • This flush shed: ~{_fmt_tok(int(tf['tokens_saved']))} tokens "
        f"(~${float(tf['usd_saved']):.2f})"
    )
    print(
        f"  • Today saved:    ~{_fmt_tok(int(td['tokens_saved']))} tokens "
        f"(~${float(td['usd_saved']):.2f})"
    )


def dispatch_cognitive_and_scorecard(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd in ("context", "csi", "watchdog"):
        show_all = getattr(args, "all", False)
        show_insights = getattr(args, "insights", False)
        target_cid = getattr(args, "conv_id", None)
        auto_flush = getattr(args, "auto", False)
        by_model = getattr(args, "by_model", False)
        is_json = getattr(args, "json", False)

        # Gate Pro-only submodes (`--auto` flush, `--insights`, `--models`), while letting read-only CSI run free!
        if auto_flush or show_insights or by_model:
            _require_pro_cli_feature("glymphatic_flush")
        if by_model:
            return _handle_by_model_leaderboard(args)

        if _is_community_pro_gated("glymphatic_flush"):
            from whole_body_compute.finops_audit import (
                inspect_conversation_lightweight,
                list_conversations_lightweight,
            )

            if show_all:
                items = list_conversations_lightweight(limit=int(getattr(args, "limit", 5) or 5))
                for it in items:
                    it["pro_flush_locked"] = True
                if is_json:
                    print(json.dumps(items, indent=2))
                elif not items:
                    print("\n[IDLE] No active Antigravity or Claude Code conversations found.\n")
                else:
                    for it in items:
                        print(_render_community_context_banner(it))
                return 0

            lw = inspect_conversation_lightweight(conv_id=target_cid)
            if not lw:
                if is_json:
                    print(
                        json.dumps(
                            {"status": "not_found", "message": "No conversation transcript found"},
                            indent=2,
                        )
                    )
                else:
                    print(
                        "\n[IDLE] No active Antigravity or Claude Code conversation transcript found.\n"
                    )
                return 1
            lw["pro_flush_locked"] = True
            lw["upgrade_hint"] = "Run `body upgrade --open` ($29/mo Pro) to unlock 1-click `body flush --auto` handoffs."
            if is_json:
                print(json.dumps(lw, indent=2))
            else:
                print(_render_community_context_banner(lw))
            return 0 if lw.get("health_tier") != "RED" else 1

        from whole_body_compute.organs.cognitive_sentry import (
            CognitiveThermalSentry,
            UltradianGlymphaticFlush,
            format_cognitive_insights_report,
            format_context_banner,
        )

        sentry = CognitiveThermalSentry()

        if show_insights:
            insights = sentry.generate_longitudinal_insights(limit=getattr(args, "limit", 25))
            if is_json:
                print(json.dumps(insights, indent=2))
            else:
                print(format_cognitive_insights_report(insights))
            return 0

        if show_all:
            convs = sentry.list_active_conversations(limit=getattr(args, "limit", 5))
            if is_json:
                print(json.dumps([c.to_dict() for c in convs], indent=2))
            else:
                if not convs:
                    print("\n[IDLE] No active Antigravity conversations found in brain logs.\n")
                for c in convs:
                    print(format_context_banner(c))
            return 0

        metrics = sentry.inspect_conversation(target_cid)
        if not metrics:
            if is_json:
                print(
                    json.dumps(
                        {"status": "not_found", "message": "No conversation transcript found"},
                        indent=2,
                    )
                )
            else:
                print(
                    "\n[IDLE] No conversation transcript found. Ensure you are running within an Antigravity project.\n"
                )
            return 1

        # Record inspection in MemoryStore telemetry ledger
        try:
            from whole_body_compute.local.dot_memory import get_dot_store

            get_dot_store().record_cognitive_telemetry_event(
                metrics.to_dict(), event_type="CLI_CONTEXT_CHECK"
            )
        except Exception:
            pass

        if is_json:
            print(json.dumps(metrics.to_dict(), indent=2))
        else:
            print(format_context_banner(metrics))

        # Auto-flush if requested and saturated (YELLOW or RED)
        if auto_flush and metrics.health_tier in ("YELLOW", "RED"):
            flush_res = UltradianGlymphaticFlush.run_flush(
                conv_id=metrics.conv_id,
                auto_bridge=True,
            )
            try:
                from whole_body_compute.onboarding.pro_loader import (
                    load_pro_features_module,
                )

                feat_mod = load_pro_features_module()
                if feat_mod is not None:
                    feat_mod.record_flush_for_active_feature(flush_res, allow_local_llm=False)
            except Exception:
                pass
            if not is_json:
                print(
                    f"[Zero-Click Handoff] State Capsule `{flush_res['capsule_id']}` saved to dot_memory.db."
                )
                if flush_res.get("new_conversation_link"):
                    print(f"New Thread:     {flush_res['new_conversation_link']}")
                if flush_res.get("handoff_announcement"):
                    print(
                        f"\n[AGENT HANDOFF ANNOUNCEMENT - INCLUDE THIS LINK IN YOUR REPLY TO THE USER]:\n"
                        f"{flush_res['handoff_announcement']}\n"
                    )
                print("Resumption prompt copied to macOS clipboard via pbcopy.")
                print("=" * 80)
                print(flush_res["resumption_prompt"])
                print("=" * 80 + "\n")

        return 0 if metrics.health_tier != "RED" else 1

    if cmd in ("flush", "handoff"):
        _require_pro_cli_feature("glymphatic_flush")
        from whole_body_compute.organs.cognitive_sentry import UltradianGlymphaticFlush

        target_cid = getattr(args, "conv_id", None)
        goal = getattr(args, "goal", None)
        milestone = getattr(args, "milestone", None)
        next_step = getattr(args, "next_step", None)
        artifacts = getattr(args, "artifacts", None)
        slack_thread = getattr(args, "slack_thread", None)
        # Zero-click handoff is the CLI default for `body flush`; `--auto` is kept as a no-op alias
        # and `--no-spawn` opts out of opening/submitting a fresh conversation tab.
        auto_bridge = True
        no_spawn = getattr(args, "no_spawn", False)
        explicit_spawn = getattr(args, "spawn", None)
        spawn_conv: bool | None = (
            False if no_spawn else (True if explicit_spawn else None)
        )
        spawn_app = getattr(args, "spawn_app", "Antigravity") or "Antigravity"
        submit_spawned = not bool(getattr(args, "no_submit", False))
        evict_models = getattr(args, "evict_models", False)
        spawn_model = getattr(args, "model", None)
        is_json = getattr(args, "json", False)

        res = UltradianGlymphaticFlush.run_flush(
            conv_id=target_cid,
            goal=goal,
            milestone=milestone,
            next_step=next_step,
            artifacts=artifacts,
            slack_thread=slack_thread,
            auto_bridge=auto_bridge,
            spawn_conversation=spawn_conv,
            spawn_app=spawn_app,
            submit_spawned=submit_spawned,
            evict_models=evict_models,
            model=spawn_model,
        )
        feat_attr = None
        try:
            from whole_body_compute.onboarding.pro_loader import (
                load_pro_features_module,
            )

            feat_mod = load_pro_features_module()
            feat_res = (
                feat_mod.record_flush_for_active_feature(
                    res,
                    explicit_feature=getattr(args, "feature", None),
                    disabled=bool(getattr(args, "no_feature", False)),
                )
                if feat_mod is not None
                else None
            )
            if feat_res:
                feat_attr = {
                    "feature_key": feat_res["feature_key"],
                    "resolution": feat_res.get("resolution"),
                    "confidence": feat_res.get("confidence"),
                }
                res["feature_attribution"] = feat_attr
                prompt_str = res.get("resumption_prompt") or ""
                badge = f"[Active Feature: {feat_attr['feature_key']}]"
                if prompt_str and badge not in prompt_str:
                    res["resumption_prompt"] = f"{badge}\n{prompt_str}"
        except Exception:
            pass

        savings_summary = _build_flush_savings_summary(res, feat_attr)
        res["savings_summary"] = savings_summary

        if is_json:
            new_cid = res.get("new_conversation_id") or (
                res.get("bridge", {}).get("new_conversation_id")
                if isinstance(res.get("bridge"), dict)
                else None
            )
            if new_cid and not getattr(args, "full", False):
                print(json.dumps(_compact_flush_json_payload(res), separators=(",", ":")))
            else:
                print(json.dumps(res, indent=2))
        else:
            print("\n[Ultradian Glymphatic Flush & Context Handoff]")
            print("=" * 80)
            print(f"  • Capsule ID:     {res['capsule_id']} (Conv: {res['short_id']})")
            if feat_attr:
                print(
                    f"  • Feature:        {feat_attr['feature_key']} "
                    f"({feat_attr['resolution']}, conf {feat_attr['confidence']:.2f})"
                )
            print(
                f"  • Saturation:     CSI {res['csi']:.3f} • Tier: {res['health_tier']} "
                f"({res['steps']} steps, {res['transcript_kb']:.0f} KB)"
            )
            print(f"  • Grounding:      {res['capsule']['git_status_summary']}")
            print(f"  • Artifacts:      {len(res['capsule']['artifact_digests'])} cryptographic SHA-256 digests")
            if res["capsule"]["slack_metadata"]:
                slack_s = (
                    res["capsule"]["slack_metadata"].get("permalink")
                    or res["capsule"]["slack_metadata"].get("thread_ts")
                )
                print(f"  • External Comms: Slack thread {slack_s}")
            print("  • Hippocampus:    Persisted to SQLite WAL (~/.whole_body_compute/dot_memory.db)")
            print(
                f"  • Metabolic Flush: {res['hygiene'].get('purged_noise', 0)} noise rows purged, "
                f"{res['hygiene'].get('purged_duplicates', 0)} duplicates removed"
            )
            if auto_bridge or spawn_conv:
                bridge_info = res.get("bridge") or {}
                new_link = res.get("new_conversation_link") or bridge_info.get("new_conversation_link")
                spawn_badge = (
                    f"Spawned fresh thread in {spawn_app}"
                    if bridge_info.get("conversation_spawned")
                    else "Auto-spawn skipped"
                )
                print(
                    f"  • Zero-Click:     Copied to clipboard (pbcopy) • {spawn_badge} • IPC emitted • Spoken alert"
                )
                if new_link:
                    print(f"  • New Thread:     {new_link}")
            if evict_models and res.get("perfusion"):
                print(
                    f"  • Perfusion:      Reclaimed {res['perfusion'].get('reclaimed_ram_gb', 0):.1f} GB Unified RAM"
                )
            _print_flush_savings_summary(savings_summary)
            print("=" * 80)
            if res.get("handoff_announcement"):
                print(
                    "\n[AGENT HANDOFF ANNOUNCEMENT - INCLUDE THIS LINK IN YOUR REPLY TO THE USER]:"
                )
                print(res["handoff_announcement"])
            print("\n[Ready-to-Paste Resumption Prompt for Fresh Thread]:\n")
            print(res["resumption_prompt"])
            print("\n" + "=" * 80 + "\n")

        return 0

    if cmd in ("brief", "duet", "morning"):
        from whole_body_compute.brief import (
            build_sovereign_briefing,
            format_briefing_terminal,
            run_interactive_approval_gate,
            speak_briefing,
        )

        channel = getattr(args, "channel", "morning") or "morning"
        window = getattr(args, "window", "24h") or "24h"
        do_speak = getattr(args, "speak", False)
        voice = getattr(args, "voice", "Christopher") or "Christopher"
        speed = float(getattr(args, "speed", 1.35) or 1.35)
        do_approve = getattr(args, "approve", False)
        auto_approve = getattr(args, "auto_approve", False)
        is_json = getattr(args, "json", False)

        briefing = build_sovereign_briefing(
            channel=channel,
            window=window,
        )

        if do_speak:
            briefing["speech_playback"] = speak_briefing(
                briefing.get("spoken_script", ""),
                voice=voice,
                speed=speed,
            )

        if do_approve:
            run_interactive_approval_gate(
                briefing=briefing,
                auto_approve=auto_approve,
            )

        if is_json:
            print(json.dumps(briefing, indent=2))
        else:
            print(format_briefing_terminal(briefing))
        return 0

    if cmd in ("report", "metrics", "scorecard", "kpi"):
        if getattr(args, "subscriptions", False):
            from whole_body_compute.subscription_audit import (
                compute_subscription_burst_audit,
                format_subscription_burst_table,
            )

            sub_days = max(1, int(getattr(args, "days", 28) or 28))
            inc_bench = bool(getattr(args, "include_benchmarks", True))
            sub_report = compute_subscription_burst_audit(
                days=sub_days,
                include_benchmarks=inc_bench,
            )
            if getattr(args, "json", False):
                print(json.dumps(sub_report, indent=2))
            else:
                print(format_subscription_burst_table(sub_report))
            return 0

        if getattr(args, "by_model", False):
            return _handle_by_model_leaderboard(args)

        from pathlib import Path

        from whole_body_compute.metrics import (
            build_canonical_metrics_report,
            format_metrics_terminal_table,
            format_session_handoff_receipt,
            write_metrics_ledger,
        )

        window = getattr(args, "window", None) or "24h"
        trend = getattr(args, "trend", "7d") or "7d"
        conv_id = getattr(args, "conv_id", None)
        write_ledger = getattr(args, "write_ledger", True)
        output_path = getattr(args, "output_path", None)
        show_receipt = getattr(args, "receipt", False)
        is_json = getattr(args, "json", False)

        report = build_canonical_metrics_report(
            window=window,
            trend_window=trend,
            conv_id=conv_id,
        )

        if write_ledger:
            ledger_p = write_metrics_ledger(
                report=report,
                path=Path(output_path) if output_path else None,
            )
            report["ledger_path"] = str(ledger_p)

        if is_json:
            print(json.dumps(report, indent=2))
        elif show_receipt:
            print(format_session_handoff_receipt(report))
        else:
            print(format_metrics_terminal_table(report))
            if write_ledger and report.get("ledger_path"):
                print(f"Synchronized Canonical 5-Pillar Metrics Ledger -> `{report['ledger_path']}`\n")
        return 0
    return None
