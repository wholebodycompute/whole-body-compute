"""Audit log & reflex DB coverage gap analyzer (`get_coverage_gaps`)."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_env
from whole_body_compute.core.sqlite_db import connect_sqlite

from .constants import (
    _ENV_ASSIGN_TOKEN_RE,
    _NON_SLICEABLE_MEDIA_SUFFIXES,
    _READ_TOOL_NAMES,
    _SH_CD_PREFIX_RE,
    _SH_ENV_PREFIX_RE,
    _SHELL_TOOL_NAMES,
    _SHELL_WRAPPER_TOKENS,
    _SOFT_REFLEX_THRESHOLDS,
)
from .detection import (
    _is_benchmark_or_ephemeral_row,
    _is_ephemeral_temp_target,
)
from .ledger import ShieldTelemetryLedger
from .roi import (
    _resolve_default_audit_log_path,
    _resolve_default_reflex_db_path,
    build_reflex_gate_roi,
)


def _extract_shell_two_token_prefix(cmd_str: str) -> str:
    """Extract a clean 2-token command prefix, stripping leading `cd <dir> &&` and `KEY=VAL` env assignments."""
    raw = (cmd_str or "").strip()
    if not raw:
        return ""
    first_seg = raw.splitlines()[0].strip()
    for _ in range(6):
        prev = first_seg
        first_seg = _SH_CD_PREFIX_RE.sub("", first_seg, count=1).strip()
        first_seg = _SH_ENV_PREFIX_RE.sub("", first_seg, count=1).strip()
        if first_seg == prev:
            break
    for sep in ("&&", "||", ";"):
        if sep in first_seg:
            cand = first_seg.split(sep, 1)[0].strip()
            if cand and not all(_ENV_ASSIGN_TOKEN_RE.match(t) for t in cand.split()):
                first_seg = cand
                break
    tokens = first_seg.split()
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if _ENV_ASSIGN_TOKEN_RE.match(tok) or tok in _SHELL_WRAPPER_TOKENS:
            idx += 1
            continue
        break
    rem = tokens[idx:]
    if not rem:
        return ""
    t0 = Path(rem[0].strip("'\"")).name or rem[0]
    if len(rem) == 1:
        return t0
    t1 = rem[1].strip("'\"")
    if t1 in ("|", ">", ">>", "2>", "2>&1", "<"):
        return t0
    if "/" in t1 and not t1.startswith("-"):
        t1 = Path(t1).name or t1
    if len(t1) > 28:
        t1 = t1[:25] + "..."
    return f"{t0} {t1}"


def _tail_audit_events(
    audit_file: Path,
    cutoff_ts: float,
    *,
    max_bytes: int = 40 * 1024 * 1024,
    chunk_size: int = 4 * 1024 * 1024,
) -> list[dict[str, Any]]:
    """Read recent `immune_audit.jsonl` records backward from EOF in bounded chunks (<300ms on 200MB+)."""
    if not audit_file.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        file_size = audit_file.stat().st_size
        if file_size <= 0:
            return []
        with audit_file.open("rb") as fh:
            pos = file_size
            bytes_read = 0
            carry = b""
            stop = False
            old_streak = 0
            while pos > 0 and bytes_read < max_bytes and not stop:
                step = min(chunk_size, pos, max_bytes - bytes_read)
                pos -= step
                bytes_read += step
                fh.seek(pos)
                buf = fh.read(step) + carry
                parts = buf.split(b"\n")
                if pos > 0:
                    carry = parts[0]
                    lines = parts[1:]
                else:
                    carry = b""
                    lines = parts
                for raw_line in reversed(lines):
                    if not raw_line or not raw_line.strip():
                        continue
                    try:
                        ev = json.loads(raw_line)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(ev, dict):
                        continue
                    ts = float(ev.get("timestamp") or 0.0)
                    if ts >= cutoff_ts:
                        events.append(ev)
                        old_streak = 0
                    elif ts > 0.0:
                        old_streak += 1
                        if old_streak >= 128:
                            stop = True
                            break
    except OSError:
        return events
    events.reverse()
    return events


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (max(0.0, min(100.0, pct)) / 100.0) * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def get_coverage_gaps(
    hours: float = 5.0,
    audit_path: Path | None = None,
    reflex_db_path: Path | None = None,
    include_benchmarks: bool = False,
    shield_db_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Mine shield coverage gaps from `immune_audit.jsonl` and `reflex_gates.sqlite`
    for `body savings --gaps [--hours <float>] [--json]`.
    """
    eff_hours = max(0.01, float(hours if hours is not None else 5.0))
    now_ts = time.time()
    cutoff_ts = now_ts - eff_hours * 3600.0

    resolved_audit = Path(audit_path).expanduser() if audit_path is not None else _resolve_default_audit_log_path()
    resolved_reflex = (
        Path(reflex_db_path).expanduser() if reflex_db_path is not None else _resolve_default_reflex_db_path()
    )

    events = _tail_audit_events(resolved_audit, cutoff_ts)
    if not include_benchmarks:
        is_default_audit = (
            audit_path is None
            and not bool(wbc_env("WBC_IMMUNE_AUDIT_PATH") or wbc_env("WBC_DATA_DIR"))
            and not _is_ephemeral_temp_target(str(resolved_audit))
        )
        events = [
            ev
            for ev in events
            if not _is_benchmark_or_ephemeral_row(
                str(ev.get("target") or ""),
                str(ev.get("conversation_id") or ev.get("session_id") or ""),
                exclude_ephemeral_temp=is_default_audit,
            )
        ]

    post_sliced_steps: set[tuple[str, int, str]] = set()
    post_small_shell_steps: set[tuple[str, int, str]] = set()
    for ev in events:
        if str(ev.get("phase") or "").strip().lower() == "post":
            c_id = str(ev.get("conversation_id") or "").strip()
            s_i = int(ev.get("step_idx") or 0)
            t_n = str(ev.get("tool") or "").strip()
            if c_id and s_i > 0 and t_n:
                if bool(ev.get("post_output_sliced")):
                    post_sliced_steps.add((c_id, s_i, t_n))
                if (
                    t_n in _SHELL_TOOL_NAMES
                    and ev.get("post_output_lines") is not None
                    and int(ev.get("post_output_lines") or 0) <= 25
                    and int(ev.get("post_output_bytes") or 0) <= 1500
                ):
                    post_small_shell_steps.add((c_id, s_i, t_n))

    # (a) Tool Capture & Overhead
    tool_buckets: dict[str, dict[str, Any]] = {}
    audit_shell_cr_events = 0
    audit_shell_cr_direct = 0
    audit_shell_cr_total = 0
    # (b) Unbounded Read Leakage
    blind_unbounded_total = 0
    blind_unbounded_autosliced = 0
    # (c) Top Uncompacted Shell Prefixes
    uncompacted_shell_counts: dict[str, int] = {}
    total_shell_pre = 0
    uncompacted_shell_pre = 0

    for ev in events:
        raw_tool = ev.get("tool")
        phase = str(ev.get("phase") or "").strip().lower()
        if not raw_tool or str(raw_tool) == "None":
            if phase == "stop":
                continue
            tool_name = "unknown"
        else:
            tool_name = str(raw_tool)

        direct_saved = max(0, int(ev.get("direct_tokens_saved") or 0))
        quad_saved = max(0, int(ev.get("quadratic_tokens_saved") or 0))
        tot_saved = direct_saved + quad_saved
        lat_ms = max(0.0, float(ev.get("latency_ms") or 0.0))
        is_cr_ev = bool(
            ev.get("command_reflex_triggered")
            or ev.get("command_rewritten")
            or str(ev.get("event_type") or "").strip().lower() == "command_reflex"
            or "command_reflex" in str(ev.get("action_mode") or "").strip().lower()
            or str(ev.get("format_detected") or "").strip().lower().startswith("command_reflex_")
        )
        is_saving = bool(
            tot_saved > 0
            or ev.get("read_auto_sliced")
            or ev.get("bounded_slice_read")
            or ev.get("context_gate_triggered")
            or ev.get("post_output_sliced")
            or is_cr_ev
        )

        bucket = tool_buckets.setdefault(
            tool_name,
            {
                "tool": tool_name,
                "events": 0,
                "saving_events": 0,
                "direct_tokens_saved": 0,
                "quadratic_tokens_saved": 0,
                "total_tokens_saved": 0,
                "latency_sum_ms": 0.0,
                "latencies_ms": [],
            },
        )
        bucket["events"] += 1
        if is_saving:
            bucket["saving_events"] += 1
        bucket["direct_tokens_saved"] += direct_saved
        bucket["quadratic_tokens_saved"] += quad_saved
        bucket["total_tokens_saved"] += tot_saved
        bucket["latency_sum_ms"] += lat_ms
        bucket["latencies_ms"].append(lat_ms)

        if is_cr_ev and is_saving and tool_name in _SHELL_TOOL_NAMES:
            audit_shell_cr_events += 1
            audit_shell_cr_direct += direct_saved
            audit_shell_cr_total += tot_saved

        ev_conv = str(ev.get("conversation_id") or "").strip()
        ev_step = int(ev.get("step_idx") or 0)
        paired_post_sliced = bool(
            ev_conv and ev_step > 0 and (ev_conv, ev_step, tool_name) in post_sliced_steps
        )

        if (
            phase == "pre"
            and tool_name in _READ_TOOL_NAMES
            and str(ev.get("read_intent") or "") == "blind_unbounded"
            and not bool(ev.get("read_exempt_or_small"))
            and Path(str(ev.get("target") or "")).suffix.lower() not in _NON_SLICEABLE_MEDIA_SUFFIXES
        ):
            blind_unbounded_total += 1
            decision_low = str(ev.get("decision") or "").strip().lower()
            if (
                bool(ev.get("read_auto_sliced"))
                or paired_post_sliced
                or bool(ev.get("context_gate_triggered"))
                or bool(ev.get("bounded_slice_read"))
                or decision_low in ("deny", "block")
            ):
                blind_unbounded_autosliced += 1

        if phase == "pre" and tool_name in _SHELL_TOOL_NAMES:
            total_shell_pre += 1
            paired_small_shell = bool(
                ev_conv and ev_step > 0 and (ev_conv, ev_step, tool_name) in post_small_shell_steps
            )
            if not is_saving and not paired_post_sliced and not paired_small_shell:
                uncompacted_shell_pre += 1
                prefix = _extract_shell_two_token_prefix(str(ev.get("target") or ""))
                if prefix:
                    uncompacted_shell_counts[prefix] = uncompacted_shell_counts.get(prefix, 0) + 1

    # Query shield_savings_ledger once for both command_reflex reconciliation and Reflex Gate ROI
    ev_roi: dict[str, Any] = {}
    try:
        roi_ledger = ShieldTelemetryLedger(db_path=shield_db_path)
        ev_roi = roi_ledger.get_event_type_roi(
            hours=eff_hours,
            include_benchmarks=include_benchmarks,
        )
    except Exception:  # noqa: BLE001
        ev_roi = {}

    # Reconcile `command_reflex` audit rows & ledger hits into the primary shell tool bucket
    # (avoiding double counting if already counted in `run_command` / shell audit rows).
    shell_bucket_names = [t for t in tool_buckets if t in _SHELL_TOOL_NAMES]
    primary_shell_tool = (
        max(shell_bucket_names, key=lambda t: int(tool_buckets[t]["events"]))
        if shell_bucket_names
        else "run_command"
    )

    if "command_reflex" in tool_buckets:
        cr_audit_bucket = tool_buckets.pop("command_reflex")
        cr_a_sav = int(cr_audit_bucket["saving_events"])
        cr_a_dir = int(cr_audit_bucket["direct_tokens_saved"])
        cr_a_quad = int(cr_audit_bucket["quadratic_tokens_saved"])
        cr_a_tot = int(cr_audit_bucket["total_tokens_saved"])
        target_shell = tool_buckets.setdefault(
            primary_shell_tool,
            {
                "tool": primary_shell_tool,
                "events": 0,
                "saving_events": 0,
                "direct_tokens_saved": 0,
                "quadratic_tokens_saved": 0,
                "total_tokens_saved": 0,
                "latency_sum_ms": 0.0,
                "latencies_ms": [],
            },
        )
        target_shell["saving_events"] += cr_a_sav
        target_shell["events"] = max(int(target_shell["events"]), int(target_shell["saving_events"]))
        target_shell["direct_tokens_saved"] += cr_a_dir
        target_shell["quadratic_tokens_saved"] += cr_a_quad
        target_shell["total_tokens_saved"] += cr_a_tot
        target_shell["latency_sum_ms"] += float(cr_audit_bucket["latency_sum_ms"])
        target_shell["latencies_ms"].extend(cr_audit_bucket["latencies_ms"])
        audit_shell_cr_events += cr_a_sav
        audit_shell_cr_direct += cr_a_dir
        audit_shell_cr_total += cr_a_tot

    cr_ledger_roi = (ev_roi.get("by_event_type") or {}).get("command_reflex") or {}
    cr_ledger_hits = int(cr_ledger_roi.get("interceptions") or 0)
    cr_ledger_direct = int(cr_ledger_roi.get("direct_tokens_saved") or 0)
    cr_ledger_total = int(cr_ledger_roi.get("cumulative_tokens_saved") or cr_ledger_direct)
    if (shell_bucket_names or primary_shell_tool in tool_buckets or shield_db_path is not None) and (
        cr_ledger_hits > 0 or cr_ledger_direct > 0
    ):
        extra_hits = max(0, cr_ledger_hits - audit_shell_cr_events)
        extra_direct = max(0, cr_ledger_direct - audit_shell_cr_direct)
        extra_total = max(extra_direct, cr_ledger_total - audit_shell_cr_total) if (extra_hits or extra_direct) else 0
        if extra_hits > 0 or extra_direct > 0:
            target_shell = tool_buckets.setdefault(
                primary_shell_tool,
                {
                    "tool": primary_shell_tool,
                    "events": 0,
                    "saving_events": 0,
                    "direct_tokens_saved": 0,
                    "quadratic_tokens_saved": 0,
                    "total_tokens_saved": 0,
                    "latency_sum_ms": 0.0,
                    "latencies_ms": [],
                },
            )
            target_shell["saving_events"] += extra_hits
            target_shell["events"] = max(int(target_shell["events"]), int(target_shell["saving_events"]))
            target_shell["direct_tokens_saved"] += extra_direct
            target_shell["quadratic_tokens_saved"] += max(0, extra_total - extra_direct)
            target_shell["total_tokens_saved"] += extra_total

    tool_capture: list[dict[str, Any]] = []
    for t_name, b in tool_buckets.items():
        ev_cnt = int(b["events"])
        sav_cnt = int(b["saving_events"])
        lats = sorted(b["latencies_ms"])
        cap_pct = round((sav_cnt / ev_cnt) * 100.0, 2) if ev_cnt > 0 else 0.0
        tool_capture.append(
            {
                "tool": t_name,
                "events": ev_cnt,
                "saving_events": sav_cnt,
                "capture_rate_pct": cap_pct,
                "direct_tokens_saved": int(b["direct_tokens_saved"]),
                "quadratic_tokens_saved": int(b["quadratic_tokens_saved"]),
                "total_tokens_saved": int(b["total_tokens_saved"]),
                "hook_overhead_s": round(float(b["latency_sum_ms"]) / 1000.0, 3),
                "p50_latency_ms": round(_percentile(lats, 50.0), 2),
            }
        )
    tool_capture.sort(key=lambda r: (-int(r["events"]), str(r["tool"])))

    unbounded_leak_count = max(0, blind_unbounded_total - blind_unbounded_autosliced)
    unbounded_capture_pct = (
        round((blind_unbounded_autosliced / blind_unbounded_total) * 100.0, 2)
        if blind_unbounded_total > 0
        else 0.0
    )
    unbounded_read_leakage: dict[str, Any] = {
        "blind_unbounded_reads": blind_unbounded_total,
        "auto_sliced_count": blind_unbounded_autosliced,
        "unbounded_leak_count": unbounded_leak_count,
        "capture_rate_pct": unbounded_capture_pct,
    }

    top_shell_prefixes: list[dict[str, Any]] = [
        {"prefix": pfx, "count": cnt}
        for pfx, cnt in sorted(uncompacted_shell_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    # (d) Active (GRADUATED) + Near-Graduated SHADOW Reflex Gates
    graduated_reflex_gates: list[dict[str, Any]] = []
    shadow_reflex_gates: list[dict[str, Any]] = []
    if resolved_reflex.is_file():
        try:
            conn = connect_sqlite(resolved_reflex, readonly=True, busy_timeout_ms=1500)
            try:
                has_samples_tbl = bool(
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reflex_samples'"
                    ).fetchone()
                )
                grad_rows = conn.execute(
                    """
                    SELECT gate_id, repo_key, sample_count, cv_accuracy
                    FROM reflex_models
                    WHERE state = 'GRADUATED'
                    ORDER BY sample_count DESC, cv_accuracy DESC
                    """
                ).fetchall()
                for g_id, r_key, s_cnt, cv_acc in grad_rows:
                    graduated_reflex_gates.append(
                        {
                            "gate_id": str(g_id),
                            "repo_key": str(r_key),
                            "sample_count": int(s_cnt or 0),
                            "cv_accuracy": round(float(cv_acc or 0.0), 4),
                        }
                    )

                rows = conn.execute(
                    """
                    SELECT gate_id, repo_key, sample_count, cv_accuracy, false_local_rate
                    FROM reflex_models
                    WHERE state = 'SHADOW' AND sample_count >= 25
                    ORDER BY sample_count DESC, cv_accuracy DESC
                    """
                ).fetchall()
                for g_id, r_key, s_cnt, cv_acc, fl_rate in rows:
                    gate_str = str(g_id)
                    repo_str = str(r_key)
                    thresh = float(_SOFT_REFLEX_THRESHOLDS.get(gate_str, 0.95))
                    raw_cv = float(cv_acc or 0.0)
                    raw_gap = max(0.0, thresh - raw_cv)
                    if 0.0 < raw_gap < 0.0001:
                        gap = 0.0001
                        cv_val = round(min(raw_cv, thresh - 0.0001), 4)
                    else:
                        cv_val = round(raw_cv, 4)
                        gap = round(max(0.0, thresh - cv_val), 4)
                    fl_val = round(float(fl_rate if fl_rate is not None else 1.0), 4)
                    roll_acc = 1.0
                    if has_samples_tbl:
                        if repo_str == "__global__":
                            a_rows = conn.execute(
                                "SELECT label, predicted_local FROM reflex_samples "
                                "WHERE gate_id = ? ORDER BY sample_id DESC LIMIT 50",
                                (gate_str,),
                            ).fetchall()
                        else:
                            a_rows = conn.execute(
                                "SELECT label, predicted_local FROM reflex_samples "
                                "WHERE gate_id = ? AND repo_key = ? ORDER BY sample_id DESC LIMIT 50",
                                (gate_str, repo_str),
                            ).fetchall()
                        scored_rows = [(lbl, prd) for lbl, prd in a_rows if prd is not None]
                        if len(scored_rows) >= 10:
                            roll_acc = round(
                                sum(1 for lbl, prd in scored_rows if int(lbl) == int(prd)) / len(scored_rows), 4
                            )
                    shadow_reflex_gates.append(
                        {
                            "gate_id": gate_str,
                            "repo_key": repo_str,
                            "sample_count": int(s_cnt or 0),
                            "cv_accuracy": cv_val,
                            "false_local_rate": fl_val,
                            "graduation_threshold": thresh,
                            "accuracy_gap": gap,
                            "rolling_audit_acc": roll_acc,
                        }
                    )
            finally:
                conn.close()
        except (sqlite3.Error, OSError):
            shadow_reflex_gates = []

    # (e) Ranked Recommendations (top 3 synthesized from b, c, d in plain English)
    rec_candidates: list[tuple[float, str]] = []
    if unbounded_leak_count > 0:
        rec_msg = (
            f"Auto-trim full-file reads: agents read a whole file top-to-bottom {blind_unbounded_total} times "
            f"and {unbounded_leak_count} slipped through untrimmed ({unbounded_capture_pct:.1f}% trimmed)."
        )
        rec_candidates.append(
            (
                float(unbounded_leak_count) * 2.0 + (100.0 - unbounded_capture_pct),
                rec_msg,
            )
        )
    if top_shell_prefixes:
        top_pfx = top_shell_prefixes[0]
        top3_summary = ", ".join(f"`{r['prefix']}` ({r['count']}x)" for r in top_shell_prefixes[:3])
        rec_candidates.append(
            (
                float(top_pfx["count"]) * 2.5,
                f"Trim noisy terminal outputs for your most-repeated commands: {top3_summary}.",
            )
        )
    if shadow_reflex_gates:
        nearest = min(
            shadow_reflex_gates,
            key=lambda g: (
                0 if float(g.get("rolling_audit_acc", 1.0)) >= 0.90 else 1,
                float(g["accuracy_gap"]),
                -int(g["sample_count"]),
            ),
        )
        g_label = f"{nearest['gate_id']} [{nearest['repo_key']}]"
        roll_ok = float(nearest.get("rolling_audit_acc", 1.0)) >= 0.90
        if (
            float(nearest["accuracy_gap"]) <= 0.0
            and int(nearest["sample_count"]) >= 50
            and float(nearest["false_local_rate"]) <= 0.05
            and roll_ok
        ):
            grad_msg = (
                f"Turn on ready shortcut model `{g_label}` ({nearest['sample_count']} examples, "
                f"{nearest['cv_accuracy'] * 100:.1f}% accuracy >= {nearest['graduation_threshold'] * 100:.0f}% bar) "
                "by running `body shield --bootstrap-reflex`."
            )
            rec_candidates.append(
                (
                    150.0 + float(nearest["sample_count"]) * 0.1,
                    grad_msg,
                )
            )
        else:
            gap_pts = float(nearest["accuracy_gap"]) * 100.0
            samples_needed = max(0, 50 - int(nearest["sample_count"]))
            need_bits = []
            if samples_needed > 0:
                need_bits.append(f"{samples_needed} more examples (to reach 50)")
            if gap_pts > 0:
                gap_str = f"{max(0.01, gap_pts):.2f}" if gap_pts < 0.1 else f"{gap_pts:.1f}"
                need_bits.append(f"+{gap_str}% accuracy (to reach {nearest['graduation_threshold'] * 100:.0f}%)")
            if float(nearest["false_local_rate"]) > 0.05:
                need_bits.append(f"lower error rate from {nearest['false_local_rate'] * 100:.1f}% to <=5.0%")
            if not roll_ok:
                need_bits.append(
                    f"live spot-check streak {float(nearest['rolling_audit_acc']) * 100:.0f}% -> >=90%"
                )
            need_desc = ", ".join(need_bits) if need_bits else "a refresh (`body shield --bootstrap-reflex`)"
            nearest_acc_pct = float(nearest["cv_accuracy"]) * 100.0
            nearest_acc_str = (
                f"{nearest_acc_pct:.2f}" if (0.0 < gap_pts < 0.1) else f"{nearest_acc_pct:.1f}"
            )
            adv_msg = (
                f"Closest shortcut model in training `{g_label}` ({nearest['sample_count']} examples, "
                f"{nearest_acc_str}% accuracy): needs {need_desc}."
            )
            rec_candidates.append(
                (
                    110.0 - gap_pts + min(40.0, float(nearest["sample_count"]) * 0.05),
                    adv_msg,
                )
            )
    if len(rec_candidates) < 3 and len(top_shell_prefixes) >= 2:
        sec_pfx = top_shell_prefixes[1]
        rec_candidates.append(
            (
                float(sec_pfx["count"]),
                f"Add output trimming for `{sec_pfx['prefix']}` ({sec_pfx['count']} untrimmed terminal runs in last {eff_hours:g}h).",
            )
        )
    if not rec_candidates:
        rec_candidates.append(
            (
                1.0,
                f"No major missed-savings gaps in the last {eff_hours:g}h - keep running normally.",
            )
        )

    rec_candidates.sort(key=lambda item: -item[0])
    recommendations = [text for _, text in rec_candidates[:3]]

    reflex_gate_roi: dict[str, Any] = {}
    try:
        reflex_gate_roi = build_reflex_gate_roi(
            ev_roi.get("by_event_type") or {},
            window=f"{eff_hours:g}h",
            reflex_db_path=resolved_reflex,
        )
    except Exception:  # noqa: BLE001
        reflex_gate_roi = {}

    return {
        "hours": eff_hours,
        "audit_path": str(resolved_audit),
        "reflex_db_path": str(resolved_reflex),
        "events_scanned": len(events),
        "total_shell_pre_events": total_shell_pre,
        "uncompacted_shell_pre_events": uncompacted_shell_pre,
        "tool_capture": tool_capture,
        "unbounded_read_leakage": unbounded_read_leakage,
        "top_uncompacted_shell_prefixes": top_shell_prefixes,
        "graduated_reflex_gates": graduated_reflex_gates,
        "shadow_reflex_gates": shadow_reflex_gates,
        "reflex_gate_roi": reflex_gate_roi,
        "recommendations": recommendations,
    }
