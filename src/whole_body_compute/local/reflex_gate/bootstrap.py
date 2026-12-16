# ruff: noqa: BLE001, S110, S112
"""Historical log bootstrapping and live terminal scorecard reporting for SpinalReflexGate."""

from __future__ import annotations

import json
import shlex
import time
from pathlib import Path

from whole_body_compute.core.sqlite_db import connect_sqlite

from .features import embed_for_reflex_gate, fast_extract_symbol_names
from .gate_core import SpinalReflexGate, get_default_reflex_gate
from .models import (
    STATE_SHADOW,
    StructuralSignals,
    _facade_attr,
    _facade_wbc_data_dir,
    extract_airlock_blob_id,
    has_verbose_shell_flags,
    normalize_shell_command_signature,
    resolve_repo_key,
)


def _parse_scout_shell_command(cmd: str) -> tuple[str, str]:
    """Extract `(target_path, query)` from a `body scout` / `local.scout` / `body airlock` shell command."""
    if not cmd or not any(k in cmd for k in ("body scout", "local.scout", "local_ai scout", "body airlock")):
        return "", ""
    try:
        toks = shlex.split(cmd)
    except ValueError:
        toks = cmd.split()
    query = ""
    target = ""
    for idx, tok in enumerate(toks):
        if tok in ("-q", "--query") and idx + 1 < len(toks):
            query = toks[idx + 1]
    for idx, tok in enumerate(toks):
        if tok in ("scout", "skeleton", "slice", "zoom", "bundle") or tok.endswith(".scout"):
            for cand in toks[idx + 1 :]:
                if cand in ("-q", "--query"):
                    break
                if not cand.startswith("-"):
                    target = cand
                    break
            if target:
                break
    return target, query


def _is_raw_shell_file_dump(cmd: str, basename: str) -> bool:
    if not basename or basename not in cmd:
        return False
    return any(w in cmd for w in ("cat ", "sed -n", "head ", "tail ", "awk ", "open("))


def _thermal_str_to_pressure(thermal_state: object) -> float:
    val = str(thermal_state or "").strip().upper()
    if val == "FAIR":
        return 0.33
    if val == "SERIOUS":
        return 0.67
    if val == "CRITICAL":
        return 1.0
    return 0.0


def bootstrap_reflex_gates_from_logs(
    gate: SpinalReflexGate | None = None,
    audit_log_path: Path | None = None,
    brain_dir: Path | None = None,
    max_transcripts: int = 40,
    reset_existing: bool = False,
) -> dict[str, object]:
    """
    Warm-bootstrap `recon_scout_sufficiency`, `read_autoslice_window`, and `stdout_compaction`
    from local `immune_audit.jsonl` and Antigravity `transcript.jsonl` history (zero API cost).
    """
    get_gate_fn = _facade_attr("get_default_reflex_gate", get_default_reflex_gate)
    extract_fn = _facade_attr("fast_extract_symbol_names", fast_extract_symbol_names)
    embed_fn = _facade_attr("embed_for_reflex_gate", embed_for_reflex_gate)
    repo_fn = _facade_attr("resolve_repo_key", resolve_repo_key)
    path_cls = _facade_attr("Path", Path)

    target_gate = gate if gate is not None else get_gate_fn()
    if reset_existing and not target_gate.read_only:
        def _clear_all() -> None:
            cur = target_gate._conn.cursor()
            for tbl in ("reflex_samples", "reflex_models", "pending_scouts", "pending_stdout_compactions"):
                cur.execute(f"DELETE FROM {tbl}")

        target_gate._run_write_tx(_clear_all)
        with target_gate._lock:
            target_gate._weights_cache.clear()

    audit_path = audit_log_path if audit_log_path is not None else (_facade_wbc_data_dir() / "immune_audit.jsonl")
    antigravity_brain = (
        brain_dir
        if brain_dir is not None
        else (path_cls.home() / ".gemini" / "antigravity" / "brain")
    )

    scout_added = 0
    autoslice_added = 0
    stdout_added = 0
    touched_pairs: set[tuple[str, str]] = set()
    read_tools = {"read_file", "view_file", "Read", "NotebookRead"}
    edit_tools = {"edit_file", "write_file", "Edit", "Write", "MultiEdit", "replace_file_content"}
    shell_tools = {"run_command", "Bash", "execute_command", "developer__shell", "bash"}
    file_meta_cache: dict[str, tuple[int, int]] = {}

    def _get_file_meta(fpath_str: str, fallback_lines: int = 200) -> tuple[int, int]:
        if fpath_str in file_meta_cache:
            return file_meta_cache[fpath_str]
        p = path_cls(fpath_str)
        if p.is_file():
            try:
                raw = p.read_text(encoding="utf-8", errors="replace")
                lines = max(1, raw.count("\n") + 1)
                syms = len(extract_fn(raw, suffix=p.suffix))
                res = (lines, syms)
            except Exception:
                res = (max(1, fallback_lines), 10)
        else:
            res = (max(1, fallback_lines), 10)
        file_meta_cache[fpath_str] = res
        return res

    def _process_turn_sequence(events: list[dict[str, object]], default_repo: str) -> None:
        nonlocal scout_added, autoslice_added, stdout_added
        edited_names: set[str] = set()
        for idx, ev in enumerate(events):
            kind = str(ev.get("kind", ""))
            if kind == "edit_file":
                t_edit = str(ev.get("target", ""))
                if t_edit:
                    edited_names.add(path_cls(t_edit).name)
                continue

            window = events[idx + 1 : idx + 3]
            if kind in ("scout_cmd", "auto_slice"):
                tpath = str(ev.get("target", ""))
                if not tpath:
                    continue
                bname = path_cls(tpath).name
                if not bname:
                    continue
                reread = any(
                    (
                        str(nxt.get("kind")) in ("read_event", "auto_slice")
                        and path_cls(str(nxt.get("target", ""))).name == bname
                    )
                    or (
                        str(nxt.get("kind")) in ("shell_cmd", "shell_sliced")
                        and _is_raw_shell_file_dump(str(nxt.get("command", "")), bname)
                    )
                    for nxt in window
                )
                r_key = str(ev.get("repo_key") or default_repo or "__global__")
                fallback_lines = int(ev.get("lines", 200) or 200)
                lines, syms = _get_file_meta(tpath, fallback_lines=fallback_lines)
                q_text = str(ev.get("query", "") or "")
                sig = StructuralSignals(
                    file_lines=lines,
                    symbol_count=syms,
                    exact_symbol_mention=bool(q_text and "_" in q_text),
                    recently_edited=(bname in edited_names),
                    is_test_or_log=(
                        bname.lower().startswith("test_")
                        or tpath.endswith((".log", ".err", ".jsonl"))
                    ),
                    thermal_pressure=float(ev.get("thermal_pressure", 0.0) or 0.0),
                    turn_depth=int(ev.get("step_idx", idx) or idx),
                )
                suffix = path_cls(tpath).suffix
                if kind == "scout_cmd":
                    txt = f"{suffix} | {bname} | {q_text[:160]}" if q_text else f"{suffix} | {bname}"
                    gate_name = "recon_scout_sufficiency"
                    scout_added += 1
                else:
                    txt = f"{suffix} | {bname}"
                    gate_name = "read_autoslice_window"
                    autoslice_added += 1
                feat = embed_fn(txt, signals=sig)
                target_gate.record_outcome(
                    gate_name,
                    feat,
                    actual_local_ok=not reread,
                    repo_key=r_key,
                    retrain=False,
                )
                touched_pairs.add((gate_name, r_key))
            elif kind == "shell_sliced":
                cmd = str(ev.get("command", ""))
                cmd_sig = normalize_shell_command_signature(cmd)
                if not cmd_sig or has_verbose_shell_flags(cmd):
                    continue
                retried = any(
                    str(nxt.get("kind")) in ("shell_cmd", "shell_sliced")
                    and (
                        (
                            normalize_shell_command_signature(str(nxt.get("command", ""))) == cmd_sig
                            and has_verbose_shell_flags(str(nxt.get("command", "")))
                        )
                        or bool(extract_airlock_blob_id(str(nxt.get("command", ""))))
                    )
                    for nxt in window
                )
                r_key = str(ev.get("repo_key") or default_repo or "__global__")
                sig = StructuralSignals(
                    file_lines=int(ev.get("lines", 300) or 300),
                    symbol_count=int(ev.get("warnings", 10) or 10),
                    is_test_or_log=True,
                    thermal_pressure=float(ev.get("thermal_pressure", 0.0) or 0.0),
                    turn_depth=int(ev.get("step_idx", idx) or idx),
                )
                feat = embed_fn(f"shell_exit0_warn | {cmd_sig}", signals=sig)
                target_gate.record_outcome(
                    "stdout_compaction",
                    feat,
                    actual_local_ok=not retried,
                    repo_key=r_key,
                    retrain=False,
                )
                touched_pairs.add(("stdout_compaction", r_key))
                stdout_added += 1

    # 1. Mine immune_audit.jsonl grouped by conversation_id
    if audit_path.is_file():
        by_conv: dict[str, list[dict[str, object]]] = {}
        pre_shell_idx: dict[tuple[str, int, str], int] = {}
        try:
            with open(audit_path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    cid = str(obj.get("conversation_id") or "local")
                    tool = str(obj.get("tool") or "")
                    phase = str(obj.get("phase") or "pre")
                    target = str(obj.get("target") or "")
                    reason = str(obj.get("reason") or "")
                    step_i = int(obj.get("step_idx") or 0)
                    therm_p = _thermal_str_to_pressure(obj.get("thermal_state"))
                    if phase == "pre" and tool in edit_tools and target:
                        by_conv.setdefault(cid, []).append({"kind": "edit_file", "target": target, "step_idx": step_i})
                    elif phase == "pre" and tool in read_tools and target:
                        is_auto = bool(
                            obj.get("read_auto_sliced")
                            or "Auto-Slice" in reason
                            or "Auto-Clamp" in reason
                            or obj.get("context_gate_triggered")
                        )
                        if is_auto:
                            saved_tok = int(obj.get("direct_tokens_saved") or 1200)
                            by_conv.setdefault(cid, []).append(
                                {
                                    "kind": "auto_slice",
                                    "target": target,
                                    "lines": max(100, (saved_tok // 8) + 120),
                                    "repo_key": repo_fn(target) if path_cls(target).is_absolute() else "__global__",
                                    "thermal_pressure": therm_p,
                                    "step_idx": step_i,
                                }
                            )
                        else:
                            by_conv.setdefault(cid, []).append({"kind": "read_event", "target": target, "step_idx": step_i})
                    elif phase == "pre" and tool in shell_tools and target:
                        st, sq = _parse_scout_shell_command(target)
                        if st:
                            by_conv.setdefault(cid, []).append(
                                {
                                    "kind": "scout_cmd",
                                    "target": st,
                                    "query": sq,
                                    "repo_key": repo_fn(st) if path_cls(st).is_absolute() else "__global__",
                                    "thermal_pressure": therm_p,
                                    "step_idx": step_i,
                                }
                            )
                        elif any(k in target for k in ("pytest", "cargo test", "cargo build", "go test", "jest", "npm test", "vitest")):
                            cmd_sig = normalize_shell_command_signature(target)
                            ev_list = by_conv.setdefault(cid, [])
                            pre_shell_idx[(cid, step_i, cmd_sig)] = len(ev_list)
                            ev_list.append(
                                {
                                    "kind": "shell_sliced",
                                    "command": target,
                                    "repo_key": "__global__",
                                    "thermal_pressure": therm_p,
                                    "step_idx": step_i,
                                }
                            )
                        else:
                            by_conv.setdefault(cid, []).append({"kind": "shell_cmd", "command": target, "step_idx": step_i})
                    elif phase == "post" and tool in shell_tools and target:
                        cmd_sig = normalize_shell_command_signature(target)
                        key = (cid, step_i, cmd_sig)
                        if key in pre_shell_idx:
                            if obj.get("post_output_sliced"):
                                by_conv[cid][pre_shell_idx[key]]["kind"] = "shell_sliced"
                        else:
                            by_conv.setdefault(cid, []).append(
                                {
                                    "kind": "shell_sliced" if obj.get("post_output_sliced") else "shell_cmd",
                                    "command": target,
                                    "repo_key": "__global__",
                                    "thermal_pressure": therm_p,
                                    "step_idx": step_i,
                                }
                            )
        except Exception:
            pass
        for evs in by_conv.values():
            _process_turn_sequence(evs, "__global__")

    # 2. Mine recent Antigravity transcripts
    if antigravity_brain.is_dir():
        transcript_files = sorted(
            antigravity_brain.glob("*/.system_generated/logs/transcript.jsonl"),
            key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
            reverse=True,
        )[: max(0, int(max_transcripts))]
        for tf in transcript_files:
            evs: list[dict[str, object]] = []
            try:
                with open(tf, "r", encoding="utf-8", errors="replace") as fh:
                    for step_i, line in enumerate(fh):
                        if '"tool_calls"' not in line:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        for tc in obj.get("tool_calls") or []:
                            if not isinstance(tc, dict):
                                continue
                            name = str(tc.get("name") or "")
                            targs = tc.get("args") or tc.get("arguments") or {}
                            if not isinstance(targs, dict):
                                continue
                            if name in edit_tools:
                                p_str = str(targs.get("Path") or targs.get("TargetFile") or targs.get("file_path") or "")
                                if p_str:
                                    evs.append({"kind": "edit_file", "target": p_str, "step_idx": step_i})
                            elif name in read_tools:
                                p_str = str(targs.get("Path") or targs.get("file_path") or targs.get("AbsolutePath") or "")
                                if p_str:
                                    evs.append({"kind": "read_event", "target": p_str, "step_idx": step_i})
                            elif name in shell_tools:
                                cmd_s = str(targs.get("CommandLine") or targs.get("command") or "")
                                if cmd_s:
                                    st, sq = _parse_scout_shell_command(cmd_s)
                                    if st:
                                        evs.append(
                                            {
                                                "kind": "scout_cmd",
                                                "target": st,
                                                "query": sq,
                                                "repo_key": repo_fn(st) if path_cls(st).is_absolute() else "__global__",
                                                "step_idx": step_i,
                                            }
                                        )
                                    elif any(k in cmd_s for k in ("pytest", "cargo test", "cargo build", "go test", "jest", "npm test", "vitest")):
                                        evs.append({"kind": "shell_sliced", "command": cmd_s, "step_idx": step_i})
                                    else:
                                        evs.append({"kind": "shell_cmd", "command": cmd_s, "step_idx": step_i})
            except Exception:
                continue
            if evs:
                _process_turn_sequence(evs, "__global__")

    with target_gate._lock:
        try:
            stale_rows = target_gate._conn.execute(
                """
                SELECT gate_id, repo_key
                FROM reflex_models
                WHERE state = 'SHADOW' AND sample_count >= 5 AND cv_accuracy = 0.0 AND false_local_rate >= 1.0
                """
            ).fetchall()
            for s_gid, s_rkey in stale_rows:
                touched_pairs.add((str(s_gid), str(s_rkey)))
        except Exception:
            pass
        for gid, rkey in sorted(touched_pairs):
            target_gate._retrain_locked(gid, rkey)

    metrics = target_gate.list_all_metrics()
    return {
        "recon_scout_samples": scout_added,
        "read_autoslice_samples": autoslice_added,
        "stdout_compaction_samples": stdout_added,
        "gates": [
            {
                "gate_id": m.gate_id,
                "repo_key": m.repo_key,
                "state": m.state,
                "sample_count": m.sample_count,
                "cv_accuracy": round(m.cv_accuracy, 4),
            }
            for m in metrics
        ],
    }


def build_reflex_stats_report(db_path: Path | None = None) -> dict[str, object]:
    """Build a structured scorecard of SpinalReflexGate performance (bootstrap vs. live, CV, FLR, canary audits, ROI)."""
    path_cls = _facade_attr("Path", Path)
    target_db = path_cls(db_path) if db_path is not None else (_facade_wbc_data_dir() / "reflex_gates.sqlite")
    if not target_db.is_file():
        return {"db_path": str(target_db), "exists": False, "gates": [], "summary": {}}

    with connect_sqlite(target_db, readonly=True, busy_timeout_ms=5000) as conn:
        models_rows = conn.execute(
            """
            SELECT gate_id, repo_key, state, sample_count, cv_accuracy, false_local_rate, consecutive_misses, updated_at
            FROM reflex_models
            ORDER BY sample_count DESC
            """
        ).fetchall()

        sample_rows = conn.execute(
            """
            SELECT gate_id, label, is_audit, created_at
            FROM reflex_samples
            ORDER BY created_at ASC
            """
        ).fetchall()

        pending_scouts = int(conn.execute("SELECT COUNT(*) FROM pending_scouts").fetchone()[0])
        pending_stdout = int(conn.execute("SELECT COUNT(*) FROM pending_stdout_compactions").fetchone()[0])

    by_gate: dict[str, list[tuple[int, int, float]]] = {}
    for gid, lbl, is_aud, ts in sample_rows:
        by_gate.setdefault(str(gid), []).append((int(lbl), int(is_aud), float(ts)))

    model_index: dict[str, tuple[str, str, int, float, float, int]] = {}
    for gid, rkey, state, scnt, cv, flr, misses, _upd in models_rows:
        g_str = str(gid)
        # Prefer __global__ if scored, otherwise highest-sample model for this gate_id
        prev = model_index.get(g_str)
        if prev is None or (str(rkey) == "__global__" and float(cv) > 0.0) or (float(cv) > prev[3] and int(scnt) >= 20):
            model_index[g_str] = (str(rkey), str(state), int(scnt), float(cv), float(flr), int(misses))

    now_ts = time.time()
    gate_reports: list[dict[str, object]] = []
    total_live_retries = 0
    max_live_span_days = 0.0

    for gid in sorted(set(by_gate.keys()) | set(model_index.keys())):
        rows = by_gate.get(gid, [])
        total = len(rows)
        pos_cnt = sum(1 for lbl, _, _ in rows if lbl == 1)
        neg_cnt = total - pos_cnt
        audit_cnt = sum(1 for _, aud, _ in rows if aud == 1)

        # Detect initial bulk bootstrap burst (>50 rows within first 120s)
        bootstrap_cnt = 0
        live_rows = rows
        if rows:
            first_ts = rows[0][2]
            burst = [r for r in rows if r[2] <= first_ts + 120.0]
            if len(burst) >= 50:
                bootstrap_cnt = len(burst)
                live_rows = [r for r in rows if r[2] > first_ts + 120.0]

        live_cnt = len(live_rows)
        live_retries = sum(1 for lbl, _, _ in live_rows if lbl == 0)
        live_span_days = 0.0
        if live_rows:
            live_span_days = max(0.25, (now_ts - live_rows[0][2]) / 86400.0)
            max_live_span_days = max(max_live_span_days, live_span_days)
        total_live_retries += live_retries

        rkey, state, _scnt, cv, flr, misses = model_index.get(gid, ("__global__", STATE_SHADOW, 0, 0.0, 1.0, 0))
        gate_reports.append(
            {
                "gate_id": gid,
                "best_scope": rkey,
                "state": state,
                "total_samples": total,
                "bootstrap_samples": bootstrap_cnt,
                "live_samples": live_cnt,
                "live_retries": live_retries,
                "label_1_local_ok": pos_cnt,
                "label_0_needed_raw": neg_cnt,
                "audit_samples": audit_cnt,
                "cv_accuracy": round(cv, 4),
                "false_local_rate": round(flr, 4),
                "consecutive_misses": misses,
            }
        )

    retries_per_day = (total_live_retries / max_live_span_days) if max_live_span_days > 0 else 0.0
    proj_monthly_turns = round(retries_per_day * 30.0 * 0.95, 1)
    proj_monthly_sec = round(proj_monthly_turns * 5.0, 1)
    proj_monthly_direct_usd = round((proj_monthly_turns * 1000.0 / 1_000_000.0) * 5.0, 2)

    return {
        "db_path": str(target_db),
        "exists": True,
        "pending_scouts": pending_scouts,
        "pending_stdout_compactions": pending_stdout,
        "gates": gate_reports,
        "summary": {
            "live_span_days": round(max_live_span_days, 2),
            "total_live_retries": total_live_retries,
            "live_retries_per_day": round(retries_per_day, 2),
            "projected_monthly_avoided_turns": proj_monthly_turns,
            "projected_monthly_latency_saved_sec": proj_monthly_sec,
            "projected_monthly_direct_usd": proj_monthly_direct_usd,
        },
    }


def format_reflex_stats_table(report: dict[str, object]) -> str:
    """Render a concise terminal scorecard for `body reflex stats`."""
    if not report.get("exists"):
        return f"SpinalReflexGate DB not found at {report.get('db_path')}"

    lines = [
        "",
        "⚡ SpinalReflexGate Live Scorecard",
        f"{'Gate':<32} {'State':<10} {'Scope':<18} {'Live (Boot)':<13} {'Retries':<8} {'CV Acc':<8} {'FLR':<7} {'Audits':<6}",
        "-" * 108,
    ]
    for g in report.get("gates", []):
        if not isinstance(g, dict):
            continue
        live_str = f"{g['live_samples']} ({g['bootstrap_samples']})"
        lines.append(
            f"{str(g['gate_id'])[:31]:<32} "
            f"{g['state']!s:<10} "
            f"{str(g['best_scope'])[:17]:<18} "
            f"{live_str:<13} "
            f"{int(g['live_retries']):<8} "
            f"{float(g['cv_accuracy'])*100:>5.1f}%   "
            f"{float(g['false_local_rate'])*100:>4.1f}%  "
            f"{int(g['audit_samples']):<6}"
        )

    s = report.get("summary", {})
    if isinstance(s, dict):
        lines.append("-" * 108)
        lines.append(
            f"Live window: {s.get('live_span_days', 0)}d | "
            f"Live retries: {s.get('total_live_retries', 0)} ({s.get('live_retries_per_day', 0)}/day) | "
            f"Pending: scouts={report.get('pending_scouts', 0)}, stdout={report.get('pending_stdout_compactions', 0)}"
        )
        lines.append(
            f"Projected @95% catch: ~{s.get('projected_monthly_avoided_turns', 0)} turns/mo "
            f"(~{s.get('projected_monthly_latency_saved_sec', 0)}s/mo latency, "
            f"~${s.get('projected_monthly_direct_usd', 0):.2f}/mo direct tokens)"
        )
    lines.append("")
    return "\n".join(lines)
