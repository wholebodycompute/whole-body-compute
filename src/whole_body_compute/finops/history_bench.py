"""Zero-model counterfactual hook benchmarker and leak miner over replay_corpus.db.

Provides:
  - ``bench_hooks(...)``: Replay stored ``tool_events`` in-process against a
    custom evaluator or ``run_ide_pre_tool_hook`` using an isolated temp audit
    file and no live ``:9379`` network calls.
  - ``mine_leaks(...)``: Rank four concrete leak categories by carry-adjusted
    wasted tokens.
  - ``export_leak_fixtures(...)``: Export redacted, deterministic JSON fixtures
    suitable for parameterized ``pytest`` regression suites.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from whole_body_compute.finops.history_corpus import (
    READ_TOOLS,
    SHELL_TOOLS,
    open_corpus_db,
    redact_snippet,
)

__all__ = [
    "bench_hooks",
    "export_leak_fixtures",
    "mine_leaks",
]

_BYTES_PER_TOKEN = 4.0
_SHELL_LEAK_BYTES = 8192
_READ_LEAK_BYTES = 16384
_BLENDED_USD_PER_TOKEN = 3.0 / 1_000_000.0
_SHELL_CARRY_MULT = 3.0
_READ_CARRY_MULT = 4.0
_PREFIX_BUST_BASE_TOKENS = 20_000
_BOUNCE_PENALTY_TOKENS = 600
_DEFAULT_EVAL_TOKENS_SAVED_RATIO = 0.65


@contextmanager
def _isolated_hook_env() -> Iterator[Path]:
    """Run hooks against an empty sandbox dir with no live :9379 or state drift."""
    with tempfile.TemporaryDirectory(prefix="wbc_replay_bench_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        data_dir = tmp_path / "wbc_data"
        run_dir = data_dir / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        overrides = {
            "WBC_TESTING": "1",
            "WBC_HEADLESS": "1",
            "WBC_NO_LOCAL_LLM": "1",
            "WBC_DISABLE_LOCAL_SCOUT": "1",
            "WBC_DATA_DIR": str(data_dir),
            "WBC_RUN_DIR": str(run_dir),
            "WBC_IMMUNE_AUDIT_LOG": str(data_dir / "discard_audit.jsonl"),
            "HOME": str(tmp_path),
        }
        saved = {k: os.environ.get(k) for k in overrides}
        os.environ.update(overrides)
        try:
            yield data_dir / "discard_audit.jsonl"
        finally:
            for k, prev in saved.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 4)


def _normalize_eval_result(res: Any, default_decision: str = "allow") -> tuple[str, int]:
    if isinstance(res, str):
        return res.strip().lower() or default_decision, 0
    if isinstance(res, dict):
        dec = str(res.get("decision") or default_decision).strip().lower()
        if dec == "allow" and (
            res.get("read_auto_sliced") or res.get("shell_auto_healed") or res.get("auto_healed")
        ):
            dec = "rewrite"
        saved = int(res.get("tokens_saved") or 0)
        if not saved:
            saved = int(res.get("direct_tokens_saved") or 0) + int(
                res.get("quadratic_tokens_saved") or 0
            )
        return dec, max(0, saved)
    return default_decision, 0


def _build_hook_payload(event: dict[str, Any]) -> dict[str, Any]:
    args: dict[str, Any] = {}
    raw_args = str(event.get("args_json") or "")
    if raw_args:
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                args = parsed
        except json.JSONDecodeError:
            args = {}
    tool_name = str(event.get("tool_name") or "read_file")
    target = str(event.get("target_path") or "")
    if not args and target:
        args = {"CommandLine": target} if tool_name in SHELL_TOOLS else {"Path": target}
    return {
        "phase": "pre",
        "harness": str(event.get("harness") or "antigravity"),
        "conversation_id": str(event.get("episode_id") or "replay"),
        "step_idx": int(event.get("seq") or 0),
        "toolCall": {"name": tool_name, "args": args},
        "replay_mode": True,
    }


def _load_events_for_bench(
    db_path: Path | str | None,
    limit: int,
    window_days: float | None,
    tool: str | None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    clauses: list[str] = []
    params: list[Any] = []
    if window_days is not None:
        cutoff = time.time() - float(window_days) * 86400.0
        clauses.append("(ts = 0 OR ts >= ?)")
        params.append(cutoff)
    if tool:
        clauses.append("LOWER(tool_name) = ?")
        params.append(str(tool).strip().lower())
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT event_key, episode_id, seq, ts, harness, tool_name, args_json,
               args_sig, target_path, payload_bytes, file_lines, decision,
               tokens_saved, reason, bounced_within_3_turns,
               retried_verbose_within_3_turns, edited_after_read,
               prefix_cache_busted, cliff_turn
        FROM tool_events
        {where_sql}
        ORDER BY ts DESC, id DESC
        LIMIT ?
    """
    params.append(max(1, int(limit)))
    conn = open_corpus_db(db_path)
    try:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        cassettes: dict[str, str] = {}
        for crow in conn.execute("SELECT input_hash, output_text FROM cassettes").fetchall():
            cassettes[str(crow["input_hash"])] = str(crow["output_text"] or "")
    finally:
        conn.close()
    return rows, cassettes


def bench_hooks(
    db_path: Path | str | None = None,
    limit: int = 1000,
    window_days: float | None = None,
    tool: str | None = None,
    evaluator: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Benchmark hook decisions in-process against stored corpus events."""
    events, cassettes = _load_events_for_bench(db_path, limit, window_days, tool)
    flip_counts: Counter[str] = Counter()
    latencies_ms: list[float] = []

    intercepted_count = 0
    bounced_intercepted = 0
    class_totals: Counter[tuple[str, str]] = Counter()
    class_bounces: Counter[tuple[str, str]] = Counter()
    for ev in events:
        old_dec = str(ev.get("decision") or "allow").strip().lower()
        tname = str(ev.get("tool_name") or "unknown").strip().lower()
        if old_dec != "allow":
            intercepted_count += 1
            cls = (tname, old_dec)
            class_totals[cls] += 1
            if int(ev.get("bounced_within_3_turns") or 0):
                bounced_intercepted += 1
                class_bounces[cls] += 1

    bounce_rate = (
        round(bounced_intercepted / float(intercepted_count), 4)
        if intercepted_count > 0
        else 0.0
    )

    t_start = time.perf_counter()
    net_tokens_saved = 0

    def _score_one(ev: dict[str, Any], run_fn: Callable[[dict[str, Any]], Any]) -> None:
        nonlocal net_tokens_saved
        old_dec = str(ev.get("decision") or "allow").strip().lower()
        tname = str(ev.get("tool_name") or "unknown").strip().lower()
        t0 = time.perf_counter()
        raw_res = run_fn(ev)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        new_dec, explicit_saved = _normalize_eval_result(raw_res, default_decision=old_dec)
        flip_counts[f"{old_dec}->{new_dec}"] += 1

        if new_dec == "allow":
            return
        if explicit_saved > 0:
            raw_saved = float(explicit_saved)
        else:
            pbytes = int(ev.get("payload_bytes") or 0)
            raw_saved = (pbytes / _BYTES_PER_TOKEN) * _DEFAULT_EVAL_TOKENS_SAVED_RATIO
        cls = (tname, new_dec)
        cls_total = class_totals.get(cls, 0)
        emp_bounce = (class_bounces.get(cls, 0) / float(cls_total)) if cls_total > 0 else bounce_rate
        net_tokens_saved += int(max(0.0, raw_saved * (1.0 - emp_bounce)))

    if evaluator is not None:
        for ev in events:
            _score_one(ev, evaluator)
    else:
        from whole_body_compute.organs.immune.pre_tool.dispatcher import (
            run_ide_pre_tool_hook,
        )

        with _isolated_hook_env() as discard_audit:
            def _default_eval(ev: dict[str, Any]) -> dict[str, Any]:
                payload = _build_hook_payload(ev)
                if cassettes:
                    payload["cassettes"] = cassettes
                try:
                    return run_ide_pre_tool_hook(payload, audit_log_path=discard_audit)
                except (OSError, RuntimeError, TypeError, ValueError):
                    return {"decision": "allow"}

            for ev in events:
                _score_one(ev, _default_eval)

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    est_usd_saved = round(net_tokens_saved * _BLENDED_USD_PER_TOKEN, 6)

    return {
        "events_evaluated": len(events),
        "elapsed_ms": elapsed_ms,
        "p50_ms": _percentile(latencies_ms, 50.0),
        "p99_ms": _percentile(latencies_ms, 99.0),
        "flip_matrix": dict(sorted(flip_counts.items())),
        "net_tokens_saved": net_tokens_saved,
        "est_usd_saved": est_usd_saved,
        "bounce_rate": bounce_rate,
        "model_calls": 0,
        "cost_usd": 0.0,
    }


def _redact_args_json(raw_args: str) -> Any:
    if not raw_args:
        return {}
    try:
        obj = json.loads(raw_args)
    except json.JSONDecodeError:
        return redact_snippet(raw_args)
    if isinstance(obj, dict):
        return {redact_snippet(str(k)): redact_snippet(str(v)) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [redact_snippet(str(v)) for v in obj]
    return redact_snippet(str(obj))


def _mine_item(
    category: str,
    sig: str,
    cnt: int,
    tbytes: int,
    wasted: int,
    bounce_rate: float,
    sample_event_key: str,
    sample_args: str,
) -> dict[str, Any]:
    return {
        "category": category,
        "signature": redact_snippet(sig),
        "count": cnt,
        "total_bytes": tbytes,
        "est_wasted_tokens": wasted,
        "bounce_rate": round(bounce_rate, 4),
        "sample_event_key": sample_event_key,
        "sample_args": _redact_args_json(sample_args),
    }


def mine_leaks(
    db_path: Path | str | None = None,
    window_days: float | None = None,
    top: int = 10,
) -> dict[str, Any]:
    """Mine four concrete leak categories ranked by carry-adjusted wasted tokens."""
    cutoff_sql = ""
    cutoff_params: list[Any] = []
    if window_days is not None:
        cutoff_sql = " AND (ts = 0 OR ts >= ?)"
        cutoff_params = [time.time() - float(window_days) * 86400.0]

    def _in_ph(items: frozenset[str]) -> str:
        return ",".join("?" for _ in items)

    shell_list = tuple(sorted(SHELL_TOOLS))
    read_list = tuple(sorted(READ_TOOLS))
    shell_ph = _in_ph(SHELL_TOOLS)
    read_ph = _in_ph(READ_TOOLS)

    leaks: list[dict[str, Any]] = []
    conn = open_corpus_db(db_path)
    try:
        # 1. unbounded_shell
        rows = conn.execute(
            f"""
            SELECT args_sig AS sig,
                   COUNT(*) AS cnt,
                   SUM(payload_bytes) AS total_bytes,
                   AVG(bounced_within_3_turns) AS bounce_rate,
                   MAX(event_key) AS sample_event_key,
                   MAX(args_json) AS sample_args
            FROM tool_events
            WHERE decision = 'allow'
              AND payload_bytes > ?
              AND LOWER(tool_name) IN ({shell_ph})
              {cutoff_sql}
            GROUP BY args_sig
            """,
            [_SHELL_LEAK_BYTES, *shell_list, *cutoff_params],
        ).fetchall()
        for r in rows:
            tbytes = int(r["total_bytes"] or 0)
            wasted = int((tbytes / _BYTES_PER_TOKEN) * _SHELL_CARRY_MULT)
            leaks.append(
                _mine_item(
                    "unbounded_shell",
                    str(r["sig"] or "shell"),
                    int(r["cnt"] or 0),
                    tbytes,
                    wasted,
                    float(r["bounce_rate"] or 0.0),
                    str(r["sample_event_key"] or ""),
                    str(r["sample_args"] or ""),
                )
            )

        # 2. oversized_unedited_read
        rows = conn.execute(
            f"""
            SELECT args_sig AS sig,
                   COUNT(*) AS cnt,
                   SUM(payload_bytes) AS total_bytes,
                   AVG(bounced_within_3_turns) AS bounce_rate,
                   MAX(event_key) AS sample_event_key,
                   MAX(args_json) AS sample_args
            FROM tool_events
            WHERE decision = 'allow'
              AND payload_bytes > ?
              AND edited_after_read = 0
              AND LOWER(tool_name) IN ({read_ph})
              {cutoff_sql}
            GROUP BY args_sig
            """,
            [_READ_LEAK_BYTES, *read_list, *cutoff_params],
        ).fetchall()
        for r in rows:
            tbytes = int(r["total_bytes"] or 0)
            wasted = int((tbytes / _BYTES_PER_TOKEN) * _READ_CARRY_MULT)
            leaks.append(
                _mine_item(
                    "oversized_unedited_read",
                    str(r["sig"] or "read_file"),
                    int(r["cnt"] or 0),
                    tbytes,
                    wasted,
                    float(r["bounce_rate"] or 0.0),
                    str(r["sample_event_key"] or ""),
                    str(r["sample_args"] or ""),
                )
            )

        # 3. high_bounce_interception
        rows = conn.execute(
            f"""
            SELECT args_sig AS sig,
                   COUNT(*) AS cnt,
                   SUM(bounced_within_3_turns) AS bounced_cnt,
                   AVG(bounced_within_3_turns) AS bounce_rate,
                   SUM(CASE WHEN bounced_within_3_turns = 1 THEN payload_bytes ELSE 0 END) AS total_bytes,
                   MAX(event_key) AS sample_event_key,
                   MAX(args_json) AS sample_args
            FROM tool_events
            WHERE decision != 'allow'
              {cutoff_sql}
            GROUP BY args_sig
            HAVING bounced_cnt > 0
            """,
            [*cutoff_params],
        ).fetchall()
        for r in rows:
            bounced_cnt = int(r["bounced_cnt"] or 0)
            tbytes = int(r["total_bytes"] or 0)
            wasted = int(bounced_cnt * _BOUNCE_PENALTY_TOKENS + (tbytes / _BYTES_PER_TOKEN))
            leaks.append(
                _mine_item(
                    "high_bounce_interception",
                    str(r["sig"] or "interception"),
                    bounced_cnt,
                    tbytes,
                    wasted,
                    float(r["bounce_rate"] or 0.0),
                    str(r["sample_event_key"] or ""),
                    str(r["sample_args"] or ""),
                )
            )

        # 4. prefix_cache_bust
        rows = conn.execute(
            f"""
            SELECT args_sig AS sig,
                   COUNT(*) AS cnt,
                   SUM(payload_bytes) AS total_bytes,
                   AVG(bounced_within_3_turns) AS bounce_rate,
                   MAX(event_key) AS sample_event_key,
                   MAX(args_json) AS sample_args
            FROM tool_events
            WHERE prefix_cache_busted = 1
              {cutoff_sql}
            GROUP BY args_sig
            """,
            [*cutoff_params],
        ).fetchall()
        for r in rows:
            cnt = int(r["cnt"] or 0)
            tbytes = int(r["total_bytes"] or 0)
            wasted = int(cnt * _PREFIX_BUST_BASE_TOKENS + (tbytes / _BYTES_PER_TOKEN))
            leaks.append(
                _mine_item(
                    "prefix_cache_bust",
                    str(r["sig"] or "prefix_cache"),
                    cnt,
                    tbytes,
                    wasted,
                    float(r["bounce_rate"] or 0.0),
                    str(r["sample_event_key"] or ""),
                    str(r["sample_args"] or ""),
                )
            )
    finally:
        conn.close()

    leaks.sort(
        key=lambda item: (item["est_wasted_tokens"], item["count"], item["category"], item["signature"]),
        reverse=True,
    )
    selected = leaks[: max(0, int(top))]
    by_category: Counter[str] = Counter()
    total_wasted = 0
    total_bytes = 0
    for item in selected:
        by_category[item["category"]] += item["est_wasted_tokens"]
        total_wasted += item["est_wasted_tokens"]
        total_bytes += item["total_bytes"]

    return {
        "leaks": selected,
        "total_clusters": len(leaks),
        "returned_clusters": len(selected),
        "total_bytes": total_bytes,
        "total_est_wasted_tokens": total_wasted,
        "by_category_tokens": dict(sorted(by_category.items())),
        "model_calls": 0,
        "cost_usd": 0.0,
    }


def export_leak_fixtures(
    out_path: Path | str,
    db_path: Path | str | None = None,
    window_days: float | None = None,
    top: int = 20,
) -> dict[str, Any]:
    """Export redacted, deterministic leak fixtures as JSON for pytest suites."""
    report = mine_leaks(db_path=db_path, window_days=window_days, top=top)
    fixtures: list[dict[str, Any]] = []
    for item in report["leaks"]:
        sample_args = item["sample_args"]
        if isinstance(sample_args, str):
            sample_args = _redact_args_json(sample_args)
        fixtures.append(
            {
                "category": item["category"],
                "signature": redact_snippet(str(item["signature"])),
                "count": int(item["count"]),
                "total_bytes": int(item["total_bytes"]),
                "est_wasted_tokens": int(item["est_wasted_tokens"]),
                "bounce_rate": float(item["bounce_rate"]),
                "sample_event_key": str(item["sample_event_key"]),
                "sample_args": sample_args,
            }
        )
    target = Path(out_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "fixture_count": len(fixtures),
        "fixtures": fixtures,
    }
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"out_path": str(target), "fixture_count": len(fixtures)}
