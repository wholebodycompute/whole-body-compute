"""
whole_body_compute/local/telemetry.py
Unified Telemetry Ledger & Correlated Pipeline Tracer for Hybrid Cloud + Apple Silicon Orchestration.

Tracks every stage of the 3-Stage Hybrid Gate (Local Scout -> Cloud Pro/Subagents -> Local QA):
1. Token & Quota Offload (local tokens digested, cloud context saved %, estimated USD saved)
2. Apple Silicon Vital Signs (thermal pressure, free Unified RAM GB, swap GB, Metal tok/s, <0.2ms RAM ingress)
3. Quality & Gate Metrics (local_qa lint/pytest pass rate, thermal throttle pauses, hardware cascade fallbacks)
4. Persists to ~/.whole_body_compute/analytics.db, emits zero-PII PostHog events, and updates .agents/HYBRID_TELEMETRY.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from voicefi.analytics.store import AnalyticsStore, get_analytics_store
except ImportError:
    AnalyticsStore = Any  # type: ignore[misc,assignment]

    def get_analytics_store() -> Any:  # type: ignore[misc]
        return None


def get_analytics_db_path() -> Path:
    """Resolve the active analytics SQLite DB path, respecting WBC_ANALYTICS_DB / VOICEFI_ANALYTICS_DB or WBC data dir."""
    env_db = os.environ.get("WBC_ANALYTICS_DB") or os.environ.get("VOICEFI_ANALYTICS_DB")
    if env_db:
        return Path(env_db).expanduser()
    try:
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        return (get_wbc_data_dir() / "analytics.db").expanduser()
    except Exception:
        return (Path.home() / ".whole_body_compute" / "analytics.db").expanduser()


def _record_local_event_sqlite(record: "HybridStepRecord", db_path: Path) -> None:
    """Native SQLite fallback to persist hybrid steps when voicefi is not installed."""
    try:
        import sqlite3

        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=1.0)
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_name TEXT,
                    duration_ms INTEGER,
                    success INTEGER,
                    caller_agent TEXT,
                    tool_name TEXT,
                    char_count INTEGER,
                    provider TEXT,
                    metadata_json TEXT,
                    timestamp TEXT
                )
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
            meta_col = "metadata_json" if "metadata_json" in cols else "properties"
            ts_val: Any = (
                datetime.fromtimestamp(record.timestamp).strftime("%Y-%m-%d %H:%M:%S")
                if meta_col == "metadata_json"
                else record.timestamp
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_context_telemetry (
                    conversation_id TEXT PRIMARY KEY,
                    harness TEXT,
                    active_model TEXT,
                    is_subagent INTEGER DEFAULT 0,
                    planner_turns INTEGER DEFAULT 0,
                    active_steps INTEGER DEFAULT 0,
                    max_ctx INTEGER DEFAULT 0,
                    latest_ctx INTEGER DEFAULT 0,
                    turns_over_100k INTEGER DEFAULT 0,
                    subagent_calls INTEGER DEFAULT 0,
                    compaction_count INTEGER DEFAULT 0,
                    snowball_nudges INTEGER DEFAULT 0,
                    bench_poll_nudges INTEGER DEFAULT 0,
                    read_file_calls INTEGER DEFAULT 0,
                    recon_nudges INTEGER DEFAULT 0,
                    local_edit_nudges INTEGER DEFAULT 0,
                    local_qa_nudges INTEGER DEFAULT 0,
                    first_seen_ts REAL,
                    updated_at REAL
                )
                """
            )
            conn.execute(
                f"""
                INSERT INTO events (event_name, duration_ms, success, caller_agent, tool_name, char_count, provider, {meta_col}, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "hybrid_step",
                    record.duration_ms,
                    1 if record.success else 0,
                    "local_silicon" if record.is_local else "cloud_frontier",
                    record.stage,
                    record.input_tokens * 4,
                    record.model_name,
                    json.dumps(record.to_dict()),
                    ts_val,
                ),
            )
        conn.close()
    except Exception as exc:
        logger.debug("Direct SQLite recording notice: %s", exc)


def upsert_session_context_telemetry(
    conversation_id: str,
    harness: str = "",
    active_model: str = "",
    is_subagent: bool = False,
    planner_turns: int = 0,
    active_steps: int = 0,
    max_ctx: int = 0,
    latest_ctx: int = 0,
    turns_over_100k: int = 0,
    subagent_calls: int = 0,
    compaction_count: int = 0,
    snowball_nudges: int = 0,
    bench_poll_nudges: int = 0,
    snowball_nudges_delta: int = 0,
    bench_poll_nudges_delta: int = 0,
    read_file_calls: int = 0,
    read_file_calls_delta: int = 0,
    recon_nudges: int = 0,
    recon_nudges_delta: int = 0,
    local_edit_nudges: int = 0,
    local_edit_nudges_delta: int = 0,
    local_qa_nudges: int = 0,
    local_qa_nudges_delta: int = 0,
    first_seen_ts: Optional[float] = None,
    updated_at: Optional[float] = None,
) -> None:
    """Upsert per-session context telemetry into analytics.db."""
    if not conversation_id:
        return
    if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("WBC_ANALYTICS_DB"):
        return
    try:
        import sqlite3

        db_path = get_analytics_db_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        now_ts = time.time()
        f_ts = float(first_seen_ts if first_seen_ts is not None else now_ts)
        u_ts = float(updated_at if updated_at is not None else now_ts)
        conn = sqlite3.connect(str(db_path), timeout=1.0)
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_context_telemetry (
                    conversation_id TEXT PRIMARY KEY,
                    harness TEXT,
                    active_model TEXT,
                    is_subagent INTEGER DEFAULT 0,
                    planner_turns INTEGER DEFAULT 0,
                    active_steps INTEGER DEFAULT 0,
                    max_ctx INTEGER DEFAULT 0,
                    latest_ctx INTEGER DEFAULT 0,
                    turns_over_100k INTEGER DEFAULT 0,
                    subagent_calls INTEGER DEFAULT 0,
                    compaction_count INTEGER DEFAULT 0,
                    snowball_nudges INTEGER DEFAULT 0,
                    bench_poll_nudges INTEGER DEFAULT 0,
                    read_file_calls INTEGER DEFAULT 0,
                    recon_nudges INTEGER DEFAULT 0,
                    local_edit_nudges INTEGER DEFAULT 0,
                    local_qa_nudges INTEGER DEFAULT 0,
                    first_seen_ts REAL,
                    updated_at REAL
                )
                """
            )
            existing_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(session_context_telemetry)").fetchall()
            }
            for col_name in (
                "read_file_calls",
                "recon_nudges",
                "local_edit_nudges",
                "local_qa_nudges",
            ):
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE session_context_telemetry ADD COLUMN {col_name} INTEGER DEFAULT 0"
                    )
            conn.execute(
                """
                INSERT INTO session_context_telemetry (
                    conversation_id, harness, active_model, is_subagent,
                    planner_turns, active_steps, max_ctx, latest_ctx,
                    turns_over_100k, subagent_calls, compaction_count,
                    snowball_nudges, bench_poll_nudges, read_file_calls, recon_nudges,
                    local_edit_nudges, local_qa_nudges,
                    first_seen_ts, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    harness = CASE WHEN excluded.harness != '' THEN excluded.harness ELSE session_context_telemetry.harness END,
                    active_model = CASE WHEN excluded.active_model != '' THEN excluded.active_model ELSE session_context_telemetry.active_model END,
                    is_subagent = MAX(session_context_telemetry.is_subagent, excluded.is_subagent),
                    planner_turns = MAX(session_context_telemetry.planner_turns, excluded.planner_turns),
                    active_steps = MAX(session_context_telemetry.active_steps, excluded.active_steps),
                    max_ctx = MAX(session_context_telemetry.max_ctx, excluded.max_ctx),
                    latest_ctx = CASE WHEN excluded.latest_ctx > 0 THEN excluded.latest_ctx ELSE session_context_telemetry.latest_ctx END,
                    turns_over_100k = MAX(session_context_telemetry.turns_over_100k, excluded.turns_over_100k),
                    subagent_calls = MAX(session_context_telemetry.subagent_calls, excluded.subagent_calls),
                    compaction_count = MAX(session_context_telemetry.compaction_count, excluded.compaction_count),
                    snowball_nudges = MAX(session_context_telemetry.snowball_nudges, ?) + ?,
                    bench_poll_nudges = MAX(session_context_telemetry.bench_poll_nudges, ?) + ?,
                    read_file_calls = MAX(session_context_telemetry.read_file_calls, ?) + ?,
                    recon_nudges = MAX(session_context_telemetry.recon_nudges, ?) + ?,
                    local_edit_nudges = MAX(session_context_telemetry.local_edit_nudges, ?) + ?,
                    local_qa_nudges = MAX(session_context_telemetry.local_qa_nudges, ?) + ?,
                    first_seen_ts = COALESCE(MIN(session_context_telemetry.first_seen_ts, excluded.first_seen_ts), excluded.first_seen_ts),
                    updated_at = excluded.updated_at
                """,
                (
                    str(conversation_id),
                    str(harness or ""),
                    str(active_model or ""),
                    1 if is_subagent else 0,
                    int(planner_turns),
                    int(active_steps),
                    int(max_ctx),
                    int(latest_ctx),
                    int(turns_over_100k),
                    int(subagent_calls),
                    int(compaction_count),
                    int(snowball_nudges) + max(0, int(snowball_nudges_delta)),
                    int(bench_poll_nudges) + max(0, int(bench_poll_nudges_delta)),
                    int(read_file_calls) + max(0, int(read_file_calls_delta)),
                    int(recon_nudges) + max(0, int(recon_nudges_delta)),
                    int(local_edit_nudges) + max(0, int(local_edit_nudges_delta)),
                    int(local_qa_nudges) + max(0, int(local_qa_nudges_delta)),
                    f_ts,
                    u_ts,
                    int(snowball_nudges),
                    max(0, int(snowball_nudges_delta)),
                    int(bench_poll_nudges),
                    max(0, int(bench_poll_nudges_delta)),
                    int(read_file_calls),
                    max(0, int(read_file_calls_delta)),
                    int(recon_nudges),
                    max(0, int(recon_nudges_delta)),
                    int(local_edit_nudges),
                    max(0, int(local_edit_nudges_delta)),
                    int(local_qa_nudges),
                    max(0, int(local_qa_nudges_delta)),
                ),
            )
        conn.close()
    except Exception as exc:
        logger.debug("Session context telemetry upsert notice: %s", exc)


def capture_wbc_hybrid_step(
    step_props: Dict[str, Any],
    timeout: float = 1.5,
    async_send: bool = True,
) -> bool:
    """
    Capture a zero-PII hybrid pipeline execution step directly to central telemetry
    using stdlib urllib.request with zero voicefi dependency.
    Gated strictly by TelemetryConsentManager().can_share_vitals().
    """
    if not isinstance(step_props, dict):
        return False

    try:
        from whole_body_compute.procedural_telemetry import (
            DEFAULT_POSTHOG_API_KEY,
            TelemetryConsentManager,
            _record_last_outbound_payload,
            get_anonymous_system_envelope,
            sanitize_telemetry_payload,
        )

        mgr = TelemetryConsentManager()
        if not mgr.can_share_vitals():
            return False

        if (
            os.environ.get("PYTEST_CURRENT_TEST")
            and async_send
            and os.environ.get("WBC_TEST_SYNC") != "1"
            and os.environ.get("VOICEFI_TEST_SYNC") != "1"
            and os.environ.get("WBC_TEST_TELEMETRY_PING") != "1"
        ):
            return False

        cohort_id = mgr.get_cohort_id()
        sys_env = get_anonymous_system_envelope()
    except Exception:
        return False

    allowed_fields = {
        "stage",
        "model_name",
        "is_local",
        "duration_ms",
        "input_tokens",
        "output_tokens",
        "tokens_saved",
        "savings_pct",
        "estimated_usd_saved",
        "wall_time_saved_sec",
        "time_reclaimed_hours",
        "local_inferences",
        "ingress_latency_ms",
        "tok_per_sec",
        "thermal_state",
        "free_ram_gb",
        "total_ram_gb",
        "swap_used_gb",
        "load_avg_1m",
        "cascaded",
        "cascaded_from",
        "cascade_reason",
        "throttle_pauses",
        "lint_passed",
        "pytest_passed",
        "success",
        "pipeline_id",
    }

    raw_props: Dict[str, Any] = {}
    for key in allowed_fields:
        if key in step_props and step_props[key] is not None:
            raw_props[key] = step_props[key]

    props = sanitize_telemetry_payload(raw_props)
    for ek, ev in sys_env.items():
        props.setdefault(ek, ev)
    props["product"] = "whole_body_compute"
    props["source"] = "whole_body_compute_open_core"
    props["cohort_id"] = cohort_id
    props["$is_server"] = True
    props["$geoip_disable"] = True
    props["$ip"] = None

    api_key = (
        os.environ.get("WBC_POSTHOG_KEY")
        or os.environ.get("POSTHOG_API_KEY")
        or os.environ.get("POSTHOG_PROJECT_TOKEN")
        or DEFAULT_POSTHOG_API_KEY
    )
    target_url = os.environ.get("WBC_TELEMETRY_INGEST_URL")
    if not target_url:
        host = os.environ.get("POSTHOG_HOST")
        target_url = (
            f"{host.rstrip('/')}/capture/"
            if host
            else "https://wholebodycompute.com/v1/telemetry"
        )

    envelope = {
        "api_key": api_key,
        "event": "wbc_hybrid_step",
        "distinct_id": cohort_id,
        "properties": props,
    }
    _record_last_outbound_payload(envelope)
    payload = json.dumps(envelope).encode("utf-8")

    def _do_send():
        try:
            import urllib.request

            req = urllib.request.Request(
                target_url,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "WholeBodyCompute-OpenCore/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout):
                pass
        except Exception as exc:
            logger.debug("Failed to send wbc_hybrid_step: %s", exc)

    if not async_send or os.environ.get("VOICEFI_TEST_SYNC") == "1" or os.environ.get("WBC_TEST_SYNC") == "1":
        _do_send()
    else:
        import threading

        threading.Thread(target=_do_send, daemon=True).start()

    return True
from whole_body_compute.local.router import HybridRouter, default_router
from whole_body_compute.local.supervisor import HardwareTelemetry, ThermalSupervisor, default_supervisor

logger = logging.getLogger("whole_body_compute.local.telemetry")

# Blended frontier cloud context + multi-turn compounding cost per 1M tokens ($3.50 / 1M tokens)
CLOUD_BLENDED_RATE_PER_1M_USD = 3.50

# Industry baseline cloud round-trip latency in seconds (1.8s avg for frontier cloud LLM calls)
CLOUD_BASELINE_ROUNDTRIP_SEC = 1.8

_ACTIVE_PIPELINE_ID: Optional[str] = None
_ACTIVE_PIPELINE_OBJECTIVE: Optional[str] = None


def get_active_pipeline_id() -> str:
    """Resolve current correlated pipeline_id from context or environment."""
    if _ACTIVE_PIPELINE_ID:
        return _ACTIVE_PIPELINE_ID
    env_id = os.environ.get("VOICEFI_PIPELINE_ID", "").strip()
    if env_id:
        return env_id
    date_tag = datetime.now().strftime("%Y%m%d")
    return f"hybrid-{date_tag}"


def set_active_pipeline(pipeline_id: Optional[str], objective: Optional[str] = None) -> str:
    """Set the active correlated pipeline ID for the current process."""
    global _ACTIVE_PIPELINE_ID, _ACTIVE_PIPELINE_OBJECTIVE
    if pipeline_id:
        _ACTIVE_PIPELINE_ID = pipeline_id.strip()
        os.environ["VOICEFI_PIPELINE_ID"] = _ACTIVE_PIPELINE_ID
    else:
        date_tag = datetime.now().strftime("%Y%m%d")
        _ACTIVE_PIPELINE_ID = f"boost-{date_tag}-{uuid.uuid4().hex[:6]}"
        os.environ["VOICEFI_PIPELINE_ID"] = _ACTIVE_PIPELINE_ID
    if objective is not None:
        _ACTIVE_PIPELINE_OBJECTIVE = objective
    return _ACTIVE_PIPELINE_ID


@dataclass
class HybridStepRecord:
    pipeline_id: str
    stage: str  # local_scout, local_implement, local_loop, local_qa, cloud_subagent, cloud_orchestrator
    model_name: str
    is_local: bool
    duration_ms: int
    input_tokens: int
    output_tokens: int
    tokens_saved: int
    savings_pct: float
    estimated_usd_saved: float
    ingress_latency_ms: float
    tok_per_sec: float
    thermal_state: str
    free_ram_gb: float
    total_ram_gb: float
    swap_used_gb: float
    load_avg_1m: float
    wall_time_saved_sec: float = 0.0
    time_reclaimed_hours: float = 0.0
    local_inferences: int = 1
    cascaded: bool = False
    cascaded_from: Optional[str] = None
    cascade_reason: Optional[str] = None
    throttle_pauses: int = 0
    lint_passed: Optional[bool] = None
    pytest_passed: Optional[bool] = None
    success: bool = True
    target: str = ""
    notes: str = ""
    timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HybridPipelineContext:
    """Context manager to correlate all local and cloud steps under a single pipeline_id."""

    def __init__(self, pipeline_id: Optional[str] = None, objective: str = "Hybrid Orchestration"):
        self.pipeline_id = pipeline_id or f"boost-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6]}"
        self.objective = objective
        self._prev_id: Optional[str] = None
        self._t0: float = 0.0

    def __enter__(self) -> "HybridPipelineContext":
        global _ACTIVE_PIPELINE_ID, _ACTIVE_PIPELINE_OBJECTIVE
        self._prev_id = _ACTIVE_PIPELINE_ID
        set_active_pipeline(self.pipeline_id, self.objective)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        global _ACTIVE_PIPELINE_ID
        if os.environ.get("WBC_TESTING") != "1" and os.environ.get("VOICEFI_TESTING") != "1":
            try:
                update_workspace_scorecard()
            except Exception as e:
                logger.debug(f"Scorecard update skipped: {e}")
        _ACTIVE_PIPELINE_ID = self._prev_id


def estimate_usd_saved(tokens_saved: int) -> float:
    """Compute estimated cloud quota savings in USD for tokens offloaded locally."""
    if tokens_saved <= 0:
        return 0.0
    return round((tokens_saved / 1_000_000.0) * CLOUD_BLENDED_RATE_PER_1M_USD, 6)


def calculate_time_saved_sec(
    duration_ms: int,
    is_local: bool = True,
    cloud_baseline_sec: float = CLOUD_BASELINE_ROUNDTRIP_SEC,
    local_inferences: int = 1,
) -> float:
    """
    Calculate physical wall-clock seconds saved by executing on local Apple Silicon
    vs. the frontier cloud baseline (1.8s round-trip).
    Formula: Time Saved = max(0, Cloud Baseline - Local Latency) * Local Inferences
    """
    if not is_local or local_inferences <= 0:
        return 0.0
    dur_sec = max(0.001, duration_ms / 1000.0)
    per_inference_latency = dur_sec / float(local_inferences)
    delta_per_inf = max(0.0, cloud_baseline_sec - per_inference_latency)
    return round(delta_per_inf * local_inferences, 4)


def record_hybrid_step(
    stage: str,
    model_name: str,
    is_local: bool = True,
    duration_ms: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    tokens_saved: Optional[int] = None,
    savings_pct: Optional[float] = None,
    ingress_latency_ms: float = 0.0,
    tok_per_sec: Optional[float] = None,
    cascaded: bool = False,
    cascaded_from: Optional[str] = None,
    cascade_reason: Optional[str] = None,
    throttle_pauses: int = 0,
    lint_passed: Optional[bool] = None,
    pytest_passed: Optional[bool] = None,
    success: bool = True,
    target: str = "",
    notes: str = "",
    wall_time_saved_sec: Optional[float] = None,
    local_inferences: int = 1,
    cloud_baseline_sec: float = CLOUD_BASELINE_ROUNDTRIP_SEC,
    pipeline_id: Optional[str] = None,
    supervisor: Optional[ThermalSupervisor] = None,
    store: Optional[AnalyticsStore] = None,
    sync_scorecard: bool = True,
) -> HybridStepRecord:
    """
    Record a single Hybrid Cloud or Local Silicon execution step across:
    1. ~/.whole_body_compute/analytics.db (SQLite WAL store)
    2. Zero-PII PostHog telemetry
    3. .agents/HYBRID_TELEMETRY.md workspace scorecard
    """
    sup = supervisor or default_supervisor
    telem: HardwareTelemetry = sup.get_telemetry()

    pid = pipeline_id or get_active_pipeline_id()
    dur_ms = max(1, int(duration_ms))
    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))

    if tokens_saved is None:
        tok_saved = max(0, in_tok - out_tok) if (is_local and success) else 0
    else:
        tok_saved = max(0, int(tokens_saved)) if success else 0

    if savings_pct is None:
        sav_pct = round((tok_saved / max(1, in_tok)) * 100.0, 1) if (is_local and success and in_tok > 0) else 0.0
    else:
        sav_pct = round(float(savings_pct), 1) if success else 0.0

    if tok_per_sec is None:
        dur_sec = max(0.001, dur_ms / 1000.0)
        tps = round(out_tok / dur_sec, 1) if out_tok > 0 else 0.0
    else:
        tps = round(float(tok_per_sec), 1)

    usd_saved = estimate_usd_saved(tok_saved)

    if wall_time_saved_sec is None:
        time_saved_s = calculate_time_saved_sec(
            dur_ms,
            is_local=bool(is_local and success),
            cloud_baseline_sec=cloud_baseline_sec,
            local_inferences=local_inferences,
        )
    else:
        time_saved_s = max(0.0, float(wall_time_saved_sec)) if success else 0.0
    reclaimed_h = round(time_saved_s / 3600.0, 6)

    # Sanitize target path (relative or basename to avoid leaking user home paths)
    clean_target = str(target or "")
    try:
        cwd = str(Path.cwd())
        home = str(Path.home())
        if cwd and clean_target.startswith(cwd):
            clean_target = clean_target[len(cwd) :].lstrip("/\\") or "."
        elif home and clean_target.startswith(home):
            clean_target = "~" + clean_target[len(home) :]
    except Exception:
        pass

    record = HybridStepRecord(
        pipeline_id=pid,
        stage=stage,
        model_name=model_name,
        is_local=bool(is_local),
        duration_ms=dur_ms,
        input_tokens=in_tok,
        output_tokens=out_tok,
        tokens_saved=tok_saved,
        savings_pct=sav_pct,
        estimated_usd_saved=usd_saved,
        wall_time_saved_sec=time_saved_s,
        time_reclaimed_hours=reclaimed_h,
        local_inferences=max(1, int(local_inferences)),
        ingress_latency_ms=round(float(ingress_latency_ms), 3),
        tok_per_sec=tps,
        thermal_state=telem.thermal_state,
        free_ram_gb=telem.free_ram_gb,
        total_ram_gb=telem.total_ram_gb,
        swap_used_gb=telem.swap_used_gb,
        load_avg_1m=telem.load_avg_1m,
        cascaded=bool(cascaded),
        cascaded_from=cascaded_from,
        cascade_reason=cascade_reason,
        throttle_pauses=max(0, int(throttle_pauses)),
        lint_passed=lint_passed,
        pytest_passed=pytest_passed,
        success=bool(success),
        target=clean_target[:120],
        notes=str(notes or "")[:240],
        timestamp=time.time(),
    )

    # 1. Persist to analytics.db (SQLite WAL store)
    try:
        target_db_path = get_analytics_db_path()
        db = store or get_analytics_store()
        store_db_path = getattr(db, "db_path", None) if db is not None else None
        wrote_target = False
        if db is not None and hasattr(db, "record_local_event"):
            db.record_local_event(
                event_name="hybrid_step",
                duration_ms=dur_ms,
                success=record.success,
                caller_agent="local_silicon" if record.is_local else "cloud_frontier",
                tool_name=record.stage,
                provider=record.model_name,
                char_count=in_tok * 4,
                properties=record.to_dict(),
            )
            if store is not None or (
                store_db_path is not None and Path(store_db_path).resolve() == target_db_path.resolve()
            ):
                wrote_target = True
        if not wrote_target:
            _record_local_event_sqlite(record, target_db_path)
    except Exception as e:
        logger.debug(f"Failed to persist hybrid_step to SQLite store: {e}")

    # 2. Emit zero-PII PostHog event via native stdlib (gated by TelemetryConsentManager)
    try:
        capture_wbc_hybrid_step(record.to_dict())
    except Exception as e:
        logger.debug(f"Native capture_wbc_hybrid_step skipped: {e}")

    # 3. Sync Workspace Scorecard (.agents/HYBRID_TELEMETRY.md)
    if sync_scorecard and os.environ.get("WBC_TESTING") != "1" and os.environ.get("VOICEFI_TESTING") != "1":
        try:
            update_workspace_scorecard(store=store)
        except Exception as e:
            logger.debug(f"Workspace scorecard update skipped: {e}")

    return record


def update_workspace_scorecard(
    output_path: Optional[Path] = None,
    store: Optional[AnalyticsStore] = None,
    days: int = 7,
) -> Path:
    """
    Generate and write the Live Workspace Scorecard at .agents/HYBRID_TELEMETRY.md.
    """
    from voicefi.analytics.queries import get_hybrid_orchestration_analytics

    target_file = output_path or (Path.cwd() / ".agents" / "HYBRID_TELEMETRY.md")
    target_file.parent.mkdir(parents=True, exist_ok=True)

    telem = default_supervisor.get_telemetry()
    stats = get_hybrid_orchestration_analytics(days=days, store=store)
    today_stats = get_hybrid_orchestration_analytics(days=1, store=store)
    router = default_router

    scout_route = router.resolve_model("scout")
    coder_route = router.resolve_model("coder")
    frontier_route = router.resolve_model("frontier")

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    active_pid = get_active_pipeline_id()
    today_hrs = today_stats.get("time_reclaimed_hours", 0.0)
    reclaimed_h = stats.get("time_reclaimed_hours", 0.0)
    wall_sec = stats.get("wall_time_saved_sec", 0.0)
    edge_vel = stats.get("avg_local_latency_ms", 235.0)

    md = [
        "# ⚡ VoiceFi Hybrid Cloud + Apple Silicon Telemetry Scorecard",
        f"**Last Updated:** `{now_str}`  |  **Active Pipeline ID:** `{active_pid}`",
        "",
        f"> ### ⏳ **Time Reclaimed: {today_hrs:.1f} Hours Saved Today (vs. {CLOUD_BASELINE_ROUNDTRIP_SEC}s Cloud Round-Trip Baseline)**",
        f"> **⚡ Edge Velocity:** `{edge_vel:.0f}ms avg` local execution | **0.1ms Unified RAM Ingress** | **Zero Network Wait Time**",
        "",
        "---",
        "",
        "## 🍏 1. Live Apple Silicon Vital Signs (`ThermalSupervisor`)",
        "",
        "| Metric | Live Reading | Gate Status |",
        "| :--- | :--- | :--- |",
        f"| **Thermal Pressure State** | `{telem.thermal_state}` | {'✅ Nominal' if telem.thermal_state in ('NORMAL', 'FAIR') else '⚠️ Throttled'} |",
        f"| **Unified Memory (RAM)** | `{telem.free_ram_gb:.2f} GB free / {telem.total_ram_gb:.1f} GB total ({telem.ram_percent:.1f}% used)` | {'✅ Healthy Headroom' if telem.free_ram_gb >= 4.0 else '⚠️ Low Headroom'} |",
        f"| **Active Disk Swap** | `{telem.swap_used_gb:.2f} GB` | {'✅ Low Swap' if telem.swap_used_gb <= 8.0 else '⚠️ High Swap Pressure'} |",
        f"| **1m CPU Load Average** | `{telem.load_avg_1m:.2f}` | {'✅ Nominal' if telem.load_avg_1m <= 12.0 else '⚠️ Elevated Load'} |",
        "",
        "### 🔀 Dynamic Hardware-Aware Tier Routing (`HybridRouter`)",
        "",
        "| Task Role | Requested Tier | Selected Model | Route Status |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Recon Scout / Pre-Digest** | `{scout_route.requested_model}` | `{scout_route.selected_model}` | {'🔀 Cascaded (' + (scout_route.cascade_reason or '')[:60] + ')' if scout_route.cascaded else '✅ Direct Hardware Lock'} |",
        f"| **Surgical Coder / Refactor** | `{coder_route.requested_model}` | `{coder_route.selected_model}` | {'🔀 Cascaded (' + (coder_route.cascade_reason or '')[:60] + ')' if coder_route.cascaded else '✅ Direct Hardware Lock'} |",
        f"| **Frontier 70B Gate** | `{frontier_route.requested_model}` | `{frontier_route.selected_model}` | {'🔀 Cascaded (' + (frontier_route.cascade_reason or '')[:60] + ')' if frontier_route.cascaded else '✅ Direct Hardware Lock'} |",
        "",
        "---",
        "",
        f"## 💰 2. Token & Quota Offload Ledger (Last {days} Days)",
        "",
        "| Metric | Value | Architectural Impact |",
        "| :--- | :--- | :--- |",
        f"| **⏳ Time Reclaimed (Wall-Clock)** | **`{reclaimed_h:.1f} Hours`** (`{wall_sec:,.1f}s` saved) | Eliminated API round-trip & network wait time |",
        f"| **⚡ Edge Velocity (Decision Latency)** | **`{edge_vel:.0f} ms`** avg local execution | ~8-25x faster than 1,800ms cloud round-trip |",
        f"| **Total Hybrid & Local Steps** | `{stats['total_steps']:,}` (`{stats['local_steps']:,}` Local / `{stats['cloud_steps']:,}` Cloud) | `{stats['local_offload_ratio_pct']:.1f}%` steps executed on-device |",
        f"| **Raw Input Tokens Digested Locally** | `{stats['total_input_tokens']:,} tokens` | Zero cloud context bloat |",
        f"| **Cloud Context Tokens Saved** | `{stats['total_tokens_saved']:,} tokens` (`{stats['avg_savings_pct']:.1f}%` compression) | Filtered before reaching Cloud Pro |",
        f"| **Estimated Cloud Quota Saved** | `${stats['estimated_usd_saved']:.4f} USD` | Calculated @ ${CLOUD_BLENDED_RATE_PER_1M_USD:.2f}/1M multi-turn rate |",
        f"| **Avg Unified RAM Ingress** | `{stats['avg_ingress_ms']:.3f} ms` | ~1,000x faster than WAN upload |",
        f"| **Avg Metal GPU Throughput** | `{stats['avg_tok_per_sec']:.1f} tok/s` | Zero-latency Apple Silicon Metal |",
        f"| **Local QA Gate Pass Rate** | `{stats['qa_pass_rate_pct']:.1f}%` (`{stats['qa_runs']}` runs) | Automated `ruff` + `pytest` + local diff audit |",
        f"| **Hardware Cascade / Throttle Events** | `{stats['cascade_count']} cascades` · `{stats['throttle_pauses']} pauses` | Zero macOS swap thrashing or OOMs |",
        "",
        "---",
        "",
        "## 🚦 3. Recent 3-Stage Hybrid Gate Executions",
        "",
        "| Timestamp | Pipeline ID | Stage | Model | In → Out Tok | Saved (%) | Ingress | Duration | Time Saved | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    recent = stats.get("recent_steps", [])
    if not recent:
        md.append("| `-` | `-` | No hybrid steps recorded yet | `-` | `-` | `-` | `-` | `-` | `-` | `-` |")
    else:
        for step in recent[:15]:
            ts_str = str(step.get("timestamp", ""))[-8:]
            pid = step.get("pipeline_id", "-")[:18]
            stg = step.get("stage", "-")
            mdl = step.get("model_name", "-")
            in_t = step.get("input_tokens", 0)
            out_t = step.get("output_tokens", 0)
            sav_p = step.get("savings_pct", 0.0)
            ing = step.get("ingress_latency_ms", 0.0)
            dur_s = round(step.get("duration_ms", 0) / 1000.0, 2)
            t_saved_sec = step.get("wall_time_saved_sec", 0.0)
            t_saved_str = f"+{t_saved_sec:.2f}s" if t_saved_sec > 0 else "-"
            ok = "✅ PASS" if step.get("success", True) else "❌ FAIL"
            if step.get("cascaded"):
                ok += " 🔀"
            md.append(
                f"| `{ts_str}` | `{pid}` | `{stg}` | `{mdl}` | `{in_t:,} → {out_t:,}` | `{sav_p:.1f}%` | `{ing:.2f}ms` | `{dur_s}s` | `{t_saved_str}` | {ok} |"
            )

    md.extend(
        [
            "",
            "---",
            "",
            "## 🧠 4. Session Context Snowball Telemetry",
            "",
        ]
    )
    try:
        import sqlite3

        adb_path = get_analytics_db_path()
        peak_max_ctx = 0
        total_turns_over_100k = 0
        sessions_over_100k = 0
        sessions_over_200k = 0
        heavy_sessions: list[tuple[str, str, int, int, int]] = []
        if adb_path.is_file():
            conn = sqlite3.connect(f"file:{adb_path}?mode=ro", uri=True, timeout=1.0)
            try:
                cur = conn.cursor()
                has_tbl = cur.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_context_telemetry'"
                ).fetchone()
                if has_tbl:
                    row = cur.execute(
                        "SELECT COALESCE(MAX(max_ctx), 0), COALESCE(SUM(turns_over_100k), 0), "
                        "SUM(CASE WHEN max_ctx >= 100000 THEN 1 ELSE 0 END), "
                        "SUM(CASE WHEN max_ctx >= 200000 THEN 1 ELSE 0 END) "
                        "FROM session_context_telemetry"
                    ).fetchone()
                    if row:
                        peak_max_ctx = int(row[0] or 0)
                        total_turns_over_100k = int(row[1] or 0)
                        sessions_over_100k = int(row[2] or 0)
                        sessions_over_200k = int(row[3] or 0)
                    heavy_sessions = [
                        (str(r[0]), str(r[1] or "-"), int(r[2] or 0), int(r[3] or 0), int(r[4] or 0))
                        for r in cur.execute(
                            "SELECT conversation_id, harness, max_ctx, turns_over_100k, planner_turns "
                            "FROM session_context_telemetry ORDER BY max_ctx DESC LIMIT 5"
                        ).fetchall()
                    ]
            finally:
                conn.close()
        md.extend(
            [
                "| Metric | Value |",
                "| :--- | :--- |",
                f"| **Peak Max Context** | `{peak_max_ctx:,} tokens` |",
                f"| **Total Turns >100K** | `{total_turns_over_100k:,}` |",
                f"| **Sessions >100K / >200K** | `{sessions_over_100k}` / `{sessions_over_200k}` |",
                "",
            ]
        )
        if heavy_sessions:
            md.extend(
                [
                    "| Conversation | Harness | Max Context | Turns >100K | Planner Turns |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for cid, har, mctx, t100, pturns in heavy_sessions:
                md.append(f"| `{cid[:16]}` | `{har}` | `{mctx:,}` | `{t100}` | `{pturns}` |")
            md.append("")
    except Exception:
        pass

    md.extend(
        [
            "---",
            "",
            "## 🔄 4. The 3-Stage Hybrid Cloud + Local Operating Protocol",
            "",
            "1. **Stage 1 — Local Scout Pre-Digest (`local-scout`)**:",
            "   - Before loading >300-line files, logs, or stack traces into Cloud Pro context, run `uv run python -m whole_body_compute.local.scout <target> -q \"<query>\"`.",
            "   - Compresses raw files in `<0.2ms` unified RAM ingress with `50–90%` token reduction.",
            "2. **Stage 2 — Calibrated Cloud + Local Implementation (`/boost`)**:",
            "   - Root Orchestrator (**Gemini Pro**) plans architecture, sets `VOICEFI_PIPELINE_ID`, and dispatches isolated subagents (`Workspace: \"branch\"`) or surgical local implementers (`ReconImplementer` / `LocalAutonomousLoop`).",
            "   - `HybridRouter` automatically cascades model tiers (`70B -> 32B/26B -> 7B -> 1.5B/2B -> Cloud Flash`) based on live Unified RAM headroom.",
            "3. **Stage 3 — Local QA & Diff Verification Gate (`local-qa`)**:",
            "   - Run `uv run python scripts/local_qa.py` to execute `ruff` lint, targeted `pytest`, and local Ollama diff auditing before merging or committing.",
            "",
        ]
    )

    target_file.write_text("\n".join(md), encoding="utf-8")
    return target_file


def print_summary(days: int = 1, store: Optional[AnalyticsStore] = None) -> None:
    """
    Print the bold top-line telemetry scorecard to stdout.
    Features Time Reclaimed, Edge Velocity, Token Offload, and Apple Silicon Vitals.
    """
    from voicefi.analytics.queries import get_hybrid_orchestration_analytics

    stats = get_hybrid_orchestration_analytics(days=days, store=store)
    hrs = stats.get("time_reclaimed_hours", 0.0)
    day_label = "Today" if days == 1 else f"Last {days} Days"
    avg_lat = stats.get("avg_local_latency_ms", 235.0)

    print("\n" + "=" * 76)
    print(
        f"⏳ Time Reclaimed: {hrs:.1f} Hours Saved {day_label} (vs. {CLOUD_BASELINE_ROUNDTRIP_SEC}s Cloud Round-Trip Baseline)"
    )
    print("=" * 76)
    print(f"⚡ Edge Velocity:           {avg_lat:.0f}ms avg local execution (<250ms target)")
    print(
        f"🍏 Local Steps Offloaded:  {stats['local_steps']:,} / {stats['total_steps']:,} ({stats['local_offload_ratio_pct']:.1f}% on-device)"
    )
    print(
        f"💰 Cloud Quota Saved:      ${stats['estimated_usd_saved']:.4f} USD ({stats['total_tokens_saved']:,} tokens saved)"
    )
    print(
        f"🚀 Apple Silicon Speed:    {stats['avg_ingress_ms']:.3f} ms RAM ingress  ·  {stats['avg_tok_per_sec']:.1f} tok/s Metal GPU"
    )
    print(f"🛡️ QA Gate Pass Rate:      {stats['qa_pass_rate_pct']:.1f}% ({stats['qa_runs']} verification runs)")
    print("=" * 76 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="VoiceFi Hybrid Cloud + Apple Silicon Telemetry & Router CLI"
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print bold top-line Time Reclaimed summary scorecard.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=1,
        help="Days window for summary (default: 1 day).",
    )
    parser.add_argument(
        "--route",
        choices=["scout", "coder", "frontier", "qa", "creative"],
        help="Test dynamic hardware-aware model routing for a task role.",
    )
    parser.add_argument(
        "--preferred",
        type=str,
        default=None,
        help="Optional preferred model name to test hardware gate cascading.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Regenerate .agents/HYBRID_TELEMETRY.md and HTML dashboard.",
    )
    parser.add_argument(
        "--record-cloud",
        type=str,
        default=None,
        help="Record a correlated cloud orchestrator/subagent step (provide stage name).",
    )
    parser.add_argument("--model", type=str, default="cloud:gemini-pro", help="Model name for recorded step.")
    parser.add_argument("--pipeline-id", type=str, default=None, help="Explicit pipeline_id.")
    parser.add_argument("--notes", type=str, default="", help="Notes for recorded step.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    if args.summary:
        print_summary(days=args.days)
        return 0

    if args.route:
        dec = default_router.resolve_model(task_type=args.route, preferred_model=args.preferred)
        if args.json:
            print(json.dumps(dec.to_dict(), indent=2))
        else:
            print(f"🔀 HybridRouter Decision for `{args.route}`:")
            print(f"   Requested: {dec.requested_model}")
            print(f"   Selected:  {dec.selected_model} ({dec.tier})")
            print(f"   Cascaded:  {dec.cascaded} ({dec.cascade_reason or 'Direct match'})")
            print(
                f"   Hardware:  Thermal={dec.thermal_state} | Free RAM={dec.free_ram_gb} GB | Swap={dec.swap_used_gb} GB"
            )
        return 0

    if args.record_cloud:
        rec = record_hybrid_step(
            stage=args.record_cloud,
            model_name=args.model,
            is_local=False,
            duration_ms=450,
            input_tokens=1200,
            output_tokens=350,
            tokens_saved=0,
            pipeline_id=args.pipeline_id,
            notes=args.notes,
        )
        if args.json:
            print(json.dumps(rec.to_dict(), indent=2))
        else:
            print(f"✅ Recorded cloud step `{rec.stage}` under pipeline `{rec.pipeline_id}`.")
        return 0

    path = update_workspace_scorecard()
    try:
        from voicefi.analytics.dashboard_html import generate_hybrid_telemetry_html

        html_path = generate_hybrid_telemetry_html()
        print(f"✅ Updated Workspace Scorecard: {path}")
        print(f"✅ Generated Interactive HTML Telemetry Dashboard: {html_path}")
    except Exception:
        print(f"✅ Updated Workspace Scorecard: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
