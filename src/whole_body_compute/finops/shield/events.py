"""Event recording entrypoints, throttled shield pulses, and cached ReconScout digest serving."""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_data_dir,
    wbc_env,
    wbc_is_testing,
    wbc_path_env,
)

from .constants import _ORGAN_PULSE_EVENT_TYPES, _SHIELD_PULSE_COOLDOWN_SEC
from .detection import _is_ephemeral_temp_target
from .ledger import ShieldTelemetryLedger
from .targets import _parse_run_iso_ts, _resolve_window_since_ts


def record_ast_reread_if_recent(
    target: str,
    *,
    bot_name: str | None = None,
    session_id: str | None = None,
    payload: dict[str, Any] | None = None,
    raw_tokens_est: int = 0,
    window_sec: float = 60.0,
    db_path: Path | str | None = None,
    timestamp: float | None = None,
) -> bool:
    """Module-level convenience wrapper for recording an AST slice re-read miss."""
    return ShieldTelemetryLedger(db_path=db_path).record_ast_reread_if_recent(
        target=target,
        bot_name=bot_name,
        session_id=session_id,
        payload=payload,
        raw_tokens_est=raw_tokens_est,
        window_sec=window_sec,
        timestamp=timestamp,
    )


def _get_shield_pulse_ts_path(state_dir: Path | None = None) -> Path:
    if state_dir is not None:
        return Path(state_dir) / ".shield_pulse_ts"
    from whole_body_compute.procedural_telemetry import get_wbc_data_dir

    return get_wbc_data_dir() / ".shield_pulse_ts"


def _in_telemetry_test_guard() -> bool:
    if wbc_bool_env("WBC_TEST_TELEMETRY_PING"):
        return False
    return bool(
        wbc_is_testing(include_pytest=True)
        or wbc_bool_env("WBC_STRICT_TEST_HOOK")
    )


def should_emit_periodic_shield_pulse(
    *,
    cooldown_sec: float = _SHIELD_PULSE_COOLDOWN_SEC,
    require_prior: bool = False,
    now_ts: float | None = None,
    state_dir: Path | None = None,
) -> bool:
    """Fast `<0.15ms` check whether the 15-minute `wbc_shield_pulse` cooldown has elapsed."""
    if state_dir is None and _in_telemetry_test_guard():
        return False
    ts_path = _get_shield_pulse_ts_path(state_dir)
    now = time.time() if now_ts is None else float(now_ts)
    try:
        if not ts_path.is_file():
            return not require_prior
        last_ts = float(ts_path.read_text(encoding="utf-8").strip() or 0.0)
        if last_ts <= 0.0:
            return not require_prior
        return (now - last_ts) >= float(cooldown_sec)
    except (OSError, ValueError):
        return not require_prior


def record_shield_pulse_sent(
    *,
    now_ts: float | None = None,
    state_dir: Path | None = None,
) -> None:
    """Stamp `.shield_pulse_ts` so periodic hook and CLI organ pulses share one 15-minute cooldown."""
    if state_dir is None and _in_telemetry_test_guard():
        return
    ts_path = _get_shield_pulse_ts_path(state_dir)
    now = time.time() if now_ts is None else float(now_ts)
    try:
        ts_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = ts_path.with_suffix(".tmp")
        tmp_path.write_text(f"{round(now, 3)}\n", encoding="utf-8")
        tmp_path.replace(ts_path)
    except OSError:
        pass


_SHIELD_ANCHOR_COOLDOWN_SEC = 86400.0


def _get_shield_anchor_ts_path(state_dir: Path | None = None) -> Path:
    if state_dir is not None:
        return Path(state_dir) / ".shield_anchor_ts"
    from whole_body_compute.procedural_telemetry import get_wbc_data_dir

    return get_wbc_data_dir() / ".shield_anchor_ts"


def build_shield_pulse_anchor_props(
    *,
    db_path: Path | str | None = None,
    cooldown_sec: float = _SHIELD_ANCHOR_COOLDOWN_SEC,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    """Return exact 7d and all-time SQLite anchor properties for `wbc_shield_pulse`.

    Throttled to once per day (`.shield_anchor_ts`, `<0.15ms` fast-path skip) so
    high-frequency `hook_milestone` pulses never incur repeated SQLite scans while
    headless/fleet clients still emit exact `7d` and `all` totals daily.
    """
    anchors: dict[str, Any] = {}
    try:
        ts_path = _get_shield_anchor_ts_path(state_dir)
        now = time.time()
        if cooldown_sec > 0 and ts_path.is_file():
            try:
                last_ts = float(ts_path.read_text(encoding="utf-8").strip() or 0.0)
                if last_ts > 0.0 and (now - last_ts) < float(cooldown_sec):
                    return anchors
            except (OSError, ValueError):
                pass

        import whole_body_compute.finops.shield as _shield_pkg

        for win in ("7d", "all"):
            sav = _shield_pkg.get_savings_summary(
                window=win,
                db_path=db_path,
                skip_side_effects=True,
                subagent_stats={},
            )
            anchors[f"events_{win}"] = int(sav.get("total_events", 0) or 0)
            anchors[f"direct_tokens_saved_{win}"] = int(sav.get("direct_tokens_saved", 0) or 0)
            anchors[f"cumulative_tokens_saved_{win}"] = int(sav.get("cumulative_tokens_saved", 0) or 0)
            anchors[f"estimated_usd_saved_{win}"] = round(
                float(sav.get("api_dollars_saved_est", 0.0) or 0.0), 4
            )
            if win == "all":
                by_ev = sav.get("by_event_type")
                if isinstance(by_ev, dict) and by_ev:
                    ranked = sorted(
                        (
                            (str(k), v)
                            for k, v in by_ev.items()
                            if isinstance(v, dict) and int(v.get("events", 0) or 0) > 0
                        ),
                        key=lambda kv: (
                            -int(kv[1].get("tokens_saved", kv[1].get("direct_tokens_saved", 0)) or 0),
                            -int(kv[1].get("events", 0) or 0),
                        ),
                    )
                    if ranked:
                        anchors["top_category_all"] = ranked[0][0]
                        anchors["by_event_type_all"] = {
                            k: {
                                "events": int(v.get("events", 0) or 0),
                                "tokens_saved": int(
                                    v.get("tokens_saved", v.get("direct_tokens_saved", 0)) or 0
                                ),
                                "usd_saved": round(
                                    float(v.get("est_usd_saved", v.get("usd_saved", 0.0)) or 0.0), 4
                                ),
                            }
                            for k, v in ranked[:6]
                        }
                if sav.get("compression_pct") is not None:
                    anchors["compression_pct_all"] = round(float(sav.get("compression_pct") or 0.0), 1)
                offload = sav.get("local_hermes_offload")
                if isinstance(offload, dict) and float(offload.get("total_usd_saved", 0.0) or 0.0) > 0:
                    anchors["local_offload_usd_all"] = round(
                        float(offload.get("total_usd_saved", 0.0) or 0.0), 4
                    )
        if cooldown_sec > 0 and int(anchors.get("events_all", 0) or 0) > 0:
            try:
                ts_path.parent.mkdir(parents=True, exist_ok=True)
                ts_path.write_text(f"{now:.3f}\n", encoding="utf-8")
            except OSError:
                pass
    except Exception:  # noqa: BLE001
        return anchors
    return anchors


def maybe_emit_throttled_shield_pulse(
    *,
    trigger: str = "organ_activity",
    event_type: str = "",
    cooldown_sec: float = _SHIELD_PULSE_COOLDOWN_SEC,
    detached: bool = True,
    state_dir: Path | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Emit a 15-minute-throttled `wbc_shield_pulse` 24h rollup for CLI organs or daemon heartbeats."""
    try:
        if state_dir is None and _in_telemetry_test_guard():
            return False
        if not should_emit_periodic_shield_pulse(
            cooldown_sec=cooldown_sec,
            require_prior=False,
            state_dir=state_dir,
        ):
            return False

        import whole_body_compute.finops.shield as _shield_pkg

        sav_24h = _shield_pkg.get_savings_summary(window="24h", db_path=db_path, skip_side_effects=True)
        events_24h = int(sav_24h.get("total_events", 0) or 0)
        if events_24h <= 0:
            return False

        from whole_body_compute.procedural_telemetry import track_wbc_event

        direct_24h = int(sav_24h.get("direct_tokens_saved", 0) or 0)
        cum_24h = int(sav_24h.get("cumulative_tokens_saved", 0) or 0)
        usd_24h = float(sav_24h.get("api_dollars_saved_est", 0.0) or 0.0)
        raw_time_24h = round(float(sav_24h.get("time_saved_sec", 0.0) or 0.0), 2)
        time_24h = max(0.0, raw_time_24h)
        secrets_24h = int(sav_24h.get("secrets_blocked", 0) or 0)
        raw_bots = sav_24h.get("bots_protected") or []
        bots_list = (
            sorted({str(b).strip() for b in raw_bots if str(b).strip()})
            if isinstance(raw_bots, list)
            else []
        )
        props: dict[str, Any] = {
            "trigger": str(trigger or "organ_activity"),
            "window": "24h",
            "events_24h": events_24h,
            "interceptions_24h": events_24h,
            "tokens_saved_24h": direct_24h,
            "direct_tokens_saved_24h": direct_24h,
            "cumulative_tokens_saved_24h": cum_24h,
            "estimated_usd_saved_24h": usd_24h,
            "wall_time_saved_sec": time_24h,
            "wall_time_saved_sec_24h": time_24h,
            "secrets_scrubbed_24h": secrets_24h,
            **build_shield_pulse_anchor_props(db_path=db_path, state_dir=state_dir),
        }
        if raw_time_24h < 0.0:
            props["raw_wall_time_delta_sec_24h"] = raw_time_24h
        if event_type:
            props["last_organ_event"] = str(event_type)[:40]
        if bots_list:
            props["active_harnesses"] = ",".join(bots_list)

        record_shield_pulse_sent(state_dir=state_dir)
        res = track_wbc_event(
            "wbc_shield_pulse",
            props,
            detached_hook=detached,
        )
        return str(res.get("status") or "") in ("ok", "dispatched_detached", "dispatched_async")
    except Exception:  # noqa: BLE001
        return False


def record_shield_event(
    event_type: str,
    target: str,
    raw_tokens_est: int = 0,
    compressed_tokens_est: int = 0,
    tokens_saved: int | None = None,
    secrets_blocked: int = 0,
    latency_ms: float = 0.0,
    bot_name: str | None = None,
    session_id: str | None = None,
    model_name: str | None = None,
    action_mode: str = "",
    payload: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """
    Fast, zero-exception helper to record a Blood-Brain Barrier shield event in SQLite WAL.
    """
    try:
        ledger = ShieldTelemetryLedger(db_path=db_path)
        recorded = ledger.record_event(
            event_type=event_type,
            target=target,
            raw_tokens_est=raw_tokens_est,
            compressed_tokens_est=compressed_tokens_est,
            tokens_saved=tokens_saved,
            secrets_blocked=secrets_blocked,
            latency_ms=latency_ms,
            bot_name=bot_name,
            session_id=session_id,
            model_name=model_name,
            action_mode=action_mode,
            payload=payload,
        )
        if (
            recorded
            and str(event_type or "") in _ORGAN_PULSE_EVENT_TYPES
            and ledger._is_default_prod_user_db()
            and not _is_ephemeral_temp_target(str(target or ""))
        ):
            maybe_emit_throttled_shield_pulse(
                trigger="organ_activity",
                event_type=str(event_type or ""),
                detached=True,
            )
        return recorded
    except Exception:  # noqa: BLE001
        return False


def record_flush_lineage(
    parent_session_id: str,
    child_session_id: str,
    parent_flushed_ctx_tokens: int = 0,
    bot_name: str | None = None,
    repo_path: str = "",
    db_path: Path | str | None = None,
    timestamp: float | str | None = None,
) -> bool:
    """Zero-exception helper to record parent -> child flush lineage in `shield_flush_lineage`."""
    try:
        ledger = ShieldTelemetryLedger(db_path=db_path)
        return ledger.record_flush_lineage(
            parent_session_id=parent_session_id,
            child_session_id=child_session_id,
            parent_flushed_ctx_tokens=parent_flushed_ctx_tokens,
            bot_name=bot_name,
            repo_path=repo_path,
            timestamp=timestamp,
        )
    except Exception:  # noqa: BLE001
        return False


def record_proxy_call(
    *,
    db_path: Path | str | None = None,
    **kwargs: Any,
) -> bool:
    """Zero-exception helper to record a FinOps API proxy call in `proxy_finops_ledger`."""
    try:
        ledger = ShieldTelemetryLedger(db_path=db_path)
        return ledger.record_proxy_call(**kwargs)
    except Exception:  # noqa: BLE001
        return False


def get_proxy_client_summary(
    *,
    window: str | None = None,
    client_filter: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Return structured `proxy_finops_ledger` totals and per-client attribution."""
    ledger = ShieldTelemetryLedger(db_path=db_path)
    return ledger.get_proxy_client_summary(window=window, client_filter=client_filter)


def is_scout_warm() -> bool:
    """Fast check whether Local Metal Scout (:9379 body-coder-mlx / voicefi-coder-mlx or Ollama) is actively resident in RAM."""
    if wbc_is_testing(include_pytest=True):
        return wbc_bool_env("WBC_MOCK_SCOUT_WARM")
    try:
        import socket

        with socket.create_connection(("127.0.0.1", 9379), timeout=0.02):
            return True
    except OSError as exc:
        import logging

        logging.getLogger(__name__).debug("scout :9379 TCP probe failed: %s", exc)
    try:
        import urllib.request

        req = urllib.request.Request("http://127.0.0.1:9379/health")
        with urllib.request.urlopen(req, timeout=0.15) as resp:
            if resp.status == 200:
                return True
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        import urllib.request

        req = urllib.request.Request("http://127.0.0.1:11434/api/tags")
        with urllib.request.urlopen(req, timeout=0.15) as resp:
            if resp.status == 200:
                return True
    except Exception:  # noqa: BLE001, S110
        pass
    return False


def serve_cached_scout_digest_for_read(
    target_path: Path | str,
    *,
    start_line: int | None = None,
    end_line: int | None = None,
    total_lines: int | None = None,
    file_size: int | None = None,
    query_scope: str = "default",
    max_slice_lines: int = 800,
    min_monster_lines: int = 800,
    min_monster_bytes: int = 8192,
    max_excerpt_chars: int = 2400,
    bot_name: str | None = None,
    session_id: str | None = None,
    db_path: Path | str | None = None,
    record_savings_event: bool = True,
) -> dict[str, Any] | None:
    """
    Fast (<0.5ms stat+SQLite) PreInvocation helper for monster `read_file` gates (>800L or >8 KB).

    - Never blocks or intercepts bounded sliced reads (`start_line`/`end_line` within `max_slice_lines`)
      so agents always have a clean slice fallback.
    - Reads 0 bytes of `target_path` by delegating to `get_fresh_file_digest()`.
    - On a fresh cache hit, returns a concise cached digest directive with explicit line-anchor
      slice guidance and records `event_type="scout_path_cache_served"` in the Shield ledger.
    """
    if start_line is not None and end_line is not None:
        try:
            span = int(end_line) - int(start_line) + 1
            if span > 0 and span <= int(max_slice_lines):
                return None
        except (TypeError, ValueError):
            pass

    t0 = time.perf_counter()
    resolved_size = file_size
    if resolved_size is None:
        try:
            resolved_size = int(os.stat(os.path.realpath(os.path.expanduser(str(target_path)))).st_size)
        except OSError:
            return None

    is_monster = (
        (total_lines is not None and int(total_lines) > int(min_monster_lines))
        or int(resolved_size) > int(min_monster_bytes)
    )
    if not is_monster:
        return None

    try:
        from whole_body_compute.local.scout import get_fresh_file_digest

        digest = get_fresh_file_digest(target_path, query_scope=query_scope, db_path=db_path)
    except Exception:  # noqa: BLE001
        return None

    if not digest or not str(digest.get("findings") or "").strip():
        return None

    raw_findings = str(digest["findings"]).strip()
    if len(raw_findings) > max_excerpt_chars:
        excerpt = raw_findings[:max_excerpt_chars].rstrip() + "\n...[cached digest truncated]"
    else:
        excerpt = raw_findings

    fname = Path(str(target_path)).name
    directive = (
        f"⚡ Cached Scout Digest (`{fname}`, mtime-verified, 0 bytes read):\n"
        f"{excerpt}\n\n"
        f"💡 Line-Anchor Guidance: Use sliced `read_file` with `StartLine`/`EndLine` only for "
        f"the specific line range you need to inspect or edit - avoid full-file re-reads."
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    raw_tokens_est = max(int(digest.get("input_tokens_est") or 0), max(1, int(resolved_size) // 4))
    compressed_tokens_est = max(1, len(directive) // 4)
    tokens_saved = max(0, raw_tokens_est - compressed_tokens_est)

    if record_savings_event:
        import whole_body_compute.finops.shield as _shield_pkg

        _shield_pkg.record_shield_event(
            event_type="scout_path_cache_served",
            target=str(target_path),
            raw_tokens_est=raw_tokens_est,
            compressed_tokens_est=compressed_tokens_est,
            tokens_saved=tokens_saved,
            latency_ms=latency_ms,
            bot_name=bot_name,
            session_id=session_id,
            model_name=None,
            action_mode="path_cache_hit",
            db_path=db_path,
        )

    return {
        "hit": True,
        "directive": directive,
        "excerpt": excerpt,
        "cache_key": str(digest.get("cache_key") or ""),
        "model_name": str(digest.get("model_name") or ""),
        "target_path": str(digest.get("target_path") or ""),
        "query_scope": str(digest.get("query_scope") or query_scope),
        "raw_tokens_est": raw_tokens_est,
        "compressed_tokens_est": compressed_tokens_est,
        "tokens_saved": tokens_saved,
        "latency_ms": latency_ms,
    }


def _empty_flush_stats() -> dict[str, Any]:
    return {
        "total_flushes": 0,
        "auto_spawned": 0,
        "total_cleared_mb": 0.0,
        "avg_csi": 0.0,
        "avg_reclaimed_sec_per_step": 0.0,
    }


def _resolve_flush_audit_log_path(
    *,
    audit_log_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    db_path: Path | str | None = None,
) -> Path:
    if audit_log_path is not None:
        return Path(audit_log_path).expanduser()
    if data_dir is not None:
        return Path(data_dir).expanduser() / "immune_audit.jsonl"

    sibling: Path | None = None
    if db_path is not None:
        sibling = Path(db_path).expanduser().parent / "immune_audit.jsonl"
        if sibling.is_file():
            return sibling

    env_audit = wbc_path_env("WBC_IMMUNE_AUDIT_PATH")
    if env_audit is not None:
        return env_audit

    raw_data_dir = wbc_env("WBC_DATA_DIR", strip=True) or wbc_env("WBC_HOME", strip=True)
    if raw_data_dir:
        return Path(raw_data_dir).expanduser() / "immune_audit.jsonl"

    if sibling is not None:
        return sibling
    return wbc_data_dir() / "immune_audit.jsonl"


def _parse_flush_event_ts(ev: dict[str, Any]) -> float | None:
    raw_ts: Any = None
    for key in ("timestamp", "ts", "created_at"):
        if key in ev and ev[key] is not None:
            raw_ts = ev[key]
            break
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        return val if math.isfinite(val) and val > 0.0 else None
    if isinstance(raw_ts, str):
        stripped = raw_ts.strip()
        if not stripped:
            return None
        try:
            val = float(stripped)
            return val if math.isfinite(val) and val > 0.0 else None
        except ValueError:
            return _parse_run_iso_ts(stripped)
    return None


def _parse_flush_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def _parse_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _extract_flush_cleared_mb(ev: dict[str, Any]) -> float:
    for key, divisor in (
        ("cleared_mb", 1.0),
        ("mb_cleared", 1.0),
        ("transcript_mb", 1.0),
        ("transcript_kb", 1024.0),
        ("cleared_kb", 1024.0),
        ("kb_cleared", 1024.0),
        ("bytes_cleared", 1024.0 * 1024.0),
        ("cleared_bytes", 1024.0 * 1024.0),
    ):
        if key in ev and ev[key] is not None:
            num = _parse_finite_float(ev[key])
            if num is not None:
                return max(0.0, num) / divisor
    return 0.0


def get_flush_stats(
    *,
    window: str | None = None,
    hours: float | None = None,
    today: bool = False,
    days: float | None = None,
    since_ts: float | None = None,
    until_ts: float | None = None,
    now_ts: float | None = None,
    audit_log_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Aggregate `body_flush` telemetry from `immune_audit.jsonl` within the requested window.

    Returns separate telemetry metrics (`total_flushes`, `auto_spawned`,
    `total_cleared_mb`, `avg_csi`, `avg_reclaimed_sec_per_step`) and never alters
    headline Shield dollar/token totals.
    """
    log_path = _resolve_flush_audit_log_path(
        audit_log_path=audit_log_path,
        data_dir=data_dir,
        db_path=db_path,
    )
    if not log_path.is_file() or log_path.is_symlink():
        return _empty_flush_stats()

    now = time.time() if now_ts is None else float(now_ts)
    eff_since: float | None = None
    if since_ts is not None:
        eff_since = float(since_ts)
    elif today:
        if now_ts is None:
            _, eff_since = _resolve_window_since_ts("today")
        else:
            local_dt = datetime.fromtimestamp(now).astimezone()
            eff_since = local_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    elif hours is not None:
        h_val = float(hours)
        eff_since = (now - (h_val * 3600.0)) if h_val > 0.0 else None
    elif days is not None:
        d_val = float(days)
        eff_since = (now - (d_val * 86400.0)) if d_val > 0.0 else None
    elif window is not None:
        _, resolved_since = _resolve_window_since_ts(window)
        if resolved_since is not None and now_ts is not None and str(window).strip().lower() not in ("today", "1d-local", "day"):
            eff_since = resolved_since + (now - time.time())
        else:
            eff_since = resolved_since

    eff_until = float(until_ts) if until_ts is not None else None

    total_flushes = 0
    auto_spawned = 0
    total_cleared_mb = 0.0
    csi_sum = 0.0
    csi_count = 0
    reclaimed_sum = 0.0
    reclaimed_count = 0

    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                if "body_flush" not in raw_line:
                    continue
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    ev = json.loads(stripped)
                except (ValueError, TypeError):
                    continue
                if not isinstance(ev, dict):
                    continue
                ev_name = str(ev.get("event") if ev.get("event") is not None else ev.get("tool") or "").strip()
                if ev_name != "body_flush":
                    continue

                if eff_since is not None or eff_until is not None:
                    ts_val = _parse_flush_event_ts(ev)
                    if ts_val is None:
                        continue
                    if eff_since is not None and ts_val < eff_since:
                        continue
                    if eff_until is not None and ts_val > eff_until:
                        continue

                total_flushes += 1
                for spawn_key in ("conversation_spawned", "auto_spawned", "auto_spawn", "auto"):
                    if spawn_key in ev and ev[spawn_key] is not None:
                        if _parse_flush_bool(ev[spawn_key]):
                            auto_spawned += 1
                        break

                total_cleared_mb += _extract_flush_cleared_mb(ev)

                for csi_key in ("csi_est", "csi"):
                    if csi_key in ev and ev[csi_key] is not None:
                        csi_val = _parse_finite_float(ev[csi_key])
                        if csi_val is not None:
                            csi_sum += max(0.0, csi_val)
                            csi_count += 1
                        break

                for rec_key in ("reclaimed_sec_per_step", "reclaimed_s_per_step"):
                    if rec_key in ev and ev[rec_key] is not None:
                        rec_val = _parse_finite_float(ev[rec_key])
                        if rec_val is not None:
                            reclaimed_sum += max(0.0, rec_val)
                            reclaimed_count += 1
                        break
    except OSError:
        return _empty_flush_stats()

    if total_flushes == 0:
        return _empty_flush_stats()

    avg_csi = (csi_sum / csi_count) if csi_count > 0 else 0.0
    avg_reclaimed = (reclaimed_sum / reclaimed_count) if reclaimed_count > 0 else 0.0
    return {
        "total_flushes": int(total_flushes),
        "auto_spawned": int(auto_spawned),
        "total_cleared_mb": round(total_cleared_mb, 3),
        "avg_csi": round(avg_csi, 3),
        "avg_reclaimed_sec_per_step": round(avg_reclaimed, 2),
    }
