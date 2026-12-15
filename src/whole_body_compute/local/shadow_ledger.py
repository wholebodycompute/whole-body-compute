"""
Unified Shadow Evaluation Ledger & Local Metal Output Hygiene.

Provides:
- `strip_llm_fences_and_thoughts`: Strips `<thought>...</thought>`, `<|thought|>...`,
  and markdown code fences (` ```json ... ``` `) before JSON parsing or display.
- `is_external_models_drive_mounted`: Checks `/Volumes/Local Models` availability with
  `WBC_SIMULATE_UNPLUGGED=1` override for unplugged testing.
- `record_shadow_eval`: Appends flat JSONL telemetry to `specialist_router_shadow.jsonl`
  and atomically updates per-task promotion rollups in `router_telemetry_ledger.json`
  under an `fcntl.flock` lockfile.
"""

from __future__ import annotations

import datetime
import fcntl
import http.client
import json
import logging
import math
import os
import re
import socket
import tempfile
import urllib.error
import uuid
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_path_env, wbc_str_env
from whole_body_compute.core.sqlite_db import connect_sqlite

logger = logging.getLogger("whole_body_compute.local.shadow_ledger")

_THOUGHT_BLOCK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<thought>.*?</thought>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<\|thought\|>.*?<\|/thought\|>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<\|think\|>.*?<\|/think\|>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<\|channel\|?>thought.*?<\|?channel\|?>", re.IGNORECASE | re.DOTALL),
)

_UNCLOSED_THOUGHT_RE = re.compile(
    r"(?:<thought>|<think>|<\|thought\|>|<\|think\|>|<\|channel\|?>thought).*$",
    re.IGNORECASE | re.DOTALL,
)

_STRAY_THOUGHT_TAG_RE = re.compile(
    r"</?(?:thought|think)>|<\|/?(?:thought|think)\|>|<\|?channel\|?>",
    re.IGNORECASE,
)

_OUTER_FENCE_RE = re.compile(
    r"^\s*```(?:[A-Za-z0-9_+-]+)?\s*\n?(.*?)\n?```\s*$",
    re.DOTALL,
)


def strip_llm_fences_and_thoughts(text: str) -> str:
    """Strip LLM thinking tags (`<thought>`, `<|thought|>`) and outer markdown code fences."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = text
    for pattern in _THOUGHT_BLOCK_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = _UNCLOSED_THOUGHT_RE.sub("", cleaned)
    cleaned = _STRAY_THOUGHT_TAG_RE.sub("", cleaned).strip()

    fence_match = _OUTER_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _chmod_0600(path: Path) -> None:
    """Enforce owner-only read/write permissions (0o600) best-effort."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def is_external_models_drive_mounted() -> bool:
    """Return True if the external `/Volumes/Local Models` drive is mounted and not simulated unplugged."""
    if wbc_bool_env("WBC_SIMULATE_UNPLUGGED"):
        return False
    return Path("/Volumes/Local Models").exists()


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile from a pre-sorted list of floats."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return round(float(sorted_vals[0]), 2)
    rank = (pct / 100.0) * (n - 1)
    lo = int(rank)
    hi = min(lo + 1, n - 1)
    frac = rank - lo
    val = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    return round(val, 2)


def _resolve_telemetry_paths(
    shadow_log_path: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve JSONL shadow log and atomic telemetry ledger paths safely."""
    env_shadow = wbc_path_env("WBC_ROUTER_SHADOW_LOG")
    env_ledger = wbc_path_env("WBC_ROUTER_TELEMETRY_LEDGER")

    if shadow_log_path is not None:
        resolved_shadow = Path(shadow_log_path).expanduser()
        shadow_overridden = True
    elif env_shadow is not None:
        resolved_shadow = env_shadow
        shadow_overridden = True
    else:
        resolved_shadow = (
            Path.home() / ".whole_body_compute" / "telemetry" / "specialist_router_shadow.jsonl"
        )
        shadow_overridden = False

    if env_ledger is not None:
        resolved_ledger = env_ledger
    elif shadow_overridden:
        resolved_ledger = resolved_shadow.parent / "router_telemetry_ledger.json"
    else:
        resolved_ledger = Path.home() / ".whole_body_compute" / "router_telemetry_ledger.json"

    return resolved_shadow, resolved_ledger


def _is_inside_live_wbc_dir(path: Path) -> bool:
    """Return True if `path` resolves inside the user's live `~/.whole_body_compute` directory."""
    live_root = (Path.home() / ".whole_body_compute").resolve(strict=False)
    try:
        resolved = path.expanduser().resolve(strict=False)
        return resolved.is_relative_to(live_root)
    except (OSError, ValueError):
        return False


def is_shadow_target_safe_for_test(shadow_log_path: Path | None = None) -> bool:
    """
    Return True if shadow logging is safe under pytest (i.e. both resolved shadow log
    and ledger paths live outside `~/.whole_body_compute`).
    """
    try:
        resolved_shadow, resolved_ledger = _resolve_telemetry_paths(shadow_log_path)
    except (OSError, RuntimeError, ValueError):
        return False
    return not (
        _is_inside_live_wbc_dir(resolved_shadow)
        or _is_inside_live_wbc_dir(resolved_ledger)
    )


_INFRA_STATUS_CODES: frozenset[int] = frozenset({401, 403, 502, 503})
PROMOTION_GATE_V2_MIN_COUNT = 20
PROMOTION_GATE_V2_WINDOW = 20
PROMOTION_GATE_V2_MAX_BOUNCE_RATE = 0.05
_STRICT_AGREEMENT_TASKS: frozenset[str] = frozenset(
    {
        "tool_single_file_diff",
        "single_file_edit_offload",
        "tool_qa_log_triage",
    }
)
QUARANTINED_LEGACY_EDIT_TASKS: frozenset[str] = frozenset(
    {
        "tool_single_file_diff",
        "single_file_edit_offload",
        "local_edit_test_promotion",
    }
)


def _parse_epoch_ts(val: Any) -> float:
    """Parse an epoch timestamp from float/int seconds or ISO-8601 string; returns 0.0 on invalid."""
    if val is None or isinstance(val, bool):
        return 0.0
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) and fval > 0.0 else 0.0
    s = str(val).strip()
    if not s:
        return 0.0
    try:
        fval = float(s)
        return fval if math.isfinite(fval) and fval > 0.0 else 0.0
    except ValueError:
        pass
    try:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def get_telemetry_epoch_ts(ledger: dict[str, Any] | None = None) -> float:
    """Resolve active telemetry epoch cutoff (`WBC_TELEMETRY_EPOCH_TS` env overrides ledger metadata)."""
    env_raw = wbc_str_env("WBC_TELEMETRY_EPOCH_TS")
    if env_raw:
        env_ts = _parse_epoch_ts(env_raw)
        if env_ts > 0.0:
            return env_ts
    if isinstance(ledger, dict):
        return _parse_epoch_ts(ledger.get("telemetry_epoch_ts"))
    return 0.0


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return int(val) if isinstance(val, bool) else default
        fval = float(val)
        return int(fval) if math.isfinite(fval) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_int_checked(val: Any, default: int = 0) -> tuple[int, bool]:
    try:
        if val is None:
            return default, True
        if isinstance(val, bool):
            return default, False
        fval = float(val)
        if not math.isfinite(fval):
            return default, False
        return int(fval), True
    except (TypeError, ValueError, OverflowError):
        return default, False


def _safe_float(val: Any, default: float = 0.0) -> tuple[float, bool]:
    try:
        if val is None:
            return default, math.isfinite(default)
        if isinstance(val, bool):
            return default, False
        fval = float(val)
        if not math.isfinite(fval):
            return default, False
        return fval, True
    except (TypeError, ValueError, OverflowError):
        return default, False


def evaluate_promotion_gate_v2(
    entry: dict[str, Any],
    *,
    task_type: str,
    sla_ms: float | None = None,
    require_positive_tokens: bool = False,
) -> dict[str, Any]:
    """Evaluate Promotion Gate v2 thresholds on a shadow ledger task rollup entry (fail-closed on NaN/corrupt fields).

    When a full rolling window (`recent_window_count >= PROMOTION_GATE_V2_MIN_COUNT`) is present,
    promotion eligibility is evaluated against the rolling window so tasks recover after fixes
    and demote promptly on regressions while preserving all-time lifetime counters.
    """
    data = entry if isinstance(entry, dict) else {}
    count = _safe_int(data.get("count", 0), 0)
    recent_window_count = _safe_int(data.get("recent_window_count", 0), 0)
    use_recent = recent_window_count >= PROMOTION_GATE_V2_MIN_COUNT

    agr_raw = data.get("recent_agreement_rate") if use_recent else data.get("agreement_rate", 0.0)
    bnc_raw = data.get("recent_bounce_rate") if use_recent else data.get("bounce_rate", 0.0)
    p95_raw = (
        data.get("recent_p95_ms")
        if (use_recent and "recent_p95_ms" in data)
        else data.get("p95_ms", 0.0)
    )
    tok_raw = (
        data.get("recent_net_tokens_saved")
        if (use_recent and "recent_net_tokens_saved" in data)
        else data.get("net_tokens_saved_total", 0)
    )
    dt_raw = (
        data.get("recent_mean_net_time_saved_s")
        if (use_recent and "recent_mean_net_time_saved_s" in data)
        else data.get("mean_net_time_saved_s", 0.0)
    )

    agreement_rate, agr_ok = _safe_float(agr_raw, 0.0)
    bounce_rate, bnc_ok = _safe_float(bnc_raw, 1.0)
    p95_ms, p95_ok = _safe_float(p95_raw, float("inf"))
    resolved_sla_ms, sla_num_ok = _safe_float(
        sla_ms if sla_ms is not None else data.get("sla_ms", 0.0),
        0.0,
    )
    net_tokens_saved_total, tok_ok = _safe_int_checked(tok_raw, 0)
    mean_net_time_saved_s, dt_ok = _safe_float(dt_raw, 0.0)
    metrics_finite = agr_ok and bnc_ok and p95_ok and sla_num_ok and tok_ok and dt_ok

    min_agreement = 0.98 if str(task_type) in _STRICT_AGREEMENT_TASKS else 0.95
    sla_ok = bool(p95_ok and ((p95_ms <= resolved_sla_ms) if resolved_sla_ms > 0 else True))
    positive_net_tokens = net_tokens_saved_total > 0
    zero_bounce_net_savings = bool(
        metrics_finite
        and bounce_rate <= PROMOTION_GATE_V2_MAX_BOUNCE_RATE
        and positive_net_tokens
        and mean_net_time_saved_s > 0.0
    )

    failed_reasons: list[str] = []
    if bool(data.get("quarantined_pre_epoch")) and recent_window_count < PROMOTION_GATE_V2_MIN_COUNT:
        failed_reasons.append(
            f"post_epoch_count:{recent_window_count}<{PROMOTION_GATE_V2_MIN_COUNT}"
        )
    if not metrics_finite:
        failed_reasons.append("non_finite_or_corrupt_metrics")
    if count < PROMOTION_GATE_V2_MIN_COUNT:
        failed_reasons.append(f"count:{count}<{PROMOTION_GATE_V2_MIN_COUNT}")
    if not agr_ok or agreement_rate < min_agreement:
        failed_reasons.append(f"agreement_rate:{agreement_rate}<{min_agreement}")
    if not bnc_ok or bounce_rate > PROMOTION_GATE_V2_MAX_BOUNCE_RATE:
        failed_reasons.append(
            f"bounce_rate:{bounce_rate}>{PROMOTION_GATE_V2_MAX_BOUNCE_RATE}"
        )
    if not sla_ok:
        failed_reasons.append(f"p95_ms:{p95_ms}>{resolved_sla_ms}")
    if not dt_ok or mean_net_time_saved_s <= 0.0:
        failed_reasons.append(f"mean_net_time_saved_s:{mean_net_time_saved_s}<=0")
    if require_positive_tokens and not positive_net_tokens:
        failed_reasons.append(f"net_tokens_saved_total:{net_tokens_saved_total}<=0")

    promotion_eligible = len(failed_reasons) == 0
    return {
        "promotion_eligible": promotion_eligible,
        "positive_net_tokens": positive_net_tokens,
        "zero_bounce_net_savings": zero_bounce_net_savings,
        "count": count,
        "agreement_rate": agreement_rate,
        "min_agreement": min_agreement,
        "bounce_rate": bounce_rate,
        "p95_ms": p95_ms,
        "sla_ms": resolved_sla_ms,
        "sla_ok": sla_ok,
        "net_tokens_saved_total": net_tokens_saved_total,
        "mean_net_time_saved_s": mean_net_time_saved_s,
        "failed_reasons": failed_reasons,
    }


def load_shadow_ledger(
    shadow_log_path: Path | None = None,
    *,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Load `router_telemetry_ledger.json` safely; returns `{}` on missing or invalid JSON."""
    if ledger_path is not None:
        resolved_ledger = Path(ledger_path).expanduser()
    else:
        resolved_ledger = _resolve_telemetry_paths(shadow_log_path)[1]
        if os.environ.get("PYTEST_CURRENT_TEST") and _is_inside_live_wbc_dir(
            resolved_ledger
        ):
            return {}
    if not resolved_ledger.is_file():
        return {}
    try:
        loaded = json.loads(resolved_ledger.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def get_task_promotion_status(
    task_type: str,
    *,
    require_positive_tokens: bool = True,
    shadow_log_path: Path | None = None,
    ledger_path: Path | None = None,
    endpoint_tier: str | None = None,
) -> dict[str, Any]:
    """Return Promotion Gate v2 status for `task_type` (optionally scoped to `endpoint_tier`)."""
    ledger = load_shadow_ledger(shadow_log_path, ledger_path=ledger_path)
    tasks = ledger.get("tasks")
    entry = tasks.get(str(task_type)) if isinstance(tasks, dict) else {}
    if not isinstance(entry, dict):
        entry = {}
    if endpoint_tier:
        tiers = entry.get("endpoint_tiers")
        entry = tiers.get(str(endpoint_tier)) if isinstance(tiers, dict) else {}
        if not isinstance(entry, dict):
            entry = {}
    status = evaluate_promotion_gate_v2(
        entry,
        task_type=str(task_type),
        require_positive_tokens=require_positive_tokens,
    )
    epoch_ts = get_telemetry_epoch_ts(ledger)
    if epoch_ts > 0.0 and str(task_type) in QUARANTINED_LEGACY_EDIT_TASKS:
        last_eval_ts = _parse_epoch_ts(entry.get("last_eval_at"))
        if last_eval_ts > 0.0 and last_eval_ts < epoch_ts:
            status["promotion_eligible"] = False
            status["quarantined_pre_epoch"] = True
            status["telemetry_epoch_ts"] = epoch_ts
            reasons = list(status.get("failed_reasons") or [])
            if "pre_epoch_quarantined" not in reasons:
                reasons.append("pre_epoch_quarantined")
            status["failed_reasons"] = reasons
    if endpoint_tier:
        status["endpoint_tier"] = str(endpoint_tier)
    return status


def quarantine_pre_epoch_shadow_telemetry(
    *,
    epoch_ts: float | None = None,
    ledger_path: Path | None = None,
    shadow_log_path: Path | None = None,
    dot_db_path: Path | None = None,
    target_tasks: tuple[str, ...] = (
        "tool_single_file_diff",
        "single_file_edit_offload",
        "local_edit_test_promotion",
    ),
) -> dict[str, Any]:
    """
    Non-destructively quarantine pre-epoch legacy edit shadow telemetry.

    - Stores `telemetry_epoch_ts` in `router_telemetry_ledger.json` and resets rolling windows
      + `promotion_eligible=False` on `target_tasks` while preserving all lifetime audit counters.
    - Marks pre-epoch `local_edit_test_promotion` / `single_file_edit_offload` rows in
      `dot_memory.db` (`shadow_evaluations`) with `quarantined = 1` without deleting any rows.
    """
    now_dt = datetime.datetime.now(datetime.timezone.utc)
    now_iso = now_dt.isoformat()
    eff_epoch = float(epoch_ts) if (epoch_ts is not None and float(epoch_ts) > 0.0) else now_dt.timestamp()

    if ledger_path is not None:
        resolved_ledger = Path(ledger_path).expanduser()
    else:
        resolved_ledger = _resolve_telemetry_paths(shadow_log_path)[1]

    if os.environ.get("PYTEST_CURRENT_TEST") and _is_inside_live_wbc_dir(resolved_ledger):
        return {
            "telemetry_epoch_ts": eff_epoch,
            "quarantined_tasks": [],
            "dot_memory_rows_quarantined": 0,
            "skipped_live_in_pytest": True,
        }

    quarantined_tasks: list[str] = []
    if resolved_ledger.parent.exists() or ledger_path is not None:
        resolved_ledger.parent.mkdir(parents=True, exist_ok=True)
        lock_path = resolved_ledger.with_name(f"{resolved_ledger.name}.lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            _chmod_0600(lock_path)
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                ledger: dict[str, Any] = {
                    "version": 2,
                    "updated_at": now_iso,
                    "total_shadow_evals": 0,
                    "tasks": {},
                }
                if resolved_ledger.is_file():
                    try:
                        loaded = json.loads(resolved_ledger.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            ledger = loaded
                    except (OSError, json.JSONDecodeError, ValueError):
                        pass

                ledger["telemetry_epoch_ts"] = eff_epoch
                ledger["telemetry_epoch_iso"] = datetime.datetime.fromtimestamp(
                    eff_epoch, tz=datetime.timezone.utc
                ).isoformat()
                tasks = ledger.get("tasks")
                if not isinstance(tasks, dict):
                    tasks = {}
                    ledger["tasks"] = tasks

                def _quarantine_entry(ent: dict[str, Any]) -> None:
                    ent["quarantined_pre_epoch"] = True
                    ent["quarantined_at"] = now_iso
                    ent["quarantined_legacy_count"] = int(ent.get("count", 0) or 0)
                    ent["recent_window_count"] = 0
                    ent["agreed_recent"] = []
                    ent["bounced_recent"] = []
                    ent["net_tokens_recent"] = []
                    ent["delta_t_recent"] = []
                    ent["recent_agreement_rate"] = 0.0
                    ent["recent_bounce_rate"] = 0.0
                    ent["recent_net_tokens_saved"] = 0
                    ent["recent_mean_net_time_saved_s"] = 0.0
                    ent["promotion_eligible"] = False

                for tname in target_tasks:
                    entry = tasks.get(tname)
                    if not isinstance(entry, dict):
                        continue
                    last_ts = _parse_epoch_ts(entry.get("last_eval_at"))
                    if last_ts == 0.0 or last_ts < eff_epoch:
                        _quarantine_entry(entry)
                        tiers = entry.get("endpoint_tiers")
                        if isinstance(tiers, dict):
                            for t_ent in tiers.values():
                                if isinstance(t_ent, dict):
                                    t_last = _parse_epoch_ts(t_ent.get("last_eval_at"))
                                    if t_last == 0.0 or t_last < eff_epoch:
                                        _quarantine_entry(t_ent)
                        quarantined_tasks.append(tname)

                ledger["updated_at"] = now_iso
                tmp_fd, tmp_path = tempfile.mkstemp(
                    dir=str(resolved_ledger.parent),
                    prefix=f".{resolved_ledger.name}.",
                    suffix=".tmp",
                )
                try:
                    _chmod_0600(Path(tmp_path))
                    with os.fdopen(tmp_fd, "w", encoding="utf-8") as tmp_fh:
                        json.dump(ledger, tmp_fh, indent=2, sort_keys=False)
                        tmp_fh.write("\n")
                    os.replace(tmp_path, resolved_ledger)
                    _chmod_0600(resolved_ledger)
                except Exception:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    rows_quarantined = 0
    resolved_dot = (
        Path(dot_db_path).expanduser()
        if dot_db_path is not None
        else (Path.home() / ".whole_body_compute" / "dot_memory.db")
    )
    if (
        resolved_dot.is_file()
        and not (os.environ.get("PYTEST_CURRENT_TEST") and _is_inside_live_wbc_dir(resolved_dot))
    ):
        conn = connect_sqlite(resolved_dot, busy_timeout_ms=5000)
        try:
            cur = conn.cursor()
            tbl = cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='shadow_evaluations'"
            ).fetchone()
            if tbl is not None:
                cols = {row[1] for row in cur.execute("PRAGMA table_info(shadow_evaluations)").fetchall()}
                if "quarantined" not in cols:
                    cur.execute(
                        "ALTER TABLE shadow_evaluations ADD COLUMN quarantined INTEGER NOT NULL DEFAULT 0"
                    )
                cur.execute(
                    "UPDATE shadow_evaluations SET quarantined = 1 "
                    "WHERE gate_id IN ('local_edit_test_promotion', 'single_file_edit_offload') "
                    "AND created_at < ? AND quarantined = 0",
                    (eff_epoch,),
                )
                rows_quarantined = int(cur.rowcount or 0)
                conn.commit()
        finally:
            conn.close()

    return {
        "telemetry_epoch_ts": eff_epoch,
        "quarantined_tasks": quarantined_tasks,
        "dot_memory_rows_quarantined": rows_quarantined,
    }


def is_task_promotion_eligible(
    task_type: str,
    *,
    require_positive_tokens: bool = True,
    shadow_log_path: Path | None = None,
    ledger_path: Path | None = None,
    endpoint_tier: str | None = None,
) -> bool:
    """Return True if `task_type` satisfies Promotion Gate v2 in the shadow ledger."""
    status = get_task_promotion_status(
        task_type,
        require_positive_tokens=require_positive_tokens,
        shadow_log_path=shadow_log_path,
        ledger_path=ledger_path,
        endpoint_tier=endpoint_tier,
    )
    return bool(status.get("promotion_eligible", False))


def resolve_endpoint_tier(
    engine: str = "",
    model: str = "",
    endpoint_tier: str | None = None,
) -> str | None:
    """Normalize endpoint tier (`mlx_9379` | `gemma_9380` | `inferssd_8080`) for isolation."""
    if endpoint_tier and str(endpoint_tier).strip():
        return str(endpoint_tier).strip()
    combined = f"{engine} {model}".lower()
    if "inferssd_8080" in combined or "8080" in combined or "inferssd" in combined or "qwen3.8" in combined or "qwen4" in combined:
        return "inferssd_8080"
    if "gemma_9380" in combined or "9380" in combined or "gemma4" in combined or "specialist_router" in combined:
        return "gemma_9380"
    if "mlx_9379" in combined or "9379" in combined or "body-coder-mlx" in combined:
        return "mlx_9379"
    return None
_INFRA_EXC_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "CloseError",
        "TimeoutException",
        "TransportError",
        "NetworkError",
    }
)


def is_infra_error(
    status_code: int | None = None,
    exc: BaseException | None = None,
) -> bool:
    """
    Return True if an HTTP status code or exception reflects infrastructure/transport failure
    (HTTP 401/403/502/503, connection refused, socket closed, or timeout before TTFB)
    rather than a local model quality/guardrail failure.
    """
    if status_code is not None:
        try:
            if int(status_code) in _INFRA_STATUS_CODES:
                return True
        except (TypeError, ValueError):
            pass

    if exc is None:
        return False

    if isinstance(exc, urllib.error.HTTPError):
        return getattr(exc, "code", None) in _INFRA_STATUS_CODES

    resp = getattr(exc, "response", None)
    if resp is not None:
        resp_code = getattr(resp, "status_code", None)
        if resp_code is not None:
            try:
                if int(resp_code) in _INFRA_STATUS_CODES:
                    return True
            except (TypeError, ValueError):
                pass

    if isinstance(
        exc,
        (
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            ConnectionError,
            OSError,
            http.client.HTTPException,
        ),
    ):
        return True

    return type(exc).__name__ in _INFRA_EXC_CLASS_NAMES


def _update_rollup_entry(
    entry: dict[str, Any],
    *,
    task_type: str,
    engine: str,
    model: str,
    lat_rounded: float,
    sla_val: float,
    valid_guardrail: bool,
    resolved_agreed: bool,
    resolved_bounced: bool,
    resolved_infra_skip: bool,
    tokens_est: int,
    net_tokens_saved: int,
    delta_t_net: float | None,
    unplugged_ready: bool,
    now_iso: str,
) -> dict[str, Any]:
    """Update a single rollup entry (task-wide or endpoint-tier-scoped) atomically."""
    count = int(entry.get("count", 0) or 0)
    valid_count = int(entry.get("valid_count", 0) or 0)
    agreed_count = int(
        entry.get("agreed_count", valid_count)
        if "agreed_count" not in entry
        else (entry.get("agreed_count", 0) or 0)
    )
    bounce_count = int(entry.get("bounce_count", 0) or 0)
    infra_error_count = int(entry.get("infra_error_count", 0) or 0)

    recent_raw = entry.get("latencies_ms_recent")
    recent: list[float] = (
        [
            float(x)
            for x in recent_raw
            if isinstance(x, (int, float))
            and not isinstance(x, bool)
            and math.isfinite(float(x))
        ]
        if isinstance(recent_raw, list)
        else []
    )
    agreed_recent_raw = entry.get("agreed_recent")
    agreed_recent: list[int] = (
        [1 if x else 0 for x in agreed_recent_raw]
        if isinstance(agreed_recent_raw, list)
        else []
    )
    bounced_recent_raw = entry.get("bounced_recent")
    bounced_recent: list[int] = (
        [1 if x else 0 for x in bounced_recent_raw]
        if isinstance(bounced_recent_raw, list)
        else []
    )
    net_tokens_recent_raw = entry.get("net_tokens_recent")
    net_tokens_recent: list[int] = (
        [_safe_int(x, 0) for x in net_tokens_recent_raw]
        if isinstance(net_tokens_recent_raw, list)
        else []
    )
    delta_t_recent_raw = entry.get("delta_t_recent")
    delta_t_recent: list[float | None] = (
        [
            (
                float(x)
                if (
                    isinstance(x, (int, float))
                    and not isinstance(x, bool)
                    and math.isfinite(float(x))
                )
                else None
            )
            for x in delta_t_recent_raw
        ]
        if isinstance(delta_t_recent_raw, list)
        else []
    )

    engines = entry.get("engines")
    engines_map: dict[str, int] = (
        {str(k): int(v or 0) for k, v in engines.items()}
        if isinstance(engines, dict)
        else {}
    )
    models = entry.get("models")
    models_map: dict[str, int] = (
        {str(k): int(v or 0) for k, v in models.items()}
        if isinstance(models, dict)
        else {}
    )

    tokens_total = int(entry.get("tokens_saved_est_total", 0) or 0)
    net_tokens_total = int(entry.get("net_tokens_saved_total", 0) or 0)
    net_time_sum_s = float(entry.get("net_time_saved_sum_s", 0.0) or 0.0)
    net_time_count = int(entry.get("net_time_saved_count", 0) or 0)

    if resolved_infra_skip:
        infra_error_count += 1
    else:
        count += 1
        if valid_guardrail:
            valid_count += 1
        if resolved_agreed:
            agreed_count += 1
        if resolved_bounced:
            bounce_count += 1
        if not isinstance(lat_rounded, bool) and math.isfinite(float(lat_rounded)):
            recent.append(float(lat_rounded))
            recent = recent[-100:]
        agreed_recent.append(1 if resolved_agreed else 0)
        agreed_recent = agreed_recent[-PROMOTION_GATE_V2_WINDOW:]
        bounced_recent.append(1 if resolved_bounced else 0)
        bounced_recent = bounced_recent[-PROMOTION_GATE_V2_WINDOW:]
        net_tokens_recent.append(int(net_tokens_saved))
        net_tokens_recent = net_tokens_recent[-PROMOTION_GATE_V2_WINDOW:]
        engines_map[str(engine)] = int(engines_map.get(str(engine), 0) or 0) + 1
        models_map[str(model)] = int(models_map.get(str(model), 0) or 0) + 1
        tokens_total += tokens_est
        net_tokens_total += net_tokens_saved
        if (
            delta_t_net is not None
            and not isinstance(delta_t_net, bool)
            and math.isfinite(float(delta_t_net))
        ):
            net_time_sum_s += float(delta_t_net)
            net_time_count += 1
            delta_t_recent.append(float(delta_t_net))
        else:
            delta_t_recent.append(None)
        delta_t_recent = delta_t_recent[-PROMOTION_GATE_V2_WINDOW:]

    pass_rate = round(valid_count / count, 4) if count > 0 else 0.0
    agreement_rate = round(agreed_count / count, 4) if count > 0 else 0.0
    bounce_rate = round(bounce_count / count, 4) if count > 0 else 0.0

    sorted_lat = sorted(recent)
    p50_ms = _percentile(sorted_lat, 50.0)
    p95_ms = _percentile(sorted_lat, 95.0)
    within_sla_rate = (
        round(sum(1 for x in recent if x <= sla_val) / len(recent), 4)
        if recent
        else 0.0
    )
    mean_net_time_saved_s = (
        round(net_time_sum_s / net_time_count, 4) if net_time_count > 0 else 0.0
    )
    recent_window_count = min(
        len(agreed_recent), len(bounced_recent), len(net_tokens_recent)
    )
    recent_agreement_rate = (
        round(sum(agreed_recent[-recent_window_count:]) / recent_window_count, 4)
        if recent_window_count > 0
        else agreement_rate
    )
    recent_bounce_rate = (
        round(sum(bounced_recent[-recent_window_count:]) / recent_window_count, 4)
        if recent_window_count > 0
        else bounce_rate
    )
    recent_lat_slice = sorted(recent[-PROMOTION_GATE_V2_WINDOW:])
    recent_p95_ms = _percentile(recent_lat_slice, 95.0) if recent_lat_slice else p95_ms
    recent_net_tokens_saved = (
        sum(net_tokens_recent[-recent_window_count:])
        if recent_window_count > 0
        else net_tokens_total
    )
    finite_delta_t_recent = [
        float(x)
        for x in delta_t_recent
        if x is not None
        and isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(float(x))
    ]
    recent_mean_net_time_saved_s = (
        round(sum(finite_delta_t_recent) / len(finite_delta_t_recent), 4)
        if finite_delta_t_recent
        else mean_net_time_saved_s
    )
    winning_engine = (
        max(engines_map.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if engines_map
        else ""
    )

    quarantined_pre_epoch = bool(entry.get("quarantined_pre_epoch", False))
    gate_v2 = evaluate_promotion_gate_v2(
        {
            "count": count,
            "agreement_rate": agreement_rate,
            "bounce_rate": bounce_rate,
            "p95_ms": p95_ms,
            "sla_ms": sla_val,
            "net_tokens_saved_total": net_tokens_total,
            "mean_net_time_saved_s": mean_net_time_saved_s,
            "recent_window_count": recent_window_count,
            "recent_agreement_rate": recent_agreement_rate,
            "recent_bounce_rate": recent_bounce_rate,
            "recent_p95_ms": recent_p95_ms,
            "recent_net_tokens_saved": recent_net_tokens_saved,
            "recent_mean_net_time_saved_s": recent_mean_net_time_saved_s,
            "quarantined_pre_epoch": quarantined_pre_epoch,
        },
        task_type=str(task_type),
        sla_ms=sla_val,
        require_positive_tokens=False,
    )
    out_entry = {
        "count": count,
        "valid_count": valid_count,
        "agreed_count": agreed_count,
        "bounce_count": bounce_count,
        "infra_error_count": infra_error_count,
        "guardrail_pass_rate": pass_rate,
        "agreement_rate": agreement_rate,
        "bounce_rate": bounce_rate,
        "recent_window_count": recent_window_count,
        "recent_agreement_rate": recent_agreement_rate,
        "recent_bounce_rate": recent_bounce_rate,
        "recent_p95_ms": recent_p95_ms,
        "recent_net_tokens_saved": recent_net_tokens_saved,
        "recent_mean_net_time_saved_s": recent_mean_net_time_saved_s,
        "agreed_recent": agreed_recent,
        "bounced_recent": bounced_recent,
        "net_tokens_recent": net_tokens_recent,
        "delta_t_recent": delta_t_recent,
        "latencies_ms_recent": recent,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "sla_ms": sla_val,
        "within_sla_rate": within_sla_rate,
        "tokens_saved_est_total": tokens_total,
        "net_tokens_saved_total": net_tokens_total,
        "net_time_saved_sum_s": round(net_time_sum_s, 6),
        "net_time_saved_count": net_time_count,
        "mean_net_time_saved_s": mean_net_time_saved_s,
        "engines": engines_map,
        "models": models_map,
        "winning_engine": winning_engine,
        "unplugged_ready": bool(unplugged_ready),
        "promotion_eligible": bool(gate_v2["promotion_eligible"]),
        "last_eval_at": now_iso,
    }
    if quarantined_pre_epoch:
        out_entry["quarantined_pre_epoch"] = True
        if "quarantined_at" in entry:
            out_entry["quarantined_at"] = entry["quarantined_at"]
        if "quarantined_legacy_count" in entry:
            out_entry["quarantined_legacy_count"] = entry["quarantined_legacy_count"]
    return out_entry


def record_shadow_eval(
    task_type: str,
    engine: str,
    model: str,
    latency_ms: float,
    valid_guardrail: bool,
    *,
    baseline_used: str = "shadow",
    tokens_saved_est: int = 0,
    unplugged_ready: bool = True,
    sla_ms: float = 2000.0,
    extra: dict[str, Any] | None = None,
    shadow_log_path: Path | None = None,
    agreed: bool | None = None,
    bounced: bool = False,
    raw_tool_tokens: int | None = None,
    local_digest_tokens: int | None = None,
    cloud_counterfactual_s: float | None = None,
    retry_penalty_s: float | None = None,
    shadow_only: bool = False,
    infra_skip: bool = False,
    outcome: str | None = None,
    endpoint_tier: str | None = None,
) -> dict[str, Any]:
    """
    Best-effort append to `specialist_router_shadow.jsonl` and atomic rollup update to
    `router_telemetry_ledger.json` under an `fcntl.flock` lock. Never raises on I/O errors.
    """
    if os.environ.get("PYTEST_CURRENT_TEST") and not is_shadow_target_safe_for_test(
        shadow_log_path
    ):
        return {}

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    lat_rounded = round(float(latency_ms), 2)
    sla_val = round(float(sla_ms), 2)
    tokens_est = int(tokens_saved_est or 0)
    extra_dict = extra if isinstance(extra, dict) else {}

    resolved_infra_skip = bool(
        infra_skip or outcome in ("infra_error", "infra_skip", "skipped_no_toolchain")
    )
    resolved_bounced = False if resolved_infra_skip else bool(bounced)
    if agreed is not None:
        resolved_agreed = bool(agreed)
    elif "agreed" in extra_dict and extra_dict["agreed"] is not None:
        resolved_agreed = bool(extra_dict["agreed"])
    else:
        resolved_agreed = bool(valid_guardrail) and not resolved_bounced

    if outcome:
        resolved_outcome = str(outcome)
    elif resolved_infra_skip:
        resolved_outcome = "infra_error"
    elif resolved_bounced:
        resolved_outcome = "bounced"
    elif valid_guardrail and resolved_agreed:
        resolved_outcome = "pass"
    else:
        resolved_outcome = "fail"

    if resolved_infra_skip or shadow_only:
        net_tokens_saved = 0
    elif resolved_bounced:
        digest_tok = int(local_digest_tokens if local_digest_tokens is not None else tokens_est)
        net_tokens_saved = -max(0, digest_tok)
    elif resolved_agreed:
        if raw_tool_tokens is not None or local_digest_tokens is not None:
            net_tokens_saved = int(raw_tool_tokens or 0) - int(local_digest_tokens or 0)
        else:
            net_tokens_saved = tokens_est
    else:
        net_tokens_saved = 0

    delta_t_net: float | None = None
    if not resolved_infra_skip and cloud_counterfactual_s is not None:
        retry_pen = float(retry_penalty_s or 0.0) if resolved_bounced else 0.0
        delta_t_net = round(
            float(cloud_counterfactual_s) - (float(latency_ms) / 1000.0) - retry_pen,
            6,
        )

    explicit_run_id = str(extra_dict.get("run_id") or "").strip()
    resolved_run_id = explicit_run_id or (
        f"lrun_{uuid.uuid4().hex[:12]}" if not extra_dict.get("_run_emitted") else ""
    )
    resolved_tier = resolve_endpoint_tier(
        str(engine),
        str(model),
        endpoint_tier if endpoint_tier is not None else extra_dict.get("endpoint_tier"),
    )

    record: dict[str, Any] = {
        "timestamp": now_iso,
        "task_type": str(task_type),
        "engine": str(engine),
        "model": str(model),
        "latency_ms": lat_rounded,
        "valid_guardrail": bool(valid_guardrail),
        "baseline_used": str(baseline_used),
        "tokens_saved_est": tokens_est,
        "outcome": resolved_outcome,
        "infra_skip": resolved_infra_skip,
        "agreed": resolved_agreed,
        "bounced": resolved_bounced,
        "shadow_only": bool(shadow_only),
        "net_tokens_saved": net_tokens_saved,
    }
    if resolved_tier:
        record["endpoint_tier"] = resolved_tier
    if resolved_run_id:
        record["run_id"] = resolved_run_id
    if raw_tool_tokens is not None:
        record["raw_tool_tokens"] = int(raw_tool_tokens)
    if local_digest_tokens is not None:
        record["local_digest_tokens"] = int(local_digest_tokens)
    if cloud_counterfactual_s is not None:
        record["cloud_counterfactual_s"] = round(float(cloud_counterfactual_s), 6)
    if retry_penalty_s is not None:
        record["retry_penalty_s"] = round(float(retry_penalty_s), 6)
    if delta_t_net is not None:
        record["delta_t_net"] = delta_t_net

    for k, v in extra_dict.items():
        if k not in record and k != "_run_emitted":
            record[k] = v

    try:
        resolved_shadow, resolved_ledger = _resolve_telemetry_paths(shadow_log_path)
        resolved_shadow.parent.mkdir(parents=True, exist_ok=True)
        resolved_ledger.parent.mkdir(parents=True, exist_ok=True)

        lock_path = resolved_ledger.with_name(f"{resolved_ledger.name}.lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            _chmod_0600(lock_path)
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                with open(resolved_shadow, "a", encoding="utf-8") as log_fh:
                    _chmod_0600(resolved_shadow)
                    log_fh.write(json.dumps(record) + "\n")

                ledger: dict[str, Any] = {
                    "version": 2,
                    "updated_at": now_iso,
                    "total_shadow_evals": 0,
                    "tasks": {},
                }
                if resolved_ledger.is_file():
                    try:
                        loaded = json.loads(resolved_ledger.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            ledger = loaded
                    except (OSError, json.JSONDecodeError, ValueError) as exc:
                        logger.debug("Starting fresh shadow ledger after read error: %s", exc)

                tasks = ledger.get("tasks")
                if not isinstance(tasks, dict):
                    tasks = {}
                    ledger["tasks"] = tasks

                entry = tasks.get(str(task_type))
                if not isinstance(entry, dict):
                    entry = {}

                existing_tiers = entry.get("endpoint_tiers")
                tiers_map: dict[str, Any] = (
                    dict(existing_tiers) if isinstance(existing_tiers, dict) else {}
                )

                updated_entry = _update_rollup_entry(
                    entry,
                    task_type=str(task_type),
                    engine=str(engine),
                    model=str(model),
                    lat_rounded=lat_rounded,
                    sla_val=sla_val,
                    valid_guardrail=bool(valid_guardrail),
                    resolved_agreed=resolved_agreed,
                    resolved_bounced=resolved_bounced,
                    resolved_infra_skip=resolved_infra_skip,
                    tokens_est=tokens_est,
                    net_tokens_saved=net_tokens_saved,
                    delta_t_net=delta_t_net,
                    unplugged_ready=bool(unplugged_ready),
                    now_iso=now_iso,
                )
                if resolved_tier:
                    tier_entry = tiers_map.get(resolved_tier)
                    if not isinstance(tier_entry, dict):
                        tier_entry = {}
                    tiers_map[resolved_tier] = _update_rollup_entry(
                        tier_entry,
                        task_type=str(task_type),
                        engine=str(engine),
                        model=str(model),
                        lat_rounded=lat_rounded,
                        sla_val=sla_val,
                        valid_guardrail=bool(valid_guardrail),
                        resolved_agreed=resolved_agreed,
                        resolved_bounced=resolved_bounced,
                        resolved_infra_skip=resolved_infra_skip,
                        tokens_est=tokens_est,
                        net_tokens_saved=net_tokens_saved,
                        delta_t_net=delta_t_net,
                        unplugged_ready=bool(unplugged_ready),
                        now_iso=now_iso,
                    )
                if tiers_map:
                    updated_entry["endpoint_tiers"] = tiers_map
                tasks[str(task_type)] = updated_entry

                ledger["version"] = 2
                ledger["updated_at"] = now_iso
                ledger["total_shadow_evals"] = sum(
                    int(t.get("count", 0) or 0)
                    for t in tasks.values()
                    if isinstance(t, dict)
                )

                tmp_fd, tmp_path = tempfile.mkstemp(
                    dir=str(resolved_ledger.parent),
                    prefix=f".{resolved_ledger.name}.",
                    suffix=".tmp",
                )
                try:
                    _chmod_0600(Path(tmp_path))
                    with os.fdopen(tmp_fd, "w", encoding="utf-8") as tmp_fh:
                        json.dump(ledger, tmp_fh, indent=2, sort_keys=False)
                        tmp_fh.write("\n")
                    os.replace(tmp_path, resolved_ledger)
                    _chmod_0600(resolved_ledger)
                except Exception:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except (OSError, ValueError, TypeError) as exc:
        logger.debug("Shadow ledger update skipped: %s", exc)

    if not extra_dict.get("_run_emitted"):
        try:
            from whole_body_compute.local.run_events import (
                record_local_run_end,
                record_local_run_start,
            )

            emitted_id = record_local_run_start(
                role=f"Shadow: {task_type}",
                task_type=str(task_type),
                model=str(model),
                engine=str(engine),
                mode=("live" if baseline_used == "live_metal" else "shadow"),
                run_id=resolved_run_id or None,
            )
            if emitted_id:
                run_status = (
                    "infra_error"
                    if resolved_infra_skip
                    else ("pass" if valid_guardrail else "guardrail_blocked")
                )
                record_local_run_end(
                    emitted_id,
                    status=run_status,
                    latency_ms=latency_ms,
                    valid_guardrail=bool(valid_guardrail),
                    tokens_saved_est=tokens_est,
                    sla_ms=sla_val,
                    detail_ref=extra if isinstance(extra, dict) else None,
                )
        except Exception:  # noqa: BLE001, S110
            pass

    return record
