"""Zero-PII same-machine multi-user fleet rollup for Universal Spend.

Writes an atomic, world-readable (0644) aggregate spend card under
`/Users/Shared/WholeBodyCompute/fleet/<cohort_id>.json` and aggregates sibling
macOS user accounts that share the exact same non-empty `license_fingerprint`.
"""

from __future__ import annotations

import datetime
import getpass
import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_FLEET_DIR = Path("/Users/Shared/WholeBodyCompute/fleet")
DEFAULT_MAX_CARD_AGE_SECONDS = 7 * 86400
_ALLOWED_CARD_FIELDS: tuple[str, ...] = (
    "cohort_id", "account_label", "license_fingerprint", "window",
    "updated_at", "api_equiv_usd", "actual_billed_usd", "tokens", "by_pool_usd",
    "by_agent_usd",
    "savings_direct_realistic_usd", "savings_floor_usd", "savings_direct_ceiling_usd",
    "savings_realistic_usd", "savings_subagent_offload_usd",
)


def _is_testing() -> bool:
    return os.environ.get("WBC_TESTING") == "1"


def _utc_iso_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_age_seconds(updated_at: str) -> float | None:
    raw = str(updated_at or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return max(0.0, (datetime.datetime.now(datetime.timezone.utc) - dt).total_seconds())
    except ValueError:
        return None


def _safe_cohort_filename(cohort_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]", "", str(cohort_id or "").strip())[:32]
    return cleaned or "unknown"


def _resolve_root(fleet_dir: Path | str | None) -> Path | None:
    if fleet_dir is not None:
        return Path(fleet_dir)
    if _is_testing() or sys.platform != "darwin":
        return None
    return DEFAULT_FLEET_DIR


def _extract_lic_fp(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(raw, dict):
        return ""
    fp = str(raw.get("license_fingerprint") or "").strip()
    if not fp and raw.get("license_key"):
        lk = str(raw.get("license_key") or "").strip()
        if lk:
            fp = hashlib.sha256(f"wbc-lic-fp-v1:{lk}".encode()).hexdigest()[:12]
    return re.sub(r"[^a-fA-F0-9]", "", fp).lower()[:16]


def _resolve_identity(
    *, cohort_id: str | None = None, license_fingerprint: str | None = None, config_dir: Path | str | None = None,
) -> tuple[str, str]:
    resolved_cohort = str(cohort_id or "").strip()
    if not resolved_cohort:
        try:
            from whole_body_compute.telemetry.procedural_telemetry import (
                TelemetryConsentManager,
            )

            resolved_cohort = str(TelemetryConsentManager().get_cohort_id() or "").strip()
        except (ImportError, OSError, ValueError, RuntimeError):
            resolved_cohort = ""
    if not resolved_cohort:
        resolved_cohort = hashlib.sha256(getpass.getuser().encode("utf-8")).hexdigest()[:16]

    resolved_fp = str(license_fingerprint or "").strip().lower()
    if not resolved_fp:
        cands: list[Path] = [Path(config_dir) / "license.json"] if config_dir is not None else []
        if config_dir is None and not _is_testing():
            if env_lic := os.environ.get("WBC_LICENSE_PATH"):
                cands.append(Path(env_lic))
            try:
                from whole_body_compute.telemetry.procedural_telemetry import (
                    get_wbc_data_dir,
                )

                cands.append(get_wbc_data_dir() / "license.json")
            except (ImportError, OSError):
                cands.append(Path.home() / ".whole_body_compute" / "license.json")
        for cand in cands:
            if fp := _extract_lic_fp(cand):
                resolved_fp = fp
                break
    return resolved_cohort, resolved_fp


def build_fleet_card(
    *, cohort_id: str, account_label: str, license_fingerprint: str, window: str,
    api_equiv_usd: float, actual_billed_usd: float, tokens: int,
    by_pool_usd: Mapping[str, float] | None = None,
    by_agent_usd: Mapping[str, float] | None = None,
    savings_direct_realistic_usd: float = 0.0,
    savings_floor_usd: float = 0.0,
    savings_direct_ceiling_usd: float = 0.0,
    savings_realistic_usd: float = 0.0,
    savings_subagent_offload_usd: float = 0.0,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Construct a strict zero-PII aggregate fleet card."""
    pools = {
        str(k).strip().lower(): round(max(0.0, float(v or 0.0)), 2)
        for k, v in (by_pool_usd or {}).items() if str(k or "").strip()
    }
    agents = {
        str(k).strip().lower(): round(max(0.0, float(v or 0.0)), 2)
        for k, v in (by_agent_usd or {}).items() if str(k or "").strip()
    }
    return {
        "cohort_id": _safe_cohort_filename(cohort_id),
        "account_label": str(account_label or getpass.getuser()).strip()[:64],
        "license_fingerprint": str(license_fingerprint or "").strip().lower()[:32],
        "window": str(window or "30d").strip().lower(),
        "updated_at": updated_at or _utc_iso_now(),
        "api_equiv_usd": round(max(0.0, float(api_equiv_usd or 0.0)), 2),
        "actual_billed_usd": round(max(0.0, float(actual_billed_usd or 0.0)), 2),
        "tokens": max(0, int(tokens or 0)),
        "by_pool_usd": pools,
        "by_agent_usd": agents,
        "savings_direct_realistic_usd": round(max(0.0, float(savings_direct_realistic_usd or 0.0)), 2),
        "savings_floor_usd": round(max(0.0, float(savings_floor_usd or 0.0)), 2),
        "savings_direct_ceiling_usd": round(max(0.0, float(savings_direct_ceiling_usd or 0.0)), 2),
        "savings_realistic_usd": round(max(0.0, float(savings_realistic_usd or 0.0)), 2),
        "savings_subagent_offload_usd": round(max(0.0, float(savings_subagent_offload_usd or 0.0)), 2),
    }


def write_fleet_card(card: Mapping[str, Any], *, fleet_dir: Path | str | None = None) -> Path | None:
    """Atomically write a zero-PII fleet card with 0644 permissions."""
    root = _resolve_root(fleet_dir)
    if root is None:
        return None
    pools = card.get("by_pool_usd") if isinstance(card.get("by_pool_usd"), Mapping) else {}
    agents = card.get("by_agent_usd") if isinstance(card.get("by_agent_usd"), Mapping) else {}
    safe_card = build_fleet_card(
        cohort_id=str(card.get("cohort_id") or ""), account_label=str(card.get("account_label") or getpass.getuser()),
        license_fingerprint=str(card.get("license_fingerprint") or ""), window=str(card.get("window") or "30d"),
        api_equiv_usd=float(card.get("api_equiv_usd") or 0.0), actual_billed_usd=float(card.get("actual_billed_usd") or 0.0),
        tokens=int(card.get("tokens") or 0), by_pool_usd=pools, by_agent_usd=agents,
        savings_direct_realistic_usd=float(card.get("savings_direct_realistic_usd") or 0.0),
        savings_floor_usd=float(card.get("savings_floor_usd") or 0.0),
        savings_direct_ceiling_usd=float(card.get("savings_direct_ceiling_usd") or 0.0),
        savings_realistic_usd=float(card.get("savings_realistic_usd") or 0.0),
        savings_subagent_offload_usd=float(card.get("savings_subagent_offload_usd") or 0.0),
        updated_at=str(card.get("updated_at") or _utc_iso_now()),
    )
    safe_win = re.sub(r"[^a-zA-Z0-9_\-]", "", safe_card["window"])[:16] or "30d"
    target = root / f"{safe_card['cohort_id']}_{safe_win}.json"
    tmp_path: Path | None = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        try:
            # Ensure multi-login macOS machines let every user write their own card
            # while sticky bit prevents users from overwriting/deleting sibling cards.
            os.chmod(root, 0o1777)
        except OSError:
            pass
        fd, tmp_name = tempfile.mkstemp(prefix=".fleet_", suffix=".tmp", dir=str(root))
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(safe_card, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
        return target
    except (OSError, PermissionError):
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        return None


def read_fleet_siblings(
    *, license_fingerprint: str, current_cohort_id: str, window: str = "30d",
    fleet_dir: Path | str | None = None, max_age_seconds: float | None = DEFAULT_MAX_CARD_AGE_SECONDS,
) -> list[dict[str, Any]]:
    """Read sibling fleet cards matching a non-empty license_fingerprint and window."""
    fp_target = str(license_fingerprint or "").strip().lower()
    root = _resolve_root(fleet_dir)
    if not fp_target or root is None or not root.is_dir():
        return []
    cur_cohort = _safe_cohort_filename(current_cohort_id)
    win_target = str(window or "30d").strip().lower()
    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        entries = sorted(root.glob("*.json"))
    except OSError:
        return []
    for path in entries:
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(raw, dict):
            continue
        card_fp = str(raw.get("license_fingerprint") or "").strip().lower()
        card_win = str(raw.get("window") or "").strip().lower()
        card_cohort = _safe_cohort_filename(str(raw.get("cohort_id") or ""))
        if not card_fp or card_fp != fp_target or card_win != win_target or card_cohort == cur_cohort:
            continue
        if max_age_seconds is not None:
            age = _parse_iso_age_seconds(str(raw.get("updated_at") or ""))
            if age is None or age > max_age_seconds:
                continue
        try:
            pools = raw.get("by_pool_usd") if isinstance(raw.get("by_pool_usd"), Mapping) else {}
            agents = raw.get("by_agent_usd") if isinstance(raw.get("by_agent_usd"), Mapping) else {}
            sanitized = build_fleet_card(
                cohort_id=card_cohort, account_label=str(raw.get("account_label") or ""),
                license_fingerprint=card_fp, window=card_win,
                api_equiv_usd=float(raw.get("api_equiv_usd") or 0.0), actual_billed_usd=float(raw.get("actual_billed_usd") or 0.0),
                tokens=int(raw.get("tokens") or 0), by_pool_usd=pools, by_agent_usd=agents,
                savings_direct_realistic_usd=float(raw.get("savings_direct_realistic_usd") or 0.0),
                savings_floor_usd=float(raw.get("savings_floor_usd") or 0.0),
                savings_direct_ceiling_usd=float(raw.get("savings_direct_ceiling_usd") or 0.0),
                savings_realistic_usd=float(raw.get("savings_realistic_usd") or 0.0),
                savings_subagent_offload_usd=float(raw.get("savings_subagent_offload_usd") or 0.0),
                updated_at=str(raw.get("updated_at") or ""),
            )
        except (TypeError, ValueError):
            continue
        key = (sanitized["cohort_id"], sanitized["account_label"])
        prev = deduped.get(key)
        if prev is None or str(sanitized["updated_at"]) > str(prev["updated_at"]):
            deduped[key] = {k: sanitized[k] for k in _ALLOWED_CARD_FIELDS}
    return sorted(deduped.values(), key=lambda c: (float(c["api_equiv_usd"]), str(c["account_label"])), reverse=True)


def sync_fleet_rollup(
    *, window: str, api_equiv_usd: float, actual_billed_usd: float, tokens: int,
    by_pool_usd: Mapping[str, float] | None = None,
    by_agent_usd: Mapping[str, float] | None = None,
    savings_direct_realistic_usd: float = 0.0,
    savings_floor_usd: float = 0.0,
    savings_direct_ceiling_usd: float = 0.0,
    savings_realistic_usd: float = 0.0,
    savings_subagent_offload_usd: float = 0.0,
    fleet_dir: Path | str | None = None,
    cohort_id: str | None = None, license_fingerprint: str | None = None,
    config_dir: Path | str | None = None, account_label: str | None = None,
) -> dict[str, Any]:
    """Write current user's zero-PII fleet card and return sibling rollup."""
    cur_cohort, cur_fp = _resolve_identity(
        cohort_id=cohort_id, license_fingerprint=license_fingerprint, config_dir=config_dir,
    )
    card = build_fleet_card(
        cohort_id=cur_cohort,
        account_label=account_label or getpass.getuser(),
        license_fingerprint=cur_fp,
        window=window,
        api_equiv_usd=api_equiv_usd,
        actual_billed_usd=actual_billed_usd,
        tokens=tokens,
        by_pool_usd=by_pool_usd,
        by_agent_usd=by_agent_usd,
        savings_direct_realistic_usd=savings_direct_realistic_usd,
        savings_floor_usd=savings_floor_usd,
        savings_direct_ceiling_usd=savings_direct_ceiling_usd,
        savings_realistic_usd=savings_realistic_usd,
        savings_subagent_offload_usd=savings_subagent_offload_usd,
    )
    write_fleet_card(card, fleet_dir=fleet_dir)
    siblings = read_fleet_siblings(
        license_fingerprint=cur_fp, current_cohort_id=cur_cohort, window=window, fleet_dir=fleet_dir,
    )
    siblings_total = sum(float(s.get("api_equiv_usd") or 0.0) for s in siblings)
    sib_sav_direct = sum(float(s.get("savings_direct_realistic_usd") or 0.0) for s in siblings)
    sib_sav_floor = sum(float(s.get("savings_floor_usd") or 0.0) for s in siblings)
    sib_sav_ceiling = sum(float(s.get("savings_direct_ceiling_usd") or 0.0) for s in siblings)
    sib_sav_total = sum(float(s.get("savings_realistic_usd") or 0.0) for s in siblings)
    sib_sav_subagent = sum(float(s.get("savings_subagent_offload_usd") or 0.0) for s in siblings)
    fleet_by_agent: dict[str, float] = dict(card.get("by_agent_usd") or {})
    for sib in siblings:
        for ag_key, ag_val in (sib.get("by_agent_usd") or {}).items():
            fleet_by_agent[ag_key] = round(fleet_by_agent.get(ag_key, 0.0) + max(0.0, float(ag_val or 0.0)), 2)
    return {
        "fleet_siblings": siblings,
        "fleet_current_account_label": card["account_label"],
        "machine_fleet_total_usd": round(max(0.0, float(api_equiv_usd or 0.0)) + siblings_total, 2),
        "machine_fleet_savings_direct_usd": round(card["savings_direct_realistic_usd"] + sib_sav_direct, 2),
        "machine_fleet_savings_floor_usd": round(card["savings_floor_usd"] + sib_sav_floor, 2),
        "machine_fleet_savings_ceiling_usd": round(card["savings_direct_ceiling_usd"] + sib_sav_ceiling, 2),
        "machine_fleet_savings_total_usd": round(card["savings_realistic_usd"] + sib_sav_total, 2),
        "machine_fleet_savings_subagent_offload_usd": round(card["savings_subagent_offload_usd"] + sib_sav_subagent, 2),
        "fleet_by_agent_usd": dict(sorted(fleet_by_agent.items(), key=lambda kv: -kv[1])),
    }
