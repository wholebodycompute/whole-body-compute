"""Empirical Hermes spend-cliff analyzer, compaction tuner, and SOUL.md wirer.

Provides:
1. `analyze_hermes_spend_cliff()`: Strictly read-only (`?mode=ro`) SQLite analysis
   across `~/.hermes/state.db` and `~/.hermes/profiles/*/state.db` that buckets
   sessions by average `cache_read_tokens / api_call_count` into 5 canonical
   buckets (`<35K`, `35K-65K`, `65K-100K`, `100K-150K`, `>150K`), computes an
   empirical compaction threshold recommendation, and flags oversized workspace
   context files (`CLAUDE.md` / `AGENTS.md` > 25 KB).
2. `apply_hermes_compaction_tuning()`: Comment-preserving YAML mutation via
   `ruamel.yaml` round-trip (`0o600` atomic write) configuring Hermes context
   compression.
3. `wire_local_scout_soul()` / `unwire_local_scout_soul()`: Idempotent,
   reversible `<!-- WBC:LOCAL_SCOUT:BEGIN/END -->` instruction block in
   `SOUL.md`.
4. `render_spend_cliff_report()`: Crisp terminal table for CLI output.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

BUCKET_SPECS: tuple[tuple[str, int, int | None], ...] = (
    ("<35K", 0, 35_000),
    ("35K-65K", 35_000, 65_000),
    ("65K-100K", 65_000, 100_000),
    ("100K-150K", 100_000, 150_000),
    (">150K", 150_000, None),
)

CANDIDATE_THRESHOLDS: tuple[int, ...] = (45_000, 65_000, 100_000)
OVERSIZED_CONTEXT_BYTES = 25 * 1024  # 25 KB
CONTEXT_FILENAMES: tuple[str, ...] = ("CLAUDE.md", "AGENTS.md")

LOCAL_SCOUT_SOUL_BEGIN = "<!-- WBC:LOCAL_SCOUT:BEGIN -->"
LOCAL_SCOUT_SOUL_END = "<!-- WBC:LOCAL_SCOUT:END -->"

LOCAL_SCOUT_SOUL_BLOCK = (
    f"{LOCAL_SCOUT_SOUL_BEGIN}\n"
    "## Context Discipline (WBC Local Scout)\n"
    "- Before calling `read_file` on any file larger than 250 lines, run `local_scout` first to inspect structure, symbols, or targeted slices.\n"
    "- Only load bounded line ranges into cloud context after `local_scout` identifies the exact lines needed.\n"
    f"{LOCAL_SCOUT_SOUL_END}"
)

_SOUL_BLOCK_RE = re.compile(
    rf"\n*{re.escape(LOCAL_SCOUT_SOUL_BEGIN)}.*?{re.escape(LOCAL_SCOUT_SOUL_END)}\n*",
    re.DOTALL,
)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _open_readonly_sqlite(db_path: Path, timeout: float = 0.5) -> sqlite3.Connection:
    """Open a SQLite database strictly read-only without blocking Hermes."""
    uri = f"file:{quote(str(db_path))}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=timeout)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only = ON")
    con.execute("PRAGMA busy_timeout = 500")
    return con


def _discover_profile_dirs(
    hermes_home: Path,
    profiles: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Discover `default` and `profiles/<name>` entries under `hermes_home`."""
    if not hermes_home.is_dir() or hermes_home.is_symlink():
        return []

    wanted = {str(p).strip() for p in profiles if str(p).strip()} if profiles is not None else None
    found: list[dict[str, Any]] = []

    root_db = hermes_home / "state.db"
    root_cfg = hermes_home / "config.yaml"
    if (root_db.is_file() or root_cfg.is_file()) and (wanted is None or "default" in wanted):
        found.append(
            {
                "name": "default",
                "profile_dir": hermes_home,
                "state_db": root_db,
                "config_yaml": root_cfg,
            }
        )

    profiles_dir = hermes_home / "profiles"
    if profiles_dir.is_dir() and not profiles_dir.is_symlink():
        for entry in sorted(profiles_dir.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_dir():
                continue
            if wanted is not None and entry.name not in wanted:
                continue
            db = entry / "state.db"
            cfg = entry / "config.yaml"
            if db.is_file() or cfg.is_file():
                found.append(
                    {
                        "name": entry.name,
                        "profile_dir": entry,
                        "state_db": db,
                        "config_yaml": cfg,
                    }
                )
    return found


def _bucket_label_for_avg(avg_cache_read: float) -> str:
    for label, lo, hi in BUCKET_SPECS:
        if avg_cache_read >= lo and (hi is None or avg_cache_read < hi):
            return label
    return BUCKET_SPECS[-1][0]


def _inspect_oversized_context_files(profile_name: str, config_path: Path) -> list[dict[str, Any]]:
    """Inspect `terminal.cwd` in `config.yaml` for `CLAUDE.md` / `AGENTS.md` > 25 KB."""
    if config_path.is_symlink() or not config_path.is_file():
        return []
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, yaml.YAMLError):
        return []
    if not isinstance(loaded, dict):
        return []

    terminal_cfg = loaded.get("terminal")
    if not isinstance(terminal_cfg, dict):
        return []
    raw_cwd = terminal_cfg.get("cwd")
    if not isinstance(raw_cwd, str) or not raw_cwd.strip():
        return []

    cwd_path = Path(raw_cwd.strip()).expanduser()
    if not cwd_path.is_dir():
        return []

    oversized: list[dict[str, Any]] = []
    for fname in CONTEXT_FILENAMES:
        candidate = cwd_path / fname
        if candidate.is_symlink() or not candidate.is_file():
            continue
        try:
            size_bytes = candidate.stat().st_size
        except OSError:
            continue
        if size_bytes > OVERSIZED_CONTEXT_BYTES:
            oversized.append(
                {
                    "profile": profile_name,
                    "path": str(candidate),
                    "filename": fname,
                    "size_bytes": size_bytes,
                    "size_kb": round(size_bytes / 1024.0, 1),
                }
            )
    return oversized


def analyze_hermes_spend_cliff(
    hermes_home: Path | str,
    *,
    profiles: list[str] | None = None,
) -> dict[str, Any]:
    """Analyze Hermes session cache-read spend cliff across `state.db` files.

    Opens every `state.db` strictly read-only (`?mode=ro`), buckets sessions
    with `api_call_count > 0` by `cache_read_tokens / api_call_count` into 5
    buckets (`<35K`, `35K-65K`, `65K-100K`, `100K-150K`, `>150K`), computes the
    empirical `recommended_threshold_tokens`, and inspects `terminal.cwd` for
    oversized `CLAUDE.md` / `AGENTS.md` (>25 KB).
    """
    root = Path(hermes_home).expanduser()
    discovered = _discover_profile_dirs(root, profiles=profiles)

    buckets: dict[str, dict[str, Any]] = {
        label: {
            "sessions": 0,
            "api_calls": 0,
            "cache_read_tokens": 0,
            "estimated_cost_usd": 0.0,
            "pct_cost": 0.0,
        }
        for label, _, _ in BUCKET_SPECS
    }

    session_records: list[tuple[float, int, int, float]] = []  # (avg_cache, api_calls, cache_read, cost)
    per_profile: dict[str, dict[str, Any]] = {}
    oversized_context_files: list[dict[str, Any]] = []

    total_sessions = 0
    total_api_calls = 0
    total_cache_read = 0
    total_cost = 0.0

    for entry in discovered:
        name = str(entry["name"])
        db_path: Path = entry["state_db"]
        cfg_path: Path = entry["config_yaml"]

        oversized_context_files.extend(_inspect_oversized_context_files(name, cfg_path))

        prof_summary: dict[str, Any] = {
            "state_db": str(db_path),
            "sessions": 0,
            "api_calls": 0,
            "cache_read_tokens": 0,
            "estimated_cost_usd": 0.0,
            "avg_cache_read_per_call": 0.0,
            "sessions_above_65k": 0,
            "error": None,
        }

        if db_path.is_symlink():
            prof_summary["error"] = "symlink_rejected"
            per_profile[name] = prof_summary
            continue
        if not db_path.is_file():
            prof_summary["error"] = "missing_db"
            per_profile[name] = prof_summary
            continue

        con: sqlite3.Connection | None = None
        try:
            con = _open_readonly_sqlite(db_path)
            tables = {
                str(r[0])
                for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "sessions" not in tables:
                prof_summary["error"] = "missing_sessions_table"
                per_profile[name] = prof_summary
                continue

            cols = {
                str(r[1])
                for r in con.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "api_call_count" not in cols or "cache_read_tokens" not in cols:
                prof_summary["error"] = "missing_required_columns"
                per_profile[name] = prof_summary
                continue

            select_cols = ["api_call_count", "cache_read_tokens"]
            has_est = "estimated_cost_usd" in cols
            has_act = "actual_cost_usd" in cols
            if has_est:
                select_cols.append("estimated_cost_usd")
            if has_act:
                select_cols.append("actual_cost_usd")

            rows = con.execute(
                f"SELECT {', '.join(select_cols)} FROM sessions WHERE api_call_count > 0"
            ).fetchall()

            for row in rows:
                api_calls = _safe_int(row["api_call_count"])
                if api_calls <= 0:
                    continue
                cache_read = max(0, _safe_int(row["cache_read_tokens"]))
                act_cost = _safe_float(row["actual_cost_usd"], 0.0) if has_act else 0.0
                est_cost = _safe_float(row["estimated_cost_usd"], 0.0) if has_est else 0.0
                cost = act_cost if act_cost > 0.0 else est_cost
                cost = max(0.0, cost)

                avg_cache = cache_read / float(api_calls)
                label = _bucket_label_for_avg(avg_cache)

                b = buckets[label]
                b["sessions"] += 1
                b["api_calls"] += api_calls
                b["cache_read_tokens"] += cache_read
                b["estimated_cost_usd"] += cost

                session_records.append((avg_cache, api_calls, cache_read, cost))

                prof_summary["sessions"] += 1
                prof_summary["api_calls"] += api_calls
                prof_summary["cache_read_tokens"] += cache_read
                prof_summary["estimated_cost_usd"] += cost
                if avg_cache >= 65_000:
                    prof_summary["sessions_above_65k"] += 1

                total_sessions += 1
                total_api_calls += api_calls
                total_cache_read += cache_read
                total_cost += cost
        except (sqlite3.Error, OSError) as exc:
            prof_summary["error"] = str(exc)
        finally:
            if con is not None:
                try:
                    con.close()
                except sqlite3.Error:
                    pass

        if prof_summary["api_calls"] > 0:
            prof_summary["avg_cache_read_per_call"] = round(
                prof_summary["cache_read_tokens"] / float(prof_summary["api_calls"]), 1
            )
        prof_summary["estimated_cost_usd"] = round(prof_summary["estimated_cost_usd"], 4)
        per_profile[name] = prof_summary

    # Finalize bucket percentages and rounding
    for b in buckets.values():
        b["pct_cost"] = round((b["estimated_cost_usd"] / total_cost) * 100.0, 2) if total_cost > 0 else 0.0
        b["estimated_cost_usd"] = round(b["estimated_cost_usd"], 4)

    # Compute empirical recommended_threshold_tokens
    recommended: int | None = None
    any_above_65k = any(avg >= 65_000 for avg, _, _, _ in session_records)
    if any_above_65k and total_cost > 0:
        for boundary in CANDIDATE_THRESHOLDS:
            above_cost = sum(c for avg, _, _, c in session_records if avg >= boundary)
            below_cost = sum(c for avg, _, _, c in session_records if avg < boundary)
            pct_above = (above_cost / total_cost) * 100.0
            pct_below = (below_cost / total_cost) * 100.0
            if pct_above >= 60.0 and pct_below <= 25.0:
                recommended = boundary
                break
        if recommended is None:
            above_65k_cost = sum(c for avg, _, _, c in session_records if avg >= 65_000)
            if (above_65k_cost / total_cost) * 100.0 >= 50.0:
                recommended = 65_000

    above_recommended: dict[str, Any] | None = None
    if recommended is not None:
        above_recs = [r for r in session_records if r[0] >= recommended]
        above_cost = sum(r[3] for r in above_recs)
        above_recommended = {
            "threshold_tokens": recommended,
            "sessions": len(above_recs),
            "api_calls": sum(r[1] for r in above_recs),
            "cache_read_tokens": sum(r[2] for r in above_recs),
            "estimated_cost_usd": round(above_cost, 4),
            "pct_cost": round((above_cost / total_cost) * 100.0, 2) if total_cost > 0 else 0.0,
        }

    return {
        "hermes_home": str(root),
        "totals": {
            "profiles_scanned": len(discovered),
            "sessions": total_sessions,
            "api_calls": total_api_calls,
            "cache_read_tokens": total_cache_read,
            "estimated_cost_usd": round(total_cost, 4),
        },
        "buckets": buckets,
        "above_recommended": above_recommended,
        "recommended_threshold_tokens": recommended,
        "per_profile": per_profile,
        "oversized_context_files": oversized_context_files,
    }


def apply_hermes_compaction_tuning(
    config_path: Path,
    *,
    threshold_tokens: int = 65_000,
    protect_last_n: int = 12,
    min_tail_user_messages: int = 2,
    disable_codex_autoraise: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply comment-preserving Hermes compaction tuning to `config.yaml`."""
    from whole_body_compute.integrations.hermes_connect import (
        _load_yaml_roundtrip,
        _write_yaml_atomic,
    )

    cfg_path = Path(config_path)
    if cfg_path.is_symlink():
        return {
            "config_path": str(cfg_path),
            "status": "error",
            "changed": False,
            "dry_run": dry_run,
            "error": f"Refusing to modify symlinked config file: {cfg_path}",
            "changes": {},
        }
    if not cfg_path.is_file():
        return {
            "config_path": str(cfg_path),
            "status": "error",
            "changed": False,
            "dry_run": dry_run,
            "error": f"Config file not found: {cfg_path}",
            "changes": {},
        }

    try:
        loaded, rt_yaml = _load_yaml_roundtrip(cfg_path)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        return {
            "config_path": str(cfg_path),
            "status": "error",
            "changed": False,
            "dry_run": dry_run,
            "error": f"Failed to parse YAML: {exc}",
            "changes": {},
        }

    if loaded is None:
        data: Any = {}
        rt_yaml = None
    elif isinstance(loaded, dict):
        data = loaded
    else:
        return {
            "config_path": str(cfg_path),
            "status": "error",
            "changed": False,
            "dry_run": dry_run,
            "error": f"Expected YAML mapping, got {type(loaded).__name__}",
            "changes": {},
        }

    comp_cfg = data.get("compression")
    if comp_cfg is None or not isinstance(comp_cfg, dict):
        comp_cfg = {}
        data["compression"] = comp_cfg

    if int(threshold_tokens) <= 0:
        raise ValueError(f"threshold_tokens must be positive, got {threshold_tokens!r}")

    desired: dict[str, Any] = {
        "enabled": True,
        "threshold_tokens": int(threshold_tokens),
        "protect_last_n": int(protect_last_n),
        "min_tail_user_messages": int(min_tail_user_messages),
    }
    if disable_codex_autoraise:
        desired["codex_gpt55_autoraise"] = False

    changes: dict[str, dict[str, Any]] = {}
    for key, new_val in desired.items():
        old_val = comp_cfg.get(key)
        if old_val != new_val or type(old_val) is not type(new_val):
            changes[key] = {"old": old_val, "new": new_val}
            comp_cfg[key] = new_val

    if not changes:
        return {
            "config_path": str(cfg_path),
            "status": "verified",
            "changed": False,
            "dry_run": dry_run,
            "changes": {},
            "compression": dict(desired),
        }

    if dry_run:
        return {
            "config_path": str(cfg_path),
            "status": "would_update",
            "changed": True,
            "dry_run": True,
            "changes": changes,
            "compression": dict(desired),
        }

    try:
        _write_yaml_atomic(cfg_path, data, rt_yaml=rt_yaml)
    except OSError as exc:
        return {
            "config_path": str(cfg_path),
            "status": "error",
            "changed": False,
            "dry_run": False,
            "error": f"Failed to write config: {exc}",
            "changes": changes,
        }

    return {
        "config_path": str(cfg_path),
        "status": "updated",
        "changed": True,
        "dry_run": False,
        "changes": changes,
        "compression": dict(desired),
    }


def wire_local_scout_soul(soul_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Idempotently append the reversible WBC `local_scout` block to `SOUL.md`."""
    from whole_body_compute.integrations.hermes_connect import _write_text_atomic_0600

    path = Path(soul_path)
    if path.is_symlink():
        return {
            "soul_path": str(path),
            "status": "error",
            "changed": False,
            "dry_run": dry_run,
            "error": f"Refusing to modify symlinked SOUL.md: {path}",
        }

    existed = path.is_file()
    try:
        existing = path.read_text(encoding="utf-8") if existed else ""
    except (OSError, UnicodeDecodeError) as exc:
        return {
            "soul_path": str(path),
            "status": "error",
            "changed": False,
            "dry_run": dry_run,
            "error": f"Failed to read SOUL.md: {exc}",
        }

    if LOCAL_SCOUT_SOUL_BEGIN in existing and LOCAL_SCOUT_SOUL_END in existing:
        if LOCAL_SCOUT_SOUL_BLOCK in existing:
            return {
                "soul_path": str(path),
                "status": "verified",
                "changed": False,
                "dry_run": dry_run,
            }
        # Replace outdated block in-place
        updated = re.sub(
            rf"{re.escape(LOCAL_SCOUT_SOUL_BEGIN)}.*?{re.escape(LOCAL_SCOUT_SOUL_END)}",
            LOCAL_SCOUT_SOUL_BLOCK,
            existing,
            count=1,
            flags=re.DOTALL,
        )
    else:
        stripped = existing.rstrip()
        if stripped:
            updated = f"{stripped}\n\n{LOCAL_SCOUT_SOUL_BLOCK}\n"
        else:
            updated = f"{LOCAL_SCOUT_SOUL_BLOCK}\n"

    if dry_run:
        return {
            "soul_path": str(path),
            "status": "would_update" if existed else "would_create",
            "changed": True,
            "dry_run": True,
        }

    try:
        _write_text_atomic_0600(path, updated)
    except OSError as exc:
        return {
            "soul_path": str(path),
            "status": "error",
            "changed": False,
            "dry_run": False,
            "error": f"Failed to write SOUL.md: {exc}",
        }

    return {
        "soul_path": str(path),
        "status": "updated" if existed else "created",
        "changed": True,
        "dry_run": False,
    }


def unwire_local_scout_soul(soul_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Cleanly remove the reversible WBC `local_scout` block from `SOUL.md`."""
    from whole_body_compute.integrations.hermes_connect import _write_text_atomic_0600

    path = Path(soul_path)
    if path.is_symlink():
        return {
            "soul_path": str(path),
            "status": "error",
            "changed": False,
            "dry_run": dry_run,
            "error": f"Refusing to modify symlinked SOUL.md: {path}",
        }
    if not path.is_file():
        return {
            "soul_path": str(path),
            "status": "not_found",
            "changed": False,
            "dry_run": dry_run,
        }

    try:
        existing = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {
            "soul_path": str(path),
            "status": "error",
            "changed": False,
            "dry_run": dry_run,
            "error": f"Failed to read SOUL.md: {exc}",
        }

    if LOCAL_SCOUT_SOUL_BEGIN not in existing or LOCAL_SCOUT_SOUL_END not in existing:
        return {
            "soul_path": str(path),
            "status": "unchanged",
            "changed": False,
            "dry_run": dry_run,
        }

    cleaned = _SOUL_BLOCK_RE.sub("\n\n", existing).strip()
    cleaned = f"{cleaned}\n" if cleaned else ""

    if dry_run:
        return {
            "soul_path": str(path),
            "status": "would_unwire",
            "changed": True,
            "dry_run": True,
        }

    try:
        _write_text_atomic_0600(path, cleaned)
    except OSError as exc:
        return {
            "soul_path": str(path),
            "status": "error",
            "changed": False,
            "dry_run": False,
            "error": f"Failed to write SOUL.md: {exc}",
        }

    return {
        "soul_path": str(path),
        "status": "unwired",
        "changed": True,
        "dry_run": False,
    }


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def render_spend_cliff_report(analysis: dict[str, Any]) -> str:
    """Render a crisp terminal table for `analyze_hermes_spend_cliff()`."""
    totals = analysis.get("totals") or {}
    buckets = analysis.get("buckets") or {}
    rec = analysis.get("recommended_threshold_tokens")
    above = analysis.get("above_recommended")
    oversized = analysis.get("oversized_context_files") or []

    lines: list[str] = [
        "Hermes Spend-Cliff Analysis (avg cache_read_tokens / api_call)",
        "-" * 74,
        f"{'Bucket':<12} {'Sessions':>8} {'API Calls':>10} {'Cache Read':>12} {'Est. Cost':>11} {'% Cost':>8}",
        "-" * 74,
    ]
    for label, _, _ in BUCKET_SPECS:
        b = buckets.get(label) or {}
        sess = int(b.get("sessions", 0))
        calls = int(b.get("api_calls", 0))
        cache_tok = int(b.get("cache_read_tokens", 0))
        cost = float(b.get("estimated_cost_usd", 0.0))
        pct = float(b.get("pct_cost", 0.0))
        lines.append(
            f"{label:<12} {sess:>8d} {calls:>10d} {_fmt_tokens(cache_tok):>12} "
            f"${cost:>10.2f} {pct:>7.1f}%"
        )

    lines.append("-" * 74)
    total_cost = float(totals.get("estimated_cost_usd", 0.0))
    total_pct_str = "100.0%" if total_cost > 0 else "0.0%"
    lines.append(
        f"{'TOTAL':<12} {int(totals.get('sessions', 0)):>8d} "
        f"{int(totals.get('api_calls', 0)):>10d} "
        f"{_fmt_tokens(int(totals.get('cache_read_tokens', 0))):>12} "
        f"${total_cost:>10.2f} {total_pct_str:>8}"
    )

    if rec is not None:
        above_pct = float((above or {}).get("pct_cost", 0.0))
        above_sess = int((above or {}).get("sessions", 0))
        lines.append(
            f"\nRecommendation: Set compression.threshold_tokens = {rec:,} "
            f"({above_sess} sessions >= {rec:,} drive {above_pct:.1f}% of spend)"
        )
    else:
        lines.append("\nRecommendation: No spend cliff detected (no sessions >= 65,000 driving >=50% spend)")

    if oversized:
        lines.append("\nOversized Context Files (>25 KB):")
        for item in oversized:
            lines.append(
                f"  - [{item.get('profile')}] {item.get('path')} ({item.get('size_kb')} KB)"
            )

    return "\n".join(lines)
