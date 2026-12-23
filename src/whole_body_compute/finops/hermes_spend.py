"""Read-only multi-profile Hermes Agent (`~/.hermes/**/state.db`) FinOps spend scanner."""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from whole_body_compute.proxy.pricing import (
    is_local_model_slug,
    lookup_proxy_model_pricing,
)

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_LOCAL_PORTS = frozenset({11434, 9379, 8080})
_LOCAL_PROVIDERS = frozenset(
    {"custom", "ollama", "lmstudio", "llamacpp", "vllm", "mlx", "local"}
)
_LOCAL_MODEL_PREFIXES = (
    "qwen",
    "llama",
    "gemma",
    "mlx",
    "local",
    "body-coder",
    "voicefi-",
    "ollama/",
    "deepseek",
    "mistral",
    "phi",
    "custom/",
)


def _is_testing_env() -> bool:
    return os.environ.get("WBC_TESTING") == "1" or bool(
        os.environ.get("PYTEST_CURRENT_TEST")
    )


def _safe_int(val: Any) -> int:
    try:
        return max(0, int(val or 0))
    except (TypeError, ValueError):
        return 0


def _safe_float(val: Any) -> float:
    try:
        return float(val or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _parse_timestamp(val: Any) -> float | None:
    """Parse epoch seconds/ms or ISO-8601 string into UTC epoch seconds."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        ts = float(val)
        return ts / 1000.0 if ts > 1e12 else ts
    raw = str(val).strip()
    if not raw:
        return None
    try:
        ts = float(raw)
        return ts / 1000.0 if ts > 1e12 else ts
    except ValueError:
        pass
    try:
        iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def is_hermes_local_endpoint(
    provider: str | None,
    base_url: str | None,
    model: str | None,
) -> bool:
    """Return True if a Hermes model call ran on local/custom/loopback inference."""
    prov = (provider or "").strip().lower()
    if prov in _LOCAL_PROVIDERS:
        return True

    url = (base_url or "").strip()
    if url:
        low_url = url.lower()
        try:
            parsed = urlparse(url)
            host = (parsed.hostname or "").lower()
            port = parsed.port
            if host in _LOOPBACK_HOSTS or port in _LOCAL_PORTS:
                return True
        except ValueError:
            pass
        if (
            "localhost" in low_url
            or "127.0.0.1" in low_url
            or ":11434" in low_url
            or ":9379" in low_url
            or ":8080" in low_url
        ):
            return True

    mod = (model or "").strip().lower()
    if not mod:
        return False
    if is_local_model_slug(mod):
        return True
    bare = mod.split("/", 1)[-1] if "/" in mod else mod
    return mod.startswith(_LOCAL_MODEL_PREFIXES) or bare.startswith(
        _LOCAL_MODEL_PREFIXES
    )


def discover_hermes_state_dbs(
    hermes_dir: Path | str | None = None,
) -> list[tuple[str, Path]]:
    """Discover `~/.hermes/state.db` and `~/.hermes/profiles/*/state.db`."""
    root: Path | None = None
    if hermes_dir is not None:
        root = Path(hermes_dir).expanduser()
    else:
        env_home = (
            os.environ.get("HERMES_HOME") or os.environ.get("WBC_HERMES_DIR") or ""
        ).strip()
        if env_home:
            root = Path(env_home).expanduser()
        elif _is_testing_env():
            return []
        else:
            root = Path.home() / ".hermes"

    if root.is_symlink():
        return []
    if root.is_file():
        return [("default", root)]

    found: list[tuple[str, Path]] = []
    root_db = root / "state.db"
    if not root_db.is_symlink() and root_db.is_file():
        found.append(("default", root_db))

    profiles_dir = root / "profiles"
    if profiles_dir.is_dir() and not profiles_dir.is_symlink():
        for prof_dir in sorted(profiles_dir.iterdir()):
            if prof_dir.is_symlink() or not prof_dir.is_dir():
                continue
            pdb = prof_dir / "state.db"
            if not pdb.is_symlink() and pdb.is_file():
                found.append((prof_dir.name, pdb))
    return found


def _table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    rows = con.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(r[1]) for r in rows}


def _compute_model_cost(
    *,
    model: str,
    provider: str,
    base_url: str,
    in_tok: int,
    cw_tok: int,
    cr_tok: int,
    out_tok: int,
    reasoning_tok: int,
    actual_cost_usd: float,
    estimated_cost_usd: float,
    cost_status: str,
) -> tuple[bool, float, float, float, float]:
    """Return `(is_local, total_usd, fresh_usd, cache_usd, out_usd)`."""
    if is_hermes_local_endpoint(provider, base_url, model):
        return True, 0.0, 0.0, 0.0, 0.0

    bill_out = out_tok if out_tok > 0 else reasoning_tok
    in_p, cw_p, cr_p, out_p = lookup_proxy_model_pricing(model or provider)
    calc_fresh = (in_tok / 1_000_000.0) * in_p + (cw_tok / 1_000_000.0) * cw_p
    calc_cache = (cr_tok / 1_000_000.0) * cr_p
    calc_out = (bill_out / 1_000_000.0) * out_p
    calc_tot = calc_fresh + calc_cache + calc_out

    status_norm = (cost_status or "").strip().lower()
    use_actual = (
        actual_cost_usd > 0.0 and status_norm in ("exact", "", "actual", "verified")
    ) or (status_norm == "exact" and actual_cost_usd >= 0.0)

    if use_actual:
        tot = actual_cost_usd
        if calc_tot > 0.0:
            scale = tot / calc_tot
            return False, tot, calc_fresh * scale, calc_cache * scale, calc_out * scale
        return False, tot, tot, 0.0, 0.0

    if calc_tot > 0.0:
        return False, calc_tot, calc_fresh, calc_cache, calc_out

    if estimated_cost_usd > 0.0:
        return False, estimated_cost_usd, estimated_cost_usd, 0.0, 0.0

    return False, 0.0, 0.0, 0.0, 0.0


def _infer_model_family(model: str) -> str:
    low = (model or "").strip().lower()
    if "claude" in low or "sonnet" in low or "opus" in low or "haiku" in low:
        return "claude"
    if "grok" in low:
        return "grok"
    if "gemini" in low:
        return "gemini"
    if "gpt" in low or "o3" in low or "o4" in low or "codex" in low:
        return "openai"
    if is_hermes_local_endpoint("", "", low):
        return "local_metal"
    return "other"


def scan_hermes_spend(
    hermes_dir: Path | str | None = None,
    window_seconds: float = 0.0,
    now: float = 0.0,
) -> list[dict[str, Any]]:
    """Scan all Hermes profile `state.db` files read-only and return FinOps thread records."""
    if now <= 0.0:
        now = time.time()
    cutoff = (now - float(window_seconds)) if float(window_seconds) > 0.0 else None

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for prof_name, db_path in discover_hermes_state_dbs(hermes_dir):
        con: sqlite3.Connection | None = None
        try:
            db_uri = f"{db_path.resolve().as_uri()}?mode=ro"
            con = sqlite3.connect(db_uri, uri=True, timeout=0.5)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA busy_timeout = 500")
            tables = {
                str(r[0])
                for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "sessions" not in tables:
                continue

            scols = _table_columns(con, "sessions")
            if "id" not in scols:
                continue

            sess_sel = [
                c
                for c in (
                    "id",
                    "started_at",
                    "ended_at",
                    "last_activity_at",
                    "title",
                    "cwd",
                    "profile_name",
                    "tool_call_count",
                    "api_call_count",
                    "actual_cost_usd",
                    "estimated_cost_usd",
                    "cost_status",
                    "billing_mode",
                    "model",
                    "billing_provider",
                    "billing_base_url",
                    "input_tokens",
                    "cache_read_tokens",
                    "cache_write_tokens",
                    "output_tokens",
                    "reasoning_tokens",
                )
                if c in scols
            ]
            srows = con.execute(
                f"SELECT {', '.join(sess_sel)} FROM sessions"
            ).fetchall()

            smu_by_sid: dict[str, list[sqlite3.Row]] = {}
            if "session_model_usage" in tables:
                ucols = _table_columns(con, "session_model_usage")
                if "session_id" in ucols and "model" in ucols:
                    smu_sel = [
                        c
                        for c in (
                            "session_id",
                            "model",
                            "billing_provider",
                            "billing_base_url",
                            "billing_mode",
                            "api_call_count",
                            "input_tokens",
                            "cache_read_tokens",
                            "cache_write_tokens",
                            "output_tokens",
                            "reasoning_tokens",
                            "actual_cost_usd",
                            "estimated_cost_usd",
                            "cost_status",
                        )
                        if c in ucols
                    ]
                    urows = con.execute(
                        f"SELECT {', '.join(smu_sel)} FROM session_model_usage"
                    ).fetchall()
                    for ur in urows:
                        smu_by_sid.setdefault(str(ur["session_id"]), []).append(ur)

            for sr in srows:
                sdict = dict(sr)
                sid = str(sdict.get("id") or "").strip()
                if not sid:
                    continue

                act_ts = (
                    _parse_timestamp(sdict.get("last_activity_at"))
                    or _parse_timestamp(sdict.get("ended_at"))
                    or _parse_timestamp(sdict.get("started_at"))
                )
                if cutoff is not None and (act_ts is None or act_ts < cutoff):
                    continue

                eff_profile = str(sdict.get("profile_name") or prof_name or "default")
                conv_id = f"hermes:{eff_profile}:{sid}"
                if conv_id in seen_ids:
                    continue

                u_list = smu_by_sid.get(sid) or []
                model_usage: dict[str, dict[str, Any]] = {}
                fresh_in_tot = 0
                cw_tot = 0
                cr_tot = 0
                out_tot = 0
                local_offload_tot = 0
                api_calls_tot = 0
                exact_usd_tot = 0.0
                fresh_usd_tot = 0.0
                cache_usd_tot = 0.0
                out_usd_tot = 0.0

                if u_list:
                    for ur in u_list:
                        ud = dict(ur)
                        mod = str(ud.get("model") or "unknown").strip() or "unknown"
                        prov = str(
                            ud.get("billing_provider")
                            or sdict.get("billing_provider")
                            or ""
                        ).strip()
                        burl = str(
                            ud.get("billing_base_url")
                            or sdict.get("billing_base_url")
                            or ""
                        ).strip()
                        in_t = _safe_int(ud.get("input_tokens"))
                        cw_t = _safe_int(ud.get("cache_write_tokens"))
                        cr_t = _safe_int(ud.get("cache_read_tokens"))
                        out_t = _safe_int(ud.get("output_tokens"))
                        reas_t = _safe_int(ud.get("reasoning_tokens"))
                        calls_t = _safe_int(ud.get("api_call_count")) or (
                            1 if (in_t + cw_t + cr_t + out_t + reas_t) > 0 else 0
                        )
                        is_loc, tot_u, f_u, c_u, o_u = _compute_model_cost(
                            model=mod,
                            provider=prov,
                            base_url=burl,
                            in_tok=in_t,
                            cw_tok=cw_t,
                            cr_tok=cr_t,
                            out_tok=out_t,
                            reasoning_tok=reas_t,
                            actual_cost_usd=_safe_float(ud.get("actual_cost_usd")),
                            estimated_cost_usd=_safe_float(
                                ud.get("estimated_cost_usd")
                            ),
                            cost_status=str(
                                ud.get("cost_status") or sdict.get("cost_status") or ""
                            ),
                        )
                        bill_out_t = out_t if out_t > 0 else reas_t
                        if is_loc:
                            local_offload_tot += in_t + cw_t + cr_t + bill_out_t
                        else:
                            fresh_in_tot += in_t
                            cw_tot += cw_t
                            cr_tot += cr_t
                            out_tot += bill_out_t
                            exact_usd_tot += tot_u
                            fresh_usd_tot += f_u
                            cache_usd_tot += c_u
                            out_usd_tot += o_u
                        api_calls_tot += calls_t

                        mkey = f"{prov}:{mod}" if prov else mod
                        entry = model_usage.setdefault(
                            mkey,
                            {
                                "key": mkey,
                                "label": mod,
                                "billing_provider": prov,
                                "billing_base_url": burl,
                                "is_local": is_loc,
                                "family": _infer_model_family(mod),
                                "turns": 0,
                                "billed_input_tokens": 0,
                                "cache_create_tokens": 0,
                                "cache_read_tokens": 0,
                                "output_tokens": 0,
                                "fresh_input_usd": 0.0,
                                "cache_read_usd": 0.0,
                                "output_usd": 0.0,
                                "spend_usd": 0.0,
                            },
                        )
                        entry["turns"] += calls_t
                        entry["billed_input_tokens"] += in_t
                        entry["cache_create_tokens"] += cw_t
                        entry["cache_read_tokens"] += cr_t
                        entry["output_tokens"] += bill_out_t
                        entry["fresh_input_usd"] += f_u
                        entry["cache_read_usd"] += c_u
                        entry["output_usd"] += o_u
                        entry["spend_usd"] += tot_u
                else:
                    mod = str(sdict.get("model") or "unknown").strip() or "unknown"
                    prov = str(sdict.get("billing_provider") or "").strip()
                    burl = str(sdict.get("billing_base_url") or "").strip()
                    in_t = _safe_int(sdict.get("input_tokens"))
                    cw_t = _safe_int(sdict.get("cache_write_tokens"))
                    cr_t = _safe_int(sdict.get("cache_read_tokens"))
                    out_t = _safe_int(sdict.get("output_tokens"))
                    reas_t = _safe_int(sdict.get("reasoning_tokens"))
                    calls_t = _safe_int(sdict.get("api_call_count"))
                    is_loc, tot_u, f_u, c_u, o_u = _compute_model_cost(
                        model=mod,
                        provider=prov,
                        base_url=burl,
                        in_tok=in_t,
                        cw_tok=cw_t,
                        cr_tok=cr_t,
                        out_tok=out_t,
                        reasoning_tok=reas_t,
                        actual_cost_usd=_safe_float(sdict.get("actual_cost_usd")),
                        estimated_cost_usd=_safe_float(sdict.get("estimated_cost_usd")),
                        cost_status=str(sdict.get("cost_status") or ""),
                    )
                    bill_out_t = out_t if out_t > 0 else reas_t
                    if is_loc:
                        local_offload_tot += in_t + cw_t + cr_t + bill_out_t
                    else:
                        fresh_in_tot += in_t
                        cw_tot += cw_t
                        cr_tot += cr_t
                        out_tot += bill_out_t
                        exact_usd_tot += tot_u
                        fresh_usd_tot += f_u
                        cache_usd_tot += c_u
                        out_usd_tot += o_u
                    api_calls_tot += calls_t
                    if (in_t + cw_t + cr_t + bill_out_t) > 0 or tot_u > 0.0:
                        mkey = f"{prov}:{mod}" if prov else mod
                        model_usage[mkey] = {
                            "key": mkey,
                            "label": mod,
                            "billing_provider": prov,
                            "billing_base_url": burl,
                            "is_local": is_loc,
                            "family": _infer_model_family(mod),
                            "turns": calls_t or 1,
                            "billed_input_tokens": in_t,
                            "cache_create_tokens": cw_t,
                            "cache_read_tokens": cr_t,
                            "output_tokens": bill_out_t,
                            "fresh_input_usd": f_u,
                            "cache_read_usd": c_u,
                            "output_usd": o_u,
                            "spend_usd": tot_u,
                        }

                total_tok = (
                    fresh_in_tot + cw_tot + cr_tot + out_tot + local_offload_tot
                )
                if total_tok == 0 and exact_usd_tot <= 0.0:
                    continue

                seen_ids.add(conv_id)
                tool_calls = _safe_int(sdict.get("tool_call_count"))
                turns = max(api_calls_tot, _safe_int(sdict.get("api_call_count")))
                steps = max(turns, tool_calls + turns)
                cum_in = fresh_in_tot + cw_tot + cr_tot
                primary_model = (
                    max(
                        model_usage.values(),
                        key=lambda mu: (
                            float(mu.get("spend_usd", 0.0)),
                            int(mu.get("turns", 0)),
                        ),
                    )["label"]
                    if model_usage
                    else ""
                )
                cwd = str(sdict.get("cwd") or "").strip()
                title = str(sdict.get("title") or "").strip()

                records.append(
                    {
                        "harness": "hermes",
                        "conv_id": conv_id,
                        "short_id": sid[:8],
                        "profile_name": eff_profile,
                        "session_regime": "marathon" if turns >= 25 else "sprint",
                        "steps": steps,
                        "planner_turns": turns,
                        "truncated_steps": 0,
                        "transcript_bytes": max(0, total_tok * 4),
                        "transcript_kb": round((total_tok * 4) / 1024.0, 1),
                        "bloat_trigger": "none",
                        "top_offender_tool": "hermes_agent",
                        "raw_unbounded_quadratic_tokens": cum_in,
                        "actual_cumulative_input_tokens": cum_in,
                        "fresh_input_tokens": fresh_in_tot,
                        "cache_read_tokens": cr_tot,
                        "output_tokens": out_tot,
                        "wasted_bloat_tokens": 0,
                        "quadratic_post_saturation_tokens": 0,
                        "unfiltered_tool_bloat_tokens": 0,
                        "shell_dump_bloat_tokens": 0,
                        "monster_read_bloat_tokens": 0,
                        "bicameral_local_offload_tokens": local_offload_tot,
                        "bbb_optimized_tokens": cum_in,
                        "bbb_optimized_output_tokens": out_tot,
                        "metered_exact": True,
                        "metered_turns": turns,
                        "model_matched_turns": turns,
                        "metered_billed_input_tokens": fresh_in_tot,
                        "metered_cache_create_tokens": cw_tot,
                        "metered_cache_read_tokens": cr_tot,
                        "metered_output_tokens": out_tot,
                        "exact_api_spend_usd": round(exact_usd_tot, 6),
                        "estimated_spend_usd": round(exact_usd_tot, 6),
                        "conservative_spend_usd": round(exact_usd_tot, 6),
                        "uncached_spend_usd": round(exact_usd_tot, 6),
                        "hal_wbc_spend_usd": round(exact_usd_tot, 6),
                        "hal_saved_usd": 0.0,
                        "conservative_savable_usd": 0.0,
                        "usd_savable": 0.0,
                        "csi": 100.0,
                        "health_tier": "healthy",
                        "primary_model": primary_model,
                        "repo": Path(cwd).name if cwd else "",
                        "_mtime": act_ts or 0.0,
                        "_fresh_input_usd": round(fresh_usd_tot, 4),
                        "_cache_read_usd": round(cache_usd_tot, 4),
                        "_output_usd": round(out_usd_tot, 4),
                        "_local_title": title[:80],
                        "_model_usage": model_usage,
                    }
                )
        except (OSError, sqlite3.Error) as exc:
            logger.debug("Hermes spend scan skipped %s: %s", db_path, exc)
        finally:
            if con is not None:
                try:
                    con.close()
                except sqlite3.Error:
                    pass

    return records
