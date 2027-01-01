"""Transcript inspection, canonical file-slice target normalization, and time-saved math."""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .constants import (
    _DOCKER_PREFIX_RE,
    _SLICE_LINE_SUFFIX_RE,
    _SLICE_SYMBOL_SUFFIX_RE,
    _WBC_ROOT_RESOLVED,
)
from .detection import _get_cached_home_paths

_TRANSCRIPT_INSPECT_CACHE_MAX = 8192
_TRANSCRIPT_INSPECT_LOCK = threading.Lock()
_TRANSCRIPT_INSPECT_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_TRANSCRIPT_TURNS_CACHE: OrderedDict[tuple[str, int, int], int] = OrderedDict()


def _resolve_agy_brain_dir() -> Path:
    env_dir = (os.environ.get("AGY_BRAIN_DIR") or os.environ.get("ANTIGRAVITY_BRAIN_DIR") or "").strip()
    if env_dir:
        return Path(os.path.expanduser(env_dir))
    return Path.home() / ".gemini" / "antigravity" / "brain"


def _inspect_session_transcript(
    session_id: str,
    bot_name: str = "antigravity",
) -> dict[str, Any] | None:
    """
    Inspect an Antigravity session's `transcript.jsonl` (when present on disk) to extract:
      - `user_turns`: count of USER_INPUT entries (>= 1)
      - `turn_ctx_tokens`: per-turn context depth list (input_tokens + cache_read_tokens)
      - `latest_ctx_tokens`: most recent observed context depth (or file_size // 4 estimate)
      - `cache_ratio`: observed cache_read / (input + cache_read) ratio, or None
      - `input_tokens_sum`: total uncached input_tokens observed
      - `cache_read_tokens_sum`: total cache_read_tokens observed
    """
    if bot_name not in ("antigravity", "", "cli"):
        return None
    sid = str(session_id or "").strip()
    if not sid or sid in ("default-session", "cli-standalone", "local", "default", "global"):
        return None
    t_file = _resolve_agy_brain_dir() / sid / ".system_generated" / "logs" / "transcript.jsonl"
    try:
        st = t_file.stat()
    except OSError:
        return None
    cache_key = (str(t_file), st.st_mtime_ns, st.st_size)
    with _TRANSCRIPT_INSPECT_LOCK:
        cached = _TRANSCRIPT_INSPECT_CACHE.get(cache_key)
        if cached is not None:
            _TRANSCRIPT_INSPECT_CACHE.move_to_end(cache_key)
            return {**cached, "turn_ctx_tokens": list(cached["turn_ctx_tokens"])}
    try:
        txt = t_file.read_text(encoding="utf-8", errors="replace")
        user_turns = 0
        turn_ctx_tokens: list[int] = []
        in_sum = 0
        cache_sum = 0
        latest_ctx = 0
        for raw_ln in txt.splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            if '"USER_INPUT"' in s:
                user_turns += 1
            if "PLANNER_RESPONSE" not in s:
                continue
            try:
                obj = json.loads(s)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(obj, dict) and obj.get("type") == "PLANNER_RESPONSE":
                in_tok = max(0, int(obj.get("input_tokens") or 0))
                cache_tok = max(0, int(obj.get("cache_read_tokens") or 0))
                tot_tok = in_tok + cache_tok
                if tot_tok > 0:
                    in_sum += in_tok
                    cache_sum += cache_tok
                    latest_ctx = tot_tok
                    turn_ctx_tokens.append(tot_tok)
        if latest_ctx <= 0 and st.st_size > 0:
            latest_ctx = max(2_500, min(120_000, st.st_size // 4))
        tot_api = in_sum + cache_sum
        cache_ratio = (cache_sum / tot_api) if tot_api > 0 else None
        result = {
            "user_turns": max(1, user_turns) if user_turns > 0 else (len(turn_ctx_tokens) or 1),
            "turn_ctx_tokens": turn_ctx_tokens,
            "latest_ctx_tokens": latest_ctx,
            "cache_ratio": cache_ratio,
            "input_tokens_sum": in_sum,
            "cache_read_tokens_sum": cache_sum,
        }
        with _TRANSCRIPT_INSPECT_LOCK:
            _TRANSCRIPT_INSPECT_CACHE[cache_key] = result
            _TRANSCRIPT_INSPECT_CACHE.move_to_end(cache_key)
            while len(_TRANSCRIPT_INSPECT_CACHE) > _TRANSCRIPT_INSPECT_CACHE_MAX:
                _TRANSCRIPT_INSPECT_CACHE.popitem(last=False)
        return {**result, "turn_ctx_tokens": list(turn_ctx_tokens)}
    except Exception:  # noqa: BLE001
        return None


def _count_transcript_user_turns(session_id: str, bot_name: str = "antigravity") -> int | None:
    """
    If `session_id` corresponds to an Antigravity conversation directory on disk,
    count the actual `USER_INPUT` turns in `transcript.jsonl`. Never cross-contaminates non-AGY bots.
    """
    if bot_name != "antigravity":
        return None
    if not session_id or session_id in ("default-session", "cli-standalone", "local"):
        return None
    t_file = _resolve_agy_brain_dir() / session_id / ".system_generated" / "logs" / "transcript.jsonl"
    try:
        st = t_file.stat()
    except OSError:
        return None
    cache_key = (str(t_file), st.st_mtime_ns, st.st_size)
    with _TRANSCRIPT_INSPECT_LOCK:
        cached = _TRANSCRIPT_TURNS_CACHE.get(cache_key)
        if cached is not None:
            _TRANSCRIPT_TURNS_CACHE.move_to_end(cache_key)
            return cached
    try:
        txt = t_file.read_text(encoding="utf-8", errors="replace")
        cnt = txt.count('"USER_INPUT"')
        res = max(1, cnt) if cnt > 0 else 1
        with _TRANSCRIPT_INSPECT_LOCK:
            _TRANSCRIPT_TURNS_CACHE[cache_key] = res
            _TRANSCRIPT_TURNS_CACHE.move_to_end(cache_key)
            while len(_TRANSCRIPT_TURNS_CACHE) > _TRANSCRIPT_INSPECT_CACHE_MAX:
                _TRANSCRIPT_TURNS_CACHE.popitem(last=False)
        return res
    except Exception:  # noqa: BLE001
        return None


def _normalize_target_label(target: str) -> str:
    """
    Normalize a shield target into a CWD-independent repo-relative file path, app handle, or shell command
    without mangling multi-argument CLI commands via `Path(...).name` or leaking `/` / `$HOME`-relative variants.
    """
    raw = str(target or "").strip()
    if not raw:
        return "unknown"
    if raw.startswith("foveal:") or raw.endswith(":actuate"):
        return raw[:140]

    # Preserve shell commands containing spaces/flags that are not filesystem paths on disk
    if " " in raw and not raw.startswith(("/", "./", "../", "~/")):
        try:
            if not Path(raw).exists():
                return raw[:140]
        except Exception:  # noqa: BLE001
            return raw[:140]

    if "/" in raw or "\\" in raw:
        norm = raw.replace("\\", "/")
        home_resolved, home_norm, projects_root = _get_cached_home_paths()
        # Repair historical slash-stripped paths created when CWD was `/` or `$HOME`
        if home_norm and norm.startswith(home_norm + "/"):
            raw = "/" + norm
            norm = raw
        elif norm.startswith("Projects/") and len(norm.split("/")) >= 3:
            raw = str(home_resolved / norm)
            norm = raw.replace("\\", "/")

        if not norm.startswith(("/", "~")):
            while norm.startswith("./"):
                norm = norm[2:]
            return (norm or raw)[:140]
        try:
            p = Path(os.path.expanduser(raw)).resolve()
            try:
                rel_wbc = p.relative_to(_WBC_ROOT_RESOLVED)
                return str(rel_wbc).replace("\\", "/")[:140]
            except ValueError:
                pass
            try:
                rel_proj = p.relative_to(projects_root)
                if len(rel_proj.parts) >= 2:
                    return str(rel_proj).replace("\\", "/")[:140]
            except ValueError:
                pass
            return (p.name or raw)[:140]
        except Exception:  # noqa: BLE001
            return (Path(norm).name or raw)[:140]

    return raw[:140]


def _strip_single_slice_suffix(item: str) -> str | None:
    """
    Strip trailing `:10-50` or `:Symbol` from a single file-like target while preserving
    `docker://container:/path` prefixes. Returns None for non-file targets.
    """
    part = str(item or "").strip()
    if not part:
        return None
    if " " in part and not part.startswith(("/", "./", "../", "~/", "docker://")):
        return None
    docker_prefix = ""
    m_doc = _DOCKER_PREFIX_RE.match(part)
    if m_doc:
        docker_prefix = m_doc.group(1)
        body = m_doc.group(2)
    else:
        if "://" in part:
            return None
        body = part

    base = _SLICE_LINE_SUFFIX_RE.sub("", body)
    if base == body:
        base = _SLICE_SYMBOL_SUFFIX_RE.sub("", body)

    if not docker_prefix and "/" not in base and "\\" not in base and "." not in base:
        return None
    if not base:
        return None
    return f"{docker_prefix}{base}"


def _extract_canonical_file_targets(tgt_name: str) -> list[str]:
    """
    Split comma-separated slice lists (`"src/a.py:10-50,src/b.py:Symbol"`) and strip
    trailing `:10-50` or `:Symbol` suffixes from file paths (preserving `docker://container:/path`
    prefixes) while keeping non-file targets unchanged.
    """
    raw = str(tgt_name or "").strip()
    if not raw:
        return []
    if "," in raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) > 1:
            stripped_parts: list[str] = []
            for idx, part in enumerate(parts):
                canon = _strip_single_slice_suffix(part)
                if canon is None or (
                    idx == len(parts) - 1
                    and stripped_parts
                    and len(raw) >= 118
                    and part.endswith(".")
                ):
                    # Legacy mcp_batch_slice targets were truncated at 120 chars, which can
                    # chop the trailing path fragment (e.g. "...,docs" or "...grok_audit.").
                    # Preserve valid preceding paths rather than aborting the split or leaking a fake key.
                    if idx == len(parts) - 1 and stripped_parts and len(raw) >= 118:
                        continue
                    stripped_parts = []
                    break
                if canon not in stripped_parts:
                    stripped_parts.append(canon)
            if stripped_parts:
                return stripped_parts
    single = _strip_single_slice_suffix(raw)
    if single is not None:
        return [single]
    return [raw]


def _matches_project_filter(target: str, session_id: str, project_filter: str) -> bool:
    """Return True if a ledger row's target or session_id matches the project/workspace filter."""
    raw_proj = str(project_filter or "").strip()
    if not raw_proj:
        return True

    tgt_raw = str(target or "").strip()
    tgt_norm = _normalize_target_label(tgt_raw)
    sess_low = str(session_id or "").strip().lower()
    tgt_raw_low = tgt_raw.replace("\\", "/").lower()
    tgt_norm_low = tgt_norm.replace("\\", "/").lower()

    is_path_like = ("/" in raw_proj) or ("\\" in raw_proj) or raw_proj in (".", "..") or raw_proj.startswith("~")
    if not is_path_like:
        needle = raw_proj.lower()
        return (needle in tgt_raw_low) or (needle in tgt_norm_low) or (needle in sess_low)

    _, _, projects_root = _get_cached_home_paths()
    candidates: list[str] = [raw_proj.replace("\\", "/").rstrip("/").lower()]
    try:
        resolved = Path(os.path.expanduser(raw_proj)).resolve()
        res_str = str(resolved).replace("\\", "/").rstrip("/").lower()
        if res_str and res_str not in candidates:
            candidates.append(res_str)
        try:
            rel_proj = resolved.relative_to(projects_root)
            rel_str = str(rel_proj).replace("\\", "/").strip("/").lower()
            if rel_str and rel_str != "." and rel_str not in candidates:
                candidates.append(rel_str)
        except ValueError:
            pass
        if resolved == _WBC_ROOT_RESOLVED:  # noqa: SIM102
            if tgt_norm_low and "/" in tgt_norm_low and (_WBC_ROOT_RESOLVED / tgt_norm.split(":")[0]).exists():
                return True
        proj_name = resolved.name.strip().lower()
        if proj_name:
            for txt in (tgt_raw_low, tgt_norm_low):
                if txt == proj_name or txt.startswith(proj_name + "/") or f"/{proj_name}/" in txt:
                    return True
            if proj_name in sess_low:
                return True
    except Exception:  # noqa: BLE001, S110
        pass

    for cand in candidates:
        if not cand:
            continue
        for txt in (tgt_raw_low, tgt_norm_low):
            if txt == cand or txt.startswith(cand + "/") or cand in txt:
                return True
        if cand in sess_low:
            return True
    return False


def _format_duration_compact(seconds: float) -> str:
    """Format signed seconds into compact human-readable wall-clock duration ('14.2s', '-5.7m', '1.42h')."""
    val = float(seconds or 0.0)
    sign = "-" if val < -0.04 else ""
    sec = abs(val)
    if sec < 60.0:
        return f"{sign}{sec:.1f}s"
    if sec < 3600.0:
        return f"{sign}{sec / 60.0:.1f}m"
    return f"{sign}{sec / 3600.0:.2f}h"


def _resolve_window_since_ts(window: str | None) -> tuple[str, float | None]:
    """Resolve a time-window label ('today', '24h', '7d', '14d', '30d', 'all') to (canonical_label, unix_ts)."""
    import datetime

    w = (window or "all").strip().lower()
    now_ts = time.time()
    if w in ("today", "1d-local", "day"):
        local_now = datetime.datetime.now().astimezone()
        midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        return "today", midnight.timestamp()
    if w in ("24h", "1d"):
        return "24h", now_ts - 86400.0
    if w in ("7d", "week"):
        return "7d", now_ts - (7 * 86400.0)
    if w in ("14d", "2w", "fortnight"):
        return "14d", now_ts - (14 * 86400.0)
    if w in ("30d", "month"):
        return "30d", now_ts - (30 * 86400.0)
    m_hours = re.fullmatch(r"(\d+(?:\.\d+)?)h", w)
    if m_hours:
        n_hours = float(m_hours.group(1))
        if n_hours > 0:
            label = f"{int(n_hours)}h" if n_hours.is_integer() else f"{n_hours:g}h"
            return label, now_ts - (n_hours * 3600.0)
    m_days = re.fullmatch(r"(\d+)d", w)
    if m_days:
        n_days = int(m_days.group(1))
        if n_days > 0:
            return f"{n_days}d", now_ts - (n_days * 86400.0)
    return "all", None


def _estimate_event_time_saved_sec(
    event_type: str,
    raw_tokens: int,
    tokens_saved: int,
    latency_ms: float,
    action_mode: str = "",
) -> float:
    """
    Compute signed, unclamped net wall-clock time delta (seconds) for a shield event:
      net_saved = cloud_counterfactual_sec - actual_local_latency_sec - turn_or_cli_penalties
    Slow cold loads, 0-token polls, and hard-deny recovery turns honestly subtract latency (can be < 0).
    """
    actual_sec = max(0.0, float(latency_ms or 0.0)) / 1000.0
    saved_tok = max(0, int(tokens_saved or 0))
    raw_tok = max(0, int(raw_tokens or 0))
    ev = str(event_type or "")
    mode = str(action_mode or "").strip().lower()

    if ev == "eyes_foveal_dom":
        if saved_tok <= 0:
            return -actual_sec
        # Conservative floor from A/B calibration (1.84x-2.80x actual/ledger wall time).
        # Avoids screencapture PNG + upload + multimodal vision tile encoding (~3.0s).
        counterfactual_sec = 3.0 + (saved_tok / 75_000.0)
        return counterfactual_sec - actual_sec

    if ev in ("hands_ax_act", "hands_tactile", "hands_apfs_sandbox"):
        if saved_tok <= 0:
            return -actual_sec
        # Conservative floor from A/B calibration (1.84x-2.80x actual/ledger wall time).
        # Avoids screenshot -> vision coordinate grounding -> click -> verify loop (~5.5s).
        counterfactual_sec = 5.5 if ev == "hands_ax_act" else 1.5
        return counterfactual_sec - actual_sec

    if ev in ("local_metal_scout", "screen_local_digest"):
        cli_overhead_sec = 0.35 if ev == "local_metal_scout" else 0.0
        if saved_tok <= 0:
            return -(actual_sec + cli_overhead_sec)
        # Counterfactual cloud turn + file read + synthesis (~4.2s over ceiling, ~2.8s under ceiling)
        avoided_turn_sec = 4.2 if raw_tok >= 11_520 else 2.8
        prefill_sec = saved_tok / 75_000.0
        return avoided_turn_sec + prefill_sec - actual_sec - cli_overhead_sec

    if ev == "scout_path_cache_served":
        if saved_tok <= 0:
            return -actual_sec
        avoided_pagination_sec = 3.2 if raw_tok >= 11_520 else 1.8
        prefill_sec = saved_tok / 75_000.0
        return avoided_pagination_sec + prefill_sec - actual_sec

    if ev in ("symbol_where_served", "doc_section_served", "structured_next_served"):
        if saved_tok <= 0:
            return -actual_sec
        # Avoided exploratory grep/read_file round-trip (~1.5s conservative) + prefill savings
        return 1.5 + (saved_tok / 75_000.0) - actual_sec

    if ev == "ast_slice_gate":
        if mode == "hard_deny":
            # Hard-blocking forces an extra LLM tool recovery round-trip (~4.5s penalty)
            return (saved_tok / 75_000.0) - 4.5 - actual_sec
        if saved_tok <= 0:
            return -actual_sec
        avoided_pagination_sec = 3.2 if raw_tok >= 11_520 else 1.8
        prefill_sec = saved_tok / 75_000.0
        return avoided_pagination_sec + prefill_sec - actual_sec

    if ev == "crash_triage_fusion":
        if saved_tok <= 0:
            return -actual_sec
        # Eliminates 1 full exploratory `read_file` LLM round-trip (~5.2s TTFT + tool decode) after a crash/test failure
        return 5.2 + (saved_tok / 75_000.0) - actual_sec

    if ev == "local_qa_loop":
        if saved_tok <= 0:
            return -actual_sec
        # Avoids cloud pytest/ruff triage round-trip (~2.5s) + prefill savings
        return 2.5 + (saved_tok / 75_000.0) - actual_sec

    if ev in ("local_edit_offload", "local_metal_implement", "local_dev_offload"):
        if saved_tok <= 0:
            return -actual_sec
        # Avoids cloud 1-file edit generation round-trip (~4.0s) + prefill savings
        return 4.0 + (saved_tok / 75_000.0) - actual_sec

    if ev == "command_reflex":
        if saved_tok <= 0:
            return -actual_sec
        if mode == "spinal_short_circuit":
            # Conservative ~1.2 avoided prep tool round-trips (~6.0s)
            return 6.0 + (saved_tok / 75_000.0) - actual_sec
        if mode == "native_body_commit":
            # Avoided exploratory git status/diff/add/commit round-trip (~4.5s)
            return 4.5 + (saved_tok / 75_000.0) - actual_sec
        if mode == "wait_ms_before_async_heal":
            # Avoided async wakeup/poll turn (~2.0s)
            return 2.0 + (saved_tok / 75_000.0) - actual_sec
        if mode == "pretool_git_rewrite":
            # Probabilistic expected retry avoidance (~0.5s expected time saved)
            return 0.5 + (saved_tok / 75_000.0) - actual_sec
        # preinv_directive / spinal_failthrough: bare imperatives avoid ~1 exploratory turn (~2.5s);
        # user-named `body <cmd>` nudges save ~0.8s of flag/contract overhead
        base_sec = 2.5 if saved_tok >= 3_500 else 0.8
        return base_sec + (saved_tok / 75_000.0) - actual_sec

    if ev == "immune_heal" and mode == "wait_ms_before_async_heal":
        return 2.0 + (saved_tok / 75_000.0) - actual_sec if saved_tok > 0 else -actual_sec

    if ev == "vascular_block":
        if mode == "hard_deny":
            return (saved_tok / 75_000.0) - 1.5 - actual_sec
        return (saved_tok / 75_000.0) - actual_sec

    if saved_tok > 0:
        return (saved_tok / 75_000.0) - actual_sec
    return -actual_sec


def _build_savings_range_dict(
    *,
    direct_dedup_usd: float,
    reingest_floor_usd: float,
    avoided_output_floor_usd: float,
    direct_ctx_usd: float,
    reingest_empirical_usd: float,
    flush_delta_usd: float,
    flush_delta_tokens: int,
    flush_delta_ceiling_usd: float,
    unshielded_peak_api_usd: float,
    floor_tokens: int,
    realistic_tokens: int,
    ceiling_tokens: int,
    empirical_cache_mult: float,
    flush_delta_floor_usd: float = 0.0,
    proxy_local_offload_usd: float = 0.0,
    subagent_snowball_realistic_usd: float = 0.0,
    subagent_snowball_ceiling_usd: float = 0.0,
    subagent_snowball_tokens: int = 0,
) -> dict[str, Any]:
    """Assemble monotonic 3-tier `savings_range` payload (`floor` <= `realistic` <= `ceiling`)."""
    d_dedup = max(0.0, float(direct_dedup_usd or 0.0))
    r_floor = max(0.0, float(reingest_floor_usd or 0.0))
    o_floor = max(0.0, float(avoided_output_floor_usd or 0.0))
    f_floor = max(0.0, float(flush_delta_floor_usd or 0.0))
    p_loc = max(0.0, float(proxy_local_offload_usd or 0.0))
    usd_floor_raw = d_dedup + r_floor + o_floor + f_floor + p_loc

    d_ctx = max(d_dedup, float(direct_ctx_usd or 0.0))
    r_emp = max(r_floor, float(reingest_empirical_usd or 0.0))
    f_usd = max(f_floor, float(flush_delta_usd or 0.0))
    f_tok = max(0, int(flush_delta_tokens or 0))
    s_real = max(0.0, float(subagent_snowball_realistic_usd or 0.0))
    usd_realistic_raw = max(usd_floor_raw, d_ctx + r_emp + o_floor + f_usd + p_loc + s_real)

    peak_api = max(usd_realistic_raw - s_real, float(unshielded_peak_api_usd or 0.0) + p_loc)
    _ = flush_delta_ceiling_usd
    s_ceil = max(s_real, float(subagent_snowball_ceiling_usd or 0.0))
    usd_ceiling_raw = max(usd_realistic_raw, peak_api + s_ceil)

    floor_usd = round(max(0.0, usd_floor_raw), 2)
    direct_realistic_usd = round(max(floor_usd, usd_realistic_raw - s_real), 2)
    realistic_usd = round(max(direct_realistic_usd, usd_realistic_raw), 2)
    direct_ceiling_usd = round(max(direct_realistic_usd, peak_api), 2)
    ceiling_usd = round(max(realistic_usd, usd_ceiling_raw), 2)

    sub_tok = max(0, int(subagent_snowball_tokens or 0))
    f_tokens = max(0, int(floor_tokens or 0))
    r_tokens = max(f_tokens, int(realistic_tokens or 0) + int(round(0.50 * sub_tok)))  # noqa: RUF046
    c_tokens = max(r_tokens, int(ceiling_tokens or 0) + sub_tok)
    emp_mult = max(0.10, min(1.00, float(empirical_cache_mult or 0.10)))

    return {
        "floor_usd": floor_usd,
        "direct_realistic_usd": direct_realistic_usd,
        "realistic_usd": realistic_usd,
        "direct_ceiling_usd": direct_ceiling_usd,
        "ceiling_usd": ceiling_usd,
        "floor_tokens": f_tokens,
        "realistic_tokens": r_tokens,
        "ceiling_tokens": c_tokens,
        "empirical_cache_mult": round(emp_mult, 4),
        "components": {
            "direct_dedup_usd": round(d_dedup, 4),
            "reingest_floor_usd": round(r_floor, 4),
            "avoided_output_floor_usd": round(o_floor, 4),
            "direct_ctx_usd": round(d_ctx, 4),
            "reingest_empirical_usd": round(r_emp, 4),
            "flush_delta_usd": round(f_usd, 4),
            "flush_delta_floor_usd": round(f_floor, 4),
            "flush_delta_tokens": f_tok,
            "proxy_local_offload_usd": round(p_loc, 4),
            "subagent_snowball_realistic_usd": round(s_real, 4),
            "subagent_snowball_ceiling_usd": round(s_ceil, 4),
            "unshielded_peak_api_usd": round(peak_api, 4),
        },
    }


def _parse_run_iso_ts(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:  # noqa: BLE001
        return None


_SUMMARY_CACHE_MAX = 64
_SUMMARY_CACHE_LOCK = threading.Lock()
_SUMMARY_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


def _db_file_sig(db_path: Path) -> tuple[int, int, int, int]:
    try:
        st = os.stat(db_path)
        db_m, db_s = st.st_mtime_ns, st.st_size
    except OSError:
        db_m, db_s = 0, 0
    try:
        wst = os.stat(f"{db_path}-wal")
        wal_m, wal_s = wst.st_mtime_ns, wst.st_size
    except OSError:
        wal_m, wal_s = 0, 0
    return db_m, db_s, wal_m, wal_s


def _summary_cache_lookup(
    db_path: Path,
    *,
    norm_bot: str | None,
    clean_project_filter: str | None,
    price_per_m: float | None,
    session_gap_seconds: float,
    window_label: str,
    since_ts: float | None,
    since_ts_override: float | None,
    safe_top: int,
    include_benchmarks: bool,
) -> tuple[tuple[Any, ...], dict[str, Any] | None]:
    since_bucket = (
        float(since_ts_override)
        if since_ts_override is not None
        else (int(since_ts // 15) if since_ts is not None else None)
    )
    db_m, db_s, wal_m, wal_s = _db_file_sig(db_path)
    cache_key = (
        str(db_path),
        db_m,
        db_s,
        wal_m,
        wal_s,
        norm_bot,
        clean_project_filter,
        float(price_per_m) if price_per_m is not None else None,
        float(session_gap_seconds),
        window_label,
        since_bucket,
        safe_top,
        bool(include_benchmarks),
    )
    with _SUMMARY_CACHE_LOCK:
        cached = _SUMMARY_CACHE.get(cache_key)
        if cached is not None:
            _SUMMARY_CACHE.move_to_end(cache_key)
            return cache_key, copy.deepcopy(cached)
    return cache_key, None


def _summary_cache_store(db_path: Path, cache_key: tuple[Any, ...], result: dict[str, Any]) -> None:
    db_m, db_s, wal_m, wal_s = _db_file_sig(db_path)
    store_key = (str(db_path), db_m, db_s, wal_m, wal_s, *cache_key[5:])
    with _SUMMARY_CACHE_LOCK:
        _SUMMARY_CACHE[store_key] = copy.deepcopy(result)
        _SUMMARY_CACHE.move_to_end(store_key)
        while len(_SUMMARY_CACHE) > _SUMMARY_CACHE_MAX:
            _SUMMARY_CACHE.popitem(last=False)
