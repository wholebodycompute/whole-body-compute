"""
Deterministic Tier 0 Subscription Tier & 5-Hour Burst Right-Sizing Engine.

Audits real metered token usage and rolling 5-hour burst envelopes across:
- Google Antigravity (`Google AI Ultra 20x $200/mo` vs `Ultra 5x $100/mo` vs `Pro $20/mo`)
- Anthropic Claude Code (`Claude Max 20x $200/mo` vs `Max 5x $100/mo` vs `Pro $20/mo`)

Runs in <300ms at $0.00 local cost with a 60s in-process cache.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import time
from bisect import bisect_left, insort
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from whole_body_compute.proxy.pricing import (
    LONG_CONTEXT_CLIFF_TOKENS,
    LONG_CONTEXT_INPUT_MULTIPLIER,
    LONG_CONTEXT_OUTPUT_MULTIPLIER,
    is_anthropic_model_slug,
)

try:
    from whole_body_compute.finops.shield import (
        ShieldTelemetryLedger as ShieldSavingsLedger,
    )
except Exception:  # noqa: BLE001
    ShieldSavingsLedger = None  # type: ignore[assignment,misc]

FIVE_HOURS_SEC: float = 5.0 * 3600.0
SEVEN_DAYS_SEC: float = 7.0 * 86400.0
SLOTS_7D_COUNT: int = 33  # 33 contiguous 5h slots = 165h (~6.875d rolling 7d grid)
ACTIVE_SLOT_THRESHOLD_USD: float = 2.0

GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID: str = "google_ultra_external_pilot"
EXTERNAL_PILOT_HARNESSES: frozenset[str] = frozenset(
    {"opencode", "pi", "omp", "hermes", "hermes_agent", "openclaw", "amp", "fx"}
)


def is_external_pilot_harness(harness: str | None) -> bool:
    """Return True if `harness` belongs to the isolated Google AI Ultra external pilot pool."""
    norm = str(harness or "").strip().lower().replace("-", "_").replace(" ", "_")
    return norm in EXTERNAL_PILOT_HARNESSES


def resolve_subscription_quota_pool(harness: str | None) -> str:
    """Resolve the isolated quota pool ID for a harness (`google_ultra_external_pilot` vs `google`/`anthropic`)."""
    norm = str(harness or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in EXTERNAL_PILOT_HARNESSES:
        return GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID
    if norm in ("antigravity", "gemini_cli"):
        return "google"
    if norm in ("claude_code", "claude"):
        return "anthropic"
    return norm or "unknown"

_SUB_AUDIT_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_SUB_AUDIT_CACHE_TTL_SEC: float = 60.0

_MODEL_SELECTION_B_RE = re.compile(
    rb"Model Selection`\s+from\s+.+?\s+to\s+(.+?)\.(?:\s|$)"
)

_BENCHMARK_PATH_TOKENS: tuple[str, ...] = (
    "-swebench-",
    "_swebench_",
    "/swebench",
    "swebench-",
    "swe-bench",
    "-agentdojo-",
    "_agentdojo_",
    "/agentdojo",
    "agentdojo-",
    "-vanilla-arm-",
    "_vanilla_arm_",
    "-wbc-arm-",
    "_wbc_arm_",
    "scratch-claude-live-test",
    "pytest-of-",
    "wbc_onboarding_verify",
    "zero_dollar_gauntlet",
    "uat_break_it",
    "cyberseceval",
    "osharm",
    "os-harm",
)


def clear_subscription_audit_cache() -> None:
    """Clear the 60s in-process subscription burst audit cache."""
    _SUB_AUDIT_CACHE.clear()


def _parse_ts_fast(raw: Any, default_ts: float = 0.0) -> float:
    """Parse ISO-8601 string or numeric epoch seconds/ms into epoch float."""
    if raw is None:
        return default_ts
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val > 1e11:
            return val / 1000.0
        return val if val > 0.0 else default_ts
    if not isinstance(raw, str):
        return default_ts
    s = raw.strip()
    if not s:
        return default_ts
    try:
        if s[-1] in ("Z", "z"):
            dt = datetime.datetime.fromisoformat(s[:-1] + "+00:00")
        else:
            dt = datetime.datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        try:
            val = float(s)
            return val / 1000.0 if val > 1e11 else val
        except ValueError:
            return default_ts


def _format_iso_utc(ts: float) -> str:
    """Format epoch seconds as compact UTC ISO-8601 timestamp."""
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _format_day_utc(ts: float) -> str:
    """Format epoch seconds as YYYY-MM-DD in UTC."""
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%d"
    )


def _is_benchmark_identifier(path_or_label: str) -> bool:
    """Lightweight benchmark session detector matching finops_audit conventions."""
    s = str(path_or_label or "").strip().lower().replace("\\", "/")
    if not s:
        return False
    s = s.removeprefix("file://")
    if s in ("/tmp", "/private/tmp", "/var/folders", "/private/var/folders"):
        return True
    if s.startswith(
        (
            "/tmp/",
            "/private/tmp/",
            "/var/folders/",
            "/private/var/folders/",
            "tmp/",
            "private/tmp/",
        )
    ):
        return True
    if any(
        seg in s
        for seg in ("/tmp/wbc-", "/tmp/wbc_", "/private/tmp/wbc", "-tmp-", "-private-tmp-")
    ):
        return True
    return any(tok in s for tok in _BENCHMARK_PATH_TOKENS)


def _antigravity_rates_per_m(model: str) -> tuple[float, float, float]:
    """Return `(fresh_in, cache_read, out)` USD per 1M tokens for Antigravity Gemini 4 tiers."""
    m = (model or "").lower()
    if "carbon" in m:
        return (4.0, 0.40, 20.0)
    if "neon" in m:
        return (3.0, 0.30, 15.0)
    if "hydrogen" in m or "helium" in m:
        return (1.5, 0.15, 7.5)
    if ("3.5" in m or "3-5" in m) and "flash" in m:
        return (0.20, 0.02, 0.80)
    if "flash" in m:
        return (0.50, 0.05, 2.50)
    return (3.0, 0.30, 15.0)


def _claude_rates_per_m(
    model: str,
    *,
    prompt_tokens: int = 0,
) -> tuple[float, float, float, float, float]:
    """
    Return `(fresh_in, cache_write_5m, cache_write_1h, cache_read, out)` USD per 1M tokens
    for Claude Code models matching finops_audit.py / Anthropic prompt-caching rates,
    applying the `>200K` long-context cliff (`2x` in/cw/cr, `1.5x` out) when applicable.
    """
    m = (model or "").lower()
    if any(k in m for k in ("haiku-3-5", "haiku-3.5", "3-5-haiku", "3.5-haiku")):
        rates = (0.80, 1.00, 1.60, 0.08, 4.00)
    elif "haiku" in m:
        rates = (1.00, 1.25, 2.00, 0.10, 5.00)
    elif any(k in m for k in ("3-opus", "3.0-opus", "opus-4-0", "opus-4.0", "opus-4-1", "opus-4.1")):
        rates = (15.0, 18.75, 30.0, 1.50, 75.0)
    elif "opus" in m:
        rates = (5.0, 6.25, 10.0, 0.50, 25.0)
    elif "sonnet" in m:
        rates = (3.0, 3.75, 6.0, 0.30, 15.0)
    else:
        rates = (3.0, 3.75, 6.0, 0.30, 15.0)
    if (
        int(prompt_tokens or 0) > LONG_CONTEXT_CLIFF_TOKENS
        and is_anthropic_model_slug(m or "claude-sonnet-4-5")
    ):
        in_r, cc5_r, cc1h_r, cr_r, out_r = rates
        return (
            in_r * LONG_CONTEXT_INPUT_MULTIPLIER,
            cc5_r * LONG_CONTEXT_INPUT_MULTIPLIER,
            cc1h_r * LONG_CONTEXT_INPUT_MULTIPLIER,
            cr_r * LONG_CONTEXT_INPUT_MULTIPLIER,
            out_r * LONG_CONTEXT_OUTPUT_MULTIPLIER,
        )
    return rates


def _resolve_scan_dirs(
    antigravity_brain_dir: Path | None,
    claude_projects_dir: Path | None,
) -> tuple[Path | None, Path | None]:
    """
    Resolve Antigravity and Claude Code log roots while keeping synthetic test sandboxes isolated.
    """
    env_agy = (
        os.environ.get("AGY_BRAIN_DIR", "").strip()
        or os.environ.get("ANTIGRAVITY_BRAIN_DIR", "").strip()
    )
    env_claude = os.environ.get("CLAUDE_CODE_DIR", "").strip()

    explicit_agy = antigravity_brain_dir is not None or bool(env_agy)
    explicit_claude = claude_projects_dir is not None or bool(env_claude)

    if antigravity_brain_dir is not None:
        agy_path: Path | None = Path(antigravity_brain_dir).expanduser()
    elif env_agy:
        agy_path = Path(env_agy).expanduser()
    elif explicit_claude:
        agy_path = None
    else:
        agy_path = (Path.home() / ".gemini" / "antigravity" / "brain").expanduser()

    if claude_projects_dir is not None:
        cl_path: Path | None = Path(claude_projects_dir).expanduser()
    elif env_claude:
        cl_path = Path(env_claude).expanduser()
    elif explicit_agy:
        cl_path = None
    else:
        cl_path = (Path.home() / ".claude" / "projects").expanduser()

    return agy_path, cl_path


def _extract_non_overlapping_5h_bursts(
    events: list[tuple[float, int, float, str]],
) -> tuple[list[dict[str, Any]], float, int, int]:
    """
    Sliding two-pointer greedy pick of non-overlapping 5-hour (`5 * 3600s`) bursts.

    Candidates are sorted descending by `spend_usd` (tie-breaking on `tokens` desc, `start_ts` asc),
    skipping any candidate whose start timestamp lies within 5h (`< 18000s`) of an already-picked burst.
    """
    if not events:
        return [], 0.0, 0, 0

    ordered = sorted(events, key=lambda item: item[0])
    n = len(ordered)

    candidates: list[tuple[float, int, int, float, str]] = []
    j = 0
    win_tokens = 0
    win_spend = 0.0
    harness_spend: dict[str, float] = {}

    for i in range(n):
        start_ts = ordered[i][0]
        if i > 0 and start_ts == ordered[i - 1][0]:
            # Remove previous element before advancing, though identical start_ts produces subset window
            prev_tok = ordered[i - 1][1]
            prev_usd = ordered[i - 1][2]
            prev_h = ordered[i - 1][3]
            win_tokens -= prev_tok
            win_spend -= prev_usd
            harness_spend[prev_h] = harness_spend.get(prev_h, 0.0) - prev_usd
            continue

        if i > 0:
            prev_tok = ordered[i - 1][1]
            prev_usd = ordered[i - 1][2]
            prev_h = ordered[i - 1][3]
            win_tokens -= prev_tok
            win_spend -= prev_usd
            harness_spend[prev_h] = harness_spend.get(prev_h, 0.0) - prev_usd

        limit_ts = start_ts + FIVE_HOURS_SEC
        while j < n and ordered[j][0] < limit_ts:
            win_tokens += ordered[j][1]
            win_spend += ordered[j][2]
            h_lbl = ordered[j][3]
            harness_spend[h_lbl] = harness_spend.get(h_lbl, 0.0) + ordered[j][2]
            j += 1

        turns_in_win = j - i
        if turns_in_win > 0 and (win_spend > 0.0 or win_tokens > 0):
            dom_harness = max(harness_spend.items(), key=lambda kv: kv[1])[0] if harness_spend else "antigravity"
            candidates.append(
                (
                    max(0.0, win_spend),
                    win_tokens,
                    turns_in_win,
                    start_ts,
                    dom_harness,
                )
            )

    candidates.sort(key=lambda c: (-round(c[0], 6), -c[1], c[3]))

    picked_starts: list[float] = []
    picked_bursts: list[dict[str, Any]] = []
    for spend_usd, tok_sum, turn_cnt, start_ts, dom_h in candidates:
        pos = bisect_left(picked_starts, start_ts)
        if pos > 0 and (start_ts - picked_starts[pos - 1]) < FIVE_HOURS_SEC:
            continue
        if pos < len(picked_starts) and (picked_starts[pos] - start_ts) < FIVE_HOURS_SEC:
            continue
        insort(picked_starts, start_ts)
        picked_bursts.append(
            {
                "start_iso": _format_iso_utc(start_ts),
                "turns": int(turn_cnt),
                "tokens": int(tok_sum),
                "spend_usd": round(spend_usd, 2),
                "harness": dom_h,
            }
        )

    peak_5h = round(picked_bursts[0]["spend_usd"], 2) if picked_bursts else 0.0
    ge_25 = sum(1 for b in picked_bursts if b["spend_usd"] >= 25.0)
    ge_60 = sum(1 for b in picked_bursts if b["spend_usd"] >= 60.0)
    return picked_bursts, peak_5h, ge_25, ge_60


def _compute_7d_slot_occupancy(
    events: list[tuple[float, int, float, str]],
    eff_now: float,
) -> tuple[int, int]:
    """
    Partition the last `33` contiguous 5-hour slots (`165h`) into active (`>=$2.00`) vs idle (`<$2.00`).
    """
    grid_span = SLOTS_7D_COUNT * FIVE_HOURS_SEC
    grid_start = eff_now - grid_span
    slot_spend = [0.0] * SLOTS_7D_COUNT
    for ts, _tok, usd, _h in events:
        if grid_start <= ts <= eff_now + 60.0:
            idx = int((ts - grid_start) // FIVE_HOURS_SEC)
            if idx < 0:
                idx = 0
            elif idx >= SLOTS_7D_COUNT:
                idx = SLOTS_7D_COUNT - 1
            slot_spend[idx] += usd
    active_slots = sum(1 for s in slot_spend if s >= ACTIVE_SLOT_THRESHOLD_USD)
    idle_slots = SLOTS_7D_COUNT - active_slots
    return active_slots, idle_slots


def _classify_antigravity_verdict(
    spend_7d_usd: float,
    peak_5h_burst_usd: float,
    bursts_ge_25_usd: int,
) -> tuple[str, str, int, str]:
    """Determine Google AI Ultra / Antigravity tier right-sizing verdict."""
    if spend_7d_usd >= 175.0 or peak_5h_burst_usd >= 50.0 or bursts_ge_25_usd >= 4:
        return (
            "KEEP_ULTRA_20X",
            "Google AI Ultra 20x ($200/mo)",
            200,
            (
                f"Keep Ultra 20x ($200/mo): ${spend_7d_usd:,.2f}/7d and ${peak_5h_burst_usd:,.2f} peak 5h burst "
                f"({bursts_ge_25_usd} bursts >=$25). Downgrading to Ultra 5x ($100/mo) cuts the shared 5h & weekly "
                "quota pool by 75% (20x -> 5x) and would throttle peak bursts."
            ),
        )
    if spend_7d_usd >= 30.0 or peak_5h_burst_usd >= 12.0:
        return (
            "DOWNGRADE_SAFE_ULTRA_5X",
            "Google AI Ultra 5x ($100/mo)",
            100,
            (
                f"Safe to downgrade to Ultra 5x ($100/mo, saves $100/mo): ${spend_7d_usd:,.2f}/7d and "
                f"${peak_5h_burst_usd:,.2f} peak 5h burst stay comfortably under the 5x burst ceiling."
            ),
        )
    return (
        "DOWNGRADE_SAFE_PRO",
        "Google AI Pro ($20/mo)",
        20,
        (
            f"Safe to downgrade to Pro ($20/mo, saves $180/mo vs 20x): ${spend_7d_usd:,.2f}/7d and "
            f"${peak_5h_burst_usd:,.2f} peak 5h burst fit standard Pro limits."
        ),
    )


def _classify_claude_verdict(
    spend_28d_usd: float,
    turns_28d: int,
    spend_7d_usd: float,
    peak_5h_burst_usd: float,
    bursts_ge_25_usd: int,
) -> tuple[str, str, int, str]:
    """Determine Anthropic Claude Max / Claude Code tier right-sizing verdict."""
    if spend_28d_usd <= 0.0 and turns_28d == 0:
        return (
            "INACTIVE",
            "None / Pay-As-You-Go ($0/mo)",
            0,
            "No metered Claude Code turns recorded in the lookback window.",
        )
    if spend_7d_usd >= 175.0 or peak_5h_burst_usd >= 50.0 or bursts_ge_25_usd >= 4:
        return (
            "KEEP_MAX_20X",
            "Claude Max 20x ($200/mo)",
            200,
            (
                f"Keep Claude Max 20x ($200/mo): ${spend_7d_usd:,.2f}/7d and ${peak_5h_burst_usd:,.2f} peak 5h burst "
                f"({bursts_ge_25_usd} bursts >=$25) exceed Max 5x ($100/mo) 5h/weekly headroom."
            ),
        )
    if spend_7d_usd >= 30.0 or peak_5h_burst_usd >= 12.0:
        return (
            "DOWNGRADE_SAFE_MAX_5X",
            "Claude Max 5x ($100/mo)",
            100,
            (
                f"Safe to use Claude Max 5x ($100/mo, saves $100/mo vs 20x): ${spend_7d_usd:,.2f}/7d and "
                f"${peak_5h_burst_usd:,.2f} peak 5h burst fit within 5x quota limits."
            ),
        )
    return (
        "DOWNGRADE_SAFE_PRO",
        "Claude Pro ($20/mo)",
        20,
        (
            f"Safe to use Claude Pro ($20/mo): ${spend_7d_usd:,.2f}/7d and "
            f"${peak_5h_burst_usd:,.2f} peak 5h burst fit base Pro quota."
        ),
    )


def _iter_matching_json_lines(blob: bytes, primary_needle: bytes, alt_needle: bytes) -> list[bytes]:
    """Extract only JSONL lines containing `primary_needle` or `alt_needle` via C `bytes.find`."""
    if primary_needle not in blob and alt_needle not in blob:
        return []
    n = len(blob)
    lines: list[bytes] = []
    seen_starts: set[int] = set()
    pos = blob.find(primary_needle, 0)
    while pos != -1:
        line_start = blob.rfind(b"\n", 0, pos) + 1
        line_end = blob.find(b"\n", pos)
        if line_end == -1:
            line_end = n
        seen_starts.add(line_start)
        lines.append(blob[line_start:line_end])
        pos = blob.find(primary_needle, line_end + 1)

    added_alt = False
    pos = blob.find(alt_needle, 0)
    while pos != -1:
        line_start = blob.rfind(b"\n", 0, pos) + 1
        line_end = blob.find(b"\n", pos)
        if line_end == -1:
            line_end = n
        if line_start not in seen_starts:
            seen_starts.add(line_start)
            lines.append(blob[line_start:line_end])
            added_alt = True
        pos = blob.find(alt_needle, line_end + 1)

    if added_alt and len(seen_starts) > 1:
        lines.clear()
        for start in sorted(seen_starts):
            end = blob.find(b"\n", start)
            lines.append(blob[start : (n if end == -1 else end)])
    return lines


def _scan_antigravity_bursts(
    brain_dir: Path | None,
    *,
    cutoff_28d: float,
    cutoff_7d: float,
    mtime_floor: float,
    eff_now: float,
    include_benchmarks: bool,
) -> tuple[dict[str, Any], list[tuple[float, int, float, str]]]:
    """Scan Antigravity `transcript.jsonl` files for 28d/7d spend and 5h bursts."""
    events: list[tuple[float, int, float, str]] = []
    files_scanned = 0
    turns_7d = 0
    turns_28d = 0
    tokens_7d = 0
    tokens_28d = 0
    billed_in_28d = 0
    cache_read_28d = 0
    output_28d = 0
    spend_7d = 0.0
    spend_28d = 0.0
    real_work_spend_28d = 0.0
    day_spend: dict[str, float] = {}

    if brain_dir is not None and brain_dir.is_dir():
        try:
            with os.scandir(brain_dir) as it:
                for entry in it:
                    try:
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    conv_id = entry.name
                    if is_external_pilot_harness(conv_id):
                        continue
                    is_bench = _is_benchmark_identifier(conv_id)
                    if is_bench and not include_benchmarks:
                        continue
                    t_path_str = entry.path + "/.system_generated/logs/transcript.jsonl"
                    try:
                        st = os.stat(t_path_str)
                    except OSError:
                        continue
                    if st.st_mtime < mtime_floor:
                        continue

                    files_scanned += 1
                    try:
                        with open(t_path_str, "rb") as fh:
                            blob = fh.read()
                    except OSError:
                        continue

                    if b'"input_tokens"' not in blob and b'"output_tokens"' not in blob:
                        continue

                    file_is_bench = is_bench
                    head_chunk = blob[:4096].lower()
                    if not file_is_bench and (
                        b"swebench" in head_chunk or b"/tmp/wbc-" in head_chunk
                    ):
                        file_is_bench = True
                        if not include_benchmarks:
                            continue

                    fallback_model = ""
                    ms_pos = blob.rfind(b"Model Selection")
                    if ms_pos != -1:
                        m_sel = _MODEL_SELECTION_B_RE.search(
                            blob[max(0, ms_pos - 32) : ms_pos + 256]
                        )
                        if m_sel:
                            fallback_model = m_sel.group(1).decode("utf-8", errors="ignore").strip()

                    for raw_line in _iter_matching_json_lines(
                        blob, b'"input_tokens":', b'"output_tokens":'
                    ):
                        try:
                            obj = json.loads(raw_line)
                        except (ValueError, UnicodeDecodeError):
                            continue
                        if not isinstance(obj, dict):
                            continue

                        row_harness = str(
                            obj.get("harness")
                            or obj.get("agent")
                            or obj.get("client_slug")
                            or obj.get("source")
                            or ""
                        ).strip()
                        if row_harness and is_external_pilot_harness(row_harness):
                            continue

                        row_model = str(obj.get("model") or fallback_model or "")
                        if row_model:
                            fallback_model = row_model

                        in_tok = max(0, int(obj.get("input_tokens") or 0))
                        cr_tok = max(0, int(obj.get("cache_read_tokens") or 0))
                        out_tok = max(0, int(obj.get("output_tokens") or 0))
                        if in_tok == 0 and cr_tok == 0 and out_tok == 0:
                            continue

                        ts = _parse_ts_fast(
                            obj.get("created_at") or obj.get("timestamp"),
                            default_ts=st.st_mtime,
                        )
                        if ts < cutoff_28d or ts > eff_now + 60.0:
                            continue

                        fresh_r, cache_r, out_r = _antigravity_rates_per_m(row_model)
                        turn_usd = (
                            in_tok * fresh_r + cr_tok * cache_r + out_tok * out_r
                        ) / 1_000_000.0
                        turn_tok = in_tok + cr_tok + out_tok

                        turns_28d += 1
                        tokens_28d += turn_tok
                        billed_in_28d += in_tok
                        cache_read_28d += cr_tok
                        output_28d += out_tok
                        spend_28d += turn_usd
                        if not file_is_bench:
                            real_work_spend_28d += turn_usd

                        if ts >= cutoff_7d:
                            turns_7d += 1
                            tokens_7d += turn_tok
                            spend_7d += turn_usd

                        day_key = _format_day_utc(ts)
                        day_spend[day_key] = day_spend.get(day_key, 0.0) + turn_usd
                        events.append((ts, turn_tok, turn_usd, "antigravity"))
        except OSError:
            pass

    picked_bursts, peak_5h, ge_25, ge_60 = _extract_non_overlapping_5h_bursts(events)
    active_slots_7d, idle_slots_7d = _compute_7d_slot_occupancy(events, eff_now)

    if day_spend:
        peak_day_date, peak_day_val = max(
            day_spend.items(), key=lambda kv: (round(kv[1], 6), kv[0])
        )
    else:
        peak_day_date, peak_day_val = "", 0.0

    spend_7d_r = round(spend_7d, 2)
    spend_28d_r = round(spend_28d, 2)
    verdict, rec_tier, rec_usd, rationale = _classify_antigravity_verdict(
        spend_7d_r, peak_5h, ge_25
    )

    summary = {
        "harness": "antigravity",
        "quota_pool": "google",
        "plan_family": "Google AI Ultra / Antigravity",
        "files_scanned": files_scanned,
        "turns_7d": turns_7d,
        "turns_28d": turns_28d,
        "tokens_7d": tokens_7d,
        "tokens_28d": tokens_28d,
        "billed_input_tokens_28d": billed_in_28d,
        "cache_read_tokens_28d": cache_read_28d,
        "output_tokens_28d": output_28d,
        "spend_7d_usd": spend_7d_r,
        "spend_28d_usd": spend_28d_r,
        "real_work_spend_28d_usd": round(real_work_spend_28d, 2),
        "peak_day_usd": round(peak_day_val, 2),
        "peak_day_date": peak_day_date,
        "peak_5h_burst_usd": peak_5h,
        "bursts_ge_25_usd": ge_25,
        "bursts_ge_60_usd": ge_60,
        "top_5h_bursts": [
            {
                "start_iso": b["start_iso"],
                "turns": b["turns"],
                "tokens": b["tokens"],
                "spend_usd": b["spend_usd"],
            }
            for b in picked_bursts[:5]
        ],
        "active_5h_slots_7d": active_slots_7d,
        "idle_5h_slots_7d": idle_slots_7d,
        "total_5h_slots_7d": SLOTS_7D_COUNT,
        "verdict": verdict,
        "recommended_tier": rec_tier,
        "recommended_monthly_usd": rec_usd,
        "rationale": rationale,
    }
    return summary, events


def _scan_claude_code_bursts(
    claude_dir: Path | None,
    *,
    cutoff_28d: float,
    cutoff_7d: float,
    mtime_floor: float,
    eff_now: float,
    include_benchmarks: bool,
) -> tuple[dict[str, Any], list[tuple[float, int, float, str]]]:
    """Scan Claude Code `~/.claude/projects/**/*.jsonl` files with streaming turn deduplication."""
    events: list[tuple[float, int, float, str]] = []
    files_scanned = 0
    turns_7d = 0
    turns_28d = 0
    tokens_7d = 0
    tokens_28d = 0
    billed_in_28d = 0
    cache_create_28d = 0
    cache_read_28d = 0
    output_28d = 0
    spend_7d = 0.0
    spend_28d = 0.0
    real_work_spend_28d = 0.0
    day_spend: dict[str, float] = {}

    if claude_dir is not None and claude_dir.is_dir():
        root_str = str(claude_dir)
        for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
            # Prune symlinked directories
            dirnames[:] = [
                d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))
            ]
            for fn in filenames:
                if not fn.endswith(".jsonl"):
                    continue
                full_p = os.path.join(dirpath, fn)
                try:
                    st = os.lstat(full_p)
                except OSError:
                    continue
                if os.path.islink(full_p) or st.st_mtime < mtime_floor:
                    continue

                rel_s = full_p[len(root_str) :].lstrip("/\\")
                file_is_bench = _is_benchmark_identifier(rel_s)
                if file_is_bench and not include_benchmarks:
                    continue

                files_scanned += 1
                try:
                    with open(full_p, "rb") as fh:
                        blob = fh.read()
                except OSError:
                    continue

                if (
                    b'"input_tokens"' not in blob
                    and b'"cache_read_input_tokens"' not in blob
                    and b'"output_tokens"' not in blob
                ):
                    continue

                # Check early lines for benchmark cwd without decoding entire multi-MB file
                head_pos = 0
                for _ in range(12):
                    nl = blob.find(b"\n", head_pos)
                    head_line = blob[head_pos : (len(blob) if nl == -1 else nl)]
                    if b'"cwd"' in head_line:
                        try:
                            h_obj = json.loads(head_line)
                        except (ValueError, UnicodeDecodeError):
                            h_obj = None
                        if (
                            isinstance(h_obj, dict)
                            and h_obj.get("cwd")
                            and _is_benchmark_identifier(str(h_obj.get("cwd")))
                        ):
                            file_is_bench = True
                            break
                    if nl == -1:
                        break
                    head_pos = nl + 1

                if file_is_bench and not include_benchmarks:
                    continue

                active_model = ""
                seen_turns: dict[tuple[str, str], tuple[dict[str, Any], str, float]] = {}
                cand_lines = _iter_matching_json_lines(
                    blob, b'"input_tokens":', b'"output_tokens":'
                )
                if not cand_lines and (
                    b'"cache_read_input_tokens"' in blob
                    or b'"input_tokens"' in blob
                    or b'"output_tokens"' in blob
                ):
                    cand_lines = _iter_matching_json_lines(
                        blob, b'"input_tokens"', b'"output_tokens"'
                    )
                    if not cand_lines:
                        cand_lines = _iter_matching_json_lines(
                            blob, b'"cache_read_input_tokens"', b'"output_tokens"'
                        )

                for line_idx, raw_line in enumerate(cand_lines, start=1):
                    try:
                        obj = json.loads(raw_line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if not isinstance(obj, dict):
                        continue

                    msg_dict = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                    raw_model = str(msg_dict.get("model") or obj.get("model") or "")
                    if raw_model and raw_model != "<synthetic>":
                        active_model = raw_model

                    u_dict = msg_dict.get("usage") if isinstance(msg_dict.get("usage"), dict) else None
                    if not isinstance(u_dict, dict):
                        u_dict = obj.get("usage") if isinstance(obj.get("usage"), dict) else None
                    if not isinstance(u_dict, dict):
                        continue
                    if not (
                        "input_tokens" in u_dict
                        or "cache_read_input_tokens" in u_dict
                        or "output_tokens" in u_dict
                    ):
                        continue

                    ev_ts = _parse_ts_fast(
                        obj.get("timestamp")
                        or obj.get("created_at")
                        or msg_dict.get("created_at"),
                        default_ts=st.st_mtime,
                    )
                    msg_id = str(msg_dict.get("id") or obj.get("messageId") or "").strip()
                    req_id = str(obj.get("requestId") or msg_dict.get("requestId") or "").strip()
                    dedup_key = (
                        (msg_id, req_id)
                        if (msg_id or req_id)
                        else (f"_line_{line_idx}", "")
                    )
                    seen_turns[dedup_key] = (u_dict, active_model, ev_ts)

                for u_dict, turn_model, ts in seen_turns.values():
                    if ts < cutoff_28d or ts > eff_now + 60.0:
                        continue
                    t_in = max(0, int(u_dict.get("input_tokens") or 0))
                    t_cc = max(0, int(u_dict.get("cache_creation_input_tokens") or 0))
                    cc_sub = (
                        u_dict.get("cache_creation")
                        if isinstance(u_dict.get("cache_creation"), dict)
                        else {}
                    )
                    cc_1h = max(0, int(cc_sub.get("ephemeral_1h_input_tokens") or 0))
                    cc_5m_exp = max(0, int(cc_sub.get("ephemeral_5m_input_tokens") or 0))
                    if cc_1h > 0 or cc_5m_exp > 0:
                        cc_1h = min(t_cc, cc_1h) if t_cc >= cc_1h else cc_1h
                        cc_5m = max(0, t_cc - cc_1h) if t_cc >= cc_1h else cc_5m_exp
                        t_cc = cc_1h + cc_5m
                    else:
                        cc_1h = 0
                        cc_5m = t_cc
                    t_cr = max(0, int(u_dict.get("cache_read_input_tokens") or 0))
                    t_out = max(0, int(u_dict.get("output_tokens") or 0))
                    turn_tok = t_in + t_cc + t_cr + t_out
                    if turn_tok == 0:
                        continue

                    in_r, cc5_r, cc1h_r, cr_r, out_r = _claude_rates_per_m(
                        turn_model,
                        prompt_tokens=t_in + t_cc + t_cr,
                    )
                    turn_usd = (
                        t_in * in_r
                        + cc_5m * cc5_r
                        + cc_1h * cc1h_r
                        + t_cr * cr_r
                        + t_out * out_r
                    ) / 1_000_000.0

                    turns_28d += 1
                    tokens_28d += turn_tok
                    billed_in_28d += t_in
                    cache_create_28d += t_cc
                    cache_read_28d += t_cr
                    output_28d += t_out
                    spend_28d += turn_usd
                    if not file_is_bench:
                        real_work_spend_28d += turn_usd

                    if ts >= cutoff_7d:
                        turns_7d += 1
                        tokens_7d += turn_tok
                        spend_7d += turn_usd

                    day_key = _format_day_utc(ts)
                    day_spend[day_key] = day_spend.get(day_key, 0.0) + turn_usd
                    events.append((ts, turn_tok, turn_usd, "claude_code"))

    picked_bursts, peak_5h, ge_25, ge_60 = _extract_non_overlapping_5h_bursts(events)
    active_slots_7d, idle_slots_7d = _compute_7d_slot_occupancy(events, eff_now)

    if day_spend:
        peak_day_date, peak_day_val = max(
            day_spend.items(), key=lambda kv: (round(kv[1], 6), kv[0])
        )
    else:
        peak_day_date, peak_day_val = "", 0.0

    spend_7d_r = round(spend_7d, 2)
    spend_28d_r = round(spend_28d, 2)
    verdict, rec_tier, rec_usd, rationale = _classify_claude_verdict(
        spend_28d_r, turns_28d, spend_7d_r, peak_5h, ge_25
    )

    summary = {
        "harness": "claude_code",
        "quota_pool": "anthropic",
        "plan_family": "Anthropic Claude Max / Claude Code",
        "files_scanned": files_scanned,
        "turns_7d": turns_7d,
        "turns_28d": turns_28d,
        "tokens_7d": tokens_7d,
        "tokens_28d": tokens_28d,
        "billed_input_tokens_28d": billed_in_28d,
        "cache_create_tokens_28d": cache_create_28d,
        "cache_read_tokens_28d": cache_read_28d,
        "output_tokens_28d": output_28d,
        "spend_7d_usd": spend_7d_r,
        "spend_28d_usd": spend_28d_r,
        "real_work_spend_28d_usd": round(real_work_spend_28d, 2),
        "peak_day_usd": round(peak_day_val, 2),
        "peak_day_date": peak_day_date,
        "peak_5h_burst_usd": peak_5h,
        "bursts_ge_25_usd": ge_25,
        "bursts_ge_60_usd": ge_60,
        "top_5h_bursts": [
            {
                "start_iso": b["start_iso"],
                "turns": b["turns"],
                "tokens": b["tokens"],
                "spend_usd": b["spend_usd"],
            }
            for b in picked_bursts[:5]
        ],
        "active_5h_slots_7d": active_slots_7d,
        "idle_5h_slots_7d": idle_slots_7d,
        "total_5h_slots_7d": SLOTS_7D_COUNT,
        "verdict": verdict,
        "recommended_tier": rec_tier,
        "recommended_monthly_usd": rec_usd,
        "rationale": rationale,
    }
    return summary, events


def _query_wbc_shield_runway() -> dict[str, Any]:
    """Pull WBC Shield runway multiplier and token savings with graceful 1.0x fallback."""
    if ShieldSavingsLedger is None:
        return {
            "subscription_runway_mult": 1.0,
            "quota_multiplier_est": 1.0,
            "cumulative_tokens_saved": 0,
            "direct_tokens_saved": 0,
            "api_dollars_saved_est": 0.0,
        }
    try:
        ledger = ShieldSavingsLedger()
        try:
            summary = ledger.get_summary(window="all", top_limit=1)
        except TypeError:
            summary = ledger.get_summary(window="all")
        mult = max(1.0, round(float(summary.get("quota_multiplier_est", 1.0) or 1.0), 2))
        return {
            "subscription_runway_mult": mult,
            "quota_multiplier_est": mult,
            "cumulative_tokens_saved": max(
                0, int(summary.get("cumulative_tokens_saved", 0) or 0)
            ),
            "direct_tokens_saved": max(
                0, int(summary.get("direct_tokens_saved", 0) or 0)
            ),
            "api_dollars_saved_est": round(
                float(summary.get("api_dollars_saved_est", 0.0) or 0.0), 2
            ),
        }
    except Exception:  # noqa: BLE001
        return {
            "subscription_runway_mult": 1.0,
            "quota_multiplier_est": 1.0,
            "cumulative_tokens_saved": 0,
            "direct_tokens_saved": 0,
            "api_dollars_saved_est": 0.0,
        }


_CLAUDE_READ_TOOLS = frozenset({"read", "read_file", "view_file", "view", "get_file", "cat"})
_CLAUDE_PATH_KEYS = ("file_path", "path", "filepath", "target_file", "filename", "AbsolutePath")


def build_claude_code_digest(
    days: int = 1,
    claude_dir: Path | None = None,
    *,
    now_ts: float | None = None,
    include_benchmarks: bool = True,
) -> Any:
    """Build a unified Tier 1 zero-PII `HarnessDigest` from `~/.claude/projects/**/*.jsonl`."""
    from whole_body_compute.finops.harness_digest import (
        HarnessDigest,
        classify_file_hog,
        max_size_bucket,
        sanitize_tool_names,
    )

    eff_now = float(now_ts) if now_ts is not None else time.time()
    eff_days = max(1, int(days))
    cutoff = eff_now - (eff_days * 86400.0)
    mtime_floor = cutoff - 3600.0

    _, resolved_claude_dir = _resolve_scan_dirs(None, claude_dir)

    sessions_count = 0
    subagent_sessions = 0
    subagent_incomplete = 0
    turns_total = 0
    cache_read_total = 0
    fresh_input_total = 0
    output_total = 0
    api_usd_total = 0.0

    tool_counts: dict[str, int] = {}
    file_stats: dict[str, dict[str, int]] = {}

    if resolved_claude_dir is not None and resolved_claude_dir.is_dir():
        root_str = str(resolved_claude_dir)
        for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
            dirnames[:] = [
                d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))
            ]
            for fn in filenames:
                if not fn.endswith(".jsonl"):
                    continue
                full_p = os.path.join(dirpath, fn)
                try:
                    st = os.lstat(full_p)
                except OSError:
                    continue
                if os.path.islink(full_p) or st.st_mtime < mtime_floor:
                    continue

                rel_s = full_p[len(root_str) :].lstrip("/\\")
                if not include_benchmarks and _is_benchmark_identifier(rel_s):
                    continue

                try:
                    raw_lines = Path(full_p).read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    continue

                rel_low = rel_s.replace("\\", "/").lower()
                is_subagent = ("/subagents/" in rel_low) or fn.lower().startswith("agent-")
                active_model = ""
                seen_turns: dict[tuple[str, str], tuple[dict[str, Any], str, float]] = {}
                tool_id_to_path: dict[str, str] = {}
                seen_tool_ids: set[str] = set()
                has_in_window_activity = False
                has_assistant_reply = False
                has_incomplete_marker = False

                for line_idx, raw_line in enumerate(raw_lines, start=1):
                    stripped = raw_line.strip()
                    if not stripped or not stripped.startswith("{"):
                        continue
                    try:
                        obj = json.loads(stripped)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue

                    if obj.get("isSidechain") is True:
                        is_subagent = True

                    ev_ts = _parse_ts_fast(
                        obj.get("timestamp")
                        or obj.get("created_at")
                        or (
                            obj.get("message", {}).get("created_at")
                            if isinstance(obj.get("message"), dict)
                            else None
                        ),
                        default_ts=st.st_mtime,
                    )
                    if ev_ts < cutoff or ev_ts > eff_now + 60.0:
                        continue
                    has_in_window_activity = True

                    msg_dict = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                    role = str(msg_dict.get("role") or obj.get("type") or "").lower()
                    raw_model = str(msg_dict.get("model") or obj.get("model") or "")
                    if raw_model and raw_model != "<synthetic>":
                        active_model = raw_model

                    # Check incomplete turn markers & assistant replies
                    content = msg_dict.get("content")
                    if isinstance(content, str):
                        if "this turn did not complete" in content.lower():
                            has_incomplete_marker = True
                        elif role == "assistant" and content.strip():
                            has_assistant_reply = True
                    elif isinstance(content, list):
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            btype = str(block.get("type") or "").lower()
                            if btype == "text":
                                btxt = str(block.get("text") or "")
                                if "this turn did not complete" in btxt.lower():
                                    has_incomplete_marker = True
                                elif role == "assistant" and btxt.strip():
                                    has_assistant_reply = True
                            elif btype == "tool_use":
                                if role == "assistant":
                                    has_assistant_reply = True
                                tid = str(block.get("id") or "").strip()
                                if tid and tid in seen_tool_ids:
                                    continue
                                if tid:
                                    seen_tool_ids.add(tid)
                                tname = str(block.get("name") or "").strip()
                                if tname:
                                    tool_counts[tname] = tool_counts.get(tname, 0) + 1
                                    if tname.lower() in _CLAUDE_READ_TOOLS:
                                        inp = block.get("input")
                                        if isinstance(inp, dict):
                                            fpath = None
                                            for pk in _CLAUDE_PATH_KEYS:
                                                v = inp.get(pk)
                                                if isinstance(v, str) and v.strip():
                                                    fpath = v.strip()
                                                    break
                                            if fpath:
                                                entry = file_stats.setdefault(
                                                    fpath, {"reads": 0, "size_bytes": 0, "lines": 0}
                                                )
                                                entry["reads"] += 1
                                                if tid:
                                                    tool_id_to_path[tid] = fpath
                            elif btype == "tool_result":
                                tid = str(block.get("tool_use_id") or "").strip()
                                if tid and tid in tool_id_to_path:
                                    res_content = block.get("content")
                                    if isinstance(res_content, str):
                                        r_bytes = len(res_content.encode("utf-8", errors="ignore"))
                                        r_lines = res_content.count("\n") + 1
                                    elif isinstance(res_content, list):
                                        joined = "\n".join(
                                            str(x.get("text") or "")
                                            for x in res_content
                                            if isinstance(x, dict)
                                        )
                                        r_bytes = len(joined.encode("utf-8", errors="ignore"))
                                        r_lines = joined.count("\n") + 1 if joined else 0
                                    else:
                                        r_bytes = 0
                                        r_lines = 0
                                    entry = file_stats.get(tool_id_to_path[tid])
                                    if entry is not None:
                                        entry["size_bytes"] = max(entry["size_bytes"], r_bytes)
                                        entry["lines"] = max(entry["lines"], r_lines)

                    # Token usage extraction with streaming dedupe
                    u_dict = (
                        msg_dict.get("usage")
                        if isinstance(msg_dict.get("usage"), dict)
                        else (obj.get("usage") if isinstance(obj.get("usage"), dict) else None)
                    )
                    if isinstance(u_dict, dict) and (
                        "input_tokens" in u_dict
                        or "cache_read_input_tokens" in u_dict
                        or "output_tokens" in u_dict
                    ):
                        msg_id = str(msg_dict.get("id") or obj.get("messageId") or "").strip()
                        req_id = str(obj.get("requestId") or msg_dict.get("requestId") or "").strip()
                        dedup_key = (
                            (msg_id, req_id)
                            if (msg_id or req_id)
                            else (f"_line_{line_idx}", "")
                        )
                        seen_turns[dedup_key] = (u_dict, active_model, ev_ts)

                if not has_in_window_activity and not seen_turns:
                    continue

                if seen_turns or has_in_window_activity:
                    sessions_count += 1
                    if is_subagent:
                        subagent_sessions += 1
                        if has_incomplete_marker or not has_assistant_reply:
                            subagent_incomplete += 1

                for u_dict, turn_model, _ts in seen_turns.values():
                    t_in = max(0, int(u_dict.get("input_tokens") or 0))
                    t_cc = max(0, int(u_dict.get("cache_creation_input_tokens") or 0))
                    cc_sub = (
                        u_dict.get("cache_creation")
                        if isinstance(u_dict.get("cache_creation"), dict)
                        else {}
                    )
                    cc_1h = max(0, int(cc_sub.get("ephemeral_1h_input_tokens") or 0))
                    cc_5m_exp = max(0, int(cc_sub.get("ephemeral_5m_input_tokens") or 0))
                    if cc_1h > 0 or cc_5m_exp > 0:
                        cc_1h = min(t_cc, cc_1h) if t_cc >= cc_1h else cc_1h
                        cc_5m = max(0, t_cc - cc_1h) if t_cc >= cc_1h else cc_5m_exp
                        t_cc = cc_1h + cc_5m
                    else:
                        cc_1h = 0
                        cc_5m = t_cc
                    t_cr = max(0, int(u_dict.get("cache_read_input_tokens") or 0))
                    t_out = max(0, int(u_dict.get("output_tokens") or 0))
                    if (t_in + t_cc + t_cr + t_out) == 0:
                        continue

                    in_r, cc5_r, cc1h_r, cr_r, out_r = _claude_rates_per_m(
                        turn_model,
                        prompt_tokens=t_in + t_cc + t_cr,
                    )
                    turn_usd = (
                        t_in * in_r
                        + cc_5m * cc5_r
                        + cc_1h * cc1h_r
                        + t_cr * cr_r
                        + t_out * out_r
                    ) / 1_000_000.0

                    turns_total += 1
                    fresh_input_total += t_in
                    cache_read_total += t_cr
                    output_total += t_out
                    api_usd_total += turn_usd

    # Classify local context hogs and compute anonymous monster-doc metrics
    local_hogs: list[dict[str, Any]] = []
    size_buckets_seen: list[str] = []
    monster_doc_reads = 0
    max_rereads = 0

    for raw_p, st_info in file_stats.items():
        sz = st_info["size_bytes"]
        try:
            p_obj = Path(raw_p).expanduser()
            if p_obj.is_file():
                sz = max(sz, int(p_obj.stat().st_size))
        except OSError:
            pass
        reads = st_info["reads"]
        est_lines = st_info["lines"] if st_info["lines"] > 0 else (max(1, sz // 45) if sz > 0 else 0)
        fclass, sbucket = classify_file_hog(raw_p, sz)
        size_buckets_seen.append(sbucket)
        max_rereads = max(max_rereads, reads)
        if sbucket != "<20KB":
            monster_doc_reads += reads
        local_hogs.append(
            {
                "basename": raw_p.replace("\\", "/").rsplit("/", 1)[-1],
                "path": raw_p,
                "reads": reads,
                "size_bytes": sz,
                "estimated_lines": est_lines,
                "file_class": fclass,
                "size_bucket": sbucket,
            }
        )

    local_hogs.sort(key=lambda h: (h["reads"] * max(h["size_bytes"], 1), h["reads"]), reverse=True)
    largest_bucket = max_size_bucket(size_buckets_seen)
    top_hog_class = str(local_hogs[0]["file_class"]) if local_hogs else "none"

    sorted_tools = [
        k for k, _v in sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
    ]
    denom = cache_read_total + fresh_input_total
    cache_read_ratio = round(cache_read_total / denom, 4) if denom > 0 else 0.0
    cache_read_per_turn = round(cache_read_total / turns_total, 1) if turns_total > 0 else 0.0
    sub_rate = round(subagent_incomplete / subagent_sessions, 4) if subagent_sessions > 0 else 0.0

    # Optional 24h Shield attribution (skip global home DB when testing explicit synthetic claude_dir)
    shield_interventions = 0
    tokens_saved = 0
    secrets_scrubbed = 0
    if ShieldSavingsLedger is not None and not (
        claude_dir is not None and os.environ.get("PYTEST_CURRENT_TEST")
    ):
        try:
            ledger = ShieldSavingsLedger()
            s24 = ledger.get_summary(window="24h")
            shield_interventions = max(0, int(s24.get("total_events") or 0))
            tokens_saved = max(
                0,
                int(s24.get("cumulative_tokens_saved") or s24.get("direct_tokens_saved") or 0),
            )
            secrets_scrubbed = max(
                0,
                int(s24.get("secrets_scrubbed") or s24.get("secrets_blocked") or 0),
            )
        except Exception:  # noqa: BLE001, S110
            pass

    return HarnessDigest(
        harness="claude_code",
        profile_count=1,
        sessions_24h=sessions_count,
        subagent_sessions_24h=subagent_sessions,
        subagent_incomplete_rate=sub_rate,
        cache_read_tokens_24h=cache_read_total,
        fresh_input_tokens_24h=fresh_input_total,
        output_tokens_24h=output_total,
        cache_read_ratio=cache_read_ratio,
        cache_read_per_turn=cache_read_per_turn,
        api_equiv_usd_24h=round(api_usd_total, 4),
        local_call_pct=0.0,
        local_token_pct=0.0,
        local_fallback_rate=0.0,
        monster_doc_reads_24h=monster_doc_reads,
        max_single_file_rereads_24h=max_rereads,
        largest_doc_bucket=largest_bucket,
        top_hog_class=top_hog_class,
        top_tools=sanitize_tool_names(sorted_tools, limit=10),
        shield_interventions_24h=shield_interventions,
        tokens_saved_24h=tokens_saved,
        secrets_scrubbed_24h=secrets_scrubbed,
        local_context_hogs=local_hogs[:10],
    )


def _summarize_external_pilot_bursts(
    external_pilot_events: list[Any] | None,
    *,
    cutoff_28d: float,
    cutoff_7d: float,
    eff_now: float,
) -> dict[str, Any]:
    """
    Aggregate external 7-agent pilot turns (`opencode`, `pi`, `omp`, `hermes`, `openclaw`, `amp`, `fx`)
    into an isolated `google_ultra_external_pilot` bucket without polluting Antigravity's 5h/weekly pool.
    """
    events: list[tuple[float, int, float, str]] = []
    turns_7d = 0
    turns_28d = 0
    tokens_7d = 0
    tokens_28d = 0
    spend_7d = 0.0
    spend_28d = 0.0
    by_harness: dict[str, dict[str, Any]] = {}

    for item in external_pilot_events or []:
        ts = 0.0
        turn_tok = 0
        turn_usd = 0.0
        h_name = ""
        if isinstance(item, (tuple, list)) and len(item) >= 4:
            ts = _parse_ts_fast(item[0], default_ts=0.0)
            turn_tok = max(0, int(item[1] or 0))
            turn_usd = max(0.0, float(item[2] or 0.0))
            h_name = str(item[3] or "").strip().lower().replace("-", "_").replace(" ", "_")
        elif isinstance(item, dict):
            h_raw = (
                item.get("harness")
                or item.get("agent")
                or item.get("client_slug")
                or item.get("source")
                or ""
            )
            h_name = str(h_raw).strip().lower().replace("-", "_").replace(" ", "_")
            if h_name and not is_external_pilot_harness(h_name):
                continue
            ts = _parse_ts_fast(
                item.get("timestamp") or item.get("created_at") or item.get("ts"),
                default_ts=eff_now,
            )
            in_tok = max(0, int(item.get("input_tokens") or 0))
            cr_tok = max(0, int(item.get("cache_read_tokens") or 0))
            out_tok = max(0, int(item.get("output_tokens") or 0))
            turn_tok = max(0, int(item.get("tokens") or (in_tok + cr_tok + out_tok)))
            if "usd" in item or "api_equiv_usd" in item or "spend_usd" in item:
                turn_usd = max(
                    0.0,
                    float(item.get("usd") or item.get("api_equiv_usd") or item.get("spend_usd") or 0.0),
                )
            else:
                fresh_r, cache_r, out_r = _antigravity_rates_per_m(str(item.get("model") or ""))
                turn_usd = (in_tok * fresh_r + cr_tok * cache_r + out_tok * out_r) / 1_000_000.0
        else:
            continue

        if not h_name:
            h_name = "opencode"
        if not is_external_pilot_harness(h_name):
            continue
        if ts < cutoff_28d or ts > eff_now + 60.0:
            continue

        turns_28d += 1
        tokens_28d += turn_tok
        spend_28d += turn_usd
        if ts >= cutoff_7d:
            turns_7d += 1
            tokens_7d += turn_tok
            spend_7d += turn_usd

        h_ent = by_harness.setdefault(
            h_name,
            {"harness": h_name, "turns_28d": 0, "tokens_28d": 0, "spend_28d_usd": 0.0},
        )
        h_ent["turns_28d"] += 1
        h_ent["tokens_28d"] += turn_tok
        h_ent["spend_28d_usd"] = round(h_ent["spend_28d_usd"] + turn_usd, 4)
        events.append((ts, turn_tok, turn_usd, h_name))

    picked_bursts, peak_5h, ge_25, ge_60 = _extract_non_overlapping_5h_bursts(events)
    active_slots_7d, idle_slots_7d = _compute_7d_slot_occupancy(events, eff_now)

    return {
        "quota_pool": GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
        "plan_family": "Google AI Ultra 7-Agent External Pilot",
        "isolated_from_antigravity": True,
        "harnesses": sorted(by_harness.keys()),
        "by_harness": by_harness,
        "turns_7d": turns_7d,
        "turns_28d": turns_28d,
        "tokens_7d": tokens_7d,
        "tokens_28d": tokens_28d,
        "spend_7d_usd": round(spend_7d, 2),
        "spend_28d_usd": round(spend_28d, 2),
        "peak_5h_burst_usd": peak_5h,
        "bursts_ge_25_usd": ge_25,
        "bursts_ge_60_usd": ge_60,
        "top_5h_bursts": picked_bursts[:5],
        "active_5h_slots_7d": active_slots_7d,
        "idle_5h_slots_7d": idle_slots_7d,
        "total_5h_slots_7d": SLOTS_7D_COUNT,
    }


def compute_subscription_burst_audit(
    *,
    days: int = 28,
    antigravity_brain_dir: Path | None = None,
    claude_projects_dir: Path | None = None,
    now_ts: float | None = None,
    include_benchmarks: bool = True,
    external_pilot_events: list[Any] | None = None,
) -> dict[str, Any]:
    """
    Compute deterministic Subscription Tier & 5-Hour Burst Right-Sizing Audit across
    Google Antigravity and Anthropic Claude Code.
    """
    safe_days = max(1, int(days or 28))
    agy_dir, cl_dir = _resolve_scan_dirs(antigravity_brain_dir, claude_projects_dir)

    use_cache = (
        now_ts is None
        and antigravity_brain_dir is None
        and claude_projects_dir is None
        and external_pilot_events is None
    )
    cache_key = (
        safe_days,
        str(agy_dir or ""),
        str(cl_dir or ""),
        bool(include_benchmarks),
        os.environ.get("WBC_SHIELD_DB_PATH", ""),
    )
    if use_cache:
        cached = _SUB_AUDIT_CACHE.get(cache_key)
        if cached is not None and (time.monotonic() - cached[0]) < _SUB_AUDIT_CACHE_TTL_SEC:
            return cached[1]

    t0 = time.perf_counter()
    eff_now = float(now_ts) if now_ts is not None else time.time()
    cutoff_28d = eff_now - (safe_days * 86400.0)
    cutoff_7d = eff_now - SEVEN_DAYS_SEC
    mtime_floor = cutoff_28d - SEVEN_DAYS_SEC

    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_agy = pool.submit(
            _scan_antigravity_bursts,
            agy_dir,
            cutoff_28d=cutoff_28d,
            cutoff_7d=cutoff_7d,
            mtime_floor=mtime_floor,
            eff_now=eff_now,
            include_benchmarks=include_benchmarks,
        )
        fut_cl = pool.submit(
            _scan_claude_code_bursts,
            cl_dir,
            cutoff_28d=cutoff_28d,
            cutoff_7d=cutoff_7d,
            mtime_floor=mtime_floor,
            eff_now=eff_now,
            include_benchmarks=include_benchmarks,
        )
        fut_shield = pool.submit(_query_wbc_shield_runway)
        agy_summary, agy_events = fut_agy.result()
        cl_summary, cl_events = fut_cl.result()
        shield_info = fut_shield.result()

    all_events = agy_events + cl_events
    comb_bursts, comb_peak_5h, comb_ge_25, comb_ge_60 = _extract_non_overlapping_5h_bursts(
        all_events
    )
    comb_active_slots, comb_idle_slots = _compute_7d_slot_occupancy(all_events, eff_now)
    pilot_summary = _summarize_external_pilot_bursts(
        external_pilot_events,
        cutoff_28d=cutoff_28d,
        cutoff_7d=cutoff_7d,
        eff_now=eff_now,
    )

    runway_mult = shield_info["subscription_runway_mult"]

    total_7d_usd = round(
        agy_summary["spend_7d_usd"] + cl_summary["spend_7d_usd"], 2
    )
    total_28d_usd = round(
        agy_summary["spend_28d_usd"] + cl_summary["spend_28d_usd"], 2
    )
    total_real_28d_usd = round(
        agy_summary["real_work_spend_28d_usd"] + cl_summary["real_work_spend_28d_usd"], 2
    )

    summary_headline = (
        f"WBC {runway_mult:.1f}x 5h runway • "
        f"Antigravity: {agy_summary['verdict']} "
        f"(${agy_summary['spend_7d_usd']:,.2f}/7d, ${agy_summary['peak_5h_burst_usd']:,.2f} peak 5h) • "
        f"Claude Code: {cl_summary['verdict']} "
        f"(${cl_summary['spend_7d_usd']:,.2f}/7d, ${cl_summary['peak_5h_burst_usd']:,.2f} peak 5h)"
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report: dict[str, Any] = {
        "days": safe_days,
        "generated_at": _format_iso_utc(eff_now),
        "now_ts": round(eff_now, 3),
        "include_benchmarks": bool(include_benchmarks),
        "elapsed_ms": elapsed_ms,
        "summary_headline": summary_headline,
        "subscription_runway_mult": runway_mult,
        "quota_multiplier_est": runway_mult,
        "cumulative_tokens_saved": shield_info["cumulative_tokens_saved"],
        "direct_tokens_saved": shield_info["direct_tokens_saved"],
        "api_dollars_saved_est": shield_info["api_dollars_saved_est"],
        "wbc_shield": shield_info,
        "antigravity": agy_summary,
        "claude_code": cl_summary,
        GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID: pilot_summary,
        "combined": {
            "turns_7d": agy_summary["turns_7d"] + cl_summary["turns_7d"],
            "turns_28d": agy_summary["turns_28d"] + cl_summary["turns_28d"],
            "tokens_7d": agy_summary["tokens_7d"] + cl_summary["tokens_7d"],
            "tokens_28d": agy_summary["tokens_28d"] + cl_summary["tokens_28d"],
            "spend_7d_usd": total_7d_usd,
            "spend_28d_usd": total_28d_usd,
            "real_work_spend_28d_usd": total_real_28d_usd,
            "peak_5h_burst_usd": comb_peak_5h,
            "bursts_ge_25_usd": comb_ge_25,
            "bursts_ge_60_usd": comb_ge_60,
            "active_5h_slots_7d": comb_active_slots,
            "idle_5h_slots_7d": comb_idle_slots,
            "total_5h_slots_7d": SLOTS_7D_COUNT,
            "top_5h_bursts": comb_bursts[:5],
        },
        "top_5h_bursts": comb_bursts[:5],
    }

    if use_cache:
        _SUB_AUDIT_CACHE[cache_key] = (time.monotonic(), report)
    return report


def _fmt_tok_short(tokens: int) -> str:
    if tokens >= 1_000_000_000:
        return f"{tokens / 1_000_000_000:.2f}B"
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2f}M"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}K"
    return str(tokens)


def format_subscription_verdict_badge(verdict: str) -> str:
    """Format a compact <=18-char verdict badge for scorecard tables."""
    mapping = {
        "KEEP_ULTRA_20X": "KEEP ULTRA 20X",
        "DOWNGRADE_SAFE_ULTRA_5X": "SAFE -> $100 5X",
        "DOWNGRADE_SAFE_PRO": "SAFE -> $20 PRO",
        "KEEP_MAX_20X": "KEEP MAX 20X",
        "DOWNGRADE_SAFE_MAX_5X": "SAFE -> $100 5X",
        "INACTIVE": "INACTIVE ($0)",
    }
    return mapping.get(str(verdict or "").upper(), str(verdict or "UNKNOWN")[:18])


def _resolve_configured_plan_label(
    harness: str,
    fallback: str,
    subscriptions: list[dict[str, Any]] | None = None,
) -> str:
    """Resolve display label for a harness from user `subscriptions.json` if configured."""
    subs = subscriptions
    if subs is None:
        try:
            from whole_body_compute.finops.universal_spend import load_subscriptions

            raw = load_subscriptions()
            subs = [s for s in raw if isinstance(s, dict)] if isinstance(raw, list) else []
        except Exception:  # noqa: BLE001
            subs = []
    norm_h = str(harness or "").strip().lower().replace("-", "_")
    for sub in subs:
        if sub.get("active") is False:
            continue
        usd = float(sub.get("monthly_usd") or 0.0)
        if usd <= 0.0:
            continue
        harnesses = [
            str(h).strip().lower().replace("-", "_")
            for h in (sub.get("harnesses") or [])
            if str(h).strip()
        ]
        if norm_h in harnesses or (
            norm_h == "grok_build" and ("grok" in harnesses or "grok_bot" in harnesses)
        ):
            name = str(sub.get("name") or "").strip()
            if name:
                return f"{name} (${usd:.0f}/mo)"[:28]
    return fallback


def format_subscription_burst_table(report: dict[str, Any]) -> str:
    """Format terminal scorecard for `body metrics --subscriptions` / `body scorecard --quota`."""
    days = int(report.get("days", 28) or 28)
    agy = report.get("antigravity") or {}
    cl = report.get("claude_code") or {}
    gb = report.get("grok_build") or {}
    comb = report.get("combined") or {}
    configured_subs = report.get("subscriptions")
    subs_list = configured_subs if isinstance(configured_subs, list) else None
    runway = float(report.get("subscription_runway_mult", 1.0) or 1.0)
    cum_saved = int(report.get("cumulative_tokens_saved", 0) or 0)
    dir_saved = int(report.get("direct_tokens_saved", 0) or 0)
    usd_saved = float(report.get("api_dollars_saved_est", 0.0) or 0.0)
    metered_28d = float(comb.get("spend_28d_usd", 0.0) or 0.0)
    metered_7d = float(comb.get("spend_7d_usd", 0.0) or 0.0)
    bursts = list(report.get("top_5h_bursts") or comb.get("top_5h_bursts") or [])

    lines = [
        "",
        "═" * 106,
        f"  💳 WHOLE BODY COMPUTE - SUBSCRIPTION TIER & 5-HOUR BURST RIGHT-SIZING AUDIT ({days}D / 7D)",
        f"  Generated: {report.get('generated_at', '')}  |  Tier 0 Latency: {float(report.get('elapsed_ms', 0.0)):.1f}ms ($0.00)",
        "═" * 106,
        (
            f"  🛡️  WBC Shield Runway: {runway:.2f}x before 5h cap  │  "
            f"Shielded: {_fmt_tok_short(cum_saved)} cum ({_fmt_tok_short(dir_saved)} direct, ~${usd_saved:,.2f})  │  "
            f"Metered {days}d: ${metered_28d:,.2f} (7d: ${metered_7d:,.2f})"
        ),
        "─" * 106,
        (
            f"  {'SUBSCRIPTION / HARNESS':<28} │ {'7D SPEND':>10} │ {f'{days}D SPEND':>10} │ "
            f"{'PEAK DAY':>10} │ {'PEAK 5H':>9} │ {'>=$25':>5} │ {'IDLE 5H':>8} │ {'VERDICT':<16}"
        ),
        "─" * 106,
    ]

    rows: list[tuple[str, dict[str, Any]]] = [
        (
            _resolve_configured_plan_label("antigravity", "Google AI Ultra / Antigravity", subs_list),
            agy,
        ),
        (
            _resolve_configured_plan_label("claude_code", "Claude Max / Claude Code", subs_list),
            cl,
        ),
    ]
    if gb:
        rows.append(
            (_resolve_configured_plan_label("grok_build", "SuperGrok / Grok Build", subs_list), gb)
        )

    for label, h_data in rows:
        s7 = f"${float(h_data.get('spend_7d_usd', 0.0)):,.2f}"
        s28 = f"${float(h_data.get('spend_28d_usd', 0.0)):,.2f}"
        pday = f"${float(h_data.get('peak_day_usd', 0.0)):,.2f}"
        p5h = f"${float(h_data.get('peak_5h_burst_usd', 0.0)):,.2f}"
        b25 = str(int(h_data.get("bursts_ge_25_usd", 0) or 0))
        idle_s = f"{int(h_data.get('idle_5h_slots_7d', SLOTS_7D_COUNT))}/{int(h_data.get('total_5h_slots_7d', SLOTS_7D_COUNT))}"
        v_badge = format_subscription_verdict_badge(str(h_data.get("verdict", "")))
        lines.append(
            f"  {label:<28} │ {s7:>10} │ {s28:>10} │ {pday:>10} │ {p5h:>9} │ {b25:>5} │ {idle_s:>8} │ {v_badge:<16}"
        )

    lines.extend(
        [
            "─" * 106,
            f"  • Antigravity Rationale: {agy.get('rationale', '')}",
            f"  • Claude Code Rationale: {cl.get('rationale', '')}",
            "─" * 106,
            "  ⚡ TOP 5 NON-OVERLAPPING 5-HOUR BURST WINDOWS",
            f"  {'RANK':<6} │ {'WINDOW START (UTC)':<22} │ {'HARNESS':<14} │ {'TURNS':>8} │ {'TOKENS':>12} │ {'API-EQUIV USD':>14}",
            "─" * 106,
        ]
    )

    if bursts:
        for idx, b in enumerate(bursts[:5], start=1):
            h_name = str(b.get("harness") or "antigravity")
            t_cnt = int(b.get("turns", 0) or 0)
            tok_s = _fmt_tok_short(int(b.get("tokens", 0) or 0))
            usd_s = f"${float(b.get('spend_usd', 0.0)):,.2f}"
            start_s = str(b.get("start_iso", ""))
            lines.append(
                f"  #{idx:<5} │ {start_s:<22} │ {h_name:<14} │ {t_cnt:>8,} │ {tok_s:>12} │ {usd_s:>14}"
            )
    else:
        lines.append("  (No metered 5-hour bursts recorded in the current window)")

    lines.extend(["═" * 106, ""])
    return "\n".join(lines)
