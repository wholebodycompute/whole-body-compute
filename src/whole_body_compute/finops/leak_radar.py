"""Zero-LLM Active Token Leak Radar for Whole Body Compute FinOps."""

from __future__ import annotations

import datetime
import json
import logging
import os
import socket
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_is_testing

_LOG = logging.getLogger(__name__)
_TAIL_MAX_BYTES = 12 * 1024 * 1024
_DAY_SECONDS = 86400.0
_WEEK_SECONDS = 7.0 * _DAY_SECONDS
_EDIT_KEYWORDS = ("edit", "write", "replace", "patch")
_CLOUD_SKIP_TIERS = frozenset({"local", "local_metal", "tier0", "on_device"})
_LOCAL_TIERS = frozenset({"local", "local_metal", "on_device"})
_BINARY_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".heic", ".heif", ".bmp", ".ico", ".tiff", ".tif", ".psd",
    ".mp4", ".mov", ".webm", ".mkv", ".avi",
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac",
    ".pdf", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".dmg", ".pkg", ".whl",
    ".so", ".dylib", ".dll", ".exe", ".pyc", ".pyo",
    ".db", ".sqlite", ".sqlite3", ".safetensors", ".gguf", ".bin",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
})
_MCP_SERVERS_TTL_SEC = 60.0
_ACTIVE_LEAKS_TTL_SEC = 30.0
_MODULARIZED_BUNDLE_SOURCES: dict[str, tuple[str, bool]] = {
    "body_telemetry.html": ("site/telemetry_src/", False),
    "index.html": ("site/index_src/", True),
}
_ZERO_TRIM_ELIGIBLE_TOOLS = frozenset({
    "run_command", "bash", "shell", "execute_command", "developer__shell", "sh", "zsh",
    "grep_search", "grep", "find_by_name", "glob", "list_dir", "ls",
    "call_mcp_tool", "execute_sql", "query_database", "list_resources", "read_resource",
    "read_url_content", "webfetch", "web_fetch", "fetch_web_page",
    "take_snapshot", "browser_snapshot",
})
_ZERO_TRIM_ELIGIBLE_SUBSTRINGS = (
    "snapshot", "execute_sql", "query_database", "read_resource", "list_resources", "webfetch", "fetch_web",
)
_WBC_COMPACT_MCP_MARKERS = ("local_scout", "open_local_agents", "wbc_receipt")
_LEAK_CACHE_LOCK = threading.Lock()
_MCP_SERVERS_CACHE: tuple[float, list[dict[str, Any]]] | None = None
_ACTIVE_LEAKS_CACHE: dict[tuple[str, int], tuple[float, list[dict[str, Any]]]] = {}


def _modularized_bundle_src_dir(target: str, basename: str) -> str | None:
    entry = _MODULARIZED_BUNDLE_SOURCES.get(basename)
    if entry is None:
        return None
    src_rel, require_exists = entry
    if not require_exists:
        return src_rel
    src_name = Path(src_rel).name
    if (Path(target).parent / src_name).is_dir():
        return src_rel
    return None


def _invalidate_leak_cache() -> None:
    with _LEAK_CACHE_LOCK:
        _ACTIVE_LEAKS_CACHE.clear()


def _resolve_finops_dir() -> Path:
    from whole_body_compute.finops.universal_spend import resolve_wbc_finops_dir

    return Path(resolve_wbc_finops_dir())


def _load_mcp_servers() -> list[dict[str, Any]]:
    global _MCP_SERVERS_CACHE
    use_cache = not wbc_is_testing()
    now_mono = time.monotonic()
    if use_cache:
        with _LEAK_CACHE_LOCK:
            if _MCP_SERVERS_CACHE is not None and (now_mono - _MCP_SERVERS_CACHE[0]) < _MCP_SERVERS_TTL_SEC:
                return list(_MCP_SERVERS_CACHE[1])
    servers_out: list[dict[str, Any]] = []
    try:
        from whole_body_compute.telemetry.skills_telemetry import audit_skills

        data = audit_skills()
        if isinstance(data, dict):
            servers = data.get("mcp_audit", {}).get("servers", [])
            if isinstance(servers, list):
                servers_out = [s for s in servers if isinstance(s, dict)]
    except (ImportError, OSError, ValueError, TypeError, AttributeError) as exc:
        _LOG.debug("audit_skills unavailable: %s", exc)
    if use_cache:
        with _LEAK_CACHE_LOCK:
            _MCP_SERVERS_CACHE = (now_mono, list(servers_out))
    return servers_out


def _resolve_state_path(*, state_path: Path | str | None = None, data_dir: Path | str | None = None) -> Path:
    if state_path is not None:
        return Path(state_path)
    if env_path := os.environ.get("WBC_LEAK_RADAR_STATE_PATH", "").strip():
        return Path(env_path)
    if data_dir is not None:
        return Path(data_dir) / "leak_radar_state.json"
    return Path.home() / ".whole_body_compute" / "leak_radar_state.json"


def _load_state(path: Path) -> dict[str, Any]:
    try:
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("dismissed"), dict):
                return {"version": 1, "dismissed": dict(raw["dismissed"])}
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        _LOG.debug("leak_radar state load fallback: %s", exc)
    return {"version": 1, "dismissed": {}}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(path.parent), prefix=".leak_radar_state_", suffix=".tmp", delete=False
        ) as fh:
            tmp_name = fh.name
            json.dump(state, fh, indent=2, sort_keys=True)
            fh.flush()
        os.replace(tmp_name, path)
    except Exception:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _fmt_tok_day(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"~{tokens / 1_000_000:.1f}M tok/day"
    if tokens >= 1_000:
        return f"~{round(tokens / 1_000):d}K tok/day"
    return f"~{tokens:d} tok/day"


def _leak_card(
    leak_id: str,
    category: str,
    title: str,
    why: str,
    fix_cmd: str,
    severity: str,
    est_tokens: int,
    metric_value: float,
    fix_prompt: str = "",
) -> dict[str, Any]:
    return {
        "id": leak_id, "category": category, "title": title, "impact_label": _fmt_tok_day(est_tokens),
        "why": why, "fix_cmd": fix_cmd, "fix_prompt": fix_prompt, "severity": severity,
        "estimated_tokens_per_day": est_tokens, "metric_value": metric_value,
    }


def _tail_read_jsonl(path: Path, max_bytes: int = _TAIL_MAX_BYTES) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
                fh.readline()
            for raw_line in fh:
                if not (line := raw_line.strip()):
                    continue
                try:
                    ev = json.loads(line)
                    if isinstance(ev, dict):
                        events.append(ev)
                except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
                    _LOG.debug("skipping malformed audit line")
    except OSError:
        return []
    return events


def _is_binary_path(path_str: str) -> bool:
    return Path(path_str).suffix.lower() in _BINARY_EXTENSIONS


def _count_file_lines(path_str: str, cache: dict[str, int | None]) -> int | None:
    if path_str in cache:
        return cache[path_str]
    lines: int | None = None
    if not _is_binary_path(path_str):
        try:
            if (p := Path(path_str)).is_file():
                with p.open("rb") as fh:
                    head = fh.read(8192)
                    if b"\x00" not in head:
                        fh.seek(0)
                        lines = sum(1 for _ in fh)
        except OSError:
            lines = None
    cache[path_str] = lines
    return lines


def _safe_int(val: Any) -> int:
    try:
        return int(float(val or 0))
    except (TypeError, ValueError):
        return 0


def _is_bounded_slice_event(ev: dict[str, Any]) -> bool:
    if ev.get("bounded_slice_read") or ev.get("read_auto_sliced"):
        return True
    return "sh bounded-read fast-path" in str(ev.get("reason") or "")


def _is_zero_trim_eligible_tool(tool: str) -> bool:
    """Return True only for output-heavy tools expected to be post-trimmed (excludes read/edit/control/WBC tools)."""
    low = tool.strip().lower()
    if not low or any(m in low for m in _WBC_COMPACT_MCP_MARKERS):
        return False
    if low in _ZERO_TRIM_ELIGIBLE_TOOLS or low.startswith(("mcp_", "mcp:")):
        return True
    return any(k in low for k in _ZERO_TRIM_ELIGIBLE_SUBSTRINGS)


def _detect_from_immune_audit(events: list[dict[str, Any]], now: float) -> list[dict[str, Any]]:
    since_24h = now - _DAY_SECONDS
    midnight_ts = datetime.datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    line_cache: dict[str, int | None] = {}
    monolith_stats: dict[str, dict[str, Any]] = {}
    tool_stats: dict[str, dict[str, int]] = {}
    post_ts: dict[tuple[str, str, str], list[float]] = {}

    for ev in events:
        try:
            ts = float(ev.get("timestamp") or 0.0)
        except (TypeError, ValueError):
            continue
        if ts <= 0.0 or (now - ts) > _DAY_SECONDS:
            continue
        phase, tool = str(ev.get("phase") or "").lower(), str(ev.get("tool") or "").strip()
        target, cid = str(ev.get("target") or "").strip(), str(ev.get("conversation_id") or "").strip()

        if (
            ts >= since_24h
            and phase == "pre"
            and target
            and ("read" in tool.lower() or "view" in tool.lower())
            and not _is_binary_path(target)
        ):
            lines = _count_file_lines(target, line_cache)
            if lines is None:
                lines = _safe_int(ev.get("target_lines") or ev.get("file_lines")) or None
            if lines is not None and lines > 750:
                ent = monolith_stats.setdefault(
                    target,
                    {
                        "unbounded_count": 0,
                        "unbounded_convs": set(),
                        "slice_count": 0,
                        "slice_convs": set(),
                        "lines": lines,
                    },
                )
                ent["lines"] = max(ent["lines"], lines)
                if _is_bounded_slice_event(ev):
                    ent["slice_count"] += 1
                    if cid:
                        ent["slice_convs"].add(cid)
                else:
                    ent["unbounded_count"] += 1
                    if cid:
                        ent["unbounded_convs"].add(cid)

        if ts >= midnight_ts and tool:
            t_ent = tool_stats.setdefault(tool, {"post": 0, "pre": 0, "trimmed": 0})
            if phase == "post":
                t_ent["post"] += 1
                # Shell fast-path post hooks log integer-second timestamps (`%s.0`),
                # so parallel calls on the same file within 1s cannot be distinguished at 0.25s resolution.
                if not (ev.get("fast_path") is True and ts.is_integer()):
                    post_ts.setdefault((cid, tool, target[:80]), []).append(ts)
            elif phase == "pre":
                t_ent["pre"] += 1
            if (
                ev.get("post_output_sliced") or ev.get("shell_auto_healed")
                or ev.get("auto_healed") or _safe_int(ev.get("direct_tokens_saved")) > 0
            ):
                t_ent["trimmed"] += 1

    leaks: list[dict[str, Any]] = []
    monolith_by_id: dict[str, dict[str, Any]] = {}
    for target, st in monolith_stats.items():
        u_count = st["unbounded_count"]
        u_convs = len(st["unbounded_convs"])
        s_count = st["slice_count"]
        total_count = u_count + s_count
        total_convs = len(st["unbounded_convs"] | st["slice_convs"])
        lines = st["lines"]
        basename = Path(target).name or target
        display_path = target
        for marker in ("/src/", "/site/", "/scripts/", "/tests/"):
            if marker in target:
                display_path = target.split(marker, 1)[1]
                display_path = f"{marker.strip('/')}/{display_path}"
                break

        cand: dict[str, Any] | None = None
        lid = ""
        est = 0
        src_dir = _modularized_bundle_src_dir(target, basename)
        if (u_count >= 15 and u_convs >= 3) or (lines > 750 and u_count >= 6 and u_convs >= 2):
            est = int(u_count * max(lines - 160, 400) * 8)
            lid = f"hot_monolith_read:{basename}"
            fix_cmd = f'body scout "{display_path}" -q "summarize target section"'
            if src_dir:
                fix_prompt = (
                    f"Whole Body Compute flagged an active token leak on `{display_path}` ({lines}L, read {u_count}x across {u_convs} threads "
                    f"in 24h, {_fmt_tok_day(est)}). Decide if this is worth fixing before making changes. "
                    f"This file is already modularized under `{src_dir}`. If worth doing, add or tighten a "
                    f"`pre_tool` read-guard redirect (and/or AGENTS rule) so agents read `{src_dir}*` instead "
                    f"of the bundled `{display_path}`, then run tests and confirm the smoke check passes."
                )
            else:
                fix_prompt = (
                    f"Whole Body Compute flagged an active token leak on `{display_path}` ({lines}L, read {u_count}x across {u_convs} threads "
                    f"in 24h, {_fmt_tok_day(est)}). Decide if this is worth fixing before making changes. "
                    f"If worth doing, use `local_scout` (`{fix_cmd}`) to map its responsibilities, then either split it into "
                    "cohesive modules under <=750L or add a `pre_tool` / AGENTS hot-map redirect so future threads stop "
                    "full-reading it. Verify with targeted pytest and ruff."
                )
            cand = _leak_card(
                lid, "monolith_read", f"Hot monolith read ({basename})",
                f"{basename} ({lines}L) read {u_count}x across {u_convs} threads in 24h",
                fix_cmd,
                "high" if (u_count >= 30 or est >= 200_000) else "warn", est, float(u_count),
                fix_prompt=fix_prompt,
            )
        # Require >1000L for slice-churn alerts (above the 800L single-read window) so borderline ~751-1000L files stay quiet.
        elif lines > 1000 and total_count >= 12 and total_convs >= 4:
            extra_slices = max(total_count - total_convs, 1)
            est = int(u_count * max(lines - 160, 400) * 8 + extra_slices * 2400 + s_count * 600)
            lid = f"hot_monolith_churn:{basename}"
            fix_cmd = f'body scout "{display_path}" -q "map module boundaries"'
            why = (
                f"{basename} ({lines}L) hit {total_count} reads ({s_count} sliced, {u_count} full) across {total_convs} threads in 24h"
                if u_count > 0
                else f"{basename} ({lines}L) sliced {s_count}x across {total_convs} threads in 24h"
            )
            if src_dir:
                fix_prompt = (
                    f"Whole Body Compute flagged multi-slice churn on `{display_path}` ({lines}L, {total_count} reads across {total_convs} threads "
                    f"in 24h, {_fmt_tok_day(est)}). Decide if this is worth fixing before making changes. "
                    f"This file is already modularized under `{src_dir}`. If worth doing, add or tighten a "
                    f"`pre_tool` read-guard redirect (and/or AGENTS rule) so agents read `{src_dir}*` instead "
                    f"of the bundled `{display_path}`, then run tests and confirm the smoke check passes."
                )
            else:
                fix_prompt = (
                    f"Whole Body Compute flagged multi-slice churn on `{display_path}` ({lines}L, {total_count} reads across {total_convs} threads "
                    f"in 24h, {_fmt_tok_day(est)}). Decide if this is worth fixing before making changes. "
                    f"If worth doing, use `local_scout` (`{fix_cmd}`) to map its responsibilities, split it into cohesive "
                    "modules under <=750L behind a backward-compatible facade, and verify with targeted pytest and ruff."
                )
            cand = _leak_card(
                lid,
                "monolith_churn",
                f"Hot monolith slice-churn ({basename})",
                why,
                fix_cmd,
                "high" if (total_count >= 30 or est >= 100_000) else "warn",
                est,
                float(total_count),
                fix_prompt=fix_prompt,
            )

        if cand is not None and (lid not in monolith_by_id or est > monolith_by_id[lid]["estimated_tokens_per_day"]):
            monolith_by_id[lid] = cand
    leaks.extend(monolith_by_id.values())

    for tool, st in tool_stats.items():
        if not _is_zero_trim_eligible_tool(tool):
            continue
        calls = st["post"] if st["post"] > 0 else st["pre"]
        if calls >= 100 and st["trimmed"] == 0:
            leaks.append(_leak_card(
                f"zero_trim_tool:{tool}", "hook_trimming", f"Zero-trim tool ({tool})",
                f"{tool} ran {calls} calls today with 0% hook trimming", "body doctor --fix-hooks",
                "high" if calls >= 250 else "warn", int(calls * 250), float(calls),
                fix_prompt=(
                    f"Whole Body Compute flagged a zero-trim tool leak on `{tool}` ({calls} calls today with 0% hook trimming). "
                    "Decide if this is worth fixing before making changes. If worth doing, run `body doctor --fix-hooks`, "
                    f"inspect why the post-tool immune hook is not trimming `{tool}` outputs, fix the hook registration "
                    "or slicer matcher, and verify with pytest."
                ),
            ))

    dup_count = 0
    for ts_list in post_ts.values():
        if len(ts_list) >= 2:
            ts_list.sort()
            dup_count += sum(1 for i in range(1, len(ts_list)) if 0.0 <= ts_list[i] - ts_list[i - 1] < 0.25)
    if dup_count >= 20:
        leaks.append(_leak_card(
            "duplicate_post_hooks", "hook_duplicates", f"Duplicate post hooks ({dup_count})",
            f"{dup_count} duplicate post-tool hook events <0.25s apart today", "body doctor --fix-hooks",
            "high" if dup_count >= 50 else "warn", int(dup_count * 300), float(dup_count),
            fix_prompt=(
                f"Whole Body Compute flagged duplicate post-tool hook firing ({dup_count} duplicates <0.25s apart today). "
                "Decide if this is worth fixing before making changes. If worth doing, run `body doctor --fix-hooks`, "
                "check both workspace and global hook configs for duplicate `body-immune-hook` entries while preserving "
                "custom user hooks, and verify."
            ),
        ))
    return leaks


def _detect_unused_mcp(servers: list[dict[str, Any]], now: float) -> list[dict[str, Any]]:
    leaks: list[dict[str, Any]] = []
    for srv in servers:
        if not (name := str(srv.get("name") or "").strip()):
            continue
        tokens, total_calls = _safe_int(srv.get("tokens")), _safe_int(srv.get("total_calls"))
        try:
            last_used_ts = float(srv.get("last_used_ts") or 0.0)
        except (TypeError, ValueError):
            last_used_ts = 0.0
        if tokens >= 2000 and (total_calls < 2 or last_used_ts == 0.0 or (now - last_used_ts) > _WEEK_SECONDS):
            leaks.append(_leak_card(
                f"unused_mcp:{name}", "unused_mcp", f"Unused MCP ({name})",
                f"{name} injects {tokens:,} Turn-0 tokens with {total_calls} calls in 7d",
                f"body skills prune-mcp {name}", "high" if tokens >= 5000 else "warn",
                int(tokens * 40), float(tokens),
                fix_prompt=(
                    f"Whole Body Compute flagged an unused MCP token leak for `{name}` ({tokens:,} Turn-0 tokens, {total_calls} calls in 7d). "
                    f"Decide if this is worth doing before making changes. Check whether `{name}` is still needed; if not, "
                    f"run `body skills prune-mcp {name}` or directly edit the MCP settings/config file to disable `{name}` "
                    f"(preserving the entry so it can be re-enabled later) instead of instructing the user to open Settings manually, "
                    "then confirm the Turn-0 token savings."
                ),
            ))
    return leaks


def _is_local_scout_warm() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 9379), timeout=0.05):
            return True
    except OSError:
        return False


def _detect_local_idle_cloud_edits(db_path: Path, now: float, *, local_scout_warm: bool | None) -> list[dict[str, Any]]:
    warm = _is_local_scout_warm() if local_scout_warm is None else bool(local_scout_warm)
    if not warm or not db_path.is_file():
        return []
    today_local = datetime.datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    cloud_edits = local_offloads = 0
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = conn.execute(
            "SELECT tool_name, execution_tier FROM agent_action_ledger WHERE date_str = ?", (today_local,)
        ).fetchall()
        for tool_name, execution_tier in rows:
            tn, tier = str(tool_name or "").lower(), str(execution_tier or "").lower()
            if any(k in tn for k in _EDIT_KEYWORDS) and tier not in _CLOUD_SKIP_TIERS:
                cloud_edits += 1
            if tier in _LOCAL_TIERS:
                local_offloads += 1
    except sqlite3.Error:
        return []
    finally:
        if conn is not None:
            conn.close()
    if cloud_edits >= 25 and local_offloads == 0:
        return [_leak_card(
            "local_idle_cloud_edits", "local_offload_idle", f"Local Metal idle ({cloud_edits} cloud edits)",
            f":9379 local Metal is warm with 0 offloads while {cloud_edits} cloud edits ran today",
            "body implement", "high" if cloud_edits >= 50 else "warn", int(cloud_edits * 3500), float(cloud_edits),
            fix_prompt=(
                f"Whole Body Compute flagged that local Metal (:9379) is warm with 0 offloads while {cloud_edits} cloud edits ran today. "
                "Decide if this is worth acting on before changing workflow. If appropriate, route routine 1-file edits "
                "and fix loops through `wbc-local-coder` (`body implement`) or `body loop` instead of cloud edit retries."
            ),
        )]
    return []


def detect_active_leaks(
    *, data_dir: Path | str | None = None, state_path: Path | str | None = None, now_ts: float | None = None,
    local_scout_warm: bool | None = None, mcp_servers: list[dict[str, Any]] | None = None,
    immune_audit_path: Path | str | None = None, analytics_db_path: Path | str | None = None, max_results: int = 3,
) -> list[dict[str, Any]]:
    now = time.time() if now_ts is None else float(now_ts)
    base_dir = Path(data_dir) if data_dir is not None else _resolve_finops_dir()
    can_cache = (
        not wbc_is_testing()
        and state_path is None
        and local_scout_warm is None
        and mcp_servers is None
        and immune_audit_path is None
        and analytics_db_path is None
    )
    cache_key = (str(base_dir), max(0, int(max_results)))
    now_mono = time.monotonic()
    if can_cache:
        with _LEAK_CACHE_LOCK:
            cached = _ACTIVE_LEAKS_CACHE.get(cache_key)
            if cached is not None and (now_mono - cached[0]) < _ACTIVE_LEAKS_TTL_SEC:
                return [dict(item) for item in cached[1]]
    audit_path = Path(immune_audit_path) if immune_audit_path is not None else base_dir / "immune_audit.jsonl"
    db_path = Path(analytics_db_path) if analytics_db_path is not None else base_dir / "analytics.db"
    servers = _load_mcp_servers() if mcp_servers is None else mcp_servers

    warm = _is_local_scout_warm() if local_scout_warm is None else bool(local_scout_warm)
    raw = [
        *_detect_from_immune_audit(_tail_read_jsonl(audit_path), now),
        *_detect_unused_mcp(servers, now),
        *_detect_local_idle_cloud_edits(db_path, now, local_scout_warm=warm),
    ]
    resolved_state = _resolve_state_path(state_path=state_path, data_dir=data_dir)
    state = _load_state(resolved_state)
    dismissed: dict[str, Any] = state["dismissed"]
    raw_ids = {item["id"] for item in raw}
    stale = [
        lid for lid in list(dismissed)
        if lid not in raw_ids
        and not (lid == "local_idle_cloud_edits" and not warm)
        and not (lid.startswith("unused_mcp:") and not servers)
    ]
    if stale:
        for lid in stale:
            del dismissed[lid]
        _write_state(resolved_state, state)

    active = [
        item for item in raw
        if not (isinstance(dismissed.get(item["id"]), dict) and now < float(dismissed[item["id"]].get("cooldown_until") or 0.0))
    ]
    active.sort(key=lambda item: (-int(item["estimated_tokens_per_day"]), item["id"]))
    result = active[: max(0, int(max_results))]
    if can_cache:
        with _LEAK_CACHE_LOCK:
            _ACTIVE_LEAKS_CACHE[cache_key] = (now_mono, [dict(item) for item in result])
    return result


def dismiss_leak(
    leak_id: str, *, cooldown_seconds: float = 86400.0, state_path: Path | str | None = None,
    data_dir: Path | str | None = None, now_ts: float | None = None, metric_value: float | None = None,
) -> dict[str, Any]:
    now = time.time() if now_ts is None else float(now_ts)
    resolved = _resolve_state_path(state_path=state_path, data_dir=data_dir)
    state = _load_state(resolved)
    state["dismissed"][leak_id] = {
        "dismissed_at": now, "cooldown_until": now + float(cooldown_seconds), "metric_value": metric_value,
    }
    _write_state(resolved, state)
    _invalidate_leak_cache()
    return state


def undismiss_leak(
    leak_id: str, *, state_path: Path | str | None = None, data_dir: Path | str | None = None,
) -> dict[str, Any]:
    resolved = _resolve_state_path(state_path=state_path, data_dir=data_dir)
    state = _load_state(resolved)
    if leak_id in state["dismissed"]:
        del state["dismissed"][leak_id]
        _write_state(resolved, state)
        _invalidate_leak_cache()
    return state


def format_leaks_summary_line(leaks: list[dict[str, Any]]) -> str:
    if not leaks:
        return ""
    return f"Active Leaks ({len(leaks)}): " + ", ".join(str(x.get("title") or x.get("id") or "leak") for x in leaks)
