"""
Blood-Brain Barrier (Organ 05): Pre/Post Immune Gate Scorecard, Bicameral Compute Split & OrganImmuneSystem Facade.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.organs.immune_shell import (
    DB_RESOURCE_WEB_BROWSER_TOOL_NAMES,
    READ_TOOL_NAMES,
    SEARCH_DIR_TOOL_NAMES,
    SHELL_TOOL_NAMES,
    WRITE_EDIT_TOOL_NAMES,
    inspect_shell_command_bloat,
    parse_window_to_seconds,
)
from whole_body_compute.organs.immune_slicers import (
    _get_audit_log_path,
    rotate_immune_audit_log,
    slice_post_tool_output_buffer,
)
from whole_body_compute.organs.immune_vascular import (
    AntibodyRegistry,
    _wbc_hermetic_path_env,
)


def _has_explicit_audit_env() -> bool:
    p = _wbc_hermetic_path_env("WBC_IMMUNE_AUDIT_PATH", expanduser=False)
    return p is not None and "wbc_hermetic" not in str(p)


def compute_percentage_split(
    local_ops: int, subagent_ops: int, cloud_ops: int
) -> Tuple[int, int, int]:
    """
    Compute integer percentages for Bicameral Compute Split that always sum to exactly 100%
    using the Largest Remainder Method (Hare-Niemeyer method).
    When total_ops == 0, returns honest cold-start (0, 0, 0).
    """
    total = local_ops + subagent_ops + cloud_ops
    if total <= 0:
        return 0, 0, 0

    raw = [
        (local_ops / total) * 100.0,
        (subagent_ops / total) * 100.0,
        (cloud_ops / total) * 100.0,
    ]
    floors = [int(math.floor(x)) for x in raw]
    remainder = 100 - sum(floors)

    diffs = [(raw[i] - floors[i], i) for i in range(3)]
    diffs.sort(reverse=True, key=lambda x: x[0])

    for _, idx in diffs[:remainder]:
        floors[idx] += 1

    return floors[0], floors[1], floors[2]


def _classify_bicameral_event(e: Dict[str, Any]) -> Optional[str]:
    """
    Classify a single audit pre-event into `"local"`, `"subagent"`, `"cloud"`, or `None` (no-op heartbeat).
    Normalizes multi-harness tool aliases across Antigravity and Claude Code.
    """
    subagent_tool_names = {"invoke_subagent", "send_message", "manage_subagents", "task", "agent"}
    read_low_names = {x.lower() for x in READ_TOOL_NAMES}
    write_edit_low_names = {x.lower() for x in WRITE_EDIT_TOOL_NAMES}
    shell_low_names = {x.lower() for x in SHELL_TOOL_NAMES}
    search_dir_low_names = {x.lower() for x in SEARCH_DIR_TOOL_NAMES}
    db_web_browser_low_names = {x.lower() for x in DB_RESOURCE_WEB_BROWSER_TOOL_NAMES} | {
        "search_web",
        "ask_question",
        "call_mcp_tool",
    }
    local_cli_keywords = (
        "whole_body_compute.local",
        "whole_body_compute",
        "local.scout",
        "local.implementer",
        "local.agent_loop",
        "daily_efficiency_audit.py",
        "local_qa.py",
        "vifi",
        "body",
        "scout",
        "implementer",
        "supervisor",
        "agent_loop",
        "rem_sleep",
        "dot_memory",
        "pytest",
        "ruff",
        "git",
    )

    t_name = str(e.get("tool") or "").strip().lower()
    target = str(e.get("target") or "").lower()
    ev_stage = str(e.get("event") or e.get("gate_stage") or "").lower()
    is_slice = bool(
        e.get("read_auto_sliced")
        or ev_stage in ("pre_tool_ast_slicer_block", "pre_tool_auto_slice")
    )
    is_healed = bool(e.get("auto_healed") or int(e.get("em_dash_healed", 0)) > 0)
    is_blocked = (
        e.get("decision") in ("ask", "force_ask", "deny")
        or bool(e.get("context_gate_triggered"))
    )

    if t_name in ("tool", "unknown", "", "pre_invocation") and not (
        is_slice or is_blocked or is_healed
    ):
        return None

    if t_name in subagent_tool_names or "subagent" in t_name:
        return "subagent"
    if is_slice or is_blocked or is_healed:
        return "local"
    if t_name in ("whole_body_compute", "local_scout", "local_implementer", "vifi", "body", "supervisor"):
        return "local"
    if t_name in shell_low_names:
        if any(kw in target for kw in local_cli_keywords):
            return "local"
        if "curl" in target or "http" in target or "api." in target:
            return "cloud"
        return "local"
    if (
        t_name in write_edit_low_names
        or t_name in read_low_names
        or t_name in search_dir_low_names
        or t_name in db_web_browser_low_names
    ):
        return "cloud"
    return "cloud"


_SUBAGENT_IDS_CACHE: Dict[str, Any] = {"ts": 0.0, "sync_ts": 0.0, "ids": set()}


def _get_known_subagent_conv_ids(ttl_sec: float = 30.0, sync_ttl_sec: float = 120.0) -> set[str]:
    """Return known Antigravity subagent conversation IDs from analytics.db (cached)."""
    now = time.time()
    if (now - float(_SUBAGENT_IDS_CACHE.get("ts", 0.0))) < ttl_sec:
        return set(_SUBAGENT_IDS_CACHE.get("ids") or set())
    ids: set[str] = set()
    try:
        from whole_body_compute.core.sqlite_db import connect_sqlite
        from whole_body_compute.subagent_stats import get_analytics_db_path, sync_subagent_runs

        if (now - float(_SUBAGENT_IDS_CACHE.get("sync_ts", 0.0))) >= sync_ttl_sec:
            try:
                sync_subagent_runs()
                _SUBAGENT_IDS_CACHE["sync_ts"] = now
            except Exception:
                pass
        db_path = get_analytics_db_path()
        if db_path.exists():
            with connect_sqlite(db_path, readonly=True, busy_timeout_ms=2000) as conn:
                rows = conn.execute("SELECT subagent_conv_id FROM subagent_runs").fetchall()
                ids = {str(r[0]) for r in rows if r and r[0]}
    except Exception:
        pass
    _SUBAGENT_IDS_CACHE["ts"] = now
    _SUBAGENT_IDS_CACHE["ids"] = ids
    return set(ids)


def compute_bicameral_split_metrics(
    pre_events: List[Dict[str, Any]],
    window_sec: Optional[float] = None,
    include_transcript_subagents: bool = True,
    subagent_conv_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """
    Compute Bicameral Compute Split metrics (Layer 1 Local $0 vs Layer 2 Subagent vs Layer 3 Cloud).
    Also tracks `local_model_shield_ops` vs `local_cli_ops` so callers can distinguish active
    Local Metal LLM/AST/Foveal offloads from routine shell verification commands.

    Tool calls executed inside known subagent conversations (via `is_subagent`, `subagent_runs`
    lineage in analytics.db, or subagent conversation IDs) that are not Layer 1 local ops are
    attributed to Layer 2 (`subagent_ops`) rather than Layer 3 (`cloud_ops` / Main Cortex).
    """
    local_ops = 0
    local_model_shield_ops = 0
    local_cli_ops = 0
    subagent_ops = 0
    cloud_ops = 0

    if subagent_conv_ids is not None:
        known_subagent_ids = set(subagent_conv_ids)
    elif include_transcript_subagents and not _has_explicit_audit_env():
        known_subagent_ids = _get_known_subagent_conv_ids()
    else:
        known_subagent_ids = set()

    subagent_tool_names = {"invoke_subagent", "send_message", "manage_subagents", "task", "agent"}
    cloud_tool_names = {"write_file", "edit_file", "search_web", "ask_question", "call_mcp_tool"}
    local_model_cli_keywords = (
        "whole_body_compute.local",
        "local.scout",
        "local.implementer",
        "local.agent_loop",
        "body scout",
        "body implement",
        "body loop",
        "body eyes",
        "body airlock",
        "vifi voice",
    )
    local_cli_keywords = (
        "whole_body_compute.local",
        "whole_body_compute",
        "local.scout",
        "local.implementer",
        "local.agent_loop",
        "daily_efficiency_audit.py",
        "local_qa.py",
        "vifi",
        "body",
        "scout",
        "implementer",
        "supervisor",
        "agent_loop",
        "rem_sleep",
        "dot_memory",
        "pytest",
        "ruff",
        "git",
    )

    audit_subagent_ops = 0
    for e in pre_events:
        t_name = str(e.get("tool") or "").strip().lower()
        target = str(e.get("target") or "").lower()
        ev_stage = str(e.get("event") or e.get("gate_stage") or "").lower()
        is_slice = bool(
            e.get("read_auto_sliced")
            or ev_stage in ("pre_tool_ast_slicer_block", "pre_tool_auto_slice")
        )
        is_healed = bool(e.get("auto_healed") or int(e.get("em_dash_healed", 0)) > 0)
        is_blocked = (
            e.get("decision") in ("ask", "force_ask", "deny")
            or bool(e.get("context_gate_triggered"))
        )

        if t_name in ("tool", "unknown", "", "pre_invocation") and not (
            is_slice or is_blocked or is_healed or target
        ):
            continue

        cid = str(e.get("conversation_id") or "")
        is_subagent_conv = (
            bool(e.get("is_subagent"))
            or (bool(cid) and cid in known_subagent_ids)
            or (bool(cid) and "subagent" in cid.lower())
        )

        if t_name in subagent_tool_names or "subagent" in t_name:
            subagent_ops += 1
            audit_subagent_ops += 1
        elif is_slice or is_blocked or is_healed:
            local_ops += 1
            local_model_shield_ops += 1
        elif t_name in ("whole_body_compute", "local_scout", "local_implementer", "vifi", "body", "supervisor"):
            local_ops += 1
            local_model_shield_ops += 1
        elif t_name in ("run_command", "bash", "execute_command", "developer__shell"):
            if any(kw in target for kw in local_model_cli_keywords):
                local_ops += 1
                local_model_shield_ops += 1
            elif any(kw in target for kw in local_cli_keywords):
                local_ops += 1
                local_cli_ops += 1
            elif "curl" in target or "http" in target or "api." in target:
                if is_subagent_conv:
                    subagent_ops += 1
                    audit_subagent_ops += 1
                else:
                    cloud_ops += 1
            else:
                local_ops += 1
                local_cli_ops += 1
        elif is_subagent_conv:
            subagent_ops += 1
            audit_subagent_ops += 1
        elif t_name in cloud_tool_names:
            cloud_ops += 1
        elif t_name in ("read_file", "view_file"):
            cloud_ops += 1
        elif t_name in ("tool", "unknown", ""):
            continue
        else:
            cloud_ops += 1

    # Only fall back to parsing actual PLANNER_RESPONSE tool_calls in transcripts when the
    # PreToolUse audit log did not capture subagent tool calls directly (never substring-match raw lines).
    if include_transcript_subagents and audit_subagent_ops == 0 and not _has_explicit_audit_env():
        try:
            brain_dir = Path(os.path.expanduser("~/.gemini/antigravity/brain"))
            if brain_dir.is_dir():
                cutoff_ts = (time.time() - window_sec) if window_sec is not None else (time.time() - 86400.0)
                import glob

                transcript_sub_ops = 0
                for tpath_str in glob.glob(str(brain_dir / "*" / ".system_generated" / "logs" / "transcript.jsonl")):
                    try:
                        mtime = os.path.getmtime(tpath_str)
                        if mtime < cutoff_ts:
                            continue
                        with open(tpath_str, "r", encoding="utf-8", errors="replace") as tf:
                            for tline in tf:
                                if '"PLANNER_RESPONSE"' not in tline:
                                    continue
                                if "invoke_subagent" not in tline and "send_message" not in tline:
                                    continue
                                obj = json.loads(tline)
                                if obj.get("type") != "PLANNER_RESPONSE":
                                    continue
                                for tc in obj.get("tool_calls") or []:
                                    tc_name = str(tc.get("name") or tc.get("tool") or "").lower()
                                    if tc_name in ("invoke_subagent", "send_message"):
                                        transcript_sub_ops += 1
                    except Exception:
                        continue
                subagent_ops = max(subagent_ops, transcript_sub_ops)
        except Exception:
            pass

    total_ops = local_ops + subagent_ops + cloud_ops
    is_live = total_ops > 0

    local_pct, subagent_pct, cloud_pct = compute_percentage_split(
        local_ops, subagent_ops, cloud_ops
    )
    model_shield_pct = round((local_model_shield_ops / total_ops) * 100.0, 1) if total_ops > 0 else 0.0

    if is_live:
        formatted = f"{local_pct}% Local $0 • {subagent_pct}% Sub • {cloud_pct}% Cloud"
    else:
        formatted = "0% Local • 0% Sub • 0% Cloud (0 ops — 85/12/3 target)"
    target_formatted = "85% Local $0 • 12% Sub • 3% Cloud"

    return {
        "local_ops": local_ops,
        "local_model_shield_ops": local_model_shield_ops,
        "local_cli_ops": local_cli_ops,
        "local_model_shield_pct": model_shield_pct,
        "subagent_ops": subagent_ops,
        "cloud_ops": cloud_ops,
        "total_ops": total_ops,
        "local_pct": local_pct,
        "subagent_pct": subagent_pct,
        "cloud_pct": cloud_pct,
        "is_live": is_live,
        "formatted": formatted,
        "target_formatted": target_formatted,
    }


_SLIM_KEEP_KEYS = (
    "timestamp",
    "phase",
    "conversation_id",
    "step_idx",
    "stage",
    "tool",
    "target",
    "decision",
    "event",
    "gate_stage",
    "latency_ms",
    "fast_path",
    "auto_healed",
    "em_dash_healed",
    "machine_marks_scrubbed",
    "truncation_cascade_clamp",
    "git_commit_rewritten",
    "wait_ms_healed",
    "shell_auto_healed",
    "token_heal",
    "hygiene_heal",
    "assert_delta",
    "secret_in_output",
    "context_gate_triggered",
    "bounded_slice_read",
    "read_auto_sliced",
    "post_output_sliced",
    "direct_tokens_saved",
    "quadratic_tokens_saved",
    "model_name",
    "model",
    "is_subagent",
    "files_count",
    "commit_sha",
    "branch",
    "capsule_id",
    "csi_est",
    "transcript_kb",
    "reclaimed_sec_per_step",
)
_LEGACY_SHELL_TOOLS = {"run_command", "Bash", "bash", "execute_command", "run_shell_command"}
_BODY_COMMIT_CMD_RE = lazy_compile(r"(?:^|[\s;&|])(?:uv\s+run\s+)?body\s+commit\b")
_BODY_FLUSH_CMD_RE = lazy_compile(r"(?:^|[\s;&|])(?:uv\s+run\s+)?body\s+flush\b")
_BODY_CMD_HELP_RE = lazy_compile(r"(?:^|\s)(?:--help|-h)(?:\s|$)")
_BODY_CMD_NON_EXEC_HEADS = {"grep", "rg", "echo", "cat"}


def _is_legacy_body_cmd(target: str, cmd_re: re.Pattern[str]) -> bool:
    """Return True if a shell command string invokes `body commit` or `body flush`."""
    raw = str(target or "").strip()
    if not raw or _BODY_CMD_HELP_RE.search(raw):
        return False
    for seg in re.split(r"(?:&&|\|\||[;\n|])", raw):
        s = seg.strip()
        if not s:
            continue
        tokens = s.split()
        idx = 0
        while idx < len(tokens) and ("=" in tokens[idx] and not tokens[idx].startswith("-")):
            idx += 1
        if idx >= len(tokens):
            continue
        head = Path(tokens[idx]).name.lower()
        if head in _BODY_CMD_NON_EXEC_HEADS:
            continue
        if cmd_re.search(s):
            return True
    return False
_MEM_SLIM_CACHE: Dict[str, Any] = {}


def _to_slim_event(d: Dict[str, Any]) -> Dict[str, Any]:
    slim = {
        k: d[k]
        for k in _SLIM_KEEP_KEYS
        if k in d and d[k] not in (False, 0, 0.0, None, "")
    }
    if "timestamp" in d:
        slim["timestamp"] = float(d.get("timestamp") or 0.0)
    if d.get("decision") not in ("allow", None) and d.get("reason"):
        slim["reason"] = d["reason"]
    return slim


def _load_windowed_audit_events(
    log_path: Path, cutoff: Optional[float]
) -> List[Dict[str, Any]]:
    if not log_path.is_file():
        return []
    try:
        file_size = log_path.stat().st_size
    except Exception:
        return []

    if cutoff is None or file_size < 1_000_000:
        out: List[Dict[str, Any]] = []
        try:
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                    if cutoff is not None and float(ev.get("timestamp", 0.0)) < cutoff:
                        continue
                    out.append(ev)
                except Exception:
                    continue
        except Exception:
            pass
        return out

    path_key = str(log_path.resolve())
    cache_file = (
        log_path.with_suffix(".slim_cache.json")
        if log_path.suffix
        else log_path.with_name(f"{log_path.name}.slim_cache.json")
    )
    cache_stem = log_path.stem if log_path.suffix else log_path.name
    now_ts = time.time()
    target_min_cutoff = min(cutoff, now_ts - 8 * 86400.0)
    max_cache_bytes = 64 * 1024 * 1024

    def _write_slim_cache_json(data: Dict[str, Any]) -> None:
        if os.path.islink(cache_file):
            return
        try:
            for stale in log_path.parent.glob(f"{cache_stem}.slim_cache.*.tmp"):
                try:
                    if not stale.is_symlink() and stale.is_file() and (now_ts - stale.stat().st_mtime) > 300.0:
                        stale.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception:
            pass
        tmp_cache = log_path.with_name(f"{cache_stem}.slim_cache.{os.getpid()}.tmp")
        if os.path.islink(tmp_cache):
            return
        o_nofollow = getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(
                str(tmp_cache),
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | o_nofollow,
                0o600,
            )
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(data, fp, separators=(",", ":"))
            if not os.path.islink(cache_file):
                os.replace(str(tmp_cache), str(cache_file))
            else:
                tmp_cache.unlink(missing_ok=True)
        except Exception:
            try:
                tmp_cache.unlink(missing_ok=True)
            except Exception:
                pass

    try:
        with open(log_path, "rb") as f:
            head_sig_hex = f.read(256).hex()

            mem = _MEM_SLIM_CACHE.get(path_key)
            if (
                mem
                and mem.get("head_sig") == head_sig_hex
                and file_size >= int(mem.get("size", 0))
                and cutoff >= float(mem.get("min_cutoff", now_ts)) - 60.0
            ):
                cached_size = int(mem["size"])
                events: List[Dict[str, Any]] = mem["events"]
                if file_size > cached_size:
                    f.seek(cached_size)
                    for raw_ln in f.read().splitlines():
                        if not raw_ln.strip():
                            continue
                        try:
                            events.append(_to_slim_event(json.loads(raw_ln)))
                        except Exception:
                            continue
                    mem["size"] = file_size
                return [e for e in events if float(e.get("timestamp", 0.0)) >= cutoff]

            if cache_file.is_file() and not cache_file.is_symlink():
                try:
                    st = os.lstat(cache_file)
                    owner_ok = not hasattr(os, "getuid") or st.st_uid == os.getuid()
                    if owner_ok and 0 < st.st_size <= max_cache_bytes:
                        disk = json.loads(cache_file.read_text(encoding="utf-8"))
                    else:
                        disk = None
                    if (
                        isinstance(disk, dict)
                        and disk.get("head_sig") == head_sig_hex
                        and file_size >= int(disk.get("size", 0))
                        and isinstance(disk.get("events"), list)
                        and cutoff >= float(disk.get("min_cutoff", now_ts)) - 60.0
                    ):
                        cached_size = int(disk["size"])
                        events = disk["events"]
                        delta_bytes = file_size - cached_size
                        if delta_bytes > 0:
                            f.seek(cached_size)
                            for raw_ln in f.read().splitlines():
                                if not raw_ln.strip():
                                    continue
                                try:
                                    events.append(_to_slim_event(json.loads(raw_ln)))
                                except Exception:
                                    continue
                            disk["size"] = file_size
                            if delta_bytes > 65536:
                                prune_ts = now_ts - 8 * 86400.0
                                events = [
                                    e for e in events if float(e.get("timestamp", 0.0)) >= prune_ts
                                ]
                                disk["events"] = events
                                disk["min_cutoff"] = prune_ts
                                _write_slim_cache_json(disk)
                        _MEM_SLIM_CACHE[path_key] = disk
                        return [e for e in events if float(e.get("timestamp", 0.0)) >= cutoff]
                except Exception:
                    pass

            # Cold cache: binary-seek to target_min_cutoff
            lo, hi = 0, file_size
            while hi - lo > 65536:
                mid = (lo + hi) // 2
                f.seek(mid)
                f.readline()
                probe = f.readline()
                if not probe:
                    hi = mid
                    continue
                m = re.search(rb'"timestamp":\s*([0-9.]+)', probe)
                if m and float(m.group(1)) < target_min_cutoff:
                    lo = mid
                else:
                    hi = mid
            f.seek(lo)
            if lo > 0:
                f.readline()
            tail_bytes = f.read()

        events = []
        for raw_ln in tail_bytes.splitlines():
            if not raw_ln.strip():
                continue
            try:
                ev = json.loads(raw_ln)
                if float(ev.get("timestamp", 0.0)) >= target_min_cutoff:
                    events.append(_to_slim_event(ev))
            except Exception:
                continue

        payload = {
            "head_sig": head_sig_hex,
            "size": file_size,
            "min_cutoff": target_min_cutoff,
            "events": events,
        }
        _MEM_SLIM_CACHE[path_key] = payload
        _write_slim_cache_json(payload)
        return [e for e in events if float(e.get("timestamp", 0.0)) >= cutoff]
    except Exception:
        return []


_BOT_FILTER_ALIASES: Dict[str, Optional[str]] = {
    "": None,
    "all": None,
    "agy": "antigravity",
    "antigravity": "antigravity",
    "claude": "claude-code",
    "claude-code": "claude-code",
    "claude_code": "claude-code",
    "claude-desktop": "claude-desktop",
    "claude_desktop": "claude-desktop",
    "cd": "claude-desktop",
    "desktop": "desktop",
    "eyes": "desktop",
    "hands": "desktop",
    "cursor": "cursor",
    "codex": "codex",
    "api": "api",
    "proxy": "api",
    "api-proxy": "api",
    "finops-proxy": "api",
}


def _normalize_bot_filter(bot: Optional[str]) -> Optional[str]:
    """Normalize a CLI bot filter string to canonical harness name, or None for all traffic."""
    if not bot:
        return None
    raw = str(bot).strip().lower()
    if raw in _BOT_FILTER_ALIASES:
        return _BOT_FILTER_ALIASES[raw]
    return raw


_ANTIGRAVITY_TOOL_NAMES = {
    "read_file",
    "edit_file",
    "write_file",
    "run_command",
    "view_file",
    "view_file_outline",
    "view_code_item",
    "grep_search",
    "find_by_name",
    "list_dir",
    "replace_file_content",
    "multi_replace_file_content",
    "write_to_file",
    "command_status",
    "send_command_input",
    "search_web",
    "invoke_subagent",
    "call_mcp_tool",
}

_CLAUDE_CODE_TOOL_NAMES = {
    "Read",
    "Edit",
    "Write",
    "Bash",
    "Glob",
    "Grep",
    "MultiEdit",
    "LS",
    "Task",
    "WebFetch",
    "WebSearch",
    "NotebookEdit",
}


def _extract_event_bot(ev: Dict[str, Any], conv_bot_map: Optional[Dict[str, str]] = None) -> str:
    """Extract canonical bot/harness name from an immune_audit.jsonl event, with legacy inference."""
    raw = ev.get("harness_name")
    if not raw and isinstance(ev.get("sensory_vector"), dict):
        raw = ev["sensory_vector"].get("harness_name")
    if raw:
        norm = _normalize_bot_filter(str(raw))
        if norm:
            return norm

    tool = str(ev.get("tool") or "").strip()
    if tool in _ANTIGRAVITY_TOOL_NAMES:
        return "antigravity"
    if tool in _CLAUDE_CODE_TOOL_NAMES:
        return "claude-code"
    if tool.startswith("api_proxy:"):
        return "api"
    if tool == "mcp_scout_digest":
        return "claude-desktop"

    cid = str(ev.get("conversation_id") or "").strip()
    if cid and conv_bot_map and cid in conv_bot_map:
        return conv_bot_map[cid]

    # Legacy Antigravity STOP / PreInvocation hooks without tool name
    if ev.get("phase") in ("stop", "pre_invocation"):
        return "antigravity"

    return "unknown"


def _is_token_heal_event(e: Dict[str, Any]) -> bool:
    """Return True when a pre-tool auto-heal event avoided token/turn waste (not pure typography hygiene)."""
    if e.get("token_heal") is True:
        return True
    if (
        e.get("read_auto_sliced")
        or e.get("truncation_cascade_clamp")
        or e.get("wait_ms_healed")
        or e.get("git_commit_rewritten")
        or e.get("shell_auto_healed")
    ):
        return True
    if e.get("auto_healed"):
        hygiene_cnt = int(e.get("em_dash_healed", 0) or 0) + int(e.get("machine_marks_scrubbed", 0) or 0)
        if int(e.get("direct_tokens_saved", 0) or 0) > 0 or hygiene_cnt == 0:
            return True
    return False


def _is_hygiene_heal_event(e: Dict[str, Any]) -> bool:
    """Return True when a pre-tool auto-heal performed typography/unicode hygiene (0 token credit)."""
    return bool(
        e.get("hygiene_heal")
        or int(e.get("em_dash_healed", 0) or 0) > 0
        or int(e.get("machine_marks_scrubbed", 0) or 0) > 0
    )


def get_immune_pre_post_scorecard(
    limit: int = 50,
    window: str = "all",
    show_tools: bool = False,
    show_blocked: bool = False,
    conv_id: Optional[str] = None,
    bot: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute empirical Pre/Post Immune Gate & Context-Shield metrics from `~/.whole_body_compute/immune_audit.jsonl`.
    """
    log_path = _get_audit_log_path()
    pre_events: List[Dict[str, Any]] = []
    post_events: List[Dict[str, Any]] = []
    pre_inv_events: List[Dict[str, Any]] = []
    commit_events: List[Dict[str, Any]] = []
    flush_events: List[Dict[str, Any]] = []
    recent_events: List[Dict[str, Any]] = []
    session_pre_events: List[Dict[str, Any]] = []
    bot_counts: Dict[str, int] = {}
    conv_bot_map: Dict[str, str] = {}
    cid_prefix = str(conv_id).strip()[:8] if conv_id else ""
    bot_norm = _normalize_bot_filter(bot)

    window_sec = parse_window_to_seconds(window)
    cutoff = (time.time() - window_sec) if window_sec is not None else None

    for ev in _load_windowed_audit_events(log_path, cutoff):
        ev_bot = _extract_event_bot(ev, conv_bot_map=conv_bot_map)
        ev_cid = str(ev.get("conversation_id") or "").strip()
        if ev_cid and ev_bot != "unknown":
            conv_bot_map[ev_cid] = ev_bot
        bot_counts[ev_bot] = bot_counts.get(ev_bot, 0) + 1
        if bot_norm and ev_bot != bot_norm:
            continue
        recent_events.append(ev)
        ph = ev.get("phase")
        ev_name = ev.get("event")
        if ph == "commit" or ev_name == "body_commit":
            commit_events.append(ev)
        elif ph == "flush" or ev_name == "body_flush":
            flush_events.append(ev)
        elif ph == "pre":
            pre_events.append(ev)
            if cid_prefix and str(ev.get("conversation_id") or "").startswith(cid_prefix):
                session_pre_events.append(ev)
        elif ph == "post":
            post_events.append(ev)
        elif ph == "pre_invocation":
            pre_inv_events.append(ev)

    avg_pre_ms = (
        round(sum(float(e.get("latency_ms", 0.0)) for e in pre_events) / len(pre_events), 2)
        if pre_events
        else 0.0
    )
    avg_post_ms = (
        round(sum(float(e.get("latency_ms", 0.0)) for e in post_events) / len(post_events), 2)
        if post_events
        else 0.0
    )
    fast_path_count = sum(1 for e in pre_events if e.get("fast_path"))
    deep_ast_count = len(pre_events) - fast_path_count
    allow_count = sum(1 for e in pre_events if e.get("decision") == "allow")
    auto_healed_count = sum(1 for e in pre_events if e.get("auto_healed"))
    token_heals_count = sum(1 for e in pre_events if _is_token_heal_event(e))
    hygiene_heals_count = sum(1 for e in pre_events if _is_hygiene_heal_event(e))
    em_dashes_scrubbed = sum(int(e.get("em_dash_healed", 0)) for e in pre_events)
    machine_marks_scrubbed = sum(
        int(e.get("machine_marks_scrubbed", e.get("em_dash_healed", 0)))
        for e in pre_events
    ) + sum(int(e.get("machine_marks_scrubbed", 0)) for e in recent_events if e.get("phase") == "stop")
    intercept_count = sum(1 for e in pre_events if e.get("decision") in ("ask", "force_ask", "deny"))
    net_assert_delta = sum(
        int(e.get("assert_delta", 0)) for e in pre_events if e.get("decision") == "allow"
    )
    secret_alerts = sum(1 for e in post_events if e.get("secret_in_output"))

    context_gate_intercepts = sum(1 for e in pre_events if e.get("context_gate_triggered"))
    active_ast_slices = sum(1 for e in pre_events if e.get("read_auto_sliced"))
    voluntary_bounded_reads = sum(
        1 for e in pre_events if e.get("bounded_slice_read") and not e.get("read_auto_sliced")
    )
    bounded_slice_reads = active_ast_slices
    post_sliced_count = sum(1 for e in post_events if e.get("post_output_sliced"))

    from whole_body_compute.shield import (
        _lookup_model_rate,
        _normalize_target_label,
        detect_active_model_and_rate,
        get_harness_file_token_ceiling,
    )

    _, active_rate_per_m = detect_active_model_and_rate()

    def _tool_read_ceiling(tool_raw: str) -> Optional[int]:
        tl = str(tool_raw or "").strip().lower()
        if tl in ("read_file", "view_file"):
            return get_harness_file_token_ceiling(bot_name="antigravity")
        if tl in ("read", "notebookread"):
            return get_harness_file_token_ceiling(bot_name="claude-code")
        if tl in ("beforereadfile", "pre_read_code"):
            return get_harness_file_token_ceiling(bot_name="cursor")
        if tl == "developer__text_editor":
            return get_harness_file_token_ceiling(bot_name="codex")
        return None

    def _coalesce_session_cumulative(
        ev_rows: List[Tuple[float, int, float, bool]],
        all_session_ts: Optional[List[float]] = None,
    ) -> Tuple[int, float]:
        if not ev_rows:
            return 0, 0.0
        ordered = sorted(ev_rows, key=lambda item: item[0])
        # Build observed turn buckets (>= 25s apart) from ALL tool events in the session
        # so savings on turn i are multiplied by actual observed remaining turns (N - i),
        # not just turns that happened to trigger another BBB savings event.
        # Non-compounding transient turn-avoidance events (e.g. git_commit_rewritten)
        # contribute 1x and $0.00 re-ingestion, matching shield.py.
        ts_source = sorted(all_session_ts) if all_session_ts else [item[0] for item in ordered]
        turn_starts: List[float] = []
        for ts_v in ts_source:
            if not turn_starts or (ts_v - turn_starts[-1]) >= 25.0:
                turn_starts.append(ts_v)
        n_t = max(1, len(turn_starts))
        cum_tok = 0
        reingest_usd = 0.0
        t_idx = 0
        for ts_v, s_v, r_v, is_comp in ordered:
            while t_idx + 1 < n_t and turn_starts[t_idx + 1] <= ts_v:
                t_idx += 1
            if is_comp:
                rem_turns = max(1, n_t - t_idx)
                cum_tok += rem_turns * s_v
                if rem_turns > 1:
                    reingest_usd += (((rem_turns - 1) * s_v) / 1_000_000.0) * (r_v * 0.10)
            else:
                cum_tok += s_v
        return cum_tok, reingest_usd

    # Chronological, ceiling-capped, per-(session, canonical_target) deduplicated savings
    # Exclude voluntary bounded_slice_read (without read_auto_sliced / active interception).
    sorted_pre = sorted(pre_events, key=lambda e: float(e.get("timestamp") or 0.0))
    dedup_credits: Dict[Tuple[str, str], int] = {}
    bare_seen_credits: Dict[Tuple[str, str], int] = {}
    reflex_last_ts: Dict[Tuple[str, str], float] = {}
    reflex_bucket_hwm: Dict[Tuple[str, str], int] = {}
    catchall_last_ts: Dict[str, float] = {}
    catchall_epoch: Dict[str, int] = {}
    session_all_ts: Dict[Tuple[str, int], List[float]] = {}
    session_ev_groups: Dict[Tuple[str, int], List[Tuple[float, int, float, bool]]] = {}
    tool_session_ev_groups: Dict[Tuple[str, str, int], List[Tuple[float, int, float, bool]]] = {}

    direct_tokens_saved = 0
    total_direct_usd = 0.0
    tools_stats: Dict[str, Dict[str, Any]] = {}

    for e in sorted_pre:
        t_name = str(e.get("tool") or "unknown").strip() or "unknown"
        if t_name not in tools_stats:
            tools_stats[t_name] = {
                "total": 0,
                "allowed": 0,
                "intercepted": 0,
                "auto_healed": 0,
                "token_heals": 0,
                "hygiene_heals": 0,
                "slices": 0,
                "direct_tokens_saved": 0,
                "quadratic_tokens_saved": 0,
                "direct_usd": 0.0,
                "estimated_usd_saved": 0.0,
                "allowed_pct": 0.0,
                "intercepted_pct": 0.0,
            }
        st = tools_stats[t_name]
        st["total"] += 1
        dec = str(e.get("decision", "allow")).lower()
        if dec == "allow":
            st["allowed"] += 1
        elif dec in ("ask", "force_ask", "deny"):
            st["intercepted"] += 1
        if e.get("auto_healed"):
            st["auto_healed"] += 1
        if _is_token_heal_event(e):
            st["token_heals"] += 1
        if _is_hygiene_heal_event(e):
            st["hygiene_heals"] += 1
        if e.get("read_auto_sliced"):
            st["slices"] += 1

        ts_v = float(e.get("timestamp") or 0.0)
        cid_raw = str(e.get("conversation_id") or "").strip() or "global"
        is_catchall = cid_raw in ("global", "default-session", "local", "cli-standalone", "")
        cur_ep = 0
        if is_catchall:
            prev_ts = catchall_last_ts.get(cid_raw)
            cur_ep = catchall_epoch.get(cid_raw, 0)
            if prev_ts is not None and (ts_v - prev_ts) > 7200.0:
                cur_ep += 1
                catchall_epoch[cid_raw] = cur_ep
            catchall_last_ts[cid_raw] = ts_v
        session_all_ts.setdefault((cid_raw, cur_ep), []).append(ts_v)

        is_active = bool(
            e.get("read_auto_sliced")
            or e.get("context_gate_triggered")
            or e.get("auto_healed")
            or dec in ("ask", "force_ask", "deny")
        )
        if not is_active:
            continue

        d_sav = max(0, int(e.get("direct_tokens_saved", 0) or 0))
        if d_sav <= 0:
            continue

        read_ceil = _tool_read_ceiling(t_name)
        if read_ceil is not None:
            d_sav = min(read_ceil, d_sav)

        eff_sess = f"{cid_raw}#{cur_ep}" if is_catchall and cur_ep > 0 else cid_raw

        raw_tgt = str(e.get("target") or "").strip()
        if not _has_explicit_audit_env() and raw_tgt.replace("\\", "/").startswith(
            ("/tmp/", "/private/tmp/", "/var/folders/", "/private/var/folders/")
        ):
            continue
        norm_tgt = _normalize_target_label(raw_tgt) if raw_tgt else ""
        is_non_compounding_reflex = bool(
            e.get("git_commit_rewritten")
            or e.get("wait_ms_healed")
            or (e.get("auto_healed") and norm_tgt == "body commit")
        )
        if is_non_compounding_reflex:
            rk = (eff_sess, norm_tgt or "body commit")
            prev_r_ts = reflex_last_ts.get(rk)
            if prev_r_ts is not None and 0.0 <= (ts_v - prev_r_ts) < 120.0:
                prev_hwm = reflex_bucket_hwm.get(rk, 0)
                eff_saved = max(0, d_sav - prev_hwm)
                reflex_bucket_hwm[rk] = max(prev_hwm, d_sav)
            else:
                reflex_last_ts[rk] = ts_v
                reflex_bucket_hwm[rk] = d_sav
                eff_saved = d_sav
        elif norm_tgt and norm_tgt != "unknown":
            dk = (eff_sess, norm_tgt)
            b_only = Path(norm_tgt).name if "/" in norm_tgt else norm_tgt
            bk = (eff_sess, b_only)
            if "/" not in norm_tgt:
                prev_c = max(dedup_credits.get(dk, 0), bare_seen_credits.get(bk, 0))
            else:
                prev_c = max(dedup_credits.get(dk, 0), dedup_credits.get(bk, 0))
            eff_saved = max(0, max(prev_c, d_sav) - prev_c)
            new_hwm = prev_c + eff_saved
            dedup_credits[dk] = new_hwm
            bare_seen_credits[bk] = max(bare_seen_credits.get(bk, 0), new_hwm)
            if "/" in norm_tgt and bk in dedup_credits:
                dedup_credits[bk] = max(dedup_credits[bk], new_hwm)
        else:
            eff_saved = d_sav

        if eff_saved <= 0:
            continue

        ev_model = str(e.get("model_name") or e.get("model") or "").strip()
        row_rate = _lookup_model_rate(ev_model) if ev_model else active_rate_per_m
        row_direct_usd = (eff_saved / 1_000_000.0) * row_rate

        direct_tokens_saved += eff_saved
        total_direct_usd += row_direct_usd
        st["direct_tokens_saved"] += eff_saved
        st["direct_usd"] += row_direct_usd
        session_ev_groups.setdefault((cid_raw, cur_ep), []).append((ts_v, eff_saved, row_rate, not is_non_compounding_reflex))
        tool_session_ev_groups.setdefault((t_name, cid_raw, cur_ep), []).append((ts_v, eff_saved, row_rate, not is_non_compounding_reflex))

    for e in sorted(post_events, key=lambda ev: float(ev.get("timestamp") or 0.0)):
        d_post = max(0, int(e.get("direct_tokens_saved", 0) or 0))
        if d_post <= 0 and not e.get("post_output_sliced"):
            continue
        t_name = str(e.get("tool") or "unknown").strip() or "unknown"
        if t_name not in tools_stats:
            tools_stats[t_name] = {
                "total": 1,
                "allowed": 1,
                "intercepted": 0,
                "auto_healed": 0,
                "token_heals": 0,
                "hygiene_heals": 0,
                "slices": 0,
                "direct_tokens_saved": 0,
                "quadratic_tokens_saved": 0,
                "direct_usd": 0.0,
                "estimated_usd_saved": 0.0,
                "allowed_pct": 100.0,
                "intercepted_pct": 0.0,
            }
        st = tools_stats[t_name]
        if e.get("post_output_sliced"):
            st["slices"] += 1
        if d_post <= 0:
            continue
        ts_v = float(e.get("timestamp") or 0.0)
        cid_raw = str(e.get("conversation_id") or "").strip() or "global"
        is_catchall_post = cid_raw in ("global", "default-session", "local", "cli-standalone", "")
        cur_ep_post = 0
        if is_catchall_post:
            prev_ts = catchall_last_ts.get(cid_raw)
            cur_ep_post = catchall_epoch.get(cid_raw, 0)
            if prev_ts is not None and (ts_v - prev_ts) > 7200.0:
                cur_ep_post += 1
                catchall_epoch[cid_raw] = cur_ep_post
            catchall_last_ts[cid_raw] = ts_v
        ev_model = str(e.get("model_name") or e.get("model") or "").strip()
        row_rate = _lookup_model_rate(ev_model) if ev_model else active_rate_per_m
        row_direct_usd = (d_post / 1_000_000.0) * row_rate
        direct_tokens_saved += d_post
        total_direct_usd += row_direct_usd
        st["direct_tokens_saved"] += d_post
        st["direct_usd"] += row_direct_usd
        session_all_ts.setdefault((cid_raw, cur_ep_post), []).append(ts_v)
        session_ev_groups.setdefault((cid_raw, cur_ep_post), []).append((ts_v, d_post, row_rate, True))
        tool_session_ev_groups.setdefault((t_name, cid_raw, cur_ep_post), []).append((ts_v, d_post, row_rate, True))

    quadratic_tokens_saved = 0
    total_reingest_usd = 0.0
    for sess_key, ev_rows in session_ev_groups.items():
        c_tok, r_usd = _coalesce_session_cumulative(ev_rows, session_all_ts.get(sess_key))
        quadratic_tokens_saved += c_tok
        total_reingest_usd += r_usd

    tool_cum_map: Dict[str, Tuple[int, float]] = {}
    for (t_name, _cid, _ep), ev_rows in tool_session_ev_groups.items():
        c_tok, r_usd = _coalesce_session_cumulative(ev_rows, session_all_ts.get((_cid, _ep)))
        prev_ct, prev_ru = tool_cum_map.get(t_name, (0, 0.0))
        tool_cum_map[t_name] = (prev_ct + c_tok, prev_ru + r_usd)

    dedup_direct_tokens_saved = direct_tokens_saved
    direct_usd_saved = round(total_direct_usd, 2)
    dedup_direct_usd_saved = direct_usd_saved
    cached_reingestion_usd = round(total_reingest_usd, 2)
    estimated_usd_saved = round(total_direct_usd + total_reingest_usd, 2)
    pre_invocation_nudges = len(pre_inv_events)

    cutoff_24h = time.time() - 86400.0
    pre_24h = [e for e in pre_events if float(e.get("timestamp", 0.0)) >= cutoff_24h]
    intercepted_24h = sum(
        1 for e in pre_24h if e.get("decision") in ("ask", "force_ask", "deny")
    )

    explicit_commit_ts = [float(e.get("timestamp") or 0.0) for e in commit_events]
    explicit_flush_ts = [float(e.get("timestamp") or 0.0) for e in flush_events]
    legacy_commit_events: List[Dict[str, Any]] = []
    legacy_flush_events: List[Dict[str, Any]] = []
    for e in pre_events:
        if str(e.get("decision") or "allow").lower() != "allow":
            continue
        if str(e.get("tool") or "").strip() not in _LEGACY_SHELL_TOOLS:
            continue
        raw_tgt = str(e.get("target") or "")
        ts_v = float(e.get("timestamp") or 0.0)
        if _is_legacy_body_cmd(raw_tgt, _BODY_COMMIT_CMD_RE) and not any(
            abs(ts_v - ets) <= 15.0 for ets in explicit_commit_ts
        ):
            legacy_commit_events.append(e)
        if _is_legacy_body_cmd(raw_tgt, _BODY_FLUSH_CMD_RE) and not any(
            abs(ts_v - ets) <= 15.0 for ets in explicit_flush_ts
        ):
            legacy_flush_events.append(e)

    all_commit_events = commit_events + legacy_commit_events
    all_flush_events = flush_events + legacy_flush_events
    body_commit_count = len(all_commit_events)
    body_commit_24h = sum(1 for e in all_commit_events if float(e.get("timestamp", 0.0)) >= cutoff_24h)
    body_commit_files_total = sum(int(e.get("files_count", 0) or 0) for e in commit_events)
    avg_commit_latency_ms = (
        round(sum(float(e.get("latency_ms", 0.0) or 0.0) for e in commit_events) / len(commit_events), 2)
        if commit_events
        else 0.0
    )
    body_commit_nudges = sum(
        1 for e in pre_inv_events if str(e.get("target") or "").strip().lower() == "body commit"
    )
    body_flush_count = len(all_flush_events)
    body_flush_24h = sum(1 for e in all_flush_events if float(e.get("timestamp", 0.0)) >= cutoff_24h)
    body_flush_kb_reclaimed = round(sum(float(e.get("transcript_kb", 0.0) or 0.0) for e in flush_events), 1)
    avg_flush_latency_ms = (
        round(sum(float(e.get("latency_ms", 0.0) or 0.0) for e in flush_events) / len(flush_events), 2)
        if flush_events
        else 0.0
    )
    body_flush_nudges = sum(
        1 for e in pre_inv_events if str(e.get("target") or "").strip().lower() == "body flush"
    )

    for t_name, st in tools_stats.items():
        tot = st["total"]
        if tot > 0:
            st["allowed_pct"] = round((st["allowed"] / tot) * 100.0, 1)
            st["intercepted_pct"] = round((st["intercepted"] / tot) * 100.0, 1)
        t_cum, t_reingest_usd = tool_cum_map.get(t_name, (int(st["direct_tokens_saved"]), 0.0))
        st["quadratic_tokens_saved"] = t_cum
        st["estimated_usd_saved"] = round(float(st.pop("direct_usd", 0.0)) + t_reingest_usd, 2)

    tools_breakdown = dict(
        sorted(
            tools_stats.items(),
            key=lambda kv: (
                kv[1]["estimated_usd_saved"],
                kv[1]["direct_tokens_saved"],
                kv[1]["total"],
            ),
            reverse=True,
        )
    )

    blocked_dict: Dict[str, Dict[str, Any]] = {}
    for e in pre_events:
        dec = str(e.get("decision", "allow")).lower()
        if dec in ("ask", "force_ask", "deny"):
            t_name = str(e.get("tool") or "unknown").strip()
            raw_tgt = str(e.get("target") or "unknown").strip()
            key = f"{t_name}::{raw_tgt}"
            reason_str = str(e.get("reason") or "Blocked by Blood-Brain Barrier")
            r_low = reason_str.lower()

            if "context-tax gate" in r_low or "context shield" in r_low:
                cat = "unbounded read_file" if t_name in ("read_file", "view_file") else "shell context bloat"
            elif "vascular" in r_low or "egress" in r_low:
                cat = "vascular egress"
            elif "ast secgate" in r_low:
                cat = "ast secgate"
            elif "antibody" in r_low:
                cat = "adaptive antibody"
            elif "credential" in r_low:
                cat = "credential exfiltration"
            else:
                cat = "policy violation"

            if key not in blocked_dict:
                blocked_dict[key] = {
                    "tool": t_name,
                    "target": raw_tgt,
                    "category": cat,
                    "count": 0,
                    "reasons": set(),
                    "last_timestamp": float(e.get("timestamp", 0.0)),
                }
            entry = blocked_dict[key]
            entry["count"] += 1
            entry["reasons"].add(reason_str)
            entry["last_timestamp"] = max(entry["last_timestamp"], float(e.get("timestamp", 0.0)))

    top_blocked = []
    for entry in sorted(blocked_dict.values(), key=lambda x: x["count"], reverse=True):
        top_blocked.append(
            {
                "tool": entry["tool"],
                "target": entry["target"],
                "category": entry["category"],
                "count": entry["count"],
                "reasons": sorted(list(entry["reasons"])),
                "last_timestamp": entry["last_timestamp"],
            }
        )

    per_heal_tokens_saved = round(direct_tokens_saved / token_heals_count, 1) if token_heals_count > 0 else 0.0
    per_heal_usd_saved = round(estimated_usd_saved / token_heals_count, 4) if token_heals_count > 0 else 0.0

    return {
        "audit_log_path": str(log_path),
        "window": window,
        "window_seconds": window_sec,
        "total_pre_checks": len(pre_events),
        "total_post_verifications": len(post_events),
        "fast_path_count": fast_path_count,
        "deep_ast_count": deep_ast_count,
        "checks_24h": len(pre_24h),
        "intercepted_24h": intercepted_24h,
        "avg_pre_latency_ms": avg_pre_ms,
        "avg_post_latency_ms": avg_post_ms,
        "allowed_count": allow_count,
        "auto_healed_count": auto_healed_count,
        "token_heals_count": token_heals_count,
        "hygiene_heals_count": hygiene_heals_count,
        "per_heal_tokens_saved": per_heal_tokens_saved,
        "per_heal_usd_saved": per_heal_usd_saved,
        "em_dashes_scrubbed": em_dashes_scrubbed,
        "machine_marks_scrubbed": max(machine_marks_scrubbed, em_dashes_scrubbed),
        "intercepted_count": intercept_count,
        "net_assertion_delta": net_assert_delta,
        "secret_output_alerts": secret_alerts,
        "active_antibodies": len(AntibodyRegistry.get_instance().list_antibodies()),
        "context_gate_intercepts": context_gate_intercepts,
        "active_ast_slices": active_ast_slices,
        "voluntary_bounded_reads": voluntary_bounded_reads,
        "bounded_slice_reads": bounded_slice_reads,
        "post_sliced_count": post_sliced_count,
        "direct_tokens_saved": direct_tokens_saved,
        "quadratic_tokens_saved": quadratic_tokens_saved,
        "dedup_direct_tokens_saved": dedup_direct_tokens_saved,
        "dedup_direct_usd_saved": dedup_direct_usd_saved,
        "direct_usd_saved": direct_usd_saved,
        "cached_reingestion_usd": cached_reingestion_usd,
        "estimated_usd_saved": estimated_usd_saved,
        "pre_invocation_nudges": pre_invocation_nudges,
        "body_commit_count": body_commit_count,
        "body_commit_24h": body_commit_24h,
        "body_commit_files_total": body_commit_files_total,
        "avg_commit_latency_ms": avg_commit_latency_ms,
        "body_commit_nudges": body_commit_nudges,
        "body_flush_count": body_flush_count,
        "body_flush_24h": body_flush_24h,
        "body_flush_kb_reclaimed": body_flush_kb_reclaimed,
        "avg_flush_latency_ms": avg_flush_latency_ms,
        "body_flush_nudges": body_flush_nudges,
        "recent_events": recent_events[-limit:],
        "session_pre_events": session_pre_events,
        "session_compute_split": (
            compute_bicameral_split_metrics(
                session_pre_events, window_sec=window_sec, include_transcript_subagents=False
            )
            if cid_prefix
            else None
        ),
        "tools_breakdown": tools_breakdown,
        "top_blocked": top_blocked,
        "bot_filter": bot_norm or "all",
        "bot_counts": bot_counts,
        "compute_split": compute_bicameral_split_metrics(pre_events, window_sec=window_sec),
    }


def get_context_shield_summary(
    limit: int = 50,
    window: str = "all",
    show_tools: bool = False,
    show_blocked: bool = False,
) -> Dict[str, Any]:
    """
    Expose empirical Pre/Post Immune Gate & Context-Shield metrics including Bicameral Compute Split.
    """
    return get_immune_pre_post_scorecard(
        limit=limit,
        window=window,
        show_tools=show_tools,
        show_blocked=show_blocked,
    )


def format_tools_breakdown_table(sc: Dict[str, Any]) -> str:
    """Format tool invocation breakdown table ranked by estimated USD & token savings."""
    tools_bd = sc.get("tools_breakdown") or {}
    win = sc.get("window", "all")
    win_str = f"Window: {win}" if win != "all" else "All Time"
    lines = [
        f"\n🔧 Tool Invocation Breakdown ({win_str} • Ranked by Savings):",
        "┌──────────────────────┬────────┬─────────┬──────────────┬────────┬────────────────┬──────────────┐",
        "│ Tool Name            │ Invocs │ Allowed │ Intercepted  │ Slices │ Direct Tokens  │ Est. Saved $ │",
        "├──────────────────────┼────────┼─────────┼──────────────┼────────┼────────────────┼──────────────┤",
    ]
    if not tools_bd:
        lines.append("│ (No tool invocations recorded in this window)                                                   │")
    else:
        for tool_name, st in tools_bd.items():
            t_name = str(tool_name)[:20].ljust(20)
            inv = str(st.get("total", 0)).rjust(6)
            alw = str(st.get("allowed", 0)).rjust(7)
            itc = str(st.get("intercepted", 0)).rjust(12)
            slc = str(st.get("slices", 0)).rjust(6)
            d_tok = f"{int(st.get('direct_tokens_saved', 0)):,}".rjust(14)
            usd_s = f"${float(st.get('estimated_usd_saved', 0.0)):,.2f}".rjust(12)
            lines.append(f"│ {t_name} │ {inv} │ {alw} │ {itc} │ {slc} │ {d_tok} │ {usd_s} │")
    lines.append("└──────────────────────┴────────┴─────────┴──────────────┴────────┴────────────────┴──────────────┘")
    return "\n".join(lines)


def _format_compact_target(raw_tgt: str, max_len: int = 28) -> str:
    """Format file paths (including workspace paths with spaces) or CLI commands cleanly without mid-directory truncation."""
    s = str(raw_tgt or "").replace("\n", " ").replace("\r", " ").strip()
    if not s:
        return "unknown"
    is_path_like = (
        s.startswith(("/", "~/"))
        and not s.startswith(("/bin/", "/usr/bin/"))
        and " --" not in s
        and " | " not in s
        and " && " not in s
    ) or (
        "/" in s
        and " " not in s
        and not s.startswith(("http://", "https://"))
    )
    if is_path_like:
        p = Path(s)
        name = p.name or s
        parent = p.parent.name if p.parent else ""
        if parent and parent not in ("", "/", ".") and len(f"{parent}/{name}") <= max_len:
            return f"{parent}/{name}"
        return name[:max_len]
    return s[:max_len]


def _normalize_legacy_reason(reason: str) -> str:
    """Normalize legacy historical organ audit log prefixes to 'BBB'."""
    s = str(reason or "Blocked by Blood-Brain Barrier").replace("\n", " ").strip()
    s = re.sub(r"\bOrgan\s+(?:10|11)\s*:?\s*", "BBB ", s)
    s = s.replace("Blood-Brain Barrier ", "BBB ")
    return s


def format_top_blocked_table(sc: Dict[str, Any]) -> str:
    """Format top blocked files/commands table."""
    top_blkd = sc.get("top_blocked") or []
    win = sc.get("window", "all")
    win_str = f"Window: {win}" if win != "all" else "All Time"
    lines = [
        f"\n🛑 Top Blocked Files & Commands ({win_str}):",
        "┌──────┬─────────────┬─────────────────────┬──────────────────────────────┬──────────────────────────────────────────────────┐",
        "│ Blkd │ Tool        │ Category            │ Target                       │ Primary Reason                                   │",
        "├──────┼─────────────┼─────────────────────┼──────────────────────────────┼──────────────────────────────────────────────────┤",
    ]
    if not top_blkd:
        lines.append("│ (No actions intercepted or blocked in this window)                                                             │")
    else:
        for entry in top_blkd[:10]:
            cnt = str(entry.get("count", 1)).rjust(4)
            tool = str(entry.get("tool", ""))[:11].ljust(11)
            cat = str(entry.get("category", ""))[:19].ljust(19)
            raw_tgt = str(entry.get("target", ""))
            tgt_disp = _format_compact_target(raw_tgt, max_len=28).ljust(28)
            reasons = entry.get("reasons") or ["Blocked by Blood-Brain Barrier"]
            primary_reason = _normalize_legacy_reason(str(reasons[0]))[:48].ljust(48)
            lines.append(f"│ {cnt} │ {tool} │ {cat} │ {tgt_disp} │ {primary_reason} │")
    lines.append("└──────┴─────────────┴─────────────────────┴──────────────────────────────┴──────────────────────────────────────────────────┘")
    return "\n".join(lines)


def format_immune_scorecard_table(
    limit: int = 10,
    window: str = "all",
    show_tools: bool = False,
    show_blocked: bool = False,
    bot: Optional[str] = None,
    show_hooks: bool = False,
) -> str:
    """Format the Pre/Post Immune Audit & Context Shield Scorecard for terminal display."""
    effective_limit = max(limit, 25) if show_hooks else limit
    sc = get_immune_pre_post_scorecard(
        limit=effective_limit,
        window=window,
        show_tools=show_tools,
        show_blocked=show_blocked,
        bot=bot,
    )
    win_label = f"Window: {window}" if window and window.lower() != "all" else "All Time"
    bot_filter = str(sc.get("bot_filter") or "all")
    bot_label = "All Traffic" if bot_filter == "all" else f"Bot: {bot_filter}"
    bot_counts = sc.get("bot_counts") or {}
    bot_summary = " • ".join(
        f"{b}: {cnt}" for b, cnt in sorted(bot_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ) or "no traffic yet"
    total_slices = int(sc.get("bounded_slice_reads", 0)) + int(sc.get("post_sliced_count", 0))
    commit_flush_cell = (
        f"⚛️ {sc.get('body_commit_count', 0)} commits ({sc.get('body_commit_24h', 0)} 24h) • "
        f"🌊 {sc.get('body_flush_count', 0)} flushes ({sc.get('body_flush_24h', 0)} 24h)"
    )
    lines = [
        f"🛡️  The Blood-Brain Barrier (BBB) - Pre/Post Context Shield, AST Gate & Vascular Scorecard ({win_label} • {bot_label})",
        "┌──────────────────────────────┬──────────────────────────────────────────────────────────┐",
        f"│ Bot Traffic (All Observed)   │ {bot_summary[:56]:<56} │",
        f"│ Pre-Tool Checks / Post-Audits│ {sc['total_pre_checks']} pre-checks ({sc['fast_path_count']} fast-sh / {sc['deep_ast_count']} deep-AST) • {sc['total_post_verifications']} post │",
        f"│ Avg Overhead (Pre / Post)    │ {sc['avg_pre_latency_ms']:.2f}ms pre-gate  •  {sc['avg_post_latency_ms']:.2f}ms post-tactile{'':<19}│",
        f"│ Gate Decisions (All / 24h)   │ 🟢 {sc['allowed_count']} allowed  •  🩹 {sc['auto_healed_count']} healed  •  🛑 {sc['intercepted_count']} intercepted ({sc['intercepted_24h']} 24h)│",
        f"│ Heal Split (Token / Hygiene) │ ⚡ {sc.get('token_heals_count', 0)} token heals ({sc.get('per_heal_tokens_saved', 0.0):,.0f} tok/heal) • 🧹 {sc.get('hygiene_heals_count', 0)} hygiene (0 tok)│",
        f"│ Context Shield (AST / Slices)│ 🛡️ {sc['context_gate_intercepts']} full-reads blocked • ⚡ {total_slices} slices • 💬 {sc['pre_invocation_nudges']} nudges│",
        f"│ Body Commit / Flush          │ {commit_flush_cell:<55} │",
        f"│ Bicameral Compute Split      │ ⚖️ {sc.get('compute_split', {}).get('formatted', '0% Local • 0% Sub • 0% Cloud (0 ops)'):<54}│",
        f"│ Cloud Tokens Saved (Shield)  │ 📉 {sc['direct_tokens_saved']:,} dir (${sc.get('direct_usd_saved', 0):.2f}) • 🔥 {sc['quadratic_tokens_saved']:,} quad (~${sc['estimated_usd_saved']:.2f}){'':<3}│",
        f"│ Net Test Assertion Delta     │ {sc['net_assertion_delta']:+d} assertions across audited Python edits{'':<16}│",
        f"│ Active Adaptive Antibodies   │ {sc['active_antibodies']} synthesized signatures in ~/.whole_body_compute/antibodies.json │",
        "└──────────────────────────────┴──────────────────────────────────────────────────────────┘",
    ]

    if show_tools:
        lines.append(format_tools_breakdown_table(sc))

    if show_blocked:
        lines.append(format_top_blocked_table(sc))

    recent = sc.get("recent_events") or []
    if recent:
        trail_title = (
            f"  WBC Pre/Post Hooks ({bot_label}, last {min(len(recent), effective_limit)}):"
            if show_hooks
            else "  Recent Pre/Post Audit Trail:"
        )
        lines.append(trail_title)
        for ev in recent[-effective_limit:]:
            phase = str(ev.get("phase", "")).upper().ljust(4)
            ev_bot = _extract_event_bot(ev)
            bot_tag = f"[{ev_bot[:11].ljust(11)}] " if show_hooks else ""
            tool = str(ev.get("tool", ""))[:12].ljust(12)
            lat = f"{float(ev.get('latency_ms', 0.0)):5.2f}ms"
            raw_tgt = str(ev.get("target", ""))
            target = _format_compact_target(raw_tgt, max_len=42)
            reason_suffix = ""
            if show_hooks and ev.get("reason"):
                reason_suffix = f" - {str(ev.get('reason'))[:48]}"
            if ev.get("phase") == "pre":
                dec = ev.get("decision", "allow")
                if ev.get("context_gate_triggered"):
                    badge = "🛡️ MAP"
                elif (ev.get("bounded_slice_read") or ev.get("read_auto_sliced")) and int(ev.get("direct_tokens_saved", 0)) > 0:
                    badge = "⚡ SLICE"
                elif ev.get("auto_healed"):
                    badge = "🩹 HEAL"
                else:
                    badge = "🟢 ALLOW" if dec == "allow" else f"🛑 {dec.upper()}"
                lines.append(f"    {bot_tag}[{phase}] {badge:<8} | {tool} | {lat} | {target[:42]}{reason_suffix}")
            elif ev.get("phase") == "pre_invocation":
                lines.append(f"    {bot_tag}[PINV] 💬 NUDGE | {tool} | {lat} | {target[:42]}{reason_suffix}")
            elif ev.get("phase") == "commit":
                lines.append(f"    {bot_tag}[CMIT] ⚛️ COMMIT | {tool} | {lat} | {target[:42]}{reason_suffix}")
            elif ev.get("phase") == "flush":
                lines.append(f"    {bot_tag}[FLSH] 🌊 FLUSH  | {tool} | {lat} | {target[:42]}{reason_suffix}")
            else:
                chg = "Δfile=True" if ev.get("file_changed") else "Δfile=False"
                if ev.get("post_output_sliced"):
                    sav = int(ev.get("direct_tokens_saved", 0) or 0)
                    lines.append(f"    {bot_tag}[{phase}] ⚡ SLICE | {tool} | {lat} | -{sav:,} tok ({target[:32]}){reason_suffix}")
                else:
                    lines.append(f"    {bot_tag}[{phase}] ✅ VERIF | {tool} | {lat} | {chg} ({target[:36]}){reason_suffix}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Nudge Compliance & Self-Tax Transcript Replay Scorer
# ---------------------------------------------------------------------------

GROSS_SAVED_PER_NUDGE: Dict[str, int] = {
    "body_eyes": 25_000,
    "body_scout": 4_500,
    "body_scout_context_tax": 4_500,
    "bbb_scout_grep": 4_500,
    "body_loop": 6_000,
    "context_snowball_guard": 50_000,
}

_NUDGE_META: Tuple[Tuple[str, str, int, int], ...] = (
    ("body_eyes", "WBC Live Chrome Reflex", 25_000, 128),
    ("body_scout_context_tax", "WBC Context-Tax Nudge", 4_500, 140),
    ("bbb_scout_grep", "BBB Scout Nudge", 4_500, 150),
    ("body_loop", "BBB Local Edit-Test Offload", 6_000, 119),
    ("context_snowball_guard", "BBB Context Snowball Guard", 50_000, 120),
)

_NUDGE_ID_TO_SPEC: Dict[str, Tuple[str, int, int]] = {
    nid: (label, gross, default_tok) for nid, label, gross, default_tok in _NUDGE_META
}

_INTER_AGENT_MSG_RE = lazy_compile(r"^\s*(?:The following is a <SYSTEM_MESSAGE>.*?<SYSTEM_MESSAGE>\s*)?\[Message\]\s+timestamp=", re.DOTALL)
_DENY_HOOK_PREFIX = "tool call denied by pre-tool hook:"
_RAW_GREP_CMD_RE = lazy_compile(r"(?:^|[;&|\s])(grep|rg)\b")
_TEST_CMD_RE = lazy_compile(r"\b(pytest|ruff|unittest|cargo\s+test|swift\s+test|go\s+test)\b")


def _strip_outer_quotes(val: Any) -> str:
    s = str(val or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded
        except (ValueError, json.JSONDecodeError):
            return s[1:-1]
    return s


def _parse_iso_epoch(ts_val: Any) -> Optional[float]:
    if ts_val is None or isinstance(ts_val, bool):
        return None
    if isinstance(ts_val, (int, float)):
        return float(ts_val) if math.isfinite(float(ts_val)) else None
    raw = str(ts_val).strip()
    if not raw:
        return None
    try:
        from datetime import datetime

        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        return datetime.fromisoformat(raw).timestamp()
    except ValueError:
        return None


def _resolve_full_transcript_entry(
    obj: Dict[str, Any],
    line_idx: int,
    full_path: Optional[Path],
    full_lines_cache: Dict[str, List[str]],
    needed_fields: Tuple[str, ...],
) -> Dict[str, Any]:
    """Hydrate truncated fields from sibling `transcript_full.jsonl` only for matched lines."""
    trunc = obj.get("truncated_fields")
    if not isinstance(trunc, list) or not trunc or full_path is None or not full_path.is_file():
        return obj
    if not any(f in trunc for f in needed_fields):
        return obj

    cache_key = str(full_path)
    lines = full_lines_cache.get(cache_key)
    if lines is None:
        try:
            lines = full_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        full_lines_cache[cache_key] = lines

    if not lines:
        return obj

    target_step = obj.get("step_index")
    if 0 <= line_idx < len(lines):
        try:
            cand = json.loads(lines[line_idx])
            if isinstance(cand, dict) and (
                target_step is None or cand.get("step_index") == target_step
            ):
                return cand
        except (json.JSONDecodeError, ValueError):
            pass

    if target_step is not None:
        for raw_ln in lines:
            try:
                cand = json.loads(raw_ln)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(cand, dict) and cand.get("step_index") == target_step:
                return cand
    return obj


def _extract_nudge_matches(
    text: str,
    *,
    is_deny: bool,
) -> List[Tuple[str, str, Optional[str]]]:
    """Return list of `(nudge_id, matched_segment, target_hint)` found in a hook/deny message."""
    if not text:
        return []
    matches: List[Tuple[str, str, Optional[str]]] = []

    if is_deny:
        low = text.lower()
        if "posthog api & foveal chrome priority" in low or "body eyes" in low or "foveal eyes & hands" in low:
            matches.append(("body_eyes", text, None))
        elif "grep_search" in low or "`grep`" in low:
            matches.append(("bbb_scout_grep", text, None))
        elif "blood-brain barrier context-tax gate" in low or "body scout" in low or "local.scout" in low:
            hint_m = re.search(r"`([^`]+)`", text)
            matches.append(("body_scout_context_tax", text, hint_m.group(1) if hint_m else None))
        elif "body loop" in low or "body implement" in low:
            matches.append(("body_loop", text, None))
        return matches

    # PreInvocation SYSTEM_MESSAGE: split into logical blocks so each nudge keeps its own segment
    blocks = re.split(r"\n{2,}", text)
    seen_ids: set[str] = set()
    for blk in blocks:
        blk_s = blk.strip()
        if not blk_s:
            continue
        nid: Optional[str] = None
        hint: Optional[str] = None
        if (
            "[WBC Live Chrome Reflex]" in blk_s
            or "[WBC PostHog & Live Chrome Reflex]" in blk_s
            or "[Foveal Eyes & Hands Shortcut" in blk_s
        ):
            nid = "body_eyes"
        elif "[WBC Context-Tax Nudge]" in blk_s or "[🔍 BBB Repeated read_file Recon Gate" in blk_s:
            nid = "body_scout_context_tax"
            hm = re.search(r"Read of `([^`]+)`", blk_s)
            if hm:
                hint = hm.group(1)
        elif "Blood-Brain Barrier Scout Nudge" in blk_s or "BBB Scout Nudge" in blk_s:
            nid = "bbb_scout_grep"
        elif "[⚡ BBB Local Edit-Test" in blk_s or "[🧪 BBB Local-QA Loop" in blk_s or "BBB Local Fix-Loop" in blk_s:
            nid = "body_loop"
        elif (
            "[🟡 BBB Context Snowball Guard" in blk_s
            or "[🔴 BBB Context Snowball Tier 2 Alert" in blk_s
            or "BBB Context Snowball" in blk_s
        ):
            nid = "context_snowball_guard"

        if nid and nid not in seen_ids:
            seen_ids.add(nid)
            matches.append((nid, blk_s, hint))
    return matches


def _normalize_tool_calls(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract normalized `(name, args)` tool calls from Antigravity or Claude-style entries."""
    out: List[Dict[str, Any]] = []
    raw_tcs = obj.get("tool_calls")
    if isinstance(raw_tcs, list):
        for tc in raw_tcs:
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("name") or tc.get("tool") or (tc.get("function") or {}).get("name") or "").strip()
            raw_args = tc.get("args") or tc.get("input") or tc.get("arguments")
            if raw_args is None and isinstance(tc.get("function"), dict):
                raw_args = tc["function"].get("arguments")
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except (ValueError, json.JSONDecodeError):
                    raw_args = {"raw": raw_args}
            args = {k: _strip_outer_quotes(v) if isinstance(v, str) else v for k, v in raw_args.items()} if isinstance(raw_args, dict) else {}
            if name:
                out.append({"name": name, "args": args})

    content = obj.get("content")
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "tool_use":
                name = str(blk.get("name") or "").strip()
                raw_inp = blk.get("input")
                args = {k: _strip_outer_quotes(v) if isinstance(v, str) else v for k, v in raw_inp.items()} if isinstance(raw_inp, dict) else {}
                if name:
                    out.append({"name": name, "args": args})
    return out


def _tool_matches_nudge_follow(nudge_id: str, tc: Dict[str, Any]) -> bool:
    name = str(tc.get("name") or "").lower()
    args = tc.get("args") or {}
    cmd = str(args.get("CommandLine") or args.get("command") or args.get("cmd") or "").lower()
    mcp_tool = str(args.get("ToolName") or args.get("tool_name") or "").lower()

    if nudge_id == "body_eyes":
        if name in ("body_eyes", "foveal_eyes"):
            return True
        if name in ("run_command", "bash", "execute_command", "run_shell_command"):
            return bool(re.search(r"\bbody\s+eyes\b|\bwhole_body_compute\.(?:eyes|foveal)", cmd))
        if name == "call_mcp_tool":
            return mcp_tool in ("body_eyes", "foveal_eyes")
        return False

    if nudge_id in ("body_scout_context_tax", "bbb_scout_grep"):
        if name in ("local_scout", "body_scout"):
            return True
        if name == "call_mcp_tool":
            return mcp_tool == "local_scout"
        if name in ("run_command", "bash", "execute_command", "run_shell_command"):
            return bool(re.search(r"\bbody\s+scout\b|\bwhole_body_compute\.local\.scout\b", cmd))
        return False

    if nudge_id == "body_loop":
        if name in ("body_loop", "body_implement"):
            return True
        if name in ("run_command", "bash", "execute_command", "run_shell_command"):
            return bool(
                re.search(
                    r"\bbody\s+(?:loop|implement)\b|\bwhole_body_compute\.local\.(?:agent_loop|implementer)\b",
                    cmd,
                )
            )
        return False

    if nudge_id == "context_snowball_guard":
        if name in ("invoke_subagent", "task", "agent"):
            return True
        if name in ("run_command", "bash", "execute_command", "run_shell_command"):
            return bool(re.search(r"\bbody\s+flush\b", cmd))
        return False

    return False


def _detect_turn_bounce(
    nudge_id: str,
    target_hint: Optional[str],
    post_follow_tcs: List[Dict[str, Any]],
) -> bool:
    """Return True if the session fell back to cloud tools after running the expected local tool."""
    if not post_follow_tcs:
        return False

    if nudge_id == "body_eyes":
        for tc in post_follow_tcs:
            name = str(tc.get("name") or "").lower()
            args = tc.get("args") or {}
            if name in ("invoke_subagent", "task", "agent"):
                t_type = str(args.get("TypeName") or args.get("subagent_type") or "").strip().lower()
                if t_type == "browser":
                    return True
        return False

    if nudge_id == "body_scout_context_tax":
        hint_base = Path(target_hint).name.lower() if target_hint else None
        for tc in post_follow_tcs:
            name = str(tc.get("name") or "").lower()
            args = tc.get("args") or {}
            if name in ("read_file", "view_file", "read"):
                s_line = args.get("StartLine") or args.get("offset")
                e_line = args.get("EndLine") or args.get("limit")
                path_val = str(args.get("Path") or args.get("AbsolutePath") or args.get("file_path") or "").lower()
                is_unbounded = False
                if s_line is None or e_line is None:
                    is_unbounded = True
                else:
                    try:
                        if int(e_line) - int(s_line) > 300:
                            is_unbounded = True
                    except (TypeError, ValueError):
                        is_unbounded = True
                if is_unbounded and (not hint_base or hint_base in path_val):
                    return True
        return False

    if nudge_id == "bbb_scout_grep":
        raw_greps = 0
        for tc in post_follow_tcs:
            name = str(tc.get("name") or "").lower()
            args = tc.get("args") or {}
            if name in ("grep_search", "grep"):
                raw_greps += 1
            elif name in ("run_command", "bash", "execute_command", "run_shell_command"):
                cmd = str(args.get("CommandLine") or args.get("command") or "").lower()
                if _RAW_GREP_CMD_RE.search(cmd) and "body scout" not in cmd and "local.scout" not in cmd:
                    raw_greps += 1
        return raw_greps >= 2

    if nudge_id == "body_loop":
        saw_manual_edit = False
        saw_test_retry = False
        for tc in post_follow_tcs:
            name = str(tc.get("name") or "").lower()
            args = tc.get("args") or {}
            if name in ("edit_file", "write_file", "replace_file_content", "multi_replace_file_content", "edit", "write"):
                saw_manual_edit = True
            elif name in ("run_command", "bash", "execute_command", "run_shell_command"):
                cmd = str(args.get("CommandLine") or args.get("command") or "").lower()
                if _TEST_CMD_RE.search(cmd) and "body loop" not in cmd:
                    saw_test_retry = True
        return saw_manual_edit and saw_test_retry

    return False


def _compute_nudge_verdict(fired: int, net_efficacy_pct: float, bounce_rate_pct: float) -> str:
    if net_efficacy_pct >= 40.0 and bounce_rate_pct <= 25.0:
        return "HEALTHY"
    if (net_efficacy_pct < 20.0 and fired >= 20) or bounce_rate_pct > 25.0:
        return "PRUNE_OR_CONVERT"
    return "TUNE"


def _empty_nudge_bucket(nudge_id: str) -> Dict[str, Any]:
    label, gross_const, _ = _NUDGE_ID_TO_SPEC[nudge_id]
    return {
        "nudge_id": nudge_id,
        "label": label,
        "gross_saved_per_follow": gross_const,
        "fired": 0,
        "pre_invocation_firings": 0,
        "pre_tool_deny_firings": 0,
        "conversations": 0,
        "_conv_ids": set(),
        "terminal_no_op": 0,
        "actionable_firings": 0,
        "followed": 0,
        "bounced_to_cloud": 0,
        "net_followed": 0,
        "ignored": 0,
        "gross_tokens_saved": 0,
        "nudge_self_tax_tokens": {
            "direct_uncached_tokens": 0,
            "billed_10turn_cached_equiv": 0,
        },
        "net_session_tokens_saved": 0,
        "net_session_tokens_saved_uncached": 0,
        "net_efficacy_pct": 0.0,
        "bounce_rate_pct": 0.0,
        "verdict": "TUNE",
    }


def _finalize_nudge_buckets(buckets: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    rows: Dict[str, Dict[str, Any]] = {}
    tot_fired = 0
    tot_no_op = 0
    tot_actionable = 0
    tot_followed = 0
    tot_bounced = 0
    tot_net_followed = 0
    tot_ignored = 0
    tot_gross = 0
    tot_direct_tax = 0
    tot_cached_tax = 0

    for nid, _, gross_const, _ in _NUDGE_META:
        b = buckets[nid]
        fired = int(b["fired"])
        no_op = int(b["terminal_no_op"])
        actionable = int(b["actionable_firings"])
        followed = int(b["followed"])
        bounced = int(b["bounced_to_cloud"])
        net_followed = max(0, followed - bounced)
        ignored = max(0, actionable - followed)

        net_efficacy_pct = round((net_followed / actionable) * 100.0, 1) if actionable > 0 else 0.0
        bounce_rate_pct = round((bounced / followed) * 100.0, 1) if followed > 0 else 0.0
        gross_saved = net_followed * gross_const
        direct_tax = int(b["nudge_self_tax_tokens"]["direct_uncached_tokens"])
        cached_tax = int(b["nudge_self_tax_tokens"]["billed_10turn_cached_equiv"])
        net_tok = gross_saved - cached_tax
        net_tok_uncached = gross_saved - direct_tax
        verdict = _compute_nudge_verdict(fired, net_efficacy_pct, bounce_rate_pct)

        rows[nid] = {
            "nudge_id": nid,
            "label": b["label"],
            "gross_saved_per_follow": gross_const,
            "fired": fired,
            "pre_invocation_firings": int(b["pre_invocation_firings"]),
            "pre_tool_deny_firings": int(b["pre_tool_deny_firings"]),
            "conversations": len(b["_conv_ids"]),
            "terminal_no_op": no_op,
            "actionable_firings": actionable,
            "followed": followed,
            "bounced_to_cloud": bounced,
            "net_followed": net_followed,
            "ignored": ignored,
            "gross_tokens_saved": gross_saved,
            "nudge_self_tax_tokens": {
                "direct_uncached_tokens": direct_tax,
                "billed_10turn_cached_equiv": cached_tax,
            },
            "net_session_tokens_saved": net_tok,
            "net_session_tokens_saved_uncached": net_tok_uncached,
            "net_efficacy_pct": net_efficacy_pct,
            "bounce_rate_pct": bounce_rate_pct,
            "verdict": verdict,
        }
        tot_fired += fired
        tot_no_op += no_op
        tot_actionable += actionable
        tot_followed += followed
        tot_bounced += bounced
        tot_net_followed += net_followed
        tot_ignored += ignored
        tot_gross += gross_saved
        tot_direct_tax += direct_tax
        tot_cached_tax += cached_tax

    tot_eff = round((tot_net_followed / tot_actionable) * 100.0, 1) if tot_actionable > 0 else 0.0
    tot_bounce = round((tot_bounced / tot_followed) * 100.0, 1) if tot_followed > 0 else 0.0
    return {
        "nudges": rows,
        "summary": {
            "fired": tot_fired,
            "terminal_no_op": tot_no_op,
            "actionable_firings": tot_actionable,
            "followed": tot_followed,
            "bounced_to_cloud": tot_bounced,
            "net_followed": tot_net_followed,
            "ignored": tot_ignored,
            "gross_tokens_saved": tot_gross,
            "nudge_self_tax_tokens": {
                "direct_uncached_tokens": tot_direct_tax,
                "billed_10turn_cached_equiv": tot_cached_tax,
            },
            "net_session_tokens_saved": tot_gross - tot_cached_tax,
            "net_session_tokens_saved_uncached": tot_gross - tot_direct_tax,
            "net_efficacy_pct": tot_eff,
            "bounce_rate_pct": tot_bounce,
        },
    }


def _extract_conv_id_and_subagent_flag(
    tpath: Path,
    root_dir: Path,
    first_obj: Optional[Dict[str, Any]],
    known_subagent_ids: set[str],
) -> Tuple[str, bool]:
    try:
        rel_parts = tpath.relative_to(root_dir).parts
    except ValueError:
        rel_parts = tpath.parts
    low_parts = [p.lower() for p in rel_parts]

    if ".system_generated" in rel_parts:
        idx = rel_parts.index(".system_generated")
        conv_id = rel_parts[idx - 1] if idx > 0 else tpath.parent.name
    elif "subagents" in low_parts:
        conv_id = tpath.parent.name
    elif rel_parts:
        conv_id = rel_parts[0] if len(rel_parts) > 1 else tpath.parent.name
    else:
        conv_id = tpath.parent.name

    is_sub = "subagents" in low_parts or any("subagent" in p for p in low_parts[:-1])
    if not is_sub and conv_id in known_subagent_ids:
        is_sub = True
    if not is_sub and isinstance(first_obj, dict):
        if first_obj.get("is_subagent") is True:
            is_sub = True
        elif (
            first_obj.get("type") == "SYSTEM_MESSAGE"
            and _INTER_AGENT_MSG_RE.match(str(first_obj.get("content") or ""))
        ):
            is_sub = True
    return conv_id, is_sub


def compute_nudge_compliance(
    brain_dir: Optional[Path | str] = None,
    since_days: float = 7.0,
    include_subagents: bool = False,
) -> Dict[str, Any]:
    """
    Replay Antigravity `transcript.jsonl` files to measure 3-stage nudge compliance,
    cloud bounce rate, and explicit self-tax vs. gross savings token math.

    Root sessions are strictly isolated from subagent transcripts so subagent replays
    never inflate root nudge metrics; pass `include_subagents=True` to also receive a
    separate `subagent_breakdown` block.
    """
    resolved_brain = (
        Path(brain_dir).expanduser()
        if brain_dir is not None
        else (Path.home() / ".gemini" / "antigravity" / "brain")
    )
    cutoff_ts: Optional[float] = (
        time.time() - (float(since_days) * 86400.0)
        if since_days is not None and float(since_days) > 0
        else None
    )

    root_buckets = {nid: _empty_nudge_bucket(nid) for nid, _, _, _ in _NUDGE_META}
    sub_buckets = {nid: _empty_nudge_bucket(nid) for nid, _, _, _ in _NUDGE_META}

    if not resolved_brain.is_dir():
        root_fin = _finalize_nudge_buckets(root_buckets)
        res: Dict[str, Any] = {
            "brain_dir": str(resolved_brain),
            "since_days": float(since_days),
            "transcripts_scanned": 0,
            "root_transcripts_scanned": 0,
            "subagent_transcripts_scanned": 0,
            "gross_saved_per_nudge": dict(GROSS_SAVED_PER_NUDGE),
            **root_fin,
        }
        if include_subagents:
            res["subagent_breakdown"] = _finalize_nudge_buckets(sub_buckets)
        return res

    known_subagent_ids = _get_known_subagent_conv_ids() if brain_dir is None else set()
    transcript_paths = sorted(resolved_brain.rglob("transcript.jsonl"))

    root_scanned = 0
    sub_scanned = 0
    seen_dedup: set[Tuple[str, str, str]] = set()
    full_lines_cache: Dict[str, List[str]] = {}

    for tpath in transcript_paths:
        try:
            st = tpath.stat()
            if cutoff_ts is not None and st.st_mtime < cutoff_ts:
                continue
            raw_lines = tpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue

        if not raw_lines:
            continue

        parsed_entries: List[Tuple[int, Dict[str, Any]]] = []
        for idx, raw_ln in enumerate(raw_lines):
            if not raw_ln.strip():
                continue
            try:
                obj = json.loads(raw_ln)
                if isinstance(obj, dict):
                    parsed_entries.append((idx, obj))
            except (json.JSONDecodeError, ValueError):
                continue

        if not parsed_entries:
            continue

        first_obj = parsed_entries[0][1]
        conv_id, is_subagent = _extract_conv_id_and_subagent_flag(
            tpath, resolved_brain, first_obj, known_subagent_ids
        )
        if is_subagent:
            sub_scanned += 1
            if not include_subagents:
                continue
            target_buckets = sub_buckets
        else:
            root_scanned += 1
            target_buckets = root_buckets

        sibling_full = tpath.with_name("transcript_full.jsonl")
        full_path = sibling_full if sibling_full.is_file() else None

        # Split transcript chronologically into turns bounded by USER_INPUT / <USER_REQUEST>
        turns: List[List[Tuple[str, int, Any]]] = [[]]
        global_tc_seq = 0

        for line_idx, obj in parsed_entries:
            entry_type = str(obj.get("type") or "").upper()
            entry_source = str(obj.get("source") or "").upper()
            entry_role = str(obj.get("role") or "").lower()
            raw_content = obj.get("content")
            content_str = raw_content if isinstance(raw_content, str) else ""

            is_user_turn = (
                entry_type == "USER_INPUT"
                or entry_source in ("USER_EXPLICIT", "USER")
                or entry_role == "user"
                or (
                    "<USER_REQUEST>" in content_str
                    and entry_type not in ("SYSTEM_MESSAGE", "GENERIC", "PLANNER_RESPONSE")
                )
            )
            if is_user_turn:
                if turns[-1]:
                    turns.append([])
                continue

            entry_ts = _parse_iso_epoch(obj.get("created_at") or obj.get("timestamp"))
            in_window = cutoff_ts is None or entry_ts is None or entry_ts >= cutoff_ts

            # 1. Detect PreInvocation <SYSTEM_MESSAGE> injections
            if entry_type == "SYSTEM_MESSAGE" or entry_role == "system":
                hydrated = _resolve_full_transcript_entry(
                    obj, line_idx, full_path, full_lines_cache, ("content", "reason")
                )
                sys_text = str(
                    hydrated.get("content")
                    or hydrated.get("reason")
                    or (hydrated.get("hookSpecificOutput") or {}).get("permissionDecisionReason")
                    or ""
                )
                if (
                    in_window
                    and sys_text
                    and not _INTER_AGENT_MSG_RE.match(sys_text)
                ):
                    if hydrated.get("decision") == "deny":
                        matches = _extract_nudge_matches(
                            str(hydrated.get("reason") or sys_text), is_deny=True
                        )
                        source_kind = "pre_tool_deny"
                    else:
                        matches = _extract_nudge_matches(sys_text, is_deny=False)
                        source_kind = "pre_invocation"

                    step_key = (
                        f"step:{hydrated.get('step_index')}"
                        if hydrated.get("step_index") is not None
                        else f"line:{line_idx}"
                    )
                    for nid, seg, hint in matches:
                        dkey = (conv_id, nid, step_key)
                        if dkey in seen_dedup:
                            continue
                        seen_dedup.add(dkey)
                        _, _, default_tok = _NUDGE_ID_TO_SPEC[nid]
                        direct_tok = max(default_tok, (len(seg) // 4) + 45)
                        turns[-1].append(
                            (
                                "nudge",
                                len(turns[-1]),
                                {
                                    "nudge_id": nid,
                                    "source_kind": source_kind,
                                    "target_hint": hint,
                                    "direct_tok": direct_tok,
                                    "conv_id": conv_id,
                                },
                            )
                        )
                continue

            # 2. Detect PreToolUse "decision": "deny" redirects
            is_explicit_deny = obj.get("decision") == "deny" or (
                isinstance(obj.get("hookSpecificOutput"), dict)
                and obj["hookSpecificOutput"].get("permissionDecision") == "deny"
            )
            has_agy_deny = _DENY_HOOK_PREFIX in content_str.lower() or (
                isinstance(obj.get("truncated_fields"), list)
                and "content" in obj["truncated_fields"]
                and entry_type == "GENERIC"
                and "error in step execution" in content_str.lower()
            )
            if is_explicit_deny or has_agy_deny:
                hydrated = _resolve_full_transcript_entry(
                    obj, line_idx, full_path, full_lines_cache, ("content", "reason")
                )
                deny_text = str(
                    hydrated.get("reason")
                    or (hydrated.get("hookSpecificOutput") or {}).get("permissionDecisionReason")
                    or hydrated.get("content")
                    or ""
                )
                if in_window and (
                    hydrated.get("decision") == "deny"
                    or _DENY_HOOK_PREFIX in deny_text.lower()
                ):
                    step_key = (
                        f"step:{hydrated.get('step_index')}"
                        if hydrated.get("step_index") is not None
                        else f"line:{line_idx}"
                    )
                    for nid, seg, hint in _extract_nudge_matches(deny_text, is_deny=True):
                        dkey = (conv_id, nid, step_key)
                        if dkey in seen_dedup:
                            continue
                        seen_dedup.add(dkey)
                        _, _, default_tok = _NUDGE_ID_TO_SPEC[nid]
                        direct_tok = max(default_tok, (len(seg) // 4) + 30)
                        turns[-1].append(
                            (
                                "nudge",
                                len(turns[-1]),
                                {
                                    "nudge_id": nid,
                                    "source_kind": "pre_tool_deny",
                                    "target_hint": hint,
                                    "direct_tok": direct_tok,
                                    "conv_id": conv_id,
                                },
                            )
                        )

            # 3. Extract tool calls from PLANNER_RESPONSE / model / assistant entries
            if (
                entry_type == "PLANNER_RESPONSE"
                or entry_role in ("assistant", "model")
                or obj.get("tool_calls")
            ):
                hydrated = _resolve_full_transcript_entry(
                    obj, line_idx, full_path, full_lines_cache, ("tool_calls", "args", "input", "content")
                )
                for tc in _normalize_tool_calls(hydrated):
                    global_tc_seq += 1
                    turns[-1].append(
                        (
                            "tool_call",
                            len(turns[-1]),
                            {"seq": global_tc_seq, **tc},
                        )
                    )

        # Evaluate 3-stage funnel per turn without double-crediting any tool call
        for turn_events in turns:
            nudges_in_turn = [(pos, data) for kind, pos, data in turn_events if kind == "nudge"]
            if not nudges_in_turn:
                continue
            tools_in_turn = [(pos, data) for kind, pos, data in turn_events if kind == "tool_call"]
            consumed_tool_seqs: set[int] = set()

            for nudge_pos, nd in nudges_in_turn:
                nid = nd["nudge_id"]
                b = target_buckets[nid]
                b["fired"] += 1
                if nd["source_kind"] == "pre_tool_deny":
                    b["pre_tool_deny_firings"] += 1
                else:
                    b["pre_invocation_firings"] += 1
                b["_conv_ids"].add(nd["conv_id"])
                b["nudge_self_tax_tokens"]["direct_uncached_tokens"] += int(nd["direct_tok"])

                after_tools = [(p, tc) for p, tc in tools_in_turn if p > nudge_pos]
                if not after_tools:
                    b["terminal_no_op"] += 1
                    b["nudge_self_tax_tokens"]["billed_10turn_cached_equiv"] += int(nd["direct_tok"]) * 10
                    continue

                b["actionable_firings"] += 1
                matched_pos: Optional[int] = None
                for t_pos, tc in after_tools[:2]:
                    t_seq = int(tc["seq"])
                    if t_seq in consumed_tool_seqs:
                        continue
                    if _tool_matches_nudge_follow(nid, tc):
                        consumed_tool_seqs.add(t_seq)
                        matched_pos = t_pos
                        break

                if matched_pos is None:
                    b["nudge_self_tax_tokens"]["billed_10turn_cached_equiv"] += int(nd["direct_tok"]) * 10
                    continue

                b["followed"] += 1
                post_follow = [tc for p, tc in after_tools if p > matched_pos]
                if _detect_turn_bounce(nid, nd.get("target_hint"), post_follow):
                    b["bounced_to_cloud"] += 1
                    b["nudge_self_tax_tokens"]["billed_10turn_cached_equiv"] += int(nd["direct_tok"]) * 10

    root_fin = _finalize_nudge_buckets(root_buckets)
    result: Dict[str, Any] = {
        "brain_dir": str(resolved_brain),
        "since_days": float(since_days),
        "transcripts_scanned": root_scanned + (sub_scanned if include_subagents else 0),
        "root_transcripts_scanned": root_scanned,
        "subagent_transcripts_scanned": sub_scanned,
        "gross_saved_per_nudge": dict(GROSS_SAVED_PER_NUDGE),
        **root_fin,
    }
    if include_subagents:
        result["subagent_breakdown"] = _finalize_nudge_buckets(sub_buckets)
    return result


class OrganImmuneSystem:
    """
    Organ 05: The Blood-Brain Barrier (BBB) - Context Shield, AST Gate & Vascular Defense.
    Provides PreToolUse / PostToolUse security gates, AST-aware file inspection,
    Vascular traffic egress monitoring, shell bloat prevention, and audit telemetry.
    """

    @classmethod
    def inspect_shell_command_bloat(cls, cmd_line: str) -> Dict[str, Any]:
        """
        Context-Shield Pre-Gate: Intercept shell commands that attempt to bypass
        the read_file slice gate with unbounded dumps, directory crawls, or test floods.
        """
        return inspect_shell_command_bloat(cmd_line)

    @classmethod
    def classify_airlock_permeability(
        cls,
        task_query: str = "",
        file_count_est: int = 1,
        retry_strikes: int = 0,
        target_files: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Classify a task into STRICT_AIRLOCK, SELECTIVE_PERFUSION, or FULL_PERFUSION."""
        from whole_body_compute.organs.immune import classify_airlock_permeability

        return classify_airlock_permeability(
            task_query=task_query,
            file_count_est=file_count_est,
            retry_strikes=retry_strikes,
            target_files=target_files,
        )

    @classmethod
    def evaluate_pre_tool(cls, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate pre-tool invocation through BBB gates."""
        from whole_body_compute.organs.immune import run_ide_pre_tool_hook

        return run_ide_pre_tool_hook(payload)

    @classmethod
    def evaluate_post_tool(cls, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate post-tool execution through BBB verification."""
        from whole_body_compute.organs.immune import run_ide_post_tool_hook

        return run_ide_post_tool_hook(payload)

    @classmethod
    def slice_post_tool_output_buffer(
        cls,
        raw_output: Any,
        tool_name: str = "tool_output",
        target_path: Optional[str | Path] = None,
        max_lines: int = 250,
        max_bytes: int = 8000,
        step_idx: int = 0,
        head_lines: int = 30,
        tail_lines: int = 15,
    ) -> Dict[str, Any]:
        """Slice oversized post-tool output buffers prior to LLM context ingestion."""
        return slice_post_tool_output_buffer(
            raw_output=raw_output,
            tool_name=tool_name,
            target_path=target_path,
            max_lines=max_lines,
            max_bytes=max_bytes,
            step_idx=step_idx,
            head_lines=head_lines,
            tail_lines=tail_lines,
        )

    @classmethod
    def get_scorecard(
        cls,
        limit: int = 50,
        window: str = "all",
        show_tools: bool = False,
        show_blocked: bool = False,
    ) -> Dict[str, Any]:
        """Retrieve the empirical Pre/Post Immune Gate & Context-Shield metrics."""
        return get_immune_pre_post_scorecard(
            limit=limit,
            window=window,
            show_tools=show_tools,
            show_blocked=show_blocked,
        )

    @classmethod
    def get_context_shield_summary(
        cls,
        limit: int = 50,
        window: str = "all",
        show_tools: bool = False,
        show_blocked: bool = False,
    ) -> Dict[str, Any]:
        """Retrieve the empirical Context-Shield Scorecard & Bicameral Compute Split."""
        return get_context_shield_summary(
            limit=limit,
            window=window,
            show_tools=show_tools,
            show_blocked=show_blocked,
        )

    @classmethod
    def rotate_audit_log(
        cls,
        audit_log_path: Optional[Path | str] = None,
        *,
        max_bytes: Optional[int] = None,
        keep_bytes: Optional[int] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Rotate oversized `immune_audit.jsonl` atomically with zero missing-file window."""
        return rotate_immune_audit_log(
            audit_log_path=audit_log_path,
            max_bytes=max_bytes,
            keep_bytes=keep_bytes,
            force=force,
        )

    @classmethod
    def format_scorecard_table(
        cls,
        limit: int = 10,
        window: str = "all",
        show_tools: bool = False,
        show_blocked: bool = False,
    ) -> str:
        """Format the scorecard table with optional tool and blocked breakdowns."""
        return format_immune_scorecard_table(
            limit=limit,
            window=window,
            show_tools=show_tools,
            show_blocked=show_blocked,
        )


try:
    import sys as _sys_mod

    _immune_mod = _sys_mod.modules.get("whole_body_compute.organs.immune")
    if _immune_mod is not None and not hasattr(_immune_mod, "rotate_immune_audit_log"):
        setattr(_immune_mod, "rotate_immune_audit_log", rotate_immune_audit_log)
except Exception:
    pass
