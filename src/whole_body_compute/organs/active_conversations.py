"""
Active Conversations CSI Telemetry Aggregator.

Discovers Antigravity conversation transcripts in `brain_dir`, computes
Context Saturation Index (CSI) via `CognitiveThermalSentry`, reconciles
Glymphatic Flush state from `DotMemoryStore` (`state_capsules`), and applies
24-hour staleness decay for the Telemetry Dashboard.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import sqlite3
import subprocess
import threading
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_is_testing
from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.organs.cognitive_sentry import CognitiveThermalSentry
from whole_body_compute.organs.proprioception import _extract_planner_tokens_from_entry

logger = logging.getLogger("whole_body_compute.organs.active_conversations")

# Allow post-flush receipt echo writes (Spinal Flush Reflex ~1-5s) before marking a thread resumed.
FLUSH_GRACE_SECONDS = 15.0

_TRANSCRIPT_CACHE_MAX_ENTRIES = 8192
_TRANSCRIPT_CACHE_LOCK = threading.Lock()
_TRANSCRIPT_CACHE: OrderedDict[
    tuple[str, int, int, int, int, int, int], tuple[Any, str, int, int, bool]
] = OrderedDict()

_CONV_META_CACHE_TTL_SEC = 2.5
_CONV_META_LOCK = threading.Lock()
_CONV_META_CACHE: tuple[float, dict[str, dict[str, Any]]] | None = None


def _clear_conversation_meta_cache() -> None:
    global _CONV_META_CACHE
    with _CONV_META_LOCK:
        _CONV_META_CACHE = None


def _parse_timestamp(value: Any) -> float | None:
    """Parse an epoch int/float or ISO-8601 string into epoch seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    try:
        dt = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt.timestamp()
    except ValueError:
        return None


def _load_latest_flush_timestamps(
    dot_store: Any = None,
) -> dict[str, float]:
    """
    Query `state_capsules` for MAX(created_at) per conv_id.
    Accepts a DotMemoryStore instance, a Path/str to a SQLite DB, or None (default store).
    """
    flush_map: dict[str, float] = {}
    conn: sqlite3.Connection | None = None
    should_close = False

    try:
        if dot_store is None:
            from whole_body_compute.local.dot_memory import DotMemoryStore

            store = DotMemoryStore()
            conn = store._connect()
            should_close = True
        elif isinstance(dot_store, (str, Path)):
            db_path = Path(dot_store).expanduser()
            if not db_path.is_file():
                return flush_map
            conn = connect_sqlite(db_path, readonly=True)
            should_close = True
        elif hasattr(dot_store, "_connect"):
            conn = dot_store._connect()
            should_close = True
        elif isinstance(dot_store, sqlite3.Connection):
            conn = dot_store
        else:
            return flush_map

        cur = conn.execute(
            "SELECT conv_id, MAX(created_at) FROM state_capsules GROUP BY conv_id"
        )
        for conv_id, max_created in cur.fetchall():
            if not conv_id:
                continue
            ts = _parse_timestamp(max_created)
            if ts is not None:
                flush_map[str(conv_id)] = ts
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not query state_capsules for flush timestamps: %s", exc)
    finally:
        if should_close and conn is not None:
            try:
                conn.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring error closing SQLite connection: %s", exc)

    return flush_map


def _clean_title(raw: str, fallback: str, max_len: int = 80) -> str:
    text = " ".join(str(raw or "").split()).strip()
    if not text:
        return fallback
    if len(text) > max_len:
        return text[: max_len - 1].rstrip() + "…"
    return text


def _extract_transcript_extras(transcript_path: Path) -> tuple[str, int, int, bool]:
    """
    Single lightweight pass over `transcript.jsonl` to extract:
      - first user message text (for title fallback)
      - latest PLANNER_RESPONSE live context token count (reset at each CHECKPOINT)
      - active-epoch user turn count (reset at each CHECKPOINT entry)
      - whether `live_tokens` came from an exact metered PLANNER_RESPONSE
    """
    first_user_msg = ""
    live_tokens = 0
    live_tokens_exact = False
    user_turns = 0
    try:
        with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry, dict):
                    continue
                if entry.get("type") == "CHECKPOINT":
                    user_turns = 0
                    live_tokens = 0
                    live_tokens_exact = False
                etype = str(entry.get("type") or "").upper()
                role = str(entry.get("role") or "").lower()
                if etype == "USER_INPUT" or role == "user":
                    user_turns += 1
                    if not first_user_msg:
                        content = (
                            entry.get("userInput", {}).get("items", [{}])[0].get("text")
                            if isinstance(entry.get("userInput"), dict)
                            and isinstance(entry.get("userInput", {}).get("items"), list)
                            and entry["userInput"]["items"]
                            and isinstance(entry["userInput"]["items"][0], dict)
                            else None
                        )
                        if not content:
                            content = entry.get("content") or entry.get("text") or entry.get("message")
                        if isinstance(content, str) and content.strip():
                            first_user_msg = content.strip()
                if entry.get("type") == "PLANNER_RESPONSE":
                    toks = _extract_planner_tokens_from_entry(entry)
                    if toks and toks > 0:
                        live_tokens = int(toks)
                        live_tokens_exact = True
    except OSError as exc:
        logger.debug("Failed reading transcript extras %s: %s", transcript_path, exc)
    return first_user_msg, live_tokens, user_turns, live_tokens_exact


def _fetch_conversation_meta() -> dict[str, dict[str, Any]]:
    """Fetch conversation titles and live run state from Antigravity's ConversationService."""
    global _CONV_META_CACHE
    use_cache = not wbc_is_testing()
    now_mono = time.monotonic()
    if use_cache:
        with _CONV_META_LOCK:
            if _CONV_META_CACHE is not None and (now_mono - _CONV_META_CACHE[0]) < _CONV_META_CACHE_TTL_SEC:
                return dict(_CONV_META_CACHE[1])

    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    if not csrf or not ls_addr:
        try:
            from whole_body_compute.daily_coach.antigravity_bridge import (
                _discover_credentials,
            )

            disc_ls, disc_csrf, _ = _discover_credentials()
            ls_addr = ls_addr or disc_ls
            csrf = csrf or disc_csrf
        except Exception:  # noqa: BLE001
            try:
                ps_out = subprocess.check_output(["ps", "ax", "-o", "pid,command"], text=True, timeout=1.0)
                for line in ps_out.splitlines():
                    if "sidecar_sdk" in line and "grep" not in line:
                        spid = line.strip().split()[0]
                        env_out = subprocess.check_output(["ps", "eww", "-p", spid], text=True, timeout=1.0)
                        found = dict(re.findall(r"(ANTIGRAVITY_[A-Z_]+)=([^\s]+)", env_out))
                        if found.get("ANTIGRAVITY_CSRF_TOKEN") and found.get("ANTIGRAVITY_LS_ADDRESS"):
                            csrf = csrf or found["ANTIGRAVITY_CSRF_TOKEN"]
                            ls_addr = ls_addr or found["ANTIGRAVITY_LS_ADDRESS"]
                            break
            except Exception:  # noqa: BLE001
                return {}

    if not csrf or not ls_addr:
        return {}

    try:
        req = urllib.request.Request(
            f"http://{ls_addr}/product.v1.ConversationService/ListConversations",
            data=b'{"pageSize": 100, "includeArchived": true}',
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": csrf,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {}

    meta: dict[str, dict[str, Any]] = {}
    for conv in payload.get("conversations") or []:
        if not isinstance(conv, dict):
            continue
        cid = str(conv.get("id") or "").strip()
        if not cid:
            continue
        annotations = conv.get("annotations")
        state = conv.get("state")
        metadata = conv.get("metadata")
        title = ""
        archived = False
        if isinstance(annotations, dict):
            title = str(annotations.get("title") or "").strip()
            archived = bool(annotations.get("archived"))
        if not title and isinstance(state, dict):
            title = str(state.get("summary") or "").strip()
        run_state = ""
        if isinstance(state, dict):
            run_state = str(state.get("runState") or "").strip()
        raw_tags = metadata.get("tags") if isinstance(metadata, dict) else None
        tags = [str(t).strip() for t in raw_tags if str(t).strip()] if isinstance(raw_tags, list) else []
        parent_id = str(metadata.get("parentConversationId") or "").strip() if isinstance(metadata, dict) else ""
        meta[cid] = {
            "title": title,
            "run_state": run_state,
            "is_running": run_state == "RUN_STATE_RUNNING",
            "archived": archived,
            "tags": tags,
            "parent_conversation_id": parent_id,
        }
    if use_cache:
        with _CONV_META_LOCK:
            _CONV_META_CACHE = (time.monotonic(), meta)
    return meta


def _fetch_conversation_titles() -> dict[str, str]:
    """Fetch conversation thread names from Antigravity's ConversationService."""
    return {
        cid: str(info.get("title") or "")
        for cid, info in _fetch_conversation_meta().items()
        if info.get("title")
    }


_ORIG_FETCH_CONVERSATION_TITLES = _fetch_conversation_titles


def get_active_conversations_telemetry(
    brain_dir: str | Path | None = None,
    dot_store: Any = None,
    fade_window_hours: float = 24.0,
    include_flushed: bool = False,
    include_archived: bool = True,
    exclude_conv_ids: set[str] | frozenset[str] | None = None,
    sort_by: str = "csi",
    now_ts: float | None = None,
    max_conversations: int | None = None,
    min_mtime: float | None = None,
) -> dict[str, Any]:
    """
    Aggregate CSI, flush state, and 24h staleness decay across all Antigravity
    conversations in `brain_dir`.
    """
    now = float(now_ts) if now_ts is not None else time.time()
    fade_window = max(0.1, float(fade_window_hours))
    sort_key = (sort_by or "csi").strip().lower()
    if _fetch_conversation_titles is not _ORIG_FETCH_CONVERSATION_TITLES:
        thread_titles = _fetch_conversation_titles()
        thread_meta: dict[str, dict[str, Any]] = {}
    else:
        thread_meta = _fetch_conversation_meta()
        thread_titles = {
            cid: str(info.get("title") or "")
            for cid, info in thread_meta.items()
            if info.get("title")
        }
    from types import SimpleNamespace

    resolved_brain_dir = (
        Path(brain_dir)
        if brain_dir is not None
        else Path.home() / ".gemini" / "antigravity" / "brain"
    )
    try:
        sentry: Any = CognitiveThermalSentry(brain_dir=Path(brain_dir) if brain_dir is not None else None)
    except Exception as exc:
        if exc.__class__.__name__ != "ProUpgradeRequiredError":
            raise
        logger.debug("Using read-only Community conversation fallback (ProUpgradeRequiredError)")

        class _ReadOnlyCommunitySentry:
            """Lightweight open-core fallback when Pro CognitiveThermalSentry is stubbed."""

            def __init__(self, root: Path) -> None:
                self.brain_dir = root

            def inspect_conversation(self, cid: str) -> Any | None:
                tp = self.brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
                try:
                    st = os.stat(tp)
                except OSError:
                    return None
                size_kb = max(0.0, float(st.st_size) / 1024.0)
                return SimpleNamespace(
                    short_id=cid[:8],
                    first_prompt="",
                    csi=round(min(1.0, size_kb / 1200.0), 3),
                    peak_csi=round(min(1.0, size_kb / 1200.0), 3),
                    health_tier="RED" if size_kb >= 900.0 else ("YELLOW" if size_kb >= 500.0 else "GREEN"),
                    steps=0,
                    planner_turns=0,
                    full_size_kb=round(size_kb, 1),
                    compaction_count=0,
                )

        sentry = _ReadOnlyCommunitySentry(resolved_brain_dir)
    flush_timestamps = _load_latest_flush_timestamps(dot_store=dot_store)

    conversations: list[dict[str, Any]] = []
    flushed_hidden = 0

    pre_sorted_stats: dict[Path, os.stat_result] = {}
    early_stop_limit = (
        max_conversations
        if (max_conversations is not None and max_conversations > 0 and sort_key == "recent")
        else None
    )
    transcript_paths: list[Path] = []
    if sentry.brain_dir.is_dir():
        raw_matches: list[tuple[float, str, os.stat_result]] = []
        rel_transcript = os.path.join(".system_generated", "logs", "transcript.jsonl")
        try:
            with os.scandir(sentry.brain_dir) as it:
                for entry in it:
                    tp_str = os.path.join(entry.path, rel_transcript)
                    try:
                        st = os.stat(tp_str)
                    except OSError:
                        continue
                    mt = float(st.st_mtime)
                    if min_mtime is not None and mt < min_mtime:
                        continue
                    raw_matches.append((mt, tp_str, st))
        except OSError:
            raw_matches = []

        if early_stop_limit is not None:
            raw_matches.sort(key=lambda item: item[0], reverse=True)
            if include_flushed and include_archived and not exclude_conv_ids:
                raw_matches = raw_matches[:early_stop_limit]
        else:
            raw_matches.sort(key=lambda item: item[1])

        for _, tp_str, st in raw_matches:
            tp = Path(tp_str)
            transcript_paths.append(tp)
            pre_sorted_stats[tp] = st

    cache_max_entries = max(_TRANSCRIPT_CACHE_MAX_ENTRIES, len(transcript_paths) + 512)

    for transcript_path in transcript_paths:
        if early_stop_limit is not None and len(conversations) >= early_stop_limit:
            break
        conv_id = transcript_path.parents[2].name
        if not include_archived and (
            (exclude_conv_ids and conv_id in exclude_conv_ids)
            or bool((thread_meta.get(conv_id) or {}).get("archived"))
        ):
            continue
        short_id = conv_id[:8]
        try:
            compact_stat = pre_sorted_stats.get(transcript_path) or os.stat(transcript_path)
            last_activity_ts = float(compact_stat.st_mtime)
            if min_mtime is not None and last_activity_ts < min_mtime:
                continue
            compact_ino = compact_stat.st_ino
            compact_mtime_ns = compact_stat.st_mtime_ns
            compact_size = compact_stat.st_size
        except OSError:
            continue

        last_flush_ts = flush_timestamps.get(conv_id)
        flushed = False
        resumed_after_flush = False

        if last_flush_ts is not None:
            if last_activity_ts <= last_flush_ts + FLUSH_GRACE_SECONDS:
                flushed = True
                if not include_flushed:
                    flushed_hidden += 1
                    continue
            else:
                resumed_after_flush = True

        try:
            full_stat = os.stat(transcript_path.with_name("transcript_full.jsonl"))
            full_ino = full_stat.st_ino
            full_mtime_ns = full_stat.st_mtime_ns
            full_size = full_stat.st_size
        except OSError:
            full_ino = 0
            full_mtime_ns = 0
            full_size = 0

        cache_key = (
            str(transcript_path),
            compact_ino,
            compact_mtime_ns,
            compact_size,
            full_ino,
            full_mtime_ns,
            full_size,
        )
        with _TRANSCRIPT_CACHE_LOCK:
            cached = _TRANSCRIPT_CACHE.get(cache_key)
            if cached is not None:
                _TRANSCRIPT_CACHE.move_to_end(cache_key)

        if cached is not None:
            metrics, fallback_user_msg, live_tokens, user_turns, live_tokens_exact = cached
        else:
            try:
                metrics = sentry.inspect_conversation(conv_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping conversation %s due to inspection error: %s", conv_id, exc)
                continue

            if metrics is None:
                continue

            fallback_user_msg, live_tokens, user_turns, live_tokens_exact = _extract_transcript_extras(
                transcript_path
            )
            if live_tokens <= 0:
                live_tokens = round((float(metrics.full_size_kb) * 1024.0) / 4.0)
                live_tokens_exact = False

            with _TRANSCRIPT_CACHE_LOCK:
                _TRANSCRIPT_CACHE[cache_key] = (
                    metrics,
                    fallback_user_msg,
                    live_tokens,
                    user_turns,
                    live_tokens_exact,
                )
                _TRANSCRIPT_CACHE.move_to_end(cache_key)
                while len(_TRANSCRIPT_CACHE) > cache_max_entries:
                    _TRANSCRIPT_CACHE.popitem(last=False)

        raw_title = thread_titles.get(conv_id) or metrics.first_prompt or fallback_user_msg
        title = _clean_title(raw_title, fallback=short_id)

        age_hours = max(0.0, (now - last_activity_ts) / 3600.0)
        staleness = min(1.0, age_hours / fade_window)
        opacity = round(max(0.18, 1.0 - 0.82 * staleness), 3)
        grayscale = round(staleness, 3)

        health_tier = str(metrics.health_tier or "GREEN").upper()
        if health_tier not in ("GREEN", "YELLOW", "RED"):
            health_tier = "GREEN"

        conv_meta = thread_meta.get(conv_id) or {}
        run_state = str(conv_meta.get("run_state") or "").strip()
        is_running = bool(conv_meta.get("is_running")) or run_state == "RUN_STATE_RUNNING"
        is_archived = bool(conv_meta.get("archived"))
        tags = list(conv_meta.get("tags") or [])
        parent_cid = str(conv_meta.get("parent_conversation_id") or "").strip()

        conv_entry: dict[str, Any] = {
            "conv_id": conv_id,
            "short_id": metrics.short_id or short_id,
            "title": title,
            "csi": round(float(metrics.csi), 3),
            "peak_csi": round(float(metrics.peak_csi), 3),
            "health_tier": health_tier,
            "steps": int(metrics.steps),
            "turns": int(user_turns),
            "planner_turns": int(getattr(metrics, "planner_turns", 0) or 0),
            "full_size_kb": round(float(metrics.full_size_kb), 1),
            "live_context_tokens": int(live_tokens),
            "live_tokens_exact": bool(live_tokens_exact),
            "compaction_count": int(metrics.compaction_count),
            "last_activity_ts": round(last_activity_ts, 3),
            "age_hours": round(age_hours, 3),
            "staleness": round(staleness, 3),
            "opacity": opacity,
            "grayscale": grayscale,
            "flushed": flushed,
            "resumed_after_flush": resumed_after_flush,
            "last_flush_ts": last_flush_ts,
            "run_state": run_state,
            "is_running": is_running,
            "archived": is_archived,
            "uri": f"antigravity://conversation/{conv_id}",
        }
        if tags:
            conv_entry["tags"] = tags
        if parent_cid:
            conv_entry["parent_conversation_id"] = parent_cid
        conversations.append(conv_entry)

    if sort_key == "recent":
        conversations.sort(key=lambda item: (-item["last_activity_ts"], -item["csi"]))
    elif sort_key == "size":
        conversations.sort(key=lambda item: (-item["full_size_kb"], -item["csi"]))
    else:
        conversations.sort(key=lambda item: (-item["csi"], -item["last_activity_ts"]))

    if max_conversations is not None and max_conversations > 0:
        conversations = conversations[:max_conversations]

    red_count = sum(1 for c in conversations if c["health_tier"] == "RED")
    yellow_count = sum(1 for c in conversations if c["health_tier"] == "YELLOW")
    green_count = sum(1 for c in conversations if c["health_tier"] == "GREEN")

    return {
        "conversations": conversations,
        "summary": {
            "total": len(conversations),
            "red": red_count,
            "yellow": yellow_count,
            "green": green_count,
            "flushed_hidden": flushed_hidden,
        },
        "fade_window_hours": fade_window_hours,
        "updated_at": now,
    }
