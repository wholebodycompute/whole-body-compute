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

from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.organs.cognitive_sentry import CognitiveThermalSentry
from whole_body_compute.organs.proprioception import _extract_planner_tokens_from_entry

logger = logging.getLogger("whole_body_compute.organs.active_conversations")

FLUSH_GRACE_SECONDS = 2.0

_TRANSCRIPT_CACHE_MAX_ENTRIES = 512
_TRANSCRIPT_CACHE_LOCK = threading.Lock()
_TRANSCRIPT_CACHE: OrderedDict[
    tuple[str, int, int, int, int, int, int], tuple[Any, str, int, int]
] = OrderedDict()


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


def _extract_transcript_extras(transcript_path: Path) -> tuple[str, int, int]:
    """
    Single lightweight pass over `transcript.jsonl` to extract:
      - first user message text (for title fallback)
      - latest PLANNER_RESPONSE live context token count
      - active-epoch user turn count (reset at each CHECKPOINT entry)
    """
    first_user_msg = ""
    live_tokens = 0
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
    except OSError as exc:
        logger.debug("Failed reading transcript extras %s: %s", transcript_path, exc)
    return first_user_msg, live_tokens, user_turns


def _fetch_conversation_titles() -> dict[str, str]:
    """Fetch conversation thread names from Antigravity's ConversationService."""
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN")
    ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS")
    if not csrf or not ls_addr:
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

    titles: dict[str, str] = {}
    for conv in payload.get("conversations") or []:
        if not isinstance(conv, dict):
            continue
        cid = str(conv.get("id") or "").strip()
        if not cid:
            continue
        annotations = conv.get("annotations")
        state = conv.get("state")
        title = ""
        if isinstance(annotations, dict):
            title = str(annotations.get("title") or "").strip()
        if not title and isinstance(state, dict):
            title = str(state.get("summary") or "").strip()
        if title:
            titles[cid] = title
    return titles


def get_active_conversations_telemetry(
    brain_dir: str | Path | None = None,
    dot_store: Any = None,
    fade_window_hours: float = 24.0,
    include_flushed: bool = False,
    sort_by: str = "csi",
    now_ts: float | None = None,
    max_conversations: int | None = None,
) -> dict[str, Any]:
    """
    Aggregate CSI, flush state, and 24h staleness decay across all Antigravity
    conversations in `brain_dir`.
    """
    now = float(now_ts) if now_ts is not None else time.time()
    fade_window = max(0.1, float(fade_window_hours))
    sort_key = (sort_by or "csi").strip().lower()
    thread_titles = _fetch_conversation_titles()
    sentry = CognitiveThermalSentry(brain_dir=Path(brain_dir) if brain_dir is not None else None)
    flush_timestamps = _load_latest_flush_timestamps(dot_store=dot_store)

    conversations: list[dict[str, Any]] = []
    flushed_hidden = 0

    if sentry.brain_dir.is_dir():
        transcript_paths = sorted(
            sentry.brain_dir.glob("*/.system_generated/logs/transcript.jsonl")
        )
    else:
        transcript_paths = []

    if (
        max_conversations is not None
        and max_conversations > 0
        and sort_key == "recent"
        and include_flushed
    ):
        statted: list[tuple[float, Path]] = []
        for tp in transcript_paths:
            try:
                statted.append((float(os.path.getmtime(tp)), tp))
            except OSError:
                continue
        statted.sort(key=lambda item: item[0], reverse=True)
        transcript_paths = [tp for _, tp in statted[:max_conversations]]

    for transcript_path in transcript_paths:
        conv_id = transcript_path.parents[2].name
        short_id = conv_id[:8]
        try:
            compact_stat = os.stat(transcript_path)
            last_activity_ts = float(compact_stat.st_mtime)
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
            metrics, fallback_user_msg, live_tokens, user_turns = cached
        else:
            try:
                metrics = sentry.inspect_conversation(conv_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping conversation %s due to inspection error: %s", conv_id, exc)
                continue

            if metrics is None:
                continue

            fallback_user_msg, live_tokens, user_turns = _extract_transcript_extras(transcript_path)
            if live_tokens <= 0:
                live_tokens = round((float(metrics.full_size_kb) * 1024.0) / 4.0)

            with _TRANSCRIPT_CACHE_LOCK:
                _TRANSCRIPT_CACHE[cache_key] = (metrics, fallback_user_msg, live_tokens, user_turns)
                _TRANSCRIPT_CACHE.move_to_end(cache_key)
                while len(_TRANSCRIPT_CACHE) > _TRANSCRIPT_CACHE_MAX_ENTRIES:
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

        conversations.append(
            {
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
                "compaction_count": int(metrics.compaction_count),
                "last_activity_ts": round(last_activity_ts, 3),
                "age_hours": round(age_hours, 3),
                "staleness": round(staleness, 3),
                "opacity": opacity,
                "grayscale": grayscale,
                "flushed": flushed,
                "resumed_after_flush": resumed_after_flush,
                "last_flush_ts": last_flush_ts,
                "uri": f"antigravity://conversation/{conv_id}",
            }
        )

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
