"""Incremental slim JSONL event loader and short-TTL scorecard cache for `immune_scorecard`."""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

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
    "harness_name",
    "file_changed",
)

_MEM_SLIM_CACHE: dict[str, Any] = {}
_MEM_ALL_SLIM_CACHE: dict[str, Any] = {}
_SLIM_CACHE_LOCK = threading.Lock()
_SCORECARD_MEM_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_SCORECARD_MEM_LOCK = threading.Lock()


def _to_slim_event(d: dict[str, Any]) -> dict[str, Any]:
    slim = {
        k: d[k]
        for k in _SLIM_KEEP_KEYS
        if k in d and d[k] not in (False, 0, 0.0, None, "")
    }
    if "timestamp" in d:
        slim["timestamp"] = float(d.get("timestamp") or 0.0)
    if "harness_name" not in slim:
        sv = d.get("sensory_vector")
        if isinstance(sv, dict) and sv.get("harness_name"):
            slim["harness_name"] = sv["harness_name"]
    if d.get("reason"):
        slim["reason"] = d["reason"]
    return slim


def _write_slim_cache_json(
    log_path: Path, cache_file: Path, cache_stem: str, now_ts: float, data: dict[str, Any]
) -> None:
    if os.path.islink(cache_file):
        return
    try:
        for stale in log_path.parent.glob(f"{cache_stem}.slim_cache.*.tmp"):
            try:
                if not stale.is_symlink() and stale.is_file() and (now_ts - stale.stat().st_mtime) > 300.0:
                    stale.unlink(missing_ok=True)
            except OSError:
                continue
    except OSError:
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
    except (OSError, TypeError, ValueError):
        try:
            tmp_cache.unlink(missing_ok=True)
        except OSError:
            return


def _load_all_slim_events(log_path: Path, path_key: str, file_size: int) -> list[dict[str, Any]]:
    try:
        with _SLIM_CACHE_LOCK, open(log_path, "rb") as f:
            head_sig_hex = f.read(256).hex()
            mem_all = _MEM_ALL_SLIM_CACHE.get(path_key)
            if (
                mem_all
                and mem_all.get("head_sig") == head_sig_hex
                and file_size >= int(mem_all.get("size", 0))
            ):
                cached_size = int(mem_all["size"])
                all_events: list[dict[str, Any]] = mem_all["events"]
                if file_size > cached_size:
                    f.seek(cached_size)
                    for raw_ln in f:
                        if not raw_ln.strip():
                            continue
                        try:
                            all_events.append(_to_slim_event(json.loads(raw_ln)))
                        except (TypeError, ValueError):
                            continue
                    mem_all["size"] = file_size
                return list(all_events)

            f.seek(0)
            all_events = []
            for raw_ln in f:
                if not raw_ln.strip():
                    continue
                try:
                    all_events.append(_to_slim_event(json.loads(raw_ln)))
                except (TypeError, ValueError):
                    continue
            _MEM_ALL_SLIM_CACHE[path_key] = {
                "head_sig": head_sig_hex,
                "size": file_size,
                "events": all_events,
            }
            return list(all_events)
    except OSError:
        return []


def _load_windowed_audit_events(
    log_path: Path, cutoff: float | None
) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    try:
        file_size = log_path.stat().st_size
    except OSError:
        return []

    if file_size < 1_000_000:
        out: list[dict[str, Any]] = []
        try:
            with open(log_path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                        if cutoff is not None and float(ev.get("timestamp", 0.0)) < cutoff:
                            continue
                        out.append(ev)
                    except (TypeError, ValueError):
                        continue
        except OSError:
            return out
        return out

    path_key = str(log_path.resolve())
    if cutoff is None:
        return _load_all_slim_events(log_path, path_key, file_size)

    cache_file = (
        log_path.with_suffix(".slim_cache.json")
        if log_path.suffix
        else log_path.with_name(f"{log_path.name}.slim_cache.json")
    )
    cache_stem = log_path.stem if log_path.suffix else log_path.name
    now_ts = time.time()
    target_min_cutoff = min(cutoff, now_ts - 8 * 86400.0)
    max_cache_bytes = 64 * 1024 * 1024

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
                events: list[dict[str, Any]] = mem["events"]
                if file_size > cached_size:
                    f.seek(cached_size)
                    for raw_ln in f.read().splitlines():
                        if not raw_ln.strip():
                            continue
                        try:
                            events.append(_to_slim_event(json.loads(raw_ln)))
                        except (TypeError, ValueError):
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
                                except (TypeError, ValueError):
                                    continue
                            disk["size"] = file_size
                            if delta_bytes > 65536:
                                prune_ts = now_ts - 8 * 86400.0
                                events = [
                                    e for e in events if float(e.get("timestamp", 0.0)) >= prune_ts
                                ]
                                disk["events"] = events
                                disk["min_cutoff"] = prune_ts
                                _write_slim_cache_json(log_path, cache_file, cache_stem, now_ts, disk)
                        _MEM_SLIM_CACHE[path_key] = disk
                        return [e for e in events if float(e.get("timestamp", 0.0)) >= cutoff]
                except (OSError, TypeError, ValueError):
                    disk = None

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
            except (TypeError, ValueError):
                continue

        payload = {
            "head_sig": head_sig_hex,
            "size": file_size,
            "min_cutoff": target_min_cutoff,
            "events": events,
        }
        _MEM_SLIM_CACHE[path_key] = payload
        _write_slim_cache_json(log_path, cache_file, cache_stem, now_ts, payload)
        return [e for e in events if float(e.get("timestamp", 0.0)) >= cutoff]
    except OSError:
        return []


def peek_scorecard_mem_cache(
    log_path: Path,
    *,
    limit: int,
    window: str,
    show_tools: bool,
    show_blocked: bool,
    cid_prefix: str,
    bot_norm: str | None,
) -> tuple[tuple[Any, ...] | None, dict[str, Any] | None]:
    if os.environ.get("WBC_TESTING") == "1" or os.environ.get("PYTEST_CURRENT_TEST"):
        return (None, None)
    if not log_path.is_file():
        return (None, None)
    try:
        st = log_path.stat()
    except OSError:
        return (None, None)
    key = (
        str(log_path),
        st.st_size,
        st.st_mtime_ns,
        int(limit),
        str(window),
        bool(show_tools),
        bool(show_blocked),
        cid_prefix,
        bot_norm,
    )
    now_mono = time.monotonic()
    with _SCORECARD_MEM_LOCK:
        hit = _SCORECARD_MEM_CACHE.get(key)
        if hit is not None and (now_mono - hit[0]) < 10.0:
            return (key, copy.deepcopy(hit[1]))
    return (key, None)


def store_scorecard_mem_cache(key: tuple[Any, ...] | None, result: dict[str, Any]) -> None:
    if key is None:
        return
    with _SCORECARD_MEM_LOCK:
        if len(_SCORECARD_MEM_CACHE) >= 8:
            oldest_k = min(_SCORECARD_MEM_CACHE, key=lambda k: _SCORECARD_MEM_CACHE[k][0])
            _SCORECARD_MEM_CACHE.pop(oldest_k, None)
        _SCORECARD_MEM_CACHE[key] = (time.monotonic(), copy.deepcopy(result))
