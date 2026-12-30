"""Raw multi-harness JSONL transcript parsers for offline trace replay.

Normalizes Antigravity, Claude Code, Codex, and Hermes transcripts into canonical
`TraceEpisode` / `TraceTurn` objects at $0.00 CPU-only with bounded byte reads.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whole_body_compute.daily_coach.session_collectors import _parse_ts
from whole_body_compute.organs.proprioception import _extract_planner_tokens_from_entry

_MAX_FILE_BYTES = 4 * 1024 * 1024
_DEFAULT_MAX_SESSIONS = 200
_READ_SLICE_THRESHOLD_BYTES = 16_000  # ~4,000 tokens (~400+ lines)
_SHELL_COMPACT_THRESHOLD_BYTES = 8_000  # ~2,000 tokens

_READ_TOOL_NAMES = frozenset({"read_file", "read", "view_file", "cat", "open_file"})
_SHELL_TOOL_NAMES = frozenset(
    {"run_command", "bash", "shell", "execute_command", "terminal", "command_status"}
)


@dataclass(frozen=True)
class TraceTurn:
    """Canonical normalized turn extracted from any supported harness transcript."""

    turn_index: int
    ts: float | None = None
    dt_sec: float | None = None
    model: str = ""
    input_tokens: int = 0
    uncached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    tool_calls: tuple[str, ...] = ()
    tool_output_bytes: int = 0
    read_unbounded_bytes: int = 0
    shell_unbounded_bytes: int = 0


@dataclass
class TraceEpisode:
    """Normalized multi-turn session episode ready for deterministic replay."""

    session_id: str
    harness_id: str
    title: str
    transcript_path: str
    model: str = ""
    turns: list[TraceTurn] = field(default_factory=list)
    last_activity_ts: float = 0.0


def _normalize_tool_name(name: Any) -> str:
    raw = str(name or "").strip().lower()
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    if ":" in raw:
        raw = raw.rsplit(":", 1)[-1]
    return raw


def _is_bounded_read_input(tool_input: Any) -> bool:
    if not isinstance(tool_input, dict):
        return False
    for key in ("start_line", "end_line", "StartLine", "EndLine", "offset", "limit", "lines", "range"):
        val = tool_input.get(key)
        if val is not None and val != "" and val != 0:
            return True
    return False


def _content_byte_len(content: Any) -> int:
    if isinstance(content, str):
        return len(content.encode("utf-8", errors="ignore"))
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict):
                txt = part.get("text") or part.get("content") or ""
                if isinstance(txt, str):
                    total += len(txt.encode("utf-8", errors="ignore"))
            elif isinstance(part, str):
                total += len(part.encode("utf-8", errors="ignore"))
        return total
    if isinstance(content, dict):
        return len(json.dumps(content, separators=(",", ":")).encode("utf-8", errors="ignore"))
    return 0


def _read_jsonl_lines_bounded(path: Path, max_bytes: int = _MAX_FILE_BYTES) -> list[dict[str, Any]]:
    """Read JSONL records safely within a byte cap (skipping symlinks and malformed lines)."""
    if path.is_symlink() or not path.is_file():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
                raw = fh.read(max_bytes)
                nl = raw.find(b"\n")
                if nl != -1:
                    raw = raw[nl + 1 :]
            else:
                raw = fh.read()
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or not line.startswith(b"{"):
            continue
        with contextlib.suppress(UnicodeDecodeError, json.JSONDecodeError):
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
    return records


def parse_claude_code_transcript(path: Path) -> TraceEpisode | None:
    """Parse a Claude Code `.jsonl` session transcript into a canonical TraceEpisode."""
    records = _read_jsonl_lines_bounded(path)
    if not records:
        return None
    turns: list[TraceTurn] = []
    pending_tool_meta: dict[str, tuple[str, bool]] = {}
    p_read = p_shell = p_total = 0
    last_model = ""
    title = path.stem[:44]
    prev_ts: float | None = None
    last_ts = 0.0

    for rec in records:
        ts = _parse_ts(rec.get("timestamp") or rec.get("ts") or rec.get("created_at"))
        if ts is not None and ts > last_ts:
            last_ts = ts
        rec_type = str(rec.get("type") or "").strip().lower()
        msg = rec.get("message") if isinstance(rec.get("message"), dict) else {}
        role = str(msg.get("role") or rec_type).strip().lower()
        content = msg.get("content") if "content" in msg else rec.get("content")

        if role == "user":
            if isinstance(content, str) and content.strip() and title == path.stem[:44]:
                title = " ".join(content.split())[:48]
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = str(block.get("type") or "").lower()
                    if btype == "text" and title == path.stem[:44]:
                        txt = str(block.get("text") or "").strip()
                        if txt:
                            title = " ".join(txt.split())[:48]
                    elif btype == "tool_result":
                        blen = _content_byte_len(block.get("content"))
                        p_total += blen
                        tname, bounded = pending_tool_meta.pop(str(block.get("tool_use_id") or ""), ("", False))
                        if tname in _READ_TOOL_NAMES and not bounded and blen >= _READ_SLICE_THRESHOLD_BYTES:
                            p_read += blen
                        elif tname in _SHELL_TOOL_NAMES and blen >= _SHELL_COMPACT_THRESHOLD_BYTES:
                            p_shell += blen
            continue
        if role != "assistant":
            continue
        model = str(msg.get("model") or rec.get("model") or last_model or "").strip()
        if model:
            last_model = model
        tool_names: list[str] = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and str(block.get("type") or "").lower() == "tool_use":
                    tname = _normalize_tool_name(block.get("name"))
                    tid = str(block.get("id") or "")
                    if tname:
                        tool_names.append(tname)
                    if tid:
                        pending_tool_meta[tid] = (tname, _is_bounded_read_input(block.get("input")))
        usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else rec.get("usage")
        if not isinstance(usage, dict):
            continue
        u_in = int(usage.get("input_tokens") or 0)
        cw = int(usage.get("cache_creation_input_tokens") or usage.get("cache_write_tokens") or 0)
        cr = int(usage.get("cache_read_input_tokens") or usage.get("cache_read_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        total_in = u_in + cw + cr
        if total_in <= 0 and out <= 0:
            continue
        dt_sec = (ts - prev_ts) if (ts is not None and prev_ts is not None and ts >= prev_ts) else None
        if ts is not None:
            prev_ts = ts
        turns.append(
            TraceTurn(
                turn_index=len(turns),
                ts=ts,
                dt_sec=dt_sec,
                model=model or "claude-sonnet-4-5",
                input_tokens=total_in,
                uncached_input_tokens=u_in,
                cache_write_tokens=cw,
                cache_read_tokens=cr,
                output_tokens=out,
                tool_calls=tuple(tool_names),
                tool_output_bytes=p_total,
                read_unbounded_bytes=p_read,
                shell_unbounded_bytes=p_shell,
            )
        )
        p_read = p_shell = p_total = 0

    if not turns:
        return None
    if last_ts <= 0.0:
        with contextlib.suppress(OSError):
            last_ts = float(path.stat().st_mtime)
    return TraceEpisode(
        session_id=path.stem,
        harness_id="claude_code",
        title=title,
        transcript_path=str(path),
        model=last_model or turns[-1].model,
        turns=turns,
        last_activity_ts=last_ts,
    )


def parse_antigravity_transcript(path: Path, session_id: str | None = None) -> TraceEpisode | None:
    """Parse an Antigravity `transcript.jsonl` (top-level PLANNER_RESPONSE + TOOL_RESPONSE)."""
    records = _read_jsonl_lines_bounded(path)
    if not records:
        return None
    turns: list[TraceTurn] = []
    last_model = ""
    fallback_title = (session_id or path.parent.parent.parent.name)[:44]
    title = fallback_title
    prev_ts: float | None = None
    last_ts = 0.0
    pending_tools: list[tuple[str, bool]] = []
    p_read = p_shell = p_total = 0

    for rec in records:
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        ts = _parse_ts(rec.get("created_at") or rec.get("timestamp") or rec.get("ts") or meta.get("createdAt"))
        if ts is not None and ts > last_ts:
            last_ts = ts
        etype = str(rec.get("type") or rec.get("step_type") or "").strip().upper()

        if etype in ("USER_INPUT", "USER") and title == fallback_title:
            txt = str(rec.get("text") or rec.get("content") or rec.get("user_input") or "").strip()
            if txt:
                title = " ".join(txt.split())[:48]
            continue

        if etype in ("TOOL_RESPONSE", "TOOL_RESULT", "GENERIC", "FUNCTION_RESPONSE") or (
            etype != "PLANNER_RESPONSE" and (rec.get("tool_name") or rec.get("tool"))
        ):
            raw_tname = rec.get("tool_name") or rec.get("tool") or rec.get("name")
            if raw_tname:
                tname = _normalize_tool_name(raw_tname)
                bounded = _is_bounded_read_input(rec.get("input") or rec.get("args") or rec.get("tool_input"))
                if pending_tools and pending_tools[0][0] == tname:
                    _, p_bounded = pending_tools.pop(0)
                    bounded = bounded or p_bounded
            elif pending_tools:
                tname, bounded = pending_tools.pop(0)
            else:
                tname, bounded = "", False
            blen = _content_byte_len(rec.get("output") or rec.get("result") or rec.get("content"))
            if blen > 0:
                p_total += blen
                if tname in _READ_TOOL_NAMES and not bounded and blen >= _READ_SLICE_THRESHOLD_BYTES:
                    p_read += blen
                elif tname in _SHELL_TOOL_NAMES and blen >= _SHELL_COMPACT_THRESHOLD_BYTES:
                    p_shell += blen
            if etype != "PLANNER":
                continue

        inline_tname = _normalize_tool_name(rec.get("tool") or rec.get("tool_name"))
        if inline_tname and etype != "PLANNER_RESPONSE":
            blen = _content_byte_len(rec.get("output") or rec.get("result") or rec.get("tool_output"))
            if blen > 0:
                p_total += blen
                bounded = _is_bounded_read_input(rec.get("input") or rec.get("args"))
                if inline_tname in _READ_TOOL_NAMES and not bounded and blen >= _READ_SLICE_THRESHOLD_BYTES:
                    p_read += blen
                elif inline_tname in _SHELL_TOOL_NAMES and blen >= _SHELL_COMPACT_THRESHOLD_BYTES:
                    p_shell += blen

        model = str(rec.get("model") or rec.get("model_name") or meta.get("generatorModel") or meta.get("model") or "").strip()
        if model:
            last_model = model

        tool_names: list[str] = []
        for tc in rec.get("tool_calls") or []:
            if isinstance(tc, dict):
                tn = _normalize_tool_name(tc.get("name") or tc.get("tool_name") or tc.get("tool"))
                if tn:
                    tool_names.append(tn)
                    pending_tools.append((tn, _is_bounded_read_input(tc.get("args") or tc.get("arguments") or tc.get("input"))))

        u_in = max(0, int(rec.get("input_tokens") or 0))
        cr = max(0, int(rec.get("cache_read_tokens") or 0))
        cw = max(0, int(rec.get("cache_write_tokens") or 0))
        out = max(0, int(rec.get("output_tokens") or 0))
        total_in = u_in + cw + cr

        if total_in == 0 and out == 0:
            usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else rec.get("chat_usage")
            if isinstance(usage, dict):
                prompt_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                cr = int(usage.get("cached_tokens") or usage.get("cache_read_input_tokens") or usage.get("cache_read_tokens") or 0)
                cw = int(usage.get("cache_creation_input_tokens") or usage.get("cache_write_tokens") or 0)
                out = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                if prompt_tok > 0 and cr > 0 and prompt_tok >= cr and "prompt_tokens" in usage:
                    u_in = max(0, prompt_tok - cr - cw)
                    total_in = prompt_tok
                else:
                    u_in = prompt_tok
                    total_in = u_in + cw + cr
            else:
                extracted = _extract_planner_tokens_from_entry(rec)
                if isinstance(extracted, int) and extracted > 0:
                    total_in = extracted
                    u_in = extracted

        if total_in <= 0 and out <= 0:
            continue
        dt_sec = (ts - prev_ts) if (ts is not None and prev_ts is not None and ts >= prev_ts) else None
        if ts is not None:
            prev_ts = ts
        turns.append(
            TraceTurn(
                turn_index=len(turns),
                ts=ts,
                dt_sec=dt_sec,
                model=model or last_model or "gemini-2.5-pro",
                input_tokens=total_in,
                uncached_input_tokens=u_in,
                cache_write_tokens=cw,
                cache_read_tokens=cr,
                output_tokens=out,
                tool_calls=tuple(tool_names),
                tool_output_bytes=p_total,
                read_unbounded_bytes=p_read,
                shell_unbounded_bytes=p_shell,
            )
        )
        p_read = p_shell = p_total = 0

    if not turns:
        return None
    if last_ts <= 0.0:
        with contextlib.suppress(OSError):
            last_ts = float(path.stat().st_mtime)
    return TraceEpisode(
        session_id=session_id or path.parent.parent.parent.name,
        harness_id="antigravity",
        title=title,
        transcript_path=str(path),
        model=last_model or turns[-1].model,
        turns=turns,
        last_activity_ts=last_ts,
    )


def parse_generic_jsonl_transcript(path: Path, harness_id: str) -> TraceEpisode | None:
    """Parse Codex / Hermes JSONL transcripts into a canonical TraceEpisode."""
    records = _read_jsonl_lines_bounded(path)
    if not records:
        return None
    turns: list[TraceTurn] = []
    last_model = ""
    prev_ts: float | None = None
    last_ts = 0.0
    p_read = p_shell = p_total = 0
    last_tool_name = ""

    for rec in records:
        ts = _parse_ts(rec.get("timestamp") or rec.get("ts") or rec.get("created_at"))
        if ts is not None and ts > last_ts:
            last_ts = ts
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else rec
        ptype = str(payload.get("type") or rec.get("type") or "").strip().lower()
        if ptype in ("session_meta", "turn_context"):
            m = str(payload.get("model") or "").strip()
            if m:
                last_model = m
            continue
        if ptype in ("function_call", "tool_call"):
            last_tool_name = _normalize_tool_name(payload.get("name"))
            continue
        if ptype in ("function_call_output", "tool_result"):
            blen = _content_byte_len(payload.get("output") or payload.get("content"))
            p_total += blen
            if last_tool_name in _READ_TOOL_NAMES and blen >= _READ_SLICE_THRESHOLD_BYTES:
                p_read += blen
            elif last_tool_name in _SHELL_TOOL_NAMES and blen >= _SHELL_COMPACT_THRESHOLD_BYTES:
                p_shell += blen
            continue
        usage = None
        if ptype == "token_count" and isinstance(payload.get("info"), dict):
            usage = payload["info"].get("last_token_usage") or payload["info"].get("total_token_usage")
        elif isinstance(payload.get("usage"), dict):
            usage = payload["usage"]
        if not isinstance(usage, dict):
            continue
        model = str(payload.get("model") or last_model or ("gpt-5" if harness_id == "codex" else "claude-sonnet-4-5")).strip()
        last_model = model
        in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        cr = int(usage.get("cached_input_tokens") or usage.get("cache_read_input_tokens") or 0)
        cw = int(usage.get("cache_creation_input_tokens") or 0)
        out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        if in_tok <= 0 and out <= 0:
            continue
        u_in = max(0, in_tok - cr - cw) if cr > 0 and in_tok >= cr else in_tok
        dt_sec = (ts - prev_ts) if (ts is not None and prev_ts is not None and ts >= prev_ts) else None
        if ts is not None:
            prev_ts = ts
        turns.append(
            TraceTurn(
                turn_index=len(turns),
                ts=ts,
                dt_sec=dt_sec,
                model=model,
                input_tokens=u_in + cw + cr,
                uncached_input_tokens=u_in,
                cache_write_tokens=cw,
                cache_read_tokens=cr,
                output_tokens=out,
                tool_calls=(last_tool_name,) if last_tool_name else (),
                tool_output_bytes=p_total,
                read_unbounded_bytes=p_read,
                shell_unbounded_bytes=p_shell,
            )
        )
        p_read = p_shell = p_total = 0

    if not turns:
        return None
    if last_ts <= 0.0:
        with contextlib.suppress(OSError):
            last_ts = float(path.stat().st_mtime)
    return TraceEpisode(
        session_id=path.stem,
        harness_id=harness_id,
        title=path.stem[:44],
        transcript_path=str(path),
        model=last_model or turns[-1].model,
        turns=turns,
        last_activity_ts=last_ts,
    )


def discover_trace_episodes(
    *,
    hours: float = 168.0,
    now_ts: float | None = None,
    harness_filter: str | None = None,
    max_sessions: int = _DEFAULT_MAX_SESSIONS,
    claude_dir: str | Path | None = None,
    codex_dir: str | Path | None = None,
    hermes_dir: str | Path | None = None,
    brain_dir: str | Path | None = None,
) -> list[TraceEpisode]:
    """Discover and parse raw multi-harness transcripts within the requested lookback window."""
    now = float(now_ts if now_ts is not None else time.time())
    cutoff = now - max(0.1, float(hours)) * 3600.0
    home = Path.home()
    want = str(harness_filter or "").strip().lower()
    candidates: list[tuple[float, str, Path, str | None]] = []

    if not want or want == "claude_code":
        c_dir = Path(claude_dir).expanduser() if claude_dir else (home / ".claude" / "projects")
        if c_dir.is_dir():
            with contextlib.suppress(OSError), os.scandir(c_dir) as proj_it:
                for proj in proj_it:
                    if proj.is_symlink() or not proj.is_dir(follow_symlinks=False):
                        continue
                    with contextlib.suppress(OSError), os.scandir(proj.path) as file_it:
                        for entry in file_it:
                            if not entry.name.endswith(".jsonl") or entry.is_symlink():
                                continue
                            with contextlib.suppress(OSError):
                                st = entry.stat(follow_symlinks=False)
                                if float(st.st_mtime) >= cutoff and entry.is_file(follow_symlinks=False):
                                    candidates.append((float(st.st_mtime), "claude_code", Path(entry.path), None))

    if not want or want == "antigravity":
        b_dir = Path(brain_dir).expanduser() if brain_dir else (home / ".gemini" / "antigravity" / "brain")
        if b_dir.is_dir():
            with contextlib.suppress(OSError), os.scandir(b_dir) as conv_it:
                for conv in conv_it:
                    if conv.is_symlink() or not conv.is_dir(follow_symlinks=False):
                        continue
                    tpath = Path(conv.path) / ".system_generated" / "logs" / "transcript.jsonl"
                    if tpath.is_symlink() or not tpath.is_file():
                        continue
                    with contextlib.suppress(OSError):
                        st = tpath.stat(follow_symlinks=False)
                        if float(st.st_mtime) >= cutoff:
                            candidates.append((float(st.st_mtime), "antigravity", tpath, conv.name))

    if not want or want == "codex":
        x_dir = Path(codex_dir).expanduser() if codex_dir else (home / ".codex" / "sessions")
        if x_dir.is_dir():
            for root, _, files in os.walk(x_dir, followlinks=False):
                for fn in files:
                    if not fn.endswith(".jsonl"):
                        continue
                    fp = Path(root) / fn
                    if not fp.is_symlink():
                        with contextlib.suppress(OSError):
                            st = fp.stat(follow_symlinks=False)
                            if float(st.st_mtime) >= cutoff:
                                candidates.append((float(st.st_mtime), "codex", fp, None))

    if not want or want == "hermes":
        h_dir = Path(hermes_dir).expanduser() if hermes_dir else (home / ".hermes" / "sessions")
        if h_dir.is_dir():
            with contextlib.suppress(OSError), os.scandir(h_dir) as file_it:
                for entry in file_it:
                    if not entry.name.endswith(".jsonl") or entry.is_symlink():
                        continue
                    with contextlib.suppress(OSError):
                        st = entry.stat(follow_symlinks=False)
                        if float(st.st_mtime) >= cutoff and entry.is_file(follow_symlinks=False):
                            candidates.append((float(st.st_mtime), "hermes", Path(entry.path), None))

    candidates.sort(key=lambda item: item[0], reverse=True)
    episodes: list[TraceEpisode] = []
    for _, hid, fp, cid in candidates[: max(1, int(max_sessions))]:
        ep = (
            parse_claude_code_transcript(fp)
            if hid == "claude_code"
            else (parse_antigravity_transcript(fp, session_id=cid) if hid == "antigravity" else parse_generic_jsonl_transcript(fp, hid))
        )
        if ep is not None and ep.turns:
            episodes.append(ep)
    return episodes
