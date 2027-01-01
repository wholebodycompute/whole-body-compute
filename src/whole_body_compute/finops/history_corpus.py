"""Zero-model local history corpus store (SQLite WAL) for replay & leak mining.

Incrementally ingests read-only snapshots from:
  - ``~/.whole_body_compute/immune_audit.jsonl`` (Pre/Post BBB hook receipts)
  - Optional harness JSONL transcripts
  - ``~/.whole_body_compute/airlock_blobs/`` (deterministic cassette hydration)

Uses ``(inode, byte_offset, mtime_ns)`` watermarks so repeated syncs skip
unchanged bytes and handle file rotation/truncation cleanly. Computes 3-turn
lookahead outcome labels per episode with zero LLM and zero network calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_AIRLOCK_DIR",
    "DEFAULT_AUDIT_PATH",
    "DEFAULT_CORPUS_DB_PATH",
    "EDIT_TOOLS",
    "READ_TOOLS",
    "SHELL_TOOLS",
    "get_corpus_stats",
    "normalize_args_signature",
    "open_corpus_db",
    "redact_snippet",
    "resolve_corpus_db_path",
    "sync_corpus",
]

DEFAULT_CORPUS_DB_PATH = Path.home() / ".whole_body_compute" / "replay_corpus.db"
DEFAULT_AUDIT_PATH = Path.home() / ".whole_body_compute" / "immune_audit.jsonl"
DEFAULT_AIRLOCK_DIR = Path.home() / ".whole_body_compute" / "airlock_blobs"

READ_TOOLS = frozenset({
    "read_file", "read", "view_file", "view_file_outline",
    "view_code_item", "notebookread", "cat", "open_file",
})
SHELL_TOOLS = frozenset({
    "run_command", "bash", "shell", "execute_command",
    "developer__shell", "terminal", "sh", "zsh",
})
EDIT_TOOLS = frozenset({
    "edit_file", "write_file", "edit", "multiedit", "write",
    "notebookedit", "replace_file_content", "multi_replace_file_content", "write_to_file",
})

_MAX_ARGS_JSON_LEN = 2048
_MAX_BLOB_BYTES = 256 * 1024
_CLIFF_CONTEXT_TOKENS = 200_000
_CLIFF_PAYLOAD_BYTES = 65_536

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS file_watermarks (
    path TEXT PRIMARY KEY, inode INTEGER, byte_offset INTEGER, mtime_ns INTEGER, last_sync_ts REAL
);
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY, harness TEXT, started_ts REAL, ended_ts REAL, event_count INTEGER
);
CREATE TABLE IF NOT EXISTS tool_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, event_key TEXT UNIQUE, episode_id TEXT, seq INTEGER,
    ts REAL, harness TEXT, tool_name TEXT, args_json TEXT, args_sig TEXT, target_path TEXT,
    payload_bytes INTEGER, file_lines INTEGER, decision TEXT, tokens_saved INTEGER, reason TEXT,
    bounced_within_3_turns INTEGER DEFAULT 0, retried_verbose_within_3_turns INTEGER DEFAULT 0,
    edited_after_read INTEGER DEFAULT 0, prefix_cache_busted INTEGER DEFAULT 0, cliff_turn INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_tool_events_episode_seq ON tool_events(episode_id, seq);
CREATE INDEX IF NOT EXISTS idx_tool_events_ts ON tool_events(ts);
CREATE INDEX IF NOT EXISTS idx_tool_events_tool ON tool_events(tool_name);
CREATE INDEX IF NOT EXISTS idx_tool_events_decision ON tool_events(decision);
CREATE TABLE IF NOT EXISTS cassettes (
    organ TEXT, input_hash TEXT, output_text TEXT, byte_size INTEGER, created_ts REAL,
    PRIMARY KEY (organ, input_hash)
);
"""

# Redaction patterns ordered from most specific to most general.
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_API_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9\-_]{10,}|pk_(?:live|test)_[A-Za-z0-9\-_]{10,}|"
    r"phc_[A-Za-z0-9\-_]{10,}|gh[pousr]_[A-Za-z0-9_]{12,}|"
    r"AIza[A-Za-z0-9\-_]{16,}|AKIA[0-9A-Z]{12,}|xox[baprs]-[A-Za-z0-9\-]{10,})\b"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|password)"
    r"\s*([:=])\s*['\"]?([^\s'\",;]{6,})['\"]?"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_USERS_PATH_RE = re.compile(r"/Users/[^/\s'\":;,)}\]]+")
_HOME_PATH_RE = re.compile(r"/home/[^/\s'\":;,)}\]]+")

_SHELL_MULTI_WORD_PREFIXES = (
    ("git", "diff"), ("git", "log"), ("git", "status"), ("git", "show"),
    ("uv", "run"), ("python3", "-m"), ("python", "-m"),
    ("docker", "exec"), ("docker", "logs"),
    ("npm", "run"), ("npm", "test"), ("pnpm", "run"),
    ("cargo", "test"), ("cargo", "build"), ("cargo", "check"),
)


def resolve_corpus_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve the replay corpus SQLite path (explicit -> env -> default)."""
    if db_path is not None and str(db_path).strip():
        return Path(db_path).expanduser()
    env_val = os.environ.get("WBC_REPLAY_CORPUS_DB", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return DEFAULT_CORPUS_DB_PATH


def open_corpus_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open the replay corpus database in WAL mode and ensure schema exists."""
    target = resolve_corpus_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(_SCHEMA_SQL)
    return conn


def redact_snippet(text: str) -> str:
    """Scrub API keys, bearer tokens, secrets, emails, and home paths from text."""
    if not text:
        return ""
    out = str(text)
    out = _BEARER_RE.sub("Bearer <redacted>", out)
    out = _API_KEY_PREFIX_RE.sub("<api_key_redacted>", out)
    out = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<redacted>", out)
    out = _EMAIL_RE.sub("<email_redacted>", out)
    out = _USERS_PATH_RE.sub("/Users/<redacted>", out)
    out = _HOME_PATH_RE.sub("/home/<redacted>", out)
    return out


def _normalize_tool(raw_name: Any) -> str:
    name = str(raw_name or "").strip().lower()
    if "." in name:
        name = name.rsplit(".", 1)[-1]
    if ":" in name:
        name = name.rsplit(":", 1)[-1]
    return name or "unknown"


def _strip_shell_env_prefixes(tokens: list[str]) -> list[str]:
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        key = tokens[idx].split("=", 1)[0]
        if key and key.replace("_", "").isalnum():
            idx += 1
        else:
            break
    return tokens[idx:] or tokens


def normalize_args_signature(tool_name: str, target_or_cmd: str) -> str:
    """Cluster tool calls into a compact deterministic signature."""
    tool = _normalize_tool(tool_name)
    raw = str(target_or_cmd or "").strip()
    if not raw:
        return tool
    if tool in SHELL_TOOLS:
        first_line = raw.splitlines()[0].strip()
        toks = _strip_shell_env_prefixes(first_line.split())
        if not toks:
            return tool
        head = toks[0].rsplit("/", 1)[-1].lower()
        if head == "uv" and len(toks) >= 3 and toks[1] == "run":
            sub = toks[2].rsplit("/", 1)[-1].lower()
            if sub in ("pytest", "ruff", "python", "python3", "body"):
                return f"uv run {sub}"
        if len(toks) >= 2:
            pair = (head, toks[1].lower())
            if pair in _SHELL_MULTI_WORD_PREFIXES:
                return f"{pair[0]} {pair[1]}"
        return head[:40]
    p = raw.replace("\\", "/")
    if "/" in p:
        parts = [seg for seg in p.split("/") if seg]
        if len(parts) >= 2:
            return f"{parts[-2]}/{parts[-1]}"[:80]
        if parts:
            return parts[-1][:80]
    return p[:80]


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val) if val is not None and val != "" else default
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None and val != "" else default
    except (TypeError, ValueError):
        return default


def _event_key(episode_id: str, seq: int, tool_name: str, ts: float, extra: str) -> str:
    raw = f"{episode_id}|{seq}|{tool_name}|{ts:.4f}|{extra[:160]}"
    return hashlib.sha1(
        raw.encode("utf-8", errors="ignore"), usedforsecurity=False
    ).hexdigest()[:24]


def _read_new_jsonl_lines(
    conn: sqlite3.Connection,
    path: Path,
    now_ts: float,
) -> tuple[list[dict[str, Any]], bool, int, int, int]:
    """Read only newly appended JSONL lines using `(inode, byte_offset, mtime_ns)`.

    Returns ``(records, skipped_unchanged, inode, new_offset, mtime_ns)``.
    """
    if not path.is_file():
        return [], False, 0, 0, 0
    st = path.stat()
    inode = int(st.st_ino)
    mtime_ns = int(st.st_mtime_ns)
    size = int(st.st_size)
    key = str(path.resolve())
    row = conn.execute(
        "SELECT inode, byte_offset, mtime_ns FROM file_watermarks WHERE path = ?",
        (key,),
    ).fetchone()
    prev_inode = int(row["inode"]) if row else -1
    prev_offset = int(row["byte_offset"]) if row else 0
    prev_mtime = int(row["mtime_ns"]) if row else -1

    if row and prev_inode == inode and prev_offset == size and prev_mtime == mtime_ns:
        return [], True, inode, prev_offset, mtime_ns

    offset = prev_offset
    if not row or prev_inode != inode or size < prev_offset:
        offset = 0

    records: list[dict[str, Any]] = []
    new_offset = offset
    with path.open("rb") as fh:
        fh.seek(offset)
        while True:
            raw_line = fh.readline()
            if not raw_line:
                break
            if not raw_line.endswith(b"\n"):
                # Avoid consuming a partially flushed trailing line; retry next sync.
                break
            new_offset = fh.tell()
            line = raw_line.strip()
            if not line or not line.startswith(b"{"):
                continue
            try:
                obj = json.loads(line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)

    conn.execute(
        """
        INSERT INTO file_watermarks(path, inode, byte_offset, mtime_ns, last_sync_ts)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            inode = excluded.inode,
            byte_offset = excluded.byte_offset,
            mtime_ns = excluded.mtime_ns,
            last_sync_ts = excluded.last_sync_ts
        """,
        (key, inode, new_offset, mtime_ns, now_ts),
    )
    return records, False, inode, new_offset, mtime_ns


def _extract_audit_event(rec: dict[str, Any], fallback_seq: int) -> dict[str, Any] | None:
    phase = str(rec.get("phase") or "pre").strip().lower()
    if phase not in ("pre", "pre_tool", "pretooluse", ""):
        return None
    tool_name = _normalize_tool(rec.get("tool") or rec.get("tool_name") or "")
    if not tool_name or tool_name == "unknown":
        return None
    episode_id = str(rec.get("conversation_id") or rec.get("session_id") or "default").strip()
    seq = _safe_int(rec.get("step_idx") or rec.get("turn_index") or fallback_seq, fallback_seq)
    ts = _safe_float(rec.get("timestamp") or rec.get("ts"), 0.0)
    harness = str(rec.get("harness_name") or rec.get("harness") or "unknown").strip().lower()
    target = str(rec.get("target") or rec.get("target_path") or "").strip()
    decision = str(rec.get("decision") or "allow").strip().lower()
    if (
        rec.get("read_auto_sliced") or rec.get("shell_auto_healed") or rec.get("auto_healed")
    ) and decision == "allow":
        decision = "rewrite"
    tokens_saved = _safe_int(rec.get("direct_tokens_saved")) + _safe_int(
        rec.get("quadratic_tokens_saved")
    )
    reason = str(rec.get("reason") or "")[:300]

    sv = rec.get("sensory_vector") if isinstance(rec.get("sensory_vector"), dict) else {}
    intero = sv.get("interoception") if isinstance(sv.get("interoception"), dict) else {}
    proprio = sv.get("proprioception") if isinstance(sv.get("proprioception"), dict) else {}

    payload_bytes = _safe_int(
        rec.get("payload_bytes")
        or rec.get("output_bytes")
        or rec.get("byte_size")
        or 0
    )
    file_lines = _safe_int(
        rec.get("file_lines")
        or proprio.get("file_lines")
        or 0
    )
    if payload_bytes == 0 and target and tool_name in SHELL_TOOLS:
        payload_bytes = len(target.encode("utf-8", errors="ignore"))

    live_ctx = _safe_int(
        rec.get("live_context_tokens")
        or intero.get("live_context_tokens")
        or rec.get("input_tokens")
        or 0
    )
    prefix_busted = int(
        bool(
            rec.get("prefix_invalidated")
            or rec.get("prefix_cache_busted")
            or rec.get("cache_drop_kind") == "prefix_invalidated"
            or "prefix_invalidated" in reason.lower()
        )
    )
    cliff_turn = int(
        bool(
            rec.get("cliff_turn")
            or live_ctx >= _CLIFF_CONTEXT_TOKENS
            or payload_bytes >= _CLIFF_PAYLOAD_BYTES
        )
    )

    args_obj: dict[str, Any] = {}
    if isinstance(rec.get("args"), dict):
        args_obj = rec["args"]
    elif target:
        args_obj = {"CommandLine": target} if tool_name in SHELL_TOOLS else {"Path": target}
    args_json = json.dumps(args_obj, sort_keys=True, separators=(",", ":"))[:_MAX_ARGS_JSON_LEN]
    args_sig = normalize_args_signature(tool_name, target)
    ek = str(rec.get("event_key") or _event_key(episode_id, seq, tool_name, ts, target or args_json))

    return {
        "event_key": ek,
        "episode_id": episode_id,
        "seq": seq,
        "ts": ts,
        "harness": harness,
        "tool_name": tool_name,
        "args_json": args_json,
        "args_sig": args_sig,
        "target_path": target[:500],
        "payload_bytes": payload_bytes,
        "file_lines": file_lines,
        "decision": decision,
        "tokens_saved": tokens_saved,
        "reason": reason,
        "prefix_cache_busted": prefix_busted,
        "cliff_turn": cliff_turn,
    }


def _extract_transcript_events(
    records: list[dict[str, Any]],
    source_path: Path,
) -> list[dict[str, Any]]:
    """Extract normalized tool events from generic/harness JSONL transcripts."""
    out: list[dict[str, Any]] = []
    episode_id = source_path.stem
    for idx, rec in enumerate(records):
        conv_id = str(rec.get("conversation_id") or rec.get("session_id") or episode_id).strip()
        ts = _safe_float(rec.get("timestamp") or rec.get("ts"), 0.0)
        harness = str(rec.get("harness_name") or rec.get("harness") or "transcript").strip().lower()
        prefix_busted = int(
            bool(
                rec.get("prefix_invalidated")
                or rec.get("prefix_cache_busted")
                or rec.get("cache_drop_kind") == "prefix_invalidated"
            )
        )
        live_ctx = _safe_int(rec.get("live_context_tokens") or rec.get("input_tokens") or 0)

        # Direct tool-event format
        if rec.get("tool") or rec.get("tool_name"):
            ev = _extract_audit_event(rec, fallback_seq=idx)
            if ev:
                if not ev["episode_id"] or ev["episode_id"] == "default":
                    ev["episode_id"] = conv_id
                out.append(ev)
            continue

        # Claude/generic message content tool_use blocks
        msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") not in ("tool_use", "tool_call"):
                continue
            tool_name = _normalize_tool(block.get("name") or block.get("tool") or "")
            inp = block.get("input") if isinstance(block.get("input"), dict) else {}
            target = str(
                inp.get("Path")
                or inp.get("file_path")
                or inp.get("path")
                or inp.get("CommandLine")
                or inp.get("command")
                or inp.get("cmd")
                or ""
            ).strip()
            payload_bytes = _safe_int(
                block.get("payload_bytes") or inp.get("payload_bytes") or len(json.dumps(inp))
            )
            args_json = json.dumps(inp, sort_keys=True, separators=(",", ":"))[:_MAX_ARGS_JSON_LEN]
            out.append(
                {
                    "event_key": _event_key(conv_id, idx, tool_name, ts, target or args_json),
                    "episode_id": conv_id,
                    "seq": idx,
                    "ts": ts,
                    "harness": harness,
                    "tool_name": tool_name,
                    "args_json": args_json,
                    "args_sig": normalize_args_signature(tool_name, target),
                    "target_path": target[:500],
                    "payload_bytes": payload_bytes,
                    "file_lines": _safe_int(inp.get("file_lines") or 0),
                    "decision": str(block.get("decision") or "allow").strip().lower(),
                    "tokens_saved": _safe_int(block.get("tokens_saved") or 0),
                    "reason": str(block.get("reason") or "")[:300],
                    "prefix_cache_busted": prefix_busted,
                    "cliff_turn": int(
                        bool(live_ctx >= _CLIFF_CONTEXT_TOKENS or payload_bytes >= _CLIFF_PAYLOAD_BYTES)
                    ),
                }
            )
    return out


def _insert_events(
    conn: sqlite3.Connection,
    events: list[dict[str, Any]],
    cutoff_ts: float | None,
) -> tuple[int, set[str]]:
    inserted = 0
    touched_episodes: set[str] = set()
    for ev in events:
        if cutoff_ts is not None and ev["ts"] > 0 and ev["ts"] < cutoff_ts:
            continue
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO tool_events(
                event_key, episode_id, seq, ts, harness, tool_name,
                args_json, args_sig, target_path, payload_bytes, file_lines,
                decision, tokens_saved, reason, prefix_cache_busted, cliff_turn
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev["event_key"], ev["episode_id"], ev["seq"], ev["ts"],
                ev["harness"], ev["tool_name"], ev["args_json"], ev["args_sig"],
                ev["target_path"], ev["payload_bytes"], ev["file_lines"], ev["decision"],
                ev["tokens_saved"], ev["reason"], ev["prefix_cache_busted"], ev["cliff_turn"],
            ),
        )
        if cur.rowcount and cur.rowcount > 0:
            inserted += 1
            touched_episodes.add(ev["episode_id"])
    return inserted, touched_episodes


def _sync_airlock_cassettes(
    conn: sqlite3.Connection,
    airlock_dir: Path,
    now_ts: float,
) -> int:
    """Hydrate deterministic cassettes from airlock_blobs/ using file watermarks."""
    if not airlock_dir.is_dir():
        return 0
    hydrated = 0
    for entry in sorted(airlock_dir.iterdir()):
        if not entry.is_file() or entry.suffix not in (".txt", ".json", ".log", ".md"):
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        key = str(entry.resolve())
        inode = int(st.st_ino)
        mtime_ns = int(st.st_mtime_ns)
        size = int(st.st_size)
        row = conn.execute(
            "SELECT inode, byte_offset, mtime_ns FROM file_watermarks WHERE path = ?",
            (key,),
        ).fetchone()
        if (
            row
            and int(row["inode"]) == inode
            and int(row["byte_offset"]) == size
            and int(row["mtime_ns"]) == mtime_ns
        ):
            continue
        try:
            with entry.open("rb") as fh:
                raw = fh.read(_MAX_BLOB_BYTES)
        except OSError:
            continue
        text = raw.decode("utf-8", errors="replace")
        input_hash = entry.stem or hashlib.sha256(raw).hexdigest()[:16]
        conn.execute(
            """
            INSERT INTO cassettes(organ, input_hash, output_text, byte_size, created_ts)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(organ, input_hash) DO UPDATE SET
                output_text = excluded.output_text,
                byte_size = excluded.byte_size,
                created_ts = excluded.created_ts
            """,
            ("airlock", input_hash, text, len(raw), now_ts),
        )
        conn.execute(
            """
            INSERT INTO file_watermarks(path, inode, byte_offset, mtime_ns, last_sync_ts)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                inode = excluded.inode,
                byte_offset = excluded.byte_offset,
                mtime_ns = excluded.mtime_ns,
                last_sync_ts = excluded.last_sync_ts
            """,
            (key, inode, size, mtime_ns, now_ts),
        )
        hydrated += 1
    return hydrated


def _recompute_episode_labels(conn: sqlite3.Connection, episode_ids: set[str]) -> int:
    """Recompute 3-turn lookahead labels and episode summary rows."""
    updated = 0
    for ep_id in sorted(episode_ids):
        rows = conn.execute(
            """
            SELECT id, seq, ts, harness, tool_name, target_path, args_sig, args_json, decision
            FROM tool_events
            WHERE episode_id = ?
            ORDER BY seq ASC, ts ASC, id ASC
            """,
            (ep_id,),
        ).fetchall()
        if not rows:
            continue
        n = len(rows)
        updates: list[tuple[int, int, int, int]] = []
        for i, row in enumerate(rows):
            tool = str(row["tool_name"] or "")
            target = str(row["target_path"] or "")
            args_sig = str(row["args_sig"] or "")
            args_raw = str(row["args_json"] or "")
            decision = str(row["decision"] or "allow")
            bounced = 0
            retried = 0
            edited = 0

            lookahead = rows[i + 1 : i + 4]
            for nxt in lookahead:
                ntool = str(nxt["tool_name"] or "")
                ntarget = str(nxt["target_path"] or "")
                nsig = str(nxt["args_sig"] or "")
                nraw = str(nxt["args_json"] or "")
                same_shell_cmd = bool(
                    tool in SHELL_TOOLS
                    and ntool in SHELL_TOOLS
                    and args_raw
                    and nraw == args_raw
                )
                if decision != "allow" and (
                    (target and ntarget == target and ntool in READ_TOOLS)
                    or "--blob" in ntarget
                    or same_shell_cmd
                ):
                    bounced = 1
                if tool in SHELL_TOOLS and ntool in SHELL_TOOLS and args_sig and nsig == args_sig:
                    retried = 1
                if tool in READ_TOOLS and ntool in EDIT_TOOLS and target and ntarget == target:
                    edited = 1

            updates.append((bounced, retried, edited, int(row["id"])))

        conn.executemany(
            """
            UPDATE tool_events
            SET bounced_within_3_turns = ?,
                retried_verbose_within_3_turns = ?,
                edited_after_read = ?
            WHERE id = ?
            """,
            updates,
        )
        ts_vals = [float(r["ts"] or 0.0) for r in rows if float(r["ts"] or 0.0) > 0.0]
        started_ts = min(ts_vals) if ts_vals else 0.0
        ended_ts = max(ts_vals) if ts_vals else started_ts
        harness = str(rows[0]["harness"] or "unknown")
        conn.execute(
            """
            INSERT INTO episodes(episode_id, harness, started_ts, ended_ts, event_count)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(episode_id) DO UPDATE SET
                harness = excluded.harness,
                started_ts = excluded.started_ts,
                ended_ts = excluded.ended_ts,
                event_count = excluded.event_count
            """,
            (ep_id, harness, started_ts, ended_ts, n),
        )
        updated += n
    return updated


def sync_corpus(
    db_path: Path | str | None = None,
    audit_path: Path | str | None = None,
    transcript_paths: list[Path | str] | None = None,
    airlock_dir: Path | str | None = None,
    window_days: float | None = None,
) -> dict[str, Any]:
    """Incrementally sync audit logs, optional transcripts, and airlock cassettes."""
    t0 = time.perf_counter()
    now_ts = time.time()
    cutoff_ts = (now_ts - float(window_days) * 86400.0) if window_days is not None else None
    resolved_db = resolve_corpus_db_path(db_path)
    resolved_audit = Path(audit_path).expanduser() if audit_path is not None else DEFAULT_AUDIT_PATH
    resolved_airlock = (
        Path(airlock_dir).expanduser() if airlock_dir is not None else DEFAULT_AIRLOCK_DIR
    )

    conn = open_corpus_db(resolved_db)
    try:
        events_inserted = 0
        cassettes_hydrated = 0
        files_skipped = 0
        touched_episodes: set[str] = set()

        audit_recs, skipped, _, _, _ = _read_new_jsonl_lines(conn, resolved_audit, now_ts)
        if skipped:
            files_skipped += 1
        elif audit_recs:
            parsed = [
                ev
                for idx, rec in enumerate(audit_recs)
                if (ev := _extract_audit_event(rec, idx)) is not None
            ]
            ins, eps = _insert_events(conn, parsed, cutoff_ts)
            events_inserted += ins
            touched_episodes.update(eps)

        for tp in transcript_paths or []:
            tpath = Path(tp).expanduser()
            recs, tskip, _, _, _ = _read_new_jsonl_lines(conn, tpath, now_ts)
            if tskip:
                files_skipped += 1
            elif recs:
                parsed = _extract_transcript_events(recs, tpath)
                ins, eps = _insert_events(conn, parsed, cutoff_ts)
                events_inserted += ins
                touched_episodes.update(eps)

        cassettes_hydrated = _sync_airlock_cassettes(conn, resolved_airlock, now_ts)
        labels_updated = _recompute_episode_labels(conn, touched_episodes)
        conn.commit()
    finally:
        conn.close()

    return {
        "db_path": str(resolved_db),
        "events_inserted": events_inserted,
        "episodes_updated": len(touched_episodes),
        "labels_updated": labels_updated,
        "cassettes_hydrated": cassettes_hydrated,
        "files_skipped": files_skipped,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def get_corpus_stats(db_path: Path | str | None = None) -> dict[str, Any]:
    """Return summary counts for the replay corpus database."""
    resolved_db = resolve_corpus_db_path(db_path)
    conn = open_corpus_db(resolved_db)
    try:
        episodes = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
        events = int(conn.execute("SELECT COUNT(*) FROM tool_events").fetchone()[0])
        cassettes = int(conn.execute("SELECT COUNT(*) FROM cassettes").fetchone()[0])
        watermarks = int(conn.execute("SELECT COUNT(*) FROM file_watermarks").fetchone()[0])
        bounced = int(
            conn.execute(
                "SELECT COUNT(*) FROM tool_events WHERE bounced_within_3_turns = 1"
            ).fetchone()[0]
        )
        prefix_busts = int(
            conn.execute(
                "SELECT COUNT(*) FROM tool_events WHERE prefix_cache_busted = 1"
            ).fetchone()[0]
        )
        row = conn.execute(
            "SELECT MIN(ts) AS min_ts, MAX(ts) AS max_ts FROM tool_events WHERE ts > 0"
        ).fetchone()
    finally:
        conn.close()
    return {
        "db_path": str(resolved_db),
        "episodes": episodes,
        "tool_events": events,
        "cassettes": cassettes,
        "watermarks": watermarks,
        "bounced_events": bounced,
        "prefix_cache_busts": prefix_busts,
        "min_ts": float(row["min_ts"]) if row and row["min_ts"] is not None else 0.0,
        "max_ts": float(row["max_ts"]) if row and row["max_ts"] is not None else 0.0,
    }
