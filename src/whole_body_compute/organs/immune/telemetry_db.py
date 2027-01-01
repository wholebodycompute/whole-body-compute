# ruff: noqa: BLE001, S110
"""Layer 0b: Lightweight SQLite telemetry writers and subagent lineage helpers."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env, wbc_env, wbc_path_env, wbc_str_env
from whole_body_compute.organs.immune_hygiene import _get_wbc_data_dir
from whole_body_compute.organs.immune_vascular import _wbc_hermetic_path_env

_SUBAGENT_LINEAGE_CONV_RE = lazy_compile(
    r'"(?:conversationId|conversation_id|subagentConversationId|agentId)"\s*:\s*"([A-Za-z0-9_\-]{6,128})"'
)
_SUBAGENT_LINEAGE_BRAIN_RE = lazy_compile(
    r"brain/([A-Za-z0-9_\-]{6,128})/\.system_generated/logs/transcript\.jsonl"
)


def _fast_upsert_session_context_telemetry(
    conversation_id: str,
    harness: str = "",
    active_model: str = "",
    is_subagent: bool = False,
    planner_turns: int = 0,
    active_steps: int = 0,
    max_ctx: int = 0,
    latest_ctx: int = 0,
    turns_over_100k: int = 0,
    subagent_calls: int = 0,
    compaction_count: int = 0,
    snowball_nudges: int = 0,
    bench_poll_nudges: int = 0,
    snowball_nudges_delta: int = 0,
    bench_poll_nudges_delta: int = 0,
    read_file_calls: int = 0,
    read_file_calls_delta: int = 0,
    recon_nudges: int = 0,
    recon_nudges_delta: int = 0,
    local_edit_nudges: int = 0,
    local_edit_nudges_delta: int = 0,
    local_qa_nudges: int = 0,
    local_qa_nudges_delta: int = 0,
    first_seen_ts: float | None = None,
    updated_at: float | None = None,
) -> None:
    """
    Lightweight SQLite upsert for `session_context_telemetry` that avoids eagerly
    importing `whole_body_compute.local.telemetry` (which pulls in `voicefi` -> `pynput` -> `Quartz`/`AppKit`, ~155ms).
    If `local.telemetry` is already imported in `sys.modules`, delegates to it directly.
    """
    if not conversation_id:
        return
    loaded_mod = sys.modules.get("whole_body_compute.local.telemetry")
    if loaded_mod is not None:
        fn = getattr(loaded_mod, "upsert_session_context_telemetry", None)
        if callable(fn):
            fn(
                conversation_id,
                harness=harness,
                active_model=active_model,
                is_subagent=is_subagent,
                planner_turns=planner_turns,
                active_steps=active_steps,
                max_ctx=max_ctx,
                latest_ctx=latest_ctx,
                turns_over_100k=turns_over_100k,
                subagent_calls=subagent_calls,
                compaction_count=compaction_count,
                snowball_nudges=snowball_nudges,
                bench_poll_nudges=bench_poll_nudges,
                snowball_nudges_delta=snowball_nudges_delta,
                bench_poll_nudges_delta=bench_poll_nudges_delta,
                read_file_calls=read_file_calls,
                read_file_calls_delta=read_file_calls_delta,
                recon_nudges=recon_nudges,
                recon_nudges_delta=recon_nudges_delta,
                local_edit_nudges=local_edit_nudges,
                local_edit_nudges_delta=local_edit_nudges_delta,
                local_qa_nudges=local_qa_nudges,
                local_qa_nudges_delta=local_qa_nudges_delta,
                first_seen_ts=first_seen_ts,
                updated_at=updated_at,
            )
            return

    if os.environ.get("PYTEST_CURRENT_TEST") and not wbc_env("WBC_ANALYTICS_DB"):
        return
    try:
        from whole_body_compute.core.sqlite_db import connect_sqlite

        env_db = _wbc_hermetic_path_env("WBC_ANALYTICS_DB")
        if env_db is not None:
            db_path = env_db
        else:
            _env_dir = wbc_path_env("WBC_DATA_DIR")
            if _env_dir is not None:
                db_path = _env_dir / "analytics.db"
            else:
                from whole_body_compute.procedural_telemetry import get_wbc_data_dir

                db_path = (get_wbc_data_dir() / "analytics.db").expanduser()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        now_ts = time.time()
        f_ts = float(first_seen_ts if first_seen_ts is not None else now_ts)
        u_ts = float(updated_at if updated_at is not None else now_ts)
        with connect_sqlite(db_path, busy_timeout_ms=500) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_context_telemetry (
                    conversation_id TEXT PRIMARY KEY,
                    harness TEXT,
                    active_model TEXT,
                    is_subagent INTEGER DEFAULT 0,
                    planner_turns INTEGER DEFAULT 0,
                    active_steps INTEGER DEFAULT 0,
                    max_ctx INTEGER DEFAULT 0,
                    latest_ctx INTEGER DEFAULT 0,
                    turns_over_100k INTEGER DEFAULT 0,
                    subagent_calls INTEGER DEFAULT 0,
                    compaction_count INTEGER DEFAULT 0,
                    snowball_nudges INTEGER DEFAULT 0,
                    bench_poll_nudges INTEGER DEFAULT 0,
                    read_file_calls INTEGER DEFAULT 0,
                    recon_nudges INTEGER DEFAULT 0,
                    local_edit_nudges INTEGER DEFAULT 0,
                    local_qa_nudges INTEGER DEFAULT 0,
                    first_seen_ts REAL,
                    updated_at REAL
                )
                """
            )
            existing_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(session_context_telemetry)").fetchall()
            }
            for col_name in (
                "read_file_calls",
                "recon_nudges",
                "local_edit_nudges",
                "local_qa_nudges",
            ):
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE session_context_telemetry ADD COLUMN {col_name} INTEGER DEFAULT 0"
                    )
            conn.execute(
                """
                INSERT INTO session_context_telemetry (
                    conversation_id, harness, active_model, is_subagent,
                    planner_turns, active_steps, max_ctx, latest_ctx,
                    turns_over_100k, subagent_calls, compaction_count,
                    snowball_nudges, bench_poll_nudges, read_file_calls, recon_nudges,
                    local_edit_nudges, local_qa_nudges,
                    first_seen_ts, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    harness = CASE WHEN excluded.harness != '' THEN excluded.harness ELSE session_context_telemetry.harness END,
                    active_model = CASE WHEN excluded.active_model != '' THEN excluded.active_model ELSE session_context_telemetry.active_model END,
                    is_subagent = MAX(session_context_telemetry.is_subagent, excluded.is_subagent),
                    planner_turns = MAX(session_context_telemetry.planner_turns, excluded.planner_turns),
                    active_steps = MAX(session_context_telemetry.active_steps, excluded.active_steps),
                    max_ctx = MAX(session_context_telemetry.max_ctx, excluded.max_ctx),
                    latest_ctx = CASE WHEN excluded.latest_ctx > 0 THEN excluded.latest_ctx ELSE session_context_telemetry.latest_ctx END,
                    turns_over_100k = MAX(session_context_telemetry.turns_over_100k, excluded.turns_over_100k),
                    subagent_calls = MAX(session_context_telemetry.subagent_calls, excluded.subagent_calls),
                    compaction_count = MAX(session_context_telemetry.compaction_count, excluded.compaction_count),
                    snowball_nudges = MAX(session_context_telemetry.snowball_nudges, ?) + ?,
                    bench_poll_nudges = MAX(session_context_telemetry.bench_poll_nudges, ?) + ?,
                    read_file_calls = MAX(session_context_telemetry.read_file_calls, ?) + ?,
                    recon_nudges = MAX(session_context_telemetry.recon_nudges, ?) + ?,
                    local_edit_nudges = MAX(session_context_telemetry.local_edit_nudges, ?) + ?,
                    local_qa_nudges = MAX(session_context_telemetry.local_qa_nudges, ?) + ?,
                    first_seen_ts = COALESCE(MIN(session_context_telemetry.first_seen_ts, excluded.first_seen_ts), excluded.first_seen_ts),
                    updated_at = excluded.updated_at
                """,
                (
                    str(conversation_id),
                    str(harness or ""),
                    str(active_model or ""),
                    1 if is_subagent else 0,
                    int(planner_turns),
                    int(active_steps),
                    int(max_ctx),
                    int(latest_ctx),
                    int(turns_over_100k),
                    int(subagent_calls),
                    int(compaction_count),
                    int(snowball_nudges) + int(snowball_nudges_delta),
                    int(bench_poll_nudges) + int(bench_poll_nudges_delta),
                    int(read_file_calls) + int(read_file_calls_delta),
                    int(recon_nudges) + int(recon_nudges_delta),
                    int(local_edit_nudges) + int(local_edit_nudges_delta),
                    int(local_qa_nudges) + int(local_qa_nudges_delta),
                    f_ts,
                    u_ts,
                    int(snowball_nudges),
                    int(snowball_nudges_delta),
                    int(bench_poll_nudges),
                    int(bench_poll_nudges_delta),
                    int(read_file_calls),
                    int(read_file_calls_delta),
                    int(recon_nudges),
                    int(recon_nudges_delta),
                    int(local_edit_nudges),
                    int(local_edit_nudges_delta),
                    int(local_qa_nudges),
                    int(local_qa_nudges_delta),
                ),
            )
    except Exception:
        pass


def _resolve_lightweight_dot_db_path(*, prefer_shield_env: bool = False) -> Path | None:
    """Resolve `dot_memory.db` path without importing heavy modules; returns None in isolated tests."""
    env_keys = (
        ("WBC_SHIELD_DB_PATH", "WBC_DOT_MEMORY_PATH", "WBC_DOT_MEMORY_DB")
        if prefer_shield_env
        else ("WBC_DOT_MEMORY_PATH", "WBC_DOT_MEMORY_DB", "WBC_SHIELD_DB_PATH")
    )
    for k in env_keys:
        val = _wbc_hermetic_path_env(k)
        if val is not None:
            return val
    env_dir = wbc_path_env("WBC_DATA_DIR")
    if env_dir is not None:
        return env_dir / "dot_memory.db"
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return (Path.home() / ".whole_body_compute" / "dot_memory.db").expanduser()


def _fast_record_reflex_gate_ledger_hit(
    *,
    event_type: str,
    target: str,
    raw_tokens_est: int,
    compressed_tokens_est: int,
    session_id: str = "",
    bot_name: str = "antigravity",
    model_name: str = "",
    action_mode: str = "promoted_offload",
    latency_ms: float = 0.5,
    secrets_blocked: int = 0,
) -> bool:
    """
    Ultra-lightweight stdlib SQLite writer for `shield_savings_ledger` hits emitted by
    graduated reflex gates (`local_edit_offload`, `local_edit_test_promotion`, `local_qa_loop`).
    Never imports `local.telemetry` or `numpy` and never raises.
    """
    db_path = _resolve_lightweight_dot_db_path(prefer_shield_env=True)
    if db_path is None:
        return False
    try:
        from whole_body_compute.core.sqlite_db import connect_sqlite

        db_path.parent.mkdir(parents=True, exist_ok=True)
        def _safe_nonneg_int(val: Any) -> int:
            if isinstance(val, bool) or val is None:
                return 0
            try:
                return max(0, int(val))
            except (TypeError, ValueError):
                return 0

        raw_tok = _safe_nonneg_int(raw_tokens_est)
        comp_tok = _safe_nonneg_int(compressed_tokens_est)
        saved_tok = max(0, raw_tok - comp_tok)
        sec_blocked = _safe_nonneg_int(secrets_blocked)
        with connect_sqlite(db_path, busy_timeout_ms=1000) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS shield_savings_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    bot_name TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    target TEXT NOT NULL,
                    raw_tokens_est INTEGER NOT NULL DEFAULT 0,
                    compressed_tokens_est INTEGER NOT NULL DEFAULT 0,
                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                    secrets_blocked INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    session_id TEXT DEFAULT '',
                    model_name TEXT DEFAULT '',
                    action_mode TEXT DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                INSERT INTO shield_savings_ledger (
                    timestamp, bot_name, session_id, model_name, event_type, action_mode,
                    target, raw_tokens_est, compressed_tokens_est, tokens_saved,
                    secrets_blocked, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    str(bot_name or "antigravity")[:64],
                    str(session_id or "")[:64],
                    str(model_name or "")[:64],
                    str(event_type or "")[:64],
                    str(action_mode or "")[:40],
                    str(target or "unknown")[:200],
                    raw_tok,
                    comp_tok,
                    saved_tok,
                    sec_blocked,
                    round(max(0.0, float(latency_ms or 0.0)), 3),
                ),
            )
        return True
    except Exception:
        return False


def _fast_resolve_pending_memory_recalls(
    *,
    passed: bool,
    target_file: str = "",
    conv_id: str = "",
    window_sec: float = 1800.0,
) -> int:
    """
    Indexed, <2ms best-effort closure for pending `memory_recall_events` rows.
    Exits immediately via `idx_mem_recall_pending` when no pending recalls exist.
    """
    db_path = _resolve_lightweight_dot_db_path(prefer_shield_env=False)
    if db_path is None or not db_path.is_file():
        return 0
    cutoff = time.time() - max(60.0, float(window_sec))
    try:
        from whole_body_compute.core.sqlite_db import connect_sqlite

        with connect_sqlite(db_path, readonly=True, busy_timeout_ms=500) as conn:
            hit = conn.execute(
                "SELECT 1 FROM memory_recall_events WHERE outcome = 'pending' AND created_at >= ? LIMIT 1",
                (cutoff,),
            ).fetchone()
        if hit is None:
            return 0
        from whole_body_compute.local.dot_memory import MemoryStore

        store = MemoryStore(db_path=db_path, auto_seed=False)
        return int(
            store.resolve_memory_outcomes(
                passed=bool(passed),
                target_file=target_file,
                conv_id=conv_id,
                window_sec=window_sec,
            )
            or 0
        )
    except Exception:
        return 0


def _is_subagent_conversation(conv_id: str, payload: dict[str, Any] | None = None) -> bool:
    """Detect whether this tool call is executing inside an ephemeral subagent."""
    if payload:
        if (
            payload.get("is_subagent")
            or payload.get("isSubagent")
            or payload.get("parent_conversation_id")
            or payload.get("parentConversationId")
        ):
            return True
        if str(payload.get("conversation_type", "")).lower() == "subagent":
            return True
    if os.environ.get("AGY_SUBAGENT") == "1" or wbc_bool_env("WBC_SUBAGENT_CONV"):
        return True
    if not conv_id or conv_id == "local":
        return False
    if conv_id.lower().startswith("subagent") or "test-subagent" in conv_id.lower():
        return True

    env_brain = os.environ.get("AGY_BRAIN_DIR")
    brain_dir = Path(env_brain) if env_brain else (Path.home() / ".gemini" / "antigravity" / "brain")
    conv_transcript = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    if conv_transcript.is_file():
        try:
            with open(conv_transcript, "r", encoding="utf-8", errors="replace") as f:
                for line_idx in range(15):
                    line = f.readline()
                    if not line:
                        break
                    if '"source":"MODEL"' in line or '"source": "MODEL"' in line:
                        continue
                    if (
                        "You are running as a subagent" in line
                        or ("subagent" in line.lower() and "caller agent" in line)
                        or "subagent_reminder" in line
                    ):
                        return True
                    # Antigravity spawned subagents start step 0 with a SYSTEM_MESSAGE
                    # containing `[Message] timestamp=... sender=<parent_uuid>` instead of USER_INPUT.
                    if (
                        line_idx == 0
                        and '"SYSTEM_MESSAGE"' in line
                        and "[Message]" in line
                        and "sender=" in line
                    ):
                        return True
        except Exception:
            pass

    lineage_path = _get_subagent_lineage_path()
    if lineage_path.is_file():
        try:
            loaded = json.loads(lineage_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and conv_id in loaded:
                return True
        except Exception:
            pass

    return False


def _get_subagent_lineage_path(audit_log_path: Path | str | None = None) -> Path:
    env_p = wbc_path_env("WBC_SUBAGENT_LINEAGE_PATH")
    if env_p is not None:
        return env_p
    if audit_log_path:
        return Path(audit_log_path).parent / "subagent_lineage.json"
    env_wbc = wbc_path_env("WBC_DATA_DIR")
    if env_wbc is not None:
        return env_wbc / "subagent_lineage.json"
    if os.environ.get("PYTEST_CURRENT_TEST") or wbc_bool_env("WBC_STRICT_TEST_HOOK"):
        return Path("/tmp/wbc_subagent_lineage.json")
    return _get_wbc_data_dir() / "subagent_lineage.json"


def _record_subagent_lineage(
    parent_conv_id: str,
    child_conv_ids: list[str] | str,
    audit_log_path: Path | str | None = None,
    subagent_type: str | None = None,
) -> None:
    """Persist bounded 24h child -> parent conversation lineage map (<2ms fail-open)."""
    import contextlib

    parent_sid = str(parent_conv_id or "").strip()
    if not parent_sid or parent_sid in ("default", "local", "global"):
        return
    raw_children = [child_conv_ids] if isinstance(child_conv_ids, str) else list(child_conv_ids)
    children = [
        str(c).strip()
        for c in raw_children
        if str(c).strip()
        and str(c).strip() not in ("default", "local", "global")
        and str(c).strip() != parent_sid
    ]
    if not children:
        return

    with contextlib.suppress(OSError, ValueError, TypeError):
        lineage_path = _get_subagent_lineage_path(audit_log_path)
        lineage_path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        entries: dict[str, dict[str, Any]] = {}
        if lineage_path.is_file():
            with contextlib.suppress(OSError, ValueError, TypeError):
                loaded = json.loads(lineage_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if isinstance(v, dict):
                            p_id = str(v.get("parent_conv_id") or "").strip()
                            ts = float(v.get("ts") or 0.0)
                            if p_id and (now - ts) < 86400.0:
                                entries[str(k)] = {"parent_conv_id": p_id, "ts": ts}

        for cid in children:
            row: dict[str, Any] = {"parent_conv_id": parent_sid, "ts": now}
            if subagent_type:
                row["subagent_type"] = str(subagent_type).strip()
            entries[cid] = row

        if len(entries) > 200:
            sorted_items = sorted(
                entries.items(),
                key=lambda kv: float(kv[1].get("ts") or 0.0),
                reverse=True,
            )[:200]
            entries = dict(sorted_items)

        tmp_p = lineage_path.with_name(f".{lineage_path.name}.{os.getpid()}.tmp")
        tmp_p.write_text(json.dumps(entries), encoding="utf-8")
        os.replace(tmp_p, lineage_path)


def _extract_child_conv_ids_from_tool_resp(tool_resp: Any) -> list[str]:
    """Extract child subagent conversationId(s) from `invoke_subagent` tool output."""
    found: list[str] = []
    if isinstance(tool_resp, dict):
        for key in ("conversationId", "conversation_id", "subagentConversationId", "agentId"):
            val = tool_resp.get(key)
            if isinstance(val, str) and val.strip() and val.strip() not in found:
                found.append(val.strip())
    raw_str = tool_resp if isinstance(tool_resp, str) else json.dumps(tool_resp or "")
    for m in _SUBAGENT_LINEAGE_CONV_RE.finditer(raw_str):
        cid = m.group(1).strip()
        if cid and cid not in found:
            found.append(cid)
    if not found:
        for m in _SUBAGENT_LINEAGE_BRAIN_RE.finditer(raw_str):
            cid = m.group(1).strip()
            if cid and cid not in found:
                found.append(cid)
    return found


def _resolve_parent_conv_id(
    conv_id: str,
    payload: dict[str, Any] | None = None,
    audit_log_path: Path | str | None = None,
) -> str | None:
    """Resolve parent conversation ID in <2ms via env vars, hook payload, or subagent_lineage.json."""
    import contextlib

    cand = wbc_str_env("WBC_PARENT_CONV_ID") or os.environ.get("AGY_PARENT_CONVERSATION_ID")
    if not cand and isinstance(payload, dict):
        cand = payload.get("parentConversationId") or payload.get("parent_conversation_id")
    if cand:
        cand_s = str(cand).strip()
        if cand_s and cand_s not in ("default", "local", "global") and cand_s != conv_id:
            return cand_s

    cid = str(conv_id or "").strip()
    if not cid or cid in ("default", "local", "global"):
        return None

    with contextlib.suppress(OSError, ValueError, TypeError):
        lineage_path = _get_subagent_lineage_path(audit_log_path)
        if lineage_path.is_file():
            loaded = json.loads(lineage_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                entry = loaded.get(cid)
                if isinstance(entry, dict):
                    p_id = str(entry.get("parent_conv_id") or "").strip()
                    ts = float(entry.get("ts") or 0.0)
                    if (
                        p_id
                        and p_id not in ("default", "local", "global")
                        and p_id != cid
                        and (time.time() - ts) < 86400.0
                    ):
                        return p_id
    return None


def _resolve_subagent_type(
    conv_id: str,
    payload: dict[str, Any] | None = None,
    audit_log_path: Path | str | None = None,
) -> str:
    """Resolve subagent type (e.g. `wbc-scout`, `wbc-builder`) from payload, env, lineage, or transcript."""
    import contextlib

    if isinstance(payload, dict):
        for key in ("subagent_type", "subagentType", "agent_type", "agentType", "TypeName", "typeName", "role", "Role"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    env_type = wbc_str_env("WBC_SUBAGENT_TYPE") or os.environ.get("AGY_SUBAGENT_TYPE", "").strip()
    if env_type:
        return env_type.lower()

    cid = str(conv_id or "").strip()
    if cid:
        with contextlib.suppress(OSError, ValueError, TypeError):
            lineage_path = _get_subagent_lineage_path(audit_log_path)
            if lineage_path.is_file():
                loaded = json.loads(lineage_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    entry = loaded.get(cid)
                    if isinstance(entry, dict) and entry.get("subagent_type"):
                        return str(entry["subagent_type"]).strip().lower()
        cid_low = cid.lower()
        for token, role in (
            ("bench", "wbc-bench"),
            ("auditor", "wbc-auditor"),
            ("local-coder", "wbc-local-coder"),
            ("local_coder", "wbc-local-coder"),
            ("scout", "wbc-scout"),
            ("builder", "wbc-builder"),
        ):
            if token in cid_low:
                return role
        env_brain = os.environ.get("AGY_BRAIN_DIR")
        brain_dir = Path(env_brain) if env_brain else (Path.home() / ".gemini" / "antigravity" / "brain")
        conv_transcript = brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
        if conv_transcript.is_file():
            with contextlib.suppress(OSError), open(conv_transcript, "r", encoding="utf-8", errors="replace") as f:
                for _ in range(15):
                    line = f.readline()
                    if not line:
                        break
                    if '"source":"MODEL"' in line or '"source": "MODEL"' in line:
                        continue
                    low_ln = line.lower()
                    for role, needles in (
                        ("wbc-bench", ("wbc-bench", "wbc bench")),
                        ("wbc-auditor", ("wbc-auditor", "wbc auditor")),
                        ("wbc-local-coder", ("wbc-local-coder", "wbc local coder")),
                        ("wbc-scout", ("wbc-scout", "wbc scout")),
                        ("wbc-builder", ("wbc-builder", "wbc builder")),
                    ):
                        if any(n in low_ln for n in needles):
                            return role
    return "subagent"
