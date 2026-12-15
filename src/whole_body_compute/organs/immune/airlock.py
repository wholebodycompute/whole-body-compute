# ruff: noqa: BLE001, S110, S112, SIM102
"""Layer 2a: Airlock permeability valve, truncation offenders, preinv queue, foveal jump, and live Chrome reflex."""

from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_data_dir,
    wbc_env,
    wbc_float_env,
    wbc_path_env,
    wbc_str_env,
)
from whole_body_compute.organs.immune_hygiene import _get_wbc_data_dir
from whole_body_compute.organs.immune_polyglot import (
    POLYGLOT_EXTENSIONS,
    extract_polyglot_symbols,
)
from whole_body_compute.organs.immune_vascular import _wbc_hermetic_path_env

from .state import _facade_mod, _get_preinv_queue_dir, _get_wbc_run_dir  # noqa: F401
from .streak_state import _reset_turn_ephemeral_streak_state

_FOVEAL_STOPWORDS: frozenset[str] = frozenset({
    "main", "init", "test", "tests", "setup", "utils", "common", "base", "core",
    "data", "error", "errors", "self", "args", "kwargs", "open", "read", "write",
    "copy", "dict", "list", "path", "name", "type", "value", "values", "index",
    "model", "models", "session", "check", "parse", " helper", "helpers", "result",
})

_NON_PY_DEF_RE = lazy_compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
    r"(?P<kind>class|interface|type|struct|enum|trait|impl|function|fn|func|const)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_URL_EXTRACT_RE = lazy_compile(r"https?://[^\s<>'\"`)\]]+", re.IGNORECASE)

_AUTH_CONSOLE_RULES: tuple[tuple[str, str, str], ...] = (
    ("posthog.com", "", "PostHog"), ("play.google.com", "/console", "Google Play Console"),
    ("console.cloud.google.com", "", "Google Cloud Console"), ("dash.cloudflare.com", "", "Cloudflare Dashboard"),
    ("github.com", "/settings", "GitHub Settings"), ("linear.app", "", "Linear"),
    ("figma.com", "", "Figma"), ("notion.so", "", "Notion"),
)
_SHARED_ORIGIN_HOSTS: frozenset[str] = frozenset({"github.com", "google.com", "localhost", "127.0.0.1"})

_FULL_PERFUSION_KEYWORDS = (
    "0-to-1", "zero-to-one", "novel algorithm", "dsp", "fft", "fourier", "kalman",
    "math synthesis", "concurrency deadlock", "lock deadlock", "deadlock", "race condition",
    "lock-free", "wait-free", "high-taste", "editorial design", "ui/css", "carousel",
    "uspto", "patent", "claim drafting",
)
_SELECTIVE_PERFUSION_KEYWORDS = (
    "multi-file", "multifile", "cross-module", "cross-file", "call-graph", "call graph", "caller",
    "callee", "refactor across", "interface change", "across files", "state machine across", "2-hop", "selective bundle",
)


def _valve_resp(
    mode: str, reason: str, recommended_command: str, allow_raw_read: bool,
    mastery_override: bool = False, mastery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "mode": mode, "reason": reason, "recommended_command": recommended_command,
        "allow_raw_read": allow_raw_read, "mastery_override": mastery_override,
    }
    if mastery is not None:
        res["mastery"] = mastery
    return res


def classify_airlock_permeability(
    task_query: str = "", file_count_est: int = 1, retry_strikes: int = 0,
    target_files: list[str] | None = None,
) -> dict[str, Any]:
    """Classify an engineering task into STRICT_AIRLOCK, SELECTIVE_PERFUSION, or FULL_PERFUSION."""
    raw_q = (task_query or "").strip()
    q = raw_q.lower()
    detected_files = list(target_files) if target_files else re.findall(r"\b[\w./-]+\.(?:py|ts|js|sh|yaml)\b", raw_q)
    explicit_files = re.findall(r"\b[a-zA-Z0-9_\-/]+\.(?:py|ts|js|rs|swift|html|css|sh|yaml)\b", q)
    effective_files = max(int(file_count_est or 1), len(set(explicit_files)), len(set(detected_files)))
    full_cmd = "invoke_subagent (Model='inherit') or direct bounded read_file / edit_file"
    sel_cmd = 'body airlock bundle <target> -q "<query>"'

    if retry_strikes >= 2:
        return _valve_resp("FULL_PERFUSION", f"2-strike circuit breaker tripped (retry_strikes={retry_strikes}); escalating to full cloud perfusion.", full_cmd, True)
    for kw in _FULL_PERFUSION_KEYWORDS:
        if kw in q:
            return _valve_resp("FULL_PERFUSION", f"High-complexity 0-to-1 synthesis / deep concurrency / design / patent task matched ('{kw}').", full_cmd, True)
    if retry_strikes == 1:
        return _valve_resp("SELECTIVE_PERFUSION", "1 prior local strike recorded (retry_strikes=1); escalating to 2-hop AST call-graph bundle.", sel_cmd, False)
    if effective_files >= 2:
        return _valve_resp("SELECTIVE_PERFUSION", f"Multi-file scope detected (estimated {effective_files} files); requires 2-hop call-graph smart bundle.", sel_cmd, False)
    for kw in _SELECTIVE_PERFUSION_KEYWORDS:
        if kw in q:
            return _valve_resp("SELECTIVE_PERFUSION", f"Cross-module / call-graph dependency task matched ('{kw}').", sel_cmd, False)

    if detected_files:
        try:
            from whole_body_compute.local.dot_memory import get_dot_store

            store = get_dot_store()
            for f_target in detected_files:
                mastery = store.get_file_mastery(f_target)
                if mastery.get("recommended_valve") == "SELECTIVE_PERFUSION":
                    m_score = mastery.get("mastery_score", 0.0)
                    esc_cnt = mastery.get("escalations", 0)
                    return _valve_resp(
                        "SELECTIVE_PERFUSION",
                        f"Dynamic mastery override for '{mastery.get('target_file', f_target)}' (mastery_score={m_score:.2f}, escalations={esc_cnt}); upgrading from STRICT_AIRLOCK to SELECTIVE_PERFUSION.",
                        f'body airlock bundle {f_target} -q "{raw_q}"', False, True, mastery,
                    )
        except Exception:
            pass

    return _valve_resp(
        "STRICT_AIRLOCK",
        "Standard single-file bugfix, log/traceback triage, test verification, or config/wiring (75% default airlock).",
        "body airlock skeleton <target> && body airlock zoom <target> --symbol <sym>", False,
    )


def _extract_truncation_offenders(p_cause: str, tools: dict[str, Any]) -> dict[str, Any]:
    offenders: dict[str, Any] = {}
    for tool_name, stats in tools.items():
        if not isinstance(stats, dict):
            continue
        trunc, est_kb = int(stats.get("truncated", 0)), float(stats.get("est_kb", 0.0))
        if trunc >= 2 or (p_cause == "TRUNCATION_CASCADE" and trunc >= 1):
            offenders[tool_name] = {"truncated": trunc, "est_kb": est_kb, "primary_cause": p_cause}
    if not offenders and p_cause == "TRUNCATION_CASCADE":
        for tool_name, stats in tools.items():
            if isinstance(stats, dict):
                offenders[tool_name] = {"truncated": int(stats.get("truncated", 0)), "est_kb": float(stats.get("est_kb", 0.0)), "primary_cause": p_cause}
    return offenders


def _get_truncation_cascade_offenders(db_path: Path | str | None = None) -> dict[str, Any]:
    """Fast (<5ms) SQLite lookup for active truncation cascade offenders."""
    env_override = wbc_env("WBC_TRUNCATION_OFFENDERS_JSON")
    if env_override:
        try:
            parsed = json.loads(env_override)
            if isinstance(parsed, dict):
                return parsed
            if isinstance(parsed, list):
                return {str(t): {"truncated": 2, "est_kb": 100.0, "primary_cause": "TRUNCATION_CASCADE"} for t in parsed}
        except Exception:
            pass

    if db_path is not None:
        target_db = Path(db_path)
    else:
        env_db = _wbc_hermetic_path_env("WBC_DOT_MEMORY_PATH", legacy_name="VOICEFI_DOT_MEMORY_DB")
        if (env_db is None or "wbc_hermetic" in str(env_db)) and os.environ.get("PYTEST_CURRENT_TEST"):
            return {}
        target_db = env_db if env_db is not None else (_get_wbc_data_dir() / "dot_memory.db")

    if not target_db.is_file():
        return {}
    try:
        from whole_body_compute.core.sqlite_db import connect_sqlite

        with connect_sqlite(target_db, readonly=True, busy_timeout_ms=50) as conn:
            row = conn.execute(
                "SELECT primary_cause, top_bloat_tools_json FROM cognitive_telemetry_events ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row:
                p_cause = str(row[0] or "NOMINAL")
                raw_json = row[1] or "{}"
                try:
                    tools = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
                except Exception:
                    tools = {}
                if isinstance(tools, dict):
                    has_trunc_ge_2 = any(isinstance(s, dict) and int(s.get("truncated", 0)) >= 2 for s in tools.values())
                    if p_cause == "TRUNCATION_CASCADE" or has_trunc_ge_2:
                        return _extract_truncation_offenders(p_cause, tools)
    except Exception:
        pass
    return {}


get_truncation_cascade_offenders = _get_truncation_cascade_offenders


def _reflex_db_has_pending(db_path: Path) -> bool:
    """Zero-numpy read-only check for pending reflex observations before importing numpy."""
    if not db_path.is_file():
        return False
    import sqlite3

    from whole_body_compute.core.sqlite_db import connect_sqlite

    try:
        with connect_sqlite(db_path, readonly=True, busy_timeout_ms=500) as conn:
            try:
                row = conn.execute("SELECT EXISTS(SELECT 1 FROM pending_scouts) OR EXISTS(SELECT 1 FROM pending_stdout_compactions)").fetchone()
                return bool(row and row[0])
            except sqlite3.OperationalError:
                for tbl in ("pending_scouts", "pending_stdout_compactions"):
                    with contextlib.suppress(sqlite3.OperationalError):
                        if conn.execute(f"SELECT 1 FROM {tbl} LIMIT 1").fetchone() is not None:
                            return True
                return False
    except Exception:
        return True


def _stash_preinv_context(conv_id: str, block: str) -> None:
    if not conv_id or conv_id in ("local", "global") or not block.strip():
        return
    qdir_fn = getattr(_facade_mod(), "_get_preinv_queue_dir", _get_preinv_queue_dir)
    qdir = qdir_fn()
    if qdir is None:
        return
    try:
        qdir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", conv_id)[:96]
        qfile = qdir / f"{safe_id}.json"
        now_ts = time.time()
        existing_blocks: list[str] = []
        if qfile.is_file():
            try:
                old = json.loads(qfile.read_text(encoding="utf-8"))
                if now_ts - float(old.get("ts", 0)) <= 180.0:
                    existing_blocks = list(old.get("blocks", []))
            except Exception:
                existing_blocks = []
        first_hdr = block.strip().splitlines()[0]
        replaced = False
        for idx, eb in enumerate(existing_blocks):
            eb_lines = eb.strip().splitlines() if isinstance(eb, str) else []
            if eb_lines and eb_lines[0] == first_hdr:
                if len(block) >= len(eb):
                    existing_blocks[idx] = block
                replaced = True
                break
        if not replaced and block not in existing_blocks:
            existing_blocks.append(block)
        qfile.write_text(json.dumps({"ts": now_ts, "blocks": existing_blocks}), encoding="utf-8")
    except Exception:
        pass


def _pop_preinv_context(conv_id: str) -> str:
    qdir = getattr(_facade_mod(), "_get_preinv_queue_dir", _get_preinv_queue_dir)()
    if qdir is None or not qdir.is_dir():
        return ""
    now_ts, popped = time.time(), []
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", conv_id)[:96] if conv_id else ""
    with contextlib.suppress(Exception):
        for entry in list(qdir.glob("*.json")):
            try:
                obj = json.loads(entry.read_text(encoding="utf-8"))
                age = now_ts - float(obj.get("ts", 0))
                if entry.stem == safe_id:
                    entry.unlink(missing_ok=True)
                    if age <= 180.0:
                        popped.extend(str(b) for b in obj.get("blocks", []) if b)
                elif age > 180.0:
                    entry.unlink(missing_ok=True)
            except Exception:
                with contextlib.suppress(Exception):
                    entry.unlink(missing_ok=True)
    return "\n\n".join(popped)


def _flatten_message_content(raw_content: Any) -> str:
    """Flatten string or multi-block Claude/Cursor/Goose message content in <0.1ms."""
    if isinstance(raw_content, str):
        return raw_content[:2500]
    if isinstance(raw_content, dict):
        return "\n".join(str(raw_content.get(k, "")) for k in ("text", "thinking", "content") if raw_content.get(k))[:2500]
    if isinstance(raw_content, list):
        chunks: list[str] = []
        for item in raw_content[:12]:
            if isinstance(item, str):
                chunks.append(item[:1200])
            elif isinstance(item, dict):
                btype = str(item.get("type") or "")
                if btype in ("text", "thinking", "input_text", "output_text", ""):
                    txt = item.get("text") or item.get("thinking") or item.get("content") or ""
                    if isinstance(txt, str) and txt:
                        chunks.append(txt[:1500])
                elif btype == "tool_result":
                    sub = _flatten_message_content(item.get("content"))
                    if "PROBLEM_STATEMENT" in sub or "Issue" in sub or "Traceback" in sub or "Error" in sub:
                        chunks.append(sub[:1500])
        return "\n".join(chunks)[:2500]
    return ""


def _extract_recent_transcript_hint(payload: dict[str, Any], conv_id: str) -> str:
    """Extract recent user/assistant/thinking hints in <1ms across Antigravity, Claude Code, Cursor, and Goose."""
    t_str = str(payload.get("transcriptPath") or payload.get("transcript_path") or "").strip()
    tp: Path | None = Path(t_str) if t_str else None
    if (tp is None or not tp.is_file()) and conv_id and conv_id not in ("local", "global"):
        cand_agy = Path.home() / ".gemini" / "antigravity" / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
        if cand_agy.is_file():
            tp = cand_agy
        else:
            cand_goose_jsonl = Path.home() / ".local" / "share" / "goose" / "sessions" / f"{conv_id}.jsonl"
            if cand_goose_jsonl.is_file():
                tp = cand_goose_jsonl

    snippets: list[str] = []
    if tp is not None and tp.is_file():
        try:
            fsize = tp.stat().st_size
            tail_window = 196608
            with open(tp, "rb") as fh:
                if fsize > tail_window:
                    fh.seek(fsize - tail_window)
                    fh.readline()
                tail_raw = fh.read().decode("utf-8", errors="replace")
            for ln in tail_raw.splitlines()[-40:]:
                ln = ln.strip()
                if not ln or (len(ln) > 32768 and '"attachment"' in ln):
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                st = obj.get("type")
                if st == "attachment":
                    continue
                if st == "last-prompt" and str(obj.get("lastPrompt") or "").strip():
                    snippets.append(str(obj["lastPrompt"]).strip()[:2500])
                elif st == "ai-title" and str(obj.get("aiTitle") or "").strip():
                    snippets.append(str(obj["aiTitle"]).strip()[:500])
                elif st in ("USER_INPUT", "SYSTEM_MESSAGE"):
                    snippets.append(str(obj.get("content", ""))[:2500])
                elif st == "PLANNER_RESPONSE" and obj.get("thinking"):
                    snippets.append(str(obj["thinking"])[:1200])
                elif st == "GENERIC":
                    c = str(obj.get("content", ""))
                    if "PROBLEM_STATEMENT" in c or "Issue" in c or "Traceback" in c:
                        snippets.append(c[:2500])
                elif st in ("user", "assistant", "human", "message") or "message" in obj or "role" in obj:
                    msg_obj = obj.get("message") if isinstance(obj.get("message"), dict) else obj
                    role = str(msg_obj.get("role") or st or "").lower()
                    if role in ("user", "assistant", "human", "system", "message"):
                        flat = _flatten_message_content(msg_obj.get("content"))
                        if flat:
                            snippets.append(flat)
                        if msg_obj.get("thinking"):
                            snippets.append(str(msg_obj["thinking"])[:1200])
                        if msg_obj.get("text") and isinstance(msg_obj.get("text"), str):
                            snippets.append(msg_obj["text"][:1500])
        except Exception:
            pass

    if snippets:
        return "\n".join(snippets)

    goose_sess = str(payload.get("goose_session") or "").strip() or (conv_id if conv_id not in ("local", "global") else "")
    goose_db_str = str(payload.get("goose_db") or wbc_str_env("WBC_GOOSE_DB_PATH")).strip()
    goose_db: Path | None = Path(goose_db_str) if goose_db_str else None
    if goose_db is None and goose_sess and not os.environ.get("PYTEST_CURRENT_TEST"):
        default_gdb = Path.home() / ".local" / "share" / "goose" / "sessions" / "sessions.db"
        if default_gdb.is_file():
            goose_db = default_gdb
    if goose_db is not None and goose_db.is_file() and goose_sess:
        try:
            from whole_body_compute.core.sqlite_db import connect_sqlite

            with connect_sqlite(goose_db, readonly=True, busy_timeout_ms=40) as conn:
                rows = conn.execute(
                    "SELECT content_json FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 6",
                    (goose_sess,),
                ).fetchall()
            for (cjson,) in reversed(rows):
                if not cjson:
                    continue
                try:
                    cobj = json.loads(cjson) if isinstance(cjson, str) else cjson
                    flat_g = _flatten_message_content(cobj)
                    if flat_g:
                        snippets.append(flat_g)
                except Exception:
                    snippets.append(str(cjson)[:1200])
        except Exception:
            pass

    return "\n".join(snippets)


def _foveal_header(lines: list[str], j_start: int) -> str:
    header_end = min(55, max(1, j_start - 1))
    return "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines[:header_end], start=1))


def _resolve_foveal_ast_jump(
    fpath: Path, raw_text: str, hint_text: str, clamp_win: int,
) -> tuple[str, int, int, str] | None:
    """Resolve transcript-guided foveal AST jump `(symbol_name, jump_start, jump_end, top_imports_header)`."""
    if not raw_text or not hint_text:
        return None
    ext = fpath.suffix.lower()
    lines = raw_text.splitlines()
    total_lines = len(lines)

    if ext != ".py":
        if ext not in POLYGLOT_EXTENSIONS:
            return None
        scored_non_py: list[tuple[int, str, bool, int, int]] = []
        poly_syms, _ = extract_polyglot_symbols(fpath, raw_text, prefer_treesitter=True, include_details=False)
        for s in poly_syms:
            if s.start_line <= clamp_win:
                continue
            sname = s.name
            if len(sname) < 4 or sname.lower() in _FOVEAL_STOPWORDS:
                continue
            if s.kind in ("class", "interface", "type", "struct", "enum", "trait", "impl", "object"):
                if re.search(rf"\b{re.escape(sname)}\b", hint_text):
                    scored_non_py.append((75 + min(20, len(sname)), sname, True, s.start_line, s.end_line))
            elif (
                ("_" in sname and re.search(rf"\b{re.escape(sname)}\b", hint_text))
                or (not sname.islower() and re.search(rf"\b{re.escape(sname)}\b", hint_text))
                or re.search(rf"(?:`|\b)({re.escape(sname)})\s*\(", hint_text)
            ):
                qual = f"{s.parent_class}.{sname}" if s.parent_class else sname
                scored_non_py.append((115 + min(15, len(sname)), qual, False, s.start_line, s.end_line))
        if not scored_non_py:
            return None
        scored_non_py.sort(key=lambda x: (-x[0], x[3]))
        _, best_sym, is_class, sym_start, sym_end = scored_non_py[0]
        j_start = max(1, sym_start - (5 if is_class else 15))
        j_end = min(total_lines, min(sym_end, j_start + 239))
        return (best_sym, j_start, j_end, _foveal_header(lines, j_start))

    try:
        tree = ast.parse(raw_text, filename=str(fpath))
    except Exception:
        return None

    scored_matches: list[tuple[int, str, bool, int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            cname, c_start = node.name, node.lineno
            c_end = getattr(node, "end_lineno", c_start)
            if len(cname) >= 4 and cname.lower() not in _FOVEAL_STOPWORDS and c_start > clamp_win:
                if re.search(rf"\b{re.escape(cname)}\b", hint_text):
                    scored_matches.append((70 + min(20, len(cname)), cname, True, c_start, c_end))
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.lineno > clamp_win:
                    mname, m_start, m_end = m.name, m.lineno, getattr(m, "end_lineno", m.lineno)
                    qual = f"{cname}.{mname}"
                    if re.search(rf"\b{re.escape(qual)}\b", hint_text):
                        scored_matches.append((130, qual, False, m_start, m_end))
                    elif (
                        not mname.startswith("__") and len(mname) >= 6
                        and mname.lower() not in _FOVEAL_STOPWORDS
                        and (
                            ("_" in mname and re.search(rf"\b{re.escape(mname)}\b", hint_text))
                            or re.search(rf"(?:`|\.)({re.escape(mname)})(?=`|\s*\()", hint_text)
                        )
                    ):
                        scored_matches.append((110 + min(15, len(mname)), qual, False, m_start, m_end))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fname, f_start, f_end = node.name, node.lineno, getattr(node, "end_lineno", node.lineno)
            if (
                f_start > clamp_win and len(fname) >= 5 and fname.lower() not in _FOVEAL_STOPWORDS
                and (
                    ("_" in fname and re.search(rf"\b{re.escape(fname)}\b", hint_text))
                    or (not fname.islower() and re.search(rf"\b{re.escape(fname)}\b", hint_text))
                    or re.search(rf"(?:`|\b)({re.escape(fname)})\s*\(", hint_text)
                )
            ):
                scored_matches.append((115 + min(15, len(fname)), fname, False, f_start, f_end))

    if not scored_matches:
        return None
    scored_matches.sort(key=lambda x: (-x[0], x[3]))
    _, best_sym, is_class, sym_start, sym_end = scored_matches[0]
    j_start = max(1, sym_start - (5 if is_class else 20))
    j_end = (
        min(total_lines, min(sym_end, sym_start + 235))
        if is_class
        else min(total_lines, min(max(sym_end + 20, sym_start + 160), j_start + 239))
    )
    return (best_sym, j_start, j_end, _foveal_header(lines, j_start))


def _has_posthog_personal_key() -> bool:
    """Return True if a PostHog Personal API Key is configured via env or owner file."""
    return bool(
        os.environ.get("POSTHOG_PERSONAL_API_KEY", "").strip()
        or (Path.home() / ".whole_body_compute" / "posthog_personal_key").is_file()
    )


def _get_chrome_tabs_cache_path() -> Path:
    """Resolve short-TTL Chrome tab index cache path (test-isolatable via env)."""
    env_override = wbc_path_env("WBC_CHROME_TABS_CACHE")
    if env_override is not None:
        return env_override
    return wbc_data_dir() / "cache" / "chrome_tabs.json"


def _extract_urls_from_text(text: str) -> list[str]:
    if not text or ("http://" not in text.lower() and "https://" not in text.lower()):
        return []
    return [m.group(0).rstrip(".,;:!?") for m in _URL_EXTRACT_RE.finditer(text)]


def _parse_url_parts(raw_url: str) -> tuple[str, str, str, str]:
    """Return `(host_norm, origin, path_norm, first_path_seg)` for false-positive-resistant matching."""
    from urllib.parse import urlparse

    try:
        parsed = urlparse(raw_url.strip())
    except ValueError:
        return ("", "", "", "")
    netloc = (parsed.netloc or "").lower()
    host = (parsed.hostname or "").lower()
    host = host.removeprefix("www.")
    scheme = (parsed.scheme or "https").lower()
    origin = f"{scheme}://{netloc}" if netloc else ""
    path_norm = (parsed.path or "").rstrip("/").lower()
    segs = [s for s in path_norm.split("/") if s]
    first_seg = f"/{segs[0]}" if segs else ""
    return (host, origin, path_norm, first_seg)


def _read_cached_chrome_tabs(ttl_s: float | None = None) -> list[dict[str, str]] | None:
    """Read `<1ms` short-TTL cached Chrome tab index; returns `None` on cold/missing/stale cache."""
    eff_ttl = ttl_s
    if eff_ttl is None:
        eff_ttl = wbc_float_env("WBC_CHROME_TABS_TTL_S", 4.0)
    cache_path = _get_chrome_tabs_cache_path()
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        ts = float(data.get("ts") or 0.0)
        if ts <= 0.0 or (time.time() - ts) > eff_ttl:
            return None
        tabs = data.get("tabs")
        if not isinstance(tabs, list):
            return None
        return [t for t in tabs if isinstance(t, dict)]
    except Exception:
        return None


def _is_google_chrome_running() -> bool:
    """Return True iff Google Chrome is already running (never launches Chrome)."""
    try:
        proc = subprocess.run(
            ["pgrep", "-x", "Google Chrome"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.15, check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _kick_chrome_tabs_background_refresh() -> bool:
    """Spawn a detached background refresh of `chrome_tabs.json` ONLY when Chrome is already running."""
    if os.environ.get("PYTEST_CURRENT_TEST") and not wbc_bool_env("WBC_ALLOW_CHROME_REFRESH_IN_TESTS"):
        return False
    if not _is_google_chrome_running():
        return False
    cache_path = _get_chrome_tabs_cache_path()
    script = (
        "import json, os, subprocess, tempfile, time\nfrom pathlib import Path\nfrom urllib.parse import urlparse\n"
        f"cache_path = Path({str(cache_path)!r})\n"
        "apple = ('if application \"Google Chrome\" is running then\\n  tell application \"Google Chrome\"\\n    set out to \"\"\\n    repeat with w in windows\\n      repeat with t in tabs of w\\n        set out to out & (URL of t) & \"\\t\" & (title of t) & \"\\n\"\\n      end repeat\\n    end repeat\\n    return out\\n  end tell\\nend if')\n"
        "proc = subprocess.run(['osascript', '-e', apple], capture_output=True, text=True, timeout=2.5, check=False)\n"
        "tabs = []\nfor ln in (proc.stdout or '').splitlines():\n    if '\\t' not in ln:\n        continue\n"
        "    u, title = ln.split('\\t', 1)\n    p = urlparse(u.strip())\n    host = (p.hostname or '').lower()\n"
        "    if host.startswith('www.'):\n        host = host[4:]\n"
        "    origin = f'{(p.scheme or \"https\").lower()}://{(p.netloc or \"\").lower()}' if p.netloc else ''\n"
        "    segs = [s for s in (p.path or '').strip('/').lower().split('/') if s]\n"
        "    tabs.append({'host': host, 'origin': origin, 'path_prefix': f'/{segs[0]}' if segs else '', 'path': (p.path or '').rstrip('/').lower(), 'title': title.strip(), 'url': u.strip()})\n"
        "cache_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "fd, tmp = tempfile.mkstemp(dir=str(cache_path.parent), prefix='.chrome_tabs.', suffix='.tmp')\n"
        "with os.fdopen(fd, 'w', encoding='utf-8') as fh:\n    json.dump({'ts': time.time(), 'tabs': tabs}, fh)\n"
        "os.replace(tmp, cache_path)\n"
    )
    try:
        subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return True
    except Exception:
        return False


def _chrome_match(host: str, origin: str, path_prefix: str, title: str, match_kind: str) -> dict[str, str]:
    return {"host": host, "origin": origin, "path_prefix": path_prefix, "title": title, "match_kind": match_kind}


def _match_url_against_chrome_cache(
    urls: list[str], cached_tabs: list[dict[str, str]] | None,
) -> dict[str, str] | None:
    """Match extracted URLs against authenticated console origins and cached open Chrome tabs."""
    if not urls:
        return None
    for raw_u in urls:
        host, origin, path_norm, first_seg = _parse_url_parts(raw_u)
        if not host:
            continue

        for rule_host, rule_prefix, default_title in _AUTH_CONSOLE_RULES:
            if (host == rule_host or host.endswith(f".{rule_host}")) and ((not rule_prefix) or path_norm.startswith(rule_prefix)):
                matched_title = default_title
                if cached_tabs:
                    for tab in cached_tabs:
                        t_host = str(tab.get("host") or "").lower()
                        if (t_host == rule_host or t_host.endswith(f".{rule_host}")) and tab.get("title"):
                            matched_title = str(tab["title"])
                            break
                return _chrome_match(host, origin, first_seg, matched_title, "auth_console")

        if not cached_tabs:
            continue

        is_shared = host in _SHARED_ORIGIN_HOSTS or any(host.endswith(f".{sh}") for sh in ("google.com",))
        for tab in cached_tabs:
            t_host = str(tab.get("host") or "").lower()
            t_origin = str(tab.get("origin") or "").lower()
            t_prefix = str(tab.get("path_prefix") or "").lower()
            t_title = str(tab.get("title") or t_host or "Google Chrome")
            if not t_host:
                continue
            if is_shared:
                if origin != t_origin:
                    continue
                if first_seg and t_prefix:
                    if first_seg == t_prefix:
                        return _chrome_match(host, origin, first_seg, t_title, "cached_tab_shared")
                elif not first_seg and not t_prefix and host in ("localhost", "127.0.0.1"):
                    return _chrome_match(host, origin, "", t_title, "cached_tab_shared")
            elif host == t_host or (origin and origin == t_origin):
                return _chrome_match(host, origin, first_seg, t_title, "cached_tab")
    return None


def _build_preinv_url_reflex(
    transcript_path_str: str,
    payload: dict[str, Any] | None = None,
    *,
    conv_id: str = "local",
    audit_log_path: Path | str | None = None,
) -> str:
    """Emit a PreInvocation reflex when fresh USER_INPUT carries a URL matching Chrome or an auth console."""
    from whole_body_compute.organs.command_reflex import extract_clean_user_prompt

    user_text, is_fresh = extract_clean_user_prompt(payload, transcript_path_str=transcript_path_str)
    if not is_fresh or not user_text:
        return ""
    reset_fn = getattr(_facade_mod(), "_reset_turn_ephemeral_streak_state", _reset_turn_ephemeral_streak_state)
    reset_fn(conv_id, audit_log_path=audit_log_path)

    urls = _extract_urls_from_text(user_text)
    if not urls:
        return ""

    cached_tabs = _read_cached_chrome_tabs()
    if cached_tabs is None:
        _kick_chrome_tabs_background_refresh()

    match = _match_url_against_chrome_cache(urls, cached_tabs)
    if match is None:
        return ""

    matched_title = str(match.get("title") or match.get("host") or "Google Chrome")
    safe_title = matched_title.replace('"', '\\"')
    if "posthog.com" in str(match.get("host") or "").lower() and _has_posthog_personal_key():
        return (
            "🔑👁️ [WBC PostHog & Live Chrome Reflex]: `~/.whole_body_compute/posthog_personal_key` is available. "
            "Query `https://us.posthog.com/api/projects/730830/` via `whole_body_compute.procedural_telemetry.get_posthog_personal_api_key()` "
            f'first, or inspect your logged-in Chrome tab via `uv run body eyes --app "Google Chrome" --title "{safe_title}" --max-elements 120` '
            "instead of spawning an unauthenticated `browser` subagent."
        )
    return (
        f'👁️✋ [WBC Live Chrome Reflex]: Matched live/authenticated Chrome tab `{matched_title}`. '
        f'Inspect it via `uv run body eyes --app "Google Chrome" --title "{safe_title}" --max-elements 120` '
        "before spawning an isolated `browser` subagent."
    )
