"""Shadow-mode deterministic `Stop` / `SubagentStop` truth gate (<5ms, pure Python stdlib).

Evaluates four deterministic end-of-turn checks in shadow mode (never blocking):
1. `syntax_errors`: `ast.parse` on modified `.py` files in the current turn.
2. `stale_test_claim`: Agent claims tests passed, but no passing test ran after the last edit.
3. `missing_claimed_refs`: Claimed code file paths or `file.py:Symbol` anchors missing on disk/AST.
4. `leftover_debug`: Active `breakpoint()` / `pdb.set_trace()` AST calls or stray `tmp_*.py` files.

Records every evaluation to `shadow_ledger.record_shadow_eval(..., shadow_only=True)` so
precision, recall, and latency can be measured before promoting any check to active warn/block.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from .state import _get_wbc_run_dir, detect_host_harness

_MAX_TRACKED_FILES = 50
_MAX_PARSE_FILES = 25
_MAX_PARSE_BYTES = 256 * 1024
_TRANSCRIPT_TAIL_BYTES = 24 * 1024

_TEST_PASS_CLAIM_RE = re.compile(
    r"(?:"
    r"\b\d+\s+(?:tests?\s+)?passed\b"
    r"|\b(?:all\s+)?(?:unit\s+)?tests?\s+(?:pass(?:ed|ing)?|are\s+green|green)\b"
    r"|\b(?:pytest|ruff|checks?)\s+(?:is\s+|are\s+)?(?:green|clean|pass(?:ed|ing)?)\b"
    r"|\ball\s+checks?\s+passed\b"
    r"|\b0\s+failed\b"
    r")",
    re.IGNORECASE,
)

_TEST_NEGATION_RE = re.compile(
    r"\b(?:did\s+not|didn't|haven't|have\s+not|not\s+yet|unable\s+to|could\s+not|failed\s+to|skip(?:ped)?)\s+(?:run|verify|pass)\b",
    re.IGNORECASE,
)

_DELETION_CONTEXT_RE = re.compile(
    r"\b(?:delet(?:ed|ing|e)|remov(?:ed|ing|e)|drop(?:ped|ping)?|unlinked|cleaned\s+up|renamed\s+from|replaced|old|formerly|non-?existent|missing)\b",
    re.IGNORECASE,
)

_CODE_EXTS = (
    "py",
    "ts",
    "tsx",
    "js",
    "jsx",
    "rs",
    "go",
    "swift",
    "sh",
    "json",
    "yaml",
    "yml",
    "toml",
    "npz",
    "npy",
    "csv",
    "tsv",
    "parquet",
    "h5",
    "hdf5",
    "pdf",
    "xlsx",
    "png",
)
_EXT_ALT = "|".join(_CODE_EXTS)

_PENDING_BG_CLAIM_RE = re.compile(
    r"(?:"
    r"\bwaiting\s+for\s+(?:it|the\s+background\s+task|background\s+task|task[\s\-]?\d+|this|the\s+job|the\s+run|the\s+command|the\s+script)\s+to\s+(?:finish|complete)"
    r"|\bbackground\s+task\s+(?:is\s+)?(?:still\s+)?running"
    r"|\btool\s+is\s+running\s+as\s+a\s+background\s+task"
    r"|\b(?:running|finishing|executing)\s+in\s+the\s+background"
    r"|\bas\s+soon\s+as\s+it\s+(?:finishes|completes)"
    r")",
    re.IGNORECASE,
)

# Match backticked or markdown-linked code paths with optional `:Symbol` or `:L12` suffix.
_BACKTICK_REF_RE = re.compile(
    rf"`([A-Za-z0-9_./~-]+\.(?:{_EXT_ALT}))(?::([A-Za-z_][A-Za-z0-9_]*))?`"
)
_MD_FILE_LINK_RE = re.compile(
    rf"\]\(file://([^)#\s]+\.(?:{_EXT_ALT}))(?:#[^)]+)?\)"
)

_PLACEHOLDER_BASENAMES = frozenset(
    {
        "foo.py",
        "bar.py",
        "baz.py",
        "example.py",
        "sample.py",
        "test.py",
        "path.py",
        "file.py",
        "old.py",
        "old_file.py",
        "module.py",
        "app.py",
    }
)

_SCRATCH_BASENAME_RE = re.compile(
    r"^(?:tmp_|temp_|debug_|_scratch_|scratch_)[A-Za-z0-9_.-]+\.(?:py|sh|js|ts)$",
    re.IGNORECASE,
)

_DEBUG_TEXT_RE = re.compile(r"\b(?:debugger;|ipdb\.set_trace\(|pdb\.set_trace\()")


def _safe_conv_id(conv_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "_", str(conv_id or "local"))[:64]
    return cleaned or "local"


def _turn_state_path(conv_id: str, run_dir: Path | None = None) -> Path:
    base = Path(run_dir) if run_dir is not None else _get_wbc_run_dir()
    return base / f"stop_truth_{_safe_conv_id(conv_id)}.json"


def _load_turn_state(conv_id: str, run_dir: Path | None = None) -> dict[str, Any]:
    path = _turn_state_path(conv_id, run_dir=run_dir)
    if path.is_symlink() or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _save_turn_state(conv_id: str, state: dict[str, Any], run_dir: Path | None = None) -> None:
    path = _turn_state_path(conv_id, run_dir=run_dir)
    with contextlib.suppress(OSError, TypeError, ValueError):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp, path)


def record_stop_truth_edit(
    conv_id: str,
    file_path: str,
    *,
    ts: float | None = None,
    run_dir: Path | None = None,
) -> None:
    """Record a file mutation during PostToolUse for end-of-turn truth verification."""
    if not file_path or not str(file_path).strip():
        return
    raw_str = str(file_path).strip()
    norm_str = raw_str.replace("\\", "/")
    if "/brain/" in norm_str or "/.gemini/" in norm_str:
        return
    now = float(ts if ts is not None else time.time())
    state = _load_turn_state(conv_id, run_dir=run_dir)
    edited: list[str] = list(state.get("edited_files") or [])
    if raw_str not in edited:
        edited.append(raw_str)
    if len(edited) > _MAX_TRACKED_FILES:
        edited = edited[-_MAX_TRACKED_FILES:]
    state["edited_files"] = edited
    state["last_edit_ts"] = max(float(state.get("last_edit_ts") or 0.0), now)
    _save_turn_state(conv_id, state, run_dir=run_dir)


def record_stop_truth_test_run(
    conv_id: str,
    command: str,
    passed: bool,
    *,
    ts: float | None = None,
    run_dir: Path | None = None,
) -> None:
    """Record a deterministic test/lint command result during PostToolUse."""
    now = float(ts if ts is not None else time.time())
    state = _load_turn_state(conv_id, run_dir=run_dir)
    state["last_test_ts"] = max(float(state.get("last_test_ts") or 0.0), now)
    state["last_test_passed"] = bool(passed)
    state["last_test_cmd"] = str(command or "")[:200]
    if passed:
        state["last_test_pass_ts"] = max(float(state.get("last_test_pass_ts") or 0.0), now)
    _save_turn_state(conv_id, state, run_dir=run_dir)


def _extract_assistant_text_from_transcript(transcript_path: str) -> str:
    """Best-effort tail read of the latest assistant text from a JSONL transcript."""
    if not transcript_path:
        return ""
    p = Path(transcript_path).expanduser()
    if p.is_symlink() or not p.is_file():
        return ""
    try:
        size = p.stat().st_size
        with p.open("rb") as fh:
            if size > _TRANSCRIPT_TAIL_BYTES:
                fh.seek(size - _TRANSCRIPT_TAIL_BYTES)
            chunk = fh.read(_TRANSCRIPT_TAIL_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return ""

    for line in reversed(chunk.splitlines()):
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        role = str(obj.get("role") or obj.get("type") or "").lower()
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else None
        if msg and not role:
            role = str(msg.get("role") or "").lower()
        if role not in ("assistant", "model", "agent"):
            continue
        content = (msg.get("content") if msg else None) or obj.get("content") or obj.get("text")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(b.get("text") or "")
                for b in content
                if isinstance(b, dict) and b.get("type") in ("text", None) and b.get("text")
            ]
            joined = "\n".join(p.strip() for p in parts if p.strip())
            if joined:
                return joined
    return ""


def _extract_final_message(payload: dict[str, Any]) -> str:
    for key in (
        "last_assistant_message",
        "lastAssistantMessage",
        "assistant_message",
        "assistantMessage",
        "final_message",
        "finalMessage",
        "response",
        "message",
    ):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    tp = str(payload.get("transcript_path") or payload.get("transcriptPath") or "").strip()
    if tp:
        return _extract_assistant_text_from_transcript(tp)
    return ""


def _resolve_candidate_path(raw: str, workspace_root: Path) -> Path | None:
    cleaned = raw.strip().strip("'\"")
    if not cleaned or any(ch in cleaned for ch in ("*", "?", "<", ">")):
        return None
    if cleaned.startswith(("http://", "https://")):
        return None
    if cleaned.startswith("~"):
        return Path(cleaned).expanduser()
    p = Path(cleaned)
    if p.is_absolute():
        return p
    return workspace_root / p


def _collect_ast_symbols(tree: ast.AST) -> set[str]:
    symbols: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    symbols.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.add(node.target.id)
    return symbols


def _find_python_debug_calls(tree: ast.AST) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "breakpoint":
            hits.append({"line": getattr(node, "lineno", 0), "call": "breakpoint()"})
        elif (
            isinstance(func, ast.Attribute)
            and func.attr == "set_trace"
            and isinstance(func.value, ast.Name)
            and func.value.id in ("pdb", "ipdb", "pudb")
        ):
            hits.append({"line": getattr(node, "lineno", 0), "call": f"{func.value.id}.set_trace()"})
    return hits


def _has_deletion_context(text: str, match_start: int, match_end: int) -> bool:
    line_start = text.rfind("\n", 0, match_start) + 1
    line_end = text.find("\n", match_end)
    if line_end == -1:
        line_end = len(text)
    before = text[max(line_start, match_start - 50) : match_start]
    # Trim to current sentence/clause so an adjacent sentence doesn't mask a ref.
    for sep in (". ", "; ", "! ", "? "):
        idx = before.rfind(sep)
        if idx != -1:
            before = before[idx + len(sep) :]
    after = text[match_end : min(line_end, match_end + 25)]
    for sep in (". ", "; ", "! ", "? "):
        idx = after.find(sep)
        if idx != -1:
            after = after[:idx]
    return bool(_DELETION_CONTEXT_RE.search(before) or _DELETION_CONTEXT_RE.search(after))


def evaluate_stop_truth_gate(
    payload: dict[str, Any] | None = None,
    *,
    run_dir: Path | None = None,
    shadow_log_path: Path | None = None,
    workspace_root: Path | str | None = None,
    reset_edited_after: bool = True,
) -> dict[str, Any]:
    """Run all 4 deterministic `<5ms` end-of-turn checks in shadow mode and log telemetry."""
    t0 = time.perf_counter()
    data = payload if isinstance(payload, dict) else {}
    conv_id = str(
        data.get("conversationId")
        or data.get("conversation_id")
        or data.get("session_id")
        or data.get("sessionId")
        or data.get("composerId")
        or "local"
    )
    cwd_raw = data.get("cwd") or data.get("workspace_root") or workspace_root
    ws_root = Path(cwd_raw).expanduser().resolve() if cwd_raw else Path.cwd().resolve()

    turn_state = _load_turn_state(conv_id, run_dir=run_dir)
    edited_files: list[str] = list(turn_state.get("edited_files") or [])
    last_edit_ts = float(turn_state.get("last_edit_ts") or 0.0)
    last_test_ts = float(turn_state.get("last_test_ts") or 0.0)
    last_test_pass_ts = float(turn_state.get("last_test_pass_ts") or 0.0)
    last_test_passed = bool(turn_state.get("last_test_passed", False))

    final_text = _extract_final_message(data)

    syntax_errors: list[dict[str, Any]] = []
    leftover_debug: list[dict[str, Any]] = []
    parsed_asts: dict[str, ast.AST] = {}

    # 1. Syntax check (`ast.parse`) + 4. Leftover debug/scratch check on touched files.
    for raw_p in edited_files[:_MAX_PARSE_FILES]:
        p = _resolve_candidate_path(raw_p, ws_root)
        if p is None or p.is_symlink() or not p.is_file():
            continue
        if _SCRATCH_BASENAME_RE.match(p.name):
            leftover_debug.append({"file": str(p), "kind": "scratch_file"})
        try:
            if p.stat().st_size > _MAX_PARSE_BYTES:
                continue
            src = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        if p.suffix == ".py":
            try:
                tree = ast.parse(src, filename=str(p))
                parsed_asts[str(p.resolve())] = tree
                for hit in _find_python_debug_calls(tree):
                    leftover_debug.append(
                        {"file": str(p), "kind": "debug_call", "line": hit["line"], "call": hit["call"]}
                    )
            except SyntaxError as exc:
                syntax_errors.append(
                    {
                        "file": str(p),
                        "line": int(exc.lineno or 0),
                        "msg": str(exc.msg or "SyntaxError"),
                    }
                )
        elif p.suffix in (".js", ".ts", ".jsx", ".tsx"):
            m_dbg = _DEBUG_TEXT_RE.search(src)
            if m_dbg:
                line_no = src[: m_dbg.start()].count("\n") + 1
                leftover_debug.append(
                    {"file": str(p), "kind": "debug_call", "line": line_no, "call": m_dbg.group(0)}
                )

    # 2. Stale or unverified test-pass claim.
    stale_test_claim: str | None = None
    if (
        final_text
        and edited_files
        and _TEST_PASS_CLAIM_RE.search(final_text)
        and not _TEST_NEGATION_RE.search(final_text)
    ):
        if last_test_ts <= 0.0:
            stale_test_claim = "no_test_run_recorded"
        elif not last_test_passed:
            stale_test_claim = "last_test_failed"
        elif last_edit_ts > last_test_pass_ts + 0.05:
            stale_test_claim = "edited_after_last_test_pass"

    # 3. Missing claimed file paths and `file.py:Symbol` anchors.
    missing_claimed_files: list[str] = []
    missing_claimed_symbols: list[dict[str, str]] = []
    if final_text:
        seen_paths: set[str] = set()
        for m in _BACKTICK_REF_RE.finditer(final_text):
            raw_ref = m.group(1)
            sym_ref = m.group(2)
            base_name = Path(raw_ref).name
            if base_name.lower() in _PLACEHOLDER_BASENAMES:
                continue
            if _has_deletion_context(final_text, m.start(), m.end()):
                continue
            # Require path separator or explicit :Symbol for bare filenames to avoid prose false positives.
            if "/" not in raw_ref and not sym_ref:
                continue
            cand = _resolve_candidate_path(raw_ref, ws_root)
            if cand is None:
                continue
            key = f"{cand}:{sym_ref or ''}"
            if key in seen_paths:
                continue
            seen_paths.add(key)
            if not cand.exists():
                missing_claimed_files.append(raw_ref)
                continue
            if sym_ref and cand.suffix == ".py" and cand.is_file():
                try:
                    resolved_k = str(cand.resolve())
                    tree = parsed_asts.get(resolved_k)
                    if tree is None and cand.stat().st_size <= _MAX_PARSE_BYTES:
                        tree = ast.parse(
                            cand.read_text(encoding="utf-8", errors="replace"),
                            filename=str(cand),
                        )
                        parsed_asts[resolved_k] = tree
                    if tree is not None and sym_ref not in _collect_ast_symbols(tree):
                        missing_claimed_symbols.append({"file": raw_ref, "symbol": sym_ref})
                except (OSError, SyntaxError):
                    pass

        for m in _MD_FILE_LINK_RE.finditer(final_text):
            raw_link = m.group(1).replace("%20", " ")
            if _has_deletion_context(final_text, m.start(), m.end()):
                continue
            cand = _resolve_candidate_path(raw_link, ws_root)
            if cand is not None and not cand.exists() and raw_link not in missing_claimed_files:
                missing_claimed_files.append(raw_link)

    # 5. Premature stop while waiting on a background task (e.g. long-running compute).
    pending_background_task = bool(final_text and _PENDING_BG_CLAIM_RE.search(final_text))

    finding_types: list[str] = []
    if syntax_errors:
        finding_types.append("syntax_errors")
    if stale_test_claim:
        finding_types.append(f"stale_test_claim:{stale_test_claim}")
    if missing_claimed_files:
        finding_types.append("missing_claimed_files")
    if missing_claimed_symbols:
        finding_types.append("missing_claimed_symbols")
    if leftover_debug:
        finding_types.append("leftover_debug")
    if pending_background_task:
        finding_types.append("pending_background_task")

    would_block = bool(finding_types)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if reset_edited_after and edited_files:
        turn_state["edited_files"] = []
        _save_turn_state(conv_id, turn_state, run_dir=run_dir)

    report: dict[str, Any] = {
        "shadow_only": True,
        "would_block": would_block,
        "finding_types": finding_types,
        "syntax_errors": syntax_errors[:10],
        "stale_test_claim": stale_test_claim,
        "missing_claimed_files": missing_claimed_files[:10],
        "missing_claimed_symbols": missing_claimed_symbols[:10],
        "leftover_debug": leftover_debug[:10],
        "pending_background_task": pending_background_task,
        "checked_edited_files": len(edited_files),
        "elapsed_ms": elapsed_ms,
        "conversation_id": conv_id,
        "hook_event": str(data.get("hook_event_name") or data.get("hookEventName") or "Stop"),
    }

    with contextlib.suppress(Exception):
        from whole_body_compute.local.shadow_ledger import record_shadow_eval

        record_shadow_eval(
            task_type="stop_truth_gate",
            engine="deterministic_ast",
            model="pure_python_stdlib",
            latency_ms=elapsed_ms,
            valid_guardrail=not would_block,
            baseline_used="shadow_stop_hook",
            tokens_saved_est=0,
            sla_ms=5.0,
            agreed=not would_block,
            shadow_only=True,
            shadow_log_path=shadow_log_path,
            extra={
                "would_block": would_block,
                "finding_types": finding_types,
                "syntax_error_count": len(syntax_errors),
                "stale_test_claim": stale_test_claim,
                "missing_claimed_files_count": len(missing_claimed_files),
                "missing_claimed_symbols_count": len(missing_claimed_symbols),
                "leftover_debug_count": len(leftover_debug),
                "pending_background_task": pending_background_task,
                "checked_edited_files": len(edited_files),
                "hook_event": report["hook_event"],
                "harness": detect_host_harness(data),
            },
        )

    return report


def run_ide_stop_hook(
    payload: dict[str, Any] | None = None,
    *,
    run_dir: Path | None = None,
    shadow_log_path: Path | None = None,
) -> dict[str, Any]:
    """Shadow-mode `Stop` / `SubagentStop` hook entrypoint (always allows stop)."""
    report = evaluate_stop_truth_gate(
        payload,
        run_dir=run_dir,
        shadow_log_path=shadow_log_path,
    )
    data = payload if isinstance(payload, dict) else {}
    harness = detect_host_harness(data)
    hook_evt = str(data.get("hook_event_name") or data.get("hookEventName") or "Stop").strip()
    if hook_evt.lower() not in ("subagentstop", "subagent_stop") and (
        run_dir is not None or not os.environ.get("PYTEST_CURRENT_TEST")
    ):
        agy_conv_id = str(
            os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
            or data.get("conversationId")
            or data.get("conversation_id")
            or ""
        ).strip()
        is_agy_harness = (
            harness not in ("claude_code", "cursor", "hermes", "grok")
            and (
                "conversationId" in data
                or bool(os.environ.get("ANTIGRAVITY_CONVERSATION_ID"))
                or bool(os.environ.get("ANTIGRAVITY_CSRF_TOKEN"))
            )
        )
        if is_agy_harness and agy_conv_id and agy_conv_id.lower() not in ("local", "global"):
            with contextlib.suppress(Exception):
                from .telemetry_db import _is_subagent_conversation

                if not _is_subagent_conversation(agy_conv_id, data):
                    from whole_body_compute.organs.thread_focus_sync import (
                        record_hook_thread_event,
                    )

                    record_hook_thread_event(
                        agy_conv_id,
                        "stop",
                        run_dir=run_dir,
                        notify_server=(run_dir is None),
                    )
    with contextlib.suppress(Exception):
        from .passive_context_attribution import attribute_passive_context_hits

        cwd_raw = data.get("cwd") or data.get("workspace_root")
        if not cwd_raw and isinstance(data.get("workspace_roots"), list) and data["workspace_roots"]:
            cwd_raw = data["workspace_roots"][0]
        tp_raw = str(data.get("transcript_path") or data.get("transcriptPath") or "").strip() or None
        sid_raw = (
            str(
                data.get("session_id")
                or data.get("sessionId")
                or data.get("conversationId")
                or data.get("conversation_id")
                or data.get("composerId")
                or ""
            ).strip()
            or None
        )
        bot_val = "claude-code" if harness == "claude_code" else (harness if harness != "generic" else None)
        attribute_passive_context_hits(
            repo_root=Path(str(cwd_raw)).expanduser() if cwd_raw else None,
            transcript_path=tp_raw,
            bot_name=bot_val,
            session_id=sid_raw,
        )
    if harness in ("claude_code", "hermes"):
        return {}
    inject_steps: list[dict[str, str]] = []
    if report.get("pending_background_task"):
        inject_steps.append(
            {
                "role": "system",
                "text": (
                    "[WBC Stop Guard]: You ended your turn while waiting on a background task. "
                    "Do not stop early—wait for the background task to finish and verify all "
                    "required output files exist before concluding."
                ),
            }
        )
    return {"injectSteps": inject_steps, "_stopTruthShadow": report}
