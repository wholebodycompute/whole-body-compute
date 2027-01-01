"""Bridge from Daily Active Coach CTAs to Antigravity's ConversationService."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_is_testing

_CRED_CACHE_TTL_SEC = 5.0
_CRED_LOCK = threading.Lock()
_CRED_CACHE: tuple[float, tuple[str, str, str]] | None = None
_PROJ_CACHE_TTL_SEC = 60.0
_PROJ_CACHE: dict[str, tuple[float, str]] = {}


def _discover_credentials() -> tuple[str, str, str]:
    """Return `(ls_addr, csrf, project_id)` from env or bounded `sidecar_sdk` process inspection."""
    global _CRED_CACHE
    env_csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    env_ls = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    env_proj = os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip()
    if env_csrf and env_ls:
        return env_ls, env_csrf, env_proj

    now = time.monotonic()
    use_cache = not wbc_is_testing()
    if use_cache:
        with _CRED_LOCK:
            if _CRED_CACHE is not None and (now - _CRED_CACHE[0]) < _CRED_CACHE_TTL_SEC:
                ls_cached, csrf_cached, proj_cached = _CRED_CACHE[1]
                return (
                    env_ls or ls_cached,
                    env_csrf or csrf_cached,
                    env_proj or proj_cached,
                )

    ls_addr, csrf, project_id = env_ls, env_csrf, env_proj
    try:
        ps_out = subprocess.check_output(
            ["ps", "ax", "-o", "pid,command"],
            text=True,
            timeout=1.0,
        )
        for line in ps_out.splitlines():
            if "sidecar_sdk" in line and "grep" not in line:
                parts = line.strip().split()
                if not parts:
                    continue
                env_out = subprocess.check_output(
                    ["ps", "eww", "-p", parts[0]],
                    text=True,
                    timeout=1.0,
                )
                found = dict(re.findall(r"(ANTIGRAVITY_[A-Z_]+)=([^\s]+)", env_out))
                if found.get("ANTIGRAVITY_CSRF_TOKEN") and found.get("ANTIGRAVITY_LS_ADDRESS"):
                    csrf = csrf or found["ANTIGRAVITY_CSRF_TOKEN"].strip()
                    ls_addr = ls_addr or found["ANTIGRAVITY_LS_ADDRESS"].strip()
                    # Do not scrape ANTIGRAVITY_PROJECT_ID from an arbitrary sidecar_sdk process:
                    # `ps ax` ordering can bind a fresh thread to an unrelated project/workspace.
                    break
    except Exception:  # noqa: BLE001
        return "", "", ""

    if use_cache:
        with _CRED_LOCK:
            _CRED_CACHE = (now, (ls_addr, csrf, project_id))
    return ls_addr, csrf, project_id


def resolve_conversation_project_id(
    conversation_id: str,
    *,
    timeout: float = 2.0,
) -> str:
    """Resolve an Antigravity conversation's `metadata.projectId` via `GetConversation`."""
    cid = str(conversation_id or "").strip()
    if not cid:
        return ""
    try:
        ls_addr, csrf, _ = _discover_credentials()
        if not ls_addr or not csrf:
            return ""
        req = urllib.request.Request(
            f"http://{ls_addr}/product.v1.ConversationService/GetConversation",
            data=json.dumps({"conversationId": cid}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": csrf,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(0.2, float(timeout))) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if not isinstance(payload, dict):
            return ""
        conv = payload.get("conversation") if isinstance(payload.get("conversation"), dict) else payload
        meta = conv.get("metadata") if isinstance(conv, dict) and isinstance(conv.get("metadata"), dict) else {}
        return str(meta.get("projectId") or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def resolve_workspace_project_id(
    workspace_root: str = "",
    *,
    conv_workspaces_path: Path | None = None,
    timeout: float = 2.0,
    max_lookups: int = 5,
) -> str:
    """Resolve an Antigravity `projectId` for `workspace_root` via env or `conv_workspaces.json`."""
    env_proj = os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip()
    if env_proj and env_proj != "outside-of-project":
        return env_proj

    ws_raw = str(workspace_root or "").strip()
    if not ws_raw:
        return ""
    try:
        ws_norm = str(Path(ws_raw).expanduser().resolve())
    except OSError:
        ws_norm = ws_raw

    now = time.monotonic()
    use_cache = not wbc_is_testing() and conv_workspaces_path is None
    if use_cache:
        with _CRED_LOCK:
            cached = _PROJ_CACHE.get(ws_norm)
            if cached is not None and (now - cached[0]) < _PROJ_CACHE_TTL_SEC:
                return cached[1]

    cw_path = (
        conv_workspaces_path
        if conv_workspaces_path is not None
        else (Path.home() / ".whole_body_compute" / "conv_workspaces.json")
    )
    if not cw_path.is_file():
        return ""
    try:
        mapping = json.loads(cw_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(mapping, dict):
        return ""

    matching_cids: list[str] = []
    for cid, path_val in mapping.items():
        if not isinstance(cid, str) or not isinstance(path_val, str):
            continue
        p_raw = path_val.strip()
        if not p_raw:
            continue
        if p_raw == ws_norm or p_raw == ws_raw:
            matching_cids.append(cid.strip())

    found = ""
    for cid in reversed(matching_cids[-max(1, int(max_lookups)) :]):
        pid = resolve_conversation_project_id(cid, timeout=timeout)
        if pid and pid != "outside-of-project":
            found = pid
            break

    if found and use_cache:
        with _CRED_LOCK:
            _PROJ_CACHE[ws_norm] = (now, found)
    return found


def resolve_most_recent_project_id(*, timeout: float = 1.5) -> str:
    """Return the most recent non-`outside-of-project` Antigravity `projectId` via `ListConversations`."""
    try:
        ls_addr, csrf, _ = _discover_credentials()
        if not ls_addr or not csrf:
            return ""
        req = urllib.request.Request(
            f"http://{ls_addr}/product.v1.ConversationService/ListConversations",
            data=b"{}",
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": csrf,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(0.2, float(timeout))) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        convs = payload.get("conversations") if isinstance(payload, dict) else None
        if not isinstance(convs, list):
            return ""
        for conv in convs:
            if not isinstance(conv, dict):
                continue
            meta = conv.get("metadata") if isinstance(conv.get("metadata"), dict) else {}
            pid = str(meta.get("projectId") or "").strip()
            if pid and pid != "outside-of-project":
                return pid
        return ""
    except Exception:  # noqa: BLE001
        return ""


def _read_tail_lines(path: Path, max_bytes: int = 131072) -> list[str]:
    """Read up to `max_bytes` from the tail of `path` and return complete UTF-8 lines."""
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
                raw = fh.read()
                nl = raw.find(b"\n")
                if nl >= 0:
                    raw = raw[nl + 1 :]
            else:
                raw = fh.read()
        return raw.decode("utf-8", errors="ignore").splitlines()
    except OSError:
        return []


def _strip_prompt_tags(text: str) -> str:
    cleaned = re.sub(r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"</?USER_REQUEST>", "", cleaned)
    return " ".join(cleaned.split()).strip()


def build_fresh_start_handoff(
    session_id: str,
    *,
    workspace_root: str = "",
    brain_dir: Path | None = None,
    max_chars: int = 1000,
) -> str:
    """Build a compact handoff summary so a fresh thread avoids reading raw transcripts."""
    sid = str(session_id or "").strip()
    lines: list[str] = []
    ws_path = Path(workspace_root).expanduser() if str(workspace_root or "").strip() else None
    if ws_path is not None and ws_path.is_dir():
        lines.append(f"- Workspace: {ws_path}")

    if sid:
        lines.append(f"- Source conversation: {sid}")
        base_brain = brain_dir if brain_dir is not None else (Path.home() / ".gemini" / "antigravity" / "brain")
        conv_dir = base_brain / sid
        if conv_dir.is_dir():
            plan_files = sorted(
                (p for p in conv_dir.glob("*.md") if p.is_file() and not p.name.startswith(".")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if plan_files:
                lines.append(f"- Plan artifact: {plan_files[0]}")
            transcript = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
            if transcript.is_file():
                last_user = ""
                last_assistant = ""
                for raw_line in _read_tail_lines(transcript):
                    if not raw_line.strip():
                        continue
                    try:
                        rec = json.loads(raw_line)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(rec, dict):
                        continue
                    rec_type = rec.get("type")
                    content = rec.get("content")
                    if rec_type == "USER_INPUT" and isinstance(content, str) and content.strip():
                        last_user = _strip_prompt_tags(content)
                    elif rec_type == "PLANNER_RESPONSE" and isinstance(content, str) and content.strip():
                        last_assistant = " ".join(content.split()).strip()
                if last_user:
                    lines.append(f"- Last request: {last_user[:180]}")
                if last_assistant:
                    lines.append(f"- Last summary: {last_assistant[:220]}")

    if ws_path is not None and (ws_path / ".git").exists():
        try:
            st = [
                ln
                for ln in subprocess.check_output(
                    ["git", "-C", str(ws_path), "status", "--short"],
                    text=True,
                    timeout=1.0,
                    stderr=subprocess.DEVNULL,
                ).splitlines()
                if "__pycache__" not in ln
            ]
            if st:
                shown = st[:8]
                more = f" (+{len(st) - len(shown)} more)" if len(st) > len(shown) else ""
                lines.append(f"- Git status: {', '.join(s.strip() for s in shown)}{more}")
            else:
                lines.append("- Git status: clean")
        except (subprocess.SubprocessError, OSError):
            pass

    lines.append(
        "- Guardrail: Do NOT read raw transcript.jsonl files; use this handoff and targeted git/file reads only."
    )
    out = "Handoff context:\n" + "\n".join(lines)
    if len(out) > max_chars:
        return out[: max(0, max_chars - 1)].rstrip() + "…"
    return out


def is_antigravity_available(*, probe_processes: bool = True) -> bool:
    """Return True if Antigravity is reachable or configured.

    When `probe_processes=False`, avoids calling `_discover_credentials()` so
    polling and undo endpoints never spawn process-inspection subprocesses.
    """
    if not probe_processes:
        env_csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        env_ls = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        if env_csrf and env_ls:
            return True
        with _CRED_LOCK:
            if _CRED_CACHE is not None:
                _, cached_creds = _CRED_CACHE
                if cached_creds[0] and cached_creds[1]:
                    return True
        return (Path.home() / ".gemini" / "antigravity" / "brain").is_dir()
    try:
        ls_addr, csrf, _ = _discover_credentials()
        return bool(ls_addr and csrf)
    except Exception:  # noqa: BLE001
        return False


def create_coach_conversation(
    prompt: str,
    *,
    title: str = "",
    recipe: str = "",
    project_id: str = "",
    model: str = "flash",
    timeout: float = 2.5,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Create a fresh Antigravity conversation from a Daily Coach or WBC prompt without raising."""
    try:
        ls_addr, csrf, discovered_project_id = _discover_credentials()
        if not ls_addr or not csrf:
            return {"ok": False, "error": "missing_credentials", "fallback": "copy"}

        if tags is not None:
            resolved_tags = [str(t).strip() for t in tags if str(t).strip()]
        else:
            clean_recipe = str(recipe or "").strip()
            resolved_tags = ["wbc-coach"] + ([clean_recipe] if clean_recipe else [])
        body: dict[str, Any] = {
            "model": str(model or "flash"),
            "tags": resolved_tags,
            "prompt": [{"text": str(prompt or "")}],
        }
        clean_title = str(title or "").strip()
        if clean_title:
            body["title"] = clean_title
        eff_project_id = str(project_id or discovered_project_id or "").strip()
        if eff_project_id:
            body["projectId"] = eff_project_id

        req = urllib.request.Request(
            f"http://{ls_addr}/product.v1.ConversationService/CreateConversation",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": csrf,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(0.2, float(timeout))) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        if not isinstance(payload, dict):
            return {"ok": False, "error": "invalid_response", "fallback": "copy"}
        conv = payload.get("conversation")
        if not isinstance(conv, dict):
            return {"ok": False, "error": "missing_conversation", "fallback": "copy"}
        cid = str(conv.get("id") or "").strip()
        if not cid:
            return {"ok": False, "error": "missing_conversation_id", "fallback": "copy"}
        state = conv.get("state")
        run_state = str((state.get("runState") if isinstance(state, dict) else "") or "")
        return {
            "ok": True,
            "conversation_id": cid,
            "run_state": run_state,
            "project_id": eff_project_id,
        }
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"http_{exc.code}", "fallback": "copy"}
    except urllib.error.URLError as exc:
        reason = str(exc.reason or "url_error")[:60]
        return {"ok": False, "error": f"url_error:{reason}", "fallback": "copy"}
    except TimeoutError:
        return {"ok": False, "error": "timeout", "fallback": "copy"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}:{str(exc)[:60]}", "fallback": "copy"}


def get_conversation_state(
    conversation_id: str,
    *,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Read an Antigravity conversation's live `runState` via `GetConversation` without raising."""
    cid = str(conversation_id or "").strip()
    if not cid:
        return {"ok": False, "error": "missing_conversation_id"}
    try:
        ls_addr, csrf, _ = _discover_credentials()
        if not ls_addr or not csrf:
            return {"ok": False, "error": "missing_credentials"}
        req = urllib.request.Request(
            f"http://{ls_addr}/product.v1.ConversationService/GetConversation",
            data=json.dumps({"conversationId": cid}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": csrf,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(0.2, float(timeout))) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if not isinstance(payload, dict):
            return {"ok": False, "error": "invalid_response"}
        conv = payload.get("conversation") if isinstance(payload.get("conversation"), dict) else payload
        state = conv.get("state") if isinstance(conv, dict) and isinstance(conv.get("state"), dict) else {}
        run_state = str(state.get("runState") or "").strip()
        is_running = run_state == "RUN_STATE_RUNNING"
        return {
            "ok": True,
            "conversation_id": cid,
            "run_state": run_state,
            "is_running": is_running,
            "is_idle": run_state == "RUN_STATE_IDLE",
        }
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"http_{exc.code}"}
    except urllib.error.URLError as exc:
        reason = str(exc.reason or "url_error")[:60]
        return {"ok": False, "error": f"url_error:{reason}"}
    except TimeoutError:
        return {"ok": False, "error": "timeout"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}:{str(exc)[:60]}"}


def archive_conversation(
    conversation_id: str,
    *,
    archived: bool = True,
    timeout: float = 2.5,
) -> dict[str, Any]:
    """Archive or unarchive a conversation via Antigravity's ConversationService without raising."""
    cid = str(conversation_id or "").strip()
    if not cid:
        return {"ok": False, "error": "missing_conversation_id"}
    try:
        ls_addr, csrf, _ = _discover_credentials()
        if not ls_addr or not csrf:
            return {"ok": False, "error": "missing_credentials"}

        body: dict[str, Any] = {
            "conversationId": cid,
            "annotations": {"archived": bool(archived)},
        }
        req = urllib.request.Request(
            f"http://{ls_addr}/product.v1.ConversationService/UpdateConversation",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": csrf,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(0.2, float(timeout))) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        if not isinstance(payload, dict):
            return {"ok": False, "error": "invalid_response"}
        conv = payload.get("conversation") if isinstance(payload.get("conversation"), dict) else payload
        annotations = conv.get("annotations") if isinstance(conv, dict) and isinstance(conv.get("annotations"), dict) else {}
        confirmed_archived = bool(annotations.get("archived", bool(archived)))
        return {"ok": True, "conversation_id": cid, "archived": confirmed_archived}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"http_{exc.code}"}
    except urllib.error.URLError as exc:
        reason = str(exc.reason or "url_error")[:60]
        return {"ok": False, "error": f"url_error:{reason}"}
    except TimeoutError:
        return {"ok": False, "error": "timeout"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}:{str(exc)[:60]}"}
