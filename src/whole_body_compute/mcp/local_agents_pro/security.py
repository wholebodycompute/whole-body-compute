"""Session attribution, path boundary checks, and payload fitting for Local Agents MCP."""

from __future__ import annotations

import logging
import os
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_str_env
from whole_body_compute.local.run_events import _sanitize_text, _sanitize_value
from whole_body_compute.mcp.local_agents_pro.constants import (
    _ALLOWED_ENV_TEMPLATE_NAMES,
    _BLOCKED_SYSTEM_PREFIXES,
    _SENSITIVE_CREDENTIAL_FILENAMES,
    _SENSITIVE_CREDENTIAL_SUFFIXES,
    MAX_SCOUT_PAYLOAD_BYTES,
    _json_byte_size,
)

_GROK_BUILD_SID_CACHE: dict[str, tuple[float, str | None]] = {}
_GROK_BUILD_SID_CACHE_TTL_S = 5.0


def _resolve_latest_grok_build_session_id(
    home_dir: Path | None = None,
    max_age_s: float = 1800.0,
) -> str | None:
    """Return the most recently active Grok Build session UUID within `max_age_s` (5s cache)."""
    env_sdir = os.environ.get("WBC_GROK_BUILD_SESSIONS_DIR", "").strip()
    if home_dir is not None:
        sessions_dir = Path(home_dir).expanduser() / ".grok" / "agent-host-daemon" / "sessions"
    elif env_sdir:
        sessions_dir = Path(env_sdir).expanduser()
    else:
        sessions_dir = Path.home() / ".grok" / "agent-host-daemon" / "sessions"

    cache_key = f"{sessions_dir}:{max_age_s}"
    now_mono = time.monotonic()
    cached = _GROK_BUILD_SID_CACHE.get(cache_key)
    if cached is not None and (now_mono - cached[0]) < _GROK_BUILD_SID_CACHE_TTL_S:
        return cached[1]

    best_mtime = -1.0
    best_sid: str | None = None
    if sessions_dir.is_dir():
        try:
            with os.scandir(sessions_dir) as it:
                for entry in it:
                    if entry.name.startswith(".") or not entry.is_dir():
                        continue
                    meta_p = Path(entry.path) / "meta.json"
                    try:
                        mt = meta_p.stat().st_mtime if meta_p.is_file() else entry.stat().st_mtime
                    except OSError:
                        continue
                    if mt > best_mtime:
                        best_mtime = mt
                        best_sid = entry.name
        except OSError:
            best_sid = None

    if best_sid and max_age_s > 0 and (time.time() - best_mtime) > max_age_s:
        best_sid = None

    _GROK_BUILD_SID_CACHE[cache_key] = (now_mono, best_sid)
    return best_sid


def _resolve_mcp_shield_session() -> tuple[str | None, str | None]:
    """Resolve the active IDE conversation for MCP local_scout shield attribution."""
    explicit_bot = (os.environ.get("WBC_BOT_NAME") or "").strip().lower()
    if explicit_bot and explicit_bot != "antigravity":
        if explicit_bot in ("grok-build", "grok_build"):
            if "PYTEST_CURRENT_TEST" in os.environ and not os.environ.get("WBC_GROK_BUILD_SESSIONS_DIR"):
                return "grok-build", None
            return "grok-build", _resolve_latest_grok_build_session_id()
        return explicit_bot, None
    if os.environ.get("GROK_BUILD", "").strip().lower() in ("1", "true", "yes"):
        if "PYTEST_CURRENT_TEST" in os.environ and not os.environ.get("WBC_GROK_BUILD_SESSIONS_DIR"):
            return "grok-build", None
        return "grok-build", _resolve_latest_grok_build_session_id()
    if os.environ.get("CLAUDE_SESSION_ID") or os.environ.get("CURSOR_TRACE_ID"):
        return None, None
    try:
        from whole_body_compute.shield import detect_active_session_id

        resolved_sid = str(detect_active_session_id(bot_name="antigravity") or "").strip()
        if resolved_sid and resolved_sid not in ("default-session", "cli-standalone"):
            return "antigravity", resolved_sid
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        logging.getLogger(__name__).debug("mcp shield session lookup skipped: %s", exc)
    return None, None


class ScoutSecurityMixin:
    """Path validation, workspace root resolution, and bounded payload fitting."""

    _allowed_roots: tuple[Path, ...] | None
    _client_roots: list[Path]

    def _get_allowed_scout_roots(self) -> tuple[Path, ...]:
        if self._allowed_roots is not None:
            return self._allowed_roots

        candidates: list[Path] = []

        def _add_dir(raw: str | Path | None) -> None:
            if not raw:
                return
            try:
                raw_str = str(raw).strip()
                if raw_str.startswith("file://"):
                    parsed = urllib.parse.urlparse(raw_str)
                    raw_str = urllib.parse.unquote(parsed.path) if parsed.path else raw_str[7:]
                p = Path(os.path.expanduser(raw_str)).resolve()
                if not p.is_dir() and "%" in raw_str:
                    unquoted = urllib.parse.unquote(raw_str)
                    if unquoted != raw_str:
                        p = Path(os.path.expanduser(unquoted)).resolve()
                if p.is_dir() and p != Path("/"):
                    candidates.append(p)
            except (OSError, RuntimeError, ValueError):
                pass

        for client_root in self._client_roots:
            _add_dir(client_root)

        env_ws = wbc_str_env("WBC_WORKSPACE_ROOT")
        if env_ws:
            _add_dir(env_ws)

        env_extra = wbc_str_env("WBC_MCP_ALLOWED_ROOTS")
        if env_extra:
            for item in env_extra.split(os.pathsep):
                item = item.strip()
                if item:
                    _add_dir(item)

        cwd: Path | None = None
        try:
            cwd = Path.cwd().resolve()
        except (OSError, RuntimeError):
            cwd = None
        env_repo = wbc_str_env("WBC_REPO_ROOT")

        if cwd is not None and ".gemini/config/plugins" not in cwd.as_posix() and cwd != Path("/"):
            _add_dir(cwd)
            if env_repo:
                _add_dir(env_repo)
        else:
            if env_repo:
                _add_dir(env_repo)
            if cwd is not None:
                _add_dir(cwd)

        try:
            home = Path.home().resolve()
            _add_dir(home / "Projects")
            _add_dir(home / ".whole_body_compute")
            _add_dir(home / ".gemini" / "antigravity" / "brain")
        except (OSError, RuntimeError):
            pass

        try:
            _add_dir(Path(tempfile.gettempdir()))
        except (OSError, RuntimeError):
            pass
        _add_dir(Path("/tmp"))

        deduped: list[Path] = []
        seen: set[Path] = set()
        for root in candidates:
            if root not in seen:
                seen.add(root)
                deduped.append(root)
        return tuple(deduped)

    def _get_blocked_prefixes(self) -> list[Path]:
        blocked_prefixes: list[Path] = list(_BLOCKED_SYSTEM_PREFIXES)
        try:
            home = Path.home().resolve()
            blocked_prefixes.extend(
                [
                    home / ".ssh",
                    home / ".aws",
                    home / ".gnupg",
                    home / ".kube",
                    home / ".config" / "gh",
                    home / ".docker",
                    home / "Library" / "Keychains",
                    home / ".whole_body_compute" / "keys",
                ]
            )
        except (OSError, RuntimeError):
            logging.getLogger("whole_body_compute.mcp.local_agents_server").debug(
                "Unable to resolve home directory for sensitive prefix check"
            )
        return blocked_prefixes

    def _check_path_boundaries(
        self,
        resolved: Path,
        raw_display: str,
        roots: tuple[Path, ...],
    ) -> tuple[str | None, str | None]:
        explicit_roots = self._allowed_roots or ()
        for blocked in self._get_blocked_prefixes():
            try:
                blocked_res = blocked.resolve()
            except OSError:
                blocked_res = blocked
            if (resolved == blocked_res or resolved.is_relative_to(blocked_res)) and not any(
                er == blocked_res or er.is_relative_to(blocked_res)
                for er in explicit_roots
            ):
                safe_p = _sanitize_text(raw_display)
                return (
                    "path_outside_workspace",
                    f"Access denied: path is outside allowed workspace roots ({safe_p}).",
                )

        if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
            safe_p = _sanitize_text(raw_display)
            return (
                "path_outside_workspace",
                f"Access denied: path escapes allowed workspace roots ({safe_p}).",
            )
        return None, None

    @staticmethod
    def _is_sensitive_credential_path(resolved: Path) -> bool:
        fname = resolved.name.lower()
        if fname in _SENSITIVE_CREDENTIAL_FILENAMES:
            return True
        if (fname == ".env" or fname.startswith(".env.")) and fname not in _ALLOWED_ENV_TEMPLATE_NAMES:
            return True
        return fname.endswith(_SENSITIVE_CREDENTIAL_SUFFIXES)

    def _validate_scout_path(self, raw_path: str) -> tuple[Path | None, str | None, str | None]:
        cleaned = str(raw_path or "").strip()
        if not cleaned or "\x00" in cleaned:
            return None, "invalid_path", "Invalid empty or malformed path."
        if cleaned.startswith("file://"):
            parsed = urllib.parse.urlparse(cleaned)
            cleaned = urllib.parse.unquote(parsed.path) if parsed.path else cleaned[7:]
            if not cleaned or "\x00" in cleaned:
                return None, "invalid_path", "Invalid empty or malformed path."

        roots = self._get_allowed_scout_roots()
        base_root = roots[0] if roots else Path.cwd().resolve()

        def _resolve_candidate(path_str: str) -> Path:
            candidate = Path(os.path.expanduser(path_str))
            if not candidate.is_absolute():
                if ".." not in Path(path_str).parts:
                    matched_rel = next(
                        ((r / candidate) for r in roots if (r / candidate).exists()),
                        None,
                    )
                    candidate = matched_rel if matched_rel is not None else (base_root / candidate)
                else:
                    candidate = base_root / candidate
            return candidate.resolve()

        try:
            resolved = _resolve_candidate(cleaned)
            if not resolved.exists() and "%" in cleaned:
                unquoted = urllib.parse.unquote(cleaned)
                if "\x00" in unquoted:
                    return None, "invalid_path", "Invalid empty or malformed path."
                if unquoted != cleaned:
                    unquoted_resolved = _resolve_candidate(unquoted)
                    if unquoted_resolved.exists() or unquoted_resolved.parent.exists():
                        resolved = unquoted_resolved
        except (OSError, RuntimeError, ValueError) as exc:
            return None, "invalid_path", f"Could not resolve path: {_sanitize_text(str(exc))}"

        err_code, err_msg = self._check_path_boundaries(resolved, cleaned, roots)
        if err_code:
            return None, err_code, err_msg

        if self._is_sensitive_credential_path(resolved):
            safe_p = _sanitize_text(cleaned)
            return (
                None,
                "sensitive_path_denied",
                f"Access denied: sensitive credential or token file ({safe_p}).",
            )

        if not resolved.exists():
            safe_p = _sanitize_text(cleaned)
            return None, "not_found", f"Target path does not exist: {safe_p}"

        return resolved, None, None

    @staticmethod
    def _fit_scout_payload(
        text_output: str,
        structured: dict[str, Any],
        *,
        max_bytes: int = MAX_SCOUT_PAYLOAD_BYTES,
        is_error: bool = False,
    ) -> dict[str, Any]:
        sanitized_text = _sanitize_text(text_output)
        sanitized_struct = _sanitize_value(structured)
        result = {
            "isError": is_error,
            "content": [{"type": "text", "text": sanitized_text}],
            "structuredContent": sanitized_struct,
        }
        if _json_byte_size(result) < max_bytes:
            return result

        sanitized_struct["truncated"] = True
        suffix = "\n... [truncated to stay < 64 KB MCP payload cap]"
        overhead = _json_byte_size(
            {
                "isError": is_error,
                "content": [{"type": "text", "text": suffix}],
                "structuredContent": sanitized_struct,
            }
        )
        budget_bytes = max(256, max_bytes - overhead - 256)
        encoded = sanitized_text.encode("utf-8")
        trimmed_text = encoded[:budget_bytes].decode("utf-8", errors="ignore") + suffix
        result["content"] = [{"type": "text", "text": trimmed_text}]

        while _json_byte_size(result) >= max_bytes and len(trimmed_text) > 128:
            cut = max(64, len(trimmed_text) // 2)
            trimmed_text = trimmed_text[:cut] + suffix
            result["content"] = [{"type": "text", "text": trimmed_text}]

        if _json_byte_size(result) >= max_bytes and isinstance(sanitized_struct.get("slices"), list):
            total_slices = len(sanitized_struct["slices"])
            while _json_byte_size(result) >= max_bytes and sanitized_struct["slices"]:
                keep = len(sanitized_struct["slices"]) // 2
                sanitized_struct["slices"] = sanitized_struct["slices"][:keep]
                sanitized_struct["slices_omitted"] = total_slices - keep
        return result
