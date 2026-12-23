"""Harness, active bot/session, and frontier model pricing detection for `finops.shield`."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_data_dir,
    wbc_is_testing,
    wbc_path_env,
    wbc_str_env,
)

from .constants import (
    _ACTIVE_MODEL_TTL_CACHE,
    _BENCHMARK_HARNESS_SUBSTRINGS,
    _EPHEMERAL_TEMP_SUBSTRINGS,
    _GEMINI_4_INTRO_CUTOFF_TS,
    _HOME_PATH_CACHE,
    _MODEL_SEL_RE,
    _SYNTHETIC_TEST_MODELS,
    BOT_ALIASES,
    HARNESS_CMD_TOKEN_CEILINGS,
    HARNESS_FILE_TOKEN_CEILINGS,
)


def get_harness_file_token_ceiling(bot_name: str | None = None, payload: dict[str, Any] | None = None) -> int:
    """Return the realistic per-call native file read token ceiling for the active IDE harness."""
    resolved = (
        BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
        if bot_name
        else detect_bot_name(payload)
    )
    return int(HARNESS_FILE_TOKEN_CEILINGS.get(resolved, 25_000))


def get_harness_cmd_token_ceiling(bot_name: str | None = None, payload: dict[str, Any] | None = None) -> int:
    """Return the realistic per-call native command output token ceiling for the active IDE harness."""
    resolved = (
        BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
        if bot_name
        else detect_bot_name(payload)
    )
    return int(HARNESS_CMD_TOKEN_CEILINGS.get(resolved, 10_000))


def _is_ephemeral_temp_target(target: str) -> bool:
    """Return True if `target` points inside OS temp/sandbox scratch directories."""
    t = str(target or "").strip().replace("\\", "/")
    return t.startswith(("/tmp/", "/private/tmp/", "/private/var/folders/", "/var/folders/"))


def _sanitize_model_name(model_name: str) -> str:
    """Strip trailing prompt boilerplate (e.g. '. No need to comment on...') from model names."""
    clean = str(model_name or "").strip()
    if not clean:
        return ""
    clean = re.split(r"\.\s+no need to comment\b", clean, maxsplit=1, flags=re.IGNORECASE)[0]
    paren_idx = clean.find(").")
    if paren_idx != -1:
        clean = clean[: paren_idx + 1]
    if "\n" in clean:
        clean = clean.splitlines()[0]
    return clean.strip().rstrip(".")


def _is_benchmark_or_ephemeral_row(
    target: str,
    session_id: str,
    *,
    model_name: str = "",
    exclude_ephemeral_temp: bool = False,
) -> bool:
    """Return True when a ledger/audit row belongs to a benchmark harness or (on prod DB) OS temp scratch."""
    t_low = str(target or "").lower().replace("\\", "/")
    s_low = str(session_id or "").lower().replace("\\", "/")
    m_low = str(model_name or "").lower()
    for marker in _BENCHMARK_HARNESS_SUBSTRINGS:
        if marker in t_low or marker in s_low:
            return True
    if m_low:
        for synth_model in _SYNTHETIC_TEST_MODELS:
            if synth_model in m_low:
                return True
    if exclude_ephemeral_temp:
        for tmp_marker in _EPHEMERAL_TEMP_SUBSTRINGS:
            if tmp_marker in t_low or tmp_marker in s_low:
                return True
    return False


def get_default_shield_db_path() -> Path:
    """
    Resolve the active SQLite WAL path for the Shield Telemetry Ledger using pure stdlib
    (safe under `python -S` hooks where third-party packages like PyYAML are unavailable).
    """
    env_override = wbc_path_env("WBC_SHIELD_DB_PATH")
    if env_override is not None:
        return env_override
    if (
        wbc_is_testing(include_pytest=True)
        or wbc_bool_env("WBC_STRICT_TEST_HOOK")
        or wbc_bool_env("WBC_BENCHMARK_MODE")
        or wbc_bool_env("WBC_ARENA_MODE")
    ):
        return Path("/tmp/wbc_pytest_shield_ledger.db")

    return wbc_data_dir(legacy_fallback=True) / "dot_memory.db"


def _extract_grok_build_candidate_paths(payload: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for k in ("transcript_path", "transcriptPath"):
        val = payload.get(k)
        if isinstance(val, str) and val.strip():
            paths.append(val)
    ws_roots = payload.get("workspace_roots")
    if isinstance(ws_roots, str) and ws_roots.strip():
        paths.append(ws_roots)
    elif isinstance(ws_roots, (list, tuple)):
        for item in ws_roots:
            if isinstance(item, str) and item.strip():
                paths.append(item)
    t_path_norm = str(payload.get("transcript_path") or payload.get("transcriptPath") or "").replace("\\", "/")
    has_other_harness_origin = bool(
        "toolCall" in payload
        or "conversationId" in payload
        or "stepIdx" in payload
        or "transcriptPath" in payload
        or any(m in t_path_norm for m in ("/.claude/", "/.cursor/", "/.gemini/", "/.codex/"))
    )
    if not has_other_harness_origin:
        tool_in = payload.get("tool_input")
        if isinstance(tool_in, str) and tool_in.strip():
            paths.append(tool_in)
        elif isinstance(tool_in, dict):
            for val in tool_in.values():
                if isinstance(val, str) and val.strip():
                    paths.append(val)
    return paths


def is_grok_build_payload(
    payload: dict[str, Any] | None,
    *,
    home_dir: Path | str | None = None,
) -> bool:
    """Fast O(1) check (no SQLite) for Grok Build payload paths or session UUID dirs."""
    if not isinstance(payload, dict):
        return False

    for raw_p in _extract_grok_build_candidate_paths(payload):
        norm_p = raw_p.replace("\\", "/")
        if "/.grok/agent-host-daemon/" in norm_p or "/.grok/build-desktop/" in norm_p:
            return True
        if norm_p.endswith(("/.grok/agent-host-daemon", "/.grok/build-desktop")):
            return True

    raw_sid = (
        payload.get("conversation_id")
        or payload.get("session_id")
        or payload.get("conversationId")
        or payload.get("sessionId")
    )
    sid = str(raw_sid or "").strip()
    if sid and sid not in (".", "..", "local") and "/" not in sid and "\\" not in sid and ".." not in sid and "\x00" not in sid:
        env_sessions_dir = os.environ.get("WBC_GROK_BUILD_SESSIONS_DIR", "").strip()
        sessions_dir: Path | None = None
        if home_dir is not None:
            sessions_dir = Path(home_dir).expanduser() / ".grok" / "agent-host-daemon" / "sessions"
        elif env_sessions_dir:
            sessions_dir = Path(env_sessions_dir).expanduser()
        elif (
            "PYTEST_CURRENT_TEST" not in os.environ
            or os.environ.get("WBC_ALLOW_GROK_BUILD_SESSION_PROBE") == "1"
            or str(Path.home()).startswith(("/tmp/", "/private/tmp/", "/var/folders/", "/private/var/folders/"))
        ):
            sessions_dir = Path.home() / ".grok" / "agent-host-daemon" / "sessions"

        if sessions_dir is not None:
            try:
                if (sessions_dir / sid).is_dir():
                    return True
            except OSError:
                pass
    return False


def detect_bot_name(payload: dict[str, Any] | None = None) -> str:
    """
    Auto-detect the active coding agent / bot harness from hook payload or environment.
    Avoids attributing standalone CLI runs to Antigravity when no IDE markers exist.
    """
    if isinstance(payload, dict):
        explicit = (
            payload.get("bot_name")
            or payload.get("bot")
            or payload.get("harness")
            or payload.get("client")
        )
        if explicit:
            norm = str(explicit).strip().lower()
            return BOT_ALIASES.get(norm, norm)

    env_bot = wbc_str_env("WBC_BOT_NAME").lower()
    if env_bot:
        return BOT_ALIASES.get(env_bot, env_bot)

    env_ai_agent = os.environ.get("AI_AGENT", "").strip().lower()
    if env_ai_agent:
        if env_ai_agent in {"fx", "opencode", "pi", "omp", "openclaw", "amp", "hermes"}:
            return env_ai_agent
        return BOT_ALIASES.get(env_ai_agent, env_ai_agent)

    if os.environ.get("GROK_BUILD") or "grok build" in os.environ.get("TERM_PROGRAM", "").lower() or "grok-build" in os.environ.get("TERM_PROGRAM", "").lower():
        return "grok-build"
    if (
        os.environ.get("GROK_CLI")
        or os.environ.get("GROK_WORKSPACE_ROOT")
        or os.environ.get("GROK_SESSION_ID")
        or os.environ.get("GROK_HOME")
    ):
        return "grok"
    if os.environ.get("CLAUDE_CODE") or os.environ.get("CLAUDE_PROJECT_DIR") or os.environ.get("CLAUDE_SESSION_ID"):
        return "claude-code"
    if os.environ.get("CURSOR_TRACE_ID") or os.environ.get("CURSOR_SESSION_ID"):
        if Path("/Applications/Grok Build.app").exists() and not Path("/Applications/Cursor.app").exists():
            return "grok-build"
        return "cursor"
    if (
        os.environ.get("CODEX_CLI")
        or os.environ.get("OPENAI_CODEX")
        or os.environ.get("CODEX_THREAD_ID")
        or os.environ.get("CODEX_SANDBOX")
    ):
        return "codex"
    if os.environ.get("GEMINI_CLI") or os.environ.get("GEMINI_PROJECT_DIR"):
        return "gemini-cli"

    if isinstance(payload, dict):
        t_path = str(payload.get("transcript_path") or payload.get("transcriptPath") or "").replace("\\", "/")
        has_antigravity_markers = bool(
            "toolCall" in payload
            or "conversationId" in payload
            or "stepIdx" in payload
            or "invocationNum" in payload
            or "initialNumSteps" in payload
            or "transcriptPath" in payload
        )
        if is_grok_build_payload(payload):
            return "grok-build"
        if "/.grok/" in t_path or (
            ("hookEventName" in payload or "toolResult" in payload)
            and not has_antigravity_markers
        ):
            return "grok"
        if "/.codex/" in t_path:
            return "codex"
        if "/.cursor/" in t_path or "cursor_version" in payload:
            if (
                "/.cursor/" not in t_path
                and "PYTEST_CURRENT_TEST" not in os.environ
                and Path("/Applications/Grok Build.app").exists()
                and not Path("/Applications/Cursor.app").exists()
            ):
                return "grok-build"
            return "cursor"
        if "/.gemini/tmp/" in t_path:
            return "gemini-cli"
        if "hook_event_name" in payload or ("tool_input" in payload and "toolCall" not in payload):
            return "claude-code"
        if has_antigravity_markers:
            return "antigravity"

    if (
        os.environ.get("ANTIGRAVITY_AGENT")
        or os.environ.get("AGY_CONVERSATION_ID")
        or os.environ.get("ANTIGRAVITY_CLI_ALIAS")
    ):
        return "antigravity"

    return "cli" if payload is None else "antigravity"


def _lookup_model_pricing(
    model_label: str,
    *,
    event_ts: float | None = None,
) -> tuple[float, float, float]:
    """
    Resolve `(input_usd_per_m, output_usd_per_m, cache_read_mult)` for a model label.

    Aligned with official `ai.google.dev` Gemini 4 pricing (flat across 1M context, 95% cache
    discount = `0.05x`) and Anthropic/OpenAI standard tiers (90% cache discount = `0.10x`):
      - Gemini 4 Hydrogen / Gemini Helium: $1.50 in / $7.50 out / 0.05x cache ($0.075/1M)
      - Gemini 4 Neon:     $3.00 in / $15.00 out / 0.05x cache ($0.15/1M)
      - Gemini 4 Argon & Carbon:
          * Intro (through 2026-11-30 UTC): $2.00 in / $10.00 out / 0.05x cache ($0.10/1M)
          * Standard (2026-12-01+ UTC):     $4.00 in / $20.00 out / 0.05x cache ($0.20/1M)
    """
    low = (model_label or "").strip().lower()
    ref_ts = float(event_ts) if (event_ts is not None and event_ts > 0) else time.time()
    is_g4_standard = ref_ts >= _GEMINI_4_INTRO_CUTOFF_TS

    if not low:
        return (4.00, 20.00, 0.05) if is_g4_standard else (2.00, 10.00, 0.05)
    if any(
        k in low
        for k in (
            "local-metal",
            "local_metal",
            "body-coder",
            "voicefi-coder",
            "ollama",
            "mlx-community",
            ".gguf",
            ".safetensors",
            "metal/",
            "qwen",
            "gemma4",
            "gemma-4",
            "inferssd",
            "llama-3",
            "deepseek-coder",
        )
    ):
        return (0.0, 0.0, 0.0)
    if "hydrogen" in low or "helium" in low:
        return (1.50, 7.50, 0.05)
    if "neon" in low:
        return (3.00, 15.00, 0.05)
    if "argon" in low or "carbon" in low or "gemini-4" in low or "gemini 4" in low:
        return (4.00, 20.00, 0.05) if is_g4_standard else (2.00, 10.00, 0.05)
    if "gemini-2.5-pro" in low:
        return (1.25, 10.00, 0.10)
    if ("3.5" in low or "3-5" in low) and ("flash_lite" in low or "flash-lite" in low or "flash lite" in low):
        return (0.20, 0.80, 0.10)
    if "flash_lite" in low or "flash-lite" in low or "flash lite" in low:
        return (0.10, 0.40, 0.10)
    if "flash" in low:
        return (0.30, 2.50, 0.10)
    if "gemini" in low:
        return (2.00, 12.00, 0.10)
    if any(k in low for k in ("opus-4-5", "opus-4.5", "opus 4.5", "opus-4-6", "opus 4.6", "opus-5", "opus 5")):
        return (5.00, 25.00, 0.10)
    if "opus" in low:
        return (15.00, 75.00, 0.10)
    if "sonnet" in low:
        return (3.00, 15.00, 0.10)
    if "haiku" in low:
        if "4-5" in low or "4.5" in low or "4 5" in low:
            return (1.00, 5.00, 0.10)
        return (0.80, 4.00, 0.10)
    if "grok" in low:
        if "code" in low and "fast" in low:
            return (0.20, 1.50, 0.10)
        if "4" in low and "fast" in low:
            return (0.20, 0.50, 0.25)
        if "3" in low and "mini" in low:
            return (0.30, 0.50, 0.25)
        if "3" in low:
            return (3.00, 15.00, 0.25)
        return (2.00, 10.00, 0.25)
    if "gpt-5" in low and "pro" not in low:
        return (1.25, 10.00, 0.10)
    if "gpt" in low or "codex" in low or "o3" in low or "o1" in low:
        return (2.50, 10.00, 0.10)
    return (2.00, 10.00, 0.10)


def _lookup_model_rate(model_label: str, *, event_ts: float | None = None) -> float:
    """Resolve input USD per 1M tokens for a given model name."""
    return _lookup_model_pricing(model_label, event_ts=event_ts)[0]


def _is_local_runtime_model(model_label: str) -> bool:
    """Return True when `model_label` refers to a $0.00 local Metal/GGUF/MLX runtime model."""
    cleaned = (model_label or "").strip()
    if not cleaned:
        return False
    return _lookup_model_pricing(cleaned)[0] == 0.0


def _estimate_avoided_output_tokens(
    event_type: str,
    tokens_saved: int,
    *,
    action_mode: str = "",
) -> int:
    """
    Conservative avoided output + thinking token estimate ONLY for turn-eliminating events
    (grounded in the empirical 536-token median output+thinking per tool-call turn across 607
    real Antigravity turns). Pure input-slicing events (`ast_slice_gate`, `vascular_block`,
    `secret_redaction`, `hands_tactile`, `pretool_git_rewrite`) return `0`.
    """
    if tokens_saved <= 0:
        return 0
    ev = (event_type or "").strip().lower()
    mode = (action_mode or "").strip().lower()

    if ev == "local_metal_scout" and tokens_saved >= 1_500:
        return 536
    if ev == "eyes_foveal_dom" and tokens_saved >= 500:
        return 450
    if ev == "hands_ax_act" and tokens_saved >= 500:
        return 536
    if ev == "crash_triage_fusion":
        return 536
    if ev == "lossless_tail_bridge":
        return 350
    if ev == "command_reflex":
        if mode == "spinal_short_circuit":
            return 650
        if mode == "preinv_directive" and tokens_saved >= 3_500:
            return 450
        return 0
    return 0


def detect_active_session_id(
    payload: dict[str, Any] | None = None,
    bot_name: str | None = None,
) -> str:
    """Detect the real conversation/session ID without cross-bot transcript mtime hijacking."""
    if isinstance(payload, dict):
        cid = (
            payload.get("conversationId")
            or payload.get("conversation_id")
            or payload.get("session_id")
            or payload.get("sessionId")
        )
        if cid and str(cid).strip() and str(cid).strip() != "local":
            return str(cid).strip()

    for env_k in ("AGY_CONVERSATION_ID", "CLAUDE_SESSION_ID", "WBC_SESSION_ID", "CURSOR_TRACE_ID"):
        val = os.environ.get(env_k, "").strip()
        if val:
            return val

    if wbc_str_env("WBC_SHIELD_DB_PATH"):
        return "default-session"  # [direct-edit]

    resolved_bot = (
        BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
        if bot_name
        else detect_bot_name(payload)
    )
    if resolved_bot == "antigravity":
        brain_root = Path.home() / ".gemini" / "antigravity" / "brain"
        if brain_root.is_dir():
            try:
                best_mtime = -1.0
                best_id = ""
                for child in brain_root.iterdir():
                    if not child.is_dir() or child.name.startswith("."):
                        continue
                    t_file = child / ".system_generated" / "logs" / "transcript.jsonl"
                    if t_file.is_file():
                        mt = t_file.stat().st_mtime
                        if mt > best_mtime:
                            best_mtime = mt
                            best_id = child.name
                # Only attach if transcript was actively updated within the last 15 minutes (900s)
                if best_id and (time.time() - best_mtime) <= 900.0:
                    return best_id
            except Exception:  # noqa: BLE001, S110
                pass

    if resolved_bot == "cli":
        return "cli-standalone"
    return "default-session"


def _get_cached_home_paths() -> tuple[Path, str, Path]:
    raw_home = str(Path.home())
    cached = _HOME_PATH_CACHE.get(raw_home)
    if cached is not None:
        return cached
    h_res = Path(raw_home).resolve()
    h_norm = str(h_res).replace("\\", "/").lstrip("/")
    p_res = (h_res / "Projects").resolve()
    val = (h_res, h_norm, p_res)
    _HOME_PATH_CACHE[raw_home] = val
    return val


def _extract_model_from_transcript(t_file: Path) -> str | None:
    try:
        f_size = t_file.stat().st_size
        with t_file.open("rb") as fh:
            if f_size > 65536:
                fh.seek(f_size - 65536)
            tail_txt = fh.read().decode("utf-8", errors="replace")
        matches = _MODEL_SEL_RE.findall(tail_txt)
        if not matches and f_size > 65536:
            with t_file.open("rb") as fh_head:
                head_txt = fh_head.read(65536).decode("utf-8", errors="replace")
            matches = _MODEL_SEL_RE.findall(head_txt)
        if matches:
            detected = matches[-1].strip()
            if detected:
                return detected
    except OSError:
        return None
    return None


def _get_active_model_file_cache_path(raw_home: str) -> Path | None:
    if wbc_is_testing(include_pytest=True) or wbc_str_env("WBC_SHIELD_DB_PATH"):
        return None
    env_run = wbc_path_env("WBC_RUN_DIR")
    run_dir = env_run if env_run is not None else (Path(raw_home) / ".whole_body_compute" / "run")
    return run_dir / "active_model_cache.json"


def detect_active_model_and_rate(
    payload: dict[str, Any] | None = None,
    session_id: str | None = None,
) -> tuple[str, float]:
    """
    Auto-detect the active frontier model and its realistic $/1M input token rate.
    # [direct-edit]
    """
    if isinstance(payload, dict):
        m_exp = payload.get("model") or payload.get("model_name") or payload.get("modelName")
        if m_exp and str(m_exp).strip() and str(m_exp).strip().lower() not in ("inherit", "default"):
            m_str = str(m_exp).strip()
            return m_str, _lookup_model_rate(m_str)

    for env_k in ("WBC_ACTIVE_MODEL", "ANTHROPIC_MODEL", "OPENAI_MODEL", "GROK_MODEL"):
        val = os.environ.get(env_k, "").strip()
        if val:
            return val, _lookup_model_rate(val)

    raw_home = str(Path.home())
    cache_key = (session_id or "", raw_home)
    now_mono = time.monotonic()
    cached_mod = _ACTIVE_MODEL_TTL_CACHE.get(cache_key)
    if cached_mod is not None and (now_mono - cached_mod[0]) < 15.0:
        return cached_mod[1], cached_mod[2]

    brain_root = Path(raw_home) / ".gemini" / "antigravity" / "brain"

    # Fast-path 1: inspect ONLY the matching session's transcript first without scanning sibling directories
    if session_id:
        sess_transcript = brain_root / session_id / ".system_generated" / "logs" / "transcript.jsonl"
        if sess_transcript.is_file():
            detected = _extract_model_from_transcript(sess_transcript)
            if detected:
                rate = _lookup_model_rate(detected)
                _ACTIVE_MODEL_TTL_CACHE[cache_key] = (now_mono, detected, rate)
                return detected, rate

    skip_host_brain_scan = bool(
        (os.environ.get("PYTEST_CURRENT_TEST") or wbc_str_env("WBC_SHIELD_DB_PATH"))
        and not (session_id and (brain_root / session_id).is_dir())
    )
    if not skip_host_brain_scan and brain_root.is_dir():
        # Fast-path 2: cross-process 15-second JSON cache in $WBC_RUN_DIR/active_model_cache.json
        cache_file = _get_active_model_file_cache_path(raw_home)
        now_wall = time.time()
        if (
            cache_file is not None
            and not cache_file.is_symlink()
            and cache_file.is_file()
        ):
            try:
                rd_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(str(cache_file), rd_flags)
                try:
                    raw_bytes = os.read(fd, 8192)
                finally:
                    os.close(fd)
                cdata = json.loads(raw_bytes.decode("utf-8"))
                c_ts = float(cdata.get("ts") or 0.0)
                c_model = str(cdata.get("model") or "").strip()
                if c_model and 0.0 <= (now_wall - c_ts) < 15.0:
                    rate = _lookup_model_rate(c_model)
                    _ACTIVE_MODEL_TTL_CACHE[cache_key] = (now_mono, c_model, rate)
                    return c_model, rate
            except (OSError, ValueError, TypeError, UnicodeDecodeError):
                c_model = ""

        # Fallback: os.scandir(brain_root) top-8 directories by directory mtime
        try:
            dir_entries: list[tuple[float, Path]] = []
            with os.scandir(brain_root) as it:
                for entry in it:
                    if entry.name.startswith("."):
                        continue
                    try:
                        if not entry.is_dir():
                            continue
                        dir_entries.append((entry.stat().st_mtime, Path(entry.path)))
                    except OSError:
                        continue
            dir_entries.sort(key=lambda item: item[0], reverse=True)
            for _, cdir in dir_entries[:8]:
                t_file = cdir / ".system_generated" / "logs" / "transcript.jsonl"
                if not t_file.is_file():
                    continue
                detected = _extract_model_from_transcript(t_file)
                if detected:
                    rate = _lookup_model_rate(detected)
                    _ACTIVE_MODEL_TTL_CACHE[cache_key] = (now_mono, detected, rate)
                    if cache_file is not None:
                        tmp_cf: Path | None = None
                        try:
                            cache_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                            if not cache_file.parent.is_symlink() and not cache_file.is_symlink():
                                tmp_cf = cache_file.with_name(
                                    f".active_model_cache.{os.getpid()}.{time.time_ns()}.tmp"
                                )
                                wr_flags = (
                                    os.O_WRONLY
                                    | os.O_CREAT
                                    | os.O_EXCL
                                    | getattr(os, "O_NOFOLLOW", 0)
                                )
                                fd = os.open(str(tmp_cf), wr_flags, 0o600)
                                try:
                                    payload_bytes = json.dumps(
                                        {"ts": now_wall, "model": detected, "rate": rate}
                                    ).encode("utf-8")
                                    os.write(fd, payload_bytes)
                                finally:
                                    os.close(fd)
                                os.replace(str(tmp_cf), str(cache_file))
                        except OSError:
                            if tmp_cf is not None:
                                try:
                                    os.unlink(str(tmp_cf))
                                except OSError:
                                    pass
                    return detected, rate
        except OSError:
            dir_entries = []

    bot = detect_bot_name(payload)
    if bot == "claude-code":
        for claude_cfg in (Path.cwd() / ".claude" / "settings.json", Path.home() / ".claude" / "settings.json"):
            if claude_cfg.is_file():
                try:
                    cdata = json.loads(claude_cfg.read_text(encoding="utf-8"))
                    c_mod = cdata.get("model")
                    if c_mod and isinstance(c_mod, str):
                        return c_mod.strip(), _lookup_model_rate(c_mod)
                except Exception:  # noqa: BLE001, S110
                    pass
        return "Claude Sonnet", 3.00

    if bot == "antigravity":
        return "Gemini 4 Carbon", _lookup_model_rate("Gemini 4 Carbon")

    return "Claude Sonnet 4.5", 3.00
