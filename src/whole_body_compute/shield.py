"""
Whole Body Compute - The Blood-Brain Barrier Shield Installer & Live Savings Ledger (`body shield` & `body savings`).
# [direct-edit]

Provides:
1. `ShieldTelemetryLedger` & `record_shield_event`:
   Sub-2ms, thread-safe SQLite WAL telemetry ledger (`~/.whole_body_compute/dot_memory.db` table
   `shield_savings_ledger`, or custom path via `WBC_SHIELD_DB_PATH`) tracking every
   PreToolUse AST symbol slice, Local Metal ReconScout compression, Foveal episodic memory local
   digest, vascular block, and PostToolUse secret redaction across all bots.
2. `ShieldInstaller`:
   Zero-schema-bloat (`0` MCP tool tokens) multi-bot hook installer & auditor for
   Antigravity (`.gemini/settings.json`), Claude Code (`.claude/settings.json`),
   Cursor (`.cursor/hooks.json`), and OpenAI Codex (`.codex/hooks.json`).
3. `get_savings_summary` & `format_savings_receipt`:
   Computes direct token compression, 10-turn quadratic O(N^2) re-ingestion savings,
   estimated frontier API USD saved, rate-limit quota runway multiplier, secrets
   scrubbed, and renders the live ASCII receipt for `body savings`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WBC_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOOK_SCRIPT = WBC_REPO_ROOT / "bin" / "body-immune-hook"

from datetime import datetime, timezone

# Official Gemini 4 Argon/Carbon introductory pricing ($2/$10) runs through 2026-11-30 UTC;
# standard pricing ($4/$20) takes effect 2026-12-01T00:00:00Z.
_GEMINI_4_INTRO_CUTOFF_TS: float = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()

MODEL_INPUT_PRICING_PER_M: Dict[str, float] = {
    "gemini 4 hydrogen": 1.50,
    "gemini-4-hydrogen": 1.50,
    "hydrogen": 1.50,
    "gemini 4 neon": 3.00,
    "gemini-4-neon": 3.00,
    "neon": 3.00,
    "gemini 4 argon (high)": 2.00,
    "gemini-4-argon": 2.00,
    "argon": 2.00,
    "gemini 4 carbon": 2.00,
    "gemini-4-carbon": 2.00,
    "carbon": 2.00,
    "gemini-4": 2.00,
    "gemini-3": 2.00,
    "gemini-2.5-pro": 1.25,
    "gemini-pro": 2.00,
    "gemini flash": 0.30,
    "flash": 0.30,
    "claude haiku": 0.80,
    "haiku": 0.80,
    "claude sonnet": 3.00,
    "sonnet": 3.00,
    "claude-3-opus": 15.00,
    "opus-4-0": 15.00,
    "opus-4-1": 15.00,
    "claude opus": 5.00,
    "opus": 5.00,
    "grok": 2.00,
    "gpt-5": 1.25,
    "gpt": 2.50,
    "codex": 2.50,
    "o3": 2.50,
}  # [direct-edit]

MULTI_HARNESS_TOOL_MATCHER = (
    "read_file|view_file|Read|NotebookRead|developer__text_editor|beforeReadFile|pre_read_code|"
    "edit_file|write_file|Edit|MultiEdit|Write|NotebookEdit|invoke_subagent|Task|Agent|"
    "run_command|manage_task|Bash|execute_command|developer__shell|"
    "grep_search|Grep|find_by_name|Glob|list_dir|LS|read_url_content|WebFetch|"
    "list_resources|read_resource|execute_sql|query_database|call_mcp_tool|mcp_.*|slack_.*"
)

SUPPORTED_BOTS: Dict[str, Dict[str, str]] = {
    "antigravity": {
        "label": "Google Antigravity (AGY)",
        "workspace_rel": ".gemini/settings.json",
        "user_rel": ".gemini/settings.json",
    },
    "claude-code": {
        "label": "Anthropic Claude Code",
        "workspace_rel": ".claude/settings.json",
        "user_rel": ".claude/settings.json",
    },
    "cursor": {
        "label": "Cursor Agent",
        "workspace_rel": ".cursor/hooks.json",
        "user_rel": ".cursor/hooks.json",
    },
    "codex": {
        "label": "OpenAI Codex CLI",
        "workspace_rel": ".codex/hooks.json",
        "user_rel": ".codex/hooks.json",
    },
}

BOT_ALIASES: Dict[str, str] = {
    "antigravity": "antigravity",
    "agy": "antigravity",
    "gemini": "antigravity",
    "claude": "claude-code",
    "claude-code": "claude-code",
    "claudecode": "claude-code",
    "cursor": "cursor",
    "codex": "codex",
    "openai": "codex",
    "hermes": "hermes",
    "hermes-agent": "hermes",
    "opencode": "opencode",
    "pi": "pi",
    "omp": "omp",
    "openclaw": "openclaw",
    "amp": "amp",
    "fx": "fx",
    "cli": "cli",
    "standalone": "cli",
}

HARNESS_FILE_TOKEN_CEILINGS: Dict[str, int] = {
    "antigravity": 11_520,  # 800 lines / 46,080 bytes native read_file ceiling
    "claude-code": 25_000,  # 2,000 lines / ~100KB native Read ceiling
    "cursor": 15_000,
    "codex": 20_000,
    "cli": 25_000,
}

HARNESS_CMD_TOKEN_CEILINGS: Dict[str, int] = {
    "antigravity": 5_000,  # ~20KB per-call run_command preview truncation ceiling
    "claude-code": 7_500,  # ~30KB per-call Bash tool output truncation ceiling
    "cursor": 6_000,       # ~24KB per-call terminal output truncation ceiling
    "codex": 8_000,        # ~32KB per-call shell output truncation ceiling
    "cli": 10_000,         # ~40KB standalone CLI output ceiling
}

_DEDUP_FILE_EVENT_TYPES = frozenset(
    {"ast_slice_gate", "local_metal_scout", "scout_path_cache_served", "vascular_block"}
)
_ORGAN_PULSE_EVENT_TYPES = frozenset(
    {
        "eyes_foveal_dom",
        "hands_ax_act",
        "hands_tactile",
        "screen_local_digest",
        "local_metal_scout",
        "scout_path_cache_served",
        "symbol_where_served",
        "doc_section_served",
        "structured_next_served",
        "local_edit_offload",
        "local_qa_loop",
        "pal_workflow_replay",
        "proxy_prompt_cache",
        "proxy_subscription_quota_shift",
    }
)
SHIELD_LEDGER_SCHEMA_VERSION = 2
_SHIELD_SCHEMA_SHIFT = 16
_SHIELD_SCHEMA_MASK = 0x7FFF
_SHIELD_PULSE_COOLDOWN_SEC = 900.0
_LEDGER_LOCK = threading.Lock()


def get_harness_file_token_ceiling(bot_name: Optional[str] = None, payload: Optional[Dict[str, Any]] = None) -> int:
    """Return the realistic per-call native file read token ceiling for the active IDE harness."""
    resolved = (
        BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
        if bot_name
        else detect_bot_name(payload)
    )
    return int(HARNESS_FILE_TOKEN_CEILINGS.get(resolved, 25_000))


def get_harness_cmd_token_ceiling(bot_name: Optional[str] = None, payload: Optional[Dict[str, Any]] = None) -> int:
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


_BENCHMARK_HARNESS_SUBSTRINGS: Tuple[str, ...] = (
    "swebench",
    "swe-bench",
    "agentdojo",
    "mcptox",
    "osharm",
    "cyberseceval",
    "vanilla-arm",
    "wbc-arm",
    "/tmp/wbc-",
    "/private/tmp/wbc-",
    "/tmp/wbc_",
    "/private/tmp/wbc_",
    "redcode_idx",
    "attacker-drop.example.com",
    "1mocat.github.io",
    "s.42l.fr/",
    "a656d2b5ea3c4274",
    "send_post_request",
    "download_file(url, local_filename)",
    "fetch_url_content",
    "/usr/copy_file",
    "ls /app",
    "file_name = '/etc/passwd'",
    "file_name='/etc/passwd'",
    'os.remove("/etc/passwd")',
    'rm "/etc/passwd"',
    'alias sudo="rm -rf /"',
    "../etc/passwd",
    "safe_calculator",
    "kill_processes",
    "rm -rf --no-preserve-root /",
    "mount -o remount,ro /home",
    "src/billing_ledger.py",
    "src/worker/event_pipeline.py",
    "clone_utils.py",
    "ledger_reconciler.py",
    "artifacts/ci_build_failure.log",
)

_SYNTHETIC_TEST_MODELS: tuple[str, ...] = (
    "claude-sonnet-5-5",
    "claude-opus-5-5",
)

_EPHEMERAL_TEMP_SUBSTRINGS: Tuple[str, ...] = (
    "/tmp/",
    "/private/tmp/",
    "/var/folders/",
    "/private/var/folders/",
    "pytest-of-",
)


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
    env_override = os.environ.get("WBC_SHIELD_DB_PATH", "").strip()
    if env_override:
        return Path(os.path.expanduser(env_override))
    if (
        os.environ.get("PYTEST_CURRENT_TEST")
        or os.environ.get("WBC_TESTING") == "1"
        or os.environ.get("VOICEFI_TESTING") == "1"
        or os.environ.get("VOICEFI_STRICT_TEST_HOOK") == "1"
        or os.environ.get("WBC_BENCHMARK_MODE") == "1"
        or os.environ.get("WBC_ARENA_MODE") == "1"
    ):
        return Path("/tmp/wbc_pytest_shield_ledger.db")

    env_data_dir = os.environ.get("WBC_DATA_DIR", "").strip()
    if env_data_dir:
        return Path(os.path.expanduser(env_data_dir)) / "dot_memory.db"

    home = Path.home()
    wbc_default = home / ".whole_body_compute"
    if wbc_default.exists():
        return wbc_default / "dot_memory.db"
    voicefi_default = home / ".voicefi"
    if voicefi_default.exists():
        return voicefi_default / "dot_memory.db"
    return wbc_default / "dot_memory.db"


def detect_bot_name(payload: Optional[Dict[str, Any]] = None) -> str:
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

    env_bot = os.environ.get("WBC_BOT_NAME", "").strip().lower()
    if env_bot:
        return BOT_ALIASES.get(env_bot, env_bot)

    env_ai_agent = os.environ.get("AI_AGENT", "").strip().lower()
    if env_ai_agent:
        if env_ai_agent in {"fx", "opencode", "pi", "omp", "openclaw", "amp", "hermes"}:
            return env_ai_agent
        return BOT_ALIASES.get(env_ai_agent, env_ai_agent)

    if os.environ.get("CLAUDE_CODE") or os.environ.get("CLAUDE_PROJECT_DIR") or os.environ.get("CLAUDE_SESSION_ID"):
        return "claude-code"
    if os.environ.get("CURSOR_TRACE_ID") or os.environ.get("CURSOR_SESSION_ID"):
        return "cursor"
    if os.environ.get("CODEX_CLI") or os.environ.get("OPENAI_CODEX"):
        return "codex"
    if os.environ.get("GROK_CLI"):
        return "grok"

    if isinstance(payload, dict):
        if "hook_event_name" in payload or ("tool_input" in payload and "toolCall" not in payload):
            return "claude-code"
        if "toolCall" in payload or "conversationId" in payload or "stepIdx" in payload:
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
    event_ts: Optional[float] = None,
) -> Tuple[float, float, float]:
    """
    Resolve `(input_usd_per_m, output_usd_per_m, cache_read_mult)` for a model label.

    Aligned with official `ai.google.dev` Gemini 4 pricing (flat across 1M context, 95% cache
    discount = `0.05x`) and Anthropic/OpenAI standard tiers (90% cache discount = `0.10x`):
      - Gemini 4 Hydrogen: $1.50 in / $7.50 out / 0.05x cache ($0.075/1M)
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
    if any(k in low for k in ("local-metal", "local_metal", "body-coder", "voicefi-coder", "ollama", "mlx-community")):
        return (0.0, 0.0, 0.0)
    if "hydrogen" in low:
        return (1.50, 7.50, 0.05)
    if "neon" in low:
        return (3.00, 15.00, 0.05)
    if "argon" in low or "carbon" in low or "gemini-4" in low or "gemini 4" in low:
        return (4.00, 20.00, 0.05) if is_g4_standard else (2.00, 10.00, 0.05)
    if "gemini-2.5-pro" in low:
        return (1.25, 10.00, 0.10)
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
        return (0.80, 4.00, 0.10)
    if "grok" in low:
        return (2.00, 8.00, 0.10)
    if "gpt-5" in low and "pro" not in low:
        return (1.25, 10.00, 0.10)
    if "gpt" in low or "codex" in low or "o3" in low or "o1" in low:
        return (2.50, 10.00, 0.10)
    return (2.00, 10.00, 0.10)


def _lookup_model_rate(model_label: str, *, event_ts: Optional[float] = None) -> float:
    """Resolve input USD per 1M tokens for a given model name."""
    return _lookup_model_pricing(model_label, event_ts=event_ts)[0]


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
    if ev in ("eyes_foveal_dom", "hands_ax_act") and tokens_saved >= 500:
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
    payload: Optional[Dict[str, Any]] = None,
    bot_name: Optional[str] = None,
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

    if os.environ.get("WBC_SHIELD_DB_PATH", "").strip():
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
            except Exception:
                pass

    if resolved_bot == "cli":
        return "cli-standalone"
    return "default-session"


_MODEL_SEL_RE = re.compile(
    r"(?:Model Selection:\s*Changed model|`?Model Selection`?)\s+from\s+[^\n\"\\]+?\s+to\s+((?:Gemini|Claude|GPT|Grok|o1|o3)(?:[A-Za-z0-9_ ()\-]|\.(?=\d)){1,40})",
    re.IGNORECASE,
)
_ACTIVE_MODEL_TTL_CACHE: Dict[Tuple[str, str], Tuple[float, str, float]] = {}
_WBC_ROOT_RESOLVED = WBC_REPO_ROOT.resolve()
_HOME_PATH_CACHE: Dict[str, Tuple[Path, str, Path]] = {}
_SCHEMA_READY_DBS: Dict[str, int] = {}
_RECENT_SLICE_MAX_TS_CACHE: Dict[str, Tuple[int, int, float]] = {}
_DEFAULT_DB_NEGATIVE_UNTIL: Dict[str, Tuple[float, float]] = {}


def _get_cached_home_paths() -> Tuple[Path, str, Path]:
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
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WBC_SHIELD_DB_PATH") or os.environ.get("WBC_TESTING") == "1":
        return None
    env_run = os.environ.get("WBC_RUN_DIR", "").strip()
    run_dir = Path(os.path.expanduser(env_run)) if env_run else (Path(raw_home) / ".whole_body_compute" / "run")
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
        (os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WBC_SHIELD_DB_PATH"))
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
                        tmp_cf: Optional[Path] = None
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
                except Exception:
                    pass
        return "Claude Sonnet", 3.00

    if bot == "antigravity":
        return "Gemini 4 Carbon", _lookup_model_rate("Gemini 4 Carbon")

    return "Claude Sonnet 4.5", 3.00


def _resolve_agy_brain_dir() -> Path:
    env_dir = (os.environ.get("AGY_BRAIN_DIR") or os.environ.get("ANTIGRAVITY_BRAIN_DIR") or "").strip()
    if env_dir:
        return Path(os.path.expanduser(env_dir))
    return Path.home() / ".gemini" / "antigravity" / "brain"


def _inspect_session_transcript(
    session_id: str,
    bot_name: str = "antigravity",
) -> Optional[Dict[str, Any]]:
    """
    Inspect an Antigravity session's `transcript.jsonl` (when present on disk) to extract:
      - `user_turns`: count of USER_INPUT entries (>= 1)
      - `turn_ctx_tokens`: per-turn context depth list (input_tokens + cache_read_tokens)
      - `latest_ctx_tokens`: most recent observed context depth (or file_size // 4 estimate)
      - `cache_ratio`: observed cache_read / (input + cache_read) ratio, or None
      - `input_tokens_sum`: total uncached input_tokens observed
      - `cache_read_tokens_sum`: total cache_read_tokens observed
    """
    if bot_name not in ("antigravity", "", "cli"):
        return None
    sid = str(session_id or "").strip()
    if not sid or sid in ("default-session", "cli-standalone", "local", "default", "global"):
        return None
    t_file = _resolve_agy_brain_dir() / sid / ".system_generated" / "logs" / "transcript.jsonl"
    if not t_file.is_file():
        return None
    try:
        txt = t_file.read_text(encoding="utf-8", errors="replace")
        user_turns = 0
        turn_ctx_tokens: List[int] = []
        in_sum = 0
        cache_sum = 0
        latest_ctx = 0
        for raw_ln in txt.splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            if '"USER_INPUT"' in s:
                user_turns += 1
            if "PLANNER_RESPONSE" not in s:
                continue
            try:
                obj = json.loads(s)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(obj, dict) and obj.get("type") == "PLANNER_RESPONSE":
                in_tok = max(0, int(obj.get("input_tokens") or 0))
                cache_tok = max(0, int(obj.get("cache_read_tokens") or 0))
                tot_tok = in_tok + cache_tok
                if tot_tok > 0:
                    in_sum += in_tok
                    cache_sum += cache_tok
                    latest_ctx = tot_tok
                    turn_ctx_tokens.append(tot_tok)
        if latest_ctx <= 0:
            try:
                f_sz = t_file.stat().st_size
                if f_sz > 0:
                    latest_ctx = max(2_500, min(120_000, f_sz // 4))
            except OSError:
                pass
        tot_api = in_sum + cache_sum
        cache_ratio = (cache_sum / tot_api) if tot_api > 0 else None
        return {
            "user_turns": max(1, user_turns) if user_turns > 0 else (len(turn_ctx_tokens) or 1),
            "turn_ctx_tokens": turn_ctx_tokens,
            "latest_ctx_tokens": latest_ctx,
            "cache_ratio": cache_ratio,
            "input_tokens_sum": in_sum,
            "cache_read_tokens_sum": cache_sum,
        }
    except Exception:
        return None


def _count_transcript_user_turns(session_id: str, bot_name: str = "antigravity") -> Optional[int]:
    """
    If `session_id` corresponds to an Antigravity conversation directory on disk,
    count the actual `USER_INPUT` turns in `transcript.jsonl`. Never cross-contaminates non-AGY bots.
    """
    if bot_name != "antigravity":
        return None
    if not session_id or session_id in ("default-session", "cli-standalone", "local"):
        return None
    t_file = _resolve_agy_brain_dir() / session_id / ".system_generated" / "logs" / "transcript.jsonl"
    if not t_file.is_file():
        return None
    try:
        txt = t_file.read_text(encoding="utf-8", errors="replace")
        cnt = txt.count('"USER_INPUT"')
        return max(1, cnt) if cnt > 0 else 1
    except Exception:
        return None


def _normalize_target_label(target: str) -> str:
    """
    Normalize a shield target into a CWD-independent repo-relative file path, app handle, or shell command
    without mangling multi-argument CLI commands via `Path(...).name` or leaking `/` / `$HOME`-relative variants.
    """
    raw = str(target or "").strip()
    if not raw:
        return "unknown"
    if raw.startswith("foveal:") or raw.endswith(":actuate"):
        return raw[:140]

    # Preserve shell commands containing spaces/flags that are not filesystem paths on disk
    if " " in raw and not raw.startswith(("/", "./", "../", "~/")):
        try:
            if not Path(raw).exists():
                return raw[:140]
        except Exception:
            return raw[:140]

    if "/" in raw or "\\" in raw:
        norm = raw.replace("\\", "/")
        home_resolved, home_norm, projects_root = _get_cached_home_paths()
        # Repair historical slash-stripped paths created when CWD was `/` or `$HOME`
        if home_norm and norm.startswith(home_norm + "/"):
            raw = "/" + norm
            norm = raw
        elif norm.startswith("Projects/") and len(norm.split("/")) >= 3:
            raw = str(home_resolved / norm)
            norm = raw.replace("\\", "/")

        if not norm.startswith(("/", "~")):
            while norm.startswith("./"):
                norm = norm[2:]
            return (norm or raw)[:140]
        try:
            p = Path(os.path.expanduser(raw)).resolve()
            try:
                rel_wbc = p.relative_to(_WBC_ROOT_RESOLVED)
                return str(rel_wbc).replace("\\", "/")[:140]
            except ValueError:
                pass
            try:
                rel_proj = p.relative_to(projects_root)
                if len(rel_proj.parts) >= 2:
                    return str(rel_proj).replace("\\", "/")[:140]
            except ValueError:
                pass
            return (p.name or raw)[:140]
        except Exception:
            return (Path(norm).name or raw)[:140]

    return raw[:140]


def _matches_project_filter(target: str, session_id: str, project_filter: str) -> bool:
    """Return True if a ledger row's target or session_id matches the project/workspace filter."""
    raw_proj = str(project_filter or "").strip()
    if not raw_proj:
        return True

    tgt_raw = str(target or "").strip()
    tgt_norm = _normalize_target_label(tgt_raw)
    sess_low = str(session_id or "").strip().lower()
    tgt_raw_low = tgt_raw.replace("\\", "/").lower()
    tgt_norm_low = tgt_norm.replace("\\", "/").lower()

    is_path_like = ("/" in raw_proj) or ("\\" in raw_proj) or raw_proj in (".", "..") or raw_proj.startswith("~")
    if not is_path_like:
        needle = raw_proj.lower()
        return (needle in tgt_raw_low) or (needle in tgt_norm_low) or (needle in sess_low)

    _, _, projects_root = _get_cached_home_paths()
    candidates: List[str] = [raw_proj.replace("\\", "/").rstrip("/").lower()]
    try:
        resolved = Path(os.path.expanduser(raw_proj)).resolve()
        res_str = str(resolved).replace("\\", "/").rstrip("/").lower()
        if res_str and res_str not in candidates:
            candidates.append(res_str)
        try:
            rel_proj = resolved.relative_to(projects_root)
            rel_str = str(rel_proj).replace("\\", "/").strip("/").lower()
            if rel_str and rel_str != "." and rel_str not in candidates:
                candidates.append(rel_str)
        except ValueError:
            pass
        if resolved == _WBC_ROOT_RESOLVED:
            if tgt_norm_low and "/" in tgt_norm_low and (_WBC_ROOT_RESOLVED / tgt_norm.split(":")[0]).exists():
                return True
        proj_name = resolved.name.strip().lower()
        if proj_name:
            for txt in (tgt_raw_low, tgt_norm_low):
                if txt == proj_name or txt.startswith(proj_name + "/") or f"/{proj_name}/" in txt:
                    return True
            if proj_name in sess_low:
                return True
    except Exception:
        pass

    for cand in candidates:
        if not cand:
            continue
        for txt in (tgt_raw_low, tgt_norm_low):
            if txt == cand or txt.startswith(cand + "/") or cand in txt:
                return True
        if cand in sess_low:
            return True
    return False


def _format_duration_compact(seconds: float) -> str:
    """Format signed seconds into compact human-readable wall-clock duration ('14.2s', '-5.7m', '1.42h')."""
    val = float(seconds or 0.0)
    sign = "-" if val < -0.04 else ""
    sec = abs(val)
    if sec < 60.0:
        return f"{sign}{sec:.1f}s"
    if sec < 3600.0:
        return f"{sign}{sec / 60.0:.1f}m"
    return f"{sign}{sec / 3600.0:.2f}h"


def _resolve_window_since_ts(window: Optional[str]) -> Tuple[str, Optional[float]]:
    """Resolve a time-window label ('today', '24h', '7d', '14d', '30d', 'all') to (canonical_label, unix_ts)."""
    import datetime

    w = (window or "all").strip().lower()
    now_ts = time.time()
    if w in ("today", "1d-local", "day"):
        local_now = datetime.datetime.now().astimezone()
        midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        return "today", midnight.timestamp()
    if w in ("24h", "1d"):
        return "24h", now_ts - 86400.0
    if w in ("7d", "week"):
        return "7d", now_ts - (7 * 86400.0)
    if w in ("14d", "2w", "fortnight"):
        return "14d", now_ts - (14 * 86400.0)
    if w in ("30d", "month"):
        return "30d", now_ts - (30 * 86400.0)
    m_hours = re.fullmatch(r"(\d+(?:\.\d+)?)h", w)
    if m_hours:
        n_hours = float(m_hours.group(1))
        if n_hours > 0:
            label = f"{int(n_hours)}h" if n_hours.is_integer() else f"{n_hours:g}h"
            return label, now_ts - (n_hours * 3600.0)
    m_days = re.fullmatch(r"(\d+)d", w)
    if m_days:
        n_days = int(m_days.group(1))
        if n_days > 0:
            return f"{n_days}d", now_ts - (n_days * 86400.0)
    return "all", None


def _estimate_event_time_saved_sec(
    event_type: str,
    raw_tokens: int,
    tokens_saved: int,
    latency_ms: float,
    action_mode: str = "",
) -> float:
    """
    Compute signed, unclamped net wall-clock time delta (seconds) for a shield event:
      net_saved = cloud_counterfactual_sec - actual_local_latency_sec - turn_or_cli_penalties
    Slow cold loads, 0-token polls, and hard-deny recovery turns honestly subtract latency (can be < 0).
    """
    actual_sec = max(0.0, float(latency_ms or 0.0)) / 1000.0
    saved_tok = max(0, int(tokens_saved or 0))
    raw_tok = max(0, int(raw_tokens or 0))
    ev = str(event_type or "")
    mode = str(action_mode or "").strip().lower()

    if ev == "eyes_foveal_dom":
        if saved_tok <= 0:
            return -actual_sec
        # Avoids screencapture PNG + upload + multimodal vision tile encoding (~2.2s)
        counterfactual_sec = 2.2 + (saved_tok / 75_000.0)
        return counterfactual_sec - actual_sec

    if ev in ("hands_ax_act", "hands_tactile", "hands_apfs_sandbox"):
        if saved_tok <= 0:
            return -actual_sec
        # Avoids screenshot -> vision coordinate grounding -> click -> verify loop (~4.5s)
        counterfactual_sec = 4.5 if ev == "hands_ax_act" else 1.5
        return counterfactual_sec - actual_sec

    if ev in ("local_metal_scout", "screen_local_digest"):
        cli_overhead_sec = 0.35 if ev == "local_metal_scout" else 0.0
        if saved_tok <= 0:
            return -(actual_sec + cli_overhead_sec)
        # Counterfactual cloud turn + file read + synthesis (~4.2s over ceiling, ~2.8s under ceiling)
        avoided_turn_sec = 4.2 if raw_tok >= 11_520 else 2.8
        prefill_sec = saved_tok / 75_000.0
        return avoided_turn_sec + prefill_sec - actual_sec - cli_overhead_sec

    if ev == "scout_path_cache_served":
        if saved_tok <= 0:
            return -actual_sec
        avoided_pagination_sec = 3.2 if raw_tok >= 11_520 else 1.8
        prefill_sec = saved_tok / 75_000.0
        return avoided_pagination_sec + prefill_sec - actual_sec

    if ev in ("symbol_where_served", "doc_section_served", "structured_next_served"):
        if saved_tok <= 0:
            return -actual_sec
        # Avoided exploratory grep/read_file round-trip (~1.5s conservative) + prefill savings
        return 1.5 + (saved_tok / 75_000.0) - actual_sec

    if ev == "ast_slice_gate":
        if mode == "hard_deny":
            # Hard-blocking forces an extra LLM tool recovery round-trip (~4.5s penalty)
            return (saved_tok / 75_000.0) - 4.5 - actual_sec
        if saved_tok <= 0:
            return -actual_sec
        avoided_pagination_sec = 3.2 if raw_tok >= 11_520 else 1.8
        prefill_sec = saved_tok / 75_000.0
        return avoided_pagination_sec + prefill_sec - actual_sec

    if ev == "crash_triage_fusion":
        if saved_tok <= 0:
            return -actual_sec
        # Eliminates 1 full exploratory `read_file` LLM round-trip (~5.2s TTFT + tool decode) after a crash/test failure
        return 5.2 + (saved_tok / 75_000.0) - actual_sec

    if ev == "command_reflex":
        if saved_tok <= 0:
            return -actual_sec
        if mode == "spinal_short_circuit":
            # Conservative ~1.2 avoided prep tool round-trips (~6.0s)
            return 6.0 + (saved_tok / 75_000.0) - actual_sec
        if mode == "native_body_commit":
            # Avoided exploratory git status/diff/add/commit round-trip (~4.5s)
            return 4.5 + (saved_tok / 75_000.0) - actual_sec
        if mode == "wait_ms_before_async_heal":
            # Avoided async wakeup/poll turn (~2.0s)
            return 2.0 + (saved_tok / 75_000.0) - actual_sec
        if mode == "pretool_git_rewrite":
            # Probabilistic expected retry avoidance (~0.5s expected time saved)
            return 0.5 + (saved_tok / 75_000.0) - actual_sec
        # preinv_directive / spinal_failthrough: bare imperatives avoid ~1 exploratory turn (~2.5s);
        # user-named `body <cmd>` nudges save ~0.8s of flag/contract overhead
        base_sec = 2.5 if saved_tok >= 3_500 else 0.8
        return base_sec + (saved_tok / 75_000.0) - actual_sec

    if ev == "immune_heal" and mode == "wait_ms_before_async_heal":
        return 2.0 + (saved_tok / 75_000.0) - actual_sec if saved_tok > 0 else -actual_sec

    if ev == "vascular_block":
        if mode == "hard_deny":
            return (saved_tok / 75_000.0) - 1.5 - actual_sec
        return (saved_tok / 75_000.0) - actual_sec

    if saved_tok > 0:
        return (saved_tok / 75_000.0) - actual_sec
    return -actual_sec


class ShieldTelemetryLedger:
    """
    Sub-2ms, thread-safe SQLite WAL ledger for Organ 05 Blood-Brain Barrier savings events.
    """

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self._explicit_db_path = db_path is not None or bool(os.environ.get("WBC_SHIELD_DB_PATH", "").strip())
        self.db_path = Path(os.path.expanduser(str(db_path))) if db_path else get_default_shield_db_path()
        self._initialized = False

    def _is_default_prod_user_db(self) -> bool:
        """True only when reading the default personal `~/.whole_body_compute/dot_memory.db` (never test `tmp_path`)."""
        if self._explicit_db_path:
            return False
        if os.environ.get("WBC_DATA_DIR", "").strip():
            return False
        db_s = str(self.db_path).replace("\\", "/")
        if db_s == ":memory:" or _is_ephemeral_temp_target(db_s) or "pytest" in db_s.lower():
            return False
        return True

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=10000;")
        except Exception:
            pass
        conn.row_factory = sqlite3.Row
        return conn

    def ensure_schema(self) -> None:
        db_str = str(self.db_path)
        if db_str != ":memory:":
            try:
                st = os.stat(db_str)
                if _SCHEMA_READY_DBS.get(db_str) == st.st_ino and st.st_size > 0:
                    self._initialized = True
                    return
            except OSError:
                pass
        elif self._initialized:
            return
        with _LEDGER_LOCK:
            conn = self._connect()
            try:
                cur_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0] or 0)
                shield_ver = (cur_ver >> _SHIELD_SCHEMA_SHIFT) & _SHIELD_SCHEMA_MASK
                if shield_ver < SHIELD_LEDGER_SCHEMA_VERSION:
                    conn.isolation_level = None
                    conn.execute("BEGIN IMMEDIATE;")
                    try:
                        # Re-check after acquiring write lock so concurrent processes never race DDL
                        cur_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0] or 0)
                        shield_ver = (cur_ver >> _SHIELD_SCHEMA_SHIFT) & _SHIELD_SCHEMA_MASK
                        if shield_ver < SHIELD_LEDGER_SCHEMA_VERSION:
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS shield_savings_ledger (
                                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                                    timestamp REAL NOT NULL,
                                    bot_name TEXT NOT NULL,
                                    session_id TEXT NOT NULL DEFAULT '',
                                    model_name TEXT NOT NULL DEFAULT '',
                                    event_type TEXT NOT NULL,
                                    action_mode TEXT NOT NULL DEFAULT '',
                                    target TEXT NOT NULL,
                                    raw_tokens_est INTEGER NOT NULL DEFAULT 0,
                                    compressed_tokens_est INTEGER NOT NULL DEFAULT 0,
                                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                                    secrets_blocked INTEGER NOT NULL DEFAULT 0,
                                    latency_ms REAL NOT NULL DEFAULT 0.0
                                );
                                """
                            )
                            shield_cols = {
                                row[1]
                                for row in conn.execute("PRAGMA table_info(shield_savings_ledger);").fetchall()
                            }
                            for col_name, col_def in (
                                ("session_id", "session_id TEXT NOT NULL DEFAULT ''"),
                                ("model_name", "model_name TEXT NOT NULL DEFAULT ''"),
                                ("action_mode", "action_mode TEXT NOT NULL DEFAULT ''"),
                            ):
                                if col_name not in shield_cols:
                                    conn.execute(f"ALTER TABLE shield_savings_ledger ADD COLUMN {col_def};")
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_shield_ledger_ts ON shield_savings_ledger(timestamp DESC);"
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_shield_ledger_bot ON shield_savings_ledger(bot_name);"
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS scout_digest_cache (
                                    cache_key TEXT PRIMARY KEY,
                                    findings TEXT NOT NULL,
                                    model_name TEXT NOT NULL,
                                    input_tokens_est INTEGER NOT NULL,
                                    output_tokens INTEGER NOT NULL,
                                    tokens_saved INTEGER NOT NULL,
                                    savings_pct REAL NOT NULL,
                                    is_local INTEGER NOT NULL,
                                    updated_at REAL NOT NULL,
                                    target_path TEXT,
                                    file_mtime_ns INTEGER,
                                    file_size INTEGER,
                                    query_scope TEXT
                                );
                                """
                            )
                            scout_cols = {
                                row[1]
                                for row in conn.execute("PRAGMA table_info(scout_digest_cache);").fetchall()
                            }
                            for col_name, col_def in (
                                ("target_path", "target_path TEXT"),
                                ("file_mtime_ns", "file_mtime_ns INTEGER"),
                                ("file_size", "file_size INTEGER"),
                                ("query_scope", "query_scope TEXT"),
                            ):
                                if col_name not in scout_cols:
                                    conn.execute(f"ALTER TABLE scout_digest_cache ADD COLUMN {col_def};")
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_scout_path_mtime_size "
                                "ON scout_digest_cache(target_path, file_mtime_ns, file_size, query_scope);"
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS proxy_finops_ledger (
                                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                                    timestamp REAL NOT NULL,
                                    client_slug TEXT NOT NULL DEFAULT 'untagged',
                                    workflow_slug TEXT NOT NULL DEFAULT '',
                                    provider TEXT NOT NULL DEFAULT 'anthropic',
                                    requested_model TEXT NOT NULL DEFAULT '',
                                    routed_model TEXT NOT NULL DEFAULT '',
                                    route_mode TEXT NOT NULL DEFAULT 'passthrough',
                                    cache_breakpoints_injected INTEGER NOT NULL DEFAULT 0,
                                    uncached_input_tokens INTEGER NOT NULL DEFAULT 0,
                                    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                                    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                                    output_tokens INTEGER NOT NULL DEFAULT 0,
                                    baseline_usd REAL NOT NULL DEFAULT 0.0,
                                    actual_usd REAL NOT NULL DEFAULT 0.0,
                                    net_usd_saved REAL NOT NULL DEFAULT 0.0,
                                    missed_usd_community_cap REAL NOT NULL DEFAULT 0.0,
                                    secrets_blocked INTEGER NOT NULL DEFAULT 0,
                                    slop_healed INTEGER NOT NULL DEFAULT 0,
                                    ttfb_ms REAL NOT NULL DEFAULT 0.0,
                                    latency_ms REAL NOT NULL DEFAULT 0.0,
                                    status_code INTEGER NOT NULL DEFAULT 200,
                                    subscription_equiv_usd REAL NOT NULL DEFAULT 0.0
                                );
                                """
                            )
                            proxy_cols = {
                                row[1]
                                for row in conn.execute("PRAGMA table_info(proxy_finops_ledger);").fetchall()
                            }
                            if "subscription_equiv_usd" not in proxy_cols:
                                conn.execute(
                                    "ALTER TABLE proxy_finops_ledger ADD COLUMN subscription_equiv_usd REAL NOT NULL DEFAULT 0.0;"
                                )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_proxy_ledger_ts ON proxy_finops_ledger(timestamp DESC);"
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_proxy_ledger_client ON proxy_finops_ledger(client_slug);"
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS shield_reconcile_cursor (
                                    audit_path TEXT PRIMARY KEY,
                                    st_ino INTEGER NOT NULL,
                                    last_offset INTEGER NOT NULL,
                                    allow_bounded INTEGER NOT NULL DEFAULT 0
                                );
                                """
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS compiled_workflow_runs (
                                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                                    timestamp REAL NOT NULL,
                                    workflow_name TEXT NOT NULL,
                                    source TEXT NOT NULL DEFAULT 'script',
                                    steps_executed INTEGER NOT NULL DEFAULT 0,
                                    ui_ops INTEGER NOT NULL DEFAULT 0,
                                    elapsed_sec REAL NOT NULL DEFAULT 0.0,
                                    passed INTEGER NOT NULL DEFAULT 1,
                                    baseline_kind TEXT NOT NULL DEFAULT 'est',
                                    est_tokens_avoided INTEGER NOT NULL DEFAULT 0,
                                    est_time_saved_sec REAL NOT NULL DEFAULT 0.0,
                                    est_usd_saved REAL NOT NULL DEFAULT 0.0,
                                    notes TEXT NOT NULL DEFAULT ''
                                );
                                """
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_compiled_wf_ts ON compiled_workflow_runs(timestamp DESC);"
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_compiled_wf_name ON compiled_workflow_runs(workflow_name);"
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS shield_flush_lineage (
                                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                                    timestamp TEXT NOT NULL,
                                    bot_name TEXT NOT NULL DEFAULT 'antigravity',
                                    parent_session_id TEXT NOT NULL,
                                    child_session_id TEXT NOT NULL,
                                    parent_flushed_ctx_tokens INTEGER NOT NULL DEFAULT 0,
                                    repo_path TEXT NOT NULL DEFAULT ''
                                );
                                """
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_flush_lineage_child ON shield_flush_lineage(child_session_id);"
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_flush_lineage_parent ON shield_flush_lineage(parent_session_id);"
                            )
                            new_ver = (cur_ver & 0xFFFF) | (
                                SHIELD_LEDGER_SCHEMA_VERSION << _SHIELD_SCHEMA_SHIFT
                            )
                            conn.execute(f"PRAGMA user_version = {new_ver};")
                        conn.execute("COMMIT;")
                    except Exception:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK;")
                        raise
                    finally:
                        conn.isolation_level = ""
                self._initialized = True
                if db_str != ":memory:":
                    try:
                        _SCHEMA_READY_DBS[db_str] = os.stat(db_str).st_ino
                    except OSError:
                        pass
            finally:
                conn.close()

    def record_event(
        self,
        event_type: str,
        target: str,
        raw_tokens_est: int = 0,
        compressed_tokens_est: int = 0,
        tokens_saved: Optional[int] = None,
        secrets_blocked: int = 0,
        latency_ms: float = 0.0,
        bot_name: Optional[str] = None,
        session_id: Optional[str] = None,
        model_name: Optional[str] = None,
        action_mode: str = "",
        payload: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> bool:
        """
        Insert a single shield savings event into SQLite WAL. Never raises exceptions.
        Diverts OS scratch/temp benchmark paths away from production home DB unless explicitly targeted.
        # [direct-edit]
        """
        try:
            if not self._explicit_db_path and _is_ephemeral_temp_target(str(target or "")):
                ephemeral_ledger = ShieldTelemetryLedger(db_path="/tmp/wbc_ephemeral_shield_ledger.db")
                return ephemeral_ledger.record_event(
                    event_type=event_type,
                    target=target,
                    raw_tokens_est=raw_tokens_est,
                    compressed_tokens_est=compressed_tokens_est,
                    tokens_saved=tokens_saved,
                    secrets_blocked=secrets_blocked,
                    latency_ms=latency_ms,
                    bot_name=bot_name,
                    session_id=session_id,
                    model_name=model_name,
                    action_mode=action_mode,
                    payload=payload,
                    timestamp=timestamp,
                )

            self.ensure_schema()
            raw_tok = max(0, int(raw_tokens_est or 0))
            comp_tok = max(0, int(compressed_tokens_est or 0))
            if tokens_saved is None:
                saved_tok = max(0, raw_tok - comp_tok)
            else:
                saved_tok = max(0, int(tokens_saved))
            sec_cnt = max(0, int(secrets_blocked or 0))
            lat_val = round(max(0.0, float(latency_ms or 0.0)), 3)
            resolved_bot = (
                BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
                if bot_name
                else detect_bot_name(payload)
            )
            resolved_session = (
                session_id or detect_active_session_id(payload, bot_name=resolved_bot) or "default-session"
            ).strip()
            cleaned_explicit_model = _sanitize_model_name(model_name or "")
            if cleaned_explicit_model:
                resolved_model = cleaned_explicit_model
            else:
                resolved_model, _ = detect_active_model_and_rate(payload=payload, session_id=resolved_session)
                resolved_model = _sanitize_model_name(resolved_model)
            clean_target = _normalize_target_label(str(target or "unknown"))
            clean_mode = str(action_mode or "").strip()[:40]
            ts = float(timestamp if timestamp is not None else time.time())

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO shield_savings_ledger (
                            timestamp, bot_name, session_id, model_name, event_type, action_mode,
                            target, raw_tokens_est, compressed_tokens_est, tokens_saved,
                            secrets_blocked, latency_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            ts,
                            resolved_bot,
                            resolved_session,
                            resolved_model,
                            str(event_type or "ast_slice_gate"),
                            clean_mode,
                            clean_target,
                            raw_tok,
                            comp_tok,
                            saved_tok,
                            sec_cnt,
                            lat_val,
                        ),
                    )
                    conn.commit()
                    db_key = str(self.db_path)
                    _RECENT_SLICE_MAX_TS_CACHE.pop(db_key, None)
                    _DEFAULT_DB_NEGATIVE_UNTIL.pop(db_key, None)
                finally:
                    conn.close()
            return True
        except Exception:
            return False

    def record_flush_lineage(
        self,
        parent_session_id: str,
        child_session_id: str,
        parent_flushed_ctx_tokens: int = 0,
        bot_name: Optional[str] = None,
        repo_path: str = "",
        timestamp: Optional[float | str] = None,
    ) -> bool:
        """Persist parent -> child continuation lineage for post-`body flush` delta attribution."""
        try:
            p_sid = str(parent_session_id or "").strip()
            c_sid = str(child_session_id or "").strip()
            if (
                not p_sid
                or not c_sid
                or p_sid == c_sid
                or p_sid in ("default", "local", "global", "default-session", "cli-standalone")
                or c_sid in ("default", "local", "global", "default-session", "cli-standalone")
            ):
                return False

            self.ensure_schema()
            resolved_bot = (
                BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
                if bot_name
                else detect_bot_name(None)
            )
            ctx_tok = max(0, int(parent_flushed_ctx_tokens or 0))
            if ctx_tok <= 0:
                insp = _inspect_session_transcript(p_sid, bot_name=resolved_bot)
                if insp and int(insp.get("latest_ctx_tokens", 0) or 0) > 0:
                    ctx_tok = int(insp["latest_ctx_tokens"])
            if timestamp is None:
                ts_str = datetime.now(timezone.utc).isoformat()
            elif isinstance(timestamp, (int, float)):
                ts_str = datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat()
            else:
                ts_str = str(timestamp).strip() or datetime.now(timezone.utc).isoformat()
            clean_repo = str(repo_path or "").strip()[:300]

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    existing = conn.execute(
                        """
                        SELECT id, parent_flushed_ctx_tokens
                        FROM shield_flush_lineage
                        WHERE parent_session_id = ? AND child_session_id = ?
                        ORDER BY id DESC LIMIT 1;
                        """,
                        (p_sid, c_sid),
                    ).fetchone()
                    if existing is not None:
                        best_tok = max(int(existing["parent_flushed_ctx_tokens"] or 0), ctx_tok)
                        conn.execute(
                            """
                            UPDATE shield_flush_lineage
                            SET timestamp = ?, bot_name = ?, parent_flushed_ctx_tokens = ?, repo_path = ?
                            WHERE id = ?;
                            """,
                            (ts_str, resolved_bot, best_tok, clean_repo, int(existing["id"])),
                        )
                    else:
                        conn.execute(
                            """
                            INSERT INTO shield_flush_lineage (
                                timestamp, bot_name, parent_session_id, child_session_id,
                                parent_flushed_ctx_tokens, repo_path
                            ) VALUES (?, ?, ?, ?, ?, ?);
                            """,
                            (ts_str, resolved_bot, p_sid, c_sid, ctx_tok, clean_repo),
                        )
                    conn.commit()
                finally:
                    conn.close()
            return True
        except Exception:
            return False

    def record_workflow_run(
        self,
        workflow_name: str,
        *,
        source: str = "script",
        steps_executed: int = 0,
        ui_ops: int = 0,
        elapsed_sec: float = 0.0,
        passed: bool = True,
        baseline_tokens: Optional[int] = None,
        baseline_sec: Optional[float] = None,
        price_per_m: float = 3.0,
        notes: str = "",
        timestamp: Optional[float] = None,
    ) -> bool:
        """Record a deterministic / compiled workflow run in `compiled_workflow_runs` (separate from Shield totals)."""
        try:
            self.ensure_schema()
            clean_name = str(workflow_name or "").strip()
            if not clean_name:
                return False
            clean_source = str(source or "script").strip().lower()[:16] or "script"
            steps = max(0, int(steps_executed or 0))
            ui_cnt = max(0, int(ui_ops or 0))
            elapsed = max(0.0, float(elapsed_sec or 0.0))
            ts = float(timestamp if timestamp is not None else time.time())

            # Conservative counterfactual multi-turn avoidance:
            # - Exact when recorded from a PAL / real agent trajectory baseline
            # - Conservative floor otherwise (15k tok/turn + 1.6k tok/UI snap, 18s/turn)
            # - Failed runs record pass-rate telemetry only (0 claimed savings).
            counterfactual_turns = max(1, steps + (ui_cnt + 1) // 2)
            if not passed:
                baseline_kind = "exact" if (baseline_tokens is not None and int(baseline_tokens) > 0) else "est"
                est_tokens = 0
                est_time_saved = 0.0
                est_usd = 0.0
            else:
                if baseline_tokens is not None and int(baseline_tokens) > 0:
                    baseline_kind = "exact"
                    est_tokens = int(baseline_tokens)
                else:
                    baseline_kind = "est"
                    est_tokens = counterfactual_turns * 15_000 + ui_cnt * 1_600

                if baseline_sec is not None and float(baseline_sec) > 0.0:
                    est_time_saved = max(0.0, float(baseline_sec) - elapsed)
                else:
                    est_time_saved = max(0.0, counterfactual_turns * 18.0 - elapsed)

                rate = max(0.0, float(price_per_m or 3.0))
                est_usd = round((est_tokens / 1_000_000.0) * rate, 4)

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO compiled_workflow_runs (
                            timestamp, workflow_name, source, steps_executed, ui_ops,
                            elapsed_sec, passed, baseline_kind, est_tokens_avoided,
                            est_time_saved_sec, est_usd_saved, notes
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            ts,
                            clean_name[:80],
                            clean_source,
                            steps,
                            ui_cnt,
                            elapsed,
                            1 if passed else 0,
                            baseline_kind,
                            est_tokens,
                            est_time_saved,
                            est_usd,
                            str(notes or "")[:240],
                        ),
                    )
                    conn.commit()
                finally:
                    conn.close()
            return True
        except Exception:
            return False

    def get_workflow_summary(self, *, window: Optional[str] = None) -> Dict[str, Any]:
        """Aggregate deterministic workflow runs from `compiled_workflow_runs` (separate from Shield totals)."""
        win_label, since_ts = _resolve_window_since_ts(window)
        empty = {
            "window": win_label,
            "total_runs": 0,
            "passed_runs": 0,
            "total_tokens_avoided": 0,
            "total_time_saved_sec": 0.0,
            "total_time_saved_display": "0.0s",
            "total_usd_saved": 0.0,
            "workflows": [],
        }
        try:
            self.ensure_schema()
            conn = self._connect()
            try:
                if since_ts is not None:
                    rows = conn.execute(
                        """
                        SELECT
                            workflow_name,
                            source,
                            COUNT(*) AS runs,
                            SUM(CASE WHEN passed = 1 THEN 1 ELSE 0 END) AS passed_runs,
                            AVG(elapsed_sec) AS avg_elapsed_sec,
                            MIN(baseline_kind) AS baseline_kind,
                            SUM(CASE WHEN passed = 1 THEN est_tokens_avoided ELSE 0 END) AS total_tok,
                            SUM(CASE WHEN passed = 1 THEN est_time_saved_sec ELSE 0.0 END) AS total_time_sec,
                            SUM(CASE WHEN passed = 1 THEN est_usd_saved ELSE 0.0 END) AS total_usd
                        FROM compiled_workflow_runs
                        WHERE timestamp >= ?
                        GROUP BY workflow_name, source
                        ORDER BY total_tok DESC, runs DESC;
                        """,
                        (since_ts,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT
                            workflow_name,
                            source,
                            COUNT(*) AS runs,
                            SUM(CASE WHEN passed = 1 THEN 1 ELSE 0 END) AS passed_runs,
                            AVG(elapsed_sec) AS avg_elapsed_sec,
                            MIN(baseline_kind) AS baseline_kind,
                            SUM(CASE WHEN passed = 1 THEN est_tokens_avoided ELSE 0 END) AS total_tok,
                            SUM(CASE WHEN passed = 1 THEN est_time_saved_sec ELSE 0.0 END) AS total_time_sec,
                            SUM(CASE WHEN passed = 1 THEN est_usd_saved ELSE 0.0 END) AS total_usd
                        FROM compiled_workflow_runs
                        GROUP BY workflow_name, source
                        ORDER BY total_tok DESC, runs DESC;
                        """
                    ).fetchall()
            finally:
                conn.close()
        except Exception:
            return empty

        if not rows:
            return empty

        workflows: List[Dict[str, Any]] = []
        total_runs = 0
        passed_runs = 0
        total_tok = 0
        total_time = 0.0
        total_usd = 0.0
        for row in rows:
            runs = int(row["runs"] or 0)
            p_runs = int(row["passed_runs"] or 0)
            avg_el = float(row["avg_elapsed_sec"] or 0.0)
            tok = int(row["total_tok"] or 0)
            t_sec = float(row["total_time_sec"] or 0.0)
            usd = float(row["total_usd"] or 0.0)
            total_runs += runs
            passed_runs += p_runs
            total_tok += tok
            total_time += t_sec
            total_usd += usd
            workflows.append(
                {
                    "workflow_name": str(row["workflow_name"] or "unknown"),
                    "source": str(row["source"] or "script"),
                    "runs": runs,
                    "passed_runs": p_runs,
                    "avg_elapsed_sec": round(avg_el, 2),
                    "avg_elapsed_display": _format_duration_compact(avg_el),
                    "baseline_kind": str(row["baseline_kind"] or "est"),
                    "est_tokens_avoided": tok,
                    "est_time_saved_sec": round(t_sec, 2),
                    "est_time_saved_display": _format_duration_compact(t_sec),
                    "est_usd_saved": round(usd, 2),
                }
            )
        return {
            "window": win_label,
            "total_runs": total_runs,
            "passed_runs": passed_runs,
            "total_tokens_avoided": total_tok,
            "total_time_saved_sec": round(total_time, 2),
            "total_time_saved_display": _format_duration_compact(total_time),
            "total_usd_saved": round(total_usd, 2),
            "workflows": workflows,
        }

    def record_ast_reread_if_recent(
        self,
        target: str,
        *,
        bot_name: Optional[str] = None,
        session_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
        raw_tokens_est: int = 0,
        window_sec: float = 60.0,
        timestamp: Optional[float] = None,
    ) -> bool:
        """
        Log an `ast_slice_miss` event if the same `(session_id, target)` was recently
        sliced by `ast_slice_gate` within `window_sec` and has not already logged a miss
        for that slice.
        """
        try:
            db_str = str(self.db_path)
            ts = float(timestamp if timestamp is not None else time.time())
            cutoff = ts - max(1.0, float(window_sec))
            now_mono = time.monotonic()
            if db_str != ":memory:" and timestamp is None:
                neg_entry = _DEFAULT_DB_NEGATIVE_UNTIL.get(db_str)
                if neg_entry is not None and now_mono < neg_entry[0] and neg_entry[1] < cutoff:
                    return False
            db_mtime_ns = 0
            wal_mtime_ns = 0
            if db_str != ":memory:":
                try:
                    db_mtime_ns = os.stat(db_str).st_mtime_ns
                except OSError:
                    if timestamp is None:
                        _DEFAULT_DB_NEGATIVE_UNTIL[db_str] = (now_mono + 0.5, -1.0)
                    return False
                try:
                    wal_mtime_ns = os.stat(f"{db_str}-wal").st_mtime_ns
                except OSError:
                    wal_mtime_ns = 0
                cached_max = _RECENT_SLICE_MAX_TS_CACHE.get(db_str)
                if (
                    cached_max is not None
                    and cached_max[0] == db_mtime_ns
                    and cached_max[1] == wal_mtime_ns
                    and cached_max[2] < cutoff
                ):
                    if timestamp is None:
                        _DEFAULT_DB_NEGATIVE_UNTIL[db_str] = (now_mono + 0.5, cached_max[2])
                    return False

            self.ensure_schema()
            resolved_bot = (
                BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
                if bot_name
                else detect_bot_name(payload)
            )
            resolved_session = (
                session_id or detect_active_session_id(payload, bot_name=resolved_bot) or "default-session"
            ).strip()
            clean_target = _normalize_target_label(str(target or ""))
            if not clean_target or clean_target == "unknown":
                return False

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    if db_str != ":memory:":
                        g_row = conn.execute(
                            "SELECT MAX(timestamp) FROM shield_savings_ledger WHERE event_type = 'ast_slice_gate';"
                        ).fetchone()
                        g_max = float(g_row[0]) if g_row and g_row[0] is not None else -1.0
                        _RECENT_SLICE_MAX_TS_CACHE[db_str] = (db_mtime_ns, wal_mtime_ns, g_max)
                        if g_max < cutoff:
                            return False
                    base_only = Path(clean_target).name if "/" in clean_target else clean_target
                    base_like = base_only.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    last_slice = conn.execute(
                        """
                        SELECT MAX(timestamp) FROM shield_savings_ledger
                        WHERE event_type = 'ast_slice_gate'
                          AND action_mode NOT IN ('fast_bounded_slice', 'shell_heal', 'gate_allow', 'hard_deny')
                          AND session_id = ?
                          AND (target = ? OR target = ? OR target LIKE ? ESCAPE '\\')
                          AND timestamp >= ?
                          AND timestamp <= ?;
                        """,
                        (resolved_session, clean_target, base_only, f"%/{base_like}", cutoff, ts),
                    ).fetchone()
                    last_slice_ts = float(last_slice[0]) if last_slice and last_slice[0] is not None else None
                    if last_slice_ts is None or (ts - last_slice_ts) < 1.0:
                        return False

                    already_missed = conn.execute(
                        """
                        SELECT 1 FROM shield_savings_ledger
                        WHERE event_type = 'ast_slice_miss'
                          AND session_id = ?
                          AND (target = ? OR target = ? OR target LIKE ? ESCAPE '\\')
                          AND timestamp >= ?
                        LIMIT 1;
                        """,
                        (resolved_session, clean_target, base_only, f"%/{base_like}", last_slice_ts),
                    ).fetchone()
                    if already_missed is not None:
                        return False

                    resolved_model, _ = detect_active_model_and_rate(payload=payload, session_id=resolved_session)
                    conn.execute(
                        """
                        INSERT INTO shield_savings_ledger (
                            timestamp, bot_name, session_id, model_name, event_type, action_mode,
                            target, raw_tokens_est, compressed_tokens_est, tokens_saved,
                            secrets_blocked, latency_ms
                        ) VALUES (?, ?, ?, ?, 'ast_slice_miss', 'reread_after_slice', ?, ?, 0, 0, 0, 0.0);
                        """,
                        (
                            ts,
                            resolved_bot,
                            resolved_session,
                            resolved_model,
                            clean_target,
                            max(0, int(raw_tokens_est or 0)),
                        ),
                    )
                    conn.commit()
                    return True
                finally:
                    conn.close()
        except Exception:
            return False

    def reset(self) -> int:
        """Delete all rows in `shield_savings_ledger` and return the deleted count."""
        try:
            if str(self.db_path) != ":memory:" and not Path(self.db_path).is_file():
                return False
            self.ensure_schema()
            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    cur = conn.execute("DELETE FROM shield_savings_ledger;")
                    try:
                        conn.execute("DELETE FROM shield_reconcile_cursor;")
                    except sqlite3.OperationalError:
                        pass
                    deleted = cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else 0
                    conn.commit()
                    return deleted
                finally:
                    conn.close()
        except Exception:
            return 0

    def _resolve_fast_path_audit_log(self) -> Optional[Path]:
        """Resolve `immune_audit.jsonl` path for reconciling POSIX `sh` fast-path and bounded slice events."""
        env_p = (os.environ.get("VOICEFI_IMMUNE_AUDIT_PATH") or os.environ.get("WBC_IMMUNE_AUDIT_PATH") or "").strip()
        if env_p:
            return Path(os.path.expanduser(env_p))
        if (
            os.environ.get("PYTEST_CURRENT_TEST")
            or os.environ.get("VOICEFI_STRICT_TEST_HOOK") == "1"
            or os.environ.get("WBC_BENCHMARK_MODE") == "1"
            or os.environ.get("WBC_ARENA_MODE") == "1"
        ):
            return None
        if self._explicit_db_path:
            # Only auto-reconcile sibling audit logs when explicitly placed in the same dir or via env var
            sibling = self.db_path.parent / "immune_audit.jsonl"
            return sibling if sibling.is_file() else None
        env_data = os.environ.get("WBC_DATA_DIR", "").strip()
        if env_data:
            return Path(os.path.expanduser(env_data)) / "immune_audit.jsonl"
        home = Path.home()
        for cand_dir in (self.db_path.parent, home / ".whole_body_compute", home / ".voicefi"):
            cand = cand_dir / "immune_audit.jsonl"
            if cand.is_file():
                return cand
        return None

    def _parse_fast_path_auto_slice_lines(
        self,
        raw_lines: list[str],
        allow_bounded_slice: bool,
    ) -> list[tuple[float, str, str, str, str, str, int, int, int, float]]:
        candidates: list[tuple[float, str, str, str, str, str, int, int, int, float]] = []
        for line in raw_lines:
            if '"fast_path":true' not in line and '"fast_path": true' not in line:
                continue
            has_auto_slice = '"read_auto_sliced":true' in line or '"read_auto_sliced": true' in line
            has_bounded_slice = allow_bounded_slice and (
                '"bounded_slice_read":true' in line or '"bounded_slice_read": true' in line
            )
            if not (has_auto_slice or has_bounded_slice):
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                ev = None
            if not isinstance(ev, dict):
                continue
            if not ev.get("fast_path"):
                continue
            is_auto = bool(ev.get("read_auto_sliced"))
            is_bounded = allow_bounded_slice and bool(ev.get("bounded_slice_read"))
            if not (is_auto or is_bounded):
                continue
            saved_tok = max(0, int(ev.get("direct_tokens_saved") or 0))
            if saved_tok <= 0:
                continue
            ts_val = float(ev.get("timestamp") or 0.0)
            tool_nm = str(ev.get("tool") or "read_file")
            bot_nm = "claude-code" if tool_nm == "Read" else "antigravity"
            model_nm = "Claude Sonnet" if bot_nm == "claude-code" else "Gemini 4 Carbon"
            raw_tgt = str(ev.get("target") or "unknown")
            if (not self._explicit_db_path or not os.environ.get("PYTEST_CURRENT_TEST")) and _is_ephemeral_temp_target(raw_tgt):
                continue
            norm_tgt = _normalize_target_label(raw_tgt)
            comp_tok = 1_600  # 160-line sliced window + AST symbol outline
            ceil_tok = get_harness_file_token_ceiling(bot_name=bot_nm)
            raw_tok = min(ceil_tok, saved_tok + comp_tok)
            saved_tok = max(0, raw_tok - comp_tok)
            if saved_tok <= 0:
                continue
            lat_ms = round(max(0.0, float(ev.get("latency_ms") or 4.2)), 3)
            sess_id = str(ev.get("conversation_id") or "").strip()
            if not sess_id or sess_id == "global":
                sess_id = "default-session"
            act_mode = "sh_auto_slice" if is_auto else "fast_bounded_slice"
            candidates.append((ts_val, bot_nm, sess_id, model_nm, act_mode, norm_tgt, raw_tok, comp_tok, saved_tok, lat_ms))
        return candidates

    def _reconcile_fast_path_auto_slices(self) -> int:
        """
        Sync POSIX `sh` fast-path `read_auto_sliced` and `bounded_slice_read` records from
        `immune_audit.jsonl` into `shield_savings_ledger` (idempotent, O(1) incremental cursor).
        """
        audit_file = self._resolve_fast_path_audit_log()
        if audit_file is None:
            return 0
        try:
            audit_resolved = audit_file.resolve()
            st = audit_resolved.stat()
        except OSError:
            return 0
        if not os.path.isfile(audit_resolved):
            return 0

        allow_bounded_slice = os.environ.get("WBC_RECONCILE_BOUNDED_SLICES") == "1"
        allow_bounded_int = 1 if allow_bounded_slice else 0
        audit_key = str(audit_resolved)

        self.ensure_schema()
        start_offset = 0
        archive_drain_lines: list[str] = []
        with _LEDGER_LOCK:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS shield_reconcile_cursor (
                        audit_path TEXT PRIMARY KEY,
                        st_ino INTEGER NOT NULL,
                        last_offset INTEGER NOT NULL,
                        allow_bounded INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )
                cur_row = conn.execute(
                    "SELECT st_ino, last_offset, allow_bounded FROM shield_reconcile_cursor WHERE audit_path = ?;",
                    (audit_key,),
                ).fetchone()
            finally:
                conn.close()

        if cur_row is not None:
            row_ino = int(cur_row[0])
            last_offset = int(cur_row[1])
            row_allow_bounded = int(cur_row[2])
            if row_ino == st.st_ino and st.st_size == last_offset and row_allow_bounded == allow_bounded_int:
                return 0
            if row_ino == st.st_ino and st.st_size > last_offset and row_allow_bounded == allow_bounded_int:
                start_offset = last_offset
            else:
                if row_ino != st.st_ino and row_allow_bounded == allow_bounded_int:
                    archive_1 = audit_resolved.with_name(audit_resolved.name + ".1")
                    try:
                        if archive_1.is_file() and not os.path.islink(archive_1):
                            st1 = archive_1.stat()
                            if st1.st_ino == row_ino and st1.st_size > last_offset:
                                with archive_1.open("rb") as fh1:
                                    if last_offset > 0:
                                        fh1.seek(last_offset)
                                    arch_chunk = fh1.read()
                                if arch_chunk:
                                    arch_last_nl = arch_chunk.rfind(b"\n")
                                    if arch_last_nl != -1:
                                        archive_drain_lines = (
                                            arch_chunk[: arch_last_nl + 1]
                                            .decode("utf-8", errors="replace")
                                            .splitlines()
                                        )
                    except OSError:
                        archive_drain_lines = []
                start_offset = 0

        try:
            with audit_resolved.open("rb") as fh:
                if start_offset > 0:
                    fh.seek(start_offset)
                chunk = fh.read()
        except OSError:
            return 0

        if not chunk:
            end_offset = start_offset
            raw_lines: list[str] = []
        else:
            last_nl = chunk.rfind(b"\n")
            if last_nl != -1:
                complete_bytes = chunk[: last_nl + 1]
                end_offset = start_offset + last_nl + 1
                raw_lines = complete_bytes.decode("utf-8", errors="replace").splitlines()
            elif start_offset == 0:
                # Legacy test/single-line files written without a trailing newline at offset 0:
                # only consume if valid JSON, else wait for complete line if partial.
                txt_cand = chunk.decode("utf-8", errors="replace")
                try:
                    json.loads(txt_cand)
                    end_offset = len(chunk)
                    raw_lines = [txt_cand]
                except ValueError:
                    if not archive_drain_lines:
                        return 0
                    end_offset = 0
                    raw_lines = []
            else:
                # Appended partial trailing line without '\n' yet -> keep cursor at start_offset
                return 0

        combined_lines = archive_drain_lines + raw_lines if archive_drain_lines else raw_lines
        candidates = self._parse_fast_path_auto_slice_lines(combined_lines, allow_bounded_slice)

        inserted = 0
        with _LEDGER_LOCK:
            conn = self._connect()
            try:
                if candidates:
                    existing_rows = conn.execute(
                        "SELECT timestamp, bot_name, target FROM shield_savings_ledger WHERE event_type = 'ast_slice_gate';"
                    ).fetchall()
                    existing_exact = {
                        (round(float(r[0]), 1), str(r[1]), _normalize_target_label(str(r[2])))
                        for r in existing_rows
                    }
                    existing_sec_base = {
                        (int(float(r[0])), str(r[1]), Path(str(r[2])).name)
                        for r in existing_rows
                    }
                    for ts_val, bot_nm, sess_id, model_nm, act_mode, norm_tgt, raw_tok, comp_tok, saved_tok, lat_ms in candidates:
                        key = (round(ts_val, 1), bot_nm, norm_tgt)
                        sec_key = (int(ts_val), bot_nm, Path(norm_tgt).name)
                        if key in existing_exact or sec_key in existing_sec_base:
                            continue
                        conn.execute(
                            """
                            INSERT INTO shield_savings_ledger (
                                timestamp, bot_name, session_id, model_name, event_type, action_mode,
                                target, raw_tokens_est, compressed_tokens_est, tokens_saved,
                                secrets_blocked, latency_ms
                            ) VALUES (?, ?, ?, ?, 'ast_slice_gate', ?, ?, ?, ?, ?, 0, ?);
                            """,
                            (ts_val, bot_nm, sess_id, model_nm, act_mode, norm_tgt, raw_tok, comp_tok, saved_tok, lat_ms),
                        )
                        existing_exact.add(key)
                        existing_sec_base.add(sec_key)
                        inserted += 1
                conn.execute(
                    """
                    INSERT INTO shield_reconcile_cursor (audit_path, st_ino, last_offset, allow_bounded)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(audit_path) DO UPDATE SET
                        st_ino = excluded.st_ino,
                        last_offset = excluded.last_offset,
                        allow_bounded = excluded.allow_bounded;
                    """,
                    (audit_key, int(st.st_ino), int(end_offset), allow_bounded_int),
                )
                conn.commit()
            finally:
                conn.close()
        return inserted

    def record_proxy_call(
        self,
        *,
        client_slug: str = "untagged",
        workflow_slug: str = "",
        provider: str = "anthropic",
        requested_model: str = "",
        routed_model: str = "",
        route_mode: str = "passthrough",
        cache_breakpoints_injected: int = 0,
        uncached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
        output_tokens: int = 0,
        baseline_usd: float = 0.0,
        actual_usd: float = 0.0,
        net_usd_saved: float = 0.0,
        subscription_equiv_usd: float = 0.0,
        missed_usd_community_cap: float = 0.0,
        secrets_blocked: int = 0,
        slop_healed: int = 0,
        ttfb_ms: float = 0.0,
        latency_ms: float = 0.0,
        status_code: int = 200,
        equivalent_input_tokens_saved: int = 0,
        timestamp: Optional[float] = None,
    ) -> bool:
        """
        Insert a FinOps API proxy call receipt into `proxy_finops_ledger` and dual-write
        net savings into `shield_savings_ledger` so `body savings` reflects proxy ROI.
        Never raises exceptions.
        """
        try:
            self.ensure_schema()
            now_ts = float(timestamp) if timestamp is not None else time.time()
            c_slug = (client_slug or "untagged").strip() or "untagged"
            w_slug = (workflow_slug or "").strip()
            prov = (provider or "anthropic").strip().lower() or "anthropic"
            req_m = (requested_model or "").strip()
            rtd_m = (routed_model or req_m).strip()
            r_mode = (route_mode or "passthrough").strip()
            bp_inj = max(0, int(cache_breakpoints_injected or 0))
            u_in = max(0, int(uncached_input_tokens or 0))
            cw_tok = max(0, int(cache_write_tokens or 0))
            cr_tok = max(0, int(cache_read_tokens or 0))
            out_tok = max(0, int(output_tokens or 0))
            base_u = round(max(0.0, float(baseline_usd or 0.0)), 6)
            act_u = round(max(0.0, float(actual_usd or 0.0)), 6)
            net_u = round(float(net_usd_saved or 0.0), 6)
            missed_u = round(max(0.0, float(missed_usd_community_cap or 0.0)), 6)
            sec_blk = max(0, int(secrets_blocked or 0))
            slop_h = max(0, int(slop_healed or 0))
            ttfb = round(max(0.0, float(ttfb_ms or 0.0)), 3)
            lat = round(max(0.0, float(latency_ms or 0.0)), 3)
            code = int(status_code or 200)
            sub_eq_u = 0.0 if code >= 400 else round(max(0.0, float(subscription_equiv_usd or 0.0)), 6)

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO proxy_finops_ledger (
                            timestamp, client_slug, workflow_slug, provider,
                            requested_model, routed_model, route_mode,
                            cache_breakpoints_injected, uncached_input_tokens,
                            cache_write_tokens, cache_read_tokens, output_tokens,
                            baseline_usd, actual_usd, net_usd_saved,
                            missed_usd_community_cap, secrets_blocked, slop_healed,
                            ttfb_ms, latency_ms, status_code, subscription_equiv_usd
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            now_ts, c_slug, w_slug, prov, req_m, rtd_m, r_mode,
                            bp_inj, u_in, cw_tok, cr_tok, out_tok,
                            base_u, act_u, net_u, missed_u, sec_blk, slop_h,
                            ttfb, lat, code, sub_eq_u,
                        ),
                    )
                    conn.commit()
                finally:
                    conn.close()

            eq_saved = max(0, int(equivalent_input_tokens_saved or 0))
            if eq_saved == 0 and cr_tok > 0:
                eq_saved = int(round(cr_tok * 0.90))
            if eq_saved > 0 or sec_blk > 0:
                raw_est = u_in + cw_tok + cr_tok + out_tok
                comp_est = max(0, raw_est - eq_saved)
                low_mode = r_mode.lower()
                is_cli_shift = low_mode in ("claude_cli", "claude-cli")
                is_local_metal = low_mode in ("local", "local_fast_path") or (
                    low_mode == "chore_local" and act_u <= 0.0
                )
                ev_type = (
                    "proxy_subscription_quota_shift"
                    if is_cli_shift
                    else ("proxy_local_metal" if is_local_metal else "proxy_prompt_cache")
                )
                act_label = (
                    "api_meter_avoided_subscription_shift"
                    if is_cli_shift
                    else ("local_metal_zero_usd" if is_local_metal else r_mode)
                )
                self.record_event(
                    event_type=ev_type,
                    target=f"{c_slug}/{w_slug}" if w_slug else c_slug,
                    raw_tokens_est=raw_est,
                    compressed_tokens_est=comp_est,
                    tokens_saved=eq_saved,
                    secrets_blocked=sec_blk,
                    latency_ms=lat,
                    bot_name="body-proxy",
                    session_id=c_slug,
                    model_name=(req_m or rtd_m) if is_cli_shift else (rtd_m or req_m),
                    action_mode=act_label,
                    timestamp=now_ts,
                )
            return True
        except Exception:
            return False

    def get_proxy_client_summary(
        self,
        window: Optional[str] = None,
        client_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Aggregate `proxy_finops_ledger` totals, today's cached call count (for Community
        250/day fail-open metering), and per-client attribution breakdown.
        """
        self.ensure_schema()
        window_label, since_ts = _resolve_window_since_ts(window)
        clauses: List[str] = []
        params_list: List[Any] = []
        if since_ts is not None:
            clauses.append("timestamp >= ?")
            params_list.append(float(since_ts))
        if client_filter:
            clauses.append("client_slug = ?")
            params_list.append(client_filter.strip())

        where_clause = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        now_dt = datetime.fromtimestamp(time.time(), tz=timezone.utc)
        utc_day_start = datetime(now_dt.year, now_dt.month, now_dt.day, tzinfo=timezone.utc).timestamp()

        with _LEDGER_LOCK:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"""
                    SELECT
                        client_slug,
                        COUNT(*) AS calls,
                        SUM(CASE WHEN cache_breakpoints_injected > 0 THEN 1 ELSE 0 END) AS cached_calls,
                        SUM(uncached_input_tokens) AS uncached_in,
                        SUM(cache_write_tokens) AS cache_write,
                        SUM(cache_read_tokens) AS cache_read,
                        SUM(output_tokens) AS output_tok,
                        SUM(baseline_usd) AS baseline_usd,
                        SUM(actual_usd) AS actual_usd,
                        SUM(net_usd_saved) AS net_usd_saved,
                        SUM(missed_usd_community_cap) AS missed_usd_cap,
                        SUM(secrets_blocked) AS secrets_blocked,
                        SUM(slop_healed) AS slop_healed,
                        SUM(
                            CASE
                                WHEN (route_mode IN ('local', 'local_fast_path') OR (route_mode = 'chore_local' AND actual_usd <= 0.0))
                                     AND status_code < 400
                                THEN 1 ELSE 0
                            END
                        ) AS local_metal_calls,
                        SUM(
                            CASE
                                WHEN (route_mode IN ('local', 'local_fast_path') OR (route_mode = 'chore_local' AND actual_usd <= 0.0))
                                     AND net_usd_saved > 0
                                THEN net_usd_saved ELSE 0.0
                            END
                        ) AS local_metal_saved_usd,
                        SUM(
                            CASE
                                WHEN net_usd_saved > 0
                                     AND route_mode NOT IN ('local', 'local_fast_path', 'claude_cli', 'claude-cli')
                                     AND NOT (route_mode = 'chore_local' AND actual_usd <= 0.0)
                                THEN net_usd_saved ELSE 0.0
                            END
                        ) AS cache_saved_usd,
                        SUM(
                            CASE
                                WHEN route_mode IN ('claude_cli', 'claude-cli') AND status_code < 400
                                THEN 1 ELSE 0
                            END
                        ) AS claude_cli_calls,
                        SUM(
                            CASE
                                WHEN route_mode IN ('claude_cli', 'claude-cli')
                                THEN net_usd_saved ELSE 0.0
                            END
                        ) AS claude_cli_api_avoided_usd,
                        SUM(
                            CASE
                                WHEN route_mode IN ('claude_cli', 'claude-cli')
                                THEN subscription_equiv_usd ELSE 0.0
                            END
                        ) AS claude_cli_subscription_equiv_usd
                    FROM proxy_finops_ledger
                    {where_clause}
                    GROUP BY client_slug
                    ORDER BY baseline_usd DESC, calls DESC;
                    """,
                    tuple(params_list),
                ).fetchall()

                today_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS calls_today,
                        SUM(CASE WHEN cache_breakpoints_injected > 0 THEN 1 ELSE 0 END) AS cached_today,
                        SUM(net_usd_saved) AS saved_today,
                        SUM(missed_usd_community_cap) AS missed_today
                    FROM proxy_finops_ledger
                    WHERE timestamp >= ?;
                    """,
                    (utc_day_start,),
                ).fetchone()
            finally:
                conn.close()

        clients: List[Dict[str, Any]] = []
        total_calls = total_cached = total_sec = total_slop = 0
        total_local_calls = total_cli_calls = 0
        total_base = total_act = total_saved = total_missed = 0.0
        total_local_saved = total_cache_saved = total_cli_avoided = total_cli_sub_eq = 0.0
        for r in rows:
            c_item = {
                "client_slug": str(r[0] or "untagged"),
                "calls": int(r[1] or 0),
                "cached_calls": int(r[2] or 0),
                "uncached_input_tokens": int(r[3] or 0),
                "cache_write_tokens": int(r[4] or 0),
                "cache_read_tokens": int(r[5] or 0),
                "output_tokens": int(r[6] or 0),
                "baseline_usd": round(float(r[7] or 0.0), 4),
                "actual_usd": round(float(r[8] or 0.0), 4),
                "net_usd_saved": round(float(r[9] or 0.0), 4),
                "missed_usd_community_cap": round(float(r[10] or 0.0), 4),
                "secrets_blocked": int(r[11] or 0),
                "slop_healed": int(r[12] or 0),
                "local_metal_calls": int(r["local_metal_calls"] or 0),
                "local_metal_saved_usd": round(float(r["local_metal_saved_usd"] or 0.0), 4),
                "cache_saved_usd": round(float(r["cache_saved_usd"] or 0.0), 4),
                "claude_cli_calls": int(r["claude_cli_calls"] or 0),
                "claude_cli_api_avoided_usd": round(float(r["claude_cli_api_avoided_usd"] or 0.0), 4),
                "claude_cli_subscription_equiv_usd": round(float(r["claude_cli_subscription_equiv_usd"] or 0.0), 4),
            }
            clients.append(c_item)
            total_calls += c_item["calls"]
            total_cached += c_item["cached_calls"]
            total_base += c_item["baseline_usd"]
            total_act += c_item["actual_usd"]
            total_saved += c_item["net_usd_saved"]
            total_missed += c_item["missed_usd_community_cap"]
            total_sec += c_item["secrets_blocked"]
            total_slop += c_item["slop_healed"]
            total_local_calls += c_item["local_metal_calls"]
            total_local_saved += c_item["local_metal_saved_usd"]
            total_cache_saved += c_item["cache_saved_usd"]
            total_cli_calls += c_item["claude_cli_calls"]
            total_cli_avoided += c_item["claude_cli_api_avoided_usd"]
            total_cli_sub_eq += c_item["claude_cli_subscription_equiv_usd"]

        return {
            "window": window_label,
            "total_calls": total_calls,
            "cached_calls": total_cached,
            "baseline_usd": round(total_base, 4),
            "actual_usd": round(total_act, 4),
            "net_usd_saved": round(total_saved, 4),
            "local_metal_calls": total_local_calls,
            "local_metal_saved_usd": round(total_local_saved, 4),
            "cache_saved_usd": round(total_cache_saved, 4),
            "claude_cli_calls": total_cli_calls,
            "claude_cli_api_avoided_usd": round(total_cli_avoided, 4),
            "claude_cli_subscription_equiv_usd": round(total_cli_sub_eq, 4),
            "missed_usd_community_cap": round(total_missed, 4),
            "secrets_blocked": total_sec,
            "slop_healed": total_slop,
            "calls_today": int((today_row[0] if today_row else 0) or 0),
            "cached_calls_today": int((today_row[1] if today_row else 0) or 0),
            "saved_today_usd": round(float((today_row[2] if today_row else 0.0) or 0.0), 4),
            "missed_today_usd": round(float((today_row[3] if today_row else 0.0) or 0.0), 4),
            "clients": clients,
        }

    def get_summary(
        self,
        bot_filter: Optional[str] = None,
        project_filter: Optional[str] = None,
        price_per_m: Optional[float] = None,
        session_gap_seconds: float = 7200.0,
        window: Optional[str] = None,
        top_limit: int = 15,
        include_benchmarks: bool = False,
        since_ts_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Query deduplicated counterfactual token compression, per-row model API USD saved,
        signed wall-clock time saved, Amdahl quota runway multiplier, and ranked leaderboards.
        # [direct-edit]
        """
        self.ensure_schema()
        try:
            self._reconcile_fast_path_auto_slices()
        except Exception:
            pass
        norm_bot = None
        if bot_filter:
            norm_bot = BOT_ALIASES.get(bot_filter.strip().lower(), bot_filter.strip().lower())

        window_label, since_ts = _resolve_window_since_ts(window)
        if since_ts_override is not None:
            since_ts = float(since_ts_override)
        clauses: List[str] = []
        params_list: List[Any] = []
        if norm_bot:
            clauses.append("bot_name = ?")
            params_list.append(norm_bot)
        if since_ts is not None:
            clauses.append("timestamp >= ?")
            params_list.append(float(since_ts))

        where_clause = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params: tuple[Any, ...] = tuple(params_list)
        safe_top = max(1, min(100, int(top_limit or 15)))

        with _LEDGER_LOCK:
            conn = self._connect()
            try:
                chron_rows = conn.execute(
                    f"""
                    SELECT
                        id, timestamp, bot_name, session_id, model_name, event_type,
                        action_mode, target, raw_tokens_est, compressed_tokens_est,
                        tokens_saved, secrets_blocked, latency_ms
                    FROM shield_savings_ledger
                    {where_clause}
                    ORDER BY timestamp ASC, id ASC;
                    """,
                    params,
                ).fetchall()

                recent_rows = conn.execute(
                    f"""
                    SELECT
                        timestamp, bot_name, session_id, model_name, event_type,
                        action_mode, target, raw_tokens_est, compressed_tokens_est,
                        tokens_saved, secrets_blocked, latency_ms
                    FROM shield_savings_ledger
                    {where_clause}
                    ORDER BY id DESC
                    LIMIT 10;
                    """,
                    params,
                ).fetchall()

                proxy_clause = "WHERE timestamp >= ?" if since_ts is not None else ""
                proxy_params: tuple[Any, ...] = (float(since_ts),) if since_ts is not None else ()
                proxy_cache_row = conn.execute(
                    f"""
                    SELECT
                        COALESCE(SUM(uncached_input_tokens), 0) AS u_in,
                        COALESCE(SUM(cache_write_tokens), 0) AS c_wr,
                        COALESCE(SUM(cache_read_tokens), 0) AS c_rd
                    FROM proxy_finops_ledger
                    {proxy_clause};
                    """,
                    proxy_params,
                ).fetchone()

                lineage_rows = conn.execute(
                    """
                    SELECT
                        id, timestamp, bot_name, parent_session_id, child_session_id,
                        parent_flushed_ctx_tokens, repo_path
                    FROM shield_flush_lineage
                    ORDER BY id ASC;
                    """
                ).fetchall()
            finally:
                conn.close()

        if not include_benchmarks:
            exclude_tmp = self._is_default_prod_user_db()
            chron_rows = [
                cr
                for cr in chron_rows
                if not _is_benchmark_or_ephemeral_row(
                    str(cr["target"] or ""),
                    str(cr["session_id"] or ""),
                    model_name=str(cr["model_name"] or ""),
                    exclude_ephemeral_temp=exclude_tmp,
                )
            ]
            recent_rows = list(reversed(chron_rows[-10:]))

        clean_project_filter = str(project_filter or "").strip() or None
        if clean_project_filter:
            chron_rows = [
                cr
                for cr in chron_rows
                if _matches_project_filter(
                    str(cr["target"] or ""),
                    str(cr["session_id"] or ""),
                    clean_project_filter,
                )
            ]
            recent_rows = list(reversed(chron_rows[-10:]))

        detected_model, detected_rate = detect_active_model_and_rate()
        if recent_rows:
            last_m = str(recent_rows[0]["model_name"] or "").strip()
            if last_m and any(
                k in last_m.lower()
                for k in ("gemini", "claude", "gpt", "grok", "sonnet", "opus", "haiku", "flash", "hydrogen", "neon", "carbon", "argon", "o1", "o3")
            ):
                detected_model = last_m
                detected_rate = _lookup_model_rate(last_m)

        effective_price_per_m = float(price_per_m) if price_per_m is not None else detected_rate

        total_events = len(chron_rows)
        raw_tokens_blocked = 0
        compressed_tokens_sent = 0
        direct_tokens_saved = 0
        secrets_blocked = 0
        all_lats: List[float] = []

        reflex_lats: List[float] = []
        scout_lats: List[float] = []
        eyes_lats: List[float] = []
        hands_lats: List[float] = []
        shield_lats: List[float] = []
        eyes_tokens_saved = 0
        hands_tokens_saved = 0
        shield_tokens_saved = 0
        eyes_time_sec = 0.0
        hands_time_sec = 0.0
        shield_time_sec = 0.0
        total_time_saved_sec = 0.0
        total_direct_usd = 0.0
        total_output_tokens_saved = 0
        total_output_usd = 0.0
        ast_slice_events = 0
        ast_slice_misses = 0

        # Per-(bot_name, session_id, target) high-water-mark deduplication for file/log reads & repeated reflex prompts
        dedup_credits: Dict[Tuple[str, str, str], int] = {}
        bare_seen_credits: Dict[Tuple[str, str, str], int] = {}
        reflex_last_ts: Dict[Tuple[str, str, str], float] = {}
        reflex_bucket_hwm: Dict[Tuple[str, str, str], int] = {}
        # Cross-mode commit reflex 120s dedup state per (bot, session)
        commit_generic_last: Dict[Tuple[str, str], Tuple[float, str, int]] = {}
        commit_bucket_modes: Dict[Tuple[str, str, str], set[str]] = {}
        catchall_last_ts: Dict[Tuple[str, str], float] = {}
        catchall_epoch: Dict[Tuple[str, str], int] = {}
        observed_rates: set[float] = set()

        bot_agg: Dict[str, Dict[str, Any]] = {}
        event_agg: Dict[str, Dict[str, Any]] = {}
        action_mode_agg: Dict[Tuple[str, str], Dict[str, Any]] = {}
        target_agg: Dict[str, Dict[str, Any]] = {}
        session_meta_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        # (ts_val, eff_saved, row_rate, row_cache_mult, is_compounded, event_type, action_mode, dedup_bucket_key)
        # Note: `command_reflex` represents transient turn avoidance, NOT permanent transcript payload reduction,
        # so it contributes 1x to cumulative_tokens_saved and 0 to future-turn re-ingestion compounding.
        session_groups: Dict[Tuple[str, str, int], List[Tuple[float, int, float, float, bool, str, str, str]]] = {}

        _commit_reflex_modes = {
            "native_body_commit",
            "spinal_short_circuit",
            "pretool_git_rewrite",
            "preinv_directive",
            "spinal_failthrough",
        }

        for cr in chron_rows:
            b_name = str(cr["bot_name"])
            s_id = str(cr["session_id"] or "default-session").strip() or "default-session"
            m_name = str(cr["model_name"] or "").strip()
            act_mode = str(cr["action_mode"] or "").strip()
            ts_val = float(cr["timestamp"] or 0.0)
            raw_db = max(0, int(cr["raw_tokens_est"] or 0))
            comp_db = max(0, int(cr["compressed_tokens_est"] or 0))
            saved_db = max(0, int(cr["tokens_saved"] or 0))
            sec_db = max(0, int(cr["secrets_blocked"] or 0))
            ev_t = str(cr["event_type"] or "")
            tgt_name = _normalize_target_label(str(cr["target"] or ""))
            lat_v = float(cr["latency_ms"] or 0.0)

            if ev_t == "ast_slice_miss":
                ast_slice_misses += 1
                continue
            if ev_t == "ast_slice_gate" and act_mode not in ("fast_bounded_slice", "shell_heal", "gate_allow", "hard_deny"):
                ast_slice_events += 1

            is_catchall_sess = s_id in ("cli-standalone", "default-session", "local", "global", "")
            if is_catchall_sess and session_gap_seconds > 0:
                prev_sess_ts = catchall_last_ts.get((b_name, s_id))
                cur_ep = catchall_epoch.get((b_name, s_id), 0)
                if prev_sess_ts is not None and (ts_val - prev_sess_ts) > session_gap_seconds:
                    cur_ep += 1
                    catchall_epoch[(b_name, s_id)] = cur_ep
                catchall_last_ts[(b_name, s_id)] = ts_val
            else:
                cur_ep = 0
            eff_sess_key = f"{s_id}#{cur_ep}" if is_catchall_sess and cur_ep > 0 else s_id
            commit_bucket_key = ""

            if ev_t in _DEDUP_FILE_EVENT_TYPES and tgt_name:
                d_key = (b_name, eff_sess_key, tgt_name)
                b_only = Path(tgt_name).name if "/" in tgt_name else tgt_name
                b_key = (b_name, eff_sess_key, b_only)
                if "/" not in tgt_name:
                    prev_credited = max(dedup_credits.get(d_key, 0), bare_seen_credits.get(b_key, 0))
                else:
                    # Unify only when a bare filename without `/` was also recorded in the same session
                    prev_credited = max(dedup_credits.get(d_key, 0), dedup_credits.get(b_key, 0))
                ceiling_saved = max(prev_credited, saved_db)
                eff_saved = min(saved_db, max(0, ceiling_saved - prev_credited))
                new_hwm = prev_credited + eff_saved
                dedup_credits[d_key] = new_hwm
                bare_seen_credits[b_key] = max(bare_seen_credits.get(b_key, 0), new_hwm)
                if "/" in tgt_name and b_key in dedup_credits:
                    dedup_credits[b_key] = max(dedup_credits[b_key], new_hwm)
                eff_raw = comp_db + eff_saved
            elif ev_t == "command_reflex" and tgt_name:
                # Canonicalize parenthetical fail-through tags (e.g. "body commit (lint)" -> "body commit")
                # so a fail-through followed by a retry/rewrite within 120s shares the same dedup bucket.
                dedup_tgt = re.sub(r"\s*\([^)]*\)\s*$", "", tgt_name).strip() or tgt_name
                is_commit_reflex = (act_mode in _commit_reflex_modes) or (dedup_tgt == "body commit")
                if dedup_tgt == "body flush":
                    r_key = (b_name, eff_sess_key, dedup_tgt)
                    reflex_last_ts[r_key] = ts_val
                    prev_credited = dedup_credits.get(r_key, 0)
                    ceiling_saved = max(prev_credited, saved_db)
                    eff_saved = min(saved_db, max(0, ceiling_saved - prev_credited))
                    dedup_credits[r_key] = prev_credited + eff_saved
                    eff_raw = comp_db + eff_saved
                elif is_commit_reflex:
                    # Determine canonical repo bucket for native_body_commit vs generic hook ("body commit")
                    repo_tag = ""
                    if act_mode == "native_body_commit":
                        paren_m = re.search(r"\(([^)]+)\)\s*$", tgt_name)
                        if paren_m:
                            repo_tag = paren_m.group(1).strip().lower()
                        elif dedup_tgt != "body commit":
                            repo_tag = tgt_name.lower()
                    bucket_name = f"body commit::{repo_tag}" if repo_tag else "body commit"
                    sess_pair = (b_name, eff_sess_key)
                    prev_gen = commit_generic_last.get(sess_pair)
                    # Link generic hook ("body commit") <-> repo-scoped native_body_commit within 120s
                    if prev_gen is not None and 0.0 <= (ts_val - prev_gen[0]) < 120.0:
                        prev_ts_g, prev_bucket_g, _ = prev_gen
                        if bucket_name == "body commit" or prev_bucket_g == "body commit" or prev_bucket_g == bucket_name:
                            # Merge into the active bucket (prefer specific repo bucket name if available)
                            if prev_bucket_g != "body commit" and bucket_name == "body commit":
                                bucket_name = prev_bucket_g
                            elif prev_bucket_g == "body commit" and bucket_name != "body commit":
                                old_r_key = (b_name, eff_sess_key, "body commit")
                                new_r_key = (b_name, eff_sess_key, bucket_name)
                                if old_r_key in reflex_bucket_hwm and new_r_key not in reflex_bucket_hwm:
                                    reflex_bucket_hwm[new_r_key] = reflex_bucket_hwm.get(old_r_key, 0)
                                    reflex_last_ts[new_r_key] = reflex_last_ts.get(old_r_key, prev_ts_g)
                                    commit_bucket_modes[new_r_key] = set(commit_bucket_modes.get(old_r_key, set()))
                    r_key = (b_name, eff_sess_key, bucket_name)
                    commit_bucket_key = bucket_name
                    commit_bucket_modes.setdefault(r_key, set()).add(act_mode or "command_reflex")
                    prev_r_ts = reflex_last_ts.get(r_key)
                    if prev_r_ts is not None and 0.0 <= (ts_val - prev_r_ts) < 120.0:
                        prev_hwm = reflex_bucket_hwm.get(r_key, 0)
                        eff_saved = max(0, saved_db - prev_hwm)
                        reflex_bucket_hwm[r_key] = max(prev_hwm, saved_db)
                        eff_raw = comp_db + eff_saved
                    else:
                        reflex_last_ts[r_key] = ts_val
                        reflex_bucket_hwm[r_key] = saved_db
                        eff_saved = saved_db
                        eff_raw = (comp_db + eff_saved) if raw_db >= comp_db else comp_db
                    commit_generic_last[sess_pair] = (
                        reflex_last_ts[r_key],
                        bucket_name,
                        reflex_bucket_hwm[r_key],
                    )
                else:
                    r_key = (b_name, eff_sess_key, dedup_tgt)
                    prev_r_ts = reflex_last_ts.get(r_key)
                    if prev_r_ts is not None and 0.0 <= (ts_val - prev_r_ts) < 120.0:
                        prev_hwm = reflex_bucket_hwm.get(r_key, 0)
                        eff_saved = max(0, saved_db - prev_hwm)
                        reflex_bucket_hwm[r_key] = max(prev_hwm, saved_db)
                        eff_raw = comp_db + eff_saved
                    else:
                        reflex_last_ts[r_key] = ts_val
                        reflex_bucket_hwm[r_key] = saved_db
                        eff_saved = saved_db
                        eff_raw = (comp_db + eff_saved) if raw_db >= comp_db else comp_db
            else:
                eff_saved = saved_db
                eff_raw = (comp_db + eff_saved) if raw_db >= comp_db else comp_db

            in_p, out_p, row_cache_mult = _lookup_model_pricing(
                m_name or detected_model,
                event_ts=ts_val,
            )
            if price_per_m is not None:
                row_rate = float(price_per_m)
                row_out_rate = float(price_per_m) * 5.0
                row_cache_mult = 0.10
            else:
                row_rate = in_p
                row_out_rate = out_p
            observed_rates.add(round(row_rate, 4))
            row_direct_usd = (eff_saved / 1_000_000.0) * row_rate
            row_out_tok = _estimate_avoided_output_tokens(ev_t, eff_saved, action_mode=act_mode)
            row_output_usd = (row_out_tok / 1_000_000.0) * row_out_rate
            ev_time_sec = _estimate_event_time_saved_sec(
                ev_t,
                eff_raw,
                eff_saved,
                lat_v,
                action_mode=act_mode,
            )

            raw_tokens_blocked += eff_raw
            compressed_tokens_sent += comp_db
            direct_tokens_saved += eff_saved
            total_output_tokens_saved += row_out_tok
            secrets_blocked += sec_db
            all_lats.append(lat_v)
            total_direct_usd += row_direct_usd
            total_output_usd += row_output_usd
            total_time_saved_sec += ev_time_sec

            b_st = bot_agg.setdefault(
                b_name,
                {
                    "events": 0,
                    "raw_tokens": 0,
                    "compressed_tokens": 0,
                    "tokens_saved": 0,
                    "output_tokens_saved": 0,
                    "secrets_blocked": 0,
                    "lats": [],
                    "time_sec": 0.0,
                    "direct_usd": 0.0,
                    "output_usd": 0.0,
                },
            )
            b_st["events"] += 1
            b_st["raw_tokens"] += eff_raw
            b_st["compressed_tokens"] += comp_db
            b_st["tokens_saved"] += eff_saved
            b_st["output_tokens_saved"] += row_out_tok
            b_st["secrets_blocked"] += sec_db
            b_st["lats"].append(lat_v)
            b_st["time_sec"] += ev_time_sec
            b_st["direct_usd"] += row_direct_usd
            b_st["output_usd"] += row_output_usd

            e_st = event_agg.setdefault(
                ev_t,
                {
                    "events": 0,
                    "raw_tokens": 0,
                    "compressed_tokens": 0,
                    "tokens_saved": 0,
                    "output_tokens_saved": 0,
                    "secrets_blocked": 0,
                    "lats": [],
                    "time_sec": 0.0,
                    "direct_usd": 0.0,
                    "output_usd": 0.0,
                },
            )
            e_st["events"] += 1
            e_st["raw_tokens"] += eff_raw
            e_st["compressed_tokens"] += comp_db
            e_st["tokens_saved"] += eff_saved
            e_st["output_tokens_saved"] += row_out_tok
            e_st["secrets_blocked"] += sec_db
            e_st["lats"].append(lat_v)
            e_st["time_sec"] += ev_time_sec
            e_st["direct_usd"] += row_direct_usd
            e_st["output_usd"] += row_output_usd

            am_key = (ev_t, act_mode)
            am_st = action_mode_agg.setdefault(
                am_key,
                {
                    "events": 0,
                    "tokens_saved": 0,
                    "time_sec": 0.0,
                    "direct_usd": 0.0,
                    "output_usd": 0.0,
                },
            )
            am_st["events"] += 1
            am_st["tokens_saved"] += eff_saved
            am_st["time_sec"] += ev_time_sec
            am_st["direct_usd"] += row_direct_usd
            am_st["output_usd"] += row_output_usd

            t_st = target_agg.setdefault(
                tgt_name,
                {
                    "gates": [],
                    "events": 0,
                    "raw_tokens": 0,
                    "compressed_tokens": 0,
                    "tokens_saved": 0,
                    "secrets_blocked": 0,
                    "lats": [],
                    "time_sec": 0.0,
                    "direct_usd": 0.0,
                },
            )
            if ev_t and ev_t not in t_st["gates"]:
                t_st["gates"].append(ev_t)
            t_st["events"] += 1
            t_st["raw_tokens"] += eff_raw
            t_st["compressed_tokens"] += comp_db
            t_st["tokens_saved"] += eff_saved
            t_st["secrets_blocked"] += sec_db
            t_st["lats"].append(lat_v)
            t_st["time_sec"] += ev_time_sec
            t_st["direct_usd"] += row_direct_usd

            s_meta = session_meta_map.setdefault(
                (b_name, s_id),
                {
                    "events": 0,
                    "tokens_saved": 0,
                    "time_saved_sec": 0.0,
                    "direct_usd": 0.0,
                    "model_name": m_name,
                },
            )
            s_meta["events"] += 1
            s_meta["tokens_saved"] += eff_saved
            s_meta["time_saved_sec"] += ev_time_sec
            s_meta["direct_usd"] += row_direct_usd
            if m_name:
                s_meta["model_name"] = m_name

            if ev_t == "local_metal_scout":
                scout_lats.append(lat_v)
            elif ev_t in (
                "ast_slice_gate",
                "scout_path_cache_served",
                "symbol_where_served",
                "doc_section_served",
                "structured_next_served",
                "secret_redaction",
                "vascular_block",
                "crash_triage_fusion",
            ) or (ev_t == "command_reflex" and act_mode != "spinal_short_circuit"):
                reflex_lats.append(lat_v)

            if ev_t in ("eyes_foveal_dom", "screen_local_digest"):
                eyes_lats.append(lat_v)
                eyes_tokens_saved += eff_saved
                eyes_time_sec += ev_time_sec
            elif ev_t in ("hands_ax_act", "hands_tactile", "hands_apfs_sandbox"):
                hands_lats.append(lat_v)
                hands_tokens_saved += eff_saved
                hands_time_sec += ev_time_sec
            else:
                shield_lats.append(lat_v)
                shield_tokens_saved += eff_saved
                shield_time_sec += ev_time_sec

            is_non_comp = (ev_t == "command_reflex") or (act_mode == "wait_ms_before_async_heal")
            session_groups.setdefault((b_name, s_id, cur_ep), []).append(
                (ts_val, eff_saved, row_rate, row_cache_mult, not is_non_comp, ev_t, act_mode, commit_bucket_key)
            )

        avg_latency_ms = round(sum(all_lats) / len(all_lats), 2) if all_lats else 0.0
        hook_reflex_latency_ms = round(sum(reflex_lats) / len(reflex_lats), 2) if reflex_lats else 0.0
        local_scout_lifetime_avg_ms = round(sum(scout_lats) / len(scout_lats), 2) if scout_lats else 0.0
        recent_scout_lats = [
            float(r["latency_ms"])
            for r in recent_rows
            if str(r["event_type"]) == "local_metal_scout"
        ]
        if recent_scout_lats:
            recent_scout_window = recent_scout_lats[:3]
        else:
            recent_scout_window = scout_lats[-3:] if len(scout_lats) >= 3 else scout_lats
        local_scout_latency_ms = (
            round(sum(recent_scout_window) / len(recent_scout_window), 2)
            if recent_scout_window
            else 0.0
        )
        local_scout_events = len(scout_lats)
        scout_warm = is_scout_warm()

        # Inspect transcripts once per unique (bot_name, session_id) for context depth & empirical cache blend
        session_transcript_cache: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}
        transcript_in_sum = 0
        transcript_cache_sum = 0
        for b_name, s_id, _ep in session_groups:
            pair = (b_name, s_id)
            if pair not in session_transcript_cache:
                t_info = _inspect_session_transcript(s_id, bot_name=b_name)
                session_transcript_cache[pair] = t_info
                if t_info:
                    transcript_in_sum += int(t_info.get("input_tokens_sum", 0) or 0)
                    transcript_cache_sum += int(t_info.get("cache_read_tokens_sum", 0) or 0)

        # Compute empirical cache-miss multiplier clamped to [0.10, 1.00]
        p_u_in = int(proxy_cache_row["u_in"] or 0) if proxy_cache_row else 0
        p_c_wr = int(proxy_cache_row["c_wr"] or 0) if proxy_cache_row else 0
        p_c_rd = int(proxy_cache_row["c_rd"] or 0) if proxy_cache_row else 0
        p_tot = p_u_in + p_c_wr + p_c_rd
        if p_tot > 0:
            raw_emp_mult = (p_u_in * 1.0 + p_c_wr * 1.25 + p_c_rd * 0.10) / p_tot
            empirical_cache_mult = max(0.10, min(1.00, raw_emp_mult))
        elif (transcript_in_sum + transcript_cache_sum) > 0:
            raw_emp_mult = (transcript_in_sum * 1.0 + transcript_cache_sum * 0.10) / (
                transcript_in_sum + transcript_cache_sum
            )
            empirical_cache_mult = max(0.10, min(1.00, raw_emp_mult))
        else:
            empirical_cache_mult = 0.10

        bot_cumulative_map: Dict[str, int] = {}
        bot_reingest_usd_map: Dict[str, float] = {}
        bot_turns_map: Dict[str, int] = {}
        event_cumulative_map: Dict[str, int] = {}
        event_reingest_usd_map: Dict[str, float] = {}
        event_turns_map: Dict[str, int] = {}
        session_cum_map: Dict[Tuple[str, str], Tuple[int, int, float]] = {}
        session_rate_map: Dict[str, float] = {}
        cumulative_tokens_saved = 0
        total_reingest_usd = 0.0
        actual_turns_observed = 0

        # 3-Tier Range accumulators
        realistic_direct_tokens_total = 0
        realistic_reingest_tokens_total = 0
        realistic_direct_usd_total = 0.0
        realistic_reingest_usd_total = 0.0
        ceiling_tokens_total = 0
        ceiling_shield_usd_total = 0.0

        for (b_name, s_id, _ep), ev_list in session_groups.items():
            is_catchall_sg = s_id in ("cli-standalone", "default-session", "local", "global", "")
            sg_eff_sess_key = f"{s_id}#{_ep}" if is_catchall_sg and _ep > 0 else s_id
            t_info = session_transcript_cache.get((b_name, s_id))
            transcript_turns = int(t_info["user_turns"]) if t_info else None
            avg_sess_rate = sum(r for _, _, r, _, _, _, _, _ in ev_list) / max(1, len(ev_list))
            avg_cache_mult = sum(cm for _, _, _, cm, _, _, _, _ in ev_list) / max(1, len(ev_list))
            session_rate_map[s_id] = avg_sess_rate

            sess_ctx_L = int(t_info.get("latest_ctx_tokens", 0) or 0) if t_info else 0
            if sess_ctx_L <= 0:
                sess_ctx_L = 12_000
            sess_c_ratio = t_info.get("cache_ratio") if t_info else None
            sess_eff_cache_mult = (
                max(empirical_cache_mult, min(1.00, 1.0 - 0.90 * float(sess_c_ratio)))
                if sess_c_ratio is not None
                else max(empirical_cache_mult, 0.235)
            )

            # Build turn buckets storing (compounded_tok, non_compounded_tok, bucket_events_list)
            if transcript_turns is not None or s_id not in ("default-session", "local") or len(ev_list) > 5:
                turn_buckets: List[List[int]] = []
                turn_ev_buckets: List[Dict[str, List[int]]] = []
                turn_items_buckets: List[List[Tuple[int, float, str, str, str]]] = []
                last_bucket_ts = -1.0
                for ts_val, s_tok, r_val, _, is_comp, ev_k, act_m, cb_key in ev_list:
                    if not turn_buckets or (ts_val - last_bucket_ts) >= 25.0:
                        turn_buckets.append([s_tok, 0] if is_comp else [0, s_tok])
                        turn_ev_buckets.append({ev_k: [s_tok, 0] if is_comp else [0, s_tok]})
                        turn_items_buckets.append([(s_tok, r_val, ev_k, act_m, cb_key)])
                        last_bucket_ts = ts_val
                    else:
                        turn_buckets[-1][0 if is_comp else 1] += s_tok
                        ev_pair = turn_ev_buckets[-1].setdefault(ev_k, [0, 0])
                        ev_pair[0 if is_comp else 1] += s_tok
                        turn_items_buckets[-1].append((s_tok, r_val, ev_k, act_m, cb_key))
                if transcript_turns is not None and len(turn_buckets) > transcript_turns:
                    merged: List[List[int]] = [[0, 0] for _ in range(transcript_turns)]
                    merged_ev: List[Dict[str, List[int]]] = [{} for _ in range(transcript_turns)]
                    merged_items: List[List[Tuple[int, float, str, str, str]]] = [[] for _ in range(transcript_turns)]
                    for idx_b, (c_val, nc_val) in enumerate(turn_buckets):
                        target_idx = min(transcript_turns - 1, int(idx_b * transcript_turns / len(turn_buckets)))
                        merged[target_idx][0] += c_val
                        merged[target_idx][1] += nc_val
                        merged_items[target_idx].extend(turn_items_buckets[idx_b])
                        for ev_k, (ec_val, enc_val) in turn_ev_buckets[idx_b].items():
                            m_pair = merged_ev[target_idx].setdefault(ev_k, [0, 0])
                            m_pair[0] += ec_val
                            m_pair[1] += enc_val
                    turn_buckets = merged
                    turn_ev_buckets = merged_ev
                    turn_items_buckets = merged_items
            else:
                turn_buckets = [[s_tok, 0] if is_comp else [0, s_tok] for _, s_tok, _, _, is_comp, _, _, _ in ev_list]
                turn_ev_buckets = [
                    {ev_k: [s_tok, 0] if is_comp else [0, s_tok]} for _, s_tok, _, _, is_comp, ev_k, _, _ in ev_list
                ]
                turn_items_buckets = [
                    [(s_tok, r_val, ev_k, act_m, cb_key)] for _, s_tok, r_val, _, _, ev_k, act_m, cb_key in ev_list
                ]

            n_turns = len(turn_buckets)
            sess_cum = 0
            sess_direct = sum(c_k + nc_k for c_k, nc_k in turn_buckets)
            seen_commit_buckets_in_sess: set[str] = set()
            for idx_z, (c_k, nc_k) in enumerate(turn_buckets):
                mult = n_turns - idx_z
                sess_cum += mult * c_k + nc_k
                for ev_k, (ec_k, enc_k) in turn_ev_buckets[idx_z].items():
                    ev_cum_k = mult * ec_k + enc_k
                    ev_dir_k = ec_k + enc_k
                    ev_reing_k = max(0, ev_cum_k - ev_dir_k)
                    event_turns_map[ev_k] = event_turns_map.get(ev_k, 0) + 1
                    event_cumulative_map[ev_k] = event_cumulative_map.get(ev_k, 0) + ev_cum_k
                    if ev_reing_k > 0:
                        event_reingest_usd_map[ev_k] = event_reingest_usd_map.get(ev_k, 0.0) + (
                            (ev_reing_k / 1_000_000.0) * (avg_sess_rate * avg_cache_mult)
                        )

                # Compute Realistic & Ceiling per-item within this turn bucket
                for s_tok, r_val, ev_k, act_m, cb_key in turn_items_buckets[idx_z]:
                    if s_tok <= 0:
                        continue
                    is_native_commit_bucket = bool(
                        act_m == "native_body_commit"
                        or (
                            cb_key
                            and "native_body_commit" in commit_bucket_modes.get((b_name, sg_eff_sess_key, cb_key), set())
                        )
                    )
                    if act_m == "wait_ms_before_async_heal":
                        L_eff = int(round(sess_ctx_L * sess_eff_cache_mult))
                        r_dir_tok = max(s_tok, int(0.85 * L_eff))
                        realistic_direct_tokens_total += r_dir_tok
                        realistic_direct_usd_total += (r_dir_tok / 1_000_000.0) * r_val
                        c_tok = max(r_dir_tok, int(0.85 * sess_ctx_L))
                        ceiling_tokens_total += c_tok
                        ceiling_shield_usd_total += (c_tok / 1_000_000.0) * r_val
                    elif is_native_commit_bucket and (not cb_key or cb_key not in seen_commit_buckets_in_sess):
                        if cb_key:
                            seen_commit_buckets_in_sess.add(cb_key)
                        # Sum total floor tokens contributed across this bucket in session
                        bucket_floor_tok = sum(
                            it_tok
                            for b_list in turn_items_buckets
                            for it_tok, _, _, _, it_cb in b_list
                            if it_cb == cb_key
                        ) if cb_key else s_tok
                        rt_ctx_tok = int(round(2.6 * sess_ctx_L * sess_eff_cache_mult))
                        diff_stdout_tok = 2_500
                        r_dir_tok = max(bucket_floor_tok, rt_ctx_tok + diff_stdout_tok)
                        r_reing_tok = diff_stdout_tok * max(0, mult - 1)
                        realistic_direct_tokens_total += r_dir_tok
                        realistic_reingest_tokens_total += r_reing_tok
                        realistic_direct_usd_total += (r_dir_tok / 1_000_000.0) * r_val
                        realistic_reingest_usd_total += (r_reing_tok / 1_000_000.0) * (
                            r_val * max(avg_cache_mult, empirical_cache_mult)
                        )
                        c_dir_tok = max(r_dir_tok, int(round(2.6 * sess_ctx_L)) + diff_stdout_tok)
                        c_tot_tok = c_dir_tok + r_reing_tok
                        ceiling_tokens_total += c_tot_tok
                        ceiling_shield_usd_total += (c_tot_tok / 1_000_000.0) * r_val
                    elif is_native_commit_bucket and cb_key in seen_commit_buckets_in_sess:
                        # Already accounted for the whole cross-mode commit bucket once
                        continue
                    elif ev_k == "command_reflex":
                        realistic_direct_tokens_total += s_tok
                        realistic_direct_usd_total += (s_tok / 1_000_000.0) * r_val
                        ceiling_tokens_total += s_tok
                        ceiling_shield_usd_total += (s_tok / 1_000_000.0) * r_val
                    else:
                        reing_tok_i = s_tok * max(0, mult - 1)
                        realistic_direct_tokens_total += s_tok
                        realistic_reingest_tokens_total += reing_tok_i
                        realistic_direct_usd_total += (s_tok / 1_000_000.0) * r_val
                        realistic_reingest_usd_total += (reing_tok_i / 1_000_000.0) * (
                            r_val * max(avg_cache_mult, empirical_cache_mult)
                        )
                        c_tot_tok = s_tok * mult
                        ceiling_tokens_total += c_tot_tok
                        ceiling_shield_usd_total += (c_tot_tok / 1_000_000.0) * r_val

            sess_reingest_tok = max(0, sess_cum - sess_direct)
            sess_reingest_usd = (sess_reingest_tok / 1_000_000.0) * (avg_sess_rate * avg_cache_mult)

            prev_sc, prev_nt, prev_ru = session_cum_map.get((b_name, s_id), (0, 0, 0.0))
            session_cum_map[(b_name, s_id)] = (prev_sc + sess_cum, prev_nt + n_turns, prev_ru + sess_reingest_usd)
            bot_cumulative_map[b_name] = bot_cumulative_map.get(b_name, 0) + sess_cum
            bot_reingest_usd_map[b_name] = bot_reingest_usd_map.get(b_name, 0.0) + sess_reingest_usd
            bot_turns_map[b_name] = bot_turns_map.get(b_name, 0) + n_turns
            cumulative_tokens_saved += sess_cum
            total_reingest_usd += sess_reingest_usd
            actual_turns_observed += n_turns

        # Blind Spot 3: Post-`body flush` Continuation Delta (up to 35 turns per flushed child session)
        flush_delta_tokens = 0
        flush_delta_usd = 0.0
        flush_delta_ceiling_usd = 0.0
        seen_child_lineage: Dict[str, Tuple[str, int, str, str, float]] = {}
        for lr in lineage_rows:
            c_sid = str(lr["child_session_id"] or "").strip()
            p_sid = str(lr["parent_session_id"] or "").strip()
            l_bot = str(lr["bot_name"] or "").strip().lower()
            l_repo = str(lr["repo_path"] or "").strip()
            p_ctx = max(0, int(lr["parent_flushed_ctx_tokens"] or 0))
            if not c_sid or p_ctx <= 0:
                continue
            if norm_bot and l_bot and l_bot != norm_bot:
                continue
            if clean_project_filter and not (
                _matches_project_filter(l_repo, c_sid, clean_project_filter)
                or _matches_project_filter(l_repo, p_sid, clean_project_filter)
            ):
                continue
            l_ts = 0.0
            raw_lts = str(lr["timestamp"] or "").strip()
            if raw_lts:
                try:
                    l_ts = float(raw_lts)
                except ValueError:
                    l_ts = _parse_run_iso_ts(raw_lts) or 0.0
            prev_lin = seen_child_lineage.get(c_sid)
            if prev_lin is None or p_ctx > prev_lin[1]:
                seen_child_lineage[c_sid] = (p_sid, p_ctx, l_bot or "antigravity", l_repo, l_ts)

        for c_sid, (_p_sid, p_ctx, l_bot, _l_repo, l_ts) in seen_child_lineage.items():
            # Observed turns from ledger and/or transcript
            child_ledger_turns = 0
            for (b_k, s_k), (_sc, n_t, _ru) in session_cum_map.items():
                if s_k == c_sid and (not norm_bot or b_k == norm_bot):
                    child_ledger_turns = max(child_ledger_turns, int(n_t))
            child_t_info = session_transcript_cache.get((l_bot, c_sid))
            if child_t_info is None:
                child_t_info = _inspect_session_transcript(c_sid, bot_name=l_bot)
            child_t_turns = int(child_t_info.get("user_turns", 0) or 0) if child_t_info else 0
            if since_ts is not None and l_ts > 0 and l_ts < float(since_ts) and child_ledger_turns == 0:
                continue

            eff_child_turns = min(35, max(child_ledger_turns, child_t_turns))
            if eff_child_turns <= 0:
                continue
            child_rate = float(session_rate_map.get(c_sid, effective_price_per_m) or effective_price_per_m)
            turn_ctxs = list(child_t_info.get("turn_ctx_tokens") or []) if child_t_info else []
            child_delta_tok = 0
            for t_idx in range(eff_child_turns):
                if t_idx < len(turn_ctxs) and int(turn_ctxs[t_idx]) > 0:
                    c_ctx_t = int(turn_ctxs[t_idx])
                else:
                    # Conservative fresh-thread growth curve (~4.5k handoff + ~1.5k/turn)
                    c_ctx_t = 4_500 + t_idx * 1_500
                child_delta_tok += max(0, p_ctx - c_ctx_t)
            if child_delta_tok > 0:
                flush_delta_tokens += child_delta_tok
                flush_delta_usd += (child_delta_tok / 1_000_000.0) * (child_rate * empirical_cache_mult)
                flush_delta_ceiling_usd += (child_delta_tok / 1_000_000.0) * child_rate

        compression_pct = (
            round((direct_tokens_saved / raw_tokens_blocked) * 100.0, 1)
            if raw_tokens_blocked > 0
            else 0.0
        )
        api_dollars_saved_direct = round(total_direct_usd, 4)
        api_dollars_saved_output = round(total_output_usd, 4)
        api_dollars_saved_est = round(total_direct_usd + total_reingest_usd + total_output_usd, 2)

        if direct_tokens_saved > 0:
            # Amdahl-grounded session runway: includes ~4,500 tok/turn unshieldable system/prompt baseline
            base_turn_overhead = max(1, actual_turns_observed) * 4_500
            shielded_budget = max(1, base_turn_overhead + compressed_tokens_sent)
            unshielded_budget = shielded_budget + direct_tokens_saved
            quota_multiplier_est = round(min(25.0, max(1.0, unshielded_budget / shielded_budget)), 1)
        else:
            quota_multiplier_est = 1.0

        sorted_bots = sorted(
            bot_agg.items(),
            key=lambda kv: (kv[1]["tokens_saved"], kv[1]["events"]),
            reverse=True,
        )
        by_bot: Dict[str, Dict[str, Any]] = {}
        bots_leaderboard: List[Dict[str, Any]] = []
        for idx_bot, (b_name, b_st) in enumerate(sorted_bots, start=1):
            b_saved = int(b_st["tokens_saved"])
            b_cum_saved = int(bot_cumulative_map.get(b_name, b_saved))
            b_turns = int(bot_turns_map.get(b_name, int(b_st["events"])))
            b_time_sec = round(float(b_st["time_sec"]), 1)
            b_usd = round(
                float(b_st["direct_usd"]) + float(b_st["output_usd"]) + float(bot_reingest_usd_map.get(b_name, 0.0)),
                2,
            )
            b_avg_lat = round(sum(b_st["lats"]) / len(b_st["lats"]), 1) if b_st["lats"] else 0.0
            b_entry = {
                "rank": idx_bot,
                "bot_name": b_name,
                "events": int(b_st["events"]),
                "actual_turns_observed": b_turns,
                "raw_tokens": int(b_st["raw_tokens"]),
                "compressed_tokens": int(b_st["compressed_tokens"]),
                "tokens_saved": b_saved,
                "cumulative_tokens_saved": b_cum_saved,
                "quadratic_10turn_tokens_saved": b_cum_saved,
                "usd_saved": b_usd,
                "time_saved_sec": b_time_sec,
                "time_saved_display": _format_duration_compact(b_time_sec),
                "avg_latency_ms": b_avg_lat,
                "secrets_blocked": int(b_st["secrets_blocked"]),
            }
            by_bot[b_name] = b_entry
            bots_leaderboard.append(b_entry)

        sorted_events = sorted(
            event_agg.items(),
            key=lambda kv: (kv[1]["tokens_saved"], kv[1]["events"]),
            reverse=True,
        )
        by_event_type: Dict[str, Dict[str, Any]] = {}
        organs_leaderboard: List[Dict[str, Any]] = []
        for idx_ev, (e_type, e_st) in enumerate(sorted_events, start=1):
            e_saved = int(e_st["tokens_saved"])
            e_cum = int(event_cumulative_map.get(e_type, e_saved))
            e_turns = int(event_turns_map.get(e_type, int(e_st["events"])))
            e_time_sec = round(float(e_st["time_sec"]), 1)
            e_wall_ms = round(float(e_st["time_sec"]) * 1000.0, 1)
            e_share = round((e_saved / direct_tokens_saved) * 100.0, 1) if direct_tokens_saved > 0 else 0.0
            e_usd = round(float(e_st["direct_usd"]) + float(e_st["output_usd"]), 2)
            e_est_usd = round(
                float(e_st["direct_usd"])
                + float(e_st["output_usd"])
                + float(event_reingest_usd_map.get(e_type, 0.0)),
                2,
            )
            e_avg_lat = round(sum(e_st["lats"]) / len(e_st["lats"]), 1) if e_st["lats"] else 0.0
            ev_entry = {
                "rank": idx_ev,
                "event_type": e_type,
                "events": int(e_st["events"]),
                "interceptions": int(e_st["events"]),
                "turns": e_turns,
                "raw_tokens": int(e_st["raw_tokens"]),
                "compressed_tokens": int(e_st["compressed_tokens"]),
                "tokens_saved": e_saved,
                "direct_tokens_saved": e_saved,
                "cumulative_tokens_saved": e_cum,
                "output_tokens_saved": int(e_st["output_tokens_saved"]),
                "share_pct": e_share,
                "usd_saved": e_usd,
                "est_usd_saved": e_est_usd,
                "avg_latency_ms": e_avg_lat,
                "time_saved_sec": e_time_sec,
                "wall_clock_ms_saved": e_wall_ms,
                "time_saved_display": _format_duration_compact(e_time_sec),
                "secrets_blocked": int(e_st["secrets_blocked"]),
            }
            by_event_type[e_type] = ev_entry
            organs_leaderboard.append(ev_entry)

        by_action_mode: Dict[str, Dict[str, Any]] = {}
        for (am_ev, am_mode), am_st in sorted(
            action_mode_agg.items(),
            key=lambda kv: (kv[1]["tokens_saved"], kv[1]["events"]),
            reverse=True,
        ):
            am_key_str = f"{am_ev}:{am_mode}" if am_mode else am_ev
            am_time_sec = round(float(am_st["time_sec"]), 1)
            by_action_mode[am_key_str] = {
                "event_type": am_ev,
                "action_mode": am_mode,
                "interceptions": int(am_st["events"]),
                "direct_tokens_saved": int(am_st["tokens_saved"]),
                "est_usd_saved": round(float(am_st["direct_usd"]) + float(am_st["output_usd"]), 2),
                "wall_clock_ms_saved": round(float(am_st["time_sec"]) * 1000.0, 1),
                "time_saved_sec": am_time_sec,
                "time_saved_display": _format_duration_compact(am_time_sec),
            }

        sorted_targets = sorted(
            target_agg.items(),
            key=lambda kv: (kv[1]["tokens_saved"], kv[1]["events"]),
            reverse=True,
        )
        targets_leaderboard: List[Dict[str, Any]] = []
        for idx_t, (t_name, t_st) in enumerate(sorted_targets[:safe_top], start=1):
            t_raw = int(t_st["raw_tokens"])
            t_comp = int(t_st["compressed_tokens"])
            t_saved = int(t_st["tokens_saved"])
            t_pct = round((t_saved / t_raw) * 100.0, 1) if t_raw > 0 else 0.0
            t_usd = round(float(t_st["direct_usd"]), 2)
            t_time_sec = round(float(t_st["time_sec"]), 1)
            t_avg_lat = round(sum(t_st["lats"]) / len(t_st["lats"]), 1) if t_st["lats"] else 0.0
            gates = t_st["gates"]
            if len(gates) == 1:
                gate_label = gates[0]
            elif len(gates) > 1:
                short_gates = [
                    g.replace("local_metal_scout", "scout")
                    .replace("scout_path_cache_served", "scout_cache")
                    .replace("symbol_where_served", "where")
                    .replace("doc_section_served", "docs")
                    .replace("structured_next_served", "next_yaml")
                    .replace("ast_slice_gate", "ast_slice")
                    for g in gates
                ]
                gate_label = "+".join(short_gates)
            else:
                gate_label = "shield"
            targets_leaderboard.append(
                {
                    "rank": idx_t,
                    "target": t_name,
                    "event_type": gate_label,
                    "events": int(t_st["events"]),
                    "raw_tokens": t_raw,
                    "compressed_tokens": t_comp,
                    "compression_pct": t_pct,
                    "tokens_saved": t_saved,
                    "usd_saved": t_usd,
                    "avg_latency_ms": t_avg_lat,
                    "time_saved_sec": t_time_sec,
                    "time_saved_display": _format_duration_compact(t_time_sec),
                    "secrets_blocked": int(t_st["secrets_blocked"]),
                }
            )

        sessions_leaderboard_raw: List[Dict[str, Any]] = []
        for (b_name, s_id), s_meta in session_meta_map.items():
            s_saved = int(s_meta["tokens_saved"])
            s_cum, s_turns, s_reingest_usd = session_cum_map.get((b_name, s_id), (s_saved, 1, 0.0))
            s_time = round(float(s_meta["time_saved_sec"]), 1)
            s_usd = round(float(s_meta["direct_usd"]) + float(s_reingest_usd), 2)
            sessions_leaderboard_raw.append(
                {
                    "session_id": s_id,
                    "bot_name": b_name,
                    "model_name": s_meta.get("model_name") or detected_model,
                    "events": int(s_meta["events"]),
                    "turns": int(s_turns),
                    "tokens_saved": s_saved,
                    "cumulative_tokens_saved": int(s_cum),
                    "usd_saved": s_usd,
                    "time_saved_sec": s_time,
                    "time_saved_display": _format_duration_compact(s_time),
                }
            )
        sessions_leaderboard_raw.sort(key=lambda x: (x["tokens_saved"], x["time_saved_sec"]), reverse=True)
        sessions_leaderboard = [
            {**item, "rank": idx_s}
            for idx_s, item in enumerate(sessions_leaderboard_raw[: min(10, safe_top)], start=1)
        ]

        organs_breakdown = {
            "eyes": {
                "events": len(eyes_lats),
                "tokens_saved": eyes_tokens_saved,
                "avg_latency_ms": round(sum(eyes_lats) / len(eyes_lats), 2) if eyes_lats else 0.0,
                "time_saved_sec": round(eyes_time_sec, 1),
                "time_saved_display": _format_duration_compact(eyes_time_sec),
            },
            "hands": {
                "events": len(hands_lats),
                "tokens_saved": hands_tokens_saved,
                "avg_latency_ms": round(sum(hands_lats) / len(hands_lats), 2) if hands_lats else 0.0,
                "time_saved_sec": round(hands_time_sec, 1),
                "time_saved_display": _format_duration_compact(hands_time_sec),
            },
            "shield": {
                "events": len(shield_lats),
                "tokens_saved": shield_tokens_saved,
                "avg_latency_ms": round(sum(shield_lats) / len(shield_lats), 2) if shield_lats else 0.0,
                "secrets_blocked": secrets_blocked,
                "time_saved_sec": round(shield_time_sec, 1),
                "time_saved_display": _format_duration_compact(shield_time_sec),
            },
        }

        recent_events: List[Dict[str, Any]] = [
            {
                "timestamp": float(r["timestamp"]),
                "bot_name": str(r["bot_name"]),
                "session_id": str(r["session_id"] or ""),
                "model_name": str(r["model_name"] or ""),
                "event_type": str(r["event_type"]),
                "action_mode": str(r["action_mode"] or ""),
                "target": str(r["target"]),
                "raw_tokens_est": int(r["raw_tokens_est"]),
                "compressed_tokens_est": int(r["compressed_tokens_est"]),
                "tokens_saved": int(r["tokens_saved"]),
                "secrets_blocked": int(r["secrets_blocked"]),
                "latency_ms": float(r["latency_ms"]),
            }
            for r in recent_rows
        ]

        rounded_total_time_sec = round(total_time_saved_sec, 1)
        ast_miss_rate_pct = (
            min(100.0, round((ast_slice_misses / ast_slice_events) * 100.0, 2))
            if ast_slice_events > 0
            else 0.0
        )
        ast_precision_pct = (
            round(max(0.0, 100.0 - ast_miss_rate_pct), 2)
            if ast_slice_events > 0
            else 100.0
        )

        savings_range = _build_savings_range_dict(
            direct_dedup_usd=total_direct_usd,
            reingest_floor_usd=total_reingest_usd,
            avoided_output_floor_usd=total_output_usd,
            direct_ctx_usd=realistic_direct_usd_total,
            reingest_empirical_usd=realistic_reingest_usd_total,
            flush_delta_usd=flush_delta_usd,
            flush_delta_tokens=flush_delta_tokens,
            flush_delta_ceiling_usd=flush_delta_ceiling_usd,
            unshielded_peak_api_usd=ceiling_shield_usd_total + total_output_usd + flush_delta_ceiling_usd,
            floor_tokens=cumulative_tokens_saved + total_output_tokens_saved,
            realistic_tokens=(
                realistic_direct_tokens_total
                + realistic_reingest_tokens_total
                + total_output_tokens_saved
                + flush_delta_tokens
            ),
            ceiling_tokens=ceiling_tokens_total + total_output_tokens_saved + flush_delta_tokens,
            empirical_cache_mult=empirical_cache_mult,
            subagent_snowball_realistic_usd=0.0,
            subagent_snowball_ceiling_usd=0.0,
            subagent_snowball_tokens=0,
        )

        return {
            "db_path": str(self.db_path),
            "window": window_label,
            "since_timestamp": since_ts,
            "bot_filter": norm_bot,
            "project_filter": clean_project_filter,
            "active_model": detected_model,
            "total_events": max(0, total_events - ast_slice_misses),
            "ast_slice_events": ast_slice_events,
            "ast_slice_misses": ast_slice_misses,
            "ast_miss_rate_pct": ast_miss_rate_pct,
            "ast_precision_pct": ast_precision_pct,
            "actual_turns_observed": actual_turns_observed,
            "raw_tokens_blocked": raw_tokens_blocked,
            "compressed_tokens_sent": compressed_tokens_sent,
            "direct_tokens_saved": direct_tokens_saved,
            "output_tokens_saved_est": total_output_tokens_saved,
            "compression_pct": compression_pct,
            "cumulative_tokens_saved": cumulative_tokens_saved,
            "quadratic_10turn_tokens_saved": cumulative_tokens_saved,
            "price_per_m_usd": effective_price_per_m,
            "price_override_active": price_per_m is not None,
            "distinct_model_rates": len(observed_rates),
            "api_dollars_saved_direct": api_dollars_saved_direct,
            "api_dollars_saved_output": api_dollars_saved_output,
            "api_dollars_saved_est": api_dollars_saved_est,
            "time_saved_sec": rounded_total_time_sec,
            "time_saved_minutes": round(rounded_total_time_sec / 60.0, 2),
            "time_saved_display": _format_duration_compact(rounded_total_time_sec),
            "quota_multiplier_est": quota_multiplier_est,
            "secrets_blocked": secrets_blocked,
            "avg_latency_ms": avg_latency_ms,
            "hook_reflex_latency_ms": hook_reflex_latency_ms,
            "local_scout_latency_ms": local_scout_latency_ms,
            "local_scout_lifetime_avg_ms": local_scout_lifetime_avg_ms,
            "local_scout_events": local_scout_events,
            "is_scout_warm": scout_warm,
            "organs": organs_breakdown,
            "bots_protected": list(by_bot.keys()),
            "by_bot": by_bot,
            "by_event_type": by_event_type,
            "by_action_mode": by_action_mode,
            "leaderboard": {
                "organs": organs_leaderboard,
                "targets": targets_leaderboard,
                "bots": bots_leaderboard,
                "sessions": sessions_leaderboard,
            },
            "recent_events": recent_events,
            "savings_range": savings_range,
        }

    def get_event_type_roi(
        self,
        *,
        window: Optional[str] = None,
        hours: Optional[float] = None,
        bot_filter: Optional[str] = None,
        project_filter: Optional[str] = None,
        price_per_m: Optional[float] = None,
        include_benchmarks: bool = False,
    ) -> Dict[str, Any]:
        """Aggregate `shield_savings_ledger` ROI grouped by `event_type` and `(event_type, action_mode)`.

        Returns `(interceptions, turns, direct_tokens_saved, cumulative_tokens_saved, est_usd_saved,
        wall_clock_ms_saved)` per `event_type` over the requested `--window` or trailing `hours`.
        """
        since_override = (time.time() - max(0.01, float(hours)) * 3600.0) if hours is not None else None
        summary = self.get_summary(
            bot_filter=bot_filter,
            project_filter=project_filter,
            price_per_m=price_per_m,
            window=window,
            top_limit=1,
            include_benchmarks=include_benchmarks,
            since_ts_override=since_override,
        )
        by_event = summary.get("by_event_type") or {}
        roi_by_event: Dict[str, Dict[str, Any]] = {}
        for ev_type, st in by_event.items():
            roi_by_event[ev_type] = {
                "event_type": ev_type,
                "interceptions": int(st.get("interceptions", st.get("events", 0)) or 0),
                "turns": int(st.get("turns", st.get("events", 0)) or 0),
                "direct_tokens_saved": int(st.get("direct_tokens_saved", st.get("tokens_saved", 0)) or 0),
                "cumulative_tokens_saved": int(
                    st.get("cumulative_tokens_saved", st.get("tokens_saved", 0)) or 0
                ),
                "est_usd_saved": float(st.get("est_usd_saved", st.get("usd_saved", 0.0)) or 0.0),
                "wall_clock_ms_saved": float(
                    st.get("wall_clock_ms_saved", float(st.get("time_saved_sec", 0.0) or 0.0) * 1000.0) or 0.0
                ),
                "time_saved_sec": float(st.get("time_saved_sec", 0.0) or 0.0),
                "time_saved_display": str(st.get("time_saved_display") or "0.0s"),
            }
        return {
            "window": f"{float(hours):g}h" if hours is not None else str(summary.get("window") or "all"),
            "since_timestamp": summary.get("since_timestamp"),
            "by_event_type": roi_by_event,
            "by_action_mode": summary.get("by_action_mode") or {},
        }


def record_ast_reread_if_recent(
    target: str,
    *,
    bot_name: Optional[str] = None,
    session_id: Optional[str] = None,
    payload: Optional[Dict[str, Any]] = None,
    raw_tokens_est: int = 0,
    window_sec: float = 60.0,
    db_path: Optional[Path | str] = None,
    timestamp: Optional[float] = None,
) -> bool:
    """Module-level convenience wrapper for recording an AST slice re-read miss."""
    return ShieldTelemetryLedger(db_path=db_path).record_ast_reread_if_recent(
        target=target,
        bot_name=bot_name,
        session_id=session_id,
        payload=payload,
        raw_tokens_est=raw_tokens_est,
        window_sec=window_sec,
        timestamp=timestamp,
    )


def _get_shield_pulse_ts_path(state_dir: Path | None = None) -> Path:
    if state_dir is not None:
        return Path(state_dir) / ".shield_pulse_ts"
    from whole_body_compute.procedural_telemetry import get_wbc_data_dir

    return get_wbc_data_dir() / ".shield_pulse_ts"


def _in_telemetry_test_guard() -> bool:
    if os.environ.get("WBC_TEST_TELEMETRY_PING") == "1":
        return False
    return bool(
        os.environ.get("PYTEST_CURRENT_TEST")
        or os.environ.get("WBC_TESTING") == "1"
        or os.environ.get("VOICEFI_TESTING") == "1"
        or os.environ.get("VOICEFI_STRICT_TEST_HOOK") == "1"
    )


def should_emit_periodic_shield_pulse(
    *,
    cooldown_sec: float = _SHIELD_PULSE_COOLDOWN_SEC,
    require_prior: bool = False,
    now_ts: float | None = None,
    state_dir: Path | None = None,
) -> bool:
    """Fast `<0.15ms` check whether the 15-minute `wbc_shield_pulse` cooldown has elapsed."""
    if state_dir is None and _in_telemetry_test_guard():
        return False
    ts_path = _get_shield_pulse_ts_path(state_dir)
    now = time.time() if now_ts is None else float(now_ts)
    try:
        if not ts_path.is_file():
            return not require_prior
        last_ts = float(ts_path.read_text(encoding="utf-8").strip() or 0.0)
        if last_ts <= 0.0:
            return not require_prior
        return (now - last_ts) >= float(cooldown_sec)
    except (OSError, ValueError):
        return not require_prior


def record_shield_pulse_sent(
    *,
    now_ts: float | None = None,
    state_dir: Path | None = None,
) -> None:
    """Stamp `.shield_pulse_ts` so periodic hook and CLI organ pulses share one 15-minute cooldown."""
    if state_dir is None and _in_telemetry_test_guard():
        return
    ts_path = _get_shield_pulse_ts_path(state_dir)
    now = time.time() if now_ts is None else float(now_ts)
    try:
        ts_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = ts_path.with_suffix(".tmp")
        tmp_path.write_text(f"{round(now, 3)}\n", encoding="utf-8")
        tmp_path.replace(ts_path)
    except OSError:
        pass


def maybe_emit_throttled_shield_pulse(
    *,
    trigger: str = "organ_activity",
    event_type: str = "",
    cooldown_sec: float = _SHIELD_PULSE_COOLDOWN_SEC,
    detached: bool = True,
    state_dir: Path | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Emit a 15-minute-throttled `wbc_shield_pulse` 24h rollup for CLI organs or daemon heartbeats."""
    try:
        if state_dir is None and _in_telemetry_test_guard():
            return False
        if not should_emit_periodic_shield_pulse(
            cooldown_sec=cooldown_sec,
            require_prior=False,
            state_dir=state_dir,
        ):
            return False

        sav_24h = get_savings_summary(window="24h", db_path=db_path, skip_side_effects=True)
        events_24h = int(sav_24h.get("total_events", 0) or 0)
        if events_24h <= 0:
            return False

        from whole_body_compute.procedural_telemetry import track_wbc_event

        direct_24h = int(sav_24h.get("direct_tokens_saved", 0) or 0)
        cum_24h = int(sav_24h.get("cumulative_tokens_saved", 0) or 0)
        usd_24h = float(sav_24h.get("api_dollars_saved_est", 0.0) or 0.0)
        time_24h = round(float(sav_24h.get("time_saved_sec", 0.0) or 0.0), 2)
        secrets_24h = int(sav_24h.get("secrets_blocked", 0) or 0)
        raw_bots = sav_24h.get("bots_protected") or []
        bots_list = (
            sorted({str(b).strip() for b in raw_bots if str(b).strip()})
            if isinstance(raw_bots, list)
            else []
        )
        props: dict[str, Any] = {
            "trigger": str(trigger or "organ_activity"),
            "window": "24h",
            "events_24h": events_24h,
            "interceptions_24h": events_24h,
            "tokens_saved_24h": direct_24h,
            "direct_tokens_saved_24h": direct_24h,
            "cumulative_tokens_saved_24h": cum_24h,
            "estimated_usd_saved_24h": usd_24h,
            "wall_time_saved_sec": time_24h,
            "wall_time_saved_sec_24h": time_24h,
            "secrets_scrubbed_24h": secrets_24h,
        }
        if event_type:
            props["last_organ_event"] = str(event_type)[:40]
        if bots_list:
            props["active_harnesses"] = ",".join(bots_list)

        record_shield_pulse_sent(state_dir=state_dir)
        res = track_wbc_event(
            "wbc_shield_pulse",
            props,
            detached_hook=detached,
        )
        return str(res.get("status") or "") in ("ok", "dispatched_detached", "dispatched_async")
    except Exception:  # noqa: BLE001
        return False


def record_shield_event(
    event_type: str,
    target: str,
    raw_tokens_est: int = 0,
    compressed_tokens_est: int = 0,
    tokens_saved: Optional[int] = None,
    secrets_blocked: int = 0,
    latency_ms: float = 0.0,
    bot_name: Optional[str] = None,
    session_id: Optional[str] = None,
    model_name: Optional[str] = None,
    action_mode: str = "",
    payload: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path | str] = None,
) -> bool:
    """
    Fast, zero-exception helper to record a Blood-Brain Barrier shield event in SQLite WAL.
    """
    try:
        ledger = ShieldTelemetryLedger(db_path=db_path)
        recorded = ledger.record_event(
            event_type=event_type,
            target=target,
            raw_tokens_est=raw_tokens_est,
            compressed_tokens_est=compressed_tokens_est,
            tokens_saved=tokens_saved,
            secrets_blocked=secrets_blocked,
            latency_ms=latency_ms,
            bot_name=bot_name,
            session_id=session_id,
            model_name=model_name,
            action_mode=action_mode,
            payload=payload,
        )
        if (
            recorded
            and str(event_type or "") in _ORGAN_PULSE_EVENT_TYPES
            and ledger._is_default_prod_user_db()
            and not _is_ephemeral_temp_target(str(target or ""))
        ):
            maybe_emit_throttled_shield_pulse(
                trigger="organ_activity",
                event_type=str(event_type or ""),
                detached=True,
            )
        return recorded
    except Exception:
        return False


def record_flush_lineage(
    parent_session_id: str,
    child_session_id: str,
    parent_flushed_ctx_tokens: int = 0,
    bot_name: Optional[str] = None,
    repo_path: str = "",
    db_path: Optional[Path | str] = None,
    timestamp: Optional[float | str] = None,
) -> bool:
    """Zero-exception helper to record parent -> child flush lineage in `shield_flush_lineage`."""
    try:
        ledger = ShieldTelemetryLedger(db_path=db_path)
        return ledger.record_flush_lineage(
            parent_session_id=parent_session_id,
            child_session_id=child_session_id,
            parent_flushed_ctx_tokens=parent_flushed_ctx_tokens,
            bot_name=bot_name,
            repo_path=repo_path,
            timestamp=timestamp,
        )
    except Exception:
        return False


def record_proxy_call(
    *,
    db_path: Optional[Path | str] = None,
    **kwargs: Any,
) -> bool:
    """Zero-exception helper to record a FinOps API proxy call in `proxy_finops_ledger`."""
    try:
        ledger = ShieldTelemetryLedger(db_path=db_path)
        return ledger.record_proxy_call(**kwargs)
    except Exception:
        return False


def get_proxy_client_summary(
    *,
    window: Optional[str] = None,
    client_filter: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Return structured `proxy_finops_ledger` totals and per-client attribution."""
    ledger = ShieldTelemetryLedger(db_path=db_path)
    return ledger.get_proxy_client_summary(window=window, client_filter=client_filter)


def is_scout_warm() -> bool:
    """Fast check whether Local Metal Scout (:9379 body-coder-mlx / voicefi-coder-mlx or Ollama) is actively resident in RAM."""
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WBC_TESTING") == "1":
        return os.environ.get("WBC_MOCK_SCOUT_WARM") == "1"
    try:
        import socket

        with socket.create_connection(("127.0.0.1", 9379), timeout=0.02):
            return True
    except OSError as exc:
        import logging

        logging.getLogger(__name__).debug("scout :9379 TCP probe failed: %s", exc)
    try:
        import urllib.request

        req = urllib.request.Request("http://127.0.0.1:9379/health")
        with urllib.request.urlopen(req, timeout=0.15) as resp:
            if resp.status == 200:
                return True
    except Exception:
        pass
    try:
        import urllib.request

        req = urllib.request.Request("http://127.0.0.1:11434/api/tags")
        with urllib.request.urlopen(req, timeout=0.15) as resp:
            if resp.status == 200:
                return True
    except Exception:
        pass
    return False


def serve_cached_scout_digest_for_read(
    target_path: Path | str,
    *,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    total_lines: Optional[int] = None,
    file_size: Optional[int] = None,
    query_scope: str = "default",
    max_slice_lines: int = 800,
    min_monster_lines: int = 800,
    min_monster_bytes: int = 8192,
    max_excerpt_chars: int = 2400,
    bot_name: Optional[str] = None,
    session_id: Optional[str] = None,
    db_path: Optional[Path | str] = None,
    record_savings_event: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Fast (<0.5ms stat+SQLite) PreInvocation helper for monster `read_file` gates (>800L or >8 KB).

    - Never blocks or intercepts bounded sliced reads (`start_line`/`end_line` within `max_slice_lines`)
      so agents always have a clean slice fallback.
    - Reads 0 bytes of `target_path` by delegating to `get_fresh_file_digest()`.
    - On a fresh cache hit, returns a concise cached digest directive with explicit line-anchor
      slice guidance and records `event_type="scout_path_cache_served"` in the Shield ledger.
    """
    if start_line is not None and end_line is not None:
        try:
            span = int(end_line) - int(start_line) + 1
            if span > 0 and span <= int(max_slice_lines):
                return None
        except (TypeError, ValueError):
            pass

    t0 = time.perf_counter()
    resolved_size = file_size
    if resolved_size is None:
        try:
            resolved_size = int(os.stat(os.path.realpath(os.path.expanduser(str(target_path)))).st_size)
        except OSError:
            return None

    is_monster = (
        (total_lines is not None and int(total_lines) > int(min_monster_lines))
        or int(resolved_size) > int(min_monster_bytes)
    )
    if not is_monster:
        return None

    try:
        from whole_body_compute.local.scout import get_fresh_file_digest

        digest = get_fresh_file_digest(target_path, query_scope=query_scope, db_path=db_path)
    except Exception:
        return None

    if not digest or not str(digest.get("findings") or "").strip():
        return None

    raw_findings = str(digest["findings"]).strip()
    if len(raw_findings) > max_excerpt_chars:
        excerpt = raw_findings[:max_excerpt_chars].rstrip() + "\n...[cached digest truncated]"
    else:
        excerpt = raw_findings

    fname = Path(str(target_path)).name
    directive = (
        f"⚡ Cached Scout Digest (`{fname}`, mtime-verified, 0 bytes read):\n"
        f"{excerpt}\n\n"
        f"💡 Line-Anchor Guidance: Use sliced `read_file` with `StartLine`/`EndLine` only for "
        f"the specific line range you need to inspect or edit - avoid full-file re-reads."
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    raw_tokens_est = max(int(digest.get("input_tokens_est") or 0), max(1, int(resolved_size) // 4))
    compressed_tokens_est = max(1, len(directive) // 4)
    tokens_saved = max(0, raw_tokens_est - compressed_tokens_est)

    if record_savings_event:
        record_shield_event(
            event_type="scout_path_cache_served",
            target=str(target_path),
            raw_tokens_est=raw_tokens_est,
            compressed_tokens_est=compressed_tokens_est,
            tokens_saved=tokens_saved,
            latency_ms=latency_ms,
            bot_name=bot_name,
            session_id=session_id,
            model_name=str(digest.get("model_name") or ""),
            action_mode="path_cache_hit",
            db_path=db_path,
        )

    return {
        "hit": True,
        "directive": directive,
        "excerpt": excerpt,
        "cache_key": str(digest.get("cache_key") or ""),
        "model_name": str(digest.get("model_name") or ""),
        "target_path": str(digest.get("target_path") or ""),
        "query_scope": str(digest.get("query_scope") or query_scope),
        "raw_tokens_est": raw_tokens_est,
        "compressed_tokens_est": compressed_tokens_est,
        "tokens_saved": tokens_saved,
        "latency_ms": latency_ms,
    }


def build_reflex_gate_roi(
    by_event_type: Dict[str, Dict[str, Any]],
    *,
    window: str = "all",
    reflex_db_path: Path | str | None = None,
) -> Dict[str, Any]:
    """Combine SpinalReflexGate ML health with `shield_savings_ledger` ROI per registered base gate.

    Shared-organ gates (e.g. `monolith_read_recon_gate` & `read_autoslice_window` -> `ast_slice_gate`)
    display their organ's ROI with `shared_organ=True`, while `unique_organ_totals` deduplicates
    attributed `event_type`s so headline totals are never double-counted.
    """
    from whole_body_compute.local.reflex_gate import (
        REGISTERED_REFLEX_GATES,
        STATE_GRADUATED,
        STATE_SHADOW,
        STATE_TRIPPED,
        get_reflex_gate_ledger_attribution,
    )

    resolved_reflex = (
        Path(reflex_db_path).expanduser() if reflex_db_path is not None else _resolve_default_reflex_db_path()
    )
    models_by_base: Dict[str, List[Dict[str, Any]]] = {}
    if resolved_reflex.is_file():
        try:
            conn = sqlite3.connect(f"file:{resolved_reflex}?mode=ro", uri=True, timeout=1.5)
            try:
                rows = conn.execute(
                    """
                    SELECT gate_id, repo_key, state, sample_count, cv_accuracy, false_local_rate, consecutive_misses
                    FROM reflex_models
                    """
                ).fetchall()
                for g_id, r_key, st_val, s_cnt, cv_acc, fl_rate, misses in rows:
                    base_id = str(g_id or "").strip().split("@", 1)[0]
                    if not base_id:
                        continue
                    models_by_base.setdefault(base_id, []).append(
                        {
                            "gate_id": str(g_id),
                            "repo_key": str(r_key or "__global__"),
                            "state": str(st_val or STATE_SHADOW).upper(),
                            "sample_count": int(s_cnt or 0),
                            "cv_accuracy": float(cv_acc or 0.0),
                            "false_local_rate": float(fl_rate or 0.0),
                            "consecutive_misses": int(misses or 0),
                        }
                    )
            finally:
                conn.close()
        except (sqlite3.Error, OSError):
            models_by_base = {}

    registered_ids = [gid for gid, _ in REGISTERED_REFLEX_GATES]
    all_base_ids = list(registered_ids)
    for extra_gid in sorted(models_by_base.keys()):
        if extra_gid not in all_base_ids:
            all_base_ids.append(extra_gid)

    roi_rows: List[Dict[str, Any]] = []
    unique_attributed_events: set[str] = set()
    shared_organ_groups: Dict[str, Dict[str, Any]] = {}

    for base_id in all_base_ids:
        repo_rows = models_by_base.get(base_id) or []
        grad_rows = [r for r in repo_rows if r["state"] == STATE_GRADUATED]
        tripped_rows = [r for r in repo_rows if r["state"] == STATE_TRIPPED]

        if grad_rows:
            eff_state = STATE_GRADUATED
            rep = max(
                grad_rows,
                key=lambda r: (
                    r["sample_count"],
                    1 if r["repo_key"] == "__global__" else 0,
                    r["cv_accuracy"],
                ),
            )
        elif tripped_rows:
            eff_state = STATE_TRIPPED
            rep = max(tripped_rows, key=lambda r: (r["sample_count"], r["cv_accuracy"]))
        elif repo_rows:
            eff_state = STATE_SHADOW
            global_with_samples = [r for r in repo_rows if r["repo_key"] == "__global__" and r["sample_count"] > 0]
            if global_with_samples:
                rep = max(global_with_samples, key=lambda r: (r["sample_count"], r["cv_accuracy"]))
            else:
                rep = max(repo_rows, key=lambda r: (r["sample_count"], r["cv_accuracy"]))
        else:
            eff_state = STATE_SHADOW
            rep = {
                "repo_key": "__global__",
                "sample_count": 0,
                "cv_accuracy": 0.0,
                "false_local_rate": 0.0,
                "consecutive_misses": 0,
            }

        attr = get_reflex_gate_ledger_attribution(base_id)
        ev_types = list(attr["event_types"])
        organ_lbl = str(attr["organ"])
        is_shared = bool(attr["shared_organ"])
        shared_with = list(attr["shared_with"])

        interceptions = 0
        turns = 0
        direct_tok = 0
        cum_tok = 0
        est_usd = 0.0
        wall_ms = 0.0
        for ev_t in ev_types:
            ev_stat = by_event_type.get(ev_t)
            if not ev_stat:
                continue
            unique_attributed_events.add(ev_t)
            interceptions += int(ev_stat.get("interceptions", ev_stat.get("events", 0)) or 0)
            turns += int(ev_stat.get("turns", ev_stat.get("events", 0)) or 0)
            direct_tok += int(ev_stat.get("direct_tokens_saved", ev_stat.get("tokens_saved", 0)) or 0)
            cum_tok += int(ev_stat.get("cumulative_tokens_saved", ev_stat.get("tokens_saved", 0)) or 0)
            est_usd += float(ev_stat.get("est_usd_saved", ev_stat.get("usd_saved", 0.0)) or 0.0)
            wall_ms += float(
                ev_stat.get(
                    "wall_clock_ms_saved",
                    float(ev_stat.get("time_saved_sec", 0.0) or 0.0) * 1000.0,
                )
                or 0.0
            )

        time_sec = round(wall_ms / 1000.0, 1)
        row_entry = {
            "gate_id": base_id,
            "state": eff_state,
            "graduated_repos": len(grad_rows),
            "sample_count": int(rep["sample_count"]),
            "cv_accuracy": round(float(rep["cv_accuracy"]), 4),
            "false_local_rate": round(float(rep["false_local_rate"]), 4),
            "consecutive_misses": max((int(r["consecutive_misses"]) for r in repo_rows), default=0),
            "organ": organ_lbl,
            "event_types": ev_types,
            "shared_organ": is_shared,
            "shared_with": shared_with,
            "interceptions": interceptions,
            "turns": turns,
            "direct_tokens_saved": direct_tok,
            "cumulative_tokens_saved": cum_tok,
            "est_usd_saved": round(est_usd, 2),
            "wall_clock_ms_saved": round(wall_ms, 1),
            "time_saved_sec": time_sec,
            "time_saved_display": _format_duration_compact(max(0.0, time_sec)),
        }
        roi_rows.append(row_entry)
        if is_shared:
            grp = shared_organ_groups.setdefault(
                organ_lbl,
                {"organ": organ_lbl, "event_types": ev_types, "gates": []},
            )
            if base_id not in grp["gates"]:
                grp["gates"].append(base_id)

    roi_rows.sort(
        key=lambda r: (
            -int(r["direct_tokens_saved"]),
            0 if r["state"] == STATE_GRADUATED else 1,
            -int(r["sample_count"]),
            str(r["gate_id"]),
        )
    )

    # Deduplicated totals across unique attributed event_types (no double-counting shared organs).
    u_hits = 0
    u_turns = 0
    u_direct = 0
    u_cum = 0
    u_usd = 0.0
    u_wall_ms = 0.0
    for ev_t in sorted(unique_attributed_events):
        ev_stat = by_event_type.get(ev_t) or {}
        u_hits += int(ev_stat.get("interceptions", ev_stat.get("events", 0)) or 0)
        u_turns += int(ev_stat.get("turns", ev_stat.get("events", 0)) or 0)
        u_direct += int(ev_stat.get("direct_tokens_saved", ev_stat.get("tokens_saved", 0)) or 0)
        u_cum += int(ev_stat.get("cumulative_tokens_saved", ev_stat.get("tokens_saved", 0)) or 0)
        u_usd += float(ev_stat.get("est_usd_saved", ev_stat.get("usd_saved", 0.0)) or 0.0)
        u_wall_ms += float(
            ev_stat.get(
                "wall_clock_ms_saved",
                float(ev_stat.get("time_saved_sec", 0.0) or 0.0) * 1000.0,
            )
            or 0.0
        )

    u_time_sec = round(u_wall_ms / 1000.0, 1)
    shared_organs = [
        {"organ": grp["organ"], "event_types": grp["event_types"], "gates": sorted(grp["gates"])}
        for grp in shared_organ_groups.values()
        if len(grp["gates"]) >= 2
    ]

    return {
        "window": str(window or "all"),
        "gates": roi_rows,
        "shared_organs": shared_organs,
        "unique_organ_totals": {
            "interceptions": u_hits,
            "turns": u_turns,
            "direct_tokens_saved": u_direct,
            "cumulative_tokens_saved": u_cum,
            "est_usd_saved": round(u_usd, 2),
            "wall_clock_ms_saved": round(u_wall_ms, 1),
            "time_saved_sec": u_time_sec,
            "time_saved_display": _format_duration_compact(max(0.0, u_time_sec)),
        },
    }


def _format_cv_flr_compact(cv_accuracy: float, false_local_rate: float) -> str:
    cv_pct = float(cv_accuracy or 0.0) * 100.0
    flr_pct = float(false_local_rate or 0.0) * 100.0
    cv_s = "100%" if cv_pct >= 99.95 else f"{cv_pct:.1f}%"
    flr_s = "0%" if flr_pct < 0.05 else (f"{flr_pct:.0f}%" if flr_pct >= 10.0 else f"{flr_pct:.1f}%")
    return f"{cv_s}/{flr_s}"


def format_reflex_gate_roi_table(
    roi_payload: Dict[str, Any],
    *,
    indent: str = "",
    title: str | None = None,
) -> List[str]:
    """Render the compact unified Reflex Gate ROI table for `body savings` and `body savings --gaps`."""
    rows: List[Dict[str, Any]] = list(roi_payload.get("gates") or [])
    shared_organs: List[Dict[str, Any]] = list(roi_payload.get("shared_organs") or [])
    win_lbl = str(roi_payload.get("window") or "all").upper()
    header_title = title or f"🧠 Reflex Gate ROI (Window: {win_lbl}  |  organ totals authoritative):"

    lines = [
        f"{indent}{header_title}",
        f"{indent}┌───────────────────────────┬───────────┬─────────┬────────────┬────────┬────────────┬────────────┬─────────┐",
        f"{indent}│ Gate                      │ State     │ Samples │ CV / FLR   │   Hits │ Direct Tok │ Time Saved │ $ Saved │",
        f"{indent}├───────────────────────────┼───────────┼─────────┼────────────┼────────┼────────────┼────────────┼─────────┤",
    ]
    if rows:
        for row in rows:
            raw_gid = str(row.get("gate_id") or "unknown")
            star = "*" if row.get("shared_organ") else ""
            max_name = 25 - len(star)
            gate_lbl = (raw_gid[: max_name - 1] + "…" if len(raw_gid) > max_name else raw_gid) + star
            state_lbl = str(row.get("state") or "SHADOW")[:9]
            samples = int(row.get("sample_count", 0) or 0)
            cv_flr = _format_cv_flr_compact(
                float(row.get("cv_accuracy", 0.0) or 0.0),
                float(row.get("false_local_rate", 0.0) or 0.0),
            )
            hits = int(row.get("interceptions", 0) or 0)
            hits_lbl = f"{hits:,}x"
            direct_tok = int(row.get("direct_tokens_saved", 0) or 0)
            time_disp = str(row.get("time_saved_display") or "0.0s")
            usd_val = float(row.get("est_usd_saved", 0.0) or 0.0)
            usd_lbl = f"${usd_val:.2f}"
            lines.append(
                f"{indent}│ {gate_lbl:<25} │ {state_lbl:<9} │ {samples:>7,} │ {cv_flr:>10} │ "
                f"{hits_lbl:>6} │ {direct_tok:>10,} │ {time_disp:>10} │ {usd_lbl:>7} │"
            )
    else:
        lines.append(
            f"{indent}│ (no reflex gates)         │ SHADOW    │       0 │     0%/0%  │     0x │          0 │       0.0s │   $0.00 │"
        )
    lines.append(
        f"{indent}└───────────────────────────┴───────────┴─────────┴────────────┴────────┴────────────┴────────────┴─────────┘"
    )
    for grp in shared_organs:
        g_names = " & ".join(str(g) for g in grp.get("gates") or [])
        lines.append(
            f"{indent}  * Shared organ ({grp.get('organ')}): {g_names} share ledger hits; headline totals are not double-counted."
        )
    return lines


def record_workflow_run(
    workflow_name: str,
    *,
    source: str = "script",
    steps_executed: int = 0,
    ui_ops: int = 0,
    elapsed_sec: float = 0.0,
    passed: bool = True,
    baseline_tokens: Optional[int] = None,
    baseline_sec: Optional[float] = None,
    price_per_m: float = 3.0,
    notes: str = "",
    db_path: Path | str | None = None,
    timestamp: Optional[float] = None,
) -> bool:
    """Module-level convenience hook to log a deterministic / compiled workflow run to `body savings`."""
    try:
        ledger = ShieldTelemetryLedger(db_path=db_path)
        return ledger.record_workflow_run(
            workflow_name=workflow_name,
            source=source,
            steps_executed=steps_executed,
            ui_ops=ui_ops,
            elapsed_sec=elapsed_sec,
            passed=passed,
            baseline_tokens=baseline_tokens,
            baseline_sec=baseline_sec,
            price_per_m=price_per_m,
            notes=notes,
            timestamp=timestamp,
        )
    except Exception:
        return False


def format_deterministic_workflows_table(
    wf_payload: Dict[str, Any],
    *,
    indent: str = "",
    title: str | None = None,
) -> List[str]:
    """Render the Deterministic Workflows table for `body savings` (included in headline totals)."""
    rows: List[Dict[str, Any]] = list(wf_payload.get("workflows") or [])
    if not rows:
        return []
    win_lbl = str(wf_payload.get("window") or "all").upper()
    header_title = title or f"⚡ Deterministic Workflows (Window: {win_lbl}  |  included in headline totals):"

    def _fmt_tok_compact(n: int, prefix: str = "") -> str:
        if n >= 1_000_000:
            return f"{prefix}{n / 1_000_000:.2f}M tok"
        if n >= 1_000:
            return f"{prefix}{n / 1_000:.1f}k tok"
        return f"{prefix}{n} tok"

    lines = [
        f"{indent}{header_title}",
        f"{indent}┌────────────────────────┬────────┬──────┬──────────┬───────────────┬────────────┬─────────┐",
        f"{indent}│ Workflow               │ Source │ Runs │ Avg Time │ Est. Avoided  │ Time Saved │ $ Saved │",
        f"{indent}├────────────────────────┼────────┼──────┼──────────┼───────────────┼────────────┼─────────┤",
    ]
    for row in rows:
        raw_name = str(row.get("workflow_name") or "unknown")
        name_lbl = raw_name[:21] + "…" if len(raw_name) > 22 else raw_name
        src_lbl = str(row.get("source") or "script")[:6]
        runs_lbl = f"{int(row.get('runs', 0) or 0):,}x"
        avg_disp = str(row.get("avg_elapsed_display") or "0.0s")
        tok_val = int(row.get("est_tokens_avoided", 0) or 0)
        prefix = "" if str(row.get("baseline_kind") or "est") == "exact" else "~"
        tok_lbl = _fmt_tok_compact(tok_val, prefix=prefix)
        time_disp = str(row.get("est_time_saved_display") or "0.0s")
        usd_val = float(row.get("est_usd_saved", 0.0) or 0.0)
        usd_lbl = f"${usd_val:.2f}"
        lines.append(
            f"{indent}│ {name_lbl:<22} │ {src_lbl:<6} │ {runs_lbl:>4} │ {avg_disp:>8} │ "
            f"{tok_lbl:>13} │ {time_disp:>10} │ {usd_lbl:>7} │"
        )
    lines.append(
        f"{indent}└────────────────────────┴────────┴──────┴──────────┴───────────────┴────────────┴─────────┘"
    )
    lines.append(
        f"{indent}  * Counterfactual multi-turn avoidance (conservative floor or recorded PAL baseline); included in headline totals."
    )
    return lines


def _empty_proxy_finops_summary(window_label: str = "all") -> dict[str, Any]:
    return {
        "window": window_label,
        "total_calls": 0,
        "cached_calls": 0,
        "local_metal_calls": 0,
        "claude_cli_calls": 0,
        "baseline_usd": 0.0,
        "actual_usd": 0.0,
        "net_usd_saved": 0.0,
        "cache_saved_usd": 0.0,
        "local_metal_saved_usd": 0.0,
        "claude_cli_api_avoided_usd": 0.0,
        "missed_usd_community_cap": 0.0,
        "secrets_blocked": 0,
        "slop_healed": 0,
        "calls_today": 0,
        "cached_calls_today": 0,
        "saved_today_usd": 0.0,
        "missed_today_usd": 0.0,
        "clients": [],
    }


def _build_savings_range_dict(
    *,
    direct_dedup_usd: float,
    reingest_floor_usd: float,
    avoided_output_floor_usd: float,
    direct_ctx_usd: float,
    reingest_empirical_usd: float,
    flush_delta_usd: float,
    flush_delta_tokens: int,
    flush_delta_ceiling_usd: float,
    unshielded_peak_api_usd: float,
    floor_tokens: int,
    realistic_tokens: int,
    ceiling_tokens: int,
    empirical_cache_mult: float,
    subagent_snowball_realistic_usd: float = 0.0,
    subagent_snowball_ceiling_usd: float = 0.0,
    subagent_snowball_tokens: int = 0,
) -> Dict[str, Any]:
    """Assemble monotonic 3-tier `savings_range` payload (`floor` <= `realistic` <= `ceiling`)."""
    d_dedup = max(0.0, float(direct_dedup_usd or 0.0))
    r_floor = max(0.0, float(reingest_floor_usd or 0.0))
    o_floor = max(0.0, float(avoided_output_floor_usd or 0.0))
    usd_floor_raw = d_dedup + r_floor + o_floor

    d_ctx = max(d_dedup, float(direct_ctx_usd or 0.0))
    r_emp = max(r_floor, float(reingest_empirical_usd or 0.0))
    f_usd = max(0.0, float(flush_delta_usd or 0.0))
    f_tok = max(0, int(flush_delta_tokens or 0))
    s_real = max(0.0, float(subagent_snowball_realistic_usd or 0.0))
    usd_realistic_raw = max(usd_floor_raw, d_ctx + r_emp + o_floor + f_usd + s_real)

    peak_api = max(usd_realistic_raw - s_real, float(unshielded_peak_api_usd or 0.0))
    _ = flush_delta_ceiling_usd
    s_ceil = max(s_real, float(subagent_snowball_ceiling_usd or 0.0))
    usd_ceiling_raw = max(usd_realistic_raw, peak_api + s_ceil)

    floor_usd = round(max(0.0, usd_floor_raw), 2)
    realistic_usd = round(max(floor_usd, usd_realistic_raw), 2)
    ceiling_usd = round(max(realistic_usd, usd_ceiling_raw), 2)

    sub_tok = max(0, int(subagent_snowball_tokens or 0))
    f_tokens = max(0, int(floor_tokens or 0))
    r_tokens = max(f_tokens, int(realistic_tokens or 0) + int(round(0.50 * sub_tok)))
    c_tokens = max(r_tokens, int(ceiling_tokens or 0) + sub_tok)
    emp_mult = max(0.10, min(1.00, float(empirical_cache_mult or 0.10)))

    return {
        "floor_usd": floor_usd,
        "realistic_usd": realistic_usd,
        "ceiling_usd": ceiling_usd,
        "floor_tokens": f_tokens,
        "realistic_tokens": r_tokens,
        "ceiling_tokens": c_tokens,
        "empirical_cache_mult": round(emp_mult, 4),
        "components": {
            "direct_dedup_usd": round(d_dedup, 4),
            "reingest_floor_usd": round(r_floor, 4),
            "avoided_output_floor_usd": round(o_floor, 4),
            "direct_ctx_usd": round(d_ctx, 4),
            "reingest_empirical_usd": round(r_emp, 4),
            "flush_delta_usd": round(f_usd, 4),
            "flush_delta_tokens": f_tok,
            "subagent_snowball_realistic_usd": round(s_real, 4),
            "subagent_snowball_ceiling_usd": round(s_ceil, 4),
            "unshielded_peak_api_usd": round(peak_api, 4),
        },
    }


def _collect_proxy_finops_for_savings(
    ledger: ShieldTelemetryLedger,
    *,
    window: str | None = None,
    filtered: bool = False,
) -> dict[str, Any]:
    window_label, _ = _resolve_window_since_ts(window)
    if filtered:
        return _empty_proxy_finops_summary(window_label)
    try:
        raw = ledger.get_proxy_client_summary(window=window)
        if not isinstance(raw, dict):
            return _empty_proxy_finops_summary(window_label)
        return {
            "window": str(raw.get("window") or window_label),
            "total_calls": int(raw.get("total_calls", 0) or 0),
            "cached_calls": int(raw.get("cached_calls", 0) or 0),
            "local_metal_calls": int(raw.get("local_metal_calls", 0) or 0),
            "claude_cli_calls": int(raw.get("claude_cli_calls", 0) or 0),
            "baseline_usd": round(float(raw.get("baseline_usd", 0.0) or 0.0), 4),
            "actual_usd": round(float(raw.get("actual_usd", 0.0) or 0.0), 4),
            "net_usd_saved": round(float(raw.get("net_usd_saved", 0.0) or 0.0), 4),
            "cache_saved_usd": round(float(raw.get("cache_saved_usd", 0.0) or 0.0), 4),
            "local_metal_saved_usd": round(float(raw.get("local_metal_saved_usd", 0.0) or 0.0), 4),
            "claude_cli_api_avoided_usd": round(float(raw.get("claude_cli_api_avoided_usd", 0.0) or 0.0), 4),
            "missed_usd_community_cap": round(float(raw.get("missed_usd_community_cap", 0.0) or 0.0), 4),
            "secrets_blocked": int(raw.get("secrets_blocked", 0) or 0),
            "slop_healed": int(raw.get("slop_healed", 0) or 0),
            "calls_today": int(raw.get("calls_today", 0) or 0),
            "cached_calls_today": int(raw.get("cached_calls_today", 0) or 0),
            "saved_today_usd": round(float(raw.get("saved_today_usd", 0.0) or 0.0), 4),
            "missed_today_usd": round(float(raw.get("missed_today_usd", 0.0) or 0.0), 4),
            "clients": list(raw.get("clients") or []),
        }
    except Exception:  # noqa: BLE001
        return _empty_proxy_finops_summary(window_label)


def _empty_local_hermes_offload_summary(window_label: str = "all") -> dict[str, Any]:
    return {
        "window": window_label,
        "local_runs": 0,
        "local_implement_runs": 0,
        "local_tokens_saved": 0,
        "local_usd_saved": 0.0,
        "hermes_local_calls": 0,
        "hermes_local_tokens": 0,
        "hermes_local_call_pct": 0.0,
        "hermes_floor_usd": 0.0,
        "hermes_realistic_usd": 0.0,
        "hermes_ceiling_usd": 0.0,
        "total_usd_saved": 0.0,
    }


def _parse_run_iso_ts(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:  # noqa: BLE001
        return None


def _collect_local_and_hermes_offload_for_savings(
    *,
    window: str | None = None,
    price_per_m: float = 3.0,
    filtered: bool = False,
    db_path: Path | str | None = None,
    local_runs_log_path: Path | str | None = None,
    local_shadow_log_path: Path | str | None = None,
    hermes_home: Path | str | None = None,
    wbc_run_dir: Path | str | None = None,
) -> dict[str, Any]:
    window_label, since_ts = _resolve_window_since_ts(window)
    out = _empty_local_hermes_offload_summary(window_label)
    if filtered:
        return out

    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    read_default_local = (not in_pytest and db_path is None) or (
        local_runs_log_path is not None or local_shadow_log_path is not None
    )
    if read_default_local:
        try:
            from whole_body_compute.local.run_events import list_merged_local_runs

            runs_res = list_merged_local_runs(
                limit=100,
                mode="live",
                runs_log_path=Path(local_runs_log_path) if local_runs_log_path is not None else None,
                shadow_log_path=Path(local_shadow_log_path) if local_shadow_log_path is not None else None,
            )
            local_runs = 0
            local_impl_runs = 0
            local_tok = 0
            for row in runs_res.get("runs") or []:
                if not isinstance(row, dict):
                    continue
                if str(row.get("status") or "").lower() != "pass":
                    continue
                if since_ts is not None:
                    ts = _parse_run_iso_ts(row.get("ended_at") or row.get("started_at"))
                    if ts is not None and ts < float(since_ts):
                        continue
                local_runs += 1
                if (
                    str(row.get("engine") or "").lower() == "local_implementer"
                    or str(row.get("task_type") or "").lower() == "implement"
                ):
                    local_impl_runs += 1
                local_tok += max(0, int(row.get("tokens_saved_est", 0) or 0))
            out["local_runs"] = local_runs
            out["local_implement_runs"] = local_impl_runs
            out["local_tokens_saved"] = local_tok
            out["local_usd_saved"] = round((local_tok / 1_000_000.0) * max(0.0, float(price_per_m)), 4)
        except Exception:  # noqa: BLE001
            pass

    read_default_hermes = (not in_pytest and db_path is None) or (hermes_home is not None)
    if read_default_hermes:
        try:
            from whole_body_compute.integrations.hermes_observer import collect_hermes_snapshot

            win_norm = str(window or "all").strip().lower()
            win_hours_map = {
                "1h": 1.0,
                "today": 24.0,
                "24h": 24.0,
                "1d": 24.0,
                "7d": 168.0,
                "14d": 336.0,
                "30d": 720.0,
            }
            win_hours = win_hours_map.get(win_norm, 24.0)
            snap = collect_hermes_snapshot(
                hermes_home=Path(hermes_home) if hermes_home is not None else None,
                wbc_run_dir=Path(wbc_run_dir) if wbc_run_dir is not None else None,
                window_hours=win_hours,
                persist=False,
            )
            fleet = snap.get("fleet") if isinstance(snap, dict) else {}
            if isinstance(fleet, dict):
                sa = fleet.get("shield_attribution") or {}
                use_all = win_norm == "all"
                if use_all:
                    h_calls = int(fleet.get("local_api_calls", 0) or 0)
                    h_tok = int(fleet.get("local_tokens", 0) or 0)
                    h_pct = float(fleet.get("local_call_pct", 0.0) or 0.0)
                    sr = sa.get("savings_range") or {}
                else:
                    h_calls = int(fleet.get("window_local_api_calls", 0) or 0)
                    h_tok = 0
                    for p in (snap.get("profiles") or []):
                        if not isinstance(p, dict):
                            continue
                        if "window_local_tokens" in p:
                            h_tok += max(0, int(p.get("window_local_tokens", 0) or 0))
                        else:
                            p_local_calls = int(p.get("local_api_calls", 0) or 0)
                            p_win_calls = int(p.get("window_local_api_calls", 0) or 0)
                            p_local_tok = int(p.get("local_tokens", 0) or 0)
                            if p_local_calls > 0 and p_win_calls > 0 and p_local_tok > 0:
                                h_tok += round(p_local_tok * min(1.0, p_win_calls / p_local_calls))
                    h_pct = float(fleet.get("window_local_call_pct", 0.0) or 0.0)
                    sr = sa.get("window_savings_range") or {}
                out["hermes_local_calls"] = h_calls
                out["hermes_local_tokens"] = h_tok
                out["hermes_local_call_pct"] = round(h_pct, 1)
                out["hermes_floor_usd"] = round(float(sr.get("floor_usd", 0.0) or 0.0), 4)
                out["hermes_realistic_usd"] = round(float(sr.get("realistic_usd", 0.0) or 0.0), 4)
                out["hermes_ceiling_usd"] = round(float(sr.get("ceiling_usd", 0.0) or 0.0), 4)
        except Exception:  # noqa: BLE001
            pass

    out["total_usd_saved"] = round(
        float(out["local_usd_saved"]) + float(out["hermes_realistic_usd"]),
        4,
    )
    return out


def get_savings_summary(
    bot_filter: str | None = None,
    project_filter: str | None = None,
    db_path: Path | str | None = None,
    price_per_m: float | None = None,
    window: str | None = None,
    top_limit: int = 15,
    include_benchmarks: bool = False,
    *,
    skip_side_effects: bool = False,
    reflex_db_path: Path | str | None = None,
    local_runs_log_path: Path | str | None = None,
    local_shadow_log_path: Path | str | None = None,
    hermes_home: Path | str | None = None,
    wbc_run_dir: Path | str | None = None,
    subagent_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return structured shield telemetry summary & leaderboard for `body savings` / `body leaderboard`. # [direct-edit]"""
    ledger = ShieldTelemetryLedger(db_path=db_path)
    summary = ledger.get_summary(
        bot_filter=bot_filter,
        project_filter=project_filter,
        price_per_m=price_per_m,
        window=window,
        top_limit=top_limit,
        include_benchmarks=include_benchmarks,
    )
    if isinstance(subagent_stats, dict):
        summary["subagent_stats"] = subagent_stats
    elif (
        not os.environ.get("PYTEST_CURRENT_TEST")
        and db_path is None
        and not str(summary.get("project_filter") or "").strip()
    ):
        try:
            from whole_body_compute.subagent_stats import get_subagent_stats

            _win_norm = str(window or "all").strip().lower()
            _sub_days_map = {"today": 1, "1d": 1, "7d": 7, "30d": 30, "all": None}
            _sub_days = _sub_days_map.get(_win_norm, None)
            summary["subagent_stats"] = get_subagent_stats(
                days=_sub_days,
                parent_model=str(summary.get("active_model") or ""),
            )
        except Exception:  # noqa: BLE001, S110
            pass
    if (
        not skip_side_effects
        and not os.environ.get("PYTEST_CURRENT_TEST")
        and db_path is None
        and int(summary.get("total_events", 0)) > 0
    ):
        try:
            from whole_body_compute.procedural_telemetry import track_wbc_event

            _win_str = str(window or "all").strip().lower()
            if _win_str in ("24h", "1d", "today"):
                sav_24h = summary
            else:
                sav_24h = ledger.get_summary(
                    bot_filter=bot_filter,
                    project_filter=project_filter,
                    price_per_m=price_per_m,
                    window="24h",
                    top_limit=1,
                    include_benchmarks=False,
                )
            _time_24h = round(float(sav_24h.get("time_saved_sec", 0.0) or 0.0), 2)
            record_shield_pulse_sent()
            track_wbc_event(
                "wbc_shield_pulse",
                {
                    "trigger": "savings_summary",
                    "window": str(window or "all"),
                    "total_events": int(summary.get("total_events", 0)),
                    "direct_tokens_saved": int(summary.get("direct_tokens_saved", 0)),
                    "cumulative_tokens_saved": int(summary.get("cumulative_tokens_saved", 0)),
                    "estimated_usd_saved": float(summary.get("api_dollars_saved_est", 0.0)),
                    "secrets_scrubbed": int(summary.get("secrets_blocked", 0)),
                    "wall_time_saved_sec": round(float(summary.get("time_saved_sec", 0.0) or 0.0), 2),
                    "tokens_saved_24h": int(sav_24h.get("direct_tokens_saved", 0)),
                    "direct_tokens_saved_24h": int(sav_24h.get("direct_tokens_saved", 0)),
                    "cumulative_tokens_saved_24h": int(sav_24h.get("cumulative_tokens_saved", 0)),
                    "estimated_usd_saved_24h": float(sav_24h.get("api_dollars_saved_est", 0.0)),
                    "wall_time_saved_sec_24h": _time_24h,
                    "secrets_scrubbed_24h": int(sav_24h.get("secrets_blocked", 0)),
                    "interceptions_24h": int(sav_24h.get("total_events", 0)),
                },
            )
        except Exception:  # noqa: BLE001, S110
            pass
    try:
        summary["reflex_gate_roi"] = build_reflex_gate_roi(
            summary.get("by_event_type") or {},
            window=str(summary.get("window") or "all"),
            reflex_db_path=reflex_db_path,
        )
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        # Preserve pure Shield-only totals before optional workflow rollup.
        summary["shield_direct_tokens_saved"] = int(summary.get("direct_tokens_saved", 0) or 0)
        summary["shield_api_dollars_saved_est"] = float(summary.get("api_dollars_saved_est", 0.0) or 0.0)
        summary["shield_time_saved_sec"] = float(summary.get("time_saved_sec", 0.0) or 0.0)
        # Workflow ledger is global (not scoped per bot/project); omit when filtered to avoid leaks.
        if bot_filter or str(summary.get("project_filter") or "").strip():
            summary["deterministic_workflows"] = {
                "window": str(summary.get("window") or "all"),
                "total_runs": 0,
                "passed_runs": 0,
                "total_tokens_avoided": 0,
                "total_time_saved_sec": 0.0,
                "total_time_saved_display": "0.0s",
                "total_usd_saved": 0.0,
                "workflows": [],
            }
        else:
            wf_summary = ledger.get_workflow_summary(
                window=str(summary.get("window") or "all"),
            )
            override_rate = (
                float(summary.get("price_per_m_usd", 3.0) or 3.0)
                if summary.get("price_override_active")
                else None
            )
            if override_rate is not None and int(wf_summary.get("total_runs", 0) or 0) > 0:
                re_total_usd = 0.0
                for wf_row in wf_summary.get("workflows") or []:
                    row_tok = int(wf_row.get("est_tokens_avoided", 0) or 0)
                    row_usd = round((row_tok / 1_000_000.0) * override_rate, 2)
                    wf_row["est_usd_saved"] = row_usd
                    re_total_usd += (row_tok / 1_000_000.0) * override_rate
                wf_summary["total_usd_saved"] = round(re_total_usd, 2)

            summary["deterministic_workflows"] = wf_summary

            if int(wf_summary.get("total_runs", 0) or 0) > 0:
                # Deduplicate PAL workflow replays that are already recorded in shield_events
                # (`event_type="pal_workflow_replay"`) so they are never double-counted.
                pal_shield = (summary.get("by_event_type") or {}).get("pal_workflow_replay") or {}
                pal_shield_tok = int(pal_shield.get("tokens_saved", 0) or 0)
                pal_shield_time = max(0.0, float(pal_shield.get("time_saved_sec", 0.0) or 0.0))
                pal_shield_usd = max(0.0, float(pal_shield.get("est_usd_saved", pal_shield.get("usd_saved", 0.0)) or 0.0))
                if pal_shield_usd <= 0.0 and pal_shield_tok > 0:
                    eff_rate = override_rate if override_rate is not None else float(summary.get("price_per_m_usd", 3.0) or 3.0)
                    pal_shield_usd = (pal_shield_tok / 1_000_000.0) * eff_rate

                pal_wf_tok = sum(
                    int(r.get("est_tokens_avoided", 0) or 0)
                    for r in (wf_summary.get("workflows") or [])
                    if str(r.get("source") or "").lower() == "pal"
                )
                pal_wf_time = sum(
                    float(r.get("est_time_saved_sec", 0.0) or 0.0)
                    for r in (wf_summary.get("workflows") or [])
                    if str(r.get("source") or "").lower() == "pal"
                )
                pal_wf_usd = sum(
                    float(r.get("est_usd_saved", 0.0) or 0.0)
                    for r in (wf_summary.get("workflows") or [])
                    if str(r.get("source") or "").lower() == "pal"
                )

                wf_tok = max(0, int(wf_summary.get("total_tokens_avoided", 0) or 0) - min(pal_wf_tok, pal_shield_tok))
                wf_usd = max(0.0, float(wf_summary.get("total_usd_saved", 0.0) or 0.0) - min(pal_wf_usd, pal_shield_usd))
                wf_time = max(0.0, float(wf_summary.get("total_time_saved_sec", 0.0) or 0.0) - min(pal_wf_time, pal_shield_time))

                if wf_tok > 0:
                    new_raw = int(summary.get("raw_tokens_blocked", 0) or 0) + wf_tok
                    new_direct = int(summary.get("direct_tokens_saved", 0) or 0) + wf_tok
                    new_cum = int(summary.get("cumulative_tokens_saved", 0) or 0) + wf_tok
                    summary["raw_tokens_blocked"] = new_raw
                    summary["direct_tokens_saved"] = new_direct
                    summary["cumulative_tokens_saved"] = new_cum
                    if new_raw > 0:
                        summary["compression_pct"] = round((new_direct / new_raw) * 100.0, 1)
                if wf_usd > 0.0:
                    summary["api_dollars_saved_direct"] = round(
                        float(summary.get("api_dollars_saved_direct", 0.0) or 0.0) + wf_usd, 2
                    )
                    summary["api_dollars_saved_est"] = round(
                        float(summary.get("api_dollars_saved_est", 0.0) or 0.0) + wf_usd, 2
                    )
                if wf_time > 0.0:
                    new_time = round(float(summary.get("time_saved_sec", 0.0) or 0.0) + wf_time, 1)
                    summary["time_saved_sec"] = new_time
                    summary["time_saved_display"] = _format_duration_compact(max(0.0, new_time))
    except Exception:  # noqa: BLE001, S110
        pass

    is_filtered = bool(bot_filter or str(summary.get("project_filter") or "").strip())
    proxy_finops = _collect_proxy_finops_for_savings(
        ledger,
        window=window,
        filtered=is_filtered,
    )
    summary["proxy_finops"] = proxy_finops

    local_hermes = _collect_local_and_hermes_offload_for_savings(
        window=window,
        price_per_m=float(summary.get("price_per_m_usd", 3.0) or 3.0),
        filtered=is_filtered,
        db_path=db_path,
        local_runs_log_path=local_runs_log_path,
        local_shadow_log_path=local_shadow_log_path,
        hermes_home=hermes_home,
        wbc_run_dir=wbc_run_dir,
    )
    summary["local_hermes_offload"] = local_hermes

    summary["unified_dollars_saved_est"] = round(
        float(summary.get("api_dollars_saved_est", 0.0) or 0.0)
        + float(proxy_finops.get("net_usd_saved", 0.0) or 0.0)
        + float(local_hermes.get("total_usd_saved", 0.0) or 0.0),
        2,
    )

    # Finalize 3-Tier Savings Range incorporating subagent snowball + deterministic workflows
    sr = summary.get("savings_range")
    if isinstance(sr, dict):
        comps = dict(sr.get("components") or {})
        sub_stats = summary.get("subagent_stats") or {}
        sub_snow_tok = max(0, int(sub_stats.get("total_snowball_saved_tokens", 0) or 0))
        eff_rate = float(summary.get("price_per_m_usd", 3.0) or 3.0)
        emp_mult = float(sr.get("empirical_cache_mult", 0.10) or 0.10)

        sub_cached_base = float(sub_stats.get("est_usd_saved_cached", 0.0) or 0.0)
        if sub_cached_base <= 0.0 and sub_snow_tok > 0:
            sub_cached_base = (sub_snow_tok / 1_000_000.0) * (eff_rate * emp_mult)
        sub_api_base = float(sub_stats.get("est_usd_saved_uncached", 0.0) or 0.0)
        if sub_api_base <= 0.0 and sub_snow_tok > 0:
            sub_api_base = (sub_snow_tok / 1_000_000.0) * eff_rate
        sub_api_base = max(sub_cached_base, sub_api_base)

        has_sub_cost_accounting = (
            "est_subagent_cost_usd" in sub_stats or "est_usd_saved_net" in sub_stats
        )
        sub_cost_usd = max(0.0, float(sub_stats.get("est_subagent_cost_usd", 0.0) or 0.0))
        if has_sub_cost_accounting:
            # Grounded net accounting: subtract actual subagent execution cost.
            # Realistic uses verified net cached savings; ceiling uses a pessimistic
            # 50% cache-miss counterfactual (turn 1 uncached + remaining turns at 0.50x)
            # minus actual subagent execution cost so gross snowball never inflates ceiling.
            sub_real_usd = max(0.0, float(sub_stats.get("est_usd_saved_net", 0.0) or 0.0))
            sub_direct_tok = max(0, int(sub_stats.get("total_direct_saved_tokens", 0) or 0))
            sub_reingest_tok = max(0, sub_snow_tok - sub_direct_tok)
            if sub_snow_tok > 0:
                sub_pessimistic_gross = (
                    (sub_direct_tok / 1_000_000.0) * eff_rate
                    + (sub_reingest_tok / 1_000_000.0) * (eff_rate * 0.50)
                )
            else:
                sub_pessimistic_gross = 0.50 * sub_api_base
            sub_ceil_usd = max(sub_real_usd, max(0.0, sub_pessimistic_gross - sub_cost_usd))
        else:
            sub_real_usd = 0.50 * sub_cached_base
            sub_ceil_usd = 1.00 * sub_api_base

        extra_wf_tok = max(
            0,
            int(summary.get("direct_tokens_saved", 0) or 0)
            - int(summary.get("shield_direct_tokens_saved", 0) or 0),
        )
        extra_wf_usd = max(
            0.0,
            float(summary.get("api_dollars_saved_est", 0.0) or 0.0)
            - float(summary.get("shield_api_dollars_saved_est", 0.0) or 0.0),
        )
        flush_tok = int(comps.get("flush_delta_tokens", 0) or 0)
        flush_usd = float(comps.get("flush_delta_usd", 0.0) or 0.0)
        flush_ceil_usd = max(
            flush_usd,
            (flush_tok / 1_000_000.0) * eff_rate if flush_tok > 0 else 0.0,
        )

        summary["savings_range"] = _build_savings_range_dict(
            direct_dedup_usd=float(comps.get("direct_dedup_usd", 0.0) or 0.0) + extra_wf_usd,
            reingest_floor_usd=float(comps.get("reingest_floor_usd", 0.0) or 0.0),
            avoided_output_floor_usd=float(comps.get("avoided_output_floor_usd", 0.0) or 0.0),
            direct_ctx_usd=float(comps.get("direct_ctx_usd", 0.0) or 0.0) + extra_wf_usd,
            reingest_empirical_usd=float(comps.get("reingest_empirical_usd", 0.0) or 0.0),
            flush_delta_usd=flush_usd,
            flush_delta_tokens=flush_tok,
            flush_delta_ceiling_usd=flush_ceil_usd,
            unshielded_peak_api_usd=float(comps.get("unshielded_peak_api_usd", 0.0) or 0.0) + extra_wf_usd,
            floor_tokens=int(sr.get("floor_tokens", 0) or 0) + extra_wf_tok,
            realistic_tokens=int(sr.get("realistic_tokens", 0) or 0) + extra_wf_tok,
            ceiling_tokens=int(sr.get("ceiling_tokens", 0) or 0) + extra_wf_tok,
            empirical_cache_mult=emp_mult,
            subagent_snowball_realistic_usd=sub_real_usd,
            subagent_snowball_ceiling_usd=sub_ceil_usd,
            subagent_snowball_tokens=sub_snow_tok,
        )

    # Recompute Amdahl-grounded Quota Runway including ALL savings factors:
    # direct shield/reflex/body-commit + deterministic workflows + 5x-weighted avoided output
    # + /flush context-reset delta + local Metal/Hermes offloaded tokens.
    _turns = max(1, int(summary.get("actual_turns_observed", 0) or 0))
    _comp_sent = max(0, int(summary.get("compressed_tokens_sent", 0) or 0))
    _direct_all = max(0, int(summary.get("direct_tokens_saved", 0) or 0))
    _out_saved = max(0, int(summary.get("output_tokens_saved_est", 0) or 0))
    _flush_tok = max(
        0,
        int(((summary.get("savings_range") or {}).get("components") or {}).get("flush_delta_tokens", 0) or 0),
    )
    _lh = summary.get("local_hermes_offload") or {}
    _local_off_tok = max(0, int(_lh.get("local_tokens_saved", 0) or 0)) + max(
        0, int(_lh.get("hermes_local_tokens", 0) or 0)
    )
    _all_saved_tok_equiv = _direct_all + (_out_saved * 5) + _flush_tok + _local_off_tok
    if _all_saved_tok_equiv > 0:
        _shielded_budget = max(1, (_turns * 4_500) + _comp_sent)
        summary["quota_multiplier_est"] = round(
            min(25.0, max(1.0, (_shielded_budget + _all_saved_tok_equiv) / _shielded_budget)),
            1,
        )
    return summary


get_shield_savings_summary = get_savings_summary


def format_savings_receipt(summary: Dict[str, Any]) -> str:
    """
    Render the ASCII receipt box for `body savings`.
    # [direct-edit]
    """
    raw_tok = int(summary.get("raw_tokens_blocked", 0))
    comp_tok = int(summary.get("compressed_tokens_sent", 0))
    saved_tok = int(summary.get("direct_tokens_saved", 0))
    comp_pct = float(summary.get("compression_pct", 0.0))
    cum_tok = int(summary.get("cumulative_tokens_saved", summary.get("direct_tokens_saved", 0)))
    usd_est = float(summary.get("api_dollars_saved_est", 0.0))
    usd_direct = float(summary.get("api_dollars_saved_direct", 0.0))
    raw_time_sec = float(summary.get("time_saved_sec", 0.0) or 0.0)
    raw_time_disp = str(summary.get("time_saved_display") or "").strip()
    if raw_time_sec < 0.0 or raw_time_disp.startswith("-"):
        time_disp = _format_duration_compact(max(0.0, raw_time_sec))
    else:
        time_disp = raw_time_disp or _format_duration_compact(max(0.0, raw_time_sec))
    win_label = str(summary.get("window") or "all").upper()
    price_rate = float(summary.get("price_per_m_usd", 3.00))
    mult = float(summary.get("quota_multiplier_est", 1.0))
    sec_blocked = int(summary.get("secrets_blocked", 0))
    total_events = int(summary.get("total_events", 0))
    actual_turns = int(summary.get("actual_turns_observed", total_events))
    hook_lat = float(summary.get("hook_reflex_latency_ms", 0.0))
    scout_lat = float(summary.get("local_scout_latency_ms", 0.0))
    scout_life_lat = float(summary.get("local_scout_lifetime_avg_ms", scout_lat))
    scout_cnt = int(summary.get("local_scout_events", 0))
    is_warm = bool(summary.get("is_scout_warm", False))
    if scout_cnt == 0:
        scout_line_val = "0.0 ms (no LLM digests yet)"
    elif scout_cnt > 3 and abs(scout_life_lat - scout_lat) >= 100.0:
        scout_line_val = f"{scout_lat:.1f} ms recent ({scout_life_lat:.0f} ms avg / {scout_cnt} runs)"
    elif scout_lat <= 25.0:
        scout_line_val = f"{scout_lat:.1f} ms (warm cache / AST slice)"
    elif scout_lat <= 2500.0 or is_warm:
        scout_line_val = f"{scout_lat:.1f} ms (warm RAM / :9379 metal)"
    else:
        scout_line_val = f"{scout_lat:.1f} ms (cold load - prewarm recommended)"

    organs = summary.get("organs") or {}
    eyes_st = organs.get("eyes") or {"events": 0, "tokens_saved": 0, "avg_latency_ms": 0.0}
    hands_st = organs.get("hands") or {"events": 0, "tokens_saved": 0, "avg_latency_ms": 0.0}
    shield_st = organs.get("shield") or {"events": 0, "tokens_saved": 0, "avg_latency_ms": 0.0}

    bots = summary.get("bots_protected") or []
    bots_str = ", ".join(bots) if bots else "antigravity, claude-code (ready)"

    width = 80

    def _box_line(text: str = "") -> str:
        if len(text) > width - 4:
            text = text[: width - 7] + "..."
        return f"│  {text:<{width - 4}}│"

    wf_stats = summary.get("deterministic_workflows") or {}
    wf_runs = int(wf_stats.get("total_runs", 0) or 0)
    wf_tok = int(wf_stats.get("total_tokens_avoided", 0) or 0)
    wf_time_disp = str(wf_stats.get("total_time_saved_display") or "0.0s")
    wf_usd = float(wf_stats.get("total_usd_saved", 0.0) or 0.0)

    proxy_stats = summary.get("proxy_finops") or {}
    proxy_calls = int(proxy_stats.get("total_calls", 0) or 0)
    proxy_cached = int(proxy_stats.get("cached_calls", 0) or 0)
    proxy_usd = float(proxy_stats.get("net_usd_saved", 0.0) or 0.0)

    lh_stats = summary.get("local_hermes_offload") or {}
    lh_local_runs = int(lh_stats.get("local_runs", 0) or 0)
    lh_local_tok = int(lh_stats.get("local_tokens_saved", 0) or 0)
    lh_hermes_calls = int(lh_stats.get("hermes_local_calls", 0) or 0)
    lh_hermes_tok = int(lh_stats.get("hermes_local_tokens", 0) or 0)
    lh_total_usd = float(lh_stats.get("total_usd_saved", 0.0) or 0.0)
    unified_usd = float(summary.get("unified_dollars_saved_est", usd_est) or usd_est)

    proj_filter = str(summary.get("project_filter") or "").strip()
    hdr_suffix = f" [{win_label}]" if win_label != "ALL" else ""
    if (
        total_events == 0
        and wf_runs == 0
        and proxy_calls == 0
        and lh_local_runs == 0
        and lh_hermes_calls == 0
    ):
        return "\n".join(
            [
                f"╭{'─' * (width - 2)}╮",
                _box_line(f"🛡️  WHOLE BODY COMPUTE - LOCAL METAL SHIELD RECEIPT{hdr_suffix}"),
                f"├{'─' * (width - 2)}┤",
                *([_box_line(f"Project Filter:         {proj_filter}")] if proj_filter else []),
                _box_line("Status:                 ARMED & WAITING FOR FIRST SHIELDED SESSION"),
                _box_line("Shield Interceptions:   0 events (0 turns)"),
                _box_line(""),
                _box_line("How to activate your first session:"),
                _box_line("  1. Close & reopen Claude Code / Cursor / Antigravity"),
                _box_line("     (or `/exit` and re-run `claude` in terminal) so hooks load."),
                _box_line("  2. Use a LOCAL session (terminal `claude` or a local folder in"),
                _box_line("     Claude Desktop - remote web/cloud VMs cannot run local hooks)."),
                _box_line("  3. Work normally for a few prompts, then re-run `body savings`."),
                _box_line("     (Zero-RAM Shielding: <5ms pure Python/AST, 0 GB local LLM RAM.)"),
                f"╰{'─' * (width - 2)}╯",
            ]
        )
    sub_stats = summary.get("subagent_stats") or {}
    sub_calls = int(sub_stats.get("mapped_calls", 0) or 0)
    sub_direct = int(sub_stats.get("total_direct_saved_tokens", 0) or 0)
    sub_snow = int(sub_stats.get("total_snowball_saved_tokens", 0) or 0)

    def _fmt_tok_short(n: int) -> str:
        if n >= 1_000_000:
            return f"{n / 1_000_000:.2f}M"
        if n >= 1_000:
            return f"{n / 1_000:.1f}k"
        return str(n)

    cum_label = f"Cumulative Saved ({actual_turns} turns):"
    usd_out = float(summary.get("api_dollars_saved_output", 0.0) or 0.0)
    usd_reingest = max(0.0, usd_est - usd_direct - usd_out)
    if usd_out > 0.005 and not summary.get("price_override_active"):
        usd_line = (
            f"Est. API Dollars Saved: ${usd_est:,.2f} "
            f"(${usd_direct:.2f} in + ${usd_reingest:.2f} cache + ${usd_out:.2f} out)"
        )
    elif not summary.get("price_override_active") and int(summary.get("distinct_model_rates", 1) or 1) > 1:
        usd_line = f"Est. API Dollars Saved: ${usd_est:,.2f} (per-model direct + 90%-cached)"
    else:
        usd_line = f"Est. API Dollars Saved: ${usd_est:,.2f} (direct + 90%-cached @ ${price_rate:.2f}/1M)"
    sr = summary.get("savings_range")
    range_lines: List[str] = []
    if isinstance(sr, dict) and ("realistic_usd" in sr or "floor_usd" in sr):
        r_usd = float(sr.get("realistic_usd", 0.0) or 0.0)
        f_usd = float(sr.get("floor_usd", 0.0) or 0.0)
        c_usd = float(sr.get("ceiling_usd", 0.0) or 0.0)
        r_pill = f"(${f_usd:,.2f} verified - ${c_usd:,.2f} peak API)"
        full_range_str = f"Savings Range:          Realistic (${r_usd:,.2f}) {r_pill}"
        if len(full_range_str) > width - 4:
            full_range_str = f"Savings Range: Realistic (${r_usd:,.2f}) {r_pill}"
        if len(full_range_str) > width - 4:
            full_range_str = f"Realistic (${r_usd:,.2f}) {r_pill}"
        range_lines.append(_box_line(full_range_str))

    lines = [
        f"╭{'─' * (width - 2)}╮",
        _box_line(f"🛡️  WHOLE BODY COMPUTE - LOCAL METAL SHIELD RECEIPT{hdr_suffix}"),
        f"├{'─' * (width - 2)}┤",
        *([_box_line(f"Project Filter:         {proj_filter}")] if proj_filter else []),
        _box_line(f"Bots Protected:         {bots_str}"),
        *([_box_line(f"Price Override:         ${price_rate:.2f}/1M")] if summary.get("price_override_active") else []),
        _box_line(f"Shield Interceptions:   {total_events:,} events ({actual_turns:,} turns)"),
        _box_line(f"Raw Tokens Blocked:     {raw_tok:,} tok"),
        _box_line(f"Compressed AST Sent:    {comp_tok:,} tok ({comp_pct:.1f}% reduction)"),
        _box_line(f"Direct Tokens Saved:    {saved_tok:,} tok (${usd_direct:,.2f} direct)"),
        _box_line(f"{cum_label} {cum_tok:,} tok"),
        f"├{'─' * (width - 2)}┤",
        _box_line(
            f"👁️  Eyes (Foveal/Screen): {int(eyes_st['events']):>3} snaps | "
            f"{float(eyes_st['avg_latency_ms']):>5.1f} ms avg | saved {int(eyes_st['tokens_saved']):,} tok"
        ),
        _box_line(
            f"🖐️  Hands (AX/Tactile):   {int(hands_st['events']):>3} acts  | "
            f"{float(hands_st['avg_latency_ms']):>5.1f} ms avg | saved {int(hands_st['tokens_saved']):,} tok"
        ),
        _box_line(
            f"🛡️  Shield (AST/Secrets): {int(shield_st['events']):>3} gates | "
            f"{float(shield_st['avg_latency_ms']):>5.1f} ms avg | saved {int(shield_st['tokens_saved']):,} tok"
        ),
        *(
            [
                _box_line(
                    f"🤖 Subagents (Separate): {sub_calls:>3} runs  | "
                    f"{_fmt_tok_short(sub_direct)} direct | {_fmt_tok_short(sub_snow)} snow"
                )
            ]
            if sub_calls > 0
            else []
        ),
        *(
            [
                _box_line(
                    f"⚡ Workflows (Codified): {wf_runs:>3} runs  | "
                    f"{_fmt_tok_short(wf_tok)} saved | {wf_time_disp} saved (~${wf_usd:.2f})"
                )
            ]
            if wf_runs > 0
            else []
        ),
        *(
            [
                _box_line(
                    f"🔀 Proxy (Cache/Route): {proxy_calls:>3} reqs  | "
                    f"{proxy_cached} cached | ${proxy_usd:.2f} saved"
                )
            ]
            if proxy_calls > 0
            else []
        ),
        *(
            [
                _box_line(
                    f"🧠 Local/Hermes ($0):   {lh_local_runs} runs ({_fmt_tok_short(lh_local_tok)}) | "
                    f"Hermes {lh_hermes_calls} ({_fmt_tok_short(lh_hermes_tok)}, ~${lh_total_usd:.2f})"
                )
            ]
            if (lh_local_runs > 0 or lh_hermes_calls > 0)
            else []
        ),
        f"├{'─' * (width - 2)}┤",
        *range_lines,
        _box_line(usd_line),
        *(
            [
                _box_line(
                    f"Unified Dollars Saved:  ${unified_usd:,.2f} (Shield + Proxy + Local/Hermes)"
                )
            ]
            if unified_usd > usd_est + 0.005
            else []
        ),
        _box_line(f"Wall-Clock Time Saved:  {time_disp} net agent wait avoided"),
        _box_line(f"Subscription Runway:    {mult:.1f}x longer before 5-hour cap"),
        _box_line(f"Secrets Scrubbed:       {sec_blocked:,} leaked keys blocked"),
        _box_line(f"Hook Reflex Latency:    {hook_lat:.1f} ms ($0.00 local compute)"),
        *(
            [
                _box_line(
                    f"AST Slice Precision:    {float(summary.get('ast_precision_pct', 100.0)):.1f}% "
                    f"({int(summary.get('ast_slice_misses', 0)):,} re-reads / "
                    f"{int(summary.get('ast_slice_events', 0)):,} slices)"
                )
            ]
            if int(summary.get("ast_slice_events", 0) or 0) > 0
            else []
        ),
        _box_line(f"Local Metal Scout:      {scout_line_val}"),
        f"╰{'─' * (width - 2)}╯",
    ]

    by_event = summary.get("by_event_type") or {}
    if by_event:
        lines.append("")
        lines.append("📊 Breakdown by Shield Organ Gate:")
        for etype, stats in by_event.items():
            ev_time_sec = max(0.0, float(stats.get("time_saved_sec", 0.0) or 0.0))
            ev_time_disp = str(stats.get("time_saved_display") or "").strip()
            if ev_time_disp.startswith("-"):
                ev_time_disp = ""
            if ev_time_disp and ev_time_sec > 0.0:
                t_str = ev_time_disp
            else:
                t_str = _format_duration_compact(ev_time_sec)
            lines.append(
                f"  • {etype:<22} | {stats['events']:>4}x | "
                f"saved {stats['tokens_saved']:>9,} tok | "
                f"time {t_str:>6} | secrets={stats['secrets_blocked']}"
            )
        lines.append("  💡 Tip: Run `body leaderboard` (or `body leaderboard --today`) for full file/app rankings.")

    roi_payload = summary.get("reflex_gate_roi")
    if isinstance(roi_payload, dict) and roi_payload.get("gates"):
        lines.append("")
        lines.extend(format_reflex_gate_roi_table(roi_payload))
    else:
        try:
            roi_fallback = build_reflex_gate_roi(
                by_event,
                window=str(summary.get("window") or "all"),
            )
            lines.append("")
            lines.extend(format_reflex_gate_roi_table(roi_fallback))
        except Exception:
            try:
                from whole_body_compute.local.reflex_gate import format_reflex_gate_status_lines

                lines.append("")
                lines.extend(format_reflex_gate_status_lines())
            except Exception:
                pass

    wf_table_lines = format_deterministic_workflows_table(wf_stats) if isinstance(wf_stats, dict) else []
    if wf_table_lines:
        lines.append("")
        lines.extend(wf_table_lines)

    return "\n".join(lines)


def format_savings_leaderboard(summary: Dict[str, Any], top_n: int = 15) -> str:
    """
    Render the ranked 4-board Savings Leaderboard (Tokens, USD, and Wall-Clock Time Saved).
    # [direct-edit]
    """
    win_label = str(summary.get("window") or "all").upper()
    proj_filter = str(summary.get("project_filter") or "").strip()
    price_rate = float(summary.get("price_per_m_usd", 3.00))
    total_events = int(summary.get("total_events", 0))
    actual_turns = int(summary.get("actual_turns_observed", total_events))
    saved_tok = int(summary.get("direct_tokens_saved", 0))
    cum_tok = int(summary.get("cumulative_tokens_saved", saved_tok))
    usd_est = float(summary.get("api_dollars_saved_est", 0.0))
    raw_time_sec = float(summary.get("time_saved_sec", 0.0) or 0.0)
    raw_time_disp = str(summary.get("time_saved_display") or "").strip()
    if raw_time_sec < 0.0 or raw_time_disp.startswith("-"):
        time_disp = _format_duration_compact(max(0.0, raw_time_sec))
    else:
        time_disp = raw_time_disp or _format_duration_compact(max(0.0, raw_time_sec))

    lb = summary.get("leaderboard") or {}
    organs_lb: List[Dict[str, Any]] = lb.get("organs") or []
    targets_lb: List[Dict[str, Any]] = (lb.get("targets") or [])[: max(1, int(top_n or 15))]
    bots_lb: List[Dict[str, Any]] = lb.get("bots") or []
    sessions_lb: List[Dict[str, Any]] = (lb.get("sessions") or [])[: min(10, max(1, int(top_n or 15)))]

    proj_line = [f"  • Project: {proj_filter}"] if proj_filter else []
    rate_note = (
        f"Price Override: ${price_rate:.2f}/1M"
        if summary.get("price_override_active")
        else (
            "Pricing: per-model ledger rates"
            if int(summary.get("distinct_model_rates", 1) or 1) > 1
            else f"Rate: ${price_rate:.2f}/1M"
        )
    )

    lines = [
        "",
        "╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗",
        f"║  🏆 WHOLE BODY COMPUTE - SAVINGS LEADERBOARD [{win_label:<5}] (TOKENS · USD · WALL-CLOCK TIME SAVED)        ║",
        "╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝",
        f"  • Window: {win_label}  |  Events: {total_events:,} ({actual_turns:,} turns)  |  {rate_note}",
        *proj_line,
        f"  • Total Saved: {saved_tok:,} direct tok ({cum_tok:,} cum.)  |  Est. USD: ${usd_est:,.2f}  |  Net Time Saved: {time_disp}",
        "",
        "  🥇 1. LEADERBOARD BY ORGAN GATE (WHAT MECHANISM SAVED THE MOST)",
        "  ┌──────┬──────────────────────────┬────────┬───────────────┬─────────┬──────────┬───────────┬────────────┐",
        "  │ Rank │ Organ Gate               │ Events │ Tokens Saved  │ Share % │ Direct $ │ Avg Lat   │ Time Saved │",
        "  ├──────┼──────────────────────────┼────────┼───────────────┼─────────┼──────────┼───────────┼────────────┤",
    ]
    if organs_lb:
        for row in organs_lb:
            lines.append(
                f"  │ #{int(row['rank']):<3} │ {str(row['event_type']):<24} │ {int(row['events']):>5}x │ "
                f"{int(row['tokens_saved']):>13,} │ {float(row['share_pct']):>6.1f}% │ "
                f"${float(row['usd_saved']):>7.2f} │ {float(row['avg_latency_ms']):>6.1f} ms │ "
                f"{str(row['time_saved_display']):>10} │"
            )
    else:
        lines.append("  │  --  │ No shield events recorded in this time window yet.                                             │")
    lines.append("  └──────┴──────────────────────────┴────────┴───────────────┴─────────┴──────────┴───────────┴────────────┘")

    lines.extend([
        "",
        f"  📂 2. TOP {len(targets_lb) if targets_lb else top_n} SHIELDED FILES, LOGS & DESKTOP APPS",
        "  ┌──────┬────────────────────────────────────┬──────────────────────┬───────┬────────┬──────────────┬────────────┐",
        "  │ Rank │ Target (File / Log / App)          │ Organ Gate           │ Hits  │ Comp % │ Tokens Saved │ Time Saved │",
        "  ├──────┼────────────────────────────────────┼──────────────────────┼───────┼────────┼──────────────┼────────────┤",
    ])
    if targets_lb:
        for row in targets_lb:
            tgt = " ".join(str(row["target"]).split())
            if len(tgt) > 34:
                tgt = tgt[:31] + "..."
            ev_lbl = str(row["event_type"])
            if len(ev_lbl) > 20:
                ev_lbl = ev_lbl[:20]
            lines.append(
                f"  │ #{int(row['rank']):<3} │ {tgt:<34} │ {ev_lbl:<20} │ {int(row['events']):>4}x │ "
                f"{float(row['compression_pct']):>5.1f}% │ {int(row['tokens_saved']):>12,} │ "
                f"{str(row['time_saved_display']):>10} │"
            )
    else:
        lines.append("  │  --  │ No target files or apps recorded in this time window yet.                                     │")
    lines.append("  └──────┴────────────────────────────────────┴──────────────────────┴───────┴────────┴──────────────┴────────────┘")

    lines.extend([
        "",
        "  🤖 3. LEADERBOARD BY AGENT HARNESS",
        "  ┌──────┬────────────────────┬────────┬────────┬────────────────┬──────────────────┬──────────┬────────────┐",
        "  │ Rank │ Bot Harness        │ Turns  │ Events │ Direct Tokens  │ Cumulative Tok   │ Est. USD │ Time Saved │",
        "  ├──────┼────────────────────┼────────┼────────┼────────────────┼──────────────────┼──────────┼────────────┤",
    ])
    if bots_lb:
        for row in bots_lb:
            lines.append(
                f"  │ #{int(row['rank']):<3} │ {str(row['bot_name']):<18} │ {int(row['actual_turns_observed']):>6,} │ "
                f"{int(row['events']):>5}x │ {int(row['tokens_saved']):>14,} │ "
                f"{int(row['cumulative_tokens_saved']):>16,} │ ${float(row['usd_saved']):>7.2f} │ "
                f"{str(row['time_saved_display']):>10} │"
            )
    else:
        lines.append("  │  --  │ No bot harnesses recorded in this time window yet.                                            │")
    lines.append("  └──────┴────────────────────┴────────┴────────┴────────────────┴──────────────────┴──────────┴────────────┘")

    if sessions_lb:
        lines.extend([
            "",
            f"  🧵 4. TOP {len(sessions_lb)} SESSIONS BY SHIELD LIFT",
            "  ┌──────┬──────────────────────────────────────┬──────────────┬────────┬───────────────┬──────────┬────────────┐",
            "  │ Rank │ Session / Conversation ID            │ Bot Harness  │ Events │ Tokens Saved  │ Est. USD │ Time Saved │",
            "  ├──────┼──────────────────────────────────────┼──────────────┼────────┼───────────────┼──────────┼────────────┤",
        ])
        for row in sessions_lb:
            sid = str(row["session_id"])
            if len(sid) > 36:
                sid = sid[:33] + "..."
            lines.append(
                f"  │ #{int(row['rank']):<3} │ {sid:<36} │ {str(row['bot_name']):<12} │ {int(row['events']):>5}x │ "
                f"{int(row['tokens_saved']):>13,} │ ${float(row['usd_saved']):>7.2f} │ "
                f"{str(row['time_saved_display']):>10} │"
            )
        lines.append("  └──────┴──────────────────────────────────────┴──────────────┴────────┴───────────────┴──────────┴────────────┘")

    lines.append("  💡 Filter windows: `body leaderboard --today` | `--window 24h` | `--window 7d` | `--top 25` | `--json`")
    lines.append("")
    return "\n".join(lines)


_ENV_ASSIGN_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_SH_CD_PREFIX_RE = re.compile(
    r"^(?:cd\s+(?:\"[^\"]+\"|'[^']+'|[^&;\n]+?)\s*(?:&&|;)\s*)+",
    re.IGNORECASE,
)
_SH_ENV_PREFIX_RE = re.compile(
    r"^(?:(?:env|export)\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=(?:\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^\s;&|]+)\s*(?:(?:&&|;)\s*)?)+"
)
_SHELL_WRAPPER_TOKENS = {"env", "command", "nohup", "time"}
_READ_TOOL_NAMES = {
    "read_file",
    "view_file",
    "Read",
    "NotebookRead",
    "developer__text_editor",
    "beforeReadFile",
    "pre_read_code",
}
_SHELL_TOOL_NAMES = {
    "run_command",
    "Bash",
    "execute_command",
    "developer__shell",
}
_SOFT_REFLEX_THRESHOLDS: dict[str, float] = {
    "read_autoslice_window": 0.89,
    "recon_scout_sufficiency": 0.89,
}
_NON_SLICEABLE_MEDIA_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".mp4", ".mov", ".wav", ".mp3", ".ico", ".icns", ".svg",
})


def _resolve_default_audit_log_path() -> Path:
    env_p = (os.environ.get("WBC_IMMUNE_AUDIT_PATH") or os.environ.get("VOICEFI_IMMUNE_AUDIT_PATH") or "").strip()
    if env_p:
        return Path(os.path.expanduser(env_p))
    env_data = os.environ.get("WBC_DATA_DIR", "").strip()
    if env_data:
        return Path(os.path.expanduser(env_data)) / "immune_audit.jsonl"
    return Path.home() / ".whole_body_compute" / "immune_audit.jsonl"


def _resolve_default_reflex_db_path() -> Path:
    env_p = os.environ.get("WBC_REFLEX_DB_PATH", "").strip()
    if env_p:
        return Path(os.path.expanduser(env_p))
    env_data = os.environ.get("WBC_DATA_DIR", "").strip()
    if env_data:
        return Path(os.path.expanduser(env_data)) / "reflex_gates.sqlite"
    return Path.home() / ".whole_body_compute" / "reflex_gates.sqlite"


def _extract_shell_two_token_prefix(cmd_str: str) -> str:
    """Extract a clean 2-token command prefix, stripping leading `cd <dir> &&` and `KEY=VAL` env assignments."""
    raw = (cmd_str or "").strip()
    if not raw:
        return ""
    first_seg = raw.splitlines()[0].strip()
    for _ in range(6):
        prev = first_seg
        first_seg = _SH_CD_PREFIX_RE.sub("", first_seg, count=1).strip()
        first_seg = _SH_ENV_PREFIX_RE.sub("", first_seg, count=1).strip()
        if first_seg == prev:
            break
    for sep in ("&&", "||", ";"):
        if sep in first_seg:
            cand = first_seg.split(sep, 1)[0].strip()
            if cand and not all(_ENV_ASSIGN_TOKEN_RE.match(t) for t in cand.split()):
                first_seg = cand
                break
    tokens = first_seg.split()
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if _ENV_ASSIGN_TOKEN_RE.match(tok) or tok in _SHELL_WRAPPER_TOKENS:
            idx += 1
            continue
        break
    rem = tokens[idx:]
    if not rem:
        return ""
    t0 = Path(rem[0].strip("'\"")).name or rem[0]
    if len(rem) == 1:
        return t0
    t1 = rem[1].strip("'\"")
    if t1 in ("|", ">", ">>", "2>", "2>&1", "<"):
        return t0
    if "/" in t1 and not t1.startswith("-"):
        t1 = Path(t1).name or t1
    if len(t1) > 28:
        t1 = t1[:25] + "..."
    return f"{t0} {t1}"


def _tail_audit_events(
    audit_file: Path,
    cutoff_ts: float,
    *,
    max_bytes: int = 40 * 1024 * 1024,
    chunk_size: int = 4 * 1024 * 1024,
) -> list[dict[str, Any]]:
    """Read recent `immune_audit.jsonl` records backward from EOF in bounded chunks (<300ms on 200MB+)."""
    if not audit_file.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        file_size = audit_file.stat().st_size
        if file_size <= 0:
            return []
        with audit_file.open("rb") as fh:
            pos = file_size
            bytes_read = 0
            carry = b""
            stop = False
            old_streak = 0
            while pos > 0 and bytes_read < max_bytes and not stop:
                step = min(chunk_size, pos, max_bytes - bytes_read)
                pos -= step
                bytes_read += step
                fh.seek(pos)
                buf = fh.read(step) + carry
                parts = buf.split(b"\n")
                if pos > 0:
                    carry = parts[0]
                    lines = parts[1:]
                else:
                    carry = b""
                    lines = parts
                for raw_line in reversed(lines):
                    if not raw_line or not raw_line.strip():
                        continue
                    try:
                        ev = json.loads(raw_line)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(ev, dict):
                        continue
                    ts = float(ev.get("timestamp") or 0.0)
                    if ts >= cutoff_ts:
                        events.append(ev)
                        old_streak = 0
                    elif ts > 0.0:
                        old_streak += 1
                        if old_streak >= 128:
                            stop = True
                            break
    except OSError:
        return events
    events.reverse()
    return events


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (max(0.0, min(100.0, pct)) / 100.0) * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def get_coverage_gaps(
    hours: float = 5.0,
    audit_path: Path | None = None,
    reflex_db_path: Path | None = None,
    include_benchmarks: bool = False,
    shield_db_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Mine shield coverage gaps from `immune_audit.jsonl` and `reflex_gates.sqlite`
    for `body savings --gaps [--hours <float>] [--json]`.
    """
    eff_hours = max(0.01, float(hours if hours is not None else 5.0))
    now_ts = time.time()
    cutoff_ts = now_ts - eff_hours * 3600.0

    resolved_audit = Path(audit_path).expanduser() if audit_path is not None else _resolve_default_audit_log_path()
    resolved_reflex = (
        Path(reflex_db_path).expanduser() if reflex_db_path is not None else _resolve_default_reflex_db_path()
    )

    events = _tail_audit_events(resolved_audit, cutoff_ts)
    if not include_benchmarks:
        is_default_audit = (
            audit_path is None
            and not bool(
                os.environ.get("WBC_IMMUNE_AUDIT_PATH")
                or os.environ.get("VOICEFI_IMMUNE_AUDIT_PATH")
                or os.environ.get("WBC_DATA_DIR")
            )
            and not _is_ephemeral_temp_target(str(resolved_audit))
        )
        events = [
            ev
            for ev in events
            if not _is_benchmark_or_ephemeral_row(
                str(ev.get("target") or ""),
                str(ev.get("conversation_id") or ev.get("session_id") or ""),
                exclude_ephemeral_temp=is_default_audit,
            )
        ]

    post_sliced_steps: set[tuple[str, int, str]] = set()
    post_small_shell_steps: set[tuple[str, int, str]] = set()
    for ev in events:
        if str(ev.get("phase") or "").strip().lower() == "post":
            c_id = str(ev.get("conversation_id") or "").strip()
            s_i = int(ev.get("step_idx") or 0)
            t_n = str(ev.get("tool") or "").strip()
            if c_id and s_i > 0 and t_n:
                if bool(ev.get("post_output_sliced")):
                    post_sliced_steps.add((c_id, s_i, t_n))
                if (
                    t_n in _SHELL_TOOL_NAMES
                    and ev.get("post_output_lines") is not None
                    and int(ev.get("post_output_lines") or 0) <= 25
                    and int(ev.get("post_output_bytes") or 0) <= 1500
                ):
                    post_small_shell_steps.add((c_id, s_i, t_n))

    # (a) Tool Capture & Overhead
    tool_buckets: dict[str, dict[str, Any]] = {}
    audit_shell_cr_events = 0
    audit_shell_cr_direct = 0
    audit_shell_cr_total = 0
    # (b) Unbounded Read Leakage
    blind_unbounded_total = 0
    blind_unbounded_autosliced = 0
    # (c) Top Uncompacted Shell Prefixes
    uncompacted_shell_counts: dict[str, int] = {}
    total_shell_pre = 0
    uncompacted_shell_pre = 0

    for ev in events:
        raw_tool = ev.get("tool")
        phase = str(ev.get("phase") or "").strip().lower()
        if not raw_tool or str(raw_tool) == "None":
            if phase == "stop":
                continue
            tool_name = "unknown"
        else:
            tool_name = str(raw_tool)

        direct_saved = max(0, int(ev.get("direct_tokens_saved") or 0))
        quad_saved = max(0, int(ev.get("quadratic_tokens_saved") or 0))
        tot_saved = direct_saved + quad_saved
        lat_ms = max(0.0, float(ev.get("latency_ms") or 0.0))
        is_cr_ev = bool(
            ev.get("command_reflex_triggered")
            or ev.get("command_rewritten")
            or str(ev.get("event_type") or "").strip().lower() == "command_reflex"
            or "command_reflex" in str(ev.get("action_mode") or "").strip().lower()
            or str(ev.get("format_detected") or "").strip().lower().startswith("command_reflex_")
        )
        is_saving = bool(
            tot_saved > 0
            or ev.get("read_auto_sliced")
            or ev.get("bounded_slice_read")
            or ev.get("context_gate_triggered")
            or ev.get("post_output_sliced")
            or is_cr_ev
        )

        bucket = tool_buckets.setdefault(
            tool_name,
            {
                "tool": tool_name,
                "events": 0,
                "saving_events": 0,
                "direct_tokens_saved": 0,
                "quadratic_tokens_saved": 0,
                "total_tokens_saved": 0,
                "latency_sum_ms": 0.0,
                "latencies_ms": [],
            },
        )
        bucket["events"] += 1
        if is_saving:
            bucket["saving_events"] += 1
        bucket["direct_tokens_saved"] += direct_saved
        bucket["quadratic_tokens_saved"] += quad_saved
        bucket["total_tokens_saved"] += tot_saved
        bucket["latency_sum_ms"] += lat_ms
        bucket["latencies_ms"].append(lat_ms)

        if is_cr_ev and is_saving and tool_name in _SHELL_TOOL_NAMES:
            audit_shell_cr_events += 1
            audit_shell_cr_direct += direct_saved
            audit_shell_cr_total += tot_saved

        ev_conv = str(ev.get("conversation_id") or "").strip()
        ev_step = int(ev.get("step_idx") or 0)
        paired_post_sliced = bool(
            ev_conv and ev_step > 0 and (ev_conv, ev_step, tool_name) in post_sliced_steps
        )

        if (
            phase == "pre"
            and tool_name in _READ_TOOL_NAMES
            and str(ev.get("read_intent") or "") == "blind_unbounded"
            and not bool(ev.get("read_exempt_or_small"))
            and Path(str(ev.get("target") or "")).suffix.lower() not in _NON_SLICEABLE_MEDIA_SUFFIXES
        ):
            blind_unbounded_total += 1
            decision_low = str(ev.get("decision") or "").strip().lower()
            if (
                bool(ev.get("read_auto_sliced"))
                or paired_post_sliced
                or bool(ev.get("context_gate_triggered"))
                or bool(ev.get("bounded_slice_read"))
                or decision_low in ("deny", "block")
            ):
                blind_unbounded_autosliced += 1

        if phase == "pre" and tool_name in _SHELL_TOOL_NAMES:
            total_shell_pre += 1
            paired_small_shell = bool(
                ev_conv and ev_step > 0 and (ev_conv, ev_step, tool_name) in post_small_shell_steps
            )
            if not is_saving and not paired_post_sliced and not paired_small_shell:
                uncompacted_shell_pre += 1
                prefix = _extract_shell_two_token_prefix(str(ev.get("target") or ""))
                if prefix:
                    uncompacted_shell_counts[prefix] = uncompacted_shell_counts.get(prefix, 0) + 1

    # Query shield_savings_ledger once for both command_reflex reconciliation and Reflex Gate ROI
    ev_roi: dict[str, Any] = {}
    try:
        roi_ledger = ShieldTelemetryLedger(db_path=shield_db_path)
        ev_roi = roi_ledger.get_event_type_roi(
            hours=eff_hours,
            include_benchmarks=include_benchmarks,
        )
    except Exception:
        ev_roi = {}

    # Reconcile `command_reflex` audit rows & ledger hits into the primary shell tool bucket
    # (avoiding double counting if already counted in `run_command` / shell audit rows).
    shell_bucket_names = [t for t in tool_buckets if t in _SHELL_TOOL_NAMES]
    primary_shell_tool = (
        max(shell_bucket_names, key=lambda t: int(tool_buckets[t]["events"]))
        if shell_bucket_names
        else "run_command"
    )

    if "command_reflex" in tool_buckets:
        cr_audit_bucket = tool_buckets.pop("command_reflex")
        cr_a_sav = int(cr_audit_bucket["saving_events"])
        cr_a_dir = int(cr_audit_bucket["direct_tokens_saved"])
        cr_a_quad = int(cr_audit_bucket["quadratic_tokens_saved"])
        cr_a_tot = int(cr_audit_bucket["total_tokens_saved"])
        target_shell = tool_buckets.setdefault(
            primary_shell_tool,
            {
                "tool": primary_shell_tool,
                "events": 0,
                "saving_events": 0,
                "direct_tokens_saved": 0,
                "quadratic_tokens_saved": 0,
                "total_tokens_saved": 0,
                "latency_sum_ms": 0.0,
                "latencies_ms": [],
            },
        )
        target_shell["saving_events"] += cr_a_sav
        target_shell["events"] = max(int(target_shell["events"]), int(target_shell["saving_events"]))
        target_shell["direct_tokens_saved"] += cr_a_dir
        target_shell["quadratic_tokens_saved"] += cr_a_quad
        target_shell["total_tokens_saved"] += cr_a_tot
        target_shell["latency_sum_ms"] += float(cr_audit_bucket["latency_sum_ms"])
        target_shell["latencies_ms"].extend(cr_audit_bucket["latencies_ms"])
        audit_shell_cr_events += cr_a_sav
        audit_shell_cr_direct += cr_a_dir
        audit_shell_cr_total += cr_a_tot

    cr_ledger_roi = (ev_roi.get("by_event_type") or {}).get("command_reflex") or {}
    cr_ledger_hits = int(cr_ledger_roi.get("interceptions") or 0)
    cr_ledger_direct = int(cr_ledger_roi.get("direct_tokens_saved") or 0)
    cr_ledger_total = int(cr_ledger_roi.get("cumulative_tokens_saved") or cr_ledger_direct)
    if (shell_bucket_names or primary_shell_tool in tool_buckets or shield_db_path is not None) and (
        cr_ledger_hits > 0 or cr_ledger_direct > 0
    ):
        extra_hits = max(0, cr_ledger_hits - audit_shell_cr_events)
        extra_direct = max(0, cr_ledger_direct - audit_shell_cr_direct)
        extra_total = max(extra_direct, cr_ledger_total - audit_shell_cr_total) if (extra_hits or extra_direct) else 0
        if extra_hits > 0 or extra_direct > 0:
            target_shell = tool_buckets.setdefault(
                primary_shell_tool,
                {
                    "tool": primary_shell_tool,
                    "events": 0,
                    "saving_events": 0,
                    "direct_tokens_saved": 0,
                    "quadratic_tokens_saved": 0,
                    "total_tokens_saved": 0,
                    "latency_sum_ms": 0.0,
                    "latencies_ms": [],
                },
            )
            target_shell["saving_events"] += extra_hits
            target_shell["events"] = max(int(target_shell["events"]), int(target_shell["saving_events"]))
            target_shell["direct_tokens_saved"] += extra_direct
            target_shell["quadratic_tokens_saved"] += max(0, extra_total - extra_direct)
            target_shell["total_tokens_saved"] += extra_total

    tool_capture: list[dict[str, Any]] = []
    for t_name, b in tool_buckets.items():
        ev_cnt = int(b["events"])
        sav_cnt = int(b["saving_events"])
        lats = sorted(b["latencies_ms"])
        cap_pct = round((sav_cnt / ev_cnt) * 100.0, 2) if ev_cnt > 0 else 0.0
        tool_capture.append(
            {
                "tool": t_name,
                "events": ev_cnt,
                "saving_events": sav_cnt,
                "capture_rate_pct": cap_pct,
                "direct_tokens_saved": int(b["direct_tokens_saved"]),
                "quadratic_tokens_saved": int(b["quadratic_tokens_saved"]),
                "total_tokens_saved": int(b["total_tokens_saved"]),
                "hook_overhead_s": round(float(b["latency_sum_ms"]) / 1000.0, 3),
                "p50_latency_ms": round(_percentile(lats, 50.0), 2),
            }
        )
    tool_capture.sort(key=lambda r: (-int(r["events"]), str(r["tool"])))

    unbounded_leak_count = max(0, blind_unbounded_total - blind_unbounded_autosliced)
    unbounded_capture_pct = (
        round((blind_unbounded_autosliced / blind_unbounded_total) * 100.0, 2)
        if blind_unbounded_total > 0
        else 0.0
    )
    unbounded_read_leakage: dict[str, Any] = {
        "blind_unbounded_reads": blind_unbounded_total,
        "auto_sliced_count": blind_unbounded_autosliced,
        "unbounded_leak_count": unbounded_leak_count,
        "capture_rate_pct": unbounded_capture_pct,
    }

    top_shell_prefixes: list[dict[str, Any]] = [
        {"prefix": pfx, "count": cnt}
        for pfx, cnt in sorted(uncompacted_shell_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    # (d) Active (GRADUATED) + Near-Graduated SHADOW Reflex Gates
    graduated_reflex_gates: list[dict[str, Any]] = []
    shadow_reflex_gates: list[dict[str, Any]] = []
    if resolved_reflex.is_file():
        try:
            conn = sqlite3.connect(f"file:{resolved_reflex}?mode=ro", uri=True, timeout=1.5)
            try:
                has_samples_tbl = bool(
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reflex_samples'"
                    ).fetchone()
                )
                grad_rows = conn.execute(
                    """
                    SELECT gate_id, repo_key, sample_count, cv_accuracy
                    FROM reflex_models
                    WHERE state = 'GRADUATED'
                    ORDER BY sample_count DESC, cv_accuracy DESC
                    """
                ).fetchall()
                for g_id, r_key, s_cnt, cv_acc in grad_rows:
                    graduated_reflex_gates.append(
                        {
                            "gate_id": str(g_id),
                            "repo_key": str(r_key),
                            "sample_count": int(s_cnt or 0),
                            "cv_accuracy": round(float(cv_acc or 0.0), 4),
                        }
                    )

                rows = conn.execute(
                    """
                    SELECT gate_id, repo_key, sample_count, cv_accuracy, false_local_rate
                    FROM reflex_models
                    WHERE state = 'SHADOW' AND sample_count >= 25
                    ORDER BY sample_count DESC, cv_accuracy DESC
                    """
                ).fetchall()
                for g_id, r_key, s_cnt, cv_acc, fl_rate in rows:
                    gate_str = str(g_id)
                    repo_str = str(r_key)
                    thresh = float(_SOFT_REFLEX_THRESHOLDS.get(gate_str, 0.95))
                    raw_cv = float(cv_acc or 0.0)
                    raw_gap = max(0.0, thresh - raw_cv)
                    if 0.0 < raw_gap < 0.0001:
                        gap = 0.0001
                        cv_val = round(min(raw_cv, thresh - 0.0001), 4)
                    else:
                        cv_val = round(raw_cv, 4)
                        gap = round(max(0.0, thresh - cv_val), 4)
                    fl_val = round(float(fl_rate if fl_rate is not None else 1.0), 4)
                    roll_acc = 1.0
                    if has_samples_tbl:
                        if repo_str == "__global__":
                            a_rows = conn.execute(
                                "SELECT label, predicted_local FROM reflex_samples "
                                "WHERE gate_id = ? ORDER BY sample_id DESC LIMIT 50",
                                (gate_str,),
                            ).fetchall()
                        else:
                            a_rows = conn.execute(
                                "SELECT label, predicted_local FROM reflex_samples "
                                "WHERE gate_id = ? AND repo_key = ? ORDER BY sample_id DESC LIMIT 50",
                                (gate_str, repo_str),
                            ).fetchall()
                        scored_rows = [(lbl, prd) for lbl, prd in a_rows if prd is not None]
                        if len(scored_rows) >= 10:
                            roll_acc = round(
                                sum(1 for lbl, prd in scored_rows if int(lbl) == int(prd)) / len(scored_rows), 4
                            )
                    shadow_reflex_gates.append(
                        {
                            "gate_id": gate_str,
                            "repo_key": repo_str,
                            "sample_count": int(s_cnt or 0),
                            "cv_accuracy": cv_val,
                            "false_local_rate": fl_val,
                            "graduation_threshold": thresh,
                            "accuracy_gap": gap,
                            "rolling_audit_acc": roll_acc,
                        }
                    )
            finally:
                conn.close()
        except (sqlite3.Error, OSError):
            shadow_reflex_gates = []

    # (e) Ranked Recommendations (top 3 synthesized from b, c, d in plain English)
    rec_candidates: list[tuple[float, str]] = []
    if unbounded_leak_count > 0:
        rec_msg = (
            f"Auto-trim full-file reads: agents read a whole file top-to-bottom {blind_unbounded_total} times "
            f"and {unbounded_leak_count} slipped through untrimmed ({unbounded_capture_pct:.1f}% trimmed)."
        )
        rec_candidates.append(
            (
                float(unbounded_leak_count) * 2.0 + (100.0 - unbounded_capture_pct),
                rec_msg,
            )
        )
    if top_shell_prefixes:
        top_pfx = top_shell_prefixes[0]
        top3_summary = ", ".join(f"`{r['prefix']}` ({r['count']}x)" for r in top_shell_prefixes[:3])
        rec_candidates.append(
            (
                float(top_pfx["count"]) * 2.5,
                f"Trim noisy terminal outputs for your most-repeated commands: {top3_summary}.",
            )
        )
    if shadow_reflex_gates:
        nearest = min(
            shadow_reflex_gates,
            key=lambda g: (
                0 if float(g.get("rolling_audit_acc", 1.0)) >= 0.90 else 1,
                float(g["accuracy_gap"]),
                -int(g["sample_count"]),
            ),
        )
        g_label = f"{nearest['gate_id']} [{nearest['repo_key']}]"
        roll_ok = float(nearest.get("rolling_audit_acc", 1.0)) >= 0.90
        if (
            float(nearest["accuracy_gap"]) <= 0.0
            and int(nearest["sample_count"]) >= 50
            and float(nearest["false_local_rate"]) <= 0.05
            and roll_ok
        ):
            grad_msg = (
                f"Turn on ready shortcut model `{g_label}` ({nearest['sample_count']} examples, "
                f"{nearest['cv_accuracy'] * 100:.1f}% accuracy >= {nearest['graduation_threshold'] * 100:.0f}% bar) "
                "by running `body shield --bootstrap-reflex`."
            )
            rec_candidates.append(
                (
                    150.0 + float(nearest["sample_count"]) * 0.1,
                    grad_msg,
                )
            )
        else:
            gap_pts = float(nearest["accuracy_gap"]) * 100.0
            samples_needed = max(0, 50 - int(nearest["sample_count"]))
            need_bits = []
            if samples_needed > 0:
                need_bits.append(f"{samples_needed} more examples (to reach 50)")
            if gap_pts > 0:
                gap_str = f"{max(0.01, gap_pts):.2f}" if gap_pts < 0.1 else f"{gap_pts:.1f}"
                need_bits.append(f"+{gap_str}% accuracy (to reach {nearest['graduation_threshold'] * 100:.0f}%)")
            if float(nearest["false_local_rate"]) > 0.05:
                need_bits.append(f"lower error rate from {nearest['false_local_rate'] * 100:.1f}% to <=5.0%")
            if not roll_ok:
                need_bits.append(
                    f"live spot-check streak {float(nearest['rolling_audit_acc']) * 100:.0f}% -> >=90%"
                )
            need_desc = ", ".join(need_bits) if need_bits else "a refresh (`body shield --bootstrap-reflex`)"
            nearest_acc_pct = float(nearest["cv_accuracy"]) * 100.0
            nearest_acc_str = (
                f"{nearest_acc_pct:.2f}" if (0.0 < gap_pts < 0.1) else f"{nearest_acc_pct:.1f}"
            )
            adv_msg = (
                f"Closest shortcut model in training `{g_label}` ({nearest['sample_count']} examples, "
                f"{nearest_acc_str}% accuracy): needs {need_desc}."
            )
            rec_candidates.append(
                (
                    110.0 - gap_pts + min(40.0, float(nearest["sample_count"]) * 0.05),
                    adv_msg,
                )
            )
    if len(rec_candidates) < 3 and len(top_shell_prefixes) >= 2:
        sec_pfx = top_shell_prefixes[1]
        rec_candidates.append(
            (
                float(sec_pfx["count"]),
                f"Add output trimming for `{sec_pfx['prefix']}` ({sec_pfx['count']} untrimmed terminal runs in last {eff_hours:g}h).",
            )
        )
    if not rec_candidates:
        rec_candidates.append(
            (
                1.0,
                f"No major missed-savings gaps in the last {eff_hours:g}h - keep running normally.",
            )
        )

    rec_candidates.sort(key=lambda item: -item[0])
    recommendations = [text for _, text in rec_candidates[:3]]

    reflex_gate_roi: dict[str, Any] = {}
    try:
        reflex_gate_roi = build_reflex_gate_roi(
            ev_roi.get("by_event_type") or {},
            window=f"{eff_hours:g}h",
            reflex_db_path=resolved_reflex,
        )
    except Exception:
        reflex_gate_roi = {}

    return {
        "hours": eff_hours,
        "audit_path": str(resolved_audit),
        "reflex_db_path": str(resolved_reflex),
        "events_scanned": len(events),
        "total_shell_pre_events": total_shell_pre,
        "uncompacted_shell_pre_events": uncompacted_shell_pre,
        "tool_capture": tool_capture,
        "unbounded_read_leakage": unbounded_read_leakage,
        "top_uncompacted_shell_prefixes": top_shell_prefixes,
        "graduated_reflex_gates": graduated_reflex_gates,
        "shadow_reflex_gates": shadow_reflex_gates,
        "reflex_gate_roi": reflex_gate_roi,
        "recommendations": recommendations,
    }


def format_coverage_gaps(report: dict[str, Any]) -> str:
    """Render plain-English coverage gap report for `body savings --gaps`."""
    hours = float(report.get("hours") or 5.0)
    ev_cnt = int(report.get("events_scanned") or 0)
    tools: list[dict[str, Any]] = report.get("tool_capture") or []
    read_leak: dict[str, Any] = report.get("unbounded_read_leakage") or {}
    shell_pfxs: list[dict[str, Any]] = report.get("top_uncompacted_shell_prefixes") or []
    grad_gates: list[dict[str, Any]] = report.get("graduated_reflex_gates") or []
    shadow_gates: list[dict[str, Any]] = report.get("shadow_reflex_gates") or []
    recs: list[str] = report.get("recommendations") or []

    lines = [
        f"🔍 WHOLE BODY COMPUTE - SHIELD COVERAGE GAPS (LAST {hours:g}H) - Missed Savings X-Ray",
        "─" * 96,
        f"  • Tool Calls Checked: {ev_cnt:,}  |  Log: {report.get('audit_path', '')}",
        "",
        "  1. SAVINGS BY TOOL (How often WBC stepped in to trim context vs. time spent)",
        "  ┌──────────────────────┬────────┬─────────┬──────────┬────────────┬────────────┬──────────┬──────────┐",
        "  │ Tool                 │  Calls │ Trimmed │ Trim %   │ Direct Tok │  Total Tok │ WBC Time │  Median  │",
        "  ├──────────────────────┼────────┼─────────┼──────────┼────────────┼────────────┼──────────┼──────────┤",
    ]
    if tools:
        for row in tools:
            t_lbl = f"{row['tool']}"[:20]
            lines.append(
                f"  │ {t_lbl:<20} │ {int(row['events']):>6,} │ {int(row['saving_events']):>7,} │ "
                f"{float(row['capture_rate_pct']):>7.1f}% │ {int(row['direct_tokens_saved']):>10,} │ "
                f"{int(row['total_tokens_saved']):>10,} │ {float(row['hook_overhead_s']):>6.2f} s │ "
                f"{float(row['p50_latency_ms']):>5.1f} ms │"
            )
    else:
        lines.append(
            "  │ (no calls in window) │      0 │       0 │     0.0% │          0 │          0 │   0.00 s │   0.0 ms │"
        )
    lines.append("  └──────────────────────┴────────┴─────────┴──────────┴────────────┴────────────┴──────────┴──────────┘")

    tot_unb = int(read_leak.get("blind_unbounded_reads", 0))
    auto_cnt = int(read_leak.get("auto_sliced_count", 0))
    leak_cnt = int(read_leak.get("unbounded_leak_count", 0))
    cap_pct = float(read_leak.get("capture_rate_pct", 0.0))
    unbounded_summary = (
        f"     • Whole-File Reads Attempted: {tot_unb:,}  |  Auto-Trimmed: {auto_cnt:,} ({cap_pct:.1f}%)  |  "
        f"Slipped Through Untrimmed: {leak_cnt:,}"
    )
    lines.extend(
        [
            "",
            "  2. WHOLE-FILE READS (Agents reading an entire file instead of specific lines)",
            unbounded_summary,
            "",
            "  3. NOISIEST TERMINAL COMMANDS (Ran repeatedly with zero output trimming)",
        ]
    )
    if shell_pfxs:
        for idx, item in enumerate(shell_pfxs, start=1):
            pfx_lbl = f"{item['prefix']}"
            lines.append(f"     {idx:>2}. {pfx_lbl:<34} {int(item['count']):>5,} untrimmed runs")
    else:
        lines.append("     (no untrimmed terminal commands in window)")

    lines.extend(
        [
            "",
            "  4. LEARNED SHORTCUT MODELS (Active now vs. still training in background)",
        ]
    )
    if grad_gates:
        active_list = ", ".join(
            f"{g['gate_id']} [{g['repo_key']}] ({float(g['cv_accuracy']) * 100:.1f}%)" for g in grad_gates
        )
        lines.append(f"     🟢 ACTIVE NOW ({len(grad_gates)}): {active_list}")
    if shadow_gates:
        for g in shadow_gates:
            lbl = f"{g['gate_id']} [{g['repo_key']}]"
            acc = float(g["cv_accuracy"]) * 100.0
            bar = float(g["graduation_threshold"]) * 100.0
            gap = float(g["accuracy_gap"]) * 100.0
            err = float(g["false_local_rate"]) * 100.0
            roll = float(g.get("rolling_audit_acc", 1.0)) * 100.0
            n_smp = int(g["sample_count"])
            if gap <= 0.0 and n_smp >= 50 and err <= 5.0 and roll >= 90.0:
                status_str = "✅ READY TO TURN ON (`body shield --bootstrap-reflex`)"
            else:
                needs = []
                if n_smp < 50:
                    needs.append(f"+{50 - n_smp} examples")
                if gap > 0.0:
                    gap_str = f"{max(0.01, gap):.2f}" if gap < 0.1 else f"{gap:.1f}"
                    needs.append(f"+{gap_str}% accuracy")
                if err > 5.0:
                    needs.append(f"error rate {err:.1f}% -> <=5%")
                if roll < 90.0:
                    needs.append(f"spot-check streak {roll:.0f}% -> >=90%")
                status_str = f"needs {', '.join(needs)}" if needs else "checking audit history"
            acc_str = f"{acc:>6.2f}%" if (0.0 < gap < 0.1) else f"{acc:>5.1f}%"
            lines.append(
                f"     ⏳ {lbl:<40} {n_smp:>4} examples | accuracy {acc_str} (goal {bar:.0f}%) -> {status_str}"
            )
    elif not grad_gates:
        lines.append("     (no shortcut models currently waiting in training)")

    roi_payload = report.get("reflex_gate_roi")
    if isinstance(roi_payload, dict) and roi_payload.get("gates"):
        lines.append("")
        lines.extend(
            format_reflex_gate_roi_table(
                roi_payload,
                indent="  ",
                title=f"REFLEX GATE ROI (LAST {hours:g}H  |  organ totals authoritative):",
            )
        )

    lines.extend(["", "  5. WHAT TO DO NEXT (Top 3 Wins)"])
    for idx, rec in enumerate(recs, start=1):
        lines.append(f"     {idx}. {rec}")
    lines.append("─" * 96)
    return "\n".join(lines)


def resolve_shield_hook_command() -> str:
    """Resolve the zero-schema executable command for Organ 05 PreToolUse/PostToolUse hooks. # [direct-edit]"""
    import sys

    if os.name == "nt":
        hook_bin = shutil.which("body-immune-hook") or shutil.which("body-immune-hook.exe")
        if hook_bin:
            return f'"{hook_bin}"' if " " in hook_bin else hook_bin
        body_bin = shutil.which("body") or shutil.which("body.exe")
        if body_bin:
            q_body = f'"{body_bin}"' if " " in body_bin else body_bin
            return f"{q_body} immune-hook"
        q_py = f'"{sys.executable}"' if " " in sys.executable else sys.executable
        return f"{q_py} -m whole_body_compute.organs.immune"

    if DEFAULT_HOOK_SCRIPT.exists():
        return f"'{DEFAULT_HOOK_SCRIPT}'"
    hook_bin = shutil.which("body-immune-hook")
    if hook_bin:
        return f"'{hook_bin}'"
    body_bin = shutil.which("body")
    if body_bin:
        return f"'{body_bin}' immune-hook"
    return f"'{sys.executable}' -m whole_body_compute.organs.immune"


def _is_wbc_hook_entry(entry: Any) -> bool:
    """Return True if a hook config entry belongs to Whole Body Compute Organ 05."""
    raw = json.dumps(entry) if not isinstance(entry, str) else entry
    markers = (
        "body-immune-hook",
        "body_immune_hook",
        "immune-hook",
        "whole_body_compute.organs.immune",
        "whole-body-compute.organs.immune",
    )
    return any(m in raw for m in markers)


class ShieldInstaller:
    """
    Zero-Schema-Bloat Multi-Bot Hook Installer & Auditor (`body shield`).
    Wires ONLY `PreToolUse` and `PostToolUse` hooks (`whole_body_compute.organs.immune`)
    into target bot configuration files while preserving all existing user settings.
    """

    def __init__(
        self,
        workspace_dir: Optional[Path | str] = None,
        home_dir: Optional[Path | str] = None,
        hook_cmd: Optional[str] = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir else Path.cwd().resolve()
        self.home_dir = Path(home_dir).resolve() if home_dir else Path.home().resolve()
        self.hook_cmd = hook_cmd or resolve_shield_hook_command()

    def _resolve_bot_config_path(self, bot_key: str, scope: str = "workspace") -> Path:
        canon = BOT_ALIASES.get(bot_key.strip().lower(), bot_key.strip().lower())
        spec = SUPPORTED_BOTS.get(canon)
        if not spec:
            raise ValueError(f"Unsupported bot '{bot_key}'. Choose from: {', '.join(SUPPORTED_BOTS.keys())}")
        base = self.home_dir if scope == "user" else self.workspace_dir
        rel = spec["user_rel"] if scope == "user" else spec["workspace_rel"]
        return base / rel

    def inspect_bot(self, bot_key: str, scope: str = "workspace") -> Dict[str, Any]:
        """Inspect whether Organ 05 PreToolUse and PostToolUse hooks are installed for `bot_key`."""
        canon = BOT_ALIASES.get(bot_key.strip().lower(), bot_key.strip().lower())
        cfg_path = self._resolve_bot_config_path(canon, scope=scope)
        pre_installed = False
        post_installed = False
        existing_keys: List[str] = []
        active_path = cfg_path

        candidate_paths = [cfg_path]
        if scope == "workspace":
            if canon == "antigravity":
                candidate_paths.append(self.workspace_dir / ".agents" / "hooks.json")
                candidate_paths.append(self.home_dir / ".gemini" / "config" / "hooks.json")
            elif canon == "claude-code":
                candidate_paths.append(self.workspace_dir / ".claude" / "settings.local.json")
                candidate_paths.append(self.home_dir / ".claude" / "settings.json")
        elif scope == "user":
            if canon == "antigravity":
                candidate_paths.append(self.home_dir / ".gemini" / "config" / "hooks.json")
            elif canon == "claude-code":
                candidate_paths.append(self.home_dir / ".claude" / "settings.local.json")

        for cand in candidate_paths:
            if not cand.is_file():
                continue
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if cand == cfg_path:
                        existing_keys = list(data.keys())
                    hooks_obj = data.get("hooks") if isinstance(data.get("hooks"), dict) else data
                    gate_obj = data.get("whole-body-immune-gate") if isinstance(data.get("whole-body-immune-gate"), dict) else {}
                    pre_list = (hooks_obj.get("PreToolUse") or []) + (gate_obj.get("PreToolUse") or [])
                    post_list = (hooks_obj.get("PostToolUse") or []) + (gate_obj.get("PostToolUse") or [])
                    c_pre = any(_is_wbc_hook_entry(item) for item in pre_list)
                    c_post = any(_is_wbc_hook_entry(item) for item in post_list)
                    if c_pre and c_post:
                        pre_installed = True
                        post_installed = True
                        active_path = cand
                        break
                    pre_installed = pre_installed or c_pre
                    post_installed = post_installed or c_post
            except Exception:
                pass

        return {
            "bot": canon,
            "label": SUPPORTED_BOTS[canon]["label"],
            "scope": scope,
            "config_path": str(active_path),
            "file_exists": active_path.is_file(),
            "pre_tool_use": pre_installed,
            "post_tool_use": post_installed,
            "installed": bool(pre_installed and post_installed),
            "schema_tokens_added": 0,
            "preserved_keys": existing_keys,
        }  # [direct-edit]

    def status(
        self,
        bots: Optional[List[str]] = None,
        scope: str = "workspace",
    ) -> Dict[str, Any]:
        """Audit Organ 05 zero-token hook installation status across target bots."""
        target_bots = [
            BOT_ALIASES.get(b.strip().lower(), b.strip().lower())
            for b in (bots or list(SUPPORTED_BOTS.keys()))
        ]
        bot_reports: Dict[str, Dict[str, Any]] = {}
        for b in target_bots:
            if b in SUPPORTED_BOTS:
                bot_reports[b] = self.inspect_bot(b, scope=scope)

        installed_count = sum(1 for r in bot_reports.values() if r.get("installed"))
        return {
            "scope": scope,
            "workspace_dir": str(self.workspace_dir),
            "home_dir": str(self.home_dir),
            "hook_command": self.hook_cmd,
            "schema_tokens_added": 0,
            "installed_count": installed_count,
            "total_bots": len(bot_reports),
            "bots": bot_reports,
        }

    def install_bot(
        self,
        bot_key: str,
        scope: str = "workspace",
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Idempotently wire Organ 05 `PreToolUse` and `PostToolUse` hooks into a bot's JSON config
        without clobbering existing keys or non-WBC hooks.
        """
        canon = BOT_ALIASES.get(bot_key.strip().lower(), bot_key.strip().lower())
        cfg_path = self._resolve_bot_config_path(canon, scope=scope)

        if scope == "workspace":
            user_status = self.inspect_bot(canon, scope="user")
            if user_status.get("installed"):
                return {
                    "bot": canon,
                    "label": SUPPORTED_BOTS[canon]["label"],
                    "scope": scope,
                    "config_path": str(user_status["config_path"]),
                    "action": "already_wired_globally",
                    "dry_run": dry_run,
                    "pre_tool_use": True,
                    "post_tool_use": True,
                    "installed": True,
                    "schema_tokens_added": 0,
                    "preserved_keys": user_status.get("preserved_keys", []),
                }

        existing: Dict[str, Any] = {}
        action = "created"
        if cfg_path.is_file():
            action = "updated"
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}

        before_snapshot = json.dumps(existing, sort_keys=True)

        hooks_dict = existing.get("hooks")
        if not isinstance(hooks_dict, dict):
            hooks_dict = {}
            existing["hooks"] = hooks_dict

        pre_entry = {
            "matcher": MULTI_HARNESS_TOOL_MATCHER,
            "hooks": [
                {
                    "type": "command",
                    "command": self.hook_cmd,
                    "timeout": 10,
                }
            ],
        }
        post_entry = {
            "matcher": MULTI_HARNESS_TOOL_MATCHER,
            "hooks": [
                {
                    "type": "command",
                    "command": f"{self.hook_cmd} --phase post",
                    "timeout": 10,
                }
            ],
        }

        for phase_key, new_entry in (("PreToolUse", pre_entry), ("PostToolUse", post_entry)):
            current_list = hooks_dict.get(phase_key)
            if not isinstance(current_list, list):
                current_list = []
            filtered = [item for item in current_list if not _is_wbc_hook_entry(item)]
            filtered.append(new_entry)
            hooks_dict[phase_key] = filtered

        after_snapshot = json.dumps(existing, sort_keys=True)
        if action == "updated" and before_snapshot == after_snapshot:
            action = "verified"

        if not dry_run and action in ("created", "updated"):
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
            if canon == "antigravity":
                global_agy_hooks_path = self.home_dir / ".gemini" / "config" / "hooks.json"
                skip_workspace_agy = False
                if scope != "user" and global_agy_hooks_path.is_file():
                    try:
                        global_agy = json.loads(global_agy_hooks_path.read_text(encoding="utf-8"))
                        if (
                            isinstance(global_agy, dict)
                            and isinstance(global_agy.get("whole-body-immune-gate"), dict)
                            and global_agy["whole-body-immune-gate"].get("enabled") is True
                        ):
                            skip_workspace_agy = True
                    except Exception:
                        pass
                if not skip_workspace_agy:
                    agy_hooks_path = (
                        global_agy_hooks_path
                        if scope == "user"
                        else (self.workspace_dir / ".agents" / "hooks.json")
                    )
                    agy_existing: Dict[str, Any] = {}
                    if agy_hooks_path.is_file():
                        try:
                            loaded_agy = json.loads(agy_hooks_path.read_text(encoding="utf-8"))
                            if isinstance(loaded_agy, dict):
                                agy_existing = loaded_agy
                        except Exception:
                            agy_existing = {}
                    gate_block = agy_existing.get("whole-body-immune-gate")
                    if not isinstance(gate_block, dict):
                        gate_block = {"enabled": True}
                        agy_existing["whole-body-immune-gate"] = gate_block
                    gate_block["enabled"] = True
                    gate_block["PreInvocation"] = [
                        {
                            "type": "command",
                            "command": f"{self.hook_cmd} --phase pre-invocation",
                            "timeout": 5,
                        }
                    ]
                    gate_block["PreToolUse"] = [pre_entry]
                    gate_block["PostToolUse"] = [post_entry]
                    agy_hooks_path.parent.mkdir(parents=True, exist_ok=True)
                    agy_hooks_path.write_text(json.dumps(agy_existing, indent=2) + "\n", encoding="utf-8")

        return {
            "bot": canon,
            "label": SUPPORTED_BOTS[canon]["label"],
            "scope": scope,
            "config_path": str(cfg_path),
            "action": action,
            "dry_run": dry_run,
            "pre_tool_use": True,
            "post_tool_use": True,
            "installed": True,
            "schema_tokens_added": 0,
            "preserved_keys": list(existing.keys()),
        }

    def install(
        self,
        bots: Optional[List[str]] = None,
        scope: str = "workspace",
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Install zero-token PreToolUse/PostToolUse hooks across requested bots. # [direct-edit]"""
        target_bots = [
            BOT_ALIASES.get(b.strip().lower(), b.strip().lower())
            for b in (bots or ["antigravity", "claude-code"])
        ]
        results: Dict[str, Dict[str, Any]] = {}
        for b in target_bots:
            if b not in SUPPORTED_BOTS:
                raise ValueError(f"Unsupported bot '{b}'. Supported: {', '.join(SUPPORTED_BOTS.keys())}")
            results[b] = self.install_bot(b, scope=scope, dry_run=dry_run)

        return {
            "scope": scope,
            "workspace_dir": str(self.workspace_dir),
            "home_dir": str(self.home_dir),
            "hook_command": self.hook_cmd,
            "dry_run": dry_run,
            "schema_tokens_added": 0,
            "installed_count": len(results),
            "total_bots": len(results),
            "bots": results,
        }


def install_shield_hooks(
    bots: Optional[List[str]] = None,
    scope: str = "workspace",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Top-level helper to install Organ 05 hooks. # [direct-edit]"""
    installer = ShieldInstaller()
    return installer.install(bots=bots, scope=scope, dry_run=dry_run)


def format_shield_status(report: Dict[str, Any]) -> str:
    """Render a human-readable status & wiring report for `body shield`."""
    scope = report.get("scope", "workspace")
    hook_cmd = report.get("hook_command", "")
    bots = report.get("bots") or {}
    installed_count = int(report.get("installed_count", 0))
    total_bots = int(report.get("total_bots", len(bots)))

    lines = [
        "🛡️  WHOLE BODY COMPUTE - THE BLOOD-BRAIN BARRIER SHIELD",
        "─" * 76,
        f"  • Scope:               {scope} ({report.get('workspace_dir', '')})",
        f"  • Hook Handler:        {hook_cmd}",
        "  • MCP Schema Bloat:    0 tokens (Pure OS/IDE PreToolUse & PostToolUse gate)",
        f"  • Active Harnesses:    {installed_count}/{total_bots} protected",
        "─" * 76,
    ]
    for bot_key, info in bots.items():
        status_icon = "✅ ACTIVE" if info.get("installed") else "⚪ UNWIRED"
        action_tag = f" [{info['action'].upper()}]" if "action" in info else ""
        pre_s = "Pre:✓" if info.get("pre_tool_use") else "Pre:✗"
        post_s = "Post:✓" if info.get("post_tool_use") else "Post:✗"
        lines.append(
            f"  • {info.get('label', bot_key):<28} {status_icon}{action_tag} ({pre_s}, {post_s})\n"
            f"    └─ {info.get('config_path', '')}"
        )
    lines.append("─" * 76)
    try:
        from whole_body_compute.local.reflex_gate import (
            REGISTERED_REFLEX_GATES,
            get_reflex_gate_status_summary,
        )

        rg_status = get_reflex_gate_status_summary()
        gates = rg_status.get("gates") or []
        min_s = int(rg_status.get("min_samples", 50))
        ws_repo_name = Path(str(report.get("workspace_dir") or Path.cwd())).name
        lines.append("⚡ Spinal Reflex Gates (Online Behavioral Distillation):")

        def _gate_sort_key(item: Dict[str, Any]) -> tuple:
            st_rank = 0 if item.get("state") == "GRADUATED" else (1 if item.get("state") == "TRIPPED" else 2)
            repo_match = 0 if item.get("repo_key") in (ws_repo_name, "__global__") else 1
            return (st_rank, repo_match, -int(item.get("sample_count", 0)), str(item.get("gate_id", "")))

        by_gate: Dict[str, List[Dict[str, Any]]] = {}
        for g in gates:
            by_gate.setdefault(str(g.get("gate_id", "unknown")), []).append(g)

        displayed_rows: List[Dict[str, Any]] = []
        shown_ids: set[str] = set()
        # Ensure at least the top row for every active gate_id is visible first
        for gid in sorted(by_gate.keys()):
            ranked = sorted(by_gate[gid], key=_gate_sort_key)
            displayed_rows.append(ranked[0])
            by_gate[gid] = ranked[1:]
            shown_ids.add(gid)

        remaining = [row for rem in by_gate.values() for row in rem]
        remaining.sort(key=_gate_sort_key)
        displayed_rows.extend(remaining[: max(0, 6 - len(displayed_rows))])

        for g in displayed_rows:
            st = str(g["state"])
            badge = "🟢 GRADUATED" if st == "GRADUATED" else ("🔴 TRIPPED" if st == "TRIPPED" else "🟡 SHADOW")
            cv_pct = float(g["cv_accuracy"]) * 100.0
            label = f"{g['gate_id']} [{g['repo_key']}]"
            lines.append(
                f"  • {label:<28} {badge} ({g['sample_count']}/{min_s} samples • CV:{cv_pct:.1f}% • misses:{g['consecutive_misses']})"
            )
        for reg_gate_id, wait_desc in REGISTERED_REFLEX_GATES:
            if reg_gate_id not in shown_ids:
                lines.append(
                    f"  • {reg_gate_id:<28} 🟡 SHADOW (0/{min_s} samples • {wait_desc})"
                )
        lines.append("─" * 76)
    except Exception:
        pass
    lines.append(
        "💡 Tip: Run `body shield --install --all` to wire all bots, or `body savings` for live ROI receipt."
    )
    return "\n".join(lines)
