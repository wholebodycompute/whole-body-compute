"""Constants, model pricing tables, harness ceilings, and shared caches for `finops.shield`."""

from __future__ import annotations

import re
import threading
from datetime import datetime, timezone
from pathlib import Path

WBC_REPO_ROOT = Path(__file__).resolve().parents[4]

DEFAULT_HOOK_SCRIPT = WBC_REPO_ROOT / "bin" / "body-immune-hook"

# Official Gemini 4 Argon/Carbon introductory pricing ($2/$10) runs through 2026-11-30 UTC;
# standard pricing ($4/$20) takes effect 2026-12-01T00:00:00Z.
_GEMINI_4_INTRO_CUTOFF_TS: float = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()

MODEL_INPUT_PRICING_PER_M: dict[str, float] = {
    "gemini 4 hydrogen": 1.50,
    "gemini-4-hydrogen": 1.50,
    "hydrogen": 1.50,
    "gemini helium": 1.50,
    "gemini-helium": 1.50,
    "gemini-4-helium": 1.50,
    "helium": 1.50,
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

SUPPORTED_BOTS: dict[str, dict[str, str]] = {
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
    "grok-build": {
        "label": "Grok Build (Cursor)",
        "workspace_rel": ".cursor/hooks.json",
        "user_rel": ".cursor/hooks.json",
    },
    "codex": {
        "label": "OpenAI Codex CLI",
        "workspace_rel": ".codex/hooks.json",
        "user_rel": ".codex/hooks.json",
    },
}

BOT_ALIASES: dict[str, str] = {
    "antigravity": "antigravity",
    "agy": "antigravity",
    "gemini": "antigravity",
    "claude": "claude-code",
    "claude-code": "claude-code",
    "claudecode": "claude-code",
    "cursor": "cursor",
    "grok-build": "grok-build",
    "grok_build": "grok-build",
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

HARNESS_FILE_TOKEN_CEILINGS: dict[str, int] = {
    "antigravity": 11_520,  # 800 lines / 46,080 bytes native read_file ceiling
    "claude-code": 25_000,  # 2,000 lines / ~100KB native Read ceiling
    "cursor": 15_000,
    "grok-build": 15_000,
    "codex": 20_000,
    "cli": 25_000,
}

HARNESS_CMD_TOKEN_CEILINGS: dict[str, int] = {
    "antigravity": 5_000,  # ~20KB per-call run_command preview truncation ceiling
    "claude-code": 7_500,  # ~30KB per-call Bash tool output truncation ceiling
    "cursor": 6_000,       # ~24KB per-call terminal output truncation ceiling
    "grok-build": 6_000,   # Cursor v3.34.23 under the hood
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
        "memory_recall_served",
        "cognitive_capsule_served",
        "rem_sleep_consolidation",
        "hot_map_direct_hit",
        "rule_map_direct_hit",
        "local_draft_offload",
        "local_smoke_offload",
        "local_bench_supervision",
        "gemini_app_offload",
    }
)
SHIELD_LEDGER_SCHEMA_VERSION = 2
_SHIELD_SCHEMA_SHIFT = 16
_SHIELD_SCHEMA_MASK = 0x7FFF
_SHIELD_PULSE_COOLDOWN_SEC = 900.0
_LEDGER_LOCK = threading.Lock()

_BENCHMARK_HARNESS_SUBSTRINGS: tuple[str, ...] = (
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

_EPHEMERAL_TEMP_SUBSTRINGS: tuple[str, ...] = (
    "/tmp/",
    "/private/tmp/",
    "/var/folders/",
    "/private/var/folders/",
    "pytest-of-",
)

_MODEL_SEL_RE = re.compile(
    r"(?:Model Selection:\s*Changed model|`?Model Selection`?)\s+from\s+[^\n\"\\]+?\s+to\s+((?:Gemini|Claude|GPT|Grok|o1|o3)(?:[A-Za-z0-9_ ()\-]|\.(?=\d)){1,40})",
    re.IGNORECASE,
)
_ACTIVE_MODEL_TTL_CACHE: dict[tuple[str, str], tuple[float, str, float]] = {}
_WBC_ROOT_RESOLVED = WBC_REPO_ROOT.resolve()
_HOME_PATH_CACHE: dict[str, tuple[Path, str, Path]] = {}
_SCHEMA_READY_DBS: dict[str, int] = {}
_RECENT_SLICE_MAX_TS_CACHE: dict[str, tuple[int, int, float]] = {}
_DEFAULT_DB_NEGATIVE_UNTIL: dict[str, tuple[float, float]] = {}

_SLICE_LINE_SUFFIX_RE = re.compile(r":\d+(?:-\d+)?$")
_SLICE_SYMBOL_SUFFIX_RE = re.compile(r":[A-Za-z_][A-Za-z0-9_.]*$")
_DOCKER_PREFIX_RE = re.compile(r"^(docker://[^:]+:)(.+)$", re.IGNORECASE)

_CARD_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_NON_COMPRESSION_CARD_EVENTS = frozenset(
    {
        "context_snowball_guard",
        "secret_redaction",
        "vascular_block",
        "ast_slice_miss",
    }
)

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
