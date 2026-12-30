"""
Read-only Local Grok Bot (`sand v1.4.0–v1.9.0+`) Spend, Weekly Quota & Task-Offload Audit Engine.

Strictly local, zero-network, zero-Keychain-prompt analyzer for Grok Bot desktop
persistence (`sand-client-persistence/*.blob`) and `~/.grokbot` daemon metadata.
Classifies observed cloud VM & local Mac tool sessions into deterministic Tier 0 code
(`body lower`), foveal AX/DOM (`body eyes` + `body hands`), local Apple Silicon Metal
(`body scout` on `:9379` / `:11434`), and local voice (`body ears` / `vifi`) offloads.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from whole_body_compute.redaction import redact_secrets

MAX_GROK_CONTEXT_WINDOW_TOKENS = 200_000
DEFAULT_GROK_SYSTEM_OVERHEAD_TOKENS = 950

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_WHITESPACE_RE = re.compile(r"\s+")
_EXTRA_KEY_LIKE_RE = re.compile(
    r"(?i)\b(?:xai-[a-z0-9_.\-]{8,}|sk-[a-z0-9_.\-]{8,}|rk-[a-z0-9_.\-]{8,}|"
    r"pk_(?:live|test)_[a-z0-9_.\-]{8,}|sk_(?:live|test)_[a-z0-9_.\-]{8,}|"
    r"gh[pousr]_[a-z0-9_.\-]{8,}|github_pat_[a-z0-9_.\-]{8,}|"
    r"aiza[a-z0-9_.\-]{12,}|akia[0-9a-z]{12,}|xox[baprs]-[a-z0-9\-]{8,})"
)

_EYES_HANDS_KEYWORDS_RE = re.compile(
    r"(?i)\b(?:screenshot|screen\s*shot|computer[\s\-_]*use|use-app|playwright|"
    r"click\b|ui\s+inspect|inspect\s+ui|browser\s+tab|chrome\s+tab|open\s+safari|"
    r"dom\s+tree|accessibility\s+tree|window\s+layout)\b"
)
_TIER0_CODE_MONITOR_RE = re.compile(
    r"(?i)(?:https?://\S+|\b(?:price\s+check|deal\s+alert|check\s+price|monitor\s+price|"
    r"in\s+stock|stock\s+alert|status\s+check|check\s+every|every\s+\d+\s*(?:min|hour|day)|"
    r"daily\s+check|cron\b|launchd\b|track\s+price|best\s+deal|flight\s+price|"
    r"--version\b|for\s+\w+\s+in\s+\*)\b)"
)
_METAL_SCOUT_KEYWORDS_RE = re.compile(
    r"(?i)\b(?:summarize|summary|digest|triage|readtranscript|readmeetingtranscript|"
    r"meeting\s+transcript|read[\s\-_]*file|log\s+digest|analyze\s+logs|inbox|unread\s+email|"
    r"tl;?dr|key\s+takeaways|explain\s+this|what\s+does\s+this)\b"
)


def _scrub_text(val: Any, max_len: int = 180) -> str:
    """Sanitize control characters and redact API keys/tokens/secrets from any extracted string."""
    if val is None:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(val))
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""
    redacted = redact_secrets(cleaned)
    redacted = _EXTRA_KEY_LIKE_RE.sub("[REDACTED_SECRET]", redacted)
    if max_len > 0 and len(redacted) > max_len:
        return redacted[: max(1, max_len - 3)].rstrip() + "..."
    return redacted


def _redact_structure(obj: Any, depth: int = 0) -> Any:
    """Recursively scrub secrets from config dictionaries/lists without mutating structure."""
    if depth > 6:
        return "[truncated]"
    if isinstance(obj, str):
        return _scrub_text(obj, max_len=240)
    if isinstance(obj, (bool, int, float)) or obj is None:
        return obj
    if isinstance(obj, list):
        return [_redact_structure(item, depth + 1) for item in obj[:50]]
    if isinstance(obj, dict):
        sanitized: dict[str, Any] = {}
        for k, v in list(obj.items())[:60]:
            ks = _scrub_text(k, max_len=80)
            k_low = ks.lower()
            if any(
                sec in k_low
                for sec in ("secret", "password", "token", "apikey", "api_key", "credential", "authorization", "private_key")
            ) and not isinstance(v, (bool, int)):
                sanitized[ks] = "[REDACTED_SECRET]" if v else ""
            else:
                sanitized[ks] = _redact_structure(v, depth + 1)
        return sanitized
    return _scrub_text(str(obj), max_len=120)


def decode_sand_blob_key(filename: str) -> str:
    """Decode a Base32-encoded Grok Bot `sand-client-persistence` `.blob` filename into its slice key."""
    name = Path(str(filename or "")).name.strip()
    if name.lower().endswith(".blob"):
        name = name[:-5]
    raw = name.strip().upper()
    if not raw:
        return ""
    pad_len = (8 - (len(raw) % 8)) % 8
    padded = raw + ("=" * pad_len)
    try:
        return base64.b32decode(padded, casefold=True).decode("utf-8", errors="replace")
    except (binascii.Error, ValueError):
        return ""


def encode_sand_blob_key(slice_key: str) -> str:
    """Encode a `sand` persistence slice key into its unpadded Base32 `.blob` filename."""
    encoded = base64.b32encode(str(slice_key).encode("utf-8")).decode("ascii").rstrip("=")
    return f"{encoded}.blob"


def _normalize_epoch_seconds(raw_ts: Any) -> float | None:
    """Normalize Grok Bot `timestampMs` (~1.796e12) or ISO-8601 strings to UTC epoch seconds."""
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        if val <= 0:
            return None
        return val / 1000.0 if val > 1e11 else val
    s = str(raw_ts).strip()
    if not s:
        return None
    try:
        val = float(s)
        if val > 0:
            return val / 1000.0 if val > 1e11 else val
    except ValueError:
        pass
    iso_s = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        parsed = dt.datetime.fromisoformat(iso_s)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.timestamp()
    except (ValueError, TypeError, OverflowError):
        return None


def _format_utc_ms(ms_val: Any) -> str:
    sec = _normalize_epoch_seconds(ms_val)
    if sec is None or sec <= 0:
        return ""
    try:
        return dt.datetime.fromtimestamp(sec, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (ValueError, OSError, OverflowError):
        return ""


def _has_blobs(directory: Path) -> bool:
    try:
        return directory.is_dir() and any(directory.glob("*.blob"))
    except OSError:
        return False


def resolve_grok_paths(
    grok_dir: Any | None = None,
    home_dir: Any | None = None,
) -> dict[str, Path]:
    """
    Resolve Grok Bot (`sand`) persistence and `~/.grokbot` daemon directories across macOS/Linux/Win.

    Cleanly supports `grok_dir` pointing to:
      1. `sand-client-persistence` (or any directory directly containing `*.blob` files),
      2. `Grok Bot` application support folder (containing `sand-client-persistence`), or
      3. A mock home/root directory containing `.grokbot` and/or `Library/Application Support/Grok Bot`.
    """
    env_grok = os.environ.get("GROK_BOT_DIR") or os.environ.get("GROKBOT_DIR")
    explicit_grok = grok_dir if grok_dir is not None else env_grok
    eff_home = Path(
        home_dir
        or os.environ.get("WBC_AUDIT_HOME_DIR")
        or Path.home()
    ).expanduser()

    if explicit_grok is not None and str(explicit_grok).strip():
        root = Path(str(explicit_grok)).expanduser()
        mac_app = root / "Library" / "Application Support" / "Grok Bot"
        linux_app = root / ".config" / "Grok Bot"
        win_app = root / "AppData" / "Roaming" / "Grok Bot"

        if (root / "sand-client-persistence").is_dir():
            app_support_dir = root
            persistence_dir = root / "sand-client-persistence"
        elif (mac_app / "sand-client-persistence").is_dir() or mac_app.is_dir():
            app_support_dir = mac_app
            persistence_dir = mac_app / "sand-client-persistence"
        elif (linux_app / "sand-client-persistence").is_dir() or linux_app.is_dir():
            app_support_dir = linux_app
            persistence_dir = linux_app / "sand-client-persistence"
        elif (win_app / "sand-client-persistence").is_dir() or win_app.is_dir():
            app_support_dir = win_app
            persistence_dir = win_app / "sand-client-persistence"
        elif (root / "Grok Bot" / "sand-client-persistence").is_dir():
            app_support_dir = root / "Grok Bot"
            persistence_dir = app_support_dir / "sand-client-persistence"
        elif root.name == "sand-client-persistence" or _has_blobs(root):
            persistence_dir = root
            app_support_dir = root.parent if root.name == "sand-client-persistence" else root
        else:
            persistence_dir = root
            app_support_dir = root

        daemon_candidates: list[Path] = [
            root / ".grokbot",
            app_support_dir / ".grokbot",
            app_support_dir.parent / ".grokbot",
        ]
        if home_dir is not None:
            daemon_candidates.insert(0, eff_home / ".grokbot")
        daemon_dir = next((c for c in daemon_candidates if c.is_dir()), daemon_candidates[0])
    else:
        app_candidates: list[Path] = [
            eff_home / "Library" / "Application Support" / "Grok Bot",
            eff_home / ".config" / "Grok Bot",
            eff_home / ".config" / "grok-bot",
            eff_home / "AppData" / "Roaming" / "Grok Bot",
        ]
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata and home_dir is None:
            app_candidates.insert(3, Path(appdata) / "Grok Bot")

        app_support_dir = next(
            (c for c in app_candidates if (c / "sand-client-persistence").is_dir() or c.is_dir()),
            app_candidates[0],
        )
        persistence_dir = app_support_dir / "sand-client-persistence"
        daemon_dir = eff_home / ".grokbot"

    desktop_status_path = (
        app_support_dir / "desktop-status.json"
        if (app_support_dir / "desktop-status.json").is_file()
        else (
            persistence_dir / "desktop-status.json"
            if (persistence_dir / "desktop-status.json").is_file()
            else app_support_dir / "desktop-status.json"
        )
    )

    return {
        "app_support_dir": app_support_dir,
        "persistence_dir": persistence_dir,
        "daemon_dir": daemon_dir,
        "desktop_status_path": desktop_status_path,
        "settings_path": daemon_dir / "settings.json",
        "daemon_status_path": daemon_dir / "local-exec-daemon.json",
        "retirements_path": daemon_dir / "local-tool-retirements.json",
    }


def _safe_read_json(path: Path, max_bytes: int = 32 * 1024 * 1024) -> Any | None:
    """Read a JSON file strictly read-only without following sensitive secret stores."""
    try:
        low_name = path.name.lower()
        if any(tok in low_name for tok in ("secret", "credential", "auth", "token")):
            return None
        if not path.is_file() or path.is_symlink():
            return None
        if path.stat().st_size > max_bytes:
            return None
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError, TypeError):
        return None


def _extract_content_text(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw[:30]:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(
                    str(item.get("text") or item.get("content") or item.get("value") or "")
                )
        return " ".join(p for p in parts if p)
    if isinstance(raw, dict):
        return str(raw.get("text") or raw.get("content") or raw.get("description") or "")
    return str(raw)


def _match_slice_suffix(decoded_key: str, target_suffix: str) -> bool:
    return decoded_key == target_suffix or decoded_key.endswith(f".{target_suffix}")


def classify_grok_task_offloads(
    bot_sessions: list[dict[str, Any]],
    in_price_per_m: float = 2.0,
    out_price_per_m: float = 10.0,
) -> dict[str, Any]:
    """
    Classify Grok Bot sessions & individual task turns into deterministic Tier 0 code
    and `$0.00` Apple Silicon Metal offload buckets with non-overlapping token/spend math.
    """
    buckets: dict[str, dict[str, Any]] = {
        "tier0_code": {
            "bucket": "tier0_code",
            "title": "Tier 0 Deterministic Code / Cron / CLI",
            "target_organ": "body lower / launchd",
            "recommended_command": "body lower --from-audit",
            "action_summary": "Lower shell inspection & recurring URL/price/status checks to deterministic Python / launchd ($0.00, 0 LLM tokens).",
            "savable_ratio": 1.0,
            "tasks_count": 0,
            "bots": [],
            "estimated_input_tokens": 0,
            "estimated_output_tokens": 0,
            "estimated_savable_tokens": 0,
            "estimated_savable_usd": 0.0,
            "sample_tasks": [],
        },
        "tier0_eyes_hands": {
            "bucket": "tier0_eyes_hands",
            "title": "Local Foveal AX/DOM (`body eyes` + `body hands`)",
            "target_organ": "body eyes + body hands",
            "recommended_command": 'body eyes --app "Google Chrome" && body hands',
            "action_summary": "Replace cloud VM Playwright/screenshot loops with local Mac AX/DOM inspection (~90% fewer vision tokens, $0.00 local AX).",
            "savable_ratio": 0.90,
            "tasks_count": 0,
            "bots": [],
            "estimated_input_tokens": 0,
            "estimated_output_tokens": 0,
            "estimated_savable_tokens": 0,
            "estimated_savable_usd": 0.0,
            "sample_tasks": [],
        },
        "local_metal_scout": {
            "bucket": "local_metal_scout",
            "title": "Local Apple Silicon Metal (`:9379` / `:11434`)",
            "target_organ": "body scout / body proxy",
            "recommended_command": "body scout <path>  # or: body proxy",
            "action_summary": "Route file/log/transcript digests & routine Q&A to local `voicefi-coder-mlx` (:9379) or Ollama (:11434) at $0.00.",
            "savable_ratio": 1.0,
            "tasks_count": 0,
            "bots": [],
            "estimated_input_tokens": 0,
            "estimated_output_tokens": 0,
            "estimated_savable_tokens": 0,
            "estimated_savable_usd": 0.0,
            "sample_tasks": [],
        },
        "local_voice_ears": {
            "bucket": "local_voice_ears",
            "title": "Local Apple Silicon Voice (`body ears` / `vifi`)",
            "target_organ": "body ears / vifi",
            "recommended_command": "body ears",
            "action_summary": "Route realtime voice turns to local Apple Silicon Parakeet/MLX STT (`body ears` / `vifi`) at $0.00.",
            "savable_ratio": 1.0,
            "tasks_count": 0,
            "call_count": 0,
            "call_minutes": 0.0,
            "voice_turns": 0,
            "bots": [],
            "estimated_input_tokens": 0,
            "estimated_output_tokens": 0,
            "estimated_savable_tokens": 0,
            "estimated_savable_usd": 0.0,
            "sample_tasks": [],
        },
    }

    bot_sets: dict[str, set[str]] = {k: set() for k in buckets}
    classified_tasks: list[dict[str, Any]] = []
    frontier_keep_tasks = 0

    for sess in bot_sessions:
        bot_name = str(sess.get("name") or sess.get("bot_id") or "Grok Bot")
        for task in sess.get("tasks", []) or []:
            kind = str(task.get("kind") or "chat")
            in_tok = int(task.get("input_tokens") or 0)
            out_tok = int(task.get("output_tokens") or 0)
            task_usd = float(
                task.get("modeled_spend_usd")
                if task.get("modeled_spend_usd") is not None
                else ((in_tok / 1_000_000.0) * in_price_per_m + (out_tok / 1_000_000.0) * out_price_per_m)
            )
            local_actions = [str(a).lower() for a in (task.get("local_actions") or [])]
            tool_names = [str(t).lower() for t in (task.get("tool_names") or [])]
            preview = _scrub_text(task.get("preview") or "", max_len=110)
            combined_sig = " ".join([preview] + local_actions + tool_names + [str(task.get("targets_text") or "")])

            chosen_bucket: str | None = None
            if kind == "voice-call" or int(task.get("duration_ms") or 0) > 0:
                chosen_bucket = "local_voice_ears"
            elif (
                "use-app" in local_actions
                or any(
                    k in t
                    for t in tool_names
                    for k in ("screenshot", "computer", "browser", "playwright", "use_app", "use-app")
                )
                or bool(_EYES_HANDS_KEYWORDS_RE.search(combined_sig))
            ):
                chosen_bucket = "tier0_eyes_hands"
            elif (
                any(a in ("run-command", "list-directory") for a in local_actions)
                or bool(_TIER0_CODE_MONITOR_RE.search(combined_sig))
            ):
                chosen_bucket = "tier0_code"
            elif (
                any(a in ("read-file", "read-messages") for a in local_actions)
                or any(
                    k in t
                    for t in tool_names
                    for k in ("readtranscript", "readmeetingtranscript", "read_file", "read-file", "summarize")
                )
                or bool(_METAL_SCOUT_KEYWORDS_RE.search(combined_sig))
                or (
                    not any(a in ("write-file", "send-imessage", "send-mail") for a in local_actions)
                    and out_tok <= 1200
                )
            ):
                chosen_bucket = "local_metal_scout"

            if chosen_bucket is None:
                frontier_keep_tasks += 1
                continue

            b = buckets[chosen_bucket]
            ratio = float(b["savable_ratio"])
            sav_tok = round((in_tok + out_tok) * ratio)
            sav_usd = task_usd * ratio

            b["tasks_count"] += 1
            b["estimated_input_tokens"] += in_tok
            b["estimated_output_tokens"] += out_tok
            b["estimated_savable_tokens"] += sav_tok
            b["estimated_savable_usd"] += sav_usd
            bot_sets[chosen_bucket].add(bot_name)

            if chosen_bucket == "local_voice_ears":
                dur_ms = int(task.get("duration_ms") or 0)
                b["call_count"] += 1
                b["call_minutes"] = round(float(b["call_minutes"]) + (dur_ms / 60_000.0), 2)
                b["voice_turns"] += max(1, int(task.get("turn_count") or 0))

            if preview and len(b["sample_tasks"]) < 3 and preview not in b["sample_tasks"]:
                b["sample_tasks"].append(preview)

            classified_tasks.append(
                {
                    "bot_id": sess.get("bot_id", ""),
                    "bot_name": bot_name,
                    "bucket": chosen_bucket,
                    "preview": preview,
                    "estimated_savable_tokens": sav_tok,
                    "estimated_savable_usd": round(sav_usd, 4),
                }
            )

    total_savable_tokens = 0
    total_savable_usd = 0.0
    for b_key, b_val in buckets.items():
        b_val["bots"] = sorted(bot_sets[b_key])
        b_val["estimated_savable_usd"] = round(float(b_val["estimated_savable_usd"]), 4)
        total_savable_tokens += int(b_val["estimated_savable_tokens"])
        total_savable_usd += float(b_val["estimated_savable_usd"])

    total_modeled_usd = sum(float(s.get("modeled_spend_usd") or 0.0) for s in bot_sessions)
    total_savable_usd = round(min(total_modeled_usd, total_savable_usd), 4)
    offload_pct = (
        round((total_savable_usd / total_modeled_usd) * 100.0, 1)
        if total_modeled_usd > 0
        else 0.0
    )

    return {
        "buckets": buckets,
        "classified_tasks": classified_tasks,
        "offloadable_tasks_count": len(classified_tasks),
        "frontier_keep_tasks_count": frontier_keep_tasks,
        "total_estimated_savable_tokens": total_savable_tokens,
        "total_estimated_savable_usd": total_savable_usd,
        "offload_share_pct": offload_pct,
    }


def inspect_grok_bot_telemetry(
    grok_dir: Any | None = None,
    home_dir: Any | None = None,
    days: int = 30,
    in_price_per_m: float = 2.0,
    out_price_per_m: float = 10.0,
    *,
    since_ts: float | None = None,
    now: float | None = None,
    model: str = "grok-4",
) -> dict[str, Any]:
    """
    Inspect local Grok Bot (`sand`) `.blob` persistence and `~/.grokbot` config files.

    Zero network calls, zero Keychain prompts, strictly read-only file access,
    with full secret redaction across prompts, tool targets, and MCP settings.
    """
    from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing

    base_in, _base_cw, base_cr, base_out = lookup_proxy_model_pricing(model)
    if float(in_price_per_m) == 2.0 and float(out_price_per_m) == 10.0:
        eff_in = float(base_in)
        eff_cr = float(base_cr)
        eff_out = float(base_out)
    else:
        eff_in = float(in_price_per_m)
        eff_cr = eff_in * (base_cr / base_in if base_in > 0 else 0.25)
        eff_out = float(out_price_per_m)

    eff_now = float(now) if (now is not None and now > 0) else time.time()
    if since_ts is not None:
        cutoff_ts: float | None = float(since_ts)
    elif days > 0:
        cutoff_ts = eff_now - (max(1, int(days)) * 86400.0)
    else:
        cutoff_ts = None

    paths = resolve_grok_paths(grok_dir=grok_dir, home_dir=home_dir)
    persistence_dir = paths["persistence_dir"]
    daemon_dir = paths["daemon_dir"]

    # 1. Desktop & ~/.grokbot JSON metadata
    desktop_raw = _safe_read_json(paths["desktop_status_path"])
    desktop_status: dict[str, Any] = {}
    if isinstance(desktop_raw, dict):
        desktop_status = {
            "appVersion": _scrub_text(desktop_raw.get("appVersion") or "", 32),
            "signedIn": bool(desktop_raw.get("signedIn", False)),
            "pid": int(desktop_raw["pid"]) if isinstance(desktop_raw.get("pid"), int) else None,
        }

    settings_raw = _safe_read_json(paths["settings_path"])
    settings_info: dict[str, Any] = {}
    if isinstance(settings_raw, dict):
        mcp_box = _redact_structure(settings_raw.get("mcpBoxServers"))
        mcp_box_count = (
            len(mcp_box)
            if isinstance(mcp_box, (list, dict))
            else 0
        )
        raw_custom_instr = settings_raw.get("mcpCustomInstructions")
        custom_instr = _redact_structure(raw_custom_instr) if isinstance(raw_custom_instr, dict) else {}
        raw_custom_by_id = settings_raw.get("mcpCustomInstructionsByServerId")
        custom_by_id = _redact_structure(raw_custom_by_id) if isinstance(raw_custom_by_id, dict) else {}
        raw_disabled_by_id = settings_raw.get("mcpDisabledToolsByServerId")
        disabled_by_id = _redact_structure(raw_disabled_by_id) if isinstance(raw_disabled_by_id, dict) else {}
        wbc_tuned = any(
            "wbc" in str(k).lower() or "local-agents" in str(k).lower()
            for k in (*custom_by_id.keys(), *custom_instr.keys())
        )
        settings_info = {
            "version": int(settings_raw.get("version") or 1),
            "localToolPermission": _scrub_text(settings_raw.get("localToolPermission") or "default", 48),
            "localEgressAllowed": bool(settings_raw.get("localEgressAllowed", False)),
            "egressTunnelEnabled": bool(settings_raw.get("egressTunnelEnabled", False)),
            "mcpBoxServers": mcp_box if mcp_box is not None else [],
            "mcpBoxServersCount": mcp_box_count,
            "mcpCustomInstructions": custom_instr,
            "mcpCustomInstructionsByServerId": custom_by_id,
            "mcpDisabledToolsByServerId": disabled_by_id,
            "wbcMcpInstructionsTuned": wbc_tuned,
            "messagesEnabled": bool(settings_raw.get("messagesEnabled", False)),
            "macMailSendEnabled": bool(settings_raw.get("macMailSendEnabled", False)),
        }

    daemon_raw = _safe_read_json(paths["daemon_status_path"])
    daemon_status: dict[str, Any] = {}
    if isinstance(daemon_raw, dict):
        daemon_status = {
            "pid": int(daemon_raw["pid"]) if isinstance(daemon_raw.get("pid"), int) else None,
            "inflightCount": int(daemon_raw.get("inflightCount") or 0),
        }

    retire_raw = _safe_read_json(paths["retirements_path"])
    retired_ids: list[str] = []
    if isinstance(retire_raw, dict) and isinstance(retire_raw.get("retiredIds"), list):
        retired_ids = [_scrub_text(rid, 64) for rid in retire_raw["retiredIds"][:200] if rid]

    # 2. Scan `sand-client-persistence/*.blob` slices
    weekly_usage: dict[str, Any] = {}
    weekly_read_ts = -1.0
    roster_by_id: dict[str, dict[str, Any]] = {}
    mcp_connected_app_count = 0
    host_capabilities: list[str] = []
    schema_versions: dict[str, int] = {}
    replica_blobs: list[tuple[str, Path, dict[str, Any]]] = []
    blobs_scanned = 0
    skipped_outside_window = 0

    if persistence_dir.is_dir():
        for blob_path in sorted(persistence_dir.glob("*.blob")):
            decoded_key = decode_sand_blob_key(blob_path.name)
            if not decoded_key:
                continue
            # Never inspect hypothetical secret slices
            if "secret" in decoded_key.lower() or "credential" in decoded_key.lower():
                continue
            payload = _safe_read_json(blob_path)
            if not isinstance(payload, dict):
                continue
            blobs_scanned += 1
            if isinstance(payload.get("schemaVersion"), int):
                short_slice = decoded_key.rsplit(".", 2)[-1]
                schema_versions[short_slice] = int(payload["schemaVersion"])
            val = payload.get("value") if "value" in payload else payload

            if _match_slice_suffix(decoded_key, "weekly-usage.cache") and isinstance(val, dict):
                reading = val.get("reading") if isinstance(val.get("reading"), dict) else val
                usage = reading.get("usage") if isinstance(reading.get("usage"), dict) else reading
                if isinstance(usage, dict):
                    read_at_ms = reading.get("readAtMs") if isinstance(reading, dict) else None
                    if read_at_ms is None:
                        read_at_ms = usage.get("readAtMs")
                    cand_ts = _normalize_epoch_seconds(read_at_ms) or 0.0
                    if cand_ts >= weekly_read_ts:
                        weekly_read_ts = cand_ts
                        next_reset_ms = usage.get("nextResetMs")
                        weekly_usage = {
                            "percentUsed": round(float(usage.get("percentUsed") or 0.0), 2),
                            "nextResetMs": int(next_reset_ms) if isinstance(next_reset_ms, (int, float)) else None,
                            "nextResetUtc": _format_utc_ms(next_reset_ms),
                            "grokPlanLabel": _scrub_text(usage.get("grokPlanLabel") or "", 64),
                            "unifiedPlanName": _scrub_text(usage.get("unifiedPlanName") or "", 64),
                            "prepaidBalanceCents": int(usage.get("prepaidBalanceCents") or 0),
                            "onDemand": bool(usage.get("onDemand", False)),
                            "isTeamSeat": bool(usage.get("isTeamSeat", False)),
                            "wouldRefuseSend": bool(usage.get("wouldRefuseSend", False)),
                            "readAtMs": int(read_at_ms) if isinstance(read_at_ms, (int, float)) else None,
                            "readAtUtc": _format_utc_ms(read_at_ms),
                        }

            elif _match_slice_suffix(decoded_key, "roster.last-roster"):
                rows = (
                    val.get("rows")
                    if isinstance(val, dict) and isinstance(val.get("rows"), list)
                    else (val if isinstance(val, list) else [])
                )
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    bid = _scrub_text(row.get("id") or "", 80)
                    if not bid:
                        continue
                    roster_by_id[bid] = {
                        "id": bid,
                        "name": _scrub_text(row.get("name") or row.get("title") or bid[:8], 64),
                        "harness": _scrub_text(row.get("harness") or "", 48),
                        "origin": _scrub_text(row.get("origin") or "", 48),
                        "voiceId": _scrub_text(row.get("voiceId") or "", 48),
                        "path": _scrub_text(row.get("path") or "", 160),
                        "createdAt": _scrub_text(row.get("createdAt") or "", 40),
                        "updatedAt": _scrub_text(row.get("updatedAt") or "", 40),
                        "lastActivityAt": _scrub_text(row.get("lastActivityAt") or "", 40),
                    }

            elif _match_slice_suffix(decoded_key, "mcp.connected-app-count"):
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    mcp_connected_app_count = max(mcp_connected_app_count, int(val))
                elif isinstance(val, dict):
                    ca = val.get("connectedApps")
                    if isinstance(ca, (int, float)) and not isinstance(ca, bool):
                        mcp_connected_app_count = max(mcp_connected_app_count, int(ca))
                    elif isinstance(ca, list):
                        mcp_connected_app_count = max(mcp_connected_app_count, len(ca))
                    elif isinstance(val.get("count"), (int, float)):
                        mcp_connected_app_count = max(mcp_connected_app_count, int(val["count"]))

            elif _match_slice_suffix(decoded_key, "connection.last-host-capabilities") and isinstance(val, dict):
                caps = val.get("capabilities")
                if isinstance(caps, list):
                    host_capabilities = sorted(
                        {_scrub_text(c, 64) for c in caps[:40] if str(c or "").strip()}
                    )

            elif "transcript.replicas." in decoded_key and isinstance(val, dict):
                bot_id = decoded_key.split("transcript.replicas.", 1)[1].strip()
                if bot_id:
                    replica_blobs.append((bot_id, blob_path, val))

    # 3. Parse `transcript.replicas.<bot-id>` slices within `days` window
    bot_sessions: list[dict[str, Any]] = []
    seen_bot_ids: set[str] = set()

    for bot_id, blob_path, val in replica_blobs:
        entries = val.get("entries") if isinstance(val.get("entries"), list) else []
        if not entries:
            continue

        latest_ts = 0.0
        for e in entries:
            if isinstance(e, dict):
                ets = _normalize_epoch_seconds(e.get("timestampMs") or e.get("timestamp"))
                if ets and ets > latest_ts:
                    latest_ts = ets
        if latest_ts <= 0.0:
            latest_ts = _normalize_epoch_seconds(val.get("persistedAt")) or 0.0
        if latest_ts <= 0.0:
            try:
                latest_ts = os.path.getmtime(blob_path)
            except OSError:
                latest_ts = eff_now

        if cutoff_ts is not None and latest_ts < cutoff_ts:
            skipped_outside_window += 1
            continue

        # Deduplicate if multiple account-slot replicas exist for the same bot_id
        if bot_id in seen_bot_ids:
            continue
        seen_bot_ids.add(bot_id)

        roster_meta = roster_by_id.get(bot_id, {})
        bot_name = roster_meta.get("name") or f"Bot {bot_id[:8]}"

        user_messages: list[dict[str, Any]] = []
        bot_replies: list[dict[str, Any]] = []
        local_tool_executions: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        mcp_apps: list[dict[str, Any]] = []
        voice_calls: list[dict[str, Any]] = []
        tasks: list[dict[str, Any]] = []

        running_ctx_tok = DEFAULT_GROK_SYSTEM_OVERHEAD_TOKENS
        cum_input_tokens = 0
        cum_fresh_input_tokens = 0
        cum_cache_read_tokens = 0
        cum_output_tokens = 0
        planner_turns = 0
        cached_prefix_tok = 0
        has_prior_turn = False
        prev_turn_ts: float | None = None

        cur_task: dict[str, Any] | None = None

        def _flush_cur_task(tasks_sink: list[dict[str, Any]] = tasks) -> None:
            nonlocal cur_task
            if cur_task is not None and (
                cur_task["input_tokens"] > 0 or cur_task["output_tokens"] > 0 or cur_task["local_actions"]
            ):
                cur_task["modeled_spend_usd"] = round(
                    (cur_task["input_tokens"] / 1_000_000.0) * eff_in
                    + (cur_task["output_tokens"] / 1_000_000.0) * eff_out,
                    6,
                )
                tasks_sink.append(cur_task)
            cur_task = None

        def _record_llm_turn(
            prompt_tok: int,
            out_tok: int,
            ts_val: float | None,
            *,
            turns_n: int = 1,
            in_window: bool = True,
        ) -> None:
            nonlocal planner_turns, cum_input_tokens, cum_fresh_input_tokens
            nonlocal cum_cache_read_tokens, cum_output_tokens
            nonlocal cached_prefix_tok, has_prior_turn, prev_turn_ts
            if (
                (
                    prev_turn_ts is not None
                    and ts_val is not None
                    and 0.0 <= (ts_val - prev_turn_ts) <= 3600.0
                )
                or (ts_val is None and has_prior_turn and prev_turn_ts is None)
            ):
                cache_read = min(prompt_tok, cached_prefix_tok)
            else:
                cache_read = 0
            fresh_in = max(0, prompt_tok - cache_read)
            cached_prefix_tok = prompt_tok
            has_prior_turn = True
            if ts_val is not None and ts_val > 0:
                prev_turn_ts = ts_val
            if in_window:
                planner_turns += turns_n
                cum_input_tokens += prompt_tok
                cum_fresh_input_tokens += fresh_in
                cum_cache_read_tokens += cache_read
                cum_output_tokens += out_tok

        for entry in entries:
            if not isinstance(entry, dict):
                continue
            kind = str(entry.get("kind") or "").strip()
            ts_sec = _normalize_epoch_seconds(entry.get("timestampMs") or entry.get("timestamp"))
            in_window = not (
                cutoff_ts is not None and ts_sec is not None and ts_sec > 0 and ts_sec < cutoff_ts
            )

            if kind == "message":
                txt_raw = _extract_content_text(entry.get("content") or entry.get("richText"))
                step_tok = max(8, len(txt_raw.encode("utf-8")) // 4)
                running_ctx_tok = min(MAX_GROK_CONTEXT_WINDOW_TOKENS, running_ctx_tok + step_tok)
                if in_window:
                    _flush_cur_task()
                    txt_scrub = _scrub_text(txt_raw, max_len=160)
                    user_messages.append({"preview": txt_scrub, "timestamp_sec": ts_sec})
                    cur_task = {
                        "kind": "chat",
                        "preview": txt_scrub,
                        "local_actions": [],
                        "tool_names": [],
                        "targets_text": "",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "duration_ms": 0,
                        "turn_count": 0,
                    }

            elif kind == "send-message":
                msg = entry.get("message") if isinstance(entry.get("message"), dict) else {}
                msg_type = str(msg.get("type") or "").strip()

                if msg_type == "text":
                    txt_raw = _extract_content_text(msg.get("content"))
                    out_tok = max(20, len(txt_raw.encode("utf-8")) // 4)
                    prompt_tok = running_ctx_tok
                    _record_llm_turn(prompt_tok, out_tok, ts_sec, in_window=in_window)
                    running_ctx_tok = min(MAX_GROK_CONTEXT_WINDOW_TOKENS, running_ctx_tok + out_tok)
                    if in_window:
                        if cur_task is None:
                            cur_task = {
                                "kind": "chat",
                                "preview": "",
                                "local_actions": [],
                                "tool_names": [],
                                "targets_text": "",
                                "input_tokens": 0,
                                "output_tokens": 0,
                                "duration_ms": 0,
                                "turn_count": 0,
                            }
                        txt_scrub = _scrub_text(txt_raw, max_len=160)
                        cur_task["input_tokens"] += prompt_tok
                        cur_task["output_tokens"] += out_tok
                        cur_task["turn_count"] += 1
                        if not cur_task["preview"] and txt_scrub:
                            cur_task["preview"] = txt_scrub
                        bot_replies.append({"preview": txt_scrub, "timestamp_sec": ts_sec})

                elif msg_type == "local-tool-permission":
                    ask = msg.get("ask") if isinstance(msg.get("ask"), dict) else {}
                    action = _scrub_text(ask.get("action") or "local-tool", 64)
                    target = _scrub_text(ask.get("target") or "", 160)
                    status = _scrub_text(ask.get("status") or "unknown", 32)
                    tool_tok = max(24, (len(action) + len(target) + 64) // 4)
                    prompt_tok = running_ctx_tok
                    _record_llm_turn(prompt_tok, tool_tok, ts_sec, in_window=in_window)
                    running_ctx_tok = min(MAX_GROK_CONTEXT_WINDOW_TOKENS, running_ctx_tok + tool_tok + 120)
                    if in_window:
                        if cur_task is None:
                            cur_task = {
                                "kind": "chat",
                                "preview": "",
                                "local_actions": [],
                                "tool_names": [],
                                "targets_text": "",
                                "input_tokens": 0,
                                "output_tokens": 0,
                                "duration_ms": 0,
                                "turn_count": 0,
                            }
                        cur_task["input_tokens"] += prompt_tok
                        cur_task["output_tokens"] += tool_tok
                        cur_task["turn_count"] += 1
                        cur_task["local_actions"].append(action)
                        cur_task["targets_text"] = f"{cur_task['targets_text']} {target}".strip()
                        if not cur_task["preview"]:
                            cur_task["preview"] = f"{action}: {target}".strip(": ")
                        local_tool_executions.append(
                            {
                                "action": action,
                                "target": target,
                                "status": status,
                                "timestamp_sec": ts_sec,
                            }
                        )

            elif kind == "tool-call":
                t_name = _scrub_text(
                    entry.get("toolName") or entry.get("name") or entry.get("tool") or "tool-call",
                    64,
                )
                t_arg_raw = _extract_content_text(
                    entry.get("input") or entry.get("args") or entry.get("arguments") or entry.get("result")
                )
                out_tok = max(24, (len(t_name) + len(t_arg_raw)) // 4)
                prompt_tok = running_ctx_tok
                _record_llm_turn(prompt_tok, out_tok, ts_sec, in_window=in_window)
                running_ctx_tok = min(MAX_GROK_CONTEXT_WINDOW_TOKENS, running_ctx_tok + out_tok)
                if in_window:
                    if cur_task is None:
                        cur_task = {
                            "kind": "tool-call",
                            "preview": "",
                            "local_actions": [],
                            "tool_names": [],
                            "targets_text": "",
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "duration_ms": 0,
                            "turn_count": 0,
                        }
                    t_preview = _scrub_text(t_arg_raw, 140)
                    cur_task["input_tokens"] += prompt_tok
                    cur_task["output_tokens"] += out_tok
                    cur_task["turn_count"] += 1
                    cur_task["tool_names"].append(t_name)
                    cur_task["targets_text"] = f"{cur_task['targets_text']} {t_preview}".strip()
                    if not cur_task["preview"]:
                        cur_task["preview"] = f"{t_name}: {t_preview}".strip(": ")
                    tool_calls.append({"tool": t_name, "preview": t_preview, "timestamp_sec": ts_sec})

            elif kind == "mcp-app":
                app_name = _scrub_text(
                    entry.get("appName") or entry.get("server") or entry.get("name") or "mcp-app",
                    64,
                )
                app_preview = _scrub_text(
                    _extract_content_text(entry.get("content") or entry.get("result") or entry.get("tool")),
                    140,
                )
                mcp_tok = max(32, (len(app_name) + len(app_preview) + 80) // 4)
                running_ctx_tok = min(MAX_GROK_CONTEXT_WINDOW_TOKENS, running_ctx_tok + mcp_tok)
                if in_window:
                    if cur_task is None:
                        cur_task = {
                            "kind": "mcp-app",
                            "preview": "",
                            "local_actions": [],
                            "tool_names": [],
                            "targets_text": "",
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "duration_ms": 0,
                            "turn_count": 0,
                        }
                    cur_task["tool_names"].append(f"mcp:{app_name}")
                    cur_task["targets_text"] = f"{cur_task['targets_text']} {app_preview}".strip()
                    if not cur_task["preview"]:
                        cur_task["preview"] = f"MCP {app_name}: {app_preview}".strip(": ")
                    mcp_apps.append({"app": app_name, "preview": app_preview, "timestamp_sec": ts_sec})

            elif kind == "voice-call":
                call = entry.get("call") if isinstance(entry.get("call"), dict) else {}
                dur_ms = max(0, int(call.get("durationMs") or 0))
                v_turns = max(0, int(call.get("turnCount") or 0))
                desc = _scrub_text(call.get("description") or "", 160)
                eff_v_turns = max(1, v_turns) if (dur_ms > 0 or v_turns > 0) else 0
                # Estimate audio/realtime transcript tokens (~180 in + ~90 out tok/turn + duration speech)
                speech_tok = round((dur_ms / 60_000.0) * 220.0)
                v_in_tok = eff_v_turns * max(running_ctx_tok, 600) + speech_tok
                v_out_tok = max(30 * eff_v_turns, speech_tok // 2)
                if eff_v_turns > 0:
                    _record_llm_turn(
                        v_in_tok,
                        v_out_tok,
                        ts_sec,
                        turns_n=eff_v_turns,
                        in_window=in_window,
                    )
                if in_window:
                    _flush_cur_task()
                    if eff_v_turns > 0:
                        tasks.append(
                            {
                                "kind": "voice-call",
                                "preview": desc or f"Voice call ({dur_ms / 60_000.0:.1f}m, {eff_v_turns} turns)",
                                "local_actions": [],
                                "tool_names": ["voice-call"],
                                "targets_text": desc,
                                "input_tokens": v_in_tok,
                                "output_tokens": v_out_tok,
                                "duration_ms": dur_ms,
                                "turn_count": eff_v_turns,
                                "modeled_spend_usd": round(
                                    (v_in_tok / 1_000_000.0) * eff_in
                                    + (v_out_tok / 1_000_000.0) * eff_out,
                                    6,
                                ),
                            }
                        )
                    voice_calls.append(
                        {
                            "durationMs": dur_ms,
                            "durationMinutes": round(dur_ms / 60_000.0, 2),
                            "turnCount": v_turns,
                            "description": desc,
                            "timestamp_sec": ts_sec,
                        }
                    )

        _flush_cur_task()

        if cutoff_ts is not None and planner_turns == 0 and not user_messages and not voice_calls:
            skipped_outside_window += 1
            continue

        if planner_turns == 0 and user_messages:
            planner_turns = len(user_messages)
            cum_input_tokens = max(cum_input_tokens, running_ctx_tok * planner_turns)
            cum_fresh_input_tokens = cum_input_tokens
            cum_output_tokens = max(cum_output_tokens, 40 * planner_turns)
            if not tasks:
                tasks.append(
                    {
                        "kind": "chat",
                        "preview": user_messages[0]["preview"],
                        "local_actions": [],
                        "tool_names": [],
                        "targets_text": "",
                        "input_tokens": cum_input_tokens,
                        "output_tokens": cum_output_tokens,
                        "duration_ms": 0,
                        "turn_count": planner_turns,
                        "modeled_spend_usd": round(
                            (cum_input_tokens / 1_000_000.0) * eff_in
                            + (cum_output_tokens / 1_000_000.0) * eff_out,
                            6,
                        ),
                    }
                )

        modeled_usd = round(
            (cum_input_tokens / 1_000_000.0) * eff_in
            + (cum_output_tokens / 1_000_000.0) * eff_out,
            4,
        )
        cached_usd = round(
            (cum_fresh_input_tokens / 1_000_000.0) * eff_in
            + (cum_cache_read_tokens / 1_000_000.0) * eff_cr
            + (cum_output_tokens / 1_000_000.0) * eff_out,
            4,
        )
        voice_total_ms = sum(int(vc["durationMs"]) for vc in voice_calls)
        action_counts: dict[str, int] = {}
        for lt in local_tool_executions:
            act = lt["action"]
            action_counts[act] = action_counts.get(act, 0) + 1

        bot_sessions.append(
            {
                "bot_id": bot_id,
                "name": bot_name,
                "harness": roster_meta.get("harness") or "sand",
                "origin": roster_meta.get("origin") or "desktop",
                "voice_id": roster_meta.get("voiceId") or "",
                "vm_store_path": roster_meta.get("path") or "",
                "entries_count": len(entries),
                "turns": planner_turns,
                "user_messages_count": len(user_messages),
                "bot_replies_count": len(bot_replies),
                "local_tool_executions_count": len(local_tool_executions),
                "local_action_counts": action_counts,
                "local_tool_executions": local_tool_executions,
                "tool_calls_count": len(tool_calls),
                "tool_calls": tool_calls,
                "mcp_apps_count": len(mcp_apps),
                "mcp_apps": mcp_apps,
                "voice_calls_count": len(voice_calls),
                "voice_call_minutes": round(voice_total_ms / 60_000.0, 2),
                "voice_calls": voice_calls,
                "input_tokens": cum_input_tokens,
                "fresh_input_tokens": cum_fresh_input_tokens,
                "cache_read_tokens": cum_cache_read_tokens,
                "live_context_tokens": running_ctx_tok,
                "output_tokens": cum_output_tokens,
                "modeled_spend_usd": modeled_usd,
                "cached_blended_spend_usd": cached_usd,
                "metered_exact": False,
                "first_prompt_preview": user_messages[0]["preview"] if user_messages else "",
                "last_activity_utc": _format_utc_ms(latest_ts),
                "tasks": tasks,
            }
        )

    bot_sessions.sort(key=lambda b: (float(b["modeled_spend_usd"]), int(b["turns"])), reverse=True)
    offloads = classify_grok_task_offloads(
        bot_sessions,
        in_price_per_m=eff_in,
        out_price_per_m=eff_out,
    )

    # Strip internal `tasks` list from top-level bot summaries only? Keep compact `tasks_count` and keep `tasks` lightweight
    for b in bot_sessions:
        b["tasks_count"] = len(b.get("tasks") or [])

    installed = bool(
        persistence_dir.is_dir()
        or daemon_dir.is_dir()
        or paths["desktop_status_path"].is_file()
        or blobs_scanned > 0
    )

    total_turns = sum(int(b["turns"]) for b in bot_sessions)
    total_local_cmds = sum(int(b["local_tool_executions_count"]) for b in bot_sessions)
    total_voice_mins = round(sum(float(b["voice_call_minutes"]) for b in bot_sessions), 2)
    total_in_tok = sum(int(b["input_tokens"]) for b in bot_sessions)
    total_out_tok = sum(int(b["output_tokens"]) for b in bot_sessions)
    total_spend_usd = round(sum(float(b["modeled_spend_usd"]) for b in bot_sessions), 4)
    total_cached_spend_usd = round(
        sum(float(b["cached_blended_spend_usd"]) for b in bot_sessions), 4
    )

    return {
        "installed": installed,
        "window_days": int(days),
        "pricing_model": {
            "model": model,
            "input_price_per_m": float(eff_in),
            "cache_read_price_per_m": float(eff_cr),
            "output_price_per_m": float(eff_out),
        },
        "paths": {
            "persistence_dir_exists": persistence_dir.is_dir(),
            "daemon_dir_exists": daemon_dir.is_dir(),
            "blobs_scanned": blobs_scanned,
            "skipped_outside_window": skipped_outside_window,
        },
        "desktop_status": desktop_status,
        "host_capabilities": host_capabilities,
        "schema_versions": schema_versions,
        "weekly_usage": weekly_usage,
        "daemon": daemon_status,
        "settings": settings_info,
        "retired_tool_ids": retired_ids,
        "retired_tools_count": len(retired_ids),
        "mcp_connected_app_count": mcp_connected_app_count,
        "roster_count": len(roster_by_id),
        "roster_bots": list(roster_by_id.values()),
        "active_bots_count": len(bot_sessions),
        "active_bots": bot_sessions,
        "total_spend_usd": total_spend_usd,
        "total_cached_spend_usd": total_cached_spend_usd,
        "totals": {
            "turns": total_turns,
            "local_tool_executions": total_local_cmds,
            "voice_call_minutes": total_voice_mins,
            "input_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "modeled_spend_usd": total_spend_usd,
            "cached_spend_usd": total_cached_spend_usd,
        },
        "task_offloads": offloads,
    }


def format_grok_audit_section(
    report: dict[str, Any],
    *,
    color: bool | None = None,
    markdown: bool = False,
) -> str:
    """Render Grok Bot (`sand`) quota, active bots, and `$0.00` Apple Silicon offload receipt."""
    wu = report.get("weekly_usage") or {}
    ds = report.get("desktop_status") or {}
    dm = report.get("daemon") or {}
    st = report.get("settings") or {}
    bots = report.get("active_bots") or []
    totals = report.get("totals") or {}
    off = report.get("task_offloads") or {}
    buckets = off.get("buckets") or {}
    pm = report.get("pricing_model") or {}
    in_p = float(pm.get("input_price_per_m", 2.0))
    out_p = float(pm.get("output_price_per_m", 10.0))
    days = int(report.get("window_days", 30))

    plan_lbl = str(wu.get("grokPlanLabel") or wu.get("unifiedPlanName") or "Grok Bot (sand)")
    pct_used = wu.get("percentUsed")
    pct_str = f"{float(pct_used):.1f}%" if isinstance(pct_used, (int, float)) else "n/a"
    reset_str = str(wu.get("nextResetUtc") or "n/a")
    app_ver = str(ds.get("appVersion") or "unknown")
    signed_str = "signed-in" if ds.get("signedIn") else "signed-out"
    d_pid = dm.get("pid")
    d_inf = int(dm.get("inflightCount") or 0)
    daemon_str = f"PID {d_pid} (inflight={d_inf})" if d_pid else "inactive"
    perm_str = str(st.get("localToolPermission") or "default")
    mcp_cnt = int(report.get("mcp_connected_app_count") or 0)
    ret_cnt = int(report.get("retired_tools_count") or 0)

    bucket_order = ("tier0_code", "tier0_eyes_hands", "local_metal_scout", "local_voice_ears")
    active_buckets = [buckets[k] for k in bucket_order if isinstance(buckets.get(k), dict) and int(buckets[k].get("tasks_count", 0)) > 0]

    if markdown:
        md: list[str] = [
            "",
            f"## Grok Bot (`sand` {app_ver}) Weekly Quota & $0.00 Local Metal Offload Audit",
            "",
            f"- **Plan & Weekly Quota:** `{plan_lbl}` • **`{pct_str}` used** (resets `{reset_str}`)"
            + (" • **[WARN] Send Refusal Threshold Active**" if wu.get("wouldRefuseSend") else ""),
            f"- **Local Mac Runtime:** `sand {app_ver}` ({signed_str}) • Daemon `{daemon_str}` • Permission `{perm_str}` • Connected MCP Apps `{mcp_cnt}` • Retired Tool IDs `{ret_cnt}`",
            f"- **{days}d Modeled Grok-4 (`${in_p:g}/${out_p:g}/M`) Spend:** **`${float(totals.get('modeled_spend_usd', 0.0)):,.2f}`** across `{len(bots)}` active bots (`{int(totals.get('turns', 0)):,}` turns, `{int(totals.get('local_tool_executions', 0)):,}` local Mac tool asks, `{float(totals.get('voice_call_minutes', 0.0)):.1f}m` voice)",
        ]
        if bots:
            md.extend(
                [
                    "",
                    "### Active Grok Bots",
                    "",
                    "| Bot Name | Harness / Origin | Turns | Local Mac Tools | Voice Mins | Modeled Spend |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for b in bots[:10]:
                md.append(
                    f"| **{b.get('name', '')}** | `{b.get('harness', 'sand')}` / `{b.get('origin', 'desktop')}` | "
                    f"{int(b.get('turns', 0)):,} | {int(b.get('local_tool_executions_count', 0)):,} | "
                    f"{float(b.get('voice_call_minutes', 0.0)):.1f}m | **${float(b.get('modeled_spend_usd', 0.0)):,.2f}** |"
                )

        if active_buckets:
            md.extend(
                [
                    "",
                    "### Task-to-Code & Local Apple Silicon (`$0.00`) Offload Recommendations",
                    "",
                    "| Offload Target | Tasks | Savable Tokens | Est. Savings | Concrete `body` Command |",
                    "| :--- | ---: | ---: | ---: | :--- |",
                ]
            )
            for bk in active_buckets:
                md.append(
                    f"| **{bk.get('title', '')}** | {int(bk.get('tasks_count', 0)):,} | "
                    f"{int(bk.get('estimated_savable_tokens', 0)):,} | "
                    f"**${float(bk.get('estimated_savable_usd', 0.0)):,.2f}** | "
                    f"`{bk.get('recommended_command', '')}` |"
                )
            md.append("")
            for bk in active_buckets:
                samples = bk.get("sample_tasks") or []
                sample_note = f" _(e.g. `{samples[0][:72]}`)_" if samples else ""
                md.append(f"- **`{bk.get('bucket')}`:** {bk.get('action_summary', '')}{sample_note}")
        return "\n".join(md)

    if color is None:
        color = bool(
            hasattr(sys.stdout, "isatty")
            and sys.stdout.isatty()
            and not os.environ.get("NO_COLOR")
            and os.environ.get("TERM") != "dumb"
        )

    BOLD = "\033[1m" if color else ""
    DIM = "\033[2m" if color else ""
    CYAN = "\033[36m" if color else ""
    GREEN = "\033[32m" if color else ""
    YELLOW = "\033[33m" if color else ""
    RED = "\033[31m" if color else ""
    RESET = "\033[0m" if color else ""

    lines: list[str] = [
        "",
        f"{DIM}{'─' * 78}{RESET}",
        f"{BOLD}GROK BOT (SAND) QUOTA & $0.00 APPLE SILICON OFFLOAD AUDIT{RESET}",
    ]

    if not report.get("installed") and not bots:
        lines.append(f"  {DIM}No local Grok Bot (`sand`) persistence found on this Mac.{RESET}")
        return "\n".join(lines)

    q_color = RED if (isinstance(pct_used, (int, float)) and float(pct_used) >= 80.0) else (YELLOW if (isinstance(pct_used, (int, float)) and float(pct_used) >= 50.0) else GREEN)
    refuse_tag = f" {RED}[LOCKED]{RESET}" if wu.get("wouldRefuseSend") else ""
    short_plan = plan_lbl[:20]
    short_reset = reset_str[:16] if reset_str != "n/a" else "n/a"
    d_short = f"PID {d_pid} (q={d_inf})" if d_pid else "inactive"
    lines.append(
        f"  {BOLD}Plan & Quota:{RESET}  {short_plan} • {q_color}{pct_str} used{RESET} (reset {short_reset}){refuse_tag}"
    )
    lines.append(
        f"  {BOLD}Sand Runtime:{RESET}  v{app_ver.lstrip('v')} ({signed_str}) • {d_short} • perm={perm_str[:10]} • MCP={mcp_cnt}"
    )

    if bots:
        lines.append("")
        lines.append(
            f"  {DIM}{'Active Bot':<24} {'Turns':>7} {'Mac Cmds':>9} {'Voice':>8}  {'Grok-4 ($2/$10)':>15}{RESET}"
        )
        for b in bots[:8]:
            b_lbl = str(b.get("name") or b.get("bot_id", ""))[:24]
            b_trns = int(b.get("turns", 0))
            b_cmds = int(b.get("local_tool_executions_count", 0))
            b_vstr = f"{float(b.get('voice_call_minutes', 0.0)):.1f}m"
            b_usd = f"${float(b.get('modeled_spend_usd', 0.0)):,.2f}"
            lines.append(
                f"  {b_lbl:<24} {b_trns:>7,} {b_cmds:>9,} {b_vstr:>8}  {b_usd:>15}"
            )
    else:
        lines.append(f"  {DIM}Active Bots: 0 sessions in last {days}d ({int(report.get('roster_count', 0))} in roster).{RESET}")

    if active_buckets:
        tot_sav_u = float(off.get("total_estimated_savable_usd", 0.0))
        off_pct = float(off.get("offload_share_pct", 0.0))
        lines.append("")
        lines.append(
            f"  {BOLD}Task-to-Code & Local Metal ($0.00) Offload{RESET}  "
            f"{GREEN}(Save ~${tot_sav_u:,.2f} / {off_pct:.0f}%){RESET}"
        )
        short_Cmds = {
            "tier0_code": ("Tier 0 Code/Cron", "body lower --from-audit  # $0 launchd/Python"),
            "tier0_eyes_hands": ("Local Eyes+Hands", "body eyes --app <App> && body hands  # ~90% cut"),
            "local_metal_scout": ("Local Metal :9379", "body scout <path>  # or body proxy ($0 MLX)"),
            "local_voice_ears": ("Local Voice Ears", "body ears  # $0 Parakeet/MLX local STT"),
        }
        for bk in active_buckets:
            bkey = str(bk.get("bucket") or "")
            lbl_s, cmd_s = short_Cmds.get(bkey, (bkey[:16], str(bk.get("recommended_command") or "")))
            t_cnt = int(bk.get("tasks_count", 0))
            s_tok = int(bk.get("estimated_savable_tokens", 0))
            s_usd = float(bk.get("estimated_savable_usd", 0.0))
            extra = f", {float(bk.get('call_minutes', 0.0)):.1f}m" if bkey == "local_voice_ears" else ""
            lines.append(
                f"  • {BOLD}{lbl_s:<16}{RESET} {t_cnt:>2}t ({s_tok:,} tok{extra}) -> {GREEN}Save ${s_usd:,.2f}{RESET}"
            )
            lines.append(f"    {CYAN}$ {cmd_s}{RESET}")
        lines.append(
            f"  {DIM}Stack: body lower (Tier 0) • body eyes/hands (AX) • body scout/proxy{RESET}"
        )

    return "\n".join(lines)


__all__ = [
    "classify_grok_task_offloads",
    "decode_sand_blob_key",
    "encode_sand_blob_key",
    "format_grok_audit_section",
    "inspect_grok_bot_telemetry",
    "resolve_grok_paths",
]
