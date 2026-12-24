"""Read-only Native Grok Build (`~/.grok/build-desktop` & `~/.grok/agent-host-daemon`) Audit & Spend Scanner.

Strictly local, zero-network, zero-secret-leakage inspector for:
- `~/.grok/build-desktop/` (`host-skills.json`, `plugin-mcp/`, `model-catalog.json`, `byok.json`)
- `~/.grok/agent-host-daemon/` (`data.sqlite`, `sessions/*/meta.json`, `sessions/*/session.sqlite`,
  `cursor_agent_stores/`, `mcp/mcp-approvals.json`, `daemon.json`)

Emits standard `finops_audit` / `universal_spend` / Mint Spend Categories thread records
(`harness="grok_build"`, provider `"xai"`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from whole_body_compute.redaction import redact_secrets

logger = logging.getLogger(__name__)

# Default xAI Grok Build pricing (USD per 1M tokens)
DEFAULT_GROK_BUILD_IN_PRICE_PER_M = 2.0
DEFAULT_GROK_BUILD_OUT_PRICE_PER_M = 10.0
_CHARS_PER_TOKEN = 4.0
_OVERSIZED_TOOL_CHAR_THRESHOLD = 16_000  # ~4,000 tokens per individual tool output

_SYSTEM_MODEL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"powered\s+by\s+(grok[\s\-_]*[0-9]+(?:\.[0-9]+)?(?:\s*fast)?)", re.IGNORECASE), ""),
    (re.compile(r"you\s+are\s+(codex[\s\-_]*[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE), ""),
    (re.compile(r"you\s+are\s+(claude[\s\-_]*[a-z0-9.\-]+)", re.IGNORECASE), ""),
    (re.compile(r"powered\s+by\s+(gpt[\s\-_]*[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE), ""),
    (re.compile(r"powered\s+by\s+(gemini[\s\-_]*[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE), ""),
)

_WBC_SKILL_NAMES = frozenset(
    {
        "wbc-local-scout",
        "wbc-body-reflex",
        "local-scout",
        "whole-body-compute",
        "wbc-plan",
        "local-dev",
        "local-qa",
    }
)


def _normalize_model_slug(raw: str) -> str:
    cleaned = re.sub(r"[\s_]+", "-", str(raw or "").strip().lower()).strip("-")
    return cleaned or "grok-4.7"


def _infer_model_family(model: str) -> str:
    low = str(model or "").lower()
    if "grok" in low:
        return "grok"
    if "codex" in low or "gpt" in low or low.startswith(("o1", "o3")):
        return "openai"
    if "claude" in low:
        return "anthropic"
    if "gemini" in low:
        return "gemini"
    return "grok"


def _model_rates(
    model: str,
    default_in: float,
    default_out: float,
    *,
    explicit_override: bool = False,
) -> tuple[float, float, float]:
    """Return `(input_per_m, cache_read_per_m, output_per_m)` USD rates."""
    if explicit_override:
        in_p = float(default_in)
        return (in_p, in_p * 0.25, float(default_out))
    from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing

    in_p, _cw_p, cr_p, out_p = lookup_proxy_model_pricing(model)
    return (float(in_p), float(cr_p), float(out_p))


def _ms_to_epoch_seconds(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if f <= 0:
        return None
    return f / 1000.0 if f > 1e11 else f


def _safe_read_json(path: Path, max_bytes: int = 16 * 1024 * 1024) -> Any | None:
    """Strictly read-only JSON reader that refuses auth/secret/credential files."""
    try:
        low = path.name.lower()
        if any(tok in low for tok in ("auth", "secret", "credential", "token")):
            return None
        if not path.is_file() or path.is_symlink():
            return None
        if path.stat().st_size > max_bytes:
            return None
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError, TypeError):
        return None


def resolve_grok_build_paths(
    grok_build_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Resolve native `~/.grok/build-desktop` and `~/.grok/agent-host-daemon` paths.

    Accepts `grok_build_dir` pointing to:
      1. `~/.grok` (containing `build-desktop/` and/or `agent-host-daemon/`),
      2. `~/.grok/agent-host-daemon` directly,
      3. `~/.grok/build-desktop` directly, or
      4. A mock home directory containing `.grok/`.
    """
    env_dir = os.environ.get("WBC_GROK_BUILD_DIR") or os.environ.get("GROK_BUILD_DIR")
    explicit = grok_build_dir if grok_build_dir is not None else env_dir
    eff_home = Path(
        home_dir or os.environ.get("WBC_AUDIT_HOME_DIR") or Path.home()
    ).expanduser()

    if explicit is not None and str(explicit).strip():
        root = Path(str(explicit)).expanduser()
        if (root / ".grok").is_dir():
            grok_root = root / ".grok"
        elif root.name in ("agent-host-daemon", "build-desktop"):
            grok_root = root.parent
        else:
            grok_root = root
    else:
        grok_root = eff_home / ".grok"

    build_desktop = grok_root / "build-desktop"
    daemon_dir = grok_root / "agent-host-daemon"
    return {
        "grok_root": grok_root,
        "build_desktop_dir": build_desktop,
        "host_skills_path": build_desktop / "host-skills.json",
        "plugin_mcp_dir": build_desktop / "plugin-mcp",
        "origin_mcp_path": build_desktop / "plugin-mcp" / "origin-mcp.json",
        "model_catalog_path": build_desktop / "model-catalog.json",
        "byok_path": build_desktop / "byok.json",
        "daemon_dir": daemon_dir,
        "daemon_json_path": daemon_dir / "daemon.json",
        "data_sqlite_path": daemon_dir / "data.sqlite",
        "sessions_dir": daemon_dir / "sessions",
        "cursor_agent_stores_dir": daemon_dir / "cursor_agent_stores",
        "mcp_dir": daemon_dir / "mcp",
        "mcp_approvals_path": daemon_dir / "mcp" / "mcp-approvals.json",
    }


def _read_daemon_exec_configs(data_sqlite_path: Path) -> dict[str, dict[str, Any]]:
    """Read `agentHostDaemon:execConfig:<sid>` and cache opt-in flags from `data.sqlite` (read-only)."""
    configs: dict[str, dict[str, Any]] = {}
    if not data_sqlite_path.is_file() or data_sqlite_path.is_symlink():
        return configs
    con: sqlite3.Connection | None = None
    try:
        uri = f"{data_sqlite_path.resolve().as_uri()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=0.5)
        con.execute("PRAGMA busy_timeout = 500")
        tables = {
            str(r[0])
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "ItemTable" not in tables:
            return configs
        for key, raw_val in con.execute("SELECT key, value FROM ItemTable").fetchall():
            ks = str(key or "")
            if ks.startswith("agentHostDaemon:execConfig:"):
                sid = ks.split("agentHostDaemon:execConfig:", 1)[1].strip()
                txt = raw_val.decode("utf-8", "replace") if isinstance(raw_val, bytes) else str(raw_val or "")
                try:
                    parsed = json.loads(txt)
                    if isinstance(parsed, dict) and sid:
                        configs[sid] = parsed
                except ValueError:
                    continue
    except (OSError, sqlite3.Error) as exc:
        logger.debug("Grok Build data.sqlite read skipped %s: %s", data_sqlite_path, exc)
    finally:
        if con is not None:
            try:
                con.close()
            except sqlite3.Error:
                pass
    return configs


def _extract_model_from_system_prompt(content: str) -> str:
    head = "\n".join(content.splitlines()[:6])
    for pat, _ in _SYSTEM_MODEL_PATTERNS:
        m = pat.search(head)
        if m:
            return _normalize_model_slug(m.group(1))
    return ""


def _extract_assistant_model_name(obj: dict[str, Any]) -> str:
    """Extract the authoritative per-turn `modelName` (e.g. `grok-4.7-high-fast`) from an assistant blob."""
    direct = obj.get("modelName")
    if isinstance(direct, str) and direct.strip():
        return _normalize_model_slug(direct)
    po = obj.get("providerOptions")
    if isinstance(po, dict):
        cursor_po = po.get("cursor")
        if isinstance(cursor_po, dict):
            mn = cursor_po.get("modelName")
            if isinstance(mn, str) and mn.strip():
                return _normalize_model_slug(mn)
    cnt = obj.get("content")
    if isinstance(cnt, list):
        for item in cnt:
            if not isinstance(item, dict):
                continue
            item_po = item.get("providerOptions")
            if not isinstance(item_po, dict):
                continue
            cursor_po = item_po.get("cursor")
            if isinstance(cursor_po, dict):
                mn = cursor_po.get("modelName")
                if isinstance(mn, str) and mn.strip():
                    return _normalize_model_slug(mn)
    return ""


def _pick_dominant_model(counts: dict[str, int], last_seen: str) -> str:
    if not counts:
        return ""
    best_count = max(counts.values())
    if last_seen and counts.get(last_seen) == best_count:
        return last_seen
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _extract_tool_bloat_hint(obj: dict[str, Any]) -> str:
    """Extract a tool name hint from a `role == 'tool'` cursorDiskKV blob."""
    for k in ("toolName", "name", "tool"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    cnt = obj.get("content")
    if isinstance(cnt, list):
        for item in cnt:
            if not isinstance(item, dict):
                continue
            for k in ("toolName", "name", "tool"):
                v = item.get(k)
                if isinstance(v, str) and v.strip():
                    return v.strip()
    return ""


def _scan_session_sqlite(session_sqlite_path: Path) -> dict[str, Any]:
    """Scan a single `sessions/<id>/session.sqlite` (`cursorDiskKV`) strictly read-only."""
    roles: dict[str, int] = {}
    role_chars: dict[str, int] = {}
    detected_model = ""
    fallback_explicit_model = ""
    assistant_model_counts: dict[str, int] = {}
    last_assistant_model = ""
    regex_model_name_counts: dict[str, int] = {}
    last_regex_model_name = ""
    blob_rows = 0
    unfiltered_tool_bloat_tokens = 0
    monster_read_bloat_tokens = 0
    shell_dump_bloat_tokens = 0
    oversized_tool_outputs = 0
    offender_excess: dict[str, int] = {}

    if not session_sqlite_path.is_file() or session_sqlite_path.is_symlink():
        return {
            "roles": roles,
            "role_chars": role_chars,
            "primary_model": detected_model,
            "blob_rows": 0,
            "unfiltered_tool_bloat_tokens": 0,
            "monster_read_bloat_tokens": 0,
            "shell_dump_bloat_tokens": 0,
            "wasted_bloat_tokens": 0,
            "oversized_tool_outputs": 0,
            "top_offender_tool": "grok_build",
        }

    con: sqlite3.Connection | None = None
    try:
        uri = f"{session_sqlite_path.resolve().as_uri()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=0.5)
        con.execute("PRAGMA busy_timeout = 500")
        tables = {
            str(r[0])
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "cursorDiskKV" not in tables:
            return {
                "roles": roles,
                "role_chars": role_chars,
                "primary_model": detected_model,
                "blob_rows": 0,
                "unfiltered_tool_bloat_tokens": 0,
                "monster_read_bloat_tokens": 0,
                "shell_dump_bloat_tokens": 0,
                "wasted_bloat_tokens": 0,
                "oversized_tool_outputs": 0,
                "top_offender_tool": "grok_build",
            }

        _json_decoder = json.JSONDecoder()
        _model_name_re = re.compile(r'"modelName"\s*:\s*"([^"]+)"')
        _model_fallback_re = re.compile(r'"(model|modelId)"\s*:\s*"([^"]+)"')
        _seen_role_hashes: set[str] = set()
        for _k, raw_v in con.execute("SELECT key, value FROM cursorDiskKV").fetchall():
            blob_rows += 1
            if not isinstance(raw_v, (bytes, str)):
                continue
            txt = raw_v.decode("utf-8", "replace") if isinstance(raw_v, bytes) else raw_v

            obj: dict[str, Any] | None = None
            idx = txt.find("{")
            if idx >= 0:
                try:
                    decoded, _ = _json_decoder.raw_decode(txt, idx)
                    if isinstance(decoded, dict):
                        obj = decoded
                except ValueError:
                    obj = None

            role = str(obj.get("role") or "").strip().lower() if obj is not None else ""
            if obj is not None and role:
                cnt = obj.get("content", "")
                if isinstance(cnt, str):
                    cnt_str = cnt
                    if role == "system" and not detected_model:
                        detected_model = _extract_model_from_system_prompt(cnt)
                else:
                    try:
                        cnt_str = json.dumps(cnt)
                    except (TypeError, ValueError):
                        cnt_str = str(cnt)
                blob_hash = hashlib.sha256(
                    f"{role}:{cnt_str}".encode("utf-8", "replace")
                ).hexdigest()
                if blob_hash not in _seen_role_hashes:
                    _seen_role_hashes.add(blob_hash)
                    clen = len(cnt_str)
                    roles[role] = roles.get(role, 0) + 1
                    role_chars[role] = role_chars.get(role, 0) + clen

                    if role == "tool" and clen > _OVERSIZED_TOOL_CHAR_THRESHOLD:
                        excess_tok = max(0, round((clen - _OVERSIZED_TOOL_CHAR_THRESHOLD) / _CHARS_PER_TOKEN))
                        if excess_tok > 0:
                            oversized_tool_outputs += 1
                            unfiltered_tool_bloat_tokens += excess_tok
                            tool_hint = _extract_tool_bloat_hint(obj)
                            hint_low = tool_hint.lower()
                            if any(k in hint_low for k in ("read", "view_file", "fileread", "cat")):
                                monster_read_bloat_tokens += excess_tok
                                offender_key = tool_hint or "Read"
                            elif any(k in hint_low for k in ("shell", "bash", "run_command", "exec", "terminal")):
                                shell_dump_bloat_tokens += excess_tok
                                offender_key = tool_hint or "Shell"
                            else:
                                offender_key = tool_hint or "tool"
                            offender_excess[offender_key] = offender_excess.get(offender_key, 0) + excess_tok

                if role == "assistant":
                    asst_mn = _extract_assistant_model_name(obj)
                    if asst_mn:
                        assistant_model_counts[asst_mn] = assistant_model_counts.get(asst_mn, 0) + 1
                        last_assistant_model = asst_mn

            # Avoid letting tool stdout/file reads (role == "tool") spoof model metadata
            if role != "tool":
                for mv in _model_name_re.findall(txt):
                    if mv.strip():
                        norm_mn = _normalize_model_slug(mv)
                        regex_model_name_counts[norm_mn] = regex_model_name_counts.get(norm_mn, 0) + 1
                        last_regex_model_name = norm_mn
                if not fallback_explicit_model:
                    if obj is not None:
                        for mk in ("modelName", "model", "modelId"):
                            mv = obj.get(mk)
                            if isinstance(mv, str) and mv.strip():
                                fallback_explicit_model = _normalize_model_slug(mv)
                                break
                    if not fallback_explicit_model:
                        for _, mv in _model_fallback_re.findall(txt):
                            if mv.strip():
                                fallback_explicit_model = _normalize_model_slug(mv)
                                break
    except (OSError, sqlite3.Error) as exc:
        logger.debug("Grok Build session.sqlite read skipped %s: %s", session_sqlite_path, exc)
    finally:
        if con is not None:
            try:
                con.close()
            except sqlite3.Error:
                pass

    primary_model = (
        _pick_dominant_model(assistant_model_counts, last_assistant_model)
        or _pick_dominant_model(regex_model_name_counts, last_regex_model_name)
        or fallback_explicit_model
        or detected_model
    )

    top_offender_tool = (
        max(offender_excess.items(), key=lambda kv: kv[1])[0]
        if offender_excess
        else "grok_build"
    )

    return {
        "roles": roles,
        "role_chars": role_chars,
        "primary_model": primary_model,
        "blob_rows": blob_rows,
        "unfiltered_tool_bloat_tokens": unfiltered_tool_bloat_tokens,
        "monster_read_bloat_tokens": monster_read_bloat_tokens,
        "shell_dump_bloat_tokens": shell_dump_bloat_tokens,
        "wasted_bloat_tokens": unfiltered_tool_bloat_tokens,
        "oversized_tool_outputs": oversized_tool_outputs,
        "top_offender_tool": top_offender_tool,
    }


def _inspect_byok_flags(byok_path: Path) -> dict[str, Any]:
    """Read only boolean provider flags from `byok.json` (never reads or exposes key strings)."""
    out: dict[str, Any] = {
        "present": False,
        "use_openai": False,
        "use_claude": False,
        "use_google": False,
        "use_azure": False,
        "use_bedrock": False,
        "custom_openai_base_url": False,
    }
    raw = _safe_read_json(byok_path, max_bytes=256 * 1024)
    if not isinstance(raw, dict):
        return out
    out["present"] = True
    out["use_openai"] = bool(raw.get("useOpenAIKey"))
    out["use_claude"] = bool(raw.get("useClaudeKey"))
    out["use_google"] = bool(raw.get("useGoogleKey"))
    out["use_azure"] = bool(raw.get("useAzure"))
    out["use_bedrock"] = bool(raw.get("useBedrock"))
    out["custom_openai_base_url"] = bool(str(raw.get("openAIBaseUrl") or "").strip())
    return out


def _inspect_host_skills(host_skills_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "present": False,
        "accounts_count": 0,
        "workspaces_count": 0,
        "total_skills": 0,
        "wbc_skills_found": [],
        "wbc_skills_present": False,
    }
    raw = _safe_read_json(host_skills_path, max_bytes=16 * 1024 * 1024)
    if not isinstance(raw, dict):
        return out
    out["present"] = True
    accounts = raw.get("accounts")
    if not isinstance(accounts, dict):
        return out
    out["accounts_count"] = len(accounts)
    wbc_found: set[str] = set()
    ws_count = 0
    total_skills = 0
    for acc_data in accounts.values():
        if not isinstance(acc_data, dict):
            continue
        slots = acc_data.get("slots")
        if not isinstance(slots, dict):
            continue
        skills_slot = slots.get("skills")
        val = skills_slot.get("value") if isinstance(skills_slot, dict) else None
        if not isinstance(val, list):
            continue
        for ws_entry in val:
            if not isinstance(ws_entry, dict):
                continue
            ws_count += 1
            rows = ws_entry.get("rows")
            if not isinstance(rows, list):
                continue
            total_skills += len(rows)
            for row in rows:
                if not isinstance(row, dict):
                    continue
                rname = str(row.get("name") or "").strip().strip('"').lower()
                if rname in _WBC_SKILL_NAMES or rname.startswith("wbc-") or "whole-body-compute" in rname:
                    wbc_found.add(rname)
    out["workspaces_count"] = ws_count
    out["total_skills"] = total_skills
    out["wbc_skills_found"] = sorted(wbc_found)
    out["wbc_skills_present"] = bool(wbc_found)
    return out


def _inspect_mcp_approvals(
    approvals_path: Path,
    origin_mcp_path: Path,
) -> dict[str, Any]:
    approved_ids: list[str] = []
    raw = _safe_read_json(approvals_path, max_bytes=1024 * 1024)
    if isinstance(raw, list):
        approved_ids = [str(x).strip() for x in raw if str(x or "").strip()]
    elif isinstance(raw, dict):
        approved_ids = [str(k).strip() for k in raw if str(k or "").strip()]

    origin_raw = _safe_read_json(origin_mcp_path, max_bytes=64 * 1024)
    origin_disabled = bool(origin_raw.get("disabled")) if isinstance(origin_raw, dict) else False

    wbc_local_approved = any("wbc-local-agents" in item.lower() for item in approved_ids)
    wbc_receipt_approved = any("wbc-receipt" in item.lower() for item in approved_ids)
    return {
        "approvals_present": approvals_path.is_file(),
        "approved_count": len(approved_ids),
        "approved_ids": approved_ids[:50],
        "wbc_local_agents_approved": wbc_local_approved,
        "wbc_receipt_approved": wbc_receipt_approved,
        "origin_mcp_present": origin_mcp_path.is_file(),
        "origin_mcp_disabled": origin_disabled,
    }


def inspect_grok_build_native(
    grok_build_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
    *,
    days: int = 30,
    window_seconds: float | None = None,
    since_ts: float | None = None,
    in_price_per_m: float = DEFAULT_GROK_BUILD_IN_PRICE_PER_M,
    out_price_per_m: float = DEFAULT_GROK_BUILD_OUT_PRICE_PER_M,
    now: float | None = None,
    explicit_price_override: bool = False,
) -> dict[str, Any]:
    """Inspect native `~/.grok/build-desktop` & `~/.grok/agent-host-daemon` strictly read-only."""
    paths = resolve_grok_build_paths(grok_build_dir=grok_build_dir, home_dir=home_dir)
    installed = (
        paths["build_desktop_dir"].is_dir()
        or paths["daemon_dir"].is_dir()
        or paths["sessions_dir"].is_dir()
    )
    eff_now = float(now) if now is not None and now > 0 else time.time()
    if since_ts is not None:
        cutoff: float | None = float(since_ts)
    elif window_seconds is not None and float(window_seconds) > 0.0:
        cutoff = eff_now - float(window_seconds)
    elif days and days > 0:
        cutoff = eff_now - (float(days) * 86400.0)
    else:
        cutoff = None

    daemon_meta = _safe_read_json(paths["daemon_json_path"], max_bytes=64 * 1024)
    daemon_info: dict[str, Any] = {}
    if isinstance(daemon_meta, dict):
        daemon_info = {
            "pid": daemon_meta.get("pid"),
            "cursor_version": str(daemon_meta.get("cursorVersion") or ""),
            "built": bool(daemon_meta.get("built", False)),
            "start_time": str(daemon_meta.get("startTime") or ""),
            "build_date": str(daemon_meta.get("buildDate") or ""),
        }

    exec_configs = _read_daemon_exec_configs(paths["data_sqlite_path"])
    byok_info = _inspect_byok_flags(paths["byok_path"])
    host_skills_info = _inspect_host_skills(paths["host_skills_path"])
    mcp_info = _inspect_mcp_approvals(paths["mcp_approvals_path"], paths["origin_mcp_path"])

    stores_count = 0
    if paths["cursor_agent_stores_dir"].is_dir():
        try:
            stores_count = sum(1 for p in paths["cursor_agent_stores_dir"].iterdir() if p.is_dir())
        except OSError:
            stores_count = 0

    sessions: list[dict[str, Any]] = []
    tot_turns = 0
    tot_tools = 0
    tot_in_tok = 0
    tot_out_tok = 0
    tot_spend = 0.0

    sessions_dir = paths["sessions_dir"]
    if sessions_dir.is_dir():
        try:
            entries = sorted(sessions_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            entries = []
        for sdir in entries:
            if not sdir.is_dir() or sdir.is_symlink():
                continue
            sid = sdir.name.strip()
            if not sid:
                continue
            meta = _safe_read_json(sdir / "meta.json", max_bytes=512 * 1024)
            meta_dict = meta if isinstance(meta, dict) else {}
            created_s = _ms_to_epoch_seconds(meta_dict.get("createdAtMs"))
            updated_s = _ms_to_epoch_seconds(meta_dict.get("updatedAtMs")) or created_s
            if updated_s is None:
                try:
                    updated_s = sdir.stat().st_mtime
                except OSError:
                    updated_s = eff_now
            if cutoff is not None and updated_s < cutoff:
                continue

            sql_info = _scan_session_sqlite(sdir / "session.sqlite")
            roles = sql_info["roles"]
            role_chars = sql_info["role_chars"]
            exec_cfg = exec_configs.get(sid) or {}

            ws_paths = meta_dict.get("workspacePaths") or exec_cfg.get("workspacePaths") or []
            if not isinstance(ws_paths, list):
                ws_paths = []
            ws_paths_clean = [str(w).strip() for w in ws_paths if str(w or "").strip()]
            repo_name = Path(ws_paths_clean[0]).name if ws_paths_clean else ""

            assistant_turns = int(roles.get("assistant", 0))
            user_turns = int(roles.get("user", 0))
            tool_calls = int(roles.get("tool", 0))
            turns = max(assistant_turns, user_turns, 1 if sql_info["blob_rows"] > 0 else 0)

            sys_chars = int(role_chars.get("system", 0))
            user_chars = int(role_chars.get("user", 0))
            tool_chars = int(role_chars.get("tool", 0))
            asst_chars = int(role_chars.get("assistant", 0))

            # Estimate cumulative context tokens across assistant turns
            # System prompt + growing user/tool context re-read on subsequent turns
            base_in_chars = sys_chars + user_chars + tool_chars
            out_tokens = max(0, round(asst_chars / _CHARS_PER_TOKEN))
            if turns > 1 and base_in_chars > 0:
                # Triangular context accumulation for multi-turn agentic loops
                effective_in_chars = int(sys_chars * turns + (user_chars + tool_chars) * ((turns + 1) / 2.0))
            else:
                effective_in_chars = base_in_chars
            # Current live context tokens = all deduplicated role chars (incl. assistant history) / chars-per-token
            live_context_tokens = max(0, round((base_in_chars + asst_chars) / _CHARS_PER_TOKEN))
            input_tokens = max(0, round(effective_in_chars / _CHARS_PER_TOKEN))

            primary_model = sql_info["primary_model"] or "grok-4.7"
            in_rate, cr_rate, out_rate = _model_rates(
                primary_model,
                in_price_per_m,
                out_price_per_m,
                explicit_override=explicit_price_override,
            )
            # When requestContextCache is active across multi-turn sessions, model 50% cache-read @ canonical rate
            cache_opt_in = bool(exec_cfg.get("requestContextCache", False))
            cache_read_tok = int(input_tokens * 0.5) if (cache_opt_in and turns > 1) else 0
            fresh_in_tok = max(0, input_tokens - cache_read_tok)
            fresh_usd = (fresh_in_tok / 1_000_000.0) * in_rate
            cache_usd = (cache_read_tok / 1_000_000.0) * cr_rate
            out_usd = (out_tokens / 1_000_000.0) * out_rate
            est_spend = round(fresh_usd + cache_usd + out_usd, 6)

            raw_title = str(meta_dict.get("title") or "").strip()
            safe_title = redact_secrets(raw_title)[:120] if raw_title else f"Grok Build {sid[:8]}"

            sessions.append(
                {
                    "session_id": sid,
                    "title": safe_title,
                    "origin": str(meta_dict.get("origin") or "host-native"),
                    "is_archived": bool(meta_dict.get("isArchived", False)),
                    "workspace_paths": ws_paths_clean,
                    "repo": repo_name,
                    "primary_model": primary_model,
                    "request_context_cache": cache_opt_in,
                    "roles": roles,
                    "turns": turns,
                    "tool_calls": tool_calls,
                    "input_tokens": input_tokens,
                    "output_tokens": out_tokens,
                    "live_context_tokens": live_context_tokens,
                    "wasted_bloat_tokens": int(sql_info.get("wasted_bloat_tokens") or 0),
                    "unfiltered_tool_bloat_tokens": int(sql_info.get("unfiltered_tool_bloat_tokens") or 0),
                    "monster_read_bloat_tokens": int(sql_info.get("monster_read_bloat_tokens") or 0),
                    "shell_dump_bloat_tokens": int(sql_info.get("shell_dump_bloat_tokens") or 0),
                    "oversized_tool_outputs": int(sql_info.get("oversized_tool_outputs") or 0),
                    "top_offender_tool": str(sql_info.get("top_offender_tool") or "grok_build"),
                    "estimated_spend_usd": est_spend,
                    "metered_exact": False,
                    "created_at_s": created_s or updated_s,
                    "updated_at_s": updated_s,
                }
            )
            tot_turns += turns
            tot_tools += tool_calls
            tot_in_tok += input_tokens
            tot_out_tok += out_tokens
            tot_spend += est_spend

    return {
        "installed": installed,
        "paths": {k: str(v) for k, v in paths.items()},
        "daemon": daemon_info,
        "byok": byok_info,
        "host_skills": host_skills_info,
        "mcp": mcp_info,
        "model_catalog_present": paths["model_catalog_path"].is_file(),
        "data_sqlite_present": paths["data_sqlite_path"].is_file(),
        "cursor_agent_stores_count": stores_count,
        "sessions": sessions,
        "totals": {
            "sessions": len(sessions),
            "turns": tot_turns,
            "tool_calls": tot_tools,
            "input_tokens": tot_in_tok,
            "output_tokens": tot_out_tok,
            "estimated_spend_usd": round(tot_spend, 4),
        },
    }


def scan_grok_build_spend(
    grok_build_dir: Path | str | None = None,
    window_seconds: float = 0.0,
    now: float = 0.0,
    in_price_per_m: float = DEFAULT_GROK_BUILD_IN_PRICE_PER_M,
    out_price_per_m: float = DEFAULT_GROK_BUILD_OUT_PRICE_PER_M,
    *,
    explicit_price_override: bool = False,
    since_ts: float | None = None,
) -> list[dict[str, Any]]:
    """Scan native `~/.grok/agent-host-daemon` sessions and emit FinOps thread records."""
    eff_now = float(now) if now and now > 0.0 else time.time()

    telemetry = inspect_grok_build_native(
        grok_build_dir=grok_build_dir,
        days=0,
        window_seconds=window_seconds,
        since_ts=since_ts,
        in_price_per_m=in_price_per_m,
        out_price_per_m=out_price_per_m,
        now=eff_now,
        explicit_price_override=explicit_price_override,
    )
    records: list[dict[str, Any]] = []
    for sess in telemetry.get("sessions") or []:
        sid = str(sess.get("session_id") or "").strip()
        if not sid:
            continue
        in_tok = int(sess.get("input_tokens") or 0)
        out_tok = int(sess.get("output_tokens") or 0)
        turns = int(sess.get("turns") or 0)
        tool_calls = int(sess.get("tool_calls") or 0)
        est_usd = float(sess.get("estimated_spend_usd") or 0.0)
        if (in_tok + out_tok) == 0 and est_usd <= 0.0:
            continue

        model = str(sess.get("primary_model") or "grok-4.7")
        in_rate, cr_rate, out_rate = _model_rates(
            model,
            in_price_per_m,
            out_price_per_m,
            explicit_override=explicit_price_override,
        )
        cache_opt_in = bool(sess.get("request_context_cache", False))
        cache_read_tok = int(in_tok * 0.5) if (cache_opt_in and turns > 1) else 0
        fresh_in_tok = max(0, in_tok - cache_read_tok)
        fresh_usd = round((fresh_in_tok / 1_000_000.0) * in_rate, 6)
        cache_usd = round((cache_read_tok / 1_000_000.0) * cr_rate, 6)
        out_usd = round((out_tok / 1_000_000.0) * out_rate, 6)
        est_usd = round(fresh_usd + cache_usd + out_usd, 6)
        total_tok = in_tok + out_tok
        steps = max(turns, turns + tool_calls)

        model_usage = {
            f"xai:{model}": {
                "key": f"xai:{model}",
                "label": model,
                "billing_provider": "xai",
                "billing_base_url": "",
                "is_local": False,
                "family": _infer_model_family(model),
                "turns": turns or 1,
                "billed_input_tokens": fresh_in_tok,
                "cache_create_tokens": 0,
                "cache_read_tokens": cache_read_tok,
                "output_tokens": out_tok,
                "fresh_input_usd": fresh_usd,
                "cache_read_usd": cache_usd,
                "output_usd": out_usd,
                "spend_usd": est_usd,
            }
        }

        wasted_bloat = int(sess.get("wasted_bloat_tokens") or 0)
        unfiltered_bloat = int(sess.get("unfiltered_tool_bloat_tokens") or 0)
        monster_read_bloat = int(sess.get("monster_read_bloat_tokens") or 0)
        shell_dump_bloat = int(sess.get("shell_dump_bloat_tokens") or 0)
        oversized_outputs = int(sess.get("oversized_tool_outputs") or 0)
        if monster_read_bloat > 0 and monster_read_bloat >= shell_dump_bloat:
            bloat_trigger = "monster_read"
        elif shell_dump_bloat > 0:
            bloat_trigger = "shell_dump"
        elif wasted_bloat > 0:
            bloat_trigger = "unfiltered_tool"
        else:
            bloat_trigger = "none"
        top_offender_tool = (
            str(sess.get("top_offender_tool") or "grok_build")
            if wasted_bloat > 0
            else "grok_build"
        )

        records.append(
            {
                "harness": "grok_build",
                "conv_id": f"grok_build:{sid}",
                "short_id": sid[:8],
                "session_regime": "marathon" if turns >= 25 else "sprint",
                "steps": steps,
                "planner_turns": turns,
                "truncated_steps": oversized_outputs,
                "transcript_bytes": max(0, total_tok * 4),
                "transcript_kb": round((total_tok * 4) / 1024.0, 1),
                "bloat_trigger": bloat_trigger,
                "top_offender_tool": top_offender_tool,
                "raw_unbounded_quadratic_tokens": in_tok,
                "actual_cumulative_input_tokens": in_tok,
                "fresh_input_tokens": fresh_in_tok,
                "cache_read_tokens": cache_read_tok,
                "output_tokens": out_tok,
                "wasted_bloat_tokens": wasted_bloat,
                "quadratic_post_saturation_tokens": 0,
                "unfiltered_tool_bloat_tokens": unfiltered_bloat,
                "shell_dump_bloat_tokens": shell_dump_bloat,
                "monster_read_bloat_tokens": monster_read_bloat,
                "bicameral_local_offload_tokens": 0,
                "bbb_optimized_tokens": in_tok,
                "bbb_optimized_output_tokens": out_tok,
                "metered_exact": False,
                "spend_estimated": True,
                "metered_turns": turns,
                "model_matched_turns": turns,
                "metered_billed_input_tokens": fresh_in_tok,
                "metered_cache_create_tokens": 0,
                "metered_cache_read_tokens": cache_read_tok,
                "metered_output_tokens": out_tok,
                "exact_api_spend_usd": round(est_usd, 6),
                "estimated_spend_usd": round(est_usd, 6),
                "conservative_spend_usd": round(est_usd, 6),
                "uncached_spend_usd": round((in_tok / 1_000_000.0) * in_rate + out_usd, 6),
                "hal_wbc_spend_usd": round(est_usd, 6),
                "hal_saved_usd": 0.0,
                "conservative_savable_usd": 0.0,
                "usd_savable": 0.0,
                "csi": 100.0,
                "health_tier": "healthy",
                "primary_model": model,
                "repo": str(sess.get("repo") or ""),
                "_mtime": float(sess.get("updated_at_s") or eff_now),
                "_fresh_input_usd": round(fresh_usd, 4),
                "_cache_read_usd": round(cache_usd, 4),
                "_output_usd": round(out_usd, 4),
                "_local_title": str(sess.get("title") or "")[:80],
                "_model_usage": model_usage,
            }
        )

    return records


__all__ = [
    "DEFAULT_GROK_BUILD_IN_PRICE_PER_M",
    "DEFAULT_GROK_BUILD_OUT_PRICE_PER_M",
    "inspect_grok_build_native",
    "resolve_grok_build_paths",
    "scan_grok_build_spend",
]
