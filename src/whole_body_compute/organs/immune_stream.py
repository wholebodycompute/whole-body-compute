"""Live Blood-Brain Barrier (BBB) terminal hook stream & session receipt (`body bbb --watch`)."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.organs.immune_scorecard import (
    _extract_event_bot,
    _normalize_bot_filter,
)
from whole_body_compute.organs.immune_slicers import _get_audit_log_path

_BOT_DISPLAY_LABELS: Dict[str, str] = {
    "antigravity": "AGY",
    "claude-code": "Claude",
    "claude-desktop": "Desktop",
    "api": "API",
    "cursor": "Cursor",
    "codex": "Codex",
    "unknown": "Unknown",
}

_CMD_TOOLS = {"run_command", "Bash", "bash", "execute_command", "run_shell_command"}
_CONV_TITLE_CACHE: Dict[str, Tuple[Optional[str], float]] = {}
_CONV_COLOR_PALETTE: Tuple[str, ...] = (
    "\033[36m",  # cyan
    "\033[35m",  # magenta
    "\033[33m",  # yellow
    "\033[34m",  # blue
    "\033[32m",  # green
    "\033[96m",  # bright cyan
)


def _conv_color_for_id(conv_id: str) -> str:
    """Return a deterministic ANSI color code for a conversation ID."""
    cid = str(conv_id or "").strip()
    if not cid or cid == "global":
        return "\033[90m"
    idx = sum(ord(ch) for ch in cid) % len(_CONV_COLOR_PALETTE)
    return _CONV_COLOR_PALETTE[idx]


def _default_conv_db_path() -> Path:
    return Path.home() / ".gemini" / "antigravity" / "conversation_summaries.db"


def _resolve_conversation_title(
    conv_id: str,
    *,
    db_path: Optional[Path] = None,
    miss_ttl: float = 10.0,
) -> Optional[str]:
    """Resolve a conversation title from Antigravity's conversation_summaries.db (cached)."""
    cid = str(conv_id or "").strip()
    if not cid:
        return None
    now = time.monotonic()
    cached = _CONV_TITLE_CACHE.get(cid)
    if cached is not None:
        title, fetched_at = cached
        if title is not None or (now - fetched_at) < miss_ttl:
            return title

    resolved: Optional[str] = None
    target_db = db_path or _default_conv_db_path()
    if target_db.is_file():
        try:
            with connect_sqlite(target_db, readonly=True, busy_timeout_ms=150) as conn:
                row = conn.execute(
                    "SELECT title FROM conversation_summaries WHERE conversation_id = ? LIMIT 1",
                    (cid,),
                ).fetchone()
                if row and row[0]:
                    clean = str(row[0]).strip()
                    if clean:
                        resolved = clean
        except Exception:
            resolved = None

    _CONV_TITLE_CACHE[cid] = (resolved, now)
    return resolved


def _format_conversation_tag(
    conv_id: str,
    *,
    title: Optional[str] = None,
    max_words: int = 3,
    max_chars: int = 22,
    hyperlink: bool = False,
) -> str:
    """Format `[First Three Words]` (falling back to `[abcd]`), optionally wrapped in OSC 8 link."""
    cid = str(conv_id or "").strip()
    clean_title = str(title or "").strip()
    if clean_title:
        words = clean_title.split()
        label = " ".join(words[: max(1, max_words)])
        if len(label) > max_chars and max_chars > 1:
            label = label[: max_chars - 1].rstrip() + "…"
        tag = f"[{label}]"
    elif cid:
        tag = f"[{cid[:4]}]"
    else:
        return "      "

    if hyperlink and cid:
        url = f"antigravity://conversation/{cid}"
        return f"\033]8;;{url}\033\\{tag}\033]8;;\033\\"
    return tag


def _format_stream_target(tool: str, raw_target: str, max_len: int = 44) -> str:
    """Collapse multiline targets and format commands (head-truncate) vs file paths (dir/file)."""
    clean = " ".join(str(raw_target or "").split())
    if not clean:
        return ""
    if tool in _CMD_TOOLS or clean.startswith(("uv ", "git ", "rg ", "pytest ", "python", "body ")):
        return (clean[: max_len - 1] + "…") if len(clean) > max_len else clean
    if "/" in clean:
        parts = [p for p in clean.split("/") if p]
        short = "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
        return (short[: max_len - 1] + "…") if len(short) > max_len else short
    return (clean[: max_len - 1] + "…") if len(clean) > max_len else clean


def _format_prompt_preview(ev: Dict[str, Any], max_len: int = 56) -> str:
    """Return the first non-empty line / opening words of a prompt preview, truncated cleanly."""
    raw = str(ev.get("prompt_preview") or ev.get("prompt") or ev.get("user_prompt") or "")
    if not raw:
        return ""
    first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    clean = " ".join(first_line.split())
    if not clean:
        return ""
    return (clean[: max_len - 1] + "…") if len(clean) > max_len else clean


def _format_thread_vitals(ev: Dict[str, Any]) -> str:
    """Format live thread CSI, context tokens, turn count, and alert flags from an audit event."""
    intero = (ev.get("sensory_vector") or {}).get("interoception") or {}
    csi = ev.get("csi_est")
    if csi is None:
        csi = ev.get("estimated_csi")
    if csi is None:
        csi = intero.get("csi_est")
    live_tok = intero.get("live_context_tokens")
    turns = intero.get("planner_turns") or ev.get("step_idx")
    thermal = str(ev.get("thermal_state") or intero.get("thermal_state") or "").upper()
    churn = int(ev.get("retry_churn_count") or intero.get("retry_churn_count") or 0)
    trunc = bool(ev.get("truncation_cascade_active") or intero.get("truncation_cascade_active"))

    parts: List[str] = []
    csi_f: Optional[float] = None
    if csi is not None:
        try:
            csi_f = float(csi)
            if csi_f >= 0.70:
                csi_col = f"\033[1;31mCSI {csi_f:.2f}\033[0m"
            elif csi_f >= 0.40:
                csi_col = f"\033[33mCSI {csi_f:.2f}\033[0m"
            else:
                csi_col = f"\033[32mCSI {csi_f:.2f}\033[0m"
            parts.append(csi_col)
        except (TypeError, ValueError):
            csi_f = None
    if live_tok:
        try:
            tok_i = int(live_tok)
            tok_s = f"{tok_i / 1000:.1f}k" if tok_i >= 1000 else str(tok_i)
            parts.append(f"\033[90m{tok_s} tok\033[0m")
        except (TypeError, ValueError):
            pass
    if turns:
        parts.append(f"\033[90mT{turns}\033[0m")
    if csi_f is not None and csi_f >= 0.70:
        parts.append("\033[1;31m[WARN] FLUSH\033[0m")
    if thermal and thermal not in ("NORMAL", "NOMINAL", "COOL"):
        parts.append(f"\033[1;31m{thermal}\033[0m")
    if churn > 0:
        parts.append(f"\033[1;33mCHURN×{churn}\033[0m")
    if trunc:
        parts.append("\033[1;31mTRUNC\033[0m")
    return " ".join(parts)


def _classify_stream_event(
    ev: Dict[str, Any],
    *,
    phase: str,
    decision: str,
    reason: str,
    saved: int,
) -> tuple[str, str, str, bool]:
    """Classify a BBB audit event into (kind, ansi_tag, why, is_intervention)."""
    is_block = decision == "deny" or "block" in decision
    is_slice = bool(ev.get("read_auto_sliced") or ev.get("bounded_slice_read"))
    is_reflex = "Git Fast-Path" in reason or "Inspection Fast-Path" in reason
    is_heal = bool(ev.get("auto_healed") or "Auto-Heal" in reason)
    is_fast = bool(ev.get("fast_path")) or "Fast-Path" in reason or "fast-path" in reason
    is_intervention = is_block or is_slice or is_reflex or is_heal or saved > 0

    if is_block:
        return "block", "\033[1;31mBLOCK\033[0m", (reason[:32] if reason else "Blocked by BBB"), True
    if phase == "CMIT":
        return "commit", "\033[1;32mCMIT \033[0m", (reason[:32] if reason else "Atomic body commit"), True
    if phase == "FLSH":
        return "flush", "\033[1;36mFLSH \033[0m", (reason[:32] if reason else "Glymphatic context flush"), True
    if phase == "PINV":
        why_pinv = "Prompt + BBB nudge" if ev.get("nudge_emitted") else "User prompt submitted"
        return "prompt", "\033[1;36mPRMPT\033[0m", why_pinv, False
    if phase == "POST":
        return "post", "\033[90mPOST \033[0m", "Output verified", is_intervention
    if phase == "STOP":
        return "stop", "\033[90mSTOP \033[0m", "Turn completed", is_intervention
    if is_slice:
        return "slice", "\033[1;33mSLICE\033[0m", "AST-sliced / bounded", True
    if is_reflex:
        return "reflex", "\033[1;36mRFLX \033[0m", "Command reflex rewrite", True
    if is_heal:
        return "heal", "\033[1;35mHEAL \033[0m", "Auto-healed command", True
    if is_fast:
        return "fast", "\033[1;34mFAST \033[0m", "Hook fast-path bypass", is_intervention
    return "allow", "\033[32mALLOW\033[0m", "Pre-gate passed", is_intervention


def _print_session_receipt(
    *,
    bot_label: str,
    total_saved: int,
    tool_stats: Dict[str, Dict[str, int]],
    blocked_targets: List[str],
    bot_counts: Dict[str, int],
    commit_count: int = 0,
    flush_count: int = 0,
) -> None:
    """Print the live session receipt summary (on Ctrl+C or stream end)."""
    usd = (total_saved / 1_000_000) * 3.0
    print("\n\033[1;36m------------------------------------------------------------\033[0m", flush=True)
    print(f"\033[1;36mBBB Session Receipt ({bot_label})\033[0m", flush=True)
    if bot_counts:
        bot_line = " • ".join(
            f"{_BOT_DISPLAY_LABELS.get(b, b)}: {cnt}"
            for b, cnt in sorted(bot_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        )
        print(f"  Traffic : {bot_line}", flush=True)
    if commit_count > 0 or flush_count > 0:
        print(f"  Organs  : {commit_count} body commit • {flush_count} body flush", flush=True)
    if tool_stats:
        print("\n\033[1;36mWBC Savings:\033[0m", flush=True)
        for tname, st in sorted(tool_stats.items(), key=lambda kv: (-kv[1]["saved"], -kv[1]["calls"], kv[0])):
            parts: List[str] = []
            if st["slice"]:
                parts.append(f"{st['slice']} AST-slice")
            if st.get("reflex"):
                parts.append(f"{st['reflex']} Reflex")
            if st["heal"]:
                parts.append(f"{st['heal']} Auto-heal")
            if st["block"]:
                parts.append(f"{st['block']} Secret block")
            if not parts:
                parts.append(f"{st['calls']} allow")
            sav_note = f" | {st['saved']:,} tok saved" if st["saved"] else ""
            print(f"  {tname:<14}: {', '.join(parts)}{sav_note}", flush=True)
    blk_note = f"Blocked: {', '.join(blocked_targets[:6])}" if blocked_targets else "0 blocks"
    print(f"  \033[1;32mTotal   : {total_saved:,} tok saved (~${usd:.2f}) | {blk_note}\033[0m", flush=True)
    print("\033[1;36m------------------------------------------------------------\033[0m", flush=True)


def run_bbb_live_stream(
    *,
    bot: Optional[str] = "all",
    show_hooks: bool = False,
    show_prompt: bool = False,
    audit_log_path: Optional[Path | str] = None,
    poll_interval: float = 0.08,
) -> int:
    """Tail `immune_audit.jsonl` live with bot filtering, thread CSI/token vitals, and Ctrl+C receipt."""
    log_path = _get_audit_log_path(audit_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        log_path.touch()

    bot_norm = _normalize_bot_filter(bot)
    bot_label = "All Traffic" if not bot_norm else _BOT_DISPLAY_LABELS.get(bot_norm, bot_norm)
    mode_note = "All Pre/Post Hooks" if show_hooks else "Pre-Gate & Interceptions (add --hooks for POST/STOP)"

    print(f"\033[1;36mBlood-Brain Barrier - Live Hook Stream ({bot_label})\033[0m", flush=True)
    print(f"\033[90mListening on {log_path} • {mode_note} • Ctrl+C for receipt\033[0m\n", flush=True)

    total_saved = 0
    commit_count = 0
    flush_count = 0
    tool_stats: Dict[str, Dict[str, int]] = {}
    blocked_targets: List[str] = []
    bot_counts: Dict[str, int] = {}
    conv_bot_map: Dict[str, str] = {}

    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(0, 2)
            while True:
                line = fh.readline()
                if not line:
                    time.sleep(poll_interval)
                    continue
                try:
                    ev: Dict[str, Any] = json.loads(line)
                except Exception:
                    continue

                ev_bot = _extract_event_bot(ev, conv_bot_map=conv_bot_map)
                ev_cid = str(ev.get("conversation_id") or "").strip()
                if ev_cid and ev_bot != "unknown":
                    conv_bot_map[ev_cid] = ev_bot

                if bot_norm and ev_bot != bot_norm:
                    continue

                raw_phase = str(ev.get("phase", "pre")).strip().lower()
                if raw_phase in ("pre_invocation", "pinv", "user_prompt_submit", "prompt"):
                    phase = "PINV"
                elif raw_phase == "commit":
                    phase = "CMIT"
                elif raw_phase == "flush":
                    phase = "FLSH"
                else:
                    phase = raw_phase.upper()[:4]
                if not show_hooks and phase not in ("PRE", "PINV", "STOP", "CMIT", "FLSH"):
                    continue

                bot_counts[ev_bot] = bot_counts.get(ev_bot, 0) + 1
                bot_display = _BOT_DISPLAY_LABELS.get(ev_bot, ev_bot)
                decision = str(ev.get("decision") or ev.get("verdict") or ("post" if phase == "POST" else "allow")).lower()
                tool = str(ev.get("tool") or ev.get("tool_name") or ("stop" if phase == "STOP" else "tool"))[:14]
                ms = float(ev.get("latency_ms") or ev.get("elapsed_ms") or 0.0)
                saved = int(ev.get("direct_tokens_saved") or 0)
                total_saved += saved
                reason = str(ev.get("reason") or "")
                target = _format_stream_target(tool, str(ev.get("target") or ev.get("file_path") or ""))

                ts_val = ev.get("timestamp")
                ts_str = (
                    datetime.fromtimestamp(float(ts_val)).strftime("%H:%M:%S")
                    if ts_val
                    else datetime.now().strftime("%H:%M:%S")
                )
                conv_title = _resolve_conversation_title(ev_cid) if ev_cid else None
                use_link = bool(ev_cid and sys.stdout.isatty() and (ev_bot == "antigravity" or conv_title))
                cid_tag = _format_conversation_tag(ev_cid, title=conv_title, hyperlink=use_link)
                cid_color = _conv_color_for_id(ev_cid)
                cid_colored = f"{cid_color}{cid_tag}\033[0m"
                vitals = _format_thread_vitals(ev)
                vitals_sep = f" | {vitals}" if vitals else ""
                prompt_preview = _format_prompt_preview(ev) if (show_prompt or phase == "PINV") else ""
                prompt_sep = f' \033[36m"{prompt_preview}"\033[0m' if (prompt_preview and phase != "PINV") else ""

                kind, tag, why, is_intervention = _classify_stream_event(
                    ev, phase=phase, decision=decision, reason=reason, saved=saved
                )
                is_block = kind == "block"
                if kind == "commit":
                    commit_count += 1
                elif kind == "flush":
                    flush_count += 1

                if phase == "PRE":
                    st = tool_stats.setdefault(
                        tool, {"calls": 0, "slice": 0, "reflex": 0, "heal": 0, "block": 0, "saved": 0}
                    )
                    st["calls"] += 1
                    st["saved"] += saved
                    if kind == "block":
                        st["block"] += 1
                        bname = target.rsplit("/", 1)[-1] or target
                        if bname and bname not in blocked_targets:
                            blocked_targets.append(bname)
                    elif kind == "slice":
                        st["slice"] += 1
                    elif kind == "reflex":
                        st["reflex"] += 1
                    elif kind == "heal":
                        st["heal"] += 1

                if is_intervention:
                    # 2-line spotlight for SLICE / HEAL / BLOCK / token-saving events
                    print(
                        f"\n\033[90m{ts_str}\033[0m {cid_colored} \033[1;37m{bot_display:<7}\033[0m "
                        f"{tool:<12} {target}{vitals_sep}{prompt_sep}",
                        flush=True,
                    )
                    total_usd = (total_saved / 1_000_000) * 3.0
                    running = f"\033[1;32mTotal saved: {total_saved:,} tok (${total_usd:.2f})\033[0m"
                    if saved > 0:
                        print(
                            f"  WBC [{tag}] {why:<28} | {ms:5.1f}ms | "
                            f"\033[90msaved {saved:,} tok\033[0m | {running}",
                            flush=True,
                        )
                    elif is_block:
                        print(
                            f"  WBC [{tag}] {why:<28} | {ms:5.1f}ms | "
                            f"\033[31m{bot_display} blocked\033[0m | {running}",
                            flush=True,
                        )
                    else:
                        print(f"  WBC [{tag}] {why:<28} | {ms:5.1f}ms | {running}", flush=True)
                else:
                    # Sleek 1-line row for routine ALLOW / FAST / POST / STOP / PRMPT
                    print(
                        f"\033[90m{ts_str}\033[0m {cid_colored} [{tag}] \033[37m{bot_display:<7}\033[0m "
                        f"{tool:<12} {target:<44} \033[90m{ms:5.1f}ms\033[0m{vitals_sep}{prompt_sep}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        _print_session_receipt(
            bot_label=bot_label,
            total_saved=total_saved,
            tool_stats=tool_stats,
            blocked_targets=blocked_targets,
            bot_counts=bot_counts,
            commit_count=commit_count,
            flush_count=flush_count,
        )
    return 0
