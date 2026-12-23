"""Pure signal reducer, green-seam split hints, and Daily Active Coach snapshot builder."""

from __future__ import annotations

import datetime
import statistics
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_is_testing
from whole_body_compute.finops.leak_radar import detect_active_leaks
from whole_body_compute.finops.spend_categories import _is_overkill_model
from whole_body_compute.organs.immune.pre_tool.plan_validator import (
    is_plan_artifact_path,
)
from whole_body_compute.organs.immune.transcript_csi import _LIGHT_MODEL_RE

from .antigravity_bridge import is_antigravity_available
from .key_area import evaluate_key_area, load_coach_overrides, normalize_repo_path
from .outcome_tracker import (
    evaluate_active_watches,
    get_earlier_today_entries,
    get_earlier_today_features,
    get_recipe_threshold_offsets,
    is_snoozed,
    record_offered,
)
from .session_collectors import (
    _CACHE_LOCK,
    _GIT_STATUS_CACHE,
    _GIT_STATUS_TTL_SEC,
    _JSONL_CACHE_MAX,
    _JSONL_TAIL_CACHE,
    _MAX_FILE_SESSIONS,
    _TAIL_BYTES,
    _clean_name,
    _collect_grok_bot_sessions,
    _collect_grok_build_sessions,
    _discover_recent_session_files,
    _extract_text_content,
    _format_antigravity_name,
    _has_archived_ancestor,
    _is_archived_session,
    _join_immune_signals,
    _load_antigravity_archived_ids,
    _load_antigravity_summaries_meta,
    _parse_ts,
    _probe_local_metal,
    _probe_ram,
    _read_git_dirty_count,
    _tail_parse_antigravity_transcript,
    _tail_parse_jsonl,
    collect_active_harness_threads,
)
from .spend_signals import (
    _CODE_EXTS,
    _MONSTER_FILE_LINES,
    _SPLIT_FILE_LINES,
    _analyze_green_seam_split,
    _distinct_modules,
    _estimate_spend_and_tokens,
    _is_monster_file,
    _resolve_local_file,
    format_wbc_guidance_prompt,
    reduce_repo_spend_recipes,
)

__all__ = [
    "_CACHE_LOCK",
    "_CODE_EXTS",
    "_GIT_STATUS_CACHE",
    "_GIT_STATUS_TTL_SEC",
    "_JSONL_CACHE_MAX",
    "_JSONL_TAIL_CACHE",
    "_MAX_FILE_SESSIONS",
    "_MONSTER_FILE_LINES",
    "_SPLIT_FILE_LINES",
    "_TAIL_BYTES",
    "_analyze_green_seam_split",
    "_clean_name",
    "_collect_grok_bot_sessions",
    "_collect_grok_build_sessions",
    "_discover_recent_session_files",
    "_distinct_modules",
    "_extract_text_content",
    "_format_antigravity_name",
    "_has_archived_ancestor",
    "_is_archived_session",
    "_is_monster_file",
    "_join_immune_signals",
    "_load_antigravity_archived_ids",
    "_load_antigravity_summaries_meta",
    "_parse_ts",
    "_probe_local_metal",
    "_probe_ram",
    "_read_git_dirty_count",
    "_resolve_local_file",
    "_tail_parse_antigravity_transcript",
    "_tail_parse_jsonl",
    "build_daily_coach_snapshot",
    "collect_active_harness_threads",
    "reduce_repo_spend_recipes",
    "reduce_session_recipes",
    "replay_daily_coach_shadow",
]

_COLLISION_WINDOW_SEC = 3600.0
_LEVEL_RANK = {"ok": 0, "dot": 1, "chip": 2, "card": 3}
_UNTESTED_DIRTY_IDLE_SEC = 900.0
_BLIND_EDIT_GRACE_SEC = 120.0
_MARKUP_STYLE_EXTS = frozenset({".html", ".htm", ".css", ".scss", ".sass", ".less", ".svg"})


def _format_age_label(age_sec: float) -> str:
    sec = max(0, int(age_sec))
    if sec < 60:
        return "just now" if sec < 10 else f"{sec}s ago"
    if sec < 3600:
        return f"{sec // 60}m ago"
    if sec < 86400:
        return f"{sec // 3600}h ago"
    return f"{sec // 86400}d ago"


def _shorten_home_path(path_str: str) -> str:
    raw = str(path_str or "").strip()
    if not raw:
        return ""
    try:
        home = str(Path.home())
        if raw == home:
            return "~"
        if raw.startswith(home + "/"):
            return "~/" + raw[len(home) + 1 :]
    except OSError:
        pass
    return raw


def _session_project_name(sess: dict[str, Any], ws_root: Path | None = None) -> str:
    """Return the session's originating project name, preferring `sess['cwd']` over server `ws_root`."""
    raw_cwd = str(sess.get("cwd") or "").strip()
    if raw_cwd:
        name = Path(raw_cwd).expanduser().name.strip()
        if name:
            return name
    return ws_root.name if ws_root is not None else ""


def _build_thread_context_lines(
    sess: dict[str, Any],
    *,
    ws_root: Path | None = None,
    now_ts: float | None = None,
    scope_desc: str = "",
    extra_lines: list[str] | None = None,
) -> list[str]:
    """Build compact, concrete thread reference bullets for copied Daily Coach prompts."""
    lines: list[str] = []
    sid = str(sess.get("id") or "").strip()
    h_name = str(sess.get("harness_name") or sess.get("harness_id") or "").strip()
    name = str(sess.get("name") or sid).strip()
    target = f"{h_name} · {name}" if (h_name and name) else (name or h_name)
    last_ts = float(sess.get("last_activity_ts") or 0.0)
    age_part = ""
    if last_ts > 0.0 and now_ts is not None and now_ts >= last_ts:
        age_part = f", active {_format_age_label(now_ts - last_ts)}"
    if target or sid:
        id_part = f" (id: {sid}{age_part})" if sid else (f" ({age_part.lstrip(', ')})" if age_part else "")
        lines.append(f"Thread: {target or sid}{id_part}")

    tpath = _shorten_home_path(str(sess.get("transcript_path") or ""))
    if tpath:
        lines.append(f"Transcript: {tpath}")

    ws_name = _session_project_name(sess, ws_root)
    raw_files = [str(f).strip() for f in (sess.get("edited_files") or []) if str(f).strip()]
    norm_files: list[str] = []
    for rf in raw_files:
        if is_plan_artifact_path(rf):
            continue
        nf = normalize_repo_path(rf, workspace_root=ws_root) if ws_root is not None else rf
        if nf and nf not in norm_files:
            norm_files.append(nf)
    scope_text = scope_desc.strip()
    if not scope_text:
        if norm_files:
            shown = ", ".join(norm_files[:3])
            extra_n = f" (+{len(norm_files) - 3} more)" if len(norm_files) > 3 else ""
            scope_text = f"{shown}{extra_n}"
        elif raw_files:
            scope_text = f"{len(raw_files)} file(s)"
    if ws_name and scope_text:
        lines.append(f"Workspace / Scope: {ws_name} — {scope_text}")
    elif scope_text:
        lines.append(f"Scope: {scope_text}")
    elif ws_name:
        lines.append(f"Workspace: {ws_name}")

    obs_bits: list[str] = []
    model = str(sess.get("model") or "").strip()
    if model:
        obs_bits.append(model)
    turns = int(sess.get("turns") or 0)
    if turns > 0:
        obs_bits.append(f"{turns} turns")
    live_tokens = int(sess.get("live_context_tokens") or 0)
    ctx_raw = sess.get("ctx_pct")
    ctx_pct = int(ctx_raw) if ctx_raw is not None else None
    if live_tokens > 0:
        obs_bits.append(f"{live_tokens:,} tok" + (f" ({ctx_pct}% ctx)" if (ctx_pct is not None and ctx_pct > 0) else ""))
    elif ctx_pct is not None and ctx_pct > 0:
        obs_bits.append(f"{ctx_pct}% ctx")
    spend_usd, _, _, _ = _estimate_spend_and_tokens(sess)
    if spend_usd > 0.0:
        obs_bits.append(f"~${spend_usd:.2f} est")
    if obs_bits:
        lines.append(f"Observed: {', '.join(obs_bits)}")

    for ex in extra_lines or ():
        if str(ex or "").strip():
            lines.append(str(ex).strip())
    return lines


def _overkill_prompt_and_cta(
    h_id: str,
    model: str,
    *,
    target: str = "",
    context_lines: list[str] | None = None,
) -> tuple[str, str, str]:
    thread_ref = f"`{target}`" if target else "this routine thread"
    from_model = f" from `{model}`" if model else ""
    confirm_tail = f", or confirm why it still needs `{model}`." if model else "."
    if h_id == "antigravity":
        return (
            format_wbc_guidance_prompt(
                f"Switch {thread_ref}{from_model} to Flash/Helium in the model picker for routine read/recon/1-file work{confirm_tail}",
                "cut token burn and speed up routine turns without losing quality on small, well-scoped edits",
                context_lines=context_lines,
            ),
            "open_thread",
            "Open thread",
        )
    if h_id == "claude_code":
        return "/model haiku", "copy", "Copy /model"
    tier_hint = "gpt-5-mini / mini" if h_id == "codex" else "flash / haiku / mini"
    return (
        format_wbc_guidance_prompt(
            f"Switch {thread_ref}{from_model} to a lighter/faster model tier ({tier_hint}) for the remaining routine work{confirm_tail}",
            "cut token burn and speed up routine turns without losing quality on small, well-scoped edits",
            context_lines=context_lines,
        ),
        "copy",
        "Copy /model",
    )


def _detect_file_collisions(
    sessions: list[dict[str, Any]],
    *,
    ws_root: Path,
    now_ts: float,
    window_sec: float = _COLLISION_WINDOW_SEC,
    offsets: dict[str, int] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Detect non-archived sessions editing the same code file within `window_sec`."""
    file_owners: dict[str, list[dict[str, Any]]] = {}
    for sess in sessions:
        if sess.get("is_hardware") or _is_archived_session(sess):
            continue
        last_edit = float(sess.get("last_edit_ts") or 0.0)
        if last_edit <= 0.0 or (now_ts - last_edit) > window_sec:
            continue
        seen_files: set[str] = set()
        for raw in sess.get("edited_files") or []:
            fp = str(raw).strip()
            if not fp or is_plan_artifact_path(fp) or Path(fp).suffix.lower() not in _CODE_EXTS:
                continue
            norm = normalize_repo_path(fp, workspace_root=ws_root)
            if norm and norm not in seen_files:
                seen_files.add(norm)
                file_owners.setdefault(norm, []).append(sess)

    collisions_by_sid: dict[str, dict[str, Any]] = {}
    for norm_file, owners in sorted(file_owners.items()):
        unique_owners = {str(s["id"]): s for s in owners}
        if len(unique_owners) < 2:
            continue
        ordered = sorted(unique_owners.values(), key=lambda s: float(s.get("last_edit_ts") or 0.0), reverse=True)
        for sess in ordered:
            sid = str(sess["id"])
            partners = [o for o in ordered if str(o["id"]) != sid]
            entry = collisions_by_sid.setdefault(sid, {"files": [], "partners": {}, "max_edit_ts": 0.0})
            if norm_file not in entry["files"]:
                entry["files"].append(norm_file)
            for p in partners:
                pid = str(p["id"])
                p_harness = str(p.get("harness_name") or p.get("harness_id") or "")
                p_name = str(p.get("name") or pid)
                entry["partners"][pid] = f"{p_harness} · {p_name}" if p_harness else p_name
            entry["max_edit_ts"] = max(entry["max_edit_ts"], float(sess.get("last_edit_ts") or 0.0))

    threshold = 3 + int((offsets or {}).get("file_collision", 0))
    cards: list[dict[str, Any]] = []
    emitted_pairs: set[tuple[str, ...]] = set()
    sess_by_id = {str(s["id"]): s for s in sessions if not s.get("is_hardware") and s.get("id")}
    sigs = ["shared_file_edit", "recent_overlap", "multi_thread_active"]
    if len(sigs) >= threshold:
        ranked_sids = sorted(
            collisions_by_sid.keys(),
            key=lambda sid: (len(collisions_by_sid[sid]["files"]), collisions_by_sid[sid]["max_edit_ts"]),
            reverse=True,
        )
        for sid in ranked_sids:
            info = collisions_by_sid[sid]
            group_key = tuple(sorted([sid, *info["partners"].keys()]))
            if group_key in emitted_pairs:
                continue
            emitted_pairs.add(group_key)
            sess = sess_by_id.get(sid) or {}
            h_id = str(sess.get("harness_id") or "")
            h_name = str(sess.get("harness_name") or h_id)
            name = str(sess.get("name") or sid)
            target = f"{h_name} · {name}" if h_name else name
            primary_file = info["files"][0]
            partner_labels = list(info["partners"].values())
            other_label = partner_labels[0] if len(partner_labels) == 1 else f"{partner_labels[0]} (+{len(partner_labels) - 1} more)"
            extra_f = f" (+{len(info['files']) - 1} more)" if len(info["files"]) > 1 else ""
            partner_csi = max((float((sess_by_id.get(pid) or {}).get("csi") or 0.0) for pid in info["partners"]), default=0.0)
            cards.append({
                "id": f"file_collision:{sid}",
                "scope": "Fleet",
                "recipe": "file_collision",
                "harness_id": h_id,
                "thread_id": sid,
                "target": target,
                "title": f"Split ownership on {Path(primary_file).name}",
                "why": f"{target} and {other_label} both edited {primary_file}{extra_f} in the last hour.",
                "prompt": format_wbc_guidance_prompt(
                    f"Pause edits on {primary_file}. Another active thread ({other_label}) also edited this file recently. Confirm ownership or serialize changes before editing further.",
                    "prevent merge conflicts, overwritten edits, and wasted rework across concurrent threads",
                    context_lines=_build_thread_context_lines(
                        sess,
                        ws_root=ws_root,
                        now_ts=now_ts,
                        scope_desc=f"{primary_file}{extra_f}",
                        extra_lines=[f"Overlapping thread: {other_label}"],
                    ),
                ),
                "key_area_file": primary_file,
                "project": _session_project_name(sess, ws_root),
                "project_id": str(sess.get("project_id") or "").strip(),
                "colliding_files": list(info["files"]),
                "stack_size": len(sigs),
                "signals": list(sigs),
                "_rank": (len(sigs), 0.75, max(float(sess.get("csi") or 0.0), partner_csi)),
            })
    return collisions_by_sid, cards


def reduce_session_recipes(
    session: dict[str, Any], *, workspace_root: str | Path | None = None, data_dir: str | Path | None = None,
    threshold_offsets: dict[str, int] | None = None, now_ts: float | None = None,
) -> dict[str, Any]:
    """Pure reducer mapping one session's signals into `drift`, `blind`, `sunk` levels and inline hints."""
    if session.get("is_hardware"):
        return {"session_id": session["id"], "level": "ok", "recipes": {}, "cards": [], "signal_reasons": {}, "key_area_path": None}

    ws_root = Path(workspace_root).expanduser().resolve() if workspace_root else Path.cwd().resolve()
    offsets = threshold_offsets or {}
    sid, name = str(session["id"]), str(session.get("name") or session["id"])
    h_id, h_name = str(session.get("harness_id") or ""), str(session.get("harness_name") or session.get("harness_id") or "")
    target = f"{h_name} · {name}"

    ctx_raw = session.get("ctx_pct")
    ctx_pct: int | None = int(ctx_raw) if ctx_raw is not None else None
    ctx_window = int(session.get("ctx_window") or 0)
    ctx_pct_source = str(session.get("ctx_pct_source") or "")
    ctx_prefix = "~" if ctx_pct_source == "estimated" else ""
    csi = float(session.get("csi") or 0.0)
    live_tokens, turns, planner_turns = int(session.get("live_context_tokens") or 0), int(session.get("turns") or 0), int(session.get("planner_turns") or 0)
    edited_files = [str(f) for f in (session.get("edited_files") or []) if str(f).strip()]
    uncommitted = int(session.get("uncommitted_files") or 0)
    last_edit_ts, last_test_pass_ts = float(session.get("last_edit_ts") or 0.0), float(session.get("last_test_pass_ts") or 0.0)
    has_plan = bool(session.get("has_plan")) or any(is_plan_artifact_path(f) for f in edited_files)
    model = str(session.get("model") or "")
    streak, qa_fail = int(session.get("fix_loop_fail_streak") or 0), int(session.get("qa_fail_count") or 0)
    edits_map = session.get("edits") if isinstance(session.get("edits"), dict) else {}
    recipes, cards = {}, []

    project_name = _session_project_name(session, ws_root)
    project_id = str(session.get("project_id") or "").strip()

    def _card(recipe: str, scope: str, title: str, why: str, prompt: str, sigs: list[str], ka_file: str | None = None, ka_score: float = 0.0, **extra: Any) -> dict[str, Any]:
        return {"id": f"{recipe}:{sid}", "scope": scope, "recipe": recipe, "harness_id": h_id, "thread_id": sid, "target": target, "project": project_name, "project_id": project_id, "title": title, "why": why, "prompt": prompt, "key_area_file": ka_file, "stack_size": len(sigs), "signals": sigs, "_rank": (len(sigs), ka_score, csi), **extra}

    mods = _distinct_modules(edited_files, ws_root)
    drift_sigs = [s for cond, s in (((ctx_pct is not None and ctx_pct >= 65) or csi >= 0.65 or live_tokens >= 130_000, "ctx_bloat"), (len(mods) >= 2 and turns >= 8, "topic_shift"), (uncommitted >= 5, "uncommitted_diff")) if cond]
    recipes["drift"] = {"stack_size": len(drift_sigs), "signals": drift_sigs}
    if len(drift_sigs) >= 3 + int(offsets.get("drift", 0)):
        if ctx_pct is None:
            drift_why = f"This chat is at {live_tokens:,} tokens across {len(mods)} modules with {uncommitted} uncommitted files."
        elif ctx_pct >= 65:
            win_lbl = f"/{ctx_window:,}" if ctx_window > 0 else ""
            drift_why = f"This chat is {ctx_prefix}{ctx_pct}% full ({live_tokens:,}{win_lbl} tok) across {len(mods)} modules with {uncommitted} uncommitted files."
        else:
            win_lbl = (
                f"{ctx_window // 1_000_000}M"
                if (ctx_window >= 1_000_000 and ctx_window % 1_000_000 == 0)
                else (f"{ctx_window // 1_000}k" if ctx_window >= 1_000 else (str(ctx_window) if ctx_window > 0 else "context"))
            )
            drift_why = (
                f"This chat is at {live_tokens:,} tokens ({ctx_prefix}{ctx_pct}% of {win_lbl} window, "
                f"past the 130k FinOps sweet spot) across {len(mods)} modules with {uncommitted} uncommitted files."
            )
        if live_tokens > 0:
            from whole_body_compute.local.reflex_gate.policy_guards import (
                compute_marginal_turn_cost,
            )

            _m = compute_marginal_turn_cost(live_tokens, model)
            _u = float(_m["next_msg_uncached_usd"])
            _c = float(_m["next_msg_cached_usd"])
            _f = float(_m["fresh_msg_uncached_usd"])
            _mult = float(_m["fresh_multiplier"])
            _s10 = float(_m["save_10_msgs_uncached_usd"])
            if _u > 0.0:
                _f_lbl = "<$0.01" if _f < 0.01 else f"${_f:.2f}"
                drift_why += (
                    f" Next msg ~${_u:.2f} uncached / ${_c:.2f} cached vs {_f_lbl} fresh"
                    f" ({_mult:.0f}x) — save ~${_s10:.2f} over next 10 msgs."
                )
        cards.append(
            _card(
                "drift",
                "Chat",
                "Commit & start a fresh chat",
                drift_why,
                format_wbc_guidance_prompt(
                    "Summarize where we are in 5 bullets, commit our clean changes, and give me a short prompt to start a fresh chat.",
                    "drop stale context bloat, lower per-turn token spend, and keep the remaining work focused",
                    context_lines=_build_thread_context_lines(
                        session,
                        ws_root=ws_root,
                        now_ts=now_ts,
                        extra_lines=[f"Uncommitted files: {uncommitted}"] if uncommitted > 0 else None,
                    ),
                ),
                drift_sigs,
            )
        )

    now_val = float(now_ts if now_ts is not None else time.time())
    code_files = [f for f in edited_files if not is_plan_artifact_path(f) and Path(f).suffix.lower() in _CODE_EXTS]
    no_test_run = last_edit_ts > last_test_pass_ts
    total_code_edits = sum(
        max(int(edits_map.get(cf, 0)), int(edits_map.get(normalize_repo_path(cf, workspace_root=ws_root), 0)))
        for cf in code_files
    )
    edit_age_sec = (now_val - last_edit_ts) if last_edit_ts > 0.0 else 0.0
    past_blind_grace = (
        edit_age_sec >= _BLIND_EDIT_GRACE_SEC
        or total_code_edits >= 2
        or len(code_files) >= 2
    )
    ka_hits = [evaluate_key_area(cf, workspace_root=ws_root, no_test_run=no_test_run, data_dir=data_dir, now_ts=now_ts) for cf in code_files]
    ka_by_path = {str(k.get("path") or ""): k for k in ka_hits}
    best_ka = max((k for k in ka_hits if k["is_key_area"]), key=lambda k: k["score"], default=None)
    logic_code_files = [f for f in code_files if Path(f).suffix.lower() not in _MARKUP_STYLE_EXTS]
    has_risky_code_edit = bool(logic_code_files) or best_ka is not None
    blind_sigs = [
        s for cond, s in (
            (has_risky_code_edit and (bool(model and _LIGHT_MODEL_RE.search(model)) or planner_turns <= 1), "light_or_immediate_edit"),
            (best_ka is not None, "key_area_edit"),
            (has_risky_code_edit and not has_plan and no_test_run and past_blind_grace, "no_plan_or_test"),
        ) if cond
    ]
    recipes["blind"] = {"stack_size": len(blind_sigs), "signals": blind_sigs}
    if len(blind_sigs) >= 3 + int(offsets.get("blind", 0)) and best_ka is not None:
        tgt_f = best_ka["path"]
        cards.append(
            _card(
                "blind",
                "Tool",
                f"Verify & test edits on {Path(tgt_f).name}",
                f"Editing key area {tgt_f} without a written plan or passing test run.",
                format_wbc_guidance_prompt(
                    f"Before editing {tgt_f} further, run the targeted unit tests and lint on the current diff for {tgt_f}, report any regressions or edge-case bugs in <=5 bullets, and only then continue with a concise next step.",
                    "catch regressions early on a high-impact file before additional edits compound the blast radius",
                    context_lines=_build_thread_context_lines(
                        session,
                        ws_root=ws_root,
                        now_ts=now_val,
                        scope_desc=f"key area {tgt_f}",
                    ),
                ),
                blind_sigs,
                tgt_f,
                float(best_ka["score"]),
            )
        )

    lats = [float(x) for x in (session.get("turn_latencies_s") or []) if float(x) > 0]
    slow_turn = len(lats) >= 4 and statistics.median(lats) > 0 and lats[-1] >= 1.5 * statistics.median(lats)
    max_churn = max((int(v) for v in edits_map.values()), default=0)
    churn_with_friction = max_churn >= 4 and (streak >= 1 or qa_fail >= 1 or slow_turn)
    sunk_sigs = [s for cond, s in ((streak >= 2 or qa_fail >= 2, "retry_streak"), (slow_turn, "slow_turn"), (churn_with_friction, "edit_churn")) if cond]
    recipes["sunk"] = {"stack_size": len(sunk_sigs), "signals": sunk_sigs}
    if len(sunk_sigs) >= 3 + int(offsets.get("sunk", 0)):
        cards.append(
            _card(
                "sunk",
                "Tool",
                "Stop retrying & step back",
                f"Hit {max(streak, qa_fail)} consecutive failures with {max_churn} edits on the same file.",
                format_wbc_guidance_prompt(
                    "Stop retrying the same fix. Summarize the last failures in 3 bullets, list the top 2 likely root causes, and propose a different approach before editing.",
                    "break the failing retry loop, avoid further edit churn, and save tokens and time by targeting the real root cause",
                    context_lines=_build_thread_context_lines(
                        session,
                        ws_root=ws_root,
                        now_ts=now_val,
                        extra_lines=[f"Friction: {max(streak, qa_fail)} consecutive failures, {max_churn} edits on same file"],
                    ),
                ),
                sunk_sigs,
            )
        )

    spend_usd, _, _, _ = _estimate_spend_and_tokens(session)
    overkill_model = bool(model and _is_overkill_model(model))
    routine_scope = len(code_files) <= 1 and best_ka is None
    sustained_turns = turns >= 3 or live_tokens >= 40_000 or spend_usd >= 0.50
    overkill_sigs = (
        [
            s for cond, s in (
                (overkill_model, "overkill_model"),
                (routine_scope, "routine_scope"),
                (sustained_turns, "sustained_turns"),
            ) if cond
        ]
        if overkill_model
        else []
    )
    recipes["overkill"] = {"stack_size": len(overkill_sigs), "signals": overkill_sigs}
    if len(overkill_sigs) >= 3 + int(offsets.get("overkill", 0)):
        display_model = model if len(model) <= 36 else f"{model[:33]}..."
        scope_desc = (
            "read/recon (0 code files)"
            if len(code_files) == 0
            else f"1 non-key-area code file ({normalize_repo_path(code_files[0], workspace_root=ws_root)})"
        )
        why_scope = "read/recon (0 code files)" if len(code_files) == 0 else "1 non-key-area code file"
        ok_ctx = _build_thread_context_lines(
            session,
            ws_root=ws_root,
            now_ts=now_val,
            scope_desc=scope_desc,
        )
        ok_prompt, ok_cta_mode, ok_cta_label = _overkill_prompt_and_cta(
            h_id,
            model,
            target=target,
            context_lines=ok_ctx,
        )
        burn_bits: list[str] = []
        if turns > 0:
            burn_bits.append(f"{turns} turns")
        if live_tokens > 0:
            burn_bits.append(f"{live_tokens:,} tok")
        if spend_usd > 0.0:
            burn_bits.append(f"~${spend_usd:.2f} est")
        burn_desc = ", ".join(burn_bits) if burn_bits else "sustained usage"
        cards.append(
            _card(
                "overkill",
                "Model",
                f"Downgrade model from {display_model}",
                f"Running {model} on {why_scope} ({burn_desc}).",
                ok_prompt,
                overkill_sigs,
                cta_mode=ok_cta_mode,
                cta_label=ok_cta_label,
            )
        )

    hints: list[str] = []
    hint_reasons: dict[str, str] = {}
    if uncommitted > 0 and last_edit_ts > 0.0 and last_edit_ts > last_test_pass_ts and (now_val - last_edit_ts) >= _UNTESTED_DIRTY_IDLE_SEC:
        hints.append("untested_dirty")
        hint_reasons["untested_dirty"] = f"{uncommitted} uncommitted files untested for >=15m"

    monster_file = ""
    if not session.get("used_local_scout"):
        for cf in code_files:
            norm_cf = normalize_repo_path(cf, workspace_root=ws_root)
            edit_cnt = max(int(edits_map.get(cf, 0)), int(edits_map.get(norm_cf, 0)))
            if edit_cnt >= 2 and _is_monster_file(cf, ws_root):
                monster_file = norm_cf
                hints.append("bloat_read")
                hint_reasons["bloat_read"] = f"repeated edits on >800L file ({Path(monster_file).name}) without local_scout"
                break

    split_hint: dict[str, Any] | None = None
    has_blocking_card = any(c.get("recipe") in ("sunk", "blind") for c in cards)
    tests_green = streak == 0 and qa_fail == 0 and last_test_pass_ts > 0.0 and last_test_pass_ts >= last_edit_ts
    if tests_green and not has_blocking_card and code_files:
        ignore_split = set(load_coach_overrides(data_dir=data_dir)["ignore_split"])
        for cf in code_files:
            norm_cf = normalize_repo_path(cf, workspace_root=ws_root)
            if not norm_cf or norm_cf in ignore_split:
                continue
            edit_cnt = max(int(edits_map.get(cf, 0)), int(edits_map.get(norm_cf, 0)))
            ka_sigs = (ka_by_path.get(norm_cf) or {}).get("signals") or {}
            git_hits = int(ka_sigs.get("git_hits") or 0)
            ast_fan_in = int(ka_sigs.get("ast_fan_in") or 0)
            if not (edit_cnt >= 3 or git_hits >= 4 or ast_fan_in >= 5):
                continue
            seam = _analyze_green_seam_split(cf, ws_root)
            if seam is not None:
                split_hint = {"file": norm_cf, **seam}
                if monster_file == norm_cf and "bloat_read" in hints:
                    hints.remove("bloat_read")
                    hint_reasons.pop("bloat_read", None)
                hints.append("green_seam_split")
                hint_reasons["green_seam_split"] = (
                    f"green seam on {seam['line_count']}L file ({Path(norm_cf).name}) "
                    f"with {seam['group_count']} top-level symbol clusters"
                )
                break

    max_stack = max((r["stack_size"] for r in recipes.values()), default=0)
    level = "card" if cards else ("chip" if max_stack >= 2 else ("dot" if (max_stack == 1 or hints) else "ok"))
    sustained_parts: list[str] = []
    if turns >= 3:
        sustained_parts.append(f"{turns} turns")
    if live_tokens >= 40_000:
        sustained_parts.append(f"{live_tokens:,} context tokens")
    if spend_usd >= 0.50:
        sustained_parts.append(f"~${spend_usd:.2f} est spend")
    signal_reasons: dict[str, str] = {
        "ctx_bloat": (
            f"context at {ctx_prefix}{ctx_pct}%"
            if (ctx_pct is not None and ctx_pct > 0)
            else f"{live_tokens:,} context tokens"
        ),
        "topic_shift": f"{len(mods)} modules touched across {turns} turns",
        "uncommitted_diff": f"{uncommitted} uncommitted files",
        "light_or_immediate_edit": f"light model ({model}) editing code" if (model and _LIGHT_MODEL_RE.search(model)) else "immediate code edit before planning",
        "key_area_edit": f"editing key area ({Path(best_ka['path']).name})" if best_ka is not None else "editing key area",
        "no_plan_or_test": "no written plan or passing test run",
        "retry_streak": f"{max(streak, qa_fail)} consecutive test/QA failures",
        "slow_turn": "turn latency spiked >=1.5x median",
        "edit_churn": f"{max_churn} repeated edits on same file",
        "overkill_model": f"flagship/overkill model ({model})" if model else "overkill model tier",
        "routine_scope": "routine read/recon (0 code files)" if len(code_files) == 0 else "routine 1-file non-key-area scope",
        "sustained_turns": ", ".join(sustained_parts) if sustained_parts else "sustained turn/token burn",
        **hint_reasons,
    }
    active_sigs = {s for r in recipes.values() for s in r.get("signals") or []} | set(hints)
    return {
        "session_id": sid,
        "level": level,
        "recipes": recipes,
        "cards": cards,
        "hints": hints,
        "monster_file": monster_file,
        "split_hint": split_hint,
        "signal_reasons": {k: v for k, v in signal_reasons.items() if k in active_sigs},
        "key_area_path": str(best_ka["path"]) if best_ka is not None else None,
    }


def _compute_harness_fresh_baselines(sessions: list[dict[str, Any]]) -> dict[str, int]:
    """Compute empirical median Turn-1 token baseline per harness from real transcripts."""
    first_by_hid: dict[str, list[int]] = {}
    single_turn_by_hid: dict[str, list[int]] = {}
    seen_ids: set[str] = set()
    for sess in sessions:
        if sess.get("is_hardware"):
            continue
        hid = str(sess.get("harness_id") or "").strip()
        if not hid:
            continue
        sid = str(sess.get("id") or "")
        if sid and sid in seen_ids:
            continue
        if sid:
            seen_ids.add(sid)
        ft = int(sess.get("first_turn_tokens") or 0)
        if 500 <= ft <= 200_000:
            first_by_hid.setdefault(hid, []).append(ft)
        else:
            turns = int(sess.get("turns") or 0)
            live = int(sess.get("live_context_tokens") or 0)
            if turns == 1 and 500 <= live <= 200_000:
                single_turn_by_hid.setdefault(hid, []).append(live)

    baselines: dict[str, int] = {}
    for hid in set(first_by_hid) | set(single_turn_by_hid):
        vals = sorted(first_by_hid.get(hid) or single_turn_by_hid.get(hid) or [])
        if vals:
            median = vals[len(vals) // 2]
            baselines[hid] = max(1_000, min(100_000, int(median)))
    return baselines


def _build_thread_detail(
    sess: dict[str, Any],
    *,
    res: dict[str, Any] | None = None,
    level: str = "ok",
    is_watching: bool = False,
    active_card: dict[str, Any] | None = None,
    now_ts: float = 0.0,
    fresh_baseline_tokens: int | None = None,
    ws_root: Path | None = None,
) -> dict[str, Any]:
    """Build real, backwards-compatible per-thread detail without inventing missing fields."""
    if sess.get("is_hardware"):
        note = str(sess.get("note") or "warm")
        detail: dict[str, Any] = {"reason": f"Local Metal runtime is {note}"}
        model = str(sess.get("model") or "").strip()
        if model:
            detail["model"] = model
        return detail

    recipes = (res or {}).get("recipes") or {}
    sig_reasons = (res or {}).get("signal_reasons") or {}
    hints = list((res or {}).get("hints") or [])
    monster_file = str((res or {}).get("monster_file") or "")
    split_hint = (res or {}).get("split_hint")
    ka_path = (res or {}).get("key_area_path")
    hid = str(sess.get("harness_id") or "")
    ctx_raw = sess.get("ctx_pct")
    live_tokens = int(sess.get("live_context_tokens") or 0)
    csi = float(sess.get("csi") or 0.0)
    ctx_pct = max(0, min(100, int(ctx_raw))) if ctx_raw is not None else 0
    has_ctx = ctx_raw is not None and (ctx_pct > 0 or live_tokens > 0 or csi > 0.0)
    turns = int(sess.get("turns") or 0)
    model = str(sess.get("model") or "").strip()
    last_ts = float(sess.get("last_activity_ts") or 0.0)

    ordered_recipes = sorted(
        ((rname, rdata) for rname, rdata in recipes.items() if int(rdata.get("stack_size") or 0) > 0),
        key=lambda item: int(item[1].get("stack_size") or 0),
        reverse=True,
    )
    best_recipe = ordered_recipes[0][0] if ordered_recipes else ""
    overkill_data = recipes.get("overkill") or {}
    overkill_stack = int(overkill_data.get("stack_size") or 0)
    overkill_has_routine = "routine_scope" in set(overkill_data.get("signals") or [])
    phrases: list[str] = []
    seen_phrases: set[str] = set()
    for _, rdata in ordered_recipes:
        for sig in rdata.get("signals") or []:
            phrase = sig_reasons.get(sig) or sig.replace("_", " ")
            if phrase not in seen_phrases:
                seen_phrases.add(phrase)
                phrases.append(phrase)
    for h in hints:
        phrase = sig_reasons.get(h) or h.replace("_", " ")
        if phrase not in seen_phrases:
            seen_phrases.add(phrase)
            phrases.append(phrase)

    if active_card is not None:
        why = str(active_card.get("why") or "")
        reason = f"Watching after suggested action — {why}" if (is_watching and why) else (why or "Action recommended")
    elif is_watching:
        reason = f"Watching thread ({'; '.join(phrases[:2])})" if phrases else "Watching thread after suggested action"
    elif level == "chip":
        top_sigs = ordered_recipes[0][1].get("signals") or [] if ordered_recipes else []
        top_phrases = [sig_reasons.get(s) or s.replace("_", " ") for s in top_sigs]
        shown = top_phrases if top_phrases else phrases[:3]
        count = len(shown)
        reason = f"{count} stacked signals: {'; '.join(shown)}" if shown else "Multiple warning signals stacked"
    elif level == "dot":
        reason = f"1 signal: {phrases[0]}" if phrases else "1 warning signal active"
    elif has_ctx:
        reason = f"Healthy — {ctx_pct}% context used, no warning signals"
    else:
        reason = "Healthy — no warning signals"

    suggested_prompt: str | None = None
    if active_card is not None and active_card.get("prompt"):
        suggested_prompt = str(active_card["prompt"])
    elif (res or {}).get("cards"):
        suggested_prompt = str(res["cards"][0].get("prompt") or "") or None
    elif level != "ok" or (has_ctx and ctx_pct >= 65):
        drift_sigs = set((recipes.get("drift") or {}).get("signals") or [])
        h_name = str(sess.get("harness_name") or hid or "").strip()
        t_name = str(sess.get("name") or sess.get("id") or "").strip()
        detail_target = f"{h_name} · {t_name}" if (h_name and t_name) else (t_name or h_name)
        detail_ctx = _build_thread_context_lines(
            sess,
            ws_root=ws_root,
            now_ts=now_ts if now_ts > 0.0 else None,
        )
        if best_recipe == "overkill" and overkill_stack >= 2 and overkill_has_routine:
            suggested_prompt, _, _ = _overkill_prompt_and_cta(
                hid,
                model,
                target=detail_target,
                context_lines=detail_ctx,
            )
        elif "ctx_bloat" in drift_sigs or (has_ctx and ctx_pct >= 65):
            if hid == "antigravity":
                suggested_prompt = format_wbc_guidance_prompt(
                    "Summarize where we are in 5 bullets and start a fresh chat to drop stale context.",
                    "reset growing context bloat, cut per-turn token cost, and keep responses sharp",
                    context_lines=detail_ctx,
                )
            else:
                suggested_prompt = "/compact Preserve modified file paths, active decisions, and next test command."
        elif best_recipe == "drift":
            suggested_prompt = format_wbc_guidance_prompt(
                "Summarize current changes in 5 bullets, check git status, and commit clean work before switching tasks.",
                "checkpoint clean progress and prevent cross-task drift and messy diffs",
                context_lines=detail_ctx,
            )
        elif best_recipe == "blind":
            if ka_path:
                suggested_prompt = format_wbc_guidance_prompt(
                    f"Before editing {ka_path} further, run the targeted unit tests and lint on the current diff for {ka_path}, report any regressions or edge-case bugs in <=5 bullets, and only then continue.",
                    "catch regressions early on a high-impact file before additional edits compound the blast radius",
                    context_lines=detail_ctx,
                )
            else:
                suggested_prompt = format_wbc_guidance_prompt(
                    "Before editing further, run the targeted unit tests and lint on the current diff, report any regressions in <=5 bullets, and only then continue.",
                    "catch regressions early before additional edits compound the blast radius",
                    context_lines=detail_ctx,
                )
        elif best_recipe == "sunk":
            suggested_prompt = format_wbc_guidance_prompt(
                "Stop retrying the current fix. Summarize the last failures in 3 bullets, list the top 2 root causes, and propose a different approach.",
                "break the failing retry loop, avoid further edit churn, and save tokens by targeting the real root cause",
                context_lines=detail_ctx,
            )
        elif best_recipe == "file_collision":
            c_files = sess.get("colliding_files") or []
            if c_files:
                suggested_prompt = format_wbc_guidance_prompt(
                    f"Pause edits on {c_files[0]} until the overlapping thread finishes or ownership is split.",
                    "prevent merge conflicts and overwritten edits across concurrent threads",
                    context_lines=detail_ctx,
                )
        elif "green_seam_split" in hints and isinstance(split_hint, dict):
            sf = str(split_hint.get("file") or "")
            lc = int(split_hint.get("line_count") or 0)
            clusters = ", ".join(str(x) for x in (split_hint.get("top_symbols") or []))
            suggested_prompt = format_wbc_guidance_prompt(
                f"Tests are green on {sf} ({lc}L). Split its largest top-level symbol clusters "
                f"({clusters}) into <=500L submodules, keep backwards-compatible re-exports in "
                f"{Path(sf).name}, and re-run the targeted tests.",
                "shrink a high-churn monster file so future threads read fewer tokens and make safer, more isolated edits",
                context_lines=detail_ctx,
            )
        elif "untested_dirty" in hints:
            suggested_prompt = format_wbc_guidance_prompt(
                "Run targeted tests for our uncommitted changes before wrapping up or switching tasks.",
                "catch broken behavior while the diff is fresh and prevent shipping silent regressions",
                context_lines=detail_ctx,
            )
        elif "bloat_read" in hints and monster_file:
            suggested_prompt = format_wbc_guidance_prompt(
                f"Use local_scout slicing on {monster_file} (>800 lines) before further edits to save context.",
                "avoid loading an entire >800L file into cloud context, cutting token spend and keeping context clean",
                context_lines=detail_ctx,
            )

    detail: dict[str, Any] = {"reason": reason}
    if hints:
        detail["hints"] = hints
    if "green_seam_split" in hints and isinstance(split_hint, dict) and split_hint.get("file"):
        detail["split_hint"] = {
            "file": str(split_hint["file"]),
            "line_count": int(split_hint.get("line_count") or 0),
            "group_count": int(split_hint.get("group_count") or 0),
            "top_symbols": [str(x) for x in (split_hint.get("top_symbols") or [])],
        }
    if has_ctx:
        detail["context_pct"] = ctx_pct
    if last_ts > 0:
        detail["updated_at"] = round(last_ts, 3)
        if now_ts > 0:
            detail["age_label"] = _format_age_label(now_ts - last_ts)
    if live_tokens > 0:
        detail["tokens"] = live_tokens
        from whole_body_compute.local.reflex_gate.policy_guards import (
            FRESH_THREAD_BASELINE_TOKENS,
            compute_marginal_turn_cost,
            estimate_cache_warmth,
        )

        own_first = int(sess.get("first_turn_tokens") or 0)
        baseline_tok = (
            int(fresh_baseline_tokens)
            if (fresh_baseline_tokens is not None and int(fresh_baseline_tokens) > 0)
            else (own_first if own_first >= 500 else FRESH_THREAD_BASELINE_TOKENS)
        )
        age_sec = (now_ts - last_ts) if (now_ts > 0 and last_ts > 0) else None
        cache_info = estimate_cache_warmth(
            age_sec=age_sec,
            model=model,
            last_turn_cache_read_tokens=int(sess.get("last_turn_cache_read_tokens") or 0),
            last_turn_input_tokens=int(sess.get("last_turn_input_tokens") or 0),
            turn_count=turns,
        )
        marginal = compute_marginal_turn_cost(
            live_tokens,
            model,
            fresh_ctx=baseline_tok,
            cache_warm=bool(cache_info["cache_warm"]),
        )
        if float(marginal["next_msg_uncached_usd"]) > 0.0:
            detail["next_msg_uncached_usd"] = round(float(marginal["next_msg_uncached_usd"]), 4)
            detail["next_msg_cached_usd"] = round(float(marginal["next_msg_cached_usd"]), 4)
            detail["next_msg_effective_usd"] = round(float(marginal["next_msg_effective_usd"]), 4)
            detail["fresh_msg_uncached_usd"] = round(float(marginal["fresh_msg_uncached_usd"]), 4)
            detail["fresh_msg_cached_usd"] = round(float(marginal["fresh_msg_cached_usd"]), 4)
            detail["fresh_msg_effective_usd"] = round(float(marginal["fresh_msg_effective_usd"]), 4)
            detail["fresh_multiplier"] = round(float(marginal["fresh_multiplier"]), 1)
            detail["fresh_baseline_tokens"] = int(marginal["fresh_baseline_tokens"])
            detail["cache_state"] = str(cache_info["cache_state"])
            detail["cache_verified"] = bool(cache_info["cache_verified"])
            detail["cache_ttl_sec"] = int(cache_info["cache_ttl_sec"])
            detail["save_10_msgs_uncached_usd"] = round(float(marginal["save_10_msgs_uncached_usd"]), 2)
            detail["save_10_msgs_cached_usd"] = round(float(marginal["save_10_msgs_cached_usd"]), 2)
            detail["save_10_msgs_effective_usd"] = round(float(marginal["save_10_msgs_effective_usd"]), 2)
    cold_misses = int(sess.get("cold_cache_misses") or 0)
    if cold_misses > 0:
        detail["cold_cache_misses"] = cold_misses
        detail["cold_cache_tokens"] = int(sess.get("cold_cache_tokens") or 0)
    tot_in_metered = int(sess.get("input_tokens") or 0)
    tot_cr_metered = int(sess.get("cache_read_tokens") or 0)
    if tot_in_metered > 0 and tot_cr_metered >= 0:
        detail["cache_hit_pct"] = round(min(100.0, (100.0 * tot_cr_metered) / tot_in_metered), 1)
    ttl_misses = int(sess.get("cache_ttl_misses") or 0)
    prefix_misses = int(sess.get("cache_prefix_misses") or 0)
    if ttl_misses > 0:
        detail["cache_ttl_misses"] = ttl_misses
    if prefix_misses > 0:
        detail["cache_prefix_misses"] = prefix_misses
    drop_cause = str(sess.get("last_cache_drop_cause") or "")
    if not drop_cause and detail.get("cache_state") == "cold":
        ttl_s = int(detail.get("cache_ttl_sec") or 0)
        age_s = (now_ts - last_ts) if (now_ts > 0 and last_ts > 0) else None
        if ttl_s > 0 and age_s is not None and age_s > float(ttl_s):
            drop_cause = "ttl_expired"
        elif bool(detail.get("cache_verified")) and int(sess.get("last_turn_cache_read_tokens") or 0) == 0 and turns >= 2:
            drop_cause = "prefix_invalidated"
    if drop_cause:
        detail["cache_drop_cause"] = drop_cause
    top_tools = sess.get("top_tool_bloat")
    if isinstance(top_tools, list) and top_tools:
        detail["top_tool_bloat"] = top_tools[:3]
    if model:
        detail["model"] = model
    if turns > 0:
        detail["turn_count"] = turns
    spend_usd, _, _, _ = _estimate_spend_and_tokens(sess)
    if spend_usd > 0.0:
        if isinstance(sess.get("metered_exact"), bool):
            is_estimated = not sess["metered_exact"]
        else:
            exact_val = sess.get("exact_api_spend_usd")
            has_exact = (
                isinstance(exact_val, (int, float))
                and not isinstance(exact_val, bool)
                and float(exact_val) > 0.0
            )
            is_estimated = not has_exact
        detail["spend_usd"] = round(spend_usd, 4)
        detail["spend_estimated"] = is_estimated
    if suggested_prompt and not sess.get("is_subagent"):
        detail["suggested_prompt"] = suggested_prompt
    show_overkill_cta = (
        (active_card is not None and active_card.get("recipe") == "overkill")
        or (active_card is None and best_recipe == "overkill" and overkill_stack >= 2 and overkill_has_routine)
    )
    if sess.get("is_subagent"):
        detail["is_subagent"] = True
        if parent_cid := str(sess.get("parent_conversation_id") or "").strip():
            detail["parent_conversation_id"] = parent_cid
    if show_overkill_cta and not sess.get("is_subagent"):
        _, cta_action, cta_label = _overkill_prompt_and_cta(hid, model)
        detail["overkill_cta"] = {
            "action": cta_action,
            "label": cta_label,
            "model": model,
            "harness_id": hid,
            "thread_id": str(sess.get("id") or ""),
        }
    return detail


def _local_midnight_ts(now: float) -> float:
    """Return epoch timestamp of local 00:00:00 for the calendar day containing `now`."""
    return (
        datetime.datetime.fromtimestamp(now)
        .astimezone()
        .replace(hour=0, minute=0, second=0, microsecond=0)
        .timestamp()
    )


def _filter_recent_sessions(
    all_sessions: list[dict[str, Any]],
    *,
    hours: float | None = None,
    now: float,
    since_ts: float | None = None,
) -> list[dict[str, Any]]:
    if since_ts is not None:
        cutoff_h = float(since_ts)
    elif hours is not None and float(hours) >= 168.0:
        return list(all_sessions)
    else:
        cutoff_h = now - max(0.1, float(hours if hours is not None else 24.0)) * 3600.0
    return [
        s for s in all_sessions
        if s.get("is_hardware") or float(s.get("last_activity_ts") or 0.0) == 0.0 or float(s.get("last_activity_ts") or 0.0) >= cutoff_h
    ]


def replay_daily_coach_shadow(
    hours: float = 24.0, *, sessions_7d: list[dict[str, Any]] | None = None, **kwargs: Any
) -> dict[str, Any]:
    """Read-only 24h + 7d shadow replay evaluating noise without persisting UI events."""
    ws_root, data_dir, now_ts = kwargs.get("workspace_root"), kwargs.get("data_dir"), kwargs.get("now_ts")
    resolved_ws = Path(ws_root).expanduser().resolve() if ws_root else Path.cwd().resolve()
    now = float(now_ts if now_ts is not None else time.time())
    collect_kw = {k: v for k, v in kwargs.items() if k != "data_dir"}
    if sessions_7d is None:
        all_sessions = collect_active_harness_threads(hours=max(float(hours), 168.0), **collect_kw)
        sessions = _filter_recent_sessions(all_sessions, hours=hours, now=now)
        pool_7d = [s for s in all_sessions if not s.get("is_hardware") and not _is_archived_session(s)]
    else:
        sessions = collect_active_harness_threads(hours=hours, **collect_kw)
        pool_7d = [s for s in sessions_7d if not s.get("is_hardware") and not _is_archived_session(s)]

    by_recipe = {"drift": 0, "blind": 0, "sunk": 0, "file_collision": 0, "overkill": 0, "workflow_toil": 0, "arch_friction": 0}
    noisy_sessions: list[dict[str, Any]] = []
    scanned = cards_emitted = 0
    for sess in [s for s in sessions if not s.get("is_hardware")]:
        scanned += 1
        res = reduce_session_recipes(sess, workspace_root=ws_root, data_dir=data_dir, now_ts=now_ts)
        for card in res["cards"]:
            by_recipe[card["recipe"]] += 1
            cards_emitted += 1
        if res["cards"] or res["level"] == "chip":
            noisy_sessions.append({"session_id": sess["id"], "harness": sess["harness_id"], "name": sess["name"], "level": res["level"], "recipes": [c["recipe"] for c in res["cards"]]})
    _, collision_cards = _detect_file_collisions(sessions, ws_root=resolved_ws, now_ts=now)
    for card in collision_cards:
        by_recipe["file_collision"] += 1
        cards_emitted += 1
        noisy_sessions.append({"session_id": card["thread_id"], "harness": card["harness_id"], "name": card["target"], "level": "card", "recipes": ["file_collision"]})
    repo_res = reduce_repo_spend_recipes(pool_7d, workspace_root=resolved_ws, data_dir=data_dir, now_ts=now)
    for rcard in repo_res["cards"]:
        by_recipe[rcard["recipe"]] += 1
        cards_emitted += 1
        noisy_sessions.append({"session_id": rcard["thread_id"], "harness": "repo", "name": rcard["target"], "level": "card", "recipes": [rcard["recipe"]]})
    return {"sessions_scanned": scanned, "cards_emitted": cards_emitted, "by_recipe": by_recipe, "noisy_sessions": noisy_sessions}


def build_daily_coach_snapshot(
    *, hours: float | None = None, now_ts: float | None = None, workspace_root: str | Path | None = None,
    data_dir: str | Path | None = None, ram_info: dict[str, Any] | None = None,
    sessions_override: list[dict[str, Any]] | None = None, sessions_7d: list[dict[str, Any]] | None = None,
    include_archived: bool = False,
    **collect_kwargs: Any,
) -> dict[str, Any]:
    """Build the `/api/coach/today` JSON payload with 2-card cap and watch evaluation.

    Defaults to the present local calendar day (since local midnight) when `hours` is omitted.
    """
    now = float(now_ts if now_ts is not None else time.time())
    since_ts = _local_midnight_ts(now) if hours is None else None
    ws_root = Path(workspace_root).expanduser().resolve() if workspace_root else Path.cwd().resolve()
    if sessions_override is not None:
        raw_sessions = list(sessions_override)
        pool_7d = list(sessions_7d) if sessions_7d is not None else list(sessions_override)
    elif sessions_7d is not None:
        raw_sessions = collect_active_harness_threads(
            hours=float(hours) if hours is not None else 24.0,
            since_ts=since_ts,
            now_ts=now,
            workspace_root=workspace_root,
            include_archived=include_archived,
            **collect_kwargs,
        )
        pool_7d = list(sessions_7d)
    else:
        fetch_hours = max(float(hours), 168.0) if hours is not None else 168.0
        all_sessions = collect_active_harness_threads(
            hours=fetch_hours,
            active_since_ts=since_ts,
            now_ts=now,
            workspace_root=workspace_root,
            include_archived=include_archived,
            **collect_kwargs,
        )
        raw_sessions = _filter_recent_sessions(all_sessions, hours=hours, now=now, since_ts=since_ts)
        pool_7d = [s for s in all_sessions if not s.get("is_hardware") and not _is_archived_session(s)]
    display_sessions = list(raw_sessions) if include_archived else [s for s in raw_sessions if not _is_archived_session(s)]
    sessions = [s for s in raw_sessions if not _is_archived_session(s)]
    pool_7d = [s for s in pool_7d if not s.get("is_hardware") and not _is_archived_session(s)]
    offsets = get_recipe_threshold_offsets(data_dir=data_dir)
    collisions_by_sid, collision_cards = _detect_file_collisions(sessions, ws_root=ws_root, now_ts=now, offsets=offsets)
    annotated_sessions = []
    for s in sessions:
        sid = str(s.get("id") or "")
        if not s.get("is_hardware") and sid in collisions_by_sid:
            annotated_sessions.append({**s, "colliding_files": list(collisions_by_sid[sid]["files"])})
        elif not s.get("is_hardware"):
            annotated_sessions.append({**s, "colliding_files": []})
        else:
            annotated_sessions.append(s)
    sessions = annotated_sessions
    repo_res = reduce_repo_spend_recipes(pool_7d, workspace_root=ws_root, data_dir=data_dir, threshold_offsets=offsets, now_ts=now)
    repo_watch_sessions = [
        {
            "id": f"repo:{sub}", "name": f"Repo · {sub}",
            "spend_share_pct": float(d.get("spend_share_pct") or 0.0),
            "stack_size": int(d.get("stack_size") or 0),
            "file_lines": int(d.get("file_lines") or 0),
        }
        for sub, d in repo_res["sub_intents"].items()
    ]
    watching_map = evaluate_active_watches([*sessions, *repo_watch_sessions], data_dir=data_dir, now_ts=now)
    sess_by_id = {str(s["id"]): s for s in sessions if not s.get("is_hardware")}
    candidate_cards, reduced_levels, res_by_id = [], {}, {}

    for sess in sess_by_id.values():
        res = reduce_session_recipes(sess, workspace_root=workspace_root, data_dir=data_dir, threshold_offsets=offsets, now_ts=now)
        sid = str(sess["id"])
        if sid in collisions_by_sid:
            cinfo = collisions_by_sid[sid]
            partner_names = ", ".join(list(cinfo["partners"].values())[:2])
            res["recipes"]["file_collision"] = {"stack_size": 3, "signals": ["shared_file_edit", "recent_overlap", "multi_thread_active"]}
            res["signal_reasons"]["shared_file_edit"] = f"overlapping edits on {Path(cinfo['files'][0]).name} with {partner_names}"
            res["signal_reasons"]["recent_overlap"] = "edited within the last hour by multiple active threads"
            res["signal_reasons"]["multi_thread_active"] = f"{len(cinfo['partners']) + 1} active threads touching same file"
        res_by_id[sid] = res
        active = [c for c in res["cards"] if not is_snoozed(sid, c["recipe"], c["stack_size"], data_dir=data_dir, now_ts=now)]
        candidate_cards.extend(active)
        reduced_levels[sid] = "card" if active else ("chip" if res["level"] == "card" else res["level"])

    for ccard in collision_cards:
        csid = str(ccard["thread_id"])
        if not is_snoozed(csid, ccard["recipe"], ccard["stack_size"], data_dir=data_dir, now_ts=now):
            candidate_cards.append(ccard)
            if csid in res_by_id:
                res_by_id[csid]["cards"].append(ccard)
            reduced_levels[csid] = "card"
        elif reduced_levels.get(csid) in ("ok", "dot", None):
            reduced_levels[csid] = "chip"

    for csid in collisions_by_sid:
        if reduced_levels.get(csid) in ("ok", "dot", None):
            reduced_levels[csid] = "chip"

    repo_cards = [
        c for c in repo_res["cards"]
        if c["thread_id"] not in watching_map and not is_snoozed(c["thread_id"], c["recipe"], c["stack_size"], data_dir=data_dir, now_ts=now)
    ]
    candidate_cards.sort(key=lambda c: c["_rank"], reverse=True)
    repo_cards.sort(key=lambda c: c["_rank"], reverse=True)
    top_threads = candidate_cards[:2]
    top_cards = top_threads + repo_cards[: max(0, 2 - len(top_threads))]
    top_sids = {c["thread_id"] for c in top_cards}
    reduced_levels = {sid: ("chip" if lvl == "card" and sid not in top_sids else lvl) for sid, lvl in reduced_levels.items()}

    final_cards: list[dict[str, Any]] = []
    top_card_by_tid: dict[str, dict[str, Any]] = {}
    for card in top_cards:
        clean_card = {k: v for k, v in card.items() if k != "_rank"}
        if card.get("is_repo_level"):
            baseline = {
                "spend_share_pct": float(card.get("spend_share_pct") or 0.0),
                "spend_usd": float(card.get("spend_usd") or 0.0),
                "stack_size": int(card.get("stack_size") or 3),
                "file_lines": int(card.get("file_lines") or 0),
                "thread_count": int(card.get("thread_count") or 0),
            }
        else:
            sess = sess_by_id.get(card["thread_id"], {})
            baseline = {
                "ctx_pct": int(sess.get("ctx_pct") or 0), "uncommitted_files": int(sess.get("uncommitted_files") or 0),
                "retry_streak": int(sess.get("fix_loop_fail_streak") or 0), "turns": int(sess.get("turns") or 0),
                "compaction_count": int(sess.get("compaction_count") or 0), "has_plan": bool(sess.get("has_plan")),
                "colliding_files": list(sess.get("colliding_files") or []),
                "model": str(sess.get("model") or ""),
            }
            top_card_by_tid.setdefault(str(card["thread_id"]), clean_card)
        record_offered(clean_card, baseline, data_dir=data_dir, now_ts=now)
        final_cards.append(clean_card)

    harness_baselines = _compute_harness_fresh_baselines([*pool_7d, *sessions])
    harness_order = [("antigravity", "Antigravity"), ("claude_code", "Claude Code"), ("codex", "Codex"), ("hermes", "Hermes"), ("grok_build", "Grok Build"), ("grok_bot", "Grok Bot"), ("local_metal", "Local Metal")]
    buckets: dict[str, list[dict[str, Any]]] = {hid: [] for hid, _ in harness_order}
    for sess in display_sessions:
        hid = str(sess.get("harness_id") or "")
        if hid not in buckets:
            continue
        if sess.get("is_hardware"):
            buckets[hid].append({
                "id": str(sess["id"]),
                "name": str(sess["name"]),
                "level": "ok",
                "ok": True,
                "note": str(sess.get("note") or "warm"),
                "detail": _build_thread_detail(sess, level="ok", now_ts=now),
            })
        else:
            sid = str(sess["id"])
            is_arch = _is_archived_session(sess)
            lvl = "ok" if is_arch else reduced_levels.get(sid, "ok")
            run_state = str(sess.get("run_state") or "").strip()
            is_running = (not is_arch) and (bool(sess.get("is_running")) or run_state == "RUN_STATE_RUNNING")
            note = (
                "archived"
                if is_arch
                else ("watching" if sid in watching_map else (f"{int(sess['ctx_pct'])}%" if (sess.get("ctx_pct") is not None and int(sess["ctx_pct"]) >= 65) else "ok"))
            )
            thread_entry: dict[str, Any] = {
                "id": sid,
                "name": str(sess["name"]),
                "project": _session_project_name(sess, ws_root),
                "project_id": str(sess.get("project_id") or "").strip(),
                "level": lvl,
                "ok": _LEVEL_RANK.get(lvl, 0) == 0,
                "note": note,
                "is_running": is_running,
                "detail": _build_thread_detail(
                    sess,
                    res=None if is_arch else res_by_id.get(sid),
                    level=lvl,
                    is_watching=(not is_arch) and (sid in watching_map),
                    active_card=None if is_arch else top_card_by_tid.get(sid),
                    now_ts=now,
                    fresh_baseline_tokens=harness_baselines.get(hid),
                    ws_root=ws_root,
                ),
            }
            if is_arch:
                thread_entry["archived"] = True
            if sess.get("is_benchmark"):
                thread_entry["is_benchmark"] = True
            if sess.get("tags"):
                thread_entry["tags"] = list(sess["tags"])
            if run_state:
                thread_entry["run_state"] = run_state
            if sess.get("is_subagent"):
                thread_entry["is_subagent"] = True
                if parent_cid := str(sess.get("parent_conversation_id") or "").strip():
                    thread_entry["parent_conversation_id"] = parent_cid
            buckets[hid].append(thread_entry)

    active_agy_threads = [t for t in buckets["antigravity"] if not t.get("archived")]
    sync_info: dict[str, Any]
    try:
        from whole_body_compute.organs.thread_focus_sync import (
            resolve_focus_and_running,
        )

        sync_info = resolve_focus_and_running(
            active_agy_threads,
            poll_ax=not wbc_is_testing(),
            now_ts=now,
        )
        active_thread_id = sync_info["active_thread_id"]
        active_harness_id = sync_info["active_harness_id"]
        active_reason = sync_info["active_reason"]
    except Exception:  # noqa: BLE001
        running_agy = [
            t for t in active_agy_threads
            if bool(t.get("is_running"))
        ]
        if running_agy:
            running_agy.sort(
                key=lambda t: float((t.get("detail") or {}).get("updated_at") or 0.0),
                reverse=True,
            )
            active_thread_id = str(running_agy[0]["id"])
            active_harness_id = "antigravity"
            active_reason = "running"
        elif active_agy_threads:
            recent_agy = sorted(
                active_agy_threads,
                key=lambda t: float((t.get("detail") or {}).get("updated_at") or 0.0),
                reverse=True,
            )
            active_thread_id = str(recent_agy[0]["id"])
            active_harness_id = "antigravity"
            active_reason = "recent"
        else:
            active_thread_id = None
            active_harness_id = None
            active_reason = None
        fallback_running = [
            str(t["id"])
            for t in sorted(
                running_agy,
                key=lambda t: float((t.get("detail") or {}).get("updated_at") or 0.0),
                reverse=True,
            )
        ]
        sync_info = {
            "seq": 0,
            "ts": round(now, 3),
            "focused_thread_id": active_thread_id,
            "focused_harness_id": active_harness_id,
            "focus_source": active_reason,
            "active_thread_id": active_thread_id,
            "active_harness_id": active_harness_id,
            "active_reason": active_reason,
            "running_thread_ids": fallback_running,
            "running_count": len(fallback_running),
            "suppress_until_ts": 0.0,
        }

    try:
        active_leaks = detect_active_leaks(data_dir=data_dir, now_ts=now)
    except Exception:  # noqa: BLE001
        active_leaks = []

    harnesses = [{"id": hid, "name": hname, "open": bool(buckets[hid]), "threads": buckets[hid]} for hid, hname in harness_order if buckets[hid] or hid in ("antigravity", "claude_code", "local_metal")]
    return {
        "status": "ok",
        "updated_at": round(now, 3),
        "ram": _probe_ram(ram_info),
        "antigravity_available": is_antigravity_available(probe_processes=False),
        "active_thread_id": active_thread_id,
        "active_harness_id": active_harness_id,
        "active_reason": active_reason,
        "running_thread_ids": sync_info["running_thread_ids"],
        "running_count": sync_info["running_count"],
        "thread_sync": sync_info,
        "harnesses": harnesses,
        "cards": final_cards,
        "active_leaks": active_leaks,
        "earlier_today": get_earlier_today_entries(data_dir=data_dir, now_ts=now, limit=40),
        "earlier_today_features": get_earlier_today_features(data_dir=data_dir, now_ts=now),
    }
