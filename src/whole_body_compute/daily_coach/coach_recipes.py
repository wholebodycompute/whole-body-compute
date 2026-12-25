"""Thread context formatting, file collision detection, and session recipe reducers."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

from whole_body_compute.finops.spend_categories import _is_overkill_model
from whole_body_compute.organs.immune.pre_tool.plan_validator import (
    is_plan_artifact_path,
)
from whole_body_compute.organs.immune.transcript_csi import _LIGHT_MODEL_RE

from .key_area import (
    evaluate_key_area,
    load_coach_overrides,
    normalize_repo_path,
)
from .session_collectors import _is_archived_session
from .spend_signals import (
    _CODE_EXTS,
    _analyze_green_seam_split,
    _distinct_modules,
    _estimate_spend_and_tokens,
    _is_monster_file,
    format_wbc_guidance_prompt,
)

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
