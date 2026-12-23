"""
Layer 1 (`PreInvocation` / `UserPromptSubmit`) prompt extraction and command reflex evaluation.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.organs.command_reflex.commit_rewrite import (
    _can_run_spinal_short_circuit,
    _claim_preinv_reflex_turn_slot,
    _load_repo_reflex_config,
    check_repo_commit_zones,
)
from whole_body_compute.organs.command_reflex.inspection_and_telemetry import (
    _estimate_avoided_commit_tokens,
    _estimate_spinal_failthrough_tokens,
    _record_reflex_telemetry,
    _resolve_repo_cwd,
    resolve_command_reflex_mode,
)

_USER_REQUEST_RE = lazy_compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL | re.IGNORECASE)

# Discussion / question / analytical prefixes that must NEVER trigger imperative reflexes
_LEADING_QUOTE_PREFIX_RE = lazy_compile(r"^(?:@\[[^\]]+\]\s*)+")

_DISCUSSION_PREFIX_RE = lazy_compile(
    r"^(?:why|how|what|when|where|which|who|should|consider|consdier|audit|review|would|could|is|are|was|were|"
    r"analyze|analyse|inspect|investigate|explore|evaluate|look\s+into|see\s+if|"
    r"check(?!\s+(?:https?://|localhost:\d+|(?:the\s+|our\s+|my\s+)?(?:dashboard|app|page|site|preview|ui|terminal)\b|(?:uv\s+run\s+)?(?:body|wbc)\s+))|"
    r"do\s+we|does|did|explain|describe|tell\s+me\s+(?:why|how|about)|compare|think\s+about|"
    r"let'?s\s+(?:discuss|consider|think)|anything|anyghint|any\s+(?:open|other|pending))\b",
    re.IGNORECASE,
)

# Prose false-positive phrases containing "commit" that are NOT git commit requests
_COMMIT_PROSE_EXCLUSION_RE = lazy_compile(
    r"(?:\b(?:commit(?:ted|ting|s)?\s+to\b|commit\s+(?:crime|fraud|suicide|memory|time|resources)|"
    r"commit\s+(?:history|log|hash|sha|id|author|date|graph|count|stats)|"
    r"(?:last|previous|prior|recent|initial|first|parent|merge|revert|cherry-pick)\s+commits?\b|"
    r"pre-commit|post-commit|reflex\s+for\s+commit|git\s+(?:log|show|rev-parse|blame|bisect)|"
    r"(?:body|wbc)\s+commit\s+(?:happen|work|works|working|fail|fails|crash|bug|regex|reflex|directive|rate|telemetry|adoption)|"
    r"how\s+to\s+(?:(?!(?:and|then)\b)[^.!?\n]){0,60}\b(?:body\s+|wbc\s+)?commit|"
    r"(?:make|fix|debug|test|audit|update)\s+(?:(?!(?:and|then)\b)[^.!?\n]){0,50}\b(?:(?:body|wbc)\s+commit|commit\s+(?:reflex|hook|fastpath|adoption|rate)))\b)",
    re.IGNORECASE,
)

_POLITE_COMMIT_QUESTION_RE = lazy_compile(
    r"^(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit|git\s+commit|commit)\s+"
    r"(?:this|these|it|everything|(?:our|the|my|these|all)\s+(?:changes|files|edits|work))"
    r"(?:\s+(?:now|please|for\s+me))?\s*\?+$",
    re.IGNORECASE,
)
_POLITE_COMMIT_DISQUALIFIER_RE = lazy_compile(
    r"\b(?:or|if|without|before|should|wait)\b",
    re.IGNORECASE,
)

# Prose/code false-positive phrases containing "flush" that are NOT context handoff requests
_FLUSH_PROSE_EXCLUSION_RE = lazy_compile(
    r"\b(?:fflush|sys\.stdout\.flush|stdout|stderr|buffer|socket|pipe|stream|dns|arp|iptables|"
    r"redis|memcached|postgres|sqlite|wal_checkpoint|cache\s+flush|flush\s+(?:cache|dns|buffer|stdout|stderr|logs?|disk|queue|toilet)|"
    r"(?:body|wbc)\s+flush\s+(?:happen|work|works|working|fail|fails|crash|bug|regex|reflex|hook|fastpath|latency|adoption|rate|telemetry|directive)|"
    r"flush\s+(?:reflex|hook|fastpath|latency|adoption|rate|telemetry)|"
    r"how\s+to\s+(?:(?!(?:and|then)\b)[^.!?\n]){0,60}\b(?:body\s+|wbc\s+)?flush|"
    r"(?:analyze|analyse|fix|debug|test|audit|update|inspect)\s+(?:(?!(?:and|then)\b)[^.!?\n]){0,50}\b(?:(?:body|wbc)\s+flush|flush\s+(?:reflex|hook|fastpath|latency|adoption|rate|telemetry)))\b",
    re.IGNORECASE,
)

_STANDALONE_EXPLICIT_FLUSH_RE = lazy_compile(
    r"\b(?:body|wbc)\s+flush\b",
    re.IGNORECASE,
)

# Strict full-utterance standalone imperatives eligible for 0-token Spinal Short-Circuit in `hybrid` mode
_STANDALONE_COMMIT_RE = lazy_compile(
    r"^(?:(?:yes|yep|yeah|ok|okay|sure)[,!\s]+)?(?:please\s+|let'?s\s+|go\s+ahead\s+and\s+)?"
    r"(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit|git\s+commit|(?:make|create)\s+a\s+(?:git\s+)?commit|commit)"
    r"(?:\s+(?:this|these|all|it|everything|now|(?:(?:our|the|my|these|all)\s+)?(?:changes|files|edits|work)))?[.!]*$",
    re.IGNORECASE,
)

_STANDALONE_ZONE_COMMIT_RE = lazy_compile(
    r"^(?:please\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit\s+(?:(?:--zone|-z)\s+)?|git\s+commit\s+|commit\s+)"
    r"([A-Za-z][A-Za-z0-9_-]{1,23})[.!]*$",
    re.IGNORECASE,
)

_STANDALONE_WIP_RE = lazy_compile(
    r"^(?:please\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit\s+--wip|wip\s+commit|commit\s+wip|save\s+wip|wip)[.!]*$",
    re.IGNORECASE,
)

_STANDALONE_CHECKPOINT_RE = lazy_compile(
    r"^(?:please\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+checkpoint|git\s+checkpoint|(?:save|create|make)\s+(?:a\s+)?checkpoint|checkpoint)"
    r"(?:\s+([A-Za-z0-9][A-Za-z0-9_-]{0,31}))?[.!]*$",
    re.IGNORECASE,
)

# Nuanced / multi-clause intent patterns for Mode B (`preinv_directive`)
_NUANCED_COMMIT_RE = lazy_compile(
    r"(?:^\s*(?:please\s+|go\s+ahead\s+and\s+|can\s+you\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit|git\s+commit|(?:make|create)\s+a\s+(?:git\s+)?commit|commit)\b|"
    r"\b(?:body\s+commit|wbc\s+commit|(?:make|create)\s+a\s+(?:git\s+)?commit|"
    r"commit\s+(?:these|the|our|my|staged|modified|all)\s+(?:changes|files|fixes|edits|work)|"
    r"stage\s+and\s+commit|commit\s+and\s+push)\b)",
    re.IGNORECASE,
)

_NUANCED_CHECKPOINT_RE = lazy_compile(
    r"\b(?:body\s+checkpoint|(?:save|create|take|make)\s+(?:a\s+)?(?:git\s+)?checkpoint|"
    r"clean\s*up(?:\s+[\w\s-]{0,40})?\s+and\s+checkpoint|"
    r"working\s+tree(?:\s+[\w\s-]{0,40})?\s+checkpoint)\b",
    re.IGNORECASE,
)

_FLUSH_INTENT_RE = lazy_compile(
    r"(?:^\s*(?:(?:yes|yep|yeah|ok|okay|sure)[,!\s]+)?(?:please\s+|let'?s\s+|go\s+ahead\s+and\s+|time\s+to\s+)?"
    r"(?:(?:uv\s+run\s+)?(?:body|wbc)\s+)?(?:flush(?:\s+(?:it|now|this))?(?!\s+out\b)|(?:do\s+(?:the|a)\s+)?handoff|hand\s+off(?:\s+now)?)[.!]*$|"
    r"\b(?:body\s+flush|wbc\s+flush|flush\s+(?:--)?auto|flush\s+(?:the\s+)?(?:context|thread|convo|conversation|session)|"
    r"flush\s+it(?!\s+out\b)|(?:let'?s|go\s+ahead\s+and|time\s+to)\s+flush(?!\s+(?:it\s+)?out\b)|"
    r"(?:yes|ok|okay)[,\s]+flush(?!\s+(?:it\s+)?out\b)|glymphatic\s+flush|"
    r"(?:do\s+(?:the|a)\s+|run\s+)handoff|hand\s+off\s+now|"
    r"(?:do\s+a?\s*|run\s+)?handoff\s+to\s+(?:a\s+)?(?:new|fresh)\s+(?:thread|convo|conversation)|"
    r"start\s+(?:a\s+)?(?:new|fresh)\s+(?:convo|conversation|thread)\s+(?:for|with|and\s+handoff))\b)",
    re.IGNORECASE,
)

_EYES_HANDS_INTENT_RE = lazy_compile(
    r"^(?!.*\b(?:in\s+the\s+browser\s+pane|browser\s+subagent)\b).*?"
    r"\b(?:look\s+at\s+my\s+screen|what'?s\s+on\s+my\s+screen|inspect\s+my\s+screen|"
    r"logged-in\s+chrome|in\s+my\s+chrome(?:\s+tab|\s+window)?|open\s+in\s+my\s+chrome|"
    r"body\s+eyes|body\s+hands|eyes\s+and\s+hands|hands\s+and\s+eyes|"
    r"(?:open|show|check|inspect|view)\s+(?:the\s+|our\s+|my\s+)?(?:dashboard|app|page|site|preview|ui|terminal)"
    r"(?:\s+(?:we|i|se)\s+(?:made|built))?|"
    r"localhost:\d+)\b",
    re.IGNORECASE | re.DOTALL,
)

_MEMORY_INTENT_RE = lazy_compile(
    r"(?:^\s*(?:please\s+)?remember\s+that\b|"
    r"\b(?:body\s+memory|(?:save|store)\s+(?:this\s+)?(?:in|to)\s+(?:dot_?memory|hippocampus|wbc\s+memory)|"
    r"have\s+we\s+seen\s+this\s+(?:bug|error|traceback|crash)\s+before)\b)",
    re.IGNORECASE,
)

_DIAG_INTENT_RE = lazy_compile(
    r"^(?:please\s+|can\s+you\s+)?(?:run\s+|show\s+|check\s+)?"
    r"(?:(?:uv\s+run\s+)?(?:body|wbc)\s+(?:doctor|savings|scorecard|context|csi|leaderboard)"
    r"(?:\s+(?:--?[A-Za-z0-9][A-Za-z0-9_-]*(?:=[^\s]+)?|json|all|full|top|live|strict))*|"
    r"(?:token|shield)\s+savings|context\s+saturation)\s*[.!]*$",
    re.IGNORECASE,
)

_USER_NAMED_BODY_RE = lazy_compile(
    r"\b(?:body|wbc)\s+(?:commit|checkpoint|flush|eyes|hands|memory|doctor|savings|scorecard|context|csi|leaderboard)\b",
    re.IGNORECASE,
)


def extract_clean_user_prompt(
    payload: dict[str, Any] | None,
    transcript_path_str: str = "",
) -> tuple[str, bool]:
    """
    Extract `(clean_user_text, is_fresh_user_turn)`.
    Ensures `PreInvocation` only fires on the initial `USER_INPUT` step of a turn,
    never re-firing on subsequent tool-result model invocations within the same turn.
    """
    payload = payload if isinstance(payload, dict) else {}
    raw_input = str(
        payload.get("lastUserInput")
        or payload.get("userPrompt")
        or payload.get("prompt")
        or payload.get("user_prompt")
        or payload.get("composer_prompt")
        or ""
    ).strip()
    inv_num = payload.get("invocationNum")
    inv_int: int | None = None
    if inv_num is not None:
        with contextlib.suppress(ValueError, TypeError):
            inv_int = int(inv_num)

    # In Antigravity protojson, invocationNum is 0-indexed (omitted or 0 on the initial user turn,
    # and >= 1 on subsequent mid-turn tool-result model invocations).
    if inv_int is not None and inv_int >= 1:
        return ("", False)
    if raw_input and (inv_int == 0 or (("lastUserInput" in payload or "userPrompt" in payload) and inv_int is None)):
        m = _USER_REQUEST_RE.search(raw_input)
        clean = m.group(1).strip() if m else raw_input
        return (clean, bool(clean))

    tp_str = (
        transcript_path_str
        or str(payload.get("transcriptPath") or payload.get("transcript_path") or "").strip()
    )

    if tp_str:
        tp = Path(tp_str)
        if tp.is_file():
            try:
                size = tp.stat().st_size
                with tp.open("rb") as fh:
                    if size > 12288:
                        fh.seek(size - 12288)
                    tail_text = fh.read().decode("utf-8", errors="replace")
                last_obj = None
                for raw_ln in reversed(tail_text.splitlines()):
                    raw_ln = raw_ln.strip()
                    if not raw_ln:
                        continue
                    try:
                        cand = json.loads(raw_ln)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(cand, dict):
                        if cand.get("type") == "SYSTEM_MESSAGE":
                            continue
                        last_obj = cand
                        break
                if not last_obj or last_obj.get("type") != "USER_INPUT":
                    return ("", False)
                raw_content = str(last_obj.get("content") or "")
                m = _USER_REQUEST_RE.search(raw_content)
                text = m.group(1).strip() if m else raw_content.strip()
                return (text, bool(text))
            except OSError:
                return ("", False)

    # Fallback when no transcript file exists yet (e.g. Claude Code UserPromptSubmit or unit tests)
    if not raw_input:
        return ("", False)
    if inv_int is not None and inv_int >= 1:
        return ("", False)
    m = _USER_REQUEST_RE.search(raw_input)
    clean = m.group(1).strip() if m else raw_input
    return (clean, bool(clean))


def _reflex_result(
    *,
    matched: bool = False,
    action_mode: str = "",
    target: str = "",
    system_message: str = "",
    user_markdown: str = "",
    termination_behavior: str = "",
    latency_ms: float = 0.0,
    tokens_saved: int = 0,
) -> dict[str, Any]:
    return {
        "matched": matched,
        "action_mode": action_mode,
        "target": target,
        "system_message": system_message,
        "user_markdown": user_markdown,
        "termination_behavior": termination_behavior,
        "latency_ms": latency_ms,
        "tokens_saved": tokens_saved,
    }


def evaluate_preinvocation_command_reflex(
    payload: dict[str, Any] | None,
    transcript_path_str: str = "",
    transcript_kb: float = 0.0,
) -> dict[str, Any]:
    """
    Evaluate `PreInvocation` / `UserPromptSubmit` user prompt for deterministic `body` reflexes.

    Returns dict:
      {
        "matched": bool,
        "action_mode": str,          # "spinal_short_circuit" | "spinal_failthrough" | "preinv_directive" | ""
        "target": str,               # e.g. "body commit", "body flush", "body checkpoint"
        "system_message": str,       # model-visible systemMessage ("" on pure short-circuit)
        "user_markdown": str,        # user-visible inline markdown receipt (non-empty on short-circuit)
        "termination_behavior": str, # "terminate" on short-circuit success, else ""
        "latency_ms": float,
        "tokens_saved": int,
      }
    """
    t0 = time.perf_counter()
    mode = resolve_command_reflex_mode()
    if mode == "off":
        return _reflex_result()

    user_text, is_fresh = extract_clean_user_prompt(payload, transcript_path_str=transcript_path_str)
    if not is_fresh or not user_text or len(user_text) > 600:
        return _reflex_result()

    # Turn-level atomic dedup guard: prevents double-firing when both global
    # (~/.gemini/config/hooks.json) and workspace (.agents/hooks.json) register
    # body-immune-hook for the same PreInvocation turn.
    if (
        not os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WBC_TEST_PREINV_DEDUP") == "1"
    ) and not _claim_preinv_reflex_turn_slot(payload, user_text):
        return _reflex_result()

    stripped = user_text.strip()
    stripped_no_quote = _LEADING_QUOTE_PREFIX_RE.sub("", stripped).strip()
    low = stripped.lower()

    # Never hijack analytical discussions or open-ended questions (including mid-prompt '?' clauses),
    # except strictly $-anchored polite commit imperatives with an explicit object.
    is_question = "?" in stripped
    is_polite_commit = (
        bool(_POLITE_COMMIT_QUESTION_RE.match(stripped))
        and not _POLITE_COMMIT_DISQUALIFIER_RE.search(stripped)
        and not _COMMIT_PROSE_EXCLUSION_RE.search(stripped)
    )
    if not is_polite_commit and _DISCUSSION_PREFIX_RE.match(stripped_no_quote):
        return _reflex_result()

    user_named_body = bool(_USER_NAMED_BODY_RE.search(low))

    # -------------------------------------------------------------------------
    # 1. Standalone Spinal Short-Circuit Candidates (`commit`, `wip`, `checkpoint`)
    # -------------------------------------------------------------------------
    is_standalone_wip = not is_question and bool(_STANDALONE_WIP_RE.match(stripped))
    is_standalone_commit = is_polite_commit or (
        not is_question
        and not is_standalone_wip
        and not _COMMIT_PROSE_EXCLUSION_RE.search(stripped)
        and bool(_STANDALONE_COMMIT_RE.match(stripped))
    )
    zone_commit_name: str | None = None
    if not is_question and not is_standalone_commit and not is_standalone_wip and not _COMMIT_PROSE_EXCLUSION_RE.search(stripped):
        zm = _STANDALONE_ZONE_COMMIT_RE.match(stripped)
        if zm:
            cand_zone = zm.group(1).strip()
            repo_cfg_z = _load_repo_reflex_config(_resolve_repo_cwd(payload))
            zones_dict = repo_cfg_z.get("zones") if isinstance(repo_cfg_z.get("zones"), dict) else {}
            if cand_zone in zones_dict:
                zone_commit_name = cand_zone
    ckpt_match = None if is_question else _STANDALONE_CHECKPOINT_RE.match(stripped)

    if (is_standalone_commit or is_standalone_wip or zone_commit_name) and _can_run_spinal_short_circuit(payload, mode):
        repo_cwd = _resolve_repo_cwd(payload)
        try:
            from whole_body_compute.local.git_fastpath import (
                _is_port_open,
                resolve_repo_root,
                resolve_smart_scope,
                run_fast_commit,
            )

            resolved_repo = resolve_repo_root(repo_cwd)
            if (resolved_repo / ".git").exists():
                session_id = str((payload or {}).get("conversationId") or (payload or {}).get("conversation_id") or "") or None
                scoped_preview: list[str] = []
                if not zone_commit_name:
                    scoped_preview, _ = resolve_smart_scope(None, session_id, False, resolved_repo)
                    zone_ok, zone_err = check_repo_commit_zones(resolved_repo, scoped_preview)
                    if not zone_ok:
                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        fail_msg = f"🛡️ [WBC Repo Zone Guard (`{elapsed_ms:.0f}ms`)]: {zone_err}"
                        raw_tok, comp_tok, saved_tok = _estimate_spinal_failthrough_tokens(
                            fail_msg, len(scoped_preview)
                        )
                        _record_reflex_telemetry(
                            action_mode="spinal_failthrough",
                            target="body commit (zone_guard)",
                            raw_tokens_est=raw_tok,
                            compressed_tokens_est=comp_tok,
                            latency_ms=elapsed_ms,
                            payload=payload,
                        )
                        return _reflex_result(
                            matched=True,
                            action_mode="spinal_failthrough",
                            target="body commit",
                            system_message=fail_msg,
                            latency_ms=elapsed_ms,
                            tokens_saved=saved_tok,
                        )

                use_no_llm = not (_is_port_open(9379) or _is_port_open(9380))
                res = run_fast_commit(
                    wip=is_standalone_wip,
                    no_llm=use_no_llm,
                    session_id=session_id,
                    zone=zone_commit_name,
                    repo_root=resolved_repo,
                    _record_shield_ledger=False,
                )
                status = res.get("status")
                if status not in ("ok", "clean"):
                    err_low_pre = str(res.get("error") or "").lower()
                    if "ruff" in err_low_pre or "lint" in err_low_pre:
                        py_targets = [
                            str(f) for f in (res.get("files") or scoped_preview) if str(f).endswith(".py")
                        ]
                        ruff_bin = shutil.which("ruff")
                        if py_targets and ruff_bin:
                            with contextlib.suppress(OSError, subprocess.SubprocessError):
                                fix_proc = subprocess.run(
                                    [ruff_bin, "check", "--fix", "--quiet", *py_targets],
                                    cwd=str(resolved_repo),
                                    capture_output=True,
                                    text=True,
                                    timeout=5,
                                    check=False,
                                )
                                if fix_proc.returncode == 0:
                                    res = run_fast_commit(
                                        wip=is_standalone_wip,
                                        no_llm=use_no_llm,
                                        session_id=session_id,
                                        zone=zone_commit_name,
                                        repo_root=resolved_repo,
                                        _record_shield_ledger=False,
                                    )
                                    status = res.get("status")
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if status in ("ok", "clean"):
                    avoided_tok = _estimate_avoided_commit_tokens(
                        transcript_kb,
                        "spinal_short_circuit",
                        transcript_path_str=transcript_path_str,
                        user_named_body=user_named_body,
                    )
                    if status == "clean":
                        md = (
                            f"⚡ **WBC Spinal Commit Reflex** (`{elapsed_ms:.0f}ms` • `0` cloud tokens): "
                            "Working tree has no modified tracked files to commit."
                        )
                    else:
                        short_sha = str(res.get("commit_sha") or "")[:7]
                        branch = str(res.get("branch") or "HEAD").replace("refs/heads/", "")
                        msg = str(res.get("message") or "").splitlines()[0]
                        files = res.get("files") or []
                        file_preview = ", ".join(f"`{f}`" for f in files[:6])
                        if len(files) > 6:
                            file_preview += f" (+{len(files) - 6} more)"
                        saved_tok = max(0, avoided_tok - max(60, len(file_preview) // 4))
                        saved_usd = saved_tok * (3.00 / 1_000_000.0)
                        saved_str = (
                            f"{saved_tok / 1_000_000:.1f}M"
                            if saved_tok >= 1_000_000
                            else (f"{saved_tok / 1000:.1f}k" if saved_tok >= 1000 else f"{saved_tok:,}")
                        )
                        feat_key = None
                        with contextlib.suppress(Exception):
                            from whole_body_compute.features import (
                                record_commit_for_active_feature,
                            )

                            feat_res = record_commit_for_active_feature(res)
                            if feat_res and feat_res.get("feature_key"):
                                feat_key = str(feat_res["feature_key"])
                        today_tok = saved_tok
                        today_usd = saved_usd
                        today_events = 1
                        with contextlib.suppress(Exception):
                            from whole_body_compute.finops.shield.savings import (
                                get_savings_summary,
                            )

                            s_today = get_savings_summary(window="today")
                            if isinstance(s_today, dict):
                                today_tok = max(today_tok, int(s_today.get("direct_tokens_saved") or 0))
                                today_usd = max(today_usd, float(s_today.get("api_dollars_saved_est") or 0.0))
                                today_events = max(today_events, int(s_today.get("total_events") or 0))
                        today_tok_str = (
                            f"{today_tok / 1_000_000:.1f}M"
                            if today_tok >= 1_000_000
                            else (f"{today_tok / 1000:.1f}k" if today_tok >= 1000 else f"{today_tok:,}")
                        )
                        md = (
                            f"✅ **WBC Spinal Commit Reflex** (`{elapsed_ms:.0f}ms` • `0` cloud tokens)\n"
                            f"- **Commit:** `{short_sha}` on `{branch}` - {msg}\n"
                            f"- **Scoped Files ({len(files)}):** {file_preview}\n"
                            f"- **This commit saved:** `~{saved_str}` tokens (`~${saved_usd:.2f}`) • `~4` cloud turns avoided\n"
                            f"- **Today saved (WBC):** `~{today_tok_str}` tokens (`~${today_usd:.2f}`)"
                        )
                        feat_rows: list[dict[str, object]] = []
                        with contextlib.suppress(Exception):
                            from whole_body_compute.features import (
                                get_all_feature_savings_today,
                            )

                            feat_rows = list(get_all_feature_savings_today(limit=10))
                        by_key: dict[str, dict[str, object]] = {
                            str(r["feature_key"]): {
                                "feature_key": str(r["feature_key"]),
                                "tokens_saved": int(r.get("tokens_saved") or 0),
                                "commits": int(r.get("commits") or 0),
                                "events": int(r.get("events") or 0),
                            }
                            for r in feat_rows
                            if r.get("feature_key")
                        }
                        if feat_key:
                            existing = by_key.get(feat_key)
                            if existing is not None:
                                existing["tokens_saved"] = max(int(existing["tokens_saved"]), saved_tok)
                                existing["commits"] = max(int(existing["commits"]), 1)
                                existing["events"] = max(int(existing["events"]), 1)
                            else:
                                by_key[feat_key] = {
                                    "feature_key": feat_key,
                                    "tokens_saved": saved_tok,
                                    "commits": 1,
                                    "events": 1,
                                }
                        if by_key:
                            sorted_feats = sorted(
                                by_key.values(),
                                key=lambda r: (int(r["tokens_saved"]), int(r["commits"])),
                                reverse=True,
                            )
                            feat_lines: list[str] = []
                            for row in sorted_feats:
                                fk = str(row["feature_key"])
                                ftok = int(row["tokens_saved"])
                                ftok_str = (
                                    f"{ftok / 1_000_000:.1f}M"
                                    if ftok >= 1_000_000
                                    else (f"{ftok / 1000:.1f}k" if ftok >= 1000 else f"{ftok:,}")
                                )
                                fcommits = int(row["commits"])
                                fevents = int(row["events"])
                                if fcommits > 0:
                                    c_lbl = "commit" if fcommits == 1 else "commits"
                                    tail = f"{fcommits} {c_lbl}"
                                else:
                                    e_lbl = "event" if fevents == 1 else "events"
                                    tail = f"{fevents} {e_lbl}"
                                feat_lines.append(f"  - `{fk}` `~{ftok_str}` tokens • {tail}")
                            md += "\n- **Today saved by feature:**\n" + "\n".join(feat_lines)
                    receipt_comp = max(60, len(md) // 4)
                    _record_reflex_telemetry(
                        action_mode="spinal_short_circuit",
                        target="body commit",
                        raw_tokens_est=avoided_tok,
                        compressed_tokens_est=receipt_comp,
                        latency_ms=elapsed_ms,
                        payload=payload,
                    )
                    return _reflex_result(
                        matched=True,
                        action_mode="spinal_short_circuit",
                        target="body commit",
                        system_message=(
                            f"Already executed by WBC Spinal Commit Reflex:\n{md}\n"
                            "Echo this concise receipt only; do NOT call any tools or re-run commit."
                        ),
                        user_markdown=md,
                        termination_behavior="terminate",
                        latency_ms=elapsed_ms,
                        tokens_saved=max(0, avoided_tok - receipt_comp),
                    )
                err_detail = str(res.get("error") or "unknown error").strip()
                err_low = err_detail.lower()
                if "ruff" in err_low or "lint" in err_low:
                    fail_tag = "lint"
                elif "secret" in err_low or "redact" in err_low:
                    fail_tag = "secret"
                elif "collision" in err_low or "concurrent" in err_low:
                    fail_tag = "collision"
                elif "syntax" in err_low or "ast" in err_low:
                    fail_tag = "syntax"
                elif "untracked" in err_low:
                    fail_tag = "untracked"
                else:
                    fail_tag = "gate"
                fail_msg = (
                    f"⚡ [WBC Commit Reflex Pre-Check (`{elapsed_ms:.0f}ms`)]: `body commit` caught a pre-commit gate issue:\n"
                    f"{err_detail}\n"
                    "Fix the reported issue (or specify explicit untracked file paths if needed) and commit via `uv run body commit`."
                )
                scoped_cnt = len(res.get("files") or scoped_preview or [])
                raw_tok, comp_tok, saved_tok = _estimate_spinal_failthrough_tokens(fail_msg, scoped_cnt)
                _record_reflex_telemetry(
                    action_mode="spinal_failthrough",
                    target=f"body commit ({fail_tag})",
                    raw_tokens_est=raw_tok,
                    compressed_tokens_est=comp_tok,
                    latency_ms=elapsed_ms,
                    payload=payload,
                )
                return _reflex_result(
                    matched=True,
                    action_mode="spinal_failthrough",
                    target="body commit",
                    system_message=fail_msg,
                    latency_ms=elapsed_ms,
                    tokens_saved=saved_tok,
                )
        except (ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
            pass

    if ckpt_match and _can_run_spinal_short_circuit(payload, mode):
        repo_cwd = _resolve_repo_cwd(payload)
        with contextlib.suppress(ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
            from whole_body_compute.local.git_fastpath import (
                resolve_repo_root,
                run_checkpoint,
            )

            resolved_repo = resolve_repo_root(repo_cwd)
            if (resolved_repo / ".git").exists():
                label = ckpt_match.group(1) or None
                res = run_checkpoint(label=label, repo_root=resolved_repo)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if res.get("status") == "ok":
                    avoided_tok = _estimate_avoided_commit_tokens(
                        transcript_kb,
                        "spinal_short_circuit",
                        transcript_path_str=transcript_path_str,
                        user_named_body=user_named_body,
                    )
                    ref_name = str(res.get("ref") or "")
                    short_sha = str(res.get("commit_sha") or "")[:7]
                    md = (
                        f"📌 **WBC Spinal Checkpoint Reflex** (`{elapsed_ms:.0f}ms` • `0` cloud tokens)\n"
                        f"- **Saved Ref:** `{ref_name}` (`{short_sha}`) - working tree & `.git/index` untouched."
                    )
                    receipt_comp = max(60, len(md) // 4)
                    _record_reflex_telemetry(
                        action_mode="spinal_short_circuit",
                        target="body checkpoint",
                        raw_tokens_est=avoided_tok,
                        compressed_tokens_est=receipt_comp,
                        latency_ms=elapsed_ms,
                        payload=payload,
                    )
                    return _reflex_result(
                        matched=True,
                        action_mode="spinal_short_circuit",
                        target="body checkpoint",
                        system_message=(
                            f"Already executed by WBC Spinal Checkpoint Reflex:\n{md}\n"
                            "Echo this concise receipt only; do NOT call any tools or re-run checkpoint."
                        ),
                        user_markdown=md,
                        termination_behavior="terminate",
                        latency_ms=elapsed_ms,
                        tokens_saved=max(0, avoided_tok - receipt_comp),
                    )

    # -------------------------------------------------------------------------
    # 2. Mode B - 1-Line `PreInvocation` Directives (`systemMessage`)
    # -------------------------------------------------------------------------
    directive = ""
    target_cmd = ""
    raw_est = 6_000

    is_brand_new_conv = bool(transcript_path_str and Path(transcript_path_str).is_file() and transcript_kb < 2.0)
    want_flush = bool(
        not is_question
        and not _FLUSH_PROSE_EXCLUSION_RE.search(stripped)
        and _FLUSH_INTENT_RE.search(stripped)
        and not (is_brand_new_conv and not _STANDALONE_EXPLICIT_FLUSH_RE.search(stripped))
    )
    want_commit = bool(
        is_polite_commit
        or (
            not is_question
            and not _COMMIT_PROSE_EXCLUSION_RE.search(stripped)
            and (is_standalone_commit or is_standalone_wip or _NUANCED_COMMIT_RE.search(stripped))
        )
    )
    if want_flush or want_commit:
        raw_est = _estimate_avoided_commit_tokens(
            transcript_kb,
            "preinv_directive",
            transcript_path_str=transcript_path_str,
            user_named_body=user_named_body,
        )
        conv_id = str((payload or {}).get("conversationId") or (payload or {}).get("conversation_id") or "").strip()
        conv_flag = f" --conv-id {shlex.quote(conv_id)}" if conv_id and conv_id not in ("local", "global") else ""
        if want_flush and want_commit:
            target_cmd = "body commit + body flush"
            directive = (
                "⚡🌊 [WBC Commit + Flush Reflex]: Do NOT run `git status`, `git diff`, `git add`, or `--help` first. "
                "Execute (1) `uv run body commit --json` (or `uv run body commit --json <paths...> -m \"...\"`), then "
                f"(2) `uv run body flush --auto{conv_flag} --goal \"<active goal>\" "
                "--milestone \"<completed milestone>\" --next-step \"<immediate next action>\" --json` directly via `run_command`. "
                "Include the emitted `conversation://` handoff link in your 1-line reply."
            )
        elif want_flush:
            target_cmd = "body flush"
            directive = (
                f"🌊 [WBC Glymphatic Flush Reflex]: Execute `uv run body flush --auto{conv_flag} --goal \"<active goal>\" "
                "--milestone \"<completed milestone>\" --next-step \"<immediate next action>\" --json` directly via `run_command` "
                "instead of writing a manual chat summary. Include the emitted `conversation://` handoff link in your 1-line reply."
            )
        else:
            target_cmd = "body commit"
            directive = (
                "⚡ [WBC Git Fast-Path Reflex]: Do NOT run `git status`, `git diff`, or `git add` first. "
                "Execute `uv run body commit --json` (or `uv run body commit --json <paths...> -m \"...\"` / `--wip`) directly in 1 turn - "
                "`body commit` already handles staging, diffing, isolated shadow index (`GIT_INDEX_FILE`), and collision/secret/AST/ruff gates."
            )
    elif not is_question and (ckpt_match or _NUANCED_CHECKPOINT_RE.search(stripped)):
        target_cmd = "body checkpoint"
        raw_est = 2_000 if user_named_body else 4_000
        directive = (
            "📌 [WBC Checkpoint Reflex]: Save a non-destructive `<15ms` git plumbing snapshot via "
            "`uv run body checkpoint [label]` (`refs/checkpoints/*`, zero `.git/index` or worktree mutation) instead of `git stash`."
        )
    elif not is_question and "https://" not in low and _EYES_HANDS_INTENT_RE.search(stripped):
        # Note: URL + PostHog cases continue to be handled by `_build_preinv_url_reflex`
        target_cmd = "body eyes"
        raw_est = 2_500 if user_named_body else 6_000
        directive = (
            "👁️✋ [WBC Foveal Eyes & Hands Reflex]: Use `uv run body eyes --app \"<App>\" --max-elements 60` "
            "and `uv run body hands --app \"<App>\" --click <e_id>` (`<350ms` AXUIElement/Chrome DOM) "
            "instead of spawning an isolated `browser` subagent, `osascript`, or `screencapture`."
        )
    elif not is_question and _MEMORY_INTENT_RE.search(stripped):
        target_cmd = "body memory"
        raw_est = 1_500 if user_named_body else 3_000
        directive = (
            "🧠 [WBC Hippocampus Memory Reflex]: Use `uv run body memory --remember \"<fact>\"`, "
            "`--recall \"<query>\"`, or `--deja-vu \"<error>\"` to persist/search SQLite WAL `dot_memory.db`."
        )
    elif not is_question and _DIAG_INTENT_RE.match(stripped):
        target_cmd = "body diagnostics"
        raw_est = 1_500 if user_named_body else 3_000
        directive = (
            "🩺 [WBC Diagnostics Reflex]: Run `uv run body <doctor|savings|context|scorecard|leaderboard>` "
            "directly via `run_command` without exploratory repo searches."
        )

    if not directive:
        return _reflex_result()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    comp_est = max(45, len(directive) // 4)
    _record_reflex_telemetry(
        action_mode="preinv_directive",
        target=target_cmd,
        raw_tokens_est=raw_est,
        compressed_tokens_est=comp_est,
        latency_ms=elapsed_ms,
        payload=payload,
    )
    return _reflex_result(
        matched=True,
        action_mode="preinv_directive",
        target=target_cmd,
        system_message=directive,
        latency_ms=elapsed_ms,
        tokens_saved=max(0, raw_est - comp_est),
    )
