"""7-day cross-thread spend & architecture friction reducer for Daily Active Coach."""

from __future__ import annotations

import ast
import contextlib
import datetime
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from whole_body_compute.finops.spend_categories import (
    BUILTIN_CATEGORIES,
    SUB_INTENTS,
    _is_overkill_model,
    classify_ledger_row,
    classify_sub_intent,
    default_categories_config,
)
from whole_body_compute.organs.immune.pre_tool.plan_validator import (
    is_plan_artifact_path,
)
from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing

from .key_area import (
    _get_ast_fan_in_counts,
    _get_git_hotspot_counts,
    evaluate_key_area,
    load_coach_overrides,
    normalize_repo_path,
)
from .outcome_tracker import get_repo_applied_cutoffs

_CODE_EXTS = frozenset({".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".swift", ".sh", ".html", ".css", ".sql"})
_JS_TS_EXTS = frozenset({".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"})
_MONSTER_FILE_LINES = 750
_SPLIT_FILE_LINES = 750
_WINDOW_7D_SEC = 7 * 86400.0
_BUILTIN_CAT_IDS = frozenset(c["id"] for c in BUILTIN_CATEGORIES)
WBC_GUIDANCE_PREFIX = "Consider the following guidance from WBC and whether it will help"
_SHIELD_END_MARKER = "<!-- /WBC-BBB-SHIELD -->"
_PINNED_RECON_MARKERS = ("pinned entrypoint", "entrypoint contract", "symbol map")


def _pinned_agents_md_mtime(ws_root: Path) -> float:
    """Return `AGENTS.md` mtime if it already contains a pinned entrypoint/symbol map."""
    agents_path = ws_root / "AGENTS.md"
    if agents_path.is_symlink() or not agents_path.is_file():
        return 0.0
    try:
        with agents_path.open("r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(262_144)
        tail = text.split(_SHIELD_END_MARKER, 1)[1] if _SHIELD_END_MARKER in text else text
        low = tail.lower()
        if any(m in low for m in _PINNED_RECON_MARKERS):
            return float(agents_path.stat().st_mtime)
    except OSError:
        return 0.0
    return 0.0


def _after_cutoff(threads: list[dict[str, Any]], cutoff_ts: float) -> list[dict[str, Any]]:
    if cutoff_ts <= 0.0:
        return threads
    return [t for t in threads if t.get("last_ts") is not None and float(t["last_ts"]) > cutoff_ts]


def format_wbc_guidance_prompt(
    guidance: str,
    expected_help: str = "",
    *,
    context_lines: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Frame a Daily Coach natural-language prompt as optional WBC guidance + expected benefit.

    Keeps the suggested action first on line 1 for human scannability, with optional
    thread/workspace reference bullets underneath. Literal slash commands (e.g.
    `/model haiku`, `/compact ...`) are returned verbatim so they execute cleanly
    when pasted into Claude Code or Codex.
    """
    body = str(guidance or "").strip()
    if not body or body.startswith("/"):
        return body
    if body.lower().startswith(WBC_GUIDANCE_PREFIX.lower()):
        head = body
    else:
        benefit = str(expected_help or "").strip().rstrip(".:")
        head = f"{WBC_GUIDANCE_PREFIX} {benefit}: {body}" if benefit else f"{WBC_GUIDANCE_PREFIX}: {body}"
    clean_ctx = [str(line).strip() for line in (context_lines or ()) if str(line or "").strip()]
    if not clean_ctx:
        return head
    bullets = "\n".join(f"- {line}" for line in clean_ctx)
    return f"{head}\n{bullets}"


def _resolve_local_file(path_str: str, ws_root: Path) -> Path | None:
    if not path_str or Path(path_str).suffix.lower() not in _CODE_EXTS:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        p = ws_root / p
    if p.is_symlink() or not p.is_file():
        return None
    return p


def _count_file_lines(path_str: str, ws_root: Path) -> int:
    p = _resolve_local_file(path_str, ws_root)
    if p is None:
        return 0
    try:
        with p.open("rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


def _is_monster_file(path_str: str, ws_root: Path) -> bool:
    """Return True if a local code file exceeds 800 lines."""
    p = _resolve_local_file(path_str, ws_root)
    if p is None:
        return False
    try:
        with p.open("rb") as fh:
            for lines, _ in enumerate(fh, 1):
                if lines > _MONSTER_FILE_LINES:
                    return True
    except OSError:
        return False
    return False


_JS_TS_SYMBOL_RE = re.compile(
    r"^[ \t]{0,6}(?:export\s+(?:default\s+)?)?"
    r"(?:(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)|"
    r"class\s+([A-Za-z_$][A-Za-z0-9_$]*)|"
    r"(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:function\b|\([^)]*\)\s*=>|[A-Za-z_$][A-Za-z0-9_$]*\s*=>))"
)


def _extract_js_ts_symbols(src: str) -> list[tuple[int, str]]:
    """Lightweight top-level symbol span extractor for JS/TS files (including indented UI partials)."""
    lines = src.splitlines()
    starts: list[tuple[int, str]] = []
    for idx, line in enumerate(lines, start=1):
        m = _JS_TS_SYMBOL_RE.match(line)
        if m:
            sym = next((g for g in m.groups() if g), "")
            if sym:
                starts.append((idx, sym))
    if not starts:
        return []
    total_lines = len(lines)
    symbols: list[tuple[int, str]] = []
    for i, (start_ln, sym) in enumerate(starts):
        end_ln = (starts[i + 1][0] - 1) if (i + 1 < len(starts)) else total_lines
        symbols.append((max(1, end_ln - start_ln + 1), sym))
    return symbols


def _analyze_green_seam_split(path_str: str, ws_root: Path) -> dict[str, Any] | None:
    """Return symbol-cluster metadata when a local Python or JS/TS file is >750L with >=3 top-level groups."""
    p = _resolve_local_file(path_str, ws_root)
    if p is None:
        return None
    suffix = p.suffix.lower()
    if suffix != ".py" and suffix not in _JS_TS_EXTS:
        return None
    try:
        src = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    line_count = len(src.splitlines())
    if line_count <= _SPLIT_FILE_LINES:
        return None

    if suffix == ".py":
        try:
            tree = ast.parse(src, filename=str(p))
        except SyntaxError:
            return None
        symbols: list[tuple[int, str]] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                end_ln = int(getattr(node, "end_lineno", None) or node.lineno)
                symbols.append((max(1, end_ln - int(node.lineno) + 1), str(node.name)))
    else:
        symbols = _extract_js_ts_symbols(src)
    if len(symbols) < 3:
        return None

    if len(symbols) > 6:
        clusters: dict[str, list[tuple[int, str]]] = {}
        for span, sym in symbols:
            stripped = sym.lstrip("_")
            prefix = stripped.split("_", 1)[0] if "_" in stripped else stripped
            clusters.setdefault(prefix or sym, []).append((span, sym))
        if len(clusters) >= 3:
            ranked_clusters = sorted(
                ((sum(sp for sp, _ in items), max(items, key=lambda it: it[0])[1], len(items)) for items in clusters.values()),
                key=lambda item: item[0],
                reverse=True,
            )
            return {
                "line_count": line_count,
                "group_count": len(ranked_clusters),
                "top_symbols": [f"{lead_sym} ({total_ln}L)" for total_ln, lead_sym, _ in ranked_clusters[:3]],
            }

    symbols.sort(key=lambda item: item[0], reverse=True)
    return {
        "line_count": line_count,
        "group_count": len(symbols),
        "top_symbols": [f"{sym} ({span}L)" for span, sym in symbols[:3]],
    }


def _distinct_modules(paths: list[str], ws_root: Path) -> set[str]:
    mods: set[str] = set()
    for raw in paths:
        parts = [p for p in normalize_repo_path(raw, workspace_root=ws_root).split("/") if p]
        if parts:
            mods.add(parts[2] if (parts[0] == "src" and len(parts) >= 3) else parts[0])
    return mods


def _parse_ts_opt(val: Any) -> float | None:
    if isinstance(val, (int, float)) and float(val) > 0:
        return float(val)
    raw = str(val or "").strip()
    if raw:
        with contextlib.suppress(ValueError):
            num = float(raw)
            return num if num > 0 else None
        with contextlib.suppress(ValueError):
            return datetime.datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    return None


def _is_test_path(norm_path: str) -> bool:
    low = norm_path.lower()
    name = low.rsplit("/", 1)[-1]
    return low.startswith("tests/") or "/tests/" in low or name.startswith("test_") or name.endswith("_test.py")


def _has_mirror_pair(files: list[str]) -> bool:
    low = [f.lower() for f in files]
    has_site = any(f.startswith("site/") or "/site/" in f for f in low)
    has_docs = any(f.startswith("docs/") or "/docs/" in f for f in low)
    has_readme = any(f == "readme.md" or f.endswith("/readme.md") for f in low)
    has_cli = any("/cli/" in f or f.startswith("cli/") for f in low)
    return (has_site and has_docs) or (has_cli and (has_docs or has_readme))


def _estimate_spend_and_tokens(sess: dict[str, Any]) -> tuple[float, int, int, float]:
    in_tok = max(0, int(sess.get("actual_cumulative_input_tokens") or sess.get("input_tokens") or sess.get("live_tokens") or 0))
    live_ctx = max(0, int(sess.get("live_context_tokens") or 0))
    synthesized_from_ctx = False
    eff_turns = 1
    if in_tok == 0 and live_ctx > 0:
        turns = max(1, int(sess.get("turns") or 1))
        eff_turns = min(turns, 10)
        in_tok = live_ctx * eff_turns
        synthesized_from_ctx = True
    out_tok = max(0, int(sess.get("output_tokens") or 0))

    spend_usd = 0.0
    for key in ("spend_usd", "exact_api_spend_usd", "estimated_spend_usd", "pro_rated_billed_usd"):
        val = sess.get(key)
        if val is not None and not isinstance(val, bool):
            with contextlib.suppress(TypeError, ValueError):
                fval = float(val)
                if fval > 0.0:
                    spend_usd = fval
                    break

    model = str(sess.get("model") or sess.get("primary_model") or "").strip()
    if spend_usd <= 0.0 and (in_tok > 0 or out_tok > 0):
        cliff_prompt_tokens = live_ctx if synthesized_from_ctx else 0
        in_p, _cw_p, cr_p, out_p = lookup_proxy_model_pricing(
            model or "claude-sonnet-4-5",
            prompt_tokens=cliff_prompt_tokens,
        )
        if synthesized_from_ctx and eff_turns > 1:
            first_turn_usd = (live_ctx / 1_000_000.0) * in_p
            repeat_turns_usd = ((live_ctx * (eff_turns - 1)) / 1_000_000.0) * (0.25 * in_p + 0.75 * cr_p)
            spend_usd = first_turn_usd + repeat_turns_usd + (out_tok / 1_000_000.0) * out_p
        else:
            cr_tok = max(0, int(sess.get("cache_read_tokens") or 0))
            fresh_tok = max(0, in_tok - cr_tok)
            spend_usd = (fresh_tok / 1_000_000.0) * in_p + (cr_tok / 1_000_000.0) * cr_p + (out_tok / 1_000_000.0) * out_p

    if sess.get("waste_pct") is not None and not isinstance(sess.get("waste_pct"), bool):
        with contextlib.suppress(TypeError, ValueError):
            waste_pct = max(0.0, min(100.0, float(sess["waste_pct"])))
            return spend_usd, in_tok, out_tok, waste_pct
    w_tok = max(0, int(sess.get("wasted_bloat_tokens") or sess.get("wasted_tokens") or 0))
    tot_tok = in_tok + out_tok
    waste_pct = min(100.0, (w_tok / tot_tok) * 100.0) if (w_tok > 0 and tot_tok > 0) else 0.0
    return spend_usd, in_tok, out_tok, waste_pct


def _normalize_thread(
    sess: dict[str, Any],
    *,
    ws_root: Path,
    cutoff_7d: float,
    cfg: dict[str, Any],
    aliases_l: dict[str, str],
) -> dict[str, Any] | None:
    if not isinstance(sess, dict) or sess.get("is_hardware"):
        return None
    if sess.get("archived") or sess.get("is_archived") or str(sess.get("status") or "").lower() == "archived":
        return None
    tid = str(sess.get("id") or sess.get("conv_id") or "").strip()
    if not tid:
        return None
    ts = _parse_ts_opt(sess.get("last_activity_ts") or sess.get("updated_at") or sess.get("last_ts") or sess.get("timestamp"))
    if ts is not None and ts < cutoff_7d:
        return None

    raw_files = sess.get("edited_files") or sess.get("files_touched")
    edits_raw = sess.get("edits") if isinstance(sess.get("edits"), dict) else {}
    if not raw_files and edits_raw:
        raw_files = list(edits_raw.keys())
    files: list[str] = []
    seen_f: set[str] = set()
    for raw in raw_files or ():
        s = str(raw).strip()
        if not s:
            continue
        norm = normalize_repo_path(s, workspace_root=ws_root)
        if norm and norm not in seen_f:
            seen_f.add(norm)
            files.append(norm)

    edits_norm: dict[str, int] = {}
    for k, v in edits_raw.items():
        nk = normalize_repo_path(str(k), workspace_root=ws_root)
        if nk:
            edits_norm[nk] = max(edits_norm.get(nk, 0), int(v or 0))

    raw_monster = str(sess.get("monster_read_file") or sess.get("monster_file") or "").strip()
    monster_file = normalize_repo_path(raw_monster, workspace_root=ws_root) if raw_monster else ""
    read_targets: list[str] = []
    for raw in sess.get("read_files") or ():
        nr = normalize_repo_path(str(raw), workspace_root=ws_root)
        if nr and nr not in read_targets:
            read_targets.append(nr)
    if monster_file and monster_file not in read_targets:
        read_targets.append(monster_file)

    spend_usd, in_tok, out_tok, waste_pct = _estimate_spend_and_tokens(sess)
    retries = max(int(sess.get("retry_count") or 0), int(sess.get("fix_loop_fail_streak") or 0), int(sess.get("qa_fail_count") or 0))
    model = str(sess.get("model") or sess.get("primary_model") or "").strip()
    row_view = {
        "conv_id": tid,
        "title": str(sess.get("title") or sess.get("name") or ""),
        "first_prompt": str(sess.get("first_prompt") or ""),
        "workflow_slug": str(sess.get("workflow_slug") or ""),
        "wbc_task": str(sess.get("wbc_task") or ""),
        "client_slug": str(sess.get("client_slug") or ""),
        "harness": str(sess.get("harness") or sess.get("harness_id") or ""),
        "edited_files": files,
        "edits": edits_norm,
        "monster_read_file": monster_file,
        "bloat_trigger": str(sess.get("bloat_trigger") or ""),
        "actual_cumulative_input_tokens": in_tok,
        "output_tokens": out_tok,
        "wasted_bloat_tokens": int(sess.get("wasted_bloat_tokens") or sess.get("wasted_tokens") or 0),
        "retry_count": retries,
        "is_god_file": bool(sess.get("is_god_file")),
        "hotspot_file": str(sess.get("hotspot_file") or ""),
    }
    raw_cat = str(sess.get("category") or "").strip()
    cat = raw_cat if raw_cat in _BUILTIN_CAT_IDS else classify_ledger_row(row_view, cfg, valid_categories=set(_BUILTIN_CAT_IDS), aliases_lower=aliases_l)[0]
    raw_sub = str(sess.get("sub_intent") or "").strip()
    sub_intent = raw_sub if raw_sub in SUB_INTENTS else classify_sub_intent(row_view, cat)

    code_files = [f for f in files if not is_plan_artifact_path(f) and Path(f).suffix.lower() in _CODE_EXTS]
    test_files = [f for f in code_files if _is_test_path(f)]
    src_files = [f for f in code_files if not _is_test_path(f)]
    return {
        "id": tid,
        "harness_id": str(sess.get("harness_id") or sess.get("harness") or ""),
        "model": model,
        "cat": cat,
        "sub_intent": sub_intent,
        "spend_usd": spend_usd,
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "waste_pct": waste_pct,
        "retries": retries,
        "files": files,
        "code_files": code_files,
        "test_files": test_files,
        "src_files": src_files,
        "edits": edits_norm,
        "total_edits": sum(edits_norm.values()) if edits_norm else len(files),
        "monster_read_file": monster_file,
        "read_targets": read_targets,
        "bloat_trigger": str(sess.get("bloat_trigger") or "").lower(),
        "is_god_file": bool(sess.get("is_god_file")),
        "has_mirror_pair": _has_mirror_pair(files),
        "last_ts": ts,
    }


def _make_repo_card(
    *,
    recipe: str,
    sub_intent: str,
    scope: str,
    thread_count: int,
    contributing_thread_ids: list[str],
    title: str,
    why: str,
    prompt: str,
    expected_help: str = "",
    signals: list[str],
    signal_reasons: dict[str, str],
    share_pct: float,
    spend_usd: float,
    file_path: str = "",
    file_lines: int = 0,
    cta_label: str = "Copy prompt",
    short_file: str = "",
) -> dict[str, Any]:
    target = f"Repo · {short_file} ({thread_count} threads)" if short_file else f"Repo · 7d ({thread_count} threads)"
    framed_prompt = format_wbc_guidance_prompt(prompt, expected_help)
    return {
        "id": f"{recipe}:repo:{sub_intent}",
        "thread_id": f"repo:{sub_intent}",
        "recipe": recipe,
        "sub_intent": sub_intent,
        "scope": scope,
        "is_repo_level": True,
        "harness_id": "repo",
        "target": target,
        "title": title,
        "why": why,
        "prompt": framed_prompt,
        "copy_text": framed_prompt,
        "cta_label": cta_label,
        "key_area_file": file_path or None,
        "file_path": file_path,
        "is_key_area": bool(file_path),
        "contributing_thread_ids": list(contributing_thread_ids),
        "thread_count": int(thread_count),
        "spend_usd": round(spend_usd, 2),
        "spend_share_pct": round(share_pct, 1),
        "file_lines": int(file_lines),
        "stack_size": len(signals),
        "signals": list(signals),
        "signal_reasons": dict(signal_reasons),
        "_rank": (len(signals), round(min(0.99, share_pct / 100.0), 3), round(spend_usd, 2)),
    }


def _eval_workflow_toil(
    threads: list[dict[str, Any]],
    *,
    total_spend: float,
    total_in_tok: int,
    ws_root: Path,
    threshold: int,
    applied_cutoffs: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    cards: list[dict[str, Any]] = []
    diag: dict[str, dict[str, Any]] = {}
    cutoffs = applied_cutoffs or {}

    def _share(sub_spend: float) -> float:
        return (sub_spend / total_spend) * 100.0 if total_spend > 0.0 else 0.0

    # 1. release_packaging
    rel = _after_cutoff(
        [t for t in threads if t["sub_intent"] == "release_packaging"],
        cutoffs.get("workflow_toil:repo:release_packaging", 0.0),
    )
    rel_spend = sum(t["spend_usd"] for t in rel)
    rel_pct = _share(rel_spend)
    rel_sigs = [
        s for cond, s in (
            (rel_spend >= 12.0 or rel_pct >= 20.0, "spend_concentration"),
            (len(rel) >= 3, "cross_thread_recurrence"),
            (
                any(_is_overkill_model(t["model"]) for t in rel)
                or any(t["waste_pct"] >= 20.0 for t in rel)
                or sum(t["retries"] for t in rel) >= 1
                or any(t["cat"] in ("bugs_hardening", "process_rework") for t in rel),
                "friction_multiplier",
            ),
        )
        if cond
    ]
    diag["release_packaging"] = {"stack_size": len(rel_sigs), "signals": rel_sigs, "threads": len(rel), "spend_usd": round(rel_spend, 2), "spend_share_pct": round(rel_pct, 2)}
    if len(rel_sigs) >= threshold:
        cards.append(_make_repo_card(
            recipe="workflow_toil", sub_intent="release_packaging", scope="Workflow",
            thread_count=len(rel), contributing_thread_ids=[t["id"] for t in rel],
            title="Automate release & packaging toil",
            why=f"{len(rel)} threads over 7d spent ${rel_spend:.2f} ({rel_pct:.0f}% of 7d spend) on release/packaging churn.",
            prompt="Codify our recurring release/packaging checks (DMG, PyPI, appcast, and deploy steps) into a deterministic `body release` preflight command or skill gate so future releases run in one pass.",
            expected_help="eliminate repeated manual release/packaging retries across threads and turn multi-turn toil into a one-pass check",
            signals=rel_sigs,
            signal_reasons={"spend_concentration": f"${rel_spend:.2f} ({rel_pct:.0f}% of 7d spend)", "cross_thread_recurrence": f"{len(rel)} threads in 7d", "friction_multiplier": "flagship/waste/retry friction on release threads"},
            share_pct=rel_pct, spend_usd=rel_spend, cta_label="Codify release gate",
        ))

    # 2. pr_ci_churn
    pr = _after_cutoff(
        [t for t in threads if t["sub_intent"] == "pr_ci_churn"],
        cutoffs.get("workflow_toil:repo:pr_ci_churn", 0.0),
    )
    pr_spend = sum(t["spend_usd"] for t in pr)
    pr_pct = _share(pr_spend)
    pr_sigs = [
        s for cond, s in (
            (pr_spend >= 10.0 or pr_pct >= 15.0, "spend_concentration"),
            (len(pr) >= 3, "cross_thread_recurrence"),
            (
                sum(t["retries"] for t in pr) >= 1
                or any(t["waste_pct"] >= 20.0 for t in pr)
                or any(_is_overkill_model(t["model"]) for t in pr),
                "friction_multiplier",
            ),
        )
        if cond
    ]
    diag["pr_ci_churn"] = {"stack_size": len(pr_sigs), "signals": pr_sigs, "threads": len(pr), "spend_usd": round(pr_spend, 2), "spend_share_pct": round(pr_pct, 2)}
    if len(pr_sigs) >= threshold:
        cards.append(_make_repo_card(
            recipe="workflow_toil", sub_intent="pr_ci_churn", scope="Workflow",
            thread_count=len(pr), contributing_thread_ids=[t["id"] for t in pr],
            title="Eliminate PR & CI rerun churn",
            why=f"{len(pr)} threads over 7d spent ${pr_spend:.2f} ({pr_pct:.0f}% of 7d spend) on PR/rebase/CI reruns.",
            prompt="Add a fast local pre-push check (`uv run ruff check` + targeted `pytest`) and offload CI failure fix loops to `body loop` on local Metal instead of re-running cloud PR threads.",
            expected_help="catch lint and test failures locally at $0 before push instead of burning cloud tokens on repeated CI fix loops",
            signals=pr_sigs,
            signal_reasons={"spend_concentration": f"${pr_spend:.2f} ({pr_pct:.0f}% of 7d spend)", "cross_thread_recurrence": f"{len(pr)} PR/CI threads in 7d", "friction_multiplier": "retries/waste/overkill model on CI chores"},
            share_pct=pr_pct, spend_usd=pr_spend, cta_label="Add pre-push gate",
        ))

    # 3. mirror_sync
    mir = _after_cutoff(
        [t for t in threads if t["sub_intent"] == "mirror_sync" or t["has_mirror_pair"]],
        cutoffs.get("workflow_toil:repo:mirror_sync", 0.0),
    )
    mir_spend = sum(t["spend_usd"] for t in mir)
    mir_pct = _share(mir_spend)
    mir_sigs = [
        s for cond, s in (
            (mir_spend >= 8.0 or mir_pct >= 12.0, "spend_concentration"),
            (len(mir) >= 3, "cross_thread_recurrence"),
            (
                sum(t["retries"] for t in mir) >= 1
                or any(t["waste_pct"] >= 15.0 for t in mir)
                or any(t["cat"] in ("bugs_hardening", "process_rework") for t in mir)
                or any(_is_overkill_model(t["model"]) for t in mir)
                or sum(t["total_edits"] for t in mir) >= 9,
                "friction_multiplier",
            ),
        )
        if cond
    ]
    diag["mirror_sync"] = {"stack_size": len(mir_sigs), "signals": mir_sigs, "threads": len(mir), "spend_usd": round(mir_spend, 2), "spend_share_pct": round(mir_pct, 2)}
    if len(mir_sigs) >= threshold:
        cards.append(_make_repo_card(
            recipe="workflow_toil", sub_intent="mirror_sync", scope="Workflow",
            thread_count=len(mir), contributing_thread_ids=[t["id"] for t in mir],
            title="Automate mirrored tree sync",
            why=f"{len(mir)} threads over 7d spent ${mir_spend:.2f} ({mir_pct:.0f}% of 7d spend) co-editing mirrored docs/site/CLI files.",
            prompt="Extract a single-source sync check or build step so mirrored trees (`site/` + `docs/` or CLI docs) update automatically without manual dual-tree edits.",
            expected_help="prevent drift between mirrored trees and remove repetitive dual-tree edits from future threads",
            signals=mir_sigs,
            signal_reasons={"spend_concentration": f"${mir_spend:.2f} ({mir_pct:.0f}% of 7d spend)", "cross_thread_recurrence": f"{len(mir)} mirror-sync threads in 7d", "friction_multiplier": "repeat drift/retries/waste across mirrored edits"},
            share_pct=mir_pct, spend_usd=mir_spend, cta_label="Extract sync check",
        ))

    # 4. cold_start_recon
    rec_cutoff = max(
        cutoffs.get("workflow_toil:repo:cold_start_recon", 0.0),
        _pinned_agents_md_mtime(ws_root),
    )
    recon_candidates = _after_cutoff(threads, rec_cutoff)
    recon_pool = [
        t for t in recon_candidates
        if len(t["files"]) <= 2 and (
            t["sub_intent"] == "cold_start_recon"
            or (
                bool(t["read_targets"])
                and (
                    bool(t["monster_read_file"])
                    or "bloat_read" in t["bloat_trigger"]
                    or "unbounded_read" in t["bloat_trigger"]
                    or (
                        t["in_tokens"] >= 60_000
                        and (t["out_tokens"] == 0 or (t["in_tokens"] / max(1, t["out_tokens"])) >= 15.0)
                    )
                )
            )
        )
    ]
    target_counts: Counter[str] = Counter()
    for t in recon_pool:
        for rt in set(t["read_targets"] or t["files"]):
            target_counts[rt] += 1
    shared_target, shared_cnt = target_counts.most_common(1)[0] if target_counts else ("", 0)
    if shared_cnt >= 3:
        rec = [t for t in recon_pool if shared_target in (t["read_targets"] or t["files"])]
    else:
        rec = [t for t in recon_pool if t["sub_intent"] == "cold_start_recon"]
        shared_target = ""
    rec_spend = sum(t["spend_usd"] for t in rec)
    rec_in = sum(t["in_tokens"] for t in rec)
    rec_spend_pct = _share(rec_spend)
    rec_in_pct = (rec_in / total_in_tok) * 100.0 if total_in_tok > 0 else 0.0
    rec_share_pct = max(rec_spend_pct, rec_in_pct)
    rec_sigs = [
        s for cond, s in (
            (rec_spend >= 10.0 or rec_spend_pct >= 20.0 or rec_in_pct >= 20.0, "input_spend_concentration"),
            (len(rec) >= 3, "cross_thread_recurrence"),
            (
                any(bool(t["monster_read_file"]) or _is_monster_file(t["monster_read_file"], ws_root) for t in rec)
                or any("bloat_read" in t["bloat_trigger"] or "unbounded_read" in t["bloat_trigger"] or t["waste_pct"] >= 20.0 for t in rec)
                or any(t["in_tokens"] >= 60_000 and (t["out_tokens"] == 0 or (t["in_tokens"] / max(1, t["out_tokens"])) >= 15.0) for t in rec),
                "friction_multiplier",
            ),
        )
        if cond
    ]
    diag["cold_start_recon"] = {"stack_size": len(rec_sigs), "signals": rec_sigs, "threads": len(rec), "spend_usd": round(rec_spend, 2), "spend_share_pct": round(rec_share_pct, 2)}
    if len(rec_sigs) >= threshold:
        t_hint = f" on {Path(shared_target).name}" if shared_target else ""
        cards.append(_make_repo_card(
            recipe="workflow_toil", sub_intent="cold_start_recon", scope="Workflow",
            thread_count=len(rec), contributing_thread_ids=[t["id"] for t in rec],
            title="Pin cold-start recon in AGENTS.md",
            why=f"{len(rec)} threads over 7d burned {rec_share_pct:.0f}% of input/spend (${rec_spend:.2f}) re-reading entrypoints{t_hint} with <=2 edits.",
            prompt=f"Pin the entrypoint contract and symbol map{t_hint} in `AGENTS.md` and use `local_scout` AST slices (`body scout --slice`) so new threads skip repeated full-file recon.",
            expected_help="let future threads jump straight to target symbols instead of burning context re-exploring the same entrypoints",
            signals=rec_sigs,
            signal_reasons={"input_spend_concentration": f"{rec_share_pct:.0f}% of 7d input/spend (${rec_spend:.2f})", "cross_thread_recurrence": f"{len(rec)} recon-heavy threads in 7d", "friction_multiplier": "monster/bloat read or >=15x input-to-output ratio"},
            share_pct=rec_share_pct, spend_usd=rec_spend, cta_label="Pin hot-map",
        ))

    return cards, diag


def _eval_arch_friction(
    threads: list[dict[str, Any]],
    *,
    total_spend: float,
    ws_root: Path,
    data_dir: str | Path | None,
    now: float,
    threshold: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    cards: list[dict[str, Any]] = []
    diag: dict[str, dict[str, Any]] = {}

    def _share(sub_spend: float) -> float:
        return (sub_spend / total_spend) * 100.0 if total_spend > 0.0 else 0.0

    # 5. god_file_hotspot
    not_key_set = set(load_coach_overrides(data_dir=data_dir).get("not_key_area") or ())
    file_threads_map: dict[str, dict[str, dict[str, Any]]] = {}
    for t in threads:
        is_br = t["cat"] in ("bugs_hardening", "process_rework") or t["sub_intent"] == "god_file_hotspot" or t["retries"] >= 1
        if not is_br:
            continue
        cands = list(t["code_files"])
        if t["monster_read_file"] and t["monster_read_file"] not in cands:
            cands.append(t["monster_read_file"])
        for cf in cands:
            if cf not in not_key_set and not _is_test_path(cf):
                file_threads_map.setdefault(cf, {})[t["id"]] = t

    git_counts = _get_git_hotspot_counts(ws_root, now_ts=now) if file_threads_map else {}
    fan_in_counts = _get_ast_fan_in_counts(ws_root, now_ts=now) if any(f.endswith(".py") for f in file_threads_map) else {}

    best_god: tuple[tuple[int, float, float], dict[str, Any]] | None = None
    best_god_diag = {"stack_size": 0, "signals": [], "threads": 0, "spend_usd": 0.0, "spend_share_pct": 0.0, "file_lines": 0}
    for norm_f, tmap in sorted(file_threads_map.items()):
        f_threads = list(tmap.values())
        if len(f_threads) < 3:
            continue
        f_spend = sum(t["spend_usd"] for t in f_threads)
        f_pct = _share(f_spend)
        git_hits = int(git_counts.get(norm_f, 0))
        fan_in = int(fan_in_counts.get(norm_f, 0)) if norm_f.endswith(".py") else 0
        f_lines = _count_file_lines(norm_f, ws_root)
        is_mon = f_lines > _MONSTER_FILE_LINES or any(t["monster_read_file"] == norm_f or t["is_god_file"] for t in f_threads)
        ka_eval = evaluate_key_area(norm_f, workspace_root=ws_root, data_dir=data_dir, now_ts=now)
        sigs = [
            s for cond, s in (
                (f_spend >= 12.0 or f_pct >= 20.0, "bug_rework_spend"),
                (len(f_threads) >= 3, "cross_thread_recurrence"),
                (is_mon or fan_in >= 5 or bool(ka_eval.get("is_key_area")), "god_file_structure"),
            )
            if cond
        ]
        if len(sigs) > int(best_god_diag["stack_size"]) or (len(sigs) == int(best_god_diag["stack_size"]) and f_spend > float(best_god_diag["spend_usd"])):
            best_god_diag = {"stack_size": len(sigs), "signals": sigs, "threads": len(f_threads), "spend_usd": round(f_spend, 2), "spend_share_pct": round(f_pct, 2), "file": norm_f, "file_lines": f_lines}
        if len(sigs) >= threshold:
            rank_k = (len(sigs), f_pct, f_spend)
            if best_god is None or rank_k > best_god[0]:
                short_f = Path(norm_f).name
                card = _make_repo_card(
                    recipe="arch_friction", sub_intent="god_file_hotspot", scope="Architecture",
                    thread_count=len(f_threads), contributing_thread_ids=[t["id"] for t in f_threads],
                    title=f"Split god-file hotspot {short_f}",
                    why=f"{len(f_threads)} bug/rework threads over 7d spent ${f_spend:.2f} ({f_pct:.0f}% of spend) on {norm_f}" + (f" ({f_lines}L)." if f_lines else "."),
                    prompt=f"Split `{norm_f}` along its largest cohesive submodule seam so it stays <= 750 lines, keeping backwards-compatible re-exports and running targeted tests before the next feature edit.",
                    expected_help="reduce repeated full-file reads, context bloat, and edit friction on your highest-spend hotspot file",
                    signals=sigs,
                    signal_reasons={"bug_rework_spend": f"${f_spend:.2f} ({f_pct:.0f}% of 7d spend)", "cross_thread_recurrence": f"{len(f_threads)} threads + {git_hits} git hotspot hits", "god_file_structure": f"{f_lines}L / fan-in {fan_in}" if f_lines or fan_in else "monster/key-area hotspot"},
                    share_pct=f_pct, spend_usd=f_spend, file_path=norm_f, file_lines=f_lines, cta_label="Split seam", short_file=short_f,
                )
                best_god = (rank_k, card)
    diag["god_file_hotspot"] = best_god_diag
    if best_god is not None:
        cards.append(best_god[1])

    # 6. shotgun_surgery
    file_to_tids: dict[str, set[str]] = {}
    t_by_id = {t["id"]: t for t in threads}
    for t in threads:
        for cf in t["code_files"]:
            file_to_tids.setdefault(cf, set()).add(t["id"])
    coupled_files = sorted(f for f, tids in file_to_tids.items() if len(tids) >= 3)
    coupled_mods = _distinct_modules(coupled_files, ws_root) if coupled_files else set()
    shotgun_threads = [
        t for t in threads
        if len(set(t["code_files"]) & set(coupled_files)) >= 3
    ] if (len(coupled_files) >= 3 and len(coupled_mods) >= 2) else []
    sg_spend = sum(t["spend_usd"] for t in shotgun_threads)
    sg_pct = _share(sg_spend)
    sg_sigs = [
        s for cond, s in (
            (sg_spend >= 10.0 or sg_pct >= 18.0, "spend_concentration"),
            (len(shotgun_threads) >= 3 and len(coupled_files) >= 3 and len(coupled_mods) >= 2, "cross_thread_coupling"),
            (
                any(t["cat"] in ("bugs_hardening", "process_rework") for t in shotgun_threads)
                or sum(t["retries"] for t in shotgun_threads) >= 1
                or any(t["sub_intent"] == "shotgun_surgery" for t in shotgun_threads)
                or any(0 < t["out_tokens"] <= 1500 for t in shotgun_threads),
                "friction_multiplier",
            ),
        )
        if cond
    ]
    diag["shotgun_surgery"] = {"stack_size": len(sg_sigs), "signals": sg_sigs, "threads": len(shotgun_threads), "spend_usd": round(sg_spend, 2), "spend_share_pct": round(sg_pct, 2), "coupled_files": len(coupled_files)}
    if len(sg_sigs) >= threshold:
        f_names = ", ".join(Path(f).name for f in coupled_files[:4])
        cards.append(_make_repo_card(
            recipe="arch_friction", sub_intent="shotgun_surgery", scope="Architecture",
            thread_count=len(shotgun_threads), contributing_thread_ids=[t["id"] for t in shotgun_threads],
            title=f"Decouple {len(coupled_files)} co-edited files across {len(coupled_mods)} layers",
            why=f"{len(shotgun_threads)} threads over 7d spent ${sg_spend:.2f} ({sg_pct:.0f}% of spend) co-editing {f_names} across {len(coupled_mods)} modules.",
            prompt=f"Introduce a shared typed contract/adapter seam for {f_names} so changes no longer fan out across {len(coupled_mods)} modules simultaneously.",
            expected_help="localize changes behind one seam so routine edits stop fanning out across multiple modules and inflating context",
            signals=sg_sigs,
            signal_reasons={"spend_concentration": f"${sg_spend:.2f} ({sg_pct:.0f}% of 7d spend)", "cross_thread_coupling": f"{len(coupled_files)} files across {len(coupled_mods)} modules in {len(shotgun_threads)} threads", "friction_multiplier": "bug/rework/retry or small-change fanout churn"},
            share_pct=sg_pct, spend_usd=sg_spend, cta_label="Decouple seam",
        ))

    # 7. brittle_test_tax
    bt = [
        t for t in threads
        if (t["cat"] in ("bugs_hardening", "process_rework") or t["sub_intent"] == "brittle_test_tax" or t["retries"] >= 1)
        and (len(t["test_files"]) >= 1 or t["sub_intent"] == "brittle_test_tax")
    ]
    bt_spend = sum(t["spend_usd"] for t in bt)
    bt_pct = _share(bt_spend)
    test_touches = sum(max(len(t["test_files"]), sum(t["edits"].get(f, 0) for f in t["test_files"])) for t in bt)
    src_touches = sum(max(len(t["src_files"]), sum(t["edits"].get(f, 0) for f in t["src_files"])) for t in bt)
    tot_touches = test_touches + src_touches
    test_ratio = (test_touches / tot_touches) if tot_touches > 0 else 0.0
    bt_sigs = [
        s for cond, s in (
            (bt_spend >= 10.0 or bt_pct >= 20.0, "bug_rework_spend"),
            (len(bt) >= 3, "cross_thread_recurrence"),
            (
                tot_touches >= 4 and test_ratio > 0.70
                and (sum(t["retries"] for t in bt) >= 1 or any(t["cat"] == "process_rework" for t in bt) or any(t["waste_pct"] >= 15.0 for t in bt)),
                "test_churn_ratio",
            ),
        )
        if cond
    ]
    diag["brittle_test_tax"] = {"stack_size": len(bt_sigs), "signals": bt_sigs, "threads": len(bt), "spend_usd": round(bt_spend, 2), "spend_share_pct": round(bt_pct, 2), "test_ratio": round(test_ratio, 3)}
    if len(bt_sigs) >= threshold:
        tfile_counts: Counter[str] = Counter(f for t in bt for f in t["test_files"])
        top_tf = tfile_counts.most_common(1)[0][0] if tfile_counts else "tests/"
        short_tf = Path(top_tf).name if top_tf != "tests/" else "tests/"
        cards.append(_make_repo_card(
            recipe="arch_friction", sub_intent="brittle_test_tax", scope="Architecture",
            thread_count=len(bt), contributing_thread_ids=[t["id"] for t in bt],
            title=f"Replace brittle mocks in {short_tf}",
            why=f"{len(bt)} threads over 7d spent ${bt_spend:.2f} ({bt_pct:.0f}% of spend) with {test_ratio * 100:.0f}% of edits churning in tests/.",
            prompt=f"Replace brittle mock/monkeypatch setup in `{top_tf}` with a shared in-memory fake/contract fixture so small `src/` edits stop breaking multiple test files.",
            expected_help="stop brittle mock failures from breaking unrelated test files on small source edits and cut fix-loop token spend",
            signals=bt_sigs,
            signal_reasons={"bug_rework_spend": f"${bt_spend:.2f} ({bt_pct:.0f}% of 7d spend)", "cross_thread_recurrence": f"{len(bt)} bug/rework test-churn threads", "test_churn_ratio": f"{test_ratio * 100:.0f}% test touches ({test_touches}/{tot_touches})"},
            share_pct=bt_pct, spend_usd=bt_spend, cta_label="Refactor fixture",
        ))

    _ = t_by_id
    return cards, diag


def reduce_repo_spend_recipes(
    sessions_7d: list[dict[str, Any]],
    *,
    workspace_root: str | Path | None = None,
    data_dir: str | Path | None = None,
    threshold_offsets: dict[str, int] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Reduce 7-day cross-thread spend & architecture friction into `workflow_toil` and `arch_friction` cards."""
    now = float(now_ts if now_ts is not None else time.time())
    cutoff_7d = now - _WINDOW_7D_SEC
    ws_root = Path(workspace_root).expanduser().resolve() if workspace_root else Path.cwd().resolve()
    offsets = threshold_offsets or {}
    cfg = default_categories_config()
    aliases_l = {k.lower(): v for k, v in (cfg.get("project_aliases") or {}).items()}

    norm_threads: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for sess in sessions_7d or ():
        nt = _normalize_thread(sess, ws_root=ws_root, cutoff_7d=cutoff_7d, cfg=cfg, aliases_l=aliases_l)
        if nt is not None and nt["id"] not in seen_ids:
            seen_ids.add(nt["id"])
            norm_threads.append(nt)

    total_spend = sum(t["spend_usd"] for t in norm_threads)
    total_in_tok = sum(t["in_tokens"] for t in norm_threads)
    wf_thresh = 3 + int(offsets.get("workflow_toil", 0))
    ar_thresh = 3 + int(offsets.get("arch_friction", 0))

    applied_cutoffs = get_repo_applied_cutoffs(data_dir=data_dir, now_ts=now)
    wf_cards, wf_diag = _eval_workflow_toil(
        norm_threads, total_spend=total_spend, total_in_tok=total_in_tok,
        ws_root=ws_root, threshold=wf_thresh, applied_cutoffs=applied_cutoffs,
    )
    ar_cards, ar_diag = _eval_arch_friction(norm_threads, total_spend=total_spend, ws_root=ws_root, data_dir=data_dir, now=now, threshold=ar_thresh)

    all_cards = sorted([*wf_cards, *ar_cards], key=lambda c: c["_rank"], reverse=True)
    ws_name = ws_root.name.strip()
    if ws_name:
        for c in all_cards:
            c.setdefault("project", ws_name)
            cur_prompt = str(c.get("prompt") or "")
            if cur_prompt and not cur_prompt.startswith("/") and f"Project: {ws_name}" not in cur_prompt:
                updated_prompt = f"{cur_prompt}\n- Project: {ws_name}"
                c["prompt"] = updated_prompt
                if c.get("copy_text") == cur_prompt:
                    c["copy_text"] = updated_prompt
    return {
        "recipes": {
            "workflow_toil": {
                "stack_size": max((d["stack_size"] for d in wf_diag.values()), default=0),
                "sub_intents": wf_diag,
            },
            "arch_friction": {
                "stack_size": max((d["stack_size"] for d in ar_diag.values()), default=0),
                "sub_intents": ar_diag,
            },
        },
        "sub_intents": {**wf_diag, **ar_diag},
        "cards": all_cards,
        "totals": {
            "threads_7d": len(norm_threads),
            "total_spend_usd": round(total_spend, 2),
            "total_input_tokens": total_in_tok,
        },
    }


__all__ = [
    "_CODE_EXTS",
    "_MONSTER_FILE_LINES",
    "_SPLIT_FILE_LINES",
    "_analyze_green_seam_split",
    "_distinct_modules",
    "_is_monster_file",
    "_resolve_local_file",
    "reduce_repo_spend_recipes",
]
