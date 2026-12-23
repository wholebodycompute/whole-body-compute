"""Mint-style Work-Outcome Spend Categories, Auto-Rules, 6 Cuttable Gauges & Rollups.

Single-pass pure-Python classifier and rollup engine (<0.2ms per row, zero extra
transcript disk reads) backed by atomic sidecar `categories.json`.
"""

from __future__ import annotations

import calendar
import datetime
import json
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_is_testing, wbc_path_env
from whole_body_compute.finops.headless_alerts import is_flagship_model

DEFAULT_MONTHLY_BUDGET_USD = 400.0
BUILTIN_CATEGORIES: tuple[dict[str, Any], ...] = (
    {"id": "new_features", "label": "New Features", "icon": "✨", "scope": "dev", "default_budget_usd": 180.0},
    {"id": "ops_gtm_admin", "label": "Ops / GTM / Admin", "icon": "📣", "scope": "dev", "default_budget_usd": 80.0},
    {"id": "bugs_hardening", "label": "Bugs & Hardening", "icon": "🛡️", "scope": "dev", "default_budget_usd": 90.0},
    {"id": "process_rework", "label": "Process Rework", "icon": "♻️", "scope": "dev", "default_budget_usd": 50.0},
)
DEFAULT_CATEGORY_BUDGETS_USD: dict[str, float] = {c["id"]: float(c["default_budget_usd"]) for c in BUILTIN_CATEGORIES}

_REWORK_KW = ("retry", "rework", "rollback", "revert", "abandoned", "duplicate", "snowball", "failed_retry")
_BUGS_KW = ("fix", "bug", "pytest", "ruff", "lint", "test", "audit", "hardening", "harden", "regression", "traceback", "crash", "secgate", "security", "debug", "qa", "triage", "error")
_OPS_KW = ("docs/", "site/", "marketing", "gtm", "release", "package", "packaging", "dmg", "onboard", "finops", "billing", "analytics", "posthog", "blog", "readme", "research", "admin", "ops", "launch", "competitor", "changelog", "plan", "reel")
_REDACTED_PROMPT_RE = re.compile(r"\[redacted[^\]]*\]", re.IGNORECASE)

SUB_INTENTS: tuple[str, ...] = (
    "release_packaging", "pr_ci_churn", "mirror_sync", "cold_start_recon",
    "god_file_hotspot", "shotgun_surgery", "brittle_test_tax",
)
_SUB_RELEASE_RE = re.compile(r"(?<![a-z0-9])(?:release|dmg|pypi|wheel|notarize|notarization|appcast|sparkle|changelog|wrangler|deploy|publish|export_open_core|build_pro_wheel|maintainer_releases|tag)(?![a-z0-9])|scripts/(?:release|export_open_core|build_pro_wheel)", re.IGNORECASE)
_SUB_PR_CI_RE = re.compile(r"(?<![a-z0-9])(?:gh\s+pr|pull\s+request|rebase|merge\s+conflict|ci\s+rerun|github\s+actions|workflow\s+run|lint\s+rerun|check\s+rerun|pre-push|ci\s+fail)(?![a-z0-9])|\.github/workflows/", re.IGNORECASE)
_SUB_MIRROR_KW_RE = re.compile(r"(?<![a-z0-9])(?:sync_audit|mirror\s*sync|parity\s*sync|site\s*(?:\+|&|and|to)\s*docs|docs\s*(?:\+|&|and|to)\s*site)(?![a-z0-9])", re.IGNORECASE)
_SUB_RECON_KW_RE = re.compile(r"(?<![a-z0-9])(?:recon|scout|explore|understand|read\s+through|architecture\s+overview|audit\s+codebase)(?![a-z0-9])", re.IGNORECASE)
_SUB_BRITTLE_TEST_RE = re.compile(r"(?<![a-z0-9])(?:mock|monkeypatch|fixture|flaky|brittle|pytest\s+churn|test\s+churn)(?![a-z0-9])", re.IGNORECASE)
_SUB_HOTSPOT_KW_RE = re.compile(r"(?<![a-z0-9])(?:god\s*file|hotspot|monster\s*file)(?![a-z0-9])", re.IGNORECASE)


def _compile_kw_regex(keywords: tuple[str, ...]) -> re.Pattern[str]:
    parts = [re.escape(k) if "/" in k else rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])" for k in keywords]
    return re.compile("|".join(parts))


_REWORK_RE = _compile_kw_regex(_REWORK_KW)
_BUGS_RE = _compile_kw_regex(_BUGS_KW)
_OPS_RE = _compile_kw_regex(_OPS_KW)
_NON_PROD_SLUGS = frozenset({"", "untagged", "dev", "local", "wbc-dev"})
_PILOT_HARNESSES = frozenset({"hermes", "hermes_agent", "openclaw", "goose", "cli_pilot"})
_RULE_MATCH_FIELDS = ("match_repo", "match_harness", "match_wbc_task", "match_title", "title_pattern")
_STORE_LOCK = threading.RLock()


def _utc_iso(ts: float | None = None) -> str:
    return datetime.datetime.fromtimestamp(time.time() if ts is None else ts, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slugify(raw: str, fallback: str = "custom") -> str:
    return re.sub(r"[^a-z0-9_]+", "_", str(raw or "").strip().lower()).strip("_") or fallback


def _f(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(0.0, num)


def resolve_categories_path(path: Path | str | None = None) -> Path:
    """Resolve sidecar `categories.json` path honoring `WBC_FINOPS_DIR` & test isolation."""
    if path is not None:
        p = Path(path).expanduser()
        return p / "categories.json" if p.is_dir() else p
    env_finops = wbc_path_env("WBC_FINOPS_DIR")
    if env_finops is not None:
        return env_finops / "categories.json"
    if wbc_is_testing(include_pytest=True):
        env_data = wbc_path_env("WBC_DATA_DIR")
        return (env_data or (Path(tempfile.gettempdir()) / f"wbc_test_finops_{os.getuid()}")) / "categories.json"
    return Path.home() / ".whole_body_compute" / "finops" / "categories.json"


def default_categories_config() -> dict[str, Any]:
    """Return a fresh copy of the default `categories.json` structure."""
    return {
        "version": 1, "monthly_budget_usd": DEFAULT_MONTHLY_BUDGET_USD,
        "category_budgets_usd": dict(DEFAULT_CATEGORY_BUDGETS_USD),
        "custom_categories": [], "overrides": {}, "rules": [], "project_aliases": {},
    }


def _normalize_config(raw: Any) -> dict[str, Any]:
    cfg = default_categories_config()
    if not isinstance(raw, dict):
        return cfg
    cfg["monthly_budget_usd"] = round(_f(raw.get("monthly_budget_usd", DEFAULT_MONTHLY_BUDGET_USD), DEFAULT_MONTHLY_BUDGET_USD), 2)
    if isinstance(raw.get("category_budgets_usd"), dict):
        for k, v in raw["category_budgets_usd"].items():
            if slug := _slugify(str(k), ""):
                cfg["category_budgets_usd"][slug] = round(_f(v), 2)
    seen = {c["id"] for c in BUILTIN_CATEGORIES}
    for item in raw.get("custom_categories") or []:
        if not isinstance(item, dict):
            continue
        cid = _slugify(str(item.get("id") or item.get("label") or ""), "")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        sc = str(item.get("scope") or "dev").strip().lower()
        ent: dict[str, Any] = {"id": cid, "label": str(item.get("label") or cid.replace("_", " ").title()).strip(), "icon": str(item.get("icon") or "🏷️").strip() or "🏷️", "scope": sc if sc in ("dev", "prod") else "dev"}
        if item.get("budget_usd") is not None:
            ent["budget_usd"] = round(_f(item["budget_usd"]), 2)
            cfg["category_budgets_usd"].setdefault(cid, ent["budget_usd"])
        cfg["custom_categories"].append(ent)
    if isinstance(raw.get("overrides"), dict):
        for k, ov in raw["overrides"].items():
            if str(k or "").strip() and isinstance(ov, dict) and (cat := _slugify(str(ov.get("category") or ""), "")):
                ent = {"category": cat, "updated_at": str(ov.get("updated_at") or _utc_iso())}
                if ov.get("project"):
                    ent["project"] = str(ov["project"]).strip()
                cfg["overrides"][str(k).strip()] = ent
    for idx, r in enumerate(raw.get("rules") or []):
        if isinstance(r, dict) and (cat := _slugify(str(r.get("category") or ""), "")):
            ro = {"id": str(r.get("id") or f"rule_{idx + 1}").strip(), "category": cat, **{mf: str(r[mf]).strip() for mf in _RULE_MATCH_FIELDS if str(r.get(mf) or "").strip()}}
            if any(mf in ro for mf in _RULE_MATCH_FIELDS):
                if r.get("project"):
                    ro["project"] = str(r["project"]).strip()
                cfg["rules"].append(ro)
    if isinstance(raw.get("project_aliases"), dict):
        cfg["project_aliases"] = {str(k).strip(): str(v).strip() for k, v in raw["project_aliases"].items() if str(k or "").strip() and str(v or "").strip()}
    return cfg


def load_categories_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load and normalize `categories.json`, returning defaults if absent."""
    resolved = resolve_categories_path(path)
    if not resolved.is_file():
        return default_categories_config()
    try:
        return _normalize_config(json.loads(resolved.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return default_categories_config()


def save_categories_config(cfg: dict[str, Any], path: Path | str | None = None) -> dict[str, Any]:
    """Validate and atomically persist `categories.json` via temp file + `os.replace`."""
    resolved = resolve_categories_path(path)
    normalized = _normalize_config(cfg)
    with _STORE_LOCK:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved.with_name(f".{resolved.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(normalized, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, resolved)
    return normalized


def get_categories_taxonomy(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return ordered built-in + custom category definitions with active budgets."""
    c = _normalize_config(cfg) if cfg is not None else default_categories_config()
    budgets = c.get("category_budgets_usd") or {}
    return [
        {"id": str(i["id"]), "label": str(i["label"]), "icon": str(i.get("icon") or "🏷️"), "scope": str(i.get("scope") or "dev"), "budget_usd": round(_f(budgets.get(i["id"], i.get("default_budget_usd", 0.0))), 2), "builtin": i["id"] in DEFAULT_CATEGORY_BUDGETS_USD}
        for i in (*BUILTIN_CATEGORIES, *(c.get("custom_categories") or []))
    ]


def set_override(
    conv_id: str, category: str, *, project: str | None = None, create_rule: bool = False,
    match_repo: str | None = None, match_title: str | None = None, match_harness: str | None = None,
    match_wbc_task: str | None = None, path: Path | str | None = None,
) -> dict[str, Any]:
    """Set a single-row category override and optionally prepend an auto-rule."""
    with _STORE_LOCK:
        cfg = load_categories_config(path)
        cid, cat = str(conv_id or "").strip(), _slugify(category, "new_features")
        if cid:
            ov: dict[str, Any] = {"category": cat, "updated_at": _utc_iso()}
            if project and str(project).strip():
                ov["project"] = str(project).strip()
            cfg["overrides"][cid] = ov
        if create_rule:
            nr: dict[str, Any] = {"id": f"rule_{int(time.time() * 1000) % 10_000_000}_{len(cfg['rules']) + 1}", "category": cat}
            for k, v in (("match_repo", match_repo), ("match_title", match_title), ("match_harness", match_harness), ("match_wbc_task", match_wbc_task)):
                if v and str(v).strip():
                    nr[k] = str(v).strip()
            if len(nr) > 2:
                if project and str(project).strip():
                    nr["project"] = str(project).strip()
                cfg["rules"].insert(0, nr)
        return save_categories_config(cfg, path=path)


def remove_override(conv_id: str, *, path: Path | str | None = None) -> dict[str, Any]:
    """Remove a single-row override by `conv_id`."""
    with _STORE_LOCK:
        cfg = load_categories_config(path)
        cfg["overrides"].pop(str(conv_id or "").strip(), None)
        return save_categories_config(cfg, path=path)


def remove_rule(rule_id: str, *, path: Path | str | None = None) -> dict[str, Any]:
    """Remove an auto-rule by `rule_id`."""
    with _STORE_LOCK:
        cfg = load_categories_config(path)
        cfg["rules"] = [r for r in cfg["rules"] if str(r.get("id") or "") != str(rule_id or "").strip()]
        return save_categories_config(cfg, path=path)


def upsert_custom_category(
    cat_id: str, label: str, *, scope: str = "dev", budget_usd: float | None = None, icon: str = "🏷️", path: Path | str | None = None,
) -> dict[str, Any]:
    """Create or update a user custom category and optional monthly budget."""
    with _STORE_LOCK:
        cfg = load_categories_config(path)
        slug = _slugify(cat_id or label, "custom_tag")
        entry: dict[str, Any] = {"id": slug, "label": str(label or slug).strip(), "icon": str(icon or "🏷️").strip(), "scope": scope if scope in ("dev", "prod") else "dev"}
        if budget_usd is not None:
            entry["budget_usd"] = round(_f(budget_usd), 2)
            cfg["category_budgets_usd"][slug] = entry["budget_usd"]
        if slug not in DEFAULT_CATEGORY_BUDGETS_USD:
            cfg["custom_categories"] = [c for c in cfg["custom_categories"] if c.get("id") != slug] + [entry]
        return save_categories_config(cfg, path=path)


def set_budgets(*, monthly_budget_usd: float | None = None, category_budgets_usd: dict[str, float] | None = None, path: Path | str | None = None) -> dict[str, Any]:
    """Update overall monthly compute budget and/or per-category budgets."""
    with _STORE_LOCK:
        cfg = load_categories_config(path)
        if monthly_budget_usd is not None:
            cfg["monthly_budget_usd"] = round(_f(monthly_budget_usd), 2)
        if isinstance(category_budgets_usd, dict):
            for k, v in category_budgets_usd.items():
                if slug := _slugify(str(k), ""):
                    cfg["category_budgets_usd"][slug] = round(_f(v), 2)
        return save_categories_config(cfg, path=path)


def set_project_alias(raw_name: str, project: str, *, path: Path | str | None = None) -> dict[str, Any]:
    """Map a raw repo name or `client_slug` to a unified project label."""
    with _STORE_LOCK:
        cfg = load_categories_config(path)
        k, v = str(raw_name or "").strip(), str(project or "").strip()
        if k and v:
            cfg["project_aliases"][k] = v
        return save_categories_config(cfg, path=path)


def _extract_raw_repo(row: dict[str, Any]) -> str:
    for key in ("repo", "repo_name", "workspace", "client_slug"):
        val = str(row.get(key) or "").strip()
        if val and val.lower() != "untagged":
            return Path(val).name or val
    m = re.search(r"/([A-Za-z0-9_.-]+)/(?:src|tests|app|packages)/", str(row.get("first_prompt") or ""))
    return m.group(1) if m else (str(row.get("harness") or "workspace").strip() or "workspace")


def classify_ledger_row(
    row: dict[str, Any], cfg: dict[str, Any], *, valid_categories: set[str] | None = None, aliases_lower: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Classify a single thread/proxy/edge row via 3-tier precedence (<0.2ms)."""
    al_map = aliases_lower if aliases_lower is not None else {k.lower(): v for k, v in (cfg.get("project_aliases") or {}).items()}
    valid = valid_categories if valid_categories is not None else (set(DEFAULT_CATEGORY_BUDGETS_USD) | {c["id"] for c in (cfg.get("custom_categories") or [])})
    conv_id, raw_repo = str(row.get("conv_id") or row.get("id") or "").strip(), _extract_raw_repo(row)
    project = al_map.get(raw_repo.lower()) or al_map.get((Path(raw_repo).name or raw_repo).lower()) or raw_repo

    ov = (cfg.get("overrides") or {}).get(conv_id) if conv_id else None
    if isinstance(ov, dict) and ov.get("category") in valid:
        return str(ov["category"]), "override", str(ov.get("project") or project).strip() or project

    harness_l, repo_l, proj_l = str(row.get("harness") or "").strip().lower(), raw_repo.lower(), project.lower()
    task_l = " ".join(str(row.get(k) or "") for k in ("workflow_slug", "wbc_task", "client_slug", "top_offender_tool", "top_tool")).lower()
    title_l = " ".join(str(row.get(k) or "") for k in ("title", "first_prompt", "workflow_slug", "client_slug")).lower()
    hay = {"match_repo": f"{repo_l} {proj_l}", "match_harness": harness_l, "match_wbc_task": task_l, "match_title": title_l, "title_pattern": title_l}
    for rule in cfg.get("rules") or ():
        cat = str(rule.get("category") or "")
        if cat in valid and all(str(rule.get(f) or "").strip().lower() in hay[f] for f in _RULE_MATCH_FIELDS if str(rule.get(f) or "").strip()):
            return cat, "rule", str(rule.get("project") or project).strip() or project

    tot_tok = max(0, int(row.get("actual_cumulative_input_tokens") or row.get("input_tokens") or 0)) + max(0, int(row.get("output_tokens") or 0))
    w_tok = max(0, int(row.get("wasted_bloat_tokens") or row.get("wasted_tokens") or 0))
    waste_pct = (w_tok / tot_tok) * 100.0 if tot_tok > 0 else 0.0
    clean_title_l = _REDACTED_PROMPT_RE.sub(" ", title_l)
    rework_hay = f"{clean_title_l} {str(row.get('bloat_trigger') or '').lower()} {task_l}"
    if waste_pct >= 45.0 or bool(row.get("zero_yield_run")) or int(row.get("retry_count") or 0) >= 2 or bool(_REWORK_RE.search(rework_hay)):
        return "process_rework", "auto", project
    if _BUGS_RE.search(f"{clean_title_l} {task_l}"):
        return "bugs_hardening", "auto", project
    if harness_l == "claude_desktop" or _OPS_RE.search(f"{repo_l} {clean_title_l} {task_l}"):
        return "ops_gtm_admin", "auto", project
    return "new_features", "auto", project


def classify_sub_intent(row: dict[str, Any], category: str | None = None) -> str:
    """Classify a fine-grained sub-intent tag in <0.2ms from precompiled regexes and structural fields."""
    raw_txt = " ".join(
        str(row.get(k) or "")
        for k in ("title", "name", "first_prompt", "workflow_slug", "wbc_task", "client_slug", "top_offender_tool", "top_tool", "bloat_trigger")
    )
    hay = _REDACTED_PROMPT_RE.sub(" ", raw_txt).lower()
    raw_files = row.get("edited_files") or row.get("files_touched")
    if not raw_files and isinstance(row.get("edits"), dict):
        raw_files = list(row["edits"].keys())
    files = [str(f).replace("\\", "/").lstrip("./").strip() for f in (raw_files or ()) if str(f).strip()]
    files_l = [f.lower() for f in files]

    if _SUB_RELEASE_RE.search(hay) or any(("build_pro_wheel" in f or "export_open_core" in f or "maintainer_releases" in f or "appcast" in f or "changelog" in f or f.endswith(".dmg")) for f in files_l):
        return "release_packaging"
    if _SUB_PR_CI_RE.search(hay) or any(".github/workflows/" in f for f in files_l):
        return "pr_ci_churn"

    has_site = any(f.startswith("site/") or "/site/" in f for f in files_l)
    has_docs = any(f.startswith("docs/") or "/docs/" in f for f in files_l)
    has_readme = any(f == "readme.md" or f.endswith("/readme.md") for f in files_l)
    has_cli = any("/cli/" in f or f.startswith("cli/") for f in files_l) or "cli flag" in hay or "cli " in hay
    if _SUB_MIRROR_KW_RE.search(hay) or (has_site and has_docs) or (has_cli and (has_docs or has_readme)):
        return "mirror_sync"

    eff_cat = str(category or row.get("category") or "").strip()
    is_bug_rework = eff_cat in ("bugs_hardening", "process_rework")
    retries = max(int(row.get("retry_count") or 0), int(row.get("fix_loop_fail_streak") or 0), int(row.get("qa_fail_count") or 0))
    test_files = [f for f in files_l if f.startswith(("tests/", "test_")) or "/tests/" in f or f.endswith("_test.py") or "/test_" in f]
    if (is_bug_rework or retries >= 1) and ((len(test_files) >= 2 and files_l and (len(test_files) / len(files_l)) > 0.70 and (len(files_l) - len(test_files)) <= 1) or (_SUB_BRITTLE_TEST_RE.search(hay) and retries >= 1)):
        return "brittle_test_tax"

    monster_file = str(row.get("monster_read_file") or row.get("monster_file") or "").strip()
    if is_bug_rework and (monster_file or row.get("is_god_file") or row.get("hotspot_file") or _SUB_HOTSPOT_KW_RE.search(hay)) and (len(files_l) >= 1 or bool(row.get("hotspot_file"))):
        return "god_file_hotspot"

    in_tok = max(0, int(row.get("actual_cumulative_input_tokens") or row.get("input_tokens") or row.get("live_context_tokens") or 0))
    out_tok = max(0, int(row.get("output_tokens") or 0))
    bloat_trig = str(row.get("bloat_trigger") or "").lower()
    high_early_in = bool(monster_file) or ("bloat_read" in bloat_trig or "unbounded_read" in bloat_trig or "monster_read" in bloat_trig) or (in_tok >= 80_000 and (out_tok == 0 or (in_tok / max(1, out_tok)) >= 15.0))
    if high_early_in and len(files_l) <= 2 and (len(files_l) == 0 or bool(monster_file) or "read" in bloat_trig or bool(_SUB_RECON_KW_RE.search(hay))):
        return "cold_start_recon"

    if len(files_l) >= 3 and (is_bug_rework or retries >= 1 or (0 < out_tok <= 1500)):
        pkgs = set()
        for f in files_l:
            parts = [p for p in f.split("/") if p]
            if parts:
                pkgs.add(parts[2] if (parts[0] == "src" and len(parts) >= 3) else parts[0])
        if len(pkgs) >= 2:
            return "shotgun_surgery"
    return ""


def _parse_ts(val: Any, fallback_ts: float) -> float:
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    s = str(val or "").strip()
    if not s:
        return fallback_ts
    try:
        return float(s)
    except ValueError:
        pass
    try:
        dt = datetime.datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
        return (dt if dt.tzinfo else dt.replace(tzinfo=datetime.timezone.utc)).timestamp()
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.datetime.strptime(s, fmt).timestamp()
            except ValueError:
                continue
    return fallback_ts


def _is_overkill_model(model_name: str | None) -> bool:
    m = str(model_name or "").strip().lower()
    return bool(m) and (is_flagship_model(m) or ("gpt-4o" in m and "mini" not in m) or m.endswith("-pro") or "-pro-" in m)


def _resolve_thread_pool(th: dict[str, Any], by_agent: dict[str, dict[str, Any]]) -> str:
    h_key = str(th.get("harness") or "antigravity").lower()
    return str((by_agent.get(h_key) or {}).get("quota_pool") or "").strip().lower() or {"antigravity": "google", "claude_code": "anthropic", "claude_desktop": "anthropic", "codex": "openai"}.get(h_key, h_key)


def _plan_pool(plan: dict[str, Any]) -> str:
    if raw_pool := str(plan.get("quota_pool") or plan.get("plan_pool_id") or "").strip().lower():
        return raw_pool
    prov = str(plan.get("provider") or "other").strip().lower()
    harnesses = [str(h).strip().lower() for h in (plan.get("harnesses") or []) if str(h).strip()]
    if harnesses and all(h.replace("-", "_").replace(" ", "_") in _PILOT_HARNESSES for h in harnesses):
        return "google_ultra_external_pilot"
    return prov if prov and prov != "other" else str(plan.get("id") or "other").lower()


def _proxy_tokens(pr: dict[str, Any]) -> int:
    return sum(max(0, int(pr.get(k, 0) or 0)) for k in ("uncached_input_tokens", "cache_write_tokens", "cache_read_tokens", "output_tokens"))


def _stamp(row: dict[str, Any], cat: str, meta: dict[str, Any], src: str, scope: str, proj: str, billed: float, cut: float, *, sub_intent: str = "") -> None:
    row.update({"category": cat, "category_label": meta["label"], "category_source": src, "scope": "prod" if meta.get("scope") == "prod" else scope, "project": proj, "pro_rated_billed_usd": round(billed, 4), "cuttable_usd": round(cut, 4), "clean_usd": round(max(0.0, billed - cut), 4), "sub_intent": sub_intent})


def _enrich_and_allocate(
    *, threads: list[dict[str, Any]], proxy_rows: list[dict[str, Any]], net_api_buckets: list[dict[str, Any]],
    desktop_data: dict[str, Any], subscriptions: list[dict[str, Any]], by_agent: dict[str, dict[str, Any]],
    window_days: int, cfg: dict[str, Any], cat_meta: dict[str, dict[str, Any]],
) -> tuple[float, dict[str, float], dict[str, float]]:
    valid_cats, aliases_l = set(cat_meta), {k.lower(): v for k, v in (cfg.get("project_aliases") or {}).items()}
    scale = min(1.0, max(1.0, float(window_days)) / 30.0)
    pool_budget: dict[str, float] = {}
    for sub in subscriptions:
        if sub.get("active", True):
            pid = _plan_pool(sub)
            pool_budget[pid] = pool_budget.get(pid, 0.0) + _f(sub.get("monthly_usd")) * scale

    pool_eq: dict[str, float] = {}
    pool_cnt: dict[str, int] = {}
    th_meta: list[tuple[str, bool, float]] = []
    for th in threads:
        h_key = str(th.get("harness") or "antigravity").lower()
        pid = _resolve_thread_pool(th, by_agent)
        is_cov = bool((by_agent.get(h_key) or {}).get("covered_by_sub")) or (pid in pool_budget)
        eq_u = _f(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd"))
        th_meta.append((pid, is_cov, eq_u))
        if is_cov and pid in pool_budget:
            pool_eq[pid], pool_cnt[pid] = pool_eq.get(pid, 0.0) + eq_u, pool_cnt.get(pid, 0) + 1

    desk_eq = _f(desktop_data.get("api_equiv_usd")) if int(desktop_data.get("events", 0) or 0) > 0 else 0.0
    if desk_eq > 0 and (by_agent.get("claude_desktop") or {}).get("covered_by_sub") and "anthropic" in pool_budget:
        pool_eq["anthropic"], pool_cnt["anthropic"] = pool_eq.get("anthropic", 0.0) + desk_eq, pool_cnt.get("anthropic", 0) + 1

    for idx, th in enumerate(threads):
        pid, is_cov, eq_u = th_meta[idx]
        if is_cov and pid in pool_budget:
            billed = pool_budget[pid] * (eq_u / pool_eq[pid]) if pool_eq.get(pid, 0.0) > 0.0 else pool_budget[pid] / max(1, pool_cnt.get(pid, 1))
        else:
            billed = 0.0 if is_cov else eq_u
        cat, src, proj = classify_ledger_row(th, cfg, valid_categories=valid_cats, aliases_lower=aliases_l)
        tot_tok = max(0, int(th.get("actual_cumulative_input_tokens") or 0)) + max(0, int(th.get("output_tokens") or 0))
        w_ratio = min(1.0, max(0.0, int(th.get("wasted_bloat_tokens") or 0) / tot_tok)) if tot_tok > 0 else 0.0
        _stamp(th, cat, cat_meta[cat], src, "prod" if th.get("scope") == "prod" else "dev", proj, billed, billed * w_ratio, sub_intent=classify_sub_intent(th, cat))

    for idx, pr in enumerate(proxy_rows):
        c_slug, wf = str(pr.get("client_slug") or "untagged").strip(), str(pr.get("workflow_slug") or "default").strip()
        rv = {"conv_id": pr.get("conv_id") or f"proxy:{pr.get('id', idx)}", "harness": "body_proxy", "client_slug": c_slug, "workflow_slug": wf, "title": f"{c_slug} {wf}"}
        cat, src, proj = classify_ledger_row(rv, cfg, valid_categories=valid_cats, aliases_lower=aliases_l)
        _stamp(pr, cat, cat_meta[cat], src, "prod" if c_slug.lower() not in _NON_PROD_SLUGS else "dev", proj, _f(pr.get("actual_usd")), 0.0, sub_intent=classify_sub_intent(rv, cat))

    for idx, nb in enumerate(net_api_buckets):
        c_slug = str(nb.get("client_slug") or "").strip()
        rv = {"conv_id": nb.get("conv_id") or f"api:{nb.get('provider', 'api')}:{nb.get('model', 'm')}:{nb.get('bucket_key', idx)}", "harness": str(nb.get("provider") or "provider_api"), "client_slug": c_slug, "workflow_slug": str(nb.get("workflow_slug") or ""), "title": f"{nb.get('provider', '')} {nb.get('model', '')} {c_slug}".strip()}
        cat, src, proj = classify_ledger_row(rv, cfg, valid_categories=valid_cats, aliases_lower=aliases_l)
        _stamp(nb, cat, cat_meta[cat], src, str(nb.get("scope") or ("prod" if c_slug and c_slug.lower() not in _NON_PROD_SLUGS else "dev")), proj, _f(nb.get("net_usd")), 0.0, sub_intent=classify_sub_intent(rv, cat))

    return sum(amt for pid, amt in pool_budget.items() if pool_cnt.get(pid, 0) == 0 and amt > 0.0), pool_eq, pool_budget


def _build_by_category(
    *, threads: list[dict[str, Any]], proxy_rows: list[dict[str, Any]], net_api_buckets: list[dict[str, Any]],
    desktop_data: dict[str, Any], local_offload: dict[str, Any], by_agent: dict[str, dict[str, Any]],
    unalloc_sub: float, pool_budget: dict[str, float], pool_eq: dict[str, float], cfg: dict[str, Any], cat_meta: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    budgets = cfg.get("category_budgets_usd") or {}
    aggs = {
        cid: {"category": cid, "label": m["label"], "icon": m["icon"], "scope": m["scope"], "pro_rated_billed_usd": 0.0, "clean_usd": 0.0, "cuttable_usd": 0.0, "api_equiv_usd": 0.0, "budget_usd": round(_f(budgets.get(cid, m.get("budget_usd", 0.0))), 2), "threads": 0, "tokens": 0, "wasted_tokens": 0, "local_tokens": 0, "subcategories": {}}
        for cid, m in cat_meta.items()
    }
    for th in threads:
        b = aggs[th["category"]]
        b["pro_rated_billed_usd"] += float(th["pro_rated_billed_usd"])
        b["clean_usd"] += float(th["clean_usd"])
        b["cuttable_usd"] += float(th["cuttable_usd"])
        b["api_equiv_usd"] += _f(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd"))
        b["threads"] += 1
        b["tokens"] += max(0, int(th.get("actual_cumulative_input_tokens") or 0)) + max(0, int(th.get("output_tokens") or 0))
        b["wasted_tokens"] += max(0, int(th.get("wasted_bloat_tokens") or 0))
        b["local_tokens"] += max(0, int(th.get("bicameral_local_offload_tokens") or 0))
    for pr in proxy_rows:
        b, billed, eq = aggs[pr["category"]], float(pr["pro_rated_billed_usd"]), _f(pr.get("baseline_usd"))
        b["pro_rated_billed_usd"], b["clean_usd"], b["api_equiv_usd"], b["threads"], b["tokens"] = b["pro_rated_billed_usd"] + billed, b["clean_usd"] + billed, b["api_equiv_usd"] + eq, b["threads"] + 1, b["tokens"] + _proxy_tokens(pr)
        if pr.get("scope") == "prod":
            slug = str(pr.get("workflow_slug") or pr.get("client_slug") or "prod").strip()
            sc = b["subcategories"].setdefault(slug, {"slug": slug, "billed_usd": 0.0, "api_equiv_usd": 0.0, "calls": 0})
            sc["billed_usd"], sc["api_equiv_usd"], sc["calls"] = sc["billed_usd"] + billed, sc["api_equiv_usd"] + eq, sc["calls"] + 1
    for nb in net_api_buckets:
        b, billed = aggs[nb["category"]], float(nb["pro_rated_billed_usd"])
        b["pro_rated_billed_usd"], b["clean_usd"], b["api_equiv_usd"], b["threads"], b["tokens"] = b["pro_rated_billed_usd"] + billed, b["clean_usd"] + billed, b["api_equiv_usd"] + billed, b["threads"] + 1, b["tokens"] + max(0, int(nb.get("net_tokens", 0) or 0))
    if int(desktop_data.get("events", 0) or 0) > 0:
        d_eq, desk_cov = _f(desktop_data.get("api_equiv_usd")), bool((by_agent.get("claude_desktop") or {}).get("covered_by_sub"))
        d_billed = pool_budget["anthropic"] * (d_eq / pool_eq["anthropic"]) if desk_cov and "anthropic" in pool_budget and pool_eq.get("anthropic", 0.0) > 0 else (0.0 if desk_cov else d_eq)
        d_cat, _, _ = classify_ledger_row({"conv_id": "claude_desktop", "harness": "claude_desktop"}, cfg, valid_categories=set(cat_meta))
        b = aggs[d_cat]
        b["pro_rated_billed_usd"], b["clean_usd"], b["api_equiv_usd"] = b["pro_rated_billed_usd"] + d_billed, b["clean_usd"] + d_billed, b["api_equiv_usd"] + d_eq
        b["threads"] += max(1, int(desktop_data.get("threads", 0) or 0))
        b["tokens"] += int(desktop_data.get("input_tokens", 0) or 0) + int(desktop_data.get("output_tokens", 0) or 0)
    if unalloc_sub > 0.0:
        aggs["ops_gtm_admin"]["pro_rated_billed_usd"] += unalloc_sub
        aggs["ops_gtm_admin"]["cuttable_usd"] += unalloc_sub
    if int(local_offload.get("tokens", 0) or 0) > 0:
        aggs["new_features"]["local_tokens"] += int(local_offload["tokens"])
        aggs["new_features"]["api_equiv_usd"] += _f(local_offload.get("api_equiv_usd"))

    tot_b, tot_e, tot_t = sum(a["pro_rated_billed_usd"] for a in aggs.values()), sum(a["api_equiv_usd"] for a in aggs.values()), sum(a["tokens"] + a["local_tokens"] for a in aggs.values())
    w_key = "pro_rated_billed_usd" if tot_b > 0.0 else ("api_equiv_usd" if tot_e > 0.0 else "tokens")
    w_den = tot_b if tot_b > 0.0 else (tot_e if tot_e > 0.0 else float(tot_t))
    out = []
    for a in aggs.values():
        billed = round(a["pro_rated_billed_usd"], 2)
        cut = round(min(billed, a["cuttable_usd"]), 2)
        bud, tok, wt, lt = float(a["budget_usd"]), int(a["tokens"]), int(a["wasted_tokens"]), int(a["local_tokens"])
        wv = float(tok + lt) if w_key == "tokens" else float(a[w_key])
        out.append({
            "category": a["category"], "label": a["label"], "icon": a["icon"], "scope": a["scope"],
            "pro_rated_billed_usd": billed, "clean_usd": round(max(0.0, billed - cut), 2), "cuttable_usd": cut,
            "api_equiv_usd": round(a["api_equiv_usd"], 2), "budget_usd": bud, "budget_pct": round((billed / bud) * 100.0, 1) if bud > 0 else 0.0,
            "over_budget": bool(bud > 0.0 and billed > bud), "share_pct": round((wv / w_den) * 100.0, 1) if w_den > 0.0 else 0.0,
            "threads": int(a["threads"]), "tokens": tok, "wasted_tokens": wt, "waste_pct": round((wt / tok) * 100.0, 1) if tok > 0 else 0.0,
            "local_offload_pct": round((lt / (tok + lt)) * 100.0, 1) if (tok + lt) > 0 else 0.0,
            "subcategories": sorted([{"slug": s["slug"], "billed_usd": round(s["billed_usd"], 2), "api_equiv_usd": round(s["api_equiv_usd"], 2), "calls": int(s["calls"])} for s in a["subcategories"].values()], key=lambda x: x["billed_usd"], reverse=True),
        })
    if w_den > 0.0 and out and (rem := round(100.0 - sum(r["share_pct"] for r in out), 1)) != 0.0:
        top = max(out, key=lambda r: r["share_pct"])
        top["share_pct"] = round(max(0.0, top["share_pct"] + rem), 1)
    return out


def _build_subscription_roi(
    *, threads: list[dict[str, Any]], proxy_rows: list[dict[str, Any]], net_api_buckets: list[dict[str, Any]],
    desktop_data: dict[str, Any], local_offload: dict[str, Any], subscriptions: list[dict[str, Any]],
    by_agent: dict[str, dict[str, Any]], window_days: int, sessions_30d_by_plan: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    cards, scale = [], min(1.0, max(1.0, float(window_days)) / 30.0)
    for sub in (s for s in subscriptions if s.get("active", True)):
        pid, sub_h, monthly = _plan_pool(sub), {str(h).strip().lower() for h in (sub.get("harnesses") or []) if str(h).strip()}, round(_f(sub.get("monthly_usd")), 2)
        extracted, sessions = 0.0, 0
        for th in threads:
            hk = str(th.get("harness") or "antigravity").lower()
            if (hk in sub_h or (pid and pid != "other" and _resolve_thread_pool(th, by_agent) == pid)) and not (hk.replace("-", "_").replace(" ", "_") in _PILOT_HARNESSES and pid == "google"):
                sessions += 1
                extracted += _f(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd"))
        if ("claude_desktop" in sub_h or pid == "anthropic") and int(desktop_data.get("events", 0) or 0) > 0:
            sessions += max(1, int(desktop_data.get("threads", 0) or 0))
            extracted += _f(desktop_data.get("api_equiv_usd"))
        roi = round(extracted / (monthly * scale), 2) if monthly * scale > 0.0 else 0.0
        naive_zombie = sessions <= 3 or roi < 0.2
        if window_days <= 3:
            plan_key = str(sub.get("id") or pid)
            s30 = None if sessions_30d_by_plan is None else sessions_30d_by_plan.get(plan_key, sessions_30d_by_plan.get(pid))
            if s30 is not None and int(s30) <= 3:
                verdict = "zombie"
            elif naive_zombie:
                verdict = "underused" if roi < 1.0 else "healthy"
            else:
                verdict = "underused" if roi < 1.0 else ("high_roi" if roi >= 3.0 else "healthy")
        else:
            verdict = "zombie" if naive_zombie else ("underused" if roi < 1.0 else ("high_roi" if roi >= 3.0 else "healthy"))
        cards.append({"id": str(sub.get("id") or pid), "name": str(sub.get("name") or sub.get("id") or "Subscription"), "kind": "subscription", "provider": str(sub.get("provider") or pid), "monthly_cost_usd": monthly, "api_equiv_extracted_usd": round(extracted, 2), "roi_mult": roi, "sessions_30d": sessions, "effective_cost_per_session_usd": round(monthly / sessions, 2) if sessions > 0 else monthly, "verdict": verdict})

    metered: dict[str, dict[str, Any]] = {
        ag_k: {"id": f"metered_{ag_k}", "name": f"{ag.get('label') or ag_k} (Metered)", "kind": "metered", "provider": str(ag.get("quota_pool") or ag_k), "monthly_cost_usd": _f(ag.get("actual_billed_usd")), "api_equiv_extracted_usd": _f(ag.get("api_equiv_usd")), "sessions_30d": int(ag.get("threads", 0) or 0)}
        for ag_k, ag in by_agent.items()
        if ag_k not in ("local_metal", "body_proxy", "provider_api") and not ag.get("covered_by_sub") and _f(ag.get("actual_billed_usd")) > 0.0
    }
    if proxy_rows:
        metered["body_proxy"] = {"id": "metered_body_proxy", "name": "body proxy Gateway (Metered)", "kind": "metered", "provider": "proxy", "monthly_cost_usd": sum(_f(r.get("actual_usd")) for r in proxy_rows), "api_equiv_extracted_usd": sum(_f(r.get("baseline_usd")) for r in proxy_rows), "sessions_30d": len(proxy_rows)}
    for nb in net_api_buckets:
        prov, usd = str(nb.get("provider") or "api").lower(), _f(nb.get("net_usd"))
        ent = metered.setdefault(f"api_{prov}", {"id": f"metered_api_{prov}", "name": f"{prov.title()} Direct API", "kind": "metered", "provider": prov, "monthly_cost_usd": 0.0, "api_equiv_extracted_usd": 0.0, "sessions_30d": 0})
        ent["monthly_cost_usd"], ent["api_equiv_extracted_usd"], ent["sessions_30d"] = ent["monthly_cost_usd"] + usd, ent["api_equiv_extracted_usd"] + usd, ent["sessions_30d"] + 1
    for mc in metered.values():
        cost, eq, sess = round(mc["monthly_cost_usd"], 2), round(mc["api_equiv_extracted_usd"], 2), int(mc["sessions_30d"])
        cards.append({**mc, "monthly_cost_usd": cost, "api_equiv_extracted_usd": eq, "roi_mult": round(eq / cost, 2) if cost > 0.0 else 1.0, "effective_cost_per_session_usd": round(cost / sess, 2) if sess > 0 else cost, "verdict": "metered_spillover"})

    loc_eq, loc_ev = round(_f(local_offload.get("api_equiv_usd")), 2), int(local_offload.get("events", 0) or 0)
    cards.append({"id": "local_metal", "name": "Local Metal (MLX / Ollama / :8080)", "kind": "local_metal", "provider": "apple_silicon", "monthly_cost_usd": 0.0, "api_equiv_extracted_usd": loc_eq, "roi_mult": round(loc_eq, 2) if loc_eq > 0 else 0.0, "sessions_30d": loc_ev, "effective_cost_per_session_usd": 0.0, "verdict": "high_roi" if (loc_ev > 0 or loc_eq > 0.0) else "healthy"})
    return cards


def _build_cuttable_gauges_and_fixes(
    *, threads: list[dict[str, Any]], proxy_rows: list[dict[str, Any]], subscription_roi: list[dict[str, Any]], failed_retry_sessions: int,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    tot_tok = shell_tok = quad_tok = read_tok = overkill_s = rework_s = uncached_m = tot_lg = cached_lg = 0
    shell_u = quad_u = read_u = overkill_u = rework_u = uncached_u = 0.0
    for th in threads:
        t_tok = max(0, int(th.get("actual_cumulative_input_tokens") or 0)) + max(0, int(th.get("output_tokens") or 0))
        out_tok, w_tok = max(0, int(th.get("output_tokens") or 0)), max(0, int(th.get("wasted_bloat_tokens") or 0))
        q_tok = min(w_tok, max(0, int(th.get("quadratic_post_saturation_tokens") or 0)))
        sh_tok, rd_tok = max(0, int(th.get("shell_dump_bloat_tokens") or 0)), max(0, int(th.get("monster_read_bloat_tokens") or 0))
        if (sh_tok + rd_tok) == 0 and w_tok > q_tok:
            sh_tok = max(0, int(th.get("unfiltered_tool_bloat_tokens") or (w_tok - q_tok)))
        basis = float(th.get("pro_rated_billed_usd") or 0.0) or _f(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd"))
        rate = (basis / t_tok) if t_tok > 0 else 0.0
        tot_tok, shell_tok, quad_tok, read_tok = tot_tok + t_tok, shell_tok + sh_tok, quad_tok + q_tok, read_tok + rd_tok
        shell_u, quad_u, read_u = shell_u + sh_tok * rate, quad_u + q_tok * rate, read_u + rd_tok * rate
        if _is_overkill_model(th.get("primary_model")) and (out_tok <= 600 or int(th.get("planner_turns") or 0) <= 4):
            overkill_s, overkill_u = overkill_s + 1, overkill_u + basis * 0.75
        if th.get("category") == "process_rework" or th.get("zero_yield_run"):
            rework_s, rework_u = rework_s + 1, rework_u + basis * 0.65

    for pr in proxy_rows:
        u_in, c_rd, act_u = max(0, int(pr.get("uncached_input_tokens", 0) or 0)), max(0, int(pr.get("cache_read_tokens", 0) or 0)), _f(pr.get("actual_usd"))
        if (u_in + c_rd) > 1024:
            tot_lg += 1
            if c_rd == 0:
                uncached_m, uncached_u = uncached_m + 1, uncached_u + act_u * 0.60
            else:
                cached_lg += 1
        if _is_overkill_model(pr.get("routed_model") or pr.get("requested_model")) and int(pr.get("output_tokens", 0) or 0) <= 600:
            overkill_s, overkill_u = overkill_s + 1, overkill_u + act_u * 0.75

    sh_p, q_p, rd_p = (shell_tok / tot_tok) * 100.0 if tot_tok else 0.0, (quad_tok / tot_tok) * 100.0 if tot_tok else 0.0, (read_tok / tot_tok) * 100.0 if tot_tok else 0.0
    zombies = [c for c in subscription_roi if c.get("verdict") == "zombie"]
    spill = sum(_f(c.get("monthly_cost_usd")) for c in subscription_roi if c.get("verdict") == "metered_spillover")
    z_rec = round(sum(_f(c.get("monthly_cost_usd")) for c in zombies) + (spill * 0.5 if zombies and any(c.get("kind") == "subscription" for c in subscription_roi) else 0.0), 2)
    retry_cnt = rework_s + failed_retry_sessions + uncached_m

    specs = (
        ("shell_log_dumps", "Shell / Log Dumps", round(shell_u * max(0.0, (sh_p - 3.0) / sh_p), 2) if sh_p > 3.0 else 0.0, round(sh_p, 1), 3.0, "%", sh_p > 3.0, f"{round(sh_p, 1)}% from CLI/log dumps (target <= 3%)", "Trim Shell & Test Dumps", "Enable BBB tail-truncation on test/log commands", "Enable BBB Guard", "body doctor --fix-hooks", {"tokens": shell_tok}),
        ("frontier_overkill", "Frontier Overkill", round(overkill_u, 2), overkill_s, 0, "sessions", overkill_s > 0, f"{overkill_s} simple/low-output sessions on flagship models", "Route Routine Turns to Haiku / Local", "Downshift low-output classification & recon turns", "Enable Chore Router", "body proxy --route-chores", {"tokens": 0}),
        ("marathon_snowball", "Marathon Snowball", round(quad_u, 2), round(q_p, 1), 0.0, "%", quad_tok > 0, f"{round(q_p, 1)}% quadratic post-saturation drag (target 0%)", "Auto-Flush Marathon Threads", "Checkpoint context before 45K quadratic saturation", "Set Flush Policy", "body flush", {"tokens": quad_tok}),
        ("monster_file_reads", "Monster File Reads", round(read_u * max(0.0, (rd_p - 2.0) / rd_p), 2) if rd_p > 2.0 else 0.0, round(rd_p, 1), 2.0, "%", rd_p > 2.0, f"{round(rd_p, 1)}% from >800L raw reads (target <= 2% via local_scout)", "Bypass >800L Reads via local_scout", "Use AST/Metal slices ($0) instead of raw file reads", "Enable local_scout", "body scout --help", {"tokens": read_tok}),
        ("retry_cache_misses", "Retry & Cache Misses", round(rework_u + uncached_u, 2), retry_cnt, 0, "loops", retry_cnt > 0, f"{rework_s + failed_retry_sessions} rework/retry loops, {uncached_m} uncached >1K proxy calls", "Enable Prompt Caching & Retry Guard", "Trim retry waste and uncached >1K proxy calls with BBB guards", "Enable BBB Guard", "body doctor --fix-hooks", {"cache_hit_pct": round((cached_lg / tot_lg) * 100.0, 1) if tot_lg else 100.0}),
        ("zombie_subscriptions", "Zombie Subscriptions", z_rec, len(zombies), 0, "plans", len(zombies) > 0, f"{len(zombies)} low-ROI/unused flat-rate plans (<0.2x ROI or <=3 sessions)", "Cancel or Consolidate Zombie Plans", "Drop underused flat-rate seats and consolidate quota pools", "Review Plans", "body spend subscriptions", {}),
    )
    gauges: dict[str, dict[str, Any]] = {}
    fixes: list[dict[str, Any]] = []
    for gid, lbl, rec, cur, tgt, unit, over, detail, ft, fd, fc, fcmd, extra in specs:
        gauges[gid] = {"id": gid, "label": lbl, "reclaimable_usd": rec, "current_value": cur, "target_value": tgt, "unit": unit, "over_target": over, "status": "cuttable" if (rec >= 10.0 or (over and rec > 0.0)) else ("watch" if over else "healthy"), "detail": detail, **extra}
        if rec > 0.0:
            fixes.append({"id": f"fix_{gid}", "gauge_id": gid, "title": ft, "description": fd, "reclaimable_usd": rec, "cta_label": fc, "cli_command": fcmd})
    fixes.sort(key=lambda x: x["reclaimable_usd"], reverse=True)
    return gauges, fixes


def _build_pace_vs_budget(
    *, threads: list[dict[str, Any]], proxy_rows: list[dict[str, Any]], net_api_buckets: list[dict[str, Any]],
    desktop_data: dict[str, Any], by_agent: dict[str, dict[str, Any]], subscriptions: list[dict[str, Any]],
    monthly_budget_usd: float, now_ts: float,
) -> dict[str, Any]:
    dt_now = datetime.datetime.fromtimestamp(now_ts, tz=datetime.timezone.utc)
    days_in_m, days_el = calendar.monthrange(dt_now.year, dt_now.month)[1], dt_now.day
    m_start = datetime.datetime(dt_now.year, dt_now.month, 1, tzinfo=datetime.timezone.utc).timestamp()

    daily_met: dict[str, float] = {}
    for th in threads:
        if not (by_agent.get(str(th.get("harness") or "antigravity").lower()) or {}).get("covered_by_sub"):
            ts = _parse_ts(th.get("timestamp") or th.get("last_modified_str"), now_ts)
            if m_start <= ts <= now_ts:
                dk = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
                daily_met[dk] = daily_met.get(dk, 0.0) + _f(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd"))
    for rows, uk in ((proxy_rows, "actual_usd"), (net_api_buckets, "net_usd")):
        for r in rows:
            ts = _parse_ts(r.get("timestamp"), now_ts)
            if m_start <= ts <= now_ts:
                dk = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
                daily_met[dk] = daily_met.get(dk, 0.0) + _f(r.get(uk))
    if not (by_agent.get("claude_desktop") or {}).get("covered_by_sub"):
        for dk, ent in (desktop_data.get("by_day") or {}).items():
            if m_start <= _parse_ts(dk, 0.0) <= now_ts:
                daily_met[dk] = daily_met.get(dk, 0.0) + _f(ent.get("api_equiv_usd"))

    fixed_subs = round(sum(_f(s.get("monthly_usd")) for s in subscriptions if s.get("active", True)), 2)
    series, cum_b, mtd_met = [], fixed_subs, 0.0
    for d in range(1, days_el + 1):
        ds = f"{dt_now.year:04d}-{dt_now.month:02d}-{d:02d}"
        dm = round(daily_met.get(ds, 0.0), 4)
        mtd_met, cum_b = mtd_met + dm, cum_b + dm
        series.append({"day": ds, "day_of_month": d, "daily_metered_usd": round(dm, 2), "cum_billed_usd": round(cum_b, 2), "budget_pace_usd": round(monthly_budget_usd * (d / days_in_m), 2)})

    run_rate = mtd_met / max(1, days_el)
    proj = round(fixed_subs + run_rate * days_in_m, 2)
    return {
        "month": f"{dt_now.year:04d}-{dt_now.month:02d}", "days_elapsed": days_el, "days_in_month": days_in_m,
        "monthly_budget_usd": round(monthly_budget_usd, 2), "fixed_subs_usd": fixed_subs, "mtd_metered_usd": round(mtd_met, 2),
        "mtd_billed_usd": round(fixed_subs + mtd_met, 2), "mtd_budget_pace_usd": round(monthly_budget_usd * (days_el / days_in_m), 2),
        "daily_metered_run_rate_usd": round(run_rate, 2), "projected_month_end_usd": proj,
        "under_over_usd": round(proj - monthly_budget_usd, 2), "on_track": proj <= monthly_budget_usd, "series": series,
    }


def _build_projects_pnl(*, threads: list[dict[str, Any]], proxy_rows: list[dict[str, Any]], net_api_buckets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    projects: dict[str, dict[str, Any]] = {}

    def _add(row: dict[str, Any], eq: float, tok: int, w_tok: int, loc_tok: int, is_th: bool) -> None:
        name = str(row.get("project") or "workspace")
        p = projects.setdefault(name, {"project": name, "dev_billed_usd": 0.0, "dev_api_equiv_usd": 0.0, "prod_billed_usd": 0.0, "prod_api_equiv_usd": 0.0, "threads": 0, "prod_calls": 0, "tokens": 0, "wasted_tokens": 0, "local_tokens": 0, "categories": {}})
        billed = float(row.get("pro_rated_billed_usd") or 0.0)
        if row.get("scope") == "prod":
            p["prod_billed_usd"], p["prod_api_equiv_usd"], p["prod_calls"] = p["prod_billed_usd"] + billed, p["prod_api_equiv_usd"] + eq, p["prod_calls"] + 1
        else:
            p["dev_billed_usd"], p["dev_api_equiv_usd"], p["threads"] = p["dev_billed_usd"] + billed, p["dev_api_equiv_usd"] + eq, p["threads"] + (1 if is_th else 0)
        p["tokens"], p["wasted_tokens"], p["local_tokens"] = p["tokens"] + tok, p["wasted_tokens"] + w_tok, p["local_tokens"] + loc_tok
        cat = str(row.get("category") or "new_features")
        p["categories"][cat] = round(p["categories"].get(cat, 0.0) + billed, 2)

    for th in threads:
        _add(th, _f(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd")), max(0, int(th.get("actual_cumulative_input_tokens") or 0)) + max(0, int(th.get("output_tokens") or 0)), max(0, int(th.get("wasted_bloat_tokens") or 0)), max(0, int(th.get("bicameral_local_offload_tokens") or 0)), True)
    for pr in proxy_rows:
        _add(pr, _f(pr.get("baseline_usd")), _proxy_tokens(pr), 0, 0, False)
    for nb in net_api_buckets:
        _add(nb, float(nb.get("pro_rated_billed_usd") or 0.0), max(0, int(nb.get("net_tokens", 0) or 0)), 0, 0, False)

    out = [
        {"project": p["project"], "dev_billed_usd": round(p["dev_billed_usd"], 2), "dev_api_equiv_usd": round(p["dev_api_equiv_usd"], 2), "prod_billed_usd": round(p["prod_billed_usd"], 2), "prod_api_equiv_usd": round(p["prod_api_equiv_usd"], 2), "total_billed_usd": round(p["dev_billed_usd"] + p["prod_billed_usd"], 2), "total_api_equiv_usd": round(p["dev_api_equiv_usd"] + p["prod_api_equiv_usd"], 2), "threads": int(p["threads"]), "prod_calls": int(p["prod_calls"]), "tokens": int(p["tokens"]), "wasted_tokens": int(p["wasted_tokens"]), "bloat_pct": round((p["wasted_tokens"] / p["tokens"]) * 100.0, 1) if p["tokens"] else 0.0, "local_offload_pct": round((p["local_tokens"] / (p["tokens"] + p["local_tokens"])) * 100.0, 1) if (p["tokens"] + p["local_tokens"]) else 0.0, "categories": p["categories"]}
        for p in projects.values()
    ]
    out.sort(key=lambda x: (x["total_billed_usd"], x["total_api_equiv_usd"], x["tokens"]), reverse=True)
    return out


def build_spend_categories_and_rollups(
    *, threads: list[dict[str, Any]], proxy_rows: list[dict[str, Any]], net_api_buckets: list[dict[str, Any]],
    local_offload: dict[str, Any], desktop_data: dict[str, Any], subscriptions: list[dict[str, Any]],
    by_agent: dict[str, dict[str, Any]], failed_retry_sessions: int = 0, window_days: int = 30,
    categories_path: Path | str | None = None, now_ts: float | None = None,
) -> dict[str, Any]:
    """Enrich ledger rows in-place and compute all 5 Mint FinOps rollups in one pass."""
    cfg = load_categories_config(categories_path)
    taxonomy = get_categories_taxonomy(cfg)
    cat_meta, eff_now = {t["id"]: t for t in taxonomy}, time.time() if now_ts is None else float(now_ts)
    unalloc_sub, pool_eq, pool_bud = _enrich_and_allocate(threads=threads, proxy_rows=proxy_rows, net_api_buckets=net_api_buckets, desktop_data=desktop_data, subscriptions=subscriptions, by_agent=by_agent, window_days=window_days, cfg=cfg, cat_meta=cat_meta)
    by_category = _build_by_category(threads=threads, proxy_rows=proxy_rows, net_api_buckets=net_api_buckets, desktop_data=desktop_data, local_offload=local_offload, by_agent=by_agent, unalloc_sub=unalloc_sub, pool_budget=pool_bud, pool_eq=pool_eq, cfg=cfg, cat_meta=cat_meta)
    sub_roi = _build_subscription_roi(threads=threads, proxy_rows=proxy_rows, net_api_buckets=net_api_buckets, desktop_data=desktop_data, local_offload=local_offload, subscriptions=subscriptions, by_agent=by_agent, window_days=window_days)
    gauges, fixes = _build_cuttable_gauges_and_fixes(threads=threads, proxy_rows=proxy_rows, subscription_roi=sub_roi, failed_retry_sessions=failed_retry_sessions)
    return {
        "by_category": by_category, "cuttable_gauges": gauges, "subscription_roi": sub_roi, "actionable_fixes": fixes, "taxonomy": taxonomy,
        "pace_vs_budget": _build_pace_vs_budget(threads=threads, proxy_rows=proxy_rows, net_api_buckets=net_api_buckets, desktop_data=desktop_data, by_agent=by_agent, subscriptions=subscriptions, monthly_budget_usd=float(cfg.get("monthly_budget_usd", DEFAULT_MONTHLY_BUDGET_USD)), now_ts=eff_now),
        "projects_pnl": _build_projects_pnl(threads=threads, proxy_rows=proxy_rows, net_api_buckets=net_api_buckets),
    }


__all__ = [
    "BUILTIN_CATEGORIES", "DEFAULT_CATEGORY_BUDGETS_USD", "DEFAULT_MONTHLY_BUDGET_USD",
    "SUB_INTENTS", "build_spend_categories_and_rollups", "classify_ledger_row",
    "classify_sub_intent", "default_categories_config", "get_categories_taxonomy",
    "load_categories_config", "remove_override", "remove_rule",
    "resolve_categories_path", "save_categories_config", "set_budgets", "set_override",
    "set_project_alias", "upsert_custom_category",
]
