"""Deterministic Roadmap Review & Hormozi Limiting-Factor dossier builder.

Compiles stated priorities (`.agents/state.db`) against revealed behavior
(attributed AI spend from `roadmap_costs.py` + recent git commits), detects
avoided high-leverage items, diagnoses the single biggest limiting factor
(Hormozi Theory of Constraints), and renders a structured prompt for an
agent-led roadmap planning session.
"""

from __future__ import annotations

import contextlib
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from whole_body_compute.onboarding.work_state_store import (
    _PRI_RANK,
    _iso_utc,
    _parse_iso,
    _utc_now,
)
from whole_body_compute.telemetry.roadmap_view import (
    _resolve_default_repo_root,
    build_roadmap_payload,
)

CONSTRAINT_BUCKETS: tuple[str, ...] = (
    "distribution",
    "activation",
    "core_value",
    "internal",
)

BUCKET_META: dict[str, dict[str, str]] = {
    "distribution": {
        "label": "Distribution / Attention (Leads)",
        "hormozi_lever": "Leads & Attention (Core Four: content, outreach, launches, channels)",
        "value_eq": "Perceived Likelihood & Reach — enough right-fit people seeing proof",
    },
    "activation": {
        "label": "Activation & Conversion (Offer / First-10-Min)",
        "hormozi_lever": "Conversion & Onboarding (offer clarity, checkout, zero-friction setup)",
        "value_eq": "Time Delay & Effort/Sacrifice — getting first real win in minutes",
    },
    "core_value": {
        "label": "Core Value & Retention (Product)",
        "hormozi_lever": "Core Product Delivery (reliability, platform coverage, core promise)",
        "value_eq": "Dream Outcome — delivering the promised result reliably every day",
    },
    "internal": {
        "label": "Internal Tooling & Leverage (Infra)",
        "hormozi_lever": "Internal Speed (benchmarks, refactors, dashboards, scripts, hygiene)",
        "value_eq": "Indirect — improves builder speed, not user value directly",
    },
}

_BUCKET_KEYWORDS: dict[str, tuple[str, ...]] = {
    "distribution": (
        "growth",
        "marketing",
        "launch",
        "marketplace",
        "open-core",
        "open_core",
        "reel",
        "video",
        "mp4",
        "demo",
        "watch-the-body",
        "watch_the_body",
        "social",
        "linkedin",
        "twitter",
        "content",
        "post_seed",
        "seo",
        "outreach",
        "newsletter",
        "campaign",
        "castle",
        "blog",
        "distribution",
    ),
    "activation": (
        "onboarding",
        "activation",
        "install",
        "dmg",
        "checkout",
        "stripe",
        "pricing",
        "billing",
        "signup",
        "sign-up",
        "trial",
        "landing",
        "index_src",
        "index.html",
        "first-run",
        "quickstart",
        "setup",
        "wizard",
        "attribution",
        "conversion",
        "funnel",
        "upgrade",
        "updater",
    ),
    "core_value": (
        "cross-platform",
        "windows",
        "linux",
        "wsl",
        "spend-dashboard",
        "wbc_receipt",
        "proxy",
        "immune",
        "foveal",
        "memory",
        "security",
        "privacy",
        "hook",
        "port-isolation",
        "savings",
        "quota",
        "offline",
        "local",
        "claude",
        "chatgpt",
        "mcp",
        "sdk",
        "api",
        "core",
    ),
    "internal": (
        "benchmark",
        "bench",
        "swe-bench",
        "terminal-bench",
        "harbor",
        "ale-15",
        "telemetry_src",
        "body_telemetry",
        "roadmap_view",
        "roadmap_tab",
        "refactor",
        "lint",
        "ruff",
        "pytest",
        "tests/",
        "scripts/",
        "state.db",
        "work-state",
        "momentum-first",
        "rec-drift",
        "rec-context-reset",
        "rec-feature-continue",
        "rec-hot-monolith",
        "hygiene",
        "audit",
        "cleanup",
        "coach",
        "playbook",
        "harness",
    ),
}

_NOISE_ID_PREFIXES = ("rec-drift-", "rec-context-reset-", "rec-feature-continue-", "rec-hot-monolith-")
_CONTEXT_DOCS: tuple[tuple[str, str], ...] = (
    ("metrics", ".agents/METRICS.md"),
    ("customers", ".agents/CUSTOMERS.md"),
    ("investors", ".agents/INVESTORS.md"),
    ("goals", "GOALS.md"),
)


def _load_context_excerpts_fallback(repo_root: Path, excerpts: dict[str, str]) -> None:
    """Include a short README excerpt on external repos lacking .agents/METRICS.md."""
    if not excerpts:
        readme = _read_bounded_excerpt(repo_root / "README.md", max_chars=700)
        if readme:
            excerpts["readme"] = readme


def classify_constraint_bucket(
    *,
    item_id: str = "",
    title: str = "",
    paths: list[str] | None = None,
    spec_path: str = "",
    feature_keys: list[str] | None = None,
    kind: str = "",
) -> str:
    """Classify a roadmap item or commit cluster into one of 4 Hormozi constraint buckets."""
    clean_id = str(item_id or "").strip().lower()
    if clean_id.startswith(_NOISE_ID_PREFIXES):
        return "internal"

    haystack = " ".join(
        [
            clean_id,
            str(title or "").lower(),
            str(spec_path or "").lower(),
            str(kind or "").lower(),
            " ".join(str(p).lower() for p in (paths or [])),
            " ".join(str(k).lower() for k in (feature_keys or [])),
        ]
    )

    scores: dict[str, int] = {b: 0 for b in CONSTRAINT_BUCKETS}
    for bucket, keywords in _BUCKET_KEYWORDS.items():
        for kw in keywords:
            if kw in haystack:
                scores[bucket] += 2 if len(kw) >= 7 else 1

    # Prefer external/user-facing buckets on ties over internal unless internal clearly wins
    if scores["internal"] > max(scores["distribution"], scores["activation"], scores["core_value"]):
        return "internal"
    best_external = max(
        ("distribution", "activation", "core_value"),
        key=lambda b: (scores[b], 1 if b == "distribution" else (0.5 if b == "activation" else 0.0)),
    )
    if scores[best_external] > 0:
        return best_external
    return "core_value" if kind in ("initiative", "pipeline", "launch") else "internal"


def _collect_git_bucket_activity(repo_root: Path, *, days: int = 30) -> dict[str, Any]:
    """Collect bounded recent git commit counts per constraint bucket (read-only, safe fallback)."""
    empty = {
        "available": False,
        "days": days,
        "total_commits": 0,
        "by_bucket": {b: 0 for b in CONSTRAINT_BUCKETS},
        "top_dirs": [],
    }
    if not (repo_root / ".git").exists():
        return empty

    cmd = [
        "git",
        "-C",
        str(repo_root),
        "log",
        f"--since={max(1, int(days))} days ago",
        "--no-merges",
        "-n",
        "250",
        "--pretty=format:===%s",
        "--name-only",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return empty

    if proc.returncode != 0 or not proc.stdout.strip():
        return empty

    by_bucket: dict[str, int] = {b: 0 for b in CONSTRAINT_BUCKETS}
    dir_counts: dict[str, int] = {}
    total_commits = 0
    current_subject = ""
    current_files: list[str] = []

    def _flush() -> None:
        nonlocal total_commits
        if not current_subject and not current_files:
            return
        total_commits += 1
        bucket = classify_constraint_bucket(title=current_subject, paths=current_files)
        by_bucket[bucket] = by_bucket.get(bucket, 0) + 1
        for fpath in current_files[:12]:
            parts = Path(fpath).parts
            top = "/".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else "")
            if top:
                dir_counts[top] = dir_counts.get(top, 0) + 1

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("==="):
            _flush()
            current_subject = line[3:].strip()
            current_files = []
        elif line:
            current_files.append(line)
    _flush()

    top_dirs = [
        {"path": k, "touches": v}
        for k, v in sorted(dir_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ]
    return {
        "available": total_commits > 0,
        "days": days,
        "total_commits": total_commits,
        "by_bucket": by_bucket,
        "top_dirs": top_dirs,
    }


def _read_bounded_excerpt(path: Path, *, max_chars: int = 750) -> str:
    """Read a clean, bounded excerpt of a markdown context file."""
    if not path.is_file():
        return ""
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""
    if not raw:
        return ""
    # Strip HTML comments and collapse blank lines
    cleaned = re.sub(r"<!--.*?-->", "", raw, flags=re.DOTALL)
    lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]
    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined
    return joined[: max_chars - 1].rstrip() + "…"


def _load_context_excerpts(repo_root: Path) -> dict[str, Any]:
    """Load compact north-star excerpts (METRICS/CUSTOMERS/INVESTORS) + latest review memo."""
    excerpts: dict[str, str] = {}
    for key, rel in _CONTEXT_DOCS:
        text = _read_bounded_excerpt(repo_root / rel, max_chars=700)
        if text:
            excerpts[key] = text
    _load_context_excerpts_fallback(repo_root, excerpts)

    last_review: dict[str, str] | None = None
    reviews_dir = repo_root / ".agents" / "reviews"
    if reviews_dir.is_dir():
        candidates = sorted(
            (p for p in reviews_dir.glob("*.md") if p.is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
        if candidates:
            latest = candidates[0]
            excerpt = _read_bounded_excerpt(latest, max_chars=900)
            if excerpt:
                last_review = {
                    "path": str(latest.relative_to(repo_root)),
                    "excerpt": excerpt,
                }
    return {"docs": excerpts, "last_review": last_review}


def _age_days(ts_str: str, ref_now: datetime) -> float | None:
    if not ts_str:
        return None
    with contextlib.suppress(ValueError):
        dt = _parse_iso(ts_str)
        if dt is not None:
            return round(max(0.0, (ref_now - dt).total_seconds() / 86400.0), 1)
    return None


def _is_noise_item(item: dict[str, Any]) -> bool:
    iid = str(item.get("id") or "").lower()
    origin = str(item.get("origin") or "").lower()
    return iid.startswith(_NOISE_ID_PREFIXES) or origin in ("auto_commit", "auto_flush")


def _diagnose_limiting_factor(
    bucket_summary: dict[str, dict[str, Any]],
    avoided_items: list[dict[str, Any]],
    total_effort_signal: float,
) -> dict[str, Any]:
    """Deterministically diagnose the single most likely Hormozi Limiting Factor."""
    # Evaluate the 3 external/value buckets first (internal tooling is rarely the #1 business constraint)
    external_buckets = ("distribution", "activation", "core_value")
    scores: dict[str, float] = {}
    reasons: dict[str, list[str]] = {b: [] for b in CONSTRAINT_BUCKETS}

    avoided_by_bucket: dict[str, int] = {b: 0 for b in CONSTRAINT_BUCKETS}
    for av in avoided_items:
        b = str(av.get("bucket") or "internal")
        avoided_by_bucket[b] = avoided_by_bucket.get(b, 0) + 1

    internal_pct = float(bucket_summary["internal"]["effort_share_pct"])

    for b in external_buckets:
        row = bucket_summary[b]
        p0_open = int(row["open_p0_count"])
        p1_open = int(row["open_p1_count"])
        effort_pct = float(row["effort_share_pct"])
        avoided_cnt = avoided_by_bucket.get(b, 0)

        # High stated priority + low revealed effort = classic founder constraint mismatch
        demand_score = (p0_open * 4.0) + (p1_open * 1.5) + (avoided_cnt * 3.0)
        starvation_bonus = max(0.0, 25.0 - effort_pct) / 5.0 if (p0_open > 0 or p1_open > 0 or internal_pct >= 45.0) else 0.0
        # Slight tie-breaker toward distribution/activation when internal tooling dominates
        if internal_pct >= 50.0 and effort_pct < 15.0 and b in ("distribution", "activation"):
            starvation_bonus += 2.0

        score = round(demand_score + starvation_bonus, 2)
        scores[b] = score

        if p0_open > 0:
            reasons[b].append(f"{p0_open} open P0 item(s)")
        if avoided_cnt > 0:
            reasons[b].append(f"{avoided_cnt} untouched/avoided P0/P1 item(s)")
        if total_effort_signal > 0 and effort_pct < 15.0:
            reasons[b].append(f"only {effort_pct:.0f}% of recent effort")
        elif total_effort_signal > 0:
            reasons[b].append(f"{effort_pct:.0f}% of recent effort")

    winner = max(
        external_buckets,
        key=lambda b: (scores[b], -float(bucket_summary[b]["effort_share_pct"]), 1 if b == "distribution" else 0),
    )

    on_constraint_pct = round(float(bucket_summary[winner]["effort_share_pct"]), 1)
    off_constraint_pct = round(max(0.0, 100.0 - on_constraint_pct), 1)
    overlap_items = [av for av in avoided_items if av.get("bucket") == winner][:5]

    rationale_parts = list(reasons[winner])
    if internal_pct >= 40.0:
        rationale_parts.append(f"while Internal Tooling absorbed {internal_pct:.0f}% of recent effort")

    return {
        "bucket": winner,
        "label": BUCKET_META[winner]["label"],
        "hormozi_lever": BUCKET_META[winner]["hormozi_lever"],
        "value_equation_focus": BUCKET_META[winner]["value_eq"],
        "constraint_alignment_pct": on_constraint_pct,
        "off_constraint_pct": off_constraint_pct,
        "internal_effort_pct": round(internal_pct, 1),
        "rationale": "; ".join(rationale_parts) if rationale_parts else "Lowest-attention external bottleneck.",
        "avoidance_x_constraint": overlap_items,
        "bucket_scores": scores,
    }


def build_roadmap_review_dossier(
    repo_root: Path | str | None = None,
    *,
    days: int = 30,
    now: datetime | None = None,
    dot_memory_path: Path | str | None = None,
    mint_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic Roadmap Review + Hormozi Limiting-Factor dossier."""
    ref_now = _utc_now(now)
    bounded_days = max(7, min(int(days or 30), 180))
    root = (
        Path(repo_root).expanduser().resolve()
        if repo_root is not None
        else _resolve_default_repo_root()
    )
    payload = build_roadmap_payload(
        root,
        now=ref_now,
        dot_memory_path=dot_memory_path,
        mint_bundle=mint_bundle,
    )
    if not payload.get("has_state_db"):
        return {
            "ok": True,
            "has_state_db": False,
            "workspace_name": payload.get("workspace_name") or root.name,
            "workspace_path": payload.get("workspace_path") or str(root),
            "generated_at": _iso_utc(ref_now),
            "window_days": bounded_days,
            "error": "No .agents/state.db found in workspace.",
        }

    strategic_items: list[dict[str, Any]] = list(payload.get("strategic_items") or [])
    now_items: list[dict[str, Any]] = list(payload.get("now") or [])
    pinned_next: list[dict[str, Any]] = list(payload.get("pinned_next") or [])

    # Merge unique items across strategic + now + pinned_next
    by_id: dict[str, dict[str, Any]] = {}
    for it in [*strategic_items, *now_items, *pinned_next]:
        iid = str(it.get("id") or "")
        if iid and iid not in by_id:
            by_id[iid] = it
    all_items = list(by_id.values())

    open_statuses = {"active", "queued", "blocked", "backlog"}
    noise_items = [it for it in all_items if _is_noise_item(it) and it.get("status") in open_statuses]
    signal_items = [it for it in all_items if not _is_noise_item(it)]

    # Build dependency fan-out (how many open items depend on each item_id)
    unblocks_map: dict[str, list[str]] = {}
    for it in signal_items:
        if it.get("status") not in open_statuses:
            continue
        for dep in it.get("depends_on") or []:
            dep_id = str(dep).strip()
            if dep_id:
                unblocks_map.setdefault(dep_id, []).append(str(it.get("id") or ""))

    git_activity = _collect_git_bucket_activity(root, days=bounded_days)

    # Aggregate bucket stats: open P0/P1 counts, attributed spend, git commits
    spend_by_bucket: dict[str, float] = {b: 0.0 for b in CONSTRAINT_BUCKETS}
    open_p0_by_bucket: dict[str, int] = {b: 0 for b in CONSTRAINT_BUCKETS}
    open_p1_by_bucket: dict[str, int] = {b: 0 for b in CONSTRAINT_BUCKETS}
    active_by_bucket: dict[str, int] = {b: 0 for b in CONSTRAINT_BUCKETS}
    item_buckets: dict[str, str] = {}

    for it in all_items:
        iid = str(it.get("id") or "")
        bucket = classify_constraint_bucket(
            item_id=iid,
            title=str(it.get("title") or ""),
            paths=list(it.get("paths") or []),
            spec_path=str(it.get("spec_path") or ""),
            feature_keys=list(it.get("feature_keys") or []),
            kind=str(it.get("kind") or ""),
        )
        item_buckets[iid] = bucket
        cost_usd = float((it.get("cost") or {}).get("api_equiv_usd") or 0.0)
        spend_by_bucket[bucket] += cost_usd
        st = str(it.get("status") or "queued")
        if not _is_noise_item(it) and st in open_statuses:
            pri = str(it.get("priority") or "P2")
            if pri == "P0":
                open_p0_by_bucket[bucket] += 1
            elif pri == "P1":
                open_p1_by_bucket[bucket] += 1
        if st == "active":
            active_by_bucket[bucket] += 1

    total_spend = sum(spend_by_bucket.values())
    total_commits = int(git_activity.get("total_commits") or 0)

    # Blend spend share + commit share (50/50 when both exist, else whichever is available)
    bucket_summary: dict[str, dict[str, Any]] = {}
    for b in CONSTRAINT_BUCKETS:
        spend_pct = (spend_by_bucket[b] / total_spend * 100.0) if total_spend > 0 else 0.0
        commits_b = int(git_activity["by_bucket"].get(b, 0))
        commit_pct = (commits_b / total_commits * 100.0) if total_commits > 0 else 0.0
        if total_spend > 0 and total_commits > 0:
            effort_pct = 0.5 * spend_pct + 0.5 * commit_pct
        elif total_spend > 0:
            effort_pct = spend_pct
        elif total_commits > 0:
            effort_pct = commit_pct
        else:
            effort_pct = 0.0
        bucket_summary[b] = {
            "label": BUCKET_META[b]["label"],
            "open_p0_count": open_p0_by_bucket[b],
            "open_p1_count": open_p1_by_bucket[b],
            "active_count": active_by_bucket[b],
            "attributed_spend_usd": round(spend_by_bucket[b], 2),
            "spend_share_pct": round(spend_pct, 1),
            "commits": commits_b,
            "commit_share_pct": round(commit_pct, 1),
            "effort_share_pct": round(effort_pct, 1),
        }

    # Detect avoided high-priority items: open P0/P1 strategic items that are queued/backlog/blocked
    # with zero spend or untouched for >= 5 days (or P0s not yet active)
    avoided_items: list[dict[str, Any]] = []
    for it in signal_items:
        st = str(it.get("status") or "queued")
        pri = str(it.get("priority") or "P2")
        if st not in open_statuses or pri not in ("P0", "P1"):
            continue
        iid = str(it.get("id") or "")
        cost_usd = float((it.get("cost") or {}).get("api_equiv_usd") or 0.0)
        age = _age_days(str(it.get("last_touched_at") or ""), ref_now)
        unblocks = unblocks_map.get(iid, [])
        is_untouched = cost_usd < 0.01
        is_stale = age is not None and age >= 5.0
        is_idle_p0 = pri == "P0" and st != "active"
        if not (is_idle_p0 or (st != "active" and (is_untouched or is_stale)) or (st == "blocked")):
            continue

        reasons: list[str] = []
        if is_idle_p0:
            reasons.append(f"P0 sitting in `{st}`")
        if is_untouched:
            reasons.append("$0 attributed AI spend")
        if is_stale and age is not None:
            reasons.append(f"untouched {age:.0f}d")
        if it.get("pinned"):
            reasons.append("pinned")
        if unblocks:
            reasons.append(f"unblocks {len(unblocks)} item(s)")

        avoidance_score = (
            (10.0 if pri == "P0" else 5.0)
            + (3.0 if it.get("pinned") else 0.0)
            + (2.5 if is_untouched else 0.0)
            + min(10.0, (age or 0.0) / 3.0)
            + (len(unblocks) * 3.0)
        )
        avoided_items.append(
            {
                "id": iid,
                "title": str(it.get("title") or ""),
                "priority": pri,
                "status": st,
                "pinned": bool(it.get("pinned", False)),
                "bucket": item_buckets.get(iid, "core_value"),
                "age_days": age,
                "attributed_spend_usd": round(cost_usd, 2),
                "unblocks": unblocks,
                "avoidance_score": round(avoidance_score, 1),
                "signals": reasons,
            }
        )

    avoided_items.sort(
        key=lambda x: (-float(x["avoidance_score"]), _PRI_RANK.get(x["priority"], 9), x["id"])
    )

    dependency_bottlenecks = [
        {
            "id": dep_id,
            "title": str((by_id.get(dep_id) or {}).get("title") or dep_id),
            "status": str((by_id.get(dep_id) or {}).get("status") or "unknown"),
            "priority": str((by_id.get(dep_id) or {}).get("priority") or "P1"),
            "bucket": item_buckets.get(dep_id, "core_value"),
            "unblocks": dependents,
        }
        for dep_id, dependents in sorted(unblocks_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:8]
    ]

    limiting_factor = _diagnose_limiting_factor(
        bucket_summary,
        avoided_items,
        total_effort_signal=total_spend + total_commits,
    )

    open_portfolio = sorted(
        (it for it in signal_items if it.get("status") in ("active", "queued", "blocked", "backlog")),
        key=lambda x: (
            0 if x.get("status") == "active" else (1 if x.get("pinned") else 2),
            _PRI_RANK.get(str(x.get("priority") or "P3"), 9),
            x.get("id") or "",
        ),
    )
    compact_open = [
        {
            "id": str(it.get("id") or ""),
            "priority": str(it.get("priority") or "P2"),
            "status": str(it.get("status") or "queued"),
            "pinned": bool(it.get("pinned", False)),
            "bucket": item_buckets.get(str(it.get("id") or ""), "core_value"),
            "title": str(it.get("title") or ""),
            "spend_usd": round(float((it.get("cost") or {}).get("api_equiv_usd") or 0.0), 2),
            "age_days": _age_days(str(it.get("last_touched_at") or ""), ref_now),
            "active_phase": str(it.get("active_phase") or ""),
        }
        for it in open_portfolio[:25]
    ]

    context = _load_context_excerpts(root)

    return {
        "ok": True,
        "has_state_db": True,
        "workspace_name": payload.get("workspace_name") or root.name,
        "workspace_path": payload.get("workspace_path") or str(root),
        "generated_at": _iso_utc(ref_now),
        "window_days": bounded_days,
        "counts": payload.get("counts") or {},
        "strategic_counts": payload.get("strategic_counts") or {},
        "portfolio_costs": payload.get("portfolio_costs") or {},
        "git_activity": git_activity,
        "effort_by_bucket": bucket_summary,
        "limiting_factor": limiting_factor,
        "avoided_high_priority": avoided_items[:10],
        "dependency_bottlenecks": dependency_bottlenecks,
        "queue_noise": {
            "count": len(noise_items),
            "sample_ids": [str(it.get("id") or "") for it in noise_items[:6]],
        },
        "open_portfolio": compact_open,
        "context": context,
    }


def render_roadmap_review_prompt(dossier: dict[str, Any]) -> str:
    """Render a ready-to-paste Agent Roadmap Planning & Hormozi Limiting-Factor prompt."""
    ws_name = str(dossier.get("workspace_name") or "this workspace")
    ws_path = str(dossier.get("workspace_path") or "")
    days = int(dossier.get("window_days") or 30)
    date_str = str(dossier.get("generated_at") or "")[:10] or "today"

    if not dossier.get("has_state_db"):
        return (
            f"Run a roadmap setup & planning review session for {ws_name} ({ws_path}). "
            "No `.agents/state.db` was found yet — initialize it with `body plan next --json`, "
            "inventory existing plans/git history, and diagnose our single biggest limiting factor."
        )

    lf = dossier.get("limiting_factor") or {}
    buckets = dossier.get("effort_by_bucket") or {}
    avoided = dossier.get("avoided_high_priority") or []
    overlap = lf.get("avoidance_x_constraint") or []
    noise = dossier.get("queue_noise") or {}
    git_act = dossier.get("git_activity") or {}
    open_items = dossier.get("open_portfolio") or []
    ctx = dossier.get("context") or {}
    docs = ctx.get("docs") or {}
    last_review = ctx.get("last_review")

    lines: list[str] = [
        f"# Roadmap Review & Hormozi Limiting-Factor Session — {ws_name}",
        f"Workspace: `{ws_path}` | Generated: `{date_str}` | Lookback: `{days}d`",
        "",
        "Act as a sharp, unsentimental Chief of Staff / Executive Coach running a **roadmap planning & priority review session**.",
        "Do **NOT** just summarize or flatter my roadmap. Your job is to expose where I am putting effort vs. where the biggest impact actually is—especially **high-leverage work I am avoiding** and our **single biggest limiting factor (Alex Hormozi's Theory of Constraints)**.",
        "",
        "## Your 4-Phase Facilitation Protocol",
        "1. **Phase 1 — The Uncomfortable Mirror (Receipts First):**",
        "   - State your verdict on our **ONE #1 Limiting Factor** (challenge or confirm the deterministic hypothesis below using the metrics/customer context and Hormozi's Value Equation: *Dream Outcome × Perceived Likelihood ÷ (Time Delay × Effort & Sacrifice)*).",
        "   - Call out the **Constraint Alignment %** (where my last 30d of commits and AI spend actually went vs. the #1 constraint).",
        "   - Name the **1–3 highest-leverage items I appear to be avoiding** (especially any Avoidance × Constraint overlap).",
        "2. **Phase 2 — Socratic Interrogation (Interactive, 1–2 Questions at a Time):**",
        "   - Stop after Phase 1 and ask me **sharp, uncomfortable questions** (one short batch at a time) about the avoided items and the limiting factor: *Is this actually not P0 (kill/demote)? Is it scary/vague (needs a 30-min spike)? Or is it uncomfortable non-coding work I'm dodging via productive procrastination?*",
        "3. **Phase 3 — Forced Stack-Rank & Explicit Cuts (After My Answers):**",
        "   - Enforce a strict WIP cap: **1 Primary Bet** (must directly attack the #1 Limiting Factor) + **max 2 Supporting Bets**.",
        "   - Force every other active/queued item to be explicitly **Frozen**, **Parked**, or **Killed** (*'If we freeze this for 30 days, does the #1 constraint get worse? If no → freeze it.'*).",
        "   - Break the #1 avoided move into a **tiny, concrete <45-minute first step** to eliminate activation friction.",
        "4. **Phase 4 — Commit Back to State & Scorecard:**",
        "   - Once I approve, apply the changes via `body plan set/park/done/spark` (do not hand-edit generated `.agents/ROADMAP.md`).",
        f"   - Save a 1-page scorecard memo to `.agents/reviews/{date_str}-roadmap-review.md` with: #1 Limiting Factor, Constraint Alignment %, The Avoided Move + First Step, This Cycle's 1–3 Bets, Explicit Not-Doing List, and 1 Success Metric to grade next session.",
        "",
        "---",
        "",
        "## Deterministic Dossier (Stated Priorities vs. Revealed Behavior)",
        "",
        "### 1. Hormozi Limiting-Factor Hypothesis",
        f"- **Likely #1 Limiting Factor:** **{lf.get('label', 'Unknown')}** (`{lf.get('bucket', '')}`)",
        f"- **Why:** {lf.get('rationale', '')}",
        f"- **Constraint Alignment ({days}d):** **{lf.get('constraint_alignment_pct', 0.0)}%** on-constraint vs. **{lf.get('off_constraint_pct', 0.0)}%** off-constraint (Internal Tooling share: **{lf.get('internal_effort_pct', 0.0)}%**)",
        f"- **Value Equation Lever:** {lf.get('value_equation_focus', '')}",
        "",
        "### 2. Effort Split by Bottleneck Bucket",
        "| Bucket | Open P0 | Open P1 | Active | AI Spend (30d eq) | Git Commits | Blended Effort % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for b in CONSTRAINT_BUCKETS:
        row = buckets.get(b) or {}
        lines.append(
            f"| {row.get('label', b)} | {row.get('open_p0_count', 0)} | {row.get('open_p1_count', 0)} "
            f"| {row.get('active_count', 0)} | ${float(row.get('attributed_spend_usd', 0.0)):.2f} "
            f"| {row.get('commits', 0)} | {float(row.get('effort_share_pct', 0.0)):.1f}% |"
        )

    if git_act.get("top_dirs"):
        top_str = ", ".join(f"`{d['path']}` ({d['touches']})" for d in git_act["top_dirs"][:6])
        lines.append(f"- **Comfort-Zone Gravity (most-touched dirs, {days}d):** {top_str}")

    if overlap:
        lines.extend(["", "### 3. Deadliest Overlap: Avoided × #1 Limiting Factor"])
        for av in overlap:
            sig = ", ".join(av.get("signals") or [])
            lines.append(f"- **`{av['id']}`** [{av['priority']} · {av['status']}] — {av['title']} ({sig})")

    if avoided:
        lines.extend(["", "### 4. Top Avoided / Untouched High-Priority Items"])
        for av in avoided[:8]:
            sig = ", ".join(av.get("signals") or [])
            lines.append(
                f"- **`{av['id']}`** [{av['priority']} · {av['status']} · `{av['bucket']}`] — {av['title']} ({sig})"
            )

    if int(noise.get("count") or 0) > 0:
        sample = ", ".join(f"`{s}`" for s in (noise.get("sample_ids") or [])[:4])
        lines.extend([
            "",
            f"### 5. Queue Hygiene Noise: {noise['count']} auto-generated/stale items cluttering open queue",
            f"- Sample: {sample} (consider parking/cleaning these so strategic priorities stay visible).",
        ])

    if open_items:
        lines.extend([
            "",
            "### 6. Open Strategic Portfolio (Top 18)",
            "| ID | Pri | Status | Bucket | Spend | Age | Title |",
            "| :--- | :---: | :---: | :--- | ---: | ---: | :--- |",
        ])
        for it in open_items[:18]:
            age_s = f"{it['age_days']:.0f}d" if it.get("age_days") is not None else "—"
            pin_s = " ★" if it.get("pinned") else ""
            lines.append(
                f"| `{it['id']}` | {it['priority']}{pin_s} | {it['status']} | {it['bucket']} "
                f"| ${float(it.get('spend_usd', 0.0)):.2f} | {age_s} | {it['title'][:64]} |"
            )

    if docs or last_review:
        lines.extend(["", "### 7. North-Star & Prior Review Context"])
        if last_review:
            lines.append(f"**Last Review Memo (`{last_review['path']}`):**")
            lines.append(f"```markdown\n{last_review['excerpt']}\n```")
        for key in ("metrics", "customers", "investors", "goals", "readme"):
            if key in docs:
                lines.append(f"**{key.upper()} excerpt:**")
                lines.append(f"```markdown\n{docs[key]}\n```")

    lines.extend([
        "",
        "Start now with **Phase 1 (The Uncomfortable Mirror)** and then ask your first 2–3 **Phase 2** questions. Wait for my answers before doing Phase 3.",
    ])
    return "\n".join(lines)
