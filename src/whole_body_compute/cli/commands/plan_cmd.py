"""Plan validation (`check`), SQLite work-state CLI (`register/next/spark/park/set/done/audit`)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from whole_body_compute.onboarding.work_state_momentum import (
    park_item,
    spark_item,
)
from whole_body_compute.onboarding.work_state_store import (
    VALID_PRIORITIES,
    advance_phase,
    audit_state_health,
    ensure_bootstrapped,
    get_item,
    get_next_items,
    is_generated_view,
    list_items,
    mark_done,
    render_generated_views,
    set_item_features,
    state_db_path,
    upsert_item,
)
from whole_body_compute.organs.immune.pre_tool.plan_validator import (
    validate_plan_markdown,
)

_TITLE_RE = re.compile(r"(?m)^#\s+(.+?)\s*$")
_PHASE_HEADER_RE = re.compile(r"(?im)^#{2,4}\s+(Phase\b[^\n]*)")
_PHASE_TABLE_RE = re.compile(r"(?im)^\|\s*\*{0,2}(Phase\b[^|\n]*?)\*{0,2}\s*\|")
_PIPELINE_STATE_RE = re.compile(r"```yaml\s+pipeline-state\r?\n(.*?)```", re.DOTALL)
_DOC_STATE_RE = re.compile(r"```yaml\s+doc-state\r?\n(.*?)```", re.DOTALL)
_ROADMAP_ID_RE = re.compile(r"^###[ \t]+`?([A-Za-z0-9._-]+)`?\.[ \t]", re.MULTILINE)


def _normalize_roadmap_ids(raw_values: list[str] | None, plan_content: str) -> list[str]:
    """Resolve roadmap slug IDs from CLI flags or the plan's `yaml doc-state` block."""
    ids: list[str] = []
    for raw in raw_values or []:
        for tok in raw.split(","):
            slug = tok.strip().strip("\"'`")
            if slug and slug not in ids:
                ids.append(slug)
    if not ids:
        m = _DOC_STATE_RE.search(plan_content[:1500])
        if m:
            try:
                loaded = yaml.safe_load(m.group(1))
            except yaml.YAMLError:
                loaded = None
            if isinstance(loaded, dict):
                single = loaded.get("roadmap_id")
                multi = loaded.get("roadmap_ids")
                if isinstance(single, str) and single.strip():
                    ids.append(single.strip())
                if isinstance(multi, list):
                    for item in multi:
                        slug = str(item).strip()
                        if slug and slug not in ids:
                            ids.append(slug)
    return ids


def _validate_roadmap_ids(roadmap_ids: list[str], pipelines_path: Path) -> list[str]:
    """Return non-fatal warnings if roadmap_ids are missing or absent from sibling ROADMAP.md."""
    if not roadmap_ids:
        return ["No roadmap_id linked (pass --roadmap-id <slug> or add roadmap_id to yaml doc-state)"]
    roadmap_path = pipelines_path.parent / "ROADMAP.md"
    if not roadmap_path.is_file():
        return []
    rm_text = roadmap_path.read_text(encoding="utf-8", errors="ignore")
    known = {m.group(1) for m in _ROADMAP_ID_RE.finditer(rm_text)}
    if not known:
        return []
    unknown = [rid for rid in roadmap_ids if rid not in known]
    if unknown:
        return [f"Unknown roadmap_id(s) not found in {roadmap_path.name}: {', '.join(unknown)}"]
    return []


def _extract_title_and_phases(content: str, fallback_name: str) -> tuple[str, list[str]]:
    """Extract plan title and ordered phase labels from markdown headers or tables."""
    title_match = _TITLE_RE.search(content)
    title = title_match.group(1).strip() if title_match else fallback_name
    title = re.sub(r"^`+|`+$", "", title).strip() or fallback_name

    seen: set[str] = set()
    phases: list[str] = []

    for match in _PHASE_HEADER_RE.finditer(content):
        label = re.sub(r"\*+|`+", "", match.group(1)).strip()
        key = label.lower()
        if key == "phase" or key.startswith(("phase /", "phase/")):
            continue
        if label and key not in seen:
            seen.add(key)
            phases.append(label)

    if not phases:
        for match in _PHASE_TABLE_RE.finditer(content):
            label = re.sub(r"\*+|`+", "", match.group(1)).strip()
            key = label.lower()
            if key == "phase" or key.startswith(("phase /", "phase/")):
                continue
            if label and key not in seen:
                seen.add(key)
                phases.append(label)

    if not phases:
        phases.append("Phase 1 - Execute Plan")

    return title, phases


def _build_milestone_section(
    title: str,
    plan_path_str: str,
    phases: list[str],
    today_str: str,
    roadmap_ids: list[str] | None = None,
) -> str:
    """Format a milestone section for `.agents/ACTIVE_PIPELINES.md`."""
    tag = f" [roadmap: {', '.join(roadmap_ids)}]" if roadmap_ids else ""
    lines = [
        f"### {title} (`{today_str}`){tag}",
        f"- **Plan**: `{plan_path_str}`",
        "- **Milestones (1-Phase-Per-Flush)**:",
    ]
    for phase in phases:
        lines.append(f"  - [ ] **{phase}**")
    lines.append(f"- **Current Status**: `QUEUED ({len(phases)} PHASES)`")
    return "\n".join(lines)


def _upsert_milestone_section(
    doc: str,
    *,
    title: str,
    plan_path_str: str,
    section_text: str,
) -> str:
    """Insert or replace the matching milestone section without clobbering siblings."""
    section_re = re.compile(
        r"(?ms)^###\s+[^\n]*\n.*?(?=\n---\s*\n|\n###\s+|\n```yaml\s+pipeline-state|\Z)"
    )
    for match in section_re.finditer(doc):
        block = match.group(0)
        if f"`{plan_path_str}`" in block or title in block.splitlines()[0]:
            return doc[: match.start()] + section_text + doc[match.end() :]

    anchor = "## Active Pipelines"
    idx = doc.find(anchor)
    if idx != -1:
        insert_at = idx + len(anchor)
        return doc[:insert_at] + "\n\n" + section_text + "\n\n---" + doc[insert_at:]

    yaml_match = _PIPELINE_STATE_RE.search(doc)
    if yaml_match:
        return (
            doc[: yaml_match.start()].rstrip()
            + "\n\n"
            + section_text
            + "\n\n---\n\n"
            + doc[yaml_match.start() :]
        )

    stripped = doc.rstrip()
    return (stripped + "\n\n" if stripped else "") + section_text + "\n"


def _sync_pipeline_state_yaml(
    doc: str,
    *,
    title: str,
    plan_path_str: str,
    phases: list[str],
    roadmap_ids: list[str] | None = None,
) -> str:
    """Update the `yaml pipeline-state` block in sync with the registered plan."""
    banner = f"{title} Queued ({len(phases)} phases)"
    up_next = f"Execute {phases[0]} of {title}"
    resume_prompt = f"Execute {phases[0]} of {title} ({plan_path_str})."

    match = _PIPELINE_STATE_RE.search(doc)
    if match:
        raw_yaml = match.group(1)
        loaded = yaml.safe_load(raw_yaml)
        state: dict[str, Any] = dict(loaded) if isinstance(loaded, dict) else {}
        state["current_status_banner"] = banner
        state["up_next_summary"] = up_next
        state["active_next_items"] = list(phases)
        state["next_resume_prompt"] = resume_prompt
        if roadmap_ids:
            existing = list(state.get("roadmap_ids") or []) if isinstance(state.get("roadmap_ids"), list) else []
            for rid in roadmap_ids:
                if rid not in existing:
                    existing.append(rid)
            state["roadmap_ids"] = existing
        dumped = yaml.safe_dump(state, sort_keys=False, allow_unicode=True).rstrip()
        replacement = f"```yaml pipeline-state\n{dumped}\n```"
        return doc[: match.start()] + replacement + doc[match.end() :]

    state = {
        "current_status_banner": banner,
        "last_completed_milestone": "",
        "completed_milestones_count": 0,
        "up_next_summary": up_next,
        "active_next_items": list(phases),
        "next_resume_prompt": resume_prompt,
        "queued_resume_prompt": "",
        "roadmap_ids": list(roadmap_ids or []),
        "launch_ids": [],
    }
    dumped = yaml.safe_dump(state, sort_keys=False, allow_unicode=True).rstrip()
    return doc.rstrip() + f"\n\n---\n\n```yaml pipeline-state\n{dumped}\n```\n"


def _handle_check(args: argparse.Namespace, is_json: bool) -> int:
    plan_path_raw = getattr(args, "plan_path", None)
    if not plan_path_raw:
        msg = "Missing plan_path"
        print(json.dumps({"valid": False, "error": msg}, indent=2) if is_json else "Usage: body plan check <plan_path> [--json]")
        return 1

    plan_path = Path(plan_path_raw).expanduser()
    if not plan_path.is_file():
        msg = f"Plan file not found: {plan_path}"
        print(json.dumps({"valid": False, "error": msg}, indent=2) if is_json else msg)
        return 1

    content = plan_path.read_text(encoding="utf-8")
    res = validate_plan_markdown(content, file_path=str(plan_path))
    if is_json:
        print(json.dumps(res, indent=2))
    elif res.get("valid"):
        refs = len(res.get("referenced_files") or [])
        print(f"PASS ({res.get('tier')}, {refs} files): {plan_path}")
    else:
        missing = ", ".join(res.get("missing") or [])
        print(res.get("reason") or f"FAIL: missing {missing}")
    return 0 if res.get("valid") else 1


def _resolve_repo_root(args: argparse.Namespace, pipelines_path: Path | None = None) -> Path:
    raw_repo = getattr(args, "repo", None)
    if raw_repo:
        return Path(raw_repo).expanduser().resolve()
    if pipelines_path is not None:
        resolved = pipelines_path.expanduser().resolve()
        return resolved.parent.parent if resolved.parent.name == ".agents" else resolved.parent
    return Path.cwd()


def _extract_doc_state(plan_content: str) -> dict[str, Any]:
    m = _DOC_STATE_RE.search(plan_content[:1500])
    if not m:
        return {}
    try:
        loaded = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        return {}
    return dict(loaded) if isinstance(loaded, dict) else {}


def _estimate_bypassed_corpus_bytes(repo_root: Path, items: list[dict[str, Any]]) -> int:
    total = 0
    for it in list_items(repo_root):
        total += len(json.dumps(it, separators=(",", ":")).encode("utf-8"))
    seen_paths: set[Path] = set()
    agents_dir = repo_root / ".agents"
    for name in ("ACTIVE_PIPELINES.md", "ROADMAP.md", "LAUNCH_ROADMAP.md"):
        p = agents_dir / name
        if p.is_file() and p not in seen_paths:
            seen_paths.add(p)
            with contextlib.suppress(OSError):
                total += p.stat().st_size
    for it in items:
        sp = str(it.get("spec_path") or "").strip()
        if not sp or sp.startswith(("http://", "https://")):
            continue
        cand = Path(sp) if Path(sp).is_absolute() else (repo_root / sp)
        if cand.is_file() and cand not in seen_paths:
            seen_paths.add(cand)
            with contextlib.suppress(OSError):
                total += cand.stat().st_size
    return total


def _emit_structured_next_event(
    repo_root: Path,
    served_bytes: int,
    latency_ms: float,
    *,
    items: list[dict[str, Any]],
) -> None:
    if "PYTEST_CURRENT_TEST" in os.environ and not os.environ.get("WBC_SHIELD_DB_PATH"):
        return
    with contextlib.suppress(ImportError, OSError, RuntimeError, ValueError, TypeError):
        from whole_body_compute.shield import record_shield_event

        comp_tok = max(1, served_bytes // 4)
        corpus_bytes = _estimate_bypassed_corpus_bytes(repo_root, items)
        raw_tok = min(5000, max(comp_tok, corpus_bytes // 4))
        saved_tok = min(5000, max(0, raw_tok - comp_tok))
        if saved_tok > 0:
            record_shield_event(
                event_type="structured_next_served",
                target=str(state_db_path(repo_root)),
                raw_tokens_est=raw_tok,
                compressed_tokens_est=comp_tok,
                tokens_saved=saved_tok,
                latency_ms=latency_ms,
                action_mode="sqlite_work_state",
            )


def register_plan_to_state(
    plan_path: Path | str,
    *,
    repo_root: Path | str | None = None,
    roadmap_ids: list[str] | None = None,
    priority: str | None = None,
) -> dict[str, Any]:
    """Register a markdown plan file into `.agents/state.db` and render generated views."""
    resolved_plan = Path(plan_path).expanduser().resolve()
    if not resolved_plan.is_file():
        raise FileNotFoundError(f"Plan file not found: {resolved_plan}")

    root = Path(repo_root).expanduser().resolve() if repo_root is not None else Path.cwd()
    content = resolved_plan.read_text(encoding="utf-8")
    title, phases = _extract_title_and_phases(content, resolved_plan.stem)
    resolved_roadmap_ids = _normalize_roadmap_ids(roadmap_ids, content)
    plan_path_str = str(resolved_plan)

    ensure_bootstrapped(root)
    doc_state = _extract_doc_state(content)
    raw_pri = priority if priority is not None else doc_state.get("priority")
    if raw_pri is not None and str(raw_pri).strip().upper() not in VALID_PRIORITIES:
        raise ValueError(f"Invalid priority '{raw_pri}' (expected one of {', '.join(VALID_PRIORITIES)})")

    existing_items = {it["id"]: it for it in list_items(root)}
    warnings: list[str] = []
    if not resolved_roadmap_ids:
        warnings.append("No roadmap_id linked (pass --roadmap-id <slug> or add roadmap_id to yaml doc-state)")
    elif existing_items:
        unknown = [rid for rid in resolved_roadmap_ids if rid not in existing_items]
        if unknown:
            warnings.append(f"Unknown roadmap_id(s) not found in state.db: {', '.join(unknown)}")

    try:
        spec_path = resolved_plan.relative_to(root).as_posix()
    except ValueError:
        spec_path = plan_path_str

    if len(resolved_roadmap_ids) == 1 and resolved_roadmap_ids[0] in existing_items:
        item_id = resolved_roadmap_ids[0]
    else:
        item_id = next(
            (it["id"] for it in existing_items.values() if it.get("spec_path") == spec_path),
            "",
        )
        if not item_id:
            item_id = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48] or "pipeline"

    prev = existing_items.get(item_id)
    prev_done = {
        str(p.get("title", "")).strip().lower(): bool(p.get("done"))
        for p in (prev.get("phases", []) if prev else [])
    }
    phase_objs = [{"title": p, "done": prev_done.get(p.strip().lower(), False)} for p in phases]

    linked_pri = next(
        (existing_items[rid]["priority"] for rid in resolved_roadmap_ids if rid in existing_items),
        None,
    )
    resolved_priority = (
        str(raw_pri).strip().upper()
        if raw_pri is not None
        else (prev["priority"] if prev else (linked_pri or "P1"))
    )
    parent_id = next(
        (rid for rid in resolved_roadmap_ids if rid in existing_items and rid != item_id),
        prev.get("parent_id") if prev else None,
    )
    status = (
        prev["status"]
        if (prev and prev.get("status") in ("active", "queued"))
        else "queued"
    )
    first_open = next((p["title"] for p in phase_objs if not p["done"]), phases[0])
    resume_prompt = f"Execute {first_open} of {title} ({spec_path})."

    upserted = upsert_item(
        root,
        id=item_id,
        title=title,
        kind="pipeline",
        status=status,
        priority=resolved_priority,
        parent_id=parent_id,
        phases=phase_objs,
        spec_path=spec_path,
        resume_prompt=resume_prompt,
        source="plan_register",
    )
    written = render_generated_views(root)
    return {
        "registered": True,
        "id": upserted["id"],
        "title": upserted["title"],
        "priority": upserted["priority"],
        "plan_path": plan_path_str,
        "spec_path": spec_path,
        "pipelines_path": str(root / ".agents" / "ACTIVE_PIPELINES.md"),
        "phases": phases,
        "roadmap_ids": resolved_roadmap_ids,
        "warnings": warnings,
        "files_written": written,
    }


def _handle_register(args: argparse.Namespace, is_json: bool) -> int:
    plan_path_raw = getattr(args, "plan_path", None)
    if not plan_path_raw:
        msg = "Missing plan_path"
        print(json.dumps({"registered": False, "error": msg}, indent=2) if is_json else "Usage: body plan register <plan_path> [--roadmap-id <slug>] [--json]")
        return 1

    plan_path = Path(plan_path_raw).expanduser().resolve()
    if not plan_path.is_file():
        msg = f"Plan file not found: {plan_path}"
        print(json.dumps({"registered": False, "error": msg}, indent=2) if is_json else msg)
        return 1

    pipelines_raw = getattr(args, "pipelines_path", None)
    repo_root = _resolve_repo_root(args, Path(pipelines_raw) if pipelines_raw else None)
    pipelines_path = (
        Path(pipelines_raw).expanduser()
        if pipelines_raw
        else (repo_root / ".agents" / "ACTIVE_PIPELINES.md")
    )

    content = plan_path.read_text(encoding="utf-8")
    title, phases = _extract_title_and_phases(content, plan_path.stem)
    roadmap_ids = _normalize_roadmap_ids(getattr(args, "roadmap_ids", None), content)
    plan_path_str = str(plan_path)

    # Preserve legacy Markdown registration when an explicit un-migrated --pipelines-path is targeted.
    if (
        pipelines_raw
        and not state_db_path(repo_root).is_file()
        and not is_generated_view(pipelines_path)
    ):
        pipelines_path.parent.mkdir(parents=True, exist_ok=True)
        warnings = _validate_roadmap_ids(roadmap_ids, pipelines_path)
        section_text = _build_milestone_section(
            title, plan_path_str, phases, date.today().isoformat(), roadmap_ids=roadmap_ids
        )
        doc = (
            pipelines_path.read_text(encoding="utf-8")
            if pipelines_path.is_file()
            else "# Active Workspace Pipelines\n\n---\n\n## Active Pipelines\n"
        )
        updated = _upsert_milestone_section(
            doc, title=title, plan_path_str=plan_path_str, section_text=section_text
        )
        updated = _sync_pipeline_state_yaml(
            updated, title=title, plan_path_str=plan_path_str, phases=phases, roadmap_ids=roadmap_ids
        )
        pipelines_path.write_text(updated, encoding="utf-8")
        payload = {
            "registered": True,
            "title": title,
            "plan_path": plan_path_str,
            "pipelines_path": str(pipelines_path),
            "phases": phases,
            "roadmap_ids": roadmap_ids,
            "warnings": warnings,
        }
        if is_json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Registered '{title}' ({len(phases)} phase(s)) -> {pipelines_path}")
            for w in warnings:
                print(f"WARNING: {w}")
        return 0

    try:
        payload = register_plan_to_state(
            plan_path,
            repo_root=repo_root,
            roadmap_ids=getattr(args, "roadmap_ids", None),
            priority=getattr(args, "priority", None),
        )
    except ValueError as exc:
        msg = str(exc)
        print(json.dumps({"registered": False, "error": msg}, indent=2) if is_json else msg)
        return 1

    if is_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Registered '{payload['title']}' [{payload['id']}] ({len(payload['phases'])} phase(s)) -> {state_db_path(repo_root)}")
        for w in payload["warnings"]:
            print(f"WARNING: {w}")
    return 0


def _parse_feature_flags(args: argparse.Namespace) -> list[str]:
    raw = getattr(args, "features", None)
    single_feat = getattr(args, "feature", None)
    if raw is None and single_feat:
        raw = [single_feat]
    out: list[str] = []
    for entry in raw or []:
        for tok in str(entry).split(","):
            clean = tok.strip()
            if clean and clean not in out:
                out.append(clean)
    return out


def _handle_next(args: argparse.Namespace, is_json: bool) -> int:
    t0 = time.perf_counter()
    repo_root = _resolve_repo_root(args)
    ensure_bootstrapped(repo_root)
    limit = max(1, int(getattr(args, "limit", 5) or 5))
    mode = str(getattr(args, "mode", "momentum") or "momentum")
    touched_paths = getattr(args, "touched_paths", None)
    show_costs = bool(getattr(args, "costs", False))
    items = get_next_items(repo_root, limit=limit, mode=mode, touched_paths=touched_paths)
    cost_data: dict[str, Any] | None = None
    if show_costs:
        with contextlib.suppress(ImportError, OSError, RuntimeError, ValueError, TypeError):
            from whole_body_compute.telemetry.roadmap_costs import (
                attribute_roadmap_costs,
            )

            cost_data = attribute_roadmap_costs(repo_root)
    compact: list[dict[str, Any]] = []
    for it in items:
        open_phases = [p["title"] for p in it.get("phases", []) if not p.get("done")]
        active_phase = open_phases[0] if open_phases else ""
        resume = it.get("resume_prompt") or (
            f"Execute {it['id']}: {active_phase}" if active_phase else it["title"]
        )
        row_obj: dict[str, Any] = {
            "id": it["id"],
            "priority": it["priority"],
            "status": it["status"],
            "title": it["title"],
            "active_phase": active_phase,
            "resume_prompt": resume,
            "spec_path": it.get("spec_path", ""),
            "pinned": bool(it.get("pinned", False)),
            "last_touched_at": it.get("last_touched_at", ""),
        }
        if show_costs and cost_data is not None:
            row_cost = ((cost_data.get("items") or {}).get(it["id"]) or {}).get("cost") or {}
            row_obj["cost"] = {
                "api_equiv_usd": float(row_cost.get("api_equiv_usd", 0.0)),
                "saved_usd": float(row_cost.get("saved_usd", 0.0)),
                "has_spend": bool(row_cost.get("has_spend", False)),
            }
        compact.append(row_obj)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload: dict[str, Any] = {"items": compact, "count": len(compact), "mode": mode, "elapsed_ms": elapsed_ms}
    if show_costs and cost_data is not None:
        payload["portfolio_costs"] = cost_data.get("portfolio_costs") or {}
    out_str = json.dumps(payload, separators=(",", ":"))
    if items:
        _emit_structured_next_event(repo_root, len(out_str.encode("utf-8")), elapsed_ms, items=items)
    if is_json:
        print(out_str)
    elif not compact:
        print("Queue clear (no ready unblocked items).")
    else:
        for row in compact:
            ph = f" | phase: {row['active_phase']}" if row["active_phase"] else ""
            cs = ""
            if show_costs and "cost" in row:
                cs = f" | ${row['cost']['api_equiv_usd']:.2f} eq / ${row['cost']['saved_usd']:.2f} saved"
            print(f"[{row['priority']}] {row['id']} ({row['status']}): {row['title']}{ph}{cs} | next: {row['resume_prompt']}")
        if show_costs and cost_data and isinstance(cost_data.get("portfolio_costs"), dict):
            pc = cost_data["portfolio_costs"]
            print(f"Portfolio: ${pc.get('attributed_api_equiv_usd', 0.0):.2f} attr / ${pc.get('attributed_saved_usd', 0.0):.2f} saved ({pc.get('basis', 'equiv_only')})")
    return 0


def _handle_spark(args: argparse.Namespace, is_json: bool) -> int:
    repo_root = _resolve_repo_root(args)
    ensure_bootstrapped(repo_root)
    title_or_id = str(getattr(args, "title_or_id", "") or "").strip()
    feats = _parse_feature_flags(args)
    try:
        item = spark_item(
            repo_root,
            title_or_id,
            paths=getattr(args, "paths", None),
            priority=str(getattr(args, "priority", "P1") or "P1"),
            pin=bool(getattr(args, "pin", False)),
            resume_prompt=str(getattr(args, "resume_prompt", "") or ""),
            feature_keys=feats or None,
        )
    except ValueError as exc:
        msg = str(exc).strip("\"'")
        print(json.dumps({"sparked": False, "error": msg}, indent=2) if is_json else msg)
        return 1
    written = render_generated_views(repo_root)
    if is_json:
        print(json.dumps({"sparked": True, "item": item, "files_written": written}, indent=2))
    else:
        print(f"Sparked '{item['id']}' ({item['priority']}, {item['status']})")
    return 0


def _handle_park(args: argparse.Namespace, is_json: bool) -> int:
    repo_root = _resolve_repo_root(args)
    ensure_bootstrapped(repo_root)
    item_id = str(getattr(args, "item_id", "") or "").strip()
    try:
        item = park_item(repo_root, item_id, unpin=not bool(getattr(args, "keep_pin", False)))
    except KeyError as exc:
        msg = str(exc).strip("\"'")
        print(json.dumps({"parked": False, "error": msg}, indent=2) if is_json else msg)
        return 1
    written = render_generated_views(repo_root)
    if is_json:
        print(json.dumps({"parked": True, "item": item, "files_written": written}, indent=2))
    else:
        print(f"Parked '{item['id']}' -> {item['status']}")
    return 0


def _handle_set(args: argparse.Namespace, is_json: bool) -> int:
    repo_root = _resolve_repo_root(args)
    ensure_bootstrapped(repo_root)
    item_id = str(getattr(args, "item_id", "") or "").strip()
    existing = get_item(repo_root, item_id)
    if existing is None:
        msg = f"Unknown work item '{item_id}'"
        print(json.dumps({"updated": False, "error": msg}, indent=2) if is_json else msg)
        return 1
    updates = {
        k: getattr(args, k)
        for k in ("status", "priority", "due_at", "spec_path", "resume_prompt", "pinned")
        if getattr(args, k, None) is not None
    }
    feats = _parse_feature_flags(args)
    if not updates and not feats:
        msg = "Specify at least one field to update (--status, --priority, --due, --spec, --resume-prompt, --pin/--unpin, --feature)"
        print(json.dumps({"updated": False, "error": msg}, indent=2) if is_json else msg)
        return 1
    updated = upsert_item(repo_root, existing, source="plan_cli", **updates) if updates else existing
    if feats:
        merged_feats = list(dict.fromkeys([*(updated.get("feature_keys") or []), *feats]))
        updated = set_item_features(repo_root, item_id, merged_feats, source="plan_cli")
    written = render_generated_views(repo_root)
    if is_json:
        print(json.dumps({"updated": True, "item": updated, "files_written": written}, indent=2))
    else:
        print(f"Updated '{updated['id']}' ({updated['priority']}, {updated['status']})")
    return 0


def _handle_phase_mutation(args: argparse.Namespace, is_json: bool, *, complete: bool) -> int:
    repo_root = _resolve_repo_root(args)
    ensure_bootstrapped(repo_root)
    item_id = str(getattr(args, "item_id", "") or "").strip()
    phase = getattr(args, "phase", None)
    receipt_ref = str(getattr(args, "receipt_ref", "") or "").strip()
    key = "done" if complete else "advanced"
    try:
        updated = (
            mark_done(repo_root, item_id, phase=phase, receipt_ref=receipt_ref, source="plan_cli")
            if complete
            else advance_phase(repo_root, item_id, phase=phase, source="plan_cli")
        )
    except (KeyError, ValueError) as exc:
        msg = str(exc).strip("\"'")
        print(json.dumps({key: False, "error": msg}, indent=2) if is_json else msg)
        return 1
    written = render_generated_views(repo_root)
    if is_json:
        print(json.dumps({key: True, "item": updated, "files_written": written}, indent=2))
    else:
        verb = "Marked" if complete else "Advanced"
        ref_note = f" ({updated['receipt_ref']})" if updated.get("receipt_ref") else ""
        print(f"{verb} '{updated['id']}' -> {updated['status']}{ref_note}")
    return 0


def _handle_done(args: argparse.Namespace, is_json: bool) -> int:
    return _handle_phase_mutation(args, is_json, complete=True)


def _handle_advance(args: argparse.Namespace, is_json: bool) -> int:
    return _handle_phase_mutation(args, is_json, complete=False)


def _handle_audit(args: argparse.Namespace, is_json: bool) -> int:
    repo_root = _resolve_repo_root(args)
    health = audit_state_health(repo_root)
    if is_json:
        print(json.dumps(health, indent=2))
    else:
        tag = "PASS" if health.get("ok") else "FAIL"
        print(f"{tag}: {health.get('total', 0)} items in {state_db_path(repo_root)}")
        for issue in health.get("issues", []):
            print(f"  - {issue}")
    return 0 if health.get("ok") else 1


def _copy_to_clipboard(text: str) -> bool:
    """Copy text to system clipboard (macOS pbcopy, Wayland/X11 fallback)."""
    import shutil
    import subprocess

    for cmd in (["pbcopy"], ["wl-copy"], ["xclip", "-selection", "clipboard"]):
        if shutil.which(cmd[0]):
            try:
                proc = subprocess.run(cmd, input=text, text=True, timeout=3.0, check=False)
                if proc.returncode == 0:
                    return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


def _handle_review(args: argparse.Namespace, is_json: bool) -> int:
    from whole_body_compute.telemetry.roadmap_review import (
        build_roadmap_review_dossier,
        render_roadmap_review_prompt,
    )

    repo_root = _resolve_repo_root(args)
    days = int(getattr(args, "days", 30) or 30)
    dossier = build_roadmap_review_dossier(repo_root, days=days)
    prompt = render_roadmap_review_prompt(dossier)
    copied = False
    if bool(getattr(args, "copy", False)):
        copied = _copy_to_clipboard(prompt)

    if is_json:
        out = {
            "ok": bool(dossier.get("ok", True)),
            "has_state_db": bool(dossier.get("has_state_db", False)),
            "copied": copied,
            "dossier": dossier,
            "prompt": prompt,
        }
        print(json.dumps(out, indent=2))
        return 0

    if bool(getattr(args, "copy", False)):
        lf = dossier.get("limiting_factor") or {}
        if copied:
            label = lf.get("label") or "unknown"
            align = lf.get("constraint_alignment_pct", 0.0)
            print(f"Copied Roadmap Review prompt to clipboard ({len(prompt)} chars).")
            if dossier.get("has_state_db"):
                print(f"Likely #1 Limiting Factor: {label} (Constraint Alignment: {align}%)")
            return 0
        print("Clipboard copy unavailable — printing prompt instead:\n")
    print(prompt)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Handle `body plan {check,register,start,next,spark,park,set,advance,done,audit,review}` subcommands."""
    from whole_body_compute.cli.commands.plan_start import handle_start

    action = getattr(args, "plan_action", None) or getattr(args, "action", None) or ""
    is_json = bool(getattr(args, "json", False))
    handlers = {
        "check": _handle_check,
        "register": _handle_register,
        "start": handle_start,
        "next": _handle_next,
        "spark": _handle_spark,
        "park": _handle_park,
        "set": _handle_set,
        "advance": _handle_advance,
        "done": _handle_done,
        "audit": _handle_audit,
        "review": _handle_review,
    }
    handler = handlers.get(action)
    if handler is not None:
        return handler(args, is_json)
    if is_json:
        print(json.dumps({"error": "Specify subcommand: check, register, start, next, spark, park, set, advance, done, audit, or review"}, indent=2))
    else:
        print("Usage: body plan {check,register,start,next,spark,park,set,advance,done,audit,review} ...")
    return 1
