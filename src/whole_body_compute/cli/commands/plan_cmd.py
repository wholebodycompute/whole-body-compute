"""Plan validation (`body plan check`) and pipeline registration (`body plan register`)."""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml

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
        label = re.sub(r"\*+", "", match.group(1)).strip()
        key = label.lower()
        if label and key not in seen:
            seen.add(key)
            phases.append(label)

    if not phases:
        for match in _PHASE_TABLE_RE.finditer(content):
            label = re.sub(r"\*+", "", match.group(1)).strip()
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
        f"### 📐 {title} (`{today_str}`){tag}",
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

    anchor = "## ⚡ Active Pipelines"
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


def _handle_register(args: argparse.Namespace, is_json: bool) -> int:
    plan_path_raw = getattr(args, "plan_path", None)
    if not plan_path_raw:
        msg = "Missing plan_path"
        print(json.dumps({"registered": False, "error": msg}, indent=2) if is_json else "Usage: body plan register <plan_path> [--pipelines-path <path>] [--json]")
        return 1

    plan_path = Path(plan_path_raw).expanduser().resolve()
    if not plan_path.is_file():
        msg = f"Plan file not found: {plan_path}"
        print(json.dumps({"registered": False, "error": msg}, indent=2) if is_json else msg)
        return 1

    pipelines_raw = getattr(args, "pipelines_path", None)
    pipelines_path = (
        Path(pipelines_raw).expanduser()
        if pipelines_raw
        else (Path.cwd() / ".agents" / "ACTIVE_PIPELINES.md")
    )
    pipelines_path.parent.mkdir(parents=True, exist_ok=True)

    content = plan_path.read_text(encoding="utf-8")
    title, phases = _extract_title_and_phases(content, plan_path.stem)
    roadmap_ids = _normalize_roadmap_ids(getattr(args, "roadmap_ids", None), content)
    warnings = _validate_roadmap_ids(roadmap_ids, pipelines_path)
    plan_path_str = str(plan_path)
    today_str = date.today().isoformat()
    section_text = _build_milestone_section(
        title, plan_path_str, phases, today_str, roadmap_ids=roadmap_ids
    )

    if pipelines_path.is_file():
        doc = pipelines_path.read_text(encoding="utf-8")
    else:
        doc = "# 🚦 Active Workspace Pipelines\n\n---\n\n## ⚡ Active Pipelines\n"

    updated = _upsert_milestone_section(
        doc,
        title=title,
        plan_path_str=plan_path_str,
        section_text=section_text,
    )
    updated = _sync_pipeline_state_yaml(
        updated,
        title=title,
        plan_path_str=plan_path_str,
        phases=phases,
        roadmap_ids=roadmap_ids,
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


def cmd_plan(args: argparse.Namespace) -> int:
    """Handle `body plan check` and `body plan register` subcommands."""
    action = getattr(args, "plan_action", None) or getattr(args, "action", None) or ""
    is_json = bool(getattr(args, "json", False))
    if action == "check":
        return _handle_check(args, is_json)
    if action == "register":
        return _handle_register(args, is_json)
    if is_json:
        print(json.dumps({"error": "Specify subcommand: check or register"}, indent=2))
    else:
        print("Usage: body plan {check,register} <plan_path> [--pipelines-path <path>] [--json]")
    return 1
