"""Atomic `body plan start` launch: register plan, mark active, and flush to execution thread."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

DEFAULT_EXECUTION_MODEL = "gemini-helium-medium"

_EXEC_MODEL_RE = re.compile(
    r"^\s*(?:[-*]\s*)?\*{0,2}Execution\s+Model\*{0,2}\s*:\s*\*{0,2}\s*`?([^`\n]+?)`?\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_MODEL_ALIASES: dict[str, str] = {
    "helium": "gemini-helium-medium",
    "helium-medium": "gemini-helium-medium",
    "helium medium": "gemini-helium-medium",
    "gemini helium (medium)": "gemini-helium-medium",
    "gemini-helium-medium": "gemini-helium-medium",
    "helium-low": "gemini-helium-low",
    "helium low": "gemini-helium-low",
    "gemini helium (low)": "gemini-helium-low",
    "gemini-helium-low": "gemini-helium-low",
    "helium-high": "gemini-helium-high",
    "helium high": "gemini-helium-high",
    "gemini helium (high)": "gemini-helium-high",
    "gemini-helium-high": "gemini-helium-high",
    "helium-xhigh": "gemini-helium-xhigh",
    "helium xhigh": "gemini-helium-xhigh",
    "gemini helium (xhigh)": "gemini-helium-xhigh",
    "gemini-helium-xhigh": "gemini-helium-xhigh",
    "neon-medium": "gemini-neon-medium",
    "gemini neon (medium)": "gemini-neon-medium",
    "neon-high": "gemini-neon-high",
    "gemini neon (high)": "gemini-neon-high",
    "carbon-medium": "gemini-carbon-medium",
    "gemini carbon (medium)": "gemini-carbon-medium",
    "carbon-high": "gemini-carbon-high",
    "gemini carbon (high)": "gemini-carbon-high",
}

_INHERIT_TOKENS = frozenset({"inherit", "same", "current", "auto"})


def normalize_execution_model(raw: str | None) -> str | None:
    """Normalize a user/plan model specifier into an Antigravity model ID (None = inherit)."""
    if raw is None:
        return None
    cleaned = raw.strip().strip("`").strip()
    # Strip trailing parenthetical notes like "(default)" or " - reason"
    cleaned = re.split(r"\s+(?:—|--|-)\s+", cleaned, maxsplit=1)[0].strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in _INHERIT_TOKENS:
        return None
    return _MODEL_ALIASES.get(low, cleaned)


def resolve_execution_model(
    plan_content: str,
    explicit_model: str | None = None,
) -> str | None:
    """Resolve execution thread model.

    Precedence:
      1. Explicit `--model` CLI flag (`inherit` -> None)
      2. Plan header `**Execution Model:** <model>` (`inherit` -> None)
      3. Environment `WBC_PLAN_EXEC_MODEL` / `WBC_EXEC_MODEL`
      4. Default: `gemini-helium-medium`
    """
    if explicit_model is not None and explicit_model.strip():
        return normalize_execution_model(explicit_model)

    m = _EXEC_MODEL_RE.search(plan_content[:4000])
    if m:
        raw_plan_model = m.group(1).strip()
        if raw_plan_model:
            return normalize_execution_model(raw_plan_model)

    env_model = (
        os.environ.get("WBC_PLAN_EXEC_MODEL")
        or os.environ.get("WBC_EXEC_MODEL")
        or ""
    ).strip()
    if env_model:
        return normalize_execution_model(env_model)

    return DEFAULT_EXECUTION_MODEL


def start_plan_and_flush(
    plan_path: Path | str,
    *,
    repo_root: Path | str | None = None,
    roadmap_ids: list[str] | None = None,
    priority: str | None = None,
    model: str | None = None,
    no_flush: bool = False,
    no_spawn: bool = False,
    no_submit: bool = False,
    spawn_app: str = "Antigravity",
    conv_id: str | None = None,
) -> dict[str, Any]:
    """Register a plan, activate it in `.agents/state.db`, and flush to a fresh execution thread."""
    from whole_body_compute.cli.commands.plan_cmd import register_plan_to_state
    from whole_body_compute.onboarding.work_state_store import (
        render_generated_views,
        upsert_item,
    )

    resolved_plan = Path(plan_path).expanduser().resolve()
    if not resolved_plan.is_file():
        raise FileNotFoundError(f"Plan file not found: {resolved_plan}")

    root = Path(repo_root).expanduser().resolve() if repo_root is not None else Path.cwd()
    content = resolved_plan.read_text(encoding="utf-8", errors="ignore")
    resolved_model = resolve_execution_model(content, explicit_model=model)

    reg = register_plan_to_state(
        resolved_plan,
        repo_root=root,
        roadmap_ids=roadmap_ids,
        priority=priority,
    )

    # Promote newly registered plan to `active` so `body plan next` and the new thread see it immediately.
    upsert_item(root, id=reg["id"], status="active", source="plan_start")
    render_generated_views(root)

    phases = list(reg.get("phases") or [])
    first_phase = phases[0] if phases else "Phase 1"
    goal = str(reg.get("title") or resolved_plan.stem)
    spec_path = str(reg.get("spec_path") or resolved_plan)
    milestone = f"Plan approved & registered ({reg['id']}, {len(phases)} phase(s))"
    next_step = f"Execute {first_phase} of {goal} ({spec_path})."

    flush_res: dict[str, Any] | None = None
    new_cid: str | None = None
    if not no_flush:
        from whole_body_compute.organs.cognitive_sentry import UltradianGlymphaticFlush

        flush_res = UltradianGlymphaticFlush.run_flush(
            conv_id=conv_id,
            goal=goal,
            milestone=milestone,
            next_step=next_step,
            artifacts=[str(resolved_plan)],
            auto_bridge=True,
            spawn_conversation=not no_spawn,
            spawn_app=spawn_app or "Antigravity",
            submit_spawned=not no_submit,
            model=resolved_model,
        )
        if isinstance(flush_res, dict):
            new_cid = flush_res.get("new_conversation_id") or (
                flush_res.get("bridge", {}).get("new_conversation_id")
                if isinstance(flush_res.get("bridge"), dict)
                else None
            )

    return {
        "started": True,
        "id": reg["id"],
        "title": goal,
        "status": "active",
        "priority": reg.get("priority"),
        "plan_path": str(resolved_plan),
        "spec_path": spec_path,
        "phases": phases,
        "execution_model": resolved_model or "inherit",
        "flushed": not no_flush,
        "new_conversation_id": new_cid,
        "warnings": list(reg.get("warnings") or []),
        "flush": flush_res,
    }


def handle_start(args: argparse.Namespace, is_json: bool) -> int:
    """CLI handler for `body plan start <plan_path>`."""
    plan_path_raw = getattr(args, "plan_path", None)
    if not plan_path_raw:
        msg = "Missing plan_path"
        print(
            json.dumps({"started": False, "error": msg}, indent=2)
            if is_json
            else "Usage: body plan start <plan_path> [--model gemini-helium-medium|inherit] [--no-flush] [--json]"
        )
        return 1

    repo_raw = getattr(args, "repo", None)
    repo_root = Path(repo_raw).expanduser().resolve() if repo_raw else Path.cwd()

    try:
        res = start_plan_and_flush(
            plan_path_raw,
            repo_root=repo_root,
            roadmap_ids=getattr(args, "roadmap_ids", None),
            priority=getattr(args, "priority", None),
            model=getattr(args, "model", None),
            no_flush=bool(getattr(args, "no_flush", False)),
            no_spawn=bool(getattr(args, "no_spawn", False)),
            no_submit=bool(getattr(args, "no_submit", False)),
            spawn_app=getattr(args, "spawn_app", "Antigravity") or "Antigravity",
            conv_id=getattr(args, "conv_id", None),
        )
    except (FileNotFoundError, ValueError) as exc:
        if is_json:
            print(json.dumps({"started": False, "error": str(exc)}, indent=2))
        else:
            print(f"[ERROR] {exc}")
        return 1

    if is_json:
        compact = {k: v for k, v in res.items() if k != "flush"}
        if isinstance(res.get("flush"), dict):
            compact["capsule_id"] = res["flush"].get("capsule_id")
            compact["spawned"] = bool(
                res["flush"].get("bridge", {}).get("spawned")
                if isinstance(res["flush"].get("bridge"), dict)
                else False
            )
        print(json.dumps(compact, indent=2))
        return 0

    print(
        f"[OK] Started plan `{res['id']}` ({res['title']}, {len(res['phases'])} phase(s)) "
        f"-> active in .agents/state.db"
    )
    if res["flushed"]:
        print(f"     Execution Model: {res['execution_model']}")
        if res.get("new_conversation_id"):
            cid = res["new_conversation_id"]
            print(f"     New Thread: [{cid}](conversation://{cid})")
        else:
            print("     Handoff prompt copied to clipboard (no live thread spawned).")
    else:
        print("     Skipped flush (--no-flush).")
    for w in res.get("warnings") or []:
        print(f"     [WARN] {w}")
    return 0
