"""Multi-harness zero-schema-bloat hook installer and status formatter (`body shield`)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from .constants import (
    BOT_ALIASES,
    DEFAULT_HOOK_SCRIPT,
    MULTI_HARNESS_TOOL_MATCHER,
    SUPPORTED_BOTS,
)


def resolve_shield_hook_command() -> str:
    """Resolve the zero-schema executable command for Organ 05 PreToolUse/PostToolUse hooks. # [direct-edit]"""
    import sys

    if os.name == "nt":
        hook_bin = shutil.which("body-immune-hook") or shutil.which("body-immune-hook.exe")
        if hook_bin:
            return f'"{hook_bin}"' if " " in hook_bin else hook_bin
        body_bin = shutil.which("body") or shutil.which("body.exe")
        if body_bin:
            q_body = f'"{body_bin}"' if " " in body_bin else body_bin
            return f"{q_body} immune-hook"
        q_py = f'"{sys.executable}"' if " " in sys.executable else sys.executable
        return f"{q_py} -m whole_body_compute.organs.immune"

    if DEFAULT_HOOK_SCRIPT.exists():
        return f"'{DEFAULT_HOOK_SCRIPT}'"
    hook_bin = shutil.which("body-immune-hook")
    if hook_bin:
        return f"'{hook_bin}'"
    body_bin = shutil.which("body")
    if body_bin:
        return f"'{body_bin}' immune-hook"
    return f"'{sys.executable}' -m whole_body_compute.organs.immune"


def _is_wbc_hook_entry(entry: Any) -> bool:
    """Return True if a hook config entry belongs to Whole Body Compute Organ 05."""
    raw = json.dumps(entry) if not isinstance(entry, str) else entry
    markers = (
        "body-immune-hook",
        "body_immune_hook",
        "immune-hook",
        "whole_body_compute.organs.immune",
        "whole-body-compute.organs.immune",
    )
    return any(m in raw for m in markers)


class ShieldInstaller:
    """
    Zero-Schema-Bloat Multi-Bot Hook Installer & Auditor (`body shield`).
    Wires ONLY `PreToolUse` and `PostToolUse` hooks (`whole_body_compute.organs.immune`)
    into target bot configuration files while preserving all existing user settings.
    """

    def __init__(
        self,
        workspace_dir: Path | str | None = None,
        home_dir: Path | str | None = None,
        hook_cmd: str | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir else Path.cwd().resolve()
        self.home_dir = Path(home_dir).resolve() if home_dir else Path.home().resolve()
        self.hook_cmd = hook_cmd or resolve_shield_hook_command()

    def _resolve_bot_config_path(self, bot_key: str, scope: str = "workspace") -> Path:
        canon = BOT_ALIASES.get(bot_key.strip().lower(), bot_key.strip().lower())
        spec = SUPPORTED_BOTS.get(canon)
        if not spec:
            raise ValueError(f"Unsupported bot '{bot_key}'. Choose from: {', '.join(SUPPORTED_BOTS.keys())}")
        base = self.home_dir if scope == "user" else self.workspace_dir
        rel = spec["user_rel"] if scope == "user" else spec["workspace_rel"]
        return base / rel

    def inspect_bot(self, bot_key: str, scope: str = "workspace") -> dict[str, Any]:
        """Inspect whether Organ 05 PreToolUse and PostToolUse hooks are installed for `bot_key`."""
        canon = BOT_ALIASES.get(bot_key.strip().lower(), bot_key.strip().lower())
        cfg_path = self._resolve_bot_config_path(canon, scope=scope)
        pre_installed = False
        post_installed = False
        existing_keys: list[str] = []
        active_path = cfg_path

        candidate_paths = [cfg_path]
        if scope == "workspace":
            if canon == "antigravity":
                candidate_paths.append(self.workspace_dir / ".agents" / "hooks.json")
                candidate_paths.append(self.home_dir / ".gemini" / "config" / "hooks.json")
            elif canon == "claude-code":
                candidate_paths.append(self.workspace_dir / ".claude" / "settings.local.json")
                candidate_paths.append(self.home_dir / ".claude" / "settings.json")
            elif canon in ("cursor", "codex"):
                candidate_paths.append(self.home_dir / SUPPORTED_BOTS[canon]["user_rel"])
        elif scope == "user":
            if canon == "antigravity":
                candidate_paths.append(self.home_dir / ".gemini" / "config" / "hooks.json")
            elif canon == "claude-code":
                candidate_paths.append(self.home_dir / ".claude" / "settings.local.json")

        for cand in candidate_paths:
            if not cand.is_file():
                continue
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if cand == cfg_path:
                        existing_keys = list(data.keys())
                    hooks_obj = data.get("hooks") if isinstance(data.get("hooks"), dict) else data
                    gate_obj = data.get("whole-body-immune-gate") if isinstance(data.get("whole-body-immune-gate"), dict) else {}
                    pre_list = (hooks_obj.get("PreToolUse") or []) + (gate_obj.get("PreToolUse") or [])
                    post_list = (hooks_obj.get("PostToolUse") or []) + (gate_obj.get("PostToolUse") or [])
                    c_pre = any(_is_wbc_hook_entry(item) for item in pre_list)
                    c_post = any(_is_wbc_hook_entry(item) for item in post_list)
                    if c_pre and c_post:
                        pre_installed = True
                        post_installed = True
                        active_path = cand
                        break
                    pre_installed = pre_installed or c_pre
                    post_installed = post_installed or c_post
            except Exception:  # noqa: BLE001, S110
                pass

        return {
            "bot": canon,
            "label": SUPPORTED_BOTS[canon]["label"],
            "scope": scope,
            "config_path": str(active_path),
            "file_exists": active_path.is_file(),
            "pre_tool_use": pre_installed,
            "post_tool_use": post_installed,
            "installed": bool(pre_installed and post_installed),
            "schema_tokens_added": 0,
            "preserved_keys": existing_keys,
        }  # [direct-edit]

    def status(
        self,
        bots: list[str] | None = None,
        scope: str = "workspace",
    ) -> dict[str, Any]:
        """Audit Organ 05 zero-token hook installation status across target bots."""
        target_bots = [
            BOT_ALIASES.get(b.strip().lower(), b.strip().lower())
            for b in (bots or list(SUPPORTED_BOTS.keys()))
        ]
        bot_reports: dict[str, dict[str, Any]] = {}
        for b in target_bots:
            if b in SUPPORTED_BOTS:
                bot_reports[b] = self.inspect_bot(b, scope=scope)

        installed_count = sum(1 for r in bot_reports.values() if r.get("installed"))
        return {
            "scope": scope,
            "workspace_dir": str(self.workspace_dir),
            "home_dir": str(self.home_dir),
            "hook_command": self.hook_cmd,
            "schema_tokens_added": 0,
            "installed_count": installed_count,
            "total_bots": len(bot_reports),
            "bots": bot_reports,
        }

    def install_bot(
        self,
        bot_key: str,
        scope: str = "workspace",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """
        Idempotently wire Organ 05 `PreToolUse` and `PostToolUse` hooks into a bot's JSON config
        without clobbering existing keys or non-WBC hooks.
        """
        canon = BOT_ALIASES.get(bot_key.strip().lower(), bot_key.strip().lower())
        cfg_path = self._resolve_bot_config_path(canon, scope=scope)

        if scope == "workspace":
            user_status = self.inspect_bot(canon, scope="user")
            if user_status.get("installed"):
                return {
                    "bot": canon,
                    "label": SUPPORTED_BOTS[canon]["label"],
                    "scope": scope,
                    "config_path": str(user_status["config_path"]),
                    "action": "already_wired_globally",
                    "dry_run": dry_run,
                    "pre_tool_use": True,
                    "post_tool_use": True,
                    "installed": True,
                    "schema_tokens_added": 0,
                    "preserved_keys": user_status.get("preserved_keys", []),
                }

        existing: dict[str, Any] = {}
        action = "created"
        if cfg_path.is_file():
            action = "updated"
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:  # noqa: BLE001
                existing = {}

        before_snapshot = json.dumps(existing, sort_keys=True)

        hooks_dict = existing.get("hooks")
        if not isinstance(hooks_dict, dict):
            hooks_dict = {}
            existing["hooks"] = hooks_dict

        pre_entry = {
            "matcher": MULTI_HARNESS_TOOL_MATCHER,
            "hooks": [
                {
                    "type": "command",
                    "command": self.hook_cmd,
                    "timeout": 10,
                }
            ],
        }
        post_entry = {
            "matcher": MULTI_HARNESS_TOOL_MATCHER,
            "hooks": [
                {
                    "type": "command",
                    "command": f"{self.hook_cmd} --phase post",
                    "timeout": 10,
                }
            ],
        }
        stop_entry = {
            "hooks": [
                {
                    "type": "command",
                    "command": f"{self.hook_cmd} --phase stop",
                    "timeout": 5,
                }
            ],
        }

        for phase_key, new_entry in (
            ("PreToolUse", pre_entry),
            ("PostToolUse", post_entry),
            ("Stop", stop_entry),
            ("SubagentStop", stop_entry),
        ):
            current_list = hooks_dict.get(phase_key)
            if not isinstance(current_list, list):
                current_list = []
            filtered = [item for item in current_list if not _is_wbc_hook_entry(item)]
            filtered.append(new_entry)
            hooks_dict[phase_key] = filtered

        after_snapshot = json.dumps(existing, sort_keys=True)
        if action == "updated" and before_snapshot == after_snapshot:
            action = "verified"

        if not dry_run and action in ("created", "updated"):
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
            if canon == "antigravity":
                global_agy_hooks_path = self.home_dir / ".gemini" / "config" / "hooks.json"
                skip_workspace_agy = False
                if scope != "user" and global_agy_hooks_path.is_file():
                    try:
                        global_agy = json.loads(global_agy_hooks_path.read_text(encoding="utf-8"))
                        if (
                            isinstance(global_agy, dict)
                            and isinstance(global_agy.get("whole-body-immune-gate"), dict)
                            and global_agy["whole-body-immune-gate"].get("enabled") is True
                        ):
                            skip_workspace_agy = True
                    except Exception:  # noqa: BLE001, S110
                        pass
                if not skip_workspace_agy:
                    agy_hooks_path = (
                        global_agy_hooks_path
                        if scope == "user"
                        else (self.workspace_dir / ".agents" / "hooks.json")
                    )
                    agy_existing: dict[str, Any] = {}
                    if agy_hooks_path.is_file():
                        try:
                            loaded_agy = json.loads(agy_hooks_path.read_text(encoding="utf-8"))
                            if isinstance(loaded_agy, dict):
                                agy_existing = loaded_agy
                        except Exception:  # noqa: BLE001
                            agy_existing = {}
                    gate_block = agy_existing.get("whole-body-immune-gate")
                    if not isinstance(gate_block, dict):
                        gate_block = {"enabled": True}
                        agy_existing["whole-body-immune-gate"] = gate_block
                    gate_block["enabled"] = True
                    gate_block["PreInvocation"] = [
                        {
                            "type": "command",
                            "command": f"{self.hook_cmd} --phase pre-invocation",
                            "timeout": 15,
                        }
                    ]
                    gate_block["PreToolUse"] = [pre_entry]
                    gate_block["PostToolUse"] = [post_entry]
                    gate_block["Stop"] = [
                        {
                            "type": "command",
                            "command": f"{self.hook_cmd} --phase stop",
                            "timeout": 5,
                        }
                    ]
                    gate_block.pop("SubagentStop", None)
                    agy_hooks_path.parent.mkdir(parents=True, exist_ok=True)
                    agy_hooks_path.write_text(json.dumps(agy_existing, indent=2) + "\n", encoding="utf-8")

        return {
            "bot": canon,
            "label": SUPPORTED_BOTS[canon]["label"],
            "scope": scope,
            "config_path": str(cfg_path),
            "action": action,
            "dry_run": dry_run,
            "pre_tool_use": True,
            "post_tool_use": True,
            "installed": True,
            "schema_tokens_added": 0,
            "preserved_keys": list(existing.keys()),
        }

    def install(
        self,
        bots: list[str] | None = None,
        scope: str = "workspace",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Install zero-token PreToolUse/PostToolUse hooks across requested bots. # [direct-edit]"""
        target_bots = [
            BOT_ALIASES.get(b.strip().lower(), b.strip().lower())
            for b in (bots or ["antigravity", "claude-code"])
        ]
        results: dict[str, dict[str, Any]] = {}
        for b in target_bots:
            if b not in SUPPORTED_BOTS:
                raise ValueError(f"Unsupported bot '{b}'. Supported: {', '.join(SUPPORTED_BOTS.keys())}")
            results[b] = self.install_bot(b, scope=scope, dry_run=dry_run)

        return {
            "scope": scope,
            "workspace_dir": str(self.workspace_dir),
            "home_dir": str(self.home_dir),
            "hook_command": self.hook_cmd,
            "dry_run": dry_run,
            "schema_tokens_added": 0,
            "installed_count": len(results),
            "total_bots": len(results),
            "bots": results,
        }


def install_shield_hooks(
    bots: list[str] | None = None,
    scope: str = "workspace",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Top-level helper to install Organ 05 hooks. # [direct-edit]"""
    installer = ShieldInstaller()
    return installer.install(bots=bots, scope=scope, dry_run=dry_run)


def format_shield_status(report: dict[str, Any]) -> str:
    """Render a human-readable status & wiring report for `body shield`."""
    scope = report.get("scope", "workspace")
    hook_cmd = report.get("hook_command", "")
    bots = report.get("bots") or {}
    installed_count = int(report.get("installed_count", 0))
    total_bots = int(report.get("total_bots", len(bots)))

    lines = [
        "🛡️  WHOLE BODY COMPUTE - THE BLOOD-BRAIN BARRIER SHIELD",
        "─" * 76,
        f"  • Scope:               {scope} ({report.get('workspace_dir', '')})",
        f"  • Hook Handler:        {hook_cmd}",
        "  • MCP Schema Bloat:    0 tokens (Pure OS/IDE PreToolUse & PostToolUse gate)",
        f"  • Active Harnesses:    {installed_count}/{total_bots} protected",
        "─" * 76,
    ]
    for bot_key, info in bots.items():
        status_icon = "✅ ACTIVE" if info.get("installed") else "⚪ UNWIRED"
        action_tag = f" [{info['action'].upper()}]" if "action" in info else ""
        pre_s = "Pre:✓" if info.get("pre_tool_use") else "Pre:✗"
        post_s = "Post:✓" if info.get("post_tool_use") else "Post:✗"
        lines.append(
            f"  • {info.get('label', bot_key):<28} {status_icon}{action_tag} ({pre_s}, {post_s})\n"
            f"    └─ {info.get('config_path', '')}"
        )
    lines.append("─" * 76)
    try:
        from whole_body_compute.local.reflex_gate import (
            REGISTERED_REFLEX_GATES,
            get_reflex_gate_status_summary,
        )

        rg_status = get_reflex_gate_status_summary()
        gates = rg_status.get("gates") or []
        min_s = int(rg_status.get("min_samples", 50))
        ws_repo_name = Path(str(report.get("workspace_dir") or Path.cwd())).name
        lines.append("⚡ Spinal Reflex Gates (Online Behavioral Distillation):")

        def _gate_sort_key(item: dict[str, Any]) -> tuple:
            st_rank = 0 if item.get("state") == "GRADUATED" else (1 if item.get("state") == "TRIPPED" else 2)
            repo_match = 0 if item.get("repo_key") in (ws_repo_name, "__global__") else 1
            return (st_rank, repo_match, -int(item.get("sample_count", 0)), str(item.get("gate_id", "")))

        by_gate: dict[str, list[dict[str, Any]]] = {}
        for g in gates:
            by_gate.setdefault(str(g.get("gate_id", "unknown")), []).append(g)

        displayed_rows: list[dict[str, Any]] = []
        shown_ids: set[str] = set()
        # Ensure at least the top row for every active gate_id is visible first
        for gid in sorted(by_gate.keys()):
            ranked = sorted(by_gate[gid], key=_gate_sort_key)
            displayed_rows.append(ranked[0])
            by_gate[gid] = ranked[1:]
            shown_ids.add(gid)

        remaining = [row for rem in by_gate.values() for row in rem]
        remaining.sort(key=_gate_sort_key)
        displayed_rows.extend(remaining[: max(0, 6 - len(displayed_rows))])

        for g in displayed_rows:
            st = str(g["state"])
            badge = "🟢 GRADUATED" if st == "GRADUATED" else ("🔴 TRIPPED" if st == "TRIPPED" else "🟡 SHADOW")
            cv_pct = float(g["cv_accuracy"]) * 100.0
            label = f"{g['gate_id']} [{g['repo_key']}]"
            lines.append(
                f"  • {label:<28} {badge} ({g['sample_count']}/{min_s} samples • CV:{cv_pct:.1f}% • misses:{g['consecutive_misses']})"
            )
        for reg_gate_id, wait_desc in REGISTERED_REFLEX_GATES:
            if reg_gate_id not in shown_ids:
                lines.append(
                    f"  • {reg_gate_id:<28} 🟡 SHADOW (0/{min_s} samples • {wait_desc})"
                )
        lines.append("─" * 76)
    except Exception:  # noqa: BLE001, S110
        pass
    lines.append(
        "💡 Tip: Run `body shield --install --all` to wire all bots, or `body savings` for live ROI receipt."
    )
    return "\n".join(lines)
