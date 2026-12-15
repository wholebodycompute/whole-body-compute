"""Read-only, hardware-aware local hygiene audit (`body hygiene`).

Generalizes the high-signal checks from WBC's pilot audits into a fast,
zero-mutation local self-check that works for any user (from 8 GB laptops to
24+ GB dev servers) and embeds cleanly into `body support-bundle`:

1. Hardware & RAM-tier profiling (<=12 GB constrained vs 13-23 GB mid vs >=24 GB).
2. Harness & MCP wiring (`~/.claude.json`, `~/.claude/settings.json`, Claude Desktop,
   Hermes profiles) - server keys & non-secret config flags only.
3. Instruction & memory bloat (`CLAUDE.md` / `AGENTS.md` > 32 KB, `~/.claude/projects/*/memory/`).
4. Git worktree hygiene (`git worktree list --porcelain`, merged+clean vs unmerged/dirty).
5. macOS `launchd` high-frequency pollers (`~/Library/LaunchAgents/*.plist` via `plistlib`).
6. Top repeated monster reads / god-files from Claude Code / Hermes digests.

Every impact line is derived strictly from the user's own measured local data
(file bytes, token counts, poll frequency, worktree counts, loadavg) - never
fabricated percentages.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.parsers.expat import ExpatError

# Thresholds
INSTRUCTION_FILE_WARN_BYTES = 32 * 1024  # 32 KB
MEMORY_DIR_WARN_FILES = 20
WORKTREE_SECONDARY_WARN = 5
WORKTREE_PRUNABLE_WARN = 3
LAUNCHD_FAST_INTERVAL_SEC = 600  # <= 10 minutes
AUTOCOMPACT_MAX_RECOMMENDED_PCT = 55
_MAX_WORKTREE_GIT_CHECKS = 80  # Keep audit fast even on 400+ worktree factories

_SAFE_LAUNCHD_PREFIXES = (
    "com.apple.",
    "com.wholebodycompute.",
    "com.voicefi.",
    "ai.hermes.",
    "homebrew.",
)


def _hash8(val: str) -> str:
    return hashlib.sha256(val.encode("utf-8", errors="ignore")).hexdigest()[:8]


def _fmt_tok(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"~{tokens / 1_000_000:.2f}M tok"
    if tokens >= 1_000:
        return f"~{tokens / 1_000:.1f}K tok"
    return f"~{tokens} tok"


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _detect_total_ram_gb() -> float | None:
    """Detect physical system RAM in GiB without heavy dependencies."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            ).strip()
            return round(int(out) / (1024**3), 1)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
            return round((pages * page_size) / (1024**3), 1)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _classify_ram_tier(total_ram_gb: float | None) -> str:
    if total_ram_gb is None:
        return "unknown"
    if total_ram_gb <= 12.0:
        return "constrained"
    if total_ram_gb < 24.0:
        return "mid"
    return "abundant"


def _collect_hardware_profile(
    *,
    total_ram_gb: float | None = None,
    loadavg: tuple[float, float, float] | None = None,
    cpu_count: int | None = None,
) -> dict[str, Any]:
    ram = total_ram_gb if total_ram_gb is not None else _detect_total_ram_gb()
    cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 4)
    if loadavg is not None:
        l1, l5, l15 = loadavg
    else:
        try:
            l1, l5, l15 = os.getloadavg()
        except (AttributeError, OSError):
            l1, l5, l15 = 0.0, 0.0, 0.0

    ram_tier = _classify_ram_tier(ram)
    load_warn_threshold = max(8.0, float(cpus) * 1.5)
    high_load = l1 > load_warn_threshold

    return {
        "total_ram_gb": ram,
        "ram_tier": ram_tier,
        "cpu_count": cpus,
        "loadavg_1m": round(float(l1), 2),
        "loadavg_5m": round(float(l5), 2),
        "loadavg_15m": round(float(l15), 2),
        "high_load": high_load,
        "flagged": high_load,
    }


def _has_wbc_scout_mcp(server_keys: Sequence[str]) -> bool:
    for key in server_keys:
        low = key.lower()
        if any(
            tok in low
            for tok in ("wbc-local-agents", "wbc_local_agents", "local_agents", "local-agents")
        ):
            return True
    return False


def _collect_harness_wiring(
    *,
    home_dir: Path,
    hermes_home: Path,
) -> dict[str, Any]:
    claude_json_path = home_dir / ".claude.json"
    claude_settings_path = home_dir / ".claude" / "settings.json"
    claude_desktop_path = (
        home_dir / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    )

    claude_json = _read_json_file(claude_json_path)
    claude_mcp_keys: list[str] = []
    if claude_json and isinstance(claude_json.get("mcpServers"), dict):
        claude_mcp_keys = sorted(str(k) for k in claude_json["mcpServers"])

    claude_settings = _read_json_file(claude_settings_path)
    autocompact_pct: int | None = None
    has_claude_hooks = False
    if claude_settings:
        env = claude_settings.get("env")
        if isinstance(env, dict):
            raw_pct = env.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE")
            if raw_pct is not None:
                try:
                    autocompact_pct = int(str(raw_pct).strip())
                except ValueError:
                    autocompact_pct = None
        hooks = claude_settings.get("hooks")
        if isinstance(hooks, dict) and bool(hooks):
            has_claude_hooks = True

    claude_desktop = _read_json_file(claude_desktop_path)
    desktop_mcp_keys: list[str] = []
    if claude_desktop and isinstance(claude_desktop.get("mcpServers"), dict):
        desktop_mcp_keys = sorted(str(k) for k in claude_desktop["mcpServers"])

    claude_code_present = (
        claude_json is not None
        or claude_settings is not None
        or (home_dir / ".claude" / "projects").is_dir()
    )
    claude_scout_wired = _has_wbc_scout_mcp(claude_mcp_keys)

    hermes_present = hermes_home.is_dir() and (
        (hermes_home / "state.db").is_file() or (hermes_home / "profiles").is_dir()
    )
    hermes_profiles_count = 0
    if (hermes_home / "profiles").is_dir():
        try:
            hermes_profiles_count = sum(
                1 for p in (hermes_home / "profiles").iterdir() if p.is_dir()
            )
        except OSError:
            hermes_profiles_count = 0

    issues: list[str] = []
    if claude_code_present:
        if autocompact_pct is None or autocompact_pct > AUTOCOMPACT_MAX_RECOMMENDED_PCT:
            issues.append("autocompact_unconfigured")
        if not claude_scout_wired:
            issues.append("claude_local_scout_missing")
        if not has_claude_hooks:
            issues.append("claude_hooks_missing")

    return {
        "claude_code_present": claude_code_present,
        "claude_mcp_servers": claude_mcp_keys,
        "claude_local_scout_wired": claude_scout_wired,
        "claude_autocompact_pct": autocompact_pct,
        "claude_hooks_present": has_claude_hooks,
        "claude_desktop_present": claude_desktop is not None,
        "claude_desktop_mcp_servers": desktop_mcp_keys,
        "hermes_present": hermes_present,
        "hermes_profiles_count": hermes_profiles_count,
        "issues": issues,
        "flagged": bool(issues),
    }


def _collect_instruction_and_memory_bloat(
    *,
    repo_dir: Path | None,
    claude_projects_dir: Path,
    anonymize_paths: bool = False,
) -> dict[str, Any]:
    oversized_instructions: list[dict[str, Any]] = []
    if repo_dir is not None and repo_dir.is_dir():
        candidates: list[Path] = []
        for name in ("CLAUDE.md", "AGENTS.md"):
            p = repo_dir / name
            if p.is_file():
                candidates.append(p)
        for sub_root in ("apps", "packages"):
            sr = repo_dir / sub_root
            if sr.is_dir():
                try:
                    for child in sorted(sr.iterdir()):
                        if child.is_dir():
                            for name in ("CLAUDE.md", "AGENTS.md"):
                                p = child / name
                                if p.is_file():
                                    candidates.append(p)
                except OSError:
                    pass

        for p in candidates:
            try:
                size_bytes = p.stat().st_size
            except OSError:
                continue
            if size_bytes > INSTRUCTION_FILE_WARN_BYTES:
                rel = str(p.relative_to(repo_dir))
                if anonymize_paths and "/" in rel:
                    rel = f"dir-{_hash8(str(p.parent))}/{p.name}"
                oversized_instructions.append(
                    {
                        "path": rel,
                        "size_bytes": size_bytes,
                        "size_kb": round(size_bytes / 1024.0, 1),
                        "est_tokens": max(1, size_bytes // 4),
                    }
                )

    memory_projects: list[dict[str, Any]] = []
    total_memory_files = 0
    if claude_projects_dir.is_dir():
        try:
            for proj in sorted(claude_projects_dir.iterdir()):
                mem_dir = proj / "memory"
                if not mem_dir.is_dir():
                    continue
                count = 0
                total_bytes = 0
                try:
                    for f in mem_dir.iterdir():
                        if f.is_file():
                            count += 1
                            try:
                                total_bytes += f.stat().st_size
                            except OSError:
                                pass
                except OSError:
                    continue
                total_memory_files += count
                if count > MEMORY_DIR_WARN_FILES:
                    label = f"proj-{_hash8(proj.name)}" if anonymize_paths else proj.name
                    mem_path_str = (
                        f"~/.claude/projects/{label}/memory"
                        if anonymize_paths
                        else f"~/.claude/projects/{proj.name}/memory"
                    )
                    memory_projects.append(
                        {
                            "project": label,
                            "memory_path": mem_path_str,
                            "file_count": count,
                            "total_bytes": total_bytes,
                            "size_kb": round(total_bytes / 1024.0, 1),
                            "est_tokens": max(1, total_bytes // 4),
                        }
                    )
        except OSError:
            pass

    memory_projects.sort(key=lambda x: x["file_count"], reverse=True)
    flagged = bool(oversized_instructions) or bool(memory_projects)

    return {
        "oversized_instructions": oversized_instructions,
        "bloated_memory_projects": memory_projects,
        "total_memory_files": total_memory_files,
        "flagged": flagged,
    }


def _collect_git_worktree_hygiene(
    *,
    repo_dir: Path | None,
    anonymize_paths: bool = False,
) -> dict[str, Any]:
    empty: dict[str, Any] = {
        "checked": False,
        "repo_path": "",
        "total_secondary": 0,
        "inspected": 0,
        "merged_clean": 0,
        "unmerged_or_dirty": 0,
        "missing_dir": 0,
        "sample_merged_clean": [],
        "sampled": False,
        "flagged": False,
    }
    if repo_dir is None or not repo_dir.is_dir():
        return empty

    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "worktree", "list", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return empty

    wts: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    for line in out.splitlines():
        if not line.strip():
            if cur:
                wts.append(cur)
                cur = {}
            continue
        k, _, v = line.partition(" ")
        cur[k] = v
    if cur:
        wts.append(cur)

    if len(wts) <= 1:
        return {**empty, "checked": True}

    primary_path = os.path.realpath(wts[0].get("worktree", ""))
    secondary = [w for w in wts[1:] if os.path.realpath(w.get("worktree", "")) != primary_path]

    base_ref = None
    for cand in ("origin/main", "main", "origin/master", "master"):
        rc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--verify", "--quiet", cand],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
            check=False,
        ).returncode
        if rc == 0:
            base_ref = cand
            break

    merged_clean = 0
    unmerged_or_dirty = 0
    missing_dir = 0
    sample_merged_clean: list[str] = []
    sampled = len(secondary) > _MAX_WORKTREE_GIT_CHECKS
    to_inspect = secondary[:_MAX_WORKTREE_GIT_CHECKS]

    for wt in to_inspect:
        wt_path = wt.get("worktree", "")
        if not wt_path or not os.path.isdir(wt_path):
            missing_dir += 1
            continue
        head = wt.get("HEAD", "")
        is_merged = False
        if base_ref and head:
            try:
                is_merged = (
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            str(repo_dir),
                            "merge-base",
                            "--is-ancestor",
                            head,
                            base_ref,
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=0.5,
                        check=False,
                    ).returncode
                    == 0
                )
            except subprocess.SubprocessError:
                is_merged = False

        is_dirty = True
        try:
            st = subprocess.check_output(
                ["git", "-C", wt_path, "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=0.5,
            ).strip()
            is_dirty = bool(st)
        except (OSError, subprocess.SubprocessError):
            is_dirty = True

        if is_merged and not is_dirty:
            merged_clean += 1
            if len(sample_merged_clean) < 3:
                sample_merged_clean.append(
                    f"wt-{_hash8(wt_path)}" if anonymize_paths else wt_path
                )
        else:
            unmerged_or_dirty += 1

    flagged = (
        len(secondary) > WORKTREE_SECONDARY_WARN
        or merged_clean >= WORKTREE_PRUNABLE_WARN
        or missing_dir > 0
    )
    return {
        "checked": True,
        "repo_path": f"repo-{_hash8(str(repo_dir))}" if anonymize_paths else str(repo_dir),
        "total_secondary": len(secondary),
        "inspected": len(to_inspect),
        "merged_clean": merged_clean,
        "unmerged_or_dirty": unmerged_or_dirty,
        "missing_dir": missing_dir,
        "sample_merged_clean": sample_merged_clean,
        "sampled": sampled,
        "flagged": flagged,
    }


def _collect_launchd_pollers(
    *,
    launch_agents_dir: Path,
    anonymize_paths: bool = False,
) -> dict[str, Any]:
    if not launch_agents_dir.is_dir():
        return {
            "checked": False,
            "total_agents": 0,
            "total_fast_polls_per_day": 0,
            "fast_pollers": [],
            "flagged": False,
        }

    total_agents = 0
    fast_pollers: list[dict[str, Any]] = []
    try:
        plists = sorted(launch_agents_dir.glob("*.plist"))
    except OSError:
        plists = []

    for p in plists:
        total_agents += 1
        try:
            with p.open("rb") as fh:
                data = plistlib.load(fh)
        except (OSError, ValueError, plistlib.InvalidFileException, ExpatError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("Disabled") is True:
            continue

        raw_interval = data.get("StartInterval")
        if (
            isinstance(raw_interval, (int, float))
            and 0 < int(raw_interval) <= LAUNCHD_FAST_INTERVAL_SEC
        ):
            interval_sec = int(raw_interval)
            raw_label = str(data.get("Label") or p.stem)
            if anonymize_paths and not raw_label.startswith(_SAFE_LAUNCHD_PREFIXES):
                label = f"agent-{_hash8(raw_label)}"
                plist_display = f"~/Library/LaunchAgents/{label}.plist"
            else:
                label = raw_label
                plist_display = f"~/Library/LaunchAgents/{p.name}"
            fast_pollers.append(
                {
                    "label": label,
                    "plist_path": plist_display,
                    "interval_sec": interval_sec,
                    "runs_per_day": max(1, 86400 // interval_sec),
                }
            )

    fast_pollers.sort(key=lambda x: x["interval_sec"])
    total_polls = sum(x["runs_per_day"] for x in fast_pollers)
    return {
        "checked": True,
        "total_agents": total_agents,
        "total_fast_polls_per_day": total_polls,
        "fast_pollers": fast_pollers[:15],
        "flagged": bool(fast_pollers),
    }


def _summarize_god_files(
    top_context_hogs: Sequence[dict[str, Any]] | None,
    *,
    anonymize_paths: bool = False,
) -> dict[str, Any]:
    hogs: list[dict[str, Any]] = []
    for h in top_context_hogs or []:
        if not isinstance(h, dict):
            continue
        reads = int(h.get("reads") or 0)
        size_bytes = int(h.get("size_bytes") or h.get("max_bytes") or 0)
        total_bytes = int(h.get("total_bytes") or (reads * size_bytes))
        if reads < 2 and size_bytes < 16 * 1024:
            continue
        name = str(h.get("basename") or h.get("path") or "unknown")
        if anonymize_paths:
            fclass = str(h.get("file_class") or "file")
            ext = Path(name).suffix
            name = f"{fclass}-{_hash8(name)}{ext}"
        hogs.append(
            {
                "name": name,
                "reads": reads,
                "size_bucket": str(h.get("size_bucket") or "unknown"),
                "file_class": str(h.get("file_class") or "unknown"),
                "est_raw_tokens": max(0, total_bytes // 4),
            }
        )
    hogs = hogs[:5]
    return {
        "count": len(hogs),
        "top_files": hogs,
        "flagged": bool(hogs),
    }


def _build_recommendations(
    *,
    hardware: dict[str, Any],
    wiring: dict[str, Any],
    bloat: dict[str, Any],
    worktrees: dict[str, Any],
    launchd: dict[str, Any],
    god_files: dict[str, Any],
    claude_digest_stats: dict[str, Any] | None = None,
    registry_sync: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    recs: list[dict[str, str]] = []
    ram_tier = hardware.get("ram_tier", "unknown")
    stats = claude_digest_stats or {}
    sessions_n = int(stats.get("sessions_analyzed") or 0)
    max_turns = int(stats.get("max_session_turns") or 0)

    # Combine Claude Code wiring fixes cleanly if both are missing
    missing_ac = "autocompact_unconfigured" in wiring.get("issues", [])
    missing_scout = "claude_local_scout_missing" in wiring.get("issues", [])

    if missing_ac:
        if sessions_n > 0 and max_turns > 0:
            impact = (
                f"Measured: longest recent Claude session hit {max_turns} turns "
                f"across {sessions_n} session(s); 40% cap compacts before runaway cache_read."
            )
        else:
            impact = (
                "Measured: CLAUDE_AUTOCOMPACT_PCT_OVERRIDE is currently unset in "
                "~/.claude/settings.json (default waits until ~95% context)."
            )
        recs.append(
            {
                "priority": "high",
                "id": "enable_autocompact",
                "title": "Enable Claude Code marathon auto-compaction (40%)",
                "impact": impact,
                "detail": "Sets CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=40 in ~/.claude/settings.json.",
                "command": "body begin",
                "agent_task": (
                    "Set env.CLAUDE_AUTOCOMPACT_PCT_OVERRIDE='40' in ~/.claude/settings.json "
                    "(or run `body begin`) so long Claude Code sessions compact early."
                ),
            }
        )

    if missing_scout:
        if ram_tier == "constrained":
            detail = (
                "On <=12 GB RAM, wire wbc-local-agents-mcp for zero-RAM Tier A SQLite "
                "symbols.db FTS5 slicing + body flush (avoid resident 14B Ollama models)."
            )
        elif ram_tier == "abundant":
            detail = (
                "With >=24 GB RAM, wire wbc-local-agents-mcp for FTS5 symbols.db + a "
                "pinned local Metal scout model (e.g. 14B) at $0.00."
            )
        else:
            detail = (
                "Wire wbc-local-agents-mcp into ~/.claude.json to deflect >800L reads "
                "to local FTS5 / lightweight Metal scout."
            )
        configured = len(wiring.get("claude_mcp_servers", []))
        impact = (
            f"Measured: {configured} MCP server(s) in ~/.claude.json, 0 local_scout "
            f"servers wired ({hardware.get('total_ram_gb') or '?'} GB {ram_tier} tier)."
        )
        recs.append(
            {
                "priority": "high",
                "id": "wire_local_scout",
                "title": "Wire wbc-local-agents-mcp into Claude Code",
                "impact": impact,
                "detail": detail,
                "command": "body begin",
                "agent_task": (
                    "Register `wbc-local-agents-mcp` in ~/.claude.json (via `body begin`) "
                    "so >800L reads deflect to local_scout."
                ),
            }
        )

    if bloat.get("oversized_instructions"):
        top = bloat["oversized_instructions"][0]
        recs.append(
            {
                "priority": "high",
                "id": "trim_instruction_file",
                "title": f"Trim oversized instruction file ({top['path']})",
                "impact": (
                    f"Measured: {top['size_kb']} KB ({_fmt_tok(top['est_tokens'])} injected "
                    "on every turn; target <25 KB / ~6K tok)."
                ),
                "detail": "Split reference tables/logs out of the root instruction file into on-demand docs.",
                "command": "",
                "agent_task": (
                    f"Trim `{top['path']}` from {top['size_kb']} KB down to <25 KB by moving "
                    "deep reference sections into linked docs while keeping core rules intact."
                ),
            }
        )

    if bloat.get("bloated_memory_projects"):
        top_m = bloat["bloated_memory_projects"][0]
        mem_path = top_m["memory_path"]
        recs.append(
            {
                "priority": "medium",
                "id": "collapse_memory_files",
                "title": f"Consolidate {top_m['file_count']} Claude memory/ files",
                "impact": (
                    f"Measured: {top_m['file_count']} files totaling {top_m['size_kb']} KB "
                    f"({_fmt_tok(top_m['est_tokens'])}) in {mem_path}."
                ),
                "detail": "Archive stale/overlapping runbooks and keep <10 concise topic files.",
                "command": f"ls -ltS {mem_path} | head -n 20",
                "agent_task": (
                    f"Audit `{mem_path}` ({top_m['file_count']} files, {top_m['size_kb']} KB): "
                    "merge overlapping runbooks, archive stale notes, and reduce to <=10 concise files."
                ),
            }
        )

    if worktrees.get("flagged"):
        total_sec = int(worktrees["total_secondary"])
        merged_n = int(worktrees["merged_clean"])
        missing_n = int(worktrees["missing_dir"])
        inspected_n = int(worktrees.get("inspected") or total_sec)
        sampled_note = f" (in first {inspected_n} checked)" if worktrees.get("sampled") else ""

        parts = [f"{total_sec} secondary"]
        if merged_n:
            parts.append(f"{merged_n} merged+clean{sampled_note}")
        if missing_n:
            parts.append(f"{missing_n} missing/prunable")

        if missing_n > 0 and merged_n == 0:
            cmd = "git worktree prune"
        elif worktrees.get("sample_merged_clean"):
            first_wt = shlex.quote(worktrees["sample_merged_clean"][0])
            cmd = f"git worktree remove {first_wt}"
        else:
            cmd = "git worktree list"

        recs.append(
            {
                "priority": "medium",
                "id": "prune_worktrees",
                "title": f"Clean up stale git worktrees ({', '.join(parts)})",
                "impact": (
                    f"Measured: {total_sec} secondary worktrees in repo "
                    f"({merged_n} merged+clean{sampled_note}, {missing_n} missing dirs)."
                ),
                "detail": (
                    "Remove merged+clean worktrees (keep <=5 active); run `git worktree prune` "
                    "only for missing-directory entries."
                ),
                "command": cmd,
                "agent_task": (
                    f"In `{worktrees.get('repo_path') or '.'}`, list all merged+clean secondary "
                    f"git worktrees ({total_sec} total) and remove them safely after confirming "
                    "`git status --porcelain` is empty, leaving unmerged/dirty worktrees untouched."
                ),
            }
        )

    if launchd.get("flagged"):
        fast = launchd.get("fast_pollers", [])
        polls_day = int(launchd.get("total_fast_polls_per_day") or 0)
        first_plist = fast[0]["plist_path"] if fast else "~/Library/LaunchAgents/<label>.plist"
        recs.append(
            {
                "priority": "high" if hardware.get("high_load") else "medium",
                "id": "trim_launchd_pollers",
                "title": f"Disable or slow {len(fast)} fast launchd poller(s) (<=10m)",
                "impact": (
                    f"Measured: {polls_day:,} scheduled runs/day across {len(fast)} agent(s); "
                    f"current loadavg {hardware.get('loadavg_1m', 0.0)} on "
                    f"{hardware.get('cpu_count', 0)} cores."
                ),
                "detail": "Move 10m polling loops to event triggers or longer intervals (>=1h).",
                "command": f"launchctl bootout gui/$(id -u) {first_plist}",
                "agent_task": (
                    "Inspect the fast launchd pollers ("
                    + ", ".join(f"{p['label']} ({p['interval_sec']}s)" for p in fast[:5])
                    + ") and recommend which to disable via `launchctl bootout` or slow to >=3600s."
                ),
            }
        )

    if god_files.get("flagged"):
        top_g = god_files["top_files"][0]
        tok_part = (
            f" ({_fmt_tok(top_g['est_raw_tokens'])} raw)"
            if top_g.get("est_raw_tokens", 0) > 0
            else ""
        )
        recs.append(
            {
                "priority": "low",
                "id": "split_god_files",
                "title": f"Slice or split {top_g['name']} ({top_g['reads']}x reads)",
                "impact": (
                    f"Measured: {top_g['name']} read {top_g['reads']}x in window "
                    f"({top_g['size_bucket']}){tok_part}."
                ),
                "detail": "Use targeted line/symbol slices or split monoliths >500L into focused modules.",
                "command": f"body scout {top_g['name']}",
                "agent_task": (
                    f"Propose a clean module split for `{top_g['name']}` (read {top_g['reads']}x "
                    "in recent sessions) so agents only read targeted <300L modules."
                ),
            }
        )

    if ram_tier == "constrained" and hardware.get("high_load"):
        recs.append(
            {
                "priority": "high",
                "id": "ram_constrained_load",
                "title": f"High load on {hardware['total_ram_gb']} GB RAM",
                "impact": (
                    f"Measured: loadavg {hardware['loadavg_1m']} on "
                    f"{hardware['total_ram_gb']} GB RAM / {hardware['cpu_count']} cores."
                ),
                "detail": (
                    "Avoid heavy resident local LLMs on <=12 GB Macs; stick to "
                    "zero-RAM FTS5 slicing, body flush, and body commit."
                ),
                "command": "body doctor",
                "agent_task": "",
            }
        )

    if (registry_sync or {}).get("flagged"):
        issues = list((registry_sync or {}).get("issues") or [])
        recs.append(
            {
                "priority": "medium",
                "id": "reconcile_registries",
                "title": f"Sync stale `.agents/` registries ({len(issues)} issue(s))",
                "impact": "; ".join(issues[:3]),
                "detail": "Stamp completed roadmap/launch links and archive old COMPLETED pipelines (<120L).",
                "command": "body hygiene --fix",
                "agent_task": "Run `body hygiene --fix` to reconcile `.agents/` registries.",
            }
        )

    priority_order = {"high": 0, "medium": 1, "low": 2}
    recs.sort(key=lambda r: priority_order.get(r["priority"], 9))
    return recs


def collect_hygiene_audit(
    *,
    days: int = 7,
    repo_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
    claude_projects_dir: Path | str | None = None,
    hermes_home: Path | str | None = None,
    launch_agents_dir: Path | str | None = None,
    anonymize_paths: bool = False,
    precomputed_hogs: Sequence[dict[str, Any]] | None = None,
    total_ram_gb: float | None = None,
    loadavg: tuple[float, float, float] | None = None,
    cpu_count: int | None = None,
) -> dict[str, Any]:
    """Run all read-only local hygiene checks and return a structured report."""
    resolved_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    resolved_claude_projects = (
        Path(claude_projects_dir).expanduser()
        if claude_projects_dir is not None
        else (resolved_home / ".claude" / "projects")
    )
    resolved_hermes_home = (
        Path(hermes_home).expanduser()
        if hermes_home is not None
        else (resolved_home / ".hermes")
    )
    resolved_launch_agents = (
        Path(launch_agents_dir).expanduser()
        if launch_agents_dir is not None
        else (resolved_home / "Library" / "LaunchAgents")
    )
    resolved_repo = Path(repo_dir).expanduser() if repo_dir is not None else None

    hardware = _collect_hardware_profile(
        total_ram_gb=total_ram_gb,
        loadavg=loadavg,
        cpu_count=cpu_count,
    )
    wiring = _collect_harness_wiring(
        home_dir=resolved_home,
        hermes_home=resolved_hermes_home,
    )
    bloat = _collect_instruction_and_memory_bloat(
        repo_dir=resolved_repo,
        claude_projects_dir=resolved_claude_projects,
        anonymize_paths=anonymize_paths,
    )
    worktrees = _collect_git_worktree_hygiene(
        repo_dir=resolved_repo,
        anonymize_paths=anonymize_paths,
    )
    launchd = _collect_launchd_pollers(
        launch_agents_dir=resolved_launch_agents,
        anonymize_paths=anonymize_paths,
    )

    hogs_input = precomputed_hogs
    claude_digest_stats: dict[str, Any] = {}
    if hogs_input is None and resolved_claude_projects.is_dir():
        try:
            from whole_body_compute.finops.harness_digest import (
                build_claude_code_digest,
            )

            digest = build_claude_code_digest(
                days=max(1, int(days)),
                claude_dir=resolved_claude_projects,
            )
            if isinstance(digest, dict):
                hogs_input = digest.get("top_context_hogs") or []
                top_sess = digest.get("top_sessions") or []
                max_turns = max(
                    (int(s.get("turns") or s.get("api_calls") or 0) for s in top_sess if isinstance(s, dict)),
                    default=0,
                )
                claude_digest_stats = {
                    "sessions_analyzed": int(digest.get("sessions_analyzed") or len(top_sess)),
                    "max_session_turns": max_turns,
                }
        except (OSError, ValueError, ImportError, RuntimeError):
            hogs_input = []

    god_files = _summarize_god_files(hogs_input, anonymize_paths=anonymize_paths)
    registry_sync: dict[str, Any] = {
        "checked": False,
        "flagged": False,
        "issues": [],
    }
    if resolved_repo is not None:
        try:
            from whole_body_compute.onboarding.registry_sync import (
                audit_registry_hygiene,
            )

            registry_sync = audit_registry_hygiene(resolved_repo)
        except (OSError, ValueError, ImportError, RuntimeError):
            registry_sync = {"checked": False, "flagged": False, "issues": []}
    recommendations = _build_recommendations(
        hardware=hardware,
        wiring=wiring,
        bloat=bloat,
        worktrees=worktrees,
        launchd=launchd,
        god_files=god_files,
        claude_digest_stats=claude_digest_stats,
        registry_sync=registry_sync,
    )

    checks_total = 6 + (1 if registry_sync.get("checked") else 0)
    flagged_checks = sum(
        1
        for sec in (hardware, wiring, bloat, worktrees, launchd, god_files, registry_sync)
        if sec.get("flagged")
    )

    report: dict[str, Any] = {
        "schema_version": 1,
        "window_days": max(1, int(days)),
        "flagged_checks": flagged_checks,
        "checks_total": checks_total,
        "checks_passed": max(0, checks_total - flagged_checks),
        "checks_warn": flagged_checks,
        "hardware": hardware,
        "wiring": wiring,
        "instruction_bloat": bloat,
        "worktrees": worktrees,
        "launchd_pollers": launchd,
        "god_files": god_files,
        "registry_sync": registry_sync,
        "recommendations": recommendations,
    }
    score, grade = compute_hygiene_score(report)
    report["hygiene_score"] = score
    report["grade"] = grade
    return report


def compute_hygiene_score(report: dict[str, Any]) -> tuple[int, str]:
    """Compute deterministic 0-100 Hygiene Score and letter grade from measured findings."""
    recs = report.get("recommendations") or []
    flagged_checks = int(report.get("flagged_checks") or 0)
    penalty_map = {"high": 18, "medium": 10, "low": 5}
    penalty = sum(penalty_map.get(str(r.get("priority", "")).lower(), 8) for r in recs)
    if flagged_checks > 0 and penalty == 0:
        penalty = flagged_checks * 10
    score = max(0, min(100, 100 - penalty))
    if score >= 90:
        grade = "A"
    elif score >= 75:
        grade = "B"
    elif score >= 60:
        grade = "C"
    else:
        grade = "D"
    return score, grade


_MACOS_SYSTEM_ROOT_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})


def _find_symlink_in_chain(path: Path) -> Path | None:
    """Return the first symlink in `path` or its parent ancestors (ignoring macOS /var,/tmp,/etc root links)."""
    if path.is_symlink():
        return path
    if path.parent.is_symlink():
        return path.parent
    for anc in path.parents:
        if os.name == "posix" and sys.platform == "darwin" and str(anc) in _MACOS_SYSTEM_ROOT_SYMLINKS:
            continue
        if anc.is_symlink():
            return anc
    return None


def _atomic_write_text_0600(target_path: Path, content: str) -> None:
    """Atomically write UTF-8 text with 0o600 permissions via mkstemp + os.replace."""
    sym = _find_symlink_in_chain(target_path)
    if sym is not None:
        raise ValueError(f"Refusing to write through symlink: {sym}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if _find_symlink_in_chain(target_path.parent) is not None:
        raise ValueError(f"Refusing to write into symlinked parent: {target_path.parent}")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        if target_path.is_symlink():
            raise ValueError(f"Refusing to replace symlink target: {target_path}")
        os.replace(tmp_path, target_path)
        os.chmod(target_path, 0o600)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_backup_0600(target_path: Path) -> Path:
    """Create an atomic `<file>.bak` backup with 0o600 permissions."""
    sym = _find_symlink_in_chain(target_path)
    if sym is not None:
        raise ValueError(f"Refusing to back up through symlink: {sym}")
    backup_path = target_path.with_name(f"{target_path.name}.bak")
    if backup_path.is_symlink():
        raise ValueError(f"Refusing symlinked backup target: {backup_path}")
    raw_bytes = target_path.read_bytes()
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{backup_path.name}.",
        suffix=".tmp",
        dir=str(backup_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw_bytes)
        if backup_path.is_symlink():
            raise ValueError(f"Refusing symlinked backup target: {backup_path}")
        os.replace(tmp_path, backup_path)
        os.chmod(backup_path, 0o600)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return backup_path


def _resolve_wbc_local_agents_mcp_entry() -> dict[str, Any]:
    """Return the canonical `wbc-local-agents-mcp` MCP server definition."""
    mcp_bin = shutil.which("wbc-local-agents-mcp")
    if mcp_bin:
        return {"command": mcp_bin, "args": []}
    py_bin = sys.executable or shutil.which("python3") or "python3"
    return {"command": py_bin, "args": ["-m", "whole_body_compute.mcp.local_agents_server"]}


def _load_json_dict_strict(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read an existing JSON object file, returning `(data, error_reason)`."""
    if not path.exists():
        return {}, None
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return {}, None
        loaded = json.loads(raw)
    except (OSError, ValueError):
        return None, "invalid_json_preserved"
    if not isinstance(loaded, dict):
        return None, "invalid_json_preserved"
    return loaded, None


def apply_hygiene_fixes(
    repo_dir: Path | str | None = None,
    *,
    dry_run: bool = False,
    home_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Safely apply non-destructive local hygiene fixes with atomic `.bak` backups.

    Actions:
      1. Wire `wbc-local-agents-mcp` into `~/.claude.json` if missing.
      2. Set `env.CLAUDE_AUTOCOMPACT_PCT_OVERRIDE = "40"` in `~/.claude/settings.json` if unset.
      3. Run `git worktree prune` (stale metadata for deleted dirs only; never removes live dirs).
    """
    resolved_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    resolved_repo = Path(repo_dir).expanduser() if repo_dir is not None else None

    claude_json_path = resolved_home / ".claude.json"
    claude_dir = resolved_home / ".claude"
    claude_settings_path = claude_dir / "settings.json"
    claude_present = claude_json_path.is_file() or claude_settings_path.is_file() or claude_dir.is_dir()

    actions: list[dict[str, Any]] = []
    backups: list[str] = []

    # 1. Auto-wire missing `wbc-local-agents-mcp` in ~/.claude.json
    if not claude_present:
        actions.append(
            {
                "id": "wire_local_scout",
                "status": "skipped",
                "changed": False,
                "target": str(claude_json_path),
                "backup_path": None,
                "detail": "Claude Code config directory not present; skipped.",
            }
        )
    elif (
        _find_symlink_in_chain(claude_json_path) is not None
        or claude_json_path.with_name(f"{claude_json_path.name}.bak").is_symlink()
    ):
        actions.append(
            {
                "id": "wire_local_scout",
                "status": "skipped",
                "changed": False,
                "target": str(claude_json_path),
                "backup_path": None,
                "detail": "symlink_refused",
            }
        )
    else:
        existed = claude_json_path.is_file()
        cfg, err = _load_json_dict_strict(claude_json_path)
        if err is not None or cfg is None:
            actions.append(
                {
                    "id": "wire_local_scout",
                    "status": "skipped",
                    "changed": False,
                    "target": str(claude_json_path),
                    "backup_path": None,
                    "detail": err or "invalid_json_preserved",
                }
            )
        else:
            servers = cfg.get("mcpServers")
            if not isinstance(servers, dict):
                servers = {}
                cfg["mcpServers"] = servers
            mcp_keys = [str(k) for k in servers]
            if _has_wbc_scout_mcp(mcp_keys):
                actions.append(
                    {
                        "id": "wire_local_scout",
                        "status": "unchanged",
                        "changed": False,
                        "target": str(claude_json_path),
                        "backup_path": None,
                        "detail": "WBC local-agents MCP already configured.",
                    }
                )
            else:
                entry = _resolve_wbc_local_agents_mcp_entry()
                servers["wbc-local-agents-mcp"] = entry
                bak_str: str | None = None
                if not dry_run:
                    if existed:
                        bak_str = str(_atomic_backup_0600(claude_json_path))
                        backups.append(bak_str)
                    _atomic_write_text_0600(claude_json_path, json.dumps(cfg, indent=2) + "\n")
                actions.append(
                    {
                        "id": "wire_local_scout",
                        "status": "planned" if dry_run else "applied",
                        "changed": not dry_run,
                        "target": str(claude_json_path),
                        "backup_path": bak_str,
                        "server_key": "wbc-local-agents-mcp",
                        "detail": (
                            "Would add mcpServers.wbc-local-agents-mcp to .claude.json."
                            if dry_run
                            else "Added mcpServers.wbc-local-agents-mcp to .claude.json."
                        ),
                    }
                )

    # 2. Set CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=40 if unset in ~/.claude/settings.json
    if not claude_present:
        actions.append(
            {
                "id": "enable_autocompact",
                "status": "skipped",
                "changed": False,
                "target": str(claude_settings_path),
                "backup_path": None,
                "detail": "Claude Code config directory not present; skipped.",
            }
        )
    elif (
        _find_symlink_in_chain(claude_settings_path) is not None
        or claude_settings_path.with_name(f"{claude_settings_path.name}.bak").is_symlink()
    ):
        actions.append(
            {
                "id": "enable_autocompact",
                "status": "skipped",
                "changed": False,
                "target": str(claude_settings_path),
                "backup_path": None,
                "detail": "symlink_refused",
            }
        )
    else:
        existed = claude_settings_path.is_file()
        settings, err = _load_json_dict_strict(claude_settings_path)
        if err is not None or settings is None:
            actions.append(
                {
                    "id": "enable_autocompact",
                    "status": "skipped",
                    "changed": False,
                    "target": str(claude_settings_path),
                    "backup_path": None,
                    "detail": err or "invalid_json_preserved",
                }
            )
        else:
            env_map = settings.get("env")
            if env_map is not None and not isinstance(env_map, dict):
                actions.append(
                    {
                        "id": "enable_autocompact",
                        "status": "skipped",
                        "changed": False,
                        "target": str(claude_settings_path),
                        "backup_path": None,
                        "detail": "non_dict_env_preserved",
                    }
                )
            else:
                if env_map is None:
                    env_map = {}
                    settings["env"] = env_map
                existing_val = env_map.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE")
                is_set = existing_val is not None and str(existing_val).strip() != ""
                if is_set:
                    actions.append(
                        {
                            "id": "enable_autocompact",
                            "status": "unchanged",
                            "changed": False,
                            "target": str(claude_settings_path),
                            "backup_path": None,
                            "value": str(existing_val),
                            "detail": f"CLAUDE_AUTOCOMPACT_PCT_OVERRIDE already set ({existing_val}).",
                        }
                    )
                else:
                    env_map["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = "40"
                    bak_str = None
                    if not dry_run:
                        if existed:
                            bak_str = str(_atomic_backup_0600(claude_settings_path))
                            backups.append(bak_str)
                        _atomic_write_text_0600(
                            claude_settings_path, json.dumps(settings, indent=2) + "\n"
                        )
                    actions.append(
                        {
                            "id": "enable_autocompact",
                            "status": "planned" if dry_run else "applied",
                            "changed": not dry_run,
                            "target": str(claude_settings_path),
                            "backup_path": bak_str,
                            "value": "40",
                            "detail": (
                                "Would set env.CLAUDE_AUTOCOMPACT_PCT_OVERRIDE='40'."
                                if dry_run
                                else "Set env.CLAUDE_AUTOCOMPACT_PCT_OVERRIDE='40'."
                            ),
                        }
                    )

    # 3. Safe `git worktree prune` (stale metadata for already-deleted directories only)
    if resolved_repo is None or not resolved_repo.is_dir():
        actions.append(
            {
                "id": "prune_worktrees",
                "status": "skipped",
                "changed": False,
                "target": str(resolved_repo) if resolved_repo is not None else "",
                "backup_path": None,
                "pruned_entries": [],
                "detail": "Repository directory not provided or missing.",
            }
        )
    else:
        is_git = False
        try:
            rc = subprocess.run(
                ["git", "-C", str(resolved_repo), "rev-parse", "--git-dir"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            ).returncode
            is_git = rc == 0
        except (OSError, subprocess.SubprocessError):
            is_git = False

        if not is_git:
            actions.append(
                {
                    "id": "prune_worktrees",
                    "status": "skipped",
                    "changed": False,
                    "target": str(resolved_repo),
                    "backup_path": None,
                    "pruned_entries": [],
                    "detail": "Not a git repository.",
                }
            )
        else:
            cmd = ["git", "-C", str(resolved_repo), "worktree", "prune"]
            if dry_run:
                cmd.append("--dry-run")
            cmd.append("-v")
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                combined_lines = [
                    ln.strip()
                    for ln in ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines()
                    if ln.strip()
                ]
                if proc.returncode != 0:
                    actions.append(
                        {
                            "id": "prune_worktrees",
                            "status": "skipped",
                            "changed": False,
                            "target": str(resolved_repo),
                            "backup_path": None,
                            "pruned_entries": [],
                            "detail": f"git worktree prune exited {proc.returncode}",
                        }
                    )
                elif combined_lines:
                    actions.append(
                        {
                            "id": "prune_worktrees",
                            "status": "planned" if dry_run else "applied",
                            "changed": not dry_run,
                            "target": str(resolved_repo),
                            "backup_path": None,
                            "pruned_entries": combined_lines,
                            "detail": (
                                f"Would prune {len(combined_lines)} stale worktree metadata entry(s)."
                                if dry_run
                                else f"Pruned {len(combined_lines)} stale worktree metadata entry(s)."
                            ),
                        }
                    )
                else:
                    actions.append(
                        {
                            "id": "prune_worktrees",
                            "status": "unchanged",
                            "changed": False,
                            "target": str(resolved_repo),
                            "backup_path": None,
                            "pruned_entries": [],
                            "detail": "No stale missing-directory worktree metadata to prune.",
                        }
                    )
            except (OSError, subprocess.SubprocessError) as exc:
                actions.append(
                    {
                        "id": "prune_worktrees",
                        "status": "skipped",
                        "changed": False,
                        "target": str(resolved_repo),
                        "backup_path": None,
                        "pruned_entries": [],
                        "detail": f"git worktree prune failed: {exc}",
                    }
                )

    # 4. Reconcile `.agents/` workspace registries (zero-LLM, <5ms)
    if resolved_repo is None or not (resolved_repo / ".agents" / "ACTIVE_PIPELINES.md").is_file():
        actions.append(
            {
                "id": "reconcile_registries",
                "status": "skipped",
                "changed": False,
                "target": str(resolved_repo / ".agents") if resolved_repo is not None else "",
                "backup_path": None,
                "detail": "No .agents/ACTIVE_PIPELINES.md found; skipped.",
            }
        )
    else:
        try:
            from whole_body_compute.onboarding.registry_sync import (
                reconcile_workspace_registries,
            )

            sync_res = reconcile_workspace_registries(resolved_repo, dry_run=dry_run)
            changed_reg = bool(sync_res.get("changed"))
            actions.append(
                {
                    "id": "reconcile_registries",
                    "status": ("planned" if dry_run else "applied") if changed_reg else "unchanged",
                    "changed": changed_reg and not dry_run,
                    "target": str(resolved_repo / ".agents"),
                    "backup_path": None,
                    "detail": (
                        f"Reconciled registries ({len(sync_res.get('archived_headings', []))} archived, "
                        f"{len(sync_res.get('stamped_roadmap_ids', []))} roadmap stamped, "
                        f"{len(sync_res.get('stamped_launch_ids', []))} launch stamped)."
                        if changed_reg
                        else "Workspace .agents/ registries already synced."
                    ),
                    "receipt": sync_res,
                }
            )
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            actions.append(
                {
                    "id": "reconcile_registries",
                    "status": "skipped",
                    "changed": False,
                    "target": str(resolved_repo / ".agents"),
                    "backup_path": None,
                    "detail": f"Registry sync failed: {exc}",
                }
            )

    planned_count = sum(1 for a in actions if a["status"] == "planned")
    applied_count = sum(1 for a in actions if a["status"] == "applied")
    unchanged_count = sum(1 for a in actions if a["status"] == "unchanged")
    skipped_count = sum(1 for a in actions if a["status"] == "skipped")

    return {
        "schema_version": 1,
        "dry_run": dry_run,
        "home_dir": str(resolved_home),
        "repo_dir": str(resolved_repo) if resolved_repo is not None else "",
        "actions": actions,
        "planned_count": planned_count,
        "applied_count": applied_count,
        "unchanged_count": unchanged_count,
        "skipped_count": skipped_count,
        "backups": backups,
    }


def format_hygiene_fix_report(result: dict[str, Any]) -> str:
    """Format `apply_hygiene_fixes()` output for terminal display."""
    dry_run = bool(result.get("dry_run"))
    mode_tag = "[DRY-RUN]" if dry_run else "[APPLIED]"
    lines: list[str] = [
        f"Whole Body Compute - Hygiene Auto-Fix {mode_tag}",
        (
            f"Summary: planned={result.get('planned_count', 0)}, "
            f"applied={result.get('applied_count', 0)}, "
            f"unchanged={result.get('unchanged_count', 0)}, "
            f"skipped={result.get('skipped_count', 0)}"
        ),
    ]
    for act in result.get("actions", []):
        st = str(act.get("status", "unknown")).upper()
        lines.append(f"  - [{st}] {act.get('id')}: {act.get('detail')}")
        if act.get("backup_path"):
            lines.append(f"    Backup (0600): {act['backup_path']}")
        for entry in act.get("pruned_entries") or []:
            lines.append(f"    {entry}")
    return "\n".join(lines)


def format_hygiene_prompt(report: dict[str, Any]) -> str:
    """Render a copy-pasteable agent fix prompt grounded in this machine's audit."""
    recs = [r for r in report.get("recommendations", []) if r.get("agent_task")]
    hw = report.get("hardware", {})
    ram_str = f"{hw.get('total_ram_gb')} GB" if hw.get("total_ram_gb") is not None else "unknown RAM"
    if not recs:
        return "All Whole Body Compute local hygiene checks are clean - no cleanup tasks needed."

    lines: list[str] = [
        f"Run a safe, step-by-step workspace hygiene cleanup on this {ram_str} ({hw.get('ram_tier', 'unknown')} tier) machine.",
        "Confirm before deleting or disabling anything destructive. Measured findings from `body hygiene`:",
        "",
    ]
    for idx, rec in enumerate(recs, 1):
        lines.append(f"{idx}. [{rec['priority'].upper()}] {rec['title']}")
        lines.append(f"   - {rec['impact']}")
        lines.append(f"   - Action: {rec['agent_task']}")
    lines.append("")
    lines.append("After completing the safe fixes, re-run `body hygiene` to verify the updated counts.")
    return "\n".join(lines)


def format_hygiene_report(
    report: dict[str, Any],
    *,
    show_all: bool = False,
) -> str:
    """Format a hygiene audit report for terminal output (hides clean checks by default)."""
    hw = report.get("hardware", {})
    wiring = report.get("wiring", {})
    bloat = report.get("instruction_bloat", {})
    wt = report.get("worktrees", {})
    ld = report.get("launchd_pollers", {})
    gf = report.get("god_files", {})
    reg = report.get("registry_sync", {})
    recs = report.get("recommendations", [])

    ram_str = f"{hw.get('total_ram_gb')} GB" if hw.get("total_ram_gb") is not None else "unknown RAM"
    tier = hw.get("ram_tier", "unknown")
    flagged = int(report.get("flagged_checks", 0))

    lines: list[str] = [
        "Whole Body Compute - Local Hygiene Audit (Read-Only)",
        f"Hardware: {ram_str} ({tier} tier) | loadavg {hw.get('loadavg_1m', 0.0)} / {hw.get('loadavg_5m', 0.0)} / {hw.get('loadavg_15m', 0.0)}",
        f"Status: {flagged} flagged check(s), {len(recs)} actionable lever(s)",
    ]

    if wiring.get("flagged") or show_all:
        status = "WARN" if wiring.get("flagged") else "OK"
        lines.append("")
        lines.append(f"[{status}] Harness & MCP Wiring")
        if wiring.get("claude_code_present"):
            pct = wiring.get("claude_autocompact_pct")
            pct_str = f"{pct}%" if pct is not None else "unset"
            lines.append(
                f"  Claude Code: autocompact={pct_str}, "
                f"local_scout={'wired' if wiring.get('claude_local_scout_wired') else 'missing'}, "
                f"hooks={'present' if wiring.get('claude_hooks_present') else 'missing'}"
            )
        if wiring.get("claude_desktop_present"):
            lines.append(
                f"  Claude Desktop MCPs: {', '.join(wiring.get('claude_desktop_mcp_servers', [])) or 'none'}"
            )
        if wiring.get("hermes_present"):
            lines.append(f"  Hermes: {wiring.get('hermes_profiles_count', 0)} profile(s)")

    if bloat.get("flagged") or show_all:
        status = "WARN" if bloat.get("flagged") else "OK"
        lines.append("")
        lines.append(f"[{status}] Instruction & Memory Bloat")
        for item in bloat.get("oversized_instructions", []):
            lines.append(
                f"  Oversized instruction: {item['path']} ({item['size_kb']} KB, "
                f"{_fmt_tok(item['est_tokens'])}/turn)"
            )
        for proj in bloat.get("bloated_memory_projects", []):
            lines.append(
                f"  Bloated memory/: {proj['memory_path']} ({proj['file_count']} files, "
                f"{proj['size_kb']} KB / {_fmt_tok(proj['est_tokens'])})"
            )
        if not bloat.get("flagged"):
            lines.append(f"  Clean (total Claude memory/ files: {bloat.get('total_memory_files', 0)})")

    if (wt.get("checked") and wt.get("flagged")) or (show_all and wt.get("checked")):
        status = "WARN" if wt.get("flagged") else "OK"
        lines.append("")
        lines.append(
            f"[{status}] Git Worktrees: {wt.get('total_secondary', 0)} secondary "
            f"({wt.get('merged_clean', 0)} merged+clean, {wt.get('unmerged_or_dirty', 0)} unmerged/dirty, "
            f"{wt.get('missing_dir', 0)} missing)"
        )

    if (ld.get("checked") and ld.get("flagged")) or (show_all and ld.get("checked")):
        status = "WARN" if ld.get("flagged") else "OK"
        fast = ld.get("fast_pollers", [])
        lines.append("")
        lines.append(
            f"[{status}] macOS LaunchAgents: {len(fast)} fast poller(s) (<={LAUNCHD_FAST_INTERVAL_SEC}s, "
            f"{ld.get('total_fast_polls_per_day', 0):,} runs/day)"
        )
        for p in fast[:8]:
            lines.append(f"  - {p['label']} (every {p['interval_sec']}s = {p['runs_per_day']}/day)")

    if gf.get("flagged") or show_all:
        status = "INFO" if gf.get("flagged") else "OK"
        lines.append("")
        lines.append(f"[{status}] Top Repeated Large Reads (God-Files)")
        for f in gf.get("top_files", []):
            tok_part = f", {_fmt_tok(f['est_raw_tokens'])}" if f.get("est_raw_tokens", 0) > 0 else ""
            lines.append(f"  - {f['name']}: {f['reads']}x reads ({f['size_bucket']}{tok_part})")
        if not gf.get("top_files"):
            lines.append("  None detected in window.")

    if (reg.get("checked") and reg.get("flagged")) or (show_all and reg.get("checked")):
        status = "WARN" if reg.get("flagged") else "OK"
        lines.append("")
        lines.append(
            f"[{status}] Workspace Registries (ACTIVE_PIPELINES.md: {reg.get('active_pipelines_lines', 0)}L)"
        )
        for iss in reg.get("issues", []):
            lines.append(f"  - {iss}")
        if not reg.get("flagged"):
            lines.append("  Synced and within <120L archive cap.")

    if recs:
        lines.append("")
        lines.append("Actionable Next Steps (Measured From Your Machine):")
        for idx, rec in enumerate(recs, 1):
            lines.append(f"  {idx}. [{rec['priority'].upper()}] {rec['title']}")
            lines.append(f"     {rec['impact']}")
            if rec.get("command"):
                lines.append(f"     Run: {rec['command']}")
        lines.append("")
        lines.append("Tip: Run `body hygiene --prompt` to generate a copy-pasteable cleanup prompt for your AI agent.")
    else:
        lines.append("")
        lines.append("All hygiene checks look clean - no urgent levers flagged.")

    return "\n".join(lines)


def format_hygiene_markdown_lines(report: dict[str, Any]) -> list[str]:
    """Render a compact Markdown section for `body support-bundle`."""
    hw = report.get("hardware", {})
    wiring = report.get("wiring", {})
    bloat = report.get("instruction_bloat", {})
    wt = report.get("worktrees", {})
    ld = report.get("launchd_pollers", {})
    recs = report.get("recommendations", [])

    ram_str = f"`{hw.get('total_ram_gb')} GB`" if hw.get("total_ram_gb") is not None else "`unknown`"
    lines: list[str] = [
        f"- **RAM Tier:** {ram_str} (`{hw.get('ram_tier', 'unknown')}`) | **Loadavg:** `{hw.get('loadavg_1m', 0.0)}`",
        f"- **Flagged Checks:** `{report.get('flagged_checks', 0)}`",
    ]
    if wiring.get("claude_code_present"):
        pct = wiring.get("claude_autocompact_pct")
        lines.append(
            f"- **Claude Code Wiring:** autocompact=`{pct if pct is not None else 'unset'}`, "
            f"local_scout=`{wiring.get('claude_local_scout_wired', False)}`, "
            f"hooks=`{wiring.get('claude_hooks_present', False)}`"
        )
    if bloat.get("oversized_instructions"):
        items = ", ".join(
            f"`{i['path']}` ({i['size_kb']} KB, {_fmt_tok(i['est_tokens'])}/turn)"
            for i in bloat["oversized_instructions"][:5]
        )
        lines.append(f"- **Oversized Instructions (>32 KB):** {items}")
    if bloat.get("bloated_memory_projects"):
        items = ", ".join(
            f"`{m['project']}` ({m['file_count']} files, {m['size_kb']} KB)"
            for m in bloat["bloated_memory_projects"][:5]
        )
        lines.append(f"- **Bloated `memory/` Dirs:** {items}")
    if wt.get("flagged"):
        lines.append(
            f"- **Git Worktrees:** `{wt.get('total_secondary', 0)}` secondary "
            f"(`{wt.get('merged_clean', 0)}` merged+clean, `{wt.get('unmerged_or_dirty', 0)}` unmerged/dirty)"
        )
    if ld.get("flagged"):
        lines.append(
            f"- **LaunchAgents:** `{len(ld.get('fast_pollers', []))}` fast pollers "
            f"(`{ld.get('total_fast_polls_per_day', 0):,}` runs/day)"
        )
    if recs:
        lines.append("- **Top Levers:**")
        for rec in recs[:5]:
            lines.append(f"  - `[{rec['priority'].upper()}]` {rec['title']} - {rec['impact']}")
    else:
        lines.append("- _All local hygiene checks clean._")
    return lines
