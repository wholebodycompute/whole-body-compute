"""Pre-rendered 80-column root `--help` fast path (<20ms cold CLI SLA)."""

from __future__ import annotations

import sys

_ROOT_HELP_80: str = """\
usage: body [-h] [--version] [--json] <command> ...

Whole Body Compute - The local agent manager for coding agents

Free (Setup, Savings, Slicing & Local Tools):
  begin (init, start)   60s setup: wire hooks across agents & print ROI receipt
  audit-spend (audit)   Cross-harness spend, verified savings & leak audit
  bbb (immune)          Tool-boundary & redaction audit (--tools, --blocked)
  scout                 Local Metal digest & AST symbol slicer ($0.00)
  ears (dictate)        100% local code dictation grounded in symbols.db vocab
  coach (progress)      Adaptive Progress & Coach CLI scorecard
  scorecard (report)    5-pillar KPI scorecard (CSI, BBB, Local %, FTR)
  savings               Shareable savings card or full telemetry receipt
  spend                 Universal AI spend & 3-tier savings range
  hygiene               Fast read-only local hygiene audit & scorecard
  split-context         Split oversized CLAUDE.md / AGENTS.md into <15 KB index
  plan                  Validate T0-T3 plans (`check`) & register milestones
  feature (features)    Feature attribution ledger (track, list, show, tag)
  release (releases)    Release attribution ledger & deterministic ship runner
  subagent-stats        Subagent context-offload & snowball token savings
  shield                Zero-schema hook installer & status auditor
  connect               Wire external harnesses (hermes, opencode, pi, omp, ...)
  doctor (status)       Health audit (--exercise, --chaos, --export)
  tips (playbook)       Power-user Pro Tips, rules snippet & web docs link
  heart                 Thermal pressure, Unified RAM, swap & hardware vitals
  eyes                  Foveal AXUIElement DOM inspection & live app snapshots
  hands                 Background GUI actuation & tactile verification
  lower                 Lower recurring Bash loops into Tier 0/1 Python runners
  proxy                 Local 127.0.0.1:9381 Anthropic/OpenAI FinOps proxy
  claude-desktop-mcp    <450-tok Claude Desktop Quota Bouncer stdio MCP server

Pro (Continuity, Memory, Automation & Full Dashboard):
  context (csi)         Catch bloated threads early & inspect saturation
  flush (handoff)       Grounded session handoff & clean thread reset
  memory                Persistent SQLite WAL recall, deja-vu & timeline rewind
  hud (dashboard)       Full living dashboard & historical logs (:9383)
  logs (history)        Historical telemetry & transition table
  perfusion             Evict idle local models or pre-warm weights
  sleep (rem-sleep)     Overnight REM consolidation & KV-cache prefix digest
  team-sync             Shared team exemplar sync & multi-seat rollups
  license (tier)        Inspect or activate Pro / Team / Enterprise license

options:
  -h, --help            show this help message and exit
  --version             show program's version number and exit
  --json                Output structured JSON

More commands (all active, run `body <cmd> --help`):
  Workflow & Growth : brief, train, candidates, hub, skills, meeting, people,
                      obsidian, memo, leaderboard, partners (25% rev-share)
  Setup & Ops       : daemon, update, support-bundle, telemetry, stats, uat,
                      airlock
  Local Metal & Git : implement, loop, commit, checkpoint, radix-cache
  Diagnostics/Hooks : exercise, chaos, arena, immune-hook, import-screenpipe
  Legacy Organ Alias: skeleton, brainstem, prefrontal, nervous, voice,
                      hippocampus, circadian
"""


def emit_fast_root_help() -> None:
    """Write byte-exact 80-column root help to stdout and exit 0."""
    sys.stdout.write(_ROOT_HELP_80)
    sys.stdout.flush()
    raise SystemExit(0)
