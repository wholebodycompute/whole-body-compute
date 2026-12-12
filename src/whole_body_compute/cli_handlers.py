"""
Command handlers for Organ inspection, Cognitive Sentry, FinOps, Airlock, Hippocampus,
Foveal Eyes, and Git Fastpath subcommands in the Whole Body Compute CLI.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from typing import Any, Optional

_LAZY_DOCTOR_ATTRS = frozenset(
    {
        "check_organ_immune_system",
        "format_organ_doctor_table",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_DOCTOR_ATTRS:
        doc_mod = importlib.import_module("whole_body_compute.doctor")
        val = getattr(doc_mod, name)
        globals()[name] = val
        return val
    if name == "SINGLE_ORGAN_DISPATCH":
        parser_mod = importlib.import_module("whole_body_compute.cli_parser")
        val = parser_mod.SINGLE_ORGAN_DISPATCH
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _raw_search_agents_docs(
    query: str,
    docs_dir: Any = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Zero-dependency raw-file fallback over `.agents/*.md` for Community/open-core builds."""
    import re
    from pathlib import Path

    query_clean = (query or "").strip()
    if not query_clean:
        return []

    target_dir = Path(docs_dir) if docs_dir is not None else (Path.cwd() / ".agents")
    if not target_dir.is_dir():
        return []

    heading_re = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
    fence_re = re.compile(r"^\s*(`{3,}|~{3,})")
    tok_re = re.compile(r"[a-z0-9][a-z0-9_\-]*")
    query_lower = query_clean.lower()

    tokens: list[str] = []
    seen_tok: set[str] = set()
    for tok in tok_re.findall(query_lower):
        if tok not in seen_tok:
            seen_tok.add(tok)
            tokens.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]+", tok):
                if len(part) >= 2 and part not in seen_tok:
                    seen_tok.add(part)
                    tokens.append(part)

    results: list[dict[str, Any]] = []
    for md_path in sorted(p for p in target_dir.glob("*.md") if p.is_file()):
        try:
            text = md_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        try:
            rel_path = md_path.resolve().relative_to(target_dir.resolve().parent).as_posix()
        except Exception:
            rel_path = f"{target_dir.name}/{md_path.name}"

        lines = text.splitlines()
        cur_heading = ""
        cur_start = 1
        cur_lines: list[str] = []
        in_fence = False
        fence_char = ""
        fence_len = 0
        sections: list[tuple[str, int, int, str]] = []

        def _flush(end_ln: int) -> None:
            if not cur_lines:
                return
            body_txt = "\n".join(cur_lines).strip()
            if body_txt or cur_heading:
                sections.append((cur_heading or md_path.stem, cur_start, end_ln, body_txt))

        for idx, line in enumerate(lines, start=1):
            fm = fence_re.match(line)
            if fm:
                marker = fm.group(1)
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_len:
                    in_fence = False
                cur_lines.append(line)
                continue
            if not in_fence:
                hm = heading_re.match(line)
                if hm:
                    if cur_lines:
                        _flush(idx - 1)
                    cur_heading = hm.group(2).strip()
                    cur_start = idx
                    cur_lines = [line]
                    continue
            cur_lines.append(line)
        _flush(len(lines))

        fname_lower = md_path.stem.lower()
        for heading, ls, le, body_txt in sections:
            h_low = heading.lower()
            b_low = body_txt.lower()
            sc = 0.0
            if query_lower in h_low:
                sc += 12.0
            if query_lower in b_low:
                sc += 6.0
            if query_lower in fname_lower:
                sc += 4.0
            for tok in tokens:
                if tok in h_low:
                    sc += 4.0
                if tok in fname_lower:
                    sc += 2.0
                hits = b_low.count(tok)
                if hits:
                    sc += min(hits, 5) * 1.2
            if sc <= 0.0:
                continue
            compact = re.sub(r"\s+", " ", body_txt).strip()
            snippet = compact if len(compact) <= 220 else compact[:219].rstrip() + "…"
            results.append(
                {
                    "file_path": rel_path,
                    "heading": heading,
                    "line_start": ls,
                    "line_end": le,
                    "anchor": f"{rel_path}:L{ls}-L{le}",
                    "snippet": snippet,
                    "score": round(sc, 3),
                }
            )

    results.sort(key=lambda r: (-float(r["score"]), r["file_path"], int(r["line_start"])))
    return results[: max(1, int(limit))]


def _resolve_pro_gate_key_and_pitch(cmd: str) -> tuple[str, str]:
    """Map CLI command to canonical PostHog feature gate key and tailored unlock pitch."""
    if cmd in ("team-sync", "hive-sync", "share-exemplars"):
        return (
            "team_sync",
            "Unlock Shared Team Exemplar Sync (`body team-sync`), CFO Multi-Seat Rollups & Policy:",
        )
    if cmd in ("memory", "hippocampus"):
        return (
            "hippocampus_memory",
            "Unlock Hippocampus Memory Graph (`--remember`, `--recall`, `--deja-vu`) & State Capsules:",
        )
    if cmd in ("sleep", "rem-sleep"):
        return (
            "rem_sleep_lora",
            "Unlock 3:30 AM Nocturnal REM LoRA Distillation, Habit Promotion & Unlimited BBB:",
        )
    return (
        "glymphatic_flush",
        "Unlock Zero-Click Glymphatic Flush (`body flush --auto`), Hippocampus & Unlimited BBB:",
    )


def _build_local_roi_proof_lines() -> list[str]:
    """Build personalized local token/savings proof lines when local ledger data exists."""
    try:
        from whole_body_compute.shield import get_savings_summary

        s_all = get_savings_summary(window="all")
        total_gates = int(s_all.get("total_events", 0) or 0)
        cum_saved = int(s_all.get("cumulative_tokens_saved", 0) or 0)
        usd_saved = float(s_all.get("estimated_usd_saved") or s_all.get("api_dollars_saved_est", 0.0) or 0.0)
        if total_gates > 0 and cum_saved > 0:
            tok_label = (
                f"{cum_saved / 1_000_000:.2f}M"
                if cum_saved >= 1_000_000
                else f"{cum_saved / 1_000:.1f}K"
            )
            line1 = f"Your Local Shield Ledger: {total_gates:,} BBB gates • {tok_label} tokens shielded"
            line2 = f"  • Est. Cloud Spend Already Saved: ${usd_saved:.2f} (Pro is $29/mo -> instant ROI)"
            return [f"║  {line1:<74} ║", f"║  {line2:<74} ║"]
    except Exception:
        pass
    return [
        "║  SWE-bench_Verified (k=3, 60 Trials, N=10 Repos, 100% Pass^3 30/30):         ║",
        "║    • 1.48x Context (-32.4%, 203.08M->137.23M) • 1.52x Net Context (-34.3%)   ║",
        "║    • 1.34x Billed Input Runway (-25.6%, -16.7% med) • -18.8% Agent Turns    ║",
    ]


def render_pro_upgrade_card(
    cmd: str,
    exc: BaseException,
    is_json: bool = False,
) -> int:
    """
    Render a clean, friendly PLG Upgrade Card (or structured JSON payload) when an
    Open-Core Community user invokes a Pro ($29/mo) or Team ($79/seat/mo) command.
    Returns exit code 2 (zero raw Python stack trace).
    """
    is_team_cmd = cmd in ("team-sync", "hive-sync", "share-exemplars")
    required_tier = "team" if is_team_cmd else "pro"
    tier_label = "Team Hive-Mind ($79/seat/mo)" if is_team_cmd else "Pro ($29/mo)"
    monthly_usd = 79.0 if is_team_cmd else 29.0
    gate_key, feature_pitch = _resolve_pro_gate_key_and_pitch(cmd)
    upgrade_url = "https://wholebodycompute.com/pricing"
    checkout_url = f"https://wholebodycompute.com/checkout/{required_tier}"
    open_checkout_cmd = (
        "body upgrade --open team" if is_team_cmd else "body upgrade --open"
    )
    activate_cmd = "body license --activate <POLAR_KEY>"
    raw_msg = str(exc).strip() or f"Requires Whole Body Compute {tier_label} -> {upgrade_url}"
    companion_missing = False
    cohort_id = ""

    try:
        from whole_body_compute.procedural_telemetry import TelemetryConsentManager

        cohort_id = TelemetryConsentManager().get_cohort_id()
    except Exception:
        cohort_id = ""

    try:
        from whole_body_compute.license import LicenseManager, build_checkout_url
        from whole_body_compute.pro_loader import discover_pro_plugin_status

        checkout_url = build_checkout_url(
            required_tier,
            surface=f"cli_paywall_{cmd}",
            cohort_id=cohort_id or None,
        )
        if cohort_id:
            upgrade_url = f"https://wholebodycompute.com/pricing?cohort_id={cohort_id}"

        gate_res = LicenseManager().check_feature_gate(gate_key)
        if gate_res.get("allowed") and not discover_pro_plugin_status().get("distribution_installed"):
            companion_missing = True
            activate_cmd = "body license --reinstall-wheel"
            raw_msg = (
                "Active license verified, but `whole-body-compute-pro` is not installed in this Python environment. "
                "Run: body license --reinstall-wheel"
            )
    except Exception:
        companion_missing = False

    if is_json:
        payload_out = {
            "status": "upgrade_required",
            "command": cmd,
            "feature": gate_key,
            "required_tier": required_tier,
            "tier_label": tier_label,
            "monthly_usd": monthly_usd,
            "message": raw_msg,
            "open_checkout_command": open_checkout_cmd,
            "activate_command": activate_cmd,
            "upgrade_url": upgrade_url,
            "checkout_url": checkout_url,
            "swebench_k3_benchmark": {
                "context_efficiency_multiple": 1.48,
                "context_reduction_pct": 32.4,
                "net_task_context_efficiency_multiple": 1.52,
                "net_task_context_reduction_pct": 34.3,
                "billed_input_runway_multiple": 1.34,
                "billed_input_reduction_pct": 25.6,
                "turn_reduction_pct": 18.8,
                "pass_pow_3_pct": 100.0,
            },
        }
        if companion_missing:
            payload_out["reason"] = "companion_wheel_missing"
        print(json.dumps(payload_out, indent=2))
        return 2

    cmd_display = f"`body {cmd}`"
    short_checkout = (
        f"https://wholebodycompute.com/checkout/{required_tier}?cohort_id={cohort_id}"
        if cohort_id
        else f"https://wholebodycompute.com/checkout/{required_tier}"
    )
    from whole_body_compute.license import TIER_CATALOG

    comm_tier = TIER_CATALOG.get("community", {})
    comm_bbb_lim = comm_tier.get("daily_interception_limit", 100)
    comm_off_lim = comm_tier.get("daily_silicon_offload_limit")
    comm_bbb_str = "Unlimited BBB Shields" if comm_bbb_lim is None else f"{comm_bbb_lim}/day BBB Shields"
    comm_off_str = "Unlimited Silicon Offloads" if comm_off_lim is None else f"{comm_off_lim}/day Silicon Offloads"
    comm_quota_line = f"Quotas: {comm_bbb_str} • {comm_off_str}"

    proof_lines = _build_local_roi_proof_lines()
    lines = [
        "",
        "╔══════════════════════════════════════════════════════════════════════════════╗",
        "║         WHOLE BODY COMPUTE - PRO / TEAM SOVEREIGN UPGRADE REQUIRED           ║",
        "╠══════════════════════════════════════════════════════════════════════════════╣",
        f"║  Command:        {cmd_display:<59} ║",
        f"║  Required Tier:  {tier_label:<59} ║",
        "╠══════════════════════════════════════════════════════════════════════════════╣",
        "║  Open-Core Community includes unlimited `body audit-spend`, `body context`,  ║",
        "║  `body begin`, `body eyes`, `body hands` (100% Free Forever).                ║",
        f"║  {comm_quota_line:<74}  ║",
        "║                                                                              ║",
        *proof_lines,
        "║                                                                              ║",
        f"║  {feature_pitch:<74} ║",
        "║                                                                              ║",
        f"║    1. Open Checkout:   {open_checkout_cmd:<53} ║",
        f"║    2. Direct URL:      {short_checkout:<53} ║",
        f"║    3. Activate Key:    {activate_cmd:<53} ║",
        "╚══════════════════════════════════════════════════════════════════════════════╝",
        "",
    ]
    print("\n".join(lines))
    return 2


def cmd_immune(args: argparse.Namespace) -> int:
    """Execute The Blood-Brain Barrier (`body bbb` / `body immune`) check or `<5ms` Airlock Blob Vault lookup."""
    blob_id = getattr(args, "blob", None)
    is_json = getattr(args, "json", False)
    if blob_id:
        from whole_body_compute.organs.immune_vault import read_airlock_blob_slice

        lines_spec = getattr(args, "lines", None)
        res = read_airlock_blob_slice(blob_id=str(blob_id), lines_spec=lines_spec)
        if is_json:
            print(json.dumps(res, indent=2))
        elif res.get("found"):
            print(res["formatted"])
        else:
            print(f"❌ {res.get('error', 'Airlock blob not found')}", file=sys.stderr)
        return 0 if res.get("found") else 1

    if getattr(args, "rotate_logs", False):
        from whole_body_compute.organs.immune_slicers import rotate_immune_audit_log

        rot_res = rotate_immune_audit_log(force=False)
        if is_json:
            print(json.dumps(rot_res, indent=2))
        elif rot_res.get("rotated"):
            prev_mb = float(rot_res.get("previous_size_bytes", 0)) / (1024 * 1024)
            new_mb = float(rot_res.get("size_bytes", 0)) / (1024 * 1024)
            print(
                f"✅ Rotated {rot_res.get('path')} ({prev_mb:.2f} MiB -> {new_mb:.2f} MiB; "
                f"archives: {', '.join(rot_res.get('archives') or [])})"
            )
        else:
            sz_mb = float(rot_res.get("size_bytes", 0)) / (1024 * 1024)
            max_mb = float(rot_res.get("max_bytes", 0)) / (1024 * 1024)
            print(
                f"ℹ️  Audit log rotation skipped ({rot_res.get('reason', 'below_threshold')}: "
                f"{sz_mb:.2f} MiB <= {max_mb:.2f} MiB)"
            )
        return 0

    if getattr(args, "watch", False):
        from whole_body_compute.organs.immune_stream import run_bbb_live_stream

        return run_bbb_live_stream(
            bot=getattr(args, "bot", "all") or "all",
            show_hooks=bool(getattr(args, "hooks", False)),
            show_prompt=bool(getattr(args, "show_prompt", False)),
        )

    from whole_body_compute.organs.immune import (
        format_immune_scorecard_table,
        get_immune_pre_post_scorecard,
    )

    _self = sys.modules[__name__]
    organ_res = _self.check_organ_immune_system()
    window = getattr(args, "window", "all") or "all"
    bot = getattr(args, "bot", "all") or "all"
    show_tools = getattr(args, "tools", False)
    show_blocked = getattr(args, "blocked", False)
    show_hooks = getattr(args, "hooks", False)

    sc = get_immune_pre_post_scorecard(
        limit=50,
        window=window,
        show_tools=show_tools,
        show_blocked=show_blocked,
        bot=bot,
    )

    if is_json:
        organ_res["pre_post_scorecard"] = sc
        if show_tools:
            organ_res["tools_breakdown"] = sc.get("tools_breakdown", {})
        if show_blocked:
            organ_res["top_blocked"] = sc.get("top_blocked", [])
        print(json.dumps(organ_res, indent=2))
    else:
        fake_report = {
            "timestamp": 0,
            "elapsed_ms": organ_res.get("latency_ms", 0.0),
            "overall_status": organ_res.get("status", "pass"),
            "total_organs": 1,
            "organs": [organ_res],
        }
        print(_self.format_organ_doctor_table(fake_report))
        print(
            format_immune_scorecard_table(
                limit=10,
                window=window,
                show_tools=show_tools,
                show_blocked=show_blocked,
                bot=bot,
                show_hooks=show_hooks,
            )
        )
        print()

    return 0 if organ_res.get("status") != "fail" else 1


cmd_bbb = cmd_immune


def _record_local_cli_file_touches(
    modified_paths: list[str] | str,
    repo_root: str | os.PathLike[str] | None = None,
) -> None:
    """Safely record local Metal CLI edits (`body implement` / `body loop`) in git_fastpath `session_edits`."""
    import contextlib

    with contextlib.suppress(Exception):
        from pathlib import Path

        from whole_body_compute.local.git_fastpath import (
            record_file_touch,
            resolve_repo_root,
        )

        raw_list = [modified_paths] if isinstance(modified_paths, (str, os.PathLike)) else list(modified_paths)
        valid_paths: list[str] = []
        base_dir = Path(repo_root).expanduser().resolve() if repo_root is not None else None
        resolved_root = resolve_repo_root(base_dir)
        if not (resolved_root / ".git").exists():
            for rp in raw_list:
                cand = Path(str(rp)).expanduser()
                if not cand.is_absolute() and base_dir is not None:
                    cand = base_dir / cand
                cand_rt = resolve_repo_root(cand.parent)
                if (cand_rt / ".git").exists():
                    resolved_root = cand_rt
                    break
        if not (resolved_root / ".git").exists():
            return

        root_resolved = resolved_root.resolve()
        for rp in raw_list:
            if not rp:
                continue
            cand = Path(str(rp)).expanduser()
            if not cand.is_absolute():
                cand = (base_dir / cand) if base_dir is not None else (root_resolved / cand)
            if cand.exists() and cand.resolve().is_relative_to(root_resolved):
                valid_paths.append(str(cand.resolve()))

        if valid_paths:
            record_file_touch(valid_paths, repo_root=resolved_root)


def cmd_implement(args: argparse.Namespace) -> int:
    """Execute `body implement` on-device edit and register file touch in git_fastpath `session_edits`."""
    from pathlib import Path

    from whole_body_compute.local.implementer import main as implement_main

    target_str = str(args.target)
    no_apply = bool(getattr(args, "no_apply", False))
    impl_argv = [target_str, "-i", str(args.instruction), "-m", str(args.model_coder)]
    if no_apply:
        impl_argv.append("--no-apply")
    if getattr(args, "json", False):
        impl_argv.append("--json")

    target_p = Path(target_str).expanduser()
    pre_bytes: bytes | None = None
    if not no_apply and target_p.is_file():
        try:
            pre_bytes = target_p.read_bytes()
        except OSError:
            pre_bytes = None

    rc = int(implement_main(impl_argv))
    if rc == 0 and not no_apply and target_p.is_file():
        changed = True
        if pre_bytes is not None:
            try:
                changed = target_p.read_bytes() != pre_bytes
            except OSError:
                changed = True
        if changed:
            _record_local_cli_file_touches(str(target_p), repo_root=target_p.parent)
    return rc


def cmd_loop(args: argparse.Namespace) -> int:
    """Execute `body loop` autonomous local fix loop and register modified files in git_fastpath `session_edits`."""
    import io

    from whole_body_compute.local.agent_loop import main as loop_main

    repo_root = str(getattr(args, "repo_root", ".") or ".")
    is_json = bool(getattr(args, "json", False))
    loop_argv = [str(args.goal), "-m", str(args.model), "-t", str(args.max_turns)]
    if repo_root != ".":
        loop_argv.extend(["--repo-root", repo_root])
    if getattr(args, "context", None) is not None:
        loop_argv.extend(["--context", str(args.context)])
    if is_json:
        loop_argv.append("--json")

    buf = io.StringIO()
    orig_stdout = sys.stdout

    class _TeeStdout:
        def write(self, data: str) -> int:
            buf.write(data)
            return orig_stdout.write(data)

        def flush(self) -> None:
            orig_stdout.flush()

        def __getattr__(self, attr: str) -> Any:
            return getattr(orig_stdout, attr)

    try:
        sys.stdout = _TeeStdout()  # type: ignore[assignment]
        rc = int(loop_main(loop_argv))
    finally:
        sys.stdout = orig_stdout

    out_text = buf.getvalue()

    import contextlib

    with contextlib.suppress(Exception):
        modified: list[str] = []
        if is_json and out_text.strip():
            parsed = json.loads(out_text)
            if isinstance(parsed, dict):
                modified = [str(p) for p in (parsed.get("modified_files") or []) if p]
        elif out_text:
            for line in out_text.splitlines():
                if line.startswith("Modified Files:"):
                    raw_mods = line.split("Modified Files:", 1)[1].strip()
                    modified = [p.strip() for p in raw_mods.split(",") if p.strip()]
                    break
        if modified:
            _record_local_cli_file_touches(modified, repo_root=repo_root)
    return rc


def cmd_commit(args: argparse.Namespace) -> int:
    """Sub-20ms AST-guided smart git commit with pre-flight secret/lint SecGate."""
    from whole_body_compute.local.git_fastpath import run_fast_commit

    res = run_fast_commit(
        paths=args.paths or None,
        message=args.message,
        all_tracked=args.all_tracked,
        no_lint=args.no_lint,
        no_llm=args.no_llm,
        wip=args.wip,
        session_id=args.session_id,
        zone=getattr(args, "zone", None),
    )
    feat_attr = None
    if res.get("status") == "ok":
        try:
            from whole_body_compute.features import record_commit_for_active_feature

            feat_res = record_commit_for_active_feature(
                res,
                explicit_feature=getattr(args, "feature", None),
                disabled=bool(getattr(args, "no_feature", False)),
            )
            if feat_res:
                feat_attr = {
                    "feature_key": feat_res["feature_key"],
                    "resolution": feat_res.get("resolution"),
                    "confidence": feat_res.get("confidence"),
                }
                res["feature_attribution"] = feat_attr
        except Exception:
            pass
    if getattr(args, "json", False):
        print(json.dumps(res, indent=2))
    else:
        output = res.get("receipt") or res.get("error") or res.get("status")
        if output:
            print(output)
        if feat_attr:
            print(f"  🏷️  Feature: {feat_attr['feature_key']} ({feat_attr['resolution']})")
    return 0 if res.get("status") in ("ok", "clean") else 1


def cmd_checkpoint(args: argparse.Namespace) -> int:
    """Zero-risk working-tree snapshot to refs/checkpoints/* or HEAD."""
    from whole_body_compute.local.git_fastpath import run_checkpoint

    res = run_checkpoint(
        label=args.label,
        commit_mode=args.commit,
        list_mode=getattr(args, "list", False),
        restore_ref=args.restore,
    )
    if getattr(args, "json", False):
        print(json.dumps(res, indent=2))
    elif getattr(args, "list", False) and res.get("checkpoints"):
        for line in res["checkpoints"]:
            print(line)
    else:
        output = res.get("receipt") or res.get("error")
        if output:
            print(output)
    return 0 if res.get("status") in ("ok", "clean") else 1


def _handle_by_model_leaderboard(args: argparse.Namespace) -> int:
    """Execute empirical multi-model leaderboard telemetry across transcript.jsonl logs."""
    from pathlib import Path

    from whole_body_compute.model_benchmark import (
        build_model_benchmark_report,
        format_model_comparison_markdown,
        format_model_comparison_terminal,
    )

    raw_win = getattr(args, "window", None)
    window = raw_win if raw_win else "30d"
    include_subagents = bool(getattr(args, "include_subagents", False))
    output_path = getattr(args, "output_path", None)
    show_receipt = bool(getattr(args, "receipt", False))
    is_json = bool(getattr(args, "json", False))

    report = build_model_benchmark_report(
        window=window,
        include_subagents=include_subagents,
    )

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(format_model_comparison_markdown(report), encoding="utf-8")
        report["output_path"] = str(out_p)

    if is_json:
        print(json.dumps(report, indent=2))
    elif show_receipt:
        print(format_model_comparison_markdown(report))
    else:
        print(format_model_comparison_terminal(report))
        if output_path:
            print(f"📄 Exported Multi-Model Leaderboard Markdown -> `{output_path}`\n")
    return 0


def _require_pro_cli_feature(feature_key: str = "glymphatic_flush") -> None:
    """
    Enforce Pro/Team feature gating on CLI commands (`context`, `flush`, `perfusion`, `sleep`, `rem-sleep`).
    In normal dev/founder runs on the host machine, `LicenseManager` defaults to `enterprise` so
    commands run unrestricted. In exported Open-Core or isolated new-user Community sandboxes
    (`HOME=/tmp/...`, `WBC_HOME=/tmp/...`, `WBC_FORCE_COMMUNITY=1`, or `--set-tier community` without
    `PYTEST_CURRENT_TEST`), raises `ProUpgradeRequiredError` so the CLI renders the PLG Upgrade Card.
    """
    import os

    from whole_body_compute.license import LicenseManager, _is_isolated_home_env, _is_open_core_enforced
    from whole_body_compute.pro_loader import ProUpgradeRequiredError, UPGRADE_MESSAGE

    # During unit tests in the dev monorepo (where tests exercise cognitive_sentry/supervisor directly),
    # only enforce when Open-Core stubs are active or WBC_FORCE_COMMUNITY=1 is explicitly set.
    if "PYTEST_CURRENT_TEST" in os.environ and not _is_open_core_enforced() and os.environ.get("WBC_FORCE_COMMUNITY") != "1":
        return

    mgr = LicenseManager()
    if not (_is_open_core_enforced() or _is_isolated_home_env() or mgr.license_path.is_file()):
        return

    gate = mgr.check_feature_gate(feature_key)
    if not gate.get("allowed"):
        raise ProUpgradeRequiredError(gate.get("upgrade_nudge") or UPGRADE_MESSAGE)


def _is_community_pro_gated(feature_key: str = "glymphatic_flush") -> bool:
    """Return True when running in Community / Open-Core mode without an active Pro+ license."""
    import os

    from whole_body_compute.license import LicenseManager, _is_isolated_home_env, _is_open_core_enforced

    if "PYTEST_CURRENT_TEST" in os.environ and not _is_open_core_enforced() and os.environ.get("WBC_FORCE_COMMUNITY") != "1":
        return False
    mgr = LicenseManager()
    if not (_is_open_core_enforced() or _is_isolated_home_env() or mgr.license_path.is_file()):
        return False
    return not bool(mgr.is_feature_allowed(feature_key, emit_telemetry=False))


def _render_community_context_banner(metrics_dict: dict[str, Any]) -> str:
    """Render read-only Community CSI banner with a contextual Pro handoff teaser."""
    tier = str(metrics_dict.get("health_tier", "GREEN"))
    badge = {"GREEN": "🟢 GREEN", "YELLOW": "🟡 YELLOW", "RED": "🔴 RED"}.get(tier, tier)
    csi = float(metrics_dict.get("csi", 0.0))
    steps = int(metrics_dict.get("steps", 0))
    kb = float(metrics_dict.get("full_size_kb", 0.0))
    infl = float(metrics_dict.get("latency_inflation_ratio", 1.0))
    compaction_count = int(metrics_dict.get("compaction_count", 0) or 0)
    peak_csi = float(metrics_dict.get("peak_csi", csi) or csi)
    compact_tag = (
        f" [post-compact #{compaction_count} • peak CSI {peak_csi:.3f}]"
        if compaction_count > 0
        else ""
    )
    short_id = str(metrics_dict.get("short_id") or metrics_dict.get("conv_id", "")[:8])
    harness_raw = str(metrics_dict.get("harness") or "antigravity")
    harness_label = "Claude Code" if harness_raw == "claude_code" else "Antigravity"
    lines = [
        f"\n🧠 [Cognitive Thermal Sentry - {harness_label} `{short_id}`] Status: {badge} (CSI {csi:.3f}{compact_tag})",
        "─" * 80,
        f"  • Steps / Transcript: {steps} steps • {kb:.1f} KB • Turn Latency Inflation: {infl:.2f}x",
        f"  • Bloat Attribution:  {metrics_dict.get('primary_bloat_cause', 'NOMINAL')} "
        f"({float(metrics_dict.get('avoidable_bloat_kb', 0.0)):.1f} KB avoidable)",
    ]
    if compaction_count > 0:
        cum_steps = int(metrics_dict.get("cumulative_steps", steps) or steps)
        cum_kb = float(metrics_dict.get("cumulative_size_kb", kb) or kb)
        lines.append(
            f"  • Cumulative History: {cum_steps:,} steps / {cum_kb:,.1f} KB across {compaction_count} compaction(s)"
        )
    if tier in ("YELLOW", "RED"):
        lines.append(
            "  • 🔒 Pro ($29/mo):    Thread is saturated! Unlock 1-click `body flush --auto` "
            "handoff -> `body upgrade --open`"
        )
    else:
        lines.append(
            "  • 💡 Pro ($29/mo):    Unlock zero-click `body flush --auto` StateCapsule handoffs "
            "when CSI >= 0.70 -> `body upgrade --open`"
        )
    lines.append("─" * 80 + "\n")
    return "\n".join(lines)


def _open_spend_dashboard(url: str) -> bool:
    """Open Spend dashboard URL unless headless/test suppression env vars are set."""
    if os.environ.get("WBC_HEADLESS") == "1" or os.environ.get("WBC_TESTING") == "1":
        return False
    import webbrowser

    return bool(webbrowser.open(url))


def cmd_spend(args: argparse.Namespace) -> int:
    """Render Universal AI Spend, 3-Tier Savings Range & Conditioning receipt (`body spend`)."""
    from whole_body_compute.conditioning import (
        get_universal_finops_and_conditioning_bundle,
    )
    from whole_body_compute.port_registry import resolve_service_url
    from whole_body_compute.universal_spend import format_universal_spend_receipt

    window = str(getattr(args, "window", "30d") or "30d").lower()
    if window not in ("7d", "30d", "all"):
        window = "30d"
    sync_providers = bool(getattr(args, "sync_providers", False))
    open_browser = bool(getattr(args, "open", False))
    is_json = bool(getattr(args, "json", False))

    bundle = get_universal_finops_and_conditioning_bundle(
        window=window,
        sync_providers=sync_providers,
        use_cache=not sync_providers,
    )

    if open_browser:
        base_url = resolve_service_url("telemetry", default=9383)
        target_url = f"{base_url}/?tab=spend"
        opened = _open_spend_dashboard(target_url)
        bundle["dashboard_url"] = target_url
        bundle["opened_browser"] = opened

    if is_json:
        print(json.dumps(bundle, indent=2, default=str))
        return 0

    spend = bundle.get("spend") or {}
    cond = bundle.get("conditioning") or {}
    lift = bundle.get("day0_lift") or {}
    checkins = bundle.get("checkins") or {}
    pulse = checkins.get("menu_bar_pulse") or {}

    receipt = format_universal_spend_receipt(spend)
    score = int(cond.get("score", 0) or 0)
    zone = str(cond.get("zone") or "STRAINED")
    streak_days = int(cond.get("clean_context_streak_days", 0) or 0)
    streak_threads = int(cond.get("clean_context_streak_threads", 0) or 0)
    lift_pct = float(lift.get("headline_lift_pct", 0.0) or 0.0)
    footer = (
        f"Compute Conditioning: Score {score}/100 ({zone}) · "
        f"Streak {streak_days}d ({streak_threads} thr) · "
        f"Day-0 Lift {lift_pct:+.1f}%"
    )
    print("\n" + receipt)
    print(footer)
    if pulse.get("has_unread") and pulse.get("menu_title"):
        print(f"Check-In: {pulse['menu_title']}")
    if open_browser:
        status_note = "Opened" if bundle.get("opened_browser") else "Headless suppressed"
        print(f"Dashboard ({status_note}): {bundle.get('dashboard_url')}")
    print()
    return 0


def _format_age(ts: float | None, now: float) -> str:
    """Format a Unix timestamp into a compact relative age string."""
    if ts is None or ts <= 0:
        return "n/a"
    delta = max(0, int(now - ts))
    if delta < 60:
        return f"{delta}s ago"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86400}d ago"


def _safe_sqlite_table_counts(
    db_path: Any,
    tables: dict[str, str | None],
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Read file size, row counts, 24h deltas, and latest timestamp for SQLite tables (read-only)."""
    import sqlite3
    import time
    from pathlib import Path

    path = Path(db_path).expanduser()
    if not path.exists():
        return {"path": str(path), "exists": False, "size_mb": 0.0, "counts": {}, "last_24h": {}, "last_updated": None}
    ref_now = time.time() if now is None else now
    cutoff_24h = ref_now - 86400.0
    stat = path.stat()
    size_mb = round(stat.st_size / (1024 * 1024), 2)
    counts: dict[str, int] = {}
    last_24h: dict[str, int] = {}
    latest_ts: float = stat.st_mtime
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1.0)
        for tbl, ts_col in tables.items():
            try:
                row = conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()
                if row is not None:
                    counts[tbl] = int(row[0])
                if ts_col:
                    r24 = conn.execute(
                        f'SELECT COUNT(*), MAX("{ts_col}") FROM "{tbl}" WHERE "{ts_col}" >= ?',
                        (cutoff_24h,),
                    ).fetchone()
                    if r24 is not None:
                        last_24h[tbl] = int(r24[0] or 0)
                        if r24[1] is not None:
                            latest_ts = max(latest_ts, float(r24[1]))
            except sqlite3.Error:
                pass
    except sqlite3.Error:
        pass
    finally:
        if conn is not None:
            conn.close()
    return {
        "path": str(path),
        "exists": True,
        "size_mb": size_mb,
        "counts": counts,
        "last_24h": last_24h,
        "last_updated": _format_age(latest_ts, ref_now),
    }


def _collect_unified_memory_stats() -> dict[str, Any]:
    """Collect unified read-only stats across Hippocampus DotMemory, symbols.db, and reflex_gates.sqlite."""
    import time
    from pathlib import Path

    from whole_body_compute.local.dot_memory import get_dot_store
    from whole_body_compute.local.symbols import _get_default_symbols_db

    now = time.time()
    store = get_dot_store()
    impact = store.get_memory_impact_summary()
    dot_stats = _safe_sqlite_table_counts(
        store.db_path,
        {
            "memories": "created_at",
            "state_capsules": "created_at",
            "episodic_timeline": "timestamp",
            "scout_digest_cache": "updated_at",
            "shield_savings_ledger": "timestamp",
            "memory_recall_events": "created_at",
        },
        now=now,
    )

    symbols_path = _get_default_symbols_db()
    symbols_stats = _safe_sqlite_table_counts(
        symbols_path,
        {"symbols": None, "file_meta": "mtime", "files_meta": "mtime"},
        now=now,
    )

    try:
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        reflex_path = (get_wbc_data_dir() / "reflex_gates.sqlite").expanduser()
    except Exception:
        reflex_path = Path.home() / ".whole_body_compute" / "reflex_gates.sqlite"
    reflex_stats = _safe_sqlite_table_counts(
        reflex_path,
        {"reflex_models": "updated_at", "reflex_samples": "created_at"},
        now=now,
    )

    return {
        "hippocampus": impact,
        "stores": {
            "dot_memory": dot_stats,
            "symbols": symbols_stats,
            "reflex_gates": reflex_stats,
        },
    }


def _print_hippocampus_scorecard(imp: dict[str, Any]) -> None:
    """Print the Hippocampus Recall & Outcome Scorecard."""
    hr = f"{imp['helpful_rate_pct']:.1f}%" if imp["helpful_rate_pct"] is not None else "calibrating (0 resolved)"
    print("📊 [Hippocampus Recall & Outcome Scorecard]")
    print("─" * 84)
    print(
        f"  • Active Facts:      {imp['active_facts']} active "
        f"({imp['archived_facts']} archived/superseded)"
    )
    print(
        f"  • Embedded Coverage: {imp['embedded_active']}/{imp['active_facts']} "
        f"({imp['embedded_coverage_pct']:.1f}% Q4/vector indexed)"
    )
    print(
        f"  • Recall Utilization:{imp['utilized_active']}/{imp['active_facts']} "
        f"({imp['utilization_pct']:.1f}% recalled • {imp['total_recalls']} total hits)"
    )
    print(
        f"  • Causal Outcomes:   {imp['helpful_outcomes']} helpful / "
        f"{imp['harmful_outcomes']} harmful -> {hr}"
    )
    print("─" * 84)
    print()


def _print_unified_memory_stats(stats: dict[str, Any]) -> None:
    """Print unified stats for Hippocampus DotMemory and daily-active SQLite stores."""
    _print_hippocampus_scorecard(stats["hippocampus"])

    stores = stats["stores"]
    dot = stores["dot_memory"]
    sym = stores["symbols"]
    ref = stores["reflex_gates"]

    dot_c = dot["counts"]
    dot_24 = dot.get("last_24h", {})
    sym_c = sym["counts"]
    sym_24 = sym.get("last_24h", {})
    ref_c = ref["counts"]
    ref_24 = ref.get("last_24h", {})

    print("🗄️  [Daily-Active Memory & Reflex Stores]")
    print("─" * 84)
    if dot["exists"]:
        print(
            f"  • dot_memory.db ({dot['size_mb']:.2f} MB • {dot.get('last_updated') or 'n/a'}): "
            f"{dot_c.get('state_capsules', 0):,} flush capsules (+{dot_24.get('state_capsules', 0):,} 24h) • "
            f"{dot_c.get('episodic_timeline', 0):,} timeline (+{dot_24.get('episodic_timeline', 0):,} 24h)"
        )
        print(
            f"    ↳ {dot_c.get('scout_digest_cache', 0):,} scout digests (+{dot_24.get('scout_digest_cache', 0):,} 24h) • "
            f"{dot_c.get('shield_savings_ledger', 0):,} shield events (+{dot_24.get('shield_savings_ledger', 0):,} 24h) • "
            f"+{dot_24.get('memory_recall_events', 0):,} recalls 24h"
        )
    else:
        print(f"  • dot_memory.db: not found ({dot['path']})")

    if sym["exists"]:
        files_cnt = sym_c.get("file_meta", sym_c.get("files_meta", 0))
        files_24 = sym_24.get("file_meta", sym_24.get("files_meta", 0))
        print(
            f"  • symbols.db ({sym['size_mb']:.2f} MB • {sym.get('last_updated') or 'n/a'}): "
            f"{sym_c.get('symbols', 0):,} AST symbols • "
            f"{files_cnt:,} indexed files (+{files_24:,} touched 24h)"
        )
    else:
        print(f"  • symbols.db: not found ({sym['path']})")

    if ref["exists"]:
        print(
            f"  • reflex_gates.sqlite ({ref['size_mb']:.2f} MB • {ref.get('last_updated') or 'n/a'}): "
            f"{ref_c.get('reflex_models', 0):,} trained gates • "
            f"{ref_c.get('reflex_samples', 0):,} reflex samples (+{ref_24.get('reflex_samples', 0):,} 24h)"
        )
    else:
        print(f"  • reflex_gates.sqlite: not found ({ref['path']})")
    print("─" * 84)
    print()


def dispatch_organ_and_cognitive_command(cmd: str, args: argparse.Namespace) -> Optional[int]:
    """
    Dispatch Cognitive Sentry, FinOps, Airlock, Hippocampus, Foveal Eyes, and single-organ commands.
    Returns an integer exit code if handled, or None if `cmd` was not matched.
    """
    if cmd in ("context", "csi", "watchdog"):
        show_all = getattr(args, "all", False)
        show_insights = getattr(args, "insights", False)
        target_cid = getattr(args, "conv_id", None)
        auto_flush = getattr(args, "auto", False)
        by_model = getattr(args, "by_model", False)
        is_json = getattr(args, "json", False)

        # Gate Pro-only submodes (`--auto` flush, `--insights`, `--models`), while letting read-only CSI run free!
        if auto_flush or show_insights or by_model:
            _require_pro_cli_feature("glymphatic_flush")
        if by_model:
            return _handle_by_model_leaderboard(args)

        if _is_community_pro_gated("glymphatic_flush"):
            from whole_body_compute.finops_audit import (
                inspect_conversation_lightweight,
                list_conversations_lightweight,
            )

            if show_all:
                items = list_conversations_lightweight(limit=int(getattr(args, "limit", 5) or 5))
                for it in items:
                    it["pro_flush_locked"] = True
                if is_json:
                    print(json.dumps(items, indent=2))
                elif not items:
                    print("\n⚪ No active Antigravity or Claude Code conversations found.\n")
                else:
                    for it in items:
                        print(_render_community_context_banner(it))
                return 0

            lw = inspect_conversation_lightweight(conv_id=target_cid)
            if not lw:
                if is_json:
                    print(
                        json.dumps(
                            {"status": "not_found", "message": "No conversation transcript found"},
                            indent=2,
                        )
                    )
                else:
                    print(
                        "\n⚪ No active Antigravity or Claude Code conversation transcript found.\n"
                    )
                return 1
            lw["pro_flush_locked"] = True
            lw["upgrade_hint"] = "Run `body upgrade --open` ($29/mo Pro) to unlock 1-click `body flush --auto` handoffs."
            if is_json:
                print(json.dumps(lw, indent=2))
            else:
                print(_render_community_context_banner(lw))
            return 0 if lw.get("health_tier") != "RED" else 1

        from whole_body_compute.organs.cognitive_sentry import (
            CognitiveThermalSentry,
            UltradianGlymphaticFlush,
            format_cognitive_insights_report,
            format_context_banner,
        )

        sentry = CognitiveThermalSentry()

        if show_insights:
            insights = sentry.generate_longitudinal_insights(limit=getattr(args, "limit", 25))
            if is_json:
                print(json.dumps(insights, indent=2))
            else:
                print(format_cognitive_insights_report(insights))
            return 0

        if show_all:
            convs = sentry.list_active_conversations(limit=getattr(args, "limit", 5))
            if is_json:
                print(json.dumps([c.to_dict() for c in convs], indent=2))
            else:
                if not convs:
                    print("\n⚪ No active Antigravity conversations found in brain logs.\n")
                for c in convs:
                    print(format_context_banner(c))
            return 0

        metrics = sentry.inspect_conversation(target_cid)
        if not metrics:
            if is_json:
                print(
                    json.dumps(
                        {"status": "not_found", "message": "No conversation transcript found"},
                        indent=2,
                    )
                )
            else:
                print(
                    "\n⚪ No conversation transcript found. Ensure you are running within an Antigravity project.\n"
                )
            return 1

        # Record inspection in MemoryStore telemetry ledger
        try:
            from whole_body_compute.local.dot_memory import get_dot_store

            get_dot_store().record_cognitive_telemetry_event(
                metrics.to_dict(), event_type="CLI_CONTEXT_CHECK"
            )
        except Exception:
            pass

        if is_json:
            print(json.dumps(metrics.to_dict(), indent=2))
        else:
            print(format_context_banner(metrics))

        # Auto-flush if requested and saturated (YELLOW or RED)
        if auto_flush and metrics.health_tier in ("YELLOW", "RED"):
            flush_res = UltradianGlymphaticFlush.run_flush(
                conv_id=metrics.conv_id,
                auto_bridge=True,
            )
            if not is_json:
                print(
                    f"✨ [Zero-Click Handoff] State Capsule `{flush_res['capsule_id']}` saved to dot_memory.db."
                )
                if flush_res.get("new_conversation_link"):
                    print(f"🚀 New Thread:     {flush_res['new_conversation_link']}")
                if flush_res.get("handoff_announcement"):
                    print(
                        f"\n📣 [AGENT HANDOFF ANNOUNCEMENT - INCLUDE THIS LINK IN YOUR REPLY TO THE USER]:\n"
                        f"{flush_res['handoff_announcement']}\n"
                    )
                print("📋 Resumption prompt copied to macOS clipboard via pbcopy.")
                print("=" * 80)
                print(flush_res["resumption_prompt"])
                print("=" * 80 + "\n")

        return 0 if metrics.health_tier != "RED" else 1

    if cmd in ("flush", "handoff"):
        _require_pro_cli_feature("glymphatic_flush")
        from whole_body_compute.organs.cognitive_sentry import UltradianGlymphaticFlush

        target_cid = getattr(args, "conv_id", None)
        goal = getattr(args, "goal", None)
        milestone = getattr(args, "milestone", None)
        next_step = getattr(args, "next_step", None)
        artifacts = getattr(args, "artifacts", None)
        slack_thread = getattr(args, "slack_thread", None)
        auto_bridge = getattr(args, "auto", False)
        no_spawn = getattr(args, "no_spawn", False)
        explicit_spawn = getattr(args, "spawn", None)
        spawn_conv: Optional[bool] = (
            False if no_spawn else (True if explicit_spawn else None)
        )
        spawn_app = getattr(args, "spawn_app", "Antigravity") or "Antigravity"
        submit_spawned = not bool(getattr(args, "no_submit", False))
        evict_models = getattr(args, "evict_models", False)
        spawn_model = getattr(args, "model", None)
        is_json = getattr(args, "json", False)

        res = UltradianGlymphaticFlush.run_flush(
            conv_id=target_cid,
            goal=goal,
            milestone=milestone,
            next_step=next_step,
            artifacts=artifacts,
            slack_thread=slack_thread,
            auto_bridge=auto_bridge,
            spawn_conversation=spawn_conv,
            spawn_app=spawn_app,
            submit_spawned=submit_spawned,
            evict_models=evict_models,
            model=spawn_model,
        )
        feat_attr = None
        try:
            from whole_body_compute.features import record_flush_for_active_feature

            feat_res = record_flush_for_active_feature(
                res,
                explicit_feature=getattr(args, "feature", None),
                disabled=bool(getattr(args, "no_feature", False)),
            )
            if feat_res:
                feat_attr = {
                    "feature_key": feat_res["feature_key"],
                    "resolution": feat_res.get("resolution"),
                    "confidence": feat_res.get("confidence"),
                }
                res["feature_attribution"] = feat_attr
                prompt_str = res.get("resumption_prompt") or ""
                badge = f"[Active Feature: {feat_attr['feature_key']}]"
                if prompt_str and badge not in prompt_str:
                    res["resumption_prompt"] = f"{badge}\n{prompt_str}"
        except Exception:
            pass

        if is_json:
            print(json.dumps(res, indent=2))
        else:
            print("\n🧠 [Ultradian Glymphatic Flush & Context Handoff]")
            print("=" * 80)
            print(f"  • Capsule ID:     {res['capsule_id']} (Conv: {res['short_id']})")
            if feat_attr:
                print(
                    f"  • Feature:        {feat_attr['feature_key']} "
                    f"({feat_attr['resolution']}, conf {feat_attr['confidence']:.2f})"
                )
            print(
                f"  • Saturation:     CSI {res['csi']:.3f} • Tier: {res['health_tier']} "
                f"({res['steps']} steps, {res['transcript_kb']:.0f} KB)"
            )
            print(f"  • Grounding:      {res['capsule']['git_status_summary']}")
            print(f"  • Artifacts:      {len(res['capsule']['artifact_digests'])} cryptographic SHA-256 digests")
            if res["capsule"]["slack_metadata"]:
                slack_s = (
                    res["capsule"]["slack_metadata"].get("permalink")
                    or res["capsule"]["slack_metadata"].get("thread_ts")
                )
                print(f"  • External Comms: Slack thread {slack_s}")
            print("  • Hippocampus:    Persisted to SQLite WAL (~/.whole_body_compute/dot_memory.db)")
            print(
                f"  • Metabolic Flush: {res['hygiene'].get('purged_noise', 0)} noise rows purged, "
                f"{res['hygiene'].get('purged_duplicates', 0)} duplicates removed"
            )
            if auto_bridge or spawn_conv:
                bridge_info = res.get("bridge") or {}
                new_link = res.get("new_conversation_link") or bridge_info.get("new_conversation_link")
                spawn_badge = (
                    f"🚀 Spawned fresh thread in {spawn_app}"
                    if bridge_info.get("conversation_spawned")
                    else "⚪ Auto-spawn skipped"
                )
                print(
                    f"  • Zero-Click:     📋 Copied to clipboard (pbcopy) • {spawn_badge} • ⚡ IPC emitted • 🔊 Spoken alert"
                )
                if new_link:
                    print(f"  • New Thread:     {new_link}")
            if evict_models and res.get("perfusion"):
                print(
                    f"  • Perfusion:      Reclaimed {res['perfusion'].get('reclaimed_ram_gb', 0):.1f} GB Unified RAM"
                )
            print("=" * 80)
            if res.get("handoff_announcement"):
                print(
                    "\n📣 [AGENT HANDOFF ANNOUNCEMENT - INCLUDE THIS LINK IN YOUR REPLY TO THE USER]:"
                )
                print(res["handoff_announcement"])
            print("\n📋 [Ready-to-Paste Resumption Prompt for Fresh Thread]:\n")
            print(res["resumption_prompt"])
            print("\n" + "=" * 80 + "\n")

        return 0

    if cmd in ("bbb", "immune"):
        return cmd_immune(args)

    if cmd in ("brief", "duet", "morning"):
        from whole_body_compute.brief import (
            build_sovereign_briefing,
            format_briefing_terminal,
            run_interactive_approval_gate,
            speak_briefing,
        )

        channel = getattr(args, "channel", "morning") or "morning"
        window = getattr(args, "window", "24h") or "24h"
        do_speak = getattr(args, "speak", False)
        voice = getattr(args, "voice", "Christopher") or "Christopher"
        speed = float(getattr(args, "speed", 1.35) or 1.35)
        do_approve = getattr(args, "approve", False)
        auto_approve = getattr(args, "auto_approve", False)
        is_json = getattr(args, "json", False)

        briefing = build_sovereign_briefing(
            channel=channel,
            window=window,
        )

        if do_speak:
            briefing["speech_playback"] = speak_briefing(
                briefing.get("spoken_script", ""),
                voice=voice,
                speed=speed,
            )

        if do_approve:
            run_interactive_approval_gate(
                briefing=briefing,
                auto_approve=auto_approve,
            )

        if is_json:
            print(json.dumps(briefing, indent=2))
        else:
            print(format_briefing_terminal(briefing))
        return 0

    if cmd in ("report", "metrics", "scorecard", "kpi"):
        if getattr(args, "subscriptions", False):
            from whole_body_compute.subscription_audit import (
                compute_subscription_burst_audit,
                format_subscription_burst_table,
            )

            sub_days = max(1, int(getattr(args, "days", 28) or 28))
            inc_bench = bool(getattr(args, "include_benchmarks", True))
            sub_report = compute_subscription_burst_audit(
                days=sub_days,
                include_benchmarks=inc_bench,
            )
            if getattr(args, "json", False):
                print(json.dumps(sub_report, indent=2))
            else:
                print(format_subscription_burst_table(sub_report))
            return 0

        if getattr(args, "by_model", False):
            return _handle_by_model_leaderboard(args)

        from pathlib import Path
        from whole_body_compute.metrics import (
            build_canonical_metrics_report,
            format_metrics_terminal_table,
            format_session_handoff_receipt,
            write_metrics_ledger,
        )

        window = getattr(args, "window", None) or "24h"
        trend = getattr(args, "trend", "7d") or "7d"
        conv_id = getattr(args, "conv_id", None)
        write_ledger = getattr(args, "write_ledger", True)
        output_path = getattr(args, "output_path", None)
        show_receipt = getattr(args, "receipt", False)
        is_json = getattr(args, "json", False)

        report = build_canonical_metrics_report(
            window=window,
            trend_window=trend,
            conv_id=conv_id,
        )

        if write_ledger:
            ledger_p = write_metrics_ledger(
                report=report,
                path=Path(output_path) if output_path else None,
            )
            report["ledger_path"] = str(ledger_p)

        if is_json:
            print(json.dumps(report, indent=2))
        elif show_receipt:
            print(format_session_handoff_receipt(report))
        else:
            print(format_metrics_terminal_table(report))
            if write_ledger and report.get("ledger_path"):
                print(f"📄 Synchronized Canonical 5-Pillar Metrics Ledger -> `{report['ledger_path']}`\n")
        return 0

    if cmd == "spend":
        return cmd_spend(args)

    if cmd in ("audit-spend", "audit", "roi", "finops"):
        from pathlib import Path
        from whole_body_compute.finops_audit import (
            _load_standalone_audit_module,
            format_unified_audit_markdown_receipt,
            sanitize_lowering_analysis,
        )

        days = int(getattr(args, "days", 30) or 30)
        raw_price = getattr(args, "price_per_m", None)
        explicit_price = raw_price is not None
        price_per_m = float(raw_price) if explicit_price else 5.0
        raw_seats = getattr(args, "seats", None)
        explicit_seats = raw_seats is not None
        seats = max(1, int(raw_seats)) if explicit_seats else 1
        top = int(getattr(args, "top", 5) or 5)
        export_path = getattr(args, "export_receipt", None)
        is_json = bool(getattr(args, "json", False))
        no_color = bool(getattr(args, "no_color", False))
        no_telemetry = bool(getattr(args, "no_telemetry", False))
        unshielded_only = bool(getattr(args, "unshielded_only", False))
        lowering = bool(getattr(args, "lowering", False))
        raw_ci_dir = getattr(args, "ci_dir", None)
        ci_dir_path = Path(raw_ci_dir).expanduser() if raw_ci_dir else None
        grok_flag = bool(getattr(args, "grok", False))
        raw_grok_dir = getattr(args, "grok_dir", None)
        grok_dir_path = Path(raw_grok_dir).expanduser() if raw_grok_dir else None
        by_client = bool(getattr(args, "by_client", False))
        client_slug = getattr(args, "client_slug", None)
        sync_edge = bool(getattr(args, "sync_edge", False))
        edge_url = str(getattr(args, "edge_url", None) or "https://gateway.wholebodycompute.com")

        edge_sync_res = None
        if sync_edge:
            try:
                from whole_body_compute.cloud_audit import sync_edge_proxy_receipts
                from whole_body_compute.license import LicenseManager

                lic_key = str((LicenseManager().get_status() or {}).get("license_key") or os.environ.get("WBC_LICENSE_KEY") or "")
                edge_sync_res = sync_edge_proxy_receipts(lic_key, edge_base_url=edge_url)
            except Exception as exc:
                edge_sync_res = {"ok": False, "error": str(exc), "synced": 0}

        raw_import_paths = list(getattr(args, "import_paths", None) or [])
        auto_downloads = bool(getattr(args, "auto_downloads", False)) or any(
            str(p).strip().lower() == "auto" for p in raw_import_paths
        )
        import_paths = [p for p in raw_import_paths if str(p).strip().lower() != "auto"]
        auto_dl_missing = False
        if auto_downloads:
            from whole_body_compute.cloud_audit import discover_recent_cloud_exports

            found_dl = discover_recent_cloud_exports()
            if not found_dl:
                auto_dl_missing = True
            for disc_p in found_dl:
                if str(disc_p) not in import_paths:
                    import_paths.append(str(disc_p))
        use_cloud_api = bool(getattr(args, "cloud", False))
        explicit_admin_key = getattr(args, "anthropic_admin_key", None)
        if explicit_admin_key or use_cloud_api:
            from whole_body_compute.cloud_audit import resolve_anthropic_admin_key

            admin_key = resolve_anthropic_admin_key(explicit_admin_key, allow_keychain=use_cloud_api)
        else:
            admin_key = None

        isolated_harness_env = any(
            os.environ.get(k)
            for k in (
                "AGY_BRAIN_DIR",
                "ANTIGRAVITY_BRAIN_DIR",
                "CLAUDE_CODE_DIR",
                "GOOSE_SESSIONS_DB",
                "CURSOR_STORAGE_DIR",
                "CODEX_SESSIONS_DIR",
                "CODEX_HOME",
                "CLINE_STORAGE_DIR",
                "WINDSURF_STORAGE_DIR",
                "AIDER_HISTORY_PATH",
                "CONTINUE_SESSIONS_DIR",
                "ZED_THREADS_DIR",
                "GEMINI_CLI_DIR",
                "GROK_BOT_DIR",
                "GROKBOT_DIR",
                "WBC_AUDIT_HOME_DIR",
            )
        )
        shield_summary = None
        if not unshielded_only and (
            (not isolated_harness_env and ci_dir_path is None and grok_dir_path is None)
            or bool(os.environ.get("WBC_SHIELD_DB_PATH"))
        ):
            try:
                from whole_body_compute.shield import ShieldTelemetryLedger

                win_arg = f"{days}d" if days > 0 else "all"
                shield_summary = ShieldTelemetryLedger().get_summary(
                    price_per_m=(price_per_m if explicit_price else None),
                    window=win_arg,
                )
            except Exception:
                shield_summary = None

        standalone_mod = _load_standalone_audit_module()
        if standalone_mod is None:
            from whole_body_compute.bundled import standalone_audit as standalone_mod

        import inspect

        audit_kwargs: dict[str, Any] = {
            "days": days,
            "price_per_m": price_per_m,
            "seats": seats,
            "top": top,
            "explicit_price_override": explicit_price,
            "unshielded_only": unshielded_only,
            "import_paths": import_paths,
            "shield_ledger_summary": shield_summary,
        }
        try:
            _sig_params = inspect.signature(standalone_mod.run_multi_harness_finops_audit).parameters
            if "ci_dir" in _sig_params:
                audit_kwargs["ci_dir"] = ci_dir_path
            if "lowering" in _sig_params:
                audit_kwargs["lowering"] = lowering
            if "grok_dir" in _sig_params and grok_dir_path is not None:
                audit_kwargs["grok_dir"] = grok_dir_path
        except (TypeError, ValueError):
            pass

        audit = standalone_mod.run_multi_harness_finops_audit(**audit_kwargs)
        if lowering and "lowering_analysis" not in audit:
            audit["lowering_analysis"] = {}
        if isinstance(audit.get("lowering_analysis"), dict):
            audit["lowering_analysis"] = sanitize_lowering_analysis(audit["lowering_analysis"])

        grok_active_sessions = int(
            (((audit.get("harness_breakdown") or {}).get("grok_bot")) or {}).get("threads", 0)
        )
        grok_report = None
        if grok_flag or grok_dir_path is not None or (lowering and grok_active_sessions > 0):
            from whole_body_compute.grok_audit import inspect_grok_bot_telemetry

            grok_in_p = price_per_m if explicit_price else 2.0
            grok_out_p = round(price_per_m * 5.0, 2) if explicit_price else 10.0
            grok_report = inspect_grok_bot_telemetry(
                grok_dir=grok_dir_path,
                days=days,
                in_price_per_m=grok_in_p,
                out_price_per_m=grok_out_p,
            )
            audit["grok_bot_telemetry"] = grok_report

        cloud_sources = []
        if import_paths or use_cloud_api or admin_key:
            from whole_body_compute.cloud_audit import (
                fetch_anthropic_cloud_usage,
                format_cloud_audit_section,
                parse_cloud_export,
                reconcile_cloud_csv_sources,
            )

            for imp in import_paths:
                cloud_sources.append(parse_cloud_export(imp, days=days, price_per_m=price_per_m))
            if use_cloud_api or admin_key:
                cloud_sources.append(fetch_anthropic_cloud_usage(admin_key or "", days=days))
            cloud_sources = reconcile_cloud_csv_sources(cloud_sources)
            audit["cloud_usage"] = cloud_sources

        show_team = bool((explicit_seats and seats > 1) or export_path)
        if export_path:
            out_p = Path(export_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            md_receipt = format_unified_audit_markdown_receipt(audit, show_team=show_team)
            if grok_report is not None and "## Grok Bot" not in md_receipt:
                from whole_body_compute.grok_audit import format_grok_audit_section

                md_receipt = (
                    md_receipt.rstrip()
                    + "\n"
                    + format_grok_audit_section(grok_report, markdown=True)
                    + "\n"
                )
            out_p.write_text(
                md_receipt,
                encoding="utf-8",
            )
            audit["exported_receipt_path"] = str(out_p)

        dl_hint = "No ~/Downloads file: console.anthropic.com/settings/cost or claude.ai export"
        if auto_dl_missing:
            audit["cloud_download_hint"] = dl_hint

        if not no_telemetry and os.environ.get("DO_NOT_TRACK", "").strip().lower() not in ("1", "true", "yes", "on"):
            try:
                from whole_body_compute.procedural_telemetry import track_wbc_event

                hb_t = audit.get("harness_breakdown", {}) or {}
                active_h = [k for k, v in hb_t.items() if isinstance(v, dict) and int(v.get("threads", 0)) > 0]
                track_wbc_event(
                    "wbc_audit_completed",
                    {
                        "mode": "body_audit_cli",
                        "command": cmd,
                        "is_qualified_audit": int(audit.get("conversations_scanned", 0)) > 0,
                        "window_days": days,
                        "conversations_scanned": int(audit.get("conversations_scanned", 0)),
                        "total_steps": int(audit.get("total_steps", 0)),
                        "active_harnesses": ",".join(active_h),
                        "active_harnesses_count": len(active_h),
                        "exact_api_spend_usd": float(
                            (audit.get("measured_spend") or {}).get("exact_api_spend_usd", 0.0)
                        ),
                        "wasted_spend_usd": float(audit.get("wasted_spend_usd", 0.0)),
                        "savings_pct": float(audit.get("savings_pct", 0.0)),
                    },
                )
            except Exception:
                pass

        if is_json:
            json_audit = dict(audit)
            json_audit.pop("_local_titles_by_id", None)
            if edge_sync_res is not None:
                json_audit["edge_sync"] = edge_sync_res
            if by_client or client_slug:
                try:
                    from whole_body_compute.shield import get_proxy_client_summary

                    json_audit["proxy_by_client"] = get_proxy_client_summary(
                        window=(f"{days}d" if days > 0 else "all"),
                        client_filter=client_slug,
                    )
                except Exception:
                    pass
            print(json.dumps(json_audit, indent=2))
        else:
            use_color = False if no_color else None
            print(
                standalone_mod.format_standalone_receipt(
                    audit,
                    color=use_color,
                    show_team=show_team,
                    cli_mode=True,
                )
            )
            if grok_report is not None:
                from whole_body_compute.grok_audit import format_grok_audit_section

                print(format_grok_audit_section(grok_report, color=use_color))
            if cloud_sources:
                print(format_cloud_audit_section(cloud_sources))
            show_proxy_section = bool(by_client or client_slug) or (
                not unshielded_only
                and (
                    (not isolated_harness_env and ci_dir_path is None and grok_dir_path is None)
                    or bool(os.environ.get("WBC_SHIELD_DB_PATH") or os.environ.get("WBC_DATA_DIR"))
                )
            )
            if show_proxy_section:
                try:
                    from whole_body_compute.cloud_audit import format_proxy_client_receipt
                    from whole_body_compute.shield import get_proxy_client_summary

                    p_sum = get_proxy_client_summary(
                        window=(f"{days}d" if days > 0 else "all"),
                        client_filter=client_slug,
                    )
                    cli_calls = int(p_sum.get("claude_cli_calls") or 0)
                    if by_client or client_slug:
                        clients_cfg = {}
                        try:
                            from whole_body_compute.proxy.chore_router import load_clients_config

                            loaded_cfg = load_clients_config()
                            if isinstance(loaded_cfg, dict):
                                clients_cfg = loaded_cfg
                        except Exception:
                            pass
                        print(format_proxy_client_receipt(p_sum, clients_cfg=clients_cfg))
                    elif cli_calls > 0:
                        print(f"\n💸 FinOps API Proxy - Route Accounting ({p_sum.get('window', 'all')}):")

                    if (by_client or client_slug) and int(p_sum.get("total_calls") or 0) > 0 or cli_calls > 0:
                        local_calls = int(p_sum.get("local_metal_calls") or 0)
                        local_saved = float(p_sum.get("local_metal_saved_usd") or 0.0)
                        cache_saved = float(p_sum.get("cache_saved_usd") or 0.0)
                        cli_avoided = float(p_sum.get("claude_cli_api_avoided_usd") or 0.0)
                        cli_sub_eq = float(p_sum.get("claude_cli_subscription_equiv_usd") or 0.0)
                        print(
                            f"   • Local Metal ($0.00 compute): ${local_saved:,.4f} saved ({local_calls:,} calls) • "
                            f"Prompt Cache Savings: ${cache_saved:,.4f}"
                        )
                        if cli_calls > 0:
                            print(
                                f"   • Shifted to Claude Subscription Quota - API Meter Avoided via Claude CLI: "
                                f"${cli_avoided:,.4f} (burned ~${cli_sub_eq:,.4f} Claude Pro/Max quota across "
                                f"{cli_calls:,} calls - not $0 compute)"
                            )
                except Exception:
                    pass
            if auto_dl_missing:
                print(f"  {dl_hint}")
            if export_path:
                print(f"  Exported Markdown receipt -> {export_path}")
        return 0

    if cmd in ("team-sync", "hive-sync", "share-exemplars"):
        from whole_body_compute.license import LicenseManager
        from whole_body_compute.pro_loader import ProUpgradeRequiredError

        gate = LicenseManager().check_feature_gate("team_sync")
        if not gate.get("allowed"):
            raise ProUpgradeRequiredError(gate.get("upgrade_nudge") or "Requires Whole Body Compute Team ($79/seat/mo).")

        from whole_body_compute.local.dot_memory import get_dot_store

        sync_path = getattr(args, "path", ".agents/team_exemplars.jsonl")
        is_json = getattr(args, "json", False)
        res = get_dot_store().sync_team_exemplars(sync_path=sync_path)
        if is_json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"🧠 [Team Hive-Mind Exemplar Sync] {res['sync_path']}\n"
                f"  • Imported Teammate Exemplars: +{res['imported_count']}\n"
                f"  • Exported Local Exemplars:    +{res['exported_count']}\n"
                f"  • Total Shared Team Ledger:    {res['total_team_exemplars']} verified patterns\n"
                f"  • Team Local Autonomy Rate:    {res['current_local_autonomy_pct']:.1f}% (+{res['team_autonomy_boost_pct']:.1f}% Hive-Mind Boost)"
            )
        return 0

    if cmd in ("license", "tier", "pricing", "upgrade", "plan", "activate"):
        from whole_body_compute.license import (
            POLAR_CHECKOUT_URLS,
            LicenseManager,
            build_checkout_url,
            format_license_and_pricing_card,
            format_license_status_summary,
            normalize_license_key,
        )

        mgr = LicenseManager()
        set_t = getattr(args, "set_tier", None)
        raw_act_flag = getattr(args, "activate_key", None)
        raw_pos = getattr(args, "license_key_pos", None)
        raw_extra = getattr(args, "license_key_extra", None)
        polar_org = getattr(args, "polar_org_id", None)
        deact = getattr(args, "deactivate", False)
        offline = getattr(args, "offline", False)
        wheel_path = getattr(args, "wheel_path", None)
        wheel_url = getattr(args, "wheel_url", None)
        no_install_wheel = getattr(args, "no_install_wheel", False)
        reinstall_wheel = getattr(args, "reinstall_wheel", False)
        chk_f = getattr(args, "check_feature", None)
        open_checkout = getattr(args, "open_checkout", None)
        no_browser = bool(getattr(args, "no_browser", False))
        daily_int = getattr(args, "daily_interceptions", 0)
        daily_off = getattr(args, "daily_silicon_offloads", 0)
        daily_ac = getattr(args, "daily_anti_cheat_blocks", 0)
        verbose = bool(getattr(args, "verbose", False))
        is_json = getattr(args, "json", False)

        explicit_activate_subcmd = bool(
            isinstance(raw_pos, str) and raw_pos.strip().lower() == "activate"
        )
        if raw_act_flag is not None:
            act_key = normalize_license_key(raw_act_flag)
        elif explicit_activate_subcmd:
            act_key = normalize_license_key(raw_extra)
        elif raw_pos is not None:
            act_key = normalize_license_key(raw_pos)
        else:
            act_key = ""

        missing_activate_key = bool(
            not act_key
            and (
                explicit_activate_subcmd
                or (
                    cmd == "activate"
                    and not any((reinstall_wheel, wheel_path, deact, set_t, chk_f, open_checkout))
                )
            )
        )

        try:
            if missing_activate_key:
                raise ValueError(
                    "Missing license key. Usage: `body activate <KEY>` or `body license activate <KEY>`."
                )
            if act_key:
                status = mgr.activate_polar_key(
                    act_key,
                    organization_id=polar_org,
                    offline=offline,
                    wheel_path=wheel_path,
                    wheel_url=wheel_url,
                    install_wheel=False if no_install_wheel else None,
                )
            elif reinstall_wheel:
                status = mgr.reinstall_pro_wheel(wheel_path=wheel_path, wheel_url=wheel_url)
            elif wheel_path:
                from whole_body_compute.pro_loader import install_pro_wheel

                install_res = install_pro_wheel(wheel_path)
                status = mgr.get_status()
                status["pro_plugin_install"] = install_res
            elif deact:
                status = mgr.deactivate_license()
            elif set_t:
                status = mgr.set_tier(set_t)
            else:
                status = mgr.get_status()
        except (ValueError, RuntimeError, OSError) as err:
            if is_json:
                print(json.dumps({"error": str(err)}, indent=2))
            else:
                print(f"Error: {err}")
            return 1

        if open_checkout:
            cohort_id = None
            try:
                from whole_body_compute.procedural_telemetry import TelemetryConsentManager, track_wbc_event

                cohort_id = TelemetryConsentManager().get_cohort_id()
            except Exception:
                track_wbc_event = None  # type: ignore[assignment]

            checkout_url = build_checkout_url(open_checkout, surface=f"cli_{cmd}", cohort_id=cohort_id)
            polar_direct_url = build_checkout_url(
                open_checkout, surface=f"cli_{cmd}", cohort_id=cohort_id, direct_polar=True
            )
            opened_browser = False
            if (
                not no_browser
                and "PYTEST_CURRENT_TEST" not in os.environ
                and os.environ.get("CI", "").lower() not in ("1", "true", "yes")
            ):
                try:
                    import webbrowser

                    opened_browser = bool(webbrowser.open(checkout_url))
                except Exception:
                    opened_browser = False

            if track_wbc_event is not None:
                try:
                    track_wbc_event(
                        "wbc_checkout_clicked",
                        {
                            "tier": open_checkout,
                            "surface": f"cli_{cmd}",
                            "current_tier": str(status.get("tier") or "community"),
                            "opened_browser": opened_browser,
                        },
                    )
                except Exception:
                    pass

            status["checkout_opened"] = {
                "tier": open_checkout,
                "checkout_url": checkout_url,
                "polar_url": polar_direct_url,
                "opened_browser": opened_browser,
            }
        elif not any((act_key, reinstall_wheel, wheel_path, deact, set_t, chk_f)):
            try:
                from whole_body_compute.procedural_telemetry import track_wbc_event

                track_wbc_event(
                    "wbc_pricing_viewed",
                    {
                        "surface": f"cli_{cmd}",
                        "current_tier": str(status.get("tier") or "community"),
                    },
                )
            except Exception:
                pass

        if chk_f:
            gate = mgr.check_feature_gate(
                chk_f,
                daily_interceptions=daily_int,
                daily_silicon_offloads=daily_off,
                daily_anti_cheat_blocks=daily_ac,
            )
            status["feature_gate"] = gate

        if is_json:
            print(json.dumps(status, indent=2))
        else:
            if verbose or cmd in ("pricing", "upgrade", "plan"):
                print(format_license_and_pricing_card(status))
            else:
                print(format_license_status_summary(status))
            if open_checkout and status.get("checkout_opened"):
                co = status["checkout_opened"]
                state_tag = "Opened in browser" if co["opened_browser"] else "Checkout link ready"
                print(
                    f"  🛒 [{state_tag}] Whole Body Compute {open_checkout.title()} Checkout:\n"
                    f"     -> {co['checkout_url']}\n"
                    f"     -> Direct Polar: {POLAR_CHECKOUT_URLS.get(open_checkout, co['polar_url'])}\n"
                    f"     -> After purchase, run: `body license --activate <POLAR_KEY>`\n"
                )
            if chk_f and status.get("feature_gate", {}).get("upgrade_nudge"):
                print(f"  {status['feature_gate']['upgrade_nudge']}\n")
        return 0

    if cmd == "airlock":
        from pathlib import Path
        from whole_body_compute.local.benchmark import (
            _extract_selective_bundle_text,
            format_airlock_3arm_benchmark_table,
            run_airlock_3arm_benchmark,
        )
        from whole_body_compute.local.symbols import LocalSymbolIndex
        from whole_body_compute.organs.immune import (
            _render_pyi_skeleton_fallback,
            classify_airlock_permeability,
        )

        action = getattr(args, "action", "benchmark") or "benchmark"
        target = getattr(args, "target", None)
        query = getattr(args, "query", "") or ""
        symbol = getattr(args, "symbol", "") or ""
        is_json = getattr(args, "json", False)

        if action == "skeleton":
            if not target:
                print("Error: target file path is required for `body airlock skeleton <target>`.", file=sys.stderr)
                return 1
            idx = LocalSymbolIndex()
            if hasattr(idx, "render_skeleton"):
                res = idx.render_skeleton(target)
            else:
                res = _render_pyi_skeleton_fallback(Path(target))
            if is_json:
                print(json.dumps({"action": "skeleton", "target": target, "skeleton": res}, indent=2))
            else:
                print(res if isinstance(res, str) else json.dumps(res, indent=2))
            return 0

        if action == "zoom":
            if not target or not symbol:
                print("Error: target and --symbol are required for `body airlock zoom <target> --symbol <sym>`.", file=sys.stderr)
                return 1
            idx = LocalSymbolIndex()
            if hasattr(idx, "zoom_symbol"):
                res = idx.zoom_symbol(target, symbol)
            else:
                import ast

                fpath = Path(target)
                raw = fpath.read_text(encoding="utf-8", errors="replace")
                lines = raw.splitlines()
                tree = ast.parse(raw, filename=str(fpath))
                matched_slice = f"Symbol '{symbol}' not found in {target}."
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
                        s_ln = max(1, node.lineno)
                        e_ln = min(len(lines), getattr(node, "end_lineno", s_ln + 50))
                        numbered = [f"{s_ln + i:4d}: {ln}" for i, ln in enumerate(lines[s_ln - 1 : e_ln])]
                        matched_slice = f"# Zoom Symbol `{symbol}` in {fpath.name} (L{s_ln}-L{e_ln})\n" + "\n".join(numbered)
                        break
                res = matched_slice
            if is_json:
                print(json.dumps({"action": "zoom", "target": target, "symbol": symbol, "result": res}, indent=2))
            else:
                print(res if isinstance(res, str) else json.dumps(res, indent=2))
            return 0

        if action == "bundle":
            if not target:
                print("Error: target is required for `body airlock bundle <target> -q '<query>'`.", file=sys.stderr)
                return 1
            idx = LocalSymbolIndex()
            if hasattr(idx, "build_selective_bundle"):
                res = idx.build_selective_bundle(target, query)
            else:
                res = _extract_selective_bundle_text(Path(target), query, [])
            if is_json or isinstance(res, dict):
                print(json.dumps(res if isinstance(res, dict) else {"action": "bundle", "target": target, "query": query, "bundle": res}, indent=2))
            else:
                print(res)
            return 0

        if action == "classify":
            q_str = query or (target or "")
            res = classify_airlock_permeability(
                task_query=q_str,
                file_count_est=getattr(args, "files", 1),
                retry_strikes=getattr(args, "strikes", 0),
            )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"🛡️  BBB Airlock Permeability Mode: {res['mode']}")
                print(f"  • Reason:              {res['reason']}")
                print(f"  • Allow Raw Read:      {res['allow_raw_read']}")
                print(f"  • Recommended Command: {res['recommended_command']}")
            return 0

        if action == "benchmark":
            report = run_airlock_3arm_benchmark()
            if is_json:
                print(json.dumps(report, indent=2))
            else:
                print(format_airlock_3arm_benchmark_table(report))
            return 0

        if action == "learn":
            if not target or not query:
                print(
                    'Error: target and -q "<lesson>" are required for `body airlock learn <target> [--symbol <sym>] -q "<lesson>"`.',
                    file=sys.stderr,
                )
                return 1
            from whole_body_compute.local.dot_memory import get_dot_store

            mastery = get_dot_store().record_airlock_outcome(
                target_file=target,
                outcome="escalated_to_cloud",
                symbol_name=symbol,
                lesson=query,
            )
            payload = {
                "action": "learn",
                "target": target,
                "symbol": symbol,
                "lesson": query,
                "mastery": mastery,
            }
            if is_json:
                print(json.dumps(payload, indent=2))
            else:
                sym_tag = f"::{symbol}" if symbol else ""
                print(f"🧠 Recorded Airlock Lesson for `{target}{sym_tag}`: {query}")
                print(
                    f"  • Mastery Score:     {mastery['mastery_score'] * 100:.1f}% "
                    f"({mastery['local_passes']}/{mastery['total_runs']} local passes, {mastery['escalations']} escalations)"
                )
                print(f"  • Recommended Valve: {mastery['recommended_valve']}")
            return 0

        if action == "mastery":
            from whole_body_compute.local.dot_memory import get_dot_store

            store = get_dot_store()
            if target:
                m_res = store.get_file_mastery(target)
                if is_json:
                    print(json.dumps(m_res, indent=2))
                else:
                    print(f"📊 Airlock File Mastery: {m_res['target_file']}")
                    print(f"  • Total Runs:        {m_res['total_runs']}")
                    print(f"  • Local Passes:      {m_res['local_passes']}")
                    print(f"  • Escalations:       {m_res['escalations']}")
                    print(f"  • Mastery Score:     {m_res['mastery_score'] * 100:.1f}%")
                    print(f"  • Recommended Valve: {m_res['recommended_valve']}")
            else:
                all_m = store.get_all_file_mastery()
                if is_json:
                    print(json.dumps({"files": all_m}, indent=2))
                else:
                    print(f"📊 Airlock File Mastery Ledger ({len(all_m)} tracked files)")
                    for m_res in all_m:
                        print(
                            f"  • {m_res['target_file']:<28} | "
                            f"score={m_res['mastery_score'] * 100:5.1f}% "
                            f"({m_res['local_passes']}/{m_res['total_runs']} local, {m_res['escalations']} esc) "
                            f"-> {m_res['recommended_valve']}"
                        )
            return 0

    if cmd in ("memory", "hippocampus"):
        remember_fact = getattr(args, "remember", None)
        recall_query = getattr(args, "recall", None)
        deja_vu = getattr(args, "deja_vu", None)
        rewind_query = getattr(args, "rewind", None)
        decay = getattr(args, "decay", False)
        decompose_transcript = getattr(args, "decompose", None)
        where_query = getattr(args, "where", None)
        docs_query = getattr(args, "docs", None)
        refresh_hot_map = bool(getattr(args, "refresh_hot_map", False))
        stats_flag = bool(getattr(args, "stats", False))
        is_json = getattr(args, "json", False)

        if stats_flag:
            stats = _collect_unified_memory_stats()
            if is_json:
                print(json.dumps(stats, indent=2))
            else:
                _print_unified_memory_stats(stats)
            return 0

        if docs_query is not None:
            t0_docs = time.perf_counter()
            docs_limit = max(1, int(getattr(args, "where_limit", 8) or 8))
            used_fallback = False
            try:
                doc_mod = importlib.import_module("whole_body_compute.local.doc_index")
                if getattr(doc_mod, "__wbc_pro_stub__", False):
                    raise NotImplementedError("doc_index is a Community Pro stub")
                search_fn = getattr(doc_mod, "search_doc_sections", None)
                if not callable(search_fn):
                    raise AttributeError("search_doc_sections unavailable")
                matches = search_fn(docs_query, limit=docs_limit)
                if not isinstance(matches, list):
                    raise TypeError("search_doc_sections returned non-list")
            except (ImportError, NotImplementedError, AttributeError, TypeError, RuntimeError):
                used_fallback = True
                matches = _raw_search_agents_docs(docs_query, limit=docs_limit)

            rendered_lines: list[str] = []
            for m in matches:
                anchor = m.get("anchor") or f"{m['file_path']}:L{m['line_start']}-L{m['line_end']}"
                rendered_lines.append(f"{anchor}  {m['heading']}")
                if m.get("snippet"):
                    rendered_lines.append(f"  {m['snippet']}")

            if matches and ("PYTEST_CURRENT_TEST" not in os.environ or os.environ.get("WBC_SHIELD_DB_PATH")):
                try:
                    from pathlib import Path

                    from whole_body_compute.shield import record_shield_event

                    seen_files: set[str] = set()
                    raw_bytes = 0
                    for m in matches:
                        fp = str(m.get("file_path") or "")
                        if not fp or fp in seen_files:
                            continue
                        seen_files.add(fp)
                        p = Path(fp)
                        if not p.is_absolute():
                            p = Path.cwd() / p
                        if p.is_file():
                            raw_bytes += p.stat().st_size
                    served_bytes = len("\n".join(rendered_lines).encode("utf-8"))
                    raw_tok = max(1, raw_bytes // 4)
                    comp_tok = max(1, served_bytes // 4)
                    saved_tok = max(0, raw_tok - comp_tok)
                    if saved_tok > 0:
                        record_shield_event(
                            event_type="doc_section_served",
                            target=f"docs:{docs_query[:60]}",
                            raw_tokens_est=raw_tok,
                            compressed_tokens_est=comp_tok,
                            tokens_saved=saved_tok,
                            latency_ms=round((time.perf_counter() - t0_docs) * 1000.0, 2),
                            action_mode="raw_fallback" if used_fallback else "doc_index_hit",
                        )
                except Exception:  # noqa: BLE001, S110
                    pass

            if is_json:
                print(
                    json.dumps(
                        {
                            "query": docs_query,
                            "count": len(matches),
                            "fallback": used_fallback,
                            "matches": matches,
                        },
                        indent=2,
                    )
                )
            else:
                if not matches:
                    print(f"No .agents doc sections found for '{docs_query}'.")
                else:
                    print("\n".join(rendered_lines))
            return 0

        if where_query is not None:
            try:
                from whole_body_compute.local.hot_map import where_is
            except ImportError:
                msg = (
                    "Hot-Map symbol index (`body memory --where`) is unavailable in this Open-Core build. "
                    "Use `body scout --slice <file>:<Symbol>` or upgrade at https://wholebodycompute.com/pricing."
                )
                if is_json:
                    print(
                        json.dumps(
                            {
                                "status": "unavailable",
                                "query": where_query,
                                "count": 0,
                                "matches": [],
                                "message": msg,
                            },
                            indent=2,
                        )
                    )
                else:
                    print(msg)
                return 0

            t0_where = time.perf_counter()
            where_limit = max(1, int(getattr(args, "where_limit", 10) or 10))
            matches = where_is(where_query, limit=where_limit)
            rendered_where: list[str] = []
            for m in matches:
                sig = f"  {m['signature']}" if m.get("signature") else ""
                kind_s = f"{m['kind']} " if m.get("kind") else ""
                rendered_where.append(f"{m['file_path']}:{m['line_start']}-{m['line_end']}  {kind_s}{m['name']}{sig}")

            if matches and ("PYTEST_CURRENT_TEST" not in os.environ or os.environ.get("WBC_SHIELD_DB_PATH")):
                try:
                    from pathlib import Path

                    from whole_body_compute.shield import record_shield_event

                    # Conservative: count up to 3 unique matched source files avoided
                    seen_files: set[str] = set()
                    raw_bytes = 0
                    for m in matches:
                        fp = str(m.get("file_path") or "")
                        if not fp or fp in seen_files:
                            continue
                        seen_files.add(fp)
                        p = Path(fp)
                        if not p.is_absolute():
                            p = Path.cwd() / p
                        if p.is_file():
                            raw_bytes += p.stat().st_size
                        if len(seen_files) >= 3:
                            break
                    served_bytes = len("\n".join(rendered_where).encode("utf-8"))
                    raw_tok = max(1, raw_bytes // 4)
                    comp_tok = max(1, served_bytes // 4)
                    saved_tok = max(0, raw_tok - comp_tok)
                    if saved_tok > 0:
                        record_shield_event(
                            event_type="symbol_where_served",
                            target=f"where:{where_query[:60]}",
                            raw_tokens_est=raw_tok,
                            compressed_tokens_est=comp_tok,
                            tokens_saved=saved_tok,
                            latency_ms=round((time.perf_counter() - t0_where) * 1000.0, 2),
                            action_mode="symbols_ro_hit",
                        )
                except Exception:  # noqa: BLE001, S110
                    pass

            if is_json:
                print(
                    json.dumps(
                        {
                            "query": where_query,
                            "count": len(matches),
                            "matches": matches,
                        },
                        indent=2,
                    )
                )
            else:
                if not matches:
                    print(f"No symbol matches found for '{where_query}'.")
                else:
                    print("\n".join(rendered_where))
            return 0

        if refresh_hot_map:
            try:
                from whole_body_compute.local.hot_map import (
                    render_hot_map_block,
                    sync_hot_map_cards,
                )
            except ImportError:
                msg = (
                    "Hot-Map card sync (`body memory --refresh-hot-map`) is unavailable in this Open-Core build. "
                    "Upgrade at https://wholebodycompute.com/pricing."
                )
                if is_json:
                    print(
                        json.dumps(
                            {
                                "status": "unavailable",
                                "updated": False,
                                "message": msg,
                            },
                            indent=2,
                        )
                    )
                else:
                    print(msg)
                return 0

            sync_res = sync_hot_map_cards(force=True)
            if is_json:
                print(json.dumps(sync_res, indent=2))
            else:
                print(render_hot_map_block(force_refresh=False))
            return 0

        if (
            remember_fact is not None
            or recall_query is not None
            or deja_vu is not None
            or rewind_query is not None
            or decay
            or decompose_transcript is not None
        ):
            from whole_body_compute.local.dot_memory import get_dot_store

            store = get_dot_store()

            if remember_fact is not None:
                mem_res = store.add_memory(fact=remember_fact)
                with store._connect() as conn:
                    mem_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                out_data = {
                    "status": "stored",
                    "fact": remember_fact,
                    "memory_id": mem_res.get("memory_id"),
                    "memory_count": mem_count,
                }
                if is_json:
                    print(json.dumps(out_data, indent=2))
                else:
                    print("🧠 [Whole Body Compute Hippocampus: Fact Stored]")
                    print(f"  • Fact:         {remember_fact}")
                    print(f"  • Memory Count: {mem_count}")
                    if mem_res.get("memory_id"):
                        print(f"  • Memory ID:    {mem_res['memory_id']}")
                return 0

            if recall_query is not None:
                t0_rec = time.monotonic()
                matches = store.recall(recall_query, top_k=5, record_access=False)
                if not matches:
                    matches = store.search(recall_query, top_k=5, use_embeddings=False, record_access=False)
                hit_ids = [int(m["id"]) for m in matches if float(m.get("score", 0.0)) > 0.0]
                if hit_ids:
                    store._record_memory_recall_events(
                        hit_ids,
                        mode="cli_recall",
                        conv_id=os.environ.get("WBC_CONVERSATION_ID", ""),
                        elapsed_ms=(time.monotonic() - t0_rec) * 1000.0,
                        top_score=float(matches[0].get("score", 0.0)) if matches else 0.0,
                    )
                with store._connect() as conn:
                    mem_count = conn.execute("SELECT COUNT(*) FROM memories WHERE COALESCE(archived, 0) = 0").fetchone()[0]
                out_data = {
                    "query": recall_query,
                    "memory_count": mem_count,
                    "matches": matches,
                    "count": len(matches),
                }
                if is_json:
                    print(json.dumps(out_data, indent=2))
                else:
                    print(f"🔍 [Whole Body Compute Hippocampus: Recall for '{recall_query}'] ({len(matches)} matches)")
                    for m in matches:
                        print(f"  • {m.get('fact') or m.get('content')}")
                return 0

            if deja_vu is not None:
                match = store.check_deja_vu(deja_vu)
                if is_json:
                    print(json.dumps(match or {"matched": False, "query": deja_vu}, indent=2))
                else:
                    if match:
                        print("🔮 [Déjà Vu Match Detected]")
                        print(f"  • Memory ID:   {match['memory_id']}")
                        print(f"  • Score:       {match['score']:.2f}")
                        print(f"  • Commit Ref:  {match.get('commit_ref') or 'None'}")
                        print(f"  • Content:     {match['content']}")
                    else:
                        print("⚪ No prior bug or stack trace match found in memory/timeline.")
                return 0

            if rewind_query is not None:
                timeline = store.rewind_timeline(query=rewind_query)
                if is_json:
                    print(json.dumps(timeline, indent=2))
                else:
                    print(
                        f"⏪ [Episodic Timeline Rewind for '{rewind_query}'] ({len(timeline)} events)"
                    )
                    for ev in timeline:
                        ts_str = time.strftime(
                            "%Y-%m-%d %H:%M:%S", time.localtime(ev["timestamp"])
                        )
                        app_s = f"[{ev['app_name']}]" if ev["app_name"] else ""
                        print(f"  • {ts_str} {app_s} {ev['summary']}")
                        if ev.get("git_commit"):
                            print(f"    (git: {ev.get('git_branch', '')}@{ev['git_commit']})")
                return 0

            if decay:
                decay_res = store.apply_salience_decay()
                if is_json:
                    print(json.dumps(decay_res, indent=2))
                else:
                    print("🧠 [Ebbinghaus Salience Decay Applied]")
                    print(f"  • Evaluated: {decay_res['evaluated']}")
                    print(f"  • Active:    {decay_res['active']}")
                    print(f"  • Archived:  {decay_res['archived']}")
                return 0

            if decompose_transcript is not None:
                from whole_body_compute.integrations.vault_agent import VaultAgent

                agent = VaultAgent()
                decomposed = agent.decompose_voice_memo(
                    decompose_transcript, memory_store=store
                )
                for note in decomposed.get("atomic_notes", []):
                    title = note.get("title", "Note")
                    content = note.get("content", "")
                    store.add_memory(fact=f"{title}: {content}", category="note", tags="decomposed")
                if is_json:
                    print(json.dumps(decomposed, indent=2))
                else:
                    print("🎙️  [Voice-to-Zettelkasten Decomposed]")
                    print(f"  • Atomic Notes:       {len(decomposed['atomic_notes'])}")
                    for n in decomposed["atomic_notes"]:
                        print(
                            f"    - Title: {n['title']} (links: {', '.join(n.get('wikilinks', []))})"
                        )
                    print(
                        f"  • Action Tickets:     {len(decomposed['engineering_tickets'])}"
                    )
                    for t in decomposed["engineering_tickets"]:
                        print(f"    - [ ] {t}")
                    print(f"  • Open Questions:     {len(decomposed['open_questions'])}")
                    for q in decomposed["open_questions"]:
                        print(f"    - ? {q}")
                return 0

    if cmd in ("eyes", "hands"):
        if getattr(args, "install_app", False):
            from whole_body_compute.daemon import install_wbc_eyes_app, manage_launchd_daemon

            as_json = bool(getattr(args, "json", False))
            install_res = install_wbc_eyes_app(
                url=getattr(args, "app_url", None),
                expected_sha256=getattr(args, "app_sha256", None),
                system=bool(getattr(args, "system", False)),
                from_source=bool(getattr(args, "from_source", False)),
            )
            if install_res.get("status") == "ok" and os.environ.get("WBC_SKIP_DAEMON_WIRE") != "1":
                daemon_res = manage_launchd_daemon(action="install")
                install_res["daemon_install"] = daemon_res
            if as_json:
                print(json.dumps(install_res, indent=2))
            else:
                print(install_res.get("message", ""))
            return 0 if install_res.get("status") == "ok" else 1

        if getattr(args, "daemon", False):
            from whole_body_compute.integrations.foveal_vision import run_foveal_daemon

            enable_ambient = None if not getattr(args, "no_ambient", False) else False
            run_foveal_daemon(enable_ambient_discovery=enable_ambient)
            return 0

        raw_click = getattr(args, "click", None)
        raw_click_xy = getattr(args, "click_xy", None)
        # Auto-heal `body hands --click "1151,884"` -> click_xy="1151,884"
        if raw_click and not raw_click_xy and "," in raw_click:
            parts = [p.strip() for p in raw_click.split(",")]
            if len(parts) == 2:
                try:
                    float(parts[0])
                    float(parts[1])
                    raw_click_xy = f"{parts[0]},{parts[1]}"
                    raw_click = None
                except ValueError:
                    pass

        if getattr(args, "paste_stdin", False) and getattr(args, "paste_text", None) is None:
            args.paste_text = sys.stdin.read()

        has_target = bool(
            getattr(args, "app", None)
            or getattr(args, "pid", None)
            or getattr(args, "title", None)
            or getattr(args, "filter", None)
            or getattr(args, "max_elements", None)
            or raw_click
            or getattr(args, "click_label", None)
            or raw_click_xy
            or getattr(args, "hover", None)
            or getattr(args, "right_click", None)
            or getattr(args, "attach", None)
            or getattr(args, "chain", None)
            or getattr(args, "floating", False)
            or getattr(args, "status_bar", False)
            or getattr(args, "type_text", None)
            or getattr(args, "type_into", None)
            or getattr(args, "paste_text", None)
            or getattr(args, "scroll", None)
            or getattr(args, "hotkey", None)
            or getattr(args, "menu", None)
            or getattr(args, "submit", False)
            or getattr(args, "read_last", False)
            or getattr(args, "wait_reply", None) is not None
        )
        if has_target:
            from whole_body_compute.integrations.foveal_vision import (
                FovealVisionEngine,
                FovealWindowSnapshot,
                send_foveal_socket_request,
            )

            organ_num = "04" if cmd == "hands" else "03"
            organ_name = "The Hands" if cmd == "hands" else "The Eyes"
            organ_sub = "Goose, Tactile & Foveal Actuation" if cmd == "hands" else "Foveal DOM, Tactile & Vagus"

            raw_type_into = getattr(args, "type_into", None)
            type_into_tuple = (
                (str(raw_type_into[0]), str(raw_type_into[1]))
                if isinstance(raw_type_into, (list, tuple)) and len(raw_type_into) == 2
                else None
            )

            req_payload = {
                "pid": getattr(args, "pid", None),
                "app_name": getattr(args, "app", None),
                "window_title_query": getattr(args, "title", None),
                "max_elements": getattr(args, "max_elements", None),
                "filter_query": getattr(args, "filter", None),
                "click": raw_click,
                "click_label": getattr(args, "click_label", None),
                "role": getattr(args, "role", None),
                "click_xy": raw_click_xy,
                "hover": getattr(args, "hover", None),
                "right_click": getattr(args, "right_click", None),
                "attach": getattr(args, "attach", None),
                "chain": getattr(args, "chain", None),
                "include_floating": getattr(args, "floating", False),
                "include_status_bar": getattr(args, "status_bar", False),
                "type_text": getattr(args, "type_text", None),
                "type_into": list(type_into_tuple) if type_into_tuple else None,
                "paste_text": getattr(args, "paste_text", None),
                "scroll": getattr(args, "scroll", None),
                "scroll_amount": getattr(args, "scroll_amount", None),
                "scroll_target": getattr(args, "scroll_target", None),
                "hotkey": getattr(args, "hotkey", None),
                "menu": getattr(args, "menu", None),
                "submit": getattr(args, "submit", False),
                "wait_reply": getattr(args, "wait_reply", None),
                "read_last": getattr(args, "read_last", False),
            }
            if getattr(args, "allow_focus_steal", False):
                req_payload["allow_focus_steal"] = True
            if getattr(args, "no_cursor", False):
                req_payload["no_cursor"] = True

            socket_resp = send_foveal_socket_request(req_payload)
            if socket_resp is not None:
                # Never silently bypass Kill Switch, Blindfold, or Auth refusals from WBC Eyes.app
                is_authoritative_block = bool(
                    socket_resp.get("kill_switch")
                    or socket_resp.get("paused")
                    or socket_resp.get("security_blocked")
                    or socket_resp.get("auth_failed")
                    or (
                        isinstance(socket_resp.get("actuation"), dict)
                        and socket_resp["actuation"].get("security_blocked")
                    )
                )
                if socket_resp.get("status") == "error" and is_authoritative_block:
                    if getattr(args, "json", False):
                        socket_resp["organ_num"] = organ_num
                        socket_resp["name"] = organ_name
                        socket_resp["subsystem"] = organ_sub
                        print(json.dumps(socket_resp, indent=2))
                    else:
                        print(f"[WBC Eyes Blocked] {socket_resp.get('error', 'Request refused')}")
                    return 1
                if socket_resp.get("status") != "error":
                    if getattr(args, "json", False):
                        socket_resp["organ_num"] = organ_num
                        socket_resp["name"] = organ_name
                        socket_resp["subsystem"] = organ_sub
                        socket_resp["status"] = "pass"
                        print(json.dumps(socket_resp, indent=2))
                    else:
                        max_show = getattr(args, "max_elements", None) or 40
                        snap_sock = FovealWindowSnapshot.from_dict(socket_resp)
                        print(snap_sock.to_context_block(max_elements=max_show))
                    return 0

            capture_kwargs = {"_skip_socket": True}
            if getattr(args, "allow_focus_steal", False):
                capture_kwargs["allow_focus_steal"] = True
            if getattr(args, "no_cursor", False):
                capture_kwargs["no_cursor"] = True

            snap = FovealVisionEngine.capture_snapshot(
                pid=getattr(args, "pid", None),
                app_name=getattr(args, "app", None),
                window_title_query=getattr(args, "title", None),
                max_elements=getattr(args, "max_elements", None),
                filter_query=getattr(args, "filter", None),
                click=raw_click,
                click_label=getattr(args, "click_label", None),
                role=getattr(args, "role", None),
                click_xy=raw_click_xy,
                hover=getattr(args, "hover", None),
                right_click=getattr(args, "right_click", None),
                attach=getattr(args, "attach", None),
                chain=getattr(args, "chain", None),
                include_floating=getattr(args, "floating", False),
                include_status_bar=getattr(args, "status_bar", False),
                type_text=getattr(args, "type_text", None),
                type_into=type_into_tuple,
                paste_text=getattr(args, "paste_text", None),
                scroll=getattr(args, "scroll", None),
                scroll_amount=getattr(args, "scroll_amount", None),
                scroll_target=getattr(args, "scroll_target", None),
                hotkey=getattr(args, "hotkey", None),
                menu=getattr(args, "menu", None),
                submit=getattr(args, "submit", False),
                wait_reply=getattr(args, "wait_reply", None),
                read_last=getattr(args, "read_last", False),
                **capture_kwargs,
            )
            if getattr(args, "json", False):
                res = snap.to_dict()
                res["organ_num"] = organ_num
                res["name"] = organ_name
                res["subsystem"] = organ_sub
                res["status"] = "pass"
                print(json.dumps(res, indent=2))
                return 0
            max_show = getattr(args, "max_elements", None) or 40
            print(snap.to_context_block(max_elements=max_show))
            return 0

    _organ_dispatch = sys.modules[__name__].SINGLE_ORGAN_DISPATCH
    if cmd in _organ_dispatch:
        if cmd == "sleep":
            _require_pro_cli_feature("rem_sleep_lora")
            from whole_body_compute.pro_loader import (
                UPGRADE_MESSAGE,
                ProUpgradeRequiredError,
                is_open_core_stubbed,
                load_pro_module,
            )

            if is_open_core_stubbed() and load_pro_module("rem_sleep") is None:
                raise ProUpgradeRequiredError(UPGRADE_MESSAGE)
        organ_res = _organ_dispatch[cmd]()
        if getattr(args, "json", False):
            if cmd in ("bbb", "immune"):
                from whole_body_compute.organs.immune import get_immune_pre_post_scorecard

                organ_res["pre_post_scorecard"] = get_immune_pre_post_scorecard()
            elif cmd in ("memory", "hippocampus"):
                try:
                    from whole_body_compute.local.dot_memory import get_dot_store

                    organ_res["impact_summary"] = get_dot_store().get_memory_impact_summary()
                except Exception:
                    pass
            print(json.dumps(organ_res, indent=2))
        else:
            fake_report = {
                "timestamp": 0,
                "elapsed_ms": organ_res.get("latency_ms", 0.0),
                "overall_status": organ_res.get("status", "pass"),
                "total_organs": 1,
                "organs": [organ_res],
            }
            print(sys.modules[__name__].format_organ_doctor_table(fake_report))
            if cmd in ("bbb", "immune"):
                from whole_body_compute.organs.immune import format_immune_scorecard_table

                print(format_immune_scorecard_table())
                print()
            elif cmd in ("memory", "hippocampus") and organ_res.get("vital_signs", {}).get("wal_enabled"):
                try:
                    from whole_body_compute.local.dot_memory import get_dot_store

                    imp = get_dot_store().get_memory_impact_summary()
                    _print_hippocampus_scorecard(imp)
                except Exception:
                    pass
            elif cmd == "heart":
                vitals = organ_res.get("vital_signs", {})
                large_procs = vitals.get("large_processes", [])
                tachy_procs = vitals.get("tachycardic_processes", [])
                print()
                print("📡 [High-RAM / High-CPU Process Radar (>= 500 MB or >= 20% CPU)]")
                print("─" * 84)
                if large_procs or tachy_procs:
                    for p in tachy_procs:
                        print(f"  • ⚠️  [RUNAWAY TACHYCARDIA] [{p['pid']}] {p['name']} - {p.get('rss_mb', 0):.1f} MB RSS ({p.get('rss_gb', 0):.2f} GB), {p.get('cpu_pct', 0):.1f}% CPU (up {p.get('elapsed', '0s')})")
                    for p in large_procs:
                        if any(tp.get("pid") == p.get("pid") for tp in tachy_procs):
                            continue
                        tag = "⚠️ HIGH-LOAD" if p.get("cpu_pct", 0) >= 20.0 or p.get("rss_mb", 0) >= 1500.0 else "ℹ️ HEAVY"
                        print(f"  • {tag} [{p['pid']}] {p['name']} - {p.get('rss_mb', 0):.1f} MB RSS ({p.get('rss_gb', 0):.2f} GB), {p.get('cpu_pct', 0):.1f}% CPU (up {p.get('elapsed', '0s')})")
                else:
                    print("  • Status: Clean - 0 runaway or oversized (>= 500 MB / >= 20% CPU) processes detected.")
                print("─" * 84)
                print()
            elif cmd == "eyes":
                print("  💡 Tip: Pass `--app <App>` or `--max-elements 20` to capture a live Foveal AXUIElement DOM snapshot.")
                print()
        return 0 if organ_res.get("status") != "fail" else 1

    if cmd == "proxy":
        action = str(getattr(args, "proxy_action", "start") or "start").lower()
        if getattr(args, "status", False):
            action = "status"
        is_json = bool(getattr(args, "json", False))
        if action in ("status", "report"):
            from whole_body_compute.cloud_audit import format_proxy_client_receipt
            from whole_body_compute.shield import get_proxy_client_summary

            p_sum = get_proxy_client_summary(
                window=getattr(args, "window", "30d"),
                client_filter=getattr(args, "client_slug", None),
            )
            if is_json:
                print(json.dumps(p_sum, indent=2))
            else:
                clients_cfg = {}
                try:
                    from whole_body_compute.proxy.chore_router import load_clients_config

                    loaded_cfg = load_clients_config()
                    if isinstance(loaded_cfg, dict):
                        clients_cfg = loaded_cfg
                except Exception:
                    pass
                print(format_proxy_client_receipt(p_sum, clients_cfg=clients_cfg))
                local_calls = int(p_sum.get("local_metal_calls") or 0)
                local_saved = float(p_sum.get("local_metal_saved_usd") or 0.0)
                cache_saved = float(p_sum.get("cache_saved_usd") or 0.0)
                cli_calls = int(p_sum.get("claude_cli_calls") or 0)
                cli_avoided = float(p_sum.get("claude_cli_api_avoided_usd") or 0.0)
                cli_sub_eq = float(p_sum.get("claude_cli_subscription_equiv_usd") or 0.0)
                print(
                    f"   • Local Metal ($0.00 compute): ${local_saved:,.4f} saved ({local_calls:,} calls) • "
                    f"Prompt Cache Savings: ${cache_saved:,.4f}"
                )
                if cli_calls > 0:
                    print(
                        f"   • Shifted to Claude Subscription Quota - API Meter Avoided via Claude CLI: "
                        f"${cli_avoided:,.4f} (burned ~${cli_sub_eq:,.4f} Claude Pro/Max quota across "
                        f"{cli_calls:,} calls - not $0 compute)"
                    )
            return 0

        if getattr(args, "daemon", False):
            from whole_body_compute.daemon import manage_launchd_daemon

            d_res = manage_launchd_daemon("install", dry_run=False)
            if is_json:
                print(json.dumps(d_res, indent=2))
            else:
                print("Installed & started LaunchAgents (including com.wholebodycompute.proxy).")
            return 0

        from whole_body_compute.proxy import ProxyConfig, run_proxy_server

        cfg = ProxyConfig(
            host=str(getattr(args, "host", "127.0.0.1") or "127.0.0.1"),
            port=int(getattr(args, "port", 9381) or 9381),
            anti_slop=bool(getattr(args, "anti_slop", False)),
            chore_router=bool(getattr(args, "chore_router", False)),
        )
        tunnel_proc = None
        if getattr(args, "tunnel", False):
            import shutil
            import subprocess

            cf_bin = shutil.which("cloudflared")
            if cf_bin:
                tunnel_proc = subprocess.Popen(
                    [cf_bin, "tunnel", "--url", f"http://{cfg.host}:{cfg.port}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        try:
            run_proxy_server(cfg)
        finally:
            if tunnel_proc is not None:
                tunnel_proc.terminate()
        return 0

    if cmd == "claude-desktop-mcp":
        from whole_body_compute.integrations.claude_desktop_mcp import main as bouncer_main

        bouncer_argv = []
        if getattr(args, "db_path", None):
            bouncer_argv.extend(["--db-path", str(args.db_path)])
        if getattr(args, "memory_db", None):
            bouncer_argv.extend(["--memory-db", str(args.memory_db)])
        return int(bouncer_main(bouncer_argv) or 0)

    if cmd == "implement":
        return cmd_implement(args)

    if cmd == "loop":
        return cmd_loop(args)

    if cmd == "memo":
        return cmd_memo(args)

    if cmd in ("doctor", "status", "organs"):
        from whole_body_compute.doctor import cmd_doctor

        return cmd_doctor(args)

    return None


def cmd_memo(args: argparse.Namespace) -> int:
    """Delegate `body memo <action>` to the MeMo v1 recall CLI (`run_memo_cli`)."""
    try:
        from whole_body_compute.memory.memo_recall import run_memo_cli
    except ImportError:
        msg = (
            "MeMo v1 weight-native recall (`body memo`) is not bundled in the Open-Core Community build. "
            "Upgrade to Whole Body Compute Pro at https://wholebodycompute.com/pricing."
        )
        if getattr(args, "json", False):
            print(json.dumps({"status": "unavailable", "command": "memo", "message": msg}, indent=2))
        else:
            print(msg)
        return 0

    memo_argv: list[str] = []
    if getattr(args, "socket_path", None) is not None:
        memo_argv.extend(["--socket", str(args.socket_path)])
    if getattr(args, "adapters_dir", None) is not None:
        memo_argv.extend(["--adapters-dir", str(args.adapters_dir)])
    if getattr(args, "idle_ttl_sec", None) is not None:
        memo_argv.extend(["--idle-ttl", str(args.idle_ttl_sec)])

    action = str(getattr(args, "memo_action", "") or "")
    if not action:
        return 2
    memo_argv.append(action)

    if action == "ask":
        memo_argv.append(str(args.question))
        mode = getattr(args, "mode", None)
        if mode is not None:
            memo_argv.extend(["--mode", str(mode)])
        if getattr(args, "db_path", None) is not None:
            memo_argv.extend(["--db-path", str(args.db_path)])
        if getattr(args, "top_k", None) is not None:
            memo_argv.extend(["--top-k", str(args.top_k)])
        batch = list(getattr(args, "batch", None) or [])
        if batch:
            memo_argv.append("--batch")
            memo_argv.extend(str(q) for q in batch)
        if getattr(args, "cold", False):
            memo_argv.append("--cold")
        if getattr(args, "max_tokens", None) is not None:
            memo_argv.extend(["--max-tokens", str(args.max_tokens)])
    elif action == "sync":
        if getattr(args, "corpus_dir", None) is not None:
            memo_argv.extend(["--corpus-dir", str(args.corpus_dir)])
        if getattr(args, "db_path", None) is not None:
            memo_argv.extend(["--db-path", str(args.db_path)])

    if getattr(args, "json", False):
        memo_argv.append("--json")

    return int(run_memo_cli(memo_argv))


def cmd_subagent_stats(args: argparse.Namespace) -> int:
    """Display subagent context-offload & snowball token savings statistics."""
    try:
        from whole_body_compute.subagent_stats import (
            format_subagent_stats_table,
            get_subagent_stats,
        )
    except ImportError:
        msg = (
            "Subagent snowball telemetry (`body subagent-stats`) is not bundled in the Open-Core Community build. "
            "Use `body savings` or `body audit-spend` for Community token metrics."
        )
        if getattr(args, "json", False):
            print(
                json.dumps(
                    {
                        "status": "unavailable",
                        "command": "subagent-stats",
                        "message": msg,
                    },
                    indent=2,
                )
            )
        else:
            print(msg)
        return 0

    days: int | None = None if getattr(args, "all", False) else int(getattr(args, "days", 30))
    stats = get_subagent_stats(days=days)
    if getattr(args, "json", False):
        print(json.dumps(stats, indent=2))
    else:
        print("\n" + format_subagent_stats_table(stats) + "\n")
    return 0
