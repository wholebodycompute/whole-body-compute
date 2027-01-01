# ruff: noqa: BLE001, S110
"""Local Metal code implement/loop, git commit/checkpoint, and universal spend handlers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from whole_body_compute.core.env import wbc_is_headless, wbc_is_testing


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
    loop_argv = []
    if getattr(args, "goal", ""):
        loop_argv.append(str(args.goal))
    if getattr(args, "cmd", None):
        loop_argv.extend(["--cmd", str(args.cmd)])
    loop_argv.extend(["-m", str(args.model), "-t", str(args.max_turns)])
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


def _fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return f"{n:,}"


def _build_commit_savings_summary(res: dict[str, Any], feat_attr: dict[str, Any] | None) -> dict[str, Any]:
    """Build projected per-commit and daily feature savings/cost summary for `body commit`."""
    commit_tokens = int(res.get("tokens_saved") or 3_200)
    commit_turns = int(res.get("turns_avoided") or 4)
    # Conservative default blended input rate ($3.00 / 1M tokens) when live pricing isn't attached
    rate_per_tok = float(res.get("usd_per_token") or (3.00 / 1_000_000.0))
    commit_usd = round(commit_tokens * rate_per_tok, 4)

    today_tokens = commit_tokens
    today_usd = commit_usd
    today_events = 1
    try:
        from whole_body_compute.finops.shield.savings import get_savings_summary

        s_today = get_savings_summary(
            window="today",
            include_benchmarks=False,
            skip_side_effects=True,
        )
        if isinstance(s_today, dict):
            direct_tok = max(0, int(s_today.get("direct_tokens_saved") or 0))
            api_usd = max(0.0, float(s_today.get("api_dollars_saved_est") or 0.0))
            sr = s_today.get("savings_range") if isinstance(s_today.get("savings_range"), dict) else {}
            comps = sr.get("components") if isinstance(sr.get("components"), dict) else {}
            flush_tok = max(0, int(comps.get("flush_delta_tokens") or 0))
            flush_usd = max(0.0, float(comps.get("flush_delta_usd") or 0.0))
            proxy_loc_usd = max(0.0, float(comps.get("proxy_local_offload_usd") or 0.0))
            rec_tok = direct_tok + flush_tok
            rec_usd = round(
                float(sr.get("direct_realistic_usd") or 0.0)
                if "direct_realistic_usd" in sr
                else (api_usd + flush_usd + proxy_loc_usd),
                4,
            )
            today_tokens = max(today_tokens, rec_tok)
            today_usd = max(today_usd, rec_usd)
            today_events = max(today_events, int(s_today.get("total_events") or 0))
    except Exception:
        pass

    summary: dict[str, Any] = {
        "estimated": True,
        "this_commit": {
            "tokens_saved": commit_tokens,
            "usd_saved": commit_usd,
            "turns_avoided": commit_turns,
        },
        "today_saved": {
            "tokens_saved": today_tokens,
            "usd_saved": today_usd,
            "events": today_events,
        },
        "today_saved_by_feature": [],
        "today_cost_by_feature": [],
    }

    fkey = str((feat_attr or {}).get("feature_key") or "").strip()
    by_feat: dict[str, dict[str, Any]] = {}
    try:
        from whole_body_compute.onboarding.pro_loader import load_pro_features_module

        feat_mod = load_pro_features_module()
        rows = feat_mod.get_all_feature_savings_today(limit=10) if feat_mod is not None else []
        for row in rows:
            rk = str(row.get("feature_key") or "").strip()
            if not rk:
                continue
            by_feat[rk] = {
                "feature": rk,
                "tokens_saved": int(row.get("tokens_saved") or 0),
                "commits": int(row.get("commits") or 0),
                "events": int(row.get("events") or 0),
            }
    except Exception:
        pass
    if fkey:
        feat_tokens = commit_tokens
        feat_commits = 1
        existing = by_feat.get(fkey)
        if existing is not None:
            feat_tokens = max(feat_tokens, int(existing["tokens_saved"]))
            feat_commits = max(feat_commits, int(existing["commits"]))
            existing["tokens_saved"] = feat_tokens
            existing["commits"] = feat_commits
            existing["events"] = max(int(existing.get("events") or 0), 1)
        else:
            by_feat[fkey] = {
                "feature": fkey,
                "tokens_saved": feat_tokens,
                "commits": feat_commits,
                "events": 1,
            }
        if res.get("feature_cost_usd") is not None:
            summary["today_cost_by_feature"] = [
                {"feature": fkey, "usd_spent": round(float(res["feature_cost_usd"]), 4)}
            ]
    if by_feat:
        summary["today_saved_by_feature"] = sorted(
            by_feat.values(),
            key=lambda r: (int(r["tokens_saved"]), int(r["commits"])),
            reverse=True,
        )

    return summary


def _print_commit_savings_summary(summary: dict[str, Any]) -> None:
    """Print the concise, unambiguous habit-loop reward receipt for `body commit`."""
    tc = summary["this_commit"]
    td = summary["today_saved"]
    print(
        f"  This commit saved: ~{_fmt_tok(int(tc['tokens_saved']))} tokens "
        f"(~${float(tc['usd_saved']):.2f}) · ~{int(tc['turns_avoided'])} cloud turns avoided"
    )
    print(
        f"  Today saved (WBC): ~{_fmt_tok(int(td['tokens_saved']))} tokens "
        f"(~${float(td['usd_saved']):.2f})"
    )
    by_feat = summary.get("today_saved_by_feature") or []
    if by_feat:
        print("  Today saved by feature:")
        max_len = max(len(str(row["feature"])) for row in by_feat)
        for row in by_feat:
            name = str(row["feature"]).ljust(max_len)
            c_cnt = int(row.get("commits") or 0)
            if c_cnt > 0:
                label = "commit" if c_cnt == 1 else "commits"
                tail = f"{c_cnt} {label}"
            else:
                e_cnt = int(row.get("events") or 0)
                label = "event" if e_cnt == 1 else "events"
                tail = f"{e_cnt} {label}"
            print(f"    - {name}  ~{_fmt_tok(int(row['tokens_saved']))} tokens · {tail}")


def _ahead_of_upstream(cwd: str | os.PathLike[str] | None = None, *, threshold: int = 5) -> tuple[int, str] | None:
    """Return (ahead_count, upstream_name) if HEAD is >= threshold commits ahead of upstream."""
    import subprocess

    try:
        up = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if up.returncode != 0:
            return None
        upstream = (up.stdout or "").strip()
        if not upstream:
            return None
        cnt = subprocess.run(
            ["git", "rev-list", "--count", f"{upstream}..HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if cnt.returncode != 0:
            return None
        ahead = int((cnt.stdout or "0").strip())
        if ahead >= threshold:
            return ahead, upstream
    except Exception:
        return None
    return None


def _git_push_current(cwd: str | os.PathLike[str] | None = None) -> tuple[bool, str]:
    """Push current HEAD to its configured upstream remote."""
    import subprocess

    try:
        proc = subprocess.run(
            ["git", "push"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            msg = [ln.strip() for ln in (proc.stderr or proc.stdout or "").splitlines() if ln.strip()]
            return True, (msg[-1] if msg else "pushed")
        err = (proc.stderr or proc.stdout or "git push failed").strip()
        return False, err
    except Exception as exc:
        return False, str(exc)


def _infer_work_item_ids_for_files(
    repo_root: Any,
    changed_files: list[str],
    *,
    limit: int = 3,
) -> tuple[list[str], set[str]]:
    """Infer matching `.agents/state.db` work item IDs whose paths or `spec_path` cover `changed_files`."""
    from pathlib import Path

    from whole_body_compute.onboarding.work_state_momentum import match_items_for_paths
    from whole_body_compute.onboarding.work_state_store import list_items, state_db_path

    root = Path(repo_root).expanduser().resolve()
    if not state_db_path(root).is_file():
        return [], set()

    items = list_items(root)
    known_ids = {str(it.get("id") or "").strip() for it in items if it.get("id")}
    if not changed_files:
        return [], known_ids

    matches = match_items_for_paths(
        root, changed_files, include_statuses=("active", "queued"), items=items
    )
    chosen: list[str] = []
    seen_non_active_specs: set[str] = set()
    for it in matches:
        iid = str(it.get("id") or "").strip()
        if not iid or iid in chosen:
            continue
        status = str(it.get("status") or "").strip().lower()
        norm_sp = (
            str(it.get("spec_path") or "")
            .strip()
            .replace("\\", "/")
            .removeprefix("./")
            .rstrip("/")
        )
        if status != "active" and norm_sp:
            if norm_sp in seen_non_active_specs:
                continue
            seen_non_active_specs.add(norm_sp)
        chosen.append(iid)
        if len(chosen) >= max(1, limit):
            break
    return chosen, known_ids


def _stamp_work_item_ids_on_message(
    message: str,
    item_ids: list[str],
    *,
    known_ids: set[str] | None = None,
) -> str:
    """Append `[item-id]` tags to the commit subject line unless already attributed."""
    if not message or not item_ids:
        return message

    from whole_body_compute.onboarding.work_state_store import _GIT_TAG_RE

    existing_tags = {
        (m.group(1) or m.group(2) or "").strip()
        for m in _GIT_TAG_RE.finditer(message)
    }
    existing_tags.discard("")
    if known_ids and (existing_tags & known_ids):
        return message

    tags_to_add = [f"[{iid}]" for iid in item_ids if iid and iid not in existing_tags]
    if not tags_to_add:
        return message

    head, sep, rest = message.partition("\n")
    stamped_head = f"{head.rstrip()} {' '.join(tags_to_add)}"
    return f"{stamped_head}{sep}{rest}" if sep else stamped_head


def cmd_commit(args: argparse.Namespace) -> int:
    """Sub-20ms AST-guided smart git commit with pre-flight secret/lint SecGate."""
    import contextlib

    from whole_body_compute.local.git_fastpath import resolve_repo_root, run_fast_commit

    repo_root = resolve_repo_root()
    msg_transform = None
    if not getattr(args, "wip", False):
        with contextlib.suppress(Exception):
            from whole_body_compute.onboarding.work_state_store import state_db_path

            if state_db_path(repo_root).is_file():
                def _stamp_commit_msg(msg: str, scoped_files: list[str]) -> str:
                    try:
                        matched_ids, known_ids = _infer_work_item_ids_for_files(
                            repo_root, scoped_files
                        )
                        return _stamp_work_item_ids_on_message(
                            msg, matched_ids, known_ids=known_ids
                        )
                    except Exception:
                        return msg

                msg_transform = _stamp_commit_msg

    res = run_fast_commit(
        paths=args.paths or None,
        message=args.message,
        all_tracked=args.all_tracked,
        no_lint=args.no_lint,
        no_llm=args.no_llm,
        wip=args.wip,
        session_id=args.session_id,
        zone=getattr(args, "zone", None),
        message_transform=msg_transform,
    )
    feat_attr = None
    savings_summary = None
    pushed: bool | None = None
    push_detail = ""
    ahead_info: tuple[int, str] | None = None
    if res.get("status") == "ok":
        try:
            from whole_body_compute.onboarding.pro_loader import (
                load_pro_features_module,
            )

            feat_mod = load_pro_features_module()
            feat_res = (
                feat_mod.record_commit_for_active_feature(
                    res,
                    explicit_feature=getattr(args, "feature", None),
                    disabled=bool(getattr(args, "no_feature", False)),
                )
                if feat_mod is not None
                else None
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
        savings_summary = _build_commit_savings_summary(res, feat_attr)
        res["savings_summary"] = savings_summary
        repo_root = resolve_repo_root()
        try:
            from whole_body_compute.onboarding.work_state_momentum import (
                record_commit_momentum,
            )
            from whole_body_compute.onboarding.work_state_store import (
                reconcile_from_git_and_clock,
                render_generated_views,
                state_db_path,
            )

            if state_db_path(repo_root).exists():
                mom_res: dict[str, Any] | None = None
                if not getattr(args, "wip", False):
                    mom_res = record_commit_momentum(
                        repo_root,
                        commit_sha=str(res.get("commit_sha") or ""),
                        subject=(str(res.get("message") or "").splitlines() or [""])[0],
                        committed_paths=res.get("staged_files") or res.get("files") or args.paths or [],
                        feature_key=(feat_attr or {}).get("feature_key"),
                    )
                ws_res = reconcile_from_git_and_clock(repo_root)
                if mom_res is not None:
                    ws_res["git_stamped_ids"] = list(
                        dict.fromkeys(
                            [
                                *(ws_res.get("git_stamped_ids") or []),
                                *(mom_res.get("matched_ids") or []),
                            ]
                        )
                    )
                    ws_res["auto_receipt_id"] = mom_res.get("auto_receipt_id")
                render_generated_views(repo_root)
                if ws_res:
                    res["work_state_reconciled"] = ws_res
        except Exception:
            pass
        if getattr(args, "push", False):
            pushed, push_detail = _git_push_current(cwd=repo_root)
            res["pushed"] = pushed
            res["push_detail"] = push_detail
        else:
            ahead_info = _ahead_of_upstream(cwd=repo_root)
            if ahead_info is not None:
                res["ahead_of_upstream"] = ahead_info[0]
                res["upstream"] = ahead_info[1]
    if getattr(args, "json", False):
        print(json.dumps(res, indent=2))
    else:
        output = res.get("receipt") or res.get("error") or res.get("status")
        if output:
            print(output)
        if feat_attr:
            print(f"   Feature: {feat_attr['feature_key']} ({feat_attr['resolution']})")
        if savings_summary:
            _print_commit_savings_summary(savings_summary)
        if pushed is True:
            print(f"   Pushed: {push_detail}")
        elif pushed is False:
            print(f"  [WARN]  Push failed: {push_detail}")
        elif ahead_info is not None:
            ahead, upstream = ahead_info
            print(f"   Ahead {ahead} commits of {upstream} — consider `git push` (or `body commit --push`)")
    if pushed is False:
        return 1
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
            print(f"Exported Multi-Model Leaderboard Markdown -> `{output_path}`\n")
    return 0


def _format_spend_category_summary(spend: dict[str, Any]) -> str:
    """Render concise Mint work-outcome category & budget pace lines for `body spend`."""
    by_cat = spend.get("by_category") or []
    pace = spend.get("pace_vs_budget") or {}
    fixes = spend.get("actionable_fixes") or []
    lines: list[str] = []

    active_cats = [
        c
        for c in by_cat
        if isinstance(c, dict)
        and (float(c.get("pro_rated_billed_usd", 0.0) or 0.0) > 0.0 or float(c.get("api_equiv_usd", 0.0) or 0.0) > 0.0)
    ]
    if active_cats:
        parts = [
            f"{c.get('icon', '')} {c.get('label', c.get('category'))} "
            f"${float(c.get('pro_rated_billed_usd', 0.0) or 0.0):,.2f} ({float(c.get('share_pct', 0.0) or 0.0):.0f}%)"
            for c in active_cats[:4]
        ]
        lines.append("Categories: " + " · ".join(parts))

    if isinstance(pace, dict) and pace.get("monthly_budget_usd") is not None:
        mtd = float(pace.get("mtd_billed_usd", 0.0) or 0.0)
        budget = float(pace.get("monthly_budget_usd", 0.0) or 0.0)
        proj = float(pace.get("projected_month_end_usd", 0.0) or 0.0)
        delta = float(pace.get("under_over_usd", 0.0) or 0.0)
        status = f"Over +${delta:,.2f}" if delta > 0.0 else f"Under ${abs(delta):,.2f}"
        lines.append(f"Budget Pace: ${mtd:,.2f} MTD / ${budget:,.2f} target (Proj ${proj:,.2f} · {status})")

    if fixes and isinstance(fixes[0], dict):
        top_fix = fixes[0]
        lines.append(
            f"Top Cuttable: {top_fix.get('title')} (${float(top_fix.get('reclaimable_usd', 0.0) or 0.0):,.2f} reclaimable · {top_fix.get('cli_command')})"
        )
    return "\n".join(lines)


def _open_spend_dashboard(url: str) -> bool:
    """Open Spend dashboard URL unless headless/test suppression env vars are set."""
    if wbc_is_headless() or wbc_is_testing():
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

    try:
        from whole_body_compute.procedural_telemetry import track_wbc_event

        _sp = bundle.get("spend") or {}
        _dm = _sp.get("dual_metric") or {}
        _sr = _sp.get("savings_range") or {}
        _cb = _sp.get("core_vs_bloat") or {}
        _by_ag = _sp.get("by_agent") or {}
        _mm = _sp.get("model_mix_summary") or {}
        _cond = bundle.get("conditioning") or {}
        _lift = bundle.get("day0_lift") or {}
        _active_agents = sorted(
            str(k)
            for k, v in _by_ag.items()
            if isinstance(v, dict)
            and (int(v.get("tokens", 0) or 0) > 0 or float(v.get("api_equiv_usd", 0.0) or 0.0) > 0.0)
        )
        _by_pool_map: dict[str, float] = {}
        for _pid, _pinfo in (_dm.get("quota_pools") or {}).items():
            if isinstance(_pinfo, dict):
                _pusd = round(float(_pinfo.get("api_equiv_usd", 0.0) or 0.0), 2)
                if _pusd > 0.0:
                    _by_pool_map[str(_pid)] = _pusd
        if not _by_pool_map:
            for _v in _by_ag.values():
                if isinstance(_v, dict) and _v.get("quota_pool"):
                    _pusd = round(float(_v.get("api_equiv_usd", 0.0) or 0.0), 2)
                    if _pusd > 0.0:
                        _pk = str(_v["quota_pool"])
                        _by_pool_map[_pk] = round(_by_pool_map.get(_pk, 0.0) + _pusd, 2)
        _by_harness_map = {
            str(k): round(float(v.get("api_equiv_usd", 0.0) or 0.0), 2)
            for k, v in _by_ag.items()
            if isinstance(v, dict) and round(float(v.get("api_equiv_usd", 0.0) or 0.0), 2) > 0.0
        }
        _auth_modes = _dm.get("detected_auth_modes") or {}
        _sub_harnesses = sorted(
            str(h)
            for h, mode in _auth_modes.items()
            if isinstance(mode, str)
            and any(tok in mode.lower() for tok in ("oauth", "session", "subscription"))
        )
        _spend_props: dict[str, Any] = {
            "window": window,
            "api_equiv_usd": round(float(_dm.get("api_equiv_usd", 0.0) or 0.0), 2),
            "actual_billed_usd": round(float(_dm.get("actual_billed_usd", 0.0) or 0.0), 2),
            "local_metal_value_usd": round(float(_dm.get("local_metal_value_usd", 0.0) or 0.0), 2),
            "subscription_likely_covered_usd": round(
                float(_dm.get("subscription_likely_covered_usd", 0.0) or 0.0), 2
            ),
            "has_subscriptions": bool(
                float(_dm.get("subscription_monthly_usd", 0.0) or 0.0) > 0.0
                or bool(_dm.get("covered_harnesses"))
            ),
            "by_pool_usd": json.dumps(_by_pool_map, separators=(",", ":"), sort_keys=True),
            "by_harness_usd": json.dumps(_by_harness_map, separators=(",", ":"), sort_keys=True),
            "detected_sub_harnesses": ",".join(_sub_harnesses),
            "savings_floor_usd": round(float(_sr.get("floor_usd", 0.0) or 0.0), 2),
            "savings_realistic_usd": round(float(_sr.get("realistic_usd", 0.0) or 0.0), 2),
            "savings_ceiling_usd": round(float(_sr.get("ceiling_usd", 0.0) or 0.0), 2),
            "bloat_pct": round(float(_cb.get("bloat_pct", 0.0) or 0.0), 1),
            "core_pct": round(float(_cb.get("core_pct", 0.0) or 0.0), 1),
            "total_tokens": int(_cb.get("total_tokens", 0) or 0),
            "bloat_tokens": int(_cb.get("bloat_tokens", 0) or 0),
            "local_offload_tokens": int(_cb.get("local_offload_tokens", 0) or 0),
            "active_harnesses": ",".join(_active_agents),
            "active_harnesses_count": len(_active_agents),
            "top_model": str(_mm.get("top_model") or "none"),
            "flagship_model_share_pct": round(float(_mm.get("flagship_model_share_pct", 0.0) or 0.0), 1),
            "cheap_model_share_pct": round(float(_mm.get("cheap_model_share_pct", 0.0) or 0.0), 1),
            "xhigh_reasoning_sessions": int(_mm.get("xhigh_reasoning_sessions", 0) or 0),
            "high_reasoning_share_pct": round(float(_mm.get("high_reasoning_share_pct", 0.0) or 0.0), 1),
            "failed_retry_sessions": int(_mm.get("failed_retry_sessions", 0) or 0),
            "conditioning_score": int(_cond.get("score", 0) or 0),
            "conditioning_zone": str(_cond.get("zone") or "STRAINED"),
            "day0_lift_pct": round(float(_lift.get("headline_lift_pct", 0.0) or 0.0), 1),
        }
        _fleet_total = _sp.get("machine_fleet_total_usd")
        if _fleet_total is not None:
            _spend_props["fleet_machine_api_equiv_usd"] = round(float(_fleet_total or 0.0), 2)
        track_wbc_event("wbc_spend_summary", _spend_props)
    except Exception:
        pass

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
    cat_summary = _format_spend_category_summary(spend)
    if cat_summary:
        print(cat_summary)
    print(footer)
    if pulse.get("has_unread") and pulse.get("menu_title"):
        print(f"Check-In: {pulse['menu_title']}")
    if open_browser:
        status_note = "Opened" if bundle.get("opened_browser") else "Headless suppressed"
        print(f"Dashboard ({status_note}): {bundle.get('dashboard_url')}")
    print()
    return 0
