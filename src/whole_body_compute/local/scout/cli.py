# ruff: noqa: BLE001, S110
"""
CLI entrypoint (`python -m whole_body_compute.local.scout`) for ReconScout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from whole_body_compute.local.engine import LocalModelEngine

from .docker_and_slices import scout_slices
from .engine import ReconScout
from .localize_and_logs import scout_json_log, scout_localize
from .models_and_budget import _pkg_attr


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for VoiceFi On-Device Recon Scout."""
    parser = argparse.ArgumentParser(description="VoiceFi On-Device Recon Scout")
    parser.add_argument("target", nargs="*", default=[], help="Target file(s) or directory(ies) to pre-digest")
    parser.add_argument(
        "--slice",
        "--slices",
        dest="slices",
        nargs="+",
        default=[],
        help="Multi-file batch AST symbol slices (e.g. file.py:SymbolName file.py:10-50)",
    )
    parser.add_argument(
        "--localize",
        dest="localize_cmd",
        default=None,
        help="Failing test or reproducer command for zero-cost SBFL localization",
    )
    parser.add_argument(
        "--pass-cmd",
        dest="pass_cmds",
        action="append",
        default=[],
        help="Optional passing baseline command for SBFL spectrum contrast (repeatable)",
    )
    parser.add_argument(
        "--top",
        dest="top_k",
        type=int,
        default=6,
        help="Maximum ranked SBFL suspect slices to emit (default: 6)",
    )
    parser.add_argument(
        "--repo-root",
        dest="repo_root",
        default=None,
        help="Repository root directory for SBFL localization (default: cwd)",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default="Analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        help="Recon objective",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=None,
        help="Optional local model override",
    )
    parser.add_argument(
        "--budget",
        choices=["auto", "compact", "standard", "deep"],
        default="auto",
        help="Output digest budget mode (auto, compact ~800 tok, standard ~2k tok, deep ~4k tok)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Explicit maximum output token budget override (~4 chars/token)",
    )
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    parser.add_argument(
        "--json-log",
        action="store_true",
        help="Deterministic structured JSON/JSONL/log digest (keys, counts, top errors, head/tail) without invoking LLM",
    )
    args = parser.parse_args(argv)

    if args.localize_cmd:
        pass_arg: str | list[str] | None = None
        if args.pass_cmds:
            pass_arg = args.pass_cmds[0] if len(args.pass_cmds) == 1 else list(args.pass_cmds)
        loc_fn = _pkg_attr("scout_localize", scout_localize)
        res = loc_fn(
            args.localize_cmd,
            pass_cmd=pass_arg,
            repo_root=args.repo_root,
            top_k=args.top_k,
            budget=args.budget,
            max_tokens=args.max_tokens,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res.get("formatted", ""))
        return 0

    if args.slices:
        t0_slice = time.perf_counter()
        slices_fn = _pkg_attr("scout_slices", scout_slices)
        res = slices_fn(args.slices)
        slice_dur_ms = max(1, int((time.perf_counter() - t0_slice) * 1000))
        raw_tok = int(res.get("raw_tokens_est") or 0)
        out_tok = int(res.get("output_tokens_est") or max(1, len(res.get("formatted", "")) // 4))
        slices_map = res.get("slices")
        all_failed = (
            isinstance(slices_map, dict)
            and len(slices_map) > 0
            and not any(isinstance(v, dict) and v.get("status") == "ok" for v in slices_map.values())
        )
        if raw_tok <= 0 and isinstance(slices_map, dict):
            seen_files: set[str] = set()
            raw_bytes = 0
            for sl_info in slices_map.values():
                if not isinstance(sl_info, dict) or sl_info.get("status") != "ok":
                    continue
                sl_file = sl_info.get("file")
                if not sl_file:
                    continue
                try:
                    p = Path(sl_file)
                    if p.is_file():
                        resolved = str(p.resolve())
                        if resolved not in seen_files:
                            seen_files.add(resolved)
                            raw_bytes += p.stat().st_size
                except Exception:
                    pass
            if raw_bytes > 0:
                raw_tok = max(out_tok, raw_bytes // 4)
        saved_tok = int(res.get("tokens_saved") or max(0, raw_tok - out_tok))
        if raw_tok <= 0 and out_tok > 0:
            raw_tok = out_tok + saved_tok
        sav_pct = round((saved_tok / raw_tok) * 100.0, 1) if raw_tok > 0 else 0.0
        slice_target = ",".join(
            f"{Path(str(s).rsplit(':', 1)[0]).name}:{str(s).rsplit(':', 1)[1]}" if ":" in str(s) else Path(str(s)).name
            for s in args.slices
        )[:120]
        shield_target = str(args.slices[0]) if len(args.slices) == 1 else slice_target
        try:
            from whole_body_compute.local.telemetry import record_hybrid_step

            record_hybrid_step(
                stage="local_scout",
                model_name="deterministic-ast-slice [sub-5ms]",
                is_local=True,
                duration_ms=slice_dur_ms,
                input_tokens=raw_tok,
                output_tokens=out_tok,
                tokens_saved=saved_tok,
                savings_pct=sav_pct,
                ingress_latency_ms=float(slice_dur_ms),
                success=not bool(res.get("error")) and not all_failed,
                target=slice_target,
            )
        except Exception:
            pass
        if not res.get("error") and not all_failed:
            try:
                from whole_body_compute.shield import record_shield_event

                record_shield_event(
                    event_type="ast_slice_gate",
                    target=shield_target,
                    raw_tokens_est=raw_tok,
                    compressed_tokens_est=out_tok,
                    tokens_saved=saved_tok,
                    secrets_blocked=0,
                    latency_ms=float(slice_dur_ms),
                    action_mode="cli_batch_slice",
                )
            except Exception:
                pass
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res.get("formatted", ""))
        return 0

    if not args.target:
        parser.print_help()
        return 1

    if args.json_log:
        json_log_fn = _pkg_attr("scout_json_log", scout_json_log)
        if len(args.target) == 1:
            digest = json_log_fn(args.target[0])
            if args.json:
                print(json.dumps(digest, indent=2))
            else:
                print(digest["summary"])
            return 1 if digest.get("error") else 0
        digests = [json_log_fn(t) for t in args.target]
        if args.json:
            print(json.dumps(digests, indent=2))
        else:
            for d in digests:
                print(d["summary"])
                print()
        return 1 if any(d.get("error") for d in digests) else 0

    engine = LocalModelEngine(model_name=args.model) if args.model else None
    scout_cls = _pkg_attr("ReconScout", ReconScout)
    scout = scout_cls(engine=engine)

    def _run(coro):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()
        return asyncio.run(coro)

    if len(args.target) == 1:
        res = _run(
            scout.scout(
                args.target[0],
                query=args.query,
                budget=args.budget,
                max_tokens=args.max_tokens,
            )
        )
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(f"=== VoiceFi Recon Scout [{res.model_name}] ===")
            print(f"Target:       {res.target} (~{res.input_tokens_est} tokens)")
            print(f"Duration:     {res.duration_seconds}s (Read RAM Latency: {res.read_latency_ms}ms)")
            print(f"Tokens Saved: {res.tokens_saved} tokens ({res.savings_pct}% context compression)")
            print(f"Local Compute: {res.is_local} (Ingress: {res.ingress_mode} | Budget: {res.budget})")
            if res.error and res.error not in (res.findings or ""):
                print(f"Error:        {res.error}")
            print("\n--- Scout Findings ---")
            print(res.findings)
        return 1 if res.error else 0

    results = _run(
        scout.scout_many(
            args.target,
            query=args.query,
            budget=args.budget,
            max_tokens=args.max_tokens,
        )
    )
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
    else:
        print(f"=== VoiceFi Batch Recon Scout ({len(results)} targets) ===")
        for r in results:
            print(f"\nTarget:       {r.target} [{r.model_name}] ({r.duration_seconds}s)")
            print(f"Tokens Saved: {r.tokens_saved} tokens ({r.savings_pct}% context compression) | Ingress: {r.ingress_mode}")
            if r.error and r.error not in (r.findings or ""):
                print(f"Error:        {r.error}")
            print("--- Findings ---")
            print(r.findings)
    return 1 if any(r.error for r in results) else 0
