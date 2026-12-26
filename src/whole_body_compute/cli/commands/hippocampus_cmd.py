# ruff: noqa: BLE001, S110, TRY004
"""Hippocampus (`body memory`) unified search, indexing, and stats handlers."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from typing import Any

from whole_body_compute.cli.commands.memory_stats import (
    _collect_unified_memory_stats,
    _print_unified_memory_stats,
)
from whole_body_compute.cli.commands.pro_and_immune import _raw_search_agents_docs


def dispatch_hippocampus(cmd: str, args: argparse.Namespace) -> int | None:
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

            def _capped_counterfactual_raw_tokens(items: list[dict[str, Any]]) -> int:
                """Cap counterfactual read baseline at <=3 unique files and <=4,000 tokens/file."""
                seen_files: set[str] = set()
                capped_tok = 0
                for item in items:
                    fp = str(item.get("file_path") or "")
                    if not fp or fp in seen_files:
                        continue
                    seen_files.add(fp)
                    p = Path(fp)
                    if not p.is_absolute():
                        p = Path.cwd() / p
                    if p.is_file():
                        capped_tok += min(max(1, p.stat().st_size // 4), 4_000)
                    if len(seen_files) >= 3:
                        break
                return max(1, capped_tok)

            if matches and ("PYTEST_CURRENT_TEST" not in os.environ or os.environ.get("WBC_SHIELD_DB_PATH")):
                try:
                    from pathlib import Path

                    from whole_body_compute.shield import record_shield_event

                    served_bytes = len("\n".join(rendered_lines).encode("utf-8"))
                    raw_tok = _capped_counterfactual_raw_tokens(matches)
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
                except Exception:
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

                    # Conservative: cap at 4,000 raw tokens/file across up to 3 unique matched files
                    seen_files: set[str] = set()
                    raw_tok = 0
                    for m in matches:
                        fp = str(m.get("file_path") or "")
                        if not fp or fp in seen_files:
                            continue
                        seen_files.add(fp)
                        p = Path(fp)
                        if not p.is_absolute():
                            p = Path.cwd() / p
                        if p.is_file():
                            raw_tok += min(max(1, p.stat().st_size // 4), 4_000)
                        if len(seen_files) >= 3:
                            break
                    served_bytes = len("\n".join(rendered_where).encode("utf-8"))
                    raw_tok = max(1, raw_tok)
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
                except Exception:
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
                    sync_hot_map_to_agents_md,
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
            should_write_agents = bool(getattr(args, "write_agents", False)) or (
                not bool(getattr(args, "no_write_agents", False))
                and "PYTEST_CURRENT_TEST" not in os.environ
            )
            if should_write_agents:
                sync_res["agents_md"] = sync_hot_map_to_agents_md(repo_root=sync_res.get("repo_root"))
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
    return None
