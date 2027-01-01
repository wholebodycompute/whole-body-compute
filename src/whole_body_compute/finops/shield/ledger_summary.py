"""Counterfactual token, USD, and latency summary query mixin for `ShieldTelemetryLedger`."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_is_testing

from .constants import _DEDUP_FILE_EVENT_TYPES, BOT_ALIASES, HARNESS_FILE_TOKEN_CEILINGS
from .detection import (
    _estimate_avoided_output_tokens,
    _is_local_runtime_model,
    _lookup_model_pricing,
    _lookup_model_rate,
    detect_active_model_and_rate,
)
from .ledger_compounding import (
    _compound_session_groups,
    _compute_flush_continuation_delta,
)
from .ledger_leaderboards import (
    _build_summary_leaderboards,
    _fetch_and_filter_summary_rows,
)
from .targets import (
    _SUMMARY_CACHE,  # noqa: F401
    _build_savings_range_dict,
    _estimate_event_time_saved_sec,
    _extract_canonical_file_targets,
    _format_duration_compact,
    _normalize_target_label,
    _resolve_window_since_ts,
    _summary_cache_lookup,
    _summary_cache_store,
)


class _ShieldLedgerSummaryMixin:
    """Deduplicated counterfactual savings summary aggregation for `ShieldTelemetryLedger`."""

    db_path: Path

    def get_summary(
        self, bot_filter: str | None = None, project_filter: str | None = None,
        price_per_m: float | None = None, session_gap_seconds: float = 7200.0,
        window: str | None = None, top_limit: int = 15,
        include_benchmarks: bool = False, since_ts_override: float | None = None,
    ) -> dict[str, Any]:
        """Query deduplicated counterfactual token compression, API USD/time saved, and leaderboards."""
        norm_bot = BOT_ALIASES.get(bot_filter.strip().lower(), bot_filter.strip().lower()) if bot_filter else None
        window_label, since_ts = _resolve_window_since_ts(window)
        if since_ts_override is not None:
            since_ts = float(since_ts_override)
        safe_top = max(1, min(100, int(top_limit or 15)))
        clean_project_filter = str(project_filter or "").strip() or None
        use_cache = not wbc_is_testing()
        cache_key: tuple[Any, ...] | None = None
        if use_cache:
            cache_key, cached = _summary_cache_lookup(
                self.db_path, norm_bot=norm_bot, clean_project_filter=clean_project_filter,
                price_per_m=price_per_m, session_gap_seconds=session_gap_seconds,
                window_label=window_label, since_ts=since_ts, since_ts_override=since_ts_override,
                safe_top=safe_top, include_benchmarks=include_benchmarks,
            )
            if cached is not None:
                return cached
        self.ensure_schema()
        try:
            self._reconcile_fast_path_auto_slices()
        except Exception:  # noqa: BLE001, S110
            pass
        clauses: list[str] = []
        params_list: list[Any] = []
        if norm_bot:
            clauses.append("bot_name = ?")
            params_list.append(norm_bot)
        if since_ts is not None:
            clauses.append("timestamp >= ?")
            params_list.append(float(since_ts))
        where_clause = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params: tuple[Any, ...] = tuple(params_list)
        chron_rows, recent_rows, proxy_cache_row, lineage_rows = _fetch_and_filter_summary_rows(
            self,
            where_clause=where_clause,
            params=params,
            since_ts=since_ts,
            include_benchmarks=include_benchmarks,
            clean_project_filter=clean_project_filter,
        )

        detected_model, detected_rate = detect_active_model_and_rate()
        if recent_rows:
            last_m = str(recent_rows[0]["model_name"] or "").strip()
            if last_m and not _is_local_runtime_model(last_m) and any(
                k in last_m.lower()
                for k in ("gemini", "claude", "gpt", "grok", "sonnet", "opus", "haiku", "flash", "hydrogen", "helium", "neon", "carbon", "argon", "o1", "o3")
            ):
                detected_model = last_m
                detected_rate = _lookup_model_rate(last_m)

        effective_price_per_m = float(price_per_m) if price_per_m is not None else detected_rate

        total_events = len(chron_rows)
        raw_tokens_blocked = 0
        compressed_tokens_sent = 0
        direct_tokens_saved = 0
        measured_tokens_saved = 0
        estimated_tokens_saved = 0
        secrets_blocked = 0
        all_lats: list[float] = []

        reflex_lats: list[float] = []
        scout_lats: list[float] = []
        eyes_lats: list[float] = []
        hands_lats: list[float] = []
        shield_lats: list[float] = []
        eyes_tokens_saved = 0
        hands_tokens_saved = 0
        shield_tokens_saved = 0
        eyes_time_sec = 0.0
        hands_time_sec = 0.0
        shield_time_sec = 0.0
        total_time_saved_sec = 0.0
        total_direct_usd = 0.0
        total_output_tokens_saved = 0
        total_output_usd = 0.0
        ast_slice_events = 0
        ast_slice_misses = 0

        # Per-(bot_name, session_id, target) high-water-mark deduplication for file/log reads & repeated reflex prompts
        dedup_credits: dict[tuple[str, str, str], int] = {}
        bare_seen_credits: dict[tuple[str, str, str], int] = {}
        reflex_last_ts: dict[tuple[str, str, str], float] = {}
        reflex_bucket_hwm: dict[tuple[str, str, str], int] = {}
        # Cross-mode commit reflex 120s dedup state per (bot, session)
        commit_generic_last: dict[tuple[str, str], tuple[float, str, int]] = {}
        commit_bucket_modes: dict[tuple[str, str, str], set[str]] = {}
        # Cross-event flush dedup: track `(ts, raw_db, saved_db, conv_prefix8)` from
        # `cognitive_capsule_served` and `native_body_flush` so one `body flush` is never
        # double- or triple-counted across `cognitive_capsule_served`, `native_body_flush`,
        # and `spinal_short_circuit`.
        flush_seen_events: list[tuple[float, int, int, str]] = []
        catchall_last_ts: dict[tuple[str, str], float] = {}
        catchall_epoch: dict[tuple[str, str], int] = {}
        observed_rates: set[float] = set()
        session_cloud_model: dict[tuple[str, str], str] = {}
        last_cloud_model: str = ""
        last_ide_session: tuple[str, str, float] | None = None
        _ide_bot_names = frozenset(
            {"antigravity", "claude-code", "cursor", "codex", "windsurf", "cline", "gemini-cli"}
        )

        bot_agg: dict[str, dict[str, Any]] = {}
        event_agg: dict[str, dict[str, Any]] = {}
        action_mode_agg: dict[tuple[str, str], dict[str, Any]] = {}
        target_agg: dict[str, dict[str, Any]] = {}
        session_meta_map: dict[tuple[str, str], dict[str, Any]] = {}
        # (ts_val, eff_saved, row_rate, row_cache_mult, is_compounded, event_type, action_mode, dedup_bucket_key)
        # Note: `command_reflex` represents transient turn avoidance, NOT permanent transcript payload reduction,
        # so it contributes 1x to cumulative_tokens_saved and 0 to future-turn re-ingestion compounding.
        session_groups: dict[tuple[str, str, int], list[tuple[float, int, float, float, bool, str, str, str]]] = {}

        _commit_reflex_modes = {
            "native_body_commit",
            "spinal_short_circuit",
            "pretool_git_rewrite",
            "preinv_directive",
            "spinal_failthrough",
        }
        _estimated_action_modes = {
            "native_body_commit", "spinal_short_circuit", "spinal_failthrough",
            "pretool_git_rewrite", "pretool_json_rewrite", "preinv_directive",
            "wait_ms_before_async_heal", "shell_heal", "hard_deny",
            "reflex_graduated_escalate", "pal_replay", "context_assisted",
        }

        for cr in chron_rows:
            b_name = str(cr["bot_name"])
            s_id = str(cr["session_id"] or "default-session").strip() or "default-session"
            m_name = str(cr["model_name"] or "").strip()
            act_mode = str(cr["action_mode"] or "").strip()
            ts_val = float(cr["timestamp"] or 0.0)
            raw_db = max(0, int(cr["raw_tokens_est"] or 0))
            comp_db = max(0, int(cr["compressed_tokens_est"] or 0))
            saved_db = max(0, int(cr["tokens_saved"] or 0))
            sec_db = max(0, int(cr["secrets_blocked"] or 0))
            ev_t = str(cr["event_type"] or "")
            raw_tgt_str = str(cr["target"] or "").strip()
            tgt_name = _normalize_target_label(raw_tgt_str)
            lat_v = float(cr["latency_ms"] or 0.0)

            if ev_t == "ast_slice_miss":
                ast_slice_misses += 1
                continue
            if ev_t == "ast_slice_gate" and act_mode not in ("fast_bounded_slice", "shell_heal", "gate_allow", "hard_deny"):
                ast_slice_events += 1

            if m_name and not _is_local_runtime_model(m_name):
                session_cloud_model[(b_name, s_id)] = m_name
                last_cloud_model = m_name

            is_catchall_sess = s_id in ("cli-standalone", "default-session", "local", "global", "")
            if is_catchall_sess and session_gap_seconds > 0:
                prev_sess_ts = catchall_last_ts.get((b_name, s_id))
                cur_ep = catchall_epoch.get((b_name, s_id), 0)
                if prev_sess_ts is not None and (ts_val - prev_sess_ts) > session_gap_seconds:
                    cur_ep += 1
                    catchall_epoch[(b_name, s_id)] = cur_ep
                catchall_last_ts[(b_name, s_id)] = ts_val
            else:
                cur_ep = 0
            eff_sess_key = f"{s_id}#{cur_ep}" if is_catchall_sess and cur_ep > 0 else s_id
            if b_name in _ide_bot_names and s_id not in ("cli-standalone", "local", ""):
                last_ide_session = (b_name, eff_sess_key, ts_val)
            commit_bucket_key = ""

            if ev_t in _DEDUP_FILE_EVENT_TYPES and raw_tgt_str:
                dedup_bot = b_name
                dedup_sess = eff_sess_key
                if (
                    b_name == "cli"
                    and s_id == "cli-standalone"
                    and act_mode in ("mcp_batch_slice", "cli_batch_slice")
                    and last_ide_session is not None
                    and 0.0 <= (ts_val - last_ide_session[2]) <= 900.0
                ):
                    dedup_bot, dedup_sess = last_ide_session[0], last_ide_session[1]

                raw_canon_list = _extract_canonical_file_targets(raw_tgt_str)
                canon_files: list[str] = []
                for cf in raw_canon_list:
                    norm_cf = _normalize_target_label(cf) if ("/" in cf or "\\" in cf) else cf
                    if norm_cf and norm_cf not in canon_files:
                        canon_files.append(norm_cf)
                if not canon_files:
                    canon_files = [tgt_name]
                if len(canon_files) > 1:
                    tgt_name = ",".join(canon_files)[:140]

                is_batch_slice = act_mode in ("mcp_batch_slice", "cli_batch_slice")
                file_ceiling = int(HARNESS_FILE_TOKEN_CEILINGS.get(dedup_bot, 11_520))
                if len(canon_files) == 1:
                    c_tgt = canon_files[0]
                    d_key = (dedup_bot, dedup_sess, c_tgt)
                    b_only = Path(c_tgt).name if "/" in c_tgt else c_tgt
                    b_key = (dedup_bot, dedup_sess, b_only)
                    if "/" not in c_tgt:
                        prev_credited = max(dedup_credits.get(d_key, 0), bare_seen_credits.get(b_key, 0))
                    else:
                        # Unify only when a bare filename without `/` was also recorded in the same session
                        prev_credited = max(dedup_credits.get(d_key, 0), dedup_credits.get(b_key, 0))
                    eff_candidate = min(saved_db, file_ceiling) if is_batch_slice else saved_db
                    ceiling_saved = max(prev_credited, eff_candidate)
                    eff_saved = min(eff_candidate, max(0, ceiling_saved - prev_credited))
                    new_hwm = prev_credited + eff_saved
                    dedup_credits[d_key] = new_hwm
                    bare_seen_credits[b_key] = max(bare_seen_credits.get(b_key, 0), new_hwm)
                    if "/" in c_tgt and b_key in dedup_credits:
                        dedup_credits[b_key] = max(dedup_credits[b_key], new_hwm)
                else:
                    n_cf = len(canon_files)
                    base_share, rem_share = divmod(saved_db, n_cf)
                    eff_saved = 0
                    for idx_cf, c_tgt in enumerate(canon_files):
                        share_saved = base_share + (1 if idx_cf < rem_share else 0)
                        if is_batch_slice:
                            share_saved = min(share_saved, file_ceiling)
                        d_key = (dedup_bot, dedup_sess, c_tgt)
                        b_only = Path(c_tgt).name if "/" in c_tgt else c_tgt
                        b_key = (dedup_bot, dedup_sess, b_only)
                        if "/" not in c_tgt:
                            prev_credited = max(dedup_credits.get(d_key, 0), bare_seen_credits.get(b_key, 0))
                        else:
                            prev_credited = max(dedup_credits.get(d_key, 0), dedup_credits.get(b_key, 0))
                        ceiling_saved = max(prev_credited, share_saved)
                        part_eff = min(share_saved, max(0, ceiling_saved - prev_credited))
                        new_hwm = prev_credited + part_eff
                        dedup_credits[d_key] = new_hwm
                        bare_seen_credits[b_key] = max(bare_seen_credits.get(b_key, 0), new_hwm)
                        if "/" in c_tgt and b_key in dedup_credits:
                            dedup_credits[b_key] = max(dedup_credits[b_key], new_hwm)
                        eff_saved += part_eff
                eff_raw = comp_db + eff_saved
            elif ev_t == "command_reflex" and tgt_name:
                # Canonicalize parenthetical fail-through tags (e.g. "body commit (lint)" -> "body commit")
                # so a fail-through followed by a retry/rewrite within 120s shares the same dedup bucket.
                dedup_tgt = re.sub(r"\s*\([^)]*\)\s*$", "", tgt_name).strip() or tgt_name
                is_commit_reflex = (act_mode in _commit_reflex_modes) or (dedup_tgt == "body commit")
                if dedup_tgt == "body flush":
                    s_prefix = eff_sess_key[:8] if len(eff_sess_key) >= 8 and eff_sess_key not in ("cli-stan", "default-", "default") else ""
                    is_dup_flush = False
                    for f_ts, f_raw, f_saved, f_pref in flush_seen_events:
                        if abs(ts_val - f_ts) <= 30.0:
                            same_conv = bool(s_prefix and f_pref and s_prefix == f_pref)
                            near_raw = abs(raw_db - f_raw) <= 512 or abs(raw_db - f_saved) <= 512
                            near_saved = abs(saved_db - f_saved) <= 512
                            if (same_conv and (near_raw or near_saved)) or (raw_db > 10000 and (near_raw or near_saved)):
                                is_dup_flush = True
                                break
                    if is_dup_flush:
                        continue
                    flush_seen_events.append((ts_val, raw_db, saved_db, s_prefix))
                    r_key = (b_name, eff_sess_key, dedup_tgt)
                    reflex_last_ts[r_key] = ts_val
                    prev_credited = dedup_credits.get(r_key, 0)
                    ceiling_saved = max(prev_credited, saved_db)
                    eff_saved = min(saved_db, max(0, ceiling_saved - prev_credited))
                    dedup_credits[r_key] = prev_credited + eff_saved
                    eff_raw = comp_db + eff_saved
                elif is_commit_reflex:
                    # Determine canonical repo bucket for native_body_commit vs generic hook ("body commit")
                    repo_tag = ""
                    if act_mode == "native_body_commit":
                        paren_m = re.search(r"\(([^)]+)\)\s*$", tgt_name)
                        if paren_m:
                            repo_tag = paren_m.group(1).strip().lower()
                        elif dedup_tgt != "body commit":
                            repo_tag = tgt_name.lower()
                    bucket_name = f"body commit::{repo_tag}" if repo_tag else "body commit"
                    sess_pair = (b_name, eff_sess_key)
                    prev_gen = commit_generic_last.get(sess_pair)
                    # Link generic hook ("body commit") <-> repo-scoped native_body_commit within 120s
                    if prev_gen is not None and 0.0 <= (ts_val - prev_gen[0]) < 120.0:
                        prev_ts_g, prev_bucket_g, _ = prev_gen
                        if bucket_name == "body commit" or prev_bucket_g == "body commit" or prev_bucket_g == bucket_name:
                            # Merge into the active bucket (prefer specific repo bucket name if available)
                            if prev_bucket_g != "body commit" and bucket_name == "body commit":
                                bucket_name = prev_bucket_g
                            elif prev_bucket_g == "body commit" and bucket_name != "body commit":
                                old_r_key = (b_name, eff_sess_key, "body commit")
                                new_r_key = (b_name, eff_sess_key, bucket_name)
                                if old_r_key in reflex_bucket_hwm and new_r_key not in reflex_bucket_hwm:
                                    reflex_bucket_hwm[new_r_key] = reflex_bucket_hwm.get(old_r_key, 0)
                                    reflex_last_ts[new_r_key] = reflex_last_ts.get(old_r_key, prev_ts_g)
                                    commit_bucket_modes[new_r_key] = set(commit_bucket_modes.get(old_r_key, set()))
                    r_key = (b_name, eff_sess_key, bucket_name)
                    commit_bucket_key = bucket_name
                    commit_bucket_modes.setdefault(r_key, set()).add(act_mode or "command_reflex")
                    prev_r_ts = reflex_last_ts.get(r_key)
                    if prev_r_ts is not None and 0.0 <= (ts_val - prev_r_ts) < 120.0:
                        prev_hwm = reflex_bucket_hwm.get(r_key, 0)
                        eff_saved = max(0, saved_db - prev_hwm)
                        reflex_bucket_hwm[r_key] = max(prev_hwm, saved_db)
                        eff_raw = comp_db + eff_saved
                    else:
                        reflex_last_ts[r_key] = ts_val
                        reflex_bucket_hwm[r_key] = saved_db
                        eff_saved = saved_db
                        eff_raw = (comp_db + eff_saved) if raw_db >= comp_db else comp_db
                    commit_generic_last[sess_pair] = (
                        reflex_last_ts[r_key],
                        bucket_name,
                        reflex_bucket_hwm[r_key],
                    )
                else:
                    r_key = (b_name, eff_sess_key, dedup_tgt)
                    prev_r_ts = reflex_last_ts.get(r_key)
                    if prev_r_ts is not None and 0.0 <= (ts_val - prev_r_ts) < 120.0:
                        prev_hwm = reflex_bucket_hwm.get(r_key, 0)
                        eff_saved = max(0, saved_db - prev_hwm)
                        reflex_bucket_hwm[r_key] = max(prev_hwm, saved_db)
                        eff_raw = comp_db + eff_saved
                    else:
                        reflex_last_ts[r_key] = ts_val
                        reflex_bucket_hwm[r_key] = saved_db
                        eff_saved = saved_db
                        eff_raw = (comp_db + eff_saved) if raw_db >= comp_db else comp_db
            else:
                if ev_t == "cognitive_capsule_served":
                    cap_m = re.match(r"^cap_([0-9a-fA-F]{6,12})_", raw_tgt_str)
                    cap_pref = cap_m.group(1)[:8] if cap_m else (eff_sess_key[:8] if len(eff_sess_key) >= 8 and eff_sess_key not in ("cli-stan", "default-", "default") else "")
                    flush_seen_events.append((ts_val, raw_db, saved_db, cap_pref))
                eff_saved = saved_db
                eff_raw = (comp_db + eff_saved) if raw_db >= comp_db else comp_db

            if m_name and not _is_local_runtime_model(m_name):
                pricing_model = m_name
            else:
                cand_cloud = (
                    session_cloud_model.get((b_name, s_id))
                    or last_cloud_model
                    or ("" if _is_local_runtime_model(detected_model) else detected_model)
                )
                pricing_model = "" if _is_local_runtime_model(cand_cloud) else cand_cloud
            in_p, out_p, row_cache_mult = _lookup_model_pricing(
                pricing_model,
                event_ts=ts_val,
            )
            if price_per_m is not None:
                row_rate = float(price_per_m)
                row_out_rate = float(price_per_m) * 5.0
                row_cache_mult = 0.10
            else:
                row_rate = in_p
                row_out_rate = out_p
            observed_rates.add(round(row_rate, 4))
            row_direct_usd = (eff_saved / 1_000_000.0) * row_rate
            row_out_tok = _estimate_avoided_output_tokens(ev_t, eff_saved, action_mode=act_mode)
            row_output_usd = (row_out_tok / 1_000_000.0) * row_out_rate
            ev_time_sec = _estimate_event_time_saved_sec(
                ev_t,
                eff_raw,
                eff_saved,
                lat_v,
                action_mode=act_mode,
            )

            raw_tokens_blocked += eff_raw
            compressed_tokens_sent += comp_db
            direct_tokens_saved += eff_saved
            if act_mode in _estimated_action_modes:
                estimated_tokens_saved += eff_saved
            else:
                measured_tokens_saved += eff_saved
            total_output_tokens_saved += row_out_tok
            secrets_blocked += sec_db
            all_lats.append(lat_v)
            total_direct_usd += row_direct_usd
            total_output_usd += row_output_usd
            total_time_saved_sec += ev_time_sec

            b_st = bot_agg.setdefault(b_name, {
                "events": 0, "raw_tokens": 0, "compressed_tokens": 0, "tokens_saved": 0,
                "output_tokens_saved": 0, "secrets_blocked": 0, "lats": [],
                "time_sec": 0.0, "direct_usd": 0.0, "output_usd": 0.0,
            })
            b_st["events"] += 1
            b_st["raw_tokens"] += eff_raw
            b_st["compressed_tokens"] += comp_db
            b_st["tokens_saved"] += eff_saved
            b_st["output_tokens_saved"] += row_out_tok
            b_st["secrets_blocked"] += sec_db
            b_st["lats"].append(lat_v)
            b_st["time_sec"] += ev_time_sec
            b_st["direct_usd"] += row_direct_usd
            b_st["output_usd"] += row_output_usd

            e_st = event_agg.setdefault(ev_t, {
                "events": 0, "raw_tokens": 0, "compressed_tokens": 0, "tokens_saved": 0,
                "output_tokens_saved": 0, "secrets_blocked": 0, "lats": [],
                "time_sec": 0.0, "direct_usd": 0.0, "output_usd": 0.0,
            })
            e_st["events"] += 1
            e_st["raw_tokens"] += eff_raw
            e_st["compressed_tokens"] += comp_db
            e_st["tokens_saved"] += eff_saved
            e_st["output_tokens_saved"] += row_out_tok
            e_st["secrets_blocked"] += sec_db
            e_st["lats"].append(lat_v)
            e_st["time_sec"] += ev_time_sec
            e_st["direct_usd"] += row_direct_usd
            e_st["output_usd"] += row_output_usd

            am_key = (ev_t, act_mode)
            am_st = action_mode_agg.setdefault(am_key, {
                "events": 0, "tokens_saved": 0, "time_sec": 0.0, "direct_usd": 0.0, "output_usd": 0.0,
            })
            am_st["events"] += 1
            am_st["tokens_saved"] += eff_saved
            am_st["time_sec"] += ev_time_sec
            am_st["direct_usd"] += row_direct_usd
            am_st["output_usd"] += row_output_usd

            t_st = target_agg.setdefault(tgt_name, {
                "gates": [], "events": 0, "raw_tokens": 0, "compressed_tokens": 0,
                "tokens_saved": 0, "secrets_blocked": 0, "lats": [], "time_sec": 0.0, "direct_usd": 0.0,
            })
            if ev_t and ev_t not in t_st["gates"]:
                t_st["gates"].append(ev_t)
            t_st["events"] += 1
            t_st["raw_tokens"] += eff_raw
            t_st["compressed_tokens"] += comp_db
            t_st["tokens_saved"] += eff_saved
            t_st["secrets_blocked"] += sec_db
            t_st["lats"].append(lat_v)
            t_st["time_sec"] += ev_time_sec
            t_st["direct_usd"] += row_direct_usd

            s_meta = session_meta_map.setdefault(
                (b_name, s_id),
                {
                    "events": 0,
                    "tokens_saved": 0,
                    "time_saved_sec": 0.0,
                    "direct_usd": 0.0,
                    "model_name": m_name if (m_name and not _is_local_runtime_model(m_name)) else pricing_model,
                },
            )
            s_meta["events"] += 1
            s_meta["tokens_saved"] += eff_saved
            s_meta["time_saved_sec"] += ev_time_sec
            s_meta["direct_usd"] += row_direct_usd
            if m_name and not _is_local_runtime_model(m_name):
                s_meta["model_name"] = m_name

            if ev_t == "local_metal_scout":
                scout_lats.append(lat_v)
            elif ev_t in (
                "ast_slice_gate",
                "scout_path_cache_served",
                "symbol_where_served",
                "doc_section_served",
                "structured_next_served",
                "secret_redaction",
                "vascular_block",
                "crash_triage_fusion",
            ) or (ev_t == "command_reflex" and act_mode != "spinal_short_circuit"):
                reflex_lats.append(lat_v)

            if ev_t in ("eyes_foveal_dom", "screen_local_digest"):
                eyes_lats.append(lat_v)
                eyes_tokens_saved += eff_saved
                eyes_time_sec += ev_time_sec
            elif ev_t in ("hands_ax_act", "hands_tactile", "hands_apfs_sandbox"):
                hands_lats.append(lat_v)
                hands_tokens_saved += eff_saved
                hands_time_sec += ev_time_sec
            else:
                if ev_t != "local_metal_scout":
                    shield_lats.append(lat_v)
                shield_tokens_saved += eff_saved
                shield_time_sec += ev_time_sec

            is_stateless_cli = (
                b_name in ("cli", "terminal", "local", "body-proxy", "proxy")
                or s_id in ("cli-standalone", "local")
            )
            is_non_comp = (
                (ev_t == "command_reflex")
                or (act_mode == "wait_ms_before_async_heal")
                or is_stateless_cli
            )
            session_groups.setdefault((b_name, s_id, cur_ep), []).append(
                (ts_val, eff_saved, row_rate, row_cache_mult, not is_non_comp, ev_t, act_mode, commit_bucket_key)
            )

        avg_latency_ms = round(sum(all_lats) / len(all_lats), 2) if all_lats else 0.0
        hook_reflex_latency_ms = round(sum(reflex_lats) / len(reflex_lats), 2) if reflex_lats else 0.0
        local_scout_lifetime_avg_ms = round(sum(scout_lats) / len(scout_lats), 2) if scout_lats else 0.0
        recent_scout_lats = [
            float(r["latency_ms"])
            for r in recent_rows
            if str(r["event_type"]) == "local_metal_scout"
        ]
        if recent_scout_lats:
            recent_scout_window = recent_scout_lats[:3]
        else:
            recent_scout_window = scout_lats[-3:] if len(scout_lats) >= 3 else scout_lats
        local_scout_latency_ms = (
            round(sum(recent_scout_window) / len(recent_scout_window), 2)
            if recent_scout_window
            else 0.0
        )
        local_scout_events = len(scout_lats)
        import whole_body_compute.finops.shield as _shield_pkg

        scout_warm = _shield_pkg.is_scout_warm()
        comp = _compound_session_groups(
            session_groups=session_groups,
            proxy_cache_row=proxy_cache_row,
            commit_bucket_modes=commit_bucket_modes,
        )
        empirical_cache_mult = comp["empirical_cache_mult"]
        cumulative_tokens_saved = comp["cumulative_tokens_saved"]
        total_reingest_usd = comp["total_reingest_usd"]
        actual_turns_observed = comp["actual_turns_observed"]
        realistic_direct_tokens_total = comp["realistic_direct_tokens_total"]
        realistic_reingest_tokens_total = comp["realistic_reingest_tokens_total"]
        realistic_direct_usd_total = comp["realistic_direct_usd_total"]
        realistic_reingest_usd_total = comp["realistic_reingest_usd_total"]
        ceiling_tokens_total = comp["ceiling_tokens_total"]
        ceiling_shield_usd_total = comp["ceiling_shield_usd_total"]
        flush_delta_tokens, flush_delta_floor_usd, flush_delta_usd, flush_delta_ceiling_usd = (
            _compute_flush_continuation_delta(
                lineage_rows=lineage_rows,
                norm_bot=norm_bot,
                clean_project_filter=clean_project_filter,
                since_ts=since_ts,
                effective_price_per_m=effective_price_per_m,
                empirical_cache_mult=empirical_cache_mult,
                session_cum_map=comp["session_cum_map"],
                session_rate_map=comp["session_rate_map"],
                session_transcript_cache=comp["session_transcript_cache"],
            )
        )

        compression_pct = (
            round((direct_tokens_saved / raw_tokens_blocked) * 100.0, 1)
            if raw_tokens_blocked > 0
            else 0.0
        )
        api_dollars_saved_direct = round(total_direct_usd, 4)
        api_dollars_saved_output = round(total_output_usd, 4)
        api_dollars_saved_est = round(total_direct_usd + total_reingest_usd + total_output_usd, 2)

        if direct_tokens_saved > 0:
            # Amdahl-grounded session runway: includes ~4,500 tok/turn unshieldable system/prompt baseline
            base_turn_overhead = max(1, actual_turns_observed) * 4_500
            shielded_budget = max(1, base_turn_overhead + compressed_tokens_sent)
            unshielded_budget = shielded_budget + direct_tokens_saved
            quota_multiplier_est = round(min(25.0, max(1.0, unshielded_budget / shielded_budget)), 1)
        else:
            quota_multiplier_est = 1.0

        lbs = _build_summary_leaderboards(
            bot_agg=bot_agg,
            bot_cumulative_map=comp["bot_cumulative_map"],
            bot_turns_map=comp["bot_turns_map"],
            bot_reingest_usd_map=comp["bot_reingest_usd_map"],
            event_agg=event_agg,
            event_cumulative_map=comp["event_cumulative_map"],
            event_turns_map=comp["event_turns_map"],
            event_reingest_usd_map=comp["event_reingest_usd_map"],
            action_mode_agg=action_mode_agg,
            target_agg=target_agg,
            session_meta_map=session_meta_map,
            session_cum_map=comp["session_cum_map"],
            direct_tokens_saved=direct_tokens_saved,
            secrets_blocked=secrets_blocked,
            detected_model=detected_model,
            safe_top=safe_top,
            eyes_lats=eyes_lats,
            eyes_tokens_saved=eyes_tokens_saved,
            eyes_time_sec=eyes_time_sec,
            hands_lats=hands_lats,
            hands_tokens_saved=hands_tokens_saved,
            hands_time_sec=hands_time_sec,
            shield_lats=shield_lats,
            shield_tokens_saved=shield_tokens_saved,
            shield_time_sec=shield_time_sec,
            recent_rows=recent_rows,
        )
        by_bot, bots_leaderboard = lbs["by_bot"], lbs["bots_leaderboard"]
        by_event_type, organs_leaderboard = lbs["by_event_type"], lbs["organs_leaderboard"]
        security_airlock, by_action_mode = lbs["security_airlock"], lbs["by_action_mode"]
        targets_leaderboard, sessions_leaderboard = lbs["targets_leaderboard"], lbs["sessions_leaderboard"]
        organs_breakdown, recent_events = lbs["organs_breakdown"], lbs["recent_events"]

        rounded_total_time_sec = round(total_time_saved_sec, 1)
        ast_miss_rate_pct = (
            min(100.0, round((ast_slice_misses / ast_slice_events) * 100.0, 2))
            if ast_slice_events > 0
            else 0.0
        )
        ast_precision_pct = (
            round(max(0.0, 100.0 - ast_miss_rate_pct), 2)
            if ast_slice_events > 0
            else 100.0
        )

        savings_range = _build_savings_range_dict(
            direct_dedup_usd=total_direct_usd,
            reingest_floor_usd=total_reingest_usd,
            avoided_output_floor_usd=total_output_usd,
            direct_ctx_usd=realistic_direct_usd_total,
            reingest_empirical_usd=realistic_reingest_usd_total,
            flush_delta_usd=flush_delta_usd,
            flush_delta_floor_usd=flush_delta_floor_usd,
            flush_delta_tokens=flush_delta_tokens,
            flush_delta_ceiling_usd=flush_delta_ceiling_usd,
            unshielded_peak_api_usd=ceiling_shield_usd_total + total_output_usd + flush_delta_ceiling_usd,
            floor_tokens=cumulative_tokens_saved + total_output_tokens_saved,
            realistic_tokens=(
                realistic_direct_tokens_total
                + realistic_reingest_tokens_total
                + total_output_tokens_saved
                + flush_delta_tokens
            ),
            ceiling_tokens=ceiling_tokens_total + total_output_tokens_saved + flush_delta_tokens,
            empirical_cache_mult=empirical_cache_mult,
            subagent_snowball_realistic_usd=0.0,
            subagent_snowball_ceiling_usd=0.0,
            subagent_snowball_tokens=0,
        )

        hm_ev, rm_ev, sw_ev = (
            by_event_type.get("hot_map_direct_hit", {}),
            by_event_type.get("rule_map_direct_hit", {}),
            by_event_type.get("symbol_where_served", {}),
        )
        hot_map_hits = int(hm_ev.get("events", 0))
        rule_map_hits = int(rm_ev.get("events", 0))
        symbol_where_hits = int(sw_ev.get("events", 0))
        passive_tokens_saved = int(hm_ev.get("tokens_saved", 0)) + int(rm_ev.get("tokens_saved", 0))
        symbol_where_tokens_saved = int(sw_ev.get("tokens_saved", 0))
        gross_tokens_saved = passive_tokens_saved + symbol_where_tokens_saved
        _hm_types = {"hot_map_direct_hit", "rule_map_direct_hit", "symbol_where_served"}
        hm_ts = [e[0] for evs in session_groups.values() for e in evs if e[5] in _hm_types and e[0] > 0]
        epoch_ts = min(hm_ts) if hm_ts else None
        ide_sessions = ide_turns = 0
        if epoch_ts is not None:
            for (b_k, _, _), evs in session_groups.items():
                if b_k in _ide_bot_names and evs and evs[-1][0] >= epoch_ts:
                    ide_sessions += 1
                    last_t = -1e9
                    for e in evs:
                        if e[0] >= epoch_ts and (e[0] - last_t) >= 20.0:
                            ide_turns, last_t = ide_turns + 1, e[0]
        recorded_tax = int(hm_ev.get("compressed_tokens", 0)) + int(rm_ev.get("compressed_tokens", 0))
        est_prompt_tax_tokens = (
            max(recorded_tax, 420 * ide_sessions + 42 * max(0, ide_turns - ide_sessions))
            if (ide_sessions > 0 or recorded_tax > 0) else 0
        )
        net_tokens_saved = gross_tokens_saved - est_prompt_tax_tokens
        roi_multiple = round(gross_tokens_saved / max(1, est_prompt_tax_tokens), 2) if (gross_tokens_saved > 0 and est_prompt_tax_tokens > 0) else 0.0
        hot_map_roi = {
            "hot_map_hits": hot_map_hits, "rule_map_hits": rule_map_hits, "symbol_where_hits": symbol_where_hits,
            "passive_tokens_saved": passive_tokens_saved, "symbol_where_tokens_saved": symbol_where_tokens_saved,
            "gross_tokens_saved": gross_tokens_saved, "est_prompt_tax_tokens": est_prompt_tax_tokens,
            "net_tokens_saved": net_tokens_saved, "roi_multiple": roi_multiple,
        }

        result = {
            "db_path": str(self.db_path), "window": window_label, "since_timestamp": since_ts,
            "bot_filter": norm_bot, "project_filter": clean_project_filter, "active_model": detected_model,
            "total_events": max(0, total_events - ast_slice_misses),
            "ast_slice_events": ast_slice_events, "ast_slice_misses": ast_slice_misses,
            "ast_miss_rate_pct": ast_miss_rate_pct, "ast_precision_pct": ast_precision_pct,
            "actual_turns_observed": actual_turns_observed,
            "raw_tokens_blocked": raw_tokens_blocked, "compressed_tokens_sent": compressed_tokens_sent,
            "direct_tokens_saved": direct_tokens_saved,
            "measured_tokens_saved": measured_tokens_saved, "estimated_tokens_saved": estimated_tokens_saved,
            "measured_share_pct": round((measured_tokens_saved / direct_tokens_saved) * 100.0, 1) if direct_tokens_saved > 0 else 0.0,
            "output_tokens_saved_est": total_output_tokens_saved, "compression_pct": compression_pct,
            "cumulative_tokens_saved": cumulative_tokens_saved, "quadratic_10turn_tokens_saved": cumulative_tokens_saved,
            "price_per_m_usd": effective_price_per_m, "price_override_active": price_per_m is not None,
            "distinct_model_rates": len(observed_rates),
            "api_dollars_saved_direct": api_dollars_saved_direct, "api_dollars_saved_output": api_dollars_saved_output,
            "api_dollars_saved_est": api_dollars_saved_est,
            "time_saved_sec": rounded_total_time_sec, "time_saved_minutes": round(rounded_total_time_sec / 60.0, 2),
            "time_saved_display": _format_duration_compact(rounded_total_time_sec),
            "quota_multiplier_est": quota_multiplier_est, "secrets_blocked": secrets_blocked,
            "security_airlock": security_airlock, "avg_latency_ms": avg_latency_ms,
            "hook_reflex_latency_ms": hook_reflex_latency_ms, "local_scout_latency_ms": local_scout_latency_ms,
            "local_scout_lifetime_avg_ms": local_scout_lifetime_avg_ms, "local_scout_events": local_scout_events,
            "is_scout_warm": scout_warm, "organs": organs_breakdown, "bots_protected": list(by_bot.keys()),
            "by_bot": by_bot, "by_event_type": by_event_type, "by_action_mode": by_action_mode,
            "leaderboard": {"organs": organs_leaderboard, "targets": targets_leaderboard, "bots": bots_leaderboard, "sessions": sessions_leaderboard},
            "recent_events": recent_events, "savings_range": savings_range, "hot_map_roi": hot_map_roi,
        }
        if use_cache and cache_key is not None:
            _summary_cache_store(self.db_path, cache_key, result)
        return result
