"""Session turn compounding and post-flush continuation delta calculators."""

from __future__ import annotations

from typing import Any

from .targets import (
    _inspect_session_transcript,
    _matches_project_filter,
    _parse_run_iso_ts,
)


def _compound_session_groups(
    *,
    session_groups: dict[tuple[str, str, int], list[tuple[float, int, float, float, bool, str, str, str]]],
    proxy_cache_row: Any,
    commit_bucket_modes: dict[tuple[str, str, str], set[str]],
) -> dict[str, Any]:
    # Inspect transcripts once per unique (bot_name, session_id) for context depth & empirical cache blend
    session_transcript_cache: dict[tuple[str, str], dict[str, Any] | None] = {}
    transcript_in_sum = 0
    transcript_cache_sum = 0
    for b_name, s_id, _ep in session_groups:
        pair = (b_name, s_id)
        if pair not in session_transcript_cache:
            t_info = _inspect_session_transcript(s_id, bot_name=b_name)
            session_transcript_cache[pair] = t_info
            if t_info:
                transcript_in_sum += int(t_info.get("input_tokens_sum", 0) or 0)
                transcript_cache_sum += int(t_info.get("cache_read_tokens_sum", 0) or 0)

    # Compute token-weighted empirical cache-miss multiplier across proxy + IDE transcripts, clamped to [0.10, 1.00]
    p_u_in = int(proxy_cache_row["u_in"] or 0) if proxy_cache_row else 0
    p_c_wr = int(proxy_cache_row["c_wr"] or 0) if proxy_cache_row else 0
    p_c_rd = int(proxy_cache_row["c_rd"] or 0) if proxy_cache_row else 0
    p_tot = p_u_in + p_c_wr + p_c_rd
    t_tot = transcript_in_sum + transcript_cache_sum
    combined_cache_tot = p_tot + t_tot
    if combined_cache_tot > 0:
        raw_emp_mult = (
            p_u_in * 1.0
            + p_c_wr * 1.25
            + p_c_rd * 0.10
            + transcript_in_sum * 1.0
            + transcript_cache_sum * 0.10
        ) / combined_cache_tot
        empirical_cache_mult = max(0.10, min(1.00, raw_emp_mult))
    else:
        empirical_cache_mult = 0.10

    bot_cumulative_map: dict[str, int] = {}
    bot_reingest_usd_map: dict[str, float] = {}
    bot_turns_map: dict[str, int] = {}
    event_cumulative_map: dict[str, int] = {}
    event_reingest_usd_map: dict[str, float] = {}
    event_turns_map: dict[str, int] = {}
    session_cum_map: dict[tuple[str, str], tuple[int, int, float]] = {}
    session_rate_map: dict[str, float] = {}
    cumulative_tokens_saved = 0
    total_reingest_usd = 0.0
    actual_turns_observed = 0

    # 3-Tier Range accumulators
    realistic_direct_tokens_total = 0
    realistic_reingest_tokens_total = 0
    realistic_direct_usd_total = 0.0
    realistic_reingest_usd_total = 0.0
    ceiling_tokens_total = 0
    ceiling_shield_usd_total = 0.0

    for (b_name, s_id, _ep), ev_list in session_groups.items():
        is_catchall_sg = s_id in ("cli-standalone", "default-session", "local", "global", "")
        is_stateless_sg = (
            b_name in ("cli", "terminal", "local", "body-proxy", "proxy")
            or s_id in ("cli-standalone", "local")
        )
        sg_eff_sess_key = f"{s_id}#{_ep}" if is_catchall_sg and _ep > 0 else s_id
        t_info = session_transcript_cache.get((b_name, s_id))
        transcript_turns = int(t_info["user_turns"]) if t_info else None
        avg_sess_rate = sum(r for _, _, r, _, _, _, _, _ in ev_list) / max(1, len(ev_list))
        avg_cache_mult = sum(cm for _, _, _, cm, _, _, _, _ in ev_list) / max(1, len(ev_list))
        session_rate_map[s_id] = avg_sess_rate

        sess_ctx_L = int(t_info.get("latest_ctx_tokens", 0) or 0) if t_info else 0
        if sess_ctx_L <= 0:
            sess_ctx_L = 12_000
        raw_turn_ctx = t_info.get("turn_ctx_tokens") if isinstance(t_info, dict) else None
        valid_turn_ctx: list[int] = (
            [int(x) for x in raw_turn_ctx if int(x or 0) > 0]
            if isinstance(raw_turn_ctx, list)
            else []
        )
        median_turn_ctx = (
            sorted(valid_turn_ctx)[len(valid_turn_ctx) // 2]
            if valid_turn_ctx
            else sess_ctx_L
        )
        sess_c_ratio = t_info.get("cache_ratio") if t_info else None
        sess_eff_cache_mult = (
            max(empirical_cache_mult, min(1.00, 1.0 - 0.90 * float(sess_c_ratio)))
            if sess_c_ratio is not None
            else max(empirical_cache_mult, 0.235)
        )

        # Build turn buckets storing (compounded_tok, non_compounded_tok, bucket_events_list)
        if transcript_turns is not None or s_id not in ("default-session", "local") or len(ev_list) > 5:
            turn_buckets: list[list[int]] = []
            turn_ev_buckets: list[dict[str, list[int]]] = []
            turn_items_buckets: list[list[tuple[int, float, str, str, str]]] = []
            last_bucket_ts = -1.0
            for ts_val, s_tok, r_val, _, is_comp, ev_k, act_m, cb_key in ev_list:
                if not turn_buckets or (ts_val - last_bucket_ts) >= 25.0:
                    turn_buckets.append([s_tok, 0] if is_comp else [0, s_tok])
                    turn_ev_buckets.append({ev_k: [s_tok, 0] if is_comp else [0, s_tok]})
                    turn_items_buckets.append([(s_tok, r_val, ev_k, act_m, cb_key)])
                    last_bucket_ts = ts_val
                else:
                    turn_buckets[-1][0 if is_comp else 1] += s_tok
                    ev_pair = turn_ev_buckets[-1].setdefault(ev_k, [0, 0])
                    ev_pair[0 if is_comp else 1] += s_tok
                    turn_items_buckets[-1].append((s_tok, r_val, ev_k, act_m, cb_key))
            if transcript_turns is not None and len(turn_buckets) > transcript_turns:
                merged: list[list[int]] = [[0, 0] for _ in range(transcript_turns)]
                merged_ev: list[dict[str, list[int]]] = [{} for _ in range(transcript_turns)]
                merged_items: list[list[tuple[int, float, str, str, str]]] = [[] for _ in range(transcript_turns)]
                for idx_b, (c_val, nc_val) in enumerate(turn_buckets):
                    target_idx = min(transcript_turns - 1, int(idx_b * transcript_turns / len(turn_buckets)))
                    merged[target_idx][0] += c_val
                    merged[target_idx][1] += nc_val
                    merged_items[target_idx].extend(turn_items_buckets[idx_b])
                    for ev_k, (ec_val, enc_val) in turn_ev_buckets[idx_b].items():
                        m_pair = merged_ev[target_idx].setdefault(ev_k, [0, 0])
                        m_pair[0] += ec_val
                        m_pair[1] += enc_val
                turn_buckets = merged
                turn_ev_buckets = merged_ev
                turn_items_buckets = merged_items
        else:
            turn_buckets = [[s_tok, 0] if is_comp else [0, s_tok] for _, s_tok, _, _, is_comp, _, _, _ in ev_list]
            turn_ev_buckets = [
                {ev_k: [s_tok, 0] if is_comp else [0, s_tok]} for _, s_tok, _, _, is_comp, ev_k, _, _ in ev_list
            ]
            turn_items_buckets = [
                [(s_tok, r_val, ev_k, act_m, cb_key)] for _, s_tok, r_val, _, _, ev_k, act_m, cb_key in ev_list
            ]

        n_turns = len(turn_buckets)
        sess_cum = 0
        sess_direct = sum(c_k + nc_k for c_k, nc_k in turn_buckets)
        seen_commit_buckets_in_sess: set[str] = set()
        for idx_z, (c_k, nc_k) in enumerate(turn_buckets):
            mult = 1 if is_stateless_sg else (n_turns - idx_z)
            sess_cum += mult * c_k + nc_k
            for ev_k, (ec_k, enc_k) in turn_ev_buckets[idx_z].items():
                ev_cum_k = mult * ec_k + enc_k
                ev_dir_k = ec_k + enc_k
                ev_reing_k = max(0, ev_cum_k - ev_dir_k)
                event_turns_map[ev_k] = event_turns_map.get(ev_k, 0) + 1
                event_cumulative_map[ev_k] = event_cumulative_map.get(ev_k, 0) + ev_cum_k
                if ev_reing_k > 0:
                    event_reingest_usd_map[ev_k] = event_reingest_usd_map.get(ev_k, 0.0) + (
                        (ev_reing_k / 1_000_000.0) * (avg_sess_rate * avg_cache_mult)
                    )

            if valid_turn_ctx:
                if n_turns <= 1:
                    turn_ctx_L = median_turn_ctx
                else:
                    ctx_idx = min(
                        len(valid_turn_ctx) - 1,
                        int(idx_z * len(valid_turn_ctx) / n_turns),
                    )
                    turn_ctx_L = valid_turn_ctx[ctx_idx]
            else:
                turn_ctx_L = sess_ctx_L

            # Compute Realistic & Ceiling per-item within this turn bucket
            for s_tok, r_val, ev_k, act_m, cb_key in turn_items_buckets[idx_z]:
                if s_tok <= 0:
                    continue
                is_native_commit_bucket = bool(
                    act_m == "native_body_commit"
                    or (
                        cb_key
                        and "native_body_commit" in commit_bucket_modes.get((b_name, sg_eff_sess_key, cb_key), set())
                    )
                )
                if act_m == "wait_ms_before_async_heal":
                    L_eff = int(round(turn_ctx_L * sess_eff_cache_mult))  # noqa: RUF046
                    r_dir_tok = max(s_tok, int(0.85 * L_eff))
                    realistic_direct_tokens_total += r_dir_tok
                    realistic_direct_usd_total += (r_dir_tok / 1_000_000.0) * r_val
                    c_tok = max(r_dir_tok, int(0.85 * turn_ctx_L))
                    ceiling_tokens_total += c_tok
                    ceiling_shield_usd_total += (c_tok / 1_000_000.0) * r_val
                elif is_native_commit_bucket and (not cb_key or cb_key not in seen_commit_buckets_in_sess):
                    if cb_key:
                        seen_commit_buckets_in_sess.add(cb_key)
                    # Sum total floor tokens contributed across this bucket in session
                    bucket_floor_tok = sum(
                        it_tok
                        for b_list in turn_items_buckets
                        for it_tok, _, _, _, it_cb in b_list
                        if it_cb == cb_key
                    ) if cb_key else s_tok
                    rt_ctx_tok = int(round(2.6 * turn_ctx_L * sess_eff_cache_mult))  # noqa: RUF046
                    diff_stdout_tok = 2_500
                    r_dir_tok = max(bucket_floor_tok, rt_ctx_tok + diff_stdout_tok)
                    r_reing_tok = diff_stdout_tok * max(0, mult - 1)
                    realistic_direct_tokens_total += r_dir_tok
                    realistic_reingest_tokens_total += r_reing_tok
                    realistic_direct_usd_total += (r_dir_tok / 1_000_000.0) * r_val
                    realistic_reingest_usd_total += (r_reing_tok / 1_000_000.0) * (
                        r_val * max(avg_cache_mult, empirical_cache_mult)
                    )
                    c_dir_tok = max(r_dir_tok, int(round(2.6 * turn_ctx_L)) + diff_stdout_tok)  # noqa: RUF046
                    c_tot_tok = c_dir_tok + r_reing_tok
                    ceiling_tokens_total += c_tot_tok
                    ceiling_shield_usd_total += (c_tot_tok / 1_000_000.0) * r_val
                elif is_native_commit_bucket and cb_key in seen_commit_buckets_in_sess:
                    # Already accounted for the whole cross-mode commit bucket once
                    continue
                elif ev_k == "crash_triage_fusion":
                    # Eliminates 1 exploratory `read_file` round-trip: avoided file payload + 1x live-turn context replay tax
                    reing_tok_i = s_tok * max(0, mult - 1)
                    turn_tax_realistic = int(round(turn_ctx_L * sess_eff_cache_mult))  # noqa: RUF046
                    r_dir_tok = s_tok + turn_tax_realistic
                    realistic_direct_tokens_total += r_dir_tok
                    realistic_reingest_tokens_total += reing_tok_i
                    realistic_direct_usd_total += (r_dir_tok / 1_000_000.0) * r_val
                    realistic_reingest_usd_total += (reing_tok_i / 1_000_000.0) * (
                        r_val * max(avg_cache_mult, empirical_cache_mult)
                    )
                    c_tot_tok = (s_tok * mult) + turn_ctx_L
                    ceiling_tokens_total += c_tot_tok
                    ceiling_shield_usd_total += (c_tot_tok / 1_000_000.0) * r_val
                elif ev_k == "command_reflex":
                    realistic_direct_tokens_total += s_tok
                    realistic_direct_usd_total += (s_tok / 1_000_000.0) * r_val
                    ceiling_tokens_total += s_tok
                    ceiling_shield_usd_total += (s_tok / 1_000_000.0) * r_val
                else:
                    reing_tok_i = s_tok * max(0, mult - 1)
                    realistic_direct_tokens_total += s_tok
                    realistic_reingest_tokens_total += reing_tok_i
                    realistic_direct_usd_total += (s_tok / 1_000_000.0) * r_val
                    realistic_reingest_usd_total += (reing_tok_i / 1_000_000.0) * (
                        r_val * max(avg_cache_mult, empirical_cache_mult)
                    )
                    c_tot_tok = s_tok * mult
                    ceiling_tokens_total += c_tot_tok
                    ceiling_shield_usd_total += (c_tot_tok / 1_000_000.0) * r_val

        sess_reingest_tok = max(0, sess_cum - sess_direct)
        sess_reingest_usd = (sess_reingest_tok / 1_000_000.0) * (avg_sess_rate * avg_cache_mult)

        prev_sc, prev_nt, prev_ru = session_cum_map.get((b_name, s_id), (0, 0, 0.0))
        session_cum_map[(b_name, s_id)] = (prev_sc + sess_cum, prev_nt + n_turns, prev_ru + sess_reingest_usd)
        bot_cumulative_map[b_name] = bot_cumulative_map.get(b_name, 0) + sess_cum
        bot_reingest_usd_map[b_name] = bot_reingest_usd_map.get(b_name, 0.0) + sess_reingest_usd
        bot_turns_map[b_name] = bot_turns_map.get(b_name, 0) + n_turns
        cumulative_tokens_saved += sess_cum
        total_reingest_usd += sess_reingest_usd
        actual_turns_observed += n_turns
    return {
        "empirical_cache_mult": empirical_cache_mult,
        "session_transcript_cache": session_transcript_cache,
        "bot_cumulative_map": bot_cumulative_map,
        "bot_reingest_usd_map": bot_reingest_usd_map,
        "bot_turns_map": bot_turns_map,
        "event_cumulative_map": event_cumulative_map,
        "event_reingest_usd_map": event_reingest_usd_map,
        "event_turns_map": event_turns_map,
        "session_cum_map": session_cum_map,
        "session_rate_map": session_rate_map,
        "cumulative_tokens_saved": cumulative_tokens_saved,
        "total_reingest_usd": total_reingest_usd,
        "actual_turns_observed": actual_turns_observed,
        "realistic_direct_tokens_total": realistic_direct_tokens_total,
        "realistic_reingest_tokens_total": realistic_reingest_tokens_total,
        "realistic_direct_usd_total": realistic_direct_usd_total,
        "realistic_reingest_usd_total": realistic_reingest_usd_total,
        "ceiling_tokens_total": ceiling_tokens_total,
        "ceiling_shield_usd_total": ceiling_shield_usd_total,
    }


def _compute_flush_continuation_delta(
    *,
    lineage_rows: list[Any],
    norm_bot: str | None,
    clean_project_filter: str | None,
    since_ts: float | None,
    effective_price_per_m: float,
    empirical_cache_mult: float,
    session_cum_map: dict[tuple[str, str], tuple[int, int, float]],
    session_rate_map: dict[str, float],
    session_transcript_cache: dict[tuple[str, str], dict[str, Any] | None],
) -> tuple[int, float, float, float]:
    # Blind Spot 3: Post-`body flush` Continuation Delta (up to 35 turns per flushed child session)
    flush_delta_tokens = 0
    flush_delta_floor_usd = 0.0
    flush_delta_usd = 0.0
    flush_delta_ceiling_usd = 0.0
    seen_child_lineage: dict[str, tuple[str, int, str, str, float]] = {}
    for lr in lineage_rows:
        c_sid = str(lr["child_session_id"] or "").strip()
        p_sid = str(lr["parent_session_id"] or "").strip()
        l_bot = str(lr["bot_name"] or "").strip().lower()
        l_repo = str(lr["repo_path"] or "").strip()
        p_ctx = max(0, int(lr["parent_flushed_ctx_tokens"] or 0))
        if not c_sid or p_ctx <= 0:
            continue
        if norm_bot and l_bot and l_bot != norm_bot:
            continue
        if clean_project_filter and not (
            _matches_project_filter(l_repo, c_sid, clean_project_filter)
            or _matches_project_filter(l_repo, p_sid, clean_project_filter)
        ):
            continue
        l_ts = 0.0
        raw_lts = str(lr["timestamp"] or "").strip()
        if raw_lts:
            try:
                l_ts = float(raw_lts)
            except ValueError:
                l_ts = _parse_run_iso_ts(raw_lts) or 0.0
        prev_lin = seen_child_lineage.get(c_sid)
        if prev_lin is None or p_ctx > prev_lin[1]:
            seen_child_lineage[c_sid] = (p_sid, p_ctx, l_bot or "antigravity", l_repo, l_ts)

    for c_sid, (_p_sid, p_ctx, l_bot, _l_repo, l_ts) in seen_child_lineage.items():
        # Compare each child only to its immediate parent context to avoid double-counting chains.
        eff_p_ctx = p_ctx

        # Observed turns from ledger and/or transcript
        child_ledger_turns = 0
        for (b_k, s_k), (_sc, n_t, _ru) in session_cum_map.items():
            if s_k == c_sid and (not norm_bot or b_k == norm_bot):
                child_ledger_turns = max(child_ledger_turns, int(n_t))
        child_t_info = session_transcript_cache.get((l_bot, c_sid))
        if child_t_info is None:
            child_t_info = _inspect_session_transcript(c_sid, bot_name=l_bot)
        child_t_turns = int(child_t_info.get("user_turns", 0) or 0) if child_t_info else 0
        if since_ts is not None and l_ts > 0 and l_ts < float(since_ts) and child_ledger_turns == 0:
            continue

        turn_ctxs = (
            [int(x) for x in (child_t_info.get("turn_ctx_tokens") or []) if int(x or 0) > 0]
            if child_t_info
            else []
        )
        # Include observed planner/API calls (turn_ctx_tokens) so agentic threads with few user prompts
        # still credit avoided context replays per call (capped at 35 calls per hop).
        eff_child_turns = min(35, max(child_ledger_turns, child_t_turns, len(turn_ctxs)))
        if eff_child_turns <= 0:
            continue
        child_rate = float(session_rate_map.get(c_sid, effective_price_per_m) or effective_price_per_m)
        child_delta_tok = 0
        for t_idx in range(eff_child_turns):
            if t_idx < len(turn_ctxs):
                c_ctx_t = turn_ctxs[t_idx]
            else:
                # Conservative fresh-thread growth curve (~4.5k handoff + ~1.5k/turn)
                c_ctx_t = 4_500 + t_idx * 1_500
            child_delta_tok += max(0, eff_p_ctx - c_ctx_t)
        if child_delta_tok > 0:
            flush_delta_tokens += child_delta_tok
            flush_delta_floor_usd += (child_delta_tok / 1_000_000.0) * (child_rate * 0.10)
            flush_delta_usd += (child_delta_tok / 1_000_000.0) * (child_rate * empirical_cache_mult)
            flush_delta_ceiling_usd += (child_delta_tok / 1_000_000.0) * child_rate
    return flush_delta_tokens, flush_delta_floor_usd, flush_delta_usd, flush_delta_ceiling_usd
