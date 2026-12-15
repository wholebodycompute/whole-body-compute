# ruff: noqa: BLE001, S110
"""Shared state container and facade-safe helpers for Layer 4a PreToolUse stages."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..state import _facade_mod


@dataclass
class PreToolContext:
    """Mutable state carried sequentially across all stages of `run_ide_pre_tool_hook`."""

    t0: float
    payload: dict[str, Any]
    audit_log_path: Path | str | None = None
    tool_name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    step_idx: int = 0
    conv_id: str = "local"

    decision: str = "allow"
    reason: str = "Blood-Brain Barrier Pre-Gate passed"
    stage_triggered: int = 0
    assert_delta: int = 0
    em_dash_healed: int = 0
    shell_auto_healed: bool = False
    wait_ms_healed: bool = False
    git_commit_rewritten: bool = False
    inspection_fastpath_rewritten: bool = False
    inspection_reflex_meta: dict[str, Any] | None = None
    read_auto_sliced: bool = False
    jsonl_fast_sliced: bool = False
    read_reflex_escalated: bool = False
    tail_bridged: bool = False
    foveal_jumped: bool = False
    truncation_cascade_clamped: bool = False
    predictive_ast_extracted: bool = False
    predictive_symbol: str | None = None

    is_strict_test: bool = False
    truncation_offenders: dict[str, Any] = field(default_factory=dict)
    sensory_vector: Any = None
    ephemeral_message: str | None = None
    context_gate_triggered: bool = False
    bounded_slice_read: bool = False
    bbb_limit_passthrough: bool = False
    slice_body_tokens: int = 0
    attached_tokens: int = 0
    direct_tokens_saved: int = 0
    quadratic_tokens_saved: int = 0
    secrets_blocked_in_airlock: int = 0
    overwrite_args: dict[str, Any] = field(default_factory=dict)
    target_path_str: str = ""
    pre_sha256: str = ""
    pre_edit_code_for_shadow: str = ""
    read_exempt_or_small: bool = False
    pre_file_snap: Any | None = None
    cand_file_snap: Any | None = None

    streak_file: Path | None = None
    loaded_streak_state: dict[str, Any] = field(default_factory=dict)
    resolved_read_path: str | None = None
    read_target_stat: os.stat_result | None = None
    c_state: dict[str, Any] = field(default_factory=dict)
    recon_nudge_tier_next: int | None = None
    scroll_auto_digested: bool = False
    auto_digested_file_next: str | None = None
    read_span_for_state: tuple[int, int] | None = None
    resolved_target_path_for_state: str | None = None
    read_window_update: dict[str, Any] | None = None
    read_dedup_hit: bool = False
    read_diff_receipt: dict[str, Any] | None = None
    raw_grep_sweep_nudged: bool = False
    raw_grep_nudge_count_next: int | None = None
    allow_browser_once_next: bool | None = None
    is_qa_cmd_for_state: bool = False
    qa_nudge_emitted_next: bool = False

    hook_is_subagent: bool = False
    hook_is_btw: bool = False
    hook_model_str: str = ""
    hook_is_heavy_root_model: bool = False

    daily_st: dict[str, Any] = field(default_factory=dict)
    daily_silicon_offloads: int = 0
    offloaded_tokens_today: int = 0
    daily_interceptions: int = 0
    daily_anti_cheat_blocks: int = 0
    em_dashes_healed_today: int = 0

    lic_mgr: Any = None
    silicon_gate: dict[str, Any] = field(default_factory=dict)
    anti_cheat_gate: dict[str, Any] = field(default_factory=dict)
    bbb_gate: dict[str, Any] = field(default_factory=dict)

    is_goose_view_call: bool = False
    rg_resolved_pending_scouts: int = 0
    fast_skip_edit: bool = False
    read_fsize: int = 0
    bench_poll_advisory_msg: str = ""
    churn_info: dict[str, Any] = field(default_factory=dict)
    retry_churn_active: bool = False
    retry_churn_count: int = 0
    elapsed_ms: float = 0.0


@dataclass
class ReadGateState:
    """Intermediate state shared across `read_gate`, `read_slice`, and `read_deny_recon`."""

    raw_path: str
    fpath: Path
    norm_raw_path: str
    is_read_trunc_offender: bool
    start_line: Any
    end_line: Any
    has_bounds: bool
    span_lines: int
    max_allowed_span: int
    is_exempt_meta: bool = False
    is_reg_file: bool = False
    read_total_lines: int = 0
    read_is_binary: bool = False
    read_is_raw_log: bool = False
    read_is_large_html: bool = False
    fsize: int = 0
    remaining_turns: int = 25
    total_lines: int = 0
    raw_text: str | None = None
    full_tokens_est: int = 1
    is_raw_log: bool = False
    file_threshold: int = 250
    is_large_html_unbounded: bool = False
    is_large_markdown_unbounded: bool = False
    is_large_dense_code_unbounded: bool = False
    line_ceil: int = 180
    tail_bridge_ceil: int = 400
    head_byte_ceil: int = 46080
    outline: str = ""
    outline_tokens: int = 1
    is_log_or_receipt_target: bool = False
    is_pytest_or_strict_hook: bool = False
    is_non_python_slice_skip: bool = False


def stash_preinv_context(conv_id: str, block: str) -> None:
    """Stash PreInvocation context via immune facade (preserving monkeypatches) or airlock."""
    fn = getattr(_facade_mod(), "_stash_preinv_context", None)
    if callable(fn):
        fn(conv_id, block)
        return
    try:
        from ..airlock import _stash_preinv_context  # type: ignore[attr-defined]

        _stash_preinv_context(conv_id, block)
    except Exception:
        pass


def read_cached_chrome_tabs(ttl_s: float | None = None) -> list[dict[str, str]] | None:
    """Read cached Chrome tabs via immune facade or airlock fallback."""
    fn = getattr(_facade_mod(), "_read_cached_chrome_tabs", None)
    if callable(fn):
        return fn(ttl_s)
    try:
        from ..airlock import _read_cached_chrome_tabs  # type: ignore[attr-defined]

        return _read_cached_chrome_tabs(ttl_s)
    except Exception:
        return None


def get_bench_poll_state() -> dict[str, dict[str, Any]] | None:
    """Resolve shared `_BENCH_POLL_STATE` dictionary from facade or transcript_csi."""
    state = getattr(_facade_mod(), "_BENCH_POLL_STATE", None)
    if isinstance(state, dict):
        return state
    try:
        from .. import transcript_csi

        state = getattr(transcript_csi, "_BENCH_POLL_STATE", None)
        if isinstance(state, dict):
            return state
    except Exception:
        pass
    return None
