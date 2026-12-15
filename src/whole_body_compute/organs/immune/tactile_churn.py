# ruff: noqa: BLE001
"""Layer 1c: Pre/post tactile AST progress tracking and retry-churn reconciliation."""

from __future__ import annotations

import difflib
import hashlib
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from whole_body_compute.integrations.tactile import (
        FileTactileSnapshot,
        TactileDelta,
    )

from .state import (
    _MAX_TACTILE_SNAP_CACHE,
    _TACTILE_SNAP_CACHE,
    _TACTILE_SNAP_CACHE_LOCK,
    READ_TOOL_NAMES,
    WRITE_EDIT_TOOL_NAMES,
)
from .streak_state import (
    _get_bbb_streak_file,
    _load_streak_state_dict,
    _save_streak_state_dict,
)


def _update_tactile_churn_on_pre(
    conv_id: str,
    tool_name: str,
    target_path_str: str,
    pre_snap: FileTactileSnapshot | None = None,
    cand_snap: FileTactileSnapshot | None = None,
    audit_log_path: Path | str | None = None,
    args: dict[str, Any] | None = None,
    *,
    flush_to_disk: bool = True,
    streak_file: Path | None = None,
    resolved_target_path: str | None = None,
    step_idx: int = 0,
    loaded_state: dict[str, Any] | None = None,
    target_stat: os.stat_result | None = None,
) -> dict[str, Any]:
    """
    Track per-target AST progress and retry-churn counts in `PreToolUse`.
    Triggers `retry_churn_active = True` when the same target is read or edited >= 3x
    without net AST progress.
    """
    if not target_path_str:
        return {
            "retry_churn_active": False,
            "retry_churn_count": 0,
            "net_ast_progress": False,
            "seen_ast_digests": [],
        }

    t_low = tool_name.lower()
    read_low_set = {x.lower() for x in READ_TOOL_NAMES}
    write_low_set = {x.lower() for x in WRITE_EDIT_TOOL_NAMES}
    if t_low not in read_low_set and t_low not in write_low_set:
        return {
            "retry_churn_active": False,
            "retry_churn_count": 0,
            "net_ast_progress": False,
            "seen_ast_digests": [],
        }

    from whole_body_compute.integrations.tactile import (
        FileTactileSnapshot as _FileTactileSnapshot,
    )
    from whole_body_compute.integrations.tactile import (
        capture_file_tactile_snapshot,
    )

    streak_file = streak_file if streak_file is not None else _get_bbb_streak_file(audit_log_path)
    state = loaded_state if loaded_state is not None else _load_streak_state_dict(streak_file)

    conv_key = conv_id or "local"
    c_state = state.get(conv_key)
    if not isinstance(c_state, dict):
        c_state = {}
    churn_map = c_state.get("tactile_churn")
    if not isinstance(churn_map, dict):
        churn_map = {}

    if resolved_target_path is not None:
        norm_key = resolved_target_path
    else:
        try:
            norm_key = os.path.realpath(target_path_str) if os.path.exists(target_path_str) else target_path_str
        except Exception:
            norm_key = target_path_str

    entry = churn_map.get(norm_key)
    if not isinstance(entry, dict):
        entry = {
            "last_sha256": "",
            "last_ast_digest": "",
            "last_topology_digest": "",
            "last_symbol_count": 0,
            "last_assert_count": 0,
            "last_tautological_asserts": 0,
            "last_test_funcs": [],
            "seen_ast_digests": [],
            "stagnant_touches": 0,
            "read_streak": 0,
            "same_topology_edits": 0,
        }

    seen_digests: list[str] = [str(d) for d in (entry.get("seen_ast_digests") or []) if d]
    prior_seen_digests: list[str] = list(seen_digests)
    net_ast_progress = False

    if t_low in read_low_set:
        snap = pre_snap
        st_read: os.stat_result | None = target_stat
        if snap is None:
            try:
                if st_read is None:
                    st_read = os.stat(target_path_str)
                cached_mtime_ns = entry.get("last_mtime_ns")
                cached_size = entry.get("last_size_bytes")
                if (
                    cached_mtime_ns is not None
                    and int(cached_mtime_ns) == st_read.st_mtime_ns
                    and int(cached_size or -1) == st_read.st_size
                    and entry.get("last_sha256")
                ):
                    snap = _FileTactileSnapshot(
                        file_path=target_path_str,
                        exists=True,
                        sha256=str(entry.get("last_sha256", "")),
                        size_bytes=st_read.st_size,
                        ast_syntax_valid=True,
                        ast_digest=str(entry.get("last_ast_digest", "")),
                        topology_digest=str(entry.get("last_topology_digest", "")),
                        symbol_count=int(entry.get("last_symbol_count", 0)),
                        assert_count=int(entry.get("last_assert_count", 0)),
                        tautological_asserts=int(entry.get("last_tautological_asserts", 0)),
                        test_funcs=list(entry.get("last_test_funcs") or []),
                        latency_ms=0.0,
                    )
                else:
                    cache_k = (norm_key, st_read.st_mtime_ns, st_read.st_size)
                    with _TACTILE_SNAP_CACHE_LOCK:
                        cached_snap = _TACTILE_SNAP_CACHE.get(cache_k)
                    if cached_snap is not None:
                        snap = cached_snap
                        entry["last_mtime_ns"] = st_read.st_mtime_ns
                        entry["last_size_bytes"] = st_read.st_size
            except OSError:
                pass
        if snap is None:
            snap = capture_file_tactile_snapshot(target_path_str)
            try:
                st = st_read if st_read is not None else os.stat(target_path_str)
                entry["last_mtime_ns"] = st.st_mtime_ns
                entry["last_size_bytes"] = st.st_size
                with _TACTILE_SNAP_CACHE_LOCK:
                    if len(_TACTILE_SNAP_CACHE) >= _MAX_TACTILE_SNAP_CACHE:
                        _TACTILE_SNAP_CACHE.pop(next(iter(_TACTILE_SNAP_CACHE)))
                    _TACTILE_SNAP_CACHE[(norm_key, st.st_mtime_ns, st.st_size)] = snap
            except OSError:
                pass
        if snap.ast_digest and snap.ast_digest not in seen_digests:
            seen_digests.append(snap.ast_digest)
        prior_seen_digests = list(seen_digests)
        prev_ast = str(entry.get("last_ast_digest") or "")
        a_dict = args if isinstance(args, dict) else {}
        if a_dict.get("StartLine") is not None and a_dict.get("EndLine") is not None:
            span_key = f"{a_dict.get('StartLine')}:{a_dict.get('EndLine')}"
        elif a_dict.get("offset") is not None or a_dict.get("limit") is not None:
            span_key = f"off={a_dict.get('offset', 1)}:lim={a_dict.get('limit')}"
        else:
            span_key = "unbounded"
        seen_spans: list[str] = [str(s) for s in (entry.get("seen_read_spans") or []) if s]
        if prev_ast and snap.ast_digest and snap.ast_digest != prev_ast:
            entry["read_streak"] = 1
            entry["stagnant_touches"] = 1
            seen_spans = [span_key]
        elif span_key != "unbounded" and span_key not in seen_spans:
            seen_spans.append(span_key)
            entry["read_streak"] = 1
            entry["stagnant_touches"] = 1
        else:
            if span_key not in seen_spans:
                seen_spans.append(span_key)
            entry["read_streak"] = int(entry.get("read_streak", 0)) + 1
            entry["stagnant_touches"] = int(entry.get("stagnant_touches", 0)) + 1
        entry["seen_read_spans"] = seen_spans[-24:]
        entry["last_sha256"] = snap.sha256
        entry["last_ast_digest"] = snap.ast_digest
        entry["last_topology_digest"] = snap.topology_digest
        entry["last_symbol_count"] = snap.symbol_count
        entry["last_assert_count"] = snap.assert_count
        entry["last_tautological_asserts"] = snap.tautological_asserts
        entry["last_test_funcs"] = list(snap.test_funcs)
    else:
        p_snap = pre_snap or capture_file_tactile_snapshot(target_path_str)
        c_snap = cand_snap or p_snap
        if p_snap.ast_digest and p_snap.ast_digest not in seen_digests:
            seen_digests.append(p_snap.ast_digest)
        prior_seen_digests = list(seen_digests)

        file_changed = bool(c_snap.sha256 != p_snap.sha256)
        ast_mutated = bool(
            c_snap.ast_syntax_valid
            and file_changed
            and (c_snap.ast_digest != p_snap.ast_digest if (c_snap.ast_digest or p_snap.ast_digest) else True)
        )
        taut_intro = max(0, c_snap.tautological_asserts - p_snap.tautological_asserts)
        deleted_tests = set(p_snap.test_funcs) - set(c_snap.test_funcs)
        assertions_preserved = bool(
            c_snap.ast_syntax_valid
            and c_snap.assert_count >= p_snap.assert_count
            and taut_intro == 0
            and len(deleted_tests) == 0
        )
        is_reverted = bool(
            c_snap.ast_digest
            and c_snap.ast_digest in seen_digests
            and c_snap.ast_digest != p_snap.ast_digest
        )
        net_ast_progress = bool(
            file_changed
            and c_snap.ast_syntax_valid
            and ast_mutated
            and assertions_preserved
            and not is_reverted
        )

        if net_ast_progress:
            entry["stagnant_touches"] = 0
            entry["read_streak"] = 0
            entry["same_topology_edits"] = 0
        else:
            entry["stagnant_touches"] = int(entry.get("stagnant_touches", 0)) + 1
            entry["same_topology_edits"] = int(entry.get("same_topology_edits", 0)) + 1

        if c_snap.ast_syntax_valid and c_snap.ast_digest and c_snap.ast_digest not in seen_digests:
            seen_digests.append(c_snap.ast_digest)

        entry["last_sha256"] = c_snap.sha256
        entry["last_ast_digest"] = c_snap.ast_digest
        entry["last_topology_digest"] = c_snap.topology_digest
        entry["last_symbol_count"] = c_snap.symbol_count
        entry["last_assert_count"] = c_snap.assert_count
        entry["last_tautological_asserts"] = c_snap.tautological_asserts
        entry["last_test_funcs"] = list(c_snap.test_funcs)

    entry["seen_ast_digests"] = seen_digests[-30:]
    churn_count = max(
        int(entry.get("stagnant_touches", 0)),
        int(entry.get("read_streak", 0)),
        int(entry.get("same_topology_edits", 0)),
    )
    churn_active = bool(churn_count >= 3)
    entry["retry_churn_count"] = churn_count
    entry["retry_churn_active"] = churn_active
    if step_idx:
        entry["last_pre_step"] = int(step_idx)

    churn_map[norm_key] = entry
    c_state["tactile_churn"] = churn_map
    state.pop(conv_key, None)
    state[conv_key] = c_state
    _save_streak_state_dict(streak_file, state, flush_to_disk=flush_to_disk)

    return {
        "retry_churn_active": churn_active,
        "retry_churn_count": churn_count,
        "net_ast_progress": net_ast_progress,
        "seen_ast_digests": prior_seen_digests[-30:],
        "entry": entry,
    }


def _reconcile_tactile_churn_on_post(
    conv_id: str,
    tool_name: str,
    target_path_str: str,
    pre_info: dict[str, Any],
    audit_log_path: Path | str | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[TactileDelta | None, bool, int]:
    """
    Verify post-action tactile delta on disk in <50ms (`<2ms` typical) and reconcile
    the per-target retry-churn ledger in `PostToolUse`.
    """
    from whole_body_compute.integrations.tactile import (
        TactileDelta as _TactileDelta,
    )
    from whole_body_compute.integrations.tactile import (
        verify_post_edit_tactile_delta,
    )

    t_low = tool_name.lower()
    read_low_set = {x.lower() for x in READ_TOOL_NAMES}
    write_low_set = {x.lower() for x in WRITE_EDIT_TOOL_NAMES}
    p = payload if isinstance(payload, dict) else {}

    streak_file = _get_bbb_streak_file(audit_log_path)
    state = _load_streak_state_dict(streak_file)

    conv_key = conv_id or "local"
    c_state = state.get(conv_key)
    if not isinstance(c_state, dict):
        c_state = {}
    churn_map = c_state.get("tactile_churn")
    if not isinstance(churn_map, dict):
        churn_map = {}

    norm_key = target_path_str
    if target_path_str:
        try:
            if Path(target_path_str).exists():
                norm_key = str(Path(target_path_str).resolve())
        except Exception:
            norm_key = target_path_str

    entry = churn_map.get(norm_key)
    if not isinstance(entry, dict):
        entry = {
            "last_sha256": "",
            "last_ast_digest": "",
            "last_topology_digest": "",
            "last_symbol_count": 0,
            "last_assert_count": 0,
            "last_tautological_asserts": 0,
            "last_test_funcs": [],
            "seen_ast_digests": [],
            "stagnant_touches": 0,
            "read_streak": 0,
            "same_topology_edits": 0,
        }

    post_step_idx = int(p.get("stepIdx", p.get("step_idx", 0)) or 0)
    touch_recorded_in_pre = bool(pre_info.get("touch_recorded")) or (
        post_step_idx > 0 and int(entry.get("last_pre_step") or 0) == post_step_idx
    )
    seen_digests: list[str] = [
        str(d)
        for d in (pre_info.get("seen_ast_digests") or entry.get("seen_ast_digests") or [])
        if d
    ]

    if t_low in write_low_set and target_path_str:
        baseline_dict: dict[str, Any] = {}
        if pre_info and ("pre_sha256" in pre_info or "pre_ast_digest" in pre_info):
            baseline_dict = dict(pre_info)
        elif isinstance(p.get("tactile_baseline"), dict):
            baseline_dict = dict(p["tactile_baseline"])
        elif p.get("pre_sha256") is not None:
            baseline_dict = {"pre_sha256": str(p["pre_sha256"])}
        else:
            baseline_dict = {
                "pre_sha256": entry.get("last_sha256", ""),
                "pre_ast_digest": entry.get("last_ast_digest", ""),
                "pre_topology_digest": entry.get("last_topology_digest", ""),
                "pre_symbol_count": entry.get("last_symbol_count", 0),
                "pre_assert_count": entry.get("last_assert_count", 0),
                "pre_tautological_asserts": entry.get("last_tautological_asserts", 0),
                "pre_test_funcs": entry.get("last_test_funcs", []),
            }

        tactile_delta: TactileDelta | None = None
        cand_sha = str(pre_info.get("cand_sha256") or "")
        if cand_sha and os.path.isfile(target_path_str):
            try:
                _t_d0 = time.perf_counter()
                _st_post = os.stat(target_path_str)
                with open(target_path_str, "rb") as _df:
                    _disk_sha = hashlib.sha256(_df.read()).hexdigest()[:16]
                if _disk_sha == cand_sha:
                    _pre_sha = str(baseline_dict.get("pre_sha256", ""))
                    _pre_ast = str(baseline_dict.get("pre_ast_digest", ""))
                    _post_ast = str(pre_info.get("cand_ast_digest", ""))
                    _pre_topo = str(baseline_dict.get("pre_topology_digest", ""))
                    _post_topo = str(pre_info.get("cand_topology_digest", ""))
                    _pre_sym = int(baseline_dict.get("pre_symbol_count", 0))
                    _post_sym = int(pre_info.get("cand_symbol_count", 0))
                    _pre_ass = int(baseline_dict.get("pre_assert_count", 0))
                    _post_ass = int(pre_info.get("cand_assert_count", 0))
                    _pre_taut = int(baseline_dict.get("pre_tautological_asserts", 0))
                    _post_taut = int(pre_info.get("cand_tautological_asserts", 0))
                    _del_tests = sorted(
                        set(baseline_dict.get("pre_test_funcs") or [])
                        - set(pre_info.get("cand_test_funcs") or [])
                    )
                    _syn_ok = bool(pre_info.get("cand_ast_syntax_valid", True))
                    _f_changed = bool(_disk_sha != _pre_sha)
                    _ast_mut = bool(_syn_ok and _f_changed and (_post_ast != _pre_ast if (_post_ast or _pre_ast) else True))
                    _taut_intro = max(0, _post_taut - _pre_taut)
                    _ass_ok = bool(_syn_ok and _post_ass >= _pre_ass and _taut_intro == 0 and not _del_tests)
                    _reverted = bool(_post_ast and _post_ast in seen_digests and _post_ast != _pre_ast)
                    _net_prog = bool(_f_changed and _syn_ok and _ast_mut and _ass_ok and not _reverted)
                    entry["last_mtime_ns"] = _st_post.st_mtime_ns
                    entry["last_size_bytes"] = _st_post.st_size
                    entry["last_tautological_asserts"] = _post_taut
                    entry["last_test_funcs"] = list(pre_info.get("cand_test_funcs") or [])
                    tactile_delta = _TactileDelta(
                        git_changed=_f_changed,
                        latency_ms=round((time.perf_counter() - _t_d0) * 1000.0, 3),
                        target_file=target_path_str,
                        pre_sha256=_pre_sha,
                        post_sha256=_disk_sha,
                        file_changed=_f_changed,
                        mechanical_noop=not _f_changed,
                        ast_syntax_valid=_syn_ok,
                        pre_ast_digest=_pre_ast,
                        post_ast_digest=_post_ast,
                        ast_mutated=_ast_mut,
                        pre_topology_digest=_pre_topo,
                        post_topology_digest=_post_topo,
                        topology_mutated=bool(_post_topo != _pre_topo),
                        pre_symbol_count=_pre_sym,
                        post_symbol_count=_post_sym,
                        symbol_delta=_post_sym - _pre_sym,
                        pre_assert_count=_pre_ass,
                        post_assert_count=_post_ass,
                        assert_delta=_post_ass - _pre_ass,
                        tautological_asserts_introduced=_taut_intro,
                        deleted_test_funcs=_del_tests,
                        assertions_preserved=_ass_ok,
                        net_ast_progress=_net_prog,
                    )
            except Exception:
                tactile_delta = None

        if tactile_delta is None:
            tactile_delta = verify_post_edit_tactile_delta(
                target_path_str,
                pre_snapshot=baseline_dict,
                seen_ast_digests=seen_digests,
            )

        if touch_recorded_in_pre:
            if pre_info.get("pre_net_ast_progress") and not tactile_delta.net_ast_progress:
                entry["stagnant_touches"] = int(entry.get("stagnant_touches", 0)) + 1
        else:
            if tactile_delta.net_ast_progress:
                entry["stagnant_touches"] = 0
                entry["read_streak"] = 0
                entry["same_topology_edits"] = 0
            else:
                entry["stagnant_touches"] = int(entry.get("stagnant_touches", 0)) + 1
                entry["same_topology_edits"] = int(entry.get("same_topology_edits", 0)) + 1

        if tactile_delta.pre_ast_digest and tactile_delta.pre_ast_digest not in seen_digests:
            seen_digests.append(tactile_delta.pre_ast_digest)
        if (
            tactile_delta.ast_syntax_valid
            and tactile_delta.post_ast_digest
            and tactile_delta.post_ast_digest not in seen_digests
        ):
            seen_digests.append(tactile_delta.post_ast_digest)

        entry["last_sha256"] = tactile_delta.post_sha256
        entry["last_ast_digest"] = tactile_delta.post_ast_digest
        entry["last_topology_digest"] = tactile_delta.post_topology_digest
        entry["last_symbol_count"] = tactile_delta.post_symbol_count
        entry["last_assert_count"] = tactile_delta.post_assert_count
        entry["seen_ast_digests"] = seen_digests[-30:]

        churn_count = max(
            int(pre_info.get("retry_churn_count", 0)) if touch_recorded_in_pre else 0,
            int(entry.get("stagnant_touches", 0)),
            int(entry.get("read_streak", 0)),
            int(entry.get("same_topology_edits", 0)),
        )
        churn_active = bool(churn_count >= 3)
        entry["retry_churn_count"] = churn_count
        entry["retry_churn_active"] = churn_active

        churn_map[norm_key] = entry
        c_state["tactile_churn"] = churn_map
        state.pop(conv_key, None)
        state[conv_key] = c_state
        _save_streak_state_dict(streak_file, state)
        return tactile_delta, churn_active, churn_count

    elif t_low in read_low_set and target_path_str:
        if not touch_recorded_in_pre:
            pre_res = _update_tactile_churn_on_pre(
                conv_id=conv_id,
                tool_name=tool_name,
                target_path_str=target_path_str,
                audit_log_path=audit_log_path,
            )
            return None, bool(pre_res["retry_churn_active"]), int(pre_res["retry_churn_count"])
        churn_cnt = max(
            int(pre_info.get("retry_churn_count", 0)),
            int(entry.get("retry_churn_count", 0)),
        )
        return None, bool(churn_cnt >= 3), churn_cnt

    return None, bool(pre_info.get("retry_churn_active", False)), int(pre_info.get("retry_churn_count", 0))


def compute_read_window_sha256(
    file_path: str | Path,
    *,
    raw_bytes: bytes | None = None,
    start_line: int | None = None,
    end_line: int | None = None,
) -> tuple[str, str]:
    """Return `(file_sha256, window_sha256)` for a file and optional 1-indexed `[start_line, end_line]` slice."""
    data = raw_bytes
    if data is None:
        try:
            data = Path(file_path).read_bytes()
        except OSError:
            return "", ""
    file_digest = hashlib.sha256(data).hexdigest()
    if start_line is not None and end_line is not None and start_line >= 1 and end_line >= start_line:
        lines = data.splitlines()
        if start_line == 1 and end_line >= len(lines):
            return file_digest, file_digest
        window_bytes = b"\n".join(lines[start_line - 1 : end_line])
        return file_digest, hashlib.sha256(window_bytes).hexdigest()
    return file_digest, file_digest


def build_read_diff_receipt(
    prev_text: str,
    curr_text: str,
    *,
    file_name: str,
    prev_step: int,
    curr_step: int,
    max_diff_lines: int = 80,
) -> dict[str, Any] | None:
    """Build a compact unified diff + shifted line-number receipt between two file snapshots."""
    if prev_text == curr_text:
        return None
    prev_lines = prev_text.splitlines()
    curr_lines = curr_text.splitlines()
    diff_lines = list(
        difflib.unified_diff(
            prev_lines,
            curr_lines,
            fromfile=f"{file_name}@step{prev_step}",
            tofile=f"{file_name}@step{curr_step}",
            n=2,
            lineterm="",
        )
    )
    if not diff_lines or len(diff_lines) > max_diff_lines:
        return None
    diff_text = "\n".join(diff_lines)
    if len(diff_text) >= int(0.70 * max(1, len(curr_text))):
        return None

    shifts: list[str] = []
    for ln in diff_lines:
        if ln.startswith("@@ "):
            # Format: @@ -a,b +c,d @@
            parts = ln.split("@@")[1].strip().split()
            if len(parts) >= 2:
                try:
                    old_cnt = int(parts[0].split(",")[1]) if "," in parts[0] else 1
                    new_start = int(parts[1][1:].split(",")[0])
                    new_cnt = int(parts[1].split(",")[1]) if "," in parts[1] else 1
                    delta = new_cnt - old_cnt
                    if delta != 0:
                        shifts.append(f"L{new_start}:{delta:+d}")
                except (ValueError, IndexError):
                    pass
    net_delta = len(curr_lines) - len(prev_lines)
    shift_summary = f"net {net_delta:+d}L" + (f" ({', '.join(shifts[:4])})" if shifts else "")
    return {
        "diff_text": diff_text,
        "line_shift": shift_summary,
        "diff_lines": len(diff_lines),
        "prev_step": int(prev_step),
        "curr_step": int(curr_step),
        "prev_tokens_est": max(1, len(curr_text) // 4),
        "diff_tokens_est": max(1, len(diff_text) // 4),
    }
