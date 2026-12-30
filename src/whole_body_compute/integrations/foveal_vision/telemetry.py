# ruff: noqa: BLE001, S110
"""Tactile proprioception delta, text extraction, reply settling, and Shield telemetry."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

from whole_body_compute.core.env import wbc_bool_env

from .models import IGNORE_TEXT_SUBROLES, FovealWindowSnapshot, _facade_attr


def lookup_empty_dom_cache(
    cls: type,
    *,
    app_pid: int,
    resolved_app_name: str,
    bundle_id: str,
    window_title_query: str | None,
    filter_query: str | None,
    include_floating: bool,
    include_status_bar: bool,
    has_actuation_req: bool,
    record_telemetry: bool,
    t0: float,
) -> FovealWindowSnapshot | None:
    """Return cached empty-DOM snapshot within 5s TTL if eligible."""
    empty_cache = getattr(cls, "_EMPTY_DOM_TTL_CACHE", None)
    if empty_cache is None:
        empty_cache = {}
        cls._EMPTY_DOM_TTL_CACHE = empty_cache
    empty_key = (
        int(app_pid),
        str(window_title_query or ""),
        str(filter_query or ""),
        bool(include_floating),
        bool(include_status_bar),
    )
    cached_empty = empty_cache.get(empty_key)
    if (
        not has_actuation_req
        and cached_empty is not None
        and (time.monotonic() - cached_empty[0]) < 5.0
        and not wbc_bool_env("WBC_DISABLE_EMPTY_DOM_CACHE")
    ):
        snap_cached = FovealWindowSnapshot(
            app_name=resolved_app_name,
            bundle_id=bundle_id,
            pid=app_pid,
            window_title=cached_empty[1],
            window_bbox=cached_empty[2],
            focused_element=None,
            interactive_elements=[],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            headless_route=cached_empty[3],
            filter_query=filter_query,
        )
        if record_telemetry:
            rec_fn = _facade_attr("_record_foveal_shield_telemetry", _record_foveal_shield_telemetry)
            rec_fn(snap_cached)
        return snap_cached
    return None


def update_empty_dom_cache(
    cls: type,
    *,
    app_pid: int,
    window_title_query: str | None,
    filter_query: str | None,
    include_floating: bool,
    include_status_bar: bool,
    is_empty: bool,
    window_title: str,
    window_bbox: tuple[float, float, float, float],
    headless_route: str,
) -> None:
    """Record or clear the 5s negative-result TTL cache entry for an inspected window."""
    empty_cache = getattr(cls, "_EMPTY_DOM_TTL_CACHE", None)
    if empty_cache is None:
        empty_cache = {}
        cls._EMPTY_DOM_TTL_CACHE = empty_cache
    empty_key = (
        int(app_pid),
        str(window_title_query or ""),
        str(filter_query or ""),
        bool(include_floating),
        bool(include_status_bar),
    )
    if is_empty:
        empty_cache[empty_key] = (time.monotonic(), window_title, window_bbox, headless_route)
        if len(empty_cache) > 128:
            empty_cache.pop(next(iter(empty_cache)), None)
    elif empty_key in empty_cache:
        empty_cache.pop(empty_key, None)


def resolve_screen_bridge_frame(capture_screen: bool) -> tuple[str | None, str | None]:
    """Query Screen Bridge for an active visual frame anchor when capture_screen=True."""
    if not capture_screen:
        return None, None
    try:
        from whole_body_compute.integrations.screen_bridge import get_screen_bridge

        capsule = get_screen_bridge().get_latest_frame(fresh=False, max_age_s=2.0)
        if capsule and not capsule.redacted_reason and capsule.image_path:
            return capsule.image_path, capsule.latest_path
    except Exception:
        pass
    return None, None


def check_non_gui_cli_skip(
    *,
    app_pid: int,
    resolved_app_name: str,
    bundle_id: str,
    include_status_bar: bool,
    record_telemetry: bool,
    t0: float,
) -> FovealWindowSnapshot | None:
    """Fast-skip prohibited/headless CLI processes (activationPolicy == 2) without GUI windows."""
    try:
        from AppKit import NSRunningApplication

        run_app = NSRunningApplication.runningApplicationWithProcessIdentifier_(int(app_pid))
        if run_app is not None and int(run_app.activationPolicy()) == 2 and not include_status_bar:
            snap_cli = FovealWindowSnapshot(
                app_name=resolved_app_name,
                bundle_id=bundle_id,
                pid=app_pid,
                window_title="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                headless_route="SKIPPED: Non-GUI background/CLI process (NSApplicationActivationPolicyProhibited).",
            )
            if record_telemetry:
                rec_fn = _facade_attr("_record_foveal_shield_telemetry", _record_foveal_shield_telemetry)
                rec_fn(snap_cli)
            return snap_cli
    except Exception:
        pass
    return None


_LAST_EYES_POLL: dict[int, tuple[float, tuple[Any, ...]]] = {}


def estimate_eyes_dom_tokens(elem_count: int) -> tuple[int, int, int]:
    """Estimate (raw, compressed, saved) tokens for a non-empty Eyes Foveal DOM snapshot.

    Caps compressed tokens so dense windows (74+ elements) do not invert to 0 savings
    against the screenshot counterfactual.
    """
    n = max(0, int(elem_count))
    if n == 0:
        return 0, 0, 0
    raw_tok = min(2600, max(1200, n * 30))
    comp_tok = min(1200, max(25, n * 12))
    return raw_tok, comp_tok, max(0, raw_tok - comp_tok)


def estimate_hands_ax_tokens(n_acts: int, elem_count: int = 0) -> tuple[int, int, int]:
    """Shared (raw, compressed, saved) token estimator for all `hands_ax_act` emitters."""
    acts = max(1, int(n_acts))
    raw_tok = min(3200, 1600 + 350 * (acts - 1))
    comp_tok = min(1200, max(25, int(elem_count) * 12)) if int(elem_count) > 0 else 35
    return raw_tok, comp_tok, max(0, raw_tok - comp_tok)


def _record_foveal_shield_telemetry(snap: FovealWindowSnapshot) -> None:
    """Record Organ 07 (The Eyes) Foveal DOM compression and Organ 09 (The Hands) actuation in ShieldTelemetryLedger."""
    if getattr(snap, "_shield_recorded", False):
        return
    try:
        snap._shield_recorded = True
        from whole_body_compute.shield import record_shield_event

        elems = snap.interactive_elements or []
        sec_cnt = sum(1 for e in elems if getattr(e, "is_secure", False)) + (
            1 if snap.window_title == "[BLOCKED_SECURE_VAULT]" else 0
        )
        has_actuation = bool(
            snap.actuation and isinstance(snap.actuation, dict) and snap.actuation.get("actions")
        )
        if has_actuation:
            ev_type = "hands_ax_act"
            ev_target = f"{snap.app_name or 'Window'}:actuate"
            act_dict = snap.actuation if isinstance(snap.actuation, dict) else {}
            act_status = str(act_dict.get("status") or "").strip().lower()
            act_actions = act_dict.get("actions") or []
            act_failed = (
                act_status in ("failed", "error", "blocked")
                or bool(act_dict.get("error"))
                or (
                    isinstance(act_actions, list)
                    and len(act_actions) > 0
                    and all(
                        isinstance(a, dict) and str(a.get("status") or "").lower() in ("failed", "error")
                        for a in act_actions
                    )
                )
            )
            if act_failed:
                ev_raw_tok = 0
                ev_comp_tok = 0
                ev_success = False
                record_shield_event(
                    event_type=ev_type,
                    target=ev_target,
                    raw_tokens_est=0,
                    compressed_tokens_est=0,
                    tokens_saved=0,
                    secrets_blocked=sec_cnt,
                    latency_ms=float(snap.latency_ms or 0.0),
                    action_mode="ax_actuate_failed",
                )
            else:
                n_acts = max(1, len(act_actions)) if isinstance(act_actions, list) else 1
                ev_raw_tok, ev_comp_tok, ev_saved_tok = estimate_hands_ax_tokens(n_acts, len(elems))
                ev_success = True
                record_shield_event(
                    event_type=ev_type,
                    target=ev_target,
                    raw_tokens_est=ev_raw_tok,
                    compressed_tokens_est=ev_comp_tok,
                    tokens_saved=ev_saved_tok,
                    secrets_blocked=sec_cnt,
                    latency_ms=float(snap.latency_ms or 0.0),
                    action_mode="ax_actuate",
                )
        elif len(elems) == 0 and sec_cnt == 0:
            # Empty/failed headless or Electron AX poll: 0 counterfactual savings, honest latency recorded
            ev_type = "eyes_foveal_dom"
            ev_target = f"foveal:{snap.app_name or 'Window'}"
            ev_raw_tok = 0
            ev_comp_tok = 0
            ev_success = False
            record_shield_event(
                event_type=ev_type,
                target=ev_target,
                raw_tokens_est=0,
                compressed_tokens_est=0,
                tokens_saved=0,
                secrets_blocked=0,
                latency_ms=float(snap.latency_ms or 0.0),
                action_mode="empty_dom",
            )
        else:
            ev_type = "eyes_foveal_dom"
            ev_target = f"foveal:{snap.app_name or 'Window'}"
            now_mono = time.monotonic()
            sig = (
                str(snap.app_name or ""),
                str(snap.window_title or ""),
                len(elems),
                tuple(str(getattr(e, "label", "") or "") for e in elems[:8]),
            )
            prev_poll = _LAST_EYES_POLL.get(int(snap.pid or 0))
            _LAST_EYES_POLL[int(snap.pid or 0)] = (now_mono, sig)
            if prev_poll is not None and (now_mono - prev_poll[0]) < 3.0 and prev_poll[1] == sig:
                ev_raw_tok = 0
                ev_comp_tok = 0
                ev_success = False
                record_shield_event(
                    event_type=ev_type,
                    target=ev_target,
                    raw_tokens_est=0,
                    compressed_tokens_est=0,
                    tokens_saved=0,
                    secrets_blocked=sec_cnt,
                    latency_ms=float(snap.latency_ms or 0.0),
                    action_mode="unchanged_poll",
                )
            else:
                ev_raw_tok, ev_comp_tok, _ev_saved_tok = estimate_eyes_dom_tokens(len(elems))
                ev_success = True
                record_shield_event(
                    event_type=ev_type,
                    target=ev_target,
                    raw_tokens_est=ev_raw_tok,
                    compressed_tokens_est=ev_comp_tok,
                    tokens_saved=max(0, ev_raw_tok - ev_comp_tok),
                    secrets_blocked=sec_cnt,
                    latency_ms=float(snap.latency_ms or 0.0),
                    action_mode="foveal_dom",
                )
        try:
            from whole_body_compute.local.reflex_gate import (
                record_foveal_hands_chain_observation,
            )

            record_foveal_hands_chain_observation(
                event_type=ev_type,
                target=ev_target,
                raw_tokens_est=ev_raw_tok,
                compressed_tokens_est=ev_comp_tok,
                latency_ms=float(snap.latency_ms or 0.0),
                success=ev_success,
            )
        except Exception:
            pass
    except Exception:
        pass


class FovealTelemetryMixin:
    """DOM diffing, tactile proprioception delta, text extraction, and reply settling."""

    @classmethod
    def _compute_dom_signature(cls, snap: FovealWindowSnapshot | None) -> dict[str, Any]:
        """Compute structured DOM signature for tactile proprioception diffing."""
        if not snap:
            return {
                "window_title": "",
                "focused_key": None,
                "elements": [],
                "element_map": {},
                "labels": set(),
                "values": {},
            }

        focused_key = None
        if snap.focused_element:
            fe = snap.focused_element
            focused_key = (fe.role, fe.label, fe.value, fe.enabled, fe.focused)

        elem_tuples = []
        elem_map = {}
        labels = set()
        values = {}
        for el in snap.interactive_elements:
            lbl = el.label or el.title or ""
            if lbl:
                labels.add(lbl)
            key = (el.role, el.label, el.value, el.enabled, el.focused)
            elem_tuples.append(key)
            el_id = el.id or lbl or f"{el.role}:{el.center}"
            elem_map[el_id] = key
            if el.value:
                values[lbl or el_id] = el.value

        return {
            "window_title": snap.window_title,
            "focused_key": focused_key,
            "elements": elem_tuples,
            "element_map": elem_map,
            "labels": labels,
            "values": values,
        }

    @classmethod
    def compute_tactile_delta(
        cls,
        pre_snapshot: FovealWindowSnapshot | None,
        post_snapshot: FovealWindowSnapshot | None,
    ) -> dict[str, Any]:
        """Compute tactile proprioception delta between pre-action and post-action snapshots."""
        pre_sig = cls._compute_dom_signature(pre_snapshot)
        post_sig = cls._compute_dom_signature(post_snapshot)

        pre_labels = pre_sig["labels"]
        post_labels = post_sig["labels"]

        added_labels = [lbl for lbl in post_labels if lbl not in pre_labels][:5]
        removed_labels = [lbl for lbl in pre_labels if lbl not in post_labels][:5]

        pre_counts = Counter(pre_sig["elements"])
        post_counts = Counter(post_sig["elements"])
        elements_added_count = sum((post_counts - pre_counts).values())
        elements_removed_count = sum((pre_counts - post_counts).values())

        value_changed = False
        pre_values = pre_sig["values"]
        post_values = post_sig["values"]
        for k, v in post_values.items():
            if k in pre_values and pre_values[k] != v:
                value_changed = True
                break
        if not value_changed and len(post_values) != len(pre_values):
            value_changed = True

        focus_changed = pre_sig["focused_key"] != post_sig["focused_key"]
        window_title_changed = pre_sig["window_title"] != post_sig["window_title"]

        verified = bool(
            elements_added_count > 0
            or elements_removed_count > 0
            or value_changed
            or focus_changed
            or window_title_changed
        )

        post_count = len(post_snapshot.interactive_elements) if post_snapshot else 0

        return {
            "verified": verified,
            "elements_added_count": elements_added_count,
            "elements_removed_count": elements_removed_count,
            "added_labels": added_labels,
            "removed_labels": removed_labels,
            "value_changed": value_changed,
            "focus_changed": focus_changed,
            "window_title_changed": window_title_changed,
            "post_element_count": post_count,
        }

    @classmethod
    def _capture_post_snapshot_and_delta(
        cls,
        baseline_snap: FovealWindowSnapshot | None,
        *,
        target_pid: int | None = None,
        target_app: str | None = None,
        target_win: str | None = None,
        preserve_window_scope: bool = False,
        default_if_no_baseline: dict[str, Any] | None = None,
    ) -> tuple[FovealWindowSnapshot | None, dict[str, Any]]:
        """Capture post-action snapshot and compute tactile_delta with zero side effects."""
        post_snap = None
        if target_pid or target_app or target_win or baseline_snap:
            try:
                cap_kwargs: dict[str, Any] = {
                    "pid": target_pid,
                    "app_name": target_app,
                    "window_title_query": target_win,
                    "record_telemetry": False,
                }
                if preserve_window_scope and baseline_snap is not None:
                    cap_kwargs["max_elements"] = (
                        max(60, len(baseline_snap.interactive_elements) + 30)
                        if baseline_snap.interactive_elements
                        else None
                    )
                    cap_kwargs["filter_query"] = baseline_snap.filter_query
                post_snap = cls.capture_snapshot(**cap_kwargs)  # type: ignore[attr-defined]
            except Exception:
                pass

        if baseline_snap is not None:
            tactile_delta = cls.compute_tactile_delta(baseline_snap, post_snap)
        elif default_if_no_baseline is not None:
            tactile_delta = default_if_no_baseline
        else:
            tactile_delta = cls.compute_tactile_delta(None, post_snap)
        return post_snap, tactile_delta

    @classmethod
    def extract_text_blocks(cls, snapshot: FovealWindowSnapshot | None) -> list[str]:
        """Extract meaningful text blocks from window snapshot (ignoring UI buttons/controls)."""
        if not snapshot or not snapshot.interactive_elements:
            return []

        win_x = snapshot.window_bbox[0] if snapshot.window_bbox else 0.0
        sidebar_cutoff_x = win_x + 250.0
        button_roles = {
            "AXButton", "AXPopUpButton", "AXMenuButton", "AXRadioButton", "AXMenuItem", "AXCheckBox"
        }

        blocks: list[str] = []
        for el in snapshot.interactive_elements:
            if el.subrole in IGNORE_TEXT_SUBROLES or el.role in button_roles:
                continue
            if snapshot.window_bbox and snapshot.window_bbox[2] > 500 and el.center[0] < sidebar_cutoff_x:
                continue

            cand = (el.value or el.label or el.title or el.description or "").strip()
            if not cand or len(cand) < 2:
                continue
            if cand.startswith(("AXEmpty", "AXApplicationStatus")) or cand in (
                "AXEmptyGroup", "AXApplicationStatus", "AXLandmarkMain", "Notifications", "AXHostingView"
            ):
                continue
            if not blocks or blocks[-1] != cand:
                blocks.append(cand)

        if not blocks:
            for el in snapshot.interactive_elements:
                if el.subrole in IGNORE_TEXT_SUBROLES:
                    continue
                cand = (el.value or el.label or el.title or el.description or "").strip()
                if not cand or len(cand) < 2 or cand.startswith("AX"):
                    continue
                if not blocks or blocks[-1] != cand:
                    blocks.append(cand)

        return blocks

    @classmethod
    def wait_for_reply(
        cls,
        app_name: str | None = None,
        pid: int | None = None,
        window_title: str | None = None,
        timeout_sec: float = 15.0,
        poll_interval_sec: float = 0.25,
        pre_snapshot: FovealWindowSnapshot | None = None,
    ) -> dict[str, Any]:
        """Wait for target app response stream to settle (identical for 2 consecutive polls)."""
        t0 = time.perf_counter()

        if wbc_bool_env("WBC_MOCK_FOVEAL"):
            mock_snap = cls.capture_snapshot(  # type: ignore[attr-defined]
                app_name=app_name,
                pid=pid,
                window_title_query=window_title,
                record_telemetry=False,
            )
            msgs = cls.extract_text_blocks(mock_snap)
            return {
                "settled": True,
                "elapsed_ms": 1.5,
                "new_messages": msgs,
                "last_message": msgs[-1] if msgs else "",
                "snapshot": mock_snap,
            }

        pre_blocks = cls.extract_text_blocks(pre_snapshot) if pre_snapshot else []
        pre_set = set(pre_blocks)

        prev_candidate_last: str | None = None
        consecutive_same_count = 0
        curr_snap: FovealWindowSnapshot | None = None
        curr_blocks: list[str] = []

        while (time.perf_counter() - t0) < timeout_sec:
            time.sleep(poll_interval_sec)
            curr_snap = cls.capture_snapshot(  # type: ignore[attr-defined]
                app_name=app_name,
                pid=pid,
                window_title_query=window_title,
                max_elements=250,
                record_telemetry=False,
            )
            curr_blocks = cls.extract_text_blocks(curr_snap)

            latest = curr_blocks[-1] if curr_blocks else ""
            has_new = (
                len(curr_blocks) > len(pre_blocks)
                or latest not in pre_set
                or (pre_blocks and latest != pre_blocks[-1])
            )

            if has_new and latest:
                if latest == prev_candidate_last:
                    consecutive_same_count += 1
                else:
                    prev_candidate_last = latest
                    consecutive_same_count = 1

                if consecutive_same_count >= 2:
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                    new_msgs = [b for b in curr_blocks if b not in pre_set]
                    if not new_msgs and latest:
                        new_msgs = [latest]
                    return {
                        "settled": True,
                        "elapsed_ms": elapsed,
                        "new_messages": new_msgs,
                        "last_message": latest,
                        "snapshot": curr_snap,
                    }

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        new_msgs = [b for b in curr_blocks if b not in pre_set]
        latest = curr_blocks[-1] if curr_blocks else ""
        if not new_msgs and latest and (not pre_blocks or latest != pre_blocks[-1]):
            new_msgs = [latest]

        return {
            "settled": False,
            "elapsed_ms": elapsed,
            "new_messages": new_msgs,
            "last_message": latest,
            "snapshot": curr_snap,
        }
