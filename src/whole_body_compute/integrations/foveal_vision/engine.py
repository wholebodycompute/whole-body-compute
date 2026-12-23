# ruff: noqa: BLE001
"""FovealVisionEngine assembly, composite actuation orchestration, and snapshot capture."""

from __future__ import annotations

import time
from typing import Any

from .actuate_chain import FovealChainMixin
from .actuate_input import FovealInputMixin
from .actuate_pointer import FovealPointerMixin
from .actuate_secondary import FovealSecondaryPointerMixin
from .blindfold import FovealBlindfoldMixin, build_mock_foveal_snapshot
from .capture import FovealCaptureMixin
from .daemon import try_socket_foveal_capture
from .models import (
    _FOVEAL_DAEMON_LOCAL,
    FovealWindowSnapshot,
    SpatialMotorCache,
    _facade_attr,
    logger,
)
from .telemetry import FovealTelemetryMixin, _record_foveal_shield_telemetry


class FovealVisionEngine(
    FovealBlindfoldMixin,
    FovealTelemetryMixin,
    FovealCaptureMixin,
    FovealPointerMixin,
    FovealSecondaryPointerMixin,
    FovealInputMixin,
    FovealChainMixin,
):
    """
    Sub-5ms Zero-GPU PyObjC `ApplicationServices` Accessibility DOM crawler.
    Unlocks Electron & Chromium accessibility trees (AXManualAccessibility & AXEnhancedUserInterface).
    """

    @classmethod
    def _auto_escalate_failed_ax_click(
        cls,
        *,
        click_action: dict[str, Any] | None,
        tactile_delta: dict[str, Any],
        snapshot: FovealWindowSnapshot | None,
        post_snap: FovealWindowSnapshot | None,
        actions_taken: list[dict[str, Any]],
        target_pid: int | None,
        target_app: str | None,
        target_win: str | None,
        allow_focus_steal: bool,
        no_cursor: bool,
    ) -> tuple[FovealWindowSnapshot | None, dict[str, Any]]:
        """Escalate unverified AXPress clicks to Quartz CGEvent only when zero-cursor guard allows."""
        if not (
            click_action
            and click_action.get("method") == "AXPress"
            and click_action.get("status") == "success"
            and not tactile_delta["verified"]
        ):
            return post_snap, tactile_delta

        matched_el = None
        if snapshot and snapshot.interactive_elements and click_action.get("element_id"):
            matched_el = next(
                (e for e in snapshot.interactive_elements if e.id == click_action.get("element_id")),
                None,
            )
        can_cursor, esc_guard = cls._can_use_global_cursor(
            snapshot=snapshot,
            element=matched_el,
            pid=target_pid,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )
        if can_cursor:
            cx, cy = click_action.get("center", [0.0, 0.0])
            if (cx, cy) != (0.0, 0.0) and (cx != 0 or cy != 0):
                esc_res = cls.click_xy(
                    cx,
                    cy,
                    pid=target_pid,
                    snapshot=snapshot,
                    allow_focus_steal=allow_focus_steal,
                    no_cursor=no_cursor,
                )
                click_action["escalated_to_cgevent"] = esc_res.get("status") == "success"
                if esc_res.get("status") == "success":
                    click_action["summary"] += f" -> Escalated to Quartz CGEvent ({cx}, {cy})"
                actions_taken.append(esc_res)
                time.sleep(0.06)
                post_snap = cls.capture_snapshot(
                    pid=target_pid,
                    app_name=target_app,
                    window_title_query=target_win,
                    max_elements=max(60, len(snapshot.interactive_elements) + 30)
                    if snapshot and snapshot.interactive_elements
                    else None,
                    filter_query=snapshot.filter_query if snapshot else None,
                    record_telemetry=False,
                )
                tactile_delta = cls.compute_tactile_delta(snapshot, post_snap)
            return post_snap, tactile_delta

        time.sleep(0.10)
        if target_pid or target_app or target_win or snapshot:
            post_snap = cls.capture_snapshot(
                pid=target_pid,
                app_name=target_app,
                window_title_query=target_win,
                max_elements=max(60, len(snapshot.interactive_elements) + 30)
                if snapshot and snapshot.interactive_elements
                else None,
                filter_query=snapshot.filter_query if snapshot else None,
                record_telemetry=False,
            )
            tactile_delta = cls.compute_tactile_delta(snapshot, post_snap)
        click_action["escalated_to_cgevent"] = False
        click_action["escalation_blocked_zero_cursor"] = True
        click_action["hid_guard"] = esc_guard
        return post_snap, tactile_delta

    @classmethod
    def actuate(
        cls,
        click: str | None = None,
        click_label: str | None = None,
        role: str | None = None,
        click_xy: str | None = None,
        hover: str | None = None,
        right_click: str | None = None,
        double_click: str | None = None,
        attach: str | None = None,
        chain: str | list[str | dict[str, Any]] | None = None,
        type_text: str | None = None,
        type_into: tuple[str, str] | None = None,
        paste_text: str | None = None,
        submit: bool = False,
        scroll: str | None = None,
        scroll_amount: int | None = None,
        scroll_target: str | None = None,
        scroll_modal: bool = False,
        hotkey: str | None = None,
        menu: str | None = None,
        snapshot: FovealWindowSnapshot | None = None,
        app_name: str | None = None,
        pid: int | None = None,
        window_title: str | None = None,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> dict[str, Any]:
        """Execute composite actuation sequence with closed-loop proprioception (tactile_delta)."""
        actions_taken: list[dict[str, Any]] = []
        target_pid = snapshot.pid if snapshot and snapshot.pid else pid
        target_app = snapshot.app_name if snapshot and snapshot.app_name else app_name
        target_win = window_title or (snapshot.window_title if snapshot and snapshot.window_title else None)

        sec_act = cls._check_actuation_security_gate(
            "actuate",
            app_name=target_app,
            window_title=target_win,
            snapshot=snapshot,
            forbid_secure_field=bool((type_text or paste_text) and not click),
            pid=target_pid,
        )
        if sec_act is not None:
            return {
                "status": "error",
                "security_blocked": True,
                "actions": [sec_act],
                "error": sec_act["error"],
                "summary": sec_act["summary"],
                "tactile_delta": {"verified": False, "security_blocked": True},
                "post_snapshot": None,
            }
        is_bg_tab = bool(
            window_title and cls._is_background_chromium_tab(snapshot=snapshot, app_name=target_app, window_title=window_title)
        )

        cursor_kwargs: dict[str, Any] = {}
        if allow_focus_steal:
            cursor_kwargs["allow_focus_steal"] = True
        if no_cursor:
            cursor_kwargs["no_cursor"] = True
        steal_kw: dict[str, Any] = {"allow_focus_steal": True} if allow_focus_steal else {}

        if hover:
            actions_taken.append(
                cls.hover(
                    hover,
                    snapshot=snapshot,
                    app_name=target_app,
                    pid=target_pid,
                    window_title=target_win,
                    **cursor_kwargs,
                )
            )

        if click_xy:
            parts = [p.strip() for p in click_xy.split(",")]
            if len(parts) == 2:
                try:
                    x, y = float(parts[0]), float(parts[1])
                    actions_taken.append(
                        cls.click_xy(
                            x,
                            y,
                            pid=target_pid,
                            snapshot=snapshot,
                            allow_focus_steal=allow_focus_steal,
                            no_cursor=no_cursor,
                        )
                    )
                except Exception as e:
                    actions_taken.append({"status": "error", "action": "click_xy", "error": str(e)})

        click_action = None
        defer_click_to_cdp_attach = bool(
            attach
            and cls._resolve_chromium_app_name(target_app)
            and (click or click_label)
            and not type_text
            and not paste_text
            and not type_into
        )
        if click_label and not defer_click_to_cdp_attach:
            fresh_snap = snapshot
            if fresh_snap is None and (target_pid or target_app or target_win):
                fresh_snap = cls.capture_snapshot(
                    pid=target_pid,
                    app_name=target_app,
                    window_title_query=target_win,
                    max_elements=250,
                    record_telemetry=False,
                    _skip_socket=True,
                )
            resolved_el = cls._resolve_element_by_label_role(
                click_label,
                fresh_snap,
                role=role,
                allow_id=False,
                prefer_web_area=True,
            )
            click_action = cls.click_element(
                resolved_el if resolved_el is not None else click_label,
                snapshot=fresh_snap,
                app_name=target_app,
                window_title=window_title if is_bg_tab else target_win,
                role=role,
                **cursor_kwargs,
            )
            actions_taken.append(click_action)
        elif click and not defer_click_to_cdp_attach:
            if is_bg_tab:
                click_action = cls.click_element(
                    click,
                    snapshot=snapshot,
                    app_name=target_app,
                    window_title=window_title,
                    role=role,
                    **cursor_kwargs,
                )
            else:
                click_action = cls.click_element(click, snapshot=snapshot, role=role, **cursor_kwargs)
            actions_taken.append(click_action)

        if right_click:
            actions_taken.append(
                cls.right_click(
                    right_click,
                    snapshot=snapshot,
                    app_name=target_app,
                    pid=target_pid,
                    window_title=target_win,
                    **cursor_kwargs,
                )
            )

        if double_click:
            actions_taken.append(
                cls.double_click(
                    double_click,
                    snapshot=snapshot,
                    app_name=target_app,
                    pid=target_pid,
                    window_title=target_win,
                    **cursor_kwargs,
                )
            )

        if attach:
            if not defer_click_to_cdp_attach and (click or click_xy):
                time.sleep(0.12)
            actions_taken.append(
                cls.attach_file(
                    file_path=attach,
                    trigger_target=(click_label or click) if defer_click_to_cdp_attach else (None if (click or click_xy) else click),
                    snapshot=snapshot,
                    app_name=target_app,
                    pid=target_pid,
                    window_title=target_win,
                )
            )

        if paste_text is not None:
            actions_taken.append(
                cls.paste_element(
                    paste_text,
                    target=click if not click_xy else None,
                    snapshot=snapshot,
                    submit=False,
                    **steal_kw,
                )
            )

        if type_into is not None and len(type_into) == 2:
            actions_taken.append(
                cls.type_into(
                    str(type_into[0]),
                    str(type_into[1]),
                    snapshot=snapshot,
                    role=role,
                    app_name=target_app,
                    window_title=target_win,
                    **cursor_kwargs,
                )
            )

        if type_text is not None:
            actions_taken.append(
                cls.type_text(type_text, target=click if not click_xy else None, snapshot=snapshot, **cursor_kwargs)
            )

        if hotkey:
            actions_taken.append(cls.dispatch_hotkey(hotkey, pid=target_pid, app_name=target_app, **steal_kw))

        if submit:
            time.sleep(0.04)
            actions_taken.append(cls.send_submit(snapshot=snapshot, **steal_kw))

        if menu:
            actions_taken.append(cls.trigger_menu_item(menu, pid=target_pid, app_name=target_app))

        if scroll or scroll_modal:
            eff_scroll_dir = scroll or "down"
            scroll_kwargs: dict[str, Any] = dict(cursor_kwargs)
            if scroll_amount is not None:
                scroll_kwargs["amount"] = int(scroll_amount)
            if scroll_target is not None:
                scroll_kwargs["scroll_target"] = scroll_target
            if scroll_modal:
                scroll_kwargs["scroll_modal"] = True
            if is_bg_tab:
                actions_taken.append(
                    cls.scroll(
                        eff_scroll_dir,
                        snapshot=snapshot,
                        app_name=target_app,
                        window_title=window_title,
                        **scroll_kwargs,
                    )
                )
            else:
                actions_taken.append(cls.scroll(eff_scroll_dir, snapshot=snapshot, **scroll_kwargs))

        if chain:
            actions_taken.append(
                cls.execute_chain(
                    chain,
                    snapshot=snapshot,
                    app_name=target_app,
                    pid=target_pid,
                    window_title=target_win,
                    **cursor_kwargs,
                )
            )

        time.sleep(0.06)
        post_snap = None
        if target_pid or target_app or target_win or snapshot:
            post_snap = cls.capture_snapshot(
                pid=target_pid,
                app_name=target_app,
                window_title_query=target_win,
                max_elements=max(60, len(snapshot.interactive_elements) + 30)
                if snapshot and snapshot.interactive_elements
                else None,
                filter_query=snapshot.filter_query if snapshot else None,
                record_telemetry=False,
            )

        tactile_delta = cls.compute_tactile_delta(snapshot, post_snap)
        post_snap, tactile_delta = cls._auto_escalate_failed_ax_click(
            click_action=click_action,
            tactile_delta=tactile_delta,
            snapshot=snapshot,
            post_snap=post_snap,
            actions_taken=actions_taken,
            target_pid=target_pid,
            target_app=target_app,
            target_win=target_win,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )

        motor_cache = _facade_attr("SpatialMotorCache", SpatialMotorCache)
        if click and click_action:
            cx, cy = click_action.get("center", [0.0, 0.0])
            if tactile_delta["verified"] and (cx, cy) != (0.0, 0.0) and target_app and snapshot:
                motor_cache.set(target_app, snapshot.window_bbox, str(click), (cx, cy), click_action.get("role", ""))
            elif not tactile_delta["verified"] and target_app and snapshot:
                motor_cache.invalidate(target_app, snapshot.window_bbox, str(click))

        if snapshot:
            snapshot.tactile_delta = tactile_delta
        if post_snap:
            post_snap.tactile_delta = tactile_delta

        summary_str = (
            " -> ".join([a.get("summary", a.get("status", "done")) for a in actions_taken])
            if actions_taken
            else "no action"
        )
        return {
            "status": "success" if all(a.get("status") == "success" for a in actions_taken) else "partial",
            "actions": actions_taken,
            "summary": summary_str,
            "tactile_delta": tactile_delta,
            "post_snapshot": post_snap.to_dict() if post_snap else None,
        }

    # Backward compatibility alias
    execute_actuation = actuate

    @classmethod
    def capture_snapshot(
        cls,
        pid: int | None = None,
        app_name: str | None = None,
        window_title_query: str | None = None,
        max_elements: int | None = None,
        max_depth: int = 40,
        capture_screen: bool = False,
        filter_query: str | None = None,
        click: str | None = None,
        click_label: str | None = None,
        role: str | None = None,
        click_xy: str | None = None,
        hover: str | None = None,
        right_click: str | None = None,
        double_click: str | None = None,
        attach: str | None = None,
        chain: str | list[str | dict[str, Any]] | None = None,
        include_floating: bool = False,
        include_status_bar: bool = False,
        type_text: str | None = None,
        type_into: tuple[str, str] | None = None,
        paste_text: str | None = None,
        scroll: str | None = None,
        scroll_amount: int | None = None,
        scroll_target: str | None = None,
        scroll_modal: bool = False,
        hotkey: str | None = None,
        menu: str | None = None,
        submit: bool = False,
        wait_reply: float | None = None,
        read_last: bool = False,
        record_telemetry: bool = True,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
        _skip_socket: bool = False,
    ) -> FovealWindowSnapshot:
        """Capture structured accessibility DOM of target application/window in <15ms and optionally actuate."""
        t0 = time.perf_counter()

        if max_elements is None:
            if read_last or wait_reply or paste_text or type_text or type_into or chain or attach:
                max_elements = 250
            elif click or click_label or click_xy or hover or right_click or double_click or scroll_target or scroll_modal:
                max_elements = 150
            elif app_name or pid or window_title_query or filter_query or include_floating or include_status_bar:
                max_elements = 40
            else:
                max_elements = 10
        elif (read_last or wait_reply or paste_text or type_text or chain or attach) and max_elements < 250:
            max_elements = 250

        mock_snap = build_mock_foveal_snapshot(
            max_elements=max_elements,
            filter_query=filter_query,
            click=click,
            click_xy=click_xy,
            type_text=type_text,
            paste_text=paste_text,
            scroll=scroll,
            hotkey=hotkey,
            menu=menu,
            submit=submit,
            wait_reply=wait_reply,
            read_last=read_last,
        )
        if mock_snap is not None:
            return mock_snap

        try:
            if not _skip_socket and not getattr(_FOVEAL_DAEMON_LOCAL, "in_daemon", False):
                sock_snap = try_socket_foveal_capture(
                    cls,
                    pid=pid,
                    app_name=app_name,
                    window_title_query=window_title_query,
                    max_elements=max_elements,
                    filter_query=filter_query,
                    click=click,
                    click_label=click_label,
                    role=role,
                    click_xy=click_xy,
                    hover=hover,
                    right_click=right_click,
                    double_click=double_click,
                    attach=attach,
                    chain=chain,
                    include_floating=include_floating,
                    include_status_bar=include_status_bar,
                    type_text=type_text,
                    type_into=type_into,
                    paste_text=paste_text,
                    scroll=scroll,
                    scroll_amount=scroll_amount,
                    scroll_target=scroll_target,
                    scroll_modal=scroll_modal,
                    hotkey=hotkey,
                    menu=menu,
                    submit=submit,
                    wait_reply=wait_reply,
                    read_last=read_last,
                    allow_focus_steal=allow_focus_steal,
                    no_cursor=no_cursor,
                    record_telemetry=record_telemetry,
                    t0=t0,
                )
                if sock_snap is not None:
                    return sock_snap

            has_actuation_req = bool(
                click or click_xy or hover or right_click or double_click or attach or chain
                or type_text or paste_text or scroll or scroll_modal or hotkey or menu or submit
            )
            snap, is_early = cls._capture_ax_dom(
                pid=pid,
                app_name=app_name,
                window_title_query=window_title_query,
                max_elements=max_elements,
                max_depth=max_depth,
                capture_screen=capture_screen,
                filter_query=filter_query,
                include_floating=include_floating,
                include_status_bar=include_status_bar,
                has_actuation_req=has_actuation_req,
                record_telemetry=record_telemetry,
                t0=t0,
            )
            assert snap is not None
            if is_early:
                return snap

            if (
                click or click_label or click_xy or hover or right_click or double_click or attach
                or chain or type_text or type_into or paste_text or scroll or scroll_modal or hotkey
                or menu or submit
            ):
                snap.actuation = cls.actuate(
                    click=click,
                    click_label=click_label,
                    role=role,
                    click_xy=click_xy,
                    hover=hover,
                    right_click=right_click,
                    double_click=double_click,
                    attach=attach,
                    chain=chain,
                    type_text=type_text,
                    type_into=type_into,
                    paste_text=paste_text,
                    scroll=scroll,
                    scroll_amount=scroll_amount,
                    scroll_target=scroll_target,
                    scroll_modal=scroll_modal,
                    hotkey=hotkey,
                    menu=menu,
                    submit=submit,
                    snapshot=snap,
                    app_name=snap.app_name,
                    pid=snap.pid,
                    window_title=window_title_query or snap.window_title,
                    allow_focus_steal=allow_focus_steal,
                    no_cursor=no_cursor,
                )
                snap.tactile_delta = snap.actuation.get("tactile_delta")
                snap.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            if wait_reply is not None:
                reply_res = cls.wait_for_reply(
                    app_name=snap.app_name,
                    pid=snap.pid,
                    window_title=snap.window_title,
                    timeout_sec=float(wait_reply),
                    pre_snapshot=snap if snap.actuation else None,
                )
                snap.reply_settled = reply_res.get("settled")
                snap.wait_reply_ms = reply_res.get("elapsed_ms")
                snap.last_messages = reply_res.get("new_messages")
                snap.last_message = reply_res.get("last_message")
            elif read_last:
                snap.last_messages = cls.extract_text_blocks(snap)
                snap.last_message = snap.last_messages[-1] if snap.last_messages else ""

            if record_telemetry:
                rec_fn = _facade_attr("_record_foveal_shield_telemetry", _record_foveal_shield_telemetry)
                rec_fn(snap)
            return snap
        except Exception as exc:
            logger.debug("Foveal vision capture failed: %s", exc)
            return FovealWindowSnapshot(
                app_name=app_name or "Unknown",
                bundle_id="",
                pid=pid or 0,
                window_title="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    @classmethod
    def capture_frontmost_window_dom(cls, max_elements: int = 30) -> str:
        """Capture the frontmost macOS window Accessibility DOM as a formatted context block."""
        snap = cls.capture_snapshot(max_elements=max_elements)
        rec_fn = _facade_attr("_record_foveal_shield_telemetry", _record_foveal_shield_telemetry)
        rec_fn(snap)
        return snap.to_context_block(max_elements=max_elements)


def capture_foveal_snapshot(
    pid: int | None = None,
    max_elements: int | None = None,
    app_name: str | None = None,
    window_title_query: str | None = None,
    filter_query: str | None = None,
    click: str | None = None,
    click_xy: str | None = None,
    hover: str | None = None,
    right_click: str | None = None,
    double_click: str | None = None,
    attach: str | None = None,
    chain: str | list[str | dict[str, Any]] | None = None,
    include_floating: bool = False,
    include_status_bar: bool = False,
    type_text: str | None = None,
    paste_text: str | None = None,
    scroll: str | None = None,
    scroll_modal: bool = False,
    hotkey: str | None = None,
    menu: str | None = None,
    submit: bool = False,
    wait_reply: float | None = None,
    read_last: bool = False,
    record_telemetry: bool = True,
    allow_focus_steal: bool = False,
    no_cursor: bool = False,
) -> FovealWindowSnapshot:
    """Helper entrypoint to capture window accessibility DOM and optionally actuate."""
    engine_cls = _facade_attr("FovealVisionEngine", FovealVisionEngine)
    snap = engine_cls.capture_snapshot(
        pid=pid,
        app_name=app_name,
        window_title_query=window_title_query,
        max_elements=max_elements,
        filter_query=filter_query,
        click=click,
        click_xy=click_xy,
        hover=hover,
        right_click=right_click,
        double_click=double_click,
        attach=attach,
        chain=chain,
        include_floating=include_floating,
        include_status_bar=include_status_bar,
        type_text=type_text,
        paste_text=paste_text,
        scroll=scroll,
        scroll_modal=scroll_modal,
        hotkey=hotkey,
        menu=menu,
        submit=submit,
        wait_reply=wait_reply,
        read_last=read_last,
        record_telemetry=record_telemetry,
        allow_focus_steal=allow_focus_steal,
        no_cursor=no_cursor,
    )
    if record_telemetry:
        rec_fn = _facade_attr("_record_foveal_shield_telemetry", _record_foveal_shield_telemetry)
        rec_fn(snap)
    return snap
