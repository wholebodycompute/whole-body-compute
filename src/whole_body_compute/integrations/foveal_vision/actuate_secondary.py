# ruff: noqa: BLE001, S110
"""Secondary pointer actions (`hover`, `right_click`, `double_click`) and nested SPA `scroll`."""

from __future__ import annotations

import time
from typing import Any

from .actuate_scroll import FovealScrollMixin
from .models import FovealWindowSnapshot


class FovealSecondaryPointerMixin(FovealScrollMixin):
    """Hover, context-menu right-click, double-click, and deep AXScrollArea / DOM / Quartz scrolling."""

    @classmethod
    def _pointer_secondary_action(
        cls,
        action_name: str,
        target: str,
        *,
        snapshot: FovealWindowSnapshot | None,
        app_name: str | None,
        pid: int | None,
        window_title: str | None,
        settle_ms: int,
        allow_focus_steal: bool,
        no_cursor: bool,
    ) -> dict[str, Any]:
        """Shared zero-cursor-safe implementation for `hover`, `right_click`, and `double_click`."""
        is_hover = action_name == "hover"
        is_double = action_name == "double_click"
        if is_hover:
            dom_op = "hover"
            bg_dom_method = "ChromeBackgroundDOM_hover"
            blocked_method = "hover_blocked_focus_steal"
            verb_past = "Hovered over"
            verb_lower = "hover"
        elif is_double:
            dom_op = "dblclick"
            bg_dom_method = "ChromeBackgroundDOM_dblclick"
            blocked_method = "double_click_blocked_focus_steal"
            verb_past = "Double-clicked"
            verb_lower = "double-click"
        else:
            dom_op = "contextmenu"
            bg_dom_method = "ChromeBackgroundDOM_contextmenu"
            blocked_method = "right_click_blocked_focus_steal"
            verb_past = "Right-clicked"
            verb_lower = "right-click"

        target_pid = snapshot.pid if snapshot and snapshot.pid else pid
        target_app = snapshot.app_name if snapshot and snapshot.app_name else app_name
        target_win = window_title or (snapshot.window_title if snapshot and snapshot.window_title else None)

        sec_err = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            action_name,
            app_name=target_app,
            window_title=target_win,
            snapshot=snapshot,
            pid=target_pid,
        )
        if sec_err is not None:
            return sec_err

        current_snap = snapshot
        if current_snap is None and (target_pid or target_app or target_win):
            try:
                current_snap = cls.capture_snapshot(  # type: ignore[attr-defined]
                    pid=target_pid,
                    app_name=target_app,
                    window_title_query=target_win,
                    record_telemetry=False,
                )
            except Exception:
                pass

        if cls._is_background_chromium_tab(snapshot=current_snap, app_name=target_app, window_title=window_title):  # type: ignore[attr-defined]
            dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                dom_op,
                snapshot=current_snap,
                app_name=target_app,
                window_title=window_title,
                label_override=str(target).strip(),
            )
            if dom_res.get("ok"):
                return {
                    "status": "success",
                    "action": action_name,
                    "method": bg_dom_method,
                    "cursor_moved": False,
                    "target": str(target),
                    "element_id": None,
                    "role": "DOMElement",
                    "label": str(target).strip(),
                    "coordinates": [0.0, 0.0],
                    "summary": f"{verb_past} '{target}' in background {dom_res.get('browser', 'Chromium')} tab ({window_title})",
                    "tactile_delta": {"verified": True, "delta_count": 0},
                    "post_snapshot": None,
                }

        cx, cy, elem = cls._resolve_target_coordinates(target, snapshot=current_snap)  # type: ignore[attr-defined]
        if cx is None or cy is None:
            if cls._resolve_chromium_app_name(target_app):  # type: ignore[attr-defined]
                dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                    dom_op,
                    snapshot=current_snap,
                    app_name=target_app,
                    window_title=target_win,
                    label_override=str(target).strip(),
                )
                if dom_res.get("ok"):
                    return {
                        "status": "success",
                        "action": action_name,
                        "method": bg_dom_method,
                        "cursor_moved": False,
                        "target": str(target),
                        "element_id": None,
                        "role": "DOMElement",
                        "label": str(target).strip(),
                        "coordinates": [0.0, 0.0],
                        "summary": f"{verb_past} '{target}' via background {dom_res.get('browser', 'Chromium')} DOM",
                        "tactile_delta": {"verified": True, "delta_count": 0},
                        "post_snapshot": None,
                    }
            return {
                "status": "error",
                "action": action_name,
                "target": str(target),
                "error": f"Target '{target}' coordinates could not be resolved",
                "summary": f"Target '{target}' not found for {verb_lower}",
            }

        can_cursor, guard = cls._can_use_global_cursor(  # type: ignore[attr-defined]
            snapshot=current_snap,
            element=elem,
            pid=target_pid,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )
        method_used = (
            "CGEvent_mouse_moved"
            if is_hover
            else ("CGEvent_double_click" if is_double else "CGEvent_right_click")
        )
        if not can_cursor:
            if is_hover:
                ax_ok = False
                if elem is not None and elem.raw_element is not None:
                    try:
                        import ApplicationServices as AS

                        if AS.AXUIElementSetAttributeValue(elem.raw_element, "AXFocused", True) == 0:
                            ax_ok = True
                    except Exception:
                        pass
                dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                    "hover",
                    element=elem,
                    snapshot=current_snap,
                    app_name=target_app,
                    window_title=target_win,
                    label_override=None if elem else str(target),
                )
                dom_ok = bool(dom_res.get("ok"))
                dom_hint = dom_res.get("hint", "")
                method_used = bg_dom_method if dom_ok else "AXFocused_hover"
            elif is_double:
                ax_ok = False
                dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                    "dblclick",
                    element=elem,
                    snapshot=current_snap,
                    app_name=target_app,
                    window_title=target_win,
                    label_override=None if elem else str(target),
                )
                dom_ok = bool(dom_res.get("ok"))
                dom_hint = dom_res.get("hint", "")
                method_used = bg_dom_method
            else:
                ax_ok = False
                if elem is not None and elem.raw_element is not None:
                    try:
                        import ApplicationServices as AS

                        if AS.AXUIElementPerformAction(elem.raw_element, "AXShowMenu") == 0:
                            ax_ok = True
                    except Exception:
                        pass
                dom_ok = False
                dom_hint = ""
                if not ax_ok:
                    dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                        "contextmenu",
                        element=elem,
                        snapshot=current_snap,
                        app_name=target_app,
                        window_title=target_win,
                        label_override=None if elem else str(target),
                    )
                    dom_ok = bool(dom_res.get("ok"))
                    dom_hint = dom_res.get("hint", "")
                method_used = "AXShowMenu" if ax_ok else bg_dom_method

            if not ax_ok and not dom_ok:
                return {
                    "status": "error",
                    "action": action_name,
                    "method": blocked_method,
                    "target": str(target),
                    "coordinates": [float(cx), float(cy)],
                    "cursor_moved": False,
                    "hid_guard": guard,
                    "error": f"Blocked cursor-hijacking {verb_lower} at ({cx:.1f}, {cy:.1f}) while backgrounded{dom_hint}",
                    "summary": f"Blocked focus-stealing {verb_lower} at ({cx:.1f}, {cy:.1f})",
                }
            time.sleep(settle_ms / 1000.0)
        else:
            try:
                import Quartz
                from Quartz import CGPoint

                pt = CGPoint(float(cx), float(cy))
                if is_hover:
                    move_event = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, pt, 0)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, move_event)
                    time.sleep(settle_ms / 1000.0)
                elif is_double:
                    for click_state in (1, 2):
                        down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, pt, Quartz.kCGMouseButtonLeft)
                        up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, pt, Quartz.kCGMouseButtonLeft)
                        Quartz.CGEventSetIntegerValueField(down, Quartz.kCGMouseEventClickState, click_state)
                        Quartz.CGEventSetIntegerValueField(up, Quartz.kCGMouseEventClickState, click_state)
                        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
                        time.sleep(0.02)
                        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
                        if click_state == 1:
                            time.sleep(0.04)
                    time.sleep(settle_ms / 1000.0)
                else:
                    down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventRightMouseDown, pt, Quartz.kCGMouseButtonRight)
                    up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventRightMouseUp, pt, Quartz.kCGMouseButtonRight)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
                    time.sleep(0.02)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
                    time.sleep(settle_ms / 1000.0)
            except Exception as exc:
                return {
                    "status": "error",
                    "action": action_name,
                    "target": str(target),
                    "coordinates": [float(cx), float(cy)],
                    "error": str(exc),
                    "summary": f"Failed {verb_lower} at ({cx}, {cy}): {exc}",
                }

        post_snap, tactile_delta = cls._capture_post_snapshot_and_delta(  # type: ignore[attr-defined]
            current_snap,
            target_pid=target_pid,
            target_app=target_app,
            target_win=target_win,
            preserve_window_scope=True,
            default_if_no_baseline={"verified": True, "delta_count": 0},
        )
        return {
            "status": "success",
            "action": action_name,
            "method": method_used,
            "cursor_moved": bool(can_cursor),
            "target": str(target),
            "element_id": elem.id if elem else None,
            "role": elem.role if elem else None,
            "label": elem.label if elem else None,
            "coordinates": [float(cx), float(cy)],
            "summary": f"{verb_past} [{elem.id or 'xy' if elem else 'xy'}] '{elem.label if elem else target}' at ({cx:.1f}, {cy:.1f}) ({method_used})",
            "tactile_delta": tactile_delta,
            "post_snapshot": post_snap.to_dict() if post_snap else None,
        }

    @classmethod
    def hover(
        cls,
        target: str,
        snapshot: FovealWindowSnapshot | None = None,
        app_name: str | None = None,
        pid: int | None = None,
        window_title: str | None = None,
        settle_ms: int = 80,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> dict[str, Any]:
        """Hover over element ID ('e1') or coordinates 'x,y' to reveal context controls and React toolbars."""
        return cls._pointer_secondary_action(
            "hover",
            target,
            snapshot=snapshot,
            app_name=app_name,
            pid=pid,
            window_title=window_title,
            settle_ms=settle_ms,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )

    @classmethod
    def right_click(
        cls,
        target: str,
        snapshot: FovealWindowSnapshot | None = None,
        app_name: str | None = None,
        pid: int | None = None,
        window_title: str | None = None,
        settle_ms: int = 80,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> dict[str, Any]:
        """Right-click element ID ('e1') or coordinates 'x,y' to open context menu."""
        return cls._pointer_secondary_action(
            "right_click",
            target,
            snapshot=snapshot,
            app_name=app_name,
            pid=pid,
            window_title=window_title,
            settle_ms=settle_ms,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )

    @classmethod
    def double_click(
        cls,
        target: str,
        snapshot: FovealWindowSnapshot | None = None,
        app_name: str | None = None,
        pid: int | None = None,
        window_title: str | None = None,
        settle_ms: int = 80,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> dict[str, Any]:
        """Double-click element ID ('e1'), label, or coordinates 'x,y' (e.g. Figma cards, Finder items)."""
        return cls._pointer_secondary_action(
            "double_click",
            target,
            snapshot=snapshot,
            app_name=app_name,
            pid=pid,
            window_title=window_title,
            settle_ms=settle_ms,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )
