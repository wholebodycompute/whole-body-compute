# ruff: noqa: BLE001, S110
"""Secondary pointer actions (`hover`, `right_click`, `double_click`) and nested SPA `scroll`."""

from __future__ import annotations

import time
from typing import Any

from .models import FovealUIElement, FovealWindowSnapshot, logger


class FovealSecondaryPointerMixin:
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

    @classmethod
    def _extract_raw_ax_center(cls, raw_el: Any) -> tuple[float, float] | None:
        """Extract screen (cx, cy) from a raw AXUIElement's AXPosition & AXSize if available."""
        if raw_el is None:
            return None
        try:
            pos = cls._get_ax_attribute(raw_el, "AXPosition")  # type: ignore[attr-defined]
            size = cls._get_ax_attribute(raw_el, "AXSize")  # type: ignore[attr-defined]
            if pos is not None and size is not None:
                px = getattr(pos, "x", None)
                py = getattr(pos, "y", None)
                sw = getattr(size, "width", None)
                sh = getattr(size, "height", None)
                if px is not None and py is not None and sw and sh and float(sw) > 0 and float(sh) > 0:
                    return (float(px) + float(sw) / 2.0, float(py) + float(sh) / 2.0)
        except Exception:
            pass
        return None

    @classmethod
    def _find_modal_scroll_targets(
        cls,
        snapshot: FovealWindowSnapshot | None,
    ) -> list[tuple[Any, str, int, tuple[float, float] | None, bool]]:
        """
        Discover scrollable targets prioritizing `AXScrollArea` / `AXList` / `AXTable` inside
        an open modal (`AXDialog` / `AXSheet` / `AXPopover`), falling back to the deepest
        `AXScrollArea` inside `AXWebArea` and modal container bboxes.
        Each entry is `(raw_ax_element, role, depth, center_xy, in_modal)`.
        """
        if not snapshot or not snapshot.interactive_elements:
            return []
        candidates: list[tuple[int, int, int, int, Any, str, tuple[float, float] | None]] = []
        seen_ids: set[int] = set()

        def _register(
            raw: Any,
            role: str,
            in_modal: int,
            in_web: int,
            depth: int,
            center_xy: tuple[float, float] | None,
        ) -> None:
            if raw is None:
                return
            oid = id(raw)
            if oid in seen_ids:
                return
            seen_ids.add(oid)
            is_scroll_area = 1 if role in ("AXScrollArea", "AXList", "AXTable") else 0
            candidates.append((in_modal, is_scroll_area, in_web, depth, raw, role, center_xy))

        for el in snapshot.interactive_elements:
            if el.raw_element is None:
                continue
            is_sc = el.role in ("AXScrollArea", "AXWebArea", "AXList", "AXTable")
            is_mod = cls._is_inside_modal_dialog(el)  # type: ignore[attr-defined]
            if not (is_sc or is_mod):
                continue
            center_xy: tuple[float, float] | None = None
            if el.bbox and el.bbox[2] > 0 and el.bbox[3] > 0:
                center_xy = (el.bbox[0] + el.bbox[2] / 2.0, el.bbox[1] + el.bbox[3] / 2.0)
            else:
                center_xy = cls._extract_raw_ax_center(el.raw_element)

            depth = 0
            in_web = 1 if el.role == "AXWebArea" else 0
            curr = el.raw_element
            for step in range(1, 20):
                parent = cls._get_ax_attribute(curr, "AXParent")  # type: ignore[attr-defined]
                if parent is None:
                    break
                p_role = cls._get_ax_attribute(parent, "AXRole")  # type: ignore[attr-defined]
                if p_role == "AXWebArea":
                    in_web = 1
                    depth = step
                    break
                curr = parent
            _register(el.raw_element, el.role, 1 if is_mod else 0, in_web, depth, center_xy)

        web_areas = [
            el.raw_element
            for el in snapshot.interactive_elements
            if el.role == "AXWebArea" and el.raw_element is not None
        ]
        for wa in web_areas:
            stack: list[tuple[Any, int, bool]] = [(wa, 0, False)]
            visited = 0
            while stack and visited < 220:
                node, depth, anc_modal = stack.pop()
                visited += 1
                node_modal = anc_modal
                if depth > 0:
                    role_n = str(cls._get_ax_attribute(node, "AXRole") or "")  # type: ignore[attr-defined]
                    subrole_n = str(cls._get_ax_attribute(node, "AXSubrole") or "")  # type: ignore[attr-defined]
                    rdesc_n = str(cls._get_ax_attribute(node, "AXRoleDescription") or "").lower()  # type: ignore[attr-defined]
                    if (
                        role_n in ("AXDialog", "AXSheet", "AXPopover")
                        or subrole_n in ("AXDialog", "AXSystemDialog", "AXApplicationDialog", "AXApplicationAlertDialog", "AXSheet")
                        or "dialog" in rdesc_n
                        or "modal" in rdesc_n
                    ):
                        node_modal = True
                    if role_n in ("AXScrollArea", "AXList", "AXTable") or node_modal:
                        c_xy = cls._extract_raw_ax_center(node)
                        _register(node, role_n, 1 if node_modal else 0, 1, depth, c_xy)
                if depth < 10:
                    children = cls._get_ax_attribute(node, "AXChildren")  # type: ignore[attr-defined]
                    if isinstance(children, (list, tuple)):
                        for ch in children[:25]:
                            stack.append((ch, depth + 1, node_modal))

        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
        return [(raw, role, depth, c_xy, bool(in_modal)) for in_modal, _, _, depth, raw, role, c_xy in candidates]

    @classmethod
    def _find_deepest_web_scroll_areas(
        cls,
        snapshot: FovealWindowSnapshot | None,
    ) -> list[tuple[Any, str, int]]:
        """
        Return scrollable AX elements ranked so the deepest AXScrollArea inside AXWebArea
        is tried BEFORE the outer root AXWebArea (fixes nested overflow-y: auto SPA containers).
        Each entry is (raw_ax_element, role, depth).
        """
        if not snapshot or not snapshot.interactive_elements:
            return []
        candidates: list[tuple[int, int, int, Any, str]] = []
        seen_ids: set[int] = set()

        def _register(raw: Any, role: str, in_web: int, depth: int) -> None:
            if raw is None:
                return
            oid = id(raw)
            if oid in seen_ids:
                return
            seen_ids.add(oid)
            is_inner = 1 if role != "AXWebArea" else 0
            candidates.append((in_web, is_inner, depth, raw, role))

        for el in snapshot.interactive_elements:
            if el.role in ("AXScrollArea", "AXWebArea", "AXList", "AXTable") and el.raw_element is not None:
                depth = 0
                in_web = 1 if el.role == "AXWebArea" else 0
                curr = el.raw_element
                for step in range(1, 20):
                    parent = cls._get_ax_attribute(curr, "AXParent")  # type: ignore[attr-defined]
                    if parent is None:
                        break
                    p_role = cls._get_ax_attribute(parent, "AXRole")  # type: ignore[attr-defined]
                    if p_role == "AXWebArea":
                        in_web = 1
                        depth = step
                        break
                    curr = parent
                _register(el.raw_element, el.role, in_web, depth)

        web_areas = [
            el.raw_element
            for el in snapshot.interactive_elements
            if el.role == "AXWebArea" and el.raw_element is not None
        ]
        for wa in web_areas:
            stack: list[tuple[Any, int]] = [(wa, 0)]
            visited = 0
            while stack and visited < 180:
                node, depth = stack.pop()
                visited += 1
                if depth > 0:
                    role_n = cls._get_ax_attribute(node, "AXRole")  # type: ignore[attr-defined]
                    if role_n in ("AXScrollArea", "AXList", "AXTable"):
                        _register(node, role_n, 1, depth)
                if depth < 8:
                    children = cls._get_ax_attribute(node, "AXChildren")  # type: ignore[attr-defined]
                    if isinstance(children, (list, tuple)):
                        for ch in children[:25]:
                            stack.append((ch, depth + 1))

        candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [(raw, role, depth) for _, _, depth, raw, role in candidates]

    @classmethod
    def scroll(
        cls,
        direction: str = "down",
        amount: int = 5,
        target_center: tuple[float, float] | None = None,
        scroll_target: str | None = None,
        scroll_modal: bool = False,
        snapshot: FovealWindowSnapshot | None = None,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
        app_name: str | None = None,
        window_title: str | None = None,
    ) -> dict[str, Any]:
        """
        Scroll target window/view up/down/top/bottom via deepest nested AXScrollArea inside AXWebArea,
        background Chrome DOM, PID keycodes, or Quartz CGEvent scroll wheel at target/viewport center.
        """
        sec_err = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "scroll",
            app_name=app_name,
            window_title=window_title,
            snapshot=snapshot,
        )
        if sec_err is not None:
            return sec_err
        d = direction.lower().strip()
        eff_amount = max(1, int(amount)) if amount is not None else 5
        ax_action_ok = False
        ax_scroll_role: str | None = None
        bg_dom_ok = False
        pid_key_ok = False
        quartz_ok = False
        ax_scroll_act = "AXScrollDownByPage" if d in ("down", "bottom") else "AXScrollUpByPage"

        if cls._is_background_chromium_tab(snapshot=snapshot, app_name=app_name, window_title=window_title):  # type: ignore[attr-defined]
            dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                "scroll",
                snapshot=snapshot,
                app_name=app_name,
                window_title=window_title,
                direction=d,
                amount=eff_amount,
                scroll_modal=scroll_modal,
            )
            if dom_res.get("ok"):
                return {
                    "status": "success",
                    "action": "scroll",
                    "direction": d,
                    "amount": eff_amount,
                    "scroll_modal": bool(scroll_modal),
                    "ax_scroll": False,
                    "bg_dom_scroll": True,
                    "quartz_scroll": False,
                    "cursor_moved": False,
                    "summary": f"Scrolled {d}{' (modal)' if scroll_modal else ''} in background {dom_res.get('browser', 'Chromium')} tab ({window_title})",
                }
            return {
                "status": "error",
                "action": "scroll",
                "direction": d,
                "amount": eff_amount,
                "cursor_moved": False,
                "error": f"Background tab scroll failed: {dom_res.get('reason', 'unknown')}{dom_res.get('hint', '')}",
                "summary": f"Failed scrolling background tab '{window_title}'",
            }

        resolved_scroll_elem: FovealUIElement | None = None
        if scroll_target and snapshot:
            resolved_scroll_elem = cls._resolve_element_by_label_role(  # type: ignore[attr-defined]
                scroll_target,
                snapshot,
                allow_id=True,
                prefer_web_area=True,
            )
            if resolved_scroll_elem and resolved_scroll_elem.bbox:
                bx, by, bw, bh = resolved_scroll_elem.bbox
                if bw > 0 and bh > 0 and target_center is None:
                    target_center = (bx + bw / 2.0, by + bh / 2.0)

        modal_center_fallback: tuple[float, float] | None = None
        modal_target_role: str | None = None

        if snapshot:
            if resolved_scroll_elem and resolved_scroll_elem.raw_element is not None:
                try:
                    import ApplicationServices as AS

                    curr = resolved_scroll_elem.raw_element
                    for _ in range(16):
                        if curr is None:
                            break
                        role_c = cls._get_ax_attribute(curr, "AXRole")  # type: ignore[attr-defined]
                        if role_c in ("AXScrollArea", "AXList", "AXTable", "AXWebArea") and AS.AXUIElementPerformAction(curr, ax_scroll_act) == 0:
                            ax_action_ok = True
                            ax_scroll_role = role_c
                            break
                        curr = cls._get_ax_attribute(curr, "AXParent")  # type: ignore[attr-defined]
                except Exception:
                    pass

            if not ax_action_ok and scroll_modal:
                try:
                    import ApplicationServices as AS

                    for raw_sc, sc_role, _depth, c_xy, in_mod in cls._find_modal_scroll_targets(snapshot):
                        if modal_center_fallback is None and c_xy is not None:
                            modal_center_fallback = c_xy
                            modal_target_role = sc_role
                        if sc_role in ("AXScrollArea", "AXList", "AXTable", "AXWebArea"):
                            try:
                                if AS.AXUIElementPerformAction(raw_sc, ax_scroll_act) == 0:
                                    ax_action_ok = True
                                    ax_scroll_role = f"{sc_role}{':modal' if in_mod else ''}"
                                    break
                            except Exception:
                                pass
                except Exception:
                    pass

            if not ax_action_ok:
                try:
                    import ApplicationServices as AS

                    for raw_sc, sc_role, _depth in cls._find_deepest_web_scroll_areas(snapshot):
                        try:
                            if AS.AXUIElementPerformAction(raw_sc, ax_scroll_act) == 0:
                                ax_action_ok = True
                                ax_scroll_role = sc_role
                                break
                        except Exception:
                            pass
                except Exception:
                    pass

            if not ax_action_ok:
                try:
                    import ApplicationServices as AS

                    seed_el = next((e.raw_element for e in snapshot.interactive_elements if e.raw_element is not None), None)
                    curr = seed_el
                    for _ in range(12):
                        if curr is None:
                            break
                        role_c = cls._get_ax_attribute(curr, "AXRole")  # type: ignore[attr-defined]
                        if role_c in ("AXScrollArea", "AXWebArea", "AXList", "AXTable") and AS.AXUIElementPerformAction(curr, ax_scroll_act) == 0:
                            ax_action_ok = True
                            ax_scroll_role = role_c
                            break
                        curr = cls._get_ax_attribute(curr, "AXParent")  # type: ignore[attr-defined]
                except Exception:
                    pass

        if ax_action_ok:
            return {
                "status": "success",
                "action": "scroll",
                "direction": d,
                "amount": eff_amount,
                "scroll_target": scroll_target,
                "scroll_modal": bool(scroll_modal),
                "ax_scroll": True,
                "ax_scroll_role": ax_scroll_role,
                "quartz_scroll": False,
                "cursor_moved": False,
                "summary": f"Scrolled {d}{' (modal)' if scroll_modal else ''} via background AXScroll ({ax_scroll_role or 'AXScrollArea'}, 0 cursor impact)",
            }

        target_pid = snapshot.pid if snapshot and snapshot.pid else None
        can_cursor, guard = cls._can_use_global_cursor(  # type: ignore[attr-defined]
            snapshot=snapshot,
            pid=target_pid,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )
        if not can_cursor:
            dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                "scroll",
                snapshot=snapshot,
                direction=d,
                amount=eff_amount,
                scroll_modal=scroll_modal,
            )
            bg_dom_ok = bool(dom_res.get("ok"))
            if not bg_dom_ok and target_pid and int(target_pid) > 0:
                try:
                    import Quartz

                    kcode = 119 if d == "bottom" else (115 if d == "top" else (121 if d == "down" else 116))
                    ev_down = Quartz.CGEventCreateKeyboardEvent(None, kcode, True)
                    ev_up = Quartz.CGEventCreateKeyboardEvent(None, kcode, False)
                    mode = cls._post_key_event(ev_down, pid=target_pid, allow_focus_steal=allow_focus_steal)  # type: ignore[attr-defined]
                    time.sleep(0.02)
                    cls._post_key_event(ev_up, pid=target_pid, allow_focus_steal=allow_focus_steal)  # type: ignore[attr-defined]
                    pid_key_ok = mode == "CGEventPostToPid"
                except Exception:
                    pass
            ok_bg = bg_dom_ok or pid_key_ok
            return {
                "status": "success" if ok_bg else "error",
                "action": "scroll",
                "direction": d,
                "amount": eff_amount,
                "scroll_target": scroll_target,
                "ax_scroll": False,
                "bg_dom_scroll": bg_dom_ok,
                "pid_key_scroll": pid_key_ok,
                "quartz_scroll": False,
                "cursor_moved": False,
                "hid_guard": guard,
                "summary": (
                    f"Scrolled {d} in background ({'ChromeDOM' if bg_dom_ok else 'CGEventPostToPid'})"
                    if ok_bg
                    else f"Blocked global HID scroll ({d}) to protect active cursor window"
                ),
            }

        scroll_point: tuple[float, float] | None = target_center
        if scroll_point is None and modal_center_fallback is not None:
            scroll_point = modal_center_fallback
        if scroll_point is None and snapshot:
            # Prefer deepest AXScrollArea (or modal dialog) bbox before falling back to outer AXWebArea
            scroll_area_el = next(
                (
                    e
                    for e in reversed(snapshot.interactive_elements)
                    if e.role == "AXScrollArea" and e.bbox and e.bbox[2] > 0 and e.bbox[3] > 0
                ),
                None,
            )
            if scroll_area_el is not None:
                sx, sy, sw, sh = scroll_area_el.bbox
                scroll_point = (sx + sw / 2.0, sy + sh / 2.0)
                if modal_target_role is None:
                    modal_target_role = "AXScrollArea"
            else:
                web_area = next(
                    (e for e in snapshot.interactive_elements if e.role == "AXWebArea" and e.bbox and e.bbox[2] > 0 and e.bbox[3] > 0),
                    None,
                )
                if web_area:
                    wx, wy, ww, wh = web_area.bbox
                    scroll_point = (wx + ww / 2.0, wy + wh / 2.0)
                elif snapshot.window_bbox and snapshot.window_bbox[2] > 0 and snapshot.window_bbox[3] > 0:
                    wx, wy, ww, wh = snapshot.window_bbox
                    scroll_point = (wx + ww / 2.0, wy + wh / 2.0)

        try:
            import Quartz

            delta_y = -eff_amount if d in ("down", "bottom") else eff_amount
            if d == "bottom":
                delta_y = -eff_amount * 4
            elif d == "top":
                delta_y = eff_amount * 4

            if scroll_point is not None:
                try:
                    mv = Quartz.CGEventCreateMouseEvent(
                        None,
                        Quartz.kCGEventMouseMoved,
                        scroll_point,
                        Quartz.kCGMouseButtonLeft,
                    )
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, mv)
                    time.sleep(0.01)
                except Exception:
                    pass
            ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, int(delta_y))
            if scroll_point is not None:
                try:
                    Quartz.CGEventSetLocation(ev, scroll_point)
                except Exception:
                    pass
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            quartz_ok = True
        except Exception as exc:
            logger.debug("Quartz scroll wheel failed: %s", exc)

        return {
            "status": "success" if (ax_action_ok or quartz_ok) else "partial",
            "action": "scroll",
            "direction": d,
            "amount": eff_amount,
            "scroll_target": scroll_target,
            "scroll_modal": bool(scroll_modal),
            "modal_scroll_target": modal_target_role,
            "scroll_point": list(scroll_point) if scroll_point else None,
            "ax_scroll": ax_action_ok,
            "quartz_scroll": quartz_ok,
            "summary": f"Scrolled {d}{' (modal)' if scroll_modal else ''} (amount={eff_amount}, AX: {ax_action_ok}, Quartz: {quartz_ok})",
        }
