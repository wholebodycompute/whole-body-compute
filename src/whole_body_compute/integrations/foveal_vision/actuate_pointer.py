# ruff: noqa: BLE001, S110
"""Primary pointer clicks, element resolution, and AXMenuBar menu triggering."""

from __future__ import annotations

import time
from typing import Any

from .models import FovealUIElement, FovealWindowSnapshot


class FovealPointerMixin:
    """Element resolution, coordinate clicking, AXPress clicks, and menu triggering."""

    @classmethod
    def _find_element_at_point(
        cls,
        x: float,
        y: float,
        snapshot: FovealWindowSnapshot | None,
        tolerance_px: float = 14.0,
    ) -> FovealUIElement | None:
        """Resolve the most specific interactive AX element containing screen point (x, y)."""
        if not snapshot or not snapshot.interactive_elements:
            return None
        best_el: FovealUIElement | None = None
        best_area = float("inf")
        for el in snapshot.interactive_elements:
            bx, by, bw, bh = el.bbox
            if (
                bw > 0
                and bh > 0
                and (bx - tolerance_px) <= x <= (bx + bw + tolerance_px)
                and (by - tolerance_px) <= y <= (by + bh + tolerance_px)
            ):
                area = bw * bh
                if area < best_area:
                    best_area = area
                    best_el = el
        return best_el

    @classmethod
    def _role_matches(cls, el_role: str | None, target_role: str | None) -> bool:
        """Case-insensitive AXRole matcher (accepts 'AXButton' or 'button')."""
        if not target_role:
            return True
        if not el_role:
            return False
        er = el_role.strip().lower()
        tr = target_role.strip().lower()
        return er == tr or er == f"ax{tr}" or (tr.startswith("ax") and er == tr)

    @classmethod
    def _resolve_element_by_label_role(
        cls,
        target: str,
        snapshot: FovealWindowSnapshot | None,
        role: str | None = None,
        allow_id: bool = True,
        prefer_web_area: bool = False,
    ) -> FovealUIElement | None:
        """Resolve an element fresh from snapshot by exact ID (if allowed) or label/title/description + optional role."""
        if not snapshot or not snapshot.interactive_elements:
            return None
        t_str = str(target).strip()
        t_lower = t_str.lower()
        candidates = [
            el for el in snapshot.interactive_elements if cls._role_matches(el.role, role)
        ]
        if not candidates:
            return None

        if allow_id and not role:
            for el in candidates:
                if el.id and el.id.lower() == t_lower:
                    return el

        def _rank_key(el: FovealUIElement) -> tuple[int, int, int]:
            in_web = 0 if (not prefer_web_area or cls._is_inside_web_area(el, snapshot)) else 1  # type: ignore[attr-defined]
            lbl = (el.label or "").strip().lower()
            ttl = (el.title or "").strip().lower()
            desc = (el.description or "").strip().lower()
            val = str(el.value or "").strip().lower()
            if lbl == t_lower or ttl == t_lower:
                return (in_web, 0, len(lbl or ttl))
            if t_lower in lbl or t_lower in ttl:
                return (in_web, 1, len(lbl or ttl))
            if t_lower in desc or t_lower in val:
                return (in_web, 2, len(desc or val))
            if t_lower in (el.role or "").lower():
                return (in_web, 3, len(el.role or ""))
            return (in_web, 99, 9999)

        best: FovealUIElement | None = None
        best_score = (99, 99, 9999)
        for el in candidates:
            score = _rank_key(el)
            if score[1] < 99 and score < best_score:
                best = el
                best_score = score
        return best

    @classmethod
    def _resolve_target_coordinates(
        cls,
        target: Any,
        snapshot: FovealWindowSnapshot | None = None,
    ) -> tuple[float | None, float | None, FovealUIElement | None]:
        """Resolves target element ID ('e1'), coordinate string ('x,y'), or label to (cx, cy, element)."""
        if isinstance(target, FovealUIElement):
            cx, cy = target.center
            if cx == 0.0 and cy == 0.0 and target.bbox != (0.0, 0.0, 0.0, 0.0):
                cx = round(target.bbox[0] + target.bbox[2] / 2.0, 1)
                cy = round(target.bbox[1] + target.bbox[3] / 2.0, 1)
            return cx, cy, target

        t_str = str(target or "").strip()
        if "," in t_str:
            parts = [p.strip() for p in t_str.split(",")]
            if len(parts) == 2:
                try:
                    return float(parts[0]), float(parts[1]), None
                except ValueError:
                    pass

        if snapshot and snapshot.interactive_elements:
            t_lower = t_str.lower()
            for el in snapshot.interactive_elements:
                if el.id and el.id.lower() == t_lower:
                    cx, cy = el.center
                    if cx == 0.0 and cy == 0.0 and el.bbox != (0.0, 0.0, 0.0, 0.0):
                        cx = round(el.bbox[0] + el.bbox[2] / 2.0, 1)
                        cy = round(el.bbox[1] + el.bbox[3] / 2.0, 1)
                    return cx, cy, el
            for el in snapshot.interactive_elements:
                cand = f"{el.label} {el.value or ''} {el.description} {el.role}".lower()
                if t_lower in cand:
                    cx, cy = el.center
                    if cx == 0.0 and cy == 0.0 and el.bbox != (0.0, 0.0, 0.0, 0.0):
                        cx = round(el.bbox[0] + el.bbox[2] / 2.0, 1)
                        cy = round(el.bbox[1] + el.bbox[3] / 2.0, 1)
                    return cx, cy, el
        return None, None, None

    @classmethod
    def click_xy(
        cls,
        x: float,
        y: float,
        pid: int | None = None,
        snapshot: FovealWindowSnapshot | None = None,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> dict[str, Any]:
        """
        Performs a coordinate click at (x, y).
        When targeting a background app or `no_cursor=True`, automatically reroutes (x, y)
        to zero-cursor AXPress / ChromeBackgroundDOM instead of hijacking kCGHIDEventTap.
        """
        sec_err = cls._check_actuation_security_gate("click_xy", snapshot=snapshot, pid=pid)  # type: ignore[attr-defined]
        if sec_err is not None:
            return sec_err
        can_cursor, guard = cls._can_use_global_cursor(  # type: ignore[attr-defined]
            snapshot=snapshot,
            pid=pid,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )
        if not can_cursor:
            hit_el = cls._find_element_at_point(float(x), float(y), snapshot)
            if hit_el is not None:
                ax_res = cls.click_element(
                    hit_el,
                    snapshot=snapshot,
                    allow_focus_steal=allow_focus_steal,
                    no_cursor=True,
                )
                if ax_res.get("status") == "success":
                    ax_res["coordinates"] = [float(x), float(y)]
                    ax_res["rerouted_from_xy"] = True
                    ax_res["cursor_moved"] = False
                    return ax_res

            dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                "click_point",
                snapshot=snapshot,
                screen_xy=(float(x), float(y)),
            )
            if dom_res.get("ok"):
                return {
                    "status": "success",
                    "method": "ChromeBackgroundDOM_xy",
                    "coordinates": [float(x), float(y)],
                    "cursor_moved": False,
                    "summary": f"Clicked ({x:.1f}, {y:.1f}) in background Chrome DOM without moving cursor",
                }

            return {
                "status": "error",
                "method": "CGEvent_xy_blocked_focus_steal",
                "coordinates": [float(x), float(y)],
                "cursor_moved": False,
                "hid_guard": guard,
                "error": f"Blocked cursor-hijacking coordinate click at ({x:.1f}, {y:.1f}) while backgrounded{dom_res.get('hint', '')}",
                "summary": f"Blocked focus-stealing coordinate click at ({x:.1f}, {y:.1f})",
            }

        try:
            import Quartz
            from Quartz import CGPoint

            pt = CGPoint(float(x), float(y))
            down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, pt, Quartz.kCGMouseButtonLeft)
            up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, pt, Quartz.kCGMouseButtonLeft)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
            time.sleep(0.02)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
            return {
                "status": "success",
                "method": "CGEvent_xy",
                "coordinates": [float(x), float(y)],
                "summary": f"Clicked at ({x:.1f}, {y:.1f})",
            }
        except Exception as exc:
            return {
                "status": "error",
                "method": "CGEvent_xy",
                "coordinates": [float(x), float(y)],
                "error": str(exc),
                "summary": f"Failed coordinate click ({x}, {y}): {exc}",
            }

    @classmethod
    def click_element(
        cls,
        target: Any,
        snapshot: FovealWindowSnapshot | None = None,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
        app_name: str | None = None,
        window_title: str | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        """
        Click element by exact ID ('e1') or substring match against title/label/value/role.
        First attempts native AXPress action, then background Chromium DOM click if needed;
        falls back to Quartz CGEvent coordinate click only when safe under _can_use_global_cursor.
        """
        eff_app = app_name or (snapshot.app_name if snapshot else None)
        eff_win = window_title or (snapshot.window_title if snapshot else None)

        sec_err = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "click",
            app_name=eff_app,
            window_title=eff_win,
            snapshot=snapshot,
            element=target if isinstance(target, FovealUIElement) else None,
        )
        if sec_err is not None:
            return sec_err

        if not isinstance(target, FovealUIElement) and cls._is_background_chromium_tab(  # type: ignore[attr-defined]
            snapshot=snapshot, app_name=eff_app, window_title=window_title
        ):
            dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                "click",
                snapshot=snapshot,
                app_name=eff_app,
                window_title=window_title,
                label_override=str(target).strip(),
            )
            if dom_res.get("ok"):
                return {
                    "status": "success",
                    "method": "ChromeBackgroundDOM",
                    "element_id": None,
                    "role": "DOMElement",
                    "label": str(target).strip(),
                    "center": [0.0, 0.0],
                    "cursor_moved": False,
                    "summary": f"Clicked '{target}' in background {dom_res.get('browser', 'Chromium')} tab ({window_title}) via DOM",
                }

        element: FovealUIElement | None = None
        if isinstance(target, FovealUIElement):
            element = target
        elif snapshot and snapshot.interactive_elements:
            element = cls._resolve_element_by_label_role(
                str(target),
                snapshot,
                role=role,
                allow_id=(role is None),
            )

        if element is None:
            if not isinstance(target, FovealUIElement) and cls._resolve_chromium_app_name(eff_app):  # type: ignore[attr-defined]
                dom_res = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                    "click",
                    snapshot=snapshot,
                    app_name=eff_app,
                    window_title=eff_win,
                    label_override=str(target).strip(),
                )
                if dom_res.get("ok"):
                    return {
                        "status": "success",
                        "method": "ChromeBackgroundDOM",
                        "element_id": None,
                        "role": "DOMElement",
                        "label": str(target).strip(),
                        "center": [0.0, 0.0],
                        "cursor_moved": False,
                        "summary": f"Clicked '{target}' via background {dom_res.get('browser', 'Chromium')} DOM",
                    }
            return {
                "status": "error",
                "method": "none",
                "target": str(target),
                "error": f"Element '{target}' not found in snapshot",
                "summary": f"Element '{target}' not found",
            }

        sec_elem = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "click",
            app_name=eff_app,
            window_title=eff_win,
            snapshot=snapshot,
            element=element,
        )
        if sec_elem is not None:
            return sec_elem

        ax_press_ok = False
        err_code: Any = -1
        if element.raw_element is not None:  # type: ignore[union-attr]
            try:
                import ApplicationServices as AS

                try:
                    AS.AXUIElementSetAttributeValue(element.raw_element, "AXFocused", True)  # type: ignore[union-attr]
                except Exception:
                    pass
                err = AS.AXUIElementPerformAction(element.raw_element, "AXPress")  # type: ignore[union-attr]
                if err == 0:
                    ax_press_ok = True
                    err_code = 0
                else:
                    err_code = err
            except Exception as e:
                err_code = str(e)

        if ax_press_ok:
            return {
                "status": "success",
                "method": "AXPress",
                "element_id": element.id,  # type: ignore[union-attr]
                "role": element.role,  # type: ignore[union-attr]
                "label": element.label,  # type: ignore[union-attr]
                "center": list(element.center),  # type: ignore[union-attr]
                "cursor_moved": False,
                "summary": f"Pressed [{element.id or element.role}] '{element.label}' via native AXPress",  # type: ignore[union-attr]
            }

        target_pid = snapshot.pid if snapshot else None
        can_cursor, guard = cls._can_use_global_cursor(  # type: ignore[attr-defined]
            snapshot=snapshot,
            element=element,
            pid=target_pid,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )
        if not can_cursor:
            dom_res = cls._chrome_background_dom_actuate("click", element=element, snapshot=snapshot)  # type: ignore[attr-defined]
            if dom_res.get("ok"):
                return {
                    "status": "success",
                    "method": "ChromeBackgroundDOM",
                    "element_id": element.id,  # type: ignore[union-attr]
                    "role": element.role,  # type: ignore[union-attr]
                    "label": element.label,  # type: ignore[union-attr]
                    "center": list(element.center),  # type: ignore[union-attr]
                    "cursor_moved": False,
                    "summary": f"Clicked [{element.id or element.role}] '{element.label}' via background Chrome DOM (0 cursor move)",  # type: ignore[union-attr]
                }
            return {
                "status": "error",
                "method": "AXPress_blocked_focus_steal",
                "element_id": element.id,  # type: ignore[union-attr]
                "role": element.role,  # type: ignore[union-attr]
                "label": element.label,  # type: ignore[union-attr]
                "center": list(element.center),  # type: ignore[union-attr]
                "cursor_moved": False,
                "hid_guard": guard,
                "error": f"AXPress failed ({err_code}) and global coordinate click blocked by focus-steal guard{dom_res.get('hint', '')}",
                "summary": f"Blocked focus-stealing click on background [{element.id or element.role}] '{element.label}'",  # type: ignore[union-attr]
            }

        cx, cy = element.center  # type: ignore[union-attr]
        if cx == 0.0 and cy == 0.0 and element.bbox != (0.0, 0.0, 0.0, 0.0):  # type: ignore[union-attr]
            cx = round(element.bbox[0] + element.bbox[2] / 2.0, 1)  # type: ignore[union-attr]
            cy = round(element.bbox[1] + element.bbox[3] / 2.0, 1)  # type: ignore[union-attr]

        res = cls.click_xy(
            cx,
            cy,
            pid=target_pid,
            snapshot=snapshot,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )
        res["element_id"] = element.id  # type: ignore[union-attr]
        res["role"] = element.role  # type: ignore[union-attr]
        res["label"] = element.label  # type: ignore[union-attr]
        if res.get("status") == "success":
            res["method"] = "CGEvent_fallback"
            res["summary"] = f"Clicked [{element.id or element.role}] '{element.label}' at ({cx}, {cy}) (AXPress err: {err_code})"  # type: ignore[union-attr]
        return res

    @classmethod
    def trigger_menu_item(
        cls,
        menu_path: str,
        ax_app: Any = None,
        pid: int | None = None,
        app_name: str | None = None,
    ) -> dict[str, Any]:
        """Walk target app AXMenuBar -> AXMenuBarItem -> AXMenu -> AXMenuItem and trigger AXPress in <3ms."""
        parts = [p.strip() for p in menu_path.split(">") if p.strip()]
        if not parts:
            return {"status": "error", "action": "menu", "error": "Empty menu path"}

        sec_err = cls._check_actuation_security_gate("menu", app_name=app_name)  # type: ignore[attr-defined]
        if sec_err is not None:
            return sec_err

        try:
            import ApplicationServices as AS

            if ax_app is None:
                resolved_name = app_name
                if pid is None and app_name:
                    pid, resolved_name, _ = cls.resolve_target_app(app_name=app_name)  # type: ignore[attr-defined]
                elif pid is None:
                    pid, resolved_name, _ = cls.resolve_target_app()  # type: ignore[attr-defined]
                elif pid is not None and not app_name:
                    _, resolved_name, _ = cls.resolve_target_app(pid=pid)  # type: ignore[attr-defined]
                sec_resolved = cls._check_actuation_security_gate("menu", app_name=resolved_name)  # type: ignore[attr-defined]
                if sec_resolved is not None:
                    return sec_resolved
                if pid:
                    ax_app = AS.AXUIElementCreateApplication(pid)

            if ax_app is None:
                return {
                    "status": "error",
                    "action": "menu",
                    "path": menu_path,
                    "error": "Could not connect to target AXApplication",
                }

            menu_bar = cls._get_ax_attribute(ax_app, "AXMenuBar")  # type: ignore[attr-defined]
            if not menu_bar:
                return {
                    "status": "error",
                    "action": "menu",
                    "path": menu_path,
                    "error": "Target application has no AXMenuBar",
                }

            menu_items = cls._get_ax_attribute(menu_bar, "AXChildren") or []  # type: ignore[attr-defined]
            curr_elem: Any | None = None

            first_target = parts[0].lower()
            for mi in menu_items:
                title = str(cls._get_ax_attribute(mi, "AXTitle") or "").strip().lower()  # type: ignore[attr-defined]
                if title == first_target or first_target in title:
                    curr_elem = mi
                    break

            if not curr_elem:
                return {
                    "status": "error",
                    "action": "menu",
                    "path": menu_path,
                    "error": f"Menu bar item '{parts[0]}' not found",
                }

            for part in parts[1:]:
                children = cls._get_ax_attribute(curr_elem, "AXChildren") or []  # type: ignore[attr-defined]
                if len(children) == 1 and str(cls._get_ax_attribute(children[0], "AXRole") or "") == "AXMenu":  # type: ignore[attr-defined]
                    children = cls._get_ax_attribute(children[0], "AXChildren") or []  # type: ignore[attr-defined]

                p_lower = part.lower()
                matched_child = None
                for ch in children:
                    ch_title = str(cls._get_ax_attribute(ch, "AXTitle") or "").strip().lower()  # type: ignore[attr-defined]
                    if ch_title == p_lower or p_lower in ch_title:
                        matched_child = ch
                        break

                if not matched_child:
                    return {
                        "status": "error",
                        "action": "menu",
                        "path": menu_path,
                        "error": f"Menu item '{part}' not found under '{parts[0]}'",
                    }
                curr_elem = matched_child

            err = AS.AXUIElementPerformAction(curr_elem, "AXPress")
            if err == 0:
                return {
                    "status": "success",
                    "action": "menu",
                    "path": menu_path,
                    "summary": f"Triggered menu item '{menu_path}' via AXPress in <3ms",
                }
            return {
                "status": "error",
                "action": "menu",
                "path": menu_path,
                "error": f"AXPress returned error code {err}",
            }
        except Exception as exc:
            return {
                "status": "error",
                "action": "menu",
                "path": menu_path,
                "error": str(exc),
                "summary": f"Menu execution failed: {exc}",
            }
