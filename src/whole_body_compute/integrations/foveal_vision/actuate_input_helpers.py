# ruff: noqa: BLE001, S110
"""Low-level keyboard/AX focus helpers for foveal input actuation."""

from __future__ import annotations

import time
from typing import Any

from .models import FovealUIElement, FovealWindowSnapshot, logger


class FovealInputHelpersMixin:
    """PID-scoped key dispatch, app activation, AXValue setter, and input target/focus checks."""

    @classmethod
    def _post_key_event(
        cls,
        event: Any,
        pid: int | None = None,
        allow_focus_steal: bool = False,
    ) -> str:
        """
        Dispatch a Quartz keyboard CGEvent directly to target process Mach port via
        CGEventPostToPid when pid is known, avoiding global kCGHIDEventTap focus/key hijacking.
        """
        import Quartz

        if pid is not None and int(pid) > 0 and hasattr(Quartz, "CGEventPostToPid"):
            Quartz.CGEventPostToPid(int(pid), event)
            return "CGEventPostToPid"

        guard = cls._check_human_hid_guard(target_pid=pid, allow_focus_steal=allow_focus_steal)  # type: ignore[attr-defined]
        if guard["human_active_recently"] and not allow_focus_steal:
            logger.warning(
                "Blocked global kCGHIDEventTap key event: human HID input %.3fs ago (<1.5s)",
                guard["human_idle_seconds"],
            )
            return "blocked_human_hid_guard"

        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        return "kCGHIDEventTap"

    @classmethod
    def _activate_target_app_if_allowed(cls, pid: int | None, guard: dict[str, Any]) -> None:
        if pid and guard.get("can_focus_steal"):
            try:
                from AppKit import (
                    NSApplicationActivateIgnoringOtherApps,
                    NSRunningApplication,
                )

                app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
                if app:
                    app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
                    time.sleep(0.08)
            except Exception:
                pass

    @classmethod
    def _try_set_ax_value(cls, raw_elem: Any, text: str) -> bool:
        try:
            import ApplicationServices as AS

            try:
                AS.AXUIElementSetAttributeValue(raw_elem, "AXFocused", True)
            except Exception:
                pass
            return AS.AXUIElementSetAttributeValue(raw_elem, "AXValue", text) == 0
        except Exception:
            return False

    @classmethod
    def _resolve_text_input_target(
        cls,
        action_name: str,
        text: str,
        target: Any,
        snapshot: FovealWindowSnapshot | None,
        *,
        allow_focus_steal: bool,
        click_no_cursor: bool | None = None,
    ) -> tuple[FovealUIElement | None, dict[str, Any] | None]:
        """Resolve target element for paste/type and enforce browser Omnibox + secure field guards."""
        target_elem: FovealUIElement | None = None
        if target:
            if snapshot and snapshot.interactive_elements:
                t_str = str(target).strip().lower()
                for el in snapshot.interactive_elements:
                    if el.id.lower() == t_str or t_str in f"{el.label} {el.role}".lower():
                        target_elem = el
                        break
            sec_target = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
                action_name,
                snapshot=snapshot,
                element=target_elem,
                forbid_secure_field=True,
            )
            if sec_target is not None:
                return None, sec_target
            click_kwargs: dict[str, Any] = {"snapshot": snapshot, "allow_focus_steal": allow_focus_steal}
            if click_no_cursor is not None:
                click_kwargs["no_cursor"] = click_no_cursor
            cls.click_element(target, **click_kwargs)  # type: ignore[attr-defined]
            return target_elem, None

        if snapshot:
            is_browser_window = bool(
                cls._resolve_chromium_app_name(snapshot.app_name)  # type: ignore[attr-defined]
                or any(el.role == "AXWebArea" for el in snapshot.interactive_elements)
            )

            def _is_allowed_fallback(el: FovealUIElement | None) -> bool:
                if el is None:
                    return False
                if not is_browser_window:
                    return True
                if cls._is_chrome_omnibox_or_toolbar(el):  # type: ignore[attr-defined]
                    return False
                return cls._is_inside_web_area(el, snapshot)  # type: ignore[attr-defined]

            if (
                snapshot.focused_element
                and snapshot.focused_element.role in ("AXTextField", "AXTextArea", "AXSearchField", "AXComboBox")
                and _is_allowed_fallback(snapshot.focused_element)
            ):
                target_elem = snapshot.focused_element
            else:
                for el in snapshot.interactive_elements:
                    if not _is_allowed_fallback(el):
                        continue
                    if any(k in f"{el.label} {el.description} {el.title}".lower() for k in ("prompt", "message", "composer", "chat")):
                        target_elem = el
                        break
                if not target_elem:
                    for el in snapshot.interactive_elements:
                        if not _is_allowed_fallback(el):
                            continue
                        if el.role in ("AXTextArea", "AXTextField", "AXSearchField", "AXComboBox"):
                            target_elem = el
                            break
                if not target_elem:
                    if _is_allowed_fallback(snapshot.focused_element):
                        target_elem = snapshot.focused_element
                    else:
                        target_elem = next(
                            (el for el in snapshot.interactive_elements if el.role == "AXWebArea"), None
                        )
            if is_browser_window and target_elem is None:
                return None, {
                    "status": "error",
                    "method": "none",
                    "typed_text": text,
                    "omnibox_blocked": True,
                    "error": "No editable input found inside AXWebArea (refusing to fall back to Chrome Omnibox/toolbar)",
                    "summary": "Blocked typing fallback to browser Omnibox/toolbar; use --type-into <e_id|label> <text>",
                }
        return target_elem, None

    @classmethod
    def _verify_combobox_focus(
        cls,
        target_elem: FovealUIElement | None,
        pid: int | None = None,
        snapshot: FovealWindowSnapshot | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """
        Verify focus remained on an `AXComboBox` (especially inside a modal dialog) rather than
        jumping to Chrome's Address Bar (Omnibox) or Find bar. Attempts one AXFocused recovery if needed.
        """
        if target_elem is None or target_elem.role != "AXComboBox":
            return True, {"checked": False, "in_modal": False, "recovered": False, "drifted_to": None}

        in_modal = cls._is_inside_modal_dialog(target_elem)  # type: ignore[attr-defined]
        eff_pid = pid if pid is not None else (snapshot.pid if snapshot and snapshot.pid else None)
        is_chromium = bool(
            cls._resolve_chromium_app_name(snapshot.app_name if snapshot else None)  # type: ignore[attr-defined]
        )

        def _inspect_live_focus() -> tuple[bool, str | None]:
            try:
                import ApplicationServices as AS
            except Exception:
                return True, None

            focused_raw = None
            if eff_pid is not None and int(eff_pid) > 0:
                try:
                    ax_app = AS.AXUIElementCreateApplication(int(eff_pid))
                    err_f, f_el = AS.AXUIElementCopyAttributeValue(ax_app, "AXFocusedUIElement", None)
                    if err_f == 0 and f_el is not None:
                        focused_raw = f_el
                except Exception:
                    focused_raw = None

            if focused_raw is not None:
                is_chrome_bar, bar_label = cls._is_raw_chrome_address_or_find_bar(focused_raw)  # type: ignore[attr-defined]
                if is_chrome_bar:
                    return False, bar_label or "Chrome address/find bar"

                if target_elem.raw_element is not None and focused_raw == target_elem.raw_element:
                    return True, None

                f_role = str(cls._get_ax_attribute(focused_raw, "AXRole") or "")  # type: ignore[attr-defined]
                if f_role in ("AXComboBox", "AXTextField", "AXSearchField"):
                    # Verify focused input is inside AXWebArea when in Chrome
                    if is_chromium:
                        curr = focused_raw
                        saw_parent = False
                        in_web = False
                        for _ in range(20):
                            parent = cls._get_ax_attribute(curr, "AXParent")  # type: ignore[attr-defined]
                            if parent is None:
                                break
                            saw_parent = True
                            if str(cls._get_ax_attribute(parent, "AXRole") or "") == "AXWebArea":  # type: ignore[attr-defined]
                                in_web = True
                                break
                            curr = parent
                        if saw_parent and not in_web:
                            f_title = str(cls._get_ax_attribute(focused_raw, "AXTitle") or cls._get_ax_attribute(focused_raw, "AXDescription") or f_role)  # type: ignore[attr-defined]
                            return False, f_title
                    return True, None

                # Focus landed on a non-input element; check if target_elem itself still reports AXFocused=True
                if target_elem.raw_element is not None:
                    ax_foc = cls._get_ax_attribute(target_elem.raw_element, "AXFocused")  # type: ignore[attr-defined]
                    if ax_foc is True:
                        return True, None
                f_title = str(
                    cls._get_ax_attribute(focused_raw, "AXTitle")  # type: ignore[attr-defined]
                    or cls._get_ax_attribute(focused_raw, "AXDescription")  # type: ignore[attr-defined]
                    or f_role
                    or "unknown"
                )
                return False, f_title

            # Fallback when AXFocusedUIElement is unavailable: check AXFocused directly on target
            if target_elem.raw_element is not None:
                ax_foc = cls._get_ax_attribute(target_elem.raw_element, "AXFocused")  # type: ignore[attr-defined]
                if ax_foc is False:
                    return False, "unfocused"
            return True, None

        ok, drifted_to = _inspect_live_focus()
        if ok:
            return True, {"checked": True, "in_modal": in_modal, "recovered": False, "drifted_to": None}

        # Single deterministic focus recovery attempt on the AXComboBox
        if target_elem.raw_element is not None:
            try:
                import ApplicationServices as AS

                AS.AXUIElementSetAttributeValue(target_elem.raw_element, "AXFocused", True)
                time.sleep(0.02)
            except Exception:
                pass
            ok_retry, drifted_retry = _inspect_live_focus()
            if ok_retry:
                return True, {"checked": True, "in_modal": in_modal, "recovered": True, "drifted_to": None}
            drifted_to = drifted_retry or drifted_to

        return False, {
            "checked": True,
            "in_modal": in_modal,
            "recovered": False,
            "drifted_to": drifted_to or "Chrome address/find bar",
        }
