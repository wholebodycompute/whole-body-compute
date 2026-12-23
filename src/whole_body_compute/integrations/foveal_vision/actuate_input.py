# ruff: noqa: BLE001, S110
"""Keyboard, clipboard atomic paste, hotkey, typing, and submit actuation."""

from __future__ import annotations

import subprocess
import time
from typing import Any

from .models import (
    QUARTZ_KEYCODES,
    QUARTZ_MODIFIERS,
    FovealUIElement,
    FovealWindowSnapshot,
    logger,
)


class FovealInputMixin:
    """PID-scoped Quartz key events, atomic AXValue/clipboard paste, hotkeys, and typing."""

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

    @classmethod
    def _atomic_paste_text(
        cls,
        text: str,
        target_elem: FovealUIElement | None = None,
        pid: int | None = None,
        allow_focus_steal: bool = False,
    ) -> bool:
        """Zero-focus-steal text injection via direct AXValue or atomic clipboard save/restore + Cmd+V."""
        raw_target = target_elem.raw_element if target_elem is not None else None
        if raw_target is not None or (pid is not None and int(pid) > 0):
            try:
                import ApplicationServices as AS

                if raw_target is None and pid is not None and int(pid) > 0:
                    ax_app = AS.AXUIElementCreateApplication(int(pid))
                    err_f, focused_el = AS.AXUIElementCopyAttributeValue(ax_app, "AXFocusedUIElement", None)
                    if err_f == 0 and focused_el is not None:
                        raw_target = focused_el

                if raw_target is not None and cls._try_set_ax_value(raw_target, text):
                    return True
            except Exception as exc:
                logger.debug("Direct AXValue injection skipped/failed: %s", exc)

        prior_clipboard = ""
        try:
            res = subprocess.run(["pbpaste"], capture_output=True, text=True, check=False, timeout=2.0)
            if res.returncode == 0:
                prior_clipboard = res.stdout
        except Exception as exc:
            logger.debug("pbpaste failed: %s", exc)

        try:
            subprocess.run(["pbcopy"], input=text, text=True, check=True, timeout=2.0)
        except Exception as exc:
            logger.debug("pbcopy failed: %s", exc)
            return False

        try:
            import Quartz

            cmd_flag = getattr(Quartz, "kCGEventFlagMaskCommand", 0x00100000)
            ev_down = Quartz.CGEventCreateKeyboardEvent(None, 9, True)
            Quartz.CGEventSetFlags(ev_down, cmd_flag)
            cls._post_key_event(ev_down, pid=pid, allow_focus_steal=allow_focus_steal)
            time.sleep(0.02)
            ev_up = Quartz.CGEventCreateKeyboardEvent(None, 9, False)
            Quartz.CGEventSetFlags(ev_up, cmd_flag)
            cls._post_key_event(ev_up, pid=pid, allow_focus_steal=allow_focus_steal)
        except Exception as exc:
            logger.debug("Quartz Cmd+V dispatch failed: %s", exc)

        time.sleep(0.05)
        try:
            subprocess.run(["pbcopy"], input=prior_clipboard, text=True, check=False, timeout=2.0)
        except Exception as exc:
            logger.debug("Restoring clipboard via pbcopy failed: %s", exc)

        return True

    @classmethod
    def paste_element(
        cls,
        text: str,
        target: Any = None,
        snapshot: FovealWindowSnapshot | None = None,
        submit: bool = False,
        allow_focus_steal: bool = False,
    ) -> dict[str, Any]:
        """Paste text into target or focused input element without stealing window focus."""
        target_pid = snapshot.pid if snapshot and snapshot.pid else None
        sec_err = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "paste",
            snapshot=snapshot,
            element=target if isinstance(target, FovealUIElement) else None,
            forbid_secure_field=isinstance(target, FovealUIElement),
        )
        if sec_err is not None:
            return sec_err
        sec_payload = cls._check_text_payload_security_gate("paste", text, snapshot=snapshot)  # type: ignore[attr-defined]
        if sec_payload is not None:
            return sec_payload
        guard = cls._check_human_hid_guard(target_pid=target_pid, allow_focus_steal=allow_focus_steal)  # type: ignore[attr-defined]

        target_elem, early_err = cls._resolve_text_input_target(
            "paste",
            text,
            target,
            snapshot,
            allow_focus_steal=allow_focus_steal,
        )
        if early_err is not None:
            return early_err

        sec_resolved = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "paste",
            snapshot=snapshot,
            element=target_elem,
            forbid_secure_field=True,
        )
        if sec_resolved is not None:
            return sec_resolved

        cls._activate_target_app_if_allowed(target_pid, guard)

        if target_elem and not target:
            cls.click_element(target_elem, snapshot=snapshot, allow_focus_steal=allow_focus_steal)  # type: ignore[attr-defined]
            time.sleep(0.06)

        focus_info: dict[str, Any] = {"checked": False, "in_modal": False, "recovered": False, "drifted_to": None}
        if target_elem is not None and target_elem.role == "AXComboBox":
            focus_ok, focus_info = cls._verify_combobox_focus(target_elem, pid=target_pid, snapshot=snapshot)
            if not focus_ok:
                dom_in = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                    "input",
                    element=target_elem,
                    snapshot=snapshot,
                    text_value=text,
                )
                if dom_in.get("ok"):
                    if submit:
                        time.sleep(0.06)
                        cls.send_submit(snapshot=snapshot, pid=target_pid, allow_focus_steal=allow_focus_steal)
                    return {
                        "status": "success",
                        "action": "paste",
                        "method": "ChromeBackgroundDOM_input",
                        "pasted_text": text,
                        "focus_verified": True,
                        "in_modal": focus_info.get("in_modal", False),
                        "target_element": target_elem.to_dict(),
                        "hid_guard": guard,
                        "summary": f"Injected {len(text)} chars into AXComboBox via Chrome DOM after focus drift to '{focus_info.get('drifted_to')}'",
                    }
                return {
                    "status": "error",
                    "action": "paste",
                    "method": "combobox_focus_lost",
                    "pasted_text": text,
                    "focus_verified": False,
                    "focus_drifted_to": focus_info.get("drifted_to"),
                    "in_modal": focus_info.get("in_modal", False),
                    "target_element": target_elem.to_dict(),
                    "hid_guard": guard,
                    "error": (
                        f"Focus drifted from AXComboBox '{target_elem.label}' to '{focus_info.get('drifted_to')}'; "
                        "refusing to paste into browser address/find bar"
                    ),
                    "summary": f"Blocked paste: AXComboBox focus drifted to '{focus_info.get('drifted_to')}'",
                }

        pasted = cls._atomic_paste_text(
            text,
            target_elem=target_elem,
            pid=target_pid,
            allow_focus_steal=allow_focus_steal,
        )
        if submit:
            time.sleep(0.06)
            cls.send_submit(snapshot=snapshot, pid=target_pid, allow_focus_steal=allow_focus_steal)

        res_paste: dict[str, Any] = {
            "status": "success" if pasted else "error",
            "action": "paste",
            "method": "atomic_paste_cmd_v",
            "pasted_text": text,
            "target_element": target_elem.to_dict() if target_elem else None,
            "hid_guard": guard,
            "summary": f"Pasted {len(text)} chars via background-safe atomic paste",
        }
        if focus_info.get("checked"):
            res_paste["focus_verified"] = True
            res_paste["in_modal"] = focus_info.get("in_modal", False)
            res_paste["focus_recovered"] = focus_info.get("recovered", False)
        return res_paste

    @classmethod
    def dispatch_hotkey(
        cls,
        chord: str,
        pid: int | None = None,
        app_name: str | None = None,
        allow_focus_steal: bool = False,
    ) -> dict[str, Any]:
        """Parse and dispatch a hotkey chord (e.g. 'cmd+n', 'cmd+shift+p', 'escape', 'enter') via Quartz."""
        parts = [p.strip().lower() for p in chord.replace("-", "+").split("+") if p.strip()]
        if not parts:
            return {"status": "error", "action": "hotkey", "error": "Empty hotkey chord"}

        key_name = parts[-1]
        modifier_names = parts[:-1]

        flag_mask = 0
        for m in modifier_names:
            flag_mask |= QUARTZ_MODIFIERS.get(m, 0)

        keycode = QUARTZ_KEYCODES.get(key_name)
        if keycode is None:
            if len(key_name) == 1:
                keycode = QUARTZ_KEYCODES.get(key_name.lower(), 0)
            else:
                return {
                    "status": "error",
                    "action": "hotkey",
                    "error": f"Unknown key in hotkey chord: '{key_name}'",
                }

        if pid is None and app_name:
            resolved_pid, _, _ = cls.resolve_target_app(app_name=app_name)  # type: ignore[attr-defined]
            pid = resolved_pid
        elif pid is not None and not app_name:
            _, app_name, _ = cls.resolve_target_app(pid=pid)  # type: ignore[attr-defined]

        sec_err = cls._check_actuation_security_gate("hotkey", app_name=app_name)  # type: ignore[attr-defined]
        if sec_err is not None:
            return sec_err

        guard = cls._check_human_hid_guard(target_pid=pid, allow_focus_steal=allow_focus_steal)  # type: ignore[attr-defined]
        cls._activate_target_app_if_allowed(pid, guard)

        try:
            import Quartz

            ev_down = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
            if flag_mask:
                Quartz.CGEventSetFlags(ev_down, flag_mask)
            dispatch_mode = cls._post_key_event(ev_down, pid=pid, allow_focus_steal=allow_focus_steal)
            time.sleep(0.02)
            ev_up = Quartz.CGEventCreateKeyboardEvent(None, keycode, False)
            if flag_mask:
                Quartz.CGEventSetFlags(ev_up, flag_mask)
            cls._post_key_event(ev_up, pid=pid, allow_focus_steal=allow_focus_steal)

            return {
                "status": "success",
                "action": "hotkey",
                "chord": chord,
                "keycode": keycode,
                "modifiers": modifier_names,
                "pid": pid,
                "dispatch_mode": dispatch_mode,
                "hid_guard": guard,
                "summary": f"Dispatched hotkey '{chord}' (keycode {keycode}) via {dispatch_mode}",
            }
        except Exception as exc:
            return {
                "status": "error",
                "action": "hotkey",
                "chord": chord,
                "error": str(exc),
                "summary": f"Failed hotkey '{chord}': {exc}",
            }

    @classmethod
    def type_text(
        cls,
        text: str,
        target: Any = None,
        snapshot: FovealWindowSnapshot | None = None,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> dict[str, Any]:
        """Type text into target or focused input element via AXValue, Chrome DOM, paste, or Quartz."""
        sec_pre = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "type_text",
            snapshot=snapshot,
            element=target if isinstance(target, FovealUIElement) else None,
            forbid_secure_field=isinstance(target, FovealUIElement),
        )
        if sec_pre is not None:
            return sec_pre
        sec_payload = cls._check_text_payload_security_gate("type_text", text, snapshot=snapshot)  # type: ignore[attr-defined]
        if sec_payload is not None:
            return sec_payload

        target_elem, early_err = cls._resolve_text_input_target(
            "type_text",
            text,
            target,
            snapshot,
            allow_focus_steal=allow_focus_steal,
            click_no_cursor=no_cursor,
        )
        if early_err is not None:
            return early_err

        sec_resolved = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "type_text",
            snapshot=snapshot,
            element=target_elem,
            forbid_secure_field=True,
        )
        if sec_resolved is not None:
            return sec_resolved

        target_pid = snapshot.pid if snapshot and snapshot.pid else None

        focus_info: dict[str, Any] = {"checked": False, "in_modal": False, "recovered": False, "drifted_to": None}
        if target_elem is not None and target_elem.role == "AXComboBox":
            focus_ok, focus_info = cls._verify_combobox_focus(target_elem, pid=target_pid, snapshot=snapshot)
            if not focus_ok:
                dom_in = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                    "input",
                    element=target_elem,
                    snapshot=snapshot,
                    text_value=text,
                )
                if dom_in.get("ok"):
                    return {
                        "status": "success",
                        "method": "ChromeBackgroundDOM_input",
                        "typed_text": text,
                        "cursor_moved": False,
                        "focus_verified": True,
                        "in_modal": focus_info.get("in_modal", False),
                        "target_element": target_elem.to_dict(),
                        "summary": f"Injected {len(text)} chars into AXComboBox via Chrome DOM after focus drift to '{focus_info.get('drifted_to')}'",
                    }
                return {
                    "status": "error",
                    "action": "type_text",
                    "method": "combobox_focus_lost",
                    "typed_text": text,
                    "focus_verified": False,
                    "focus_drifted_to": focus_info.get("drifted_to"),
                    "in_modal": focus_info.get("in_modal", False),
                    "target_element": target_elem.to_dict(),
                    "error": (
                        f"Focus drifted from AXComboBox '{target_elem.label}' to '{focus_info.get('drifted_to')}'; "
                        "refusing to type into browser address/find bar"
                    ),
                    "summary": f"Blocked typing: AXComboBox focus drifted to '{focus_info.get('drifted_to')}'",
                }

        ax_val_set = False
        is_rich_text = target_elem and target_elem.role in ("AXTextArea", "AXWebArea")
        if target_elem and target_elem.raw_element is not None:
            ax_val_set = cls._try_set_ax_value(target_elem.raw_element, text)

        if not ax_val_set and target_elem is not None:
            can_cursor, _ = cls._can_use_global_cursor(  # type: ignore[attr-defined]
                snapshot=snapshot,
                element=target_elem,
                pid=target_pid,
                allow_focus_steal=allow_focus_steal,
                no_cursor=no_cursor,
            )
            if not can_cursor:
                dom_in = cls._chrome_background_dom_actuate(  # type: ignore[attr-defined]
                    "input",
                    element=target_elem,
                    snapshot=snapshot,
                    text_value=text,
                )
                if dom_in.get("ok"):
                    return {
                        "status": "success",
                        "method": "ChromeBackgroundDOM_input",
                        "typed_text": text,
                        "cursor_moved": False,
                        "target_element": target_elem.to_dict(),
                        "summary": f"Injected {len(text)} chars via background Chrome DOM setter (0 cursor move)",
                    }

        # In strict zero-cursor/background mode (`no_cursor=True` without `allow_focus_steal`),
        # never touch the global clipboard (`pbpaste`/`pbcopy`): rely on AXValue (already tried)
        # or PID-scoped chunked Unicode CGEventPostToPid.
        allow_clipboard_paste = not (no_cursor and not allow_focus_steal)
        if allow_clipboard_paste and (not ax_val_set or is_rich_text) and len(text) > 40:
            pasted = cls._atomic_paste_text(
                text,
                target_elem=target_elem,
                pid=target_pid,
                allow_focus_steal=allow_focus_steal,
            )
            if pasted:
                return {
                    "status": "success",
                    "method": "atomic_paste",
                    "typed_text": text,
                    "target_element": target_elem.to_dict() if target_elem else None,
                    "summary": f"Injected {len(text)} chars via background-safe atomic paste",
                }

        quartz_ok = False
        if not ax_val_set:
            try:
                import Quartz

                # macOS CGEventKeyboardSetUnicodeString reliably delivers <=20 UTF-16 code units per event;
                # chunk longer payloads so PID-scoped background typing works without touching the clipboard.
                chunk_size = 16
                chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)] or [""]
                for chunk in chunks:
                    ev_down = Quartz.CGEventCreateKeyboardEvent(None, 0, True)
                    Quartz.CGEventKeyboardSetUnicodeString(ev_down, len(chunk), chunk)
                    cls._post_key_event(ev_down, pid=target_pid, allow_focus_steal=allow_focus_steal)
                    time.sleep(0.008)
                    ev_up = Quartz.CGEventCreateKeyboardEvent(None, 0, False)
                    Quartz.CGEventKeyboardSetUnicodeString(ev_up, len(chunk), chunk)
                    cls._post_key_event(ev_up, pid=target_pid, allow_focus_steal=allow_focus_steal)
                    if len(chunks) > 1:
                        time.sleep(0.01)
                quartz_ok = True
            except Exception as exc:
                logger.debug("Quartz typing failed: %s", exc)

        method = (
            "AXValue+CGEvent"
            if (ax_val_set and quartz_ok)
            else ("AXValue" if ax_val_set else ("CGEvent" if quartz_ok else "failed"))
        )
        status = "success" if (ax_val_set or quartz_ok) else "error"
        res_type: dict[str, Any] = {
            "status": status,
            "method": method,
            "typed_text": text,
            "target_element": target_elem.to_dict() if target_elem else None,
            "summary": f"Typed '{text}' via {method}",
        }
        if focus_info.get("checked"):
            res_type["focus_verified"] = True
            res_type["in_modal"] = focus_info.get("in_modal", False)
            res_type["focus_recovered"] = focus_info.get("recovered", False)
        return res_type

    @classmethod
    def send_submit(
        cls,
        snapshot: FovealWindowSnapshot | None = None,
        pid: int | None = None,
        allow_focus_steal: bool = False,
    ) -> dict[str, Any]:
        """Send Return/Enter keystroke (keycode 36) via CGEventPostToPid with fallback to Send/Submit AXButton."""
        target_pid = pid if pid is not None else (snapshot.pid if snapshot and snapshot.pid else None)
        sec_err = cls._check_actuation_security_gate("submit", snapshot=snapshot, pid=target_pid)  # type: ignore[attr-defined]
        if sec_err is not None:
            return sec_err
        try:
            import Quartz

            ev_down = Quartz.CGEventCreateKeyboardEvent(None, 36, True)
            ev_up = Quartz.CGEventCreateKeyboardEvent(None, 36, False)
            dispatch_mode = cls._post_key_event(ev_down, pid=target_pid, allow_focus_steal=allow_focus_steal)
            time.sleep(0.03)
            cls._post_key_event(ev_up, pid=target_pid, allow_focus_steal=allow_focus_steal)

            button_clicked = None
            if snapshot and snapshot.interactive_elements:
                for el in snapshot.interactive_elements:
                    if el.role in ("AXButton", "AXPopUpButton"):
                        lbl = (el.label or el.title or el.description or "").strip().lower()
                        if lbl in ("send", "submit", "send message", "run", "run query", "execute"):
                            cls.click_element(el, snapshot=snapshot, allow_focus_steal=allow_focus_steal)  # type: ignore[attr-defined]
                            button_clicked = el.label or el.id
                            break

            return {
                "status": "success",
                "action": "submit",
                "keycode": 36,
                "pid": target_pid,
                "dispatch_mode": dispatch_mode,
                "button_fallback": button_clicked,
                "summary": f"Sent Return/Enter (keycode 36 via {dispatch_mode}){f' + clicked [{button_clicked}]' if button_clicked else ''}",
            }
        except Exception as exc:
            return {
                "status": "error",
                "action": "submit",
                "error": str(exc),
                "summary": f"Failed Return key: {exc}",
            }

    @classmethod
    def type_into(
        cls,
        target: str,
        text: str,
        snapshot: FovealWindowSnapshot | None = None,
        role: str | None = None,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
        app_name: str | None = None,
        window_title: str | None = None,
    ) -> dict[str, Any]:
        """Atomically resolve target element (<e_id|label>, optional role), set/type text, and verify AXValue change."""
        sec_payload = cls._check_text_payload_security_gate("type_into", text, snapshot=snapshot)  # type: ignore[attr-defined]
        if sec_payload is not None:
            return sec_payload

        target_elem = cls._resolve_element_by_label_role(  # type: ignore[attr-defined]
            target,
            snapshot,
            role=role,
            allow_id=True,
            prefer_web_area=True,
        )
        if target_elem is None:
            return {
                "status": "error",
                "action": "type_into",
                "target": str(target),
                "role": role,
                "verified": False,
                "error": f"Target element '{target}'{f' (role={role})' if role else ''} not found in snapshot",
                "summary": f"Target '{target}' not found for --type-into",
            }

        sec_target = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "type_into",
            app_name=app_name,
            window_title=window_title,
            snapshot=snapshot,
            element=target_elem,
            forbid_secure_field=True,
        )
        if sec_target is not None:
            return sec_target

        before_val: str | None = None
        if target_elem.raw_element is not None:
            raw_before = cls._get_ax_attribute(target_elem.raw_element, "AXValue")  # type: ignore[attr-defined]
            before_val = "" if raw_before is None else str(raw_before)
        elif target_elem.value is not None:
            before_val = str(target_elem.value)

        ax_val_set = False
        if target_elem.raw_element is not None:
            ax_val_set = cls._try_set_ax_value(target_elem.raw_element, text)

        after_val: str | None = None
        verified = False
        method = "AXValue" if ax_val_set else "type_text"

        if target_elem.raw_element is not None and ax_val_set:
            raw_after = cls._get_ax_attribute(target_elem.raw_element, "AXValue")  # type: ignore[attr-defined]
            after_val = "" if raw_after is None else str(raw_after)
            if text in after_val or (after_val != (before_val or "") and after_val != ""):
                verified = True

        if not verified:
            type_res = cls.type_text(
                text,
                target=target_elem,
                snapshot=snapshot,
                allow_focus_steal=allow_focus_steal,
                no_cursor=no_cursor,
            )
            method = str(type_res.get("method", "type_text"))
            if type_res.get("method") == "ChromeBackgroundDOM_input" and type_res.get("status") == "success":
                verified = True
                after_val = text
            elif target_elem.raw_element is not None:
                time.sleep(0.03)
                raw_after = cls._get_ax_attribute(target_elem.raw_element, "AXValue")  # type: ignore[attr-defined]
                after_val = "" if raw_after is None else str(raw_after)
                if text in after_val or (after_val != (before_val or "") and after_val != ""):
                    verified = True

        return {
            "status": "success" if verified else "partial",
            "action": "type_into",
            "method": method,
            "target": str(target),
            "typed_text": text,
            "before_value": before_val,
            "after_value": after_val,
            "verified": verified,
            "target_element": target_elem.to_dict(),
            "summary": (
                f"Typed {len(text)} chars into '{target_elem.label or target_elem.id}' via {method} (verified={verified})"
            ),
        }
