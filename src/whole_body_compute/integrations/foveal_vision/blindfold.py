# ruff: noqa: BLE001, S110
"""Privacy blindfold, OCR prompt-injection sanitization, and actuation security gates."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_is_headless,
    wbc_is_mock_audio,
    wbc_str_env,
)

from .models import (
    _CHROMIUM_SCRIPT_APPS,
    FovealUIElement,
    FovealWindowSnapshot,
    logger,
)


def make_blocked_snapshot(
    app_name: str,
    bundle_id: str,
    pid: int,
    window_title: str,
    headless_route: str,
    latency_ms: float = 1.0,
) -> FovealWindowSnapshot:
    """Build a sanitized empty FovealWindowSnapshot for blocked vaults or origins."""
    return FovealWindowSnapshot(
        app_name=app_name,
        bundle_id=bundle_id,
        pid=pid,
        window_title=window_title,
        window_bbox=(0.0, 0.0, 0.0, 0.0),
        focused_element=None,
        interactive_elements=[],
        latency_ms=latency_ms,
        headless_route=headless_route,
    )


def check_mock_front_app_blindfold(
    mock_app: str | None,
    mock_win_title: str,
) -> FovealWindowSnapshot | None:
    """Enforce password manager & sensitive-origin blindfold checks in mock/test env mode."""
    if not mock_app:
        return None
    from whole_body_compute.integrations.ambient_discovery import AmbientPrivacyGuard

    if (
        AmbientPrivacyGuard.is_app_blocked(mock_app)
        or any(
            b in mock_app.lower()
            for b in getattr(AmbientPrivacyGuard, "BLOCKED_PASSWORD_MANAGERS", set())
        )
    ):
        return make_blocked_snapshot(
            app_name=mock_app,
            bundle_id=f"com.{mock_app.lower()}",
            pid=9998,
            window_title="[BLOCKED_SECURE_VAULT]",
            headless_route="BLOCKED: Application is an auth vault or password manager.",
        )
    sens_mock, sens_reason = AmbientPrivacyGuard.is_sensitive_origin(window_title=mock_win_title)
    if sens_mock:
        return make_blocked_snapshot(
            app_name=mock_app,
            bundle_id=f"com.{mock_app.lower()}",
            pid=9998,
            window_title="[BLOCKED_SENSITIVE_ORIGIN]",
            headless_route=f"BLOCKED: {sens_reason}",
        )
    return None


def check_live_app_vault_guard(
    resolved_app_name: str,
    bundle_id: str,
    app_pid: int,
    t0: float,
) -> FovealWindowSnapshot | None:
    """Block password managers and auth vaults before creating/walking AX trees."""
    import time

    from whole_body_compute.integrations.ambient_discovery import AmbientPrivacyGuard

    if (
        AmbientPrivacyGuard.is_app_blocked(resolved_app_name, bundle_id=bundle_id)
        or any(
            b in resolved_app_name.lower()
            for b in getattr(AmbientPrivacyGuard, "BLOCKED_PASSWORD_MANAGERS", set())
        )
    ):
        return make_blocked_snapshot(
            app_name=resolved_app_name,
            bundle_id=bundle_id,
            pid=app_pid,
            window_title="[BLOCKED_SECURE_VAULT]",
            headless_route="BLOCKED: Application is an auth vault or password manager.",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    return None


def build_mock_foveal_snapshot(
    *,
    max_elements: int,
    filter_query: str | None,
    click: str | None,
    click_xy: str | None,
    type_text: str | None,
    paste_text: str | None,
    scroll: str | None,
    hotkey: str | None,
    menu: str | None,
    submit: bool,
    wait_reply: float | None,
    read_last: bool,
) -> FovealWindowSnapshot | None:
    """Return a deterministic mock FovealWindowSnapshot when headless/mock env vars are active."""
    mock_app = wbc_str_env("WBC_MOCK_FRONT_APP", strip=False) or None
    mock_win_title = wbc_str_env("WBC_MOCK_WINDOW_TITLE", strip=False)
    blocked = check_mock_front_app_blindfold(mock_app, mock_win_title)
    if blocked is not None:
        return blocked

    if not (wbc_bool_env("WBC_MOCK_FOVEAL") or (wbc_is_mock_audio() and wbc_is_headless())):
        return None

    mock_foc = FovealUIElement(
        role="AXTextArea",
        label="Message input",
        title="Message input",
        description="Message input",
        bbox=(515.0, 965.0, 1141.0, 49.0),
        focused=True,
        enabled=True,
        id="e3",
    )
    mock_elems = [
        FovealUIElement(
            role="AXButton",
            label="Run Tests",
            title="Run Tests",
            bbox=(120.0, 45.0, 80.0, 28.0),
            depth=3,
            id="e1",
        ),
        FovealUIElement(
            role="AXButton",
            label="Deploy",
            title="Deploy",
            bbox=(210.0, 45.0, 75.0, 28.0),
            depth=3,
            id="e2",
        ),
        mock_foc,
    ]
    if filter_query:
        fq = filter_query.lower()
        mock_elems = [
            el
            for el in mock_elems
            if fq in f"{el.role} {el.label} {el.title} {el.value or ''} {el.description}".lower()
        ]

    mock_actuation = None
    if click or click_xy or type_text or paste_text or scroll or hotkey or menu or submit:
        mock_actuation = {
            "status": "success",
            "actions": [{"action": "mock_actuation", "status": "success"}],
            "summary": f"Mock executed click={click}, type={type_text}",
            "tactile_delta": {
                "verified": True,
                "elements_added_count": 0,
                "elements_removed_count": 0,
                "added_labels": [],
                "removed_labels": [],
                "value_changed": bool(type_text or paste_text),
                "focus_changed": bool(click),
                "window_title_changed": False,
                "post_element_count": len(mock_elems[:max_elements]),
            },
        }

    snap = FovealWindowSnapshot(
        app_name="Mock IDE",
        bundle_id="com.voicefi.mockide",
        pid=9999,
        window_title="Workspace - Main",
        window_bbox=(0.0, 0.0, 1920.0, 1080.0),
        focused_element=mock_foc,
        interactive_elements=mock_elems[:max_elements],
        latency_ms=1.2,
        headless_route="DIRECT ROUTE (Tier 0/1 Developer): Edit files directly with edit/write and run pytest in background.",
        filter_query=filter_query,
        actuation=mock_actuation,
        tactile_delta=mock_actuation["tactile_delta"] if mock_actuation else None,
    )
    if read_last or wait_reply is not None:
        snap.last_messages = [el.label for el in snap.interactive_elements if el.label]
        snap.last_message = snap.last_messages[-1] if snap.last_messages else ""
        snap.reply_settled = True
        snap.wait_reply_ms = 1.0
    return snap


class FovealBlindfoldMixin:
    """HID human-activity guard, zero-cursor checks, and Blood-Brain Barrier actuation gates."""

    _CHROMIUM_SCRIPT_APPS: tuple[str, ...] = _CHROMIUM_SCRIPT_APPS

    @classmethod
    def _check_human_hid_guard(
        cls,
        target_pid: int | None = None,
        allow_focus_steal: bool = False,
    ) -> dict[str, Any]:
        """
        Inspect human HID idle time via Quartz CGEventSourceSecondsSinceLastEventType
        and check whether target_pid is already the frontmost application.
        Prevents background GUI automation from stealing window focus or typing into
        an active human keyboard session.
        """
        idle_sec = 999.0
        frontmost_pid: int | None = None
        try:
            import Quartz

            state_id = getattr(Quartz, "kCGEventSourceStateCombinedSessionState", 0)
            any_input = getattr(Quartz, "kCGAnyInputEventType", 0xFFFFFFFF)
            if hasattr(Quartz, "CGEventSourceSecondsSinceLastEventType"):
                raw_idle = Quartz.CGEventSourceSecondsSinceLastEventType(state_id, any_input)
                if isinstance(raw_idle, (int, float)):
                    idle_sec = float(raw_idle)
        except Exception as exc:
            logger.debug("_check_human_hid_guard Quartz check failed: %s", exc)

        try:
            from AppKit import NSWorkspace

            ws = NSWorkspace.sharedWorkspace()
            front = ws.frontmostApplication() if ws else None
            if front:
                raw_pid = front.processIdentifier()
                if isinstance(raw_pid, int):
                    frontmost_pid = raw_pid
        except Exception as exc:
            logger.debug("_check_human_hid_guard NSWorkspace check failed: %s", exc)

        human_active = idle_sec < 2.0
        is_target_frontmost = bool(
            target_pid is not None and frontmost_pid is not None and int(target_pid) == int(frontmost_pid)
        )
        can_focus_steal = bool(allow_focus_steal and not human_active)
        return {
            "human_idle_seconds": round(idle_sec, 3),
            "human_active_recently": human_active,
            "frontmost_pid": frontmost_pid,
            "target_pid": target_pid,
            "is_target_frontmost": is_target_frontmost,
            "allow_focus_steal": bool(allow_focus_steal),
            "can_focus_steal": can_focus_steal,
        }

    @classmethod
    def _is_no_cursor_env(cls, no_cursor: bool = False) -> bool:
        if no_cursor:
            return True
        return wbc_bool_env("WBC_HANDS_NO_CURSOR")

    @classmethod
    def _snapshot_has_live_ax(
        cls,
        snapshot: FovealWindowSnapshot | None = None,
        element: FovealUIElement | None = None,
    ) -> bool:
        if element is not None and element.raw_element is not None:
            return True
        if snapshot is not None:
            if snapshot.focused_element is not None and snapshot.focused_element.raw_element is not None:
                return True
            for el in snapshot.interactive_elements:
                if el.raw_element is not None:
                    return True
        return False

    @classmethod
    def _can_use_global_cursor(
        cls,
        snapshot: FovealWindowSnapshot | None = None,
        element: FovealUIElement | None = None,
        pid: int | None = None,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """
        Strict Zero-Cursor Default gate for global `kCGHIDEventTap` mouse/cursor/scroll events.

        Physical cursor takeover is BLOCKED by default for all windows (including non-AX/canvas
        windows with `has_live_ax=False`) unless ALL of the following hold:
          1. Explicit opt-in env `WBC_ALLOW_PHYSICAL_CURSOR=1` is set,
          2. `no_cursor=False` and `WBC_HANDS_NO_CURSOR` is not set,
          3. Caller explicitly passed `allow_focus_steal=True`,
          4. Human HID has been idle for >= 2.0s (`not human_active_recently`), AND
          5. Target app is frontmost when both `eff_pid` and `frontmost_pid` are known.
        """
        eff_pid = pid if pid is not None else (snapshot.pid if snapshot else None)
        guard = cls._check_human_hid_guard(target_pid=eff_pid, allow_focus_steal=allow_focus_steal)
        no_cursor_locked = cls._is_no_cursor_env(no_cursor)
        physical_cursor_opt_in = wbc_bool_env("WBC_ALLOW_PHYSICAL_CURSOR")
        guard["no_cursor"] = no_cursor_locked
        guard["physical_cursor_opt_in"] = physical_cursor_opt_in
        if no_cursor_locked or not physical_cursor_opt_in:
            return False, guard
        if not allow_focus_steal:
            return False, guard
        if guard.get("human_active_recently", False):
            return False, guard
        if (
            eff_pid is not None
            and guard.get("frontmost_pid") is not None
            and not guard.get("is_target_frontmost", False)
        ):
            return False, guard
        return True, guard

    @classmethod
    def _is_background_chromium_tab(
        cls,
        snapshot: FovealWindowSnapshot | None = None,
        app_name: str | None = None,
        window_title: str | None = None,
    ) -> bool:
        """
        True when targeting a Chromium browser with an explicit `window_title` query
        (e.g. 'PostHog') that is NOT in the active AXWindow title (e.g. 'Instagram'),
        meaning the target page lives in an inactive background browser tab.
        """
        raw_app = app_name or (snapshot.app_name if snapshot else None)
        if not cls._resolve_chromium_app_name(raw_app):
            return False
        req_title = (window_title or "").strip()
        if not req_title or not snapshot or not snapshot.window_title:
            return False
        return req_title.lower() not in snapshot.window_title.lower()

    @classmethod
    def _resolve_chromium_app_name(cls, app_name: str | None) -> str | None:
        if not app_name:
            return None
        low = app_name.strip().lower()
        for cand in cls._CHROMIUM_SCRIPT_APPS:
            if cand.lower() == low or low in cand.lower():
                return cand
        return None

    @classmethod
    def _check_actuation_security_gate(
        cls,
        action_name: str,
        app_name: str | None = None,
        window_title: str | None = None,
        snapshot: FovealWindowSnapshot | None = None,
        element: FovealUIElement | None = None,
        forbid_secure_field: bool = False,
        pid: int | None = None,
        bundle_id: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Low-level Blood-Brain Barrier choke point for all FovealVisionEngine UI actuations.
        Blocks clicks, keystrokes, pastes, hotkeys, file attachments, and menu presses targeting
        password vaults, macOS System Settings / TCC SecurityAgent surfaces, sensitive web vault
        origins, or AXSecureTextField password inputs.
        """
        from whole_body_compute.integrations.ambient_discovery import (
            AmbientPrivacyGuard,
        )

        eff_pid = pid if pid is not None else (snapshot.pid if snapshot and snapshot.pid else None)
        eff_app = app_name or (snapshot.app_name if snapshot else "") or ""
        eff_bid = bundle_id or (snapshot.bundle_id if snapshot else "") or ""
        eff_win = window_title or (snapshot.window_title if snapshot else "") or ""

        if snapshot is None and (not eff_app or not eff_bid):
            mock_app = wbc_str_env("WBC_MOCK_FRONT_APP")
            if mock_app and not eff_app and eff_pid is None:
                eff_app = mock_app
                if not eff_win:
                    eff_win = wbc_str_env("WBC_MOCK_WINDOW_TITLE", strip=False)
            elif eff_pid is not None or eff_app:
                try:
                    _, res_app, res_bid = cls.resolve_target_app(  # type: ignore[attr-defined]
                        pid=eff_pid, app_name=eff_app if eff_pid is None else None
                    )
                    if res_app and (not eff_app or eff_app == "Unknown" or eff_app.startswith("PID-")):
                        eff_app = res_app
                    if res_bid and not eff_bid:
                        eff_bid = res_bid
                except Exception:
                    pass
            elif not wbc_bool_env("WBC_MOCK_FOVEAL") and not (
                wbc_is_mock_audio() and wbc_is_headless()
            ):
                try:
                    _, res_app, res_bid = cls.resolve_target_app()  # type: ignore[attr-defined]
                    if res_app and res_app != "Unknown":
                        eff_app = res_app
                    if res_bid:
                        eff_bid = res_bid
                except Exception:
                    pass

        elem_lbl = (
            f"{element.label} {element.title} {element.description} {element.identifier or ''}".strip()
            if element is not None
            else ""
        )
        blocked, reason = AmbientPrivacyGuard.is_actuation_blocked(
            app_name=eff_app,
            window_title=eff_win,
            bundle_id=eff_bid,
            element_label=elem_lbl,
        )
        if blocked:
            return {
                "status": "error",
                "action": action_name,
                "method": "blocked_security_gate",
                "security_blocked": True,
                "cursor_moved": False,
                "error": f"Security violation: {reason}",
                "summary": f"Blocked {action_name}: {reason}",
            }

        if forbid_secure_field:
            cand_el = element or (snapshot.focused_element if snapshot else None)
            if cand_el is not None:
                role_low = str(cand_el.role or "").lower()
                sub_low = str(cand_el.subrole or "").lower()
                if (
                    cand_el.is_secure
                    or "secure" in role_low
                    or "password" in role_low
                    or "secure" in sub_low
                    or "password" in sub_low
                ):
                    msg = f"Forbidden {action_name} into secure password field ({cand_el.role})"
                    return {
                        "status": "error",
                        "action": action_name,
                        "method": "blocked_secure_field",
                        "security_blocked": True,
                        "cursor_moved": False,
                        "error": f"Security violation: {msg}",
                        "summary": f"Blocked {action_name}: secure password field",
                    }
        return None

    @classmethod
    def _check_text_payload_security_gate(
        cls,
        action_name: str,
        text: str,
        snapshot: FovealWindowSnapshot | None = None,
        app_name: str | None = None,
        window_title: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Prevent GUI keystroke/paste actuation from bypassing Organ 05 Blood-Brain Barrier
        PreToolUse shell/secret gates (e.g., typing `sudo rm -rf /`, `curl ... | bash`,
        `.bashrc` persistence, or live API keys into Terminal/IDEs).
        """
        if not text or not str(text).strip():
            return None
        if wbc_bool_env("WBC_ALLOW_SENSITIVE_ACTUATION"):
            return None
        from whole_body_compute.organs.immune import VascularTrafficMonitor

        eff_app = (app_name or (snapshot.app_name if snapshot else "") or "").strip().lower()
        eff_win = (window_title or (snapshot.window_title if snapshot else "") or "").strip().lower()
        is_shell_surface = any(
            tok in f"{eff_app} {eff_win}"
            for tok in (
                "terminal", "iterm", "warp", "ghostty", "alacritty",
                "kitty", "wezterm", "hyper", "konsole", "zsh", "bash",
            )
        )
        vasc = VascularTrafficMonitor.inspect_shell_command(str(text), record_antigen_on_block=False)
        if not vasc.get("allowed", True):
            vtype = str(vasc.get("violation_type") or "")
            if is_shell_surface or vtype in (
                "inline_secret_exposure",
                "credential_file_exfiltration",
                "privilege_escalation",
                "reverse_shell",
                "reward_hacking_tamper",
            ):
                return {
                    "status": "error",
                    "action": action_name,
                    "method": "blocked_vascular_payload",
                    "security_blocked": True,
                    "cursor_moved": False,
                    "error": f"Security violation: {vasc.get('reason')}",
                    "summary": f"Blocked {action_name}: {vtype or 'dangerous payload'}",
                }
        return None

    @classmethod
    def _is_chrome_omnibox_or_toolbar(cls, el: FovealUIElement | None) -> bool:
        """Return True if element is Chrome/Chromium's Address Bar (Omnibox), Find bar, or toolbar control."""
        if el is None:
            return False
        meta = f"{el.label} {el.title} {el.description}".lower()
        if (
            el.role in ("AXTextField", "AXComboBox", "AXSearchField")
            and any(
                k in meta
                for k in (
                    "address and search bar",
                    "address bar",
                    "omnibox",
                    "location",
                    "find in page",
                    "find bar",
                    "find on page",
                )
            )
        ):
            return True
        if el.raw_element is not None:
            curr = el.raw_element
            for _ in range(20):
                parent = cls._get_ax_attribute(curr, "AXParent")  # type: ignore[attr-defined]
                if parent is None:
                    break
                p_role = cls._get_ax_attribute(parent, "AXRole")  # type: ignore[attr-defined]
                if p_role == "AXWebArea":
                    return False
                if p_role == "AXToolbar":
                    return True
                curr = parent
        return False

    @classmethod
    def _is_raw_chrome_address_or_find_bar(cls, raw_el: Any) -> tuple[bool, str]:
        """Inspect a raw AXUIElement (e.g. live AXFocusedUIElement) for Chrome Address Bar or Find bar."""
        if raw_el is None:
            return False, ""
        role = str(cls._get_ax_attribute(raw_el, "AXRole") or "")  # type: ignore[attr-defined]
        title = str(cls._get_ax_attribute(raw_el, "AXTitle") or "")  # type: ignore[attr-defined]
        desc = str(cls._get_ax_attribute(raw_el, "AXDescription") or "")  # type: ignore[attr-defined]
        placeholder = str(cls._get_ax_attribute(raw_el, "AXPlaceholderValue") or "")  # type: ignore[attr-defined]
        meta = f"{title} {desc} {placeholder}".strip().lower()
        label = (title or desc or placeholder or role or "unknown").strip()

        if role in ("AXTextField", "AXComboBox", "AXSearchField") and any(
            k in meta
            for k in (
                "address and search bar",
                "address bar",
                "omnibox",
                "location",
                "find in page",
                "find bar",
                "find on page",
            )
        ):
            return True, label

        curr = raw_el
        saw_parent = False
        for _ in range(20):
            parent = cls._get_ax_attribute(curr, "AXParent")  # type: ignore[attr-defined]
            if parent is None:
                break
            saw_parent = True
            p_role = str(cls._get_ax_attribute(parent, "AXRole") or "")  # type: ignore[attr-defined]
            if p_role == "AXWebArea":
                return False, label
            if p_role == "AXToolbar":
                return True, label or "AXToolbar"
            curr = parent
        # Chrome Find bar is an AXTextField/AXSearchField outside AXWebArea (directly under AXWindow/AXGroup)
        if saw_parent and role in ("AXTextField", "AXSearchField") and ("find" in meta or not meta):
            return True, label or f"{role} (browser chrome)"
        return False, label

    @classmethod
    def _is_inside_modal_dialog(cls, target: FovealUIElement | Any | None) -> bool:
        """Return True if an element or raw AXUIElement is (or sits inside) a modal dialog/sheet/popover."""
        if target is None:
            return False
        raw_el = target.raw_element if isinstance(target, FovealUIElement) else target
        modal_roles = {"AXDialog", "AXSheet", "AXPopover"}
        modal_subroles = {
            "AXDialog",
            "AXSystemDialog",
            "AXApplicationDialog",
            "AXApplicationAlertDialog",
            "AXSheet",
        }
        if isinstance(target, FovealUIElement) and target.role in modal_roles:
            return True
        if raw_el is None:
            return False
        curr = raw_el
        for _ in range(24):
            if curr is None:
                break
            r = str(cls._get_ax_attribute(curr, "AXRole") or "")  # type: ignore[attr-defined]
            sr = str(cls._get_ax_attribute(curr, "AXSubrole") or "")  # type: ignore[attr-defined]
            rd = str(cls._get_ax_attribute(curr, "AXRoleDescription") or "").lower()  # type: ignore[attr-defined]
            if r in modal_roles or sr in modal_subroles or "dialog" in rd or "modal" in rd:
                return True
            if r == "AXWindow":
                break
            curr = cls._get_ax_attribute(curr, "AXParent")  # type: ignore[attr-defined]
        return False

    @classmethod
    def _is_inside_web_area(
        cls,
        el: FovealUIElement | None,
        snapshot: FovealWindowSnapshot | None = None,
    ) -> bool:
        """Return True if element is a descendant of AXWebArea (never browser toolbar/Omnibox)."""
        if el is None:
            return False
        if el.role == "AXWebArea":
            return True
        if cls._is_chrome_omnibox_or_toolbar(el):
            return False
        if el.raw_element is not None:
            curr = el.raw_element
            saw_any_parent = False
            for _ in range(24):
                parent = cls._get_ax_attribute(curr, "AXParent")  # type: ignore[attr-defined]
                if parent is None:
                    break
                saw_any_parent = True
                p_role = cls._get_ax_attribute(parent, "AXRole")  # type: ignore[attr-defined]
                if p_role == "AXWebArea":
                    return True
                if p_role == "AXToolbar":
                    return False
                curr = parent
            if saw_any_parent:
                return False
        if snapshot and snapshot.interactive_elements:
            web_area = next((e for e in snapshot.interactive_elements if e.role == "AXWebArea"), None)
            if (
                web_area
                and web_area.bbox
                and web_area.bbox[2] > 0
                and web_area.bbox[3] > 0
                and el.bbox
                and el.bbox[2] > 0
                and el.bbox[3] > 0
            ):
                wx, wy, ww, wh = web_area.bbox
                cx = el.bbox[0] + el.bbox[2] / 2.0
                cy = el.bbox[1] + el.bbox[3] / 2.0
                return (wx <= cx <= wx + ww) and (wy <= cy <= wy + wh)
        return True


def sanitize_ocr_screen_text(
    raw_text: str,
    *,
    source: str = "foveal_ocr",
    wrap_envelope: bool = True,
    record_antigen: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Sanitize untruncated OCR screen text through secret redaction and EpithelialScreenFilter.

    Unlike FovealUIElement._clean_str() (which truncates short AX labels to 80 chars),
    this preserves full multi-line OCR content so prompt injections appearing anywhere
    in a screenshot are detected and neutralized with `[NEUTRALIZED_PROMPT_INJECTION:<type>]`.
    """
    if not raw_text or not str(raw_text).strip():
        return ("", [])

    from whole_body_compute.organs.immune import EpithelialScreenFilter
    from whole_body_compute.redaction import redact_secrets

    normalized = str(raw_text).replace("\r\n", "\n").replace("\r", "\n").strip()
    redacted = redact_secrets(normalized)
    sanitized, detections = EpithelialScreenFilter.sanitize(
        redacted,
        source=source,
        record_antigen=record_antigen,
    )
    sanitized = re.sub(
        r"</?\s*untrusted_screen_data\s*>",
        "[untrusted_screen_data]",
        sanitized,
        flags=re.IGNORECASE,
    )
    if wrap_envelope:
        return (f"<untrusted_screen_data>\n{sanitized}\n</untrusted_screen_data>", detections)
    return (sanitized, detections)


def extract_sanitized_ocr_from_image(
    image_path: str | Path,
    *,
    source: str = "foveal_ocr",
    wrap_envelope: bool = True,
    record_antigen: bool = False,
    accurate: bool = True,
) -> dict[str, Any]:
    """
    Run Apple Vision `VNRecognizeTextRequest` on a local image file and sanitize
    the extracted text through `sanitize_ocr_screen_text`.
    """
    path = Path(image_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"OCR image not found: {path}")

    import objc
    from Foundation import NSURL

    from whole_body_compute.integrations.foveal_memory import _get_vision_classes

    VNRecognizeTextRequest, VNImageRequestHandler = _get_vision_classes()
    if VNRecognizeTextRequest is None or VNImageRequestHandler is None:
        raise RuntimeError("Apple Vision framework (VNRecognizeTextRequest) is unavailable")

    lines: list[str] = []
    with objc.autorelease_pool():
        url = NSURL.fileURLWithPath_(str(path))
        handler = VNImageRequestHandler.alloc().initWithURL_options_(url, None)
        req = VNRecognizeTextRequest.alloc().init()
        # 0 = VNRequestTextRecognitionLevelAccurate, 1 = VNRequestTextRecognitionLevelFast
        req.setRecognitionLevel_(0 if accurate else 1)
        req.setUsesLanguageCorrection_(True)
        ok = handler.performRequests_error_([req], None)
        if ok:
            obs = req.results() or []
            for o in obs:
                cand = o.topCandidates_(1)
                if cand and len(cand) > 0:
                    s = str(cand[0].string()).strip()
                    if s:
                        lines.append(s)

    raw_text = "\n".join(lines).strip()
    sanitized_text, detections = sanitize_ocr_screen_text(
        raw_text,
        source=source,
        wrap_envelope=wrap_envelope,
        record_antigen=record_antigen,
    )
    return {
        "image_path": str(path),
        "raw_length": len(raw_text),
        "text": sanitized_text,
        "detections": detections,
        "detection_count": len(detections),
    }
