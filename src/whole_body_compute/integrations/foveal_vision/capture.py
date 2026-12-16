# ruff: noqa: BLE001, S110
"""AXUIElement DOM traversal, target app/window resolution, and OCR+DOM fusion."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from whole_body_compute.core.env import wbc_float_env

from .blindfold import check_live_app_vault_guard, make_blocked_snapshot
from .models import (
    INTERACTIVE_AX_ROLES,
    FovealUIElement,
    FovealWindowSnapshot,
    _facade_attr,
    logger,
)
from .telemetry import (
    check_non_gui_cli_skip,
    lookup_empty_dom_cache,
    resolve_screen_bridge_frame,
    update_empty_dom_cache,
)


class FovealCaptureMixin:
    """PyObjC ApplicationServices AXUIElement resolution, BFS capture, and window discovery."""

    @classmethod
    def _get_ax_attribute(cls, ax_elem: Any, attribute_name: str) -> Any:
        try:
            import ApplicationServices as AS

            err, val = AS.AXUIElementCopyAttributeValue(ax_elem, attribute_name, None)
            return val if err == 0 else None
        except Exception:
            return None

    @classmethod
    def _extract_bbox(cls, ax_elem: Any) -> tuple[float, float, float, float]:
        try:
            import ApplicationServices as AS

            pos_val = cls._get_ax_attribute(ax_elem, "AXPosition")
            sz_val = cls._get_ax_attribute(ax_elem, "AXSize")
            x = y = w = h = 0.0
            if pos_val:
                ok, pt = AS.AXValueGetValue(pos_val, AS.kAXValueCGPointType, None)
                if ok:
                    x, y = float(pt.x), float(pt.y)
            if sz_val:
                ok, sz = AS.AXValueGetValue(sz_val, AS.kAXValueCGSizeType, None)
                if ok:
                    w, h = float(sz.width), float(sz.height)
            return (round(x, 1), round(y, 1), round(w, 1), round(h, 1))
        except Exception:
            return (0.0, 0.0, 0.0, 0.0)

    @classmethod
    def _parse_ui_element(
        cls,
        ax_elem: Any,
        depth: int = 0,
        is_focused: bool | None = None,
    ) -> FovealUIElement | None:
        if ax_elem is None:
            return None
        role = str(cls._get_ax_attribute(ax_elem, "AXRole") or "")
        if not role:
            return None

        subrole = cls._get_ax_attribute(ax_elem, "AXSubrole")
        subrole_str = str(subrole).strip() if subrole else None
        title = cls._get_ax_attribute(ax_elem, "AXTitle")
        title_str = str(title).strip() if title is not None else ""
        desc = cls._get_ax_attribute(ax_elem, "AXDescription")
        desc_str = str(desc).strip() if desc is not None else ""
        val = cls._get_ax_attribute(ax_elem, "AXValue")
        val_str = str(val).strip() if isinstance(val, (str, int, float)) else ""

        label = title_str or desc_str or (val_str[:600] if role == "AXStaticText" else "") or (subrole_str or "")
        focused = is_focused if is_focused is not None else bool(cls._get_ax_attribute(ax_elem, "AXFocused"))
        enabled_val = cls._get_ax_attribute(ax_elem, "AXEnabled")
        enabled = True if enabled_val is None else bool(enabled_val)
        ident = cls._get_ax_attribute(ax_elem, "AXIdentifier")
        ident_str = str(ident).strip() if ident else None

        bbox = cls._extract_bbox(ax_elem)

        is_secure = False
        role_lower = role.lower()
        subrole_lower = (subrole_str or "").lower()
        if (
            role == "AXSecureTextField"
            or subrole_str == "AXSecureTextField"
            or "secure" in role_lower
            or "password" in role_lower
            or "secure" in subrole_lower
            or "password" in subrole_lower
        ):
            is_secure = True
            val_str = "[REDACTED_PASSWORD]"

        return FovealUIElement(
            role=role,
            label=label[:600],
            title=title_str[:600] if title_str else label[:600],
            description=desc_str[:600],
            value=val_str[:4000] if val_str else None,
            bbox=bbox,
            focused=focused,
            enabled=enabled,
            subrole=subrole_str,
            identifier=ident_str,
            depth=depth,
            is_secure=is_secure,
            raw_element=ax_elem,
        )

    @classmethod
    def resolve_target_app(
        cls,
        pid: int | None = None,
        app_name: str | None = None,
    ) -> tuple[int | None, str, str]:
        """Resolve target macOS application by PID or app name substring -> (pid, app_name, bundle_id)."""
        try:
            from AppKit import NSRunningApplication, NSWorkspace

            ws = NSWorkspace.sharedWorkspace()

            if pid is not None:
                try:
                    pid_int = int(pid)
                except (TypeError, ValueError):
                    return (0, "Unknown", "")
                if pid_int <= 0:
                    return (0, "Unknown", "")
                running = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid_int)
                if running:
                    name = str(running.localizedName() or f"PID-{pid_int}").strip()
                    bid = str(running.bundleIdentifier() or "").strip()
                    return (pid_int, name, bid)
                return (pid_int, f"PID-{pid_int}", "")

            if app_name:
                query = app_name.strip().lower()
                apps = list(ws.runningApplications())

                def _app_priority(a: Any) -> tuple[int, int]:
                    try:
                        policy = int(a.activationPolicy())
                    except Exception:
                        policy = 2
                    is_regular = 0 if policy == 0 else 1
                    try:
                        burl = str(a.bundleURL() or "").lower()
                    except Exception:
                        burl = ""
                    is_ext = 1 if ".appex" in burl else 0
                    return (is_regular, is_ext)

                apps.sort(key=_app_priority)

                for a in apps:
                    loc = str(a.localizedName() or "").strip().lower()
                    if loc == query:
                        return (int(a.processIdentifier()), str(a.localizedName()), str(a.bundleIdentifier() or ""))

                for a in apps:
                    loc = str(a.localizedName() or "").strip().lower()
                    if query in loc:
                        return (int(a.processIdentifier()), str(a.localizedName()), str(a.bundleIdentifier() or ""))

                for a in apps:
                    bid = str(a.bundleIdentifier() or "").strip().lower()
                    exec_name = ""
                    if a.executableURL():
                        exec_name = str(a.executableURL().lastPathComponent() or "").strip().lower()
                    if query in bid or (exec_name and query in exec_name):
                        return (int(a.processIdentifier()), str(a.localizedName() or exec_name), bid)

            front = ws.frontmostApplication()
            if front:
                return (
                    int(front.processIdentifier()),
                    str(front.localizedName() or "Unknown").strip(),
                    str(front.bundleIdentifier() or "").strip(),
                )
        except Exception as exc:
            logger.debug("resolve_target_app failed: %s", exc)

        return (pid or 0, app_name or "Unknown", "")

    @classmethod
    def find_target_windows(
        cls,
        ax_app: Any,
        title_query: str | None = None,
        include_floating: bool = False,
        include_status_bar: bool = False,
    ) -> list[Any]:
        """Locate target window(s) for the given AX application."""
        try:
            raw_wins = cls._get_ax_attribute(ax_app, "AXWindows") or []
            focused_win = cls._get_ax_attribute(ax_app, "AXFocusedWindow")
            main_win = cls._get_ax_attribute(ax_app, "AXMainWindow")

            all_candidates: list[Any] = []
            if focused_win:
                all_candidates.append(focused_win)
            if main_win and main_win not in all_candidates:
                all_candidates.append(main_win)
            for w in raw_wins:
                if w not in all_candidates:
                    all_candidates.append(w)

            extras_menu_bar = cls._get_ax_attribute(ax_app, "AXExtrasMenuBar")
            menu_bar = cls._get_ax_attribute(ax_app, "AXMenuBar")

            if include_status_bar:
                if extras_menu_bar and extras_menu_bar not in all_candidates:
                    all_candidates.append(extras_menu_bar)
                if menu_bar and menu_bar not in all_candidates:
                    all_candidates.append(menu_bar)

            if include_floating:
                app_children = cls._get_ax_attribute(ax_app, "AXChildren") or []
                for ch in app_children:
                    r = str(cls._get_ax_attribute(ch, "AXRole") or "")
                    sr = str(cls._get_ax_attribute(ch, "AXSubrole") or "")
                    if (
                        r in ("AXWindow", "AXDialog", "AXSheet", "AXPopover", "AXMenu")
                        or sr in ("AXFloatingWindow", "AXSystemDialog", "NSPanel", "AXDialog")
                    ) and ch not in all_candidates:
                        all_candidates.append(ch)

            if not all_candidates:
                if extras_menu_bar and extras_menu_bar not in all_candidates:
                    all_candidates.append(extras_menu_bar)
                if menu_bar and (include_status_bar or not extras_menu_bar) and menu_bar not in all_candidates:
                    all_candidates.append(menu_bar)
                app_children = cls._get_ax_attribute(ax_app, "AXChildren") or []
                for ch in app_children:
                    if ch not in all_candidates:
                        all_candidates.append(ch)

            if not title_query:
                return all_candidates if all_candidates else []

            q = title_query.strip().lower()
            matched: list[Any] = []
            for w in all_candidates:
                title = str(cls._get_ax_attribute(w, "AXTitle") or "").lower()
                doc = str(cls._get_ax_attribute(w, "AXDocument") or "").lower()
                desc = str(cls._get_ax_attribute(w, "AXDescription") or "").lower()
                if q in title or q in doc or q in desc:
                    matched.append(w)
                    continue

                children = cls._get_ax_attribute(w, "AXChildren") or []
                for ch in children:
                    ch_title = str(cls._get_ax_attribute(ch, "AXTitle") or "").lower()
                    ch_desc = str(cls._get_ax_attribute(ch, "AXDescription") or "").lower()
                    ch_val = str(cls._get_ax_attribute(ch, "AXValue") or "").lower()
                    if q in ch_title or q in ch_desc or q in ch_val:
                        matched.append(w)
                        break

            return matched if matched else all_candidates
        except Exception as exc:
            logger.debug("find_target_windows failed: %s", exc)
            return []

    @classmethod
    def _is_empty_or_only_window_controls(cls, elems: list[FovealUIElement]) -> bool:
        """Detect empty DOM or unhydrated Electron/Chromium shell-only elements."""
        if not elems:
            return True
        window_control_subroles = {"AXCloseButton", "AXFullScreenButton", "AXMinimizeButton", "AXZoomButton"}
        window_control_roles = {"AXWindow"}
        meaningful = [
            e for e in elems
            if e.subrole not in window_control_subroles and e.role not in window_control_roles
        ]
        if len(meaningful) == 0:
            return True
        shell_roles = {"AXGroup", "AXSplitGroup", "AXUnknown", "AXScrollArea"}
        if len(meaningful) <= 2 and all(e.role in shell_roles for e in meaningful):
            return True
        return all(e.role in shell_roles for e in meaningful)

    @classmethod
    def _bfs_traverse_ax_windows(
        cls,
        wins: list[Any],
        *,
        max_elements: int,
        max_depth: int,
        filter_query: str | None,
    ) -> list[FovealUIElement]:
        """Breadth-first AXUIElement traversal with Electron/Chromium awakening and budget guard."""
        import ApplicationServices as AS

        discovered: list[FovealUIElement] = []
        queue = deque([(w, 0) for w in wins])
        seen_labels: set[tuple[str, str, tuple[float, float, float, float]]] = set()

        budget_ms = wbc_float_env("WBC_FOVEAL_TRAVERSE_BUDGET_MS", default=350.0)
        deadline_ts = time.perf_counter() + max(0.05, budget_ms / 1000.0)
        visited_nodes = 0

        while queue and len(discovered) < max_elements:
            visited_nodes += 1
            if visited_nodes % 8 == 0 and time.perf_counter() >= deadline_ts:
                break
            curr, depth = queue.popleft()
            if depth > max_depth:
                continue

            try:
                if depth <= 4:
                    AS.AXUIElementSetAttributeValue(curr, "AXManualAccessibility", True)
                    AS.AXUIElementSetAttributeValue(curr, "AXEnhancedUserInterface", True)
                else:
                    role_curr = cls._get_ax_attribute(curr, "AXRole")
                    if role_curr in ("AXWebArea", "AXGroup", "AXScrollArea", "AXSplitGroup"):
                        AS.AXUIElementSetAttributeValue(curr, "AXManualAccessibility", True)
                        AS.AXUIElementSetAttributeValue(curr, "AXEnhancedUserInterface", True)
            except Exception:
                pass

            parsed = cls._parse_ui_element(curr, depth=depth)
            is_placeholder_or_shim = False
            if parsed:
                cand_names = {parsed.title, parsed.label, parsed.description, parsed.subrole}
                if cand_names & {"AXEmptyGroup", "AXApplicationStatus", "AXLandmarkMain", "Notifications"} or (0.0 < parsed.bbox[2] <= 3.0 or 0.0 < parsed.bbox[3] <= 3.0) or (
                    parsed.role in ("AXGroup", "AXGenericElement")
                    and (parsed.bbox[2] <= 3.0 or parsed.bbox[3] <= 3.0)
                ):
                    is_placeholder_or_shim = True

            is_interactive = parsed and not is_placeholder_or_shim and (
                parsed.role in INTERACTIVE_AX_ROLES
                or (
                    parsed.role in ("AXGroup", "AXGenericElement", "AXImage", "AXRadioGroup")
                    and bool(parsed.label or parsed.description or parsed.value)
                )
            )
            if parsed and is_interactive:
                label_key = (parsed.role, parsed.label, parsed.bbox)
                has_text = bool(parsed.label or parsed.value or parsed.focused)

                matches_filter = True
                if filter_query:
                    fq = filter_query.lower()
                    c_str = f"{parsed.role} {parsed.label} {parsed.title} {parsed.value or ''} {parsed.description}".lower()
                    matches_filter = fq in c_str

                if parsed.role in ("AXStaticText", "AXHeading") and not parsed.label.strip():
                    has_text = False

                if label_key not in seen_labels and has_text and matches_filter:
                    seen_labels.add(label_key)
                    discovered.append(parsed)

            children = cls._get_ax_attribute(curr, "AXChildren")
            if not children:
                children = (
                    cls._get_ax_attribute(curr, "AXVisibleChildren")
                    or cls._get_ax_attribute(curr, "AXContents")
                    or cls._get_ax_attribute(curr, "AXChildrenInNavigationOrder")
                )
            if children:
                for ch in children:
                    if len(discovered) >= max_elements:
                        break
                    queue.append((ch, depth + 1))

        return discovered

    @classmethod
    def _collect_elements_with_hydration_retry(
        cls,
        ax_app: Any,
        target_wins: list[Any],
        *,
        window_title_query: str | None,
        include_floating: bool,
        include_status_bar: bool,
        max_elements: int,
        max_depth: int,
        filter_query: str | None,
        t0: float,
    ) -> list[FovealUIElement]:
        """Run BFS traversal with lazy Electron/Chromium retry and menu-bar fallback."""
        import ApplicationServices as AS

        elems = cls._bfs_traverse_ax_windows(
            target_wins,
            max_elements=max_elements,
            max_depth=max_depth,
            filter_query=filter_query,
        )
        if cls._is_empty_or_only_window_controls(elems) and (time.perf_counter() - t0) < 0.45:
            for retry_delay in (0.12,):
                time.sleep(retry_delay)
                target_wins = cls.find_target_windows(
                    ax_app,
                    title_query=window_title_query,
                    include_floating=include_floating,
                    include_status_bar=include_status_bar,
                )
                for w in target_wins:
                    try:
                        AS.AXUIElementSetAttributeValue(w, "AXManualAccessibility", True)
                        AS.AXUIElementSetAttributeValue(w, "AXEnhancedUserInterface", True)
                    except Exception:
                        pass
                retry_elems = cls._bfs_traverse_ax_windows(
                    target_wins,
                    max_elements=max_elements,
                    max_depth=max_depth,
                    filter_query=filter_query,
                )
                if len(retry_elems) > len(elems) or not cls._is_empty_or_only_window_controls(retry_elems):
                    elems = retry_elems
                if not cls._is_empty_or_only_window_controls(elems):
                    break

        if not elems:
            fallback_wins = []
            extras_mb = cls._get_ax_attribute(ax_app, "AXExtrasMenuBar")
            if extras_mb and extras_mb not in fallback_wins:
                fallback_wins.append(extras_mb)
            if include_status_bar:
                mb = cls._get_ax_attribute(ax_app, "AXMenuBar")
                if mb and mb not in fallback_wins:
                    fallback_wins.append(mb)
            app_ch = cls._get_ax_attribute(ax_app, "AXChildren") or []
            for ch in app_ch:
                if ch not in fallback_wins:
                    fallback_wins.append(ch)
            if fallback_wins:
                elems = cls._bfs_traverse_ax_windows(
                    fallback_wins,
                    max_elements=max_elements,
                    max_depth=max_depth,
                    filter_query=filter_query,
                )
        return elems

    @classmethod
    def _capture_ax_dom(
        cls,
        *,
        pid: int | None,
        app_name: str | None,
        window_title_query: str | None,
        max_elements: int,
        max_depth: int,
        capture_screen: bool,
        filter_query: str | None,
        include_floating: bool,
        include_status_bar: bool,
        has_actuation_req: bool,
        record_telemetry: bool,
        t0: float,
    ) -> tuple[FovealWindowSnapshot | None, bool]:
        """
        Resolve target app, enforce blindfold & empty-DOM TTL cache, unlock AX tree,
        traverse elements, and return (snapshot, is_terminal_early_return).
        """
        import ApplicationServices as AS

        from whole_body_compute.integrations.ambient_discovery import (
            AmbientPrivacyGuard,
        )
        from whole_body_compute.integrations.foveal_memory import (
            resolve_direct_headless_route,
        )

        app_pid, resolved_app_name, bundle_id = cls.resolve_target_app(pid=pid, app_name=app_name)
        if not app_pid:
            return FovealWindowSnapshot(
                app_name="Unknown", bundle_id="", pid=0, window_title="",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            ), True

        cli_snap = check_non_gui_cli_skip(
            app_pid=app_pid,
            resolved_app_name=resolved_app_name,
            bundle_id=bundle_id,
            include_status_bar=include_status_bar,
            record_telemetry=record_telemetry,
            t0=t0,
        )
        if cli_snap is not None:
            return cli_snap, True

        cached_snap = lookup_empty_dom_cache(
            cls,
            app_pid=app_pid,
            resolved_app_name=resolved_app_name,
            bundle_id=bundle_id,
            window_title_query=window_title_query,
            filter_query=filter_query,
            include_floating=include_floating,
            include_status_bar=include_status_bar,
            has_actuation_req=has_actuation_req,
            record_telemetry=record_telemetry,
            t0=t0,
        )
        if cached_snap is not None:
            return cached_snap, True

        vault_snap = check_live_app_vault_guard(resolved_app_name, bundle_id, app_pid, t0)
        if vault_snap is not None:
            return vault_snap, True

        ax_app = AS.AXUIElementCreateApplication(app_pid)
        if ax_app is None:
            return FovealWindowSnapshot(
                app_name=resolved_app_name, bundle_id=bundle_id, pid=app_pid, window_title="",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            ), True

        low_app_bundle = f"{resolved_app_name} {bundle_id}".lower()
        is_chromium_browser = any(
            tok in low_app_bundle
            for tok in (
                "chrome", "chromium", "brave", "edgemac", "microsoft edge",
                "company.thebrowser", "arc", "vivaldi", "opera", "comet",
            )
        )
        restore_chromium_ax_app = None
        if is_chromium_browser:
            try:
                if not bool(cls._get_ax_attribute(ax_app, "AXEnhancedUserInterface")):
                    restore_chromium_ax_app = ax_app
            except Exception:
                restore_chromium_ax_app = ax_app

        try:
            for attr_name in ("AXManualAccessibility", "AXEnhancedUserInterface"):
                try:
                    AS.AXUIElementSetAttributeValue(ax_app, attr_name, True)
                except Exception:
                    pass

            raw_focused = cls._get_ax_attribute(ax_app, "AXFocusedUIElement")
            focused_elem = cls._parse_ui_element(raw_focused, depth=0, is_focused=True)

            target_wins = cls.find_target_windows(
                ax_app,
                title_query=window_title_query,
                include_floating=include_floating,
                include_status_bar=include_status_bar,
            )
            for w in target_wins:
                try:
                    AS.AXUIElementSetAttributeValue(w, "AXManualAccessibility", True)
                    AS.AXUIElementSetAttributeValue(w, "AXEnhancedUserInterface", True)
                except Exception:
                    pass

            window_title = ""
            window_bbox = (0.0, 0.0, 0.0, 0.0)
            if target_wins:
                primary_win = target_wins[0]
                window_title = str(cls._get_ax_attribute(primary_win, "AXTitle") or "").strip()
                window_bbox = cls._extract_bbox(primary_win)

            sens_live, sens_live_reason = AmbientPrivacyGuard.is_sensitive_origin(window_title=window_title)
            if sens_live:
                return make_blocked_snapshot(
                    app_name=resolved_app_name,
                    bundle_id=bundle_id,
                    pid=app_pid,
                    window_title="[BLOCKED_SENSITIVE_ORIGIN]",
                    headless_route=f"BLOCKED: {sens_live_reason}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                ), True

            headless_route = resolve_direct_headless_route(resolved_app_name, window_title)
            interactive_elems = cls._collect_elements_with_hydration_retry(
                ax_app,
                target_wins,
                window_title_query=window_title_query,
                include_floating=include_floating,
                include_status_bar=include_status_bar,
                max_elements=max_elements,
                max_depth=max_depth,
                filter_query=filter_query,
                t0=t0,
            )

            for idx, el in enumerate(interactive_elems, 1):
                el.id = f"e{idx}"

            update_empty_dom_cache(
                cls,
                app_pid=app_pid,
                window_title_query=window_title_query,
                filter_query=filter_query,
                include_floating=include_floating,
                include_status_bar=include_status_bar,
                is_empty=(not interactive_elems and focused_elem is None),
                window_title=window_title,
                window_bbox=window_bbox,
                headless_route=headless_route,
            )

            frame_path, latest_frame_path = resolve_screen_bridge_frame(capture_screen)

            snap = FovealWindowSnapshot(
                app_name=resolved_app_name,
                bundle_id=bundle_id,
                pid=app_pid,
                window_title=window_title,
                window_bbox=window_bbox,
                focused_element=focused_elem,
                interactive_elements=interactive_elems,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                headless_route=headless_route,
                frame_path=frame_path,
                latest_frame_path=latest_frame_path,
                filter_query=filter_query,
            )
            return snap, False
        finally:
            if restore_chromium_ax_app is not None:
                try:
                    AS.AXUIElementSetAttributeValue(restore_chromium_ax_app, "AXEnhancedUserInterface", False)
                except Exception:
                    pass


def build_foveal_screen_context(
    ocr_context: str = "",
    include_foveal_dom: bool = True,
    max_elements: int = 15,
) -> str:
    """Combine episodic OCR context with sub-5ms interactive Foveal Vision DOM."""
    from .blindfold import sanitize_ocr_screen_text

    san_fn = _facade_attr("sanitize_ocr_screen_text", sanitize_ocr_screen_text)
    blocks: list[str] = []
    if ocr_context and ocr_context.strip():
        if "<untrusted_screen_data>" in ocr_context:
            blocks.append(ocr_context.strip())
        else:
            sanitized_ocr, _ = san_fn(
                ocr_context,
                source="foveal_ocr",
                wrap_envelope=True,
                record_antigen=False,
            )
            if sanitized_ocr:
                blocks.append(sanitized_ocr)

    if include_foveal_dom:
        cap_fn = _facade_attr("capture_foveal_snapshot", None)
        if cap_fn is None:
            from .engine import capture_foveal_snapshot as cap_fn
        snapshot = cap_fn(max_elements=max_elements)
        if snapshot.app_name and snapshot.app_name != "Unknown":
            blocks.append(snapshot.to_context_block(max_elements=max_elements))

    return "\n\n".join(blocks).strip()
