# ruff: noqa: BLE001, S110
"""Compound macro chains (`execute_chain`), file attachment, and Chromium background DOM."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_env

from .models import FovealUIElement, FovealWindowSnapshot


class FovealChainMixin:
    """Chromium background AppleScript/JS DOM actuation, NSOpenPanel attach, and compound chains."""

    @classmethod
    def _chrome_background_dom_actuate(
        cls,
        op: str,
        element: FovealUIElement | None = None,
        snapshot: FovealWindowSnapshot | None = None,
        app_name: str | None = None,
        window_title: str | None = None,
        label_override: str | None = None,
        screen_xy: tuple[float, float] | None = None,
        direction: str = "down",
        amount: int = 5,
        text_value: str | None = None,
        scroll_modal: bool = False,
    ) -> dict[str, Any]:
        """
        Zero-cursor, zero-focus-steal DOM actuation inside a background Chromium tab
        via AppleScript `execute t javascript ...` (never calls `activate` or touches HID cursor).
        """
        raw_app = app_name or (snapshot.app_name if snapshot else None)
        browser_app = cls._resolve_chromium_app_name(raw_app)  # type: ignore[attr-defined]
        if not browser_app:
            return {"ok": False, "reason": "not_chromium"}

        raw_title = (window_title or (snapshot.window_title if snapshot else "") or "").strip()
        title_query = re.sub(
            r"\s*(?:-|\u2013|\u2014)\s*(Google Chrome|Brave|Microsoft Edge|Vivaldi|Chromium).*$",
            "",
            raw_title,
            flags=re.IGNORECASE,
        ).strip()

        label = (
            label_override
            if label_override is not None
            else ((element.label or element.title or element.description or "") if element else "")
        ).strip()
        win_bbox = list(snapshot.window_bbox) if snapshot else [0.0, 0.0, 0.0, 0.0]
        payload = {
            "op": op,
            "label": label,
            "role": element.role if element else "",
            "screenXY": list(screen_xy) if screen_xy else None,
            "winBBox": win_bbox,
            "direction": direction,
            "amount": int(amount),
            "textValue": text_value,
            "scrollModal": bool(scroll_modal),
        }
        js_code = (
            "(function(){"
            f"const p = {json.dumps(payload)};"
            "function findEl(q){"
            "  if(!q) return null;"
            "  const ql = q.toLowerCase();"
            "  const sel = 'button,a,[role=\"button\"],[role=\"tab\"],[role=\"menuitem\"],[role=\"option\"],[role=\"checkbox\"],[role=\"switch\"],[role=\"link\"],input,textarea,select,summary,label,[tabindex]';"
            "  const nodes = Array.from(document.querySelectorAll(sel));"
            "  let best = null; let bestScore = 999999999;"
            "  for(const el of nodes){"
            "    const r = el.getBoundingClientRect();"
            "    if(r.width <= 0 || r.height <= 0) continue;"
            "    const attrs = [el.getAttribute('aria-label'), el.getAttribute('title'), el.getAttribute('placeholder'), el.getAttribute('name'), el.innerText, el.textContent, el.value];"
            "    for(const raw of attrs){"
            "      if(!raw) continue;"
            "      const s = String(raw).trim();"
            "      if(!s) continue;"
            "      const sl = s.toLowerCase();"
            "      if(sl === ql){ return el; }"
            "      if(sl.includes(ql)){"
            "        const area = r.width * r.height + s.length * 10;"
            "        if(area < bestScore){ bestScore = area; best = el; }"
            "      }"
            "    }"
            "  }"
            "  return best;"
            "}"
            "if(p.op === 'scroll'){"
            "  const dy = (p.direction === 'down' || p.direction === 'bottom') ? (p.direction === 'bottom' ? 2400 : p.amount * 120) : (p.direction === 'top' ? -2400 : -p.amount * 120);"
            "  if(p.scrollModal){"
            "    let bestModalSc = null; let bestModalArea = 0;"
            "    const modals = document.querySelectorAll('[role=\"dialog\"],dialog,[aria-modal=\"true\"],[class*=\"modal\"],[class*=\"dialog\"]');"
            "    for(const m of modals){"
            "      const mr = m.getBoundingClientRect();"
            "      if(mr.width <= 0 || mr.height <= 0) continue;"
            "      const cands = [m].concat(Array.from(m.querySelectorAll('div,section,main,form,ul,[role=\"document\"]')));"
            "      for(const c of cands){"
            "        if(c.scrollHeight > c.clientHeight + 10){"
            "          const oy = window.getComputedStyle(c).overflowY;"
            "          if(oy === 'auto' || oy === 'scroll' || oy === 'overlay'){"
            "            const a = c.clientWidth * c.clientHeight;"
            "            if(a > bestModalArea){ bestModalArea = a; bestModalSc = c; }"
            "          }"
            "        }"
            "      }"
            "    }"
            "    if(bestModalSc){ bestModalSc.scrollTop += dy; return 'scrolled_bg_dom'; }"
            "  }"
            "  const prevY = window.scrollY;"
            "  window.scrollBy({top: dy, behavior: 'instant'});"
            "  if(window.scrollY === prevY){"
            "    let bestSc = null; let bestArea = 0;"
            "    for(const c of document.querySelectorAll('main,section,div,[role=\"main\"]')){"
            "      if(c.scrollHeight > c.clientHeight + 10){"
            "        const oy = window.getComputedStyle(c).overflowY;"
            "        if(oy === 'auto' || oy === 'scroll' || oy === 'overlay'){"
            "          const a = c.clientWidth * c.clientHeight;"
            "          if(a > bestArea){ bestArea = a; bestSc = c; }"
            "        }"
            "      }"
            "    }"
            "    if(bestSc){ bestSc.scrollTop += dy; }"
            "  }"
            "  return 'scrolled_bg_dom';"
            "}"
            "let el = null;"
            "if(p.op === 'click_point' && p.screenXY && p.winBBox && p.winBBox[2] > 0){"
            "  const chromeTop = Math.max(0, p.winBBox[3] - window.innerHeight);"
            "  const rx = p.screenXY[0] - p.winBBox[0];"
            "  const ry = p.screenXY[1] - (p.winBBox[1] + chromeTop);"
            "  if(rx >= 0 && ry >= 0 && rx <= window.innerWidth && ry <= window.innerHeight){"
            "    el = document.elementFromPoint(rx, ry);"
            "  }"
            "} else {"
            "  el = findEl(p.label);"
            "}"
            "if(!el) return 'not_found';"
            "const elType = String(el.getAttribute('type') || el.type || '').toLowerCase();"
            "const elAuto = String(el.getAttribute('autocomplete') || '').toLowerCase();"
            "if(elType === 'password' || elAuto === 'current-password' || elAuto === 'new-password'){"
            "  return 'blocked_password_field';"
            "}"
            "if(typeof el.scrollIntoView === 'function') el.scrollIntoView({block:'nearest', inline:'nearest'});"
            "const rect = el.getBoundingClientRect();"
            "const cx = rect.left + rect.width / 2; const cy = rect.top + rect.height / 2;"
            "const evInit = {bubbles: true, cancelable: true, view: window, clientX: cx, clientY: cy};"
            "if(p.op === 'hover'){"
            "  el.dispatchEvent(new PointerEvent('pointerover', evInit));"
            "  el.dispatchEvent(new MouseEvent('mouseover', evInit));"
            "  el.dispatchEvent(new PointerEvent('pointerenter', Object.assign({}, evInit, {bubbles: false})));"
            "  el.dispatchEvent(new MouseEvent('mouseenter', Object.assign({}, evInit, {bubbles: false})));"
            "  return 'hovered_bg_dom';"
            "}"
            "if(p.op === 'contextmenu'){"
            "  el.dispatchEvent(new MouseEvent('contextmenu', Object.assign({}, evInit, {button: 2, buttons: 2})));"
            "  return 'contextmenu_bg_dom';"
            "}"
            "if(p.op === 'dblclick'){"
            "  for(const detail of [1, 2]){"
            "    const dEv = Object.assign({}, evInit, {detail, button: 0, buttons: 1});"
            "    el.dispatchEvent(new PointerEvent('pointerdown', dEv));"
            "    el.dispatchEvent(new MouseEvent('mousedown', dEv));"
            "    el.dispatchEvent(new PointerEvent('pointerup', Object.assign({}, evInit, {detail, button: 0, buttons: 0})));"
            "    el.dispatchEvent(new MouseEvent('mouseup', Object.assign({}, evInit, {detail, button: 0, buttons: 0})));"
            "    el.dispatchEvent(new MouseEvent('click', Object.assign({}, evInit, {detail, button: 0, buttons: 0})));"
            "  }"
            "  el.dispatchEvent(new MouseEvent('dblclick', Object.assign({}, evInit, {detail: 2, button: 0, buttons: 0})));"
            "  return 'dblclicked_bg_dom';"
            "}"
            "if(p.op === 'input' && p.textValue !== null){"
            "  el.focus();"
            "  const proto = el.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;"
            "  const desc = proto ? Object.getOwnPropertyDescriptor(proto, 'value') : null;"
            "  if(desc && desc.set){ desc.set.call(el, p.textValue); } else { el.value = p.textValue; }"
            "  el.dispatchEvent(new InputEvent('input', {bubbles: true, data: p.textValue, inputType: 'insertText'}));"
            "  el.dispatchEvent(new Event('change', {bubbles: true}));"
            "  return 'input_bg_dom';"
            "}"
            "el.dispatchEvent(new PointerEvent('pointerdown', evInit));"
            "el.dispatchEvent(new MouseEvent('mousedown', evInit));"
            "el.dispatchEvent(new PointerEvent('pointerup', evInit));"
            "el.dispatchEvent(new MouseEvent('mouseup', evInit));"
            "if(typeof el.click === 'function'){ el.click(); } else { el.dispatchEvent(new MouseEvent('click', evInit)); }"
            "return 'clicked_bg_dom';"
            "})()"
        )
        applescript = (
            "on isSensitiveTab(tTitle, tUrl)\n"
            '    set combined to (tTitle & " " & tUrl)\n'
            '    repeat with pat in {"1password.com", "bitwarden.com", "lastpass.com", "app.dashlane.com", "nordpass.com", "console.aws.amazon.com/iam", "signin.aws.amazon.com"}\n'
            "        if combined contains (pat as text) then return true\n"
            "    end repeat\n"
            "    return false\n"
            "end isSensitiveTab\n"
            "on run argv\n"
            "    set titleQuery to item 2 of argv\n"
            "    set jsCode to item 3 of argv\n"
            f'    tell application "{browser_app}"\n'
            '        if (count of windows) is 0 then return "no_window"\n'
            '        if titleQuery is not "" then\n'
            "            repeat with w in windows\n"
            "                repeat with t in tabs of w\n"
            "                    set tTitle to (title of t as text)\n"
            "                    set tUrl to (URL of t as text)\n"
            "                    if (tTitle contains titleQuery) or (tUrl contains titleQuery) then\n"
            '                        if my isSensitiveTab(tTitle, tUrl) then return "blocked_sensitive_origin"\n'
            "                        return (execute t javascript jsCode) as text\n"
            "                    end if\n"
            "                end repeat\n"
            "            end repeat\n"
            '            return "tab_not_found"\n'
            "        end if\n"
            "        set actTab to active tab of front window\n"
            "        if my isSensitiveTab((title of actTab as text), (URL of actTab as text)) then return \"blocked_sensitive_origin\"\n"
            "        return (execute actTab javascript jsCode) as text\n"
            "    end tell\n"
            "end run\n"
        )
        try:
            proc = subprocess.run(
                ["osascript", "-", browser_app, title_query, js_code],
                input=applescript,
                text=True,
                capture_output=True,
                check=False,
                timeout=1.5,
            )
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if proc.returncode == 0 and out in (
                "clicked_bg_dom",
                "dblclicked_bg_dom",
                "hovered_bg_dom",
                "contextmenu_bg_dom",
                "scrolled_bg_dom",
                "input_bg_dom",
            ):
                return {"ok": True, "result": out, "browser": browser_app}
            hint = ""
            if "Allow JavaScript from Apple Events" in err:
                hint = " (Enable Chrome: View > Developer > Allow JavaScript from Apple Events for background DOM clicks)"
            return {"ok": False, "reason": out or err or "failed", "hint": hint}
        except Exception as exc:
            return {"ok": False, "reason": str(exc), "hint": ""}

    @classmethod
    def _has_open_file_dialog_sheet(
        cls,
        pid: int | None = None,
        snapshot: FovealWindowSnapshot | None = None,
    ) -> bool | None:
        """
        Verify an macOS NSOpenPanel / AXSheet file dialog is actually open before firing Cmd+Shift+G.
        Returns True if an open sheet/dialog is detected, False if live AX windows exist with NO
        open panel/sheet, or None if live AX inspection is unavailable (e.g. headless/mock tests).
        """
        eff_pid = pid if pid is not None else (snapshot.pid if snapshot and snapshot.pid else None)
        if not eff_pid or int(eff_pid) <= 0:
            return None
        try:
            import ApplicationServices as AS
        except Exception:
            return None

        try:
            ax_app = AS.AXUIElementCreateApplication(int(eff_pid))
            windows = cls._get_ax_attribute(ax_app, "AXWindows")  # type: ignore[attr-defined]
            focused_win = cls._get_ax_attribute(ax_app, "AXFocusedWindow")  # type: ignore[attr-defined]
            win_list: list[Any] = []
            if focused_win is not None:
                win_list.append(focused_win)
            if isinstance(windows, (list, tuple)):
                for w in windows:
                    if w is not None and w not in win_list:
                        win_list.append(w)
            if not win_list:
                return None

            dialog_subroles = {"AXDialog", "AXSystemDialog", "AXSheet", "AXOpenPanel"}
            for w in win_list:
                w_role = str(cls._get_ax_attribute(w, "AXRole") or "")  # type: ignore[attr-defined]
                w_sub = str(cls._get_ax_attribute(w, "AXSubrole") or "")  # type: ignore[attr-defined]
                w_title = str(cls._get_ax_attribute(w, "AXTitle") or "").strip().lower()  # type: ignore[attr-defined]
                if w_role in ("AXSheet", "AXDialog") or w_sub in dialog_subroles:
                    return True
                if any(k in w_title for k in ("open", "choose", "select file", "attach")):
                    return True
                sheets = cls._get_ax_attribute(w, "AXSheets")  # type: ignore[attr-defined]
                if isinstance(sheets, (list, tuple)) and len(sheets) > 0:
                    return True
                children = cls._get_ax_attribute(w, "AXChildren")  # type: ignore[attr-defined]
                if isinstance(children, (list, tuple)):
                    for ch in children[:25]:
                        ch_role = str(cls._get_ax_attribute(ch, "AXRole") or "")  # type: ignore[attr-defined]
                        ch_sub = str(cls._get_ax_attribute(ch, "AXSubrole") or "")  # type: ignore[attr-defined]
                        if ch_role in ("AXSheet", "AXDialog") or ch_sub in dialog_subroles:
                            return True
            return False
        except Exception:
            return None

    @classmethod
    def attach_file(
        cls,
        file_path: str,
        app_name: str | None = None,
        pid: int | None = None,
        window_title: str | None = None,
        trigger_target: str | None = None,
        snapshot: FovealWindowSnapshot | None = None,
    ) -> dict[str, Any]:
        """Execute deterministic macOS NSOpenPanel file attachment sequence."""
        from whole_body_compute.organs.immune import _is_sensitive_credential_path

        target_pid = snapshot.pid if snapshot and snapshot.pid else pid
        target_app = snapshot.app_name if snapshot and snapshot.app_name else app_name
        target_win = snapshot.window_title if snapshot and snapshot.window_title else window_title

        sec_err = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "attach_file",
            app_name=target_app,
            window_title=target_win,
            snapshot=snapshot,
            pid=target_pid,
        )
        if sec_err is not None:
            return sec_err

        raw_fp = str(file_path or "")
        if not raw_fp.strip() or any(ch in raw_fp for ch in ("\x00", "\r", "\n")):
            return {
                "status": "error",
                "action": "attach_file",
                "error": "Invalid file path: empty or contains control/newline characters",
                "summary": "Blocked attach_file: invalid path characters",
            }

        expanded_fp = Path(raw_fp).expanduser()
        resolved_obj = expanded_fp.resolve()
        resolved_path = str(resolved_obj)
        if any(ch in resolved_path for ch in ("\x00", "\r", "\n")):
            return {
                "status": "error",
                "action": "attach_file",
                "error": "Resolved file path contains forbidden control/newline characters",
                "summary": "Blocked attach_file: resolved path contains control characters",
            }

        sens_hit = _is_sensitive_credential_path(raw_fp, resolved_path=resolved_path)
        if sens_hit:
            return {
                "status": "error",
                "action": "attach_file",
                "method": "blocked_secret_blindfold",
                "security_blocked": True,
                "cursor_moved": False,
                "error": f"Security violation: Refusing to attach sensitive credential file '{sens_hit}'",
                "summary": f"Blocked attach_file: sensitive file '{sens_hit}'",
            }

        if not resolved_obj.is_file():
            return {
                "status": "error",
                "action": "attach_file",
                "file_path": resolved_path,
                "error": f"Attachment target '{resolved_path}' does not exist or is not a regular file",
                "summary": "Blocked attach_file: target is not an existing regular file",
            }

        # Direct Chrome DevTools Protocol (CDP) upload for Chrome/Chromium:
        # bypasses macOS NSOpenPanel & Cmd+Shift+G (which collides with Chrome's Find bar & Spotlight).
        chromium_app = cls._resolve_chromium_app_name(target_app)  # type: ignore[attr-defined]
        if chromium_app:
            from .cdp_upload import cdp_attach_file

            trigger_fn = None
            if trigger_target:
                def trigger_fn() -> Any:
                    return cls.click_element(  # type: ignore[attr-defined]
                        trigger_target,
                        snapshot=snapshot,
                        app_name=target_app,
                        window_title=target_win,
                    )

            cdp_res = cdp_attach_file(
                resolved_path,
                window_title=target_win,
                app_name=chromium_app,
                trigger_fn=trigger_fn,
            )
            if cdp_res.get("security_blocked"):
                return {
                    "status": "error",
                    "action": "attach_file",
                    "method": "blocked_sensitive_origin",
                    "security_blocked": True,
                    "cursor_moved": False,
                    "file_path": resolved_path,
                    "error": cdp_res.get("error", "Security violation: sensitive origin"),
                    "summary": f"Blocked Chrome CDP attach: {cdp_res.get('error', 'sensitive origin')}",
                }
            if cdp_res.get("ok"):
                post_snap, tactile_delta = cls._capture_post_snapshot_and_delta(  # type: ignore[attr-defined]
                    snapshot,
                    target_pid=target_pid,
                    target_app=target_app,
                    target_win=target_win,
                    default_if_no_baseline={"verified": True, "delta_count": 0},
                )
                cdp_method = str(cdp_res.get("method") or "cdp_dom_setFileInputFiles")
                lat_ms = cdp_res.get("latency_ms", 0.0)
                return {
                    "status": "success",
                    "action": "attach_file",
                    "method": cdp_method,
                    "file_path": resolved_path,
                    "cursor_moved": False,
                    "focus_stolen": False,
                    "latency_ms": lat_ms,
                    "cdp": cdp_res,
                    "actions": [
                        {
                            "status": "success",
                            "action": "cdp_attach",
                            "method": cdp_method,
                            "path": resolved_path,
                            "latency_ms": lat_ms,
                            "summary": f"Uploaded '{resolved_path}' via Chrome CDP ({cdp_method})",
                        }
                    ],
                    "summary": f"Attached file '{resolved_path}' via Chrome CDP ({cdp_method}, {lat_ms}ms, 0 focus steal)",
                    "tactile_delta": tactile_delta,
                    "post_snapshot": post_snap.to_dict() if post_snap else None,
                }
            return {
                "status": "error",
                "action": "attach_file",
                "method": str(cdp_res.get("reason") or "cdp_error"),
                "file_path": resolved_path,
                "cursor_moved": False,
                "focus_stolen": False,
                "cdp": cdp_res,
                "error": str(cdp_res.get("error") or "Chrome CDP file upload failed"),
                "summary": f"Chrome CDP attach failed ({cdp_res.get('reason', 'error')}): {cdp_res.get('error', '')}",
            }

        # Fallback: macOS NSOpenPanel Go-to-folder sheet for non-Chrome native macOS apps
        actions_taken = []
        if trigger_target:
            actions_taken.append(cls.click_element(trigger_target, snapshot=snapshot))  # type: ignore[attr-defined]
            time.sleep(0.12)

        # Guard: never fire Cmd+Shift+G unless an NSOpenPanel / AXSheet dialog is actually open
        # (prevents apps from eating Cmd+Shift+G as "Find Previous" and dumping file paths into Find).
        has_open_sheet = cls._has_open_file_dialog_sheet(pid=target_pid, snapshot=snapshot)
        if has_open_sheet is False:
            return {
                "status": "error",
                "action": "attach_file",
                "method": "no_open_panel_sheet",
                "file_path": resolved_path,
                "cursor_moved": False,
                "focus_stolen": False,
                "actions": actions_taken,
                "error": (
                    "Refusing to send Cmd+Shift+G: no NSOpenPanel / AXSheet file dialog is open "
                    "(prevents Find bar / Spotlight collision)"
                ),
                "summary": "Blocked attach_file: no NSOpenPanel sheet open",
            }

        actions_taken.append(cls.dispatch_hotkey("cmd+shift+g", pid=target_pid, app_name=target_app))  # type: ignore[attr-defined]
        time.sleep(0.06)

        paste_ok = cls._atomic_paste_text(resolved_path, pid=target_pid)  # type: ignore[attr-defined]
        actions_taken.append({
            "status": "success" if paste_ok else "error",
            "action": "paste_path",
            "path": resolved_path,
            "summary": f"Pasted file path '{resolved_path}'",
        })

        actions_taken.append(cls.send_submit(snapshot=snapshot, pid=target_pid))  # type: ignore[attr-defined]
        time.sleep(0.10)
        actions_taken.append(cls.send_submit(snapshot=snapshot, pid=target_pid))  # type: ignore[attr-defined]
        time.sleep(0.06)

        post_snap, tactile_delta = cls._capture_post_snapshot_and_delta(  # type: ignore[attr-defined]
            snapshot,
            target_pid=target_pid,
            target_app=target_app,
            target_win=target_win,
            default_if_no_baseline={"verified": True, "delta_count": 0},
        )
        return {
            "status": "success" if all(a.get("status") == "success" for a in actions_taken) else "partial",
            "action": "attach_file",
            "file_path": resolved_path,
            "actions": actions_taken,
            "summary": f"Attached file '{resolved_path}' via NSOpenPanel Go-to-folder sheet",
            "tactile_delta": tactile_delta,
            "post_snapshot": post_snap.to_dict() if post_snap else None,
        }

    @classmethod
    def _parse_chain_steps(cls, steps: str | list[str | dict[str, Any]]) -> list[Any]:
        if not isinstance(steps, str):
            return list(steps)
        raw_steps: list[str] = []
        current: list[str] = []
        in_quote = False
        quote_char = ""
        for ch in steps:
            if ch in ('"', "'"):
                if not in_quote:
                    in_quote = True
                    quote_char = ch
                elif ch == quote_char:
                    in_quote = False
                    quote_char = ""
                current.append(ch)
            elif ch == "," and not in_quote:
                step_str = "".join(current).strip()
                if step_str:
                    raw_steps.append(step_str)
                current = []
            else:
                current.append(ch)
        if current:
            step_str = "".join(current).strip()
            if step_str:
                raw_steps.append(step_str)
        return raw_steps

    @classmethod
    def execute_chain(
        cls,
        steps: str | list[str | dict[str, Any]],
        app_name: str | None = None,
        pid: int | None = None,
        window_title: str | None = None,
        snapshot: FovealWindowSnapshot | None = None,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> dict[str, Any]:
        """Execute compound multi-step action pipeline in a single turn."""
        target_pid = snapshot.pid if snapshot and snapshot.pid else pid
        target_app = snapshot.app_name if snapshot and snapshot.app_name else app_name
        target_win = snapshot.window_title if snapshot and snapshot.window_title else window_title
        t_chain0 = time.perf_counter()

        sec_err = cls._check_actuation_security_gate(  # type: ignore[attr-defined]
            "execute_chain",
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

        raw_steps = cls._parse_chain_steps(steps)
        cursor_kwargs: dict[str, Any] = {}
        if allow_focus_steal:
            cursor_kwargs["allow_focus_steal"] = True
        if no_cursor:
            cursor_kwargs["no_cursor"] = True

        actions_taken = []
        for step in raw_steps:
            if isinstance(step, dict):
                act_type = str(step.get("action") or step.get("type") or "").strip().lower()
                arg = str(step.get("target") or step.get("value") or step.get("text") or step.get("path") or "").strip()
            else:
                s_str = str(step).strip()
                if ":" in s_str:
                    act_type, arg = s_str.split(":", 1)
                    act_type = act_type.strip().lower()
                    arg = arg.strip()
                else:
                    act_type = s_str.lower()
                    arg = ""

            if (arg.startswith('"') and arg.endswith('"')) or (arg.startswith("'") and arg.endswith("'")):
                arg = arg[1:-1]

            if act_type in ("click", "act", "click_label", "click-label"):
                actions_taken.append(cls.click_element(arg, snapshot=current_snap, **cursor_kwargs))  # type: ignore[attr-defined]
            elif act_type in ("set", "set_value", "set-value"):
                if "=" in arg:
                    set_tgt, set_val = [p.strip() for p in arg.split("=", 1)]
                else:
                    set_tgt, set_val = "", arg
                target_elem = (
                    cls._resolve_element(set_tgt, current_snap)  # type: ignore[attr-defined]
                    if (set_tgt and current_snap is not None and hasattr(cls, "_resolve_element"))
                    else None
                )
                ax_ok = bool(
                    target_elem is not None
                    and getattr(target_elem, "raw_element", None) is not None
                    and cls._try_set_ax_value(target_elem.raw_element, set_val)  # type: ignore[attr-defined]
                )
                if ax_ok:
                    actions_taken.append({
                        "status": "success",
                        "action": "set",
                        "method": "AXSetValue",
                        "value": set_val,
                        "summary": f"Set [{set_tgt}] via background AXSetValue (0 focus steal)",
                    })
                else:
                    type_res = cls.type_text(  # type: ignore[attr-defined]
                        set_val,
                        target=target_elem or set_tgt or None,
                        snapshot=current_snap,
                        **cursor_kwargs,
                    )
                    if isinstance(type_res, dict) and type_res.get("status") == "success":
                        actions_taken.append(type_res)
                    else:
                        actions_taken.append(
                            cls.paste_element(  # type: ignore[attr-defined]
                                set_val,
                                target=target_elem or set_tgt or None,
                                snapshot=current_snap,
                                submit=False,
                                allow_focus_steal=allow_focus_steal,
                            )
                        )
            elif act_type in ("select", "select_label", "select-label"):
                if "=" in arg:
                    sel_tgt, sel_opt = [p.strip() for p in arg.split("=", 1)]
                else:
                    sel_tgt, sel_opt = arg, ""
                target_elem = (
                    cls._resolve_element(sel_tgt, current_snap)  # type: ignore[attr-defined]
                    if (sel_opt and current_snap is not None and hasattr(cls, "_resolve_element"))
                    else None
                )
                ax_sel_ok = False
                if (
                    sel_opt
                    and target_elem is not None
                    and getattr(target_elem, "raw_element", None) is not None
                    and cls._try_set_ax_value(target_elem.raw_element, sel_opt)  # type: ignore[attr-defined]
                ):
                    try:
                        import ApplicationServices as AS

                        err_v, cur_v = AS.AXUIElementCopyAttributeValue(target_elem.raw_element, "AXValue", None)
                        if err_v == 0 and str(cur_v or "").strip() == sel_opt:
                            ax_sel_ok = True
                    except Exception:
                        pass
                if ax_sel_ok:
                    actions_taken.append({
                        "status": "success",
                        "action": "select",
                        "method": "AXSetValue",
                        "value": sel_opt,
                        "summary": f"Selected '{sel_opt}' on [{sel_tgt}] via background AXSetValue",
                    })
                else:
                    open_res = cls.click_element(sel_tgt, snapshot=current_snap, **cursor_kwargs)  # type: ignore[attr-defined]
                    actions_taken.append(open_res)
                    if sel_opt:
                        time.sleep(0.15)
                        opt_snap = None
                        try:
                            opt_snap = cls.capture_snapshot(  # type: ignore[attr-defined]
                                pid=target_pid,
                                app_name=target_app,
                                window_title_query=target_win,
                                record_telemetry=False,
                            )
                        except Exception:
                            pass
                        opt_res = cls.click_element(sel_opt, snapshot=opt_snap or current_snap, **cursor_kwargs)  # type: ignore[attr-defined]
                        if opt_res.get("status") != "success":
                            actions_taken.append(cls.type_text(sel_opt, snapshot=opt_snap or current_snap, **cursor_kwargs))  # type: ignore[attr-defined]
                            actions_taken.append(
                                cls.dispatch_hotkey(  # type: ignore[attr-defined]
                                    "return",
                                    pid=target_pid,
                                    app_name=target_app,
                                    allow_focus_steal=allow_focus_steal,
                                )
                            )
                        else:
                            actions_taken.append(opt_res)
            elif act_type in ("click-xy", "click_xy"):
                parts = [p.strip() for p in arg.split(",")]
                if len(parts) == 2:
                    try:
                        actions_taken.append(
                            cls.click_xy(  # type: ignore[attr-defined]
                                float(parts[0]),
                                float(parts[1]),
                                pid=target_pid,
                                snapshot=current_snap,
                                **cursor_kwargs,
                            )
                        )
                    except Exception as e:
                        actions_taken.append({"status": "error", "action": "click_xy", "error": str(e)})
                else:
                    actions_taken.append({"status": "error", "action": "click_xy", "error": f"Invalid coordinates '{arg}'"})
            elif act_type == "hover":
                actions_taken.append(
                    cls.hover(  # type: ignore[attr-defined]
                        arg,
                        snapshot=current_snap,
                        app_name=target_app,
                        pid=target_pid,
                        window_title=target_win,
                        **cursor_kwargs,
                    )
                )
            elif act_type in ("right-click", "right_click"):
                actions_taken.append(
                    cls.right_click(  # type: ignore[attr-defined]
                        arg,
                        snapshot=current_snap,
                        app_name=target_app,
                        pid=target_pid,
                        window_title=target_win,
                        **cursor_kwargs,
                    )
                )
            elif act_type in ("double-click", "double_click", "dblclick"):
                actions_taken.append(
                    cls.double_click(  # type: ignore[attr-defined]
                        arg,
                        snapshot=current_snap,
                        app_name=target_app,
                        pid=target_pid,
                        window_title=target_win,
                        **cursor_kwargs,
                    )
                )
            elif act_type == "type":
                actions_taken.append(cls.type_text(arg, snapshot=current_snap, **cursor_kwargs))  # type: ignore[attr-defined]
            elif act_type == "paste":
                if allow_focus_steal:
                    actions_taken.append(cls.paste_element(arg, snapshot=current_snap, submit=False, allow_focus_steal=True))  # type: ignore[attr-defined]
                else:
                    actions_taken.append(cls.paste_element(arg, snapshot=current_snap, submit=False))  # type: ignore[attr-defined]
            elif act_type == "attach":
                actions_taken.append(cls.attach_file(arg, snapshot=current_snap, app_name=target_app, pid=target_pid, window_title=target_win))
            elif act_type in ("hotkey", "key"):
                if allow_focus_steal:
                    actions_taken.append(cls.dispatch_hotkey(arg, pid=target_pid, app_name=target_app, allow_focus_steal=True))  # type: ignore[attr-defined]
                else:
                    actions_taken.append(cls.dispatch_hotkey(arg, pid=target_pid, app_name=target_app))  # type: ignore[attr-defined]
            elif act_type == "menu":
                actions_taken.append(cls.trigger_menu_item(arg, pid=target_pid, app_name=target_app))  # type: ignore[attr-defined]
            elif act_type == "scroll":
                actions_taken.append(cls.scroll(arg, snapshot=current_snap, **cursor_kwargs))  # type: ignore[attr-defined]
            elif act_type in ("scroll-modal", "scroll_modal"):
                actions_taken.append(cls.scroll(arg or "down", snapshot=current_snap, scroll_modal=True, **cursor_kwargs))  # type: ignore[attr-defined]
            elif act_type == "submit":
                time.sleep(0.04)
                if allow_focus_steal:
                    actions_taken.append(cls.send_submit(snapshot=current_snap, allow_focus_steal=True))  # type: ignore[attr-defined]
                else:
                    actions_taken.append(cls.send_submit(snapshot=current_snap))  # type: ignore[attr-defined]
            elif act_type in ("wait-reply", "wait_reply"):
                t_sec = float(arg) if arg else 15.0
                actions_taken.append(cls.wait_for_reply(app_name=target_app, pid=target_pid, window_title=target_win, timeout_sec=t_sec))  # type: ignore[attr-defined]
            elif act_type in ("read-last", "read_last"):
                texts = cls.extract_text_blocks(current_snap)  # type: ignore[attr-defined]
                actions_taken.append({
                    "status": "success",
                    "action": "read_last",
                    "messages": texts,
                    "last_message": texts[-1] if texts else "",
                    "summary": f"Extracted {len(texts)} text blocks",
                })
            elif act_type == "sleep":
                s_val = float(arg) if arg else 0.1
                time.sleep(s_val)
                actions_taken.append({"status": "success", "action": "sleep", "seconds": s_val, "summary": f"Slept {s_val}s"})
            else:
                actions_taken.append({"status": "error", "action": act_type, "error": f"Unknown chain step '{step}'"})

        time.sleep(0.06)
        post_snap, tactile_delta = cls._capture_post_snapshot_and_delta(  # type: ignore[attr-defined]
            current_snap,
            target_pid=target_pid,
            target_app=target_app,
            target_win=target_win,
            default_if_no_baseline={"verified": True, "delta_count": 0},
        )
        if (
            not os.environ.get("PYTEST_CURRENT_TEST")
            or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
            or wbc_env("WBC_DATA_DIR", strip=True) is not None
        ):
            try:
                from whole_body_compute.local.reflex_gate import (
                    StructuralSignals,
                    record_shadow_evaluation_async,
                )

                chain_ok = (
                    bool(actions_taken)
                    and all(a.get("status") == "success" for a in actions_taken)
                    and bool(tactile_delta.get("verified", True))
                )
                chain_lat_ms = round((time.perf_counter() - t_chain0) * 1000.0, 2)
                step_summary = ",".join(
                    str(s.get("action") or s.get("type") or s).split(":", 1)[0].strip().lower()
                    for s in raw_steps[:8]
                )
                record_shadow_evaluation_async(
                    gate_id="foveal_hands_chain",
                    text=f"foveal_hands_chain | {target_app or 'app'} | {step_summary}",
                    actual_ok=chain_ok,
                    signals=StructuralSignals(
                        file_lines=len(raw_steps),
                        symbol_count=len(actions_taken),
                        exact_symbol_mention=bool(target_app),
                        turn_depth=len(raw_steps),
                    ),
                    repo_key="__global__",
                    model_name="body-coder-mlx",
                    latency_ms=chain_lat_ms,
                    metadata={
                        "app_name": target_app or "",
                        "steps_count": len(raw_steps),
                        "tactile_verified": bool(tactile_delta.get("verified", True)),
                    },
                )
            except Exception:
                pass

        return {
            "status": "success" if all(a.get("status") == "success" for a in actions_taken) else "partial",
            "action": "execute_chain",
            "steps_count": len(raw_steps),
            "actions": actions_taken,
            "summary": " -> ".join([a.get("summary", a.get("status", "done")) for a in actions_taken]),
            "tactile_delta": tactile_delta,
            "post_snapshot": post_snap.to_dict() if post_snap else None,
        }
