# ruff: noqa: BLE001
"""Zero-cursor Chromium background tab DOM actuation via AppleScript/JavaScript."""

from __future__ import annotations

import json
import re
import subprocess
from typing import Any

from .models import FovealUIElement, FovealWindowSnapshot


class FovealChromeDomMixin:
    """Chromium background AppleScript/JS DOM actuation (zero cursor / zero focus steal)."""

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
