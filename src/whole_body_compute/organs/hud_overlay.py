"""Local transient HUD callout ring overlay for Organ 03 (`body eyes --highlight`).

Renders borderless, transparent, click-through PyObjC (`AppKit`) callout rings
around Accessibility (`AXUIElement`) bounding boxes in a detached subprocess so
CLI invocations return immediately without stealing focus or moving the cursor.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections.abc import Iterable
from typing import Any

_COLOR_PALETTE: dict[str, tuple[float, float, float]] = {
    "emerald": (16.0 / 255.0, 185.0 / 255.0, 129.0 / 255.0),  # #10B981
    "cyan": (34.0 / 255.0, 211.0 / 255.0, 238.0 / 255.0),     # #22D3EE
    "amber": (251.0 / 255.0, 191.0 / 255.0, 36.0 / 255.0),    # #FBBF24
    "coral": (248.0 / 255.0, 113.0 / 255.0, 113.0 / 255.0),   # #F87171
}


def ax_bbox_to_cocoa_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    primary_screen_height: float,
    pad: float = 6.0,
) -> tuple[float, float, float, float]:
    """Convert macOS top-left Quartz/AX bbox `(x, y, w, h)` to bottom-left Cocoa rect."""
    return (
        float(x) - float(pad),
        float(primary_screen_height) - (float(y) + float(h)) - float(pad),
        float(w) + 2.0 * float(pad),
        float(h) + 2.0 * float(pad),
    )


def _extract_raw_elements(snapshot_or_elements: Any) -> list[Any]:
    if snapshot_or_elements is None:
        return []
    if isinstance(snapshot_or_elements, dict):
        if "elements" in snapshot_or_elements:
            return list(snapshot_or_elements.get("elements") or [])
        if "interactive_elements" in snapshot_or_elements:
            return list(snapshot_or_elements.get("interactive_elements") or [])
        if any(k in snapshot_or_elements for k in ("bbox", "bounds", "w", "size")):
            return [snapshot_or_elements]
        return []
    if hasattr(snapshot_or_elements, "interactive_elements"):
        return list(snapshot_or_elements.interactive_elements or [])
    if isinstance(snapshot_or_elements, (list, tuple)):
        return list(snapshot_or_elements)
    if isinstance(snapshot_or_elements, Iterable) and not isinstance(snapshot_or_elements, (str, bytes)):
        return list(snapshot_or_elements)
    return []


def _normalize_element(elem: Any) -> dict[str, Any] | None:
    if isinstance(elem, dict):
        el_id = str(elem.get("id") or "").strip()
        label = str(elem.get("label") or elem.get("title") or elem.get("description") or "").strip()
        raw_bbox = elem.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            x, y, w, h = raw_bbox[0], raw_bbox[1], raw_bbox[2], raw_bbox[3]
        elif isinstance(elem.get("bounds"), dict):
            b = elem["bounds"]
            x, y, w, h = b.get("x", 0.0), b.get("y", 0.0), b.get("w", 0.0), b.get("h", 0.0)
        elif all(k in elem for k in ("x", "y", "w", "h")):
            x, y, w, h = elem["x"], elem["y"], elem["w"], elem["h"]
        elif isinstance(elem.get("position"), (list, tuple)) and len(elem["position"]) == 2 and isinstance(elem.get("size"), (list, tuple)) and len(elem["size"]) == 2:
            x, y = elem["position"][0], elem["position"][1]
            w, h = elem["size"][0], elem["size"][1]
        else:
            return None
    else:
        el_id = str(getattr(elem, "id", "") or "").strip()
        label = str(
            getattr(elem, "label", "")
            or getattr(elem, "title", "")
            or getattr(elem, "description", "")
            or ""
        ).strip()
        raw_bbox = getattr(elem, "bbox", None)
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            x, y, w, h = raw_bbox[0], raw_bbox[1], raw_bbox[2], raw_bbox[3]
        else:
            pos = getattr(elem, "position", None)
            sz = getattr(elem, "size", None)
            if isinstance(pos, (list, tuple)) and len(pos) == 2 and isinstance(sz, (list, tuple)) and len(sz) == 2:
                x, y, w, h = pos[0], pos[1], sz[0], sz[1]
            else:
                return None

    try:
        fx, fy, fw, fh = float(x), float(y), float(w), float(h)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fw) and math.isfinite(fh)):
        return None
    if fw <= 0.0 or fh <= 0.0:
        return None
    return {
        "id": el_id,
        "label": label,
        "x": round(fx, 1),
        "y": round(fy, 1),
        "w": round(fw, 1),
        "h": round(fh, 1),
    }


def resolve_highlight_targets(snapshot_or_elements: Any, spec: str) -> list[dict[str, Any]]:
    """Resolve `"all"`, `"top5"`, or comma-separated IDs/labels into normalized target dicts."""
    raw_items = _extract_raw_elements(snapshot_or_elements)
    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        norm = _normalize_element(item)
        if norm is not None:
            normalized.append(norm)

    if not normalized:
        return []

    spec_clean = (spec or "").strip()
    if not spec_clean:
        return []

    spec_low = spec_clean.lower()
    if spec_low == "all":
        return normalized
    if spec_low == "top5":
        return normalized[:5]

    tokens = [t.strip() for t in spec_clean.split(",") if t.strip()]
    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, float, float, float, float]] = set()

    for tok in tokens:
        tok_low = tok.lower()
        id_matches = [el for el in normalized if el["id"] and el["id"].lower() == tok_low]
        matches = id_matches
        if not matches:
            exact_lbl = [el for el in normalized if el["label"] and el["label"].lower() == tok_low]
            matches = exact_lbl or [
                el for el in normalized if el["label"] and tok_low in el["label"].lower()
            ]
        for match in matches:
            key = (match["id"], match["x"], match["y"], match["w"], match["h"])
            if key not in seen_keys:
                seen_keys.add(key)
                selected.append(match)
    return selected


def highlight_elements(
    snapshot_or_elements: Any,
    spec: str = "top5",
    duration_ms: int = 1600,
    color: str = "emerald",
) -> dict[str, Any]:
    """Highlight resolved UI elements using a non-blocking local HUD overlay.

    In headless/test mode (`WBC_HEADLESS=1` or `WBC_TESTING=1`) or on non-macOS
    hosts, returns immediately without touching AppKit or spawning a subprocess.
    """
    targets = resolve_highlight_targets(snapshot_or_elements, spec)
    dur = max(100, int(duration_ms))

    if (
        os.environ.get("WBC_HEADLESS") == "1"
        or os.environ.get("WBC_TESTING") == "1"
        or sys.platform != "darwin"
    ):
        return {
            "ok": True,
            "headless": True,
            "highlighted_count": len(targets),
            "targets": targets,
            "duration_ms": dur,
        }

    if not targets:
        return {
            "ok": True,
            "headless": False,
            "highlighted_count": 0,
            "targets": [],
            "duration_ms": dur,
        }

    payload = json.dumps(
        {"targets": targets, "duration_ms": dur, "color": str(color or "emerald")},
        separators=(",", ":"),
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "whole_body_compute.organs.hud_overlay", "--payload", payload],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
    )
    return {
        "ok": True,
        "headless": False,
        "highlighted_count": len(targets),
        "targets": targets,
        "duration_ms": dur,
        "pid": proc.pid,
    }


def _run_overlay_window(targets: list[dict[str, Any]], duration_ms: int, color: str) -> None:
    """Lazy-import PyObjC AppKit/Foundation and render transient click-through rings."""
    if (
        os.environ.get("WBC_HEADLESS") == "1"
        or os.environ.get("WBC_TESTING") == "1"
        or sys.platform != "darwin"
        or not targets
    ):
        return

    import AppKit  # type: ignore[import-not-found]
    import Foundation  # type: ignore[import-not-found]
    import Quartz  # type: ignore[import-not-found]  # noqa: F401

    rgb = _COLOR_PALETTE.get(color.lower(), _COLOR_PALETTE["emerald"])
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

    screens = AppKit.NSScreen.screens()
    if not screens:
        return
    primary_frame = screens[0].frame()
    primary_h = float(primary_frame.size.height)

    union_frame = primary_frame
    for scr in screens[1:]:
        union_frame = Foundation.NSUnionRect(union_frame, scr.frame())

    origin_x = float(union_frame.origin.x)
    origin_y = float(union_frame.origin.y)

    class _HudOverlayView(AppKit.NSView):
        def initWithFrame_targets_primaryH_rgb_(
            self, frame: Any, tgt_list: list[dict[str, Any]], p_h: float, col_rgb: tuple[float, float, float]
        ) -> Any:
            inst = AppKit.NSView.initWithFrame_(self, frame)
            if inst is None:
                return None
            inst._targets = tgt_list
            inst._primary_h = p_h
            inst._rgb = col_rgb
            return inst

        def isOpaque(self) -> bool:
            return False

        def drawRect_(self, _dirty_rect: Any) -> None:
            r, g, b = self._rgb
            glow_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, 0.28)
            ring_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, 0.96)
            badge_bg = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.05, 0.07, 0.09, 0.92)
            text_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.94, 0.98, 0.96, 1.0)
            font = AppKit.NSFont.monospacedSystemFontOfSize_weight_(11.0, AppKit.NSFontWeightBold)
            attrs = {
                AppKit.NSFontAttributeName: font,
                AppKit.NSForegroundColorAttributeName: text_color,
            }

            for tgt in self._targets:
                cx, cy, cw, ch = ax_bbox_to_cocoa_rect(
                    tgt["x"], tgt["y"], tgt["w"], tgt["h"], self._primary_h, pad=6.0
                )
                vx = cx - origin_x
                vy = cy - origin_y
                rect = Foundation.NSMakeRect(vx, vy, cw, ch)

                glow_path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(rect, 9.0, 9.0)
                glow_path.setLineWidth_(6.0)
                glow_color.setStroke()
                glow_path.stroke()

                ring_path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(rect, 8.0, 8.0)
                ring_path.setLineWidth_(2.5)
                ring_color.setStroke()
                ring_path.stroke()

                el_id = str(tgt.get("id") or "").strip()
                if el_id:
                    badge_txt = Foundation.NSString.stringWithString_(f"[{el_id}]")
                    txt_sz = badge_txt.sizeWithAttributes_(attrs)
                    pad_x, pad_y = 6.0, 2.0
                    bw = float(txt_sz.width) + pad_x * 2.0
                    bh = float(txt_sz.height) + pad_y * 2.0
                    bx = vx
                    by = vy + ch + 3.0
                    if by + bh > float(self.bounds().size.height):
                        by = max(2.0, vy + ch - bh - 2.0)
                    badge_rect = Foundation.NSMakeRect(bx, by, bw, bh)
                    badge_path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                        badge_rect, 5.0, 5.0
                    )
                    badge_bg.setFill()
                    badge_path.fill()
                    ring_color.setStroke()
                    badge_path.setLineWidth_(1.5)
                    badge_path.stroke()
                    badge_txt.drawAtPoint_withAttributes_(
                        Foundation.NSMakePoint(bx + pad_x, by + pad_y), attrs
                    )

    window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        union_frame,
        AppKit.NSWindowStyleMaskBorderless,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    window.setOpaque_(False)
    window.setBackgroundColor_(AppKit.NSColor.clearColor())
    window.setIgnoresMouseEvents_(True)
    window.setLevel_(AppKit.NSFloatingWindowLevel)
    window.setHasShadow_(False)
    window.setCollectionBehavior_(
        AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
        | AppKit.NSWindowCollectionBehaviorStationary
        | AppKit.NSWindowCollectionBehaviorIgnoresCycle
    )

    view = _HudOverlayView.alloc().initWithFrame_targets_primaryH_rgb_(
        Foundation.NSMakeRect(0.0, 0.0, union_frame.size.width, union_frame.size.height),
        targets,
        primary_h,
        rgb,
    )
    window.setContentView_(view)
    window.orderFrontRegardless()

    Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        max(0.1, float(duration_ms) / 1000.0),
        app,
        "terminate:",
        None,
        False,
    )
    app.run()


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WBC transient HUD callout ring overlay")
    parser.add_argument("--payload", type=str, required=True, help="JSON payload with targets, duration_ms, color")
    args = parser.parse_args(argv)
    data = json.loads(args.payload)
    _run_overlay_window(
        targets=list(data.get("targets") or []),
        duration_ms=int(data.get("duration_ms") or 1600),
        color=str(data.get("color") or "emerald"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
