# ruff: noqa: BLE001, S110
"""Core constants, datatypes, and SpatialMotorCache for Foveal Vision."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

from whole_body_compute.core.env import wbc_path_env
from whole_body_compute.procedural_telemetry import get_wbc_data_dir

logger = logging.getLogger("whole_body_compute.integrations.foveal_vision")


def _facade_attr(name: str, default: Any) -> Any:
    """Resolve an attribute through `whole_body_compute.integrations.foveal_vision` when patched."""
    facade = sys.modules.get("whole_body_compute.integrations.foveal_vision")
    if facade is not None and name in facade.__dict__:
        return facade.__dict__[name]
    return default


# Virtual keycode mapping for macOS Quartz (US layout)
QUARTZ_KEYCODES: dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "equal": 24, "=": 24, "9": 25, "7": 26,
    "minus": 27, "-": 27, "8": 28, "0": 29, "rightbracket": 30, "]": 30, "o": 31,
    "u": 32, "leftbracket": 33, "[": 33, "i": 34, "p": 35, "return": 36, "enter": 36,
    "l": 37, "j": 38, "quote": 39, "'": 39, "k": 40, "semicolon": 41, ";": 41,
    "backslash": 42, "\\": 42, "comma": 43, ",": 43, "slash": 44, "/": 44, "n": 45,
    "m": 46, "period": 47, ".": 47, "grave": 50, "`": 50, "tab": 48, "space": 49,
    "delete": 51, "backspace": 51, "escape": 53, "esc": 53, "left": 123, "right": 124,
    "down": 125, "up": 126,
}

QUARTZ_MODIFIERS: dict[str, int] = {
    "cmd": 0x00100000,
    "command": 0x00100000,
    "shift": 0x00020000,
    "alt": 0x00080000,
    "option": 0x00080000,
    "opt": 0x00080000,
    "ctrl": 0x00040000,
    "control": 0x00040000,
}

IGNORE_TEXT_BUTTON_LABELS: set[str] = {
    "close", "minimize", "fullscreen", "zoom", "hide sidebar", "show sidebar",
    "back", "forward", "reload", "stop", "settings", "help",
}

IGNORE_TEXT_SUBROLES: set[str] = {
    "AXCloseButton", "AXMinimizeButton", "AXFullScreenButton", "AXZoomButton",
}

_INITIAL_FOVEAL_SOCKET_PATH = str(get_wbc_data_dir() / "foveal.sock")
FOVEAL_SOCKET_PATH = _INITIAL_FOVEAL_SOCKET_PATH
_FOVEAL_DAEMON_LOCAL = threading.local()

_FOVEAL_ACT_BIND_KEYS: tuple[str, ...] = (
    "click",
    "click_label",
    "click_xy",
    "hover",
    "right_click",
    "double_click",
    "type_text",
    "type_into",
    "paste_text",
    "hotkey",
    "menu",
    "scroll",
    "attach",
    "chain",
    "submit",
)

_CHROMIUM_SCRIPT_APPS: tuple[str, ...] = (
    "Google Chrome",
    "Brave Browser",
    "Microsoft Edge",
    "Vivaldi",
    "Chromium",
)

# Interactive & meaningful roles that developers or agents interact with
INTERACTIVE_AX_ROLES: set[str] = {
    "AXButton",
    "AXTextField",
    "AXTextArea",
    "AXCheckBox",
    "AXRadioButton",
    "AXPopUpButton",
    "AXMenuButton",
    "AXLink",
    "AXTabGroup",
    "AXTab",
    "AXComboBox",
    "AXSearchField",
    "AXSlider",
    "AXMenuItem",
    "AXMenuBarItem",
    "AXStaticText",
    "AXHeading",
    "AXCell",
    "AXWebArea",
}

CONTAINER_AX_ROLES: set[str] = {
    "AXWindow",
    "AXGroup",
    "AXScrollArea",
    "AXWebArea",
    "AXSplitGroup",
    "AXList",
    "AXOutline",
    "AXTable",
    "AXRow",
    "AXColumn",
    "AXToolbar",
    "AXTabGroup",
    "AXDialog",
    "AXSheet",
    "AXDrawer",
    "AXApplication",
}


class SpatialMotorCache:
    """
    On-device Spatial Motor Cache ('Muscle Memory').
    Persists element center coordinates keyed by f"{app_name}:{window_bbox}:{label.lower()}".
    """

    _initial_cache_file: str = str(get_wbc_data_dir() / "foveal_motor_cache.json")
    _cache_file: str = _initial_cache_file
    _memory: ClassVar[dict[str, dict[str, Any]]] = {}
    _loaded: bool = False
    _loaded_path: str | None = None

    @classmethod
    def _resolve_cache_file(cls) -> str:
        if cls._cache_file != cls._initial_cache_file:
            return cls._cache_file
        env_cache = wbc_path_env("WBC_FOVEAL_MOTOR_CACHE")
        if env_cache is not None:
            return str(env_cache)
        return str(get_wbc_data_dir() / "foveal_motor_cache.json")

    @classmethod
    def _ensure_loaded(cls) -> None:
        target_file = cls._resolve_cache_file()
        if cls._loaded and cls._loaded_path == target_file:
            return
        cls._loaded = True
        cls._loaded_path = target_file
        cls._memory = {}
        try:
            if os.path.exists(target_file):
                with open(target_file, "r", encoding="utf-8") as f:
                    cls._memory = json.load(f)
        except Exception as exc:
            logger.debug("Failed loading SpatialMotorCache: %s", exc)

    @classmethod
    def _save(cls) -> None:
        target_file = cls._resolve_cache_file()
        try:
            os.makedirs(os.path.dirname(target_file), exist_ok=True)
            with open(target_file, "w", encoding="utf-8") as f:
                json.dump(cls._memory, f, indent=2)
        except Exception as exc:
            logger.debug("Failed saving SpatialMotorCache: %s", exc)

    @classmethod
    def _make_key(cls, app_name: str, window_bbox: tuple[float, float, float, float], label: str) -> str:
        bbox_str = f"{window_bbox[0]:.0f},{window_bbox[1]:.0f},{window_bbox[2]:.0f},{window_bbox[3]:.0f}"
        return f"{app_name.strip().lower()}:{bbox_str}:{label.strip().lower()}"

    @classmethod
    def get(cls, app_name: str, window_bbox: tuple[float, float, float, float], label: str) -> dict[str, Any] | None:
        cls._ensure_loaded()
        key = cls._make_key(app_name, window_bbox, label)
        return cls._memory.get(key)

    @classmethod
    def set(
        cls,
        app_name: str,
        window_bbox: tuple[float, float, float, float],
        label: str,
        center: tuple[float, float],
        role: str = "",
    ) -> None:
        cls._ensure_loaded()
        key = cls._make_key(app_name, window_bbox, label)
        cls._memory[key] = {
            "center": [round(center[0], 1), round(center[1], 1)],
            "role": role,
            "updated_at": time.time(),
        }
        cls._save()

    @classmethod
    def invalidate(cls, app_name: str, window_bbox: tuple[float, float, float, float], label: str) -> None:
        cls._ensure_loaded()
        key = cls._make_key(app_name, window_bbox, label)
        if key in cls._memory:
            del cls._memory[key]
            cls._save()

    @classmethod
    def clear(cls) -> None:
        cls._memory.clear()
        cls._loaded = True
        try:
            if os.path.exists(cls._cache_file):
                os.remove(cls._cache_file)
        except Exception:
            pass


@dataclass
class FovealUIElement:
    """Represents a single interactive UI element in the active window."""

    role: str
    label: str = ""
    description: str = ""
    value: str | None = None
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (x, y, w, h)
    focused: bool = False
    enabled: bool = True
    subrole: str | None = None
    identifier: str | None = None
    depth: int = 0
    is_secure: bool = False
    id: str = ""
    title: str = ""
    position: tuple[float, float] = (0.0, 0.0)
    size: tuple[float, float] = (0.0, 0.0)
    center: tuple[float, float] = (0.0, 0.0)
    raw_element: Any = None

    def __post_init__(self) -> None:
        if not self.title and self.label:
            self.title = self.label
        elif not self.label and self.title:
            self.label = self.title
        if self.bbox != (0.0, 0.0, 0.0, 0.0):
            if self.position == (0.0, 0.0):
                self.position = (self.bbox[0], self.bbox[1])
            if self.size == (0.0, 0.0):
                self.size = (self.bbox[2], self.bbox[3])
            if self.center == (0.0, 0.0):
                self.center = (
                    round(self.bbox[0] + self.bbox[2] / 2.0, 1),
                    round(self.bbox[1] + self.bbox[3] / 2.0, 1),
                )

    def to_dict(self) -> dict[str, Any]:
        clean_lbl = self._clean_str(self.title or self.label)
        clean_desc = self._clean_str(self.description)
        clean_val = self._clean_str(self.value) if self.value is not None else None
        clean_id = self.id or ""
        x, y, w, h = self.bbox
        cx, cy = self.center
        return {
            "id": clean_id,
            "role": self.role,
            "title": clean_lbl,
            "label": clean_lbl,
            "description": clean_desc,
            "value": clean_val,
            "position": [round(x, 1), round(y, 1)],
            "size": [round(w, 1), round(h, 1)],
            "center": [round(cx, 1), round(cy, 1)],
            "bounds": {"x": round(x, 1), "y": round(y, 1), "w": round(w, 1), "h": round(h, 1)},
            "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
            "focused": self.focused,
            "enabled": self.enabled,
            "subrole": self.subrole,
            "identifier": self._clean_str(self.identifier) if self.identifier is not None else None,
            "depth": self.depth,
            "is_secure": self.is_secure,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FovealUIElement:
        raw_bbox = data.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
        elif isinstance(data.get("bounds"), dict):
            b = data["bounds"]
            bbox = (
                float(b.get("x", 0.0)),
                float(b.get("y", 0.0)),
                float(b.get("w", 0.0)),
                float(b.get("h", 0.0)),
            )
        else:
            bbox = (0.0, 0.0, 0.0, 0.0)
        raw_center = data.get("center")
        center = (
            (float(raw_center[0]), float(raw_center[1]))
            if isinstance(raw_center, (list, tuple)) and len(raw_center) == 2
            else (0.0, 0.0)
        )
        lbl = str(data.get("label") or data.get("title") or "")
        return cls(
            role=str(data.get("role") or ""),
            label=lbl,
            title=str(data.get("title") or lbl),
            description=str(data.get("description") or ""),
            value=str(data["value"]) if data.get("value") is not None else None,
            bbox=bbox,
            focused=bool(data.get("focused", False)),
            enabled=bool(data.get("enabled", True)),
            subrole=str(data["subrole"]) if data.get("subrole") is not None else None,
            identifier=str(data["identifier"]) if data.get("identifier") is not None else None,
            depth=int(data.get("depth") or 0),
            is_secure=bool(data.get("is_secure", False)),
            id=str(data.get("id") or ""),
            center=center,
        )

    @staticmethod
    def _clean_str(val: str) -> str:
        """Sanitize text to neutralize newline breakout, secrets, and prompt injection vectors."""
        if not val:
            return ""
        from whole_body_compute.organs.immune import EpithelialScreenFilter
        from whole_body_compute.redaction import redact_secrets

        cleaned = re.sub(r"[\r\n\t]+", " ", str(val)).strip()
        cleaned = (
            cleaned.replace("[SYSTEM INSTRUCTION", "\\[SYSTEM_INSTRUCTION")
            .replace("[SYSTEM", "\\[SYSTEM")
            .replace("```", "")
        )
        cleaned = redact_secrets(cleaned)
        cleaned, detections = EpithelialScreenFilter.sanitize(
            cleaned,
            source="foveal_dom",
            record_antigen=False,
        )
        truncated = cleaned[:80]
        if detections and "[NEUTRALIZED_PROMPT_INJECTION:" not in truncated:
            tag = f"[NEUTRALIZED_PROMPT_INJECTION:{detections[0]['type']}]"
            if len(tag) >= 80:
                return tag[:80]
            head_budget = max(0, 79 - len(tag))
            prefix = cleaned[:head_budget].rstrip()
            return f"{prefix} {tag}".strip()[:80] if prefix else tag
        return truncated

    def format_line(self) -> str:
        """Format a single concise representation for LLM context envelopes."""
        x, y, w, h = self.bbox
        parts = []
        if self.id:
            parts.append(f"[{self.id}]")
        parts.append(f"[{self.role}]")
        clean_lbl = self._clean_str(self.title or self.label)
        clean_desc = self._clean_str(self.description)
        clean_val = self._clean_str(self.value)
        if clean_lbl:
            parts.append(f'"{clean_lbl}"')
        if clean_desc and clean_desc != clean_lbl:
            parts.append(f'desc="{clean_desc}"')
        if clean_val:
            parts.append(f'val="{clean_val}"')
        parts.append(f"({round(x)}, {round(y)}, {round(w)}x{round(h)})")
        if self.center != (0.0, 0.0):
            parts.append(f"center=({round(self.center[0])}, {round(self.center[1])})")
        if self.focused:
            parts.append("[FOCUSED]")
        if not self.enabled:
            parts.append("[DISABLED]")
        return " ".join(parts)


# Deterministic alias for AXElementNode
AXElementNode = FovealUIElement


@dataclass
class FovealWindowSnapshot:
    """Structured DOM snapshot of the currently focused macOS window."""

    app_name: str
    bundle_id: str
    pid: int
    window_title: str
    window_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    focused_element: FovealUIElement | None = None
    interactive_elements: list[FovealUIElement] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    latency_ms: float = 0.0
    headless_route: str = ""
    frame_path: str | None = None
    latest_frame_path: str | None = None
    filter_query: str | None = None
    estimated_tokens: int = 0
    screenshot_token_baseline: int = 15000
    token_savings_pct: float = 0.0
    actuation: dict[str, Any] | None = None
    tactile_delta: dict[str, Any] | None = None
    last_message: str | None = None
    last_messages: list[str] | None = None
    reply_settled: bool | None = None
    wait_reply_ms: float | None = None

    def __post_init__(self) -> None:
        if self.estimated_tokens == 0:
            self.estimated_tokens = max(25, len(self.interactive_elements) * 12 + 35)
        if self.token_savings_pct == 0.0 and self.screenshot_token_baseline > 0:
            savings = (1.0 - (float(self.estimated_tokens) / float(self.screenshot_token_baseline))) * 100.0
            self.token_savings_pct = round(max(0.0, savings), 1)

    def to_dict(self) -> dict[str, Any]:
        elements_data = [e.to_dict() for e in self.interactive_elements]
        return {
            "app_name": self.app_name,
            "bundle_id": self.bundle_id,
            "pid": self.pid,
            "window_title": self.window_title,
            "window_bbox": list(self.window_bbox),
            "latency_ms": round(self.latency_ms, 3),
            "element_count": len(self.interactive_elements),
            "estimated_tokens": self.estimated_tokens,
            "screenshot_token_baseline": self.screenshot_token_baseline,
            "token_savings_pct": self.token_savings_pct,
            "elements": elements_data,
            "interactive_elements": elements_data,
            "focused_element": self.focused_element.to_dict() if self.focused_element else None,
            "timestamp": round(self.timestamp, 3),
            "headless_route": self.headless_route,
            "frame_path": self.frame_path,
            "latest_frame_path": self.latest_frame_path,
            "actuation": self.actuation,
            "tactile_delta": self.tactile_delta,
            "last_message": self.last_message,
            "last_messages": self.last_messages,
            "reply_settled": self.reply_settled,
            "wait_reply_ms": self.wait_reply_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FovealWindowSnapshot:
        raw_elems = data.get("interactive_elements") or data.get("elements") or []
        elems = [FovealUIElement.from_dict(e) for e in raw_elems if isinstance(e, dict)]
        raw_foc = data.get("focused_element")
        foc = FovealUIElement.from_dict(raw_foc) if isinstance(raw_foc, dict) else None
        wb = data.get("window_bbox")
        bbox = (
            (float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]))
            if isinstance(wb, (list, tuple)) and len(wb) == 4
            else (0.0, 0.0, 0.0, 0.0)
        )
        return cls(
            app_name=str(data.get("app_name") or "Unknown"),
            bundle_id=str(data.get("bundle_id") or ""),
            pid=int(data.get("pid") or 0),
            window_title=str(data.get("window_title") or ""),
            window_bbox=bbox,
            focused_element=foc,
            interactive_elements=elems,
            timestamp=float(data.get("timestamp") or time.time()),
            latency_ms=float(data.get("latency_ms") or 0.0),
            headless_route=str(data.get("headless_route") or ""),
            frame_path=data.get("frame_path"),
            latest_frame_path=data.get("latest_frame_path"),
            estimated_tokens=int(data.get("estimated_tokens") or 0),
            screenshot_token_baseline=int(data.get("screenshot_token_baseline") or 15000),
            token_savings_pct=float(data.get("token_savings_pct") or 0.0),
            actuation=data.get("actuation") if isinstance(data.get("actuation"), dict) else None,
            tactile_delta=data.get("tactile_delta") if isinstance(data.get("tactile_delta"), dict) else None,
            last_message=data.get("last_message"),
            last_messages=data.get("last_messages") if isinstance(data.get("last_messages"), list) else None,
            reply_settled=data.get("reply_settled") if isinstance(data.get("reply_settled"), bool) else None,
            wait_reply_ms=float(data["wait_reply_ms"]) if data.get("wait_reply_ms") is not None else None,
        )

    def to_context_block(self, max_elements: int = 40) -> str:
        """Render a high-density, prompt-ready markdown block for the agent."""
        safe_app = FovealUIElement._clean_str(self.app_name)
        safe_title = FovealUIElement._clean_str(self.window_title)
        tok_info = f"~{self.estimated_tokens} tokens ({self.token_savings_pct:.1f}% vs screenshot)"
        em_dash = "\u2014"
        lines = [
            f"[Foveal Vision DOM {em_dash} {safe_app} (PID {self.pid}) | \"{safe_title}\" in {self.latency_ms:.1f}ms | {tok_info}]"
        ]
        if self.frame_path:
            lines.append(f"Visual Frame Anchor: {self.frame_path}")
        if self.focused_element:
            lines.append(f"Active Focus: {self.focused_element.format_line()}")
        if self.headless_route:
            hr = str(self.headless_route)
            is_status = hr.startswith(("BLOCKED:", "PAUSED:", "SKIPPED:"))
            is_generic_fallback = hr.startswith("DIRECT ROUTE (Tier 0/1 Headless):")
            if is_status or (not self.actuation and not is_generic_fallback):
                lines.append(f"Direct Route: {hr}")
        if self.actuation:
            act_summary = self.actuation.get("summary") or str(self.actuation)
            lines.append(f"Actuation: {act_summary}")
        if self.tactile_delta:
            v_str = "verified" if self.tactile_delta.get("verified") else "unverified"
            added = self.tactile_delta.get("elements_added_count", 0)
            removed = self.tactile_delta.get("elements_removed_count", 0)
            added_lbls = self.tactile_delta.get("added_labels") or []
            lbl_suffix = f" ({', '.join(repr(str(x)) for x in added_lbls[:4])})" if added_lbls else ""
            if not lbl_suffix and added == 0 and removed == 0:
                reasons = [
                    name
                    for key, name in (
                        ("window_title_changed", "title changed"),
                        ("focus_changed", "focus changed"),
                        ("value_changed", "value changed"),
                    )
                    if self.tactile_delta.get(key)
                ]
                if reasons:
                    lbl_suffix = f" ({', '.join(reasons)})"
            lines.append(f"Tactile Delta: {v_str} (+{added}/-{removed} elements){lbl_suffix}")
        if self.last_messages:
            lines.append("Latest Messages:")
            for msg in self.last_messages[-5:]:
                lines.append(f'  - "{msg}"')
        elif self.last_message:
            lines.append(f"Last Message: \"{self.last_message}\"")
        if self.interactive_elements:
            lines.append(f"Interactive Elements ({len(self.interactive_elements)} discovered):")
            for el in self.interactive_elements[:max_elements]:
                lines.append(f"  - {el.format_line()}")
            if len(self.interactive_elements) > max_elements:
                lines.append(f"  ... (+{len(self.interactive_elements) - max_elements} more)")
        if not self.actuation and len(self.interactive_elements) >= 3:
            lines.append(
                f'Batch tip: `body hands --pid {self.pid} --chain "set:e1=<txt>,click:e2" --no-cursor`'
            )
        return "\n".join(lines)
