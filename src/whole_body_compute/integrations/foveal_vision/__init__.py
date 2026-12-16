"""
Foveal Vision: Sub-5ms Zero-GPU Interactive macOS Accessibility DOM Inspector (Phase 14.1 & Claude Bot Organ 2).

Extracts the active macOS window's interactive UI elements (buttons, inputs, sliders,
bounding boxes, focused/enabled state) via PyObjC `ApplicationServices` (`AXUIElement`)
without neural network vision or GPU compute, providing structured foveal grounding
alongside episodic OCR text and memory.

Unlocks Electron and Chromium accessibility trees (AXManualAccessibility & AXEnhancedUserInterface)
for Claude, Muse, Grok, Arc, Chrome, and native apps in <15ms with zero screenshots.
"""

from __future__ import annotations

import importlib
from typing import Any

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "whole_body_compute.integrations.foveal_vision.models": (
        "AXElementNode",
        "CONTAINER_AX_ROLES",
        "FOVEAL_SOCKET_PATH",
        "FovealUIElement",
        "FovealWindowSnapshot",
        "IGNORE_TEXT_BUTTON_LABELS",
        "IGNORE_TEXT_SUBROLES",
        "INTERACTIVE_AX_ROLES",
        "QUARTZ_KEYCODES",
        "QUARTZ_MODIFIERS",
        "SpatialMotorCache",
        "_CHROMIUM_SCRIPT_APPS",
        "_FOVEAL_ACT_BIND_KEYS",
        "_FOVEAL_DAEMON_LOCAL",
        "_INITIAL_FOVEAL_SOCKET_PATH",
        "logger",
    ),
    "whole_body_compute.integrations.foveal_vision.telemetry": (
        "_record_foveal_shield_telemetry",
    ),
    "whole_body_compute.integrations.foveal_vision.blindfold": (
        "extract_sanitized_ocr_from_image",
        "sanitize_ocr_screen_text",
    ),
    "whole_body_compute.integrations.foveal_vision.capture": (
        "build_foveal_screen_context",
    ),
    "whole_body_compute.integrations.foveal_vision.daemon": (
        "_attach_foveal_socket_auth",
        "_compute_foveal_op_bind",
        "_is_safe_owner_unix_socket",
        "_read_foveal_token_secret",
        "_resolve_foveal_socket_path",
        "_resolve_foveal_token_path",
        "_sanitize_foveal_daemon_params",
        "_verify_python_daemon_hmac",
        "_write_foveal_daemon_token",
        "run_foveal_daemon",
        "send_foveal_socket_request",
    ),
    "whole_body_compute.integrations.foveal_vision.cdp_upload": (
        "cdp_attach_file",
        "discover_chrome_cdp_target",
    ),
    "whole_body_compute.integrations.foveal_vision.engine": (
        "FovealVisionEngine",
        "capture_foveal_snapshot",
    ),
}

_LAZY_ATTR_MAP: dict[str, str] = {
    sym: mod for mod, syms in _MODULE_EXPORTS.items() for sym in syms
}

_STDLIB_LAZY_MODULES = frozenset({
    "csv",
    "hashlib",
    "hmac",
    "io",
    "json",
    "logging",
    "os",
    "re",
    "secrets",
    "socket",
    "subprocess",
    "threading",
    "time",
})

_CORE_ENV_LAZY_SYMS = frozenset({
    "wbc_bool_env",
    "wbc_env",
    "wbc_float_env",
    "wbc_is_headless",
    "wbc_is_mock_audio",
    "wbc_is_testing",
    "wbc_path_env",
    "wbc_str_env",
})

_TYPING_LAZY_SYMS = frozenset({"Any", "Dict", "List", "Optional", "Set", "Tuple", "Union"})

__all__ = tuple(sorted(_LAZY_ATTR_MAP))


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_ATTR_MAP.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in _STDLIB_LAZY_MODULES:
        mod = importlib.import_module(name)
        globals()[name] = mod
        return mod
    if name in _CORE_ENV_LAZY_SYMS:
        mod = importlib.import_module("whole_body_compute.core.env")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name == "get_wbc_data_dir":
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        globals()[name] = get_wbc_data_dir
        return get_wbc_data_dir
    if name == "Path":
        from pathlib import Path

        globals()[name] = Path
        return Path
    if name in ("Counter", "deque"):
        mod = importlib.import_module("collections")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in ("dataclass", "field"):
        mod = importlib.import_module("dataclasses")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in _TYPING_LAZY_SYMS:
        mod = importlib.import_module("typing")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
