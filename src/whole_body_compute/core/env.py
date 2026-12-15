"""Zero-dependency WBC_* / legacy VOICEFI_* environment and data-dir helpers."""

from __future__ import annotations

import os
from pathlib import Path

_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})

__all__ = [
    "wbc_bool_env",
    "wbc_data_dir",
    "wbc_env",
    "wbc_float_env",
    "wbc_int_env",
    "wbc_is_headless",
    "wbc_is_mock_audio",
    "wbc_is_testing",
    "wbc_path_env",
    "wbc_str_env",
]


def _resolve_env_keys(name: str, legacy_name: str | None = None) -> tuple[str, str | None]:
    """Return `(primary_key, legacy_key)` prioritizing `WBC_*` over `VOICEFI_*`."""
    if legacy_name is not None:
        return (name, legacy_name)
    if name.startswith("WBC_"):
        return (name, "VOICEFI_" + name[4:])
    if name.startswith("VOICEFI_"):
        return ("WBC_" + name[8:], name)
    return ("WBC_" + name, "VOICEFI_" + name)


def wbc_env(
    name: str,
    default: str | None = None,
    *,
    legacy_name: str | None = None,
    strip: bool = False,
    allow_empty: bool = False,
) -> str | None:
    """Resolve `WBC_*` environment variable with automatic `VOICEFI_*` fallback."""
    primary, legacy = _resolve_env_keys(name, legacy_name)
    val = os.environ.get(primary)
    if val is not None and strip:
        val = val.strip()
    has_primary = val is not None and (allow_empty or val != "")
    is_hermetic_placeholder = bool(has_primary and val is not None and "wbc_hermetic" in val)
    if legacy:
        lval = os.environ.get(legacy)
        if lval is not None and strip:
            lval = lval.strip()
        has_legacy = lval is not None and (allow_empty or lval != "")
        if is_hermetic_placeholder and has_legacy and lval is not None and "wbc_hermetic" not in lval:
            return lval
        if not has_primary and has_legacy:
            return lval
    if is_hermetic_placeholder and primary not in ("WBC_DATA_DIR", "WBC_HOME"):
        explicit_dir = (
            os.environ.get("WBC_DATA_DIR")
            or os.environ.get("VOICEFI_DATA_DIR")
            or os.environ.get("WBC_HOME")
            or os.environ.get("VOICEFI_HOME")
        )
        if explicit_dir and "wbc_hermetic" not in explicit_dir:
            return default
    if has_primary:
        return val
    return default


def wbc_str_env(
    name: str,
    default: str = "",
    *,
    legacy_name: str | None = None,
    strip: bool = True,
) -> str:
    """Resolve a non-empty string env var, falling back to `default`."""
    val = wbc_env(name, None, legacy_name=legacy_name, strip=strip, allow_empty=False)
    return default if val is None else val


def wbc_bool_env(
    name: str,
    default: bool = False,
    *,
    legacy_name: str | None = None,
) -> bool:
    """Resolve a boolean env var; explicit `WBC_*=0/false` never falls back to `VOICEFI_*`."""
    primary, legacy = _resolve_env_keys(name, legacy_name)
    raw = os.environ.get(primary)
    if raw is not None and raw.strip() != "":
        low = raw.strip().lower()
        if low in _TRUE_VALUES:
            return True
        if low in _FALSE_VALUES:
            return False
        return default
    if legacy:
        lraw = os.environ.get(legacy)
        if lraw is not None and lraw.strip() != "":
            low = lraw.strip().lower()
            if low in _TRUE_VALUES:
                return True
            if low in _FALSE_VALUES:
                return False
            return default
    return default


def wbc_int_env(
    name: str,
    default: int = 0,
    *,
    legacy_name: str | None = None,
) -> int:
    """Resolve an integer env var with safe fallback on missing/empty/invalid values."""
    primary, legacy = _resolve_env_keys(name, legacy_name)
    for key in (primary, legacy):
        if not key:
            continue
        raw = os.environ.get(key)
        if raw is None:
            continue
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            return int(stripped)
        except ValueError:
            continue
    return default


def wbc_float_env(
    name: str,
    default: float = 0.0,
    *,
    legacy_name: str | None = None,
) -> float:
    """Resolve a float env var with safe fallback on missing/empty/invalid values."""
    primary, legacy = _resolve_env_keys(name, legacy_name)
    for key in (primary, legacy):
        if not key:
            continue
        raw = os.environ.get(key)
        if raw is None:
            continue
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            return float(stripped)
        except ValueError:
            continue
    return default


def wbc_path_env(
    name: str,
    default: Path | str | None = None,
    *,
    legacy_name: str | None = None,
    expanduser: bool = True,
) -> Path | None:
    """Resolve a `Path` from env var or `default`, expanding `~` when `expanduser=True`."""
    raw = wbc_env(name, None, legacy_name=legacy_name, strip=True, allow_empty=False)
    if raw is not None:
        p = Path(raw)
        return p.expanduser() if expanduser else p
    if default is None:
        return None
    dp = Path(default)
    return dp.expanduser() if expanduser else dp


def wbc_data_dir(*, legacy_fallback: bool = False, create: bool = False) -> Path:
    """Resolve the active Whole Body Compute data directory dynamically on every call."""
    raw = wbc_env("WBC_DATA_DIR", strip=True) or wbc_env("WBC_HOME", strip=True)
    if raw:
        target = Path(raw).expanduser()
    else:
        home = Path.home()
        primary = home / ".whole_body_compute"
        legacy_dir = home / ".voicefi"
        if legacy_fallback and not primary.exists() and legacy_dir.exists():
            target = legacy_dir
        else:
            target = primary
    if create:
        if target.is_symlink():
            raise PermissionError(f"Refusing to create or use symlinked data directory: {target}")
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
    return target


def wbc_is_headless() -> bool:
    """Return True when headless mode is enabled (`WBC_HEADLESS` / `VOICEFI_HEADLESS`)."""
    return wbc_bool_env("WBC_HEADLESS")


def wbc_is_testing(*, include_pytest: bool = False) -> bool:
    """Return True when test mode is enabled (`WBC_TESTING` / `VOICEFI_TESTING`)."""
    return wbc_bool_env("WBC_TESTING") or (include_pytest and "PYTEST_CURRENT_TEST" in os.environ)


def wbc_is_mock_audio() -> bool:
    """Return True when mock audio mode is enabled (`WBC_MOCK_AUDIO` / `VOICEFI_MOCK_AUDIO`)."""
    return wbc_bool_env("WBC_MOCK_AUDIO")
