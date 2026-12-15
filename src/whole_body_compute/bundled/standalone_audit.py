"""Editable-checkout trampoline delegating to canonical `<repo_root>/docs/audit.py`.

In built wheels, Hatchling `force-include` replaces this file directly with `docs/audit.py`.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

_TRAMPOLINE_FILE = __file__
_CANONICAL_AUDIT = Path(_TRAMPOLINE_FILE).resolve().parents[3] / "docs" / "audit.py"
if not _CANONICAL_AUDIT.is_file():
    raise FileNotFoundError(f"Canonical audit script not found: {_CANONICAL_AUDIT}")

_SPEC = importlib.util.spec_from_file_location(__name__, _CANONICAL_AUDIT)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load canonical audit spec: {_CANONICAL_AUDIT}")

try:
    _SELF_MOD = sys.modules.get(__name__) or types.ModuleType(__name__)
    _SPEC.loader.exec_module(_SELF_MOD)
    if _SELF_MOD.__dict__ is not globals():
        globals().update(_SELF_MOD.__dict__)
finally:
    __file__ = _TRAMPOLINE_FILE
    __wbc_canonical_audit_path__ = _CANONICAL_AUDIT
