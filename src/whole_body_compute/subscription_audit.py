"""Backward-compatible root shim for whole_body_compute.finops.subscription_audit."""

from __future__ import annotations

import importlib as _il
import sys as _sys

_sys.modules[__name__] = _il.import_module("whole_body_compute.finops.subscription_audit")
