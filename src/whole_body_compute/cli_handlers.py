"""Backward-compatible root shim aliasing `whole_body_compute.cli.handlers`."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("whole_body_compute.cli.handlers")
