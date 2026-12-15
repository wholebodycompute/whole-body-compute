"""Backward-compatible root shim for whole_body_compute.onboarding.license."""

import importlib as _il
import importlib.util as _ilu
import pathlib as _pl
import sys as _sys

if __name__ == "whole_body_compute.license":
    _sys.modules[__name__] = _il.import_module("whole_body_compute.onboarding.license")
else:
    _s = _ilu.spec_from_file_location(__name__, _pl.Path(__file__).resolve().parent / "onboarding" / "license.py")
    assert _s is not None and _s.loader is not None
    _sys.modules[__name__] = _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    globals().update(_m.__dict__)
