"""Cohesive <=750L submodules backing `whole_body_compute.onboarding.begin`."""

from __future__ import annotations

import sys
from typing import Any


def _fg(name: str, default: Any) -> Any:
    """Resolve `name` from the `onboarding.begin` facade when loaded so monkeypatches apply."""
    mod = sys.modules.get("whole_body_compute.onboarding.begin") or sys.modules.get(
        "whole_body_compute.begin"
    )
    if mod is not None:
        return getattr(mod, name, default)
    return default
