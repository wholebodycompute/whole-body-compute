"""Whole Body Compute — FinOps, Blood-Brain Barrier Shield Ledger & Spend Audits."""

from __future__ import annotations

import importlib as _il
from typing import Any

__all__ = [
    "cloud_audit",
    "finops_audit",
    "grok_audit",
    "harness_digest",
    "headless_alerts",
    "hygiene_audit",
    "lower",
    "shield",
    "subscription_audit",
    "universal_spend",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        return _il.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
