"""Daily Active Coach v1 core engine (`key_area`, `coach_stacker`, `outcome_tracker`)."""

from __future__ import annotations

from .coach_stacker import build_daily_coach_snapshot, replay_daily_coach_shadow
from .key_area import evaluate_key_area
from .outcome_tracker import record_daily_coach_action

__all__ = [
    "build_daily_coach_snapshot",
    "evaluate_key_area",
    "record_daily_coach_action",
    "replay_daily_coach_shadow",
]
