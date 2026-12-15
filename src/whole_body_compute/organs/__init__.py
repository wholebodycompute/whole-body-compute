"""
Anatomical Organ Registry for Whole Body Compute.
Exposes the 5 Core Organs (`check_5_organs`) and closed-loop reflex checks.
"""

from __future__ import annotations

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "check_5_organs": ("whole_body_compute.doctor", "check_5_organs"),
    "check_10_organs": ("whole_body_compute.doctor", "check_10_organs"),
    "check_organ_heart": ("whole_body_compute.doctor", "check_organ_heart"),
    "check_organ_skeleton": ("whole_body_compute.doctor", "check_organ_skeleton"),
    "check_organ_brainstem": ("whole_body_compute.doctor", "check_organ_brainstem"),
    "check_organ_prefrontal": ("whole_body_compute.doctor", "check_organ_prefrontal"),
    "check_organ_nervous_system": ("whole_body_compute.doctor", "check_organ_nervous_system"),
    "check_organ_mouth_and_ears": ("whole_body_compute.doctor", "check_organ_mouth_and_ears"),
    "check_organ_the_eyes": ("whole_body_compute.doctor", "check_organ_the_eyes"),
    "check_organ_hippocampus": ("whole_body_compute.doctor", "check_organ_hippocampus"),
    "check_organ_the_hands": ("whole_body_compute.doctor", "check_organ_the_hands"),
    "check_organ_blood_brain_barrier": ("whole_body_compute.doctor", "check_organ_blood_brain_barrier"),
    "check_organ_bbb": ("whole_body_compute.doctor", "check_organ_bbb"),
    "check_organ_immune_system": ("whole_body_compute.doctor", "check_organ_immune_system"),
    "check_organ_circadian": ("whole_body_compute.doctor", "check_organ_circadian"),
    "exercise_5_organ_reflex_loop": ("whole_body_compute.doctor", "exercise_5_organ_reflex_loop"),
    "exercise_10_organ_reflex_loop": ("whole_body_compute.doctor", "exercise_10_organ_reflex_loop"),
    "AntibodyRecord": ("whole_body_compute.organs.immune", "AntibodyRecord"),
    "AntibodyRegistry": ("whole_body_compute.organs.immune", "AntibodyRegistry"),
    "BloodBrainBarrier": ("whole_body_compute.organs.immune", "BloodBrainBarrier"),
    "EpithelialScreenFilter": ("whole_body_compute.organs.immune", "EpithelialScreenFilter"),
    "OrganImmuneSystem": ("whole_body_compute.organs.immune", "OrganImmuneSystem"),
    "VascularTrafficMonitor": ("whole_body_compute.organs.immune", "VascularTrafficMonitor"),
    "sanitize_untrusted_screen_text": ("whole_body_compute.organs.immune", "sanitize_untrusted_screen_text"),
    "slice_post_tool_output_buffer": ("whole_body_compute.organs.immune", "slice_post_tool_output_buffer"),
    "format_airlock_receipt": ("whole_body_compute.organs.immune_vault", "format_airlock_receipt"),
    "get_airlock_vault_dir": ("whole_body_compute.organs.immune_vault", "get_airlock_vault_dir"),
    "prune_airlock_vault": ("whole_body_compute.organs.immune_vault", "prune_airlock_vault"),
    "read_airlock_blob_slice": ("whole_body_compute.organs.immune_vault", "read_airlock_blob_slice"),
    "store_airlock_blob": ("whole_body_compute.organs.immune_vault", "store_airlock_blob"),
    "SensoryCephalicReflex": ("whole_body_compute.local.supervisor", "SensoryCephalicReflex"),
    "default_sensory_reflex": ("whole_body_compute.local.supervisor", "default_sensory_reflex"),
    "trigger_cephalic_prewarm": ("whole_body_compute.local.supervisor", "trigger_cephalic_prewarm"),
    "OrganEyes": ("whole_body_compute.organs.eyes", "OrganEyes"),
    "inspect_app": ("whole_body_compute.organs.eyes", "inspect_app"),
    "drive_app": ("whole_body_compute.organs.eyes", "drive_app"),
    "OrganEars": ("whole_body_compute.organs.ears", "OrganEars"),
    "HotkeyStateMachine": ("whole_body_compute.organs.ears", "HotkeyStateMachine"),
    "LiveDifferentialTyper": ("whole_body_compute.organs.ears", "LiveDifferentialTyper"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_IMPORTS:
        import importlib

        mod_name, attr_name = _LAZY_IMPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AntibodyRecord",
    "AntibodyRegistry",
    "BloodBrainBarrier",
    "EpithelialScreenFilter",
    "HotkeyStateMachine",
    "LiveDifferentialTyper",
    "OrganEars",
    "OrganEyes",
    "OrganImmuneSystem",
    "SensoryCephalicReflex",
    "VascularTrafficMonitor",
    "check_5_organs",
    "check_10_organs",
    "check_organ_bbb",
    "check_organ_blood_brain_barrier",
    "check_organ_brainstem",
    "check_organ_circadian",
    "check_organ_heart",
    "check_organ_hippocampus",
    "check_organ_immune_system",
    "check_organ_mouth_and_ears",
    "check_organ_nervous_system",
    "check_organ_prefrontal",
    "check_organ_skeleton",
    "check_organ_the_eyes",
    "check_organ_the_hands",
    "default_sensory_reflex",
    "drive_app",
    "exercise_5_organ_reflex_loop",
    "exercise_10_organ_reflex_loop",
    "format_airlock_receipt",
    "get_airlock_vault_dir",
    "inspect_app",
    "prune_airlock_vault",
    "read_airlock_blob_slice",
    "sanitize_untrusted_screen_text",
    "slice_post_tool_output_buffer",
    "store_airlock_blob",
    "trigger_cephalic_prewarm",
]
