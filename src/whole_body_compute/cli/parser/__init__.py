"""Modular argument parser package for the Whole Body Compute CLI (`body` / `wbc`)."""

from __future__ import annotations

import argparse
from typing import Any

from whole_body_compute import __version__

SINGLE_ORGAN_KEYS: tuple[str, ...] = ('heart', 'skeleton', 'brainstem', 'prefrontal', 'nervous', 'voice', 'eyes', 'hippocampus', 'memory', 'hands', 'bbb', 'immune', 'circadian', 'sleep')


def _load_single_organ_dispatch() -> dict[str, Any]:
    from whole_body_compute.doctor import (
        check_organ_brainstem,
        check_organ_circadian,
        check_organ_heart,
        check_organ_hippocampus,
        check_organ_immune_system,
        check_organ_mouth_and_ears,
        check_organ_nervous_system,
        check_organ_prefrontal,
        check_organ_skeleton,
        check_organ_the_eyes,
        check_organ_the_hands,
    )

    return {
        "heart": check_organ_heart,
        "skeleton": check_organ_skeleton,
        "brainstem": check_organ_brainstem,
        "prefrontal": check_organ_prefrontal,
        "nervous": check_organ_nervous_system,
        "voice": check_organ_mouth_and_ears,
        "eyes": check_organ_the_eyes,
        "hippocampus": check_organ_hippocampus,
        "memory": check_organ_hippocampus,
        "hands": check_organ_the_hands,
        "bbb": check_organ_immune_system,
        "immune": check_organ_immune_system,
        "circadian": check_organ_circadian,
        "sleep": check_organ_circadian,
    }


def __getattr__(name: str) -> Any:
    if name == "SINGLE_ORGAN_DISPATCH":
        val = _load_single_organ_dispatch()
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_parser() -> argparse.ArgumentParser:
    from whole_body_compute.cli.parser.license_train import register_license_and_train
    from whole_body_compute.cli.parser.people_maintainer import (
        register_people_and_maintainer,
    )
    from whole_body_compute.cli.parser.proxy_memo_partners import (
        register_proxy_memo_and_partners,
    )
    from whole_body_compute.cli.parser.setup_hub import register_setup_and_hub
    from whole_body_compute.cli.parser.shield_local_dev import (
        register_shield_and_local_dev,
    )
    from whole_body_compute.cli.parser.skills_organs import register_skills_and_organs
    from whole_body_compute.cli.parser.system_finops import register_system_and_finops

    parser = argparse.ArgumentParser(
        prog="body",
        description="Whole Body Compute - 5-Organ Sovereign Agent Runtime",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Power-user & plumbing commands (all active, run `body <cmd> --help`):\n"
            "  Local Metal & Git : implement, loop, commit, checkpoint, rem-sleep, radix-cache, perfusion\n"
            "  Telemetry & Hub   : stats, telemetry, logs, team-sync, search, pull, publish, airlock\n"
            "  Diagnostics/Hooks : exercise, chaos, arena, immune-hook, import-screenpipe\n"
            "  Legacy Organ Alias: skeleton, brainstem, prefrontal, nervous, voice, hippocampus, immune, circadian, sleep"
        ),
    )
    parser.add_argument("--version", action="version", version=f"body (whole-body-compute) {__version__}")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    register_setup_and_hub(subparsers)
    register_people_and_maintainer(subparsers)
    register_system_and_finops(subparsers)
    register_license_and_train(subparsers)
    register_shield_and_local_dev(subparsers)
    register_skills_and_organs(subparsers)
    register_proxy_memo_and_partners(subparsers)
    return parser


def setup_parser() -> argparse.ArgumentParser:
    """Construct and return the CLI argument parser."""
    return build_parser()


__all__ = ["SINGLE_ORGAN_DISPATCH", "SINGLE_ORGAN_KEYS", "build_parser", "setup_parser"]
