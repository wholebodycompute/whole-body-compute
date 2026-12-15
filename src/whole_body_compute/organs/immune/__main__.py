"""CLI module entrypoint for `python -m whole_body_compute.organs.immune`."""

from __future__ import annotations

from .fast_entry import cli_hook_main

if __name__ == "__main__":
    raise SystemExit(cli_hook_main())
