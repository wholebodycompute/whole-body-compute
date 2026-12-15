"""Cached `.pyc` entrypoint wrapper for `whole_body_compute.organs.immune`."""

from __future__ import annotations

import os
import sys

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from whole_body_compute.organs.immune.fast_entry import cli_hook_main

if __name__ == "__main__":
    raise SystemExit(cli_hook_main())
