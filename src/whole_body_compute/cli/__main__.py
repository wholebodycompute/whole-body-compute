"""Entrypoint for `python -m whole_body_compute.cli`."""

from __future__ import annotations

import sys

from whole_body_compute.cli import main

if __name__ == "__main__":
    sys.exit(main())
