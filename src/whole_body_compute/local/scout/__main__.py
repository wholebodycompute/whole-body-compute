"""Module entrypoint for `python -m whole_body_compute.local.scout`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
