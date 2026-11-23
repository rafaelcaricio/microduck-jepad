#!/usr/bin/env python3
"""Compatibility shim for `python3 jepad/jepad.py` -> `jepad.daemon`."""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from jepad.daemon import *  # noqa: F401, F403, E402
from jepad.daemon import main  # noqa: E402

if __name__ == "__main__":
    main()
