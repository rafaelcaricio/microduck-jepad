#!/usr/bin/env python3
"""Compatibility shim for `python3 jepad/calibrate.py` -> `jepad.calibrate`."""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from jepad.calibrate import main

if __name__ == "__main__":
    main()
