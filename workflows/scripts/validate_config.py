#!/usr/bin/env python3
"""Thin wrapper around `src/tools/validate_config.py`.

Keeps `coffea4bees/workflows/scripts/validate_config.py` usable as a standalone
CLI and importable module without duplicating the validator implementation.
"""
from __future__ import annotations

import sys
from pathlib import Path


def _find_tools_dir() -> Path:
    """Locate `src/tools` containing `validate_config.py`."""
    candidates = [
        *(p / "src" / "tools" for p in Path(__file__).resolve().parents),
        Path.cwd() / "src" / "tools",
        *(p / "src" / "tools" for p in Path.cwd().parents),
    ]
    for cand in candidates:
        if (cand / "validate_config.py").is_file():
            return cand
    raise RuntimeError("Could not locate 'src/tools/validate_config.py' from script or cwd")


_TOOLS_DIR = str(_find_tools_dir())
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from validate_config import *  # noqa: E402,F401,F403
from validate_config import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
