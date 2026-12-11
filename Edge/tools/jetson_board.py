#!/usr/bin/env python3
"""Standalone Python 3.6 entry point for the shared Jetson qualification tool."""
import sys
from pathlib import Path

try:
    from birdcam import jetson_board
except ImportError:  # Standalone board kit on Python 3.6.
    import importlib.util
    folder = Path(__file__).resolve().parents[1] / "jetson_board"
    spec = importlib.util.spec_from_file_location("jetson_board", str(folder / "__init__.py"))
    jetson_board = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jetson_board)

if __name__ == "__main__":
    jetson_board.main()
else:
    # Preserve imports from the original standalone tool.
    sys.modules[__name__] = jetson_board
