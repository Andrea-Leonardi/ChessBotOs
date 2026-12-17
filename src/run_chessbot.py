"""ChessBotOs main entry point.

Usage (from ChessBotOs root):
    python src/run_chessbot.py --port COM3 --source http://192.168.1.79/
"""

from __future__ import annotations

import os
import sys

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.robot.controller import main

if __name__ == "__main__":
    main()
