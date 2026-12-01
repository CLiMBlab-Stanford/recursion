#!/usr/bin/env python3
"""Evaluate sentences locally using the shared computation code."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from evaluate_sentences import main

if __name__ == "__main__":
    sys.exit(main())
