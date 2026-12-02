from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI  # noqa: F401 - explicit import for Vercel FastAPI detector

# Ensure project root (MLOP_VAC/) is on sys.path so both
# `backend.main` and `eval_causal` import cleanly on Vercel.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import app  # noqa: E402, F401
