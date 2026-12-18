# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 14:13:14 2026

@author: sai
"""

from pathlib import Path
import runpy

PROJECT_ROOT = Path(__file__).resolve().parent
DASHBOARD_PATH = PROJECT_ROOT / "frontend" / "dashboard.py"

if not DASHBOARD_PATH.exists():
    raise FileNotFoundError(
        f"Dashboard not found: {DASHBOARD_PATH}"
    )

runpy.run_path(str(DASHBOARD_PATH), run_name="__main__")