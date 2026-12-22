"""Local resource roots, configurable for an external training workspace."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = Path(os.environ.get("NUTRI_REPO", ROOT.parent)).resolve()
DATA = Path(os.environ.get("NUTRI_DATA", REPO)).resolve()
RUN = Path(os.environ.get("NUTRI_RUN", DATA / "validation_runs")).resolve()
