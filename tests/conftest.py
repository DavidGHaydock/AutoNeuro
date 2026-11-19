import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "autoNeuro"))
sys.path.insert(0, str(REPO_ROOT))

import os

os.chdir(REPO_ROOT)
