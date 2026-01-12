from __future__ import annotations

import sys
from pathlib import Path

EXAMPLES_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXAMPLES_DIR.parent
DATA_DIR: Path = REPO_ROOT / "data"
OUTPUT_DIR: Path = REPO_ROOT / "output"


def ensure_repo_root_on_path() -> None:
    repo_root_str = str(REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


ensure_repo_root_on_path()
