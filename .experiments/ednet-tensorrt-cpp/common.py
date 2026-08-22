from __future__ import annotations

import os
import sys
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
EDNET_ROOT = PROJECT_ROOT / ".experiments" / "EDNet"
DEPENDENCY_ROOT = EXPERIMENT_ROOT / "python-packages"
MODEL_ROOT = EXPERIMENT_ROOT / "models"
RESULT_ROOT = EXPERIMENT_ROOT / "results"


def configure_imports() -> None:
    """Expose isolated deployment packages without shadowing project NumPy."""
    sys.path.insert(0, str(EDNET_ROOT))
    sys.path.append(str(DEPENDENCY_ROOT))
    libs = DEPENDENCY_ROOT / "tensorrt_libs"
    if os.name == "nt" and libs.is_dir():
        os.add_dll_directory(str(libs))


def ensure_directories() -> None:
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)

