"""Independent data and output paths for 3D-BrainFound."""

from __future__ import annotations

import os
from pathlib import Path


def _path_from_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)

    if value:
        return Path(value).expanduser().resolve()

    return default.expanduser().resolve()


PROJECT_ROOT = Path(__file__).resolve().parents[2]

brainfound_raw = _path_from_env(
    "BRAINFOUND_RAW",
    PROJECT_ROOT / "brainfound_raw",
)

brainfound_preprocessed = _path_from_env(
    "BRAINFOUND_PREPROCESSED",
    PROJECT_ROOT / "brainfound_preprocessed",
)

brainfound_results = _path_from_env(
    "BRAINFOUND_RESULTS",
    PROJECT_ROOT / "brainfound_results",
)

PATH_ROOTS = {
    "brainfound_raw": brainfound_raw,
    "brainfound_preprocessed": brainfound_preprocessed,
    "brainfound_results": brainfound_results,
}

# Legacy manifest compatibility.
LEGACY_ROOTS = {
    "fmbench_raw": "brainfound_raw",
    "fmbench_preprocessed": "brainfound_preprocessed",
    "fmbench_results": "brainfound_results",
}


def get_path_root(name: str) -> Path:
    name = LEGACY_ROOTS.get(name, name)

    try:
        return PATH_ROOTS[name]
    except KeyError as e:
        raise KeyError(
            f"Unknown 3D-BrainFound path root: {name!r}. "
            f"Available roots: {sorted(PATH_ROOTS)}"
        ) from e


def ensure_directories() -> None:
    for path in PATH_ROOTS.values():
        path.mkdir(parents=True, exist_ok=True)
