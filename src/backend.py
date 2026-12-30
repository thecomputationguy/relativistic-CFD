# src/backend.py
"""Array backend switcher for CPU (NumPy) and optional GPU (CuPy) execution.

Usage:
    from src.backend import xp, to_cpu, set_backend, get_backend

To force GPU execution from the shell (once CuPy is installed):
    PowerShell: $env:RCFD_BACKEND="gpu"
    Bash:       export RCFD_BACKEND=gpu
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

# Check if CuPy is installed
try:
    import cupy as cp  # type: ignore[import-not-found]

    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False

# Active array module (defaults to NumPy)
xp: Any = np
_active_backend: str = "cpu"


def set_backend(backend: str = "cpu") -> Any:
    """Switch the active array backend between 'cpu' (NumPy) and 'gpu' (CuPy)."""
    global xp, _active_backend

    choice = backend.strip().lower()
    if choice in ("cpu", "numpy", "np"):
        xp = np
        _active_backend = "cpu"
    elif choice in ("gpu", "cupy", "cp", "cuda"):
        if not HAS_CUPY:
            raise ImportError(
                "CuPy is not installed. Install GPU dependencies with: "
                "uv sync --extra gpu"
            )
        xp = cp
        _active_backend = "gpu"
    else:
        raise ValueError(
            f"Unknown backend '{backend}'. Expected 'cpu' (numpy) or 'gpu' (cupy)."
        )
    return xp


def get_backend() -> str:
    """Return the name of the currently active backend ('cpu' or 'gpu')."""
    return _active_backend


def to_cpu(arr: Any) -> np.ndarray:
    """Convert an array from the active backend to a NumPy array (e.g., for Matplotlib)."""
    if HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)


def to_backend(arr: Any, dtype: Any = None) -> Any:
    """Move an array or Python sequence onto the currently active backend."""
    return xp.asarray(arr, dtype=dtype)


# Initialize from environment variable if set (defaults to CPU)
_env_backend = os.environ.get("RCFD_BACKEND", "cpu")
if _env_backend.strip().lower() != "cpu":
    set_backend(_env_backend)