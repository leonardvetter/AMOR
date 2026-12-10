"""Helpers for DIS fitting in training-normalized coordinates."""

from __future__ import annotations

import numpy as np


def channel_std_flat(x_std: np.ndarray, c_in: int, spatial_size: int) -> np.ndarray:
    """Per-channel std -> flat (c_in * spatial_size,) matching (S,C,*,*) -> (S,-1) row-major."""
    s = np.asarray(x_std, dtype=np.float64).reshape(-1)
    if s.size == c_in:
        return np.repeat(s, spatial_size)
    if s.size == c_in * spatial_size:
        return s
    raise ValueError(f"expected std length {c_in} or {c_in * spatial_size}, got {s.size}")
