"""Shared constants for tests that do not receive them as fixtures."""

from __future__ import annotations

import numpy as np

SHAPE: tuple[int, int, int] = (4, 5, 6)
AFFINE = np.array(
    [
        [2.0, 0.0, 0.0, -10.0],
        [0.0, 2.0, 0.0, -20.0],
        [0.0, 0.0, 2.0, -30.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
VOXEL_STREAMLINES = [
    np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]),
    np.array([[3.0, 4.0, 5.0], [2.0, 3.0, 4.0]]),
]


def synthetic_data() -> np.ndarray:
    return np.arange(np.prod(SHAPE), dtype=np.int16).reshape(SHAPE)
