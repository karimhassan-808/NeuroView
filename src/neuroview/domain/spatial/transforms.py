"""Pure affine mathematics for the domain layer.

The functions in this module deliberately depend only on NumPy.  NiBabel is
used exclusively in the infrastructure layer; the domain must be testable and
usable without any file-format library.

Internal world space is **RAS+ in millimetres**.  Voxel coordinates are
zero-based continuous indices ``(i, j, k)`` along the three voxel axes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neuroview.shared.exceptions import SpatialReferenceError

FloatArray = NDArray[np.float64]
AxisCodes = tuple[str, str, str]

_BOTTOM_ROW = np.array([0.0, 0.0, 0.0, 1.0])
_POSITIVE_CODES = ("R", "A", "S")
_NEGATIVE_CODES = ("L", "P", "I")


def validate_affine(affine: ArrayLike, *, name: str = "affine") -> FloatArray:
    """Validate a 4x4 homogeneous affine and return a private float64 copy.

    A valid affine is finite, has the homogeneous bottom row ``[0, 0, 0, 1]``,
    and has a non-singular linear part.  Shears are allowed because some real
    datasets contain them; callers can inspect :func:`affine_has_shear` when a
    warning is useful.
    """
    array = np.asarray(affine, dtype=np.float64)
    if array.shape != (4, 4):
        raise SpatialReferenceError(f"{name} must be a 4x4 matrix, received shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise SpatialReferenceError(f"{name} contains non-finite values.")
    if not np.allclose(array[3], _BOTTOM_ROW, atol=1e-6, rtol=0.0):
        raise SpatialReferenceError(
            f"{name} has an invalid homogeneous bottom row {array[3].tolist()}; "
            "expected [0, 0, 0, 1]."
        )
    determinant = float(np.linalg.det(array[:3, :3]))
    if not math.isfinite(determinant) or abs(determinant) < 1e-12:
        raise SpatialReferenceError(f"{name} is singular and cannot be inverted.")

    result = np.array(array, dtype=np.float64, order="C", copy=True)
    result.setflags(write=False)
    return result


def invert_affine(affine: ArrayLike) -> FloatArray:
    """Return the inverse of a validated affine as a read-only array."""
    validated = validate_affine(affine)
    inverse = np.linalg.inv(validated)
    inverse.setflags(write=False)
    return inverse


def apply_affine(affine: ArrayLike, points: ArrayLike) -> FloatArray:
    """Apply a 4x4 affine to one point or an array of points.

    ``points`` may have shape ``(3,)`` or ``(..., 3)``.  The affine is assumed
    to be valid; :class:`~neuroview.domain.spatial.reference.SpatialReference`
    validates it once at construction so hot paths do not pay for it.
    """
    matrix = np.asarray(affine, dtype=np.float64)
    coordinates = np.asarray(points, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise SpatialReferenceError(f"Affine must be 4x4, received shape {matrix.shape}.")
    if coordinates.ndim == 0 or coordinates.shape[-1] != 3:
        raise ValueError(f"Points must have a trailing dimension of 3, got {coordinates.shape}.")

    flat = coordinates.reshape(-1, 3)
    transformed = flat @ matrix[:3, :3].T + matrix[:3, 3]
    return cast(FloatArray, transformed.reshape(coordinates.shape))


def compose_affines(first: ArrayLike, second: ArrayLike) -> FloatArray:
    """Return ``first @ second`` for two validated affines."""
    left = validate_affine(first, name="first affine")
    right = validate_affine(second, name="second affine")
    result = left @ right
    result.setflags(write=False)
    return result


def spacing_from_affine(affine: ArrayLike) -> tuple[float, float, float]:
    """Return voxel spacing along each voxel axis, in world units (mm)."""
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise SpatialReferenceError(f"Affine must be 4x4, received shape {matrix.shape}.")
    return (
        float(np.linalg.norm(matrix[:3, 0])),
        float(np.linalg.norm(matrix[:3, 1])),
        float(np.linalg.norm(matrix[:3, 2])),
    )


def direction_matrix(affine: ArrayLike) -> FloatArray:
    """Return unit direction cosines for the three voxel axes.

    The result is a 3x3 matrix whose columns are the normalized voxel axes in
    world space.  For a sheared affine the columns are not mutually
    orthogonal; that condition is reported by :func:`affine_has_shear`.
    """
    matrix = np.asarray(affine, dtype=np.float64)
    spacing = np.asarray(spacing_from_affine(matrix))
    if np.any(spacing <= 0.0):
        raise SpatialReferenceError("Affine has a zero-length voxel axis.")
    return cast(FloatArray, matrix[:3, :3] / spacing)


def affine_has_shear(affine: ArrayLike, *, atol: float = 1e-4) -> bool:
    """Return whether the affine's linear part contains a shear."""
    directions = direction_matrix(affine)
    gram = directions.T @ directions
    return not np.allclose(gram, np.eye(3), atol=atol, rtol=0.0)


def affine_to_axis_codes(affine: ArrayLike) -> AxisCodes:
    """Return the NIfTI-style axis codes for each voxel axis.

    For each voxel axis, the dominant world axis and its sign are reported.
    An identity affine yields ``('R', 'A', 'S')``; an x-flipped affine yields
    ``('L', 'A', 'S')``.  This matches NiBabel's ``aff2axcodes`` semantics
    without importing NiBabel into the domain.
    """
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise SpatialReferenceError(f"Affine must be 4x4, received shape {matrix.shape}.")

    linear = matrix[:3, :3]
    codes: list[str] = []
    for voxel_axis in range(3):
        column = linear[:, voxel_axis]
        dominant = int(np.argmax(np.abs(column)))
        value = float(column[dominant])
        if abs(value) <= 1e-12:
            raise SpatialReferenceError(f"Voxel axis {voxel_axis} has no dominant world direction.")
        codes.append(_POSITIVE_CODES[dominant] if value > 0.0 else _NEGATIVE_CODES[dominant])
    return (codes[0], codes[1], codes[2])


def affine_is_close(
    first: ArrayLike,
    second: ArrayLike,
    *,
    atol: float = 1e-3,
    rtol: float = 1e-5,
) -> bool:
    """Compare two affines with tolerances expressed in world units."""
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    return bool(np.allclose(left, right, atol=atol, rtol=rtol))


def max_affine_delta(first: ArrayLike, second: ArrayLike) -> float:
    """Return the largest absolute element difference in the spatial rows."""
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    if left.shape != (4, 4) or right.shape != (4, 4):
        raise SpatialReferenceError("Both affines must be 4x4.")
    return float(np.max(np.abs(left[:3, :] - right[:3, :])))


def origin_delta(first: ArrayLike, second: ArrayLike) -> float:
    """Return the distance between the two affine origins, in millimetres."""
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    if left.shape != (4, 4) or right.shape != (4, 4):
        raise SpatialReferenceError("Both affines must be 4x4.")
    return float(np.linalg.norm(left[:3, 3] - right[:3, 3]))


def ras_to_lps(points: ArrayLike) -> FloatArray:
    """Convert points from RAS+ to LPS coordinates (x and y are negated)."""
    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.ndim == 0 or coordinates.shape[-1] != 3:
        raise ValueError("Points must have a trailing dimension of 3.")
    converted = coordinates.copy()
    converted[..., 0] *= -1.0
    converted[..., 1] *= -1.0
    return converted


def lps_to_ras(points: ArrayLike) -> FloatArray:
    """Convert points from LPS to RAS+ coordinates.

    The RAS/LPS conversion is an involution: this is the same operation as
    :func:`ras_to_lps`, kept as a separate name for readable call sites.
    """
    return ras_to_lps(points)


def voxel_corners(shape: Sequence[int]) -> FloatArray:
    """Return the eight voxel-space corners of a 3D grid.

    Coordinates use the voxel-centre convention: a grid of shape ``(nx, ny,
    nz)`` spans indices ``0 .. n-1`` on each axis.
    """
    if len(shape) != 3:
        raise ValueError(f"Expected a 3D shape, received {tuple(shape)}.")
    dimensions = tuple(int(value) for value in shape)
    if any(value <= 0 for value in dimensions):
        raise ValueError(f"Shape values must be positive, received {dimensions}.")
    maxima = [value - 1 for value in dimensions]
    corners = [(x, y, z) for x in (0, maxima[0]) for y in (0, maxima[1]) for z in (0, maxima[2])]
    return np.asarray(corners, dtype=np.float64)


def affine_world_bounds(
    affine: ArrayLike, shape: Sequence[int]
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return the axis-aligned world bounding box of a voxel grid."""
    corners = apply_affine(affine, voxel_corners(shape))
    low = corners.min(axis=0)
    high = corners.max(axis=0)
    minimum = (float(low[0]), float(low[1]), float(low[2]))
    maximum = (float(high[0]), float(high[1]), float(high[2]))
    return (minimum, maximum)
