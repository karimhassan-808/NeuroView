"""Spatial reference component.

A :class:`SpatialReference` couples a 4x4 voxel-to-world affine with the voxel
grid it describes.  All references in NeuroView share the same world space:
RAS+ millimetres.  Consequently there is no world-to-world transform; datasets
are compared by their affines, and points are converted through voxel space
only when a grid-specific coordinate is needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neuroview.domain.spatial.transforms import (
    affine_has_shear,
    affine_is_close,
    affine_to_axis_codes,
    affine_world_bounds,
    apply_affine,
    invert_affine,
    spacing_from_affine,
    validate_affine,
)
from neuroview.shared.config import DEFAULT_AFFINE_ATOL_MM, DEFAULT_AFFINE_RTOL
from neuroview.shared.exceptions import SpatialReferenceError

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class WorldBounds:
    """Axis-aligned bounding box in RAS+ world space (millimetres)."""

    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            (self.minimum[0] + self.maximum[0]) / 2.0,
            (self.minimum[1] + self.maximum[1]) / 2.0,
            (self.minimum[2] + self.maximum[2]) / 2.0,
        )

    @property
    def size(self) -> tuple[float, float, float]:
        return (
            self.maximum[0] - self.minimum[0],
            self.maximum[1] - self.minimum[1],
            self.maximum[2] - self.minimum[2],
        )

    def contains(self, points: ArrayLike, *, tolerance: float = 0.0) -> NDArray[np.bool_]:
        """Return a boolean mask for points inside the box."""
        coordinates = np.asarray(points, dtype=np.float64)
        if coordinates.ndim == 0 or coordinates.shape[-1] != 3:
            raise ValueError("Points must have a trailing dimension of 3.")
        minimum = np.asarray(self.minimum) - tolerance
        maximum = np.asarray(self.maximum) + tolerance
        flat = coordinates.reshape(-1, 3)
        mask = np.all((flat >= minimum) & (flat <= maximum), axis=1)
        return cast(NDArray[np.bool_], mask.reshape(coordinates.shape[:-1]))

    def as_dict(self) -> dict[str, list[float]]:
        return {"minimum": list(self.minimum), "maximum": list(self.maximum)}


def _validate_shape(shape: Sequence[int] | None) -> tuple[int, int, int] | None:
    if shape is None:
        return None
    values = tuple(shape)
    if len(values) != 3:
        raise SpatialReferenceError(
            f"A 3D reference shape is required, received {len(values)} dimensions."
        )
    normalized: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | np.integer):
            raise SpatialReferenceError(
                f"Shape values must be positive integers, received {values}."
            )
        integer = int(value)
        if integer <= 0:
            raise SpatialReferenceError(
                f"Shape values must be positive integers, received {values}."
            )
        normalized.append(integer)
    return (normalized[0], normalized[1], normalized[2])


class SpatialReference:
    """Voxel-to-world geometry for a 3D dataset.

    The affine is copied and made read-only at construction.  The inverse and
    orientation are precomputed because they are needed on every interaction
    in the application.
    """

    __slots__ = ("_affine", "_axis_codes", "_has_shear", "_inverse", "_shape", "_spacing")

    def __init__(
        self,
        affine: ArrayLike,
        shape: Sequence[int] | None = None,
    ) -> None:
        validated = validate_affine(affine)
        self._affine = validated
        self._inverse = invert_affine(validated)
        self._shape = _validate_shape(shape)
        self._axis_codes = affine_to_axis_codes(validated)
        self._spacing = spacing_from_affine(validated)
        self._has_shear = affine_has_shear(validated)

    @classmethod
    def from_affine(cls, affine: ArrayLike, shape: Sequence[int] | None = None) -> SpatialReference:
        """Construct a reference from a voxel-to-world affine."""
        return cls(affine, shape)

    @property
    def affine(self) -> FloatArray:
        """The read-only voxel-to-world affine (RAS+ mm)."""
        return self._affine

    @property
    def inverse_affine(self) -> FloatArray:
        """The read-only world-to-voxel affine."""
        return self._inverse

    @property
    def shape(self) -> tuple[int, int, int] | None:
        """Voxel grid shape, or ``None`` when it is unknown."""
        return self._shape

    @property
    def axis_codes(self) -> tuple[str, str, str]:
        """NIfTI-style orientation codes for the three voxel axes."""
        return self._axis_codes

    @property
    def spacing(self) -> tuple[float, float, float]:
        """Voxel spacing in millimetres."""
        return self._spacing

    @property
    def has_shear(self) -> bool:
        """Whether the affine's linear part contains a shear."""
        return self._has_shear

    @property
    def is_orthogonal(self) -> bool:
        """Whether the three voxel axes are mutually orthogonal."""
        return not self._has_shear

    @property
    def world_bounds(self) -> WorldBounds | None:
        """World-space bounding box, or ``None`` if the shape is unknown."""
        if self._shape is None:
            return None
        minimum, maximum = affine_world_bounds(self._affine, self._shape)
        return WorldBounds(minimum=minimum, maximum=maximum)

    def with_shape(self, shape: Sequence[int]) -> SpatialReference:
        """Return a reference with the same affine and a known shape."""
        normalized = _validate_shape(shape)
        if self._shape is not None and self._shape != normalized:
            raise SpatialReferenceError(
                f"Reference shape {self._shape} does not match data shape {normalized}."
            )
        if self._shape == normalized:
            return self
        return SpatialReference(self._affine, normalized)

    def voxel_to_world(self, voxels: ArrayLike) -> FloatArray:
        """Transform continuous voxel coordinates to RAS+ millimetres."""
        return apply_affine(self._affine, voxels)

    def world_to_voxel(self, world: ArrayLike) -> FloatArray:
        """Transform RAS+ millimetre coordinates to continuous voxel indices."""
        return apply_affine(self._inverse, world)

    def voxel_to_voxel(self, voxels: ArrayLike, other: SpatialReference) -> FloatArray:
        """Transform continuous voxel coordinates into another grid."""
        return other.world_to_voxel(self.voxel_to_world(voxels))

    def affine_matches(
        self,
        other: SpatialReference,
        *,
        atol: float = DEFAULT_AFFINE_ATOL_MM,
        rtol: float = DEFAULT_AFFINE_RTOL,
    ) -> bool:
        """Compare the affine with another reference."""
        return affine_is_close(self._affine, other._affine, atol=atol, rtol=rtol)

    def shape_matches(self, other: SpatialReference) -> bool | None:
        """Compare grid shapes.

        Returns ``None`` when either shape is unknown, because an unknown shape
        must not be reported as a mismatch.
        """
        if self._shape is None or other._shape is None:
            return None
        return self._shape == other._shape

    def is_compatible_with(
        self,
        other: SpatialReference,
        *,
        atol: float = DEFAULT_AFFINE_ATOL_MM,
        rtol: float = DEFAULT_AFFINE_RTOL,
    ) -> bool:
        """Return whether two references describe the same grid geometry.

        A shape mismatch is only reported when both shapes are known.  The
        affine is authoritative for coordinate alignment; shape equality is an
        additional consistency check.
        """
        if not self.affine_matches(other, atol=atol, rtol=rtol):
            return False
        return self.shape_matches(other) is not False

    def describe(self) -> dict[str, object]:
        """Return a JSON-friendly summary for diagnostics and the UI."""
        bounds = self.world_bounds
        return {
            "affine": [[float(value) for value in row] for row in self._affine],
            "shape": list(self._shape) if self._shape is not None else None,
            "spacing_mm": [float(value) for value in self._spacing],
            "axis_codes": list(self._axis_codes),
            "has_shear": self._has_shear,
            "world_bounds": bounds.as_dict() if bounds is not None else None,
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpatialReference):
            return NotImplemented
        return self._shape == other._shape and bool(np.array_equal(self._affine, other._affine))

    def __hash__(self) -> int:
        return hash((self._shape, self._affine.tobytes()))

    def __repr__(self) -> str:
        shape = self._shape if self._shape is not None else "unknown"
        return (
            f"SpatialReference(shape={shape}, spacing={self._spacing}, "
            f"orientation={self._axis_codes})"
        )
