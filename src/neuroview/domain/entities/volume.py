"""Volume domain entity and its format-neutral metadata."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from neuroview.domain.spatial.reference import SpatialReference, WorldBounds
from neuroview.shared.exceptions import InvalidVolumeError, SpatialReferenceError


def _freeze_mapping(values: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(dict(values))


@dataclass(frozen=True, slots=True)
class VolumeMetadata:
    """Provenance and header information for a volume.

    Fields are format-neutral.  Format-specific values that do not deserve a
    dedicated field belong in :attr:`extra`.
    """

    format: str = "unknown"
    source_path: str | None = None
    data_dtype: str | None = None
    header_dtype: str | None = None
    affine_source: str | None = None
    qform_code: int | None = None
    sform_code: int | None = None
    intent_code: int | None = None
    intent_name: str | None = None
    description: str | None = None
    cal_min: float | None = None
    cal_max: float | None = None
    slope: float | None = None
    intercept: float | None = None
    units: str | None = None
    extra: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra", _freeze_mapping(self.extra))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dictionary."""
        return {
            "format": self.format,
            "source_path": self.source_path,
            "data_dtype": self.data_dtype,
            "header_dtype": self.header_dtype,
            "affine_source": self.affine_source,
            "qform_code": self.qform_code,
            "sform_code": self.sform_code,
            "intent_code": self.intent_code,
            "intent_name": self.intent_name,
            "description": self.description,
            "cal_min": self.cal_min,
            "cal_max": self.cal_max,
            "slope": self.slope,
            "intercept": self.intercept,
            "units": self.units,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True, slots=True)
class Volume:
    """A 3D scalar image with its voxel-to-world geometry.

    The data array is intentionally not copied.  Readers own the array and
    must not mutate it after construction.  Only 3D scalar volumes are accepted
    in Release 0.1; higher-dimensional images are rejected explicitly rather
    than silently squeezed.
    """

    data: NDArray[np.generic]
    reference: SpatialReference
    name: str = "volume"
    metadata: VolumeMetadata = field(default_factory=VolumeMetadata)

    def __post_init__(self) -> None:
        data = self.data
        if not isinstance(data, np.ndarray):
            data = np.asarray(data)
        if data.ndim != 3:
            raise InvalidVolumeError(
                f"Volume data must be 3D, received {data.ndim} dimensions (shape {data.shape})."
            )
        if any(size <= 0 for size in data.shape):
            raise InvalidVolumeError(f"Volume dimensions must be positive, got {data.shape}.")
        if not np.issubdtype(data.dtype, np.number) or np.issubdtype(
            data.dtype, np.complexfloating
        ):
            raise InvalidVolumeError(
                f"Volume data must be real-valued, received dtype {data.dtype}."
            )

        reference = self.reference
        if reference.shape is None:
            try:
                reference = reference.with_shape(data.shape)
            except SpatialReferenceError as exc:
                raise InvalidVolumeError(str(exc)) from exc
        elif reference.shape != data.shape:
            raise InvalidVolumeError(
                f"Reference shape {reference.shape} does not match volume shape {data.shape}."
            )

        name = self.name.strip() or "volume"
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "name", name)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.data.shape  # type: ignore[return-value]

    @property
    def dtype(self) -> np.dtype[np.generic]:
        return self.data.dtype

    @property
    def spacing(self) -> tuple[float, float, float]:
        return self.reference.spacing

    @property
    def orientation(self) -> tuple[str, str, str]:
        return self.reference.axis_codes

    @property
    def world_bounds(self) -> WorldBounds:
        bounds = self.reference.world_bounds
        if bounds is None:  # pragma: no cover - the shape is always known here
            raise InvalidVolumeError("Volume reference has no shape.")
        return bounds

    @property
    def voxel_count(self) -> int:
        return int(np.prod(self.shape))

    def voxel_to_world(self, voxels: Sequence[float] | NDArray[np.floating]) -> NDArray[np.float64]:
        """Transform continuous voxel coordinates to world space."""
        return self.reference.voxel_to_world(voxels)

    def world_to_voxel(self, world: Sequence[float] | NDArray[np.floating]) -> NDArray[np.float64]:
        """Transform world coordinates to continuous voxel indices."""
        return self.reference.world_to_voxel(world)

    def value_at_voxel(self, voxel: Sequence[int]) -> float:
        """Return the sample at an integer voxel index.

        Raises
        ------
        IndexError
            If the index is outside the volume.
        """
        if len(voxel) != 3:
            raise IndexError("Voxel coordinates must contain three indices.")
        indices = tuple(int(value) for value in voxel)
        for axis, (index, size) in enumerate(zip(indices, self.shape, strict=True)):
            if index < 0 or index >= size:
                raise IndexError(
                    f"Voxel index {indices} is outside the volume shape {self.shape} "
                    f"on axis {axis}."
                )
        return float(self.data[indices])

    def value_at_world(self, world: Sequence[float]) -> float | None:
        """Return the nearest-voxel sample at a world coordinate.

        ``None`` is returned when the coordinate falls outside the grid.
        """
        voxel = self.reference.world_to_voxel(np.asarray(world, dtype=np.float64))
        indices = np.rint(voxel).astype(np.int64)
        if np.any(indices < 0) or np.any(indices >= np.asarray(self.shape)):
            return None
        return self.value_at_voxel(tuple(int(value) for value in indices))

    def intensity_range(self) -> tuple[float, float] | None:
        """Return the finite intensity range, or ``None`` for an all-NaN volume.

        This is an O(n) scan.  Callers should compute it once when a transfer
        function is created rather than on every frame.
        """
        data = self.data
        if data.size == 0:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            low = float(np.nanmin(data).item())
            high = float(np.nanmax(data).item())
        if not np.isfinite(low) or not np.isfinite(high):
            return None
        return (low, high)

    def is_same_geometry_as(self, other: Volume) -> bool:
        """Return whether two volumes share shape and affine."""
        return self.reference.is_compatible_with(other.reference)

    def __repr__(self) -> str:
        return (
            f"Volume(name={self.name!r}, shape={self.shape}, "
            f"spacing={self.spacing}, orientation={self.orientation})"
        )
