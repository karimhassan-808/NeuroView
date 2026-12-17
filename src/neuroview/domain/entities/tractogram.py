"""Tractogram domain entity.

TRK streamlines are stored by the file format in world coordinates (RAS+ mm).
The entity keeps them in that space explicitly.  The TRK header's
``voxel_to_rasmm`` affine is retained as an optional :class:`SpatialReference`
so the application can verify alignment with an MRI volume before overlaying.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from neuroview.domain.entities.streamlines import Streamlines
from neuroview.domain.spatial.reference import SpatialReference, WorldBounds


@dataclass(frozen=True, slots=True)
class TractogramMetadata:
    """Provenance and header information for a tractogram."""

    format: str = "unknown"
    source_path: str | None = None
    data_dtype: str | None = None
    dimensions: tuple[int, int, int] | None = None
    voxel_sizes: tuple[float, float, float] | None = None
    declared_streamline_count: int | None = None
    extra: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra", MappingProxyType(dict(self.extra)))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dictionary."""
        return {
            "format": self.format,
            "source_path": self.source_path,
            "data_dtype": self.data_dtype,
            "dimensions": list(self.dimensions) if self.dimensions is not None else None,
            "voxel_sizes": list(self.voxel_sizes) if self.voxel_sizes is not None else None,
            "declared_streamline_count": self.declared_streamline_count,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True, slots=True)
class Tractogram:
    """A collection of streamlines in RAS+ millimetre world space.

    ``reference`` describes the voxel grid declared by the tractography file.
    It is ``None`` when the file did not provide usable reference geometry.
    NeuroView never invents or silently applies a reference transform.
    """

    streamlines: Streamlines
    reference: SpatialReference | None = None
    name: str = "tractogram"
    metadata: TractogramMetadata = field(default_factory=TractogramMetadata)

    def __post_init__(self) -> None:
        if not isinstance(self.streamlines, Streamlines):
            raise TypeError("streamlines must be a Streamlines instance.")
        if self.reference is not None and not isinstance(self.reference, SpatialReference):
            raise TypeError("reference must be a SpatialReference or None.")
        object.__setattr__(self, "name", self.name.strip() or "tractogram")

    @property
    def count(self) -> int:
        """Number of streamlines."""
        return self.streamlines.count

    @property
    def total_points(self) -> int:
        """Total number of points."""
        return self.streamlines.total_points

    @property
    def has_reference(self) -> bool:
        """Whether the file declared usable reference geometry."""
        return self.reference is not None

    @property
    def reference_affine(self) -> np.ndarray | None:
        """The TRK reference voxel-to-RAS affine, if available."""
        return None if self.reference is None else self.reference.affine

    @property
    def world_bounds(self) -> WorldBounds | None:
        """World-space bounding box of the streamlines."""
        return self.streamlines.bounds()

    def lengths(self) -> np.ndarray:
        """Per-streamline lengths in millimetres."""
        return self.streamlines.lengths()

    def __repr__(self) -> str:
        return (
            f"Tractogram(name={self.name!r}, streamlines={self.count}, "
            f"points={self.total_points}, has_reference={self.has_reference})"
        )
