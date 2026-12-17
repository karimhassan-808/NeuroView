"""Efficient immutable storage for a collection of streamlines.

The representation is a flat ``(M, 3)`` point buffer plus ``(S + 1,)`` offsets.
It avoids one Python object per streamline and gives renderers a single
contiguous array to upload.  Individual streamlines are exposed as read-only
views.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import DTypeLike, NDArray

from neuroview.domain.spatial.reference import WorldBounds
from neuroview.shared.exceptions import InvalidTractogramError


@dataclass(frozen=True, slots=True)
class Streamlines:
    """Immutable flat-buffer streamline collection.

    Parameters
    ----------
    points:
        ``(M, 3)`` array of point coordinates.  The constructor takes
        ownership, makes the array read-only, and does not copy it when it is
        already contiguous.
    offsets:
        ``(S + 1,)`` integer offsets into ``points``.  ``offsets[0]`` is 0 and
        ``offsets[-1]`` is ``M``; repeated offsets represent empty streamlines.
    """

    points: NDArray[np.floating]
    offsets: NDArray[np.int64]

    def __post_init__(self) -> None:
        points = np.asarray(self.points)
        if points.ndim != 2 or points.shape[1] != 3:
            raise InvalidTractogramError(
                f"Streamline points must have shape (M, 3), received {points.shape}."
            )
        if not np.issubdtype(points.dtype, np.floating):
            if np.issubdtype(points.dtype, np.integer):
                points = points.astype(np.float32)
            else:
                raise InvalidTractogramError(
                    f"Streamline points must be real-valued, received dtype {points.dtype}."
                )
        points = np.ascontiguousarray(points)
        points.setflags(write=False)

        offsets = np.asarray(self.offsets)
        if offsets.ndim != 1 or offsets.size == 0:
            raise InvalidTractogramError("Streamline offsets must be a non-empty 1D array.")
        if not np.issubdtype(offsets.dtype, np.integer):
            raise InvalidTractogramError(
                f"Streamline offsets must be integers, received dtype {offsets.dtype}."
            )
        offsets = np.ascontiguousarray(offsets.astype(np.int64, copy=False))
        if int(offsets[0]) != 0:
            raise InvalidTractogramError("The first streamline offset must be 0.")
        if int(offsets[-1]) != len(points):
            raise InvalidTractogramError(
                f"The final streamline offset ({int(offsets[-1])}) does not match "
                f"the point count ({len(points)})."
            )
        if np.any(np.diff(offsets) < 0):
            raise InvalidTractogramError("Streamline offsets must be non-decreasing.")
        offsets.setflags(write=False)

        object.__setattr__(self, "points", points)
        object.__setattr__(self, "offsets", offsets)

    @classmethod
    def empty(cls, dtype: DTypeLike = np.float32) -> Streamlines:
        """Return an empty collection."""
        return cls(np.empty((0, 3), dtype=dtype), np.zeros(1, dtype=np.int64))

    @classmethod
    def from_flat(
        cls,
        points: NDArray[np.floating],
        offsets: NDArray[np.int64],
    ) -> Streamlines:
        """Build from a flat buffer and offsets, transferring ownership."""
        return cls(points, offsets)

    @classmethod
    def from_list(cls, streamlines: Iterable[NDArray[np.floating]]) -> Streamlines:
        """Build from an iterable of ``(N, 3)`` arrays.

        The input arrays are not retained.  A single contiguous buffer is
        allocated, which is the representation used throughout the application.
        """
        arrays = [np.asarray(streamline) for streamline in streamlines]
        for index, array in enumerate(arrays):
            if array.ndim != 2 or array.shape[1] != 3:
                raise InvalidTractogramError(
                    f"Streamline {index} must have shape (N, 3), received {array.shape}."
                )

        if not arrays:
            return cls.empty()

        dtype = np.result_type(*(array.dtype for array in arrays))
        if not np.issubdtype(dtype, np.floating):
            dtype = np.dtype(np.float32)

        points = np.concatenate(
            [array.astype(dtype, copy=False) for array in arrays],
            axis=0,
        )
        lengths = np.fromiter((len(array) for array in arrays), dtype=np.int64, count=len(arrays))
        offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths)))
        return cls(points, offsets)

    @property
    def count(self) -> int:
        """Number of streamlines."""
        return int(len(self.offsets) - 1)

    @property
    def total_points(self) -> int:
        """Total number of points across all streamlines."""
        return int(len(self.points))

    @property
    def dtype(self) -> np.dtype[np.floating]:
        """NumPy dtype of the point buffer."""
        return self.points.dtype

    @property
    def memory_bytes(self) -> int:
        """Bytes occupied by the point and offset buffers."""
        return int(self.points.nbytes + self.offsets.nbytes)

    def streamline(self, index: int) -> NDArray[np.floating]:
        """Return a read-only view of one streamline."""
        normalized = index + self.count if index < 0 else index
        if normalized < 0 or normalized >= self.count:
            raise IndexError(f"Streamline index {index} is out of range for {self.count} lines.")
        start = int(self.offsets[normalized])
        end = int(self.offsets[normalized + 1])
        return self.points[start:end]

    def __iter__(self) -> Iterator[NDArray[np.floating]]:
        for index in range(self.count):
            yield self.streamline(index)

    def __len__(self) -> int:
        return self.count

    def lengths(self) -> NDArray[np.float64]:
        """Return the polyline length of each streamline, in world units."""
        lengths = np.zeros(self.count, dtype=np.float64)
        if self.total_points < 2:
            return lengths

        differences = np.diff(self.points, axis=0)
        segment_lengths = np.sqrt(np.einsum("ij,ij->i", differences, differences))
        for index in range(self.count):
            start = int(self.offsets[index])
            end = int(self.offsets[index + 1])
            if end - start > 1:
                lengths[index] = float(segment_lengths[start : end - 1].sum())
        return lengths

    def bounds(self) -> WorldBounds | None:
        """Return the world-space bounding box, or ``None`` if empty."""
        if self.total_points == 0:
            return None
        low = self.points.min(axis=0)
        high = self.points.max(axis=0)
        minimum = (float(low[0]), float(low[1]), float(low[2]))
        maximum = (float(high[0]), float(high[1]), float(high[2]))
        return WorldBounds(minimum=minimum, maximum=maximum)

    def subset(self, indices: Sequence[int] | NDArray[np.integer]) -> Streamlines:
        """Return a new collection containing the selected streamlines."""
        requested = np.asarray(indices)
        if requested.ndim == 0:
            requested = requested.reshape(1)
        if requested.ndim != 1:
            raise ValueError("Streamline indices must be one-dimensional.")
        if requested.size == 0:
            return Streamlines.empty(dtype=self.dtype)
        if not np.issubdtype(requested.dtype, np.integer):
            raise TypeError("Streamline indices must be integers.")

        normalized = requested.astype(np.int64, copy=True)
        normalized[normalized < 0] += self.count
        if np.any((normalized < 0) | (normalized >= self.count)):
            raise IndexError("One or more streamline indices are out of range.")
        if normalized.size == 0:
            return Streamlines.empty(dtype=self.dtype)

        parts = [
            self.points[int(self.offsets[index]) : int(self.offsets[index + 1])]
            for index in normalized
        ]
        lengths = np.fromiter((len(part) for part in parts), dtype=np.int64, count=len(parts))
        points = np.concatenate(parts, axis=0)
        offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths)))
        return Streamlines(points, offsets)

    def subsample(self, max_count: int) -> Streamlines:
        """Return at most ``max_count`` evenly spaced streamlines.

        Even spacing is deterministic and preserves coverage across the
        original ordering, which is preferable to taking a prefix.
        """
        if max_count < 1:
            raise ValueError("max_count must be at least 1.")
        if self.count <= max_count:
            return self
        indices = np.linspace(0, self.count - 1, num=max_count).round().astype(np.int64)
        # ``round`` can theoretically repeat an index for very small counts;
        # unique keeps the resulting collection well-defined.
        return self.subset(np.unique(indices))

    def to_list(self, *, copy: bool = False) -> list[NDArray[np.floating]]:
        """Return a list of per-streamline arrays.

        ``copy=False`` returns read-only views and is suitable for consumers
        such as NiBabel that only read the data.
        """
        if copy:
            return [self.streamline(index).copy() for index in range(self.count)]
        return [self.streamline(index) for index in range(self.count)]

    def __repr__(self) -> str:
        return f"Streamlines(count={self.count}, points={self.total_points}, dtype={self.dtype})"
