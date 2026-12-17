"""Domain-to-VTK/PyVista conversion for volumes and tractograms.

Conversion never changes the coordinate meaning of the data:

- A volume is placed in world space with ``vtkImageData`` origin, spacing, and
  direction cosines derived from its affine.  Orthogonal affines (including
  oblique rotations and axis flips) map exactly.  Sheared affines cannot be
  represented exactly by an orthogonal image direction matrix and are rejected
  instead of being silently approximated.
- Streamline coordinates are already RAS+ millimetres and are copied into the
  polydata unchanged; no tractogram reference transform is applied.

NumPy buffers shared with VTK use ``numpy_to_vtk(..., deep=False)`` behind an
explicit lifetime guard: the buffers are retained by the returned conversion
object and attached to the PyVista dataset wrapper.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pyvista as pv
import vtk
from numpy.typing import NDArray
from vtk.util import numpy_support

from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.domain.spatial.transforms import direction_matrix, spacing_from_affine
from neuroview.shared.exceptions import RenderingError

logger = logging.getLogger(__name__)

SCALAR_ARRAY_NAME = "values"
_BUFFER_REFS_ATTR = "_neuroview_buffer_refs"


@dataclass(frozen=True, slots=True)
class VolumeConversion:
    """Result of converting a :class:`Volume` to VTK image data."""

    image: pv.ImageData
    scalar_range: tuple[float, float]
    has_finite_values: bool
    nonfinite_replaced: int = 0
    warnings: tuple[str, ...] = ()
    buffer_refs: tuple[np.ndarray[Any, Any], ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class GeometryReport:
    """What was actually displayed for a tractogram conversion."""

    source_streamlines: int
    displayed_streamlines: int
    displayed_points: int
    skipped_short_streamlines: int = 0
    skipped_nonfinite_streamlines: int = 0
    subsampled_from: int | None = None
    warnings: tuple[str, ...] = ()

    @property
    def has_geometry(self) -> bool:
        """Whether at least one drawable streamline was produced."""
        return self.displayed_streamlines > 0

    @property
    def skipped_streamlines(self) -> int:
        """Number of streamlines that could not be converted to line cells."""
        return self.skipped_short_streamlines + self.skipped_nonfinite_streamlines


@dataclass(frozen=True, slots=True)
class TractogramConversion:
    """Result of converting a :class:`Tractogram` to one VTK polydata."""

    polydata: pv.PolyData
    report: GeometryReport
    buffer_refs: tuple[np.ndarray[Any, Any], ...] = field(default=(), repr=False, compare=False)


def _attach_buffer_refs(dataset: Any, references: tuple[np.ndarray[Any, Any], ...]) -> None:
    setattr(dataset, _BUFFER_REFS_ATTR, references)


def volume_geometry(
    volume: Volume,
) -> tuple[tuple[float, float, float], tuple[float, float, float], NDArray[np.float64]]:
    """Derive VTK image origin, spacing, and direction from a volume affine.

    Raises
    ------
    RenderingError
        If the affine contains shear, which ``vtkImageData`` cannot represent
        exactly.
    """
    reference = volume.reference
    if reference.has_shear:
        raise RenderingError(
            f"Volume '{volume.name}' has a sheared affine, which the volume renderer "
            "cannot display exactly.",
            hint=(
                "NeuroView does not approximate sheared geometry. Reorient or resample "
                "the volume in a preprocessing tool to obtain an orthogonal affine."
            ),
        )
    affine = np.asarray(reference.affine, dtype=np.float64)
    spacing = spacing_from_affine(affine)
    direction = np.asarray(direction_matrix(affine), dtype=np.float64)
    orthogonality_error = float(
        np.max(np.abs(direction.T @ direction - np.eye(3, dtype=np.float64)))
    )
    if orthogonality_error > 1e-4:
        raise RenderingError(
            f"Volume '{volume.name}' does not have an orthonormal voxel orientation; "
            "its geometry cannot be displayed exactly by the volume renderer.",
            hint=(
                "NeuroView does not approximate sheared or non-orthogonal geometry. "
                "Reorient or resample the volume before rendering."
            ),
        )
    origin = (
        float(affine[0, 3]),
        float(affine[1, 3]),
        float(affine[2, 3]),
    )
    return origin, spacing, direction


def _flat_fortran_contiguous(data: NDArray[np.generic]) -> NDArray[np.generic]:
    flattened = np.asarray(data).ravel(order="F")
    if not flattened.flags["C_CONTIGUOUS"]:
        flattened = np.ascontiguousarray(flattened)
    return flattened


def _sanitize_floating_data(
    data: NDArray[np.generic],
    low: float,
) -> tuple[NDArray[np.generic], int]:
    finite_mask = np.isfinite(data)
    finite_count = int(np.count_nonzero(finite_mask))
    nonfinite_count = int(data.size - finite_count)
    if nonfinite_count == 0:
        return _flat_fortran_contiguous(data), 0
    target_dtype = np.float32 if data.dtype.itemsize <= 4 else np.float64
    sanitized = np.array(data, dtype=target_dtype, order="F", copy=True)
    sanitized[~finite_mask] = low
    return (
        cast(NDArray[np.generic], np.ascontiguousarray(sanitized.ravel(order="F"))),
        nonfinite_count,
    )


def convert_volume(volume: Volume) -> VolumeConversion:
    """Convert a domain :class:`Volume` to a PyVista ``ImageData``.

    The returned dataset carries one scalar point array named
    :data:`SCALAR_ARRAY_NAME` in VTK's x-fastest ordering.  Finite data keeps
    its native dtype; non-finite values are replaced with the minimum finite
    intensity for rendering so VTK ray casting is not corrupted by NaNs.
    """
    if not isinstance(volume, Volume):
        raise RenderingError("Volume conversion requires a Volume instance.")
    origin, spacing, direction = volume_geometry(volume)

    try:
        image: pv.ImageData = pv.ImageData(
            dimensions=volume.shape,
            spacing=spacing,
            origin=origin,
            direction_matrix=np.array(direction, dtype=np.float64, copy=True),
        )
    except Exception as exc:  # pragma: no cover - defensive VTK boundary
        raise RenderingError(
            f"Could not create VTK image data for volume '{volume.name}'.",
            hint="The volume geometry may use values unsupported by VTK.",
        ) from exc

    data = np.asarray(volume.data)
    intensity_range = volume.intensity_range()
    warnings_list: list[str] = []
    nonfinite_replaced = 0

    if intensity_range is None and np.issubdtype(data.dtype, np.floating):
        # ``Volume.intensity_range`` returns ``None`` when any non-finite
        # extremum is present.  Mixed finite/non-finite volumes still have a
        # meaningful finite range, so recover it here before falling back to
        # the all-non-finite zero field.
        finite_mask = np.isfinite(data)
        if bool(finite_mask.any()):
            finite_values = data[finite_mask]
            intensity_range = (float(finite_values.min()), float(finite_values.max()))

    if intensity_range is None:
        has_finite_values = False
        scalar_range = (0.0, 1.0)
        buffer: NDArray[np.generic] = np.zeros(int(data.size), dtype=np.float32)
        nonfinite_replaced = int(data.size)
        warnings_list.append(
            "Volume contains no finite intensities; rendering a zero-valued scalar field."
        )
    else:
        has_finite_values = True
        low, high = intensity_range
        if np.issubdtype(data.dtype, np.floating):
            buffer, nonfinite_replaced = _sanitize_floating_data(data, low)
            if nonfinite_replaced:
                warnings_list.append(
                    f"Replaced {nonfinite_replaced} non-finite voxels with the minimum "
                    "finite intensity for rendering."
                )
        else:
            buffer = _flat_fortran_contiguous(data)
        if low == high:
            scalar_range = (low - 0.5, high + 0.5)
            warnings_list.append(
                "Volume contains a constant finite intensity; expanded the display "
                "scalar range for rendering."
            )
        else:
            scalar_range = (low, high)

    try:
        vtk_array = numpy_support.numpy_to_vtk(buffer, deep=False)
        vtk_array.SetName(SCALAR_ARRAY_NAME)
        image.GetPointData().SetScalars(vtk_array)
    except Exception as exc:
        raise RenderingError(
            f"Could not upload scalar data for volume '{volume.name}' to VTK.",
            hint=f"The scalar dtype {data.dtype} may not be supported by VTK.",
        ) from exc

    references = (buffer,)
    _attach_buffer_refs(image, references)
    return VolumeConversion(
        image=image,
        scalar_range=scalar_range,
        has_finite_values=has_finite_values,
        nonfinite_replaced=nonfinite_replaced,
        warnings=tuple(warnings_list),
        buffer_refs=references,
    )


def volume_to_image_data(volume: Volume) -> pv.ImageData:
    """Return the converted VTK image for a volume.

    Lifetime references are attached to the returned object.
    """
    return convert_volume(volume).image


def _streamline_points_buffer(
    points: NDArray[np.floating],
) -> tuple[NDArray[np.floating], str | None]:
    dtype = points.dtype
    if dtype == np.float32 or dtype == np.float64:
        return np.ascontiguousarray(points), None
    if np.issubdtype(dtype, np.floating):
        target = np.float64 if dtype.itemsize > 4 else np.float32
        return (
            np.ascontiguousarray(points, dtype=target),
            f"Converted streamline coordinates from {dtype} to {target.__name__} for rendering.",
        )
    raise RenderingError(f"Streamline coordinates must be floating-point, received dtype {dtype}.")


def _empty_polydata() -> pv.PolyData:
    return pv.PolyData()


def convert_tractogram(
    tractogram: Tractogram,
    *,
    max_streamlines: int | None = None,
) -> TractogramConversion:
    """Convert a tractogram to one VTK polydata containing all line cells.

    Streamlines with fewer than two points or with non-finite coordinates are
    omitted from the display geometry and counted in the returned
    :class:`GeometryReport`.  World coordinates are preserved exactly.
    """
    if not isinstance(tractogram, Tractogram):
        raise RenderingError("Tractogram conversion requires a Tractogram instance.")
    if max_streamlines is not None:
        if isinstance(max_streamlines, bool) or not isinstance(max_streamlines, int):
            raise RenderingError("max_streamlines must be a positive integer or None.")
        if max_streamlines < 1:
            raise RenderingError("max_streamlines must be at least 1.")
    if tractogram.reference is not None and tractogram.reference.has_shear:
        logger.debug(
            "Tractogram '%s' declares a sheared reference affine; streamlines are "
            "already in world coordinates and are rendered unchanged.",
            tractogram.name,
        )

    streamlines = tractogram.streamlines
    source_count = streamlines.count
    subsampled_from: int | None = None
    selected = streamlines
    if max_streamlines is not None and source_count > max_streamlines:
        selected = streamlines.subsample(max_streamlines)
        if selected.count < source_count:
            subsampled_from = source_count

    points = np.asarray(selected.points)
    offsets = np.asarray(selected.offsets, dtype=np.int64)
    count = selected.count
    lengths = np.diff(offsets) if count else np.empty(0, dtype=np.int64)

    warnings_list: list[str] = []
    short_mask = lengths < 2 if count else np.zeros(0, dtype=bool)
    skipped_short = int(np.count_nonzero(short_mask))
    skipped_nonfinite = 0

    if points.size > 0 and np.issubdtype(points.dtype, np.floating):
        if not bool(np.isfinite(points).all()):
            bad_points = ~np.isfinite(points).all(axis=1)
            bad_cumulative = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(bad_points, dtype=np.int64))
            )
            bad_per_line = bad_cumulative[offsets[1:]] - bad_cumulative[offsets[:-1]]
            nonfinite_mask = bad_per_line > 0
            skipped_nonfinite = int(np.count_nonzero(nonfinite_mask & ~short_mask))
            valid_mask = (~short_mask) & (~nonfinite_mask)
        else:
            valid_mask = ~short_mask
    else:
        valid_mask = ~short_mask

    displayed_count = int(np.count_nonzero(valid_mask)) if count else 0
    if skipped_short:
        warnings_list.append(
            f"Skipped {skipped_short} streamline(s) with fewer than 2 points; "
            "they cannot form line cells."
        )
    if skipped_nonfinite:
        warnings_list.append(
            f"Skipped {skipped_nonfinite} streamline(s) containing non-finite coordinates."
        )

    if displayed_count == 0:
        report = GeometryReport(
            source_streamlines=source_count,
            displayed_streamlines=0,
            displayed_points=0,
            skipped_short_streamlines=skipped_short,
            skipped_nonfinite_streamlines=skipped_nonfinite,
            subsampled_from=subsampled_from,
            warnings=tuple(warnings_list),
        )
        return TractogramConversion(polydata=_empty_polydata(), report=report)

    if bool(valid_mask.all()):
        selected_points = points
    else:
        point_mask = np.repeat(valid_mask, lengths)
        selected_points = points[point_mask]

    points_buffer, dtype_warning = _streamline_points_buffer(selected_points)
    if dtype_warning is not None:
        warnings_list.append(dtype_warning)
    displayed_points = int(points_buffer.shape[0])
    valid_lengths = lengths[valid_mask]
    cell_offsets = np.empty(displayed_count + 1, dtype=np.int64)
    cell_offsets[0] = 0
    np.cumsum(valid_lengths, out=cell_offsets[1:])
    connectivity = np.arange(displayed_points, dtype=np.int64)

    try:
        points_vtk = numpy_support.numpy_to_vtk(points_buffer, deep=False)
        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(points_vtk)
        offsets_vtk = numpy_support.numpy_to_vtk(
            cell_offsets, deep=False, array_type=vtk.VTK_ID_TYPE
        )
        connectivity_vtk = numpy_support.numpy_to_vtk(
            connectivity, deep=False, array_type=vtk.VTK_ID_TYPE
        )
        cells = vtk.vtkCellArray()
        cells.SetData(offsets_vtk, connectivity_vtk)
        vtk_polydata = vtk.vtkPolyData()
        vtk_polydata.SetPoints(vtk_points)
        vtk_polydata.SetLines(cells)
        polydata = pv.wrap(vtk_polydata)
        if not isinstance(polydata, pv.PolyData):  # pragma: no cover - defensive VTK boundary
            raise RenderingError("VTK returned a non-PolyData object for streamline geometry.")
    except Exception as exc:  # pragma: no cover - defensive VTK boundary
        raise RenderingError(
            f"Could not create VTK polydata for tractogram '{tractogram.name}'.",
            hint="The streamline point buffer could not be uploaded to VTK.",
        ) from exc

    references = (points_buffer, cell_offsets, connectivity)
    _attach_buffer_refs(polydata, references)
    report = GeometryReport(
        source_streamlines=source_count,
        displayed_streamlines=displayed_count,
        displayed_points=displayed_points,
        skipped_short_streamlines=skipped_short,
        skipped_nonfinite_streamlines=skipped_nonfinite,
        subsampled_from=subsampled_from,
        warnings=tuple(warnings_list),
    )
    return TractogramConversion(polydata=polydata, report=report, buffer_refs=references)


def tractogram_to_polydata(
    tractogram: Tractogram,
    *,
    max_streamlines: int | None = None,
) -> pv.PolyData:
    """Return the converted VTK polydata for a tractogram.

    Lifetime references are attached to the returned object.
    """
    return convert_tractogram(tractogram, max_streamlines=max_streamlines).polydata


__all__ = [
    "SCALAR_ARRAY_NAME",
    "GeometryReport",
    "TractogramConversion",
    "VolumeConversion",
    "convert_tractogram",
    "convert_volume",
    "tractogram_to_polydata",
    "volume_geometry",
    "volume_to_image_data",
]
