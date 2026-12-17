"""NiBabel-backed TRK tractography reader.

TRK streamlines are defined by the format in RAS+ millimetres.  The reader
keeps them in that world space and separately retains the header's
``voxel_to_rasmm`` affine as the reference grid used for MRI compatibility
checks.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
from nibabel.streamlines import TrkFile

from neuroview.domain.entities.streamlines import Streamlines
from neuroview.domain.entities.tractogram import Tractogram, TractogramMetadata
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.infrastructure.readers.file_validation import (
    ensure_readable_file,
    ensure_supported_format,
)
from neuroview.shared.config import SUPPORTED_TRACTOGRAM_SUFFIXES
from neuroview.shared.exceptions import (
    DatasetLoadError,
    InvalidTractogramError,
    SpatialReferenceError,
)

logger = logging.getLogger(__name__)


def _as_int_tuple(value: object, length: int = 3) -> tuple[int, ...] | None:
    try:
        array = np.asarray(value).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size < length:
        return None
    try:
        return tuple(int(item) for item in array[:length])
    except (TypeError, ValueError):
        return None


def _as_float_tuple(value: object, length: int = 3) -> tuple[float, ...] | None:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size < length or not np.all(np.isfinite(array[:length])):
        return None
    return tuple(float(item) for item in array[:length])


def _text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        value = value.reshape(-1)[0]
    if isinstance(value, bytes | np.bytes_):
        return bytes(value).decode("utf-8", errors="replace").strip() or None
    if isinstance(value, str | np.str_):
        return str(value).strip() or None
    return str(value).strip() or None


class TrkReader:
    """Read ``.trk`` streamlines into a domain tractogram."""

    supported_suffixes: tuple[str, ...] = SUPPORTED_TRACTOGRAM_SUFFIXES

    def can_read(self, path: Path) -> bool:
        return any(str(path).lower().endswith(suffix) for suffix in self.supported_suffixes)

    def read(self, path: Path) -> Tractogram:
        source = ensure_supported_format(
            path,
            self.supported_suffixes,
            format_name="TRK",
        )
        source = ensure_readable_file(source)

        try:
            loaded = nib.streamlines.load(str(source), lazy_load=False)
        except Exception as exc:
            raise DatasetLoadError(
                f"Unable to read TRK file '{source.name}'.",
                hint="Verify that the file is a valid TrackVis .trk file.",
            ) from exc

        if not isinstance(loaded, TrkFile):
            raise InvalidTractogramError(
                f"'{source.name}' did not decode as a TrackVis tractogram."
            )

        try:
            streamline_arrays = [np.asarray(streamline) for streamline in loaded.streamlines]
            streamlines = Streamlines.from_list(streamline_arrays)
        except (TypeError, ValueError, InvalidTractogramError) as exc:
            raise InvalidTractogramError(
                f"TRK file '{source.name}' contains malformed streamline data: {exc}"
            ) from exc

        reference, reference_error = self._build_reference(loaded)
        metadata = self._extract_metadata(source, loaded, streamlines, reference_error)

        logger.debug(
            "Read TRK %s: streamlines=%d points=%d has_reference=%s",
            source.name,
            streamlines.count,
            streamlines.total_points,
            reference is not None,
        )
        return Tractogram(
            streamlines=streamlines,
            reference=reference,
            name=source.name,
            metadata=metadata,
        )

    def _build_reference(self, loaded: TrkFile) -> tuple[SpatialReference | None, str | None]:
        raw_affine = loaded.header.get("voxel_to_rasmm")
        if raw_affine is None:
            return (None, "TRK header does not contain voxel_to_rasmm.")

        dimensions = _as_int_tuple(loaded.header.get("dimensions"))
        shape: tuple[int, int, int] | None = None
        if (
            dimensions is not None
            and all(value > 0 for value in dimensions)
            and int(np.prod(dimensions)) > 1
        ):
            shape = (dimensions[0], dimensions[1], dimensions[2])

        try:
            reference = SpatialReference.from_affine(raw_affine, shape)
        except SpatialReferenceError as exc:
            return (None, f"TRK voxel_to_rasmm is unusable: {exc}")
        return (reference, None)

    def _extract_metadata(
        self,
        source: Path,
        loaded: TrkFile,
        streamlines: Streamlines,
        reference_error: str | None,
    ) -> TractogramMetadata:
        header = loaded.header
        dimensions = _as_int_tuple(header.get("dimensions"))
        voxel_sizes = _as_float_tuple(header.get("voxel_sizes"))
        declared_count = header.get("nb_streamlines")
        if declared_count is None:
            declared_count = header.get("n_count")
        try:
            declared_count_int = int(cast(Any, declared_count))
        except (TypeError, ValueError):
            declared_count_int = None

        extra: dict[str, object] = {
            "streamline_count": streamlines.count,
            "point_count": streamlines.total_points,
        }
        for key in (
            "id",
            "version",
            "hdr_size",
            "scanner_name",
            "software",
            "software_version",
            "voxel_order",
        ):
            value = _text(header.get(key))
            if value is not None:
                extra[key] = value
        raw_affine = header.get("voxel_to_rasmm")
        if raw_affine is not None:
            with suppress(TypeError, ValueError):
                extra["voxel_to_rasmm"] = np.asarray(raw_affine, dtype=np.float64).tolist()
        if reference_error is not None:
            extra["reference_error"] = reference_error

        return TractogramMetadata(
            format="TRK",
            source_path=str(source.resolve()),
            data_dtype=str(streamlines.dtype),
            dimensions=(
                (dimensions[0], dimensions[1], dimensions[2]) if dimensions is not None else None
            ),
            voxel_sizes=(
                (voxel_sizes[0], voxel_sizes[1], voxel_sizes[2])
                if voxel_sizes is not None
                else None
            ),
            declared_streamline_count=declared_count_int,
            extra=extra,
        )
