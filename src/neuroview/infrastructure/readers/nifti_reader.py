"""NiBabel-backed NIfTI volume reader."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
from nibabel.nifti1 import Nifti1Header, Nifti1Image
from nibabel.nifti2 import Nifti2Header, Nifti2Image
from numpy.typing import NDArray

from neuroview.domain.entities.volume import Volume, VolumeMetadata
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.infrastructure.readers.file_validation import (
    ensure_readable_file,
    ensure_supported_format,
)
from neuroview.shared.config import SUPPORTED_VOLUME_SUFFIXES
from neuroview.shared.exceptions import (
    DatasetLoadError,
    InvalidVolumeError,
    SpatialReferenceError,
)

logger = logging.getLogger(__name__)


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


NiftiImage = Nifti1Image | Nifti2Image


def _float_or_none(value: object) -> float | None:
    try:
        converted = float(cast(Any, value))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(converted):
        return None
    return converted


def _int_or_none(value: object) -> int | None:
    try:
        return int(cast(Any, value))
    except (TypeError, ValueError):
        return None


def _header_value(header: object, key: str, default: object = None) -> object:
    try:
        return cast(Any, header)[key]
    except (KeyError, ValueError, TypeError):
        return default


class NiftiVolumeReader:
    """Read ``.nii`` and ``.nii.gz`` files into domain volumes.

    The reader preserves the original data dtype and affine.  Scaling encoded
    in the NIfTI header is applied by NiBabel when the data proxy is realized;
    the resulting dtype and the chosen affine source are recorded in metadata.
    """

    supported_suffixes: tuple[str, ...] = SUPPORTED_VOLUME_SUFFIXES

    def can_read(self, path: Path) -> bool:
        return any(str(path).lower().endswith(suffix) for suffix in self.supported_suffixes)

    def read(self, path: Path) -> Volume:
        source = ensure_supported_format(
            path,
            self.supported_suffixes,
            format_name="NIfTI",
        )
        source = ensure_readable_file(source)

        try:
            image = cast(NiftiImage, nib.load(str(source)))
        except Exception as exc:
            raise DatasetLoadError(
                f"Unable to read NIfTI file '{source.name}'.",
                hint="Verify that the file is a valid NIfTI-1 or NIfTI-2 image.",
            ) from exc

        if image.ndim != 3:
            raise InvalidVolumeError(
                f"NIfTI image '{source.name}' has {image.ndim} dimensions "
                f"(shape {image.shape}); NeuroView 0.1 supports 3D scalar volumes only.",
                hint="Extract a single 3D volume before loading it.",
            )

        try:
            data = np.asanyarray(image.dataobj)
        except Exception as exc:
            raise DatasetLoadError(
                f"The NIfTI image '{source.name}' could not be decoded.",
                hint="The file may be truncated or use an unsupported data encoding.",
            ) from exc

        if data.ndim != 3:
            raise InvalidVolumeError(
                f"NIfTI data for '{source.name}' is {data.ndim}D after decoding; "
                "a 3D volume is required."
            )

        try:
            reference = SpatialReference.from_affine(image.affine, shape=data.shape)
        except SpatialReferenceError as exc:
            raise InvalidVolumeError(
                f"NIfTI file '{source.name}' has an unusable spatial affine: {exc}"
            ) from exc

        metadata = self._extract_metadata(source, image, data)
        logger.debug(
            "Read NIfTI %s: shape=%s dtype=%s affine_source=%s",
            source.name,
            data.shape,
            data.dtype,
            metadata.affine_source,
        )
        return Volume(
            data=data,
            reference=reference,
            name=source.name,
            metadata=metadata,
        )

    def _extract_metadata(
        self,
        source: Path,
        image: NiftiImage,
        data: NDArray[np.generic],
    ) -> VolumeMetadata:
        header = image.header
        sform_code = _int_or_none(_header_value(header, "sform_code"))
        qform_code = _int_or_none(_header_value(header, "qform_code"))
        if sform_code is not None and sform_code > 0:
            affine_source = "sform"
        elif qform_code is not None and qform_code > 0:
            affine_source = "qform"
        else:
            affine_source = "fallback"

        units: str | None = None
        extra: dict[str, object] = {
            "original_shape": [int(value) for value in image.shape],
            "zooms": [float(value) for value in image.header.get_zooms()[:3]],
        }
        if isinstance(header, Nifti1Header | Nifti2Header):
            try:
                spatial, temporal = header.get_xyzt_units()
                units = f"{spatial}/{temporal}" if spatial or temporal else None
            except (TypeError, ValueError):
                units = None
            try:
                extra["qform"] = header.get_qform().tolist()
                extra["sform"] = header.get_sform().tolist()
            except (AttributeError, ValueError):
                pass

        return VolumeMetadata(
            format="NIfTI",
            source_path=str(source.resolve()),
            data_dtype=str(data.dtype),
            header_dtype=str(header.get_data_dtype()),
            affine_source=affine_source,
            qform_code=qform_code,
            sform_code=sform_code,
            intent_code=_int_or_none(_header_value(header, "intent_code")),
            intent_name=_text(_header_value(header, "intent_name")),
            description=_text(_header_value(header, "descrip")),
            cal_min=_float_or_none(_header_value(header, "cal_min")),
            cal_max=_float_or_none(_header_value(header, "cal_max")),
            slope=_float_or_none(_header_value(header, "scl_slope")),
            intercept=_float_or_none(_header_value(header, "scl_inter")),
            units=units,
            extra=extra,
        )
