"""Reader registry for extension-based format dispatch."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from neuroview.application.session.dataset import DatasetKind
from neuroview.domain.interfaces.tract_reader import TractogramReader
from neuroview.domain.interfaces.volume_reader import VolumeReader
from neuroview.infrastructure.readers.file_validation import (
    format_supported_suffixes,
    normalize_path,
)
from neuroview.infrastructure.readers.nifti_reader import NiftiVolumeReader
from neuroview.infrastructure.readers.trk_reader import TrkReader
from neuroview.shared.exceptions import UnsupportedFormatError


class ReaderRegistry:
    """Selects a reader for a path without hard-coding format logic in callers."""

    def __init__(
        self,
        volume_readers: Sequence[VolumeReader] | None = None,
        tractogram_readers: Sequence[TractogramReader] | None = None,
    ) -> None:
        self._volume_readers = tuple(volume_readers or (NiftiVolumeReader(),))
        self._tractogram_readers = tuple(tractogram_readers or (TrkReader(),))

    @property
    def volume_readers(self) -> tuple[VolumeReader, ...]:
        return self._volume_readers

    @property
    def tractogram_readers(self) -> tuple[TractogramReader, ...]:
        return self._tractogram_readers

    def volume_reader_for(self, path: str | Path) -> VolumeReader:
        source = normalize_path(path)
        for reader in self._volume_readers:
            if reader.can_read(source):
                return reader
        raise UnsupportedFormatError(
            f"Unsupported volume format for '{source.name}'.",
            hint=(
                "Supported volume formats: "
                f"{format_supported_suffixes(NiftiVolumeReader.supported_suffixes)}."
            ),
        )

    def tractogram_reader_for(self, path: str | Path) -> TractogramReader:
        source = normalize_path(path)
        for reader in self._tractogram_readers:
            if reader.can_read(source):
                return reader
        raise UnsupportedFormatError(
            f"Unsupported tractogram format for '{source.name}'.",
            hint=(
                "Supported tractography formats: "
                f"{format_supported_suffixes(TrkReader.supported_suffixes)}."
            ),
        )

    def detect_kind(self, path: str | Path) -> DatasetKind:
        source = normalize_path(path)
        is_volume = any(reader.can_read(source) for reader in self._volume_readers)
        is_tractogram = any(reader.can_read(source) for reader in self._tractogram_readers)
        if is_volume and not is_tractogram:
            return DatasetKind.VOLUME
        if is_tractogram and not is_volume:
            return DatasetKind.TRACTOGRAM
        if is_volume and is_tractogram:
            raise UnsupportedFormatError(
                f"Ambiguous file format for '{source.name}'.",
                hint="More than one reader claims this file extension.",
            )
        supported = list(NiftiVolumeReader.supported_suffixes) + list(TrkReader.supported_suffixes)
        raise UnsupportedFormatError(
            f"Unsupported file format for '{source.name}'.",
            hint=f"Supported formats: {format_supported_suffixes(supported)}.",
        )


def default_registry() -> ReaderRegistry:
    """Return the production reader set."""
    return ReaderRegistry()
