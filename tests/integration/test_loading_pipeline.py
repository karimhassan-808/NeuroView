"""End-to-end data pipeline tests: readers -> use cases -> session -> validator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuroview.application.services import AlignmentVerdict, SpatialCompatibilityService
from neuroview.application.session import DatasetKind, DatasetStatus, SessionManager
from neuroview.application.use_cases import LoadTractogramUseCase, LoadVolumeUseCase
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.infrastructure.readers import (
    NiftiVolumeReader,
    ReaderRegistry,
    TrkReader,
    default_registry,
)
from neuroview.shared.exceptions import DatasetLoadError, UnsupportedFormatError


def test_registry_dispatches_by_extension(nifti_writer, trk_writer) -> None:
    registry = default_registry()
    nifti = nifti_writer()
    trk = trk_writer()
    assert registry.detect_kind(nifti) is DatasetKind.VOLUME
    assert registry.detect_kind(trk) is DatasetKind.TRACTOGRAM
    assert isinstance(registry, ReaderRegistry)
    assert isinstance(registry.volume_reader_for(nifti), NiftiVolumeReader)
    assert registry.volume_reader_for(nifti).can_read(nifti)
    assert isinstance(registry.tractogram_reader_for(trk), TrkReader)
    assert registry.tractogram_reader_for(trk).can_read(trk)


def test_registry_rejects_unknown_format(tmp_path: Path) -> None:
    registry = default_registry()
    with pytest.raises(UnsupportedFormatError):
        registry.detect_kind(tmp_path / "image.dcm")
    with pytest.raises(UnsupportedFormatError):
        registry.volume_reader_for(tmp_path / "bundle.trk")
    with pytest.raises(UnsupportedFormatError):
        registry.tractogram_reader_for(tmp_path / "volume.nii.gz")


def test_load_volume_and_tractogram_and_validate(nifti_writer, trk_writer) -> None:
    registry = default_registry()
    session = SessionManager()

    nifti_path = nifti_writer("T1.nii.gz")
    volume_snapshot = LoadVolumeUseCase(registry.volume_reader_for(nifti_path), session).execute(
        nifti_path
    )
    trk_path = trk_writer("WholeBrain.trk")
    trk_snapshot = LoadTractogramUseCase(registry.tractogram_reader_for(trk_path), session).execute(
        trk_path
    )

    assert volume_snapshot.status is DatasetStatus.READY
    assert trk_snapshot.status is DatasetStatus.READY
    assert len(session) == 2
    assert isinstance(volume_snapshot.dataset, Volume)
    assert isinstance(trk_snapshot.dataset, Tractogram)

    report = SpatialCompatibilityService().evaluate(volume_snapshot.dataset, trk_snapshot.dataset)
    assert report.verdict is AlignmentVerdict.COMPATIBLE
    assert report.is_overlay_safe


def test_mismatched_trk_reference_blocks_overlay(nifti_writer, trk_writer) -> None:
    registry = default_registry()
    nifti_path = nifti_writer()
    shifted = np.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, -20.0],
            [0.0, 0.0, 2.0, -30.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    trk_path = trk_writer("shifted.trk", header_affine=shifted)
    volume = registry.volume_reader_for(nifti_path).read(nifti_path)
    tractogram = registry.tractogram_reader_for(trk_path).read(trk_path)
    report = SpatialCompatibilityService().evaluate(volume, tractogram)
    assert report.verdict is AlignmentVerdict.INCOMPATIBLE
    assert not report.is_overlay_safe
    assert any(issue.code == "affine_mismatch" for issue in report.issues)


def test_loading_missing_file_leaves_failed_entry(tmp_path: Path) -> None:
    registry = default_registry()
    session = SessionManager()
    missing = tmp_path / "missing.nii.gz"
    with pytest.raises(DatasetLoadError):
        LoadVolumeUseCase(registry.volume_reader_for(missing), session).execute(missing)
    entries = session.entries()
    assert len(entries) == 1
    assert entries[0].status is DatasetStatus.FAILED
    assert entries[0].name == "missing.nii.gz"
