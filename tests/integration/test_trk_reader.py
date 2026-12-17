"""TRK reader integration tests with synthetic files."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from nibabel.streamlines import Tractogram as NibTractogram
from nibabel.streamlines import TrkFile

from neuroview.domain.spatial.transforms import apply_affine
from neuroview.infrastructure.readers import TrkReader
from neuroview.shared.exceptions import (
    DatasetLoadError,
    InvalidTractogramError,
    UnsupportedFormatError,
)
from tests.helpers import AFFINE, SHAPE, VOXEL_STREAMLINES


def test_reads_streamlines_and_reference(trk_writer) -> None:
    path = trk_writer()
    tractogram = TrkReader().read(path)
    expected = [apply_affine(AFFINE, line) for line in VOXEL_STREAMLINES]

    assert tractogram.count == 2
    assert tractogram.total_points == 5
    assert tractogram.name == "synthetic.trk"
    for actual, wanted in zip(tractogram.streamlines, expected, strict=True):
        np.testing.assert_allclose(actual, wanted, atol=1e-5)
    assert tractogram.has_reference
    assert tractogram.reference is not None
    np.testing.assert_allclose(tractogram.reference.affine, AFFINE, atol=1e-5)
    assert tractogram.reference.shape == SHAPE
    assert tractogram.reference.spacing == pytest.approx((2.0, 2.0, 2.0))


def test_metadata_is_extracted(trk_writer) -> None:
    tractogram = TrkReader().read(trk_writer())
    metadata = tractogram.metadata
    assert metadata.format == "TRK"
    assert metadata.dimensions == SHAPE
    assert metadata.voxel_sizes == pytest.approx((2.0, 2.0, 2.0))
    assert metadata.declared_streamline_count == 2
    assert metadata.data_dtype == "float32"
    assert metadata.extra["streamline_count"] == 2
    assert metadata.extra["point_count"] == 5
    np.testing.assert_allclose(metadata.extra["voxel_to_rasmm"], AFFINE, atol=1e-5)


def test_non_unit_reference_affine_is_preserved(trk_writer) -> None:
    affine = AFFINE.copy()
    affine[:3, 3] += [10.0, 20.0, 30.0]
    tractogram = TrkReader().read(trk_writer(header_affine=affine))
    assert tractogram.reference is not None
    np.testing.assert_allclose(tractogram.reference.affine, affine, atol=1e-4)


def test_empty_tractogram_is_valid(trk_writer) -> None:
    tractogram = TrkReader().read(trk_writer(name="empty.trk", streamlines=[]))
    assert tractogram.count == 0
    assert tractogram.total_points == 0
    assert tractogram.world_bounds is None
    assert tractogram.has_reference


def test_missing_reference_is_reported_not_invented(trk_writer, monkeypatch) -> None:
    path = trk_writer()
    real_loaded = nib.streamlines.load(str(path), lazy_load=False)
    assert isinstance(real_loaded, TrkFile)
    del real_loaded.header["voxel_to_rasmm"]
    monkeypatch.setattr(nib.streamlines, "load", lambda *args, **kwargs: real_loaded)

    tractogram = TrkReader().read(path)
    assert tractogram.reference is None
    assert tractogram.has_reference is False
    assert "reference_error" in tractogram.metadata.extra


def test_invalid_reference_affine_is_not_used(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "badref.trk"
    path.write_bytes(b"placeholder")
    header = TrkFile.create_empty_header()
    header["voxel_to_rasmm"] = np.zeros((4, 4), dtype=np.float32)
    fake = TrkFile(
        NibTractogram(
            [np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)],
            affine_to_rasmm=np.eye(4),
        ),
        header,
    )
    monkeypatch.setattr(nib.streamlines, "load", lambda *args, **kwargs: fake)
    tractogram = TrkReader().read(path)
    assert tractogram.reference is None
    assert "reference_error" in tractogram.metadata.extra


def test_corrupt_trk_raises_load_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.trk"
    path.write_bytes(b"not a trackvis file at all")
    with pytest.raises(DatasetLoadError):
        TrkReader().read(path)


def test_wrong_format_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bundle.tck"
    path.write_bytes(b"placeholder")
    with pytest.raises(UnsupportedFormatError):
        TrkReader().read(path)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError):
        TrkReader().read(tmp_path / "absent.trk")


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.trk"
    path.write_bytes(b"")
    with pytest.raises(DatasetLoadError):
        TrkReader().read(path)


def test_trk_extension_is_not_accepted_as_nifti(trk_writer) -> None:
    from neuroview.infrastructure.readers import NiftiVolumeReader

    with pytest.raises(UnsupportedFormatError):
        NiftiVolumeReader().read(trk_writer())


def test_non_trk_object_is_rejected(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "weird.trk"
    path.write_bytes(b"placeholder")
    header = TrkFile.create_empty_header()
    loaded = TrkFile(
        NibTractogram([np.zeros((3, 3), dtype=np.float32)], affine_to_rasmm=np.eye(4)),
        header,
    )
    monkeypatch.setattr(nib.streamlines, "load", lambda *args, **kwargs: loaded)
    assert TrkReader().read(path).count == 1
    monkeypatch.setattr(nib.streamlines, "load", lambda *args, **kwargs: object())
    with pytest.raises(InvalidTractogramError):
        TrkReader().read(path)
