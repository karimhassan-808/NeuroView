"""NIfTI reader integration tests with synthetic files."""

from __future__ import annotations

import gzip
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from neuroview.infrastructure.readers import NiftiVolumeReader
from neuroview.shared.exceptions import (
    DatasetLoadError,
    InvalidVolumeError,
    UnsupportedFormatError,
)
from tests.helpers import AFFINE, SHAPE, synthetic_data


@pytest.mark.parametrize("name", ["synthetic.nii", "synthetic.nii.gz"])
def test_reads_nifti_and_compressed_nifti(nifti_writer, name: str) -> None:
    path = nifti_writer(name=name)
    volume = NiftiVolumeReader().read(path)
    assert volume.shape == SHAPE
    assert volume.name == name
    np.testing.assert_array_equal(volume.data, synthetic_data())
    np.testing.assert_allclose(volume.reference.affine, AFFINE)
    assert volume.spacing == (2.0, 2.0, 2.0)
    assert volume.orientation == ("R", "A", "S")


def test_metadata_is_extracted(nifti_writer) -> None:
    path = nifti_writer()
    volume = NiftiVolumeReader().read(path)
    metadata = volume.metadata
    assert metadata.format == "NIfTI"
    assert metadata.affine_source == "sform"
    assert metadata.qform_code == 1
    assert metadata.sform_code == 2
    assert metadata.data_dtype == "int16"
    assert metadata.header_dtype == "int16"
    assert metadata.units is not None and metadata.units.startswith("mm")
    assert metadata.description is None
    assert metadata.source_path is not None and metadata.source_path.endswith(path.name)
    assert metadata.extra["zooms"] == [2.0, 2.0, 2.0]
    assert metadata.extra["original_shape"] == list(SHAPE)


def test_description_is_decoded(nifti_writer) -> None:
    path = nifti_writer(name="described.nii.gz")
    image = nib.load(str(path))
    image.header["descrip"] = b"synthetic T1"
    nib.save(image, path)
    volume = NiftiVolumeReader().read(path)
    assert volume.metadata.description == "synthetic T1"


def test_qform_only_file_reports_qform_source(nifti_writer) -> None:
    path = nifti_writer(name="qform.nii", set_qform=True, set_sform=False)
    volume = NiftiVolumeReader().read(path)
    assert volume.metadata.affine_source == "qform"
    np.testing.assert_allclose(volume.reference.affine, AFFINE)


def test_axis_flip_orientation_is_reported(nifti_writer) -> None:
    affine = AFFINE.copy()
    affine[0, 0] = -2.0
    path = nifti_writer(name="flipped.nii.gz", affine=affine)
    volume = NiftiVolumeReader().read(path)
    assert volume.orientation == ("L", "A", "S")
    assert volume.spacing == (2.0, 2.0, 2.0)


def test_sheared_affine_is_preserved_and_flagged(nifti_writer) -> None:
    affine = AFFINE.copy()
    affine[0, 1] = 0.5
    path = nifti_writer(name="shear.nii", affine=affine)
    volume = NiftiVolumeReader().read(path)
    np.testing.assert_allclose(volume.reference.affine, affine, atol=1e-5)
    assert volume.reference.has_shear


def test_four_dimensional_image_is_rejected(nifti_writer) -> None:
    data = np.zeros((2, 2, 2, 3), dtype=np.float32)
    path = nifti_writer(name="bold.nii.gz", data=data)
    with pytest.raises(InvalidVolumeError) as exc_info:
        NiftiVolumeReader().read(path)
    assert "4 dimensions" in exc_info.value.message


def test_corrupt_nifti_raises_load_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.nii"
    path.write_bytes(b"this is not a nifti file")
    with pytest.raises(DatasetLoadError):
        NiftiVolumeReader().read(path)


def test_corrupt_gzip_raises_load_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.nii.gz"
    path.write_bytes(gzip.compress(b"not a nifti payload"))
    with pytest.raises(DatasetLoadError):
        NiftiVolumeReader().read(path)


def test_missing_file_raises_load_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError) as exc_info:
        NiftiVolumeReader().read(tmp_path / "missing.nii.gz")
    assert "not found" in exc_info.value.message.lower()


def test_empty_file_raises_load_error(tmp_path: Path) -> None:
    path = tmp_path / "empty.nii"
    path.write_bytes(b"")
    with pytest.raises(DatasetLoadError):
        NiftiVolumeReader().read(path)


def test_unsupported_suffix_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "image.nrrd"
    path.write_bytes(b"placeholder")
    with pytest.raises(UnsupportedFormatError):
        NiftiVolumeReader().read(path)


def test_scaled_nifti_applies_slope_and_intercept(nifti_writer) -> None:
    raw = synthetic_data()
    image = nib.Nifti1Image(raw, AFFINE)
    image.header.set_slope_inter(2.0, 1.0)
    path = nifti_writer(name="scaled.nii", data=raw, affine=AFFINE)
    # Rewrite without the fixture's default header so scaling is retained.
    nib.save(image, path)
    volume = NiftiVolumeReader().read(path)
    np.testing.assert_allclose(volume.data, raw.astype(np.float64) * 2.0 + 1.0)


def test_can_read_handles_compound_suffix() -> None:
    reader = NiftiVolumeReader()
    assert reader.can_read(Path("a.nii"))
    assert reader.can_read(Path("a.nii.gz"))
    assert reader.can_read(Path("A.NII.GZ"))
    assert not reader.can_read(Path("a.trk"))
    assert not reader.can_read(Path("a.gz"))
