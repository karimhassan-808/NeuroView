"""Shared synthetic fixtures.

No external neuroimaging datasets are required.  All NIfTI/TRK files are
written into pytest's temporary directories and deleted automatically.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from nibabel.streamlines import Tractogram as NibTractogram
from nibabel.streamlines import TrkFile

from neuroview.domain.entities.streamlines import Streamlines
from neuroview.domain.entities.tractogram import Tractogram, TractogramMetadata
from neuroview.domain.entities.volume import Volume, VolumeMetadata
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.domain.spatial.transforms import apply_affine
from tests.helpers import AFFINE, SHAPE, VOXEL_STREAMLINES, synthetic_data


def synthetic_volume() -> Volume:
    return Volume(
        data=synthetic_data(),
        reference=SpatialReference(AFFINE, SHAPE),
        name="synthetic.nii.gz",
        metadata=VolumeMetadata(format="NIfTI", affine_source="sform"),
    )


def synthetic_streamlines() -> Streamlines:
    world = [apply_affine(AFFINE, line) for line in VOXEL_STREAMLINES]
    return Streamlines.from_list(world)


def synthetic_tractogram(
    reference: SpatialReference | None = None,
) -> Tractogram:
    if reference is None:
        reference = SpatialReference(AFFINE, SHAPE)
    return Tractogram(
        streamlines=synthetic_streamlines(),
        reference=reference,
        name="synthetic.trk",
        metadata=TractogramMetadata(format="TRK", dimensions=SHAPE),
    )


@pytest.fixture
def volume() -> Volume:
    return synthetic_volume()


@pytest.fixture
def tractogram() -> Tractogram:
    return synthetic_tractogram()


@pytest.fixture
def nifti_writer(tmp_path: Path) -> Callable[..., Path]:
    def write(
        name: str = "synthetic.nii.gz",
        data: np.ndarray | None = None,
        affine: np.ndarray | None = None,
        *,
        set_qform: bool = True,
        set_sform: bool = True,
    ) -> Path:
        payload = synthetic_data() if data is None else data
        matrix = AFFINE if affine is None else affine
        image = nib.Nifti1Image(payload, None)
        if set_sform:
            image.set_sform(matrix, code=2)
        if set_qform:
            image.set_qform(matrix, code=1)
        if not set_qform and not set_sform:
            image.set_sform(matrix, code=0)
        image.header.set_xyzt_units("mm")
        path = tmp_path / name
        nib.save(image, path)
        return path

    return write


@pytest.fixture
def trk_writer(tmp_path: Path) -> Callable[..., Path]:
    def write(
        name: str = "synthetic.trk",
        streamlines: list[np.ndarray] | None = None,
        *,
        header_affine: np.ndarray | None = None,
        dimensions: tuple[int, int, int] | None = None,
        voxel_sizes: tuple[float, float, float] = (2.0, 2.0, 2.0),
    ) -> Path:
        lines = (
            [apply_affine(AFFINE, line) for line in VOXEL_STREAMLINES]
            if streamlines is None
            else streamlines
        )
        matrix = AFFINE if header_affine is None else header_affine
        header = TrkFile.create_empty_header()
        header["voxel_to_rasmm"] = np.asarray(matrix, dtype=np.float32)
        header["dimensions"] = np.asarray(dimensions or SHAPE, dtype=np.int16)
        header["voxel_sizes"] = np.asarray(voxel_sizes, dtype=np.float32)
        header["nb_streamlines"] = len(lines)
        tractogram = NibTractogram(
            [np.asarray(line, dtype=np.float32) for line in lines],
            affine_to_rasmm=np.eye(4),
        )
        path = tmp_path / name
        TrkFile(tractogram, header).save(path)
        return path

    return write
