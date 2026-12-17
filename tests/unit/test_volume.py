"""Volume entity invariants and sampling."""

from __future__ import annotations

import numpy as np
import pytest

from neuroview.domain.entities.volume import Volume, VolumeMetadata
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.shared.exceptions import InvalidVolumeError

AFFINE = np.array(
    [
        [2.0, 0.0, 0.0, -10.0],
        [0.0, 2.0, 0.0, -20.0],
        [0.0, 0.0, 2.0, -30.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
SHAPE = (4, 5, 6)


def make_volume(data: np.ndarray | None = None, shape: tuple[int, ...] = SHAPE) -> Volume:
    payload = np.arange(np.prod(shape), dtype=np.int16).reshape(shape) if data is None else data
    return Volume(
        data=payload,
        reference=SpatialReference(AFFINE, shape),
        name="test.nii.gz",
    )


def test_volume_properties() -> None:
    volume = make_volume()
    assert volume.shape == SHAPE
    assert volume.spacing == (2.0, 2.0, 2.0)
    assert volume.orientation == ("R", "A", "S")
    assert volume.voxel_count == 120
    assert volume.dtype == np.dtype(np.int16)


def test_volume_attaches_shape_when_reference_lacks_it() -> None:
    volume = Volume(
        data=np.zeros(SHAPE, dtype=np.float32),
        reference=SpatialReference(AFFINE),
    )
    assert volume.reference.shape == SHAPE


@pytest.mark.parametrize(
    "data",
    [
        np.zeros((4, 5), dtype=np.float32),
        np.zeros((4, 5, 6, 1), dtype=np.float32),
        np.zeros((4, 0, 6), dtype=np.float32),
        np.zeros((4, 5, 6), dtype=np.complex64),
        np.zeros((4, 5, 6), dtype=object),
    ],
)
def test_invalid_volume_data_is_rejected(data: np.ndarray) -> None:
    with pytest.raises(InvalidVolumeError):
        Volume(data=data, reference=SpatialReference(AFFINE))


def test_volume_shape_must_match_reference() -> None:
    with pytest.raises(InvalidVolumeError):
        Volume(
            data=np.zeros((4, 5, 7), dtype=np.float32),
            reference=SpatialReference(AFFINE, SHAPE),
        )


def test_value_at_voxel_and_world() -> None:
    volume = make_volume()
    assert volume.value_at_voxel((0, 0, 0)) == 0.0
    assert volume.value_at_voxel((1, 2, 3)) == float(np.ravel_multi_index((1, 2, 3), SHAPE))

    world = volume.voxel_to_world((1.0, 2.0, 3.0))
    assert volume.value_at_world(world) == float(np.ravel_multi_index((1, 2, 3), SHAPE))
    assert volume.value_at_world([1000.0, 1000.0, 1000.0]) is None


def test_value_at_voxel_rejects_out_of_bounds() -> None:
    volume = make_volume()
    with pytest.raises(IndexError):
        volume.value_at_voxel((-1, 0, 0))
    with pytest.raises(IndexError):
        volume.value_at_voxel((4, 0, 0))
    with pytest.raises(IndexError):
        volume.value_at_voxel((0, 0))


def test_intensity_range_ignores_nan() -> None:
    data = np.array([[[0.0, 1.0], [2.0, np.nan]]], dtype=np.float32)
    volume = Volume(
        data=data,
        reference=SpatialReference(np.eye(4), data.shape),
    )
    assert volume.intensity_range() == (0.0, 2.0)


def test_intensity_range_all_nan_returns_none() -> None:
    data = np.full((2, 2, 2), np.nan, dtype=np.float32)
    volume = Volume(data=data, reference=SpatialReference(np.eye(4), data.shape))
    assert volume.intensity_range() is None


def test_metadata_is_immutable_and_serializable() -> None:
    metadata = VolumeMetadata(
        format="NIfTI",
        extra={"zooms": (1.0, 2.0, 3.0)},
    )
    assert metadata.to_dict()["extra"] == {"zooms": (1.0, 2.0, 3.0)}
    with pytest.raises(TypeError):
        metadata.extra["new"] = 1  # type: ignore[index]


def test_blank_name_falls_back() -> None:
    volume = Volume(
        data=np.zeros(SHAPE, dtype=np.float32),
        reference=SpatialReference(AFFINE, SHAPE),
        name="   ",
    )
    assert volume.name == "volume"


def test_same_geometry_detection() -> None:
    first = make_volume()
    second = make_volume()
    assert first.is_same_geometry_as(second)
    shifted_affine = AFFINE.copy()
    shifted_affine[0, 3] += 1.0
    third = Volume(
        data=np.zeros(SHAPE, dtype=np.float32),
        reference=SpatialReference(shifted_affine, SHAPE),
    )
    assert not first.is_same_geometry_as(third)
