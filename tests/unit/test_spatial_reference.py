"""SpatialReference behaviour and validation."""

from __future__ import annotations

import numpy as np
import pytest

from neuroview.domain.spatial.reference import SpatialReference, WorldBounds
from neuroview.shared.exceptions import SpatialReferenceError

AFFINE = np.array(
    [
        [2.0, 0.0, 0.0, -10.0],
        [0.0, 3.0, 0.0, -20.0],
        [0.0, 0.0, 4.0, -30.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
SHAPE = (4, 5, 6)


def test_reference_exposes_geometry() -> None:
    reference = SpatialReference(AFFINE, SHAPE)
    assert reference.shape == SHAPE
    assert reference.spacing == (2.0, 3.0, 4.0)
    assert reference.axis_codes == ("R", "A", "S")
    assert reference.is_orthogonal


def test_reference_affine_is_read_only() -> None:
    reference = SpatialReference(AFFINE, SHAPE)
    with pytest.raises(ValueError):
        reference.affine[0, 3] = 0.0
    with pytest.raises(ValueError):
        reference.inverse_affine[0, 3] = 0.0


def test_voxel_world_round_trip() -> None:
    reference = SpatialReference(AFFINE, SHAPE)
    voxel = np.array([[0.0, 0.0, 0.0], [1.5, 2.25, 3.75]])
    world = reference.voxel_to_world(voxel)
    np.testing.assert_allclose(reference.world_to_voxel(world), voxel)


def test_world_bounds() -> None:
    reference = SpatialReference(AFFINE, SHAPE)
    bounds = reference.world_bounds
    assert bounds is not None
    assert bounds.minimum == (-10.0, -20.0, -30.0)
    assert bounds.maximum == (-4.0, -8.0, -10.0)
    assert bounds.size == (6.0, 12.0, 20.0)
    assert bounds.center == (-7.0, -14.0, -20.0)


def test_world_bounds_contains() -> None:
    bounds = WorldBounds((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    mask = bounds.contains([[5.0, 5.0, 5.0], [11.0, 5.0, 5.0]])
    np.testing.assert_array_equal(mask, [True, False])


def test_reference_with_unknown_shape_has_no_bounds() -> None:
    reference = SpatialReference(AFFINE)
    assert reference.shape is None
    assert reference.world_bounds is None
    assert reference.shape_matches(SpatialReference(AFFINE, SHAPE)) is None


def test_with_shape_adds_shape_and_rejects_mismatch() -> None:
    reference = SpatialReference(AFFINE)
    shaped = reference.with_shape(SHAPE)
    assert shaped.shape == SHAPE
    assert shaped.with_shape(SHAPE) is shaped
    with pytest.raises(SpatialReferenceError):
        shaped.with_shape((1, 2, 3))


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 6, 7), (4, 0, 6), (-1, 2, 3)])
def test_invalid_shapes_are_rejected(shape: tuple[int, ...]) -> None:
    with pytest.raises(SpatialReferenceError):
        SpatialReference(AFFINE, shape)


def test_reference_compatibility_checks_affine_and_shape() -> None:
    first = SpatialReference(AFFINE, SHAPE)
    same = SpatialReference(AFFINE, SHAPE)
    translated = SpatialReference(
        AFFINE + np.array([[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), SHAPE
    )
    resized = SpatialReference(AFFINE, (4, 5, 7))

    assert first.is_compatible_with(same)
    assert first.affine_matches(same)
    assert first.shape_matches(same) is True
    assert not first.is_compatible_with(translated)
    assert first.affine_matches(resized)
    assert not first.is_compatible_with(resized)


def test_voxel_to_voxel_between_references() -> None:
    source = SpatialReference(np.eye(4), SHAPE)
    target_affine = np.eye(4)
    target_affine[:3, 3] = [10.0, 0.0, 0.0]
    target = SpatialReference(target_affine, SHAPE)
    result = source.voxel_to_voxel([[10.0, 0.0, 0.0]], target)
    np.testing.assert_allclose(result, [[0.0, 0.0, 0.0]])


def test_equality_and_hash() -> None:
    first = SpatialReference(AFFINE, SHAPE)
    second = SpatialReference(AFFINE, SHAPE)
    assert first == second
    assert hash(first) == hash(second)
    assert first != SpatialReference(AFFINE, (1, 2, 3))


def test_describe_is_json_friendly() -> None:
    description = SpatialReference(AFFINE, SHAPE).describe()
    assert description["shape"] == [4, 5, 6]
    assert description["axis_codes"] == ["R", "A", "S"]
    assert description["spacing_mm"] == [2.0, 3.0, 4.0]
