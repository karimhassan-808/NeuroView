"""Affine mathematics and coordinate conventions."""

from __future__ import annotations

import numpy as np
import pytest

from neuroview.domain.spatial.transforms import (
    affine_has_shear,
    affine_is_close,
    affine_to_axis_codes,
    affine_world_bounds,
    apply_affine,
    compose_affines,
    direction_matrix,
    invert_affine,
    lps_to_ras,
    max_affine_delta,
    origin_delta,
    ras_to_lps,
    spacing_from_affine,
    validate_affine,
    voxel_corners,
)
from neuroview.shared.exceptions import SpatialReferenceError

IDENTITY = np.eye(4)


def test_identity_affine_leaves_points_unchanged() -> None:
    points = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
    np.testing.assert_allclose(apply_affine(IDENTITY, points), points)


def test_translation_affine() -> None:
    affine = np.eye(4)
    affine[:3, 3] = [10.0, -20.0, 30.0]
    result = apply_affine(affine, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(result, [11.0, -18.0, 33.0])


def test_rotation_around_z_axis() -> None:
    affine = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    result = apply_affine(affine, np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(result, [0.0, 1.0, 0.0])


def test_axis_flip_changes_orientation_code() -> None:
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [10.0, 0.0, 0.0]
    assert affine_to_axis_codes(affine) == ("L", "A", "S")


def test_permuted_axes_produce_expected_codes() -> None:
    affine = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert affine_to_axis_codes(affine) == ("A", "R", "S")


def test_spacing_and_direction_cosines() -> None:
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    assert spacing_from_affine(affine) == (2.0, 3.0, 4.0)
    np.testing.assert_allclose(direction_matrix(affine), np.eye(3))


def test_oblique_affine_is_not_orthogonal_but_may_have_no_shear() -> None:
    angle = np.deg2rad(30.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = rotation
    assert affine_to_axis_codes(affine) == ("R", "A", "S")
    assert not affine_has_shear(affine)


def test_shear_is_detected() -> None:
    affine = np.eye(4)
    affine[0, 1] = 0.25
    assert affine_has_shear(affine)


def test_affine_round_trip_for_random_points() -> None:
    rng = np.random.default_rng(42)
    affine = np.array(
        [
            [0.0, -2.0, 0.0, 12.0],
            [1.5, 0.0, 0.0, -8.0],
            [0.0, 0.0, 2.5, 4.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    points = rng.uniform(-50.0, 50.0, size=(100, 3))
    recovered = apply_affine(invert_affine(affine), apply_affine(affine, points))
    np.testing.assert_allclose(recovered, points, atol=1e-12)


@pytest.mark.parametrize(
    "affine",
    [
        np.eye(3),
        np.zeros((4, 4)),
        np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]),
        np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]]),
        np.array([[np.nan, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
    ],
)
def test_invalid_affines_are_rejected(affine: np.ndarray) -> None:
    with pytest.raises(SpatialReferenceError):
        validate_affine(affine)


def test_validated_affine_is_private_and_read_only() -> None:
    source = np.eye(4)
    validated = validate_affine(source)
    source[0, 3] = 99.0
    assert validated[0, 3] == 0.0
    with pytest.raises(ValueError):
        validated[0, 3] = 1.0


def test_affine_comparison_tolerance() -> None:
    first = np.eye(4)
    second = np.eye(4)
    second[0, 3] = 5e-4
    assert affine_is_close(first, second)
    second[0, 3] = 5e-2
    assert not affine_is_close(first, second)


def test_affine_delta_metrics() -> None:
    first = np.eye(4)
    second = np.eye(4)
    second[0, 3] = 3.0
    second[1, 1] = 1.25
    assert origin_delta(first, second) == pytest.approx(3.0)
    assert max_affine_delta(first, second) == pytest.approx(3.0)


def test_compose_affines_applies_second_then_first() -> None:
    translation = np.eye(4)
    translation[:3, 3] = [1.0, 0.0, 0.0]
    scaling = np.diag([2.0, 2.0, 2.0, 1.0])
    composed = compose_affines(translation, scaling)
    np.testing.assert_allclose(apply_affine(composed, [1.0, 0.0, 0.0]), [3.0, 0.0, 0.0])


def test_ras_lps_conversion_is_involution() -> None:
    points = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
    lps = ras_to_lps(points)
    np.testing.assert_allclose(lps, [[-1.0, -2.0, 3.0], [4.0, -5.0, -6.0]])
    np.testing.assert_allclose(lps_to_ras(lps), points)


def test_voxel_corners_and_world_bounds() -> None:
    corners = voxel_corners((4, 5, 6))
    assert corners.shape == (8, 3)
    assert set(corners[:, 0]) == {0.0, 3.0}
    assert set(corners[:, 1]) == {0.0, 4.0}
    assert set(corners[:, 2]) == {0.0, 5.0}

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-10.0, -20.0, -30.0]
    minimum, maximum = affine_world_bounds(affine, (4, 5, 6))
    assert minimum == (-10.0, -20.0, -30.0)
    assert maximum == (-4.0, -12.0, -20.0)
