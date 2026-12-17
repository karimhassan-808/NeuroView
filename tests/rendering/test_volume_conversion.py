"""Headless volume-to-VTK conversion tests (no graphics context required)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from neuroview.domain.entities.volume import Volume
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.domain.spatial.transforms import direction_matrix, spacing_from_affine
from neuroview.infrastructure.rendering.conversion import (
    SCALAR_ARRAY_NAME,
    convert_volume,
    volume_geometry,
    volume_to_image_data,
)
from neuroview.shared.exceptions import RenderingError


def _translation(x: float, y: float, z: float) -> np.ndarray:
    affine = np.eye(4)
    affine[:3, 3] = (x, y, z)
    return affine


def _scaled_affine(
    spacing: tuple[float, float, float], origin: tuple[float, float, float]
) -> np.ndarray:
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    affine[:3, 3] = origin
    return affine


def _rotated_z_affine(
    angle_deg: float,
    spacing: tuple[float, float, float],
    origin: tuple[float, float, float],
) -> np.ndarray:
    angle = math.radians(angle_deg)
    rotation = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    linear = rotation @ np.diag(spacing)
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = origin
    return affine


def _permuted_flipped_affine(spacing: tuple[float, float, float]) -> np.ndarray:
    affine = np.array(
        [
            [0.0, 0.0, -spacing[2], 15.0],
            [-spacing[0], 0.0, 0.0, 4.0],
            [0.0, spacing[1], 0.0, -8.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    return affine


def _make_volume(
    shape: tuple[int, int, int],
    affine: np.ndarray,
    *,
    dtype: np.dtype[np.generic] | type[np.generic] = np.int16,
) -> Volume:
    data = np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)
    return Volume(data=data, reference=SpatialReference(affine, shape), name="test-volume")


def test_standard_volume_conversion_geometry_and_scalars(volume: Volume) -> None:
    conversion = convert_volume(volume)
    image = conversion.image
    nx, ny, nz = volume.shape
    assert image.dimensions == volume.shape
    assert np.allclose(image.spacing, volume.spacing)
    assert np.allclose(image.origin, volume.reference.affine[:3, 3])
    assert np.allclose(image.direction_matrix, np.eye(3))
    assert conversion.scalar_range == (0.0, 119.0)
    assert conversion.has_finite_values is True
    assert conversion.nonfinite_replaced == 0
    assert conversion.warnings == ()
    assert conversion.buffer_refs

    bounds = tuple(float(value) for value in image.bounds)
    expected = volume.world_bounds
    assert bounds == pytest.approx(
        (
            expected.minimum[0],
            expected.maximum[0],
            expected.minimum[1],
            expected.maximum[1],
            expected.minimum[2],
            expected.maximum[2],
        )
    )

    scalars = np.asarray(image.point_data[SCALAR_ARRAY_NAME])
    assert scalars.dtype == volume.data.dtype
    assert image.GetPointData().GetScalars().GetName() == SCALAR_ARRAY_NAME

    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                point_id = i + nx * (j + ny * k)
                assert image.GetPoint(point_id) == pytest.approx(
                    tuple(volume.voxel_to_world([i, j, k]))
                )
                assert scalars[point_id] == volume.data[i, j, k]


@pytest.mark.parametrize(
    ("affine", "shape"),
    [
        (_translation(-10.0, 20.0, 30.0) @ np.diag([2.0, 2.0, 2.0, 1.0]), (4, 5, 6)),
        (
            _rotated_z_affine(30.0, (1.5, 2.25, 3.0), (12.0, -7.5, 4.0)),
            (3, 4, 2),
        ),
        (_permuted_flipped_affine((2.0, 1.5, 2.5)), (3, 3, 4)),
        (_scaled_affine((0.8, 1.2, 2.5), (-5.0, 6.0, -7.0)), (2, 3, 4)),
    ],
)
def test_affine_geometry_is_preserved_for_orthogonal_affines(
    affine: np.ndarray,
    shape: tuple[int, int, int],
) -> None:
    pytest.importorskip("pyvista")
    vol = _make_volume(shape, affine)
    geometry = volume_geometry(vol)
    origin, spacing, direction = geometry
    assert origin == pytest.approx(tuple(float(v) for v in affine[:3, 3]))
    assert spacing == pytest.approx(spacing_from_affine(affine))
    assert np.allclose(direction, direction_matrix(affine))

    conversion = convert_volume(vol)
    image = conversion.image
    assert image.dimensions == shape
    assert np.allclose(image.spacing, spacing)
    assert np.allclose(image.origin, origin)
    assert np.allclose(image.direction_matrix, direction)

    nx, ny, nz = shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                point_id = i + nx * (j + ny * k)
                expected = vol.voxel_to_world([i, j, k])
                assert image.GetPoint(point_id) == pytest.approx(tuple(expected), abs=1e-9)

    bounds = tuple(float(value) for value in image.bounds)
    expected_bounds = vol.world_bounds
    assert bounds == pytest.approx(
        (
            expected_bounds.minimum[0],
            expected_bounds.maximum[0],
            expected_bounds.minimum[1],
            expected_bounds.maximum[1],
            expected_bounds.minimum[2],
            expected_bounds.maximum[2],
        ),
        abs=1e-9,
    )


def test_sheared_affine_is_rejected_explicitly() -> None:
    sheared = np.array(
        [
            [2.0, 0.5, 0.0, 5.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    vol = _make_volume((2, 2, 2), sheared)
    assert vol.reference.has_shear is True
    with pytest.raises(RenderingError, match="shear") as exc_info:
        volume_geometry(vol)
    assert "resample" in (exc_info.value.hint or "").lower()
    with pytest.raises(RenderingError, match="shear"):
        convert_volume(vol)


def test_finite_dtypes_are_preserved() -> None:
    shape = (3, 2, 2)
    affine = _scaled_affine((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    for dtype in (np.int16, np.int32, np.float32, np.float64):
        vol = _make_volume(shape, affine, dtype=dtype)
        conversion = convert_volume(vol)
        scalars = np.asarray(conversion.image.point_data[SCALAR_ARRAY_NAME])
        assert scalars.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(scalars.reshape(shape, order="F"), vol.data)
        assert conversion.has_finite_values is True
        assert conversion.nonfinite_replaced == 0


def test_nonfinite_voxels_are_sanitized_for_rendering() -> None:
    data = np.array(
        [
            [[0.0, np.nan], [2.0, np.inf]],
            [[4.0, 6.0], [np.nan, 8.0]],
        ],
        dtype=np.float32,
    )
    affine = _scaled_affine((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    vol = Volume(data=data, reference=SpatialReference(affine, data.shape), name="nan")
    conversion = convert_volume(vol)
    assert conversion.has_finite_values is True
    assert conversion.scalar_range == (0.0, 8.0)
    assert conversion.nonfinite_replaced == 3
    assert any("non-finite" in warning for warning in conversion.warnings)

    scalars = np.asarray(conversion.image.point_data[SCALAR_ARRAY_NAME])
    assert scalars.dtype == np.float32
    assert bool(np.isfinite(scalars).all())
    finite_positions = np.isfinite(data.ravel(order="F"))
    assert np.array_equal(scalars[finite_positions], data.ravel(order="F")[finite_positions])
    assert np.all(scalars[~finite_positions] == 0.0)
    assert tuple(float(v) for v in conversion.image.bounds) == pytest.approx(
        (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    )


def test_all_nan_volume_produces_valid_empty_field() -> None:
    data = np.full((2, 2, 2), np.nan, dtype=np.float32)
    affine = _scaled_affine((2.0, 2.0, 2.0), (-4.0, 0.0, 8.0))
    vol = Volume(data=data, reference=SpatialReference(affine, data.shape), name="all-nan")
    conversion = convert_volume(vol)
    assert conversion.has_finite_values is False
    assert conversion.scalar_range == (0.0, 1.0)
    assert conversion.nonfinite_replaced == data.size
    assert any("no finite intensities" in warning for warning in conversion.warnings)
    scalars = np.asarray(conversion.image.point_data[SCALAR_ARRAY_NAME])
    assert scalars.dtype == np.float32
    assert np.array_equal(scalars, np.zeros(data.size, dtype=np.float32))
    assert tuple(float(v) for v in conversion.image.bounds) == pytest.approx(
        (-4.0, -2.0, 0.0, 2.0, 8.0, 10.0)
    )


def test_constant_volume_expands_display_range() -> None:
    data = np.full((2, 3, 2), 7.5, dtype=np.float32)
    affine = _scaled_affine((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    vol = Volume(data=data, reference=SpatialReference(affine, data.shape), name="constant")
    conversion = convert_volume(vol)
    assert conversion.has_finite_values is True
    assert conversion.scalar_range == (7.0, 8.0)
    assert any("constant" in warning for warning in conversion.warnings)
    scalars = np.asarray(conversion.image.point_data[SCALAR_ARRAY_NAME])
    assert np.all(scalars == 7.5)


def test_minimal_single_voxel_volume_conversion() -> None:
    data = np.array([[[42]]], dtype=np.int16)
    affine = _scaled_affine((2.0, 2.0, 2.0), (3.0, 4.0, 5.0))
    vol = Volume(data=data, reference=SpatialReference(affine, data.shape), name="single")
    conversion = convert_volume(vol)
    image = conversion.image
    assert image.dimensions == (1, 1, 1)
    assert tuple(float(v) for v in image.bounds) == pytest.approx((3.0, 3.0, 4.0, 4.0, 5.0, 5.0))
    assert image.GetPoint(0) == pytest.approx((3.0, 4.0, 5.0))
    assert np.asarray(image.point_data[SCALAR_ARRAY_NAME]).tolist() == [42]
    assert conversion.scalar_range == (41.5, 42.5)
    assert any("constant" in warning for warning in conversion.warnings)


def test_volume_to_image_data_helper_keeps_lifetime_references(volume: Volume) -> None:
    image = volume_to_image_data(volume)
    refs = getattr(image, "_neuroview_buffer_refs", None)
    assert refs is not None
    assert len(refs) == 1
    assert np.asarray(image.point_data[SCALAR_ARRAY_NAME]).dtype == volume.data.dtype


def test_conversion_rejects_non_volume() -> None:
    with pytest.raises(RenderingError):
        convert_volume(object())  # type: ignore[arg-type]
    with pytest.raises(RenderingError):
        volume_to_image_data(object())  # type: ignore[arg-type]
