"""Headless streamline/tractogram-to-VTK conversion tests."""

from __future__ import annotations

import numpy as np
import pytest

from neuroview.domain.entities.streamlines import Streamlines
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.infrastructure.rendering.conversion import (
    convert_tractogram,
    tractogram_to_polydata,
)
from neuroview.shared.exceptions import RenderingError


def _tractogram(
    points: object,
    offsets: object,
    *,
    reference: SpatialReference | None = None,
    dtype: type[np.floating] = np.float32,
) -> Tractogram:
    streamlines = Streamlines(
        np.asarray(points, dtype=dtype),
        np.asarray(offsets, dtype=np.int64),
    )
    return Tractogram(streamlines=streamlines, reference=reference, name="tract")


def _bounds_tuple(bounds: object) -> tuple[float, ...]:
    return tuple(float(value) for value in bounds)  # type: ignore[union-attr]


def test_standard_tractogram_conversion_preserves_world_coordinates(
    tractogram: Tractogram,
) -> None:
    conversion = convert_tractogram(tractogram)
    polydata = conversion.polydata
    report = conversion.report
    assert polydata.n_points == tractogram.total_points == 5
    assert polydata.n_cells == tractogram.count == 2
    assert polydata.n_lines == 2
    assert report.source_streamlines == 2
    assert report.displayed_streamlines == 2
    assert report.displayed_points == 5
    assert report.skipped_streamlines == 0
    assert report.has_geometry is True
    assert report.warnings == ()
    assert conversion.buffer_refs

    points = np.asarray(polydata.points)
    np.testing.assert_array_equal(points, tractogram.streamlines.points)
    for index in range(tractogram.count):
        cell = polydata.get_cell(index)
        expected = tractogram.streamlines.streamline(index)
        np.testing.assert_allclose(cell.points, expected)
    assert _bounds_tuple(polydata.bounds) == pytest.approx(
        (
            tractogram.world_bounds.minimum[0],
            tractogram.world_bounds.maximum[0],
            tractogram.world_bounds.minimum[1],
            tractogram.world_bounds.maximum[1],
            tractogram.world_bounds.minimum[2],
            tractogram.world_bounds.maximum[2],
        )
    )


def test_streamlines_are_never_transformed_by_reference_affine() -> None:
    points = np.array(
        [
            [-100.0, -50.0, -25.0],
            [-90.0, 20.0, 10.0],
            [30.0, 40.0, 50.0],
            [70.0, -10.0, 5.0],
        ],
        dtype=np.float64,
    )
    offsets = np.array([0, 2, 4], dtype=np.int64)
    sheared_affine = np.array(
        [
            [2.0, 0.5, 0.0, 1000.0],
            [0.0, 2.0, 0.0, -500.0],
            [0.0, 0.0, 2.0, 250.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    without_reference = _tractogram(points, offsets, dtype=np.float64)
    with_reference = _tractogram(
        points,
        offsets,
        reference=SpatialReference(sheared_affine, (4, 5, 6)),
        dtype=np.float64,
    )
    first = convert_tractogram(without_reference)
    second = convert_tractogram(with_reference)
    for conversion in (first, second):
        assert conversion.report.has_geometry is True
        assert conversion.report.skipped_streamlines == 0
        np.testing.assert_array_equal(np.asarray(conversion.polydata.points), points)
        assert _bounds_tuple(conversion.polydata.bounds) == pytest.approx(
            (-100.0, 70.0, -50.0, 40.0, -25.0, 50.0)
        )
    assert second.report.warnings == ()
    np.testing.assert_array_equal(
        np.asarray(first.polydata.points), np.asarray(second.polydata.points)
    )


def test_large_tractogram_builds_one_polydata_with_matching_geometry() -> None:
    rng = np.random.default_rng(1234)
    line_count = 12_000
    points_per_line = 20
    points = rng.uniform(-80.0, 80.0, size=(line_count, points_per_line, 3)).astype(np.float32)
    flat_points = points.reshape(-1, 3)
    offsets = np.arange(0, line_count * points_per_line + 1, points_per_line, dtype=np.int64)
    tract = _tractogram(flat_points, offsets, dtype=np.float32)

    conversion = convert_tractogram(tract)
    polydata = conversion.polydata
    assert polydata.n_points == line_count * points_per_line
    assert polydata.n_cells == line_count
    assert polydata.n_lines == line_count
    assert conversion.report.displayed_streamlines == line_count
    assert conversion.report.displayed_points == line_count * points_per_line
    assert conversion.report.skipped_streamlines == 0
    np.testing.assert_array_equal(np.asarray(polydata.points), flat_points)
    assert _bounds_tuple(polydata.bounds) == pytest.approx(
        (
            float(flat_points[:, 0].min()),
            float(flat_points[:, 0].max()),
            float(flat_points[:, 1].min()),
            float(flat_points[:, 1].max()),
            float(flat_points[:, 2].min()),
            float(flat_points[:, 2].max()),
        )
    )
    # One polydata, not one object or cell per streamline actor.
    assert isinstance(polydata, object)
    assert len(conversion.buffer_refs) == 3


def test_subsampling_is_deterministic_and_reported(tractogram: Tractogram) -> None:
    subsampled = convert_tractogram(tractogram, max_streamlines=1)
    assert subsampled.report.source_streamlines == 2
    assert subsampled.report.displayed_streamlines == 1
    assert subsampled.report.displayed_points == 3
    assert subsampled.report.subsampled_from == 2
    assert subsampled.report.skipped_streamlines == 0
    assert subsampled.polydata.n_lines == 1
    np.testing.assert_array_equal(
        np.asarray(subsampled.polydata.points),
        tractogram.streamlines.streamline(0),
    )
    again = convert_tractogram(tractogram, max_streamlines=1)
    np.testing.assert_array_equal(
        np.asarray(again.polydata.points),
        np.asarray(subsampled.polydata.points),
    )

    unchanged = convert_tractogram(tractogram, max_streamlines=10)
    assert unchanged.report.subsampled_from is None
    assert unchanged.report.displayed_streamlines == 2
    assert unchanged.polydata.n_lines == 2


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_invalid_max_streamlines_is_rejected(value: object, tractogram: Tractogram) -> None:
    with pytest.raises(RenderingError):
        convert_tractogram(tractogram, max_streamlines=value)  # type: ignore[arg-type]


def test_short_and_empty_streamlines_are_skipped_and_reported() -> None:
    points = np.array(
        [
            [10.0, 0.0, 0.0],  # line 1: 1 point
            [0.0, 0.0, 0.0],  # line 2: 2 points
            [1.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],  # line 3: 3 points
            [6.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            [99.0, 0.0, 0.0],  # line 4: 1 point
        ],
        dtype=np.float64,
    )
    offsets = np.array([0, 0, 1, 3, 6, 7], dtype=np.int64)
    tract = _tractogram(points, offsets, dtype=np.float64)
    conversion = convert_tractogram(tract)
    report = conversion.report
    assert report.source_streamlines == 5
    assert report.displayed_streamlines == 2
    assert report.displayed_points == 5
    assert report.skipped_short_streamlines == 3
    assert report.skipped_nonfinite_streamlines == 0
    assert report.skipped_streamlines == 3
    assert len(report.warnings) == 1
    assert "fewer than 2 points" in report.warnings[0]

    polydata = conversion.polydata
    assert polydata.n_points == 5
    assert polydata.n_lines == 2
    expected_points = points[1:6]
    np.testing.assert_array_equal(np.asarray(polydata.points), expected_points)
    np.testing.assert_allclose(polydata.get_cell(0).points, points[1:3])
    np.testing.assert_allclose(polydata.get_cell(1).points, points[3:6])
    assert _bounds_tuple(polydata.bounds) == pytest.approx((0.0, 7.0, 0.0, 0.0, 0.0, 0.0))


def test_nonfinite_streamlines_are_skipped_without_affecting_valid_lines() -> None:
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [np.nan, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [np.inf, 1.0, 1.0],
            [3.0, 3.0, 3.0],
            [4.0, 4.0, 4.0],
        ],
        dtype=np.float64,
    )
    offsets = np.array([0, 2, 4, 5, 7], dtype=np.int64)
    tract = _tractogram(points, offsets, dtype=np.float64)
    conversion = convert_tractogram(tract)
    report = conversion.report
    assert report.source_streamlines == 4
    assert report.displayed_streamlines == 2
    assert report.displayed_points == 4
    assert report.skipped_short_streamlines == 1
    assert report.skipped_nonfinite_streamlines == 1
    assert report.skipped_streamlines == 2
    assert len(report.warnings) == 2
    assert any("non-finite" in warning for warning in report.warnings)

    polydata = conversion.polydata
    assert polydata.n_lines == 2
    expected_points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [3.0, 3.0, 3.0], [4.0, 4.0, 4.0]])
    np.testing.assert_array_equal(np.asarray(polydata.points), expected_points)
    assert _bounds_tuple(polydata.bounds) == pytest.approx((0.0, 4.0, 0.0, 4.0, 0.0, 4.0))
    assert bool(np.isfinite(np.asarray(polydata.points)).all())


def test_empty_tractogram_conversion() -> None:
    tract = Tractogram(streamlines=Streamlines.empty(), reference=None, name="empty")
    conversion = convert_tractogram(tract)
    report = conversion.report
    assert report.source_streamlines == 0
    assert report.displayed_streamlines == 0
    assert report.displayed_points == 0
    assert report.skipped_streamlines == 0
    assert report.has_geometry is False
    assert report.warnings == ()
    assert conversion.polydata.n_points == 0
    assert conversion.polydata.n_cells == 0
    assert conversion.polydata.n_lines == 0
    api_polydata = tractogram_to_polydata(tract)
    assert api_polydata.n_points == 0


def test_tractogram_with_only_short_streamlines_has_no_geometry() -> None:
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    offsets = np.array([0, 1, 2], dtype=np.int64)
    tract = _tractogram(points, offsets)
    conversion = convert_tractogram(tract)
    report = conversion.report
    assert report.source_streamlines == 2
    assert report.displayed_streamlines == 0
    assert report.skipped_short_streamlines == 2
    assert report.has_geometry is False
    assert any("fewer than 2 points" in warning for warning in report.warnings)
    assert conversion.polydata.n_points == 0
    assert conversion.polydata.n_cells == 0


def test_streamline_dtype_handling_preserves_precision_and_warns_on_cast() -> None:
    points = np.array([[0.0, 0.0, 0.0], [1.5, -2.5, 3.5]], dtype=np.float64)
    offsets = np.array([0, 2], dtype=np.int64)
    exact = convert_tractogram(_tractogram(points, offsets, dtype=np.float64))
    assert np.asarray(exact.polydata.points).dtype == np.float64
    np.testing.assert_array_equal(np.asarray(exact.polydata.points), points)
    assert exact.report.warnings == ()

    half = convert_tractogram(_tractogram(points, offsets, dtype=np.float16))
    assert np.asarray(half.polydata.points).dtype == np.float32
    np.testing.assert_allclose(np.asarray(half.polydata.points), points.astype(np.float32))
    assert any("float16" in warning for warning in half.report.warnings)


def test_conversion_rejects_invalid_input() -> None:
    with pytest.raises(RenderingError):
        convert_tractogram(object())  # type: ignore[arg-type]
    with pytest.raises(RenderingError):
        convert_tractogram(
            Tractogram(streamlines=Streamlines.empty(), reference=None),
            max_streamlines=0,
        )
