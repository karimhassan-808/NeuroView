"""Flat-buffer streamline representation."""

from __future__ import annotations

import numpy as np
import pytest

from neuroview.domain.entities.streamlines import Streamlines
from neuroview.shared.exceptions import InvalidTractogramError


def lines() -> list[np.ndarray]:
    return [
        np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]], dtype=np.float32),
        np.array([[10.0, 0.0, 0.0], [10.0, 3.0, 0.0], [10.0, 6.0, 0.0]], dtype=np.float32),
    ]


def test_from_list_builds_flat_buffer_and_offsets() -> None:
    streamlines = Streamlines.from_list(lines())
    assert streamlines.count == 2
    assert streamlines.total_points == 5
    np.testing.assert_array_equal(streamlines.offsets, [0, 2, 5])
    np.testing.assert_allclose(streamlines.streamline(1), lines()[1])


def test_streamline_views_are_read_only() -> None:
    streamlines = Streamlines.from_list(lines())
    with pytest.raises(ValueError):
        streamlines.streamline(0)[0, 0] = 99.0
    with pytest.raises(ValueError):
        streamlines.points[0, 0] = 99.0


def test_negative_index_and_iteration() -> None:
    streamlines = Streamlines.from_list(lines())
    np.testing.assert_allclose(streamlines.streamline(-1), lines()[-1])
    assert [line.shape for line in streamlines] == [(2, 3), (3, 3)]
    with pytest.raises(IndexError):
        streamlines.streamline(2)


def test_empty_collection() -> None:
    streamlines = Streamlines.empty()
    assert streamlines.count == 0
    assert streamlines.total_points == 0
    assert streamlines.bounds() is None
    np.testing.assert_array_equal(streamlines.offsets, [0])
    assert streamlines.subset([]).count == 0


def test_integer_points_are_promoted_to_float() -> None:
    streamlines = Streamlines.from_list([np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)])
    assert np.issubdtype(streamlines.dtype, np.floating)


@pytest.mark.parametrize(
    "points,offsets",
    [
        (np.zeros((3, 2)), np.array([0, 3])),
        (np.zeros((3, 3)), np.array([1, 3])),
        (np.zeros((3, 3)), np.array([0, 2])),
        (np.zeros((3, 3)), np.array([0, 2, 1])),
        (np.zeros((3, 3)), np.array([0])),
        (np.zeros((3, 3)), np.array([0.0, 3.0])),
    ],
)
def test_invalid_buffers_are_rejected(points: np.ndarray, offsets: np.ndarray) -> None:
    with pytest.raises(InvalidTractogramError):
        Streamlines(points, offsets)


def test_lengths_and_bounds() -> None:
    streamlines = Streamlines.from_list(lines())
    np.testing.assert_allclose(streamlines.lengths(), [5.0, 6.0])
    bounds = streamlines.bounds()
    assert bounds is not None
    assert bounds.minimum == (0.0, 0.0, 0.0)
    assert bounds.maximum == (10.0, 6.0, 0.0)


def test_single_point_streamline_has_zero_length() -> None:
    streamlines = Streamlines.from_list([np.array([[1.0, 2.0, 3.0]])])
    np.testing.assert_allclose(streamlines.lengths(), [0.0])


def test_subset_and_negative_indices() -> None:
    streamlines = Streamlines.from_list(lines())
    selected = streamlines.subset([1, -2])
    assert selected.count == 2
    np.testing.assert_allclose(selected.streamline(0), lines()[1])
    np.testing.assert_allclose(selected.streamline(1), lines()[0])
    with pytest.raises(IndexError):
        streamlines.subset([5])


def test_subsample_is_deterministic_and_bounded() -> None:
    many = [np.array([[float(index), 0.0, 0.0], [float(index), 1.0, 0.0]]) for index in range(10)]
    streamlines = Streamlines.from_list(many)
    selected = streamlines.subsample(4)
    assert selected.count == 4
    first = selected.streamline(0)[0, 0]
    second = selected.streamline(1)[0, 0]
    assert first < second
    assert streamlines.subsample(20).count == 10
    with pytest.raises(ValueError):
        streamlines.subsample(0)


def test_to_list_returns_views_or_copies() -> None:
    streamlines = Streamlines.from_list(lines())
    views = streamlines.to_list()
    copies = streamlines.to_list(copy=True)
    np.testing.assert_allclose(views[0], copies[0])
    assert not np.shares_memory(views[0], copies[0])


def test_memory_bytes_and_repr() -> None:
    streamlines = Streamlines.from_list(lines())
    assert streamlines.memory_bytes > 0
    assert "count=2" in repr(streamlines)
