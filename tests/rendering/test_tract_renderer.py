"""Off-screen tests for :class:`TractRenderer` (graphics context required)."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from neuroview.domain.entities.streamlines import Streamlines
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.infrastructure.rendering import TractogramProperties, TractRenderer
from neuroview.shared.exceptions import RenderingError

pytestmark = pytest.mark.rendering


def _bounds_tuple(bounds: object) -> tuple[float, ...]:
    return tuple(float(value) for value in bounds)  # type: ignore[union-attr]


def test_add_tractogram_creates_one_actor_with_world_coordinates(
    offscreen_plotter: object,
    tractogram: Tractogram,
) -> None:
    plotter = offscreen_plotter
    renderer = TractRenderer(plotter)  # type: ignore[arg-type]
    assert renderer.actor is None
    assert renderer.dataset is None
    assert renderer.bounds is None

    properties = renderer.add(
        tractogram,
        {"color": (0.1, 0.8, 0.3), "line_width": 2.5, "visible": False},
        actor_name="tracts:test",
    )
    assert properties == TractogramProperties(color=(0.1, 0.8, 0.3), line_width=2.5, visible=False)
    actor = renderer.actor
    assert actor is not None
    assert renderer.is_added is True
    assert renderer.tractogram is tractogram
    assert renderer.dataset is not None
    report = renderer.report
    assert report is not None
    assert report.displayed_streamlines == 2
    assert report.displayed_points == 5
    assert report.skipped_streamlines == 0
    assert renderer.warnings == ()

    # All streamlines are stored in one polydata and displayed by one actor.
    assert list(plotter.renderer.actors) == ["tracts:test"]  # type: ignore[attr-defined]
    dataset = renderer.dataset
    assert dataset.n_points == tractogram.total_points
    assert dataset.n_lines == tractogram.count
    assert actor.mapper.dataset == dataset
    points = np.asarray(dataset.points)
    np.testing.assert_array_equal(points, tractogram.streamlines.points)

    expected = tractogram.world_bounds
    assert expected is not None
    bounds = _bounds_tuple(actor.bounds)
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
    assert tuple(actor.prop.color.float_rgb) == pytest.approx((0.1, 0.8, 0.3), abs=1e-2)
    assert actor.prop.line_width == pytest.approx(2.5)
    assert actor.GetVisibility() == 0


def test_property_updates_reuse_actor_and_only_rebuild_geometry_when_subsampling_changes(
    offscreen_plotter: object,
    tractogram: Tractogram,
) -> None:
    plotter = offscreen_plotter
    renderer = TractRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(tractogram, {"color": "#ff8800", "line_width": 1.0})
    actor = renderer.actor
    dataset = renderer.dataset
    assert actor is not None
    assert dataset is not None

    renderer.update_properties({"color": (0.2, 0.4, 0.6), "line_width": 3.0})
    assert renderer.actor is actor
    assert renderer.dataset is dataset
    assert actor.mapper.dataset == dataset
    assert tuple(actor.prop.color.float_rgb) == pytest.approx((0.2, 0.4, 0.6), abs=1e-2)
    assert actor.prop.line_width == pytest.approx(3.0)
    assert renderer.properties.color == (0.2, 0.4, 0.6)

    renderer.set_visibility(False)
    assert renderer.actor is actor
    assert actor.GetVisibility() == 0
    assert renderer.properties.visible is False
    renderer.update_properties({"visible": True})
    assert actor.GetVisibility() == 1

    # Changing the streamline cap replaces the mapper's polydata input but
    # keeps the same actor.
    renderer.update_properties({"max_streamlines": 1})
    assert renderer.actor is actor
    updated_dataset = renderer.dataset
    assert updated_dataset is not None
    assert updated_dataset is not dataset
    assert actor.mapper.dataset == updated_dataset
    report = renderer.report
    assert report is not None
    assert report.source_streamlines == 2
    assert report.displayed_streamlines == 1
    assert report.subsampled_from == 2
    assert updated_dataset.n_lines == 1
    assert len(updated_dataset.points) == 3

    # Setting the cap back to None restores full geometry on the same actor.
    renderer.update_properties({"max_streamlines": None})
    assert renderer.actor is actor
    assert renderer.report is not None
    assert renderer.report.displayed_streamlines == 2
    assert renderer.dataset is not None
    assert renderer.dataset.n_lines == 2

    full = TractogramProperties(color=(1.0, 0.0, 0.0), line_width=2.0)
    assert renderer.update_properties(full) is full
    assert renderer.properties is full
    assert renderer.actor is actor


def test_invalid_properties_do_not_corrupt_existing_actor(
    offscreen_plotter: object,
    tractogram: Tractogram,
) -> None:
    plotter = offscreen_plotter
    renderer = TractRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(tractogram, {"color": "orange", "line_width": 2.0})
    actor = renderer.actor
    dataset = renderer.dataset
    assert actor is not None
    assert dataset is not None

    with pytest.raises(RenderingError):
        renderer.update_properties({"color": "definitely-not-a-color"})
    assert renderer.actor is actor
    assert renderer.properties.color == "orange"
    assert tuple(actor.prop.color.float_rgb) == pytest.approx((1.0, 0.647, 0.0), abs=1e-2)

    with pytest.raises(RenderingError):
        renderer.update_properties({"line_width": -1.0})
    assert renderer.properties.line_width == 2.0
    with pytest.raises(RenderingError):
        renderer.update_properties({"max_streamlines": 0})
    assert renderer.dataset is dataset
    with pytest.raises(RenderingError):
        renderer.update_properties({"unknown": 1})


def test_add_rejects_invalid_inputs_without_leaking_actors(
    offscreen_plotter: object,
    tractogram: Tractogram,
) -> None:
    plotter = offscreen_plotter
    renderer = TractRenderer(plotter)  # type: ignore[arg-type]
    with pytest.raises(RenderingError):
        renderer.add(object())  # type: ignore[arg-type]
    with pytest.raises(RenderingError, match="color"):
        renderer.add(tractogram, {"color": "definitely-not-a-color"})
    assert renderer.actor is None
    assert renderer.dataset is None
    assert list(plotter.renderer.actors) == []  # type: ignore[attr-defined]

    renderer.add(tractogram)
    with pytest.raises(RenderingError, match="already contains"):
        renderer.add(tractogram)
    with pytest.raises(RenderingError, match="no tractogram"):
        TractRenderer(plotter).set_visibility(True)  # type: ignore[arg-type]


def test_empty_tractogram_still_creates_removable_actor(offscreen_plotter: object) -> None:
    plotter = offscreen_plotter
    empty = Tractogram(streamlines=Streamlines.empty(), reference=None, name="empty")
    renderer = TractRenderer(plotter)  # type: ignore[arg-type]
    properties = renderer.add(empty, {"color": "#00ff00"}, actor_name="tracts:empty")
    assert properties.color == "#00ff00"
    actor = renderer.actor
    assert actor is not None
    assert renderer.is_added is True
    assert renderer.dataset is not None
    assert renderer.dataset.n_points == 0
    assert renderer.dataset.n_cells == 0
    assert renderer.bounds is None
    report = renderer.report
    assert report is not None
    assert report.has_geometry is False
    assert report.displayed_streamlines == 0
    assert report.source_streamlines == 0
    assert renderer.warnings == ()
    assert list(plotter.renderer.actors) == ["tracts:empty"]  # type: ignore[attr-defined]

    renderer.update_properties({"color": (0.0, 0.0, 1.0), "line_width": 3.0})
    renderer.set_visibility(False)
    assert renderer.actor is actor
    assert actor.GetVisibility() == 0
    plotter.render()  # type: ignore[attr-defined]

    renderer.cleanup()
    assert renderer.actor is None
    assert list(plotter.renderer.actors) == []  # type: ignore[attr-defined]


def test_skipped_geometry_is_reported_by_renderer(offscreen_plotter: object) -> None:
    plotter = offscreen_plotter
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [5.0, 5.0, 5.0]],
        dtype=np.float32,
    )
    offsets = np.array([0, 1, 4], dtype=np.int64)
    tract = Tractogram(
        streamlines=Streamlines(points, offsets),
        reference=None,
        name="partial",
    )
    renderer = TractRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(tract)
    report = renderer.report
    assert report is not None
    assert report.source_streamlines == 2
    assert report.displayed_streamlines == 1
    assert report.skipped_short_streamlines == 1
    assert report.displayed_points == 3
    assert any("fewer than 2 points" in warning for warning in renderer.warnings)
    assert renderer.dataset is not None
    assert renderer.dataset.n_lines == 1
    renderer.cleanup()


def test_cleanup_removes_actor_and_releases_geometry_resources(
    offscreen_plotter: object,
    tractogram: Tractogram,
) -> None:
    plotter = offscreen_plotter
    renderer = TractRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(tractogram, actor_name="tracts:cleanup")
    actor = renderer.actor
    dataset = renderer.dataset
    assert actor is not None
    assert dataset is not None
    dataset_ref = weakref.ref(dataset)

    renderer.cleanup()
    assert renderer.actor is None
    assert renderer.dataset is None
    assert renderer.tractogram is None
    assert renderer.conversion is None
    assert renderer.report is None
    assert renderer.is_added is False
    assert list(plotter.renderer.actors) == []  # type: ignore[attr-defined]
    del actor, dataset
    gc.collect()
    assert dataset_ref() is None

    renderer.cleanup()
    renderer.add(tractogram, actor_name="tracts:again")
    assert renderer.is_added is True
    assert list(plotter.renderer.actors) == ["tracts:again"]  # type: ignore[attr-defined]
    renderer.cleanup()


def test_tract_actor_renders_offscreen_without_nan_or_stale_actor(
    offscreen_plotter: object,
    tractogram: Tractogram,
) -> None:
    plotter = offscreen_plotter
    renderer = TractRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(tractogram, {"color": "#ff6600", "line_width": 4.0})
    plotter.camera_position = "iso"  # type: ignore[attr-defined]
    plotter.render()  # type: ignore[attr-defined]
    image = plotter.screenshot(return_img=True)  # type: ignore[attr-defined]
    assert isinstance(image, np.ndarray)
    assert image.ndim == 3 and int(np.ptp(image)) > 0
    renderer.cleanup()
