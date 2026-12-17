"""Off-screen tests for :class:`VolumeRenderer` (graphics context required)."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from neuroview.domain.entities.volume import Volume
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.infrastructure.rendering import (
    SCALAR_ARRAY_NAME,
    VolumeConversion,
    VolumeProperties,
    VolumeRenderer,
)
from neuroview.shared.exceptions import RenderingError

pytestmark = pytest.mark.rendering


def _bounds_tuple(bounds: object) -> tuple[float, ...]:
    return tuple(float(value) for value in bounds)  # type: ignore[union-attr]


def _constant_volume(value: float | None) -> Volume:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = (-4.0, 6.0, 8.0)
    if value is None:
        data = np.full((2, 3, 2), np.nan, dtype=np.float32)
    else:
        data = np.full((2, 3, 2), value, dtype=np.float32)
    return Volume(
        data=data,
        reference=SpatialReference(affine, data.shape),
        name="constant" if value is not None else "all-nan",
    )


def test_add_volume_creates_single_visible_actor_with_expected_geometry(
    offscreen_plotter: object,
    volume: Volume,
) -> None:
    plotter = offscreen_plotter
    renderer = VolumeRenderer(plotter)  # type: ignore[arg-type]
    assert renderer.actor is None
    assert renderer.dataset is None
    assert renderer.bounds is None
    assert renderer.is_added is False

    properties = renderer.add(
        volume,
        {
            "colormap": "viridis",
            "opacity": 0.7,
            "interpolation": "nearest",
            "shade": True,
            "scalar_range": (10.0, 100.0),
        },
        actor_name="volume:test",
    )
    assert properties == VolumeProperties(
        colormap="viridis",
        opacity=0.7,
        interpolation="nearest",
        shade=True,
        scalar_range=(10.0, 100.0),
    )
    assert renderer.is_added is True
    actor = renderer.actor
    assert actor is not None
    assert renderer.dataset is not None
    assert isinstance(renderer.conversion, VolumeConversion)
    assert renderer.volume is volume
    assert renderer.warnings == ()

    # One actor, one converted image data; the volume is truly a 3D volume.
    assert list(plotter.renderer.actors.keys()) == ["volume:test"]  # type: ignore[attr-defined]
    assert actor.mapper.dataset == renderer.dataset

    # The actor's world bounds match the domain volume's world bounds.
    expected = volume.world_bounds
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
    image = renderer.dataset
    assert image.dimensions == volume.shape
    assert np.allclose(image.spacing, volume.spacing)
    assert np.allclose(image.origin, volume.reference.affine[:3, 3])
    assert np.allclose(image.direction_matrix, np.eye(3))
    assert np.asarray(image.point_data[SCALAR_ARRAY_NAME]).dtype == volume.data.dtype

    assert actor.mapper.scalar_range == pytest.approx((10.0, 100.0))
    assert actor.prop.interpolation_type == "nearest"
    assert actor.prop.shade is True
    assert actor.GetVisibility() == 1
    assert actor.mapper.lookup_table.cmap.name == "viridis"
    opacity_function = actor.prop.GetScalarOpacity()
    assert opacity_function.GetSize() == 2
    assert opacity_function.GetValue(10.0) == pytest.approx(0.0)
    assert opacity_function.GetValue(100.0) == pytest.approx(0.7)


def test_update_volume_properties_reuses_actor_and_updates_vtk_state(
    offscreen_plotter: object,
    volume: Volume,
) -> None:
    plotter = offscreen_plotter
    renderer = VolumeRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(volume)
    actor = renderer.actor
    assert actor is not None
    image = renderer.dataset
    assert image is not None

    renderer.update_properties({"opacity": 0.4, "visible": False, "opacity_transfer": "sigmoid"})
    assert renderer.actor is actor
    assert renderer.dataset is image
    assert renderer.properties.opacity == 0.4
    assert renderer.properties.visible is False
    assert actor.GetVisibility() == 0
    opacity_function = actor.prop.GetScalarOpacity()
    assert opacity_function.GetSize() == 5

    renderer.update_properties({"colormap": "hot", "scalar_range": (20.0, 80.0)})
    assert renderer.actor is actor
    assert actor.mapper.scalar_range == pytest.approx((20.0, 80.0))
    assert actor.mapper.lookup_table.cmap.name == "hot"
    assert actor.mapper.lookup_table.scalar_range == pytest.approx((20.0, 80.0))

    renderer.set_visibility(True)
    assert actor.GetVisibility() == 1
    assert renderer.properties.visible is True
    assert renderer.actor is actor

    # Clearing the explicit window returns to the conversion-derived range.
    renderer.update_properties({"scalar_range": None})
    assert actor.mapper.scalar_range == pytest.approx((0.0, 119.0))

    full = VolumeProperties(colormap="gray", opacity=1.0)
    result = renderer.update_properties(full)
    assert result is full
    assert renderer.properties is full
    assert renderer.actor is actor


def test_update_volume_properties_validates_before_mutating(
    offscreen_plotter: object,
    volume: Volume,
) -> None:
    plotter = offscreen_plotter
    renderer = VolumeRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(volume, {"colormap": "gray", "opacity": 1.0})
    actor = renderer.actor
    assert actor is not None

    with pytest.raises(RenderingError, match="colormap"):
        renderer.update_properties({"colormap": "definitely-not-a-colormap"})
    assert renderer.actor is actor
    assert renderer.properties.colormap == "gray"
    assert actor.mapper.lookup_table.cmap.name == "gray"

    with pytest.raises(RenderingError):
        renderer.update_properties({"opacity": 2.0})
    assert renderer.properties.opacity == 1.0
    with pytest.raises(RenderingError):
        renderer.set_visibility(1)  # type: ignore[arg-type]
    assert renderer.properties.visible is True


def test_add_rejects_invalid_arguments_and_preserves_empty_state(
    offscreen_plotter: object,
    volume: Volume,
) -> None:
    plotter = offscreen_plotter
    renderer = VolumeRenderer(plotter)  # type: ignore[arg-type]
    with pytest.raises(RenderingError):
        renderer.add(object())  # type: ignore[arg-type]
    with pytest.raises(RenderingError, match="colormap"):
        renderer.add(volume, {"colormap": "no-such-map"})
    assert renderer.actor is None
    assert renderer.dataset is None
    assert renderer.is_added is False
    assert list(plotter.renderer.actors) == []  # type: ignore[attr-defined]

    renderer.add(volume)
    with pytest.raises(RenderingError, match="already contains"):
        renderer.add(volume)
    with pytest.raises(RenderingError, match="no volume"):
        VolumeRenderer(plotter).update_properties({"opacity": 0.5})  # type: ignore[arg-type]
    with pytest.raises(RenderingError, match="Unknown volume property"):
        renderer.update_properties({"unknown": 1})


def test_constant_and_all_nan_volumes_render(offscreen_plotter: object) -> None:
    plotter = offscreen_plotter
    for volume in (_constant_volume(7.5), _constant_volume(None)):
        renderer = VolumeRenderer(plotter)  # type: ignore[arg-type]
        renderer.add(volume, actor_name=f"volume:{volume.name}")
        assert renderer.actor is not None
        assert renderer.warnings
        assert renderer.actor.mapper.scalar_range is not None
        low, high = renderer.actor.mapper.scalar_range
        assert low < high
        assert renderer.bounds is not None
        renderer.cleanup()

    renderer = VolumeRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(_constant_volume(None), actor_name="volume:nan")
    plotter.render()  # type: ignore[attr-defined]
    image = plotter.screenshot(return_img=True)  # type: ignore[attr-defined]
    assert image.shape == (240, 320, 3)
    renderer.cleanup()


def test_cleanup_removes_actor_and_releases_image_resources(
    offscreen_plotter: object,
    volume: Volume,
) -> None:
    plotter = offscreen_plotter
    renderer = VolumeRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(volume, actor_name="volume:cleanup")
    actor = renderer.actor
    image = renderer.dataset
    assert actor is not None
    assert image is not None
    image_ref = weakref.ref(image)

    renderer.cleanup()
    assert renderer.actor is None
    assert renderer.dataset is None
    assert renderer.volume is None
    assert renderer.conversion is None
    assert renderer.is_added is False
    assert list(plotter.renderer.actors) == []  # type: ignore[attr-defined]
    del actor, image
    gc.collect()
    assert image_ref() is None

    # Cleanup is idempotent and the renderer can be reused for another volume.
    renderer.cleanup()
    renderer.add(volume, actor_name="volume:again")
    assert renderer.is_added is True
    assert list(plotter.renderer.actors) == ["volume:again"]  # type: ignore[attr-defined]
    renderer.cleanup()
    assert renderer.actor is None


def test_volume_actor_renders_offscreen(offscreen_plotter: object, volume: Volume) -> None:
    plotter = offscreen_plotter
    renderer = VolumeRenderer(plotter)  # type: ignore[arg-type]
    renderer.add(volume, {"colormap": "viridis", "opacity": 0.9})
    plotter.camera_position = "xy"  # type: ignore[attr-defined]
    plotter.render()  # type: ignore[attr-defined]
    image = plotter.screenshot(return_img=True)  # type: ignore[attr-defined]
    assert isinstance(image, np.ndarray)
    assert image.ndim == 3 and image.shape[0] > 0 and image.shape[1] > 0
    assert int(np.ptp(image)) > 0
    renderer.cleanup()
