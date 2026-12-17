"""Off-screen tests for :class:`SceneManager` (graphics context required)."""

from __future__ import annotations

import gc
import math
import weakref
from collections.abc import Iterator

import numpy as np
import pytest

from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.infrastructure.rendering import (
    CameraState,
    SceneManager,
    TractRenderer,
    VolumeRenderer,
)
from neuroview.shared.exceptions import (
    DatasetNotFoundError,
    DatasetValidationError,
    RenderingError,
)

pytestmark = pytest.mark.rendering


@pytest.fixture
def scene() -> Iterator[SceneManager]:
    manager = SceneManager(off_screen=True, window_size=(320, 240))
    try:
        yield manager
    finally:
        manager.cleanup()


def _bounds_tuple(bounds: object) -> tuple[float, ...]:
    return tuple(float(value) for value in bounds)  # type: ignore[union-attr]


def _world_bounds_tuple(dataset: Volume | Tractogram) -> tuple[float, ...]:
    bounds = dataset.world_bounds
    assert bounds is not None
    return (
        bounds.minimum[0],
        bounds.maximum[0],
        bounds.minimum[1],
        bounds.maximum[1],
        bounds.minimum[2],
        bounds.maximum[2],
    )


def _view_direction(state: CameraState) -> np.ndarray:
    position = np.asarray(state.position)
    focal = np.asarray(state.focal_point)
    vector = position - focal
    return vector / np.linalg.norm(vector)


def test_add_datasets_creates_expected_renderers_and_actor_mapping(
    scene: SceneManager,
    volume: Volume,
    tractogram: Tractogram,
) -> None:
    assert len(scene) == 0
    scene.add_volume("vol", volume, {"colormap": "viridis"})
    scene.add_tractogram("trk", tractogram, {"color": "#00ff00", "line_width": 2.0})

    assert scene.dataset_ids == ("vol", "trk")
    assert len(scene) == 2
    assert "vol" in scene
    assert "missing" not in scene
    assert list(scene.plotter.renderer.actors) == ["volume:vol", "tracts:trk"]

    volume_renderer = scene.renderer_for("vol")
    tract_renderer = scene.renderer_for("trk")
    assert isinstance(volume_renderer, VolumeRenderer)
    assert isinstance(tract_renderer, TractRenderer)
    assert scene.actor_for("vol") is volume_renderer.actor
    assert scene.actor_for("trk") is tract_renderer.actor
    assert volume_renderer.properties.colormap == "viridis"
    assert tract_renderer.properties.color == "#00ff00"

    assert _bounds_tuple(scene.bounds_for("vol")) == pytest.approx(_world_bounds_tuple(volume))
    assert _bounds_tuple(scene.bounds_for("trk")) == pytest.approx(_world_bounds_tuple(tractogram))
    assert scene.warnings_for("vol") == ()
    assert scene.warnings_for("trk") == ()


def test_add_validation_errors_do_not_corrupt_scene(
    scene: SceneManager,
    volume: Volume,
    tractogram: Tractogram,
) -> None:
    scene.add_volume("vol", volume)

    with pytest.raises(DatasetValidationError, match="already present"):
        scene.add_volume("vol", volume)
    with pytest.raises(DatasetValidationError, match="already present"):
        scene.add_tractogram("vol", tractogram)
    with pytest.raises(DatasetValidationError):
        scene.add_volume("", volume)
    with pytest.raises(DatasetValidationError, match="Volume"):
        scene.add_volume("bad", tractogram)  # type: ignore[arg-type]
    with pytest.raises(DatasetValidationError, match="Tractogram"):
        scene.add_tractogram("bad", volume)  # type: ignore[arg-type]

    # A rendering failure during add must not leave a partial dataset entry or actor.
    with pytest.raises(RenderingError):
        scene.add_volume("bad-color", volume, {"colormap": "not-a-colormap"})
    assert scene.dataset_ids == ("vol",)
    assert list(scene.plotter.renderer.actors) == ["volume:vol"]


def test_visibility_updates_are_scoped_to_one_dataset(
    scene: SceneManager,
    volume: Volume,
    tractogram: Tractogram,
) -> None:
    scene.add_volume("vol", volume)
    scene.add_tractogram("trk", tractogram)
    volume_actor = scene.actor_for("vol")
    tract_actor = scene.actor_for("trk")
    assert volume_actor is not None and tract_actor is not None

    scene.set_visibility("vol", False)
    assert volume_actor.GetVisibility() == 0
    assert tract_actor.GetVisibility() == 1
    assert scene.renderer_for("vol").properties.visible is False

    scene.set_visibility("trk", False)
    assert tract_actor.GetVisibility() == 0
    scene.set_visibility("vol", True)
    assert volume_actor.GetVisibility() == 1
    assert tract_actor.GetVisibility() == 0

    with pytest.raises(DatasetValidationError, match="Visibility"):
        scene.set_visibility("vol", 1)  # type: ignore[arg-type]
    with pytest.raises(DatasetNotFoundError):
        scene.set_visibility("missing", True)
    with pytest.raises(DatasetNotFoundError):
        scene.update_volume_properties("missing", {"opacity": 0.5})
    with pytest.raises(DatasetNotFoundError):
        scene.update_tract_properties("missing", {"line_width": 2.0})
    with pytest.raises(DatasetNotFoundError):
        scene.remove_dataset("missing")
    with pytest.raises(DatasetNotFoundError):
        scene.renderer_for("missing")
    with pytest.raises(DatasetNotFoundError):
        scene.actor_for("missing")
    with pytest.raises(DatasetNotFoundError):
        scene.bounds_for("missing")
    with pytest.raises(DatasetNotFoundError):
        scene.warnings_for("missing")


def test_property_updates_reuse_actors_and_do_not_rebuild_scene(
    scene: SceneManager,
    volume: Volume,
    tractogram: Tractogram,
) -> None:
    scene.add_volume("vol", volume)
    scene.add_tractogram("trk", tractogram)
    volume_actor = scene.actor_for("vol")
    tract_actor = scene.actor_for("trk")
    volume_renderer = scene.renderer_for("vol")
    tract_renderer = scene.renderer_for("trk")
    assert volume_actor is not None and tract_actor is not None
    volume_dataset = volume_renderer.dataset
    tract_dataset = tract_renderer.dataset
    actor_names_before = tuple(scene.plotter.renderer.actors.keys())

    updated_volume = scene.update_volume_properties(
        "vol", {"opacity": 0.35, "colormap": "hot", "interpolation": "nearest"}
    )
    assert updated_volume.opacity == 0.35
    assert scene.actor_for("vol") is volume_actor
    assert scene.actor_for("trk") is tract_actor
    assert scene.renderer_for("vol").dataset is volume_dataset
    assert scene.renderer_for("trk").dataset is tract_dataset
    assert volume_actor.GetVisibility() == 1
    assert tract_actor.GetVisibility() == 1
    assert tuple(scene.plotter.renderer.actors.keys()) == actor_names_before

    updated_tract = scene.update_tract_properties(
        "trk", {"color": (0.9, 0.1, 0.1), "line_width": 4.0}
    )
    assert updated_tract.line_width == 4.0
    assert scene.actor_for("vol") is volume_actor
    assert scene.actor_for("trk") is tract_actor
    assert scene.renderer_for("vol").dataset is volume_dataset
    assert scene.renderer_for("trk").dataset is tract_dataset
    assert tuple(tract_actor.prop.color.float_rgb) == pytest.approx((0.9, 0.1, 0.1), abs=1e-2)

    with pytest.raises(DatasetValidationError, match="not a volume"):
        scene.update_volume_properties("trk", {"opacity": 0.5})
    with pytest.raises(DatasetValidationError, match="not a tractogram"):
        scene.update_tract_properties("vol", {"line_width": 2.0})
    with pytest.raises(RenderingError):
        scene.update_volume_properties("vol", {"opacity": 2.0})
    assert scene.renderer_for("vol").properties.opacity == 0.35


def test_remove_dataset_releases_only_its_actor_and_resources(
    scene: SceneManager,
    volume: Volume,
    tractogram: Tractogram,
) -> None:
    scene.add_volume("vol", volume)
    scene.add_tractogram("trk", tractogram)
    tract_renderer = scene.renderer_for("trk")
    assert isinstance(tract_renderer, TractRenderer)
    dataset = tract_renderer.dataset
    assert dataset is not None
    dataset_ref = weakref.ref(dataset)

    scene.remove_dataset("trk")
    assert scene.dataset_ids == ("vol",)
    assert list(scene.plotter.renderer.actors) == ["volume:vol"]
    assert tract_renderer.actor is None
    assert tract_renderer.dataset is None
    del dataset
    gc.collect()
    assert dataset_ref() is None
    with pytest.raises(DatasetNotFoundError):
        scene.actor_for("trk")

    # The remaining volume still updates and renders normally.
    scene.set_visibility("vol", False)
    assert scene.actor_for("vol") is not None
    scene.plotter.render()
    scene.remove_dataset("vol")
    assert scene.dataset_ids == ()
    assert len(scene) == 0
    assert list(scene.plotter.renderer.actors) == []


def test_clear_removes_all_datasets_and_keeps_scene_usable(
    scene: SceneManager,
    volume: Volume,
    tractogram: Tractogram,
) -> None:
    scene.add_volume("vol", volume)
    scene.add_tractogram("trk", tractogram)
    scene.clear()
    assert scene.dataset_ids == ()
    assert list(scene.plotter.renderer.actors) == []
    with pytest.raises(DatasetNotFoundError):
        scene.actor_for("vol")

    scene.add_tractogram("trk-2", tractogram)
    assert scene.dataset_ids == ("trk-2",)
    assert list(scene.plotter.renderer.actors) == ["tracts:trk-2"]


def test_camera_reset_presets_and_state_round_trip(
    scene: SceneManager,
    volume: Volume,
) -> None:
    scene.add_volume("vol", volume)
    scene.reset_camera()
    initial = scene.camera_state()
    bounds = volume.world_bounds
    expected_focal = (
        (bounds.minimum[0] + bounds.maximum[0]) / 2.0,
        (bounds.minimum[1] + bounds.maximum[1]) / 2.0,
        (bounds.minimum[2] + bounds.maximum[2]) / 2.0,
    )
    assert initial.focal_point == pytest.approx(expected_focal, abs=1e-6)

    custom = CameraState(
        position=(10.0, 20.0, 30.0),
        focal_point=(-7.0, -16.0, -25.0),
        view_up=(0.0, 1.0, 0.0),
        parallel_projection=True,
        parallel_scale=12.0,
        view_angle=45.0,
    )
    scene.set_camera_state(custom)
    restored = scene.camera_state()
    assert restored.position == pytest.approx(custom.position)
    assert restored.focal_point == pytest.approx(custom.focal_point)
    assert restored.view_up == pytest.approx(custom.view_up)
    assert restored.parallel_projection is True
    assert restored.parallel_scale == pytest.approx(12.0)
    assert restored.view_angle == pytest.approx(45.0)
    assert restored.to_dict()["position"] == [10.0, 20.0, 30.0]

    expected_axes = {
        "xy": np.array([0.0, 0.0, 1.0]),
        "xz": np.array([0.0, 1.0, 0.0]),
        "yz": np.array([1.0, 0.0, 0.0]),
    }
    for preset in ("xy", "axial", "xz", "coronal", "yz", "sagittal"):
        scene.set_view(preset)
        direction = _view_direction(scene.camera_state())
        base = "xy" if preset in ("xy", "axial") else "xz" if preset in ("xz", "coronal") else "yz"
        assert abs(float(np.dot(direction, expected_axes[base]))) == pytest.approx(1.0, abs=1e-6)

    for preset in ("isometric", "3d"):
        scene.set_view(preset)
        direction = _view_direction(scene.camera_state())
        assert np.allclose(np.abs(direction), 1.0 / math.sqrt(3.0), atol=1e-6)

    with pytest.raises(RenderingError, match="Unknown camera preset"):
        scene.set_view("bogus")
    with pytest.raises(DatasetValidationError, match="CameraState"):
        scene.set_camera_state("xy")  # type: ignore[arg-type]


def test_render_produces_expected_screenshot_and_property_updates_are_visible(
    scene: SceneManager,
    volume: Volume,
    tractogram: Tractogram,
) -> None:
    scene.add_volume("vol", volume, {"opacity": 0.8})
    scene.add_tractogram("trk", tractogram, {"color": "#ff6600", "line_width": 3.0})
    scene.set_view("isometric")
    scene.reset_camera()
    scene.render()
    image = scene.plotter.screenshot(return_img=True)
    assert isinstance(image, np.ndarray)
    assert image.shape == (240, 320, 3)
    assert int(np.ptp(image)) > 0

    # Render once more after updates to exercise the live VTK scene.
    scene.update_volume_properties("vol", {"visible": False})
    scene.update_tract_properties("trk", {"max_streamlines": 1})
    scene.render()
    hidden_image = scene.plotter.screenshot(return_img=True)
    assert isinstance(hidden_image, np.ndarray)
    assert int(np.ptp(hidden_image)) > 0


def test_cleanup_disposes_owned_scene_idempotently(
    volume: Volume,
    tractogram: Tractogram,
) -> None:
    scene = SceneManager(off_screen=True, window_size=(320, 240))
    scene.add_volume("vol", volume)
    scene.add_tractogram("trk", tractogram)
    dataset = scene.renderer_for("vol").dataset
    assert dataset is not None
    dataset_ref = weakref.ref(dataset)
    del dataset

    scene.cleanup()
    assert scene.dataset_ids == ()
    assert len(scene) == 0
    assert scene.plotter._closed is True  # type: ignore[attr-defined]
    gc.collect()
    assert dataset_ref() is None

    scene.cleanup()  # idempotent
    with pytest.raises(RenderingError, match="cleaned up"):
        scene.add_volume("vol", volume)
    with pytest.raises(RenderingError, match="cleaned up"):
        scene.render()
    with pytest.raises(RenderingError, match="cleaned up"):
        scene.reset_camera()
    with pytest.raises(RenderingError, match="cleaned up"):
        scene.camera_state()
    with pytest.raises(RenderingError, match="cleaned up"):
        scene.clear()


def test_cleanup_does_not_close_injected_plotter(
    offscreen_plotter: object,
    volume: Volume,
) -> None:
    plotter = offscreen_plotter
    scene = SceneManager(plotter=plotter)  # type: ignore[arg-type]
    scene.add_volume("vol", volume)
    scene.cleanup()
    assert scene.dataset_ids == ()
    assert list(plotter.renderer.actors) == []  # type: ignore[attr-defined]
    assert plotter._closed is False  # type: ignore[attr-defined]
    plotter.render()  # type: ignore[attr-defined]
    image = plotter.screenshot(return_img=True)  # type: ignore[attr-defined]
    assert isinstance(image, np.ndarray)


def test_context_manager_cleans_up_scene() -> None:
    plotter_closed = False
    with SceneManager(off_screen=True, window_size=(320, 240)) as scene:
        plotter = scene.plotter
    plotter_closed = bool(getattr(plotter, "_closed", False))
    assert plotter_closed is True


def test_invalid_scene_constructor_arguments() -> None:
    with pytest.raises(DatasetValidationError, match="Window"):
        SceneManager(off_screen=True, window_size=(0, 240))
    with pytest.raises(DatasetValidationError, match="Window"):
        SceneManager(off_screen=True, window_size=(320, -1))
