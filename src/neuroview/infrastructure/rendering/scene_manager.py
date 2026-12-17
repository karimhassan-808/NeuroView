"""Scene coordination for volume and tractogram renderers.

``SceneManager`` maps stable dataset IDs to renderer components, keeps the
plotter/camera state, and routes narrow updates.  It deliberately contains no
file I/O, spatial validation, or coordinate transforms: those stay in the
readers, application services, and domain entities.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from types import TracebackType

import pyvista as pv

from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.infrastructure.rendering.camera import (
    CameraState,
    apply_camera_state,
    apply_view_preset,
    capture_camera,
)
from neuroview.infrastructure.rendering.properties import (
    TractogramProperties,
    VolumeProperties,
)
from neuroview.infrastructure.rendering.tract_renderer import TractRenderer
from neuroview.infrastructure.rendering.volume_renderer import VolumeRenderer
from neuroview.shared.exceptions import (
    DatasetNotFoundError,
    DatasetValidationError,
    RenderingError,
)

logger = logging.getLogger(__name__)

Renderer = VolumeRenderer | TractRenderer


class SceneManager:
    """Own one plotter and a dataset-ID-to-renderer map."""

    def __init__(
        self,
        plotter: pv.Plotter | None = None,
        *,
        off_screen: bool = False,
        window_size: tuple[int, int] = (1024, 768),
        background: str | tuple[float, float, float] | None = "#14171d",
    ) -> None:
        self._owns_plotter = plotter is None
        if plotter is None:
            if window_size[0] <= 0 or window_size[1] <= 0:
                raise DatasetValidationError("Window dimensions must be positive.")
            self._plotter: pv.Plotter = pv.Plotter(
                off_screen=off_screen,
                window_size=list(window_size),
                border=False,
            )
        else:
            self._plotter = plotter
        if background is not None:
            self._plotter.set_background(background)
        self._renderers: dict[str, Renderer] = {}
        self._closed = False

    @property
    def plotter(self) -> pv.Plotter:
        """The underlying PyVista plotter (useful for screenshots in the demo)."""
        return self._plotter

    @property
    def dataset_ids(self) -> tuple[str, ...]:
        """IDs currently attached to the scene, in insertion order."""
        return tuple(self._renderers)

    def __len__(self) -> int:
        return len(self._renderers)

    def __contains__(self, dataset_id: object) -> bool:
        return isinstance(dataset_id, str) and dataset_id in self._renderers

    def _ensure_open(self) -> None:
        if self._closed:
            raise RenderingError("SceneManager has been cleaned up and cannot be used again.")

    @staticmethod
    def _validate_id(dataset_id: str) -> None:
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise DatasetValidationError("Dataset IDs must be non-empty strings.")

    def _require_renderer(self, dataset_id: str) -> Renderer:
        self._ensure_open()
        renderer = self._renderers.get(dataset_id)
        if renderer is None:
            raise DatasetNotFoundError(f"Dataset '{dataset_id}' is not present in the scene.")
        return renderer

    def _register(self, dataset_id: str, renderer: Renderer) -> None:
        self._validate_id(dataset_id)
        if dataset_id in self._renderers:
            raise DatasetValidationError(f"Dataset '{dataset_id}' is already present in the scene.")
        self._renderers[dataset_id] = renderer

    def add_volume(
        self,
        dataset_id: str,
        volume: Volume,
        properties: VolumeProperties | Mapping[str, object] | None = None,
    ) -> None:
        """Add a volume under a stable dataset ID."""
        self._ensure_open()
        self._validate_id(dataset_id)
        if dataset_id in self._renderers:
            raise DatasetValidationError(f"Dataset '{dataset_id}' is already present in the scene.")
        if not isinstance(volume, Volume):
            raise DatasetValidationError("add_volume requires a Volume instance.")
        renderer = VolumeRenderer(self._plotter)
        try:
            renderer.add(volume, properties, actor_name=f"volume:{dataset_id}")
        except Exception:
            renderer.cleanup()
            raise
        self._renderers[dataset_id] = renderer

    def add_tractogram(
        self,
        dataset_id: str,
        tractogram: Tractogram,
        properties: TractogramProperties | Mapping[str, object] | None = None,
    ) -> None:
        """Add a tractogram under a stable dataset ID."""
        self._ensure_open()
        self._validate_id(dataset_id)
        if dataset_id in self._renderers:
            raise DatasetValidationError(f"Dataset '{dataset_id}' is already present in the scene.")
        if not isinstance(tractogram, Tractogram):
            raise DatasetValidationError("add_tractogram requires a Tractogram instance.")
        renderer = TractRenderer(self._plotter)
        try:
            renderer.add(tractogram, properties, actor_name=f"tracts:{dataset_id}")
        except Exception:
            renderer.cleanup()
            raise
        self._renderers[dataset_id] = renderer

    def remove_dataset(self, dataset_id: str) -> None:
        """Remove one dataset, its actor, and its rendering resources."""
        renderer = self._require_renderer(dataset_id)
        try:
            renderer.cleanup()
        finally:
            self._renderers.pop(dataset_id, None)

    def set_visibility(self, dataset_id: str, visible: bool) -> None:
        """Show or hide one dataset without touching other scene objects."""
        if not isinstance(visible, bool):
            raise DatasetValidationError("Visibility must be a boolean.")
        self._require_renderer(dataset_id).set_visibility(visible)

    def update_volume_properties(
        self,
        dataset_id: str,
        properties: VolumeProperties | Mapping[str, object],
    ) -> VolumeProperties:
        """Apply volume display properties to one existing actor."""
        renderer = self._require_renderer(dataset_id)
        if not isinstance(renderer, VolumeRenderer):
            raise DatasetValidationError(f"Dataset '{dataset_id}' is not a volume.")
        return renderer.update_properties(properties)

    def update_tract_properties(
        self,
        dataset_id: str,
        properties: TractogramProperties | Mapping[str, object],
    ) -> TractogramProperties:
        """Apply tractogram display properties to one existing actor."""
        renderer = self._require_renderer(dataset_id)
        if not isinstance(renderer, TractRenderer):
            raise DatasetValidationError(f"Dataset '{dataset_id}' is not a tractogram.")
        return renderer.update_properties(properties)

    def reset_camera(self, *, render: bool = False) -> None:
        """Reset the camera to fit the visible scene."""
        self._ensure_open()
        try:
            self._plotter.reset_camera(render=render)
        except Exception as exc:
            raise RenderingError(
                "Could not reset the scene camera.",
                hint="The scene may not contain displayable geometry yet.",
            ) from exc

    def camera_state(self) -> CameraState:
        """Capture the current camera state."""
        self._ensure_open()
        return capture_camera(self._plotter)

    def set_camera_state(self, state: CameraState, *, render: bool = False) -> None:
        """Restore a previously captured camera state."""
        self._ensure_open()
        if not isinstance(state, CameraState):
            raise DatasetValidationError("set_camera_state requires a CameraState instance.")
        try:
            apply_camera_state(self._plotter, state)
            if render:
                self._plotter.render()
        except Exception as exc:
            raise RenderingError("Could not apply the camera state.") from exc

    def set_view(self, preset: str, *, render: bool = False) -> None:
        """Apply an anatomical (``xy``/``xz``/``yz``) or isometric camera preset."""
        self._ensure_open()
        try:
            apply_view_preset(self._plotter, preset, render=render)
        except RenderingError:
            raise
        except Exception as exc:
            raise RenderingError(f"Could not apply camera preset {preset!r}.") from exc

    def render(self) -> None:
        """Render the scene once.

        PyVista's ``Plotter.render()`` is a no-op until its first render
        request (normally triggered by ``show()`` or ``screenshot()``).  An
        off-screen scene may render without ever calling ``show()``, so the
        one-time render request is performed here before rendering.
        """
        self._ensure_open()
        try:
            on_first_render = getattr(self._plotter, "_on_first_render_request", None)
            if callable(on_first_render):
                on_first_render()
            self._plotter.render()
        except RenderingError:
            raise
        except Exception as exc:
            raise RenderingError(
                "The 3D scene could not be rendered.",
                hint="Verify that a working OpenGL/VTK rendering context is available.",
            ) from exc

    def renderer_for(self, dataset_id: str) -> Renderer:
        """Return the renderer for a dataset ID."""
        return self._require_renderer(dataset_id)

    def actor_for(self, dataset_id: str) -> pv.Actor | pv.Volume | None:
        """Return the actor for a dataset ID, or ``None`` if it was removed."""
        return self._require_renderer(dataset_id).actor

    def bounds_for(self, dataset_id: str) -> tuple[float, float, float, float, float, float] | None:
        """Return world-space bounds for a dataset, or ``None`` if empty."""
        return self._require_renderer(dataset_id).bounds

    def warnings_for(self, dataset_id: str) -> tuple[str, ...]:
        """Return conversion/display warnings for a dataset."""
        return self._require_renderer(dataset_id).warnings

    def clear(self) -> None:
        """Remove every dataset while keeping the plotter usable."""
        self._ensure_open()
        renderers = list(self._renderers.values())
        self._renderers.clear()
        for renderer in renderers:
            renderer.cleanup()

    def cleanup(self) -> None:
        """Remove all datasets and close an owned plotter.  Idempotent."""
        if self._closed:
            return
        try:
            self.clear()
        finally:
            if self._owns_plotter:
                try:
                    self._plotter.close()
                except Exception:  # pragma: no cover - defensive cleanup boundary
                    logger.debug("Could not close the scene plotter.", exc_info=True)
            self._closed = True

    def __enter__(self) -> SceneManager:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.cleanup()


__all__ = ["SceneManager"]
