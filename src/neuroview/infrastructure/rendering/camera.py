"""Small camera-state helpers used by :class:`SceneManager`."""

from __future__ import annotations

from dataclasses import dataclass

import pyvista as pv

from neuroview.shared.exceptions import RenderingError

VIEW_PRESETS: dict[str, str] = {
    "isometric": "isometric",
    "3d": "isometric",
    "xy": "xy",
    "axial": "xy",
    "xz": "xz",
    "coronal": "xz",
    "yz": "yz",
    "sagittal": "yz",
}


@dataclass(frozen=True, slots=True)
class CameraState:
    """Serializable state of a 3D camera."""

    position: tuple[float, float, float]
    focal_point: tuple[float, float, float]
    view_up: tuple[float, float, float]
    parallel_projection: bool = False
    parallel_scale: float = 1.0
    view_angle: float = 30.0

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        return {
            "position": list(self.position),
            "focal_point": list(self.focal_point),
            "view_up": list(self.view_up),
            "parallel_projection": self.parallel_projection,
            "parallel_scale": self.parallel_scale,
            "view_angle": self.view_angle,
        }


def capture_camera(plotter: pv.Plotter) -> CameraState:
    """Read the current camera state from a plotter."""
    camera = plotter.camera
    return CameraState(
        position=tuple(float(value) for value in camera.position),  # type: ignore[arg-type]
        focal_point=tuple(float(value) for value in camera.focal_point),  # type: ignore[arg-type]
        view_up=tuple(float(value) for value in camera.up),  # type: ignore[arg-type]
        parallel_projection=bool(camera.parallel_projection),
        parallel_scale=float(camera.parallel_scale),
        view_angle=float(camera.view_angle),
    )


def apply_camera_state(plotter: pv.Plotter, state: CameraState) -> None:
    """Apply a previously captured camera state to a plotter."""
    camera = plotter.camera
    camera.position = state.position
    camera.focal_point = state.focal_point
    camera.up = state.view_up
    camera.parallel_projection = state.parallel_projection
    camera.parallel_scale = state.parallel_scale
    camera.view_angle = state.view_angle


def apply_view_preset(plotter: pv.Plotter, preset: str, *, render: bool = False) -> None:
    """Apply an anatomical or isometric camera preset."""
    if not isinstance(preset, str) or preset.strip().lower() not in VIEW_PRESETS:
        valid = ", ".join(sorted(VIEW_PRESETS))
        raise RenderingError(
            f"Unknown camera preset {preset!r}.",
            hint=f"Use one of: {valid}.",
        )
    normalized = VIEW_PRESETS[preset.strip().lower()]
    if normalized == "isometric":
        plotter.view_isometric(render=render)
    elif normalized == "xy":
        plotter.view_xy(render=render)
    elif normalized == "xz":
        plotter.view_xz(render=render)
    else:
        plotter.view_yz(render=render)


__all__ = [
    "VIEW_PRESETS",
    "CameraState",
    "apply_camera_state",
    "apply_view_preset",
    "capture_camera",
]
