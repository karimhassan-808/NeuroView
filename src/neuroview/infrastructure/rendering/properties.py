"""Immutable rendering property objects.

These dataclasses are framework-neutral configuration values.  Renderers
validate them and translate them into VTK/PyVista properties; the objects
themselves do not import PyVista or VTK.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from numbers import Real
from typing import cast

from neuroview.shared.exceptions import RenderingError

OpacityPoint = tuple[float, float]
OpacityPoints = tuple[OpacityPoint, ...]

OPACITY_TRANSFER_PRESETS: dict[str, OpacityPoints] = {
    "linear": ((0.0, 0.0), (1.0, 1.0)),
    "sigmoid": ((0.0, 0.0), (0.35, 0.05), (0.55, 0.35), (0.8, 0.8), (1.0, 1.0)),
}

INTERPOLATION_MODES: tuple[str, ...] = ("linear", "nearest")

DEFAULT_TRACTOGRAM_COLOR: tuple[float, float, float] = (0.95, 0.55, 0.2)


def _as_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise RenderingError(f"Rendering property '{name}' must be a real number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise RenderingError(f"Rendering property '{name}' must be finite, got {value!r}.")
    return number


def _normalize_range(value: object, name: str) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, str | bytes):
        raise RenderingError(f"Rendering property '{name}' must contain two finite numbers.")
    try:
        values = tuple(cast(Iterable[object], value))
    except TypeError as exc:
        raise RenderingError(
            f"Rendering property '{name}' must contain two finite numbers, got {value!r}."
        ) from exc
    if len(values) != 2:
        raise RenderingError(
            f"Rendering property '{name}' must contain exactly two numbers, got {value!r}."
        )
    low = _as_real(values[0], name)
    high = _as_real(values[1], name)
    if low >= high:
        raise RenderingError(
            f"Rendering property '{name}' must be increasing (low < high), got ({low}, {high})."
        )
    return (low, high)


def _normalize_opacity_points(value: object) -> str | OpacityPoints:
    if isinstance(value, str):
        name = value.strip().lower()
        if name not in OPACITY_TRANSFER_PRESETS:
            valid = ", ".join(sorted(OPACITY_TRANSFER_PRESETS))
            raise RenderingError(
                f"Unknown opacity transfer preset {value!r}.",
                hint=f"Use one of: {valid}; or provide normalized ((fraction, opacity), ...) points.",
            )
        return name
    if isinstance(value, bytes | Mapping):
        raise RenderingError(
            "Opacity transfer must be a preset name or a sequence of (fraction, opacity) pairs."
        )
    try:
        raw_points: list[object] = list(cast(Iterable[object], value))
    except TypeError as exc:
        raise RenderingError(
            "Opacity transfer must be a preset name or a sequence of (fraction, opacity) pairs."
        ) from exc
    if len(raw_points) < 2:
        raise RenderingError("Opacity transfer requires at least two control points.")

    points: list[OpacityPoint] = []
    previous_fraction = -math.inf
    for index, raw_point in enumerate(raw_points):
        if isinstance(raw_point, str | bytes):
            raise RenderingError(
                f"Opacity transfer point {index} must be a (fraction, opacity) pair."
            )
        try:
            pair = tuple(cast(Iterable[object], raw_point))
        except TypeError as exc:
            raise RenderingError(
                f"Opacity transfer point {index} must be a (fraction, opacity) pair."
            ) from exc
        if len(pair) != 2:
            raise RenderingError(
                f"Opacity transfer point {index} must be a (fraction, opacity) pair."
            )
        fraction = _as_real(pair[0], "opacity_transfer")
        alpha = _as_real(pair[1], "opacity_transfer")
        if not 0.0 <= fraction <= 1.0:
            raise RenderingError(
                f"Opacity transfer fraction {fraction} is outside the normalized range [0, 1]."
            )
        if not 0.0 <= alpha <= 1.0:
            raise RenderingError(f"Opacity transfer alpha {alpha} is outside the range [0, 1].")
        if fraction <= previous_fraction:
            raise RenderingError("Opacity transfer fractions must be strictly increasing.")
        previous_fraction = fraction
        points.append((fraction, alpha))
    return tuple(points)


@dataclass(frozen=True, slots=True)
class VolumeProperties:
    """Display properties for one rendered volume.

    Parameters
    ----------
    visible:
        Whether the volume actor is visible.
    colormap:
        PyVista/Matplotlib colormap name (for example ``"gray"``, ``"viridis"``,
        ``"hot"``).
    scalar_range:
        Explicit intensity window ``(low, high)``.  ``None`` derives the range
        from the finite volume intensities.
    opacity:
        Global scalar multiplier in ``[0, 1]`` applied to the opacity transfer
        function.
    opacity_transfer:
        Named preset (``"linear"`` or ``"sigmoid"``) or a sequence of
        ``(intensity_fraction, alpha)`` control points normalized to ``[0, 1]``.
    interpolation:
        Volume sampling interpolation: ``"linear"`` or ``"nearest"``.
    shade:
        Whether VTK volume shading is enabled.
    """

    visible: bool = True
    colormap: str = "gray"
    scalar_range: tuple[float, float] | None = None
    opacity: float = 1.0
    opacity_transfer: str | OpacityPoints = "linear"
    interpolation: str = "linear"
    shade: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.visible, bool):
            raise RenderingError("Rendering property 'visible' must be a boolean.")
        if not isinstance(self.colormap, str) or not self.colormap.strip():
            raise RenderingError("Rendering property 'colormap' must be a non-empty string.")
        object.__setattr__(self, "colormap", self.colormap.strip())
        normalized_range = _normalize_range(self.scalar_range, "scalar_range")
        object.__setattr__(self, "scalar_range", normalized_range)
        opacity = _as_real(self.opacity, "opacity")
        if not 0.0 <= opacity <= 1.0:
            raise RenderingError(f"Rendering property 'opacity' must be in [0, 1], got {opacity}.")
        object.__setattr__(self, "opacity", opacity)
        normalized_transfer = _normalize_opacity_points(self.opacity_transfer)
        object.__setattr__(self, "opacity_transfer", normalized_transfer)
        interpolation = (
            self.interpolation.strip().lower() if isinstance(self.interpolation, str) else ""
        )
        if interpolation not in INTERPOLATION_MODES:
            valid = ", ".join(INTERPOLATION_MODES)
            raise RenderingError(f"Rendering property 'interpolation' must be one of: {valid}.")
        object.__setattr__(self, "interpolation", interpolation)
        if not isinstance(self.shade, bool):
            raise RenderingError("Rendering property 'shade' must be a boolean.")

    def resolved_opacity_points(self) -> OpacityPoints:
        """Return the normalized opacity control points for this property."""
        if isinstance(self.opacity_transfer, str):
            return OPACITY_TRANSFER_PRESETS[self.opacity_transfer]
        return self.opacity_transfer


@dataclass(frozen=True, slots=True)
class TractogramProperties:
    """Display properties for one rendered tractogram.

    Parameters
    ----------
    visible:
        Whether the tractogram actor is visible.
    color:
        RGB tuple with components in ``[0, 1]``, or a color name/hex string
        understood by PyVista.
    line_width:
        Line width in pixels (must be positive).
    max_streamlines:
        Optional cap applied with deterministic even subsampling before
        conversion.  ``None`` displays every streamline.
    """

    visible: bool = True
    color: tuple[float, float, float] | str = DEFAULT_TRACTOGRAM_COLOR
    line_width: float = 1.5
    max_streamlines: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.visible, bool):
            raise RenderingError("Rendering property 'visible' must be a boolean.")
        color = self.color
        if isinstance(color, str):
            if not color.strip():
                raise RenderingError("Rendering property 'color' must be a non-empty string.")
            object.__setattr__(self, "color", color.strip())
        else:
            if isinstance(color, bytes | Mapping):
                raise RenderingError(
                    "Rendering property 'color' must be an RGB triple or a color string."
                )
            try:
                components = tuple(color)
            except TypeError as exc:
                raise RenderingError(
                    "Rendering property 'color' must be an RGB triple or a color string."
                ) from exc
            if len(components) != 3:
                raise RenderingError(
                    "Rendering property 'color' must contain exactly three RGB components."
                )
            rgb = tuple(_as_real(component, "color") for component in components)
            for component in rgb:
                if not 0.0 <= component <= 1.0:
                    raise RenderingError(
                        f"Rendering property 'color' components must be in [0, 1], got {rgb}."
                    )
            object.__setattr__(self, "color", rgb)
        width = _as_real(self.line_width, "line_width")
        if width <= 0.0:
            raise RenderingError(f"Rendering property 'line_width' must be positive, got {width}.")
        object.__setattr__(self, "line_width", width)
        max_streamlines = self.max_streamlines
        if max_streamlines is not None:
            if isinstance(max_streamlines, bool) or not isinstance(max_streamlines, int):
                raise RenderingError(
                    "Rendering property 'max_streamlines' must be a positive integer or None."
                )
            if max_streamlines < 1:
                raise RenderingError("Rendering property 'max_streamlines' must be at least 1.")


def _mapping_values(
    current: VolumeProperties | TractogramProperties,
    updates: Mapping[str, object],
    allowed: set[str],
    kind: str,
) -> dict[str, object]:
    unknown = sorted(str(key) for key in updates if key not in allowed)
    if unknown:
        raise RenderingError(
            f"Unknown {kind} property name(s): {', '.join(unknown)}.",
            hint=f"Valid properties: {', '.join(sorted(allowed))}.",
        )
    values: dict[str, object] = {
        field.name: getattr(current, field.name) for field in fields(current)
    }
    values.update(updates)
    return values


def update_volume_properties(
    current: VolumeProperties,
    updates: VolumeProperties | Mapping[str, object],
) -> VolumeProperties:
    """Return a new :class:`VolumeProperties` with partial or full updates."""
    if isinstance(updates, VolumeProperties):
        return updates
    if not isinstance(updates, Mapping):
        raise RenderingError(
            "Volume property updates must be a VolumeProperties instance or a mapping of fields."
        )
    allowed = {field.name for field in fields(VolumeProperties)}
    values = _mapping_values(current, updates, allowed, "volume")
    return VolumeProperties(
        visible=cast(bool, values["visible"]),
        colormap=cast(str, values["colormap"]),
        scalar_range=cast(tuple[float, float] | None, values["scalar_range"]),
        opacity=cast(float, values["opacity"]),
        opacity_transfer=cast(str | OpacityPoints, values["opacity_transfer"]),
        interpolation=cast(str, values["interpolation"]),
        shade=cast(bool, values["shade"]),
    )


def update_tractogram_properties(
    current: TractogramProperties,
    updates: TractogramProperties | Mapping[str, object],
) -> TractogramProperties:
    """Return a new :class:`TractogramProperties` with partial or full updates."""
    if isinstance(updates, TractogramProperties):
        return updates
    if not isinstance(updates, Mapping):
        raise RenderingError(
            "Tractogram property updates must be a TractogramProperties instance "
            "or a mapping of fields."
        )
    allowed = {field.name for field in fields(TractogramProperties)}
    values = _mapping_values(current, updates, allowed, "tractogram")
    return TractogramProperties(
        visible=cast(bool, values["visible"]),
        color=cast(tuple[float, float, float] | str, values["color"]),
        line_width=cast(float, values["line_width"]),
        max_streamlines=cast(int | None, values["max_streamlines"]),
    )


__all__ = [
    "DEFAULT_TRACTOGRAM_COLOR",
    "INTERPOLATION_MODES",
    "OPACITY_TRANSFER_PRESETS",
    "OpacityPoint",
    "OpacityPoints",
    "TractogramProperties",
    "VolumeProperties",
    "update_tractogram_properties",
    "update_volume_properties",
]
