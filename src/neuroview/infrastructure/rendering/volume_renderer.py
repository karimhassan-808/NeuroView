"""True 3D volume renderer built on PyVista/VTK.

A :class:`VolumeRenderer` owns exactly one volume actor.  Property updates
mutate the existing mapper/property objects and never rebuild the actor or the
rest of the scene.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import cast

import pyvista as pv
import vtk

from neuroview.domain.entities.volume import Volume
from neuroview.infrastructure.rendering.conversion import (
    SCALAR_ARRAY_NAME,
    VolumeConversion,
    convert_volume,
)
from neuroview.infrastructure.rendering.properties import (
    VolumeProperties,
    update_volume_properties,
)
from neuroview.shared.exceptions import RenderingError

logger = logging.getLogger(__name__)


def _make_lookup_table(colormap: str, scalar_range: tuple[float, float]) -> pv.LookupTable:
    try:
        return pv.LookupTable(cmap=colormap, n_values=256, scalar_range=scalar_range)
    except Exception as exc:
        raise RenderingError(
            f"Unknown or invalid volume colormap {colormap!r}.",
            hint="Use a colormap name supported by PyVista/Matplotlib, such as 'gray', 'viridis', or 'hot'.",
        ) from exc


def _make_opacity_function(
    properties: VolumeProperties,
    scalar_range: tuple[float, float],
) -> vtk.vtkPiecewiseFunction:
    low, high = scalar_range
    span = high - low
    function = vtk.vtkPiecewiseFunction()
    for fraction, alpha in properties.resolved_opacity_points():
        function.AddPoint(low + fraction * span, alpha * properties.opacity)
    return function


class VolumeRenderer:
    """Render one :class:`Volume` as a ray-cast scalar volume."""

    def __init__(self, plotter: pv.Plotter) -> None:
        self._plotter = plotter
        self._actor: pv.Volume | None = None
        self._volume: Volume | None = None
        self._conversion: VolumeConversion | None = None
        self._properties = VolumeProperties()
        self._resolved_scalar_range: tuple[float, float] | None = None
        self._actor_name: str | None = None

    @property
    def actor(self) -> pv.Volume | None:
        """The owned PyVista volume actor, or ``None`` after cleanup."""
        return self._actor

    @property
    def dataset(self) -> pv.ImageData | None:
        """The converted VTK image data, or ``None`` after cleanup."""
        return None if self._conversion is None else self._conversion.image

    @property
    def volume(self) -> Volume | None:
        """The source domain volume."""
        return self._volume

    @property
    def conversion(self) -> VolumeConversion | None:
        """The conversion result including scalar range and warnings."""
        return self._conversion

    @property
    def properties(self) -> VolumeProperties:
        """Current display properties."""
        return self._properties

    @property
    def warnings(self) -> tuple[str, ...]:
        """Warnings produced while converting the volume for display."""
        return () if self._conversion is None else self._conversion.warnings

    @property
    def is_added(self) -> bool:
        """Whether an actor is currently attached to the plotter."""
        return self._actor is not None

    @property
    def bounds(self) -> tuple[float, float, float, float, float, float] | None:
        """World-space actor bounds, or ``None`` if no actor is attached."""
        if self._actor is None:
            return None
        return tuple(float(value) for value in self._actor.bounds)  # type: ignore[return-value]

    def add(
        self,
        volume: Volume,
        properties: VolumeProperties | Mapping[str, object] | None = None,
        *,
        actor_name: str | None = None,
    ) -> VolumeProperties:
        """Convert ``volume`` and add its actor to the plotter."""
        if self._actor is not None:
            raise RenderingError(
                "VolumeRenderer already contains a volume; remove it before adding another."
            )
        if not isinstance(volume, Volume):
            raise RenderingError("VolumeRenderer.add requires a Volume instance.")
        resolved_properties = (
            VolumeProperties()
            if properties is None
            else update_volume_properties(VolumeProperties(), properties)
        )
        conversion = convert_volume(volume)
        resolved_range = resolved_properties.scalar_range or conversion.scalar_range

        # Build the transfer functions first so invalid properties fail before
        # an actor is attached to the scene.
        lookup_table = _make_lookup_table(resolved_properties.colormap, resolved_range)
        opacity_function = _make_opacity_function(resolved_properties, resolved_range)

        actor: pv.Volume | None = None
        try:
            actor = cast(
                pv.Volume,
                self._plotter.add_volume(
                    conversion.image,
                    scalars=SCALAR_ARRAY_NAME,
                    cmap="gray",
                    clim=resolved_range,
                    opacity="linear",
                    mapper="smart",
                    shade=False,
                    show_scalar_bar=False,
                    render=False,
                    reset_camera=False,
                    name=actor_name,
                ),
            )
            actor.mapper.scalar_range = resolved_range
            actor.mapper.lookup_table = lookup_table
            actor.prop.apply_lookup_table(lookup_table)
            actor.prop.SetScalarOpacity(opacity_function)
            actor.prop.interpolation_type = resolved_properties.interpolation
            actor.prop.shade = resolved_properties.shade
            actor.SetVisibility(resolved_properties.visible)
        except Exception as exc:
            if actor is not None:
                self._detach_actor(actor)
            raise RenderingError(
                f"Could not create a volume actor for '{volume.name}'.",
                hint="The volume scalar data or rendering properties may be unsupported.",
            ) from exc

        self._actor = actor
        self._volume = volume
        self._conversion = conversion
        self._properties = resolved_properties
        self._resolved_scalar_range = resolved_range
        self._actor_name = actor_name
        return resolved_properties

    def _require_actor(self) -> pv.Volume:
        if self._actor is None:
            raise RenderingError("VolumeRenderer has no volume; call add() first.")
        return self._actor

    def update_properties(
        self,
        properties: VolumeProperties | Mapping[str, object],
    ) -> VolumeProperties:
        """Apply full or partial property updates to the existing actor."""
        actor = self._require_actor()
        conversion = self._conversion
        if conversion is None:  # pragma: no cover - actor and conversion are set together
            raise RenderingError("VolumeRenderer is missing its converted image data.")
        new_properties = update_volume_properties(self._properties, properties)
        old_properties = self._properties
        resolved_range = new_properties.scalar_range or conversion.scalar_range
        range_changed = resolved_range != self._resolved_scalar_range

        lookup_table: pv.LookupTable | None = None
        if old_properties.colormap != new_properties.colormap or range_changed:
            lookup_table = _make_lookup_table(new_properties.colormap, resolved_range)
        opacity_function: vtk.vtkPiecewiseFunction | None = None
        if (
            old_properties.opacity != new_properties.opacity
            or old_properties.opacity_transfer != new_properties.opacity_transfer
            or range_changed
        ):
            opacity_function = _make_opacity_function(new_properties, resolved_range)

        try:
            if range_changed:
                actor.mapper.scalar_range = resolved_range
            if lookup_table is not None:
                actor.mapper.lookup_table = lookup_table
                actor.prop.apply_lookup_table(lookup_table)
            if opacity_function is not None:
                actor.prop.SetScalarOpacity(opacity_function)
            if old_properties.interpolation != new_properties.interpolation:
                actor.prop.interpolation_type = new_properties.interpolation
            if old_properties.shade != new_properties.shade:
                actor.prop.shade = new_properties.shade
            if old_properties.visible != new_properties.visible:
                actor.SetVisibility(new_properties.visible)
        except Exception as exc:
            raise RenderingError(
                "Could not update volume rendering properties.",
                hint="Review the colormap, scalar range, opacity, and interpolation values.",
            ) from exc

        self._properties = new_properties
        self._resolved_scalar_range = resolved_range
        return new_properties

    def set_visibility(self, visible: bool) -> None:
        """Show or hide the volume actor without rebuilding it."""
        actor = self._require_actor()
        if not isinstance(visible, bool):
            raise RenderingError("Volume visibility must be a boolean.")
        actor.SetVisibility(visible)
        self._properties = update_volume_properties(self._properties, {"visible": visible})

    def _detach_actor(self, actor: pv.Volume) -> None:
        try:
            self._plotter.remove_actor(actor, render=False)
        except Exception:  # pragma: no cover - defensive cleanup boundary
            logger.debug("Could not remove volume actor from plotter.", exc_info=True)
        try:
            actor.mapper.RemoveAllInputs()
        except Exception:  # pragma: no cover - defensive cleanup boundary
            logger.debug("Could not release volume mapper input.", exc_info=True)

    def cleanup(self) -> None:
        """Remove the actor and release the converted image and scalar buffers."""
        actor = self._actor
        if actor is not None:
            self._detach_actor(actor)
        self._actor = None
        self._volume = None
        self._conversion = None
        self._resolved_scalar_range = None
        self._properties = VolumeProperties()
        self._actor_name = None

    def remove(self) -> None:
        """Alias for :meth:`cleanup`."""
        self.cleanup()


__all__ = ["VolumeRenderer"]
