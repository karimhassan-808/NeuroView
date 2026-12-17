"""Single-actor streamline renderer built on PyVista/VTK."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import pyvista as pv

from neuroview.domain.entities.tractogram import Tractogram
from neuroview.infrastructure.rendering.conversion import (
    GeometryReport,
    TractogramConversion,
    convert_tractogram,
)
from neuroview.infrastructure.rendering.properties import (
    TractogramProperties,
    update_tractogram_properties,
)
from neuroview.shared.exceptions import RenderingError

logger = logging.getLogger(__name__)


class TractRenderer:
    """Render one :class:`Tractogram` as a single polydata actor.

    All streamlines for the tractogram are packed into one ``vtkPolyData`` and
    one actor.  Color, line width, visibility, and subsampling updates reuse
    the same actor; changing the streamline cap replaces only that actor's
    mapper input.
    """

    def __init__(self, plotter: pv.Plotter) -> None:
        self._plotter = plotter
        self._actor: pv.Actor | None = None
        self._tractogram: Tractogram | None = None
        self._conversion: TractogramConversion | None = None
        self._properties = TractogramProperties()
        self._actor_name: str | None = None

    @property
    def actor(self) -> pv.Actor | None:
        """The owned PyVista actor, or ``None`` after cleanup."""
        return self._actor

    @property
    def dataset(self) -> pv.PolyData | None:
        """The converted streamline polydata, or ``None`` after cleanup."""
        return None if self._conversion is None else self._conversion.polydata

    @property
    def tractogram(self) -> Tractogram | None:
        """The source domain tractogram."""
        return self._tractogram

    @property
    def conversion(self) -> TractogramConversion | None:
        """The conversion result including the geometry report."""
        return self._conversion

    @property
    def report(self) -> GeometryReport | None:
        """What was actually displayed, including skipped streamlines."""
        return None if self._conversion is None else self._conversion.report

    @property
    def properties(self) -> TractogramProperties:
        """Current display properties."""
        return self._properties

    @property
    def warnings(self) -> tuple[str, ...]:
        """Display warnings produced during conversion or subsampling."""
        report = self.report
        return () if report is None else report.warnings

    @property
    def is_added(self) -> bool:
        """Whether an actor is currently attached to the plotter."""
        return self._actor is not None

    @property
    def bounds(self) -> tuple[float, float, float, float, float, float] | None:
        """World-space bounds of the displayed lines, or ``None`` if empty."""
        conversion = self._conversion
        if conversion is None or not conversion.report.has_geometry:
            return None
        return tuple(float(value) for value in conversion.polydata.bounds)  # type: ignore[return-value]

    def add(
        self,
        tractogram: Tractogram,
        properties: TractogramProperties | Mapping[str, object] | None = None,
        *,
        actor_name: str | None = None,
    ) -> TractogramProperties:
        """Convert ``tractogram`` and add its single actor to the plotter."""
        if self._actor is not None:
            raise RenderingError(
                "TractRenderer already contains a tractogram; remove it before adding another."
            )
        if not isinstance(tractogram, Tractogram):
            raise RenderingError("TractRenderer.add requires a Tractogram instance.")
        resolved_properties = (
            TractogramProperties()
            if properties is None
            else update_tractogram_properties(TractogramProperties(), properties)
        )
        conversion = convert_tractogram(
            tractogram,
            max_streamlines=resolved_properties.max_streamlines,
        )
        self._validate_color(resolved_properties)

        actor: pv.Actor | None = None
        try:
            mapper = pv.DataSetMapper(conversion.polydata)
            actor = pv.Actor(mapper=mapper)
            actor.prop.color = resolved_properties.color
            actor.prop.line_width = resolved_properties.line_width
            actor.SetVisibility(resolved_properties.visible)
            self._plotter.add_actor(
                actor,
                render=False,
                reset_camera=False,
                name=actor_name,
            )
        except Exception as exc:
            if actor is not None:
                self._detach_actor(actor)
            raise RenderingError(
                f"Could not create a streamline actor for '{tractogram.name}'.",
                hint="The streamline geometry or display properties may be unsupported.",
            ) from exc

        self._actor = actor
        self._tractogram = tractogram
        self._conversion = conversion
        self._properties = resolved_properties
        self._actor_name = actor_name
        return resolved_properties

    def _require_actor(self) -> pv.Actor:
        if self._actor is None:
            raise RenderingError("TractRenderer has no tractogram; call add() first.")
        return self._actor

    @staticmethod
    def _validate_color(properties: TractogramProperties) -> None:
        try:
            pv.Color(properties.color)
        except Exception as exc:
            raise RenderingError(
                f"Unknown or invalid tractogram color {properties.color!r}.",
                hint="Use an RGB tuple in [0, 1] or a color name/hex string understood by PyVista.",
            ) from exc

    def update_properties(
        self,
        properties: TractogramProperties | Mapping[str, object],
    ) -> TractogramProperties:
        """Apply full or partial property updates to the existing actor."""
        actor = self._require_actor()
        tractogram = self._tractogram
        conversion = self._conversion
        if tractogram is None or conversion is None:  # pragma: no cover - set together
            raise RenderingError("TractRenderer is missing its tractogram or converted geometry.")
        new_properties = update_tractogram_properties(self._properties, properties)
        old_properties = self._properties

        if old_properties.color != new_properties.color:
            self._validate_color(new_properties)

        new_conversion: TractogramConversion | None = None
        if old_properties.max_streamlines != new_properties.max_streamlines:
            new_conversion = convert_tractogram(
                tractogram,
                max_streamlines=new_properties.max_streamlines,
            )

        try:
            if new_conversion is not None:
                actor.mapper.dataset = new_conversion.polydata
            if old_properties.color != new_properties.color:
                actor.prop.color = new_properties.color
            if old_properties.line_width != new_properties.line_width:
                actor.prop.line_width = new_properties.line_width
            if old_properties.visible != new_properties.visible:
                actor.SetVisibility(new_properties.visible)
        except Exception as exc:
            raise RenderingError(
                "Could not update tractogram rendering properties.",
                hint="Review the color, line width, and streamline subsampling values.",
            ) from exc

        if new_conversion is not None:
            self._conversion = new_conversion
        self._properties = new_properties
        return new_properties

    def set_visibility(self, visible: bool) -> None:
        """Show or hide the streamline actor without rebuilding it."""
        actor = self._require_actor()
        if not isinstance(visible, bool):
            raise RenderingError("Tractogram visibility must be a boolean.")
        actor.SetVisibility(visible)
        self._properties = update_tractogram_properties(self._properties, {"visible": visible})

    def _detach_actor(self, actor: pv.Actor) -> None:
        try:
            self._plotter.remove_actor(actor, render=False)
        except Exception:  # pragma: no cover - defensive cleanup boundary
            logger.debug("Could not remove streamline actor from plotter.", exc_info=True)
        try:
            actor.mapper.dataset = None
        except Exception:  # pragma: no cover - defensive cleanup boundary
            logger.debug("Could not release streamline mapper input.", exc_info=True)

    def cleanup(self) -> None:
        """Remove the actor and release the polydata and numpy buffer references."""
        actor = self._actor
        if actor is not None:
            self._detach_actor(actor)
        self._actor = None
        self._tractogram = None
        self._conversion = None
        self._properties = TractogramProperties()
        self._actor_name = None

    def remove(self) -> None:
        """Alias for :meth:`cleanup`."""
        self.cleanup()


__all__ = ["TractRenderer"]
