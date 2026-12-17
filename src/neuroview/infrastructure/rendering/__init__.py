"""Rendering infrastructure (Release 0.2).

The rendering package is the only part of NeuroView that imports PyVista/VTK.
It converts domain entities to VTK datasets and coordinates one-actor-per-
dataset volume and tractogram renderers through :class:`SceneManager`.
"""

from __future__ import annotations

from neuroview.infrastructure.rendering.camera import VIEW_PRESETS, CameraState
from neuroview.infrastructure.rendering.conversion import (
    SCALAR_ARRAY_NAME,
    GeometryReport,
    TractogramConversion,
    VolumeConversion,
    convert_tractogram,
    convert_volume,
    tractogram_to_polydata,
    volume_geometry,
    volume_to_image_data,
)
from neuroview.infrastructure.rendering.properties import (
    DEFAULT_TRACTOGRAM_COLOR,
    INTERPOLATION_MODES,
    OPACITY_TRANSFER_PRESETS,
    TractogramProperties,
    VolumeProperties,
    update_tractogram_properties,
    update_volume_properties,
)
from neuroview.infrastructure.rendering.scene_manager import SceneManager
from neuroview.infrastructure.rendering.tract_renderer import TractRenderer
from neuroview.infrastructure.rendering.volume_renderer import VolumeRenderer

__all__ = [
    "DEFAULT_TRACTOGRAM_COLOR",
    "INTERPOLATION_MODES",
    "OPACITY_TRANSFER_PRESETS",
    "SCALAR_ARRAY_NAME",
    "VIEW_PRESETS",
    "CameraState",
    "GeometryReport",
    "SceneManager",
    "TractRenderer",
    "TractogramConversion",
    "TractogramProperties",
    "VolumeConversion",
    "VolumeProperties",
    "VolumeRenderer",
    "convert_tractogram",
    "convert_volume",
    "tractogram_to_polydata",
    "update_tractogram_properties",
    "update_volume_properties",
    "volume_geometry",
    "volume_to_image_data",
]
