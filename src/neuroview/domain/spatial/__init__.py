"""Spatial primitives: affines, coordinate transforms, and references."""

from __future__ import annotations

from neuroview.domain.spatial.reference import SpatialReference, WorldBounds
from neuroview.domain.spatial.transforms import (
    affine_has_shear,
    affine_is_close,
    affine_to_axis_codes,
    affine_world_bounds,
    apply_affine,
    compose_affines,
    direction_matrix,
    invert_affine,
    lps_to_ras,
    max_affine_delta,
    origin_delta,
    ras_to_lps,
    spacing_from_affine,
    validate_affine,
    voxel_corners,
)

__all__ = [
    "SpatialReference",
    "WorldBounds",
    "affine_has_shear",
    "affine_is_close",
    "affine_to_axis_codes",
    "affine_world_bounds",
    "apply_affine",
    "compose_affines",
    "direction_matrix",
    "invert_affine",
    "lps_to_ras",
    "max_affine_delta",
    "origin_delta",
    "ras_to_lps",
    "spacing_from_affine",
    "validate_affine",
    "voxel_corners",
]
