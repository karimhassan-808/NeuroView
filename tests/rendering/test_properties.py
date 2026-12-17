"""Headless tests for rendering property dataclasses (no graphics context)."""

from __future__ import annotations

import math
from collections.abc import Mapping

import pytest

from neuroview.infrastructure.rendering.properties import (
    DEFAULT_TRACTOGRAM_COLOR,
    OPACITY_TRANSFER_PRESETS,
    TractogramProperties,
    VolumeProperties,
    update_tractogram_properties,
    update_volume_properties,
)
from neuroview.shared.exceptions import RenderingError


def test_volume_properties_defaults() -> None:
    properties = VolumeProperties()
    assert properties.visible is True
    assert properties.colormap == "gray"
    assert properties.scalar_range is None
    assert properties.opacity == 1.0
    assert properties.opacity_transfer == "linear"
    assert properties.interpolation == "linear"
    assert properties.shade is False
    assert properties.resolved_opacity_points() == OPACITY_TRANSFER_PRESETS["linear"]


def test_volume_properties_normalize_custom_opacity_points() -> None:
    properties = VolumeProperties(
        colormap="  viridis ",
        scalar_range=[0, 100],  # type: ignore[arg-type]
        opacity=0.5,
        opacity_transfer=[(0.0, 0.0), (0.5, 0.25), (1.0, 1.0)],  # type: ignore[arg-type]
        interpolation=" NEAREST ",
    )
    assert properties.colormap == "viridis"
    assert properties.scalar_range == (0.0, 100.0)
    assert properties.interpolation == "nearest"
    assert properties.resolved_opacity_points() == ((0.0, 0.0), (0.5, 0.25), (1.0, 1.0))


def test_volume_properties_sigmoid_preset() -> None:
    properties = VolumeProperties(opacity_transfer="sigmoid")
    assert properties.resolved_opacity_points() == OPACITY_TRANSFER_PRESETS["sigmoid"]
    assert properties.resolved_opacity_points()[0][1] == 0.0
    assert properties.resolved_opacity_points()[-1][1] == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"visible": 1},
        {"visible": "yes"},
        {"colormap": ""},
        {"colormap": 123},
        {"scalar_range": (1.0, 1.0)},
        {"scalar_range": (10.0, 0.0)},
        {"scalar_range": (0.0, math.nan)},
        {"scalar_range": (0.0,)},
        {"scalar_range": "bright"},
        {"opacity": -0.1},
        {"opacity": 1.1},
        {"opacity": math.inf},
        {"opacity": True},
        {"opacity_transfer": "unknown"},
        {"opacity_transfer": ((0.0, 0.0),)},
        {"opacity_transfer": ((0.5, 0.0), (0.5, 1.0))},
        {"opacity_transfer": ((0.0, 0.0), (1.0, 1.5))},
        {"opacity_transfer": ((-0.1, 0.0), (1.0, 1.0))},
        {"opacity_transfer": ((0.0, 0.0), (1.0, 1.0, 2.0))},
        {"interpolation": "cubic"},
        {"shade": 1},
    ],
)
def test_volume_properties_reject_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(RenderingError):
        VolumeProperties(**kwargs)  # type: ignore[arg-type]


def test_tractogram_properties_defaults_and_normalization() -> None:
    default = TractogramProperties()
    assert default.visible is True
    assert default.color == DEFAULT_TRACTOGRAM_COLOR
    assert default.line_width == 1.5
    assert default.max_streamlines is None

    custom = TractogramProperties(
        visible=False,
        color=[0.1, 0.2, 0.3],  # type: ignore[arg-type]
        line_width=2.5,
        max_streamlines=100,
    )
    assert custom.visible is False
    assert custom.color == (0.1, 0.2, 0.3)
    assert custom.line_width == 2.5
    assert custom.max_streamlines == 100

    named = TractogramProperties(color="  #ff8800 ", line_width=1)
    assert named.color == "#ff8800"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"visible": 1},
        {"color": ""},
        {"color": "   "},
        {"color": (1.2, 0.0, 0.0)},
        {"color": (-0.1, 0.0, 0.0)},
        {"color": (0.0, 0.0)},
        {"color": (0.0, 0.0, math.nan)},
        {"color": 5},
        {"line_width": 0.0},
        {"line_width": -1.0},
        {"line_width": math.inf},
        {"line_width": True},
        {"max_streamlines": 0},
        {"max_streamlines": -5},
        {"max_streamlines": True},
        {"max_streamlines": 1.5},
    ],
)
def test_tractogram_properties_reject_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(RenderingError):
        TractogramProperties(**kwargs)  # type: ignore[arg-type]


def test_update_volume_properties_partial_mapping_preserves_other_fields() -> None:
    current = VolumeProperties(colormap="viridis", opacity=0.6, scalar_range=(0.0, 5.0))
    updated = update_volume_properties(
        current,
        {"opacity": 0.25, "interpolation": "nearest", "visible": False},
    )
    assert updated.opacity == 0.25
    assert updated.interpolation == "nearest"
    assert updated.visible is False
    assert updated.colormap == "viridis"
    assert updated.scalar_range == (0.0, 5.0)
    assert current.opacity == 0.6


def test_update_tractogram_properties_partial_mapping_preserves_other_fields() -> None:
    current = TractogramProperties(color=(0.1, 0.2, 0.3), line_width=2.0)
    updated = update_tractogram_properties(
        current,
        {"line_width": 4.0, "max_streamlines": 50},
    )
    assert updated.line_width == 4.0
    assert updated.max_streamlines == 50
    assert updated.color == (0.1, 0.2, 0.3)
    assert updated.visible is True
    assert current.line_width == 2.0


def test_update_properties_full_object_returns_it() -> None:
    replacement = VolumeProperties(colormap="hot")
    assert update_volume_properties(VolumeProperties(), replacement) is replacement
    tract_replacement = TractogramProperties(color="#123456")
    assert update_tractogram_properties(TractogramProperties(), tract_replacement) is (
        tract_replacement
    )


def test_update_properties_reject_unknown_or_invalid_updates() -> None:
    with pytest.raises(RenderingError, match="Unknown volume property"):
        update_volume_properties(VolumeProperties(), {"brightness": 2.0})
    with pytest.raises(RenderingError, match="Unknown tractogram property"):
        update_tractogram_properties(TractogramProperties(), {"size": 2.0})
    with pytest.raises(RenderingError):
        update_volume_properties(VolumeProperties(), {"opacity": 5.0})
    with pytest.raises(RenderingError):
        update_tractogram_properties(TractogramProperties(), {"line_width": 0.0})
    with pytest.raises(RenderingError, match="mapping"):
        update_volume_properties(VolumeProperties(), 123)  # type: ignore[arg-type]
    with pytest.raises(RenderingError, match="mapping"):
        update_tractogram_properties(TractogramProperties(), None)  # type: ignore[arg-type]


def test_updates_do_not_mutate_input_mapping() -> None:
    updates: Mapping[str, object] = {"opacity": 0.4}
    update_volume_properties(VolumeProperties(), updates)
    assert dict(updates) == {"opacity": 0.4}
