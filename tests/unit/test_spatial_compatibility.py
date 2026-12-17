"""Spatial compatibility validation for overlays."""

from __future__ import annotations

import numpy as np
import pytest

from neuroview.application.services import (
    AlignmentVerdict,
    CompatibilityTolerances,
    IssueSeverity,
    SpatialCompatibilityService,
)
from neuroview.application.use_cases import ValidateAlignmentUseCase
from neuroview.domain.entities.streamlines import Streamlines
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.domain.spatial.transforms import apply_affine

SHAPE = (4, 5, 6)
AFFINE = np.array(
    [
        [2.0, 0.0, 0.0, -10.0],
        [0.0, 2.0, 0.0, -20.0],
        [0.0, 0.0, 2.0, -30.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def synthetic_volume() -> Volume:
    data = np.arange(np.prod(SHAPE), dtype=np.int16).reshape(SHAPE)
    return Volume(data=data, reference=SpatialReference(AFFINE, SHAPE), name="volume.nii.gz")


def synthetic_tractogram(*, reference: SpatialReference | None = None) -> Tractogram:
    voxel_lines = [
        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]),
        np.array([[3.0, 4.0, 5.0], [2.0, 3.0, 4.0]]),
    ]
    world = [apply_affine(AFFINE, line) for line in voxel_lines]
    return Tractogram(
        streamlines=Streamlines.from_list(world),
        reference=reference if reference is not None else SpatialReference(AFFINE, SHAPE),
        name="tract.trk",
    )


def make_tractogram(
    *,
    reference: SpatialReference | None,
    points: np.ndarray | None = None,
    name: str = "test.trk",
) -> Tractogram:
    if points is None:
        points = apply_affine(AFFINE, np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
    return Tractogram(
        streamlines=Streamlines.from_list([points]),
        reference=reference,
        name=name,
    )


def test_compatible_overlay() -> None:
    volume = synthetic_volume()
    tractogram = synthetic_tractogram()
    report = SpatialCompatibilityService().evaluate(volume, tractogram)
    assert report.verdict is AlignmentVerdict.COMPATIBLE
    assert report.is_overlay_safe
    assert report.affine_max_delta_mm == 0.0
    assert report.origin_delta_mm == 0.0
    assert report.fraction_outside_fov == 0.0
    assert any(issue.code == "affine_match" for issue in report.issues)


def test_translated_reference_is_incompatible() -> None:
    volume = synthetic_volume()
    shifted = AFFINE.copy()
    shifted[0, 3] += 5.0
    tractogram = make_tractogram(reference=SpatialReference(shifted, SHAPE))
    report = SpatialCompatibilityService().evaluate(volume, tractogram)
    assert report.verdict is AlignmentVerdict.INCOMPATIBLE
    assert not report.is_overlay_safe
    assert report.origin_delta_mm == pytest.approx(5.0)
    issue = next(issue for issue in report.issues if issue.code == "affine_mismatch")
    assert issue.severity is IssueSeverity.ERROR


def test_rotated_reference_is_incompatible() -> None:
    volume = synthetic_volume()
    rotated = AFFINE.copy()
    rotated[:3, :3] = np.array([[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    tractogram = make_tractogram(reference=SpatialReference(rotated, SHAPE))
    report = SpatialCompatibilityService().evaluate(volume, tractogram)
    assert report.verdict is AlignmentVerdict.INCOMPATIBLE


def test_missing_reference_is_indeterminate() -> None:
    report = SpatialCompatibilityService().evaluate(
        synthetic_volume(), make_tractogram(reference=None)
    )
    assert report.verdict is AlignmentVerdict.INDETERMINATE
    assert not report.is_overlay_safe
    assert any(issue.code == "missing_reference" for issue in report.issues)


def test_shape_mismatch_is_a_warning_not_an_error() -> None:
    volume = synthetic_volume()
    tractogram = synthetic_tractogram(reference=SpatialReference(AFFINE, (5, 5, 6)))
    report = SpatialCompatibilityService().evaluate(volume, tractogram)
    assert report.verdict is AlignmentVerdict.WARNING
    assert report.is_overlay_safe
    assert any(issue.code == "reference_dimensions_mismatch" for issue in report.issues)


def test_streamlines_outside_field_of_view_warn() -> None:
    volume = synthetic_volume()
    far_points = np.array([[500.0, 500.0, 500.0], [501.0, 501.0, 501.0]])
    tractogram = make_tractogram(reference=SpatialReference(AFFINE, SHAPE), points=far_points)
    report = SpatialCompatibilityService().evaluate(volume, tractogram)
    assert report.verdict is AlignmentVerdict.WARNING
    assert report.fraction_outside_fov == pytest.approx(1.0)
    assert any(issue.code == "streamlines_outside_fov" for issue in report.issues)


def test_empty_tractogram_warns() -> None:
    tractogram = Tractogram(
        streamlines=Streamlines.empty(),
        reference=SpatialReference(AFFINE, SHAPE),
    )
    report = SpatialCompatibilityService().evaluate(synthetic_volume(), tractogram)
    assert report.verdict is AlignmentVerdict.WARNING
    assert any(issue.code == "empty_tractogram" for issue in report.issues)


def test_small_offset_within_tolerance_is_compatible() -> None:
    shifted = AFFINE.copy()
    shifted[0, 3] += 5e-4
    tractogram = make_tractogram(reference=SpatialReference(shifted, SHAPE))
    report = SpatialCompatibilityService().evaluate(synthetic_volume(), tractogram)
    assert report.verdict is AlignmentVerdict.COMPATIBLE


def test_custom_tolerance_rejects_small_offset() -> None:
    shifted = AFFINE.copy()
    shifted[0, 3] += 5e-4
    tractogram = make_tractogram(reference=SpatialReference(shifted, SHAPE))
    service = SpatialCompatibilityService(CompatibilityTolerances(affine_atol_mm=1e-6))
    report = service.evaluate(synthetic_volume(), tractogram)
    assert report.verdict is AlignmentVerdict.INCOMPATIBLE


def test_report_is_json_friendly_and_use_case_wraps_service() -> None:
    report = ValidateAlignmentUseCase(SpatialCompatibilityService()).execute(
        synthetic_volume(), synthetic_tractogram()
    )
    payload = report.to_dict()
    assert payload["verdict"] == "compatible"
    assert isinstance(payload["issues"], list)
    assert "summary" in payload


def test_fov_sampling_is_bounded() -> None:
    volume = synthetic_volume()
    many_points = np.zeros((1000, 3), dtype=np.float32)
    tractogram = make_tractogram(reference=SpatialReference(AFFINE, SHAPE), points=many_points)
    service = SpatialCompatibilityService(CompatibilityTolerances(max_fov_sample_points=50))
    report = service.evaluate(volume, tractogram)
    assert report.sampled_points == 50
