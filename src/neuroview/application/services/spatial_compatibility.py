"""Spatial compatibility validation for MRI/tractography overlays.

The validator is intentionally conservative.  It never resamples or rewrites
data; it reports whether the TRK header's reference geometry is compatible
with the volume affine and explains any discrepancy in user-facing terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.domain.spatial.transforms import (
    affine_is_close,
    max_affine_delta,
    origin_delta,
)
from neuroview.shared.config import DEFAULT_AFFINE_ATOL_MM, DEFAULT_AFFINE_RTOL


class AlignmentVerdict(str, Enum):
    """Overall result of a spatial compatibility check."""

    COMPATIBLE = "compatible"
    WARNING = "warning"
    INCOMPATIBLE = "incompatible"
    INDETERMINATE = "indeterminate"


class IssueSeverity(str, Enum):
    """Severity of one compatibility finding."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class AlignmentIssue:
    """One human-readable finding from the compatibility check."""

    severity: IssueSeverity
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity.value,
            "code": self.code,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class AlignmentReport:
    """Result of comparing a tractogram reference with a volume."""

    verdict: AlignmentVerdict
    issues: tuple[AlignmentIssue, ...]
    volume_name: str
    tractogram_name: str
    affine_max_delta_mm: float | None = None
    origin_delta_mm: float | None = None
    fraction_outside_fov: float | None = None
    sampled_points: int = 0

    @property
    def is_overlay_safe(self) -> bool:
        """Whether an overlay can be shown without spatial reinterpretation.

        A warning is still safe to display, but the user must see the warning.
        Indeterminate and incompatible results block automatic overlays.
        """
        return self.verdict in (AlignmentVerdict.COMPATIBLE, AlignmentVerdict.WARNING)

    @property
    def summary(self) -> str:
        if self.verdict is AlignmentVerdict.COMPATIBLE:
            return "Spatial reference matches; the overlay is spatially valid."
        if self.verdict is AlignmentVerdict.WARNING:
            return (
                "Spatial reference is usable, but warnings were reported. "
                "Review them before interpreting the overlay."
            )
        if self.verdict is AlignmentVerdict.INCOMPATIBLE:
            return (
                "Spatial references are incompatible. The overlay is disabled to avoid "
                "showing incorrect anatomy."
            )
        return (
            "Alignment cannot be verified because reference geometry is missing. "
            "The overlay requires explicit user confirmation."
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "is_overlay_safe": self.is_overlay_safe,
            "summary": self.summary,
            "volume": self.volume_name,
            "tractogram": self.tractogram_name,
            "affine_max_delta_mm": self.affine_max_delta_mm,
            "origin_delta_mm": self.origin_delta_mm,
            "fraction_outside_fov": self.fraction_outside_fov,
            "sampled_points": self.sampled_points,
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True, slots=True)
class CompatibilityTolerances:
    """Thresholds used by :class:`SpatialCompatibilityService`."""

    affine_atol_mm: float = DEFAULT_AFFINE_ATOL_MM
    affine_rtol: float = DEFAULT_AFFINE_RTOL
    outside_fov_warning_fraction: float = 0.5
    max_fov_sample_points: int = 100_000

    def __post_init__(self) -> None:
        if self.affine_atol_mm < 0 or self.affine_rtol < 0:
            raise ValueError("Affine tolerances must be non-negative.")
        if not 0.0 <= self.outside_fov_warning_fraction <= 1.0:
            raise ValueError("outside_fov_warning_fraction must be in [0, 1].")
        if self.max_fov_sample_points < 1:
            raise ValueError("max_fov_sample_points must be at least 1.")


class SpatialCompatibilityService:
    """Compare a tractogram's reference geometry with a volume."""

    def __init__(self, tolerances: CompatibilityTolerances | None = None) -> None:
        self._tolerances = tolerances or CompatibilityTolerances()

    @property
    def tolerances(self) -> CompatibilityTolerances:
        return self._tolerances

    def evaluate(self, volume: Volume, tractogram: Tractogram) -> AlignmentReport:
        issues: list[AlignmentIssue] = []
        affine_delta: float | None = None
        origin_offset: float | None = None
        fraction_outside: float | None = None
        sampled = 0
        indeterminate = False
        has_error = False
        has_warning = False

        reference = tractogram.reference
        if reference is None:
            indeterminate = True
            has_warning = True
            issues.append(
                AlignmentIssue(
                    IssueSeverity.WARNING,
                    "missing_reference",
                    (
                        "The tractogram does not contain a usable voxel-to-RAS reference "
                        f"transform, so alignment with '{volume.name}' cannot be verified."
                    ),
                )
            )
        else:
            volume_affine = volume.reference.affine
            tract_affine = reference.affine
            affine_delta = max_affine_delta(volume_affine, tract_affine)
            origin_offset = origin_delta(volume_affine, tract_affine)

            shape_match = volume.reference.shape_matches(reference)
            if shape_match is False:
                has_warning = True
                issues.append(
                    AlignmentIssue(
                        IssueSeverity.WARNING,
                        "reference_dimensions_mismatch",
                        (
                            f"The tractogram declares a reference grid of {reference.shape}, "
                            f"while the volume is {volume.reference.shape}. The affines are "
                            "the authoritative alignment check; this is a header consistency "
                            "warning."
                        ),
                    )
                )

            if not affine_is_close(
                volume_affine,
                tract_affine,
                atol=self._tolerances.affine_atol_mm,
                rtol=self._tolerances.affine_rtol,
            ):
                has_error = True
                issues.append(
                    AlignmentIssue(
                        IssueSeverity.ERROR,
                        "affine_mismatch",
                        (
                            "The tractogram reference affine does not match the volume affine. "
                            f"Origin offset: {origin_offset:.3f} mm; largest element "
                            f"difference: {affine_delta:.3f} mm. Overlaying these datasets "
                            "without explicit resampling would be spatially incorrect."
                        ),
                    )
                )
            else:
                issues.append(
                    AlignmentIssue(
                        IssueSeverity.INFO,
                        "affine_match",
                        (
                            "The tractogram reference affine matches the volume affine within "
                            f"{self._tolerances.affine_atol_mm:g} mm."
                        ),
                    )
                )
                if tractogram.count == 0:
                    has_warning = True
                    issues.append(
                        AlignmentIssue(
                            IssueSeverity.WARNING,
                            "empty_tractogram",
                            "The tractogram contains no streamlines.",
                        )
                    )
                else:
                    fraction_outside, sampled = self._fraction_outside_fov(volume, tractogram)
                    if (
                        fraction_outside is not None
                        and fraction_outside > self._tolerances.outside_fov_warning_fraction
                    ):
                        has_warning = True
                        issues.append(
                            AlignmentIssue(
                                IssueSeverity.WARNING,
                                "streamlines_outside_fov",
                                (
                                    f"{fraction_outside * 100.0:.1f}% of {sampled} sampled "
                                    "streamline points fall outside the volume field of view. "
                                    "The affine matches, but the datasets may not belong "
                                    "together."
                                ),
                            )
                        )

        if has_error:
            verdict = AlignmentVerdict.INCOMPATIBLE
        elif indeterminate:
            verdict = AlignmentVerdict.INDETERMINATE
        elif has_warning:
            verdict = AlignmentVerdict.WARNING
        else:
            verdict = AlignmentVerdict.COMPATIBLE

        return AlignmentReport(
            verdict=verdict,
            issues=tuple(issues),
            volume_name=volume.name,
            tractogram_name=tractogram.name,
            affine_max_delta_mm=affine_delta,
            origin_delta_mm=origin_offset,
            fraction_outside_fov=fraction_outside,
            sampled_points=sampled,
        )

    def _fraction_outside_fov(
        self, volume: Volume, tractogram: Tractogram
    ) -> tuple[float | None, int]:
        points = tractogram.streamlines.points
        total = len(points)
        if total == 0:
            return (None, 0)

        if total > self._tolerances.max_fov_sample_points:
            indices = np.linspace(
                0,
                total - 1,
                num=self._tolerances.max_fov_sample_points,
                dtype=np.int64,
            )
            sampled_points = points[indices]
        else:
            sampled_points = points

        voxel = volume.reference.world_to_voxel(sampled_points)
        lower = -0.5
        upper = np.asarray(volume.shape, dtype=np.float64) - 0.5
        inside = np.all((voxel >= lower) & (voxel <= upper), axis=1)
        fraction = float(1.0 - np.count_nonzero(inside) / len(voxel))
        return (fraction, int(len(voxel)))
