"""Validate spatial compatibility between a volume and a tractogram."""

from __future__ import annotations

from neuroview.application.services.spatial_compatibility import (
    AlignmentReport,
    SpatialCompatibilityService,
)
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume


class ValidateAlignmentUseCase:
    """Application entry point for MRI/tractography compatibility checks."""

    def __init__(self, service: SpatialCompatibilityService) -> None:
        self._service = service

    def execute(self, volume: Volume, tractogram: Tractogram) -> AlignmentReport:
        return self._service.evaluate(volume, tractogram)
