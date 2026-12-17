"""Tractogram entity composition."""

from __future__ import annotations

import numpy as np

from neuroview.domain.entities.streamlines import Streamlines
from neuroview.domain.entities.tractogram import Tractogram, TractogramMetadata
from neuroview.domain.spatial.reference import SpatialReference


def test_tractogram_defaults_and_counts() -> None:
    streamlines = Streamlines.from_list([np.zeros((2, 3), dtype=np.float32)])
    tractogram = Tractogram(streamlines=streamlines, name="   ")
    assert tractogram.name == "tractogram"
    assert tractogram.count == 1
    assert tractogram.total_points == 2
    assert tractogram.has_reference is False
    assert tractogram.reference_affine is None


def test_tractogram_with_reference() -> None:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    reference = SpatialReference(affine, (4, 5, 6))
    streamlines = Streamlines.from_list([np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])])
    tractogram = Tractogram(streamlines=streamlines, reference=reference, name="bundle.trk")
    assert tractogram.has_reference
    np.testing.assert_allclose(tractogram.reference_affine, affine)
    assert tractogram.world_bounds is not None
    np.testing.assert_allclose(tractogram.lengths(), [np.sqrt(14.0)])


def test_tractogram_metadata_is_serializable() -> None:
    metadata = TractogramMetadata(
        format="TRK",
        dimensions=(4, 5, 6),
        voxel_sizes=(2.0, 2.0, 2.0),
        declared_streamline_count=2,
        extra={"software": "synthetic"},
    )
    payload = metadata.to_dict()
    assert payload["dimensions"] == [4, 5, 6]
    assert payload["extra"] == {"software": "synthetic"}
