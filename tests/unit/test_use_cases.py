"""Load/close use cases with injected reader ports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuroview.application.session import DatasetStatus, SessionManager
from neuroview.application.use_cases import (
    CloseDatasetUseCase,
    LoadTractogramUseCase,
    LoadVolumeUseCase,
)
from neuroview.domain.entities.streamlines import Streamlines
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.shared.exceptions import DatasetLoadError, InvalidVolumeError


class FakeVolumeReader:
    supported_suffixes = (".nii", ".nii.gz")

    def __init__(self, result: Volume | Exception) -> None:
        self._result = result
        self.paths: list[Path] = []

    def can_read(self, path: Path) -> bool:
        return True

    def read(self, path: Path) -> Volume:
        self.paths.append(path)
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class FakeTractogramReader:
    supported_suffixes = (".trk",)

    def __init__(self, result: Tractogram | Exception) -> None:
        self._result = result

    def can_read(self, path: Path) -> bool:
        return True

    def read(self, path: Path) -> Tractogram:
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def test_load_volume_success(volume) -> None:
    session = SessionManager()
    reader = FakeVolumeReader(volume)
    snapshot = LoadVolumeUseCase(reader, session).execute(Path("subject.nii.gz"))
    assert snapshot.status is DatasetStatus.READY
    assert snapshot.dataset is volume
    assert reader.paths == [Path("subject.nii.gz")]
    assert len(session) == 1


def test_load_volume_domain_error_marks_failed(volume) -> None:
    session = SessionManager()
    reader = FakeVolumeReader(InvalidVolumeError("bad volume"))
    with pytest.raises(InvalidVolumeError):
        LoadVolumeUseCase(reader, session).execute("bad.nii")
    entries = session.entries()
    assert len(entries) == 1
    assert entries[0].status is DatasetStatus.FAILED
    assert entries[0].error == "bad volume"


def test_load_volume_unexpected_error_is_wrapped(volume) -> None:
    session = SessionManager()
    reader = FakeVolumeReader(RuntimeError("unexpected"))
    with pytest.raises(DatasetLoadError) as exc_info:
        LoadVolumeUseCase(reader, session).execute("bad.nii")
    assert "Unable to load volume" in exc_info.value.user_message
    assert session.entries()[0].status is DatasetStatus.FAILED


def test_load_tractogram_success() -> None:
    tractogram = Tractogram(
        streamlines=Streamlines.from_list([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]),
        reference=SpatialReference(np.eye(4), (2, 2, 2)),
        name="bundle.trk",
    )
    session = SessionManager()
    snapshot = LoadTractogramUseCase(FakeTractogramReader(tractogram), session).execute(
        "bundle.trk"
    )
    assert snapshot.status is DatasetStatus.READY
    assert snapshot.dataset is tractogram


def test_load_tractogram_failure_marks_failed() -> None:
    session = SessionManager()
    reader = FakeTractogramReader(DatasetLoadError("broken trk"))
    with pytest.raises(DatasetLoadError):
        LoadTractogramUseCase(reader, session).execute("bundle.trk")
    assert session.entries()[0].status is DatasetStatus.FAILED


def test_close_dataset_removes_entry(volume) -> None:
    session = SessionManager()
    snapshot = session.add_dataset(volume)
    CloseDatasetUseCase(session).execute(snapshot.id)
    assert len(session) == 0
