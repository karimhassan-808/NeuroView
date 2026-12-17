"""Session manager lifecycle, selection, and observer behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from neuroview.application.session import (
    DatasetKind,
    DatasetStatus,
    SessionEvent,
    SessionEventType,
    SessionManager,
)
from neuroview.domain.entities.streamlines import Streamlines
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.spatial.reference import SpatialReference
from neuroview.shared.exceptions import DatasetNotFoundError, DatasetValidationError


def make_tractogram(name: str = "bundle.trk") -> Tractogram:
    return Tractogram(
        streamlines=Streamlines.from_list([np.zeros((2, 3), dtype=np.float32)]),
        reference=SpatialReference(np.eye(4), (2, 2, 2)),
        name=name,
    )


def test_add_and_query_datasets(volume) -> None:
    session = SessionManager()
    snapshot = session.add_dataset(volume)
    assert snapshot.kind is DatasetKind.VOLUME
    assert snapshot.status is DatasetStatus.READY
    assert snapshot.dataset is volume
    assert len(session) == 1
    assert session.get(snapshot.id).name == volume.name
    assert session.volumes() == (session.get(snapshot.id),)
    assert session.tractograms() == ()


def test_kind_is_inferred_and_validated(volume) -> None:
    session = SessionManager()
    snapshot = session.add_dataset(volume, kind=DatasetKind.VOLUME)
    assert snapshot.kind is DatasetKind.VOLUME
    # The entry invariant rejects a volume stored as a tractogram.
    with pytest.raises(DatasetValidationError):
        session.add_dataset(volume, kind=DatasetKind.TRACTOGRAM)


def test_loading_lifecycle_events(volume) -> None:
    session = SessionManager()
    events: list[SessionEvent] = []
    session.subscribe(events.append)

    placeholder = session.begin_loading("pending.nii.gz", DatasetKind.VOLUME)
    assert placeholder.status is DatasetStatus.LOADING
    assert placeholder.dataset is None

    completed = session.complete_loading(placeholder.id, volume)
    assert completed.status is DatasetStatus.READY
    assert completed.dataset is volume

    assert [event.type for event in events] == [
        SessionEventType.ADDED,
        SessionEventType.UPDATED,
    ]
    assert events[1].dataset is not None
    assert events[1].dataset.status is DatasetStatus.READY


def test_failed_loading_is_retained_with_error(volume) -> None:
    session = SessionManager()
    placeholder = session.begin_loading("broken.nii.gz", DatasetKind.VOLUME)
    failed = session.fail_loading(placeholder.id, "The file is corrupt.")
    assert failed.status is DatasetStatus.FAILED
    assert failed.error == "The file is corrupt."
    assert session.get(placeholder.id).status is DatasetStatus.FAILED


def test_complete_requires_loading_state(volume) -> None:
    session = SessionManager()
    snapshot = session.add_dataset(volume)
    with pytest.raises(DatasetValidationError):
        session.complete_loading(snapshot.id, volume)


def test_selection_and_visibility() -> None:
    session = SessionManager()
    first = session.add_dataset(make_tractogram("a.trk"))
    second = session.add_dataset(make_tractogram("b.trk"))

    events: list[SessionEvent] = []
    session.subscribe(events.append)

    session.select(first.id)
    assert session.selected() is not None
    assert session.selected().id == first.id
    session.set_visible(first.id, False)
    assert session.get(first.id).visible is False
    session.select(second.id)
    session.select(None)
    assert session.selected() is None

    assert [event.type for event in events] == [
        SessionEventType.SELECTION_CHANGED,
        SessionEventType.UPDATED,
        SessionEventType.SELECTION_CHANGED,
        SessionEventType.SELECTION_CHANGED,
    ]


def test_removing_selected_dataset_selects_next() -> None:
    session = SessionManager()
    first = session.add_dataset(make_tractogram("a.trk"))
    second = session.add_dataset(make_tractogram("b.trk"))
    session.select(first.id)

    session.remove(first.id)
    assert session.selected() is not None
    assert session.selected().id == second.id
    assert len(session) == 1


def test_removing_last_dataset_clears_selection() -> None:
    session = SessionManager()
    only = session.add_dataset(make_tractogram())
    session.select(only.id)
    session.remove(only.id)
    assert session.selected() is None
    assert len(session) == 0


def test_unknown_ids_raise() -> None:
    session = SessionManager()
    with pytest.raises(DatasetNotFoundError):
        session.get("missing")
    with pytest.raises(DatasetNotFoundError):
        session.select("missing")
    with pytest.raises(DatasetNotFoundError):
        session.remove("missing")
    with pytest.raises(DatasetNotFoundError):
        session.set_visible("missing", False)


def test_duplicate_ids_are_rejected(volume) -> None:
    session = SessionManager()
    session.add_dataset(volume, dataset_id="fixed")
    with pytest.raises(DatasetValidationError):
        session.add_dataset(volume, dataset_id="fixed")


def test_unsubscribe_stops_events() -> None:
    session = SessionManager()
    events: list[SessionEvent] = []
    unsubscribe = session.subscribe(events.append)
    session.add_dataset(make_tractogram("a.trk"))
    unsubscribe()
    session.add_dataset(make_tractogram("b.trk"))
    assert len(events) == 1


def test_listener_exceptions_do_not_break_the_session() -> None:
    session = SessionManager()

    def broken_listener(event: SessionEvent) -> None:
        raise RuntimeError("listener failure")

    session.subscribe(broken_listener)
    snapshot = session.add_dataset(make_tractogram())
    assert session.get(snapshot.id).is_ready


def test_clear_removes_everything() -> None:
    session = SessionManager()
    session.add_dataset(make_tractogram("a.trk"))
    session.add_dataset(make_tractogram("b.trk"))
    session.clear()
    assert len(session) == 0
    assert session.selected() is None
