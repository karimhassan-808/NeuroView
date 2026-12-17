"""Application-level dataset/session manager.

The session owns the authoritative collection of loaded datasets and their
visibility/selection state.  It has no Qt dependency: the presentation layer
subscribes to :class:`SessionEvent` objects and translates them into widget
updates on the GUI thread.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from uuid import uuid4

from neuroview.application.session.dataset import (
    DatasetEntry,
    DatasetKind,
    DatasetSnapshot,
    DatasetStatus,
    SessionEvent,
    SessionEventType,
)
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.shared.exceptions import DatasetNotFoundError, DatasetValidationError

logger = logging.getLogger(__name__)

Listener = Callable[[SessionEvent], None]
Dataset = Volume | Tractogram


def _default_id() -> str:
    return f"ds-{uuid4().hex[:12]}"


class SessionManager:
    """Owns datasets, selection, visibility, and lifecycle events."""

    def __init__(self, *, id_factory: Callable[[], str] | None = None) -> None:
        self._entries: dict[str, DatasetEntry] = {}
        self._selected_id: str | None = None
        self._listeners: list[Listener] = []
        self._lock = threading.RLock()
        self._id_factory = id_factory or _default_id

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def entries(self) -> tuple[DatasetSnapshot, ...]:
        with self._lock:
            return tuple(entry.snapshot() for entry in self._entries.values())

    def volumes(self) -> tuple[DatasetSnapshot, ...]:
        return tuple(entry for entry in self.entries() if entry.kind is DatasetKind.VOLUME)

    def tractograms(self) -> tuple[DatasetSnapshot, ...]:
        return tuple(entry for entry in self.entries() if entry.kind is DatasetKind.TRACTOGRAM)

    def get(self, dataset_id: str) -> DatasetSnapshot:
        with self._lock:
            return self._get_entry(dataset_id).snapshot()

    def selected(self) -> DatasetSnapshot | None:
        with self._lock:
            if self._selected_id is None:
                return None
            return self._entries[self._selected_id].snapshot()

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------
    def begin_loading(
        self,
        name: str,
        kind: DatasetKind,
        *,
        dataset_id: str | None = None,
    ) -> DatasetSnapshot:
        """Create a visible placeholder entry before an I/O operation."""
        with self._lock:
            identifier = self._new_id(dataset_id)
            entry = DatasetEntry(
                id=identifier,
                name=name.strip() or "dataset",
                kind=kind,
                status=DatasetStatus.LOADING,
            )
            self._entries[identifier] = entry
            snapshot = entry.snapshot()
        self._emit(SessionEvent(SessionEventType.ADDED, snapshot))
        return snapshot

    def complete_loading(self, dataset_id: str, dataset: Dataset) -> DatasetSnapshot:
        """Attach loaded data to a placeholder and mark it ready."""
        with self._lock:
            entry = self._get_entry(dataset_id)
            if entry.status is not DatasetStatus.LOADING:
                raise DatasetValidationError(
                    f"Dataset '{dataset_id}' is not loading and cannot be completed."
                )
            kind = DatasetKind.VOLUME if isinstance(dataset, Volume) else DatasetKind.TRACTOGRAM
            if kind is not entry.kind:
                raise DatasetValidationError(
                    f"Dataset '{dataset_id}' is a {entry.kind.value}, not a {kind.value}."
                )
            entry.dataset = dataset
            entry.status = DatasetStatus.READY
            entry.error = None
            entry.name = dataset.name or entry.name
            snapshot = entry.snapshot()
        self._emit(SessionEvent(SessionEventType.UPDATED, snapshot))
        return snapshot

    def fail_loading(self, dataset_id: str, message: str) -> DatasetSnapshot:
        """Mark a placeholder as failed while keeping it visible for the user."""
        with self._lock:
            entry = self._get_entry(dataset_id)
            if entry.status is not DatasetStatus.LOADING:
                raise DatasetValidationError(
                    f"Dataset '{dataset_id}' is not loading and cannot fail."
                )
            entry.status = DatasetStatus.FAILED
            entry.error = message.strip() or "Unknown loading error."
            snapshot = entry.snapshot()
        self._emit(SessionEvent(SessionEventType.UPDATED, snapshot))
        return snapshot

    def add_dataset(
        self,
        dataset: Dataset,
        *,
        kind: DatasetKind | None = None,
        name: str | None = None,
        dataset_id: str | None = None,
    ) -> DatasetSnapshot:
        """Add an already-loaded dataset in one step."""
        resolved_kind = kind or (
            DatasetKind.VOLUME if isinstance(dataset, Volume) else DatasetKind.TRACTOGRAM
        )
        with self._lock:
            identifier = self._new_id(dataset_id)
            entry = DatasetEntry(
                id=identifier,
                name=(name or dataset.name).strip() or "dataset",
                kind=resolved_kind,
                status=DatasetStatus.READY,
                dataset=dataset,
            )
            self._entries[identifier] = entry
            snapshot = entry.snapshot()
        self._emit(SessionEvent(SessionEventType.ADDED, snapshot))
        return snapshot

    def remove(self, dataset_id: str) -> None:
        """Remove a dataset and release the session's reference to it."""
        with self._lock:
            entry = self._get_entry(dataset_id)
            snapshot = entry.snapshot()
            del self._entries[dataset_id]
            selection_changed = self._selected_id == dataset_id
            if selection_changed:
                self._selected_id = next(iter(self._entries), None)
            selected = (
                self._entries[self._selected_id].snapshot()
                if self._selected_id is not None
                else None
            )
        self._emit(SessionEvent(SessionEventType.REMOVED, snapshot))
        if selection_changed:
            self._emit(
                SessionEvent(
                    SessionEventType.SELECTION_CHANGED,
                    selected,
                    selected.id if selected is not None else None,
                )
            )

    def select(self, dataset_id: str | None) -> None:
        """Change the selected dataset.  ``None`` clears the selection."""
        with self._lock:
            if dataset_id is not None:
                self._get_entry(dataset_id)
            if dataset_id == self._selected_id:
                return
            self._selected_id = dataset_id
            selected = self._entries[dataset_id].snapshot() if dataset_id is not None else None
        self._emit(
            SessionEvent(
                SessionEventType.SELECTION_CHANGED,
                selected,
                dataset_id,
            )
        )

    def set_visible(self, dataset_id: str, visible: bool) -> None:
        """Update a dataset's visibility flag."""
        with self._lock:
            entry = self._get_entry(dataset_id)
            if entry.visible == visible:
                return
            entry.visible = visible
            snapshot = entry.snapshot()
        self._emit(SessionEvent(SessionEventType.UPDATED, snapshot))

    def clear(self) -> None:
        """Remove every dataset from the session."""
        with self._lock:
            self._entries.clear()
            self._selected_id = None
        self._emit(SessionEvent(SessionEventType.CLEARED, None, None))

    # ------------------------------------------------------------------
    # Observers
    # ------------------------------------------------------------------
    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Register a listener and return an unsubscribe callback."""
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_entry(self, dataset_id: str) -> DatasetEntry:
        try:
            return self._entries[dataset_id]
        except KeyError as exc:
            raise DatasetNotFoundError(f"No dataset with id '{dataset_id}' exists.") from exc

    def _new_id(self, requested: str | None) -> str:
        identifier = requested or self._id_factory()
        if not identifier:
            raise DatasetValidationError("Generated dataset id is empty.")
        if identifier in self._entries:
            raise DatasetValidationError(f"Dataset id '{identifier}' is already in use.")
        return identifier

    def _emit(self, event: SessionEvent) -> None:
        with self._lock:
            listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:  # pragma: no cover - defensive isolation
                logger.exception("A session listener raised an exception; continuing.")
