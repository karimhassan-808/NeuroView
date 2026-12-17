"""Dataset descriptors and session events.

These types are framework-agnostic.  The GUI observes snapshots and never owns
the authoritative dataset state.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.shared.exceptions import DatasetValidationError


class DatasetKind(str, Enum):
    """The high-level kind of a loaded dataset."""

    VOLUME = "volume"
    TRACTOGRAM = "tractogram"


class DatasetStatus(str, Enum):
    """Lifecycle state of a dataset entry."""

    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"


class SessionEventType(str, Enum):
    """Kinds of changes published by the session manager."""

    ADDED = "added"
    REMOVED = "removed"
    UPDATED = "updated"
    SELECTION_CHANGED = "selection_changed"
    CLEARED = "cleared"


@dataclass(frozen=True, slots=True)
class DatasetSnapshot:
    """Immutable view of a dataset entry at one point in time."""

    id: str
    name: str
    kind: DatasetKind
    status: DatasetStatus
    visible: bool
    error: str | None
    dataset: Volume | Tractogram | None

    @property
    def is_ready(self) -> bool:
        return self.status is DatasetStatus.READY

    @property
    def data_type(self) -> str:
        if self.dataset is None:
            return "unknown"
        return type(self.dataset).__name__


@dataclass(slots=True)
class DatasetEntry:
    """Mutable session record.  Only :class:`SessionManager` mutates it."""

    id: str
    name: str
    kind: DatasetKind
    status: DatasetStatus = DatasetStatus.READY
    visible: bool = True
    error: str | None = None
    dataset: Volume | Tractogram | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise DatasetValidationError("Dataset id must not be empty.")
        if (
            self.kind is DatasetKind.VOLUME
            and self.dataset is not None
            and not isinstance(self.dataset, Volume)
        ):
            raise DatasetValidationError("A volume dataset must contain a Volume entity.")
        if (
            self.kind is DatasetKind.TRACTOGRAM
            and self.dataset is not None
            and not isinstance(self.dataset, Tractogram)
        ):
            raise DatasetValidationError("A tractogram dataset must contain a Tractogram entity.")
        if self.status is DatasetStatus.READY and self.dataset is None:
            raise DatasetValidationError("A ready dataset must contain data.")
        if self.status is DatasetStatus.LOADING and self.dataset is not None:
            raise DatasetValidationError("A loading dataset must not contain data yet.")
        if self.status is DatasetStatus.FAILED and not self.error:
            raise DatasetValidationError("A failed dataset must include an error message.")

    def snapshot(self) -> DatasetSnapshot:
        return DatasetSnapshot(
            id=self.id,
            name=self.name,
            kind=self.kind,
            status=self.status,
            visible=self.visible,
            error=self.error,
            dataset=self.dataset,
        )


@dataclass(frozen=True, slots=True)
class SessionEvent:
    """Published session change.

    ``dataset`` is the affected entry.  For selection changes it is the newly
    selected entry (or ``None``).  For ``CLEARED`` both fields are ``None``.
    """

    type: SessionEventType
    dataset: DatasetSnapshot | None = None
    selected_id: str | None = None
