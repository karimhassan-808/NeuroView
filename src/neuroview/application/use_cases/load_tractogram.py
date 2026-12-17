"""Load a tractogram through a reader port and register it in the session."""

from __future__ import annotations

import logging
from pathlib import Path

from neuroview.application.session.dataset import DatasetKind, DatasetSnapshot
from neuroview.application.session.session import SessionManager
from neuroview.domain.interfaces.tract_reader import TractogramReader
from neuroview.shared.exceptions import DatasetLoadError, NeuroViewError

logger = logging.getLogger(__name__)


class LoadTractogramUseCase:
    """Coordinate tractogram loading without knowing the file format."""

    def __init__(self, reader: TractogramReader, session: SessionManager) -> None:
        self._reader = reader
        self._session = session

    def execute(self, path: str | Path) -> DatasetSnapshot:
        source = Path(path)
        placeholder = self._session.begin_loading(source.name, DatasetKind.TRACTOGRAM)
        try:
            tractogram = self._reader.read(source)
        except NeuroViewError as exc:
            self._session.fail_loading(placeholder.id, exc.user_message)
            raise
        except Exception as exc:  # pragma: no cover - defensive boundary
            logger.exception("Unexpected error while loading tractogram %s", source)
            error = DatasetLoadError(
                f"Unable to load tractogram '{source.name}'.",
                hint="See the application log for technical details.",
            )
            self._session.fail_loading(placeholder.id, error.user_message)
            raise error from exc

        logger.info(
            "Loaded tractogram %s: streamlines=%d points=%d has_reference=%s",
            source.name,
            tractogram.count,
            tractogram.total_points,
            tractogram.has_reference,
        )
        return self._session.complete_loading(placeholder.id, tractogram)
