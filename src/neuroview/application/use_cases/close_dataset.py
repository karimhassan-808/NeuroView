"""Close a dataset and release the session's reference to it."""

from __future__ import annotations

from neuroview.application.session.session import SessionManager


class CloseDatasetUseCase:
    """Remove a dataset from the active session.

    Rendering resources are released by the presentation/infrastructure layer
    in response to the session's ``REMOVED`` event, so this use case stays
    independent of the scene graph.
    """

    def __init__(self, session: SessionManager) -> None:
        self._session = session

    def execute(self, dataset_id: str) -> None:
        self._session.remove(dataset_id)
