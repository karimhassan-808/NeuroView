"""Port for reading tractography datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from neuroview.domain.entities.tractogram import Tractogram


@runtime_checkable
class TractogramReader(Protocol):
    """Read streamlines and reference geometry from a path."""

    @property
    def supported_suffixes(self) -> tuple[str, ...]:
        """Lower-case file suffixes handled by this reader."""
        ...

    def can_read(self, path: Path) -> bool:
        """Return whether this reader claims the given path."""
        ...

    def read(self, path: Path) -> Tractogram:
        """Read and validate a tractogram.

        Raises
        ------
        neuroview.shared.exceptions.DatasetLoadError
            For unreadable or malformed files.
        """
        ...
