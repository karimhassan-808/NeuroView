"""Port for reading volume datasets.

The domain defines the contract; the infrastructure layer provides concrete
NiBabel-backed implementations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from neuroview.domain.entities.volume import Volume


@runtime_checkable
class VolumeReader(Protocol):
    """Read a 3D volume from a path."""

    @property
    def supported_suffixes(self) -> tuple[str, ...]:
        """Lower-case file suffixes handled by this reader."""
        ...

    def can_read(self, path: Path) -> bool:
        """Return whether this reader claims the given path."""
        ...

    def read(self, path: Path) -> Volume:
        """Read and validate a volume.

        Raises
        ------
        neuroview.shared.exceptions.DatasetLoadError
            For unreadable or malformed files.
        """
        ...
