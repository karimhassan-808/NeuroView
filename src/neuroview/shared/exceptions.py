"""Application exception hierarchy.

Every failure that is expected during normal operation has a dedicated type.
This gives the presentation layer a stable, user-facing contract and keeps
raw third-party exceptions from leaking into the UI.
"""

from __future__ import annotations


class NeuroViewError(Exception):
    """Base class for all expected NeuroView failures.

    Parameters
    ----------
    message:
        A concise description that is safe to show to a user.
    hint:
        Optional actionable guidance.  Hints are appended to the user-facing
        message but are kept separate so logs can choose what to include.
    """

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    @property
    def user_message(self) -> str:
        """Return a message suitable for a dialog or status bar."""
        if self.hint:
            return f"{self.message} {self.hint}"
        return self.message


class DatasetLoadError(NeuroViewError):
    """A dataset could not be loaded from disk."""


class UnsupportedFormatError(DatasetLoadError):
    """The file extension or container is not supported."""


class InvalidVolumeError(DatasetLoadError):
    """The file is readable but does not describe a valid 3D volume."""


class InvalidTractogramError(DatasetLoadError):
    """The file is readable but does not describe a valid tractogram."""


class DatasetNotFoundError(NeuroViewError):
    """A dataset identifier does not exist in the current session."""


class DatasetValidationError(NeuroViewError):
    """A dataset or session operation violated an application invariant."""


class SpatialReferenceError(NeuroViewError):
    """Spatial metadata is malformed or cannot be used safely."""


class RenderingError(NeuroViewError):
    """The visualization pipeline could not create or update a scene."""


class ConfigurationError(NeuroViewError):
    """Application configuration is invalid or unavailable."""
