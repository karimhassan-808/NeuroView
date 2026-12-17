"""Application-wide constants and platform paths.

Paths are computed lazily; importing this module must not create directories
or touch the filesystem.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "NeuroView"
APP_SLUG = "neuroview"
ORGANIZATION_NAME = "NeuroView"

#: Internal world space is RAS+ in millimetres, matching NiBabel and the NIfTI
#: specification.  Affines closer than this are considered the same geometry.
DEFAULT_AFFINE_ATOL_MM = 1.0e-3
DEFAULT_AFFINE_RTOL = 1.0e-5

SUPPORTED_VOLUME_SUFFIXES: tuple[str, ...] = (".nii", ".nii.gz")
SUPPORTED_TRACTOGRAM_SUFFIXES: tuple[str, ...] = (".trk",)

DEFAULT_WINDOW_SIZE = (1440, 900)
MINIMUM_WINDOW_SIZE = (1024, 680)


def app_data_dir() -> Path:
    """Return the per-user directory for configuration, logs, and caches.

    ``NEUROVIEW_DATA_DIR`` overrides the platform default, which is useful for
    tests and portable installations.
    """
    override = os.environ.get("NEUROVIEW_DATA_DIR")
    if override:
        return Path(override).expanduser()

    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME")
        root = Path(base) if base else Path.home() / ".local" / "share"

    return root / APP_NAME


def log_dir() -> Path:
    """Return the directory where rotating log files are written."""
    return app_data_dir() / "logs"


def default_log_file() -> Path:
    """Return the default log file path."""
    return log_dir() / "neuroview.log"


def cache_dir() -> Path:
    """Return the directory reserved for derived data and future caches."""
    return app_data_dir() / "cache"
