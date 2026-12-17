"""Shared file validation for dataset readers."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from neuroview.shared.exceptions import DatasetLoadError, UnsupportedFormatError


def normalize_path(path: str | Path) -> Path:
    """Expand a user-supplied path without resolving symlinks."""
    return Path(path).expanduser()


def ensure_readable_file(path: str | Path) -> Path:
    """Validate that a path names a non-empty, readable regular file."""
    source = normalize_path(path)
    if not source.exists():
        raise DatasetLoadError(
            f"File not found: {source}",
            hint="Check the path and try again.",
        )
    if not source.is_file():
        raise DatasetLoadError(
            f"The path is not a file: {source}",
            hint="Select a neuroimaging data file, not a directory.",
        )
    try:
        size = source.stat().st_size
    except OSError as exc:
        raise DatasetLoadError(
            f"Cannot inspect file '{source.name}'.",
            hint="Check file permissions and try again.",
        ) from exc
    if size == 0:
        raise DatasetLoadError(
            f"The file is empty: {source.name}",
            hint="The file may be incomplete or corrupt.",
        )
    if not os.access(source, os.R_OK):
        raise DatasetLoadError(
            f"The file is not readable: {source.name}",
            hint="Check file permissions and try again.",
        )
    return source


def has_suffix(path: str | Path, suffixes: Sequence[str]) -> bool:
    """Return whether a path ends with one of the supplied suffixes.

    ``Path.suffix`` is not sufficient for compound suffixes such as
    ``.nii.gz``, so this compares the lower-case string form.
    """
    text = str(path).lower()
    return any(text.endswith(suffix.lower()) for suffix in suffixes)


def ensure_supported_format(
    path: str | Path,
    suffixes: Sequence[str],
    *,
    format_name: str,
) -> Path:
    """Raise a clear error when a path's suffix is unsupported."""
    source = normalize_path(path)
    if not has_suffix(source, suffixes):
        supported = ", ".join(suffixes)
        raise UnsupportedFormatError(
            f"Unsupported file format for '{source.name}'.",
            hint=f"{format_name} expects one of: {supported}.",
        )
    return source


def format_supported_suffixes(suffixes: Sequence[str]) -> str:
    """Render suffixes for a user-facing message."""
    return ", ".join(suffixes)
