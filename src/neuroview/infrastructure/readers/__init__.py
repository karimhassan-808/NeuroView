"""Concrete dataset readers."""

from __future__ import annotations

from neuroview.infrastructure.readers.nifti_reader import NiftiVolumeReader
from neuroview.infrastructure.readers.registry import ReaderRegistry, default_registry
from neuroview.infrastructure.readers.trk_reader import TrkReader

__all__ = [
    "NiftiVolumeReader",
    "ReaderRegistry",
    "TrkReader",
    "default_registry",
]
