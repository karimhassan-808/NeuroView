"""Shared fixtures for rendering tests.

When the optional PyVista/VTK stack is not installed, the rendering test
modules are ignored so the core suite stays runnable in a headless data-layer
installation.  Graphics-context fixtures are only used by tests marked
``rendering``; conversion and property tests do not create a render window.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator

import pytest

_HAS_RENDERING_STACK = (
    importlib.util.find_spec("pyvista") is not None and importlib.util.find_spec("vtk") is not None
)

if not _HAS_RENDERING_STACK:
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture
def offscreen_plotter() -> Iterator[object]:
    """Return an off-screen PyVista plotter with a working graphics context."""
    import pyvista as pv

    pv.OFF_SCREEN = True
    plotter = pv.Plotter(off_screen=True, window_size=(320, 240))
    try:
        yield plotter
    finally:
        plotter.close()
