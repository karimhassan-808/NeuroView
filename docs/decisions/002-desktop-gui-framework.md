# ADR 002 — Desktop GUI Framework

- Status: Accepted
- Date: 2026-12-17
- Implementation milestone: 0.3

## Context

The desktop application needs a native-feeling, responsive, dark-themed
workstation UI: toolbars and menus, dockable/resizable panels, a dataset tree,
contextual property editors, three slice viewers, a 3D view, status bar,
dialogs, drag-and-drop, keyboard shortcuts, background workers, and tight
integration with VTK rendering widgets.

## Problem

Choose a Python GUI framework that supports a modern custom look, reliable
threading primitives, and embedding of VTK/PyVista render widgets, while
remaining appropriate for open-source distribution.

## Decision

Use **PySide6** (Qt 6 for Python, official Qt bindings).

- The presentation layer follows a lightweight MVP/MVC split: Qt views and
  widgets emit signals; controllers coordinate with application use cases;
  application state lives in `SessionManager`, not in widgets.
- Long-running work uses Qt's threading facilities (`QThreadPool`/`QThread`,
  queued signals) as described in ADR 006.
- Styling uses Qt Style Sheets plus a centralized design-token module for the
  dark palette, typography, spacing, and icon assets. No default platform
  styling is left untouched.
- The 3D view is embedded through PyVistaQt's `QtInteractor`; slice views are
  plain Qt widgets containing either VTK render widgets or GPU-friendly image
  widgets, behind a `SliceViewer` interface.
- Packaging uses PyInstaller (or Nuitka if PyInstaller proves unreliable with
  the VTK/PySide6 combination) at Release 1.0.

### Alternatives considered

| Alternative | Assessment |
| --- | --- |
| PyQt6 | Technically capable (and supported by PyVistaQt), but GPL/commercial licensing complicates open-source distribution. |
| Tkinter | Always available, but custom modern theming, high-DPI polish, and embedding VTK are significantly weaker. |
| wxPython | Native widgets, but weaker ecosystem for scientific 3D embedding and less flexible styling. |
| Dear PyGui | Fast immediate-mode UI, but less mature for complex desktop panel layouts, accessibility, and VTK integration. |
| Qt C++ | Best raw performance and packaging, but much higher development cost and breaks the Python-centric scientific stack. |
| Web UI (Electron/local server) | Adds a second runtime and IPC boundary; desktop GPU rendering and file access become more complicated. |

## Consequences

Positive:

- Official Qt bindings with LGPL licensing suitable for open-source desktop
  distribution.
- Mature signals/slots, model/view widgets, docking, high-DPI support, and
  QtTest/pytest-qt for GUI testing.
- First-class fit with PyVistaQt's QtInteractor.
- Qt Style Sheets and custom widgets can deliver the required visual identity
  without fighting native platform look-and-feel.

Negative:

- PySide6 wheels are large and add packaging complexity.
- Qt objects must be created/used on the GUI thread; loading must be
  marshalled carefully (ADR 006).
- Custom dark styling requires systematic QA on Windows and Linux, including
  high-DPI scaling.
- PySide6 version compatibility with PyVistaQt and VTK must be validated at
  the start of Release 0.3.

## Trade-offs

PySide6 trades some package size and Qt threading discipline for the most
capable and best-supported desktop stack available to a Python scientific
application. The presentation layer is isolated behind controllers and views,
so future UI toolkit changes would not affect domain or application logic.
