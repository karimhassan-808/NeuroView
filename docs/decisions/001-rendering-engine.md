# ADR 001 — Rendering Engine Selection

- Status: Accepted
- Date: 2026-12-17
- Implementation milestone: 0.2 (scene components), 0.3 (Qt embedding), 0.4 (slice viewers)

## Context

NeuroView must render three things in one spatial context:

- True 3D volume rendering of MRI volumes with opacity and transfer functions.
- 3D tractography streamlines (potentially hundreds of thousands of lines)
  with dynamic color, line width, and subsampling.
- Three orthogonal slice views (axial, coronal, sagittal) with window/level
  mapping, crosshairs, and synchronized navigation.

The application is Python + PySide6, must run on typical research workstations
with OpenGL-capable GPUs, and should stay installable on Python 3.10+.

## Problem

Which rendering stack gives correct volume rendering, high-performance
streamline drawing, embeddable Qt views, and a maintainable Python boundary
without locking the architecture into one library's scene model?

## Decision

Use **VTK as the rendering substrate**, **PyVista as the high-level 3D scene
API**, and **PyVistaQt's `QtInteractor`** for embedding the 3D view in Qt.

- `VolumeRenderer` uses VTK's volume mapper pipeline (GPU ray casting where
  supported, smart volume mapper fallback), with a scalar opacity transfer
  function and color transfer function. It does not approximate volume
  rendering with texture slices.
- `TractRenderer` builds a single `vtkPolyData` containing all displayed
  streamlines for a tractogram (points + lines/cells) and one `vtkActor`.
  Color, line width, visibility, and subsampling are updated on the existing
  pipeline rather than by creating actors per streamline.
- `SliceRenderer` uses VTK's 2D image pipeline (`vtkImageData` +
  window/level color mapping + image actor/plane) inside its own orthographic
  renderer per anatomical plane. This avoids the overhead of a full 3D scene
  for each slice and keeps window/level control exact.
- `SceneManager` owns renderer instances and maps dataset IDs to scene objects.
  It coordinates camera presets, visibility, and updates; it does not parse
  files or perform coordinate transformations.
- PyVista is used where it adds clarity (scene construction, volume mapper
  wrappers, camera helpers). When a PyVista wrapper hides a property needed for
  correctness or performance (for example specific mapper settings or slice
  window/level), the implementation drops to VTK directly behind the renderer's
  interface.

### Alternatives considered

| Alternative | Assessment |
| --- | --- |
| Direct VTK only | Maximum control, but verbose scene construction and camera/property plumbing; slower to develop polished UI. Retained as an internal escape hatch. |
| PyVista + VTK + PyVistaQt | Mature volume rendering and Qt embedding, pure-Python scene API, active maintenance, large scientific user base. **Chosen.** |
| VisPy | Good OpenGL abstraction and fast line drawing, but no built-in volume ray-casting pipeline comparable to VTK, and Qt embedding requires custom widgets. Would require implementing transfer-function volume rendering ourselves. |
| napari | Excellent 2D/3D viewer, but its plugin/layer model and VisPy backend would be hard to fit to a custom Qt workstation, slice layout, and strict spatial validation/overlay policy. Also pulls a large plugin ecosystem. |
| Mayavi | VTK-based but aging, heavy traits dependency, weaker Qt/PySide6 integration. |
| Matplotlib / 2D plotting | Not suitable for interactive 3D volume rendering or large streamline sets. |
| Custom OpenGL (moderngl/PyOpenGL) | Too much low-level rendering and shader work for a small team; high maintenance and correctness risk. |

## Consequences

Positive:

- Mature GPU volume rendering, polyline rendering, and image slicing are
  available immediately.
- PyVistaQt provides a maintained Qt widget that works with PySide6.
- Renderer interfaces isolate VTK details; rendering components can be tested
  offscreen with VTK's offscreen render windows when a GPU/display is
  available.
- Future surfaces/meshes and segmentation overlays map naturally to VTK
  actors.

Negative:

- VTK + PyVista + PySide6 is a large dependency footprint (hundreds of MB
  installed, larger packaged application).
- VTK's OpenGL context and render window are not thread-safe; all rendering
  must occur on the GUI thread (see ADR 006).
- VTK/PyVista/PySide6 wheel compatibility must be verified per Python version
  and platform before Release 0.2; this is an explicit gate.
- Offscreen rendering in headless CI requires a virtual display (Linux) or
  software rendering configuration; display-dependent tests will be marked.

## Trade-offs

We accept a heavy dependency and VTK API exposure in exchange for proven
volume rendering and faster delivery of a polished GUI. If PyVistaQt cannot
support the target PySide6/Python combination, we keep VTK and replace only
the Qt embedding adapter with a direct `QVTKRenderWindowInteractor`; the
`VolumeRenderer`, `SliceRenderer`, and `TractRenderer` contracts remain.
