# ADR 001 — Rendering Engine Selection

- Status: Accepted
- Date: 2026-12-17
- Implementation milestone: 0.2 (scene components, implemented), 0.3 (Qt embedding), 0.4 (slice viewers)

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

### Release 0.2 implementation notes

The 0.2 engine implements the volume and tractogram components in
`src/neuroview/infrastructure/rendering/` and keeps them independent of any
Qt widget:

- **Volume rendering:** `VolumeRenderer` converts a domain `Volume` to one
  `pv.ImageData` and attaches it to one PyVista volume actor with
  `mapper="smart"`. The scalar color map is a `pv.LookupTable`; opacity is a
  `vtkPiecewiseFunction` generated from a preset (`linear`/`sigmoid`) or
  normalized control points and multiplied by the global opacity.
  `interpolation` maps to `actor.prop.interpolation_type`
  (`linear`/`nearest`) via VTK property state rather than a `Plotter.add_volume`
  keyword. Property updates mutate the existing mapper/lookup table/opacity
  function/property; the actor is never recreated.
- **Affine geometry:** origin, spacing, and direction cosines are derived from
  the domain affine and passed to `pv.ImageData`. Orthogonal, oblique
  (rotated), permuted, and reflected affines map voxel centers exactly to
  `volume.voxel_to_world` and reproduce the domain world bounds. VTK image
  direction cosines cannot represent a sheared affine, so sheared volumes are
  rejected with `RenderingError` rather than approximated.
- **Tractogram rendering:** `convert_tractogram` packs all displayed
  streamlines into one `vtkPolyData` using a compact point array plus
  `vtkCellArray.SetData(offsets, connectivity)` and one `pv.Actor` with a
  `DataSetMapper`. Streamlines are treated as world-space RAS+ coordinates
  and copied without applying the tractogram reference. Subsampling uses
  domain `Streamlines.subsample`; streamlines with fewer than two points or
  non-finite points are skipped and reported in `GeometryReport`/warnings.
  Empty tractograms still receive an empty polydata and a removable actor.
- **Buffer lifetime:** NumPy buffers are handed to VTK with
  `numpy_to_vtk(..., deep=False)` behind an explicit lifetime guard retained
  by the conversion result and attached to the PyVista dataset. Cleanup
  removes the actor and releases mapper input references.
- **Scene and demo:** `SceneManager` maps dataset IDs to renderers (actor
  names `volume:<id>` and `tracts:<id>`), supports injected or owned plotters,
  narrow updates, camera presets/state, explicit `render()`, `clear()`, and
  idempotent `cleanup()`. PyVista's first-render request is performed by
  `render()` so off-screen scenes actually render without calling `show()`.
  `neuroview-demo` is a small standalone viewer (no Qt) using the existing
  readers and alignment validator; overlays are displayed only for safe
  verdicts. It is not the final GUI.
- **Testing:** rendering tests live in `tests/rendering/`; conversion and
  property tests need PyVista/VTK but no graphics context, while
  graphics-context tests are marked `rendering` and run off-screen.
  Architecture/subprocess tests assert that only `infrastructure.rendering`
  imports the graphics stack and that the headless CLI works when
  PyVista/VTK/PySide6 imports are blocked. The initial benchmark harness is
  `benchmarks/benchmark_rendering.py`.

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
- VTK/PyVista/PySide6 wheel compatibility had to be verified per Python
  version and platform; Release 0.2 was verified on Python 3.10 / Windows
  with PyVista 0.49.3, VTK 9.7.2, and PyVistaQt 0.14.2. PySide6 embedding
  remains to be verified in Release 0.3.
- Offscreen rendering in headless CI requires a virtual display (Linux) or
  software rendering configuration; display-dependent tests are marked
  `rendering`, and the CI rendering job uses Xvfb on Linux.
- The `smart` volume mapper falls back to software/CPU path depending on the
  graphics environment; initial off-screen benchmarks on Windows were
  dominated by render time (about 1 s per 1024x768 frame for a synthetic
  128x128x64 volume) while conversion and narrow property updates were fast.
  Release 0.5 performance work will measure on real datasets and target GPU
  hardware before optimizing.

## Trade-offs

We accept a heavy dependency and VTK API exposure in exchange for proven
volume rendering and faster delivery of a polished GUI. If PyVistaQt cannot
support the target PySide6/Python combination, we keep VTK and replace only
the Qt embedding adapter with a direct `QVTKRenderWindowInteractor`; the
`VolumeRenderer`, `SliceRenderer`, and `TractRenderer` contracts remain.
