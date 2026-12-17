# NeuroView Architecture Overview

This document describes the architecture that is in place after Release 0.2
(Release 0.1 core infrastructure plus the independent 3D rendering engine) and
the binding decisions for the desktop layer delivered in later releases. See
[rendering.md](../user_guide/rendering.md) for the rendering pipeline details.

## 1. Goals and constraints

NeuroView is a scientific desktop application. The architecture is shaped by
four constraints:

1. **Spatial correctness is non-negotiable.** Coordinate transformations are
   explicit, tested with synthetic landmarks, and never inferred from
   filenames, matching dimensions, or visual similarity.
2. **The data layer must not depend on the GUI or renderer.** Volumes,
   tractograms, spatial references, and use cases are importable and testable
   in a headless CI environment.
3. **The rendering path is built for real data.** Mesh/volume objects are
   created once and updated narrowly; the design avoids a Python actor per
   streamline and avoids rebuilding the scene for property changes.
4. **Extensions are additive.** DICOM, NRRD, TCK, segmentation masks, and
   surface meshes can be added as readers/entities/renderers without changing
   the domain's coordinate policy or the session contract.

## 2. Layers

| Layer | Package | Responsibility | May depend on |
| --- | --- | --- | --- |
| Shared | `neuroview.shared` | Exceptions, configuration constants, logging setup | Standard library only |
| Domain | `neuroview.domain` | Entities (`Volume`, `Tractogram`, `Streamlines`), `SpatialReference`, affine math, reader ports | `shared`, NumPy |
| Application | `neuroview.application` | Use cases, `SessionManager`, spatial compatibility service, session events | Domain, shared |
| Infrastructure | `neuroview.infrastructure` | NiBabel NIfTI/TRK readers, reader registry; Release 0.2 VTK/PyVista rendering engine | Domain, application, shared, third-party libraries |
| Presentation | `neuroview.presentation` | PySide6 windows, views, controllers, widgets, styles; later | Application, domain, shared |
| Composition roots | `neuroview.main`, `neuroview.render_demo` | Headless CLI wiring; Release 0.2 demo with lazy rendering imports | All layers |

The dependency rule points inward:

```text
                 +---------------------------+
                 |      Presentation         |
                 |  (PySide6, 0.3+)          |
                 +-------------+-------------+
                               |
+------------------------------v------------------------------+
|                        Application                          |
|  use cases, session manager, compatibility service          |
+------------------------------+------------------------------+
                               |
+------------------------------v------------------------------+
|                          Domain                             |
|  Volume, Tractogram, Streamlines, SpatialReference          |
+------------------------------+------------------------------+
                               ^
                               |
                 +-------------+-------------+
                 |      Infrastructure       |
                 |  NiBabel readers, 0.2+    |
                 |  rendering, storage       |
                 +---------------------------+
```

Infrastructure implements ports declared by the domain (`VolumeReader`,
`TractogramReader`) and is injected into use cases by the composition root.
The domain never imports NiBabel, NumPy's file APIs, Qt, or VTK. This is
enforced automatically by `tests/unit/test_architecture.py`.

## 3. Current module map (Release 0.2)

```text
src/neuroview/
├── main.py                      CLI entry point and headless composition root
├── render_demo.py               Release 0.2 rendering demo (lazy rendering imports)
├── __main__.py                  python -m neuroview
├── shared/
│   ├── config.py                constants, platform paths, tolerances
│   ├── exceptions.py            NeuroViewError hierarchy (incl. RenderingError)
│   └── logging.py               rotating file + console logging
├── domain/
│   ├── entities/
│   │   ├── volume.py            Volume, VolumeMetadata
│   │   ├── streamlines.py       Streamlines flat buffer
│   │   └── tractogram.py        Tractogram, TractogramMetadata
│   ├── spatial/
│   │   ├── transforms.py        affine validation and pure math
│   │   └── reference.py         SpatialReference, WorldBounds
│   └── interfaces/
│       ├── volume_reader.py     VolumeReader port
│       └── tract_reader.py      TractogramReader port
├── application/
│   ├── session/
│   │   ├── dataset.py           DatasetEntry, DatasetSnapshot, events
│   │   └── session.py           SessionManager
│   ├── services/
│   │   └── spatial_compatibility.py
│   └── use_cases/
│       ├── load_volume.py
│       ├── load_tractogram.py
│       ├── close_dataset.py
│       └── validate_alignment.py
└── infrastructure/
    ├── readers/
    │   ├── file_validation.py   existence, suffix, and readability checks
    │   ├── nifti_reader.py      NiBabel NIfTI-1/NIfTI-2 reader
    │   ├── trk_reader.py        NiBabel TrackVis reader
    │   └── registry.py          extension-based dispatch
    └── rendering/               Release 0.2: only package importing PyVista/VTK
        ├── properties.py        frozen VolumeProperties/TractogramProperties
        ├── conversion.py        Volume/Tractogram -> VTK datasets + reports
        ├── volume_renderer.py   one volume actor, in-place property updates
        ├── tract_renderer.py    one streamline actor, subsampling, updates
        ├── camera.py            CameraState, capture/apply, view presets
        └── scene_manager.py     dataset IDs -> renderers, render, cleanup
```

Empty placeholder packages are intentionally avoided; the desktop presentation
package arrives in Release 0.3.

## 4. Main interfaces

### Domain ports

```python
class VolumeReader(Protocol):
    @property
    def supported_suffixes(self) -> tuple[str, ...]: ...
    def can_read(self, path: Path) -> bool: ...
    def read(self, path: Path) -> Volume: ...

class TractogramReader(Protocol):
    @property
    def supported_suffixes(self) -> tuple[str, ...]: ...
    def can_read(self, path: Path) -> bool: ...
    def read(self, path: Path) -> Tractogram: ...
```

### Domain entities

- `Volume(data, reference, name, metadata)` — 3D scalar array, `SpatialReference`,
  format-neutral `VolumeMetadata`. The data array is not copied. Only 3D
  volumes are accepted in 0.1; 4D images are rejected with an explicit message.
- `Streamlines(points, offsets)` — immutable flat `(M, 3)` buffer and `(S + 1,)`
  offsets. Read-only per-streamline views; `subset`, `subsample`, `lengths`,
  `bounds`.
- `Tractogram(streamlines, reference, name, metadata)` — streamlines in RAS+
  millimetres. `reference` is the header's `voxel_to_rasmm` geometry or `None`;
  it is never fabricated.
- `SpatialReference(affine, shape)` — validated, read-only voxel-to-world
  affine (RAS+ mm), cached inverse, orientation codes, spacing, shear flag,
  world bounds, affine/shape comparisons.

### Application services

- `SessionManager` — authoritative dataset collection, selection, visibility,
  loading lifecycle, and listener notifications. Publishes immutable
  `DatasetSnapshot` values, not internal mutable rows.
- `SpatialCompatibilityService` — compares a volume's affine with a
  tractogram's reference affine. Returns an `AlignmentReport` with verdict
  `compatible`, `warning`, `incompatible`, or `indeterminate`, plus structured
  issues, affine deltas, and the fraction of sampled streamline points outside
  the volume field of view.
- Use cases: `LoadVolumeUseCase`, `LoadTractogramUseCase`,
  `ValidateAlignmentUseCase`, `CloseDatasetUseCase`. They depend on ports and
  the session, not on readers.

## 5. Data flow

### Loading a dataset

```text
CLI / GUI action
   -> ReaderRegistry.volume_reader_for(path)          (infrastructure)
   -> LoadVolumeUseCase.execute(path)                 (application)
        -> SessionManager.begin_loading(...)          ADDED event, status=loading
        -> VolumeReader.read(path)                    (port)
             -> ensure format + readable file
             -> nibabel.load / np.asanyarray
             -> validate dimensions and affine
             -> Volume + VolumeMetadata
        -> SessionManager.complete_loading(id, volume) UPDATED event, status=ready
        -> on expected error: fail_loading(id, msg)    UPDATED event, status=failed
```

The placeholder entry exists before I/O starts. This is the hook the GUI uses
for a loading row and spinner; the actual background execution is added in
Release 0.5 without changing the use case contract.

### Overlay validation

```text
Volume + Tractogram
   -> ValidateAlignmentUseCase.execute(...)
   -> SpatialCompatibilityService.evaluate(...)
        affine deltas, shape consistency, FOV sampling
   -> AlignmentReport (verdict + issues)
```

`SpatialCompatibilityService` never resamples, reorients, or edits datasets.
An incompatible or indeterminate report blocks automatic overlay; the user
sees the reason and must not be shown a silently misaligned image.

### Session changes

```text
SessionManager mutation -> DatasetSnapshot(s) -> SessionEvent -> listeners
```

In 0.1 listeners are plain callables. In 0.3 a Qt adapter will marshal events
onto the GUI thread and drive the dataset panel and scene manager. The session
does not know about widgets.

## 6. Rendering architecture (Release 0.2 implemented; 0.3–0.4 planned)

Binding details are in [ADR 001](../decisions/001-rendering-engine.md).

- **Substrate:** VTK. PyVista is the high-level scene API; PyVistaQt
  `QtInteractor` embeds the 3D view in Qt (Release 0.3). Rendering lives only
  in `neuroview.infrastructure.rendering`; the optional `.[gui]` dependency
  group carries PyVista, VTK, PyVistaQt, and PySide6.
- **Implemented renderers (`infrastructure/rendering/`):**
  - `VolumeRenderer` — true 3D scalar volume rendering via one PyVista/VTK
    volume actor (`mapper="smart"`). Origin, spacing, and direction cosines
    come from the domain affine; orthogonal/oblique/flipped affines are
    preserved exactly. Sheared affines are rejected with `RenderingError`.
    Color map, scalar range, global opacity, opacity transfer function,
    interpolation (`linear`/`nearest`), shading, and visibility are updated on
    the existing actor/mapper/property objects.
  - `TractRenderer` — one `pv.PolyData` and one actor per tractogram. All
    displayed streamlines are packed into a compact point array plus line
    cells; coordinates are RAS+ world millimetres copied unchanged from the
    domain `Tractogram` (no reference transform applied). Deterministic
    subsampling uses `Streamlines.subsample`; short/non-finite streamlines are
    skipped and reported. Empty tractograms still get a removable actor.
  - `SceneManager` — maps stable dataset IDs to renderers, applies narrow
    visibility/property updates without rebuilding actors or the scene,
    handles camera reset/presets/serializable state, triggers explicit
    renders, removes datasets, and releases resources. It accepts an injected
    plotter for PyVistaQt embedding; `cleanup()` closes only owned plotters.
  - **Planned:** `SliceRenderer` — orthogonal image planes with window/level
    mapping and crosshairs, locked to anatomical axes, coordinated through a
    shared crosshair world/voxel position. Slice viewers and the Qt GUI are
    Release 0.3–0.4 work.
- **Conversion and lifetime:** `conversion.py` converts domain `Volume` and
  `Tractogram` objects to VTK/PyVista datasets. NumPy buffers are shared with
  VTK using `numpy_to_vtk(..., deep=False)` behind explicit lifetime guards
  retained by the renderer/conversion result and released on cleanup. Finite
  scalar data keeps its native dtype; non-finite voxels and undrawable
  streamlines are sanitized/skipped for display with warnings and never
  mutate the domain data.
- **Camera and render:** `camera.py` defines `CameraState` plus anatomical
  (`xy`/axial, `xz`/coronal, `yz`/sagittal) and isometric presets. Mutations
  do not auto-render; `SceneManager.render()` renders explicitly and handles
  PyVista's first-render setup for off-screen scenes. Camera controls and
  presets are exposed in the demo; later GUI controllers reuse the same
  `SceneManager` operations.

Before Release 0.2 the dependency compatibility check was explicit and has
now been verified on the development environment with Python 3.10, NumPy
1.26.4, PyVista 0.49.3, VTK 9.7.2, and PyVistaQt 0.14.2; PySide6 embedding
remains to be exercised in 0.3. If PyVistaQt cannot support a target
PySide6/Python combination, the fallback is direct VTK with an equivalent
`QVTKRenderWindowInteractor` adapter; the renderer boundaries do not change.

## 7. Threading strategy (Release 0.5, foundation in 0.1)

Binding details are in [ADR 006](../decisions/006-threading-and-rendering.md).

- File I/O, decompression, and format decoding run in Qt worker threads
  (planned: `QThreadPool` + `QRunnable` or a thin `QThread` worker).
- Workers never touch widgets, the VTK render window, or scene objects. They
  emit immutable results; queued Qt signals deliver them to the GUI thread.
- All `SessionManager` state changes happen on the GUI thread through use
  cases, or are marshalled there before touching the session.
- All VTK scene mutations and renders happen on the GUI thread.
- Cancellation is cooperative: a load token is checked between phases and
  before publishing results. Late results from cancelled loads are discarded.
- High-frequency property changes (slider drags) are coalesced and applied at
  most once per render frame; only the affected actor/mapper is updated.

Release 0.1 use cases are synchronous so they can be tested deterministically.
The `LOADING` status and event contract are already present.

## 8. Coordinate system policy

Binding details are in [ADR 004](../decisions/004-coordinate-system-policy.md).

| Concept | Representation in NeuroView |
| --- | --- |
| Voxel coordinates | Zero-based continuous indices `(i, j, k)`, centre of voxel 0 is `(0, 0, 0)` |
| World coordinates | RAS+ millimetres, shared by all datasets |
| NIfTI affine | `voxel index -> RAS+ mm`, chosen by NiBabel (sform if code > 0, else qform, else fallback) |
| TRK streamlines | Stored by the format in RAS+ mm; kept unchanged |
| TRK reference | Header `voxel_to_rasmm` affine + declared dimensions; `None` if missing/unusable |
| LPS | Converted explicitly with `ras_to_lps` / `lps_to_ras` only at file boundaries that require it |

Rules:

1. The affine is authoritative. Matching dimensions or filenames prove nothing.
2. Affines are compared component-wise with tolerances in millimetres
   (default `atol = 1e-3 mm`, `rtol = 1e-5`).
3. Shape mismatches with matching affines are warnings, not incompatibilities;
   coordinates still align.
4. Missing reference geometry produces `indeterminate`, never a guessed
   alignment.
5. NeuroView does not silently reorient or resample data to force alignment.
   Original affines, qform/sform codes, and matrices are preserved in metadata.
6. Internal representations are RAS+; format-specific conventions are handled
   in readers.
7. The rendering engine preserves the affine by mapping origin, spacing, and
   orthonormal direction cosines into VTK image geometry; it never applies an
   arbitrary transform to make geometry fit. Sheared affines cannot be
   represented exactly by VTK image direction cosines and are rejected with a
   `RenderingError` instructing the user to resample/reorient externally.
8. TRK streamlines are already world-space RAS+ millimetres; `TractRenderer`
   displays those coordinates unchanged regardless of the tractogram's
   reference metadata. The demo/future GUI gate overlays on
   `SpatialCompatibilityService` (`is_overlay_safe`) rather than applying a
   corrective transform.

## 9. Error handling and logging

- Expected failures raise subclasses of `NeuroViewError` carrying a concise
  `message` and optional actionable `hint`. `user_message` is safe to display.
- Third-party exceptions are caught at reader boundaries and chained
  (`raise ... from exc`) so logs retain technical detail while users see no
  traceback.
- Use cases mark the session entry `failed` with `user_message` and re-raise.
- Logging uses the `neuroview` logger hierarchy, a rotating file handler under
  the per-user application data directory, and a console handler in the CLI.
- `NEUROVIEW_DATA_DIR` overrides the per-user directory for tests and portable
  runs.

## 10. Testing strategy

| Level | Location | Scope |
| --- | --- | --- |
| Unit | `tests/unit` | Affine math, references, entities, session, use cases, compatibility, architecture rule |
| Integration | `tests/integration` | Synthetic NIfTI/TRK files through NiBabel, reader registry, full load pipeline, CLI |
| Rendering | `tests/rendering` | Headless volume/streamline conversion, geometry, and property tests; off-screen renderer/scene/demo/resource-cleanup tests marked `rendering` |
| End-to-end | `tests/e2e` (0.3+) | GUI launch, load, overlay, slice navigation, removal |

All fixtures are generated synthetically in `tmp_path`; no external datasets
are required and no neuroimaging files are committed. When optional rendering
dependencies are not installed, `tests/rendering/` is ignored automatically so
the headless suite remains runnable with `.[dev]`; architecture and subprocess
tests verify the CLI stays independent of the graphics stack.

## 11. Extending the data layer

Adding a format (for example NRRD, TCK, or DICOM in a later release):

1. Implement `VolumeReader` or `TractogramReader` in
   `infrastructure/readers/`.
2. Convert to the existing domain entity; do not leak format types into
   `domain` or `application`.
3. Add the suffixes to the reader registry defaults (or register explicitly in
   the composition root).
4. Add synthetic round-trip and malformed-file integration tests.

Adding segmentation masks or surface meshes later should introduce new domain
entities (`LabelVolume`, `Surface`) and new renderer components rather than
overloading `Volume` or `Tractogram`. The session's `DatasetKind` enum and
snapshot events are the extension points.

## 12. Release 0.2 scope and known limitations

Implemented in 0.1: 3D `.nii`/`.nii.gz` and `.trk` loading, metadata
extraction, RAS+ spatial reference, flat streamline storage, session
management, alignment validation, CLI inspection, tests, logging, and
documentation.

Implemented in 0.2: domain-to-VTK volume/tractogram conversion with geometry
and lifetime guards, `VolumeRenderer`, `TractRenderer`, `SceneManager`,
camera reset/presets/state, `neuroview-demo` interactive and off-screen
viewer, rendering test suite and import-boundary tests, and initial synthetic
benchmarks. See [rendering.md](../user_guide/rendering.md) for usage,
coordinate handling, benchmark observations, and detailed limitations.

Not yet implemented (by roadmap): Qt desktop GUI and slice viewers (0.3–0.4),
background loading and progress/cancellation (0.5), packaging, DICOM/NRRD/TCK
segmentation masks/surfaces, 4D time-series handling, resampling/
reorientation, and dataset conversion. Sheared volume affines are explicitly
unsupported for rendering in 0.2.
