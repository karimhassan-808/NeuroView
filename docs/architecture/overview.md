# NeuroView Architecture Overview

This document describes the architecture that is in place after Release 0.1
and the binding decisions for the visualization and desktop layers delivered
in later releases.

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
| Infrastructure | `neuroview.infrastructure` | NiBabel NIfTI/TRK readers, reader registry; later renderers and storage | Domain, application, shared, third-party libraries |
| Presentation | `neuroview.presentation` | PySide6 windows, views, controllers, widgets, styles; later | Application, domain, shared |
| Composition root | `neuroview.main` | Constructs concrete readers, use cases, and (later) the GUI | All layers |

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

## 3. Current module map (Release 0.1)

```text
src/neuroview/
├── main.py                      CLI entry point and composition root
├── __main__.py                  python -m neuroview
├── shared/
│   ├── config.py                constants, platform paths, tolerances
│   ├── exceptions.py            NeuroViewError hierarchy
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
    └── readers/
        ├── file_validation.py   existence, suffix, and readability checks
        ├── nifti_reader.py      NiBabel NIfTI-1/NIfTI-2 reader
        ├── trk_reader.py        NiBabel TrackVis reader
        └── registry.py          extension-based dispatch
```

Directories for the rendering, storage, and presentation layers are created
when those milestones begin; empty placeholder packages are intentionally
avoided.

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

## 6. Rendering strategy (Releases 0.2–0.4)

Binding details are in [ADR 001](../decisions/001-rendering-engine.md).

- **Substrate:** VTK. PyVista is the high-level scene API; PyVistaQt
  `QtInteractor` embeds the 3D view in Qt.
- **Independent components:**
  - `VolumeRenderer` — true GPU/ray-cast volume rendering with opacity and
    transfer functions, not a stack of slices.
  - `SliceRenderer` — orthogonal image planes with window/level mapping and
    crosshairs. Slice cameras are orthographic and locked to anatomical axes.
  - `TractRenderer` — one `vtkPolyData`/`vtkActor` per tractogram, with line
    width, color mode, visibility, and efficient point/line arrays.
  - `SceneManager` — owns the renderers, maps dataset IDs to scene objects,
    applies property updates to the affected actor only, and manages camera
    presets/reset. It does not implement file I/O or coordinate math.
- **Shared context:** 3D camera and crosshair world position are maintained by
  a small view-state object; slice viewers synchronize through the crosshair's
  voxel/world position rather than sharing cameras.

Before Release 0.2 the dependency compatibility check is explicit: Python
3.10, NumPy, VTK wheels, PyVista, PyVistaQt, and PySide6 must resolve together
on Windows and Linux. If VTK/PyVistaQt cannot support the target Python
version, the fallback is direct VTK with an equivalent `QVTKRenderWindowInteractor`
adapter; the renderer boundaries do not change.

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
| Rendering | `tests/rendering` (0.2) | Volume/tract/slice actor creation and scene updates; display-dependent tests marked |
| End-to-end | `tests/e2e` (0.3+) | GUI launch, load, overlay, slice navigation, removal |

All fixtures are generated synthetically in `tmp_path`; no external datasets
are required and no neuroimaging files are committed.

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

## 12. Release 0.1 scope and known limitations

Implemented: 3D `.nii`/`.nii.gz` and `.trk` loading, metadata extraction,
RAS+ spatial reference, flat streamline storage, session management, alignment
validation, CLI inspection, tests, logging, and documentation.

Not yet implemented (by roadmap): 3D/volume/slice rendering, Qt application,
background loading, GUI, packaging, DICOM/NRRD/TCK/segmentation/surfaces, 4D
time-series handling, resampling/reorientation, and dataset conversion.
