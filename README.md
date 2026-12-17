# NeuroView

**A scientific desktop workstation for inspecting NIfTI volumes and
tractography.**

NeuroView is being built as a production-oriented neuroimaging application:
strict spatial correctness, a modular Clean Architecture, efficient rendering
of large datasets, meaningful tests, and a distinctive dark workstation UI.

> **Current status: Release 0.2 — Independent 3D Rendering Engine.**
> Release 0.1 data infrastructure is complete, and Release 0.2 adds true 3D
> volume rendering, single-actor streamline rendering, scene management,
> camera controls, an off-screen/interactive rendering demo, rendering tests,
> and initial benchmarks. The PySide6 desktop GUI is the next milestone
> (Release 0.3).

## What works today

- **NIfTI reader** (`.nii`, `.nii.gz`, 3D scalar volumes) via NiBabel:
  preserves dtype and affine, applies header scaling, records qform/sform
  codes and the chosen affine source, rejects malformed/4D files with clear
  errors.
- **TRK reader** (`.trk`) via NiBabel: stores streamlines in a single flat,
  immutable buffer, extracts header metadata, and retains the header's
  `voxel_to_rasmm` reference geometry without inventing missing transforms.
- **Spatial system**: validated 4x4 affines, RAS+ millimetre world space,
  voxel↔world↔voxel transformations, voxel↔voxel between references,
  orientation codes, spacing, shear detection, world bounds, RAS/LPS helpers.
- **Spatial compatibility validator**: compares a tractogram's reference
  affine with a volume affine and returns `compatible`, `warning`,
  `incompatible`, or `indeterminate` with explained, actionable findings. It
  never auto-aligns or resamples data.
- **Dataset/session manager**: multiple datasets, unique IDs, loading /
  ready / failed states, visibility, selection, immutable snapshots, and
  events with no Qt dependency.
- **Use cases**: load volume, load tractogram, validate alignment, close
  dataset — all depending on ports, not concrete readers.
- **Headless CLI** (`neuroview inspect`) to load a volume, a tractogram, or
  validate an overlay, with text or JSON output.
- **3D rendering engine** (Release 0.2, `infrastructure.rendering`):
  - `VolumeRenderer` — true 3D scalar volume rendering via VTK/PyVista with
    affine-preserving geometry, color maps, scalar ranges, opacity transfer
    functions, interpolation modes, shading, and in-place property updates.
  - `TractRenderer` — all displayed streamlines packed into one polydata and
    one actor, preserving RAS+ world coordinates, with deterministic
    subsampling, geometry reports/warnings, and narrow property updates.
  - `SceneManager` — dataset-ID-to-renderer mapping, visibility, narrow
    property updates, camera reset/presets/state, explicit render, removal,
    and idempotent resource cleanup. Accepts an injected plotter for future
    PyVistaQt embedding.
  - `render_demo` (`neuroview-demo`) — a standalone developer viewer that
    loads a NIfTI volume and optional validated TRK overlay, with mouse/keyboard
    camera controls and off-screen PNG rendering. This is not the final GUI.
- **Rendering tests and benchmarks**: headless conversion/property tests,
  off-screen graphics-context tests marked `rendering`, architecture/import
  boundary checks, and `benchmarks/benchmark_rendering.py`.
- **Quality gates**: pytest unit/integration/rendering/architecture suite,
  Ruff lint/format, mypy, and GitHub Actions CI (headless and rendering jobs).

## Installation

Requirements: Python 3.10+ (tested on 3.10), pip.

```bash
git clone https://github.com/karimhassan-808/NeuroView.git
cd NeuroView

# Core data layer + development tools (headless)
python -m pip install -e ".[dev]"

# Rendering engine and demo (Release 0.2)
python -m pip install -e ".[dev,gui]"
```

Optional dependency groups declared in `pyproject.toml`:

- `.[gui]` — PyVista, VTK, PyVistaQt, and PySide6 (rendering in 0.2; Qt GUI
  embedding in 0.3)
- `.[gui-dev]` — GUI stack plus pytest-qt (0.3)
- `.[tractography]` — DIPY for future tractography processing

No GUI or rendering package is required to install, test, or run the Release
0.1 data layer and `neuroview` CLI. Install `.[gui]` for rendering and the
`neuroview-demo` command.

## Quick start

```bash
# Inspect an MRI volume
neuroview inspect T1.nii.gz

# Inspect a tractogram
neuroview inspect WholeBrain.trk

# Validate a tractography overlay against a volume
neuroview inspect T1.nii.gz --trk WholeBrain.trk

# Machine-readable output
neuroview inspect T1.nii.gz --trk WholeBrain.trk --json

# Or run without installing the console script
python -m neuroview inspect T1.nii.gz --trk WholeBrain.trk
```

### Rendering demo (Release 0.2)

After installing `.[dev,gui]`:

```bash
# Interactive 3D volume view (mouse: rotate/pan/zoom)
neuroview-demo T1.nii.gz

# Volume + TRK overlay (displayed only when alignment validation is safe)
neuroview-demo T1.nii.gz --trk WholeBrain.trk

# Off-screen screenshot for automation
neuroview-demo T1.nii.gz --trk WholeBrain.trk \
    --off-screen --output render.png --width 1024 --height 768
```

Keys in the interactive window: `r` reset camera, `i` isometric, `1` axial,
`2` coronal, `3` sagittal. The demo is a standalone developer viewer, not the
final desktop GUI. See [docs/user_guide/rendering.md](docs/user_guide/rendering.md)
for the rendering API, coordinate handling, and limitations.

Example text output:

```text
Volume: T1.nii.gz
  Shape: 256 x 256 x 176
  Voxel spacing: 1.000 x 1.000 x 1.000 mm
  Orientation: RAS
  Data type: float32
  Voxel count: 11,534,336
  World bounds: [-128.00, -128.00, -88.00] .. [127.00, 127.00, 87.00] mm
  Intensity range: 0.000 .. 1450.000
  Format: NIfTI (sform)

Alignment: INCOMPATIBLE
  Spatial references are incompatible. The overlay is disabled to avoid showing incorrect anatomy.
  Origin offset: 4.000 mm
  Largest affine element difference: 4.000000 mm
  [error] affine_mismatch: The tractogram reference affine does not match the volume affine. ...
```

See [docs/user_guide/cli.md](docs/user_guide/cli.md) for full CLI details.

## Architecture

NeuroView follows Clean Architecture with Dependency Inversion:

```text
presentation (0.3+)  ->  application  ->  domain  <-  infrastructure
                              ^                          |
                              +------ composition root --+
                                  (neuroview.main)
```

- **Domain** — pure neuroimaging concepts and rules: `Volume`,
  `Tractogram`, `Streamlines`, `SpatialReference`, affine transforms, reader
  ports. Depends only on the standard library, NumPy, and `shared`.
- **Application** — use cases, `SessionManager`, session events,
  `SpatialCompatibilityService`. No Qt, VTK, or NiBabel imports.
- **Infrastructure** — NiBabel NIfTI/TRK readers, reader registry, and the
  Release 0.2 rendering engine (VTK/PyVista conversion, volume/tract
  renderers, scene manager).
- **Presentation** — PySide6 windows, viewers, controllers, and styling
  (Release 0.3).
- **Shared** — exceptions, configuration constants, logging setup.
- **Composition roots** — `neuroview.main` wires the headless CLI;
  `neuroview.render_demo` wires the Release 0.2 demo with lazy rendering
  imports. Presentation code does not import VTK/PyVista outside
  infrastructure.

The dependency rule is enforced by automated tests that parse imports of
`domain`, `application`, `shared`, readers, and CLI entry points, assert that
only `infrastructure.rendering` imports the graphics stack, and verify via
subprocess that the headless CLI still works when PyVista/VTK/PySide6 imports
are blocked. See [docs/user_guide/rendering.md](docs/user_guide/rendering.md)
for the rendering pipeline and coordinate policy details.

Further reading:

- [Architecture overview](docs/architecture/overview.md)
- [Rendering engine and demo guide](docs/user_guide/rendering.md)
- [CLI guide](docs/user_guide/cli.md)
- [Architecture Decision Records](docs/decisions/README.md)
  - [001 — Rendering Engine Selection](docs/decisions/001-rendering-engine.md)
  - [002 — Desktop GUI Framework](docs/decisions/002-desktop-gui-framework.md)
  - [003 — Application Architecture](docs/decisions/003-application-architecture.md)
  - [004 — Coordinate System Policy](docs/decisions/004-coordinate-system-policy.md)
  - [005 — Dataset Management](docs/decisions/005-dataset-management.md)
  - [006 — Threading and Rendering Strategy](docs/decisions/006-threading-and-rendering.md)
  - [007 — Memory Management Strategy](docs/decisions/007-memory-management.md)

## Spatial correctness

- Internal world space is **RAS+ millimetres**; voxel coordinates are
  zero-based continuous indices.
- NIfTI voxel→world geometry comes from NiBabel's `img.affine`
  (sform→qform→fallback is recorded in metadata).
- TRK streamlines are kept in the format's RAS+ world space; the header
  `voxel_to_rasmm` affine is retained separately as the reference grid.
- Overlay compatibility is **validated** before display. Matching dimensions
  or filenames are never treated as proof of alignment.
- Missing or unusable TRK reference geometry yields `indeterminate`; it is
  never replaced with an identity transform.
- Incompatible affines block automatic overlays. No arbitrary resampling,
  reorientation, or re-registration is applied silently.
- Affine tolerance defaults: `atol = 1e-3 mm`, `rtol = 1e-5` (configurable via
  `CompatibilityTolerances`).

Synthetic tests cover identity, translation, rotation, axis flips, permuted
axes, spacing, oblique and sheared affines, voxel↔world round trips,
reference compatibility, TRK/NIfTI alignment, and mismatch detection.

## Testing and quality

```bash
python -m pytest                     # headless + rendering tests if stack installed
python -m pytest tests/unit          # domain, application, architecture
python -m pytest tests/integration   # synthetic NIfTI/TRK files, CLI, import blockers
python -m pytest tests/rendering     # rendering tests (needs .[gui] + graphics context)
python -m pytest -m "not rendering"  # conversion/property tests without a window
python -m ruff check src tests benchmarks
python -m ruff format --check src tests benchmarks
python -m mypy
```

When the optional rendering stack is not installed, `tests/rendering/` is
ignored automatically, so the headless suite stays runnable with `.[dev]`.
Graphics-context tests are marked `rendering` and run off-screen; Linux CI
uses Xvfb. Test fixtures are generated synthetically at test time; no external
or clinical datasets are required or committed. Neuroimaging file extensions
are excluded in `.gitignore`.

## Repository layout

```text
NeuroView/
├── src/neuroview/
│   ├── main.py                 CLI + headless composition root
│   ├── render_demo.py          Release 0.2 rendering demo (lazy imports)
│   ├── domain/                 entities, spatial, interfaces
│   ├── application/            session, services, use_cases
│   ├── infrastructure/
│   │   ├── readers/            NiBabel NIfTI/TRK readers, registry
│   │   └── rendering/          conversion, properties, renderers, scene, camera
│   └── shared/                 exceptions, config, logging
├── tests/
│   ├── unit/
│   ├── integration/
│   └── rendering/              conversion/property + marked graphics tests
├── benchmarks/
│   └── benchmark_rendering.py  initial rendering performance/memory harness
├── docs/
│   ├── architecture/
│   ├── decisions/
│   └── user_guide/
├── .github/workflows/ci.yml
├── pyproject.toml
└── README.md
```

## Roadmap

| Release | Scope | Status |
| --- | --- | --- |
| **0.1 Core Infrastructure** | Domain models, spatial system, NIfTI/TRK readers, validation, session, CLI, tests, ADRs | **Complete** |
| **0.2 Visualization Engine** | `VolumeRenderer`, `TractRenderer`, `SceneManager`, camera controls, rendering tests, demo, benchmarks | **Complete** |
| 0.3 Desktop GUI | PySide6 main window, branding/theme, dataset explorer, 3D viewer, properties, file dialogs | Next |
| 0.4 Integrated Neuroimaging | MRI/TRK overlays, compatibility UX, three synchronized slice viewers, visualization controls | Planned |
| 0.5 Performance & Reliability | Background loading, progress/cancellation, resource cleanup, benchmarks | Planned |
| 1.0 Release Candidate | Full test coverage, docs, packaging (PyInstaller), CI/CD, final polish | Planned |

## Known limitations (0.2)

- 3D scalar volumes only; 4D time series are rejected, not squeezed.
- `.nii`, `.nii.gz`, and `.trk` only. DICOM, NRRD, TCK, segmentation masks,
  and surface meshes are future work.
- `.nii.gz` volumes must be fully decompressed in memory.
- Volume rendering requires an orthonormal affine; sheared volumes are
  rejected with an explicit error rather than approximated. Resample/reorient
  external to NeuroView before display.
- Non-finite voxels and undrawable streamlines are sanitized/skipped for
  display with warnings; domain data is not mutated.
- The 0.2 demo is a minimal developer viewer, not the final GUI; slice viewers,
  transfer-function editing widgets, per-streamline scalar coloring, and Qt
  integration arrive in later releases.
- Resampling, reorientation, and dataset export/conversion are intentionally
  not implemented.
- Initial rendering benchmarks cover synthetic data and basic operations;
  profiling on real datasets and memory optimization are scheduled for
  Release 0.5 (design decisions in ADRs 006–007, concrete memory behavior in
  ADR 007).

## Development workflow

- Branches: `main`, `develop`, `feature/*`, `fix/*`.
- CI runs Ruff, mypy, packaging verification, and pytest on Python 3.10 and
  3.12 across Ubuntu and Windows.
- Do not commit neuroimaging datasets, caches, build artifacts, or
  environments; see `.gitignore`.
