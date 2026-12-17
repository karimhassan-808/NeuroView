# NeuroView

**A scientific desktop workstation for inspecting NIfTI volumes and
tractography.**

NeuroView is being built as a production-oriented neuroimaging application:
strict spatial correctness, a modular Clean Architecture, efficient rendering
of large datasets, meaningful tests, and a distinctive dark workstation UI.

> **Current status: Release 0.1 — Core Infrastructure.**
> The data layer, readers, spatial validation, session management, CLI,
> tests, and architecture documentation are implemented and verified. The 3D
> rendering engine and desktop GUI are the next milestones (0.2–0.3) and are
> not part of 0.1.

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
- **Quality gates**: pytest unit/integration/architecture suite, Ruff
  lint/format, mypy, and GitHub Actions CI.

## Installation

Requirements: Python 3.10+ (tested on 3.10), pip.

```bash
git clone https://github.com/karimhassan-808/NeuroView.git
cd NeuroView

# Core data layer + development tools
python -m pip install -e ".[dev]"
```

Optional dependency groups declared in `pyproject.toml` for upcoming
releases:

- `.[gui]` — PySide6, PyVista, PyVistaQt, VTK (0.2/0.3)
- `.[gui-dev]` — GUI stack plus pytest-qt (0.3)
- `.[tractography]` — DIPY for future tractography processing

No GUI or rendering package is required to install, test, or run Release 0.1.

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
- **Infrastructure** — NiBabel NIfTI/TRK readers, reader registry; rendering
  and storage adapters in later releases.
- **Presentation** — PySide6 windows, viewers, controllers, and styling
  (Release 0.3).
- **Shared** — exceptions, configuration constants, logging setup.
- **Composition root** — `neuroview.main` wires concrete adapters at the
  application edge.

The dependency rule is enforced by an automated test that parses imports of
`domain`, `application`, and `shared`.

Further reading:

- [Architecture overview](docs/architecture/overview.md)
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
python -m pytest                 # all tests
python -m pytest tests/unit      # domain, application, architecture
python -m pytest tests/integration  # synthetic NIfTI/TRK files, CLI
python -m ruff check src tests
python -m ruff format --check src tests
python -m mypy
```

Test fixtures are generated synthetically at test time; no external or
clinical datasets are required or committed. Neuroimaging file extensions are
excluded in `.gitignore`.

## Repository layout

```text
NeuroView/
├── src/neuroview/
│   ├── main.py                 CLI + composition root
│   ├── domain/                 entities, spatial, interfaces
│   ├── application/            session, services, use_cases
│   ├── infrastructure/         readers (rendering/storage later)
│   └── shared/                 exceptions, config, logging
├── tests/
│   ├── unit/
│   └── integration/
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
| 0.2 Visualization Engine | `VolumeRenderer`, `TractRenderer`, `SceneManager`, camera controls, rendering tests | Next |
| 0.3 Desktop GUI | PySide6 main window, branding/theme, dataset explorer, 3D viewer, properties, file dialogs | Planned |
| 0.4 Integrated Neuroimaging | MRI/TRK overlays, compatibility UX, three synchronized slice viewers, visualization controls | Planned |
| 0.5 Performance & Reliability | Background loading, progress/cancellation, resource cleanup, benchmarks | Planned |
| 1.0 Release Candidate | Full test coverage, docs, packaging (PyInstaller), CI/CD, final polish | Planned |

## Known limitations (0.1)

- 3D scalar volumes only; 4D time series are rejected, not squeezed.
- `.nii`, `.nii.gz`, and `.trk` only. DICOM, NRRD, TCK, segmentation masks,
  and surface meshes are future work.
- `.nii.gz` volumes must be fully decompressed in memory.
- No rendering or GUI yet; visualization begins in Release 0.2.
- Resampling, reorientation, and dataset export/conversion are intentionally
  not implemented.
- Profiling baselines and memory benchmarks are scheduled for Release 0.5;
  the 0.1 design decisions that enable them are documented in ADRs 006–007.

## Development workflow

- Branches: `main`, `develop`, `feature/*`, `fix/*`.
- CI runs Ruff, mypy, packaging verification, and pytest on Python 3.10 and
  3.12 across Ubuntu and Windows.
- Do not commit neuroimaging datasets, caches, build artifacts, or
  environments; see `.gitignore`.
