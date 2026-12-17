# Rendering Engine and Demo (Release 0.2)

Release 0.2 adds an independent 3D rendering engine for volumes and
tractograms. It reuses the Release 0.1 domain entities, spatial rules,
readers, session use cases, and alignment validation without rebuilding them.
It does **not** include the PySide6 desktop GUI; that remains Release 0.3.

The rendering code lives only in
`src/neuroview/infrastructure/rendering/`. The domain, application, shared,
reader, and headless CLI packages never import PyVista, VTK, PyVistaQt, or
PySide6. PyVista/VTK/PySide6 are declared in the optional `.[gui]` dependency
group.

```bash
# Headless data layer / CLI only
python -m pip install -e ".[dev]"

# Rendering engine + demo (Release 0.2)
python -m pip install -e ".[dev,gui]"
```

## Architecture

```text
Volume (domain) ────► convert_volume ───► pv.ImageData ──► VolumeRenderer ──► pv.Volume actor
                                                               │
Tractogram (domain) ─► convert_tractogram ► pv.PolyData ─► TractRenderer ─────► pv.Actor
                                                               │
                                                               ▼
                                                        SceneManager
                                             dataset_id -> renderer / actor / bounds
                                             camera presets, render, remove, cleanup
```

| Component | Module | Responsibility |
| --- | --- | --- |
| `VolumeRenderer` | `rendering/volume_renderer.py` | Owns one PyVista volume actor built from a domain `Volume`; applies color maps, scalar ranges, opacity transfer functions, interpolation, shading, visibility; updates the existing actor/mapper/properties in place. |
| `TractRenderer` | `rendering/tract_renderer.py` | Owns one actor built from a domain `Tractogram`; all streamlines are packed into one `pv.PolyData`. Updates color, line width, visibility, and deterministic streamline subsampling. |
| `SceneManager` | `rendering/scene_manager.py` | Maps stable dataset IDs to renderers and actors, dispatches narrow property/visibility updates, removes datasets, manages camera reset/presets/state, triggers renders, and releases resources. |
| Conversion | `rendering/conversion.py` | Pure domain-to-VTK conversion with `VolumeConversion`, `TractogramConversion`, and `GeometryReport` results. |
| Properties | `rendering/properties.py` | Frozen, validated `VolumeProperties` and `TractogramProperties` plus partial-update helpers. |
| Camera | `rendering/camera.py` | `CameraState`, capture/apply, anatomical and isometric view presets. |

`SceneManager` accepts an optional injected `pv.Plotter` (useful for
PyVistaQt in 0.3 and for tests). It creates an off-screen or on-screen plotter
when none is injected. Mutating methods (`add_volume`, `add_tractogram`,
`remove_dataset`, `set_visibility`, `update_volume_properties`,
`update_tract_properties`) do not auto-render; call `render()` explicitly.
`cleanup()` is idempotent, removes all actors, and closes only a plotter that
`SceneManager` created itself. The manager also supports `with` blocks.

### Public scene operations

```python
from neuroview.infrastructure.rendering import (
    SceneManager,
    TractogramProperties,
    VolumeProperties,
)

with SceneManager(off_screen=True, window_size=(1024, 768)) as scene:
    scene.add_volume("volume", volume, {"colormap": "viridis", "opacity": 0.8})
    scene.add_tractogram(
        "tracts",
        tractogram,
        TractogramProperties(color="#ff6600", line_width=2.0, max_streamlines=50_000),
    )
    scene.update_volume_properties("volume", {"interpolation": "nearest"})
    scene.update_tract_properties("tracts", {"visible": False})
    scene.set_visibility("tracts", True)
    scene.reset_camera()
    scene.render()
    # scene.remove_dataset("tracts") / scene.clear() / scene.cleanup()
```

Errors are explicit:

| Condition | Exception |
| --- | --- |
| Unknown dataset ID | `DatasetNotFoundError` |
| Duplicate ID, invalid ID, wrong dataset kind for an operation, invalid visibility value | `DatasetValidationError` |
| Invalid rendering property, unsupported geometry (for example a sheared volume affine), conversion/upload failure | `RenderingError` |

`renderer_for(id)` exposes the `VolumeRenderer` or `TractRenderer` for
inspection; `actor_for(id)`, `bounds_for(id)`, and `warnings_for(id)` expose
the scene state without leaking VTK types into application/domain code.

### Renderer properties

`VolumeProperties` (all frozen/validated):

| Field | Default | Meaning |
| --- | --- | --- |
| `visible` | `True` | Actor visibility. |
| `colormap` | `"gray"` | PyVista/Matplotlib colormap name (`"viridis"`, `"hot"`, ...). |
| `scalar_range` | `None` | Explicit `(low, high)` window; `None` derives it from the converted volume. |
| `opacity` | `1.0` | Global opacity multiplier in `[0, 1]`. |
| `opacity_transfer` | `"linear"` | Preset `"linear"`/`"sigmoid"` or normalized `((fraction, alpha), ...)` control points. |
| `interpolation` | `"linear"` | Volume sampling: `"linear"` or `"nearest"`. |
| `shade` | `False` | Enable VTK volume shading. |

`TractogramProperties`:

| Field | Default | Meaning |
| --- | --- | --- |
| `visible` | `True` | Actor visibility. |
| `color` | `(0.95, 0.55, 0.2)` | RGB triple in `[0, 1]` or PyVista color name/hex string. |
| `line_width` | `1.5` | Line width in pixels (> 0). |
| `max_streamlines` | `None` | Optional deterministic display cap via `Streamlines.subsample`; `None` shows all. |

Updates accept either a full frozen properties object or a partial mapping of
field names. Unknown names and invalid values raise `RenderingError` before
the existing actor is mutated. Volume property updates reuse the same actor,
mapper, and image; tract color/line-width/visibility updates reuse the same
actor and polydata. Changing only `max_streamlines` replaces the mapper input
with a newly subsampled polydata while keeping the actor.

## Volume conversion and coordinate handling

- The volume affine is the authoritative voxel-to-world transform (RAS+
  millimetres, voxel-centre convention). `convert_volume` derives VTK
  `origin`, `spacing` (voxel axis lengths), and an orthonormal direction
  matrix from it and creates `pv.ImageData(dimensions=shape, spacing=...,
  origin=..., direction_matrix=...)`.
- Orthogonal affines are displayed exactly, including translations, oblique
  rotations, permuted axes, and axis flips/reflections. VTK image point `id`
  maps to `(i, j, k)` and its world position equals
  `volume.voxel_to_world([i, j, k])`; actor/image bounds equal the domain
  volume's world bounds.
- **Sheared affines are rejected** with a `RenderingError` explaining that
  VTK image direction cosines cannot represent shear exactly. NeuroView never
  silently approximates sheared geometry; resample or reorient such volumes
  in an external preprocessing tool first.
- Numeric volumes are flattened in VTK's x-fastest (Fortran) order. Finite
  data keeps its native dtype (`int16`, `int32`, `float32`, `float64`, ...),
  avoiding a needless float conversion. Floating data with NaN/Inf has
  non-finite voxels replaced by the minimum finite intensity for rendering so
  ray casting is not corrupted; the replacement count is reported in
  `VolumeConversion.nonfinite_replaced` and in `renderer.warnings`. The
  original domain data is unchanged.
- A volume with no finite intensities renders as a zero-valued `float32`
  field with range `(0, 1)` and a warning. A constant finite volume expands
  its display range by ±0.5 and reports a warning.
- NumPy buffers are shared with VTK using `numpy_to_vtk(..., deep=False)`
  behind an explicit lifetime guard: the conversion result retains the
  buffers and attaches references to the PyVista dataset. Cleanup drops both
  the conversion and the mapper input.

## Tractogram conversion and coordinate handling

- TRK streamlines are already in RAS+ world millimetres per the format.
  `convert_tractogram` copies the world coordinates unchanged; it never
  applies the tractogram's reference affine or any other transform. The
  separate `SpatialReference` remains metadata for alignment validation.
- All displayed streamlines are packed into one `vtkPolyData`: one compact
  `(N, 3)` point array and one `vtkCellArray` containing every polyline cell
  (offsets + sequential connectivity). A tractogram therefore uses one
  polydata and one actor, not one actor per streamline.
- Deterministic subsampling (`max_streamlines`) uses the domain
  `Streamlines.subsample` before packing. The source tractogram is not
  mutated. `GeometryReport` records the source count, displayed count/points,
  skipped counts, and whether subsampling occurred.
- Streamlines with fewer than two points cannot form line cells and are
  skipped. Any streamline containing a non-finite point is skipped so the
  display geometry stays finite. Both are counted and reported as warnings
  in `GeometryReport`/`renderer.warnings` rather than failing the whole
  tractogram.
- `float32` and `float64` coordinates are kept as-is. Other floating widths
  (for example `float16`) are converted to `float32` with a warning.
- A tractogram with no displayable geometry (empty or all streamlines
  skipped) still gets an empty `pv.PolyData` and a removable/updatable actor.
  Its reported bounds are `None`; no sentinel VTK bounds leak to callers.

## Overlay policy

`SceneManager` renders whatever it is asked to add; it does not validate
spatial compatibility itself. In the demo (and future GUI), the existing
`ValidateAlignmentUseCase` and `SpatialCompatibilityService` decide whether an
overlay may be shown automatically. The demo displays a `--trk` tractogram
only when the report's `is_overlay_safe` is true (`COMPATIBLE` or `WARNING`);
`INCOMPATIBLE` and `INDETERMINATE` results are printed and the volume is shown
alone. No arbitrary transforms are applied to force an overlay.

## Running the demo

Install the optional rendering dependencies, then run the standalone demo
command (it is deliberately not the final GUI):

```bash
neuroview-demo path/to/T1.nii.gz
neuroview-demo path/to/T1.nii.gz --trk path/to/WholeBrain.trk

# Off-screen screenshot (no visible window)
neuroview-demo path/to/T1.nii.gz --trk path/to/WholeBrain.trk \
    --off-screen --output render.png --width 1024 --height 768

# Useful display options
neuroview-demo path/to/T1.nii.gz --colormap viridis --opacity 0.8 \
    --tract-color "#ff6600" --tract-line-width 2.0 --max-streamlines 50000
```

- The demo reuses `default_registry()`, `LoadVolumeUseCase`,
  `LoadTractogramUseCase`, `ValidateAlignmentUseCase`, and the rendering
  components. It does not bypass readers or spatial validation.
- Mouse controls: left rotate, middle pan, right zoom. Keys: `r` reset
  camera, `i` isometric, `1` axial (xy), `2` coronal (xz), `3` sagittal (yz).
- `--output PATH` implies `--off-screen`; the screenshot is saved as a PNG.
  `--off-screen` without `--output` renders and reports success.
- Rendering imports are lazy. Running `neuroview` or `neuroview-demo --help`
  does not require the rendering stack; running the demo without it prints an
  actionable `pip install -e '.[gui]'` message and exits with code 2.
- Invalid widths/heights, missing files, and malformed datasets report a
  concise error and exit with code 2; unexpected failures exit with code 1.

## Benchmarks

`benchmarks/benchmark_rendering.py` is the initial, reproducible benchmark
harness for the rendering path. It synthesizes a volume and tractogram in
memory (no external datasets), times conversions, actor creation, fresh
scene first render, steady render, and narrow property updates, and probes
memory with process RSS and `tracemalloc`.

```bash
python benchmarks/benchmark_rendering.py
python benchmarks/benchmark_rendering.py --json
python benchmarks/benchmark_rendering.py --repeats 3 --volume-shape 128 128 64 \
    --streamlines 20000 --points-per-streamline 50
```

Example baseline run on the development machine (Windows 10, Python 3.10.0,
PyVista 0.49.3, VTK 9.7.2, NumPy 1.26.4; synthetic 128×128×64 float32 volume
= 4.0 MiB, 20,000 streamlines × 50 points = 1,000,000 points = 11.4 MiB;
3 repeats, off-screen 1024×768):

| Benchmark | Median |
| --- | ---: |
| Volume → `ImageData` conversion | 4.6 ms |
| Tractogram → `PolyData` conversion | 4.9 ms |
| Volume actor creation (`VolumeRenderer.add`) | 148 ms |
| Tractogram actor creation (`TractRenderer.add`) | 5.6 ms |
| Volume property update (existing actor) | 0.08 ms |
| Tractogram property update (existing actor) | 0.08 ms |
| Fresh scene first render (volume + tract) | 1056 ms |
| Same scene second render | 920 ms |
| Memory: volume conversion RSS delta / tracemalloc peak | +4.0 MiB / 5.0 MiB |
| Memory: tractogram conversion RSS delta / tracemalloc peak | +7.6 MiB / 8.1 MiB |
| Memory: scene setup RSS delta / tracemalloc peak | +13.6 MiB / 12.2 MiB |

These are baseline observations, not performance targets: the off-screen
render numbers are dominated by the local OpenGL/software rasterizer and will
vary strongly with GPU, driver, and environment. No premature optimization
(caching, level-of-detail heuristics, multithreaded upload) was added in 0.2;
Release 0.5 will profile real datasets and optimize from measurements.

## Known limitations (0.2)

- Volume rendering requires an orthonormal (orthogonal, possibly rotated or
  reflected) affine; sheared volumes are rejected rather than approximated.
- Only 3D scalar volumes from Release 0.1 are supported; 4D/time series,
  segmentation masks, surfaces, and non-NIfTI/TRK formats remain future work.
- Non-finite voxels and unsupported/undrawable streamlines are sanitized or
  skipped for display with warnings; the source domain data is never changed.
- The renderer supports scalar volume display only; there is no per-streamline
  scalar/color mode, glyph/ROI rendering, slice viewer, transfer-function
  editor widget, or persistent scene cache yet.
- `TractRenderer` supports deterministic subsampling only; arbitrary
  filtering/level-of-detail policy is planned after measurements.
- Off-screen rendering depends on the platform's VTK/OpenGL setup. Headless
  Linux CI runs rendering tests under Xvfb; interactive window display is not
  exercised by automated tests.
- The demo is a minimal developer viewer, not the final GUI; it opens one
  scene and has fixed key bindings. The desktop workstation is Release 0.3.
- Synthetic benchmarks cover conversion and initial rendering only; large
  real tractograms, GPU memory use, and multi-dataset scenes have not been
  systematically benchmarked yet.
