# NeuroView CLI (Release 0.1; unchanged in 0.2)

The `neuroview` command is headless and remains free of rendering/GUI imports
in Release 0.2 (the optional `.[gui]` stack is only needed for
`neuroview-demo`; see [rendering.md](rendering.md)). It loads datasets through
the same readers, domain entities, session manager, and spatial validator that
the desktop application will use.

## Commands

### Show version

```bash
neuroview --version
```

### Inspect a volume or tractogram

```bash
neuroview inspect path/to/T1.nii.gz
neuroview inspect path/to/WholeBrain.trk
```

The text summary reports:

- Volume: shape, voxel spacing (mm), axis codes, dtype, voxel count, world
  bounds, intensity range, format, affine source (sform/qform/fallback).
- Tractogram: streamline count, point count, dtype, reference geometry
  presence and spacing, world bounds, declared streamline count, format.

### Validate a tractography overlay against a volume

```bash
neuroview inspect path/to/T1.nii.gz --trk path/to/WholeBrain.trk
```

The summary includes an alignment report:

- `COMPATIBLE` — the TRK reference affine matches the volume affine.
- `WARNING` — affine matches, but there are header or field-of-view warnings.
- `INCOMPATIBLE` — affines differ; overlaying would be spatially incorrect.
- `INDETERMINATE` — the TRK has no usable reference geometry.

The report lists origin offset, largest affine element difference, the
fraction of sampled streamline points outside the volume field of view, and
every finding with a severity and machine-readable code.

### Machine-readable output

Add `--json` to either form:

```bash
neuroview inspect T1.nii.gz --trk WholeBrain.trk --json
```

The JSON object contains `volume`, `tractogram`, and `alignment` sections.
The alignment section includes `verdict`, `is_overlay_safe`, `summary`,
numeric deltas, and the `issues` list.

### Verbose logging

```bash
neuroview --verbose inspect T1.nii.gz
```

Debug logs go to the console and to the rotating log file under the per-user
application data directory (`%LOCALAPPDATA%\NeuroView\logs\neuroview.log` on
Windows, `~/.local/share/NeuroView/logs/neuroview.log` on Linux,
`~/Library/Application Support/NeuroView/logs/neuroview.log` on macOS).
Set `NEUROVIEW_DATA_DIR` to relocate that directory.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Command completed, including an alignment report whose verdict is `incompatible` or `indeterminate` (inspect the report in scripts). |
| `2` | Expected error: missing/empty/unsupported/corrupt file, invalid affine, or invalid command usage. |
| `1` | Unexpected internal failure; details are in the log. |

## Current limitations

- Only 3D `.nii` / `.nii.gz` volumes are supported; 4D images are rejected
  with an explanation.
- Only TrackVis `.trk` tractography is supported.
- No GUI, no resampling or reorientation. Release 0.2 adds a separate
  `neuroview-demo` rendering viewer and off-screen PNG output; see
  [rendering.md](rendering.md). The `neuroview` CLI itself stays headless and
  does not require the optional rendering dependencies.
- Uncompressed `.nii` may be memory-mapped by NiBabel; `.nii.gz` is fully
  decompressed in memory.
