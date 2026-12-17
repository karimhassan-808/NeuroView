# ADR 004 — Coordinate System Policy

- Status: Accepted
- Date: 2026-12-17
- Implementation milestone: 0.1

## Context

NeuroView overlays tractography on MRI volumes. NIfTI and TrackVis files both
describe spatial geometry, but they do so through different headers and
conventions, and files that "look" related (same subject, same dimensions,
similar filenames) are frequently not aligned. Displaying a misaligned overlay
is worse than displaying no overlay: it can lead to incorrect anatomical or
clinical conclusions.

Relevant representations:

1. **Voxel coordinates** — zero-based continuous indices `(i, j, k)`; the
   centre of voxel `(0, 0, 0)` is index `(0, 0, 0)`.
2. **World coordinates** — RAS+ millimetres (x → Right, y → Anterior, z →
   Superior).
3. **NIfTI affine** — 4x4 voxel-to-world matrix. NiBabel selects sform when
   `sform_code > 0`, otherwise qform when `qform_code > 0`, otherwise the
   fallback affine derived from voxel sizes.
4. **TRK streamlines** — the TrackVis format stores streamline points in
   world RAS+ millimetres. NiBabel returns them in that space.
5. **TRK reference geometry** — the header's `voxel_to_rasmm` 4x4 affine and
   declared dimensions; this describes the voxel grid the streamlines were
   created in. It is not a transform to apply to the streamlines.
6. **LPS** — left-posterior-superior, used by DICOM and some other tools;
   related to RAS by negating x and y.

## Problem

How should NeuroView represent space internally, load NIfTI/TRK geometry, and
decide whether an overlay is valid without silently altering data?

## Decision

1. **Internal world space is RAS+ millimetres** everywhere in the domain,
   application, and rendering layers. There is one world space; datasets are
   not given private world frames.
2. **`SpatialReference`** is the only coordinate component. It wraps a
   validated 4x4 affine and optional voxel shape, precomputes the inverse and
   axis codes, and exposes the only sanctioned conversions:
   `voxel_to_world`, `world_to_voxel`, and `voxel_to_voxel`.
3. **NIfTI reading** uses NiBabel's `img.affine` as the voxel-to-world affine
   and records which header transform produced it. The original qform and
   sform matrices and codes are preserved in `VolumeMetadata`; they are never
   discarded.
4. **TRK reading** keeps streamlines in the file's RAS+ world coordinates.
   The header `voxel_to_rasmm` is stored as the tractogram's `reference`. If it
   is missing or not a valid invertible affine, `reference` is `None` and the
   reason is recorded in metadata. No identity or placeholder transform is
   invented.
5. **TRK streamlines are never transformed** by the reader or validator.
   `Tractogram` coordinates are world coordinates by definition.
6. **Alignment is validated, not assumed.** `SpatialCompatibilityService`
   compares the volume affine with the tractogram reference affine
   component-wise with tolerances in millimetres (default `atol = 1e-3 mm`,
   `rtol = 1e-5`). It returns one of four verdicts:
   - `compatible` — affines match, no warnings.
   - `warning` — affines match but dimensions disagree, the tractogram is
     empty, or most sampled streamline points lie outside the volume FOV.
   - `incompatible` — affines do not match; automatic overlay is blocked.
   - `indeterminate` — no usable tractogram reference; automatic overlay is
     blocked until the user explicitly confirms.
7. **Dimensions are not an alignment proof.** Matching shapes with different
   affines are incompatible. Matching affines with different declared
   dimensions are a warning: the affine is authoritative for coordinates, but
   the header is inconsistent.
8. **No silent transforms.** NeuroView does not auto-reorient, auto-resample,
   re-register, or permute data to make an overlay appear aligned. Any future
   conversion must be an explicit user action that produces a new dataset and
   records its provenance.
9. **LPS conversion is explicit.** `ras_to_lps` and `lps_to_ras` are available
   for future readers/writers that need LPS; the conversions are not applied
   implicitly.
10. **Affine validation** rejects wrong shapes, non-finite values, invalid
    homogeneous bottom rows, and singular linear parts. Shear is permitted and
    flagged (`has_shear`), because real files occasionally contain it.

### Alternatives considered

| Alternative | Assessment |
| --- | --- |
| Use LPS internally | Common in DICOM tools, but NIfTI and TRK both center on RAS+; converting every dataset would add unnecessary sign flips and invite errors. |
| Store each dataset in its native world frame and transform at render time | Requires carrying per-dataset transforms through every renderer and interaction, and makes crosshair/world queries ambiguous. Rejected. |
| Auto-align by resampling/permuting when affines differ | Convenient-looking, but hides serious dataset mismatch and can silently produce wrong anatomy. Rejected. |
| Compare only dimensions / voxel sizes | Insufficient: identical grids can have different origins or axis directions. Rejected. |
| Treat missing TRK reference as identity | Would make unverified data look compatible with identity-affine volumes. Rejected; missing reference is `indeterminate`. |

## Consequences

Positive:

- One coordinate vocabulary across all layers; conversion code exists in one
  place and is exhaustively tested.
- Misaligned datasets are detected before rendering with user-facing
  explanations and numeric deltas.
- Original header information remains available for auditing and future
  export.
- Synthetic landmark tests cover identity, translation, rotation, axis flips,
  spacing, permutation, round trips, and TRK/NIfTI alignment.

Negative:

- Oblique and sheared affines are preserved as-is; later renderers must
  respect them rather than assuming axis-aligned voxel grids.
- A TRK file whose streamlines were written in a non-RAS convention (rare,
  non-compliant, or mismatched with its header) cannot be detected from
  geometry alone; the reference-affine check may report compatible if the
  header claims the same grid. Users must rely on valid files.
- A strict default tolerance (`1e-3 mm`) may flag files whose header stores
  float32-rounded affines for very large coordinates; the tolerance is
  configurable via `CompatibilityTolerances` in the application service.

## Trade-offs

Strictness costs convenience for poorly authored files, but preserves
scientific integrity. The validator reports warnings rather than blocking when
coordinates still align (shape mismatch) and blocks only when the affine is
wrong or unverifiable.
