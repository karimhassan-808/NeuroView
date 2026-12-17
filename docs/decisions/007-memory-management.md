# ADR 007 — Memory Management Strategy

- Status: Accepted
- Date: 2026-12-17
- Implementation milestone: 0.1 (data layer), ongoing through 0.5

## Context

A single structural MRI can be tens to hundreds of megabytes in memory; a
4D series or multiple co-loaded volumes can exceed available RAM. Whole-brain
tractograms can contain hundreds of thousands of streamlines and millions of
points. The GPU also has separate memory limits. Python object overhead for
per-streamline lists and repeated array copies can easily dominate actual
data size.

## Problem

How should NeuroView represent, copy, cache, and release large arrays so that
memory use is predictable, rendering uploads are efficient, and the UI remains
usable with realistic datasets?

## Decision

### 1. Data ownership and copies

- Readers construct arrays once and transfer ownership to domain entities.
  `Volume` does not copy `data`; `Streamlines` takes ownership of a contiguous
  buffer and marks arrays read-only.
- No layer makes defensive copies of pixel or point arrays. Copies are made
  only when producing a genuinely new representation (e.g., `Streamlines.subset`)
  or converting dtype for a specific consumer.
- Coordinates are computed in `float64` when accuracy matters; stored image
  and point data keep their native dtype (NIfTI integer/float type, TRK
  `float32`) until a renderer explicitly needs another format.
- `Streamlines.from_list` concatenates once into a single flat `(M, 3)` buffer
  with `(S + 1,)` offsets, avoiding per-streamline Python objects. Zero-copy
  read-only views are used for iteration and NiBabel conversion.

### 2. File reading

- `.nii` files are read through NiBabel's data proxy, which may memory-map the
  file; the reader realizes the array once (`np.asanyarray`) and preserves any
  header scaling result.
- `.nii.gz` must be decompressed; memory mapping is not available for gzip
  streams. The reader therefore documents that compressed volumes require
  memory proportional to the decompressed data.
- TRK loading decodes the streamlines into one contiguous buffer. The
  intermediate NiBabel `ArraySequence` is released after conversion.
- Future readers (NRRD, DICOM, TCK) must follow the same "one canonical
  in-memory representation" rule.

### 3. Rendering memory (Releases 0.2+)

- Each tractogram uses one `vtkPolyData` and one actor, not one actor per
  streamline.
- VTK arrays may share memory with NumPy buffers only when lifetime and dtype
  are explicitly controlled (e.g., `vtkDataArray.SetVoidArray` /
  `numpy_to_vtk` with `deep=False` behind a lifetime guard). Otherwise a
  single explicit copy for upload is accepted and documented.
- Volume rendering uses GPU volume memory; textures/arrays are released when a
  dataset is removed.
- Derived representations (smoothed polylines, decimated meshes, color LUTs)
  are cached only when reuse is measured. Caches are bounded (LRU) and
  invalidated/released when the dataset is removed.

### 4. Subsampling and filtering

- The renderer may display a deterministic subsample
  (`Streamlines.subsample(max_count)`) while keeping the full data in memory
  for statistics and future filtering.
- Subsampling copies only the selected streamlines; it never mutates the
  source collection.
- Level-of-detail policy and thresholds are chosen from Release 0.5
  measurements, not guessed in advance.

### 5. Release and cleanup

- Removing a dataset from the session releases the session's reference; the
  scene manager removes actors/mappers/arrays and calls VTK cleanup for the
  removed objects. No global registry retains datasets.
- Logging and error messages never retain large arrays.
- Tests use `tracemalloc` and `psutil` for baseline measurements (actual
  benchmarks land with Release 0.5): peak memory per load, retained memory
  after removal, and memory per streamline.

### 6. Profiling before optimizing

- Loading and scene-update timings are measured with `cProfile`; memory is
  measured with `tracemalloc` (Python allocations) and `psutil` (process RSS).
- Optimizations such as memory-mapped reads, chunked uploads, or multithreaded
  decoding are introduced only when measurements identify them as bottlenecks.

### Alternatives considered

| Alternative | Assessment |
| --- | --- |
| Copy all arrays defensively | Safe against accidental mutation, but doubles peak memory for large volumes and tractograms. Rejected. |
| Convert everything to `float32` at load | Reduces memory for some files, but loses precision for `float64`/scaled data and changes values before the user inspects them. Rejected; conversion belongs at the renderer boundary. |
| One Python list/object per streamline | Simple API, but high object overhead and slow renderer upload. Rejected in favour of flat buffers. |
| Always memory-map inputs | Works for uncompressed `.nii`, but not `.nii.gz`; mmap does not reduce total memory once the full array is realized. Rejected as a universal solution. |
| Cache rendered meshes indefinitely | Speeds up repeated views but retains GPU/CPU memory for hidden datasets; unbounded cache risks exhaustion. Rejected; bounded, invalidated caches only. |

## Consequences

Positive:

- Memory use is close to the size of the canonical data plus renderer
  representations.
- Flat streamline buffers are efficient for NumPy operations and VTK uploads.
- Removal semantics are explicit and testable.
- Data types and values are preserved for scientific inspection.

Negative:

- Entities are immutable/read-only by convention and enforcement; callers must
  not expect to mutate `Volume.data` or `Streamlines.points` in place.
- Large `.nii.gz` files still require full decompressed memory; users may need
  to convert to `.nii` or reduce image size.
- Zero-copy sharing with VTK requires careful lifetime management, which is
  encapsulated in renderer components.

## Trade-offs

We prioritize preserving data fidelity and avoiding needless copies, accepting
that the code must be disciplined about ownership and read-only arrays.
Performance work in Release 0.5 will be driven by measurements rather than
speculative caching or parallelism.
