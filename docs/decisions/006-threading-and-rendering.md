# ADR 006 — Threading and Rendering Strategy

- Status: Accepted
- Date: 2026-12-17
- Implementation milestone: 0.5 (use cases are synchronous in 0.1)

## Context

Loading large NIfTI volumes (especially `.nii.gz`) and TRK files can take
seconds and consume significant memory. The GUI must remain responsive, show
progress, report errors, and ideally cancel a load. At the same time, Qt
widgets and VTK render windows have thread affinity: touching them from worker
threads causes crashes, corrupted GPU state, or intermittent failures.

## Problem

How should file loading, session updates, and VTK scene changes be split across
threads without violating Qt/VTK threading rules or leaking concurrency into
the domain and application layers?

## Decision

1. **Workers do I/O and decoding only.** In Release 0.5, loading runs through
   Qt's thread pool (`QThreadPool` + `QRunnable` or a thin `QThread` worker).
   A worker calls an existing use case/reader assembly but does not touch
   widgets, VTK objects, or the render window.
2. **The GUI thread owns Qt and VTK.** All `SessionManager` mutations that are
   observed by the UI, all widget updates, and all VTK scene construction,
   property updates, and renders happen on the GUI thread. Background workers
   return immutable results via queued Qt signals.
3. **Load orchestration lives in the presentation/application boundary.**
   Worker completion is delivered to a controller on the GUI thread. The
   controller then completes/fails the session entry, updates dialogs/status,
   and triggers rendering. Workers never call `SessionManager` directly.
4. **Progress and cancellation are cooperative.**
   - A load reports coarse phases (validating, reading, decoding, building
     geometry) through a progress callback that is thread-safe and marshalled
     to the UI via signals.
   - A cancellation token is checked between phases and after I/O completes.
     If cancelled, the result is discarded and the placeholder entry is
     removed.
   - Readers that cannot report fine-grained progress still report phase
     transitions; no fake percentage is shown.
5. **Only the affected rendering object is updated.** Property changes
   (opacity, window/level, color, line width, visibility, slice index) mutate
   the corresponding VTK mapper/actor/property and request a render. Full scene
   reconstruction is reserved for dataset add/remove.
6. **High-frequency UI events are coalesced.** Slider and drag events update
   cheap state immediately and schedule at most one scene update/render per
   frame (or per short timer tick). The latest value wins.
7. **Frame-loop policy.** Interaction requests a render; there is no always-on
   render timer while idle. Frame-rate measurements (Release 0.5) use a
   controlled interaction/benchmark harness.
8. **GIL and VTK.** VTK releases the GIL during many rendering operations;
   NumPy releases it for large array operations. We do not add multiprocessing
   or GPU-level concurrency unless measurements show a bottleneck that the
   worker-pool model cannot address.
9. **Release 0.1 compatibility.** The 0.1 use cases are synchronous.
   `SessionManager` already models `LOADING` placeholders and thread-safe
   mutation, so adding the Qt worker layer does not change domain or use-case
   semantics.

### Alternatives considered

| Alternative | Assessment |
| --- | --- |
| Load on the GUI thread | Simplest, but freezes the UI on large `.nii.gz`/TRK files. Rejected for Release 0.5. |
| `asyncio` + qasync | Adds an event-loop bridge and still needs threads for blocking NiBabel/NumPy I/O; not a natural fit with Qt. |
| Worker thread renders the scene | Violates VTK/Qt affinity and produces crashes/visual corruption. Rejected. |
| Multiprocessing for loading | Avoids GIL and returns data via shared memory, but large array IPC and platform differences add complexity. Reconsider only if profiling proves single-process loading is inadequate. |
| One `QThread` per dataset with direct session mutation | Harder to reason about ordering and Qt affinity; a controller-mediated completion path is safer. |

## Consequences

Positive:

- UI responsiveness during loading without compromising VTK/Qt safety.
- Use cases and readers remain plain synchronous code, easy to test.
- Progress, cancellation, and failed-load reporting have explicit seams.
- Scene updates stay incremental and predictable.

Negative:

- The controller layer must marshal results and handle stale/cancelled
  completions carefully (e.g., dataset removed while loading).
- Some readers (NiBabel gzip decompression) cannot report fine-grained
  progress; progress UX must tolerate phase-level updates.
- Coalescing adds a small amount of state to property controllers.
- Rendering tests that need a GL context must run on the main thread and may
  require a virtual display.

## Trade-offs

Threads are used only where they provide clear benefit (blocking I/O and
decoding), while rendering stays single-threaded on the GUI thread. This is
the lowest-risk model that keeps the application responsive and is backed by
Qt's well-understood signal/slot marshalling.
