# ADR 003 — Application Architecture

- Status: Accepted
- Date: 2026-12-17
- Implementation milestone: 0.1 (foundation), ongoing

## Context

NeuroView combines neuroimaging file formats, spatial mathematics, rendering
pipelines, and a desktop GUI. Without explicit boundaries, file-format quirks
and VTK/Qt details tend to leak into every layer: coordinate math ends up in
GUI callbacks, rendering state gets coupled to tree widgets, and tests require
a display.

## Problem

Define a structure that keeps spatial/data logic testable in isolation,
allows GUI and rendering libraries to be introduced or replaced without
rewriting domain logic, and avoids over-engineering with unnecessary patterns.

## Decision

Use Clean Architecture with four layers plus a small shared package, and
Dependency Inversion at the I/O and rendering boundaries.

1. **Domain** (`neuroview.domain`) contains format-independent concepts:
   `Volume`, `Tractogram`, `Streamlines`, `SpatialReference`, affine math, and
   reader ports (`Protocol`s). It depends only on the standard library and
   NumPy.
2. **Application** (`neuroview.application`) contains use cases
   (`LoadVolumeUseCase`, `LoadTractogramUseCase`, `ValidateAlignmentUseCase`,
   `CloseDatasetUseCase`), `SessionManager`, session events, and
   `SpatialCompatibilityService`. It depends only on the domain and shared
   packages.
3. **Infrastructure** (`neuroview.infrastructure`) implements concrete
   adapters: NiBabel readers, reader registry, and later rendering components
   and storage. It depends on domain/application contracts and third-party
   libraries.
4. **Presentation** (`neuroview.presentation`, Release 0.3) contains PySide6
   windows, views, controllers, widgets, and styles, using a lightweight
   MVP/MVC pattern. It calls use cases and observes session events; it does not
   parse files or perform coordinate transformations.
5. **Shared** (`neuroview.shared`) holds the exception hierarchy, constants,
   and logging configuration. It imports nothing from the other layers.
6. **Composition root** (`neuroview.main`, later a GUI bootstrap) constructs
   concrete readers, use cases, and windows and wires them together. In 0.1 it
   exposes the `neuroview inspect` CLI.

Additional rules:

- Concrete dependencies are injected through constructors; use cases accept
  reader ports, not `NiftiVolumeReader`.
- Session state is published as immutable snapshots/events; listeners are
  framework-agnostic callables.
- Errors crossing boundaries are `NeuroViewError` subclasses with user-safe
  messages and optional hints.
- Private helper modules are preferred over generic utility dumping grounds.
- Abstractions are introduced only when a boundary needs them (readers,
  session events, rendering components). There is no generic repository,
  message bus, or plugin framework in 0.1.

### Alternatives considered

| Alternative | Assessment |
| --- | --- |
| Traditional MVC with widgets owning data | Faster initially, but couples loading and coordinate logic to Qt and makes headless testing difficult. |
| Single-package scripts | Not maintainable for multiple formats, rendering, and testing requirements. |
| Full DDD + CQRS + event sourcing | Heavy ceremony for a desktop viewer; session events and use cases are sufficient. |
| Plugin architecture from day one | Premature; the reader port and registry already provide extension points without a plugin runtime. |

## Consequences

Positive:

- Domain and application tests run headlessly in under a second and do not
  require Qt, VTK, or display access.
- New formats are added as infrastructure readers implementing existing ports.
- Rendering and GUI can be tested with fakes and replaced independently.
- The architecture rule is enforced by `tests/unit/test_architecture.py`.

Negative:

- More files and explicit wiring than a monolithic script.
- Use cases that mostly delegate (e.g. `CloseDatasetUseCase`,
  `ValidateAlignmentUseCase`) add a thin layer; this is accepted to keep the
  presentation-to-application boundary uniform.
- Changes to a domain entity can require coordinated updates in readers,
  session snapshots, and later renderers.

## Trade-offs

We choose explicit boundaries and constructor injection over convenience
imports. The indirection is limited to real seams (file I/O, session state,
rendering), keeping the code approachable for contributors while protecting
scientific correctness.
