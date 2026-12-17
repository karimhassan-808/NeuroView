# ADR 005 — Dataset Management

- Status: Accepted
- Date: 2026-12-17
- Implementation milestone: 0.1 (manager), 0.3 (UI binding), 0.4 (overlays)

## Context

Users need multiple MRI volumes and multiple tractograms loaded at once. Each
dataset has an identity independent of its filename, a kind, metadata,
visibility, loading status, and a spatial reference. The GUI must show this
state in a dataset explorer and property panel, and the renderer must add,
update, and remove scene objects without reconstructing the whole scene.

## Problem

Where should dataset state live, and how should the UI and rendering layers
observe changes without making a Qt tree widget or a global singleton the
source of truth?

## Decision

1. **`SessionManager` in the application layer owns all dataset state.** It is
   a plain Python class with no Qt import. It stores ordered `DatasetEntry`
   records privately and publishes immutable `DatasetSnapshot` values.
2. **Identity.** Every dataset receives a session-unique ID (`ds-<12 hex>` by
   default; an injectable ID factory supports deterministic tests). IDs are
   independent of file paths and are never reused within a session.
3. **Lifecycle.** Entries have status `loading`, `ready`, or `failed`.
   `begin_loading` creates a placeholder entry before I/O; `complete_loading`
   attaches the entity; `fail_loading` keeps a failed row with its error for
   the user. Entry invariants are validated on every transition.
4. **State operations.** The session supports add, begin/complete/fail load,
   remove, select, set visibility, clear, and queries by id/kind/selection.
   Removing the selected dataset selects the first remaining entry or clears
   selection.
5. **Events.** `subscribe(listener)` returns an unsubscribe callable. Events
   are `ADDED`, `REMOVED`, `UPDATED`, `SELECTION_CHANGED`, and `CLEARED`,
   carrying snapshots (never mutable entries). Listener exceptions are logged
   and isolated so one broken observer cannot break dataset management.
   Listeners are invoked outside the state lock.
6. **Thread safety.** A re-entrant lock protects session mutations for the
   future background-loading milestone. Listeners may be called from the
   thread that performed the mutation; the Qt adapter is responsible for
   marshalling to the GUI thread.
7. **Renderer coupling.** In later releases, the scene manager subscribes to
   session events and maps dataset IDs to scene objects. On `REMOVED` it
   removes actors/mappers and releases references. Visibility updates touch
   only that dataset's actor.
8. **Snapshots, not entries.** `DatasetEntry` is an internal mutable record.
   Public APIs and events expose `DatasetSnapshot`, a frozen dataclass. This
   prevents widgets or renderers from mutating session state directly.
9. **No global state.** Each session is injected into use cases and the
   presentation adapter. Tests construct fresh sessions.

### Alternatives considered

| Alternative | Assessment |
| --- | --- |
| `QTreeWidget` items as the source of truth | Couples data lifecycle to widgets, blocks headless tests, and duplicates state in renderer. Rejected. |
| Module-level singleton session | Simple but leaks state between tests and windows; poor for multi-window or batch use. Rejected. |
| Each document window owns its datasets | Possible future extension, but the current application is a single workstation window; the session is injected so a per-window session remains possible. |
| Qt model (`QAbstractItemModel`) in the application layer | Would force a Qt dependency into application logic. The presentation layer will adapt snapshots to a model instead. |
| Immediate Qt signals from `SessionManager` | Convenient but breaks the framework-independence rule and hinders headless tests. Rejected. |

## Consequences

Positive:

- Dataset lifecycle is testable without a GUI; selection and loading states
  behave consistently for CLI and future GUI.
- Failed loads remain visible and explainable.
- Renderers and widgets are observers/consumers rather than owners.
- Removal semantics are explicit, simplifying memory cleanup.

Negative:

- The presentation layer needs a small adapter to turn `SessionEvent`s into Qt
  signals/model updates.
- Snapshots are immutable copies of metadata; callers that need the dataset
  entity access it via the snapshot (the same `Volume`/`Tractogram` object is
  shared, not copied).
- Event listeners are synchronous; a slow listener (e.g., a renderer update)
  runs on the mutating thread. In the GUI, rendering work stays on the GUI
  thread by design (ADR 006).

## Trade-offs

We accept a small amount of event plumbing and snapshot construction in
exchange for a headless, testable, single source of truth that does not depend
on Qt's model/view architecture.
