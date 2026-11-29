# spatial-plan

`spatial-plan` binds frontend-neutral intent and adapter declarations into an
immutable, verified `CanonicalPlan`. It owns operation meaning, not backend
capability; SQL spelling belongs to `spatial-sql`, and physical selection and
execution belong downstream. The crate has no execution, CUDA, Python or reader
dependency.

The [README](README.md) describes the API, contracts and test command.
[Where things go](../../docs/implementation/where-things-go.md#cugeo-geometry-plan)
maps code, tests, fixtures and tools to their owners.

## Invariants

- Binding reads declarations, not parameter values, rows or devices. Treat
  normalized input and cache DTOs as untrusted: only `bind` and `restore`
  construct a `CanonicalPlan`. Restore rebinds intent and compares derived
  facts; a content identity or declaration mismatch rejects the cache.
- Compiler limits apply to wire and in-memory input. Keep deep graph walks
  iterative and preserve separate evaluation domains for expression
  occurrences even when their structure is shared.
- Normalize reads bound facts and returns intent for binding again. Each
  rewrite must preserve meaning and demand on its own; do not patch bound
  facts. Shared relations stay shared. Conjunct placement must not duplicate,
  infer or reorder conjuncts or move work onto a KNN target. See
  [`normalize.rs`](src/normalize.rs) and
  [`placement.rs`](src/normalize/placement.rs).
- Adding a volatile or set-returning operation requires updating projection
  merge and unread-output elimination so its evaluation remains observable;
  see [`merge.rs`](src/normalize/merge.rs) and
  [`outputs.rs`](src/normalize/outputs.rs). Follow the PostgreSQL routines
  cited by the relevant implementation, including documented differences.
- Consumers classify diagnostics by `DiagnosticCode` and typed subject, not
  rendered text; see [`diagnostic.rs`](src/diagnostic.rs).

## Changes and checks

Logical scan fields, direct-Binary WKB decode targets and raw retention belong
to `src/input_requirements.rs`. Its pure `derive_input_requirements` checks the
bound declaration/environment pair and returns one owned record per Read.
Physical source union and decode roles remain in execution.

Keep overloads and result types shared with frontends in `src/functions.rs` or
`src/arithmetic.rs`, and operation requirements in
`src/binder/requirements.rs`. When an operation is exposed through a frontend
or executor, update those components alongside its catalog and binder changes.

Regenerate affected published plan views in the same change:
[`examples/explain.rs`](examples/explain.rs) emits the support matrix, grouped
normalized fixture and schema with `matrix`, `normalized-fixture` and `schema`.
`explain-fixture` emits the grouped explain fixture. Redirect each output to its
corresponding file in `tests/fixtures/`. The
[tools guide](../../tools/AGENTS.md#agent-facing-indexes) gives the support
matrix command, and [`artifacts.rs`](tests/plan/artifacts.rs) checks all four
views. The grouped fixtures omit global schema and requirement profile digests.
Their shared loader, `tests/fixtures/load.rs`, derives those identities for the
artifact, payload-budget and physical-contract tests. `normalized` emits a
complete normalized plan with the current schema digest; with no argument,
the example emits the complete explain view.

The [test interpreter](tests/common/mod.rs) checks relational composition using
frozen predicate results; it is not a geometry executor. Use an independent
reference for operation semantics as required by the parent guides.
