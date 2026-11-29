# spatial-cases

This test-only crate checks SpatialBench planning and Rust/native CPU admission
without a GPU or data files. Its native oracle compiles spatial-cudf's admission
sources; it does not test GPU results. The case table and runner belong to
[tools](../../tools/AGENTS.md#spatialbench-case-table).

The [README](README.md) gives the test and artifact commands.
[Where things go](../../docs/implementation/where-things-go.md#cugeo-geometry-cases)
maps helpers, fixtures and oracles.

## Rules

- **Plan as the product does.** The admission ratchet uses the `sx-query`
  planning prefix and the checked-in schema stub. Record a case's admission or
  refusal layer in its `[admission]` when it changes. The tier-0 ratchet checks
  the Rust layers, not whether native execution succeeds; preserve its
  nonempty-table and layer-coverage guards, with classifier probes based on
  unsupported constructs rather than workload cases
  ([case_admission.rs](tests/cases/case_admission.rs)).
- **Check native agreement.** Call `assert_native_admits` on every successfully
  planned Select test; it checks every streamed and partitioned input choice
  and emptiness-only fields. Add admission compositions and table descriptor
  cases at the oracle locations in [Where things go](../../docs/implementation/where-things-go.md#cugeo-geometry-cases).
  Add shared admission sources to
  [cpu-admission-sources.txt](../../backends/cudf/cmake/cpu-admission-sources.txt),
  which both `build.rs` and spatial-cudf's CMake use.
- **Test selection by meaning.** Vary names, catalogs, `k`, `LIMIT`, direction
  and placement; check fused and forced-generic paths where applicable.
  A plan no stage can execute must return `NotExecutable` naming the operation
  and reason; [planner_rejections.tsv](tests/planner_rejections.tsv) pins
  refusal messages.
- **Review pin changes.** Follow the [artifact instructions](README.md#generated-artifacts).
  For program identity changes, state which entries moved and why, and show
  that mapping the intended change back leaves the other entries identical.
  Plan fingerprints are historical shape tripwires: declare intended reshapes
  in the named sets in [normalize_tripwire.rs](tests/cases/normalize_tripwire.rs),
  rather than regenerating the snapshots to make the test pass.
- **Every switch is listed.** Read runtime environment variables only through
  `spatial_cases::switch` with a string literal in `SWITCHES`; use
  `MANIFEST_DIR` for the crate directory. Write pins and dumps through
  `write_then_fail`, and name their switches so the
  [merge gate](../../tools/AGENTS.md#merge-gate) refuses them. A write run
  fails after writing; rerun without the switch to compare.
  Preserve the lint and environment-reader safeguards in
  [clippy.toml](clippy.toml), [build.rs](build.rs) and
  [the gate tests](../../tests/qualification/test_run_all_suites.py):
  only the two existing lint suppressions are allowed; declare only the
  native oracle's `spatial_cases_*` foreign functions; do not use `getenv`
  or `environ`, name `SPATIAL_CASES_` variables in other workspace crates,
  or add Cargo configuration that undermines the guard.
