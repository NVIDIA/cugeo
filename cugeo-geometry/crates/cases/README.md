<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-cases

CPU-only planning and admission tests over the SpatialBench case table in
`tools/spatialbench_generalization/cases`. They need no GPU and no data files
and run with the workspace tests:

```bash
cargo test -p cugeo-geometry-cases --locked
```

## Generated artifacts

The geometry-functions fixture's `case_verdicts` retains CTAS type/error
verdicts and records `statement_typmod` for typed expressions. The SQL frontend
metadata test reads that statement observation directly. Regenerate it with
[`geometry_functions_file_fixture.py`](../../tools/geometry_functions_file_fixture.py).

These files record what the code currently does. Each test fails when the code
and its file disagree. After an intended change, regenerate the file, review
the diff and commit it with the change. A regenerate or dump run writes its
file and then fails its test, by design (`cugeo_geometry_cases::write_then_fail`),
so it never passes; rerun without the variable to compare. When two branches change the same file,
regenerate it on the merged code instead of merging its lines.

| Artifact | Regenerate | Checked by |
| --- | --- | --- |
| `tests/program_identity.tsv` | `SPATIAL_CASES_WRITE_PROGRAM_IDENTITY=1 cargo test -p cugeo-geometry-cases --test cases program_identity`. Its ids are the staged set `every_reaching_case_routes_by_family` checks. `SPATIAL_CASES_PROGRAM_DUMP=<file>` writes every case's outcome for before/after comparisons. | `tests/cases/program_identity.rs`, `tests/stage_select/stage_select.rs` |
| `tests/query_stages.tsv` | `SPATIAL_CASES_WRITE_QUERY_STAGES=1 cargo test -p cugeo-geometry-cases --test cases query_stages`. Its rows are the stages and operation kinds `../../tools/regression_suspects.py` maps to the paths each canonical query runs. | `tests/cases/query_stages.rs`, `../../tests/qualification/test_regression_suspects.py` |
| `tests/stage_strategies.tsv` | `SPATIAL_CASES_WRITE_STAGE_STRATEGIES=1 cargo test -p cugeo-geometry-cases --test cases stage_strategies`. Its rows are each planned case's stages on the default route as native admission plans them: implementation, bound demand kinds and strategy. | `tests/cases/stage_strategies.rs` |
| `tests/planner_rejections.tsv` | `SPATIAL_CASES_REJECTIONS_DUMP=tests/planner_rejections.tsv cargo test -p cugeo-geometry-cases --test stage_select planner_rejection_messages_are_pinned` | `tests/stage_select/stage_select.rs` |
| `tests/fixtures/compiled-cases.json` | `SPATIAL_CASES_WRITE_COMPILED_CASES=1 cargo test -p cugeo-geometry-cases --test cases normalize_tripwire` | `tests/cases/normalize_tripwire.rs` |
| `tests/fixtures/content-identity-reshapes.json` | `SPATIAL_CASES_WRITE_CONTENT_IDENTITIES=1 cargo test -p cugeo-geometry-cases --test cases normalize_leaves_every_compiled_plan_unchanged` | The named `CONTENT_IDENTITIES` reshapes in `tests/cases/normalize_tripwire.rs`; retained historical fingerprints stay unchanged. |
| `tests/fixtures/plan-fingerprints*.json` | Not regenerated. A changed fingerprint is a reshaped plan; declare intended reshapes in the named sets of `tests/cases/normalize_tripwire.rs`. | `tests/cases/normalize_tripwire.rs` |
| `[admission]` in each `case.toml` | Edit by hand in the same change that moves the case; the format is in the [cases README](../../tools/spatialbench_generalization/cases/README.md). | `tests/cases/case_admission.rs` |
| `tools/spatialbench_generalization/schema.json` and `schema-manifest.json` | Run the [native discovery export and check commands](../../tools/spatialbench_generalization/cases/README.md#schema-stub) with explicit source mappings and the isolated backend. | `live::schema_discovery_live::schema_export_checks_real_sources_and_rejects_drift`; `tests/cases/case_admission.rs` consumes declarations only. |

`PROBES` in `tests/cases/case_admission.rs` and the SQL files in
`tests/fixtures/admission_probes` are hand-written test inputs: each probe
names the construct it exercises and the layer that refuses it. A probe may
open with `-- declare <input>.<column> <Family>|<Family>...` lines, the
GeoParquet families `tests/cases/stage_admission_oracle.rs` plans it with; the
oracle fails a probe the frontend compiles but Select refuses.

The native admission sources come from
`backends/cudf/cmake/cpu-admission-sources.txt`; `build.rs` recompiles
them when the list or a listed file changes. The stage oracle that native GPU
tests use is stored in
`backends/cudf/tests/fixtures/stage_oracle/stage_oracle.inc`.
