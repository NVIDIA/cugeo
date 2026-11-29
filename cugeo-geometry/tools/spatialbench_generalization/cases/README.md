<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SpatialBench case table

One directory per case: `cases/<family>/<case_id>/` with `query.sql`, `case.toml` and an optional
`ref.sql` (reference-engine dialect override). The engine never reads this table. One format serves
every tier (plan D3):

| Tier | Runs | Command |
|---|---|---|
| 0 | CPU admission of the `tier0 = true` starter set; no GPU, no data | `cargo test --workspace --all-targets --locked` (`crates/cases`, test `case_admission`) |
| 1 | GPU small fixtures with checked-in typed results | not implemented yet |
| 2 | SpatialBench probe runner at SF1/SF10/SF100, at milestones | `uv run --no-project python tools/spatialbench_generalization/run.py ...` |

Tier 2 is never part of a default test path. It runs each `cugeo-geometry-query` under `tools/gpu_run` (one
slot of device 0), and every `cugeo-geometry-query` and reference-engine process under a 48 GB host-memory cap
(see `tools/memory_cap.py`). Each reference-engine run also spills to disk only under a fresh subdirectory of
`SBR_SPILL_DIR` (the system temp directory when unset), which the reference removes when the engine exits,
however it exits. The spill is capped at `SBR_SPILL_MAX` (default `200G`) in both engines: a positive integer
and one unit of `K`, `M` or `G` (powers of 1024). Any other value is refused before an engine starts and is never
cached. A DuckDB `OutOfMemoryException`, which the cap raises, is `ref-unavailable` with
`resource limit (duckdb)` and is not cached; a SedonaDB breach is an engine error, cached only when every later
engine of the case also errors.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

## `case.toml`

```toml
parent = "Q2"                  # "Q1".."Q12" | "none"
class = "surface"              # canonical | surface | param | structural | novel
expect = "same-as-parent"      # same-as-parent | reference (see equivalence below)
why = "COUNT(non-null key) instead of COUNT(*)"
# family = "pip", nearest = "Q4": novel cases only, descriptive

[admission]                    # current engine behaviour: a ratchet, not a goal
outcome = "reject"             # admit | reject
layer = "planner"              # reject only; see the layers below
tier0 = true                   # optional: in the tier-0 starter set

[compare]                      # how a result is graded against its oracle
oracle = "sedonadb,duckdb"     # reference engines, first that answers wins; "none" = no oracle
order = "bag"                  # ordered | bag
ties = "none"                  # none | final-row
values = "float"               # float | exact
equivalence = "fixture"        # expect = "same-as-parent" only: universal | fixture
requires = ["non-null trip.t_tripkey"]
# optional: rtol = 1e-6, atol = 1e-9, columns = ["oracle_col", ...]
# optional: tie_columns = ["oracle_col", ...], tie_atol = 0.0005 (ordered only; see below)
# optional: buffer = { column = "buffered", distance = 0.001, input = "boundary" } (see below)
# optional: pg_types = ["bigint", "numeric", ...] (PostgreSQL result types; see below)

[run]                          # optional
skip = { sf1 = "reason" }      # scales the default run skips (honest skip); run.py --include-skipped runs them
generic_tier = "nightly"       # the tier of the forced-generic route (tools/tiers.py); default merge
generic_timeout = 1800         # seconds the forced-generic route may run; default run.py --timeout
device_memory_limit = { sf10 = "8GiB" }  # cugeo-geometry-query --device-memory-limit of the default route at these scales
device_reserve = { sf100 = "limit" }     # cugeo-geometry-query --device-reserve of the default route at these scales
```

`device_memory_limit` maps a scale to a `cugeo-geometry-query --device-memory-limit` SIZE of at least 1 GiB that the
default route's run of the case at that scale takes, so the nightly SF10 run of a case whose streamed plan
bounds its device memory shows that it still streams. The case must complete and grade against its reference
under the limit; a refusal at that limit is a failed run. An option passed with `--sx-arg` replaces the case's
limit, and the generic route and other scales take none.

`device_reserve` maps a scale to a `cugeo-geometry-query --device-reserve` value, a nonzero SIZE or `"limit"`, that
the default route's run of the case at that scale takes: on an integrated device it grows the process device
pool ahead of the query, and elsewhere it does nothing (`--help`). Like `device_memory_limit`, an option passed
with `--sx-arg` replaces it, and the generic route and other scales take none.

### `[admission]`

`outcome` and `layer` record whether the engine admits the case or the layer that rejects it.
A change that admits a case, or moves its rejection to another layer, must edit this table in
the same commit. Layers:

| Layer | Raised by | Tier 0 observes |
|---|---|---|
| `sql-frontend` | `cugeo-geometry-sql` compilation (any `SqlCode` except `Binder`) | yes |
| `binder` | `cugeo-geometry-plan` binding, surfaced as `SqlCode::Binder` | yes |
| `planner` | Rust planning and status-free Rust checks at any query stage | source binding, physical lowering and program description only |
| `native` | Failures carrying a native status, including native admission, input load and execution | no |

Tier 0 stops before context creation and native program compilation. It cannot observe
Rust checks at later stages, even when their layer is `planner`. An `admit` or `native`
case must pass the Rust planning steps tier 0 reaches; tier 2 observes execution. The layer is
asserted, never the message text: tier 0 reads the planning error's `RejectionLayer` and `SqlCode`,
and tier 2 reads the `layer` and `sql_code` fields of `cugeo-geometry-query`'s
[failure record](../../../crates/execution/README.md#run-sql-from-local-files).
Common causes (`deciding_origin` and `deciding_code`) are checked against their
generated class/SQLSTATE rows, with tagged subjects and structured payloads.
Missing, unknown or contradictory cause components make the record malformed.
Without a cause, SQL/native rules apply. The admission layer still comes from
`layer` and `sql_code`: exposing a binder cause does not move an `Unsupported`
SQL failure from `sql-frontend` to `binder`. Unknown additive record keys are ignored.

### `[compare]`

- `oracle`: where expected rows come from. Tier 2 computes them with the listed engines at
  SF0.1/SF1/SF10. At SF100 it uses the retained independent oracle for canonical cases and for
  `expect = "same-as-parent"` cases, and reports timing only for the rest.
- `order`: `ordered` compares row by row. `bag` sorts both sides first.
- `ties`: `final-row` tolerates a different choice among rows tied on the `ORDER BY` keys at the cap of a
  result capped by a trailing `LIMIT`. Both sides must have exactly the cap's row count, every differing row
  must lie in the reference's tie group at the cap, and each must tie the reference's last row on the keys
  (equal, or float/duration keys within tolerance or `tie_atol`, where rounding may order them either way).
  The keys must be output columns. Rows before the tie group must equal the reference row at their position.
  The tie is then proven: every row of ours in the tie group or tied with the last row must be a distinct row
  tied with the last row, cell for cell, of the reference query rerun with a larger `LIMIT` (cached as
  `refs/<scale>/<case>.limit<n>.json`), widened while the rerun ends inside the group. A wrong metric, a wrong
  identity, a duplicated or an invented row fails, and so does a row missing from a larger reference that
  could not be widened further. Without a larger reference (SF100 oracle, failed reference run) the tie is
  unproven and the comparison fails. `none` tolerates no tie differences.
- `values`: `float` compares float columns with `rtol`/`atol` (default 1e-6/1e-9). `exact` compares
  them exactly. Integer, text and timestamp columns are always exact. Durations use 1 ms absolute.
  Binary columns compare as PostgreSQL's bytea hex text (`\x0102...`), which cugeo-geometry-query prints.
- `buffer`: optional, with `ties = "none"`. It names a column of WKB hex holding `ST_Buffer` of an input
  geometry at `distance`, and another column, of WKB hex holding that input, both selected by the query and
  the reference. The grade fails unless each name is that of exactly one reference column and, under
  `columns`, the oracle name of exactly one output column. The Buffer column
  matches by the BUFFER tolerance of
  [geometry-functions.md](../../../backends/cuda/contracts/geometry-functions.md), through
  `crates/execution/tests/support/buffer_geometry_comparison.py`: equal topology, every vertex within
  tau = 2^-46 max(S, |d|) of the other result's boundary, S the input's largest ordinate. The input column
  stays exact.
- `tie_columns`/`tie_atol`: optional, ordered only. Consecutive reference rows whose tie columns agree within
  `tie_atol` (in the oracle's units) form a tie group that may appear in any order; the group's position is
  checked and its rows are compared as a bag. Use it when the oracle rounds a sort key the engine orders exactly,
  or when the engine may round the sort key differently from the oracle.
- `columns`: optional. It gives the oracle column name for each output column, in output order. When it
  is absent, columns are compared by position. A reference or result that repeats a column name fails the
  grade, with or without `columns`. A `columns` list that repeats a name, or leaves a reference column
  unmapped, fails the grade.
- `pg_types`: optional. PostgreSQL's result type of each output column (`format_type` names without a
  typmod, e.g. `bigint`, `numeric`, `double precision`, `interval`, `text`, `timestamp without time zone`).
  A case whose values match but whose published result schema (cugeo-geometry-query's `result_schema` profile line)
  differs is graded `wrong`; one whose run published no such line is graded `unchecked`. A timed
  `run.py bench` run runs without the profile, so it takes the line of its case's profiled run in the same
  bench directory. The reference engines do not share PostgreSQL's types (SUM(int8) is not
  numeric there), so the list is PostgreSQL's recorded type of each column.
- `equivalence` (only for `expect = "same-as-parent"`): `universal` means the rewrite is equivalent to
  its parent on every input. `fixture` means it is equivalent only when every property in `requires`
  holds (for example `COUNT(col)` equals `COUNT(*)` only for a non-null `col`). A fixture-dependent case
  proves nothing about inputs that violate `requires`.

The migration defaulted `[compare]` from what `run.py` inferred before: `ordered` when the SQL has
`ORDER BY`, `final-row` ties when it also ends in `LIMIT n`, and DuckDB first for `ARRAY_AGG`.
`equivalence` was reviewed per case. Every `same-as-parent` rewrite is `universal` except the
`COUNT(col)` rewrites (non-null `t_tripkey`) and `q2-s-join` (a unique zone name).

## Forced-generic differential

Every admitted case is a differential subject. Where the default route selects a fused implementation, or a
stage chooses a strategy other than DEFAULT, tier 2 also runs it with `--force-generic` and
`CUGEO_GEOMETRY_CUDF_STRATEGIES=default` (every stage runs DEFAULT) and grades that generic result against the case's reference
by its `[compare]` rule, like the default route; the generic run must select no fused implementation, choose only
DEFAULT and publish the default route's result types. Otherwise the generic route would run the same program
with the same strategies, so it does not run. cugeo-geometry-query's `select` profile event names the fused implementations
of each plan (`fused`) and native admission's `strategies` event each stage's strategy; the decision reads both
from the default run. A stage plan's `strategies` record must cover each stage its selection names, in order,
with that stage's `implementation`, its strategy and a Boolean `reads_demand`; without one, either route fails.

Each subject lands in a bucket per scale: `fused-compared` (the default route selects a fused implementation or a
strategy other than DEFAULT), `same-plan` (neither) or `skipped` (`[run] skip`). The buckets are pinned in
`../differential_buckets.tsv`. The differential fails on any bucket change, on a pinned subject that no longer
reports, on a run that publishes no fused list or no strategies, on a generic run that is missing, refused, wrong,
selects a fused implementation or chooses a strategy other than DEFAULT, when a Q12
subject does not select its family's fused implementation, and when canonical Q2 stops selecting one, so no
case can drop out of the comparison unnoticed. A case whose `generic_tier` is later than the run's tier reports
`fused-deferred`, which keeps its `fused-compared` pin. A case whose default route must select a fused
implementation (a Q12 mutation, canonical Q2) needs a reference: `load_cases` refuses `oracle = "none"`
on it, and a fused subject with no oracle fails the differential.

- **Merge gate:** `tools/run_all_suites.sh` runs `run --route generic --scale sf1` after the tier-2 default
  run, on that run's selections, then grades both routes with `compare` and `report --gate --differential`.
  Each SF1 query runs once per route.
- **Nightly:** `tools/live_tests.py` runs `run.py differential --scale sf0.1`, which runs both routes of every
  subject, computes the SF0.1 references and reports the same way.

After an intended change (a new case, a planner change that moves a case between buckets), rerun with
`--update-pins` (`report --differential --update-pins` on a finished run, or `differential --update-pins`; no
`--cases`; it replaces the pins of the scales it reports), review the diff of `differential_buckets.tsv` and
commit it with the reason.

## Schema stub

Tier 0 compiles against `../schema.json`, the SpatialBench Parquet schema
exported by `discover_sql_schema` from native source discovery through
`install_sql_sources` and SQL's `register_relations` validation.
`../schema-manifest.json` records its actual inputs, generator and native build.
Every key column is non-null and `zone.z_boundary` is nullable. Regenerate the stub from discovery if
the data or the discovery type mapping changes. Do not edit it by hand.

From the library root, build the [native backend](../../../backends/cudf/README.md#build-from-a-fresh-clone)
in an isolated prefix. Set `CUGEO_GEOMETRY_CUDF_LIBRARY` to its `libcugeo_geometry_cudf.so`.
Create a local `sources.json` containing a public data identity and one concrete
Parquet shard per relation from that dataset:

```json
{"identity":"SpatialBench v0.1.0, scale and shard selection","tables":{"building":"/data/building.1.parquet","customer":"/data/customer.1.parquet","driver":"/data/driver.1.parquet","trip":"/data/trip.1.parquet","vehicle":"/data/vehicle.1.parquet","zone":"/data/zone.1.parquet"}}
```

Each file must preserve the dataset's column order, types and nullability.
The example hashes every complete input file and records those hashes, its own
source hash, the loaded native build identity, library hash and normalized
declaration hash in `schema-manifest.json`. Local paths stay in `sources.json`;
use a public dataset name and shard selection in `identity`.

Export the declarations and provenance together, then check them without writing:

```bash
tools/gpu_run -- cargo run --locked -p cugeo-geometry-execution --features cudf-request \
  --example discover_sql_schema -- generate --sources sources.json \
  --expected tools/spatialbench_generalization/schema.json \
  --manifest tools/spatialbench_generalization/schema-manifest.json
tools/gpu_run -- cargo run --locked -p cugeo-geometry-execution --features cudf-request \
  --example discover_sql_schema -- check --sources sources.json \
  --expected tools/spatialbench_generalization/schema.json \
  --manifest tools/spatialbench_generalization/schema-manifest.json
```

To check tracked declarations with a fresh native build, generate into scratch paths
using `--expected <scratch-schema.json> --manifest <scratch-manifest.json>`,
then run `check` with the tracked `--expected` path and that scratch manifest.
Neither command overwrites tracked outputs.

Generate mode is not a passing comparison. Check mode rejects empty discovery,
missing files, changed declarations and changed provenance. A different input
shard or native build requires regenerating provenance even when its declarations
match. This evidence describes native source schemas; it does not qualify
PostgreSQL base-type mapping.

The live CLI boundary test uses one shard from each of the six table directories.
Run `uv run python tools/live_tests.py --build-dir <isolated-prefix> --sf1 <dataset-dir> --filter schema_discovery_live`
to check successful export, declaration drift, empty discovery, missing and empty
files, and restored success. The runner acquires GPU admission.

`SPATIAL_CASES_TIER0_ALL=1` extends the CPU tier-0 Rust admission checks from the `tier0 = true`
starter cases to every case with an `[admission]` table.

## Reference defects

A case can set `[compare] reference_defect` to one JSON sidecar path relative to the
repository root, such as
`cugeo-geometry/tools/spatialbench_generalization/cases/<family>/<case>/reference-defect.json`.
The test runner selects the independently computed answer only after verifying the
record against the answering engine and the actual input files. Production computation
never reads the record.

The sidecar's `format` is `spatialbench-reference-defect`. It records:

| Field | Identity or evidence |
| --- | --- |
| `scale`, `engine`, `versions` | Applicable scale and defective engine, with the versions from the pinned reference declaration |
| `sql_sha256`, `ref_sql_sha256`, `reference_worker_sha256` | Exact case SQL, reference SQL and reference-worker hashes |
| `source`, `inputs` | Public SpatialBench dataset repository/revision and the complete ordered list of scale-relative Parquet shard paths and hashes |
| `model`, `model_versions` | Model name, radius, source hash, and actual Shapely and GEOS versions |
| `expected`, `raw` | Repository-relative artifact paths and hashes: complete typed expected rows, and the original reference cache entry with its provenance |
| `affected` | Every differing result key with its complete typed `observed` and `expected` row |

The supported model, `zone-dwithin-counts`, counts all zones within the radius of
each county's boundary, including the county itself. It reads `z_zonekey`,
`z_subtype` and original `z_boundary` WKB from all zone shards. Unique signed
64-bit keys, non-null subtypes and valid XY Polygon/MultiPolygon boundaries are
required. NULL and EMPTY boundaries match nothing. Coordinates and the radius
use the dataset's planar coordinate units; no CRS transformation occurs.

`reference_defects.py` renders the model's SQL with `model_sql(radius)` and
requires that exact SQL shape in both SQL files. Shapely's STRtree prunes pairs;
GEOS double-precision distance `<= radius` determines membership. Counts and
keys compare exactly. This numeric model is not an exact-arithmetic proof.
The generated small rectangle controls use rational squared distances as an
independent analytic oracle.

The SF1 [county/zone count case](novel-dwithin/nv-dw-county-zone-count/query.sql)
records a DuckDB 1.5.5 / spatial `eb1e57c` divergence at radius 0.001.
DuckDB adds one match for each of six counties. The extra matches are the two
directions of county pairs `(8471,14925)`, `(76308,105120)` and `(89467,138514)`.
For those original valid geometries, DuckDB reports distance zero and
`ST_DWithin=true`, with `ST_Intersects=false`. Pinned GEOS reports distances
approximately 0.03200258, 0.00608912 and 0.03236909, respectively, and excludes
all three pairs. The case's generated sidecar retains all raw and expected
county counts. Its `witness.json` identifies the captured original WKB and
all directed scalar diagnostics for the six counties, with independent GEOS
diagnostics. The record applies only at SF1. The case records native admission
and a `same-plan` differential bucket; default and explicit forced-generic
execution compare against the independent counts.

Capture the raw answer with `run.py ref` before attaching the sidecar. Generate
the record in the pinned reference environment, passing its actual cache entry
and the original dataset root. For example, from `cugeo-geometry/`:

```bash
uv run --no-sync --frozen --project "$SEDONA_SPATIALBENCH" python \
  tools/spatialbench_generalization/reference_defects.py generate \
  --case tools/spatialbench_generalization/cases/<family>/<case> \
  --scale sf1 --data "$SPATIALBENCH_DATA" --raw <refs>/sf1/<case>.json \
  --record tools/spatialbench_generalization/cases/<family>/<case>/reference-defect.json
```

Generation uses the runner's host-memory cap (`SBR_MEM_MAX`) and a global
`--timeout` in seconds (default 600). It writes adjacent `.expected.json` and
`.raw.json` artifacts and the sidecar. A reference with no discrepancy produces
no record. Expected artifacts are generated; do not edit their rows by hand.

Check every registered sidecar, its complete expected/raw tables and the analytic
control artifact offline, without the external dataset or either engine:

```bash
uv run --no-project python tools/spatialbench_generalization/reference_defects.py check
```

Use `check --record FILE --case DIR` to check one record. Regenerate the analytic
control artifact with `generate-controls`; the merge-tier model tests also run
those inputs through real Parquet, Shapely and GEOS.

Before grading a matching engine/scale, the runner hashes the actual input shard
set and recomputes the model in the reference environment under its memory cap.
It reuses that computation across routes within the invocation. The model must
reproduce every stored expected row, and the actual raw answer must differ on
exactly the recorded keys and values. A missing or stale identity or artifact,
duplicate/missing key, new discrepancy, model disagreement or repaired reference
makes the oracle unavailable and fails gated grading. An answer from another
engine uses that engine's own rows; another scale uses its ordinary oracle.

The raw engine cache remains inspectable beside the sidecar's captured raw
artifact. Runs retain their cache location and defect identity. Both execution
routes and `compare` use the same resolver; reports revalidate defect-bearing
grades, so a stored successful grade cannot hide stale evidence. The report's
`ref_engine` identifies the independent model when it supplies the expected rows.
