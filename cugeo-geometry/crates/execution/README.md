<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-execution

Rust planning, cugeo-geometry-cudf request adapters and immutable WKB batches. The logical binder lives in `cugeo-geometry-plan`; SQL resolution lives
in `cugeo-geometry-sql`. This crate never interprets SQL text to select native work.

The opt-in `cudf-request` feature adds local-file SQL execution
(`file_query::FileQueryAdapter`, driven by `cugeo-geometry-query`) over a loaded cugeo-geometry-cudf
image. The adapter drives the `file_query::FileQueryRuntime` seam a
pre-bootstrapped image implements; `grouped_request` holds the projected input
and host-result carriers that cross it, so exact native image loading stays
outside the request boundary.

Build prerequisites: the build script generates the cugeo-geometry-cudf C ABI mirror
and the status- and refusal-class renderings from the C headers and tables with
[`tools/abi_mirrors.py`](../../tools/abi_mirrors.py), which needs uv, Python
3.12 or newer, libclang (`LIBCLANG_PATH` selects one) and CMake. None of them
is a runtime dependency.

```bash
# Pure Rust library at run time: no CUDA SDK, GPU, native loader or SQL parser.
cargo build --locked -p cugeo-geometry-execution --no-default-features
# The example/test targets also build the SQL differential-testing dev dependency.
cargo run --locked -p cugeo-geometry-execution --no-default-features --example typed_plan
cargo test --locked -p cugeo-geometry-execution --no-default-features
```

`engine::EngineBuilder` accepts already resolved host-engine field identities and
uses private builder-owned handles. Reads, fields, literals, parameters, spatial
calls, filters, inner/left joins, count aggregation and projection ultimately use
the ordinary canonical binder. It does not impose dataframe alignment or duplicate
SQL overload/type logic. [typed_plan.rs](examples/typed_plan.rs) is a complete example.

`dataframe::{Source, LazyFrame, ColumnExpr}` records owned read and ordered
projection intent before file schemas exist. Create a `Source` from a
`source::FileSource`, or use `Source::registered()` for a registered-table
request whose release-aware handle the frontend retains; each `read()` creates a separate scope. Cloning a read
preserves its scope, and surviving roots and columns retain their dependencies.
Construction and `reachable_sources` perform no file or native access.

`dataframe::reachable_sources` checks column ancestry before returning distinct
opaque source keys in first-use order. A sibling reference fails before discovery
or source assignment. The caller supplies `SourceAssignment` values with neutral
`InputId` names, row domains and physical `FileRelation` locators, plus matching
`SchemaSnapshot` declarations. `dataframe::compile` keeps only reachable input
declarations and lowers through a fresh `EngineBuilder`. Its `Compilation`
contains the complete binder outcome, the reachable snapshot and a borrow of the
supplied semantic environment. The caller retains the source assignment table.

`LazyFrame::set_geometry` records an immutable logical projection. Binding keeps
an already typed Geometry slot or replaces source-lineage Binary with canonical
`GeomFromWkb` in that position. `geometry()` follows a unique retained/renamed
slot; dropping it clears the selection and duplicate mappings are ambiguous.
`ColumnExpr::area` records the catalog Area call. Computed values have fresh
identity, while their dependencies remain retained. Saved raw columns cannot
cross a decode replacement by matching its label. Canonical active geometry and
unused-output demand remain binder-owned.

`LazyFrame::groupby` retains nonempty exact key labels and accepts only false
`dropna`, `sort` and `as_index` options. `LazyGrouped::agg` records ordered named
`(column, "count")` descriptors; `LazyGrouped::size` records CountRows. The compiler
uses `EngineBuilder::aggregate` and the catalog's key/type rules. Every grouped
output has fresh reference identity, including keys; input dependencies remain
retained only for lifetime. Keys precede counts, duplicate labels survive and
group order is unspecified. Both count forms have nonnullable checked Int64
outputs; empty keyed inputs retain the full schema and produce zero rows.

`LazyFrame::sjoin` records inner/left spatial joins using validated `JoinOptions`.
Both sides require explicit active slots. Fresh forwarding side Projects separate
shared-read bindings; a final Project retains left columns and right attributes,
applying suffixes after omitting the right active geometry. Two-parent slot
lineage preserves saved-reference ambiguity and the left geometry accessor.
Canonical Join still clears active metadata. Python retains each reachable
registration by opaque SourceKey through projections, grouping and counts.

Column labels match exactly. Missing or ambiguous labels, dropped or sibling
references, and several retained descendants of a saved column return typed
`DataFrameError` variants. Selecting a uniquely named descendant creates a usable
reference to that output. Aliases, duplicate slots, nullability and types come
through canonical binding. Engine errors and binder diagnostics retain their
original types.

Default `CompilerLimits` check retained nodes, field slots, payload and dependency
depth before construction retains dependencies. Each projection counts its input
ancestry once and charges column slots and their labels locally. Replacing an
alias charges its retained label. Dependency destruction has bounded depth, and
handle debug formatting prints scope identities and column labels. Compilation
can impose stricter limits and checks reachable declaration payload before
cloning. The module is available without default features. Its CPU tests check
lowering, scope and metadata; they do not establish execution-result correctness.

`fragment::compile_join` and `fragment::compile_scalar` compile a typed spatial
fragment for an engine that keeps its own relational operators; the C library
[`cugeo-geometry-execution-c`](../execution-c/README.md) wraps them. They
validate the declared fields, bind through `EngineBuilder` and let Select decide
what the fragment runtime executes. The result is the canonical plan with its
recipe, or a `Refusal` whose `RefusalClass` (unsupported meaning, missing
capability, resource limit) comes from the deciding layer's code.

`failure::Cause` retains binder diagnostics, engine construction errors and
plan-owned Decimal construction or operand-coercion errors independently of
SQL presentation. The generated common classification determines the refusal
class; malformed parts and type mismatches are errors without an exact SQLSTATE
claim. `DecidingFields` carries the complete typed scalar mode, reason and
operand positions/types for diagnostics.

`file_query::BoundQuery` owns a canonical plan, its declarations and semantic
environment, and `BoundQueryOptions` for physical limits and source facts.
`prepare_bound_query` checks declaration/environment identity before encoding
admission, lowering, selection or source binding. A mismatch returns a source
binding error whose `binding_diagnostic()` retains `CachedPlanMismatch`, without
a refusal class or SQLSTATE.

`execute_bound_query` and the borrowed-context, retained and chunked entry points
use the file-query driver. The SQL facade keeps `FileQueryConfig` and compiles
once before entering that driver. Recovery widens the refused column's
observations or tries declared-only join sides with observations removed. Each
candidate prepares the same meaning against the same source catalog, refreshing
decode, streaming and partitioning choices. Recovery does not compile SQL.
A result stream can recover up to its first publication; failures after
publication are terminal. Retained results and batches keep their runtime
owners until the caller releases them.

Preparation derives logical input requirements through
`cugeo_geometry_plan::derive_input_requirements` before source resolution. It binds
inputs in canonical Read order and unions physical scan and decode needs across
Reads of one source. Select retains per-Read decode roles, unread decisions,
streaming and partitioning.

`planning::physical` lowers a verified `CanonicalPlan` to stage programs; the
cugeo-geometry-cudf request adapters execute them. There is no separate whole-fragment
admission or planned-execution path: SQL spatial joins, grouped counts and
proximity joins all run as stage programs.

Default features are empty. `arrow-c-data` enables Arrow C Data and C Device
types, release helpers and stream adapters. `cudf-request` includes it
and enables SQL/file execution and native Arrow result exports. `postgis`
enables direct binary COPY ingestion and geometry decode through the CUDA SDK.

Scalar row errors follow result demand: AND FALSE and OR TRUE absorb either
operand's error; CASE reads only its selected arm. Filters and LIMIT can
exclude errors belonging solely to discarded output values. Keys, predicates
and aggregate inputs needed to select rows remain demanded. Boolean NULL
retains three-valued logic; filtering NULL can reject an AND condition.
Evaluation order and batching do not emulate PostgreSQL costs. See the
[expression contract](../../backends/cudf/contracts/expressions.md).

## Check every feature combination

Each feature combination builds and lints on its own. Run these after changing
code behind a feature or the feature list in `Cargo.toml`:

```bash
cargo clippy -p cugeo-geometry-execution --all-targets --no-default-features --locked -- -D warnings
cargo clippy -p cugeo-geometry-execution --all-targets --locked -- -D warnings
cargo clippy -p cugeo-geometry-execution --all-targets --features cudf-request --locked -- -D warnings
cargo clippy -p cugeo-geometry-execution --all-targets --features test-device-allocator --locked -- -D warnings
cargo clippy -p cugeo-geometry-execution --all-targets --features postgis --locked -- -D warnings
cargo test -p cugeo-geometry-execution --features postgis --locked --no-run
```

The gate's workspace clippy builds only the default features, so only the
`--features postgis` clippy command above lints direct PostGIS ingest
(`postgis`). The gate's `cargo-test` enables it and runs the server-free
session tests in `tests/postgis_session/`:

```bash
cargo test -p cugeo-geometry-execution --features postgis --locked --test postgis_session
```

## CSV source descriptions

`source::FileSource` carries CSV mappings in its existing `options` object.
Frontends retain and forward that JSON without their own reader dispatcher:

```json
{"geometry": {"type": "point_xy", "x": "X", "y": "Y"}, "srid": 4326, "delimiter": ","}
```

The geometry modes are `none`, `point_xy`, `wkt` and `hex_wkb`. WKT and
hexadecimal WKB use a `column` member; XY uses distinct `x` and `y` members.
`none` exposes ordinary columns without geometry. Names match the CSV header
exactly. The optional SRID defaults to 0 and the delimiter to comma;
`CsvSourceOptions::validate` owns their ranges and mapping invariants.
An embedded EWKT/EWKB SRID must agree with the declared source SRID, except
that `ST_GeomFromWKB(geometry, srid)` with a literal SRID overrides the
declared and encoded SRIDs: over SRID-0 binary `geometry` as a decode label,
over a nonzero declaration's typed Geometry as `ST_SetSRID`.

Unknown outer or geometry keys are `UnsupportedOption`. A missing or invalid
recognized mapping is `InvalidCsvMapping`, without a refusal class. Neither
case changes the CLI's `--csv RELATION=PATH GEOMETRY` syntax or the typed
Rust `LocalFileCatalog::insert_csv` interface. `FileSource` construction
performs no file or CUDA access.

## Discover sources and compile a session request

`BoundParquetSource::new` assigns a canonical input identity to an existing
file or registered source. Pass these bindings and their row domains to native
discovery in request order. Discovery returns `InputSchema` declarations,
family/SRID facts and the bound catalog; each bound source owns its optional
physical row count. Equal paths can back distinct inputs.

`QuerySession::execute_compiled` and `execute_compiled_chunked` invoke a compiler
closure once with the discovered declarations, semantic environment and bound
options. The compiler constructs its matching `SchemaSnapshot` and returns a
`BoundQuery`. Compilation runs before execution takes the runtime. An ordinary
compiler error releases query sources and prepared leases and leaves the session
usable. Result and reader ownership follows the SQL session methods.

SQL derives assignments in the file catalog's order. `install_sql_sources`
assembles the SQL schema records and validates them through
`SqlCatalog::register_relations`; it also supplies the records used by schema
export. Native discovery applies no SQL column-name restrictions. A Binary WKB
field decodes where SQL writes `ST_GeomFromWKB` or where the reference casts it
to `geometry` implicitly, and that decode does not acquire the footer's SRID.

## Discover SQL schemas

The `discover_sql_schema` developer example exports SQL declarations directly
from native file discovery and checks them against saved declarations and
provenance. It requires `cudf-request`, explicit source mappings and
`CUGEO_GEOMETRY_CUDF_LIBRARY`; run it under `tools/gpu_run` using the
[SpatialBench schema commands](../../tools/spatialbench_generalization/cases/README.md#schema-stub).

File and registered Arrow discovery declares qualified SQL base identities above
the native reader: Text uses `pg_catalog.text`, Binary/WKB uses `pg_catalog.bytea`,
and opaque fields have no admitted identity. These SQL declarations leave the
canonical source binding and native ABI unchanged. Geometry modifiers and time
units remain separate from the base identity.

## Run SQL from local files

`cugeo-geometry-query` executes supported PostGIS-style SQL over explicitly mapped Parquet
files or dataset directories, Shapefiles, FlatGeobuf files and CSV files with a
declared geometry option, GeoJSON FeatureCollections and Feature sequences, and
ordinary version 3 FileGDB layers, clean GeoPackage feature tables and OSM PBF with an explicit logical layer name.
GeoPackage uses `--geopackage features=/data/survey.gpkg features`, or
`table_from_file("survey.gpkg", options={"layer": "features"})` in Python.
The exact layer is required. See the input-format reference for quiescence,
CRS and capability conditions.
KML uses `--kml sites=/data/survey.kml Sites` for an exact layer, or `--table`
for a `.kml` file with one layer. Python uses the same reader through
`table_from_file("survey.kml", options={"layer": "Sites"})`.
OSM PBF uses `--osm-pbf roads=map.osm.pbf lines`, or
`table_from_file("map.osm.pbf", options={"layer": "lines"})` in Python.
Plain `.pbf` requires explicit `format="osm_pbf"`.
GeoJSON geometry uses `ST_GeomFromWKB(geometry)`. See [Input formats](../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md)
for each reader's geometry and CRS behavior. Build the
[standalone CUDA SDK](../../backends/cuda/README.md) and
[native cuDF backend](../../backends/cudf/README.md) first, then build
the command-line executable:

```bash
cargo build --release --locked -p cugeo-geometry-execution \
  --features cudf-request --bin cugeo-geometry-query
```

Run a SQL file and map each relation to its input path:

```bash
CUGEO_GEOMETRY_CUDF_LIBRARY=/path/to/libcugeo_geometry_cudf.so \
target/release/cugeo-geometry-query --sql query.sql \
  --table trip=/data/spatialbench/trip \
  --table building=/data/spatialbench/building
```

Map a FileGDB directory and exact catalog layer with
`--filegdb points=/data/project.gdb Points`. In Python, use
`table_from_file("/data/project.gdb", options={"layer": "Points"})`. Geometry
is canonical Geometry, and quoted column names preserve the catalog spelling.

Results are written to standard output as UTF-8 TSV, with NULL represented by
`\N`. Values print as `psql -A` prints them: float8 as the shortest decimal
that round-trips (`1e+308`, `-0`, `Infinity`, `NaN`), dates and timestamps as
ISO text with ` BC` for years before 1 AD, and unaliased outputs under
PostgreSQL's default names. NULL, Booleans (`true` and `false`), intervals
(signed counts of the column's unit, microseconds or milliseconds) and text
escaping follow the TSV format instead.
See the [SQL frontend](../sql/README.md) for supported syntax.

A script that runs `cugeo-geometry-query` can tell why a run failed without reading the
message. On failure, `cugeo-geometry-query` writes a primary JSON record on standard error
with the top-level marker `"query_error": 2` and exits with the status of its
`kind`. If trimming also fails, a `query_cleanup_error` record precedes the
primary record and contains a nested failure record. A failed
`--device-reserve` call does not fail the run: `cugeo-geometry-query` writes a record with
the marker `"sx_query_device_reserve_error": 1`, `requested_bytes`,
`native_status`, `native_status_name` and `message`, and runs the query on.
Parse each line as JSON and select the top-level marker to read the primary
failure:

| `kind` | Exit status | Raised by |
| --- | ---: | --- |
| `usage` | 2 | Invalid command-line arguments |
| `input` | 3 | Reading the SQL file |
| `bootstrap` | 4 | The bootstrap environment, the digest pin, loading the image or configuring the device |
| `query` | 5 | Sizing the query's device memory, compiling, planning or executing the query, or a result that has no text output |
| `output` | 6 | Writing the result |

Every field is present; a field the failure does not determine is `null`.
Format 2 may gain keys. Readers ignore keys they do not recognize.

| Field | Value |
| --- | --- |
| `query_error` | `2`, the record format; it changes only when a field changes meaning or is removed |
| `kind` | One of the kinds above |
| `stage` | For a query stage failure: `sql_compilation`, `dataframe_compilation`, `source_binding`, `physical_lowering`, `program_description`, `context_creation`, `program_compilation`, `input_load`, `input_admission`, `execution` or `host_export` |
| `layer` | The layer that raised the stage failure: `frontend`, `planner` or `native`; `native` for a failure the native image raised outside a stage |
| `refusal_class` | `unsupported_meaning`, `missing_capability` or `resource_limit` for a refusal; `null` for a nonrefusal error; absence alone does not establish invalid SQL. The [Errors table](../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md) maps SQL codes, planner reasons and native statuses to these classes, including native failures outside a stage. A device with no free MiB to size a context or query is also a refusal, identified by `device_memory_exhausted: true`; a library loaded first that prevents the image from loading is a bootstrap refusal. Neither has a native status or a row in that table. |
| `native_status`, `native_status_name` | The cugeo-geometry-cudf status the native image failed with, in a stage or outside one, as a number and as its C name, such as `25` and `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` |
| `sql_code` | For `sql_compilation`: the SQL frontend's diagnostic code, such as `TypeMismatch` |
| `deciding_origin` | `"binder"` for a canonical diagnostic, `"builder"` for an engine construction error, `"decimal"` for exact construction, or `"coercion"` for typed operand policy; `null` without a common cause. |
| `deciding_code` | The owning variant name, such as `UnsupportedSemanticProperty`, `TypeMismatch` or `MissingInput`. |
| `deciding_subject` | A tagged binder subject: `{"Node":{"Expression":2}}`, `{"Node":{"Relation":0}}`, `{"Node":"Root"}`, or a direct `Relation`, `Expression`, `Field`, `Occurrence` numeric ID or `Text` string. Node and direct IDs remain distinct. `null` for decimal, coercion and builder causes. |
| `deciding_source` | The binder's `{adapter, location}` object, or `null` if none was supplied. `location` is a string, including `byte:7` for a byte offset. `null` for decimal, coercion and builder causes. |
| `deciding_payload` | Binder `{detail: string}`; builder `{input: string}` for missing/ambiguous inputs, `{limit: string}` for a limit, or `{}` for another builder error. Decimal `{}`; coercion `{mode, reason, index, types, construction}`. |
| `sqlstate` | The SQLSTATE cuGeo raises, in PostgreSQL's code space; the [SQL frontend and refusal table](contracts/refusal-classes.toml) and [native status table](../../backends/cudf/contracts/status-classes.toml) give the checked mappings. |
| `device_memory_exhausted` | `true` when the native image failed with a status a smaller unit of work may fit: `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` (device memory) or `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED` (an extent or capacity limit); or when the device has no free MiB to size a context or a query from, which reports the SQLSTATE of `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` |
| `host_memory_exhausted` | `true` when the native image failed with `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`: host memory ran out, such as pinned memory and its pageable fallback for a host-device copy, a context's host allocator, or a host allocation of the GPU library's own. A smaller unit of work may fit |
| `message` | Human-readable text; its wording is not stable, so decide on the other fields |

The five `deciding_*` fields are all `null` without a common cause.
SQL compilation supplies binder, decimal and coercion causes in layer `frontend`.
SQL subjects, locations and diagnostic codes describe the frontend presentation;
the deciding fields retain the actual shared cause independently. A coercion payload
records the mode, typed reason, operand index, canonical operand types and optional
nested Decimal construction error. Operand-indexed allocation failures retain
`construction: "ResourceLimit"`; vector allocation has both `index` and
`construction` null. Decimal and coercion causes have no binder subject or source.
Bound-query
preparation can supply `CachedPlanMismatch` at `source_binding`/`planner`.
The schema also describes Rust builder causes retained by fragment/dataframe
interfaces; `session.sql` and `cugeo-geometry-query` do not produce builder causes.
With a common cause, its classification takes precedence over the coarse SQL code.
For example, XYZ `ST_Area` retains SQL `Unsupported` and layer `frontend`, but
`binder/UnsupportedSemanticProperty` gives `missing_capability` and SQLSTATE `0A000`.
`binder/TypeMismatch` is an Error with no refusal class or inferred SQLSTATE;
it does not by itself establish whether PostgreSQL rejects the request.

`sqlstate` comes from the first of the common cause, the SQL frontend's code, the native status
and the refusal class that determines one. The
[SQL frontend and refusal table](contracts/refusal-classes.toml) and
[native status table](../../backends/cudf/contracts/status-classes.toml)
give those codes. It equals PostgreSQL's SQLSTATE only where PostgreSQL raises
an error for the same query and data: for example, a value out of range, a
division by zero, a scalar subquery with more than one row, a geometry SRID
that does not match its column's, mixed SRID geometries, a negative
`ST_DWithin` radius, or a NaN or infinite `ST_Buffer` distance. cuGeo's
internal failures are not PostgreSQL errors. A refusal means cuGeo cannot
compute an answer that PostgreSQL returns; the tables distinguish unsupported
work, exhausted resources and configured limits. Some codes name an error
class rather than an exact condition. Many SQL frontend errors carry `null`.

For example, when the native image refuses a program during compilation,
`cugeo-geometry-query` writes this query failure record:

```json
{"device_memory_exhausted":false,"host_memory_exhausted":false,"kind":"query","layer":"native","message":"local-file query failed during ProgramCompilation (layer: native): …","native_status":25,"native_status_name":"CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE","refusal_class":"missing_capability","sql_code":null,"sqlstate":"0A000","stage":"program_compilation","query_error":2,"deciding_origin":null,"deciding_code":null,"deciding_subject":null,"deciding_source":null,"deciding_payload":null}
```

The [native status mapping](../../backends/cudf/contracts/status-classes.toml)
determines its `refusal_class` and `sqlstate`; use those fields rather than
parsing `message` to classify the failure.

Set `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1` to write JSON-lines stage measurements to standard
error; a `scan_plan` event names its `input` and the number of `chunks` (scan
chunks or partitions) it planned. A `table_import` event reports each table
or chunk a file source hands to the native image: its `input`, its `rows`, its
ordinary `columns`, and the Text and the Binary columns among them (WKB kept
as Binary included) read with Int32 and with Int64 offsets
(`text_int32_offsets_columns`, `text_int64_offsets_columns`,
`binary_int32_offsets_columns`, `binary_int64_offsets_columns`). A
`wkb_release` event, just before such a table's `table_import`, reports the
WKB columns its load freed after decode because no Read reads them raw: its
`input`, the number of `columns`, the `released_bytes`, the device bytes the
table still holds (`retained_bytes`) and `elapsed_ms`; a load that frees none
reports no event. A
`parquet_filtered_read` event reports each filtered Parquet read that is not
a complete read: its `row_groups_read`, the `selection_batches` its read of
a row filter's column took (0 when it read none, as without a row filter),
the `batches` its projected decode of the row groups read took (0 when it
decoded none, as for an integer filter's projection of its filter column
alone), and its `refused_batches`, batches of either the device memory
refused and that ran again as smaller ones (`cugeo_geometry_cudf_parquet_source_read_filtered` in
`backends/cudf/include/cugeo/geometry/cudf/api.h`). Of the row filter's
read it also reports the `reader_filter_batches` libcudf filtered, the
`explicit_filter_batches` filtered after the read, the
`reader_row_groups_pruned` the reader filter's batches did not decode, the
`gather_rows`, the rows of the largest host gather map one decode batch
holds (0 when no batch gathers), and the `selected_rows`. A `select`
event names each plan the query runs: the first, and each plan made again
after the data refused a geometry family the previous plan chose.
The `native_program` event reports `identity` as the native program's `[hi, lo]`
pair and `reused` when the context retains the matching compiled program.
The context retains up to 16 native programs and 16 verified preparations,
releasing the least recently used entry when full. A preparation is admitted
only when its canonical wire form, declarations, options and planning facts total
at most 1 MiB. The `prepared_plan` event reports `reused` on a preparation hit.
The key hashes the exact bound plan, its declaration/environment pair,
parameter types, options, backend digest and source facts: row counts for
inputs the plan reads, filter-pushdown support, WKB availability and bbox
pruning support. Execution parameter values do not enter it.
A changed schema, CRS, parameter type, option or consumed statistic misses.
Replacing a registration or file with the same planning facts preserves reuse;
inputs are rebound on every hit. Registered source tables remain caller-owned.

The context also retains up to 32 Parquet source handles, whose files total
at most 64 MiB, with at most 4096 files per source. Their parsed footers and
datasources are reused while directory membership and the native handle's file
stamps (device, inode, size, modification and status-change times) match the
current files; a changed file opens afresh. Larger sources use the ordinary
reader. This identity check does not provide a concurrent-write snapshot.
A result retains the owners it needs after the caller releases its program
or context. The
[parameter execution and lifetime tests](tests/live/qual_order_live.rs) check
program reuse across rebinding and retained result ownership.
`selection` gives the route and its stage implementations, and `fused`
lists, in stage order, the fused implementations Select chose only because
fusion is enabled. A plan whose
`fused` is empty is the plan `--force-generic` selects. A
`prepared_eviction` event reports retained prepared geometry released for
the query: with `trigger` `allocation`, once per query that released any,
the `indexes` and `geometries` released when its allocations were refused
and their `released_bytes`; with `trigger` `child`, the same, released
before the cugeo-geometry-cuda child decoded a region input that fit only without
them; with `trigger` `attempt`, the `tier` (`index` or `geometry`) and
`released_bytes` released after an attempt ran out of device memory. Each
`reclaim_retry` event is such an attempt run again, and each
`partition_fallback` event an attempt run again with its input in smaller
partitions. A `partner_stream_fallback` event is the execution run again,
after its shared tables ran out of device memory and neither step relieved
it, with a Read of `streamed_input` streamed beside its pair-join partner;
`failed_stage` and `detail` describe the exhaustion it follows. Profiling
adds synchronization for attribution; leave it off
for ordinary execution.

`cugeo-geometry-query` owns its process, so it makes choices a library embedding does not:
it asks the backend to start libcudf's pinned-host pool at 4 MiB
(`cugeo_geometry_cudf_pinned_host_pool_size_set`; a `LIBCUDF_PINNED_POOL_SIZE` you set
overrides it), sizes KvikIO's bounce buffers to its task size
(`KVIKIO_BOUNCE_BUFFER_SIZE`) unless that variable is already set, and keeps
the device pool's free memory until it exits instead of trimming it after the
query. Leave
`CUDA_MODULE_LOADING` at CUDA's lazy default: eager loading adds about a
second per query.

After its query and result-output scope, `cugeo-geometry-query` explicitly calls
`NativeQueryBootstrap::trim_io_pinned_cache(0)` once. A query or output failure
stays primary; a secondary trim failure is reported under
`query_cleanup_error` before the primary record, with the ordinary failure
record as its value.
A trim-only failure uses the existing native bootstrap failure classification
and exits nonzero. Help, argument and SQL-file input failures do not trim.

Direct Rust applications can call the same method after their chosen batch.
It validates the loaded image and optional expected digest without creating a
query context or changing process-owner policy. It frees available buffers in
KvikIO's process-wide CUDA-pinned POSIX bounce cache and returns bytes freed
after successful context cleanup. The ordinal supplies a primary CUDA context
for portable host frees, not a per-device cache filter. Borrowers stay valid,
can return later, and later work can refill the cache. Finish relevant work and
return its buffers before trimming if seeking clean exit; keep CUDA available.
Errors can follow partial frees, and driver cleanup failure can prevent context
restoration. Query helpers, session close and context destruction do not trim.
This operation does not release libcudf's default pinned pool or device reserve,
and does not establish global I/O completion or a durable empty cache.

For a complete example using the tiny files included in this checkout, see
[Run your first spatial join](../../docs/site/guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.md).

`ImplementationIdentity.schema_digest` identifies the capability declaration
schema. `capability_schema_digest()` hashes canonical JSON containing the exact
UTF-8 sources `capability.rs`, `capability/identity.rs`,
`capability/contracts.rs`, `capability/window.rs`, `ir/boundary.rs`,
`ir/operation.rs` and `mod.rs`, and the upstream `plan_schema_digest()`, under
the `cugeo/capability-schema` domain. The source strings contain no computed
identity values; changes to the declaration closure conservatively invalidate
the identity.
A requirement carries its plan's registered semantic profile and content
digest. An implementation identity declares the (profile, digest) pairs the
implementation satisfies; program verification admits a selection only when
the plan's pair is one of them. The cugeo-geometry-cudf image identities declare the
PostGIS profile. Provider-supplied implementation names and versions retain
their provider-owned identity.
