# cuGeo geometry contributor guide

cugeo-geometry is cuGeo's CUDA-native, end-to-end OGC vector geometry
library. Read this guide with the [repository guide](../AGENTS.md).

PostgreSQL and PostGIS define cugeo-geometry's answers, not its algorithms.
Match their last bits where cheap or required by a consumer. Boolean
predicates are exact: where the reference's floating-point arithmetic gives
another answer, cugeo-geometry returns the exact one, its stored oracle takes
that answer from an independent exact model, and its contract states the
divergence. SQL is the first
frontend, not the boundary: canonical plans, the CUDA SDK and engine adapters
serve any frontend and host engine.

## Start here

Read the [README](README.md), [development checks](docs/implementation/development-checks.md)
and [architecture guide](docs/implementation/engine-neutral-spatial-architecture.md).

For user and contributor documentation, read [docs/AGENTS.md](docs/AGENTS.md)
with the shared cugeo-docs-writing skill.

The [repository guide](../AGENTS.md#skills) lists the shared skills and their
geometry extensions. Geometry also has these standalone skills:

- [cugeo-geometry-gpu-engineering](.agents/skills/cugeo-geometry-gpu-engineering/SKILL.md):
  kernels, device passes, memory, streams, numerics and reference operations.
- [cugeo-geometry-benchmarking](.agents/skills/cugeo-geometry-benchmarking/SKILL.md):
  SpatialBench, regressions and [baselines](docs/implementation/benchmark-baselines.md).

## Map

Meaning flows from a frontend through `spatial-plan` and `spatial-execution`
to an engine adapter and `spatial-cuda`. `spatial-plan` and `spatial-cuda`
depend on no other cuGeo component. The host engine owns tables and relational
operators; the CUDA SDK owns spatial computation.

| Path | Owns | Guide |
| --- | --- | --- |
| `crates/plan` | Operation meaning: catalog, binder, Normalize and canonical plans | [AGENTS.md](crates/plan/AGENTS.md) |
| `crates/sql` | PostgreSQL/PostGIS SQL frontend | [AGENTS.md](crates/sql/AGENTS.md) |
| `crates/execution` | Physical planning, Select and native runtime driving | [AGENTS.md](crates/execution/AGENTS.md) |
| `crates/python` | PyO3 extension `cugeo.geometry._rust` | [AGENTS.md](crates/execution/AGENTS.md#python) |
| `crates/execution-c` | C fragment compilation bridge for engines | [AGENTS.md](crates/execution/AGENTS.md#c-binding) |
| `crates/cases` | CPU planning and admission tests, program pins | [AGENTS.md](crates/cases/AGENTS.md) |
| `backends/cuda` | CUDA spatial SDK, C ABI, geometry and indexes | [AGENTS.md](backends/cuda/AGENTS.md) |
| `backends/cudf` | Native admission and dataframe composition through libcudf | [AGENTS.md](backends/cudf/AGENTS.md) |
| `backends/cudf-interop` | Shared cuDF-to-SDK sessions, WKB columns, pair gathers and column checks | [AGENTS.md](backends/cudf-interop/AGENTS.md) |
| `backends/velox` | Velox engine adapter | [AGENTS.md](backends/velox/AGENTS.md) |
| `common/metadata` | Host-only GeoParquet metadata interpretation | [AGENTS.md](common/metadata/AGENTS.md) |
| `python/cugeo/geometry` | Python SQL and file-source API | [AGENTS.md](crates/execution/AGENTS.md#python) |
| `tools` | Checks, generators, oracles and evidence writers | [AGENTS.md](tools/AGENTS.md) |
| `../.githooks` | Pre-commit and pre-merge-commit hooks: the SPDX header fix, then the generator checks | [AGENTS.md](tools/AGENTS.md#pre-commit-hook) |
| `tests` | Qualification checks, fixtures, oracle pin and Python API tests | [tools/AGENTS.md](tools/AGENTS.md) |
| `docs` | User, contributor and design documentation | `docs/` |
| `third_party` | Vendored material and licenses | [NOTICE](NOTICE) |

`spatial-plan` owns operations, types, NULL and empty behavior,
multiplicity, CRS, errors and implementation requirements. Engine adapters
compose planning, the host engine and the CUDA SDK. `cudf-interop` depends
on no engine, frontend or Rust crate. The spatial index contract, exact
predicate, SQL parser and semantic catalog each have one owner.

Put new code in its component.
[Where things go](docs/implementation/where-things-go.md) names the locations
for production code, headers, tests, fixtures, oracles and tools.

`../.githooks` holds the pre-commit and pre-merge-commit hooks, which add the SPDX header to staged
files and then only check;
[tools/AGENTS.md](tools/AGENTS.md#pre-commit-hook) describes their driver.
`build/`, `target/`, `benchmark-results/`, `datasets/` and `scratch/` hold
local state.

## Key concepts

- **Canonical plan**: a query's verified meaning, independent of frontend and engine.
- **Stage program**: the physical plan Rust emits and native admission judges.
- **Row domain**: the identity of the ordered rows geometry and results refer to.

## Architecture rules

- **Generalize.** Within a supported semantic, type and geometry scope, support
  ordinary relational composition. Dispatch reads canonical types, lineage
  and row domains.
- **Admit consistently.** Rust selection and spatial-cudf CPU admission change
  together; `crates/cases/tests/cases/stage_admission_oracle.rs`
  cross-checks them. An SDK capability change updates the spatial-cudf and
  Rust code that relies on it in the same change.
- **Facts per expression, delivery per relation.** Geometry facts belong to a
  column or expression; streaming, materialization and partitioning belong
  to a relation.
- **Row identity is correctness.** A relational transform preserves its row
  domain, maps to it explicitly, or creates a new one. Reuse is keyed by owner
  and version identities.
- **Benchmarks.** [Generalize performance](../AGENTS.md#architecture-rules)
  covers SpatialBench and the case corpus
  ([cugeo-geometry-benchmarking](.agents/skills/cugeo-geometry-benchmarking/SKILL.md)).
- **Layer tables are the map.** `backends/cuda/engine-layers.toml`,
  `backends/velox/adapter-layers.toml` and
  `backends/cudf-interop/interop-layers.toml` assign covered source files to
  layers and fix include direction and line budgets. `tools/engine_layers.py`
  and `tools/adapter_layers.py --root <component>` enforce them. Keep every
  file within its `[budget]` and split a file in a change that only moves code.

## Correctness

- **The reference.** PostgreSQL and PostGIS are the independent oracle. Their
  stored outputs follow the [stored-oracle rule](../AGENTS.md#correctness), and
  `tests/fixtures/reference-environment.json` records the build that produced
  them. For the eager Python planar source-CRS surface with XY Point,
  LineString, Polygon and MultiPolygon, the locked GeoPandas 1.1.4 and pandas 3.0.3 (Linux)
  environment independently defines constructor, projection, occurrence index,
  return-container, missing-value presentation, row-wise eager `dropna` and
  source-CRS container metadata and exact WKB geometry factorization equivalence.
  Columns mixing LineString with MultiPolygon admit only EMPTY MultiPolygon
  rows. Point/Polygon/MultiPolygon mixtures admit nonempty MultiPolygon.
  Eager length uses PostGIS line lengths and polygonal perimeters.
  CRS interpretation and transformation remain owned by cugeo-proj.
  Bounded eager `drop_duplicates`
  uses that geometry relation consistently and the pinned container's ordinary
  attributes and method presentation, including the documented single-geometry
  signed-zero difference.
  The same pinned container defines the signatures, return containers, indexes,
  missing-value presentation and geographic warnings of eager `touches`,
  `disjoint`, scalar-only `covered_by`, `is_empty`, `total_bounds` and `centroid`, for both Series and active-geometry
  frames in this bounded profile.
  Eager `envelope` uses that pinned container's read-only property, unnamed
  GeoSeries and occurrence-index presentation, with PostGIS geometry answers:
  collapsed boxes can yield Point or LineString, and EMPTY retains its family
  and members. The selected source CRS is inherited without a warning or
  transform; nonfinite Points remain a classified capability gap.
  For bounded eager scalar `buffer`, the pinned container defines signature,
  defaults, argument validity and precedence, geographic warnings, and result
  container/index/CRS presentation. The admitted options are round cap/join,
  two-sided buffers and integer quadrant resolution through 65536 over the
  installed XY Point/polygonal source profiles. Eager scalar NaN gives missing
  geometry even for EMPTY; either infinity raises ValueError for any present
  geometry, including EMPTY, and succeeds for all-missing or zero-row inputs.
  These eager presentations leave SQL/native Buffer semantics unchanged.
  Stored pinned PostGIS outputs remain Buffer's geometry authority, compared
  by the native BUFFER contract; stored container answers define only the
  explicitly bounded presentation and argument behavior.
  The same pinned container defines eager `set_crs` argument precedence,
  return containers, in-place wrapper aliases, occurrence indexes and unchanged
  values. Equivalent targets retain cuGeo's original complete declaration,
  source state and actual stored SRID; this explicit representation difference
  does not adopt the reference's target spelling. CRS interpretation remains
  owned by cugeo-proj; native SetSrid answers use stored PostGIS captures.
  For eager inner/left `sjoin(..., predicate="intersects")`, that pinned
  container also defines the method/module signatures, argument validity and
  precedence, reset-index/suffix naming, index and missing-value presentation,
  and retained active/secondary geometry metadata. Results preserve left
  occurrence order; matching partners within each occurrence form a bag.
  This allowance covers the eager/public-cuDF-admitted payload domain and
  matching canonical active CRS declarations only.
  For eager Series-to-Series Intersects and Distance, the pinned container defines
  ordered occurrence alignment, index metadata, Boolean/float64 presentation and warnings over
  homogeneous non-null integer or string indexes. Equal indexes pair by
  position; unequal aligned indexes expand outer duplicate pairs. For Intersects,
  positional pairs of LineString with Point, Polygon or MultiPolygon execute in
  either order. Aligning unequal indexes with a LineString operand in
  Intersects raises a capability refusal.
  Both operands retain the eager XY profile, strictly equivalent CRS and actual
  Session owner.
  Bounded eager inner/left `sjoin_nearest` uses the same pinned container for
  signatures, naming, payload, occurrence index and retained metadata. Native
  all-minimum selection uses exact binary64 equality and inclusive cutoff;
  independent-reference membership varies only within the nearest contract's
  numerical band. Demanded unresolved distance is a missing capability.
  This amendment covers only
  the [eager interface contract](python/cugeo/geometry/README.md#eager-container-contract).
  PostGIS remains the geometry and native-error oracle. A disagreement fails
  validation; neither reference is silently rebaselined.
  For eager scalar `dwithin`, the same pinned container defines signature,
  Boolean result/index/name presentation, scalar numeric argument categories
  and geographic warnings. PostGIS defines geometry and native errors,
  including negative-radius errors on demanded present pairs. Positive
  thresholds retain the native numerical band and zero-radius predicates
  remain exact. Nonfinite radii, Series operands and radius arrays remain
  classified capability gaps.
- **Rows before aggregates.** Join and adapter tests compare full result rows,
  including payload columns, duplicates and NULLs, before counts or other
  aggregates.
- **Test composition** across consumers, joins, filters, NULL and empty values,
  and delivery modes.
- **Write and review tests** with the shared cugeo-test-writing skill, its
  [geometry extension](.agents/skills/cugeo-geometry-test-writing/SKILL.md)
  and the [test-writing guide](docs/site/writing-tests.md).

## Toolchain floor

- Rust 1.85.1 (`rust-toolchain.toml`, `rust-version` in `Cargo.toml`). Build
  entry points run cargo in this directory; the `rust-toolchain` gate suite
  fails on a mismatched rustc, cargo, clippy or rustfmt.
- Python 3.12 (`requires-python` in `pyproject.toml`), through `uv`.
  `cugeo.geometry._rust` uses the stable ABI from 3.12 (`abi3-py312` in
  `crates/python/Cargo.toml`).
- CMake 3.28; CMake 4.0 for configurations that load libcudf and RMM:
  `backends/cudf-interop`, `backends/velox` and
  `backends/cudf` outside descriptor-validation mode. CUDA 13.x.
- Dependency ranges are in `SPATIAL_CUDF_*_VERSION_MIN` and
  `SPATIAL_CUDF_*_VERSION_MAX_EXCLUSIVE` in
  `backends/cudf/CMakeLists.txt`, and the CCCL check in
  `backends/cuda/cmake/Dependencies.cmake`.
- Configure `build/native` only with `tools/build_native.sh` or its
  environment's `build/native/env/bin/cmake`, and run its tests with
  `build/native/env/bin/ctest`; the system CMake breaks the tree's test links
  ([spatial-cudf README](backends/cudf/README.md#build-from-a-fresh-clone)).
