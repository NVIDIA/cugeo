<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Engine-neutral spatial architecture

This document states the decisions that let another frontend or execution
engine join cuGeo without redesigning geometry representation, semantic
admission, native ownership or spatial result production. It describes what
exists on `main` and the rules new code follows. It does not describe work in
an external execution engine; [Engine adapters](#engine-adapters) links to the
adapter documentation.

Engine-neutral means that dataframe and query engines are sibling adapters
over the standalone CUDA spatial provider. It does not mean that the CUDA
kernels run on a CPU, HIP or another compute provider.

The architecture rests on six decisions:

1. PostGIS behavior is a named semantic profile.
2. Canonical operations and physical dispatch are independent of their frontend.
3. GeoArrow, carried through Arrow C Data and Arrow C Device, is the public
   geometry interchange.
4. Provider-normalized geometry and index layouts are private to `cugeo-geometry-cuda`.
5. Geometry ownership, readiness and row-domain identity travel together.
6. Spatial results use reusable scalar, selection, pair, prepared-state and
   geometry forms.

## Project boundary

Each package owns one concern:

- `cugeo-geometry-plan` owns operation meaning, types, semantic profiles, canonical
  row domains, and the requirements an implementation must satisfy.
- `cugeo-geometry-sql` maps one bounded SQL dialect onto that meaning.
- `cugeo-geometry-execution` performs physical selection and admits a capability only
  when it satisfies every semantic and physical requirement.
  `cugeo-geometry-execution-c` exposes its fragment compilation to engines through the
  C headers `cugeo/geometry/fragment.h` and `cugeo/geometry/function.h`.
- `cugeo-geometry-cuda` owns geometry import, validation, preparation, indexing,
  spatial computation, exact spatial predicates and spatial result production.
- `cugeo-geometry-cudf` owns libcudf tables and ordinary dataframe operations, and
  composes `cugeo-geometry-cuda` capabilities.
- `cugeo-geometry-cudf-interop` owns the cuDF-to-SDK plumbing that cuDF-based
  adapters share: SDK sessions over the engine's resource, WKB column decode
  and export, and pair gathers.

Each execution adapter acquires its own tables, including Parquet scanning and
row-group scheduling. GeoParquet metadata interpretation
(`common/metadata`) and the GeoArrow geometry contract are shared; a
libcudf scanner and its table representation are not.

```mermaid
flowchart TD
    SQL[PostGIS-style SQL] --> SPATIALSQL[cugeo-geometry-sql]
    PYSQL[Python SQL calls] --> SPATIALSQL
    PYDF[Python deferred dataframe requests] --> DF[Rust dataframe intent]
    DF --> PLAN
    TYPED[Typed Rust caller: bind or restore] --> PLAN[cugeo-geometry-plan]
    SPATIALSQL --> PLAN
    PLAN --> EXEC[cugeo-geometry-execution admission and lowering]

    EXEC --> CUGEO_GEOMETRY_CUDF[cugeo-geometry-cudf]
    EXEC --> FRAG[cugeo-geometry-execution-c fragments]
    FRAG --> VELOX[cugeo-geometry-velox]
    CUGEO_GEOMETRY_CUDF --> CUDF[libcudf relational operations]
    CUGEO_GEOMETRY_CUDF --> CUGEO_GEOMETRY_CUDA[cugeo-geometry-cuda]
    VELOX --> INTEROP[cugeo-geometry-cudf-interop]
    CUGEO_GEOMETRY_CUDF --> INTEROP
    INTEROP --> CUGEO_GEOMETRY_CUDA
    NATIVE[Direct native SDK caller] --> CUGEO_GEOMETRY_CUDA

    GEO[GeoArrow via Arrow C Data and C Device] <--> CUGEO_GEOMETRY_CUDA
    CUGEO_GEOMETRY_CUDA --> PRIVATE[Private geometry views, indexes and kernels]
```

The dependency direction is acyclic. `cugeo-geometry-cuda` does not know SQL,
canonical plans or libcudf, and `cugeo-geometry-plan` does not know CUDA types. A
frontend does not select kernels, and an execution adapter does not add a SQL
parser or a second semantic authority.

Python SQL calls and deferred dataframe requests share canonical binding,
source discovery and execution. The Rust dataframe frontend lowers immutable
intent through `EngineBuilder`; collection uses the existing session and
retained result or reader. The [Python API reference](../../python/cugeo/geometry/README.md)
describes construction and collection. The [SQL spatial join tutorial](../site/guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.md)
and [deferred query tutorial](../site/guide/tutorial/count-observations-by-region-in-one-deferred-query.md)
show both interfaces.

The Python SQL session initializes CUDA and its native context lazily on first
query or table registration; later queries reuse that session context. First-result latency covers
the work from query submission through delivery in the form the caller consumes,
including initialization, reads, execution and any host export. Report process
startup separately when it precedes submission. Warm-query latency uses the same
session after first use and includes the corresponding work through delivery.
Compare fresh-process first use with a minimal CUDA driver and primary-context
probe on the same device, interleaved under comparable GPU load. The probe
measures driver initialization, not native library loading, context setup,
first-read setup, planning, kernel loading, execution or export. Profile these
phases separately; overlapping spans and variation between processes prevent
treating a single difference as exact overhead. Warm reads and execution can
also slow under GPU contention. Compare identical SQL, inputs and delivery
steps, and measure from process start when comparing initialization schedules.

## Keep one spatial authority without freezing one algorithm

One owning package does not mean one algorithm. `cugeo-geometry-cuda` owns one
geometry, index, exact-predicate and spatial-result contract and chooses among
several internal strategies behind it. The candidate-index seam
(`backends/cuda/src/index/candidate_index.h`) names four strategies:
unpruned, binary BVH, packed STR and point quadtree. It owns view identity,
bounded cursor progress, capacity and terminal states, cancellation
checkpoints and telemetry for all of them. One entry point,
`backends/cuda/src/index/selection.h`, chooses among them by a
declared rule table: the prepared Region pair cursor runs packed STR when the
right index holds it, or under `ST_DWithin` when its probes repay the build,
and the BVH otherwise
(`backends/cuda/contracts/candidate-index-selection.md`). Every
other consumer traverses the prepared BVH in its own kernels, exact nearest
search and the KNN bound walk by construction. Adding or replacing a
strategy behind the seam does not create another authority.

Adapters prepare relational inputs, request a provider capability, carry
opaque prepared state and consume provider results. They do not add a second
spatial index or exact predicate in `cugeo-geometry-cudf`, another engine adapter or
a compatibility layer. Reference implementations stay explicit test oracles
and never become a product path.

## Separate the three public contracts

| Contract | Authority | Purpose |
| --- | --- | --- |
| Canonical semantics | `cugeo-geometry-plan` | Operation meaning, types, NULL and empty behavior, CRS rules, error behavior and result shape |
| Geometry interchange | GeoArrow extension metadata in Arrow C Data, plus Arrow C Device arrays | Geometry buffers, metadata, device location, readiness and ownership |
| Native capabilities | `cugeo-geometry-cuda` | Executable operations, accepted geometry properties, result forms, resources and completion |

Keeping these apart prevents two mistakes: a geometry format does not define
the meaning of `Distance` or `Intersects`, and a native kernel name does not
prove compatibility with a SQL function occurrence.

## Semantic profiles

A semantic profile names the reference behavior a plan follows. Every
canonical operation occurrence resolves to:

- a stable operation meaning and content digest;
- the plan's semantic profile;
- argument and result types;
- NULL and typed-empty behavior;
- dimensional and boundary behavior;
- CRS compatibility and error rules;
- externally observable precision and numerical behavior;
- evaluation and error ordering; and
- the algebraic properties that permit a rewrite or physical optimization.

The profile is plan-level: `SemanticEnvironment` carries `profile` and
`profile_digest`, and every occurrence in the plan inherits them. A plan names
one profile; no plan mixes profiles. `catalog::Profile` in
`crates/plan/src/catalog.rs` registers two:

| Profile | Reference | Admits |
| --- | --- | --- |
| `postgis:3.6.4:geometry:xy` | PostgreSQL 18.6, PostGIS 3.6.4 | Every catalog operation |
| `presto:velox-7a876d3:geometry:xy` | Presto's native worker, Velox commit `7a876d3` | `spatial:area`, `spatial:npoints` and `spatial:centroid`, each over one Geometry operand, and `spatial:distance` over two, each operand declared Point, Polygon or both; `spatial:within(point, polygon)` and `spatial:contains(polygon, point)` over a Geometry operand declared Point and one declared Polygon, and `spatial:intersects` over such a Point and Polygon in either order; `core:case_when` over any operands, with each spatial call inside it checked on its own; no KNN join |

The catalog's operations are shared. A profile's definition lists the
contracts of the operations it admits, and its digest is the content digest
of that definition. Validation rejects a profile id and digest pair that is
not registered with `DiagnosticCode::UnsupportedProfile`, a missing
capability. The binder refuses an operation the plan's profile does not admit,
or an admitted operation over operand types it does not admit, with
`DiagnosticCode::OperationOutsideProfile`, an unsupported meaning, before
Select sees the plan. `crates/plan/tests/plan/profiles.rs` tests both.
Profile-specific rules belong in profile data, not in new APIs that assume
PostGIS.

Where the profiles' references give one operation different meanings, the
bound call carries a typed variant (`CallVariant` in
`crates/plan/src/plan.rs`). `Profile::variant` is the one rule that
maps a profile and operation to it, and the binder applies it; Select, the C
function recipe, the engine adapter and the CUDA SDK read the variant, never
the profile. A call whose variant is the catalog's serializes none, so a
PostGIS plan's bytes and digest do not depend on the carrier.

| Variant | PostGIS | Presto |
| --- | --- | --- |
| `ring_closure` of `spatial:npoints` | `Counted`: every stored vertex | `Omitted`: each Polygon ring less its closing point |
| `empty_result` of `spatial:centroid` | `Empty`: POINT EMPTY | `Null`: NULL, so the result is nullable |

The Presto profile's definition carries the rules that differ from the shared
contracts. A WKB Geometry field decodes as Velox's `ST_GeomFromBinary`
decodes it: X and Y are kept, Z and M are dropped, and an EWKB SRID is
ignored, so the value is planar XY Geometry with SRID 0. Area's precision is
Velox's `ST_Area`; NPoints counts no ring's closing point, and the engine
publishes it as Presto's `bigint`. Centroid's reference is Velox's
`ST_Centroid`, the GEOS 3.10.7 centroid the worker links: a Point is
returned exactly, and each coordinate of a Polygon's lies within
`2^-45 S + 2^-510` of the reference's, S the row's largest finite
coordinate magnitude. Distance's reference is Velox's `ST_Distance`, the GEOS
planar distance of the decoded operands, NULL when either is EMPTY, which cuGeo
answers within `2^-45 S + 2^-510`, S the pair's largest finite coordinate
magnitude; both operands carry SRID 0, so no SRID error arises. Within,
Contains and Intersects are Velox's `ST_Within`, `ST_Contains` and
`ST_Intersects`: false for an EMPTY operand; a Point on a shell or hole
boundary is not within its Polygon and intersects it. The
definition also lists the inputs on which cuGeo is
known to answer differently from the Presto reference, with the answer cuGeo
gives; cuGeo neither refuses nor emulates them:

| Input | Presto | cuGeo |
| --- | --- | --- |
| A Polygon with coordinates near 2^52 or larger | A binary64 ring-area sum that can lose terms | Its own binary64 sum, which can lose other terms; the two can differ from each other and from the exact area |
| A Polygon with a NaN or infinite vertex | NaN | The invalid-geometry decode error |
| A WKB record followed by extra bytes | The record's area; the extra bytes are ignored | The invalid-geometry decode error |
| A Point with a NaN X or Y | POINT EMPTY: `ST_NumPoints` is 0 and `ST_Centroid` is NULL | The Point: NPoints is 1 and Centroid is the Point |
| Within, Contains or Intersects over a Polygon whose ring overlaps itself, as a ring traced twice | False for a Point the ring encloses twice (not one on the ring): GEOS locates by crossing parity | True: the Point's nonzero winding number places it inside |
| Within, Contains or Intersects over a Polygon whose hole crosses its shell, with the Point inside the Polygon's envelope (on its boundary too) | A user error (GEOS TopologyException) | The answer for the Point's location |

An implementation identity declares the (profile, digest) pairs its
implementation satisfies, and program verification admits a selection only
when the plan's pair is one of them. The cugeo-geometry-cudf image identities
declare the PostGIS profile, so a Presto plan is not lowered onto them.

The CUDA SDK has one behavior profile, PostGIS's. An engine adapter runs an
admitted Presto recipe under it and passes the Presto field decode as explicit
decode options (`cudf_interop::wkb_decode_options`: drop Z and M, give every
record the declared SRID); the canonical profile value never reaches the SDK.

A direct `cugeo-geometry-cuda` caller chooses a capability itself and receives no
dialect-compatibility proof from the Rust planner. The SDK reports its
behavior precisely enough for that choice without importing PostGIS or Rust
concepts into its C ABI. A capability describes its actual behavior; Rust
admission proves that behavior satisfies a canonical occurrence. Matching
names or argument shapes are not proof.

## Canonical plans are frontend-neutral

The canonical graph depends on no SQL text or parser structure. It identifies
operations, fields, expressions, row domains, lineage, ordering, multiplicity
and result contracts by stable typed IDs.

A plan is built in two ways. `cugeo_geometry_plan::bind` takes a typed
`NormalizedPlan` with a schema snapshot, semantic environment and compiler
limits (`crates/plan/src/binder.rs`); `bind_json`, `restore` and
`restore_json` (`crates/plan/src/wire.rs`) build or restore one from
its serialized form. `cugeo-geometry-sql` calls `bind` after it parses and types SQL.

Physical recognition and dispatch read canonical properties only, never:

- SQL text or a SQL hash;
- a query number;
- relation, alias or field spelling;
- fixture or file paths; or
- the frontend that built the graph.

A composed stage, such as the grouped convex-hull-area stage or the fixed-k
point-to-region nearest-neighbor stage, is recognized from the canonical
operations, types, dependencies, row domains and lineage of its whole closure.
Within such a composition, libcudf runs the ordinary joins, grouping,
aggregation, sorting and limits, `cugeo-geometry-cuda` runs the spatial computation,
and `cugeo-geometry-cudf` only recognizes and stages the composition.

Frontend diagnostics may keep source locations and names as annotations.
Annotations never decide execution.

## GeoArrow is the geometry language

The public geometry boundary of `cugeo-geometry-cuda` is the
[GeoArrow extension types](https://geoarrow.org/extension-types.html), carried
by Arrow C Data and the
[Arrow C Device interface](https://arrow.apache.org/docs/format/CDeviceDataInterface.html).
They describe the geometry family and nested offsets, coordinate layout and
dimensions, row validity and typed empty geometry, CRS and edge metadata,
host or device residency, producer readiness, and buffer ownership and
release.

Each layer implements this much of it:

- `cugeo-geometry-cuda` imports native GeoArrow families and `geoarrow.wkb`
  (`cugeo_geometry_cuda_geometry_import_arrow_device`,
  `include/cugeo/geometry/cuda/cuda_interop/geometry_import.h`) by copying them into
  provider storage. It exports geometry
  (`cugeo_geometry_cuda_geometry_export_arrow_device`, `geometry_export.h`) as ISO WKB, as
  PostGIS EWKB, as native GeoArrow of one family, or as per-row bounding boxes.
- `cugeo-geometry-cudf` imports GeoArrow geometry into a context
  (`cugeo_geometry_cudf_context_import_geoarrow_device`) and exports a retained query result
  of every stored type (`cugeo_geometry_cudf_result_export_arrow_device`), bound to a
  consumer stream or unbound. A result geometry column is EWKB or ISO WKB
  with Int64 offsets, or native GeoArrow of one type, as the query's
  `geometry_encoding` and the plan's facts select.
- `cugeo-geometry-execution` exports a retained result from Rust
  (`NativeGroupedResult::export_device`, `SessionResult::export_device`).
- The Python API (`cugeo.geometry.Result`, `python/cugeo/geometry/__init__.py`)
  keeps each result on the GPU. It exports the GPU columns through the Arrow
  PyCapsule device interface, unbound (`__arrow_c_device_array__`,
  `__arrow_c_device_stream__`) or bound to a CUDA stream
  (`Result.export(stream=)`). `__arrow_c_stream__` is a host stream over a host
  copy of the result. Query input comes from files that the `cugeo-geometry-cudf`
  source readers read, and from Arrow data or an earlier result that
  `table_from_arrow` registers on the session's GPU
  ([Python API](../../python/cugeo/geometry/README.md#arrow-and-result-sources)).
  Geometry handed to `cugeo-geometry-cuda` from device memory enters through
  `cugeo_geometry_cuda_geometry_import_arrow_device`.

Native GeoArrow and `geoarrow.wkb` enter the same validation and operation
path after import. Whether import borrows, views or copies a buffer is a
physical detail that may appear in telemetry and never changes semantics.

The four-ordinate coordinate storage and `uint64_t` offset arrays inside
`cugeo-geometry-cuda` are a private normalized layout. The `cugeo_geometry_cuda_*` upload and borrow
descriptors expose that layout. They take no new families, metadata, index
semantics or adapter dependencies; new interchange enters through GeoArrow.

Scalar and row-identity results use narrower native result contracts where
that is more efficient, with explicit ownership and completion rules.

## Geometry travels as typed sidecar state

A dataframe system does not need to understand a spatial index or geometry
object, but it does carry geometry beside relational columns without
serializing it between spatial operations. Two records carry that state:

- `cugeo-geometry-cudf` imports a geometry sidecar
  (`cugeo_geometry_cudf_provider_geometry_sidecar_desc`, `cugeo/geometry/cudf/api.h`) beside a
  table: the field, family mask, axes and SRID, a type digest, the geometry
  version and owner, the row-domain version and owner, the storage owner and
  the CUDA access record.
- `cugeo-geometry-cuda` keys geometry by `cugeo_geometry_cuda_geometry_identity`
  (`cugeo/geometry/cuda/api.h`): a geometry version, a validity assurance and its
  version, and an SRID, with no owner or row-domain identity.
  `cugeo_geometry_cuda_group_keys` identifies caller-given keys by a version alone; row-ordinal
  keys (`CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS`, row i key i) take the geometry's
  identity as their version. `cugeo_geometry_cuda_index_info` reports the region identity and
  key version an index was prepared from.

No record carries GeoArrow schema and device-array ownership together with a
digest of the geometry properties that affect reuse (CRS representation, edge
interpretation, validation assurance). An integer SRID does not identify
GeoArrow CRS metadata.

## Row identity is part of geometry correctness

A geometry handle is meaningful only for the row domain that orders its rows.
Filters, gathers, joins, duplicate selections and sorts create new row domains
even when they reference the same coordinate buffers. Every relational
transform therefore does one of these:

- preserves the existing geometry and row-domain identity;
- carries an explicit selection mapping to the original domain; or
- creates new geometry state with a new row-domain identity.

Prepared geometry and index reuse is keyed by immutable owner and version
identities; raw pointer equality is never enough. Because the SDK identity
holds no owners, a prepared index made for one execution's sidecar is reused
only inside that execution. Across queries, reuse goes through a prepared
geometry object (`cugeo_geometry_cudf_prepared_geometry`), which the caller holds and whose
identity is minted once when it is created. The native context retains the
object's decoded geometry, and the region index the first query over every
row of it prepares, under that identity until the object is released or the
context goes. A later execution reuses them only when its geometry sidecar
names the object's geometry under the object's identity as its owner and
the geometry's version, and only for a frame dense over that geometry; a
selected, reordered or repeating frame prepares its own index. A file-backed
object rechecks each file's device, inode, size and nanosecond modification
and status-change times on every reuse and fails with `CUGEO_GEOMETRY_CUDF_IO_ERROR` when
any changed. Its retained bytes count once in the context's device memory;
an idle index (one no running execution leases) is evicted under memory
pressure and prepared again on its next use. When no idle index is left to
evict, the query session releases idle objects' geometry, and the
next query that names such an object decodes it again from the object's file
or registered WKB column. A table registered from Arrow or from a result is
such an object for each geometry column a query decodes, with no file to
recheck. Adapters do not cache prepared state themselves or rebind it
across table or row-domain owners, even when version words match. Mapping a
host engine's own owner and version identities to prepared objects is not
defined.

## Reusable spatial result forms

`cugeo-geometry-cuda` expresses spatial work through a small result algebra:

| Result form | Use |
| --- | --- |
| nullable Boolean column | predicates in projection or filtering |
| nullable numeric column | distance, area and other metrics |
| selection row IDs | spatial filtering and gather |
| bounded left/right row-ID pages | spatial joins |
| opaque prepared geometry or index | reuse across calls or probe batches |
| geometry | construction and transformation results, exported as WKB, EWKB or GeoArrow |

Spatial pair production is bounded and cursor-based. Its contract defines
multiplicity, row identity, ordering guarantees, continuation, capacity,
cancellation and failure atomicity. Relational attribute gathering, grouping,
aggregation, sorting and final table construction stay outside `cugeo-geometry-cuda`.
A fused spatial capability may consume grouping information or produce
per-group spatial values; that does not move general dataframe execution into
the SDK.

Prepared join state separates reusable build-side preparation from probe-side
execution. Fused operations stay in the SDK when they have direct value or a
measured performance benefit. The physical planner selects one only after
proving that its full result and error behavior matches the canonical
subgraph.

## Consolidate mechanics before adding coordination layers

Repeated provider acquisition, validation, cancellation, release, lease
quarantine, stream synchronization or host/device staging calls for a private
helper in the owning package. `cugeo-geometry-cudf` has shared provider lifecycle
owners for result and lease handling; a new stage uses or extends them instead
of copying stage-local choreography.

Consolidate before proposing a service, registry or cache. A cache needs
measured reuse and keys the complete geometry, owner, row-domain, provider and
semantic identities; it never becomes a second lifecycle or index authority.

## Ownership and stream behavior

GeoArrow device adoption is safe only when ownership and readiness survive the
import. The contract ensures that:

- an imported array's release owner stays alive through its final device use;
- device type, device identifier and CUDA context are validated;
- the explicit work stream waits for producer readiness;
- exported device data publishes completion to its consumer;
- normal execution does not depend on the process default stream;
- adapter-generated host identity, selection, key or offset buffers are
  checked against an explicit envelope before construction;
- partial import and failure release exactly the resources they acquired; and
- cancellation drains or transfers ownership of outstanding device work before
  destruction.

The Arrow Device synchronization event tells the consumer the producer is
ready. It does not prove that the consumer has finished with the buffers;
retained ownership and the release and lease contract protect that. Internal
CUDA events and SDK leases implement these rules without exposing their
representation.

`cugeo-geometry-cuda` owns and accounts for its private geometry, indexes and
scratch. `cugeo-geometry-cudf` owns its libcudf and RMM tables and relational scratch.
Query-wide coordination may enforce a combined cap, but the standalone SDK
requires no RMM or engine-specific allocator type. Host budgets name each
charged allocation; the `cugeo-geometry-cudf` budget field `pinned_host_bytes` also
charges pageable allocations, so a charge to it does not show that an
allocation is page-locked.

## Package responsibilities

### `cugeo-geometry-plan`

- Keeps operation meanings independent of frontend spelling.
- Carries the semantic profile per plan and geometry properties and semantic
  requirements per occurrence.
- Keeps the row-domain and result contracts that native result forms are
  checked against.
- States semantic requirements and holds no physical capability
  (`crates/plan/src/catalog.rs`).

### `cugeo-geometry-sql`

- Is a bounded PostGIS-style frontend that binds the PostGIS profile.
- Translates SQL functions and types into canonical meanings without making
  execution decisions.
- Keeps source information for diagnostics only.

### `cugeo-geometry-execution`

- Lowers from canonical meanings and dependencies, never from query shapes or
  source names.
- Admits a capability by its behavior, never its name, against an
  occurrence's semantic requirements: Select
  (`src/planning/physical/select/`) is the single decider.
- Selects scalar, selection, pair, prepared or geometry result forms
  explicitly.
- Reports a refusal with its class (`RefusalClass`: unsupported meaning,
  missing capability or resource limit) and its rejection layer.
- Keeps engine-specific program serialization below the engine-neutral
  physical graph. The `cugeo-geometry-cudf` descriptor is an adapter ABI, not the
  physical-plan format for other engines.

### `cugeo-geometry-cuda`

- Imports and exports GeoArrow through Arrow C Device.
- Keeps normalized geometry and prepared index layouts private, with several
  strategies behind one provider-owned index contract.
- Describes capabilities in terms Rust admission can compare with semantic
  requirements.
- Exposes scalar, selection, bounded-pair, prepared-state and geometry result
  contracts.
- Keeps context, stream, ownership, cancellation and memory behavior explicit.
- Keeps SQL, libcudf, RMM and engine dependencies out of the SDK.
- Keeps the polygon geometry engine (overlay, union, buffer and clip) layered
  as the [geometry engine architecture](../../backends/cuda/architecture.md)
  describes; `tools/engine_layers.py` checks its layer table.

### `cugeo-geometry-cudf`

- Consumes the same public `cugeo-geometry-cuda` contracts as any other adapter.
- Keeps relational and dataframe work in libcudf.
- Reuses private provider lifecycle and staging helpers before adding caches
  or services, and implements no adapter-owned index or exact spatial
  predicate.
- Keeps its provider-specific sidecar ABI out of the geometry interchange
  contract.

## Architecture checks

Review PostGIS-style and native changes against these checks:

1. Is the new semantic rule part of a named profile?
2. Can the same canonical operation be built without SQL?
3. Does physical dispatch depend only on canonical types, dependencies, row
   domains and capabilities?
4. Is a new geometry layout public because GeoArrow describes it, or is it a
   private provider choice?
5. Are buffer ownership, device readiness, row identity and completion
   explicit?
6. Does the spatial result use a reusable scalar, selection, pair, prepared or
   geometry contract?
7. Does ordinary relational work stay outside `cugeo-geometry-cuda`?
8. Would a caller with a compatible GeoArrow array need to understand
   `cugeo-geometry-cudf` or an internal geometry descriptor?
9. Does the change add an algorithm behind an existing authority, or a second
   authority for spatial indexes, exact predicates, provider lifecycle, SQL
   parsing or geometry interchange? Several algorithms behind one owner are
   welcome; a second authority is not.

## Engine adapters

This document does not specify an engine adapter's operators, function
registration, build integration or query porting. The Velox adapter is
described in its [integration design](velox-cudf-integration-design.md) and
[`backends/velox`](../../backends/velox/AGENTS.md). No adapter
runs Presto C++ through Velox.
