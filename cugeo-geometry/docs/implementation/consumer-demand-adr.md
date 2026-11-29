<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ADR: Consumer demand on generic operators

Paths are relative to `cugeo-geometry/`; a bare `stage_*` file is under
`backends/cudf/src/stage_plan/`, and a `select/` path under
`crates/execution/src/planning/physical/`. Case ids name directories
under `tools/spatialbench_generalization/cases/`.

## Context

A stage program is a chain of generic operators (READ, FILTER, PROJECT,
SPATIAL_JOIN, KNN_JOIN, EQUI_JOIN, AGGREGATE, SORT, TOP_K, LIMIT, WINDOW and
the rest of `cugeo_geometry_cudf_stage_implementation` in
`backends/cudf/include/cugeo/geometry/cudf/api.h`) plus named fused stages.
For a named stage, Select matches a closed region of generic operators in
fixed precedence (`select/mod.rs`), and native admission matches the same
region again (`stage_region_shape.cpp`, `stage_plan_regions.cpp`). Each named stage
has its own ABI value, matcher pair, runtime, contract and admission-oracle
entries; most run their generic composition on a frame their fast path
declines.

A region admits only the operator shapes its matcher lists, so a query of the
same operators in another shape gets none of its technique:

| Case | Change from the admitted shape | Technique it does not get |
| --- | --- | --- |
| `q1-x-extra-filter` | `ST_DWithin(..) AND t_distance > 0` | the DWithin scan's distance, reused by `ST_Distance` (POINT_METRIC_TOP_K) |
| `q11-x-same-zone` | `=` in place of `<>` | spatial join pairs and aggregate counts |
| `nv-pp-building-zone-overlap-area` | two tables in place of a self-join | the area-only overlap (REGION_PAIR_AREAS) |

The techniques the named stages add over their generic composition serve four
needs of a consumer: a reduction of the producer's rows, a count of them, the
rows a TopK keeps, and an expression value the producer computes anyway. No
generic operator knows any of these, so each technique runs only inside its
named region, as one kernel sequence per region.

This record builds on:

- **Demanded evaluation.** A row-level error is raised only when the result
  depends on the erroring value
  ([root guide](../../../AGENTS.md#architecture-rules)). Select's
  evaluation-demand proof (`select/demand.rs`) and
  [scan pruning](scan-pruning-demand.md) apply it to rows. Consumer demand
  applies it to an operator's output: which part of it the result depends on.
- **Streamed roles.** A FILTER or PROJECT takes its input's streamed role
  (`stage_roles.cpp`), so frames reach the consumer without materializing.
  Each stage still evaluates its expressions node by node into columns,
  except the Float64 program (`stage_arithmetic.hpp`), which evaluates a
  whole arithmetic, comparison and CASE subtree per row in one kernel.
- **KNN distance reuse.** Native admission traces an `ST_Distance` of a KNN
  join's operands back to the join (`knn_distance_join` in
  `stage_plan_regions.cpp`), and the evaluator reads the distance the
  KNN_JOIN frame carries: a consumer reading a value its producer computed,
  outside any region.
- **Strategies behind one owner.** The prepared region pair cursor picks its
  candidate strategy from one declared rule table
  (`backends/cuda/src/index/selection.h`,
  [contract](../../backends/cuda/contracts/candidate-index-selection.md)).

## Decision

Each generic stage carries its consumer demand: what its one consumer needs
of its output. Select derives the demand, and the stage records carry it as
demand terms. Native admission chooses each stage's strategy from its demand
and the data's CPU-available facts, and forms fused expression segments,
before device work. A strategy returns exactly what the
operator's default returns to that consumer; a strategy that declines, at
admission or for one frame, runs the default. The named stages' techniques
become owner calls and steps around fused segments behind the generic
operators, built from CCCL, and
their ABI values, region matchers and region shapes go: one ABI value per
generic operator.

### Demand kinds

A term has a kind and names the consumer operation whose records carry its
parameters.

| Kind | The result depends on the producer's output only through | Parameters, read from the consumer's records | A strategy may deliver |
| --- | --- | --- | --- |
| REDUCE | the groups of AGGREGATE `A` | `A`'s keys and aggregates, read through the items of any PROJECT between | partial groups: rows keyed by `A`'s keys, or by a label that determines them, holding mergeable partial states of `A`'s aggregates |
| BOUND | the rows, or with REDUCE the groups, that TOP_K `T` keeps | `T`'s keys, directions, NULL order and limit | any subset holding every row or group `T` keeps under its total order; a group leaves the subset only once it is complete (see [Strategies](#strategies)) |
| VALUE | call `c` of a later stage, which re-reads the operands of producer operation `p` (the same occurrences, or the same fields by lineage and equal constants, in either order where the catalog states the operation symmetric) or reads `p`'s output | `p` and `c` | `c`'s value as a side column of the frame, which the consumer's segment reads in place of evaluating `c`; or, when every read of `p`'s output is such a call, any output under which each call returns the same value |

A count is REDUCE with COUNT aggregates. SORT, WINDOW, LIMIT, the joins,
SCALARIZE, CONSTANT_JOIN and RESULT take the rows they read whole; no
technique needs to know more about them, so they add no kind.

A term holds its kind and two operation references, and no predicate,
comparison, aggregate kind, key, literal, limit or table. That keeps demand
from becoming a pattern table:

- Select derives every term by one propagation table over operator kinds
  ([Propagation](#propagation)); no step of the derivation reads a predicate,
  a value or a name.
- A strategy reads a query-set value from the referenced records only where
  its kernel computes with it, and admits every value its kernel computes.
  The region reduction reads its AGGREGATE's functions because it computes
  them, and takes every COUNT, SUM and AVG its kernel implements, not the
  one aggregate one query uses.
- A strategy reads only its own operator's records, its terms' consumers'
  records and its inputs' facts. It cannot require a shape elsewhere in the
  plan, such as a TopK above a Project above a Filter; the propagation table
  alone decides what reaches it.
- The admission oracle fails a strategy that only SpatialBench's queries and
  their rewrites reach ([Consistency](#consistency-and-the-admission-oracle)).

### Propagation

Select derives a stage's terms from its one consumer, walking toward the
root:

| Operator between the producer and the term's consumer | REDUCE | BOUND | VALUE |
| --- | --- | --- | --- |
| PROJECT | passes; the consumer's expressions are read through the items | passes | passes |
| FILTER | stops | stops | passes; a side column is compacted with the rows |
| AGGREGATE `A` | the term's consumer is `A` | passes when the producer also carries REDUCE(`A`) | stops |
| any other operator | stops | stops | stops |

Propagation also stops at a relation with more than one consumer and at a
materialized relation (`CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED`). A join is the last
producer a term reaches: its inputs get no terms through it. A FILTER's own
condition, residual conjuncts included, is the producer's work and never
stops a term. Select records each stopped propagation with its subject and
reason, as it records region attempts. The forced-generic route
(`Fusion::Disabled`) plans no fused stage and derives terms as the default
route does, so its stages choose strategies by the same rule table.

### Demand record

```c
/* One consumer demand term (cugeo_geometry_cudf_program_desc.demands). */
typedef uint32_t cugeo_geometry_cudf_demand_kind;
enum {
    CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE = 1, /* consumer: an AGGREGATE operation */
    CUGEO_GEOMETRY_CUDF_DEMAND_BOUND = 2,  /* consumer: a TOP_K operation */
    CUGEO_GEOMETRY_CUDF_DEMAND_VALUE = 3   /* consumer: a call operation */
};
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_demand_kind kind;
    uint64_t producer; /* index of an operation the demanded stage owns */
    uint64_t consumer; /* index of an operation a later stage owns */
    uint64_t reserved[2];
} cugeo_geometry_cudf_stage_demand;
```

`cugeo_geometry_cudf_program_stage` takes `demand_offset` and `demand_count` in place of
`reserved[2]`, and `cugeo_geometry_cudf_program_desc` takes `demand_count` and `demands`, a
gap-free partition in stage order as stage inputs are. The terms enter the
normalized record digest and the program identity. The producer of REDUCE
and BOUND is the stage's relational operation; the producer of VALUE is the
operation whose operands or output the consumer call reads.

Native validation binds each term: the producer operation belongs to the
stage, the consumer operation belongs to a later stage reached through the
propagation table's pass-through operators, and the consumer operation's kind
matches the term's kind. A term that does not bind is `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`.
Binding checks the claim Select made; it never searches for a term Select did
not emit. A term no strategy uses is valid and changes nothing.

### Strategies

Native admission (`StagePlan`, CPU only) chooses one strategy per stage at one
entry point, a rule table in one source listed in
`backends/cudf/cmake/cpu-admission-sources.txt`. Each generic
operator has an ordered list of rows; a row names a strategy and its
admitting facts, the first row whose facts hold wins, and the last row is
DEFAULT, the operator's generic implementation. A row reads:

- the stage's terms and the records they reference;
- CPU-available data facts: declared and checked families, axes and CRS, key
  and value types, NOT NULL declarations, unique keys, residency,
  partitioning, the physical Read and row selection each input binds, and
  row counts the bindings state;
- join-condition facts from the operator's own records, such as a strict
  comparison between two copies of one key;
- device properties of the hardware-property model (compute capability, SM
  count, memory bandwidth, cache size, FP64 rate, free device memory), never
  a device's identity.

Demand says which rows can apply; facts and device properties choose among
them. Each strategy below does strictly less device work than DEFAULT for its
demand, because it skips a materialization or a traversal, so its row precedes
DEFAULT on every device. Device-dependent choices inside a strategy stay with
the owner's existing selectors, such as candidate-index selection and kernel
sizing by SM count. Two rows that trade work differently by device are
ordered by a rule over those properties.

A strategy is not a kernel over a region. It is an owner call or a step
around fused segments ([Fused segments](#fused-segments)): a source that
writes rows and by-products, a terminal step that reduces or selects them,
or both. The region point count is the SDK's count as source and terminal
step; the region reduction is the SDK reduction as a source feeding a
partial-group terminal step.

A strategy keeps the operator's meaning:

- It returns what DEFAULT returns to the consumer: the same rows or groups,
  values within the operation's contract, NULL and EMPTY behavior,
  multiplicity and row errors. An error in a value the consumer does not
  demand is absorbed, as for any undemanded value.
- It declines a frame whose run-time facts fall outside it, such as a Point
  operand of undeclared family holding another family, input rows carrying
  deferred row errors, or a working set past the stage's memory envelope.
  That frame runs DEFAULT, and the consumer takes both forms in one stream:
  AGGREGATE folds rows and merges partial groups into one state, and an
  evaluator reads a by-product where one is present and evaluates the call
  where not.
- Under BOUND with REDUCE, it drops a group only once the group is complete:
  no frame it has not read can add to it. Frame-local pruning is wrong
  otherwise: a group that is second in each of two frames can be first over
  both. The strategy owns that proof and its fallbacks, as the KNN group
  bound's frame protocol does (`stage_knn_group_bound.cpp`): a
  key-disjointness certificate over the frames read so far; on a key repeated
  across frames, a replay of a rewindable input with the repeated keys' rows
  kept whole; and, for an input it cannot rewind or a partitioned target,
  every group delivered unpruned, as REDUCE alone. It holds its candidate
  groups until its input ends, so the AGGREGATE receives only complete groups
  from it.
- It never refuses. Admission of a program depends on no strategy, and only
  real exhaustion raises a resource failure, as for DEFAULT.

A partial group or a side column travels only on a single-consumer,
non-materialized edge, so no other reader sees it, and the program boundary
keeps the operator's logical output kind.

Some rows read no demand. They change how an operator computes its own full
output from join-condition and data facts read at admission, and are the
operator's algorithm choice, as the candidate-index strategies are: the keyed
self-pairs (a strict comparison between the two copies of one integer key of
one row domain), region index sharing (both region inputs bind one physical
Read with one row selection), the Point equality join (both operands Point),
ordinal ranks (ROW_NUMBER without PARTITION BY), the positional rank join
(both keys ordinal ranks) and a SORT over an input already in its key order.
They are tested at the operator against DEFAULT, which
`CUGEO_GEOMETRY_CUDF_STRATEGIES=default` forces.

`StagePlan` records each stage's strategy and segments, and the reason each
earlier row declined, before the first device call. cugeo-geometry-cases' CPU
admission bridge returns them to tests, and the query profile
(`CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`) reports each stage's strategy and segments with the
frames that ran the strategy and DEFAULT.

### Fused segments

A fused chain runs the row-local stages between a READ and its consumer over
a narrowing row selection instead of over compacted frames. It fuses
materialization, not evaluation: every expression still evaluates through
the expression evaluator and its owners, column by column, but only over the
rows still selected, and no stage of the chain writes a frame.

Native admission forms the chains when it chooses strategies
(`stage_segments.{hpp,cpp}`), from the stage graph: the FILTER and PROJECT
stages that follow a READ over single-consumer, non-materialized edges,
without parameter qualifications, into a keyless AGGREGATE or a TOP_K whose
limit is above 0. These are the edge facts that also bound demand
propagation. At formation each PROJECT's demanded items are computed
backward from the consumer: the items a later condition, a later demanded
item or the consumer reads. A chain into any other consumer is not formed,
and its stages run DEFAULT.

The chain runs once per frame of its READ, each chunk of a streamed READ or
the one frame of a resident READ under a resident consumer
(`stage_segment_run.{hpp,cpp}`):

- A FILTER's condition is evaluated over the selected rows as DEFAULT
  evaluates it, with its guarded AND, OR and CASE, conjunct absorption and
  deferred row errors (`qual_mask`, `defer_column_errors`).
  `cub::DeviceSelect::Flagged` turns its TRUE rows into the next selection,
  positions into the frame (`true_positions` in `stage_device_columns.cu`),
  with one host read of the kept count. A FILTER and the FILTERs after it
  whose conditions cannot raise select once: each condition is evaluated over
  the same rows and the results are ANDed on the device, with no host read
  between them. A condition that can raise starts a selection, so it is
  evaluated only over the rows earlier selections kept, as stacked FILTERs
  evaluate it. Value columns follow
  the selection as lazy gathers whose maps compose (`lazy_column`), each
  distinct map once per selection: a column is gathered only when a later
  step reads it, and only at the selected rows. Geometry aligns through the
  gathered row ids.
- A PROJECT evaluates its demanded items over the selected rows; the others
  stay absent.
- A keyless AGGREGATE folds the selected rows through `AggregateState`, which
  reads only its argument columns; COUNT(\*) is the selection's size.
- A TOP_K evaluates its keys over the selected rows only, so they are sized
  to the survivors, selects at most its limit with `top_positions`
  (`cub::DeviceTopK` through the ordered-limit owner), and evaluates the last
  PROJECT's other items over the candidates alone; its items the chain
  already evaluated without row errors, the keys among them, are gathered at
  the candidates. When those other items read only what the last PROJECT's
  input holds over the selected rows (a READ field or an item the chain
  demands of the PROJECT before), they are evaluated over that input at the
  candidates. Otherwise the candidates' rows are gathered from the frame
  and the chain's PROJECTs run again over them; the FILTERs have decided
  those rows and do not run again. Evaluating a value
  is not consuming it: a candidate is not yet a retained row, so an item's
  row error stays deferred with its candidate through every merge of the
  running winners, and raises only when the final consumer reads that value
  on a row the TOP_K keeps (`backends/cudf/contracts/limit.md`,
  "Row-level errors"). A candidate a later frame displaces drops its error
  with it.

A frame runs the chain's stages DEFAULT instead, before any consumer state
changes, when it carries deferred row errors or pair lineage of its own,
when a FILTER's condition defers row errors (DEFAULT then raises or carries
them), or when a column cannot follow a selection lazily: positional
geometry, a deferred value or a column with row errors. The strategy pin and
the query profile label each chain `<first stage>-<last stage>:reduce` or
`:topk`.

Against stage-by-stage evaluation, a chain removes the compacted copy of
every column a FILTER passes on, the PROJECT items no later step reads, and
the evaluation of TopK payload items on rows the selection drops. It adds no
device code beyond the flagged selection. A per-row interpreter that
evaluates a chain's expressions inside one CCCL algorithm is not part of the
design: inlined into a CUB agent it is replicated per item and keeps its
stack in local memory, which costs more than the bandwidth-bound columnar
passes it would save on the short row-local expressions chains carry.

CCCL supplies each step:

| Step | CCCL |
| --- | --- |
| ordinals and positions | `thrust::counting_iterator`, `thrust::sequence` |
| rows over columns, pair pages and selections | `thrust::zip_iterator`, `thrust::permutation_iterator`, `thrust::transform_iterator` |
| a fused chain's selection | `cub::DeviceSelect::Flagged` |
| keyless and segmented reductions | `cub::DeviceReduce`, `cub::DeviceSegmentedReduce`, `cub::DeviceScan` for offsets |
| per-frame TopK over written keys | `cub::DeviceTopK` |
| sorted bag keys and searches | `cub::DeviceSegmentedSort`; `thrust::lower_bound` and `thrust::upper_bound` with the sequential policy inside a functor |
| nullable values and tuples | `cuda::std::optional`, `cuda::std::tuple` |

A hand-written kernel or device function remains only where CCCL has no
primitive:

- the KNN group bound's search
  (`backends/cudf/src/point_region_knn_average_top_k_kernels.cu`):
  CCCL has no primitive for a branch-and-bound nearest search whose pruning
  floor changes while it runs;
- cugeo-geometry-cuda's spatial kernels, which it owns behind its C ABI.

Hash group-by and hash joins stay libcudf's: CCCL has no hash table.

### Consistency and the admission oracle

Each decision has one authority:

- **Demand:** Select, in one module, from the canonical plan and the lowered
  program. Native admission binds terms and never derives one.
- **Strategy and segments:** native admission, in the rule table and the
  segment formation. Select names neither and refuses nothing because of
  either.

Neither side matches a region. The Select matchers (`select/fusion.rs`,
`single_input.rs`, `knn_top_k.rs`, `hull_top_k.rs`, `region_pair.rs`,
`point_pair.rs` and the hull compound in `hull.rs`) and their native region
shapes go.

`crates/cases/tests/cases/stage_admission_oracle.rs` checks strategies
instead of regions:

1. Native admission admits every program Rust plans for the case table, the
   admission probes and the generated compositions, on the default and the
   forced-generic route, and binds every term on both routes.
2. A strategy pin beside `crates/cases/tests/query_stages.tsv` holds
   each case's stages on the default route: the implementation, the demand
   kinds, the strategy and the segments, generated through the CPU bridge with a
   write switch, as `query_stages.tsv` is.
3. Each strategy other than DEFAULT is reached by at least one case whose
   `case.toml` class is `structural` or `novel` and whose id does not start
   with `nv-idiom-`. The check fails on an empty pin, on a strategy it does
   not know, and on a strategy that only canonical, param, surface or idiom
   cases reach.
4. On the forced-generic route, Select plans no fused stage.

The case table declares no geometry families, so whether a frame runs the
strategy is a run-time fact; the change that adds a strategy runs its witness
cases on a GPU and records, from the query profile, the frames that ran it.
The forced-generic differential
(`tools/spatialbench_generalization/differential_buckets.tsv`) grades every
demand strategy against DEFAULT on the same case: for each case whose default
route chooses a strategy other than DEFAULT, it runs the forced-generic route
with `CUGEO_GEOMETRY_CUDF_STRATEGIES=default`, which makes the rule table choose DEFAULT for
every stage, and grades that result against the reference.

### Placement of the named stages' techniques

Witnesses are cases outside SpatialBench's twelve canonical queries that
reach the strategy; "new" marks a case the strategy's change adds. A
strategy's admitting facts are the existing fast path's gates, less the
region-shape rules its demand replaces.

| Technique (named stage) | Owner and strategy | Demand | Admitting facts | Declines to | Witnesses |
| --- | --- | --- | --- | --- | --- |
| Point-to-region reduction into per-region partial states, no pairs (GROUPED_REGION_AGGREGATE, removed) | SPATIAL_JOIN, region reduction ([contract](../../backends/cudf/contracts/region-reduction.md)) | REDUCE | Point×region, INNER or LEFT preserving the region side, no residual conjunct; a Point-first predicate the SDK reduction implements; the Point side from rows, not PAIRS; the group keys read only region-side fields and the arguments only Point-side fields; COUNT(\*), COUNT(x) of a nullable or NOT NULL argument, and SUM and AVG of `int4`, `int8`, `numeric(p, s)` with p at most 18 or an interval, within the SDK's accumulator count; NULL keys form one group and NULL arguments are skipped, as AGGREGATE does; keys are evaluated only on region rows a pair reached; a filtered region side indexes its selected rows; a frame dense over a prepared geometry object's geometry reduces against the object's retained index | DEFAULT: PAIRS to AGGREGATE | `nv-pip-count-by-subtype`, `nv-pip-covers-count`, `nv-shape-few-polygons-dwithin`, `nv-dw-avg-fare-near-buildings`, `nv-pip-county-avg-fare`, `nv-pip-avg-duration-dropoff-left` |
| Per-row match bags counted without pairs (DUAL_REGION_COUNT, removed) | SPATIAL_JOIN DEFAULT: PAIRS through the residual to AGGREGATE | none | — | — | `nv-multi-od-matrix`, `nv-shape-dropoff-q11-same-zone`, `q11-x-same-zone`, `q11-x-group-pickup`, `q11-x-intersects`, `nv-multi-cross-zone-by-driver-region` |
| One prepared region index for several Point columns (DUAL_REGION_COUNT, removed) | SPATIAL_JOIN, region index sharing (`RegionIndex`) | none: a data fact read at admission | two SPATIAL_JOINs of one execution whose region inputs bind one physical Read with one row selection; the index cache's source and row-selection identities guard the reuse at run time | each join prepares its own index | `q11-x-same-zone`, `nv-multi-od-matrix` |
| SDK pair strategy where the dual classification declines (DUAL_REGION_COUNT, removed) | SPATIAL_JOIN DEFAULT | none | — | — | as above |
| Count-only point-in-region kernel (SCALAR_REGION_POINT_COUNT, removed) | FILTER, region point count ([contract](../../backends/cudf/contracts/region-point-count.md)) | REDUCE | the condition is one topology predicate between a per-row Point operand and a constant region; REDUCE keyless, every aggregate COUNT(\*) or COUNT of a NOT NULL field; a NULL constant or a frame without rows counts 0; a frame whose rows are not the operand's geometry rows counts its Points gathered by position | DEFAULT: FILTER rows to AGGREGATE | `nv-bbox-make-envelope`, `nv-shape-hemisphere-polygon`, `nv-empty-named-zone-missing` |
| DWithin scan's per-row distance reused by `ST_Distance` (POINT_METRIC_TOP_K) | FILTER, point metric scan | VALUE | a top-level `ST_DWithin` conjunct between a per-row Point operand and a constant Point with a literal radius; the VALUE call is `ST_Distance` of the same operands; other conjuncts evaluate over the scan's rows | DEFAULT: the consumer evaluates `ST_Distance` | `q1-x-extra-filter`, `nv-mix-high-tip-near-sedona` |
| Per-page TopK merged into a running TopK (POINT_METRIC_TOP_K) | TOP_K over a streamed input, one ordered-limit owner (`backends/cudf/src/streaming_ordered_limit.cpp`); its per-frame selection is the terminal step of its input's row-local chain | none | a streamed input; key types the owner prepares | the per-chunk sort | `nv-mix-high-tip-near-sedona`, `nv-knn-orderby-literal-point` |
| Branch-and-bound over groups of a fixed-k nearest search (KNN_AGGREGATE_TOP_K, removed) | KNN_JOIN, group bound | REDUCE and BOUND | planar KNN, Point query rows, Polygon or MultiPolygon targets; REDUCE keys query-side fields of the fast path's key types; one AVG, MIN or MAX of the KNN distance (a VALUE-bound `ST_Distance`); BOUND keys that aggregate, then every REDUCE key; the ordered AVG's injective-key and disjoint-selection facts; group completeness by the key-disjointness certificate, replay of a rewindable input, or unpruned delivery | DEFAULT: KNN PAIRS to AGGREGATE | `q12-x-max`, `q12-x-asc`, `q12-x-zone-target`, `nv-shape-knn-large-k`, `nv-knn-dropoff-k3-avg` |
| Build-side keys labelled by distinct value; one key join folded into the reduction | EQUI_JOIN, build labels | REDUCE | INNER, build side resident; REDUCE keys that read only build-side fields are replaced by the build row's distinct-key label, gathered once per group | DEFAULT: PAIRS with gathered build columns | `nv-fn-customer-region-extent`, `nv-fn-vehicle-type-line-length` |
| Exact per-group COUNT(\*) state | AGGREGATE DEFAULT | none | — | — | — |
| Grouped Point hull without materializing the collection (POINT_HULL_AGGREGATE); hull areas only for the groups HAVING keeps | AGGREGATE, hull members | VALUE | CollectGeometry over declared or checked XY Point members; every read of its output is `ST_ConvexHull` of it, through HAVING FILTERs and PROJECTs; the output keeps each group's hull candidates, so `ST_ConvexHull` and `ST_Area` run only over the rows the FILTERs keep | DEFAULT: the whole collection | `nv-fn-driver-hull-area`, `nv-fn-customer-hull-year` |
| Per-range TopK merged across ranges | TOP_K DEFAULT over the AGGREGATE's ranges | none | — | — | `nv-fn-driver-hull-area` |
| Key-grouped region index: each pair once, key-ascending, mirrored for `<>` (REGION_PAIR_AREAS) | SPATIAL_JOIN, keyed self-pairs | none: a join-condition fact read at admission | both sides the same rows of one region relation (one physical Read, one row selection, resident); one strict comparison (`<`, `>`, `<>`) between the two sides' copies of one integer key in the join condition; `<>` only for a symmetric predicate the SDK's keyed pair cursor implements | DEFAULT: both orientations, residual per pair | `q9-x-neq`, `q9-x-count-pairs`, new: a Touches zone self-join with a key comparison |
| Requested areas only; overlap area without building the intersection (REGION_PAIR_AREAS) | expression evaluator | none | `ST_Area(ST_Intersection(a, b))` where the `ST_Area` is the intersection's only reader, over region families | the per-row overlay, then `ST_Area` | `nv-pp-building-zone-overlap-area`, `nv-pp-zone-area-intersection-top` |
| Point column as an (x, y) equality join (REGION_PAIR_AREAS) | SPATIAL_JOIN, Point equality | none: a data fact read at admission | both operands Point; a predicate true exactly at equal coordinates | DEFAULT: the Point grid join | new: a Point×Point `ST_Intersects` join |
| Equal point-pair metric calls measured once per frame (POINT_PAIR_METRIC) | PROJECT, expression evaluator (`share_point_pair_metrics`) | none | equal `Length(MakeLine(a, b))` or Point `Distance(a, b)` calls, same operands in the same order, in one PROJECT's items; not across a row-error marking pass | each call measures | `nv-fn-longest-straight-trips`, `nv-fn-line-length-top-zone` |
| FILTER and AGGREGATE in one stage (SELECTED_GROUPED_AGGREGATE) | none: FILTER streams into AGGREGATE | none | — | — | `q3-p-empty-daterange` |
| Ranks paired by position, no rank, hash or sort kernel (POSITIONAL_INTERSECTS) | WINDOW, ordinal ranks; EQUI_JOIN, positional rank join; SORT over an input already in its key order | none: facts read at admission | WINDOW: `ROW_NUMBER()` without PARTITION BY, whose rank is 1 + the row's position in the WINDOW's output order (the input's row-identity order without ORDER BY, so no sort; its sorted order with ORDER BY); the rank column is produced (`cudf::sequence`) only when an expression a stage evaluates reads it, by native field liveness, in which the positional rank join's condition and a presorted SORT's keys are not evaluated. EQUI_JOIN: INNER, its only key pair two such ranks reached through single-consumer PROJECTs; it pairs position `i` with position `i`, `min(n, m)` pairs in rank order. SORT: its first key an ascending rank its input is in order of | WINDOW: ranking and the rank column; EQUI_JOIN: hash join; SORT: sort | `nv-win-zone-building-rank-pairs` |

Inside one stage, the expression tree is the record: a call that is another
call's only reader, such as `ST_Intersection` under `ST_Area` or
`ST_ConvexHull` under `ST_Area`, is evaluated by the reader's kernel where one
exists (`cugeo_geometry_cuda_measure_region_pair_areas_device`, the grouped Point hull
area), with no term.

### Composition

**FILTER → PROJECT → TOP_K with a residual conjunct** (`q1-x-extra-filter`):

```text
READ(trip)
  -> FILTER   ST_DWithin(p, c, 0.45) AND t_distance > 0
  -> PROJECT  t_tripkey, ST_X(p), ST_Y(p), t_pickuptime, ST_Distance(p, c)
  -> TOP_K    ST_Distance(p, c), t_tripkey; 100
  -> RESULT
```

PROJECT carries BOUND(TOP_K). FILTER carries BOUND(TOP_K), through the
PROJECT, and VALUE(`ST_DWithin(p, c, 0.45)` → `ST_Distance(p, c)`). No
strategy reads either term on this plan: every stage's strategy is DEFAULT,
and FILTER, PROJECT and TOP_K form one fused chain. Per frame:

1. The FILTER's condition evaluates over the frame: `ST_DWithin`, an owner
   call, and `t_distance > 0` each over every row, combined by the AND.
   Neither conjunct can raise, so the evaluator does not restrict either to
   the rows the other keeps (a guarded AND restricts a conjunct only when
   one of them can raise). `cub::DeviceSelect::Flagged` writes the kept
   rows' positions.
2. TOP_K's keys evaluate over the kept rows only: `ST_Distance(p, c)`, an
   owner call, and `t_tripkey`, a gather through the positions. The
   PROJECT's other items are not evaluated.
3. `top_positions` (`cub::DeviceTopK`) selects at most 100 candidates.
4. The candidates' rows are gathered from the frame and the PROJECT's other
   items run over them alone: `ST_X` and `ST_Y` as one SDK coordinate
   gather, `t_pickuptime` forwarded. The keys are gathered from their values
   over the kept rows. A row error in those values stays deferred with its
   candidate.
5. TOP_K merges the candidates into its running winners, a breaker across
   frames, and carries each candidate's deferred errors; an error raises
   only if its row is among the final winners and the result reads its
   value.

Per frame this writes the condition's columns over the frame, the kept
positions, the keys over the kept rows and the candidates' rows. It writes
no compacted FILTER frame and no PROJECT column over every kept row. The
distance is computed over the kept rows although `ST_DWithin` measured it:
no strategy reuses a by-product of the FILTER here.
`nv-mix-high-tip-near-sedona`, ordered by `t_tip`, runs the same steps with
`t_tip` and `t_tripkey` as keys and computes the distance only for the
candidates. A second consumer of the FILTER, a materialized FILTER output,
or a SORT or WINDOW between FILTER and PROJECT ends the chain there and
stops both terms; an `ST_Distance` of other operands gets no VALUE term.

**SPATIAL_JOIN → SPATIAL_JOIN → AGGREGATE with a key comparison**
(`q11-x-same-zone`):

```text
READ(trip), READ(zone R1) -> J1  ST_Within(pickup, R1.g)
J1, READ(zone R2)         -> J2  ST_Within(dropoff, R2.g), residual R1.k = R2.k
J2                        -> AGGREGATE COUNT(*) -> PROJECT -> RESULT
```

J2 carries REDUCE(AGGREGATE). J1 carries nothing: its consumer is a join.
No strategy reads J2's term: J1 runs DEFAULT and pages (trip row, R1 row)
pairs, and J2 runs DEFAULT, its pairs through the residual to the
AGGREGATE, whose finish is a breaker. One prepared R2 index serves both
joins when they bind one physical Read with one row selection (region index
sharing). The same holds for GROUP BY `R1.k` with a TopK
(`q11-x-group-pickup`), which also adds BOUND, and for GROUP BY `R1.k, R2.k`
(`nv-multi-od-matrix`).

**KNN_JOIN → PROJECT → AGGREGATE → PROJECT → TOP_K** (`q12-x-max`): KNN_JOIN
carries REDUCE(AGGREGATE) through the first PROJECT, BOUND(TOP_K) through the
AGGREGATE and the second PROJECT, and VALUE(KNN_JOIN → the PROJECT's
`ST_Distance`). The group bound reads all three: the MAX is of the KNN
distance, and the TopK orders by it first. It prunes a query-side group
only once the key-disjointness certificate shows the group complete, and
delivers its candidate groups when its input ends.

**EQUI_JOIN → AGGREGATE → FILTER → PROJECT → TOP_K** (a grouped hull with
HAVING): EQUI_JOIN carries REDUCE(AGGREGATE) and runs build labels when the
build side holds the group keys it reads; the AGGREGATE carries
VALUE(CollectGeometry → `ST_ConvexHull`) through the HAVING FILTER and runs
hull members; FILTER and PROJECT carry BOUND(TOP_K), which no strategy reads.
The AGGREGATE's finish is a breaker. After it, the HAVING FILTER evaluates
its condition over the groups and selects the kept groups' positions;
`ST_Area(ST_ConvexHull(·))` runs as one SDK call, the grouped hull area, over
the kept groups only; TOP_K selects from the written areas.

## Consequences

- One ABI value per generic operator: POINT_METRIC_TOP_K,
  SCALAR_REGION_POINT_COUNT, SELECTED_GROUPED_AGGREGATE,
  GROUPED_REGION_AGGREGATE, DUAL_REGION_COUNT, POINT_HULL_AGGREGATE,
  POINT_PAIR_METRIC, REGION_PAIR_AREAS and POSITIONAL_INTERSECTS leave
  `cugeo_geometry_cudf_stage_implementation`, with their contracts, matchers, shapes and
  oracle entries. A generic operator's contract states its strategies.
- A technique serves every plan whose demand and facts it needs; the witness
  check keeps that true for each strategy.
- Row-local work between a READ and a keyless AGGREGATE or a TOP_K runs
  over a narrowing row selection, with no compacted frame; a chain's
  per-frame reduction or TopK selection is its terminal step.
- Removing a region refuses no query its named stage executed.
- Every demand strategy has a forced-generic comparison. Rows that read no
  demand are tested at their operator.
- The cost: one record array in the program ABI, one rule table, chain
  formation, two delivery forms (partial groups and side columns),
  and native binding of a four-row propagation table that Select also holds,
  which the oracle cross-checks on every planned program.
