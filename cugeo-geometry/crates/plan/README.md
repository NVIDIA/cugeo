<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-plan

The **binder** converts normalized spatial intent and declarations into a verified
logical plan. It resolves fields, types, operation meanings and evaluation domains;
records runtime requirements; and preserves NULLs, row multiplicity, CRS and host
boundaries. The crate has no execution, Python, CUDA, geometry-reader or backend
dependency. It forbids unsafe Rust.

```rust
use cugeo_geometry_plan::*;

let intent = NormalizedPlan {
    schema_digest: plan_schema_digest(),
    relations: vec![],
    expressions: vec![Expression {
        id: ExprId(0),
        kind: ExprKind::Parameter { name: "predicate".into() },
        presentation: Presentation::default(),
    }],
    root: Root::Evaluate {
        left: None, right: None, expression: ExprId(0),
        policy: PairPolicy::ScalarScalar, nulls: NullConversion::Preserve,
    },
};
let mut schema = SchemaSnapshot::default();
schema.parameters.insert("predicate".into(), ValueType::boolean(true));
let outcome = bind(&intent, &schema, &SemanticEnvironment::default(),
                   &CompilerLimits::default());
let BindingOutcome::Bound { plan, .. } = outcome else { panic!("binding failed") };
assert_eq!(plan.graph().result.shape, Shape::Scalar);
// The parameter's value remains unbound. Binding never evaluates it.
```

Run the complete grouped-query example with
`cargo run -p cugeo-geometry-plan --example explain`. Add `-- matrix`, `-- normalized`
or `-- schema` to inspect the generated support view and the adapter declarations.
Two mock adapters in the acceptance suite bind the same query using different
names, symbols, IDs and storage order.

`Bound` exposes an immutable `CanonicalPlan`. `NeedsBindings` identifies missing
declarations and returns no executable plan. `Invalid` reports unsupported or
malformed meaning. Diagnostics are currently fail-fast: one stable code, affected
subject, structured detail and source location where supplied. Rebind the original
normalized input after supplying missing declarations.

`bind_json` accepts untrusted normalized JSON. `to_wire` produces an **untrusted**
cache DTO; `restore`/`restore_json` check content identities and declaration fingerprints,
rebind the original normalized intent, and compare all derived graph properties.
`CanonicalPlan` has no public constructor or deserializer. Its read-only graph is
the integration boundary for future checked rewrites and lowering.

`derive_input_requirements(&plan, &declarations, &semantics)` returns owned
`InputRequirement` records in declaration order, then Read ID order. Each Read
keeps its own narrowed fields, source IDs and schema order, active geometry,
direct-Binary `WkbDecode` targets and result-published raw-WKB retention. Empty
field sets retain the Read for row counts; unused declarations add no record.
Decode targets use source nullability before outer-join extension. The helper
checks the bound declaration/environment pair and returns `CachedPlanMismatch`
when it differs. It includes host Reads but grants no reader or execution
capability. Execution unions physical needs across Reads of one input and
selects decode roles, streaming and partitioning separately.

`semantically_equivalent` compares ordered graph structure modulo binding IDs,
preserving profiles, properties, occurrence domains and result contracts. It
ignores presentation aliases, locations and `literal_boundary`, which constrains
planning proof without changing bound runtime meaning. The required boundary
property is valid on Project/Aggregate/Sort/Limit and survives rebinding and
restore. Complete wire, graph equality and physical seals retain it. It does not prove arbitrary algebraic
equivalence or reorder joins/operands. `explain` is a separate deterministic JSON
view. Cache fingerprints conservatively include the supplied declaration snapshot
and semantic environment; they never serve as a validation proof.

Supported relations are Unit (one empty relational row), Read, Project, Filter,
inner/left Join, keyed/global Aggregate, Sort, Limit, and Scalarize. Scalar calls
include Intersects, Contains, Within, Covers, CoveredBy, DWithin and
Distance, Point X/Y ordinate accessors, WKB decode, exact timestamp subtraction,
literal-month `DATE_TRUNC`, three-valued AND/OR/NOT,
Boolean/int32/int64/float64/text equality, IS NULL, lossless int32-to-int64
widening, explicit int32/int64-to-float64 conversion, int32/int64-to-text
conversion, and strict text concatenation and replace. Typed NULLs,
PostgreSQL text literals and IEEE-bit Float64 literals are explicit. Geometry DWithin
requires an explicit Float64 threshold in coordinate units, applies strict NULL
propagation across all three arguments, and retains negative-distance/CRS errors
in the operation body. Geography Distance and DWithin use meters and an optional
Boolean mode: default/true selects the stored geographic SRID's spheroid, false
its mean-radius sphere. Geography DWithin requires a Float64 radius; NULL in any
operand, radius or mode suppresses its operation body.
Covers specifically checks for empty operands before CRS
compatibility; its conditional CRS obligation stays in the operation-specific
ProfileEvaluation requirement, rather than an eager non-NULL-only CompatibleCrs
requirement. The other listed predicates check CRS before returning false for
empty operands. Float64 equality follows PostgreSQL (NaN equals NaN).
Distance is distinct from DWithin: it always has nullable Float64 output because
typed empties produce NULL, while present mixed-SRID operands raise even when an
operand is empty. Point X/Y likewise always return nullable Float64, return NULL
for empty Points, reject present non-Point values in the operation body, and do
not inspect SRID identity. Validated nonempty XY Point and Polygon WKT can be
carried exactly as typed geometry literals without constructing a host geometry
during planning. Millisecond or microsecond timestamps can be truncated to exact
proleptic-Gregorian month boundaries and used as grouping/sort keys. The
catalog identity is `catalog::catalog_digest()`, the SHA-256 of canonical
`catalog::support_matrix()` JSON. Each operation publishes the digest of its
canonical contract. Restoring a cache under another catalog identity is rejected;
rebind its original intent. Counts use checked int64 contracts, while Decimal and
microsecond-Duration averages retain their PostgreSQL result contracts. The
semantic profiles are registered in `catalog::Profile`:
`postgis:3.6.4:geometry:xy`, which admits every operation, and
`presto:velox-7a876d3:geometry:xy`, which admits `spatial:area`,
`spatial:npoints` and `spatial:centroid` over one Point or Polygon operand,
`spatial:distance` over two, `spatial:within(point, polygon)` and
`spatial:contains(polygon, point)` over a declared Point and a declared
Polygon, and `spatial:intersects` over such a Point and Polygon in either
order, and no KNN join; it admits `core:case_when` over any operands, each
spatial call inside it checked on its own. Where the references
differ, `Profile::variant` gives the bound call's `CallVariant`. Each is
identified by
`Profile::digest()` of its definition: the reference pins and the contracts of
the operations it admits. Geometry family and stored-axis
sets remain broad without promising executor coverage. Geometry declarations
carry explicit CRS, storage/axis, unit, precision and edge properties.

Pair evaluation supports scalar, positional, scalar broadcast, explicit singleton
broadcast and host-supplied pairing references. Pair buffers, labels, counts,
parameter values and evidence versions belong outside this crate. Host work is a
typed Read with an opaque token, effects, evaluation scope, lineage and fresh
version contract. Host scheduling and operation execution remain adapter-owned.

Compiler limits apply to both wire and in-memory input, graph expansion, copied
schemas/properties and diagnostics. Byte accounting for expansion is conservative.
Expression occurrences are distinct even when normalized expression structure is
shared. Deep graphs use iterative walks; scopes, cycles, types, aggregation and
outer-join NULL extension are checked before a plan is exposed.

The test interpreter uses frozen PostGIS predicate results to check relational
composition. It is not a geometry executor. Evidence version matching is a sidecar
contract helper, not a production cache. The separate
[cugeo-geometry-sql frontend](../sql/README.md) provides the PostgreSQL
adapter and live graph differential qualification. Physical admission and GPU
lowering are outside this crate: [cugeo-geometry-execution](../execution/AGENTS.md)
selects a stage implementation for each part of a bound plan.

Scalar row errors follow result demand: AND FALSE and OR TRUE absorb either
operand's error; CASE reads only its selected arm. Filters and LIMIT can
exclude errors belonging solely to discarded output values. Keys, predicates
and aggregate inputs needed to select rows remain demanded. Boolean NULL
retains three-valued logic; filtering NULL can reject an AND condition.
Evaluation order and batching do not emulate PostgreSQL costs. See the
[expression contract](../../backends/cudf/contracts/expressions.md).

## Typed scalar construction and coercion

A frontend can construct an exact finite value with
`arithmetic::decimal_from_parts(false, "0012340", -3)`. The owned result has
coefficient `12340`, precision 5 and scale 3. Fractional trailing zeros remain;
zero loses its sign. The helper checks precision and scale before expanding
positive exponents. Malformed digits, construction bounds and allocation
exhaustion have separate `DecimalConstructionError` variants.

`reify_exact_decimal` turns a validated coefficient and requested Decimal type
into an owned literal or conversion recipe. Decimal(19,0) values inside int8
use `ToDecimal(Int64)`; declaring Decimal(38,0) retains that wider type.
Representation does not grant execution admission.

`operand_coercions` accepts borrowed canonical types and optional exact source
literals, returning owned identity, replacement or canonical-call recipes.
The caller assigns expression IDs and binds the emitted intent. `CommonType`
requires one or more operands and does no comparison admission; `Equality`
requires two or more; `Ordering` requires exactly two and widens remaining
Int32 operands. Integer/Decimal/Numeric comparisons stay exact unless a typed
Float64 peer selects float8. Retain the exact source literal when emitting a
conversion recipe so later float8 promotion can replace it before execution
admission. `literal_to_float64` is also Normalize's literal conversion authority.
SQL parsing, unknown values and temporal preprocessing remain frontend-owned.

Validate with `cargo test -p cugeo-geometry-plan`. Regenerate the
[support matrix](tests/fixtures/spatial-plan-support.json) with the command in
the [tools guide](../../tools/AGENTS.md#agent-facing-indexes).

`spatial:transform` binds Geometry and a literal Int32 target (or NULL),
retaining family, stored dimensions, structure, emptiness and ordering while
replacing CRS with the exact target stored SRID. Only XY changes; Z/M stay exact.
Its strict, guarded operation body checks target zero, source zero, equal
nonzero identity, then source resolution before target resolution, including
for EMPTY. Each side uses the catalog below 999000 and reserved projections
at or above 999000; unassigned reserved labels and the 999283 LAEA band raise
distinct XX000 errors. Identity
folds to the operand before catalog or backend lookup. The pure
`srid_catalog` consumer reads every captured stored SRID and nullable authority
field from the pinned fixture; its generator owns live/provenance checks.
Binding and reference emission do not execute coordinate transformations.

`NormalizedPlan.schema_digest` and `CachedPlan.schema_digest` identify the plan
wire declaration. `plan_schema_digest()` hashes canonical JSON containing the
exact UTF-8 declaration sources `dto.rs`, `plan.rs`, `evidence.rs`, `catalog.rs`
and `identity.rs`, with a
`cugeo/plan-schema` domain. This conservatively invalidates caches when those
sources change, including a change to serde representation or declaration
contracts. The preimage contains no computed identity. Binding rejects an
unknown schema before interpreting the graph; serde also rejects missing fields
and unknown fields.

Each registered geometry property carries `definition_digest`; required
properties map IDs to those same digests. A changed definition rejects even if
its declaration has the same fields. Caller-owned pairing names and contract
versions, row/data identities, and external CRS authority, definition and database
versions retain their own meaning.

The cugeo-geometry-cudf CMake build and cugeo-geometry-cases admission build generate the
native profile identity and planar-property preimages from their shared Rust
renderer in `examples/semantic_identities/header.rs`. Inspect the generated
header with `cargo run -p cugeo-geometry-plan --example semantic_identities`. The
cugeo-geometry-cudf CMake build also generates the native Point type-digest test
fixtures (nonempty XY literal and nullable, possibly empty XYZ); inspect them
with `cargo run -p cugeo-geometry-plan --example semantic_identities -- type-fixture`.
