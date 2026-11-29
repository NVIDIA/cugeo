<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-sql

Compile PostgreSQL 17 / PostGIS geometry SQL into a verified `cugeo-geometry-plan`
logical graph. Compilation reads immutable declarations; it never reads rows,
decodes geometry, contacts a database, or chooses a GPU kernel. SQL text has
PostgreSQL/PostGIS meaning, so a `SqlCatalog` whose semantics name another
registered profile is refused as `Unsupported` before parsing.

```rust
use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits};
let CompileOutcome::Compiled(compiled) = compile(
    "SELECT count(*) WHERE false",
    &SqlCatalog::default(),
    &SqlLimits::default(),
) else { panic!("expected a verified plan") };
assert_eq!(compiled.plan.graph().result.fields[0].name, "count");
```

The adapter supplies `SqlCatalog`: exact table/column identities and types,
declared parameter types when known, the **effective** search path (including implicit
schemas), and contracts for relevant functions, operators and type names. A
`SqlTable` connects a SQL schema/name to an `InputSchema`. Its `plain_relation`
promise requires inheritance, views and row policies to have been resolved and
columns to use base SQL types without domains. Geometry modifiers are supplied
explicitly in `SqlTable.geometry_typmods`; other column types require typmod -1.
`SqlTable.source_types` supplies a qualified `SqlTypeKey { schema, name }` for
each admitted source `FieldId`. For example, `pg_catalog.text` and
`pg_catalog.varchar` both use canonical `ValueType::text`, but retain distinct
SQL identities. Each key resolves through `SqlCatalog.types`, independently of
the search path, and must agree with the canonical type. Decimal precision and
scale, time units and geometry modifiers remain in their existing declarations;
the key identifies only the base type.

`SqlCatalog.parameter_types` supplies the same qualified identities keyed by
declared parameter number, alongside `parameters`. Both maps are empty when no
parameters are declared. First-use parameter inference stays private to
compilation and does not add declarations to the catalog. Source and parameter
identity maps are mandatory in JSON. Missing maps fail deserialization; missing,
extra or conflicting entries fail catalog validation with `SqlCode::Namespace`.
Compilation supplies no default identity for an incomplete declaration.

Normalize folds successful constant float8 and int4/int8 arithmetic, including
losslessly widened operands. Arithmetic faults remain executable calls so row,
CASE, Boolean and LIMIT demand can decide whether they are observable.
Parameters are not planning constants; their declared types determine binding.
Compilation consumes declarations and types; values arrive at execution.

These are adapter obligations, not facts inferred from spelling. The v1 parsing
profile is UTF8 with `standard_conforming_strings=on`. Unresolved host behavior,
opaque comparisons and other SQL type modifiers need additional explicit contracts.

The execution layer's SQL facade supplies `SqlRelationSchema` records for
installation and schema export. `SqlCatalog::register_relations` validates
their SQL namespace atomically.

Embedding layers can register discovered file schemas with `SqlRelationSchema`
and `SqlColumnSchema`. `SqlRelationSchema::new` also requires `source_types`, keyed
by exact source column name. `SqlCatalog::register_relations` validates name
coverage, assigns source-ordinal field IDs and connects each SQL name to the
embedding's canonical input key. A failed registration leaves the catalog unchanged.
After compilation, call `cugeo_geometry_plan::derive_input_requirements` with
`compiled.plan`, `compiled.declarations` and `catalog.semantics` to obtain one
owned logical requirement per Read, with fields in source-schema order. A local-file catalog can
use that result to request projected GeoParquet columns before building execution
bindings. Physical binary/bytea WKB is declared as `ValueType::binary`; an
`ST_GeomFromWKB` over Binary is retained in the canonical plan and in each
source requirement's `wkb_decodes`. GeoParquet metadata does not change a WKB
column's physical SQL type: GeoParquet WKB remains Binary. Where the reference's
overload resolution casts a Binary source column to `geometry` implicitly, the
frontend writes that cast as the same `ST_GeomFromWKB` decode; where `geometry`
and `geography` overloads both match, the call is ambiguous, as in the
reference, and needs an explicit `ST_GeomFromWKB` or `::geometry`. The source
adapter retains its spatial metadata for validation. Only an
already decoded, compatible native geometry layout such as admitted GeoArrow is
declared directly as Geometry without a WKB decode step.
`ST_GeomFromWKB(bytea, int4_literal)` carries an explicit requested SRID,
normalized by PostgreSQL's SRID labeling rules, independently of the source's
encoded SRID. Explicit zero clears the encoded label; it is distinct from the
unary decode. Coordinates are unchanged. Separate policies on one source field
remain separate decode expressions and projection requirements. Dynamic labels,
NULL labels and computed bytea operands are typed capability gaps.
One-argument `ST_GeomFromWKB` over Geometry preserves its type, SRID,
NULL/EMPTY values and row domain; normalization removes this identity call
without adding a source decode.

File and registered Arrow sources use an explicit virtual SQL profile: Text is
`pg_catalog.text`, Binary is `pg_catalog.bytea`, and other admitted types use their
qualified base symbols. `SqlSourceProfile` lets a producer apply that mapping
with explicit Text and Geometry choices. A Geography source uses
`DataType::Geography` and an explicit identity for the registered geography
type, normally `public.geography`. Geometry with SRID 4326 remains Geometry.
The native engine executes WGS84 `ST_Distance` and `ST_DWithin` across
Point, LineString, Polygon, their Multi families and nested GeometryCollection.
Distances and radii are in meters. The optional Boolean uses WGS84 spheroid
distance by default and mean-radius sphere distance when false. NULL is strict,
including for the radius and mode. DWithin compares the mathematical minimum
with the supplied radius, inclusively.

Explicit Geometry-to-Geography casts fold longitude and latitude and preserve
EMPTY, stored geographic CRS and active Z/M in WKT CSV and WKB sources.
Other vector-file readers retain XY-only admission. Exported Geography declares
spherical GeoArrow edges. Measurements in other geographic CRSs require a
separate capability. Projected casts raise `22023` when the installed
cugeo-proj runtime resolves the CRS. Constrained casts remain unsupported.

An opaque source field has no admitted SQL identity; it can remain unreferenced,
but cannot carry a fabricated admitted identity. Physical support for a decoder
type does not admit domains, arrays, int2, float4 or bpchar as SQL source contracts.
Declaring bytea sources does not admit casts to bytea, which return `UnadmittedType`.
A bytea argument of a call or binary operator whose name has an overload taking
`geometry` resolves over the pinned reference's function, operator and cast
inventory (`tests/fixtures/reference-catalog/`) by PostgreSQL's overload resolution.
Where the chosen overload takes `geometry`, PostGIS's implicit
`bytea -> geometry` cast applies; it and an explicit `::geometry` cast over a
bytea value lower to the same WKB decode as `ST_GeomFromWKB`. Native admission
requires the decoded field to have lineage to a READ-produced field. A decode
over an aggregate result, such as `ST_X(max(geom))`, binds and passes Select
but native admission refuses it at Execution with `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`
(`missing_capability`). A call the reference finds ambiguous returns
`AmbiguousFunction` (42725), one no overload accepts `UndefinedFunction` (42883).

Every function call whose argument types the frontend can identify resolves
against this inventory before cuGeo admits its canonical meaning. The chosen
routine's kind determines whether aggregate modifiers, `OVER` and `WITHIN GROUP`
are valid. For example, `ST_Buffer(g, NULL::boolean)` raises `UndefinedFunction`
(42883) because PostGIS has no matching overload. A valid overload that cuGeo
cannot execute returns a capability or meaning refusal.

A function, aggregate or operator the reference defines for the argument types, and an
admitted name's signature the dialect does not take (an aggregate form, an
argument count, a text projection), return `UnadmittedFunction`, a missing
capability. A name the reference does not define, or a call whose argument
types no reference overload accepts, returns `UndefinedFunction` (42883), and
one without a unique best overload `AmbiguousFunction` (42725); a type
mismatch an admitted function raises at the call takes the same codes when the
reference rejects the argument types, and an admitted operator over operand
types the reference finds ambiguous returns `AmbiguousFunction`. An operator
expression argument has the result type of the operator the reference
resolves for its operands (`b || b` is bytea). A missing capability or an
unsupported meaning inside an expression yields to the first error PostgreSQL
raises analyzing the expression, as the inventory decides it: a cast to a type
no reference schema declares (42704) or between types with no cast (42846), a
function or operator no overload accepts or none uniquely (42883, 42725), at a
call, an operator, `IN`, `BETWEEN`, `LIKE`, `NULLIF` or `IS DISTINCT FROM`, a
call form the routine kind does not take, a condition of `AND`, `OR`, `NOT`,
`CASE WHEN` or a boolean test that is not boolean, and `CASE`, `COALESCE`,
`GREATEST` or `LEAST` values without a common type (42804, 42846). The analysis
stops at an operand the frontend cannot type, such as the result of a function
it does not admit or a column of an enclosing query, at a subquery and at an
aggregate or window clause, and the frontend's refusal stands there. A name
qualified by a schema the reference does not hold keeps `Unsupported`.

`COALESCE` over bytea values resolves to bytea. Selecting between those values
returns `UnadmittedType`, because canonical conditional execution does not
admit bytea. Dropping NULL arguments can leave a single bytea value, which
requires no conditional execution.

Keep all relevant same-name overloads in the snapshot. Unknown overloads are
represented as `Unsupported`; the frontend rejects partial resolution. Built-in
count and integer/Boolean/float8 operators have fixed `pg_catalog` contracts. PostGIS
geometry and function contracts can reside in the declared extension schema.
At least one known geometry or bytea argument is required for all supported spatial
functions, avoiding PostGIS's text/geography overload selection for two unknown arguments. Parameters
can acquire types from their first typed use; an earlier untyped use requires a
declaration, preserving PostgreSQL's order-sensitive parameter analysis.

`SqlMeaning::Floor`, `Extract` and `DatePart` accept contracts in any valid declared
schema, with the exact function names `floor`, `extract` and `date_part` and
`operator: false`. The default catalog declares them in `pg_catalog`. The adapter
promises that each declaration has the admitted canonical PostgreSQL overload
meaning. These functions use the shared namespace and overload resolution above;
their schema does not add or remove admitted signatures.

The pinned parser represents `EXTRACT(field FROM value)` as a call to
`pg_catalog.extract` with `funcformat: COERCE_SQL_SYNTAX`. The frontend preserves
that qualification, so a declaration in another schema cannot replace it through
the search path. Ordinary calls such as `analytics.floor(x)` and
`analytics.extract('year', ts)` resolve in the named schema; unqualified ordinary
calls, including `"extract"('year', ts)`, use the effective search path. A visible
same-name `SqlMeaning::Unsupported` declaration makes an unqualified ordinary call
fail with `SqlCode::Namespace`. Qualified calls, including special `EXTRACT`,
consider only declarations in their target schema.

`Floor` takes and returns Float64. The frontend converts int4 and int8 operands
to Float64 without a user-written cast. `floor(numeric)`, including `floor(1.5)`,
is refused with `SqlCode::Unsupported`. Canonical `Extract` and `DatePart` take
a non-null canonical Text field literal and a millisecond or
microsecond Timestamp, returning Numeric and Float64 respectively. The frontend
lowers admitted Date inputs separately to preserve their field and result-scale
semantics.

Supported SQL includes projections/stars (a star over a relation with no columns expands to no
columns and keeps the relation's rows; `SELECT DISTINCT` over none is a syntax error, as in
PostgreSQL), aliases and quoting, self joins,
bounded nonrecursive CTEs lowered as one derived relation shared by every reference,
inner/cross/comma/left joins, right joins lowered as left joins with swapped inputs,
`EXISTS`/`IN`/`op ANY`/`op ALL` subqueries (and their negations) as top-level
WHERE conjuncts decorrelated into semi and anti joins, with PostgreSQL's
`NOT IN`/`ALL` NULL semantics, uncorrelated `EXISTS` as a value,
Boolean and spatial predicates, integer/Boolean/float8/text equality, value-list
`IN`/`NOT IN` lowered to equalities under three-valued OR/NOT, int8
`<`/`>`/`<=`/`>=`, NULL tests, integer/text/timestamp grouping, COUNT variants, exact
Decimal/Duration AVG, literal-month `DATE_TRUNC`, timestamp subtraction, HAVING,
window functions (canonical Window relations with PostgreSQL 17 frames and
result types), and ORDER BY keys the select list drops. Output
column order/names, duplicate rows, NULL extension, aggregate argument domains,
int4/int8/float8 distinctions and explicit numeric conversions survive normalization. Text equality
and grouping use the explicit UTF-8 binary-comparison contract. See the generated
[support matrix](tests/fixtures/spatial-sql-support.json) for
explicit exclusions. Unsupported SQL returns diagnostics instead of being erased.
This is a qualified subset, not general PostGIS SQL compatibility.

CTE names have ordinary PostgreSQL query-level scope and declaration-order
visibility. Their relation aliases and optional column aliases are resolved by
the same machinery as derived tables, preserving canonical field identity and
lineage. Every reference shares the CTE's relation; later references rename
its outputs to fresh fields so self-joins keep distinct bindings. Nested query
outputs with their own WITH list and textually shared CTE definitions retain a
planning-literal boundary through pruning and rebinding. Lowering replays of one
source reference do not create sharing. This fact promises no runtime
materialization, eager evaluation or cardinality. The bounded
contract requires every CTE to be referenced at least once; forward, cyclic,
recursive, materialized, and data-modifying forms fail closed.
The existing SQL nesting budget bounds both total CTE definitions and nested
CTE namespace depth.

`CompileOutcome` distinguishes `Compiled`, `NeedsBindings` and `Invalid`.
Diagnostics have stable codes and optional byte offsets; the raw parser wrapper
does not expose cursor positions for syntax errors or locations for every clause.
The compiled value contains the opaque verified graph, the exact schema snapshot
including inferred parameters, and parse/normalize+bind/total timings. Total
includes preflight and declaration validation; substage timings exclude those.
Result values, statistics, geometry complexity and execution costs stay downstream.

The `reference` feature provides `reference::emit_compiled`, which also preserves
SQL output modifiers, and the lower-level `reference::emit`. Both consume only the verified
graph and matching declarations, and emits PostgreSQL SQL using generated field
bindings. It cannot consult source SQL, raw ASTs or normalized input. The reference
backend checks the pinned default semantic environment and rejects host or
unimplemented geometry interpretation contracts. It targets the pinned reference
installation's declared geometry type schema. This is a testing backend, not a production SQL
executor or GPU lowering path. Canonical `Floor`, `Extract` and `DatePart` calls
emit through their matching declared function contracts, with typed graph arguments.

The frontend uses the exact `pg_query = 6.1.1` PostgreSQL parser. Our Rust code
forbids unsafe blocks; the parser dependency contains native PostgreSQL C and
FFI. It is isolated from the pure Rust `cugeo-geometry-plan` crate. Building this crate
requires a C toolchain, make, libclang and Clang resource headers, and, for
the build script that generates `SqlCode::of_binder` from the refusal-class
table with [`tools/abi_mirrors.py`](../../tools/abi_mirrors.py), uv, Python
3.12 or newer and CMake. None of them is a runtime dependency. Rust 1.85.1, the
release `rust-toolchain.toml` pins, builds it with the checked-in lockfile (`home` pinned to 0.5.11). On the current
image, which has libclang but lacks its resource headers, use:

```bash
export BINDGEN_EXTRA_CLANG_ARGS="-isystem $(cc -print-file-name=include)"
cargo test --locked -p cugeo-geometry-sql --features reference
cargo build --locked -p cugeo-geometry-sql --features reference --example sql_frontend
```

Implementation modules separate namespace contracts (`catalog`), resource checks
(`limits`), relation scopes/grouping (`frontend/relations`), scalar typing
(`frontend/scalar`) and graph emission (`reference`). Adding an operation requires
an admitted SQL signature, a canonical contract, and differential tests; backend
availability does not decide logical meaning.

## Geometry constructors

The one-argument `ST_GeomFromText` form is admitted for valid nonempty XY
`POINT` and `POLYGON` string literals. Compilation retains the exact WKT bytes
as a non-null, nonempty family-typed canonical literal; geometry construction
is deferred to execution. Dynamic WKT expressions and other WKT families remain
outside this bounded contract.

`ST_MakePoint(x, y)`, `ST_Point(x, y [, 0])` and
`ST_MakeEnvelope(xmin, ymin, xmax, ymax [, 0])` bind as canonical constructor
calls with float8 ordinates. `ST_GeomFromText(text, 0)` also binds as a call.
When every operand is a literal, normalization folds these calls to a typed WKT
literal; the envelope ring keeps PostGIS's argument order. For all-literal
calls, a NULL operand folds to a typed NULL geometry because these functions
are STRICT.

With row-valued ordinates, `ST_MakePoint(c.xmin, c.ymin)` remains a canonical
call rather than a literal. `ST_SetSRID(ST_MakePoint(c.xmin, c.ymin), 0)` likewise
remains a call. The reference emitter reads the verified graph and matching
catalog to emit the declared PostgreSQL function names and argument order for
these calls; it emits folded WKT through `ST_GeomFromText`. Emission is for
differential testing. Physical execution constructs row-valued Points and
Envelopes on the GPU. Row-valued GeomFromText calls have no stage executor.

`ST_SetSRID(geometry, srid)` admits every bare int4 literal and untyped `NULL`
for literal, source and computed geometry. Canonical inference preserves all
geometry facts except CRS and strict nullability. Negative labels clear CRS;
labels above 999999 use PostGIS remapping. Nonzero labels remain canonical
calls, including over literal geometry, and reference emission retains them.
A zero label clears an existing CRS. NULL operands preserve STRICT behavior.
A NULL geometry operand must be typed, for example `NULL::geometry`, to select
the geometry overload. The cugeo-geometry-cudf stage plan executes the remaining
calls ([SRID labeling records](../../backends/cudf/contracts/expressions.md#srid-labeling-records-every-implementations-expression-evaluator)).

For Point, Envelope and GeomFromText constructors, an SRID argument must be the
bare integer literal `0` or an untyped `NULL`; nonzero SRIDs remain unsupported.
Valid nonliteral int4 SRIDs, including casts such as `0::integer`, are
unsupported. `ST_SetSRID` reports `UndefinedFunction` for argument types no
overload accepts and `UnadmittedType` for SQL types the frontend does not
represent.
Point and envelope constructors are planar XY only. Z/M points are outside this
contract, and canonical WKT literals carry no CRS.

## GIS contracts and SQL type modifiers

The catalog distinguishes Intersects, Contains, Within, Covers, CoveredBy,
planar DWithin, exact planar Distance, and Point X/Y accessors. Contains/Within require intersecting interiors; Covers/CoveredBy
include boundary-only membership. These functions retain the pinned profile's
invalid-geometry and operation-body errors. Stored Z/M are preserved in types
while these predicates use XY. DWithin's Float64 threshold is in coordinate units,
including for SRID 4326: no meters conversion is inferred. Its strict NULL guard
covers **all three operands**, including distance; negative distance is not a
whole-input planning rejection because a NULL operand skips the operation body.
NaN and infinite distances preserve the pinned PostGIS behavior. Covers returns
false for empty operands before checking CRS compatibility; its canonical
ProfileEvaluation requirement preserves this conditional check. Other listed
predicates retain CRS checks before their empty result. Mixed-SRID empty/NULL
cases in both operand orders are pinned differential regressions. Distance is
strict on NULL, returns NULL for a typed empty, and checks SRID compatibility
before that empty result; it is not interchangeable with DWithin. X/Y return
NULL for empty Points, raise on present non-Point values, retain stored binary64
XY from Z/M inputs, and do not inspect or transform SRIDs.

`GeometryTypmod { family, axes, srid }` represents a normalized host-catalog
modifier. `family: None` means Geometry; stored dimensions are exact. Positive
SRIDs use canonical `Crs::Opaque { producer: "postgis:srid", identity: "4326" }`
with the database registry's identity, not an invented EPSG declaration. SRID 0
leaves stored SRID unconstrained and therefore requires `PropertyState::Unknown`.
Only normalized SRIDs 0..=998999 are accepted; PostGIS's remapping rules for larger
or negative modifier inputs belong upstream. The modifier must exactly agree with
the declared family, dimensions and CRS. `value_type(nullable)` constructs the
corresponding canonical type; it does not validate or inspect rows.

SQL result presentation stays outside canonical meanings. `result_columns()`
returns each output's optional qualified `SqlTypeKey` and PostgreSQL modifier in
result order. Admitted identities match statement Describe. A declared Geography
projection keeps its qualified SQL identity and source modifier. An opaque
projection has `sql_type: None`; compilation preserves it for the input planner
to refuse by column name and kind, and reference emission declines it.
The qualifier checks these statement
modifiers exactly. It records modifier differences in planned wire metadata
separately; runtime rows, NULLs, SQLSTATEs, names, base OIDs and parameter
identities remain exact. Text and varchar keep distinct SQL identities while
sharing canonical Text. `result_typmods()` iterates over the modifiers in those same records.
`parameter_types()` exposes resolved declared and first-use inferred parameter
base identities without changing the supplied catalog.
A plain geometry
field projection retains its modifier through joins/filters; `geom::geometry`
strips it while preserving the same canonical meaning. The compiler seals
SQL presentation against the exact graph and catalog;
`emit_compiled` rejects replacement of either. Constrained geometry casts such as
`geom::geometry(Point,4326)` remain unsupported: they can validate or alter values
and require further operation-body contracts. Geometry grouping also remains
outside the admitted equality contract.

Float64 literals use IEEE bits in the canonical wire format, preserving NaN,
infinities and signed zero without nonstandard JSON numbers. Typed scalar
promotion and token-free Decimal normalization use `cugeo_geometry_plan::arithmetic`.
Exact constants retain up to 38 digits with their fractional scale. An explicit
float8 context uses PostgreSQL's potentially lossy conversion; its SQL lexical
path also admits decimal tokens wider than 38 digits. Overflow/underflow,
mantissas above 1000 digits and decimal exponents outside ±1000 are refused in
that path. Unknown strings keep their separate PostgreSQL float8 input rules.
PostgreSQL distinguishes `(-0.0)::float8` (numeric
zero cast to +0) from `-0.0::float8` (negation after float cast, giving -0).

Contract references:
[PostGIS Contains](https://postgis.net/docs/ST_Contains.html),
[Covers](https://postgis.net/docs/ST_Covers.html),
[DWithin](https://postgis.net/docs/ST_DWithin.html),
[PostgreSQL numeric-to-float conversion](https://github.com/postgres/postgres/blob/REL_17_5/src/backend/utils/adt/numeric.c),
[PostGIS geometry type modifiers](https://postgis.net/docs/using_postgis_dbmanagement.html#geometry_columns).

`ST_AsText(geometry[, int4])` and `ST_AsEWKT(geometry[, int4])` bind the
AsText and AsEwkt meanings and return text; the optional operand is
`maxdecimaldigits`. An operand that does not convert to int4, or a third
operand, is `UndefinedFunction`. Their text overloads, which parse a text operand as
geometry, are `Unsupported`.

`ST_Transform(geometry, int4 literal or NULL)` binds the canonical Transform
meaning. A valid nonliteral int4 target is `Unsupported`; incompatible types
are `UndefinedFunction`, and unrepresented SQL types are `UnadmittedType`. Targets
are exact stored SRIDs: SetSRID's clamp does not apply. NULL suppresses the
body; demanded non-NULL rows, including EMPTY, check target zero, source zero,
equal nonzero no-op, then resolve source before target. Resolution uses the
catalog below 999000 and reserved projections at or above 999000; missing
catalog labels, invalid reserved labels and the 999283 LAEA band raise XX000.
Valid text-target and three-argument projection overloads are
`UnadmittedFunction`; unrepresented argument types retain `UnadmittedType`. An untyped NULL target
preserves the STRICT NULL result of the reference's text overload.
The result keeps family, structure, order, EMPTY and Z/M; only XY changes.
The XY contract is within 1 micrometre of pinned PostGIS in the output's units
and operation context; angular output requires its spatial interpretation,
not a metre threshold applied to degrees. The generic graph reference emitter
retains the declared call. A statically equal nonzero stored SRID folds to the
original operand. The native cuDF backend transforms supported XY geometry through cugeo-proj;
[CRS and units](../../docs/site/guide/how-to/put-two-layers-in-the-same-coordinate-system.md#transform-and-check-a-control-point)
states its build, dimensional and error boundaries.
