<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scan pruning and demanded evaluation

A file scan needs both a spatial rejection proof and permission to omit the
row's evaluation. For example, a row with a zero divisor and a Point outside
a literal search box cannot make this condition TRUE:

```sql
1 / divisor > 0 AND
ST_DWithin(ST_GeomFromWKB(geom), ST_GeomFromText('POINT(0 0)'), 1.0)
```

The box implication alone says nothing about whether division is evaluated.
The physical application must establish both the absence of a matching row
and permission to omit its evaluation. These are separate proof obligations.

The independent [scan-demand fixture](../../crates/execution/tests/fixtures/scan-pruning-demand/manifest.json)
records three heap rows: `(1, 0, POINT(100 100))` and two occurrences of
`(2, 1, POINT(0 0))`, with columns `(id, divisor, geom)` and geometry stored as
WKB. PostgreSQL/PostGIS raises `22012` for the condition above in either
written order, and for the corresponding Intersects condition. Adding
`id = 2` in any conjunct position returns `(2, 1)` twice. Rebuilding the table
with the far row's divisor set to 1 also returns those two rows.

cuGeo raises a row-level error only when the result depends on it. Both
spatial predicates return FALSE for the far Point, which absorbs the
division error in either operand order. cuGeo returns `(2, 1)` twice for
both conditions. The fixture's generator records these reference divergences,
keeping PostgreSQL's `22012` beside the independently expected rows.
A demanded spatial error retains its own code; the possibility that an
operation can raise does not make an absorbed arithmetic error observable.
These logical results do not by themselves authorize a file reader to omit
decode or validation. The physical pruning proof below governs that omission.

## Implication facts

`cugeo-geometry-plan` owns operation meaning and implication facts beside its
[catalog](../../crates/plan/src/catalog.rs). The file planner's
[scan filter derivation](../../crates/execution/src/file_query/scan_filter.rs)
recognizes a bounded set of literal applications. Its
`ProjectionBboxPrune { field, envelope }` carries a necessary envelope
condition, not a WKB-validity, topology-validity or error-freedom assurance.
The representation is local to these callers; it creates no second semantic
authority or new scan ABI. Physical application proof belongs to execution
and the reader applying it, rather than Normalize.

Let `B(g)` be a conservative XY envelope of a present, nonempty geometry.
Box overlap is closed: touching an
edge or corner must survive. The implications below apply to each operand
order separately; swapping arguments does not change the operation itself.

| Predicate returning TRUE | Necessary condition | Operand order |
| --- | --- | --- |
| Intersects(a, b) | B(a) overlaps B(b) | Either |
| Contains(a, b) | B(a) overlaps B(b) | a contains b; reversing tests b contains a |
| Within(a, b) | B(a) overlaps B(b) | a is within b; reversing tests b is within a |
| Covers(a, b) | B(a) overlaps B(b) | a covers b; reversing tests b covers a |
| CoveredBy(a, b) | B(a) overlaps B(b) | a is covered by b; reversing tests b is covered by a |
| Touches(a, b) | B(a) overlaps B(b) | Either; overlap alone does not prove touching |
| DWithin(a, b, r) | B(a) overlaps B(b) expanded by r on each axis | Either; r retains its third-operand position |

The existing scanner uses only overlap, including for containment predicates.
It must still evaluate the exact predicate on retained rows. Equal boxes,
boundary contact, duplicate rows and multiple occurrences of one geometry
do not authorize removing a result occurrence.

These are planar XY implications in stored coordinate units. They do not
transform coordinates, infer an SRID from a metadata label, convert metres
to degrees, or apply to geography or geodesic edges. Compatible CRS and
units are an application obligation even when boxes happen to overlap.

For DWithin the derivation admits only a finite, nonnegative literal radius,
including zero. An Int32 literal converted exactly to Float64 is also
recognized. A parameter, expression, negative radius, NaN or infinity gives
no prune here; exact evaluation retains its own result or error behavior.
Distance comparisons are outside this derivation.

## NULL, EMPTY and errors

None of the listed predicates returns TRUE for a NULL or EMPTY geometry.
That fact does not establish error freedom. DWithin is strict in all three
arguments: a NULL argument suppresses the operation body. For present
operands it retains radius and CRS checks. Covers checks EMPTY before CRS
compatibility; Intersects, Contains, Within, CoveredBy and Touches check
CRS before their false EMPTY result. Operand order and error precedence
remain those of the operation, including its diagnostic operand identities.

The checked-in [stage oracle](../../backends/cudf/tests/fixtures/stage_oracle/oracle_pair_cases.py)
records EMPTY/mixed-SRID topology cases in `TOPOLOGY_FUNCTIONS` and
`topology_value_errors`, and NULL/EMPTY/radius cases in
`dwithin_value_errors`. Its generated
[results](../../backends/cudf/tests/fixtures/stage_oracle/stage_oracle.inc)
are independent PostGIS evidence for those operations. They do not establish
error suppression for an arbitrary file-scan conjunction.

Malformed demanded WKB remains a source error. The
[file-input contract](../site/guide/reference/file-formats-layers-and-coordinate-metadata.md#what-does-this-geometry-column-contain)
explicitly permits skipping decode for rows a proved GeoParquet bbox filter
excludes. The existing
[covered/uncovered corrupt twins](../../crates/execution/tests/live/geoparquet_bbox_prune_live.rs)
exercise that permission: declared ISO WKB assures SRID 0 for a valid
one-argument Binary decode, so the covering twin skips the malformed far
record and the uncovered twin raises its decode error. A contradictory
EWKB SRID likewise raises `CUGEO_GEOMETRY_CUDF_DATA_CONTRACT` when a geometry decode is
demanded; a pruned row group is never decoded. The assurance comes from the
declared encoding,
independent of the column's coordinate CRS. Covering bounds and row-group
statistics alone certify neither encoding nor uniform per-row SRIDs.
The skip permission does not authorize suppressing an independent arithmetic
or spatial-operation error. Source declarations and observed SRIDs remain
distinct evidence.

The [FlatGeobuf corrupt-feature control](../../crates/execution/tests/live/flatgeobuf_query_live.rs)
exercises the same requirement. Its box filter excludes the corrupt feature's
index bounds, but Binary decode has Unknown CRS, so the query reads it and
raises the geometry-decode error (`CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH`). An unfiltered
property-only scan raises `CUGEO_GEOMETRY_CUDF_IO_ERROR`; both name the corrupt feature.
These are the reader's projection-specific error contracts. An intact indexed
file and its unindexed copy return the independent box-oracle rows through
complete reads. The packed R-tree reader remains available; its use to skip
features needs the row-SRID proof as well as the geometric implication.

## Physical application proof

The planner and reader need all of the following before skipping rows:

1. The predicate implies rejection for every skipped row, using bounds for
   the exact source column, source identity and version being read. Missing,
   invalid or unrecognized bounds retain the affected rows. A mutation of
   the source invalidates proof tied to its earlier identity.
2. Every omitted decode or validation is either outside the demanded domain,
   explicitly covered by the input contract's skip permission, or discharged
   by a declared assurance whose contract covers that validation. An ordinary
   geometry-family or CRS declaration is not such a validity assurance.
3. Every omitted expression is outside its demanded domain, or is proved
   unable to raise there. Retained validation must still evaluate every
   demanded check on the skipped rows in its required domain, preserving the
   operation's own error precedence.
   Checking only retained rows cannot discharge this obligation.
4. No consumer observes the removed row occurrences. Shared physical reads
   must satisfy every logical Read's proof, or bind separate narrowed tables.
   Row/geometry association, source row identities, multiplicity and order
   survive compaction. Owners and readiness remain valid until queued uses
   finish; skipping does not change the stream or lifetime contract.

A valid application retains the affected rows and exact evaluation when any
obligation is absent.
A necessary condition must not be promoted to an executable conjunct in
Normalize to manufacture a guard.

The current local domain test, `sole_filter_reads`, requires a Read whose
only relation consumer is a direct Filter. A relation or Evaluate root
observing that Read prevents narrowing. A shared Read with multiple consumers
also fails this test. `plan.rs` attaches a bbox prune only to a physical table
with one Read; a shared table carries an equality filter only when every Read
admits the same filter. An ON predicate alone cannot narrow a preserved
outer-join input: unmatched rows still belong to its output. A Filter within
that input has its own domain and may be proved independently. OR and NOT
do not inherit a conjunct's overlap implication; this derivation declines
both rather than assuming a union or complement proof.

The local bbox application requires direct Binary `GeomFromWkb` source
decodes with planar XY properties, against an SRID-0 WKT literal. A literal
requested SRID 0 overrides encoded labels and supplies the absent-CRS fact.
One-argument Binary decode has Unknown CRS because each non-NULL record can
supply an EWKB SRID. Discovery records a per-field SRID-0 assurance only
for a GeoParquet column declared as ISO WKB. The guard admits that Unknown
CRS only with this assurance; a demanded geometry decode enforces SRID 0
through the ordinary decoder's declared-SRID check. Emptiness-only columns
keep the header-only WKB-state path: emptiness does not depend on SRID,
so a contradictory SRID is undemanded there. The same path answers
GeometryCollection and non-finite rows without requiring full decode. The
coordinate CRS declaration does not label decoded rows or change their units.
An undeclared encoding retains the complete bbox read. Omitted source decode
uses the explicit input-contract permission above. Typed Geometry identity
normalizes to a field and does not acquire this Binary-decode proof from its
metadata.

The envelope tests exercise the same declared-encoding assurance and check
that missing or mismatched assurances retain the complete read. The live
covering twins compare full results with the stored oracle and exercise
malformed WKB and contradictory EWKB on demanded and pruned rows.

The bbox derivation admits one recognized spatial application, with finite
nonnegative radius where required. Every other top-level conjunct must be an
exact literal-equality guard covered by the row-filter proof below. An
additional spatial conjunct retains the complete bbox read, even if it has
a recognized shape and its envelope intersects the first. Another operation,
operand shape or evaluation domain also retains the complete bbox read.
The derivation reuses the row-filter's equality recognizer; it does not
maintain a second general classification of raising calls. Declining bbox
pruning preserves ordinary CUDA evaluation of the complete condition; an
independently proved equality scan filter can still narrow the read.

With the required absent CRS, both operands have SRID 0, so the mixed-SRID
check cannot fail. DWithin's finite, nonnegative literal removes the radius
error. These predicates are strict on NULL, which suppresses their operation
body. Omitted source-decode errors use the input contract's skip permission.
An Unknown CRS without the encoding assurance, a negative radius or an
operand labelled SRID 4326 does not meet these restrictions; it retains the complete bbox read.

These restrictions address CRS, radius, NULL and source-decode obligations.
They do not establish freedom from errors of an additional spatial predicate
on present WKB that parses but has invalid topology, including under Contains,
Covers or Touches. The local admission has no topology-validity assurance,
and the Point fixtures do not establish that broader guarantee. The
additional predicate therefore prevents bbox skipping rather than relying
on intersected envelopes as a demand proof. Universal numerical
qualification of the envelope margin is also unestablished, as described
below. A recognized spatial shape alone must not be treated as a general
error-freedom certificate.

## Equality guards and qual demand

The exact row filter recognizes binary text equality or Int32/Int64 equality
between a source field and a literal. Exact Int32-to-Int64 widening preserves
the comparison. NULL is not TRUE, and a literal outside the field's range
matches no row. No other conversion or comparison inherits this proof.

The stage's [expression contract](../../backends/cudf/contracts/expressions.md#semantics-postgresql-int4int8numeric)
absorbs a row error when another AND operand is FALSE, in either order.
A NULL predicate can also reject a row in a filtering context; a NULL Boolean
value alone does not absorb an error. A recognized equality cannot raise,
and a row it rejects demands no raising residual, wherever it is written.
OR absorbs an error with TRUE, and CASE evaluates only its selected arm.
No PostgreSQL cost or written-order first-error guarantee controls this demand.
The checked-in
[qual-order fixture](../../crates/execution/tests/fixtures/qual-order/manifest.json)
captures Boolean and NULL guards, selective arms and demanded errors.

Spatial predicates are classified as raising by the native call contracts.
Consequently an envelope derived from a spatial conjunct cannot use the
nonraising-equality argument. Raising siblings and other spatial
conjuncts need their own application proof. The local derivation admits no
additional spatial sibling without that proof. Intersecting multiple
envelopes preserves a necessary condition for TRUE, but does not preserve
demanded evaluation by itself.
A disjoint envelope intersection likewise does not prove that execution may
return an empty result without checks.

## Envelope arithmetic

The local derivation expands literal bounds by the radius, then adds an
outward margin of `max(radius, abs(literal ordinates)) * 2^-40 + MIN_POSITIVE`.
The lower sides subtract the margin and the upper sides add it. The carrier
rejects nonfinite or inverted final bounds. A nonfinite final envelope keeps
the complete bbox read. A second spatial predicate on the same or another
field prevents bbox pruning; it cannot supply a replacement envelope.

That margin describes the implementation; it is not a general numerical
certificate for every geometry algorithm. A complete application proof must
bound the exact predicate's rounding over its admitted coordinate range,
including subnormal distances and large finite ordinates, and the source
statistics' rounding. Outward rounding must include both envelope expansion
and the arithmetic the exact evaluator uses. Overflow, an unbounded error or
an unavailable numerical certificate requires retaining rows rather than
substituting a guessed tolerance. The dedicated CPU scan tests establish
literal-envelope and finite-carrier cases; native numerical qualification is
a separate claim.
