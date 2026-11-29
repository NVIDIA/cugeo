# Region-pair coverage study

Use this probe to count which existing bounding-box candidates a prepared
coverage grid certifies, then check every emitted pair against a stored oracle.
The study prepares Polygon and MultiPolygon WKB with the SDK, enumerates pairs
with its count/plan/fill passes, and runs its unmodified Intersects refiner.
It adds no production filter.

An Interior lookup for any vertex of the smaller row certifies Intersects
true. The probe chooses the left row on a vertex-count tie. An Outside lookup
for every cell overlapped by the other row's outward envelope certifies false;
the probe tries both directions. It computes the cell range with directed
rounding and consults `geometry::coverage_location` at each cell centre,
checking that the centre maps to that cell. Missing grids, unknown cells and
unrepresentable centres leave the pair undecided. A true certificate proves
only Boolean intersection. Only a false certificate could eliminate area
refinement.

## Build and run

Follow the [SDK build requirements](../../README.md) and the repository's GPU
admission and build-window rules. From `cugeo-geometry/`, configure an isolated
SDK build, then build only `cugeo_geometry_cuda_preparation_coverage_study`:

```bash
cmake -S backends/cuda -B build/coverage-study -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build/coverage-study --target cugeo_geometry_cuda_preparation_coverage_study -j2
tools/gpu_run -- ctest --test-dir build/coverage-study \
  -R '^preparation_coverage_study(_memcheck|_initcheck)?$' \
  --no-tests=error --output-on-failure
```

The merge tests read a checked-in fixture whose answers pinned PostGIS produced.
Nightly entries add racecheck and synccheck. The fixture's manifest records the
reference identity and hashes of the WKB rows, capture SQL and full expected pair
set. Check every stored fixture offline:

```bash
uv run tools/oracle_manifest.py verify
```

`fixture_inputs.py` builds the fixtures' WKB rows and pair lists. The
`StoredCoverageOracleTests` merge tests compare each against its stored file.

Run the probe on any rows file to count certificates and work. Coordinates are
planar XY with explicit SRID 0; the decoder projects additional ordinates to XY.
NULL and EMPTY rows contribute no refined pair. Without an oracle the probe
checks each answer only against its own production refiner.

## Work counts

`instrument.cmake` generates a renamed copy of the current
`region_region_warp.cuh` and its scalar fallback, adding counters at ray-edge
inspection and exact segment-contact calls. Missing instrumentation anchors fail configuration.
Each warp replays one candidate through that evaluator's whole stage. The
probe checks its answer against the production refiner for every replayed
pair, and against the oracle when one is supplied. Out-of-band rows
retain the production answer and report `replay=-1`, without claiming measured
work for them.

The TSV distinguishes actual replayed ray-edge inspections and segment-contact
calls from `edge_product_estimate`, the product of both rows' directed edge
counts. These operation types have different costs; adding them does not
produce a cycle estimate. Replay counters describe a whole-stage evaluation,
with its pruning and early exits. They do not count the production scheduler's
multi-warp slices, overlay-area operations or all orientation arithmetic, and
they are not timings. The probe's grid size comes from the GPU's SM count.

The direct CLI accepts `ROWS.tsv OUTPUT.tsv lt|lt-swapped PAGE_ROWS
[ORACLE.tsv [--require-paths]]`. Each input row contains an Int64 key and hex WKB, or `NULL`.
Direct invocation declares the input polygons valid; its caller owns that
declaration.
The optional oracle lists every candidate's zero-based left row, right row
and expected Boolean; missing, extra or repeated rows fail. The merge fixture
passes `--require-paths` to require at least one certificate of each kind and
nonzero ray-edge and segment-contact work. That option also forces one replay
block so the smoke workload exercises the warp grid-stride loop on every GPU.
`lt-swapped`
reverses the arguments of certificate classification and evaluator replay,
while retaining the ascending pair's output identity.

Canonical Q9 and every Q9 mutation share the ascending refinement population:
`RegionPairPages` requests `CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING`
(`src/region_pair_areas.cpp` in cugeo-geometry-cudf). Its stage emitter mirrors the
unequal-key mutation's results after refinement and measures each area pair
once. SQL argument swapping also uses that cursor. The extra `lt-swapped`
replay is a diagnostic of evaluator order. These are measurements of the spatial candidate and refinement stage, not
executions or timings of the complete SQL queries.

## Replay supplied pairs

For a caller's exact pair bag, use:

```text
probe ROWS.tsv OUTPUT.tsv replay PAGE_ROWS SUPPLIED.tsv [ORACLE.tsv]
```

`ROWS.tsv` contains unique signed Int64 occurrence IDs and hex WKB or `NULL`.
`SUPPLIED.tsv` contains two occurrence IDs per line, or two IDs and an expected
Boolean (`0` or `1`). An optional separate oracle has three columns and must
match every supplied occurrence in order. Inline and separate oracles are
mutually exclusive. Repeated pairs, reversed pairs and sparse or negative IDs
are preserved. The output adds a zero-based `occurrence` ordinal. No candidate
enumeration or coverage certificate is required in this mode.

The caller declares demanded geometries valid. Replay accepts Point,
LineString, Polygon and MultiPolygon, with planar XY and projected additional
ordinates. The default declared SRID is 0. Prefix the command with
`--srid 4326`, for example, for a common EPSG:4326 input. WKB without an SRID
inherits that declaration; an explicit differing EWKB SRID fails the shipped
decoder. Preparation retains the declared SRID, without transforming XY.
Nonzero coordinates of nonempty demanded rows
must have magnitude in `[2^-380, 2^400]`, the shipped warp evaluator's
`prunable_coordinate` domain. MultiPoint and MultiLineString have normalized
storage but no Intersects contract in the SDK; its prepared-index upload
refuses an input containing either family, including unused rows. Replay
reports that input-level refusal with exit 2. GeometryCollection cannot be decoded into this normalized
layout. NULL is unmeasured; EMPTY paired with a non-NULL row is false with
zero work. NULL rows can remain unused in the input.

Every measured pair is checked against shipped production Intersects, and
against its oracle answer when supplied. Unknown pairs remain in the output
with `intersects`, `replay` and both work fields set to `-1`; any unknown makes
the command exit 2. `replay_status` is 0 for measured, 2 for NULL,
4 for coordinates outside the admitted band and
5 for an evaluator numeric refusal. Bad input, oracle identity/answer mismatch
or production mismatch exits 1. A successful full oracle comparison requires
exit 0. Outside-band rows are checked before envelope rejection, so even a
disjoint outside-band pair cannot appear as measured zero work.

The instrumentation also generates a renamed current `region_region.cuh`
for the warp evaluator's scalar fallback. Segment counters increment at the
shared scalar contact function's entry, including the per-lane Point/LineString
fallback calls. Ray counters count inspected directed ring edges. They count
executed evaluator calls, including repeated lane work, rather than unique
geometric segment pairs or hardware instructions. The existing polygon
coverage mode uses the same instrumented evaluator.

The separate `replay-fixture` oracle holds pinned PostGIS's answers for exact
caller-supplied occurrences. Merge tests cover that fixture,
paging, occurrence identity, oracle failures and explicit refusals; focused
sanitizers cover the replay kernel and buffers.

## Replay Point-to-Region classification

For Point classification work, use the same occurrence and oracle files with
an explicit source split:

```text
probe [--srid SRID] [--point-predicate PREDICATE] ROWS.tsv OUTPUT.tsv point-replay WORK_QUANTUM PAIRS.tsv POINT_ROWS
```

The first `POINT_ROWS` source occurrences form the Point column; every
remaining occurrence forms the prepared Polygon/MultiPolygon column. IDs may
be signed or sparse and must be unique. Source position determines the split.
Every Region occurrence stays in preparation, including NULL, EMPTY and rows
that match no supplied pair. The probe rejects reversed roles, a bad split,
invalid WKB and unequal explicit SRIDs. The caller declares geometries valid.

`PAIRS.tsv` has the supplied-pair format above, in caller order, with repeats
allowed. It must include every outward-fp32-box candidate of the complete
declared source domains. Additional disjoint pairs are allowed and measure
zero exact work. Missing candidates fail, including false candidates that
would not change the match count. Every supplied Boolean is checked against
the traversal's Intersects answer.

The generated `point_region_group.cuh` runs the shipped group traversal, with
callbacks at its candidate, location, edge-visit and edge-skip publications.
Per-pair counts must sum to its original aggregate counters. Coverage and edge
pruning use the complete prepared Region view. `replay_location` distinguishes
Outside (0), Boundary (1) and Interior (2); `replay_covered` records a certified
coverage lookup, and `replay_grid` records whether preparation published a grid
for that Region. Segment-contact counts are zero because this evaluator
classifies Points by directed edges.

`PREDICATE` is `intersects` (the default), `within`, `coveredby` or `touches` in
Point-to-Region orientation. The shipped coarse guard determines which box
candidates enter classification; `replay_refinement` records that admission.
The output's `intersects` and `replay` fields remain the Intersects verdict for
the rejection oracle, while `replay_predicate` records the selected predicate.
Within excludes Boundary; CoveredBy includes it. A SQL Contains or Covers with
the Region on the left uses the corresponding Within or CoveredBy replay.

This replay walks identity-order groups of up to 32 Points, the traversal's
unordered fallback, without claiming groups ahead. `WORK_QUANTUM` bounds work
per warp per launch; unfinished state resumes in the next launch. The counters
measure this executed group traversal. They do not measure the production
consumer's Morton ordering, residency choice, retries, relational work or wall
time. Other consumers, including zero-radius proximity, need their own work
attribution.

NULL requested pairs report status 2 and unknown answers/work. EMPTY pairs
with non-NULL operands measure false with zero work. Any nonempty source row
outside the admitted numeric band makes the entire point replay unmeasured
with status 4. Unknown work is `-1`, and any unknown makes the command exit 2.
Invalid inputs, omitted candidates, oracle mismatches and counter mismatches
exit 1. Successful complete comparison exits 0.

The separate `point-fixture` holds pinned PostGIS's answers. The merge
protocol check exercises source roles, original region counts, continuations,
caller order and repeats, CRS mismatches, numerical refusal and the stored
three-way locations. Focused sanitizer entries exercise the group state and
per-pair buffers.

## Replay areal relations

To observe refinement for a supplied Polygon/MultiPolygon candidate batch,
select its predicate and provide separate Intersects and predicate answers:

```text
probe --relate-predicate contains ROWS.tsv OUTPUT.tsv relate-replay PAGE_ROWS PAIRS.tsv INTERSECTS.tsv CONTAINS.tsv
```

The predicate is `within`, `contains`, `covers`, `coveredby` or `touches`, in
left-to-right argument order. `PAIRS.tsv` has two signed Int64 occurrence IDs
per line, with repeats retained. Each oracle has those same IDs in the same
order and a Boolean third column. A NULL answer is `-1`. Intersects is the
independent rejection oracle; the relation answer grades the selected owner.
Inline answers are refused. The probe also compares shipped Intersects flags
against its oracle on in-band pairs, and compares every observed relation flag
and batch control status against the shipped relation owner.

`probe --serve` answers many runs in one process. Each stdin line holds the
arguments of one run, tab-separated; each reply line holds the run's exit
status, a tab and its stdout line, and stderr is shared. The process initializes CUDA
once, which dominates a short run, and each run builds its own stream and
buffers. `relate_checks.py` sends
every protocol check through one such process and compares each status.

By default both arguments share the complete prepared source and topology.
With `--left-rows N`, the first N occurrences form the complete left domain
and the remaining occurrences form the complete right domain. The split must
leave both domains nonempty; pair IDs must have those roles. Every source
occurrence remains in preparation, including unused regions, NULL and EMPTY.
IDs identify source occurrences, not business keys, and must be unique across
the file. Preparation retains the original operand-row maps, coverage, bounds,
ring order and coordinates. Relation topology allocates and derives ring sides,
chunk minima and lone-segment certificates through the shipped topology pass.
Shared preparation work is outside the counters.

`PAGE_ROWS` is a positive batch capacity. The default batches are consecutive
chunks of that capacity. To retain a caller's irregular batch boundaries, use
`--relate-batches ENDS.tsv`: one strictly increasing exclusive occurrence end
per line, ending at the pair count, with no batch exceeding capacity. Output
records `occurrence`, `batch`, `batch_begin` and `batch_end`. No candidate is
removed, reordered or replayed in a singleton domain. The mode does not
require an enumerated box-candidate superset; the caller owns the supplied bag.

The caller declares areal input valid by default. `--assurance unchecked`
retains missing validity evidence and the owner's unchecked-hole fallback.
`--srid SRID` declares a common planar CRS; explicit unequal EWKB SRIDs fail
decode over the whole source, including unused rows. Other geometry families
are refused. NULL requested pairs remain present with status 2 and unknown
answers/work. Numeric refusals from the relation owner report status 5. Any
unknown makes the command exit 2 and its counters are `-1`. Shell-rejected
pairs follow the shipped owner's admission before numerical refinement.
EMPTY pairs are graded against the stored false predicate answer. Malformed
inputs, changed oracle identities, answer differences and broken accounting
exit 1; a complete successful comparison exits 0.

`relate_instrument.cmake` generates the shipped `region_pair_relate.cu` and
its relation-helper namespace closure. Configuration records current source
hashes and refuses missing dependencies or structural anchors. The copy retains
shell admission using the actual prepared float shell boxes, in-band rectangle
rules, plan shapes, first-items-before-rest scheduling, shared settlement/refusal
atomics and polling, and
whole, decomposed, lone-segment and fallback evaluation. Its residency selector
runs over the instrumented kernels. `grid`, `count_grid`, `final_grid`, `limit`
and `variant` record that launch; variant 1 or 2 is the kernel's minimum
resident blocks per SM. The policy is `instrumented-residency`; the shipped
owner's private selection is unavailable to this probe. The summary records
the source-closure digest, and the build retains `relate-source-sha256.txt`.
Before reusing study evidence, run `fixture_inputs.py --check-relate-source
BUILD/relate-source-sha256.txt --source-receipt RECEIPT.json`. The retained
receipt's `source_sha256` must be the digest recorded with the qualified run.
A mismatch refuses evidence reuse; generating a new digest establishes no
native qualification or equivalence to an earlier measurement.

The counters observe this instrumented batch's source invocations.
Instrumentation can change occupancy and concurrent settlement timing, so
counts may vary between runs. They do not describe deterministic uninstrumented
physical calls, unique edges, elapsed time or all GPU work. Event columns are
per candidate; geometric call columns count each participating lane, including
repeated work in deferred warp replay:

| Columns | Unit |
| --- | --- |
| `shell_tests`, `shell_rejected` | One admission event and its rejection outcome |
| `rectangle_tests`, `rectangle_settled` | One eligible rectangle-rule invocation and its settlement outcome |
| `plans`, `whole_plans` | One full plan invocation and its whole-plan outcome |
| `planned_items`, `holder_items`, `held_items` | Items in the plan and its side counts |
| `claimed`, `skipped`, `executed` | Nonempty persistent claims, partitioned by settled skip or execution |
| `finalized`, `refused` | One final flag publication and its numeric-refusal outcome |
| `ray_edges` | `region_relate::edge` invocations |
| `lane_meets`, `warp_meets` | Active-lane `meet` calls and deferred replay `meet` calls, separately |
| `near_memberships` | `point_on_segment` calls after the near-query gates |
| `near_ray_comparisons`, `lone_ray_comparisons` | `consider` calls in the near query and lone-segment path, separately |
| `crossing_orientations` | The two orientation calls per tested vertex in multipart crossing lookup |
| `lone_locations`, `near_locations`, `areal_locations` | Participating-lane helper invocations: lone uses one lane; near/areal normally repeat across all 32 lanes |
| `piece_fallbacks` | Participating-lane probe fallbacks from near rays to full location, normally 32 per warp-uniform probe |

Every measured occurrence has one shell and final event. Shell rejection,
rectangle settlement and a plan partition admission. Claims equal planned
items and equal skipped plus executed items. Geometric work requires an
executed item. The producer rejects violations of these accounting invariants.

The independent stored `relate-fixture` holds pinned PostGIS's answers. The
registered protocol checks all five
predicates across batches, self and split sources, valid and unchecked
assurance, duplicate occurrences, explicit CRS and malformed oracle/batch
inputs. Focused sanitizer entries exercise both containment and Touches.
These counters attribute relation refinement only; proximity and downstream
area evaluation require evidence from their own owners.

`owner_error` and both owners' source-row error diagnostics are batch metadata.
The probe compares the complete control blocks. When several pairs refuse,
each diagnostic must name a refusing original source pair; the concurrent
first reporter need not be the same pair in both launches.
