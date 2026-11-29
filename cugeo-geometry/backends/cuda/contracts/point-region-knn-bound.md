<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Point-to-Region fixed-k bound certificates

`cugeo_geometry_cuda_point_region_knn_bound_cursor` emits one nonnullable `(query_row,
bound)` row for every requested Point row. The bound is a per-query
certificate for one aggregate of the exact outputs of the fixed-k nearest
request with the same fields. It is not a nearest-neighbor result and not a
grouped aggregate result.

The request names the aggregate and the direction:

| aggregate | exact value bounded |
|---|---|
| `CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG` | PostgreSQL `float8_avg` of the k exact distances, consumed in ascending order |
| `CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM` | PostgreSQL float8 `SUM` of the same sequence |
| `CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN` | the nearest exact distance |
| `CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX` | the k-th nearest exact distance |

An `UPPER` certificate is never below the successful exact value, a `LOWER`
one never above it. AVG and SUM certificates of either direction also prove
that the float8 transition cannot overflow, so a pruned row can never hide an
error.

## Admitted profile

- planar distance and `1 <= k <= INT32_MAX`;
- immutable Point and prepared Polygon/MultiPolygon identities matching the
  request, and matching SRIDs;
- the same target-row eligibility and duplicate-row identity as the exact
  fixed-k nearest cursor;
- retained prepared-index proximity evidence proving that the outward FP32
  bounds enclose every target coordinate; and
- exactly `k` distinct eligible targets for a proved certificate. A query with
  fewer than `k` eligible outputs is always unproved: an average or maximum
  over fewer outputs is not bounded by a k-output proof.

Unproved rows carry `+INFINITY` (UPPER) or `-INFINITY` (LOWER): missing
finite-bounds evidence, fewer than k targets, NULL/empty queries, CRS
mismatch, a query outside the FP32 coordinate range, a query whose
directed-up reach to the prepared root box's farthest corner, plus the
witness guard below over the root's magnitude, is at or above the binary32
maximum (a target there can be an ineligible pair, `ST_Distance` NULL, so
the query may have fewer than k exact outputs), or nonfinite arithmetic. The provider reuses the supplied prepared index, bounds,
and proximity metadata and never constructs a second spatial index.

## Query domains and the TIGHT flag

A cursor certifies the contiguous rows `first_query + o` or, through
`cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device`, the strictly
increasing selected rows, copied and validated before any Point is read.
Output row `o` always certifies domain row `o`. Tree-walk query batches are first
Morton ordered (16 bits per axis inside the prepared root box, NULL/EMPTY
last, `cub::DeviceRadixSort`) so neighbouring threads walk neighbouring
queries; the order changes which thread computes a row, never its value.

`CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT` selects the tree walk for every UPPER request;
`CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES` implies it and adds the vertex refinement below.
They suit a selected domain whose ordinary certificates left too many
candidates, never change the contract and have no effect on LOWER.

## Two execution paths

**Seeded register path** (`UPPER`, `k <= 32`, not TIGHT). Creation retains a
`16 x 16 x k` directory of grid-cell seed targets. Each query keeps the k
distinct candidates with the smallest witness bounds (below) among its cell's
seeds and the targets of the BVH subtree reached by nearer-child descent,
sorted ascending in registers.

**Subtree path** (`UPPER`, `32 < k <= 4096`, not TIGHT). Creation retains a
`16 x 16 x k` directory of grid-cell seeds; beyond 32 a cell's seeds are k
distinct near targets, not necessarily the k nearest. Each query descends by
nearer child while the child holds at least k leaf slots, climbs until the
subtree holds at least k eligible targets, and folds the k smallest witness
bounds among its cell's seeds and that subtree's targets, ranked in tiles
keyed by `(estimated witness bits, target + 1)`. Any k distinct eligible
targets give a valid UPPER, so the seeds, the subtree and the estimate only
affect tightness.

**Tree-walk path** (every `LOWER`, TIGHT `UPPER`, and `UPPER` with
`k > 4096`). Each
query walks the prepared tree once per tile of at most 32 ranks. Cursor
creation checks the compiled kernel's local-memory requirement and selects an
16- or eight-rank tile if the preferred 32-rank variant spills. The same selection
is retained for every page; if no variant is register resident, creation
refuses. The subtree path uses the same admission rule. A narrower tile may
require additional passes; requested k, ranking, folds and certificate meaning
remain unchanged. A tile keeps, in registers, the smallest keys after the last key consumed by the
previous tile. UPPER keys are `(witness bound bits, target + 1)`: the walk
keeps the k targets with the smallest witnesses over all eligible targets,
and a TIGHT UPPER with `k <= 32` starts from its cell's retained seeds. A
witness is a deterministic function of the query and target, so successive
tiles take distinct targets. Any k distinct eligible targets give a valid
UPPER, so the UPPER walk's pruning (the FP32 node test below against the
k-th witness, and a float screen skipping targets whose estimated strip
bound cannot enter the tile) only affects tightness; fewer than k keys leave
the row unproved. The rest of this section concerns the LOWER keys
`(lower distance bits, leaf slot)`. The lower distance of a node is the largest radius the
`proximity_index::rejects` proof certifies for it
(`proximity_index::lower_distance`). It is monotone under containment: a
child box lies in its parent's, child policies include the parent's AND, the
directed-down gap only grows, the general guard only shrinks, and a lattice
child's `gap*(1-2^-50)` exceeds a guarded parent's `gap - 2^-46*magnitude`
because every gap is below `2^1.5*magnitude`. Leaf keys use this FP64 lower
distance. Internal nodes are tested in FP32 and visited nearer child first.

- A node without a present box holds no eligible target: the admitted index
  encloses every coordinate of every nonempty target, so padding subtrees are
  skipped.
- When the node's policies admit the query and the tile's last key `t` is
  below the `FLT_MAX` cap, the node is pruned if
  `T = RD(G - RU(2^-45*m)) > RU_f32(t)`. Here `G` is the directed-down
  FP32 gap from the box to the query's enclosing float interval, so `G` is
  at most the exact gap, and `m` is the FP32 magnitude of that interval and
  the box, at least 1. `T > 0` forces an exact gap above `2^-45`, so the
  FP64 gap loses at most `2^-50` relative. Every leaf under the node has an
  exact gap at least the node's, a magnitude `M` at most `m`, and policies
  that include the node's. Its FP64 key is therefore at least
  `gap*(1-2^-49) - 2^-46*M*(1+2^-51)` for the general policy and
  `gap*(1-2^-49)` for the lattice policy. The query and the leaf lie within
  `m` of the origin, so `gap <= 2^1.5*m` and `2^-49*gap <= 2^-47.5*m`. Each
  key therefore exceeds `T` by at least `(2^-45 - 2^-46*(1+2^-51) -
  2^-47.5)*m > 0`, so no key under a pruned node precedes `t`.
  `point_region_knn_bound_numeric` checks that the float bound never exceeds
  the leaf key of the same box, including a query near `y = 2^30` where the
  guard, not the gap rounding, decides the key.
- From the second LOWER tile on, a node is pruned if its directed-up FP32
  farthest distance is below `RD_f32` of the last consumed distance. Every key under
  it is then below that key, so it has already been consumed.

The LOWER tiles therefore yield the k smallest proved lower distances over
all eligible targets, in ascending order, and LOWER folds those distances.
UPPER folds the witness bounds of its k targets.

**LOWER range.** A positive finite `lower_range` `r` fills every empty tile
slot with `(bits(r), UINT64_MAX)` instead of `(+inf, UINT64_MAX)`, so the
pruning tests run against `r` from the first node. Every key at most `r`
still precedes the empty slot, so a tile that ends short has taken every
key at most `r` after the last consumed key, and every target not yet taken
has a proved lower distance above `r`. The walk then folds `r` for each
missing rank. `r` is below every remaining key, so each folded value is at
most the corresponding order statistic of the proved lower distances and
the result is still a LOWER certificate. The walk only runs
when at least k targets are eligible, so the folded ranks always stand for
real targets.

## Numeric proof

**Witness bound.** The exact outputs are the evaluator's published distances
`e`. With `u = 2^-53` and `M` the largest of one, the query's coordinate
magnitudes and the target box's bound magnitudes, every candidate operand lies
within `M` in magnitude, so the candidate bound of `distance-pairs.md` gives
`e <= |q-V| + 90.6uM + 2^-511` for every vertex `V` of a ring the evaluator
measures the target to. The guard `RU(2^-46 M) >= 128uM` covers that excess,
as `M >= 1`. The box sides are the outward binary32 roundings of the region's
extreme vertex coordinates, so each side's one-ulp strip holds a vertex, and
the strip's farthest corner taken with every operation directed upward,
plus the guard, bounds `e` for a target none of whose parts holds a hole. A
target with a hole takes the farthest corner of its whole box instead, which
bounds every vertex of every ring. A vertex witness, the distance to one
vertex `V` taken with every operation directed upward plus the guard, is at
least `|q-V| + 128uM`, which bounds
the evaluated distance to `V`'s ring by the same argument with `V` in place
of the strip. A part is measured to one of its rings, so the largest over
its rings of each ring's smallest vertex bound bounds the part, and with it
the target. VERTICES UPPER walks search up to 256 vertices and edge blocks,
steered by the prepared part, superblock and edge-block bounds, whenever the
strip or corner bound is loose against the box gap, and keep the smallest
part bound; a part with a ring the search did not reach bounds nothing. A query inside the target's box whose coverage cell is
certified Interior has `e = 0` (`contracts/proximity-index-proof.md`,
"Coverage certificates"), so its witness is zero.

**UPPER, seeded.** Distinct witness membership gives the order statistic
relation `d_i <= sort(e)_i <= sort(W)_i` for the evaluated witness distances
`e` and witness bounds `W`. RN and RU addition are monotone, so the ascending
`__dadd_ru` sum of `sort(W)` dominates PostgreSQL's ascending RN sum. AVG
divides with `__ddiv_ru` by the exactly representable integer `k`. MIN is
`sort(W)_1` and MAX is `sort(W)_k`. For AVG, a finite output also proves that
PostgreSQL's `float8_accum` Sxx transition cannot overflow. At occurrence
`i`, the directed-up recurrence tracks `U_i=RU(U_(i-1)+W_i)`,
`P_i=RU(W_i*i)`, `M_i=max(P_i,U_i)`, `Q_i=RU(M_i*M_i)`,
`R_i=RU(Q_i/(i*(i-1)))` and `V_i=RU(V_(i-1)+R_i)`. When every witness is at
most `2^500`, the recurrence provably stays finite, so only the sum is
evaluated.

**UPPER, tree walk.** The witnesses are not sorted by bound, so the fold does
not depend on order. The k smallest exact distances sum to at most the exact
distances of any k distinct targets, and so to at most `S = RU-sum(W)`. A
sequential RN sum of `k` nonnegative terms is at most their exact sum times
`(1+2^-53)^(k-1) <= 1+(k-1)*2^-52`, whatever the order. So
`RU(S*RU(1+(k-1)*2^-52))` dominates the SUM, and its `__ddiv_ru` by `k`
dominates the AVG. The k-th smallest exact distance is at most the largest
witness, which bounds MAX. The smallest witness bounds MIN. AVG additionally
requires `RU(max(W)*k) <= 2^505`. Every exact output is then at most
`max(W)`, so `N*x` and `Sx` stay near `2^505` and `Sxx` below `2^1012`.

**LOWER.** The lower distances `L_1 <= ... <= L_k` are the k smallest over all
eligible targets, and each is at most its target's exact distance, so
`L_i <= d_i` rank by rank, and the `__dadd_rd` sum `S_L` is at most the exact
sum of the `d_i`. A sequential RN sum of `k` nonnegative terms, in any order,
is at least their exact sum times `(1-2^-53)^(k-1) >= 1-(k-1)*2^-53`, because
each addition loses at most one relative rounding and sums in the subnormal
range are exact. So `RD(S_L*RD(1-(k-1)*2^-53))` is a lower bound on the SUM
whatever order the consumer adds the exact outputs in, and its `__ddiv_rd` by
`k` is a lower bound on the AVG. MIN is `L_1` and MAX is `L_k`. An admitted LOWER
query and every admitted target lie inside the FP32 range, so every exact
distance is below `2^130`. For `k <= INT32_MAX`, no `float8_accum`
intermediate can overflow.

CUDA compilation requires `--ftz=false`, precise division and square root,
and disabled FMA contraction.

## Consumer rules

A proved scalar may suppress exact work only when the final group is proved
to contain exactly one contributing query row and exactly `k` occurrences,
or when the consumer combines its rows' scalars by a separate groupwise
proof that covers the group's own rounding. Combining per-query certificate
scalars as if they were group values is unsound.

One such proof (`backends/cudf/src/point_region_knn_groups.cu`): a
group of `n` rows, each proved with exactly `k` occurrences, has `m = n*k`
occurrences. Every UPPER AVG is at least its row's real mean output and every
LOWER AVG at most it, so the group's real mean lies between the smallest
LOWER and the largest UPPER of its rows. The group's float8 AVG, summed in
any order and divided once, is within a relative `(m+1)*2^-53` of that real
mean, so the largest UPPER widened by `(2m+4)*2^-53` relative (directed
outward) bounds it from above, and the smallest LOWER narrowed by the same
amount from below. A MAX is one of its rows' maxima and a MIN one of their
minima, so the largest (smallest) of their UPPER or LOWER certificates bounds
them without widening; any row's LOWER MAX or UPPER MIN bounds the group's,
so an unproved row does not unprove those two.

The same consumer also bounds a wide AVG group by the mean of its rows'
certificates. With every row proved with exactly `k` occurrences, the
group's real mean `mu` is the mean of its rows' real means `mu_r`, and
`U_r >= mu_r >= L_r` row by row, so `(1/n) * sum_r U_r >= mu >=
(1/n) * sum_r L_r`. A sum of `__dadd_ru` additions is at least the exact sum
in any association and for any signs: each addition is at least the exact
sum of its operands, and addition is monotone. `__ddiv_ru` by `n` keeps the
quotient at or above the exact mean. The consumer ranks negated LOWER
certificates, so it folds `-L_r` the same way and obtains at least `-mu`.
An unproved row makes the directed sum infinite, or NaN for opposite
infinities, which the consumer discards; either way a partially proved group
keeps its row-extremum bound, which that row already leaves unproved. The
consumer keeps the tighter of the two bounds `B`, then widens it by
`w = (2m+4)*2^-53` relative as above. For an UPPER, `B >= mu >= 0` gives
`B*(1+w) >= mu*(1+(m+1)*2^-53)`, which is at least the float8 AVG. For a
LOWER `L = -B <= mu`, `L*(1-w) <= mu*(1-(m+1)*2^-53)`, which is at most the
float8 AVG.

The seeded UPPER SUM and AVG dominate the RN sum of the exact outputs added
in ascending distance order, the order the exact nearest cursor emits them.
A consumer that sums those outputs in any other order (a tree reduction, or a
dataframe mean over unordered rows) must not prune with a seeded UPPER SUM or
AVG. The tree-walk UPPER and every LOWER are order-free.

Pruning is valid only for `UPPER < finite_threshold` or
`LOWER > finite_threshold`. Equality, a NaN threshold, an unproved row,
duplicate groups, or unexpected cardinality remain exact candidates. An
unproved certificate must never take part in ranking or pruning.

## Execution and lifetime

Output pages use a bounded workspace and `cub::DeviceReduce` for
finite/fallback telemetry without per-row atomics. `cugeo_geometry_cuda_stats.kernel_launches`
counts the direct seed and emit launches, and the reduction is reported
through `primitive_calls` and `primitive_scratch_bytes`. Grid-cell and seed
telemetry is nonzero only for the UPPER requests that retain seeds: `k <= 32`,
and `k <= 4096` without TIGHT.
A selected cursor adds a validation launch and reports the copied rows as
`d2d_bytes`; each ordered tree-walk batch adds two ordering launches.

For WKB Point queries, creation borrows immutable source row states instead
of retaining a normalized query domain. `next` normalizes at most `point_tile`
query rows per step through the shared operand owner, preserving original
query IDs, selected-row order, NULL and EMPTY states. Only the current
normalized window is retained, and its work retires before replacement.
Normalized inputs use their existing views. Normalization coordinates and
scratch depend on the window size; original input storage, copied selections,
the prepared index and certificate pages have separate charges. Each window
completes its metadata read and stream retirement. A certificate page may span
several windows but retains one finite-count reduction and read for the whole
page. Normalization also contributes primitive calls and transfer counters.

Creation counts the eligible targets once. When `k` exceeds that count, no
query can have `k` outputs, so every page is written unproved without running
either certificate path. The tree walk runs `ceil(k/32)` passes per query, so
a page is split into launches of at most `2^20` query-passes. At most two
are in flight, and the host checks for cancellation between them.

Capacity rejection allocating the page or loading its first WKB window before
certificate work starts is retryable at the same logical position. Failure or
accepted cancellation after that work starts is terminal and publishes no
partial page. The cursor drains submitted work and supports cumulative
telemetry, immutable host export, and typed device leases. Result pages outlive
their cursor.
