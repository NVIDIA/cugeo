<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Proximity pruning policies

This policy is an optional, provider-private index strategy. It does not reject a
geometry or radius. It retains the unpruned M7 helper whenever the proof's
metadata or point condition is unknown. Prepared DWithin selects it only after
lazy construction and budget admission; all unproven inputs retain the original
numerical traversal. Accepted BVH leaves still use the original M7 evaluator.

The metadata byte is a bitwise AND of two private policies. The fixed-lattice
bit supplies the exact arithmetic proof below. The finite-bounds bit supplies a
general expanded-bbox candidate policy with an explicit ULP error allowance. A node
can retain either or both; a false bit means descend, never reject.

## Exact input condition

Every original region XY coordinate below a node and the queried point's XY
must be an integer multiple of `q = 1/32`, with magnitude at most `2^19`.
Finite bound comparison precedes the truncation comparison; signed zero passes.
Z/M payload and axes do not participate. The immutable prepared identity retains
the original geometry, row mapping, profile and this policy's parameters.

Each row's proof flag is an AND over every original vertex; empty/null rows have
no terminal candidate and can have a vacuously true flag. Each BVH node is the AND
of its descendant flags, with padding leaves vacuously true. False means descend
or use the baseline, never assume the geometry fails. Flags become usable only
after construction completes on the owning stream. Changing geometry or index
parameters requires reconstruction; point changes recheck the new point locally.
Group-key changes do not change the geometric proof but retain normal identity
and group-code invalidation rules. No public caller supplies trusted proof bits.

## Exact determinant, dot product and squared length

Write every coordinate as `q I`, where integer `|I| <= 2^24`. A coordinate
difference is `q D` with integer `|D| <= 2^25`. Every product of two differences
is `q^2 P`, `|P| <= 2^50`. The sum or difference of two signed products is
`q^2 S`, `|S| <= 2^51`. This last bound explicitly includes two opposite-sign
products, and squared lengths at opposite corners of the admitted square.
Integers of magnitude at most `2^51` fit in binary64's 53-bit significand
(the interval includes a 52-digit power of two). Multiplication by powers of two
does not change the significant-bit requirement. None of these intermediates
is subnormal or overflows. Thus rounded differences, products and two-term
sums/differences of lattice coordinates are exact.

Membership is decided exactly for every finite input (`distance-pairs.md`).
For a point outside a ring's bounding rectangle, membership is outside: no
actual segment contains that point, and winding is zero. For a point outside the whole feature rectangle, this applies to every
shell and hole, including multipart features and original directed rings.
No shell or hole can spuriously set the distance to zero.
This argument also applies to repeated vertices and empty components. Input
topology validity and ring closure remain the existing acquisition contract.

## Bound comparison and radius

Existing authoritative outward FP32 bounds contain the original vertices. In
this lattice envelope the vertices themselves are exactly FP32-representable;
any additional outward enlargement can only weaken the bound. An internal BVH
union continues to enclose all descendant segments and feature interiors. The
rectangle is convex, so every segment between two enclosed vertices is enclosed
too, and the exact Euclidean distance from the point to the rectangle is a
lower bound on the exact distance to every descendant feature.

`euclidean_gap` computes that distance from below. Each axis separation is
`max(0, xmin - px, px - xmax)` with directed-down binary64 subtraction, so it
never exceeds the exact axis separation. In this envelope both operands are
exact lattice doubles and the subtraction is exact. The squares, their sum and
the square root all round downward, and the larger of the two axis separations
is itself a lower bound on the Euclidean distance, so the returned value is
floored at the retired Chebyshev gap and is never larger than the exact
Euclidean gap. Squares of separations of at most `2^20` are exact here, and
their sum is at most `2^41`, so only the square root rounds. The policy rejects
when

```
radius < gap * lattice_shave
```

with the multiplication rounded downward.

Soundness: let `g` be the exact Euclidean gap and `u = 2^-53`. The computed
bound is at most `g * (1 - 8u)`. On the lattice the evaluator guarantees
`d̂ >= (1 - 3u) d` for every candidate (`distance-pairs.md`), and every
descendant's true distance `d` is at least `g`, so a nonzero `g` gives
`d̂ >= (1 - 3u) g > (1 - 8u) g`; `lattice_shave = 1 - 8u` covers it. A zero
gap yields a zero bound, and a zero bound never rejects because the policy has
already required `radius >= 0` and the comparison is strict.

Membership cannot produce a spurious zero: it is exact, so a point outside the
rectangle is outside every ring, no actual segment contains it, and the
winding is zero. This applies to every shell and
hole, including multipart features and original directed rings, to repeated
vertices and to empty components.

Only the strict comparison `radius < lower_bound` rejects a node. Equality
descends. The radius retains its original binary64 bits; zero, tiny
positive/subnormal values and nextafter thresholds receive no quantization.
Negative and NULL radius/geometry guards and CRS checks remain operation-owned
preflight, before any traversal. A valid NaN does not pass this comparison and
retains the baseline false result.

This proof concerns false-negative pruning only. It does not replace the M7
helper or make a geometry-validity claim. Measurement must include flag
construction, retained/scratch bytes, metadata readiness and cleanup, and report
both selected and fallback input domains.

## General finite expanded-bbox policy

Every original XY coordinate below a node and the queried point must be finite
and have magnitude no greater than `FLT_MAX`, the range represented by the
authoritative outward FP32 profile bounds. Non-finite or larger binary64 values
retain the original unpruned path. Radius guards remain unchanged: negative,
NULL, NaN and the `FLT_MAX` sentinel never produce a pruning rejection.

Let `gap` be the directed-down Euclidean point-to-rectangle distance described
above, `magnitude` the maximum of one, the point magnitude and the four stored
bound magnitudes, and `guard = 64 * DBL_EPSILON * magnitude` rounded upward.
The general policy rejects only when

```
radius < max(0, gap - guard)
```

with the subtraction rounded downward. Equality always descends. Large
translations automatically weaken or disable pruning rather than changing the
evaluator.

What the guard covers: every candidate is within `2^-48 E + 2^-511` of its
true value and is zero only for intersecting input (`distance-pairs.md`). Its
operands' coordinates lie within `M` in magnitude, so `E <= 2 sqrt(2) M` and
the bound is at most `90.6uM + 2^-511`. Every true distance below the node is
at least `gap`, so every candidate is at least `gap - 90.6uM - 2^-511`, which
exceeds `gap - guard` because `guard >= 128uM` and `M >= 1`. A rejected node
holds no candidate at or below the radius.

## Coverage certificates

`fragments/proximity_traversal.cuh` (`proximity_coverage_decision`,
`ProximityPruning::shell_outside`) lets the prepared per-row coverage grid of
`contracts/point-region-semantics.md` decide a DWithin refinement, or its
membership walk, without the edge walk. It is consulted only where it has
proven the walk's outcome; every other refinement walks exactly as before.

**Premises.** Prepared rows passed `validate_geometry`: finite coordinates,
monotone in-range offsets, and Polygon/MultiPolygon rings of at least four
coordinates, so the walk never reports a malformed ring for a row that has a
grid (grids exist only for such rows, with every vertex magnitude at most
`2^100`). A certified cell (Outside or Interior) is unmarked: by the marking
argument of that contract no edge of the row comes within `kCoverageMargin`
cells of the closed cell in exact `t = (q - envelope.min) * scale`, and,
since the topology classifier decides with the exact orientation sign, every
Point that looks the cell up has the certified topology location.

**Same windings.** Distance membership is exact, and the topology classifier
is exact for Points in unmarked cells, so their windings agree.

**Interior.** Topology Interior means some part has a shell with nonzero
winding and every hole with zero winding. The DWithin walk visits parts in
order; a part skip (`skip_parts`) never skips a part whose box holds the
Point, because the Euclidean gap is then zero and nothing is rejected. It
therefore either publishes a match earlier or reaches that part, whose
membership sets distance zero, and DWithin publishes `radius >= 0`. The
certificate requires `radius >= 0` (NaN fails), so it publishes a match
exactly when the walk would.

**Outside, hole-free part.** Topology Outside means no part has a member
shell with no member hole. For a part with one ring that shell's winding is
zero, and the walk would call `finish_membership(s, z, false)`, which sends
the shell to the metric. `shell_outside` does just that, one step earlier.

**Outside and clear.** With `M = max(1, |px|, |py|, |envelope bounds|)` and
`guard = 64 * DBL_EPSILON * M` rounded upward, let `d = radius + guard`
rounded upward. `geometry::coverage_clear` clips the square of half-side `d`
around the Point to the row envelope with outward directed rounding, maps
its extent to `t` with outward directed rounding, and requires every grid
cell of the covering index range to be certified (at most 64 cells; beyond
that the walk decides). Any point `q` of an edge with `|q - p|_inf <= d` lies
in a covered cell, which is unmarked, so no such point exists: every edge is
farther than `d` from the Point, every candidate exceeds
`d - 90.6uM - 2^-511 > radius`, and the Outside location puts the Point in no
shell. The certificate publishes no match. It requires `0 <= radius < FLT_MAX` (the
accumulator sentinel) and the Point's finite-bounds policy, as `rejects` does.

**Outside the part box.** `shell_outside` also holds when `rejects` proves
the part's outward box at radius zero under the row's finite-bounds policy.
Membership is exact, so the computed shell winding is the winding of a Point
outside the box, zero, and the walk would call `finish_membership(s, z,
false)` on the shell, which sends it to the metric and never visits the
part's holes. No hole-free condition is needed, and the metric that follows
is the unskipped one.

**Part superblocks.** `skip_parts` rejects a 32-part superblock, the exact
union of its parts' outward boxes, with `rejects`. Every directed operation in
`euclidean_gap` is monotone, a contained box has a gap at least the union's
and a magnitude, hence a guard, at most the union's, so a rejected union
rejects each of the row's parts inside it, and each such part is one that
`skip_part` would skip. Unlike `skip_part` it does not re-check ring extents,
which is why it runs only for validated Polygon and MultiPolygon rows.

**Exact distance (nearest cursor).** `device/point_region_nearest.cu` refines
a candidate with the exact-distance traversal and the same `ProximityPruning`.
Its radius is `min(best, kth)`, re-evaluated before every step, where `best`
is the target's running minimum and `kth` the retained k-th distance (`+inf`
until k targets are retained). Each skip removes only candidates strictly
above the radius at that step. Let `kth'` be the k-th distance when the
refinement ends; it is at most every earlier `kth`. A skipped candidate below
the published value was also below `best` at its step, so it exceeded that
step's `kth`, and hence `kth'`. So if the true distance is at most `kth'`,
nothing below the published value was skipped and it is exact; otherwise the
published value is at least the true one, both exceed `kth'`, and the
retention test drops the target either way. Equal distances are never
skipped, so the target tie-break is unchanged. Interior:
the exact walk never stops early, reaches the part whose membership sets
zero and publishes `+0`, so an Interior certificate publishes `+0` without
walking. The round radius is not a valid pruning radius, because a leaf
refined in one round is never refined again and needs its exact value above
that radius.

Evidence: `tests/sdk/proximity_size_classes.cpp` (stars with holes, a
30,000-edge star with a hole, a 900-island MultiPolygon) and
`tests/sdk/proximity_size_classes_stress.cpp` compare the reducer and the pair
cursor with the unindexed `cugeo_geometry_cuda_evaluate_dwithin_pairs` bag. Mutations that
turn the Interior certificate into no match, drop the guard, ignore the
hole-free condition, or skip one part past a superblock each fail them.

The fixed-lattice bit takes precedence when both bits are present, preserving
its stronger exact lower bound for zero, subnormal and nextafter radii. Both
policies are selected against the intersection of the node metadata with the
queried point's own policies. Tests compare the indexed cursor pair bag with
the explicit unpruned pair evaluator on non-lattice decimals, threshold
nextafters, nearly degenerate rectangles, large translations and out-of-profile
fallback points, and `tests/proximity/traversal_policy.cu` additionally asserts
over randomized geometry in eight coordinate regimes that a radius equal to the
unpruned evaluator's own answer never rejects, which is the exact rejection
threshold, and that every radius the bound does reject is one the unpruned
DWithin traversal reports FALSE for. This policy remains private to candidate
selection; it does not broaden geometry validity or numerical semantics.
