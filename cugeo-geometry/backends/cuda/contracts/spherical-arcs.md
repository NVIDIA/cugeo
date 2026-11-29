<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spherical arc primitives

`src/geometry/spherical_arc.cuh` computes a Point-to-arc or arc-to-arc
minimum on the unit sphere. For example, the closest locations between
`POINT(0 10)` and the minor arc from `(-20,0)` to `(20,0)` are `(0,10)`
and `(0,0)`. The result carries their angular separation in radians and both
locations in longitude/latitude degrees. Multiplying the angle by a sphere's
radius gives distance in that radius's units.

The shared SDK [WGS84 pair operation](distance-pairs.md#wgs84-geography)
uses these primitives for topology and boundary distance. The spherical
radius comparator shares the same geometry. The continuous ellipsoidal
metric uses the represented arcs and the certified bounds in
[spheroid-arcs.md](spheroid-arcs.md).

## SDK Point/LineString Distance

Each consecutive vertex pair contributes a closed minor arc, with a
repeated vertex contributing a Point. The installed
`line_geography_distance` capability identifies the LineString witness.
The whole-shape operation preserves row-map order, duplicates and scalar
broadcast. The frozen `tests/geometry/fixtures/geography-lines/` corpus
retains native observations in both modes and both operand orders.

## Inputs and results

Inputs are finite binary64 longitude/latitude degrees in `[-180,180]` and
`[-90,90]`, interpreted as exact real angles. Each arc is closed and follows
the shorter great-circle path. Repeated endpoints represent a Point.
Equivalent dateline longitudes and pole longitudes identify the same location.

| State | Meaning |
| --- | --- |
| `disjoint` | Proven disjoint point sets; approximate spherical minimum and ordered closest locations |
| `intersects` | Proven intersection; exact positive zero; locations are NaN |
| `unresolved` | Arithmetic cannot settle uniqueness, topology or a usable construction; metric and locations are NaN |
| `antipodal` | Exactly antipodal endpoints do not specify a unique minor arc; metric and locations are NaN |
| `invalid` | A nonfinite or out-of-range input; metric and locations are NaN |

Unavailable topology ranks `invalid`, then `antipodal`, then `unresolved`. A
pair reports the highest state of its two arcs, whatever the operand and
endpoint order.

The left location belongs to the first operand, including when the second
operand supplies the minimizing endpoint. Endpoint witnesses canonicalize
longitude `180` to `-180` and pole longitude to zero; other ordinates are
copied exactly. Constructed projections are approximate. Intersections publish
no constructed location: nearly parallel plane intersections can amplify
coordinate error without changing their certified topology zero.
Equal computed candidates retain the first visited candidate: first left
endpoint, second left endpoint, first right endpoint, second right endpoint.
The primitive allocates no memory, synchronizes no streams, and takes constant
work and storage per pair. It requires the SDK floating-point compiler flags.

## Topology and numerical scope

For endpoint vectors `a,b`, the supporting plane has normal `a cross b`.
Two noncoincident supporting planes intersect in the directions
`+(a cross b) cross (c cross d)` and its negative. Membership in a closed
minor arc uses the two oriented half-spaces at its endpoints. A positive
disjoint minimum is among the four endpoint-to-arc minima. Each such minimum
is an endpoint or the normalized orthogonal projection onto the plane.
The normal uses angle sums and differences to avoid cancellation in short and
almost antipodal arcs. Certified endpoint side signs establish a proper
crossing when both arcs strictly straddle the other's plane and their starting
side signs are opposite. Equal starting signs select different antipodes.
An equatorial arc's oriented normal is `(0,0,sin(delta))`, so the sign of a
binary64 latitude is an exact side of its plane even where that latitude's
radians underflow. Undecided signs are retried with the enclosed
angle-difference normals and then, when every latitude is below one degree,
with positions whose z component is scaled by a power of two `S` before the
degree-to-radian product. `diag(1,1,S)` multiplies every triple product by
`S>0`, preserving the straddle signs and the selected antipode. For example,
`(-10,-h),(10,h)` and `(-10,h),(10,-h)` with `h=2^-1074` degrees meet at
`(0,0)`. Signs still undecided fall back to enclosed plane-intersection
membership.

A Point `p` is disjoint from a unique minor arc when directed endpoint
bounds prove `p dot a < 0` and `p dot b < 0`. Each interior point is a
positive sine-weighted combination of its endpoints, so the entire arc lies
in the opposite open hemisphere. Along unit angular parameter its dot
product `f` with `p` satisfies `f'' = -f > 0`. Its maximum occurs at an
endpoint, which therefore minimizes spherical distance. The primitive keeps
the closest endpoint and omits the constructed plane foot under this
certificate. Approximate dot products only gate the optional certificate;
directed bounds establish it.

Directed binary64 interval arithmetic encloses the spherical coordinates and
all topology signs. Degree quadrant reduction retains exact high/low angle
words. Sine and cosine
Taylor sums through degrees 31 and 30 use sine remainder `|x|*2^-117` and
cosine remainder `2^-117`, for reduced arguments `|x|<1`.
Directed operations enclose rounding; the remainder bounds enclose truncation.
Neither is a geometry tolerance.
Angle-sum normal enclosures avoid subtracting almost equal Cartesian products.
Adjacent binary64 bounds for pi enclose the radians-per-degree product;
an unrepresentable half-angle retains an unresolved normal enclosure.
Exact same or opposite meridian longitudes permit positive scaling to a
normal from longitude alone. The sign of the latitude difference or sum
selects its orientation without converting that possibly subnormal angle
to radians.
When the ordinary normal's largest component is subnormal, the arc reuses
the scaled threshold normal. It scales the small angular differences before
trigonometry and rotates the enclosed result into the global longitude frame. A
finite interval that excludes the zero vector proves uniqueness. The
positive scale preserves the oriented half-spaces and the orthogonal foot.
Exact coordinate identities also establish endpoint, equatorial and same
meridian membership, polar branches and symmetric equatorial midpoints.
An inconclusive sign produces `unresolved`.

The frozen device comparison uses a `1e-6` meter absolute limit against
native spherical distances and checks witness ownership and separation.
It separately grades short crossings and near-incidence guards with an
independent 120-digit model of exact binary64 input angles. Short crossings
must resolve; ULP perturbations may remain unresolved but may not contradict
the model. Raw native values remain captured, including rounded zeros.
This sampled acceptance limit is not a global construction error proof.
Ill-conditioned near-antipodal constructions and general coplanar arcs can
remain unresolved; a caller must handle that state before using the metric.
No distance epsilon turns a disjoint result into an intersection.

## Reference defects

The native outputs in `tests/geometry/fixtures/geography-arcs/rows.jsonl`
retain zero distances for the equatorial arc `(-20,0),(20,0)` against
`(-10,h),(10,h)` with `h=1e-8` and `h=1e-11` degrees. Both arcs are disjoint.
The second arc bows north from its positive-latitude endpoints, and the first
arc contains their longitudes. Their exact angular separation is therefore
`h*pi/180`. The fixture marks these as reference defects and grades their
positive distances against this analytic model, preserving the raw native
answers. It assigns no public Distance or predicate threshold policy.

For `POINT(-32 -30)` against `LINESTRING(21 37,-158.999999 -37.000001)`,
the native answer also differs from the spherical definition beyond the
comparison limit. The fixture uses an independent 110-digit Decimal model
on exact binary64 input angles. It forms the great-circle plane in Cartesian
coordinates, verifies that the orthogonal projection lies inside the minor
arc, and computes its angular separation from the Point. The model evaluates
trigonometry from Taylor definitions; it shares no device implementation.
This reference defect retains its raw native answer as well.

For `POINT(90 10)` against the arc from `(21,37)` to
`(-158.99999999999997,-37)`, the native distance is zero. The endpoints
are one longitude ULP short of antipodal. The independent model proves the
orthogonal projection outside the minor arc and `(21,37)` its nearest
endpoint, with positive separation. Both frozen corpora retain the zero
native output and the independently justified endpoint expectation.

For `POINT(90 10)` against `(13,1e-320),(-167,2e-320)`, the opposite
longitudes and positive latitude sum define the northern minor meridian.
Its interior projection gives angle `asin(cos(10 degrees)*sin(77 degrees))`.
The native metric is zero; the fixture retains that value and the independent
120-digit meridian model. The normalized meridian plane supplies the
supporting direction even when the unscaled normal is subnormal.

For `(1e-320,37),(180,-37)`, the supporting normal before scaling is
subnormal. The scaled enclosed normal proves the direction. The fixture
retains the native zero and compares the independent limiting-plane model
within the meter comparison limit. A positive angular separation below
binary64's representable range remains unresolved.

`tools/geography_arc_fixture.py` in the geometry library renders the authored
inputs and SQL and checks or freezes externally captured data. Normal tests
read sealed data only; they start no database or native reference client.

## Comparing a sphere radius

For a normalized Point unit vector `p` and a nonzero oriented arc
normal `n = a × b`, the nearest point on the supporting plane is on
the arc when `(a × p) · n >= 0` and `(p × b) · n >= 0`. These signs
are unchanged if `p` is replaced by its orthogonal projection in the
plane. The distance to the plane in angular units is
`asin(abs(p · n) / |n|)`. The predicate compares squared sines for
radii below a quarter circumference and also checks both endpoints
with the Point predicate. The distance is inclusive at the radius.
If directed dot products put both endpoints in the opposite open hemisphere,
only the endpoint comparisons contribute: the same convexity proof excludes
an interior spherical minimum. An outside projection contribution never
discards a feasible endpoint or an exact topology intersection.

For two disjoint arcs on distinct great circles, take the intersection
line as the common first basis vector. Their dot product has the form
`cos(u) cos(v) + c sin(u) sin(v)`, where `|c| < 1`. At an interior
stationary point, both `sin(u) cos(v)` and `cos(u) sin(v)` vanish.
The point is a shared great-circle direction, its antipode, or a saddle.
A positive minimum therefore occurs in one of the four endpoint queries.
For coincident supporting circles, disjoint arcs also minimize at an endpoint.

The kernel retains a directed bound for each sign. It widens the two
tangent components by the same power of two near the equator and includes
the corresponding inverse scale in products. This preserves determinant
signs and comparisons through subnormal coordinate scales. An unresolved
bound requests refinement and carries no Boolean.

The private entries `compare_point` and `compare_arcs` live in
`src/geometry/spherical_arc_threshold.cuh`. They take finite normalized
longitude and latitude in degrees, closed minor arcs and a finite
nonnegative radius in meters. A repeated location gives a Point, including
equivalent antimeridian longitudes and aliases at a pole. The caller owns
NULL, EMPTY, family and CRS checks, invalid or antipodal arcs and exceptional
radii. The `refine` result requires a stronger comparison from the owner.
It carries no Boolean. Both entries use O(1) local work and storage.

Frozen native observations preserve reference defects separately from
adjacent-radius differences. Native DWithin can report true at zero radius
for a Point at longitude 2⁻⁵⁰ degrees and latitude zero against the minor meridian through longitude zero, where
the distance is positive. Native Distance can also miss the spherical
minimum on almost antipodal arcs. For `POINT(0 70)` and the arc from
`(0,10)` to `(179.99999999999997,-9.999999999970896)`, the mathematical
distance is about 5,306.280286437 m and the native result is about
6,060.469407210 m. With the second latitude exactly -10, native DWithin
reports `XX000` for an arc that still has distinct, nonantipodal endpoints.
