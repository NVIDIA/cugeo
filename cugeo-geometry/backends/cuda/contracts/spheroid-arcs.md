<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Internal ellipsoidal arc minimum

For a Point south of a bowed great-circle edge, the ellipsoidal nearest
location need not be the spherical nearest location. The private device
primitive `src/geometry/spheroid_arc.cuh` minimizes WGS84 surface geodesic
distance over both represented arcs. Edges remain spherical minor arcs in
geodetic longitude/latitude; they are not ellipsoidal geodesic edges.
For example, Point `(12.25,38.75)` against
`(-3.5,28.25),(40.125,47.75)` has an independently computed interior
minimum near `17260.78014226` meters at fractional position `0.4319813672`.
The spherical nearest position, `0.4319964428`, gives about
`17260.90308841` meters under the ellipsoidal metric. These frozen external
numerical values illustrate the metric; they do not prove the global search.

## Interface

Inputs follow [spherical-arcs.md](spherical-arcs.md): exact binary64 degree
angles, normalized finite coordinates, closed unique minor arcs, repeated
endpoints as Points. The internal `minimum` interface accepts the existing
spherical topology result as a proof and optional feasible seed. Its caller
must supply that result for these same operands. The convenience Point/arc
and arc/arc functions obtain it from the spherical authority. The default
metric also accepts the shared exact equatorial-axis witness and
nested-meridian certificate when spherical construction is unresolved. NULL, EMPTY, CRS, whole-shape
reduction, polygon containment and public admission belong to callers.

An intersection proof returns exact positive zero. An attained axis witness
or a nested-meridian certificate can resolve `unresolved` construction to
disjoint topology. All remaining
topology states are preserved; a computed small distance never establishes
intersection. For disjoint inputs the result carries a lower
and upper bound in meters and a numerical state. `complete` means their
width is at most `32e-6` meter. `precision` carries an enclosure that has
not met that target. It is not a solver exhaustion or a usable scalar
answer. Callers must retain that uncertainty. Bounds, rather than a chosen
location or rounded zero, are the interface to global shape reduction.
Operand exchange and either endpoint reversal have the same real minimum;
each traversal encloses it independently within the stated target.

## Arithmetic and inverse bounds

The search uses the SDK floating-point flags. Directed binary64 operations
and the spherical authority's Taylor enclosures bound frame construction,
normalization, fractional parameter scale, trigonometry and sample location
error. `atan2` and rounded trigonometry supply estimates only: their angles
are enclosed by evaluating directed sine/cosine and bounding the residual
unit-vector chord. No CUDA libm ULP observation is used as a proof.

Directed Gauss-map evaluation bounds each sample's ambient chord. If the
mapped spherical connection has length at most `1/k`, for
`k=1.7e-7 / meter`, its curvature bound gives
`chord >= 2 sin(k*length/2)/k`. The upper distance
`chord_upper + k²*chord_upper³` conservatively bounds the inverse-sine
remainder over that range. A unit-normal chord below 1 bounds the connection
angle by twice that chord; multiplying by S bounds its length before applying
the curvature test. Otherwise `pi*S` bounds the upper distance. Every surface
path is at least its ambient chord. This branch needs no Point inverse
assumption. Distance uses it when the chord upper bound is at most 64 meters;
the radius comparison also uses it whenever it already proves a sample
above the radius or supplies a feasible upper bound within the radius.

Other WGS84 ellipsoid samples use the directed Point inverse enclosure.
The shape solver adds directed location displacement to projected arc
samples. The meridian lower bound uses the certified Point inverse directly
at the bounding latitudes. The private spherical Distance mode uses a
1-micrometer allowance around the spherical Point estimate and records that
assumption. Excess uncertainty returns `precision` with an enclosure.

## Radius comparison

The private `within` interface compares the actual minimum with a finite,
nonnegative radius in meters. `Within::within` requires a certified feasible
upper bound `<= radius`; `Within::outside` requires a global certificate that
every distance exceeds the radius. This can be an absolute lower bound
`> radius` or a strict residual certificate at that radius. Equality of the
rounded absolute lower bound with the radius alone cannot establish false.
There is no radius epsilon. Every other numerical outcome is `Within::refine`,
which callers must keep distinct from a Boolean answer. Proven topology zero
is sufficient at radius zero. A positive distance, however small, does not
change a disjoint topology proof.

A strict certificate can exclude a radius equal to the rounded lower bound.
If the corner distances have residuals `d - r >= e > 0` and `e*(2*r+e)`
rounded down exceeds the upward-rounded semiconcavity penalty, every
distance in the cell exceeds `r`. The comparisons never round `r+e`
before taking the sign. The search retains the excluded radius only after
every cell has passed a strict test. Union reduction takes the smaller of
the two certified strict limits. An absolute lower bound also excludes
every binary64 radius below it. All bounds are still in meters.

When the default spheroidal comparison reaches numerical refinement,
the same walker can construct high-precision
[arc positions](spheroid-arc-precision.md) and evaluate the metric in a
[double-double Point enclosure](point-geography.md). The Point sample
subtracts the exact radius before rounding the residual to an interval.
Absolute enclosures continue to handle cells away from the threshold.

The optional exact-parameter residual evaluator has signature
`(x, y, radius) -> detail::Bound`. The binary64 fractions `x,y` denote exact
positions on the two supplied frames in `[0,1]`; the radius and returned
`distance - radius` interval are in meters. The evaluator bounds the same
mathematical metric as the absolute samples, before rounding an absolute
distance. A nonfinite bound reports unavailable refinement and leaves the
absolute enclosure in use. Disjoint finite absolute and residual enclosures
at one parameter pair invalidate the atom: it returns `Numerical::precision`,
`[0,+infinity]`, no strict certificate and `Within::refine`. Other corners
cannot resolve that contradiction. A certified within from another atom can
still determine the union.

`Guard::radius` identifies a nonfinite or negative radius;
`Guard::precision_target` identifies an invalid requested Point error.
These guards leave language-level radius policy to the caller and remain
separate from unavailable topology and numerical refine. `classify` consumes
bounds from this component at the supplied radius; `reduce` combines atomic
minima at that same radius by taking the minima of their bounds. A certified
within absorbs numerical refine, whereas outside requires every atom to
exclude the radius strictly. Guard priority is precision target then radius;
unavailable topology priority is invalid, antipodal, unresolved. These
categories survive reduction. A value-initialized `Comparison{}` represents an
empty union: outside with `[+infinity,+infinity]` bounds and no samples. It is
the reduction identity for EMPTY or inactive atoms. Operand order does not
change these rules.

Both paths share one traversal and one sample evaluator. A supplied evaluator
has signature `(LonLat, LonLat, requested_error) -> detail::Sample`. It must
bound the mathematical Point metric in the chosen mode for normalized
coordinates, with finite ordered nonnegative bounds. The requested error is
an accuracy target, not a returned-width promise. `inverse_assumption=true`
marks conditional evidence: the predicate discards that sample's inverse
bounds and uses its unconditional geometric bounds. The default predicate uses certified Point
bounds in ellipsoid mode and geometric bounds in sphere mode. A malformed inverse interval fails closed to
`[0,infinity]` and refine, including in the latitude lower bound.

Requesting tighter Point bounds and subdividing the represented
arc are separate refinements, both performed on CUDA. Exact same-longitude
and equatorial frames interpolate longitude/latitude with directed operations
in fractional parameter; their error is the residual of that interpolation.
Generic frames retain directed normal/angle intervals and bound coordinate
error by `2*S` times the residual normal chord. Endpoints have zero location
displacement because their supplied coordinates are exact inputs. When
spherical topology scales a near-underflow normal, the frame uses the scaled
direction and undoes the scale with directed arithmetic to enclose the sine
of the original angular extent. Spherical topology and frame construction
remain the authorities for those quantities.

## Exact axis reductions

A Point can attain the latitude-difference lower bound on an equatorial
arc at its own longitude. If that longitude lies outside the minor arc,
an endpoint has the smallest minor longitude separation. For fixed
latitudes the WGS84 metric is monotone in that separation: contracting
the unwrapped longitude along a feasible path leaves the latitude term
unchanged and decreases the longitude term in its length. At a pole the
longitude term vanishes.

On a same-hemisphere minor arc the signed height toward its pole is
concave, since the height satisfies `z'' = -z` along unit angular
parameter. An endpoint therefore has the minimum absolute latitude. For
a Point on the equator side of that latitude, the meridian reaches its
lower bound when the closest endpoint shares the Point's longitude. If
that endpoint's longitude is on the opposing equatorial arc, the
meridian projection attains the global lower bound. Exact binary64 arc
membership and the shared Point radius comparator decide these cases,
including adjacent radii. On a common meridian, the latitude intervals
identify the same projection or an endpoint pair.

For a strictly same-side arc against a unique equatorial minor arc, the
shared axis authority supplies the endpoint whose meridional projection
attains the minimum. Both metrics enclose that meridian in scaled degree
arithmetic before converting to binary64 meters. A positive meter distance
therefore survives even when its radian angle underflows. Radius decisions
use the scale-aware Point comparator, including at adjacent radii; the
published Distance does not decide a predicate. A missing attained witness
retains the ordinary topology and numerical uncertainty.

The nested-meridian certificate takes two arcs that each lie on one
meridian, with meridians `0 < delta <= 2^-26` degrees apart, no latitude
at a pole and one latitude interval inside the other. Distinct meridians
meet only at the poles, so the arcs are disjoint. Let L be the inner arc's
largest absolute latitude, N the prime-vertical radius (R on the sphere)
and `K=N*cos(L)`. The parallel at L joins the arcs, so the minimum is at
most `K*delta`, with delta in radians. A path's length is the integral of
`sqrt(M²*phi'² + K(phi)²*lambda'²)`, at least
`sqrt((m*Phi)² + (k*Lambda)²)` by Minkowski's inequality, where Phi and
Lambda are its latitude and longitude variations and m and k bound M and
K along it from below. Lambda is at least delta. A path from the inner
arc that reaches h radians beyond L has Phi at least h and k at least
`max(0,K-C*h)`. `C=6400000` meters/radian bounds `|dK/dphi| = M*|sin(phi)|`,
since M is at most `a/sqrt(1-e²)` on WGS84 and R on the sphere; `6335000`
bounds M below, since M is at least `a*(1-e²)` on WGS84 and R on the
sphere. A path over a pole has `h >= pi/2-L >= K/C` and costs at least
`M*h`. Minimizing over h leaves at least
`K*delta/sqrt(1+(C*delta/M)²) > K*delta*(1-2^-64)`. Both bounds are Ball
expressions in `delta*2^e` with `e=-ilogb(delta)`, converted outward to
binary64 meters: a gap whose radians underflow keeps a positive Distance,
and a gap below the smallest binary64 meter value gets lower bound zero.
Radius decisions compare the radius scaled by `2^e` with those Balls,
including at zero and adjacent radii. Other meridian pairs, such as
staggered intervals, wider gaps and arcs reaching a pole, keep the
ordinary topology and numerical uncertainty.

## Global bound

Let `A=diag(a²,a²,b²)`. The inverse Gauss map is
`F(u)=Au/sqrt(u dot Au)`. On a unit-speed great circle its speed is below
`S=6400000` meters/radian and its covariant acceleration is below
`C=70000` meters/radian². The latter follows by differentiating F twice:
for `h=sqrt(u dot Au)`, `Delta=a²-b²`,
`|P A u|<=Delta/2`, `|P A u'|<=a²`,
`|h'|<=Delta/(2b)`, and
`|h''|<=Delta/b+Delta²/(4b³)`.
The product rule bounds the tangent component of F'' by
`Delta/(2b)+a²*Delta/b³+Delta²/(2b³)+3*Delta³/(8b⁵) < 70000`.
Principal curvature radii lie between `b²/a` and `a²/b`, and the metric
diameter is below `pi*S`.
The mapped curve's physical curvature is at most
`1/(b²/a)+C/(b²/a)² < 1.7e-7 / meter`, as used by the short chord bound.

For a Point opposite an endpoint of a short arc, triangle inequality bounds
the minimum below the endpoint distance by at most `S` times the arc's angular
length. The spherical hemisphere certificate supplies disjoint topology and
a feasible endpoint witness; the continuous solver retains its own metric
bounds and exact radius residual comparisons. Endpoint spherical optimality
does not imply ellipsoidal optimality.

Fix one endpoint and choose a minimizing geodesic. Parallel transport the
moving endpoint velocity along it with a linear ramp. Its variation energy
is an upper support for squared distance. Positive Gaussian curvature makes
the curvature term nonpositive, so the second variation is at most
`M=2*(S²+pi*S*C)`, including at cut points by upper supports.
Squared distance is separately semiconcave. On a rectangle with angular
widths x,y, its minimum is at least the least lower squared corner value
minus `(M/8)*(x²+y²)`. The code uses `1.061e13 > M/8`.
A second lower bound subtracts `S*(x+y)/2` from the least lower corner
distance. The larger bound is valid. A feasible sampled upper bound U
permits pruning only when the cell lower bound is at least `U-target`.

Latitude extrema give a meridian lower bound. For any ambient unit axis v,
`v dot F(u)` along a frame has form
`a*(m0*cos(t)+m1*sin(t))/sqrt(z dot H z)`.
Its extrema are endpoints and directions `+/- inverse(H)*m`.
Directed coefficient and phase intervals enclose those candidates. The gap
between the two projection intervals bounds the ambient chord.
For intrinsic distance d<=U, the surface normal changes by at most
`U/6335000`. If J bounds the minimum absolute normal projection from either
operand, the maximum tangential gradient of this projection along the
geodesic is at most `sqrt(1-max(0,J-U/6335000)^2)`.
Divide the projected gap by that upper gradient, and cap by U. The cap also
makes the bound valid for d>U. Any approximate axis is normalized outward;
its certified norm upper bound divides its projected gap.

## Whole-row candidate pruning

The shared geography row reducer obtains a feasible row upper bound U
during its topology traversal. For each endpoint pair, a meridian followed
by a parallel supplies a surface path of length at most
`S*pi/180 * (abs(delta_latitude) + minor_delta_longitude)`, where
`S=6400000` meters/radian bounds both WGS84 principal metric radii.
The minimum of these outward-rounded path bounds is U. Endpoints belong
to the represented closed edges, so the row minimum is at most U.

In geodetic latitude/longitude the ellipsoid metric is
`M²*dphi² + N²*cos(phi)²*dlambda²`. Both M and N exceed
`m=6335000` meters/radian, since their global minimum is `b²/a > m`.
Every ellipsoid path therefore has length at least m times the unit-sphere
distance between its endpoints. Taking the minimum over both represented
arcs preserves this lower bound, including when their nearest locations
differ between metrics.

Let R be the exact radius of the shared spherical comparator. Before
minimizing a disjoint edge pair, the reducer compares its spherical minimum
with `U*R_upper/m`, rounded upward. A certified strict outside result proves
that its ellipsoid minimum exceeds U; the candidate contributes lower bound
U and needs no numeric minimization. Equality and inconclusive comparisons
retain the candidate. All other candidates use the continuous solver above.
The row still visits every demanded edge for invalid and antipodal guards,
and retains containment and unresolved topology. This pruning changes
neither the represented point sets nor the row's distance enclosure target.

## Traversal and storage

Fractions are dyadic numbers in [0,1]. Splits bisect the largest remaining
angular width. Per-cell samples cache corner intervals. Bit words record the
split axes; interval endpoints encode which sibling remains. Every created
interval has exact width `2^-level`. A productive binary64 midpoint implies
its scaled endpoint index has at most 53 significant bits, including intervals
near zero. Backtracking reconstructs the parent or sibling by exact addition
of that power-of-two width. Returning to a sibling reevaluates its corners,
so storage does not grow with the number of evaluated cells. There is no
sample-count cutoff.

Distance retains 44 splits per nonconstant side: its Lipschitz geometric
slack is below 1.15 micrometers. The interval and inverse-error budget is
checked separately; if it prevents convergence, the primitive returns
`precision` with bounds. Its two bit words follow from the angular range and
32 micrometer target, not a fixed iteration budget.

Radius comparison has no 44-level limit. It has 34 bit words, enough for
both parameters' full binary64 subdivision range: each productive split
halves an exact dyadic interval, whose positive width is at least `2^-1074`.
At most 1074 productive levels per parameter need recording. A missing
representable midpoint returns refine. It also returns refine when the
cell's full Lipschitz variation is below the largest interval width among
corners whose lower bounds are `<= radius`. A corner already certified above
the radius contributes no numerical uncertainty to this stopping test:
that rule declines to claim precision lost in Point or frame evaluation,
without asserting that all possible stronger methods have failed. A caller
may rerun with tighter certified Point arithmetic; a generic frame whose
location enclosure dominates may require a stronger frame representation.
Neither outcome silently decides a close radius. Exactly repeated endpoints
use zero angular width; exact supplied endpoints bypass constructed locations.

Frozen analytical and external numerical fixtures exercise this private
interface. Native engine captures do not supply its implementation. This
contract grants no public geography capability or cross-architecture
qualification.
