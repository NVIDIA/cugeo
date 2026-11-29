<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# WGS84 Point geography

This contract specifies Point geography Distance and DWithin for canonical
plans and the shared SDK distance authority. The SDK and SQL execute Point
Distance and DWithin in both modes.
The frozen reference data in `../../../tests/fixtures/geography-point/`
defines the sampled PostgreSQL/PostGIS outcomes independently of that
implementation work.

## Types and coordinates

Geography requires an explicit source declaration or a cast to `geography`.
An SRID of 4326, GeoParquet CRS metadata, or spherical edge metadata alone
does not change Geometry into Geography. A Geometry in longitude/latitude
keeps planar coordinate-unit distance semantics.

The Point geography profile specifies WGS84 Point, including typed EMPTY and
NULL, with stored SRID 4326. Coordinates are binary64 longitude X followed
by latitude Y, in degrees. Distance and radius use meters. XY, XYZ, XYM and
XYZM Points have the same horizontal metric; Z and M do not enter the
calculation. Casting preserves their stored axes and ordinates.

A Geometry-to-Geography cast labels an unspecified or zero SRID as 4326.
It preserves an explicit geographic SRID, rather than transforming it.
The captured non-WGS84 geographic SRID 4269 is valid reference input but
outside this execution profile. After strict NULL and mixed-SRID guards,
a pair with an equal non-WGS84 SRID requires a classified MissingCapability
refusal. A projected SRID such as 3857 is invalid geography
input, SQLSTATE `22023`. Coordinate transformation belongs to cugeo-proj.

Casting finite coordinates reduces longitude modulo 360 into [-180, 180]
and folds latitude modulo 360 into [-90, 90]. Latitude folding does not
rotate longitude. The frozen EWKB records the exact coercion and signed
zero behavior; for example, `(181,91)` becomes `(-179,89)` and
`(-541,-271)` becomes `(179,89)`. Coercion belongs to geography construction,
not a planar geometry decoder or a distance kernel. A declared geography
source must supply equivalent normalized coordinates or request this same
construction step. No implicit reprojection occurs.

The cast corpus records NaN ordinates, EMPTY, and invalid infinity spellings
without assigning them invented distance results. After strict NULL,
mixed-SRID and EMPTY guards, in that order, nonempty Points with nonfinite
XY require a classified MissingCapability refusal (`CUGEO_GEOMETRY_CUDA_UNSUPPORTED`).
The frozen EMPTY representation belongs to the Point profile.
Text parsing errors, such as the captured
`POINT(Infinity 0)`, are SQLSTATE `XX000`, separate from execution capability
refusals. The first argument's X/Y order never follows a CRS authority's
latitude-first axis description.

## Signatures and results

| Operation | Arguments | Result |
| --- | --- | --- |
| Distance | Geography, Geography, optional Boolean `use_spheroid` | nullable binary64 meters |
| DWithin | Geography, Geography, binary64 radius, optional Boolean `use_spheroid` | nullable Boolean |

Omitting `use_spheroid` means true. True selects the WGS84 ellipsoid; false
selects its mean-radius sphere. A NULL argument, including an explicit NULL
mode or radius, produces NULL. With no NULL, an EMPTY operand produces NULL
Distance and false DWithin. These rules apply to either operand order.

Each requested pair produces one result occurrence, preserving source row
identity, pair order and duplicates. A filter consumes the Boolean column;
it does not change its meaning. Scalar broadcast and explicit pair maps
use the same metric and guards as aligned rows.

For two present operands, mismatched stored SRIDs raise `XX000`, including
when an operand is EMPTY or the radius is negative. A NULL argument
suppresses this operation-body error. The diagnostic names both SRIDs and
families, as captured. The adapter maps it to `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH` without
classifying message text. The SDK's descriptor validation remains separate
and precedes row evaluation.

A negative geography radius, including negative infinity, produces false
for same-SRID present operands; it is not the planar geometry negative-radius
error. Negative zero is a valid zero radius. NaN radius produces false.
Positive infinity produces true for nonempty finite Points and false for
EMPTY. A NULL radius produces NULL. The frozen SQLSTATEs and Boolean values
are exact expectations.

## Distance and numerical acceptance

Let `a = 6378137` meters, `f = 1 / 298.257223563`, and `b = a(1-f)`.
Spheroid Distance is the shortest surface geodesic on this ellipsoid of
revolution. Sphere Distance is the shorter great-circle arc on the sphere
of radius `(2a+b)/3`. Coincident points, equivalent dateline longitudes and
different longitudes at a pole have zero distance. Antipodal points have
a defined shortest distance even when the geodesic itself is not unique.

The absolute comparison limit against the native frozen reference is
`1e-6` meter for sphere and `1e-6` meter for spheroid. Compare every finite
distance with its own mode's limit; do not substitute a relative tolerance.
NULL, EMPTY, types, SQLSTATEs, copied coordinates and Boolean results remain
exact.

The `distance_sweep` block in
[inputs.json](../../../tests/fixtures/geography-point/inputs.json) contains
log-spaced near-coincident separations from approximately `1e-9` meter to
1 meter at four latitudes and four azimuths, near-antipodal pairs, and
same-latitude and opposite-latitude symmetric pairs. It also includes unequal
near-polar latitudes, tiny nonzero latitudes through the subnormal range, and
equatorial longitudes bracketing the shortest equatorial-arc limit.
[base.jsonl](../../../tests/fixtures/geography-point/base.jsonl) records
Distance directly in both modes and both operand orders, including
noncoincident inputs for which the reference returns zero. The sweep adds
no DWithin cases.

An independently authored auxiliary-sphere CUDA prototype compared the
first 511 sweep pairs in both operand orders and both modes against
2,044 frozen values. Maximum absolute residuals are `2.119e-7` meter for sphere and
`2.125e-7` meter for spheroid. These sampled comparisons support the
`1e-6` meter acceptance target. They are not a certified bound over all
binary64 inputs or SDK qualification.

GPU implementations derive their algorithms from mathematical definitions
and license-compatible literature, including Karney's
[Algorithms for geodesics](https://doi.org/10.1007/s00190-012-0578-z) and
[Geodesics on an arbitrary ellipsoid of revolution](https://doi.org/10.1007/s00190-023-01813-2).
PostGIS and GEOS source and tests supply no implementation material.

## Device inverse mathematics

`src/geometry/point_geography.cuh` owns both metrics. Its sphere formula uses
the pair of half-angle norms for the sine and cosine of half the central
angle, followed by `2 atan2(near, far)`. Keeping both norms avoids loss of
resolution at coincidence and antipodes.

For the ellipsoid, reduced latitude satisfies `tan(beta) = (1-f) tan(phi)`.
Clairaut's constant is `sin(alpha0) = cos(beta1) sin(alpha1)` on the
auxiliary sphere. Let `c = cos(alpha0)`, `e² = f(2-f)`, and `sigma` be its
arc parameter. The surface distance integrates
`a sqrt(1 - e² + e² c² sin²(sigma)) d sigma`. The longitude correction
integrates `e² sin(alpha0) / (1 + sqrt(1 - e² + e² c² sin²(sigma)))`.
These are the auxiliary-sphere geodesic integrals described in the two
Karney papers cited above. The code derives their power-series coefficients
with the binomial recurrence through degree six in `e²`, then integrates
each even sine moment analytically:
`I_j = ((2j-1) I_(j-1) + sin^(2j-1)(sigma1) cos(sigma1) - sin^(2j-1)(sigma2) cos(sigma2)) / (2j)`.

Reflection and endpoint exchange put the larger absolute reduced latitude
first and in the southern hemisphere. Azimuth bracketing uses alternating
sine/cosine coordinates over four octants, preserving resolution near
meridional and equatorial azimuths. Bisection ends when its binary64 bracket
has no interior representable value. Bisection halves the interval of positive
binary64 representations, requiring at most 64 steps. Near a pole the latitude
square difference uses cosine complements to avoid subtracting rounded unit
sines. Before reduction, latitudes with magnitude below `2^-50` degree map to
signed zero. The maximum WGS84 meridional radius is `a/(1-f)`, so this moves
each endpoint by less than `1e-10` meter; the triangle inequality bounds the
resulting distance change by `2e-10` meter. Equatorial and
meridional limiting arcs use their direct definitions. The coefficients,
recurrence and bracketing are independently authored from these mathematical
identities; no reference engine implementation or tests supply code.

## DWithin boundaries

DWithin compares the mathematical distance of the exact binary64 stored XY
coordinates with the exact binary64 meter radius, inclusively. The spheroid
is WGS84 with exact defining constants `a = 6378137` and
`f = 1 / 298.257223563`; the sphere has radius `a * (1 - f/3)`.
Coordinate identity includes signed zeros, equivalent dateline longitudes
and arbitrary longitude at the same pole. The small-latitude reduction of
the Distance implementation does not apply to this predicate.

There is no Boolean tolerance or fixed refinement band. A certified bound
may decide a separated radius. Unresolved comparisons return
`CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED` at the SDK boundary.

The frozen native DWithin observations remain distinct from this
mathematical contract. Comparing the published Distance result with the
radius does not reproduce those observations. For example,
sphere Distance from `(0,0)` to `(0.1,0.05)` is `12431.98659017` meters,
but DWithin is false at that radius and its immediate binary64 neighbors.
It is true at `12431.98659027`. Spheroid Distance from `(0,0)` to `(0.2,0.1)`
has the corresponding behavior at `24858.54719217` and `24858.54719227`.

The frozen sphere transition witness includes a native true immediately
below the mathematical transition. These direct native captures are retained
unchanged as observations; independent mathematical expected values define
the admitted Boolean where the two disagree. NULL, EMPTY, SQLSTATE and the
radius guards above remain exact.

### Private threshold certification

`src/geometry/point_within.cuh` provides
`point_within(Point, Point, double radius, bool sphere)` on the device. Its
`PointWithin::within` and `PointWithin::outside` results certify the
mathematical Boolean. `PointWithin::refine` provides no Boolean answer. The
owning distance driver reports numerical evaluation failure for such rows,
requiring stronger certified evaluation. It must not substitute a rounded
Distance comparison or classify numerical uncertainty as an unsupported
latitude, distance or radius. Inputs are finite,
normalized degree coordinates and a finite nonnegative meter radius. The
shared driver owns strict NULL, mode, CRS, EMPTY and exceptional-radius guards.
The entry performs no allocation, synchronization or host fallback.

The sphere comparison uses the haversine of half the central angle below
half the maximum distance, and the complementary antipodal angle above it.
Longitude subtraction retains both components of an error-free sum before
wrapping. Cosines near a pole use the sine of the latitude complement.
Every real intermediate lies in `hi + lo +/- error`. Adding a binary64
number to this representation uses three error-free sums; the magnitude of
the discarded last component is added to `error` with upward rounding.
Multiplication accumulates all four component products the same way. Each
FMA product residual receives an additional smallest-subnormal error bound,
covering its possible underflow rounding. Input radii and propagated errors
are combined with directed operations. Intermediate magnitudes remain finite.
The final sign is returned only when its full enclosure certifies it.

For `sin(x)/x`, the evaluator encloses the Taylor polynomial through degree
30 and its coefficient rounding errors. Its alternating remainder is bounded
by `abs(x)^32/33!`, conservatively bounded by `abs(x)^32 * 2^-122`.
All arguments have magnitude below 2. At magnitudes below `2^-128`, the
limiting value 1 with error `2^-256` follows from
`abs(sin(x)/x - 1) <= x^2/6`. The absolute sine factor and radius are scaled
by the same exact power of two before squaring. This prevents the two sides
from vanishing together at subnormal scales. The nonnegative power-of-two
shift is exact. No infinitesimal approximation is
accepted without its remainder enclosure.

The fixture generator checks all stored coefficient enclosures against exact
factorial rationals. It checks pi-based constants against exact rational
Machin-series bounds and the inverse mean diameter against the exact rational
WGS84 definition. These checks establish constant and operation error bounds;
sampled residuals do not supply those bounds. A finite enclosure can still
straddle a representational boundary and require refinement. For positive
binary64 radius the sphere cannot have a true exact tie: its rational-degree
dot product is algebraic, whereas the cosine of the nonzero algebraic
radius divided by the rational mean radius is transcendental by the
Lindemann-Weierstrass theorem. This fact supplies no finite separation bound.

Spherical equator and meridian paths and short ellipsoidal equator paths can
compare an exactly representable degree difference by integer arithmetic.
The kernel multiplies the binary64 angle's integer mantissa by a fixed-point
lower bound for meters per degree and compares the resulting integer and
exponent with the radius. A rational check encloses each scale factor in one
unit at precision 256. Adjacent Farey fractions enclose this interval and
their denominator sum exceeds the maximum denominator of any binary64
radius-to-angle ratio in it. The scale enclosure therefore decides every
comparison in this class, including subnormal coordinates. The exact short
equator boundary is verified against the last binary64 angle below it.

For the ellipsoid, geodetic line elements are
`sqrt(M(phi)^2 dphi^2 + N(phi)^2 cos(phi)^2 dlambda^2)`, where
`M = a(1-e^2)/(1-e^2 sin(phi)^2)^(3/2)` and
`N = a/sqrt(1-e^2 sin(phi)^2)`.
Both coefficients lie between `a(1-f)^2` and `a/(1-f)`. Relative to the exact
mean sphere radius R, exact rational evaluation places this interval inside
`[.99 R, 1.01 R]`. Taking the infimum over paths preserves these inequalities.
An outward-rounded sphere comparison at `100 radius/101` can therefore
certify within; a comparison at `100 radius/99` can certify outside.
`1.01 pi R < 21000000` bounds every distance. These metric bounds are filters,
not equality tolerances. The private ellipsoid refinement uses the following
enclosures after these filters.

For longitude separation strictly below `180(1-f)` degrees, replacing both
latitudes by zero gives the exact equatorial distance `a lambda`. The change
in distance is at most `6400000 (abs(phi1) + abs(phi2))` meters, with latitudes
in radians, since `M(phi) < 6400000`. This proves the direct equatorial case
and bounds arbitrarily small departures from the equator. A same-meridian
or pole pair uses the meridian integral directly. For opposite meridians,
the shorter polar route runs through the hemisphere of the latitude sum.

The meridian evaluator expands `(1-e^2 sin(phi)^2)^(-3/2)` through degree 16
in `e^2`. Each integral of `sin(phi)^(2k)` uses its finite Fourier expansion;
its average over an interval uses `cos(k (phi1+phi2)) sinc(k (phi2-phi1))`.
The interval width multiplies the average after joint power-of-two scaling
with the radius. Consequently a subnormal degree separation does not first
underflow to a zero radian separation. The binomial coefficient is at most
`k+1`; with `e^2 < 1/128`, the omitted average is below `2^-113`.

The general inverse uses the canonical configuration and first latitude
intersection of [Karney, section 4](https://arxiv.org/pdf/1109.4448):
`phi1 <= 0`, `phi1 <= phi2 <= -phi1`, longitude in `[0, pi]`, and nonnegative
final azimuth cosine. The initial azimuth is represented by its displacement
from `pi/2`. This retains small displacements on same-latitude paths. The
zero-length same-latitude plateau, the long equatorial branch, and equal
absolute latitudes are handled explicitly. Latitude-square differences use
`sin(phi1+phi2) sin(phi1-phi2)` before conversion to reduced latitude.
A rationalized endpoint difference avoids subtracting nearly equal sine
products in a short arc.

Both auxiliary-sphere integrands expand in
`z = e^2 (1-cos(alpha0)^2 sin(sigma)^2)`, where `0 <= z <= e^2`.
The distance integrand is `sqrt(1-z)`; the longitude correction uses
`(1-sqrt(1-z))/z`. Their binomial tails after degree 16 are bounded by
`sum(k>=17, (e^2)^k) < 2^-118` times the arc width. Finite Fourier moments
supply each polynomial integral. Every polynomial operation carries its
arithmetic and coefficient enclosure.

Division and square root start with a nominal two-component value and bound
its residual with directed arithmetic. For division the error is at most
`abs(a-b q)/min(abs(b))`; for square root it is at most
`abs(x-q^2)/q` for positive `q`. Trigonometry reduces by an enclosed `pi/2`
and evaluates sine and cosine Taylor polynomials with rational coefficient
and alternating-tail bounds. An atan2 estimate is corrected, then its exact
sine/cosine orientation is enclosed against the input vector. A positive dot
product fixes the angle branch, and `abs(cross)/min(dot)` bounds its remaining
angular error. No CUDA trigonometric ULP estimate supplies a certificate.

On an oblate ellipsoid, the cut locus of a nonpolar point lies on the
parallel at the opposite latitude. Each first-intersection trial stays
south of this parallel up to its endpoint. A trial starting from the
equator returns there at its first half-period. The equatorial limit
reaches the start of the cut segment at length `pi b`. Thus the trial
minimizes for its own longitude.
[Cut locus on an oblate ellipsoid](https://www.numdam.org/article/AIHPC_2014__31_2_281_0.pdf)

Moving the target endpoint on its parallel bounds the difference from the
requested distance by `a cos(beta2) abs(delta_lambda)`, where `beta2` is reduced latitude.
This follows from the triangle inequality and `N(phi2) cos(phi2) = a cos(beta2)`.
The enclosed residual and length give both sides of the distance bound.
Azimuth brackets move only on a certified longitude sign. If the midpoint
cannot be evaluated tightly enough, quarter points are tried before returning
`refine`.

For a small distance comparison, any path of length at most the radius stays
within `h = radius/6300000` radians of its initial latitude, because
`M(phi) > 6300000`. When this strip excludes the poles and `h < 1/8`, its
metric coefficients relative to those at the initial latitude lie in
`1 +/- delta`, with `delta = 4h + 2h/cos(phi1)`. The bounds follow from
`abs((sin(phi)^2)') <= 1`, `1-e^2 > 127/128`, and
`abs(cos(phi)-cos(phi1)) <= h`. A straight chart segment gives the upper
bound; every path of length at most the radius gives the lower bound.
The local norm and radius are scaled jointly before squaring. The strip
variation is propagated as an enclosure, including at subnormal scales.

`point_distance_bounds(Point, Point, requested_error)` uses the same inverse
and returns outward binary64 meter bounds for normalized finite Points.
The requested finite nonnegative absolute error guides refinement. The
caller reads both returned bounds because binary64 resolution and convergence
can limit the achieved width. The fallback interval is `[0, 21000000]` meters.
The shape minimizer combines the bounds with its own geometric enclosure.

### Double-double coordinate enclosures

`threshold::PrecisePoint` carries longitude and latitude degree `Ball`s.
`threshold::ellipsoid_ball(a, b, requested_error)` returns a meter `Ball`
before conversion to absolute binary64 bounds. Its finite double-double
centers have longitude in `[-180,180]` and latitude in `[-90,90]`.
Input errors are finite and nonnegative; each latitude enclosure stays in
`[-90,90]`. Longitude enclosures may cross the dateline. The output encloses
the distance for every pair in the Cartesian product of the four input
intervals. Correlations between the input coordinates are not required.

The evaluator normalizes each center with an exact two-sum, removes the
input error radii, and canonicalizes those exact centers. Thus overlapping
latitude intervals, opposite-latitude folds, or an uncertain longitude wrap
do not impose one canonical branch on every represented pair. The shared
latitude identities, integrals, residual correction and bisection above
enclose the distance between the double-double centers. Rounded binary64
coordinates supply only an azimuth seed. Every accepted residual and length
still includes both coordinate limbs.
Both input representations use the same reduced-latitude arithmetic and
canonical latitude ordering. Ordering compares normalized center limbs
lexicographically; exact poles and the equatorial cosine retain their exact
special values.

For WGS84, both metric coefficients satisfy
`M(phi) <= a/(1-f) < 6400000` and
`N(phi) abs(cos(phi)) <= a/(1-f) < 6400000` meters per radian.
Moving an endpoint first on its meridian and then on its parallel therefore
costs at most `6400000 (abs(delta_phi) + abs(delta_lambda))` meters, with
angles in radians. The triangle inequality bounds the change of the pair
distance by the sum of these endpoint motions. Adding this bound for all
four input error radii proves enclosure over their full product, independently
of latitude ordering, wrap, or inverse conditioning.

At axes, poles, the equator, or an arithmetic enclosure straddling a longitude
fold, the evaluator uses the existing binary64 Point inverse and adds the
same motion bound for its discarded coordinate low limbs. Other poorly
conditioned centers can return the global `10500000 +/- 10500000` meter
Ball. A nonfinite intermediate or an input outside the stated domain also
returns that Ball; it supplies no validation of the input. Requested error
guides refinement and does not constrain the returned width.

`tools/precise_point_fixture.py` independently qualifies the nonzero limbs
of a spherical arc interior position using geodetic-latitude Clairaut
quadrature. It recomputes at 80 and 120 digits. The focused Point bounds test
checks adjacent-radius signs, longitude shifts and hemisphere reflections,
reversed operands, all corners of independent input enclosures, and axis
and poorly conditioned centers. The endpoint-motion argument supplies the
full-product guarantee between the sampled corners.
For finite requested error `t`, these frozen controls limit the returned
error radius to `t + 1e-15 + P + 1e-30` meters. Here `P` is the endpoint-motion
allowance for all four input radii and normalized center low limbs, including
the possible binary64 fallback displacement. The `1e-15` meter term is the
focused inverse accuracy target, including a zero-target run; it is not a
width guarantee for arbitrary inputs. The model tolerance is `1e-30` meter;
the generator checks the unrounded 80- and 120-digit results against this
limit and rounds each expected double-double value's remaining error outward.
Invalid-center and latitude-interval controls require the exact global Ball.
A longitude interval crossing the dateline remains valid.

The finite arithmetic enclosure and bounded azimuth search can still return
`refine` when neither comparison sign is certified.

## SDK resources and delivery

The explicit geography mode extends the shared distance authority described
in [distance-pairs.md](distance-pairs.md); Geometry selects planar mode.
It does not reinterpret `CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE` or
`CUGEO_GEOMETRY_CUDA_KNN_SPHEROID`. Geography KNN has no capability under this contract.
Other geometry families share the [WGS84 pair contract](distance-pairs.md#wgs84-geography).
`cugeo_geometry_cuda_cuda_distance_pairs_desc.distance_mode` selects
`CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR` (zero), `CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE`, or
`CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID`. The caller chooses the geography mode from
its explicit declaration and resolves an omitted SQL mode to spheroid.
A NULL SQL mode is a strict NULL result before SDK submission.
The installed `point_geography_distance` capability identifies the Point
metric witness. Point storage and Point-only region or WKB storage can use
the Point path. The SDK returns `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` for demanded nonempty
Points outside the normalized XY domain.

The pair operation keeps the existing checked row maps, scalar indices,
span sizes, context/device ownership and producer-stream requirements.
Inputs and caller-owned output spans live through the blocking call. Work
waits for producer readiness and completes on the context stream before
returning. Scratch and retained state use the context allocator and
[allocation accounting](allocation-accounting.md); actual exhaustion is
`CUGEO_GEOMETRY_CUDA_CAPACITY`. Geography introduces no host geodesic fallback or allocator.
Any cursor delivery retains the existing independent result-page ownership,
explicit consumer-stream readiness and blocking device-lease release in
[point-pair-metric.md](point-pair-metric.md).

## Frozen oracle

`../../../tools/geography_point_fixture.py` renders deterministic
`inputs.json`, `capture.sql`, and `boundary.sql`. SQL is stored data;
the renderer and tests never invoke a reference engine. Native captures run
outside the repository. `base.jsonl` preserves full success rows, NULLs and
runtime SQLSTATE/message pairs. `boundary.jsonl` stores direct DWithin
outcomes at the rounded distance, adjacent representable radii, an added
`1e-7` meter, and the independent sphere transition witness. Binary64
distance and radius fields include big-endian hexadecimal payloads.

`manifest.json` seals every input, SQL and output file and its own metadata.
Its native provenance records PostgreSQL/PostGIS versions, the distinct
GEOS/PROJ versions, cluster settings, and SHA-256 digests of packages,
executables and runtime libraries. These are native artifacts, never image
digests. Existing image-based fixtures retain their separate identities.
The offline check regenerates inputs and SQL, requires every outcome in
order, and fails on stale, missing, reordered or modified data.

## Offline reference check

Run `uv run python tools/geography_point_fixture.py check` from `cugeo-geometry`.
It renders the inputs and SQL, verifies the stored files and metadata, and
checks each captured result against its declared type. This check reads files
and requires no reference installation.

To recapture, save the output of `inputs` as `inputs.json` and the output of
`capture` as `capture.sql`. Run the base SQL externally against the pinned
native database and save the ordered, unaligned JSON rows as `base.jsonl`.
Save the output of `boundaries --directory DIR` as `boundary.sql`, then run
it externally and save `boundary.jsonl`. Assemble the native identity from
the actual build and artifact digests. With the fixture tools imported from
`tools/`, call `oracle_manifest.seal(DIR, {**geography_point_fixture.metadata(),
"reference": native_identity})` and write its bytes to `manifest.json`. Run
`check --directory DIR` to verify the result. Capture and verification use no
PostGIS containers.
