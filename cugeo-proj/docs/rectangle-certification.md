<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rectangle certification

A transformed rectangle can have finite boundary coordinates and still
enclose a projection pole. Before computing a sampled envelope, use the
[rectangle domain query](operations.md#rectangle-domain-queries) on the
prepared host executor. It proves the selected operation's mathematical
chart over the entire closed source rectangle. It returns no extrema.

The proof retains the pipeline used to prepare that executor, its input
axis order and units, projection parameters and implementation domains.
It uses the selected operation without resolving another CRS pair.
Releasing the source resolution does not change the prepared metadata.
Identity is a selected `noop` operation; it needs no projection-plan
constructor or separate identity selector.

## Inverse execution

Prepare border checks from the same selected host operation with
`HostTransform::prepare_inverse()` in Rust or
`cugeo_proj_host_transform_create_inverse` in C. The returned host owns
independent PROJ executors and remains usable after releasing both the original
host and its resolution. It retains the original complete CRS, datum, epoch,
resource and operation metadata, with the opposite executed direction. Resolving
a swapped CRS pair can select another operation and cannot supply this inverse.

The inverse takes coordinates in the original target's axes and units and
returns the original source's axes and units. Its rectangle query takes that
same inverse input convention, including closed points and line segments.
The supported reversible stages are selected noop, regular WGS84 UTM and
spherical Web Mercator, with their admitted axis/unit steps. Unknown or
noninvertible stages, per-row choices and restrictions that cannot be preserved
return `UNSUPPORTED` before execution. This adds no grid or time-dependent
computation.

An original selection region remains a restriction on recovered source
coordinates. Inverse rows outside it fail with `OUT_OF_DOMAIN`; its degree
bounds are not reinterpreted as projected input bounds. The inverse proof
requires its recovered enclosure to fit the original region and preserves
restrictions at each original intermediate coordinate. Conservative enclosures
can refuse a narrow region even when individual inverse coordinates succeed.
Callers still check every required numerical row after a successful query.
Calls sharing either host follow its one-call-at-a-time rule.

## Enclosure invariant

Each proof step receives two real intervals enclosing every coordinate that
can reach it from the source rectangle. Axis swaps permute those intervals;
unit conversions multiply or divide them by factor enclosures. A unit step
encloses mathematical `pi/180`, `381/1250` metres per international foot or
`1200/3937` metres per US survey foot, together with its retained binary64
factor. Metres and radians have factor one. Projection
steps enclose their mathematical intermediate and output quantities. Each
following step receives an axis-aligned box. Dropping dependencies between
ordinates can only enlarge the enclosure. Enlarging an enclosure can cause
a refusal but cannot justify accepting a smaller domain.

For forward execution, one closed box of the retained selection region must
contain the input rectangle. For inverse execution, one box must contain the
recovered output enclosure. Geographic source and destination charts use
longitude in [-180,180] degrees, or the corresponding declared angular units,
and exclude both poles. Angular intermediate steps must stay in a permitted
chart as well. The proof never crosses a normalization seam by unwrapping
longitude. A stage without an enclosure, a per-row operation choice, a missing
chart or a failed containment proof returns `UNSUPPORTED` (2).

Basic interval operations round their endpoints outward to adjacent
binary64 values. Overflow, division across zero and invalid intervals cannot
establish a finite enclosure. The arithmetic requires IEEE gradual underflow
for both results and operands; the query refuses when either condition is
absent. Mathematical pi is bracketed by consecutive binary64 values.
No runtime trigonometric, exponential or inverse-trigonometric result supplies
an enclosure endpoint.

The exponential upper bound uses its Taylor polynomial through order 24.
For a nonnegative argument `t`, the first omitted term is `t^25/25!`, and
the ratio of each later term to its predecessor is at most `t/26`.
When that ratio is below one, a geometric tail encloses the remainder.
Otherwise this bound is unavailable and the proof refuses. The order changes
the tightness and cost of the proof, not the coordinate algorithm.

## WGS84 UTM stages

The proof uses the registered Poder/Engsager coefficients, scale, false
easting, hemisphere-dependent false northing and selected central meridian.
It dispatches on the lowered stage and parameters. CRS identifiers and
nominal zone areas supply no admission rule.

The coefficient owner encloses the fixed stage's mathematical parameters.
The semi-major axis 6,378,137 metres and the false offsets are exact integers.
For flattening, it takes the hull of `1/298.257223563` with an exact-decimal
denominator, the real reciprocal of the retained binary64 denominator, and
the retained binary64 flattening. Scale encloses both exact-decimal 0.9996
and its binary64 value. Every value between these endpoints is covered.

For `0 < f < 1`, the angular-eccentricity expression
`tan(asin(sqrt(f*(2-f)))/2)^2` equals `n = f/(2-f)` in real arithmetic:
the half-angle identity uses `sqrt(1-f*(2-f)) = 1-f`.
The generator evaluates the existing sixth-order Poder/Engsager coefficient
polynomials over that interval with exact rational operations. It rounds each
endpoint outward to binary64 and verifies containment by exact rational
comparison. The hull also includes each existing coordinate point constant.
These are bounds on the selected finite-series mathematical stages; no
runtime transcendental or coefficient-setup error bound is assumed.

The certifier divides by the positive qn interval and uses
`max(abs(lower),abs(upper))` for each coefficient's magnitude bound. The
fixed stage lowerer requires WGS84 parameters and the effective
Poder/Engsager algorithm before this proof applies. Another ellipsoid or
algorithm needs its own enclosure. Coordinate point constants and execution
remain separate from the proof metadata.

For the real latitude sine series, the correction's magnitude is at most
the sum of the coefficient magnitudes. For a complex sine series with
`|eta| <= M`, the real correction is bounded by
`sum |c_j| exp(2jM)` and the imaginary correction by
`sum |c_j| (2jM) exp(2jM)`. These bounds follow from the sine/cosine range,
`cosh(t) <= exp(t)` and `sinh(t) <= t exp(t)` for `t >= 0`.
Host rows execute the selected pipeline through PROJ. The mathematical
enclosure does not establish bitwise agreement with PROJ's runtime
coefficient setup or bound its numerical evaluation; those row results
retain the coordinate accuracy and error contract.

For a forward stage, let `phi_g` be Gaussian latitude and `delta` the
longitude relative to the selected central meridian, before normalization.
Both must lie strictly between `-pi/2` and `pi/2`. Concavity supplies the
positive lower bound `cos(t) >= 1 - 2|t|/pi` in this interval. Thus the
first `atan2` denominator, `cos(phi_g) cos(delta)`, is positive. The squared
norm in the conformal easting calculation is
`H^2 = 1 - cos(phi_g)^2 sin(delta)^2 >= cos(delta)^2`.
Consequently `|asinh(sin(delta) cos(phi_g)/H)| <= |delta|/cos(delta)`.
The complex-series enclosure then checks the retained conformal easting
limit and bounds projected outputs. All divisions have positive denominators.

For an inverse stage, the projected rectangle first encloses normalized
northing `xi` and easting `eta`, with the retained conformal easting check.
After the inverse complex-series correction, the whole `xi` interval must
lie strictly between `-pi/2` and `pi/2`. This proves that `cos(xi)` is
positive, excluding the longitude `atan2` branch cut and the simultaneous
zero that represents a pole. It also keeps
`hypot(sinh(eta), cos(xi))` positive. The auxiliary-latitude norm is at
least one, and the double-angle denominator `1+sinh(eta)^2` is positive.

Recovered longitude is enclosed before adding the central meridian and
before normalization. For `t >= 0`,
`atan(t) <= min(t, pi/2 - t/(1+t*t))`; the second inequality follows by
integrating `1/(1+x*x)` to bound `atan(1/t)` from below.
The Gaussian latitude magnitude is at most `|xi|` in this front chart;
the final real latitude series adds its coefficient-sum bound. The recovered
longitude and latitude enclosures must fit one permitted geographic chart.
An inverse rectangle that contains a pole fails even if every sampled edge
coordinate is finite.

## Web Mercator and compositions

For the selected spherical Web Mercator stage, the proof reads the retained
radius, scale, offsets and implementation bounds. A forward stage requires
a nonpolar latitude interval and a longitude interval that does not need
normalization. Its ordinate is enclosed using
`|asinh(tan(phi))| <= |phi|/cos(phi)`.
An inverse stage uses `phi = atan(sinh(y))` in normalized coordinates,
the exponential enclosure and the arctangent inequality above. It checks
the recovered enclosure against the retained geographic implementation limits.

A composition succeeds only if every enclosed intermediate set fits its
next stage's domain. An inverse UTM stage can therefore be certifiable on
its own while a following Web Mercator stage refuses its latitude range.
Grids, datum shifts, other projection families and unproved compositions
remain unsupported by this query.

## Coordinate execution

The certificate concerns mathematical domains and declared restrictions.
It does not assert that a quantized Float64 function is literally continuous,
bound every native libm evaluation or qualify coordinate accuracy. The
[coordinate contract](operations.md#coordinate-acceptance-and-numerical-agreement)
still applies to every executed row. Consumers check every required row's
status and finite ordinates and reject a failure even after certification.
Independent PROJ coordinate comparisons test those row results; finite
samples do not establish the domain proof.
