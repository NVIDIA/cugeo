<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Enclosed angular arc coordinates

The private `geometry::spheroid_arc_precision::Frame` evaluates a spherical
minor arc at an exact binary64 angular fraction. A consumer that compares
ellipsoidal distance with adjacent binary64 radii can retain these coordinate
Balls instead of rounding the constructed location to binary64 degrees.
For example, `(10,0),(20,10)` at fraction `0.38170564824708177` has both
longitude and latitude between representable binary64 degree values.

## Interface

`src/geometry/spheroid_arc_precision.cuh` accepts normalized finite binary64
longitude/latitude endpoints in degrees. The represented arc is the unique
minor great circle; repeated locations represent a Point. `Frame(a,b)` stores
an enclosed orthonormal angular frame and its angle `theta` in radians.
`coordinate(frame,t)` returns `Coordinate{longitude,latitude}` at exactly the
supplied binary64 fraction `t` in the closed interval `[0,1]`. Each component
is a `geography::threshold::Ball`: the real value lies within
`center.hi + center.lo +/- error`, in degrees. Endpoints of valid nonantipodal
arcs retain the supplied coordinates, signed zeros included, with zero error.
A repeated location returns the first input in the interior and its respective
input at either end.

Longitude is a representative modulo 360 degrees, relative to the first
endpoint, and can extend beyond `[-180,180]`. Consumers must reduce it with
enclosed arithmetic before passing it to an interface requiring normalized
longitude. Latitude uses `[-90,90]`; its enclosure can extend beyond that range.

`available(frame)` reports finite angle precision. `available(coordinate)`
reports finite component centers and nonnegative finite radii. It does not
promise a particular width. Invalid endpoints, exact antipodes, and fractions
outside `[0,1]` return unavailable coordinates with infinite errors. Exact
endpoints bypass angle precision; failed interior numerical certification
returns unavailable coordinates. An uncertified horizontal direction at a pole
also returns unavailable precision. The consumer must retain numerical
uncertainty for such a sample. NULL, EMPTY, CRS, topology diagnostics, and
whole-shape reduction belong to callers. Evaluation uses constant storage and work, without allocation or synchronization.

## Frame enclosure

Rotate longitude by the first endpoint's longitude. Let `u` and `v` be the
exact unit vectors for the supplied endpoints. The spherical threshold
authority supplies enclosed positions and a scaled normal
`n = S*(u cross v)`, where `S` is a positive power of two selected from the
endpoint differences. Its complementary degree formulas avoid subtracting
nearly equal Cartesian vectors for short and almost antipodal arcs. Scaling
does not change the plane or its orientation.

For distinct nonantipodal endpoints, define
`w = (n/|n|) cross u`. Then `u,w` are orthonormal and
`theta = atan2(w dot v, u dot v)` lies in `(0,pi)`.
All vector operations, normalization, and angle evaluation use the existing
Ball operations. `arc_angle` starts from a binary64 estimate, then certifies
the residual using enclosed sine and cosine. Its positive residual dot
product fixes the angular branch; the final error is at most
`|residual cross| / residual dot_lower`. The estimate's ULP accuracy is not
an assumption in the enclosure. A failed denominator or branch certification
propagates infinite error.

At a supplied fraction `t`, the exact position is
`p(t) = u*cos(theta*t) + w*sin(theta*t)`. Ball multiplication retains the
exact binary64 `t`, including subnormals; enclosed trigonometry and vector
operations then enclose `p(t)` componentwise. This is angular interpolation
over the entire closed arc. A search interval `[t0,t1]` retains angular width
`theta*(t1-t0)` and needs no different curve or bow-width bound.

## Coordinate enclosure

Latitude is `atan2(p.z,sqrt(p.x^2+p.y^2))`; relative longitude is
`atan2(p.y,p.x)`. For a certified sign of the numerator, reflection into
the upper half plane permits the same `arc_angle` residual certificate.
When the numerator straddles zero and the denominator has a positive lower
bound, the angle is enclosed by zero plus or minus
`|numerator|_upper / denominator_lower`, since `|atan(q)| <= |q|`.
For a straddling numerator and a negative denominator upper bound, longitude
instead uses the
representative centered on `pi` with radius
`|numerator|_upper / (-denominator)_lower`, added to the enclosed `pi`.
This is conservative modulo `2*pi`: reflecting both coordinates changes the
angle by `pi`, and the same arctangent bound applies. A certified negative
denominator excludes the pole even if the numerator straddles zero. If neither
denominator sign is certified, the branch remains unavailable. Adding the exact
longitude origin and dividing by the enclosed radians-per-degree factor preserve the enclosure.
Division and square root certify their residuals; a failed certificate never
substitutes a rounded location.

For finite coordinate radii `e_lon,e_lat`, a meridian followed by a parallel
bounds the WGS84 displacement from the Ball center by
`6400000*pi/180*(e_lon+e_lat)` meters. Both WGS84 principal metric radii are
below 6400000 meters. Twice that bound is the location diameter used by the
focused test; a caller's additional coordinate rounding must be included
separately.

## Independent checks

`tests/device/fixtures/spheroid-arc-precision/oracle.py` generates the
fixture with 800-digit global Cartesian sine-weighted interpolation:
`u*sin((1-t)*theta) + v*sin(t*theta)`. This model uses no product frame or
arithmetic. Expected coordinates are stored as two binary64 parts and an
outward rounding radius. The CUDA test checks their agreement with each
returned Ball within that oracle uncertainty. It also checks exact input
endpoints and unavailable guards. Cases cover both orientations, oblique
interiors, antimeridian and polar paths, adjacent short endpoints, tiny
and subnormal longitude differences, near-antipodal endpoints, passage beyond
the pole, axis paths, and repeated locations. Exact-antipode controls include
both endpoint fractions and interior samples; a genuine pole retains unavailable
longitude.
The oblique case requires a location diameter below the adjacent binary64
spacing at 3459443.1674976387528626463 meters. These checks qualify the
primitive only on the hardware where they run, independently of global
minimum search or a public geography operation.
