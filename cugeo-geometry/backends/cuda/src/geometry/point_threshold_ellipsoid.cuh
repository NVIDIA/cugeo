// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "point_threshold_numeric.cuh"

namespace cugeo_geometry_cuda::geography::threshold {

/** WGS84 longitude and latitude enclosures in degrees; latitude lies in [-90,90]. */
struct PrecisePoint { Ball longitude, latitude; };

__device__ inline Ball degree_radians(Ball degrees) {
  return multiply(degrees, multiply(half_degrees(), exact(2)));
}

// Average of sin(phi)^(2k), using its finite Fourier expansion.
static __device__ __noinline__ Ball meridian_average(Ball sum_degrees, Ball width_degrees) {
  Ball harmonics[17];
  harmonics[0] = exact(1);
  for (int j = 1; j <= 16; ++j) {
    const Ball x = degree_radians(multiply(width_degrees, exact(j)));
    const Ball cardinal = magnitude(x) < 2 ? sinc(x) : divide(sin_cos(x).sine, x);
    harmonics[j] = multiply(sin_cos(degree_radians(multiply(sum_degrees, exact(j)))).cosine, cardinal);
  }
  const Ball e2 = eccentricity();
  Ball coefficient = exact(1), total = exact(1);
  for (int k = 1; k <= 16; ++k) {
    coefficient = divide(multiply(multiply(coefficient, e2), exact(2 * k + 1)), exact(2 * k));
    Ball moment = exact(ldexp(choose(2 * k, k), -2 * k));
    for (int j = 1; j <= k; ++j) {
      const double c = ldexp(choose(2 * k, k - j), 1 - 2 * k) * (j % 2 ? -1 : 1);
      moment = add(moment, multiply(exact(c), harmonics[j]));
    }
    total = add(total, multiply(coefficient, moment));
  }
  // (3/2)_k/k! <= k+1; e^2 < 1/128. Sum beyond k=16 < 2^-113.
  total.error = __dadd_ru(total.error, 0x1p-113);
  return multiply(subtract(exact(1), e2), total);
}

static __device__ __noinline__ Ball meridian_length(double left, double right, int exponent) {
  const Ball width = absolute(Ball{num::two_sum(right, -left), 0});
  const Ball sum{num::two_sum(right, left), 0};
  return multiply(multiply(degree_radians(scale(width, exponent)), exact(6378137)),
                  meridian_average(sum, width));
}

__device__ inline Ball ellipsoid_axis_length(Point a, Point b, Ball longitude, int exponent) {
  const bool same = longitude.center.hi == 0 && longitude.center.lo == 0;
  const bool opposite = longitude.center.hi == 180 && longitude.center.lo == 0;
  const bool pole = fabs(a.latitude) == 90 || fabs(b.latitude) == 90;
  if (same || pole) return meridian_length(a.latitude, b.latitude, exponent);
  if (!opposite) return {{0, 0}, double(INFINITY)};
  const double cap = a.latitude + b.latitude >= 0 ? 90 : -90;
  return add(meridian_length(a.latitude, cap, exponent), meridian_length(b.latitude, cap, exponent));
}

__device__ inline Ball equatorial_enclosure(Point a, Point b, Ball longitude, int exponent) {
  if (!positive(subtract(multiply(exact(180), subtract(exact(1), wgs84_flattening())), longitude)))
    return {{0, 0}, double(INFINITY)};
  const Ball latitude_sum = add(exact(fabs(a.latitude)), exact(fabs(b.latitude)));
  Ball length = multiply(degree_radians(scale(longitude, exponent)), exact(6378137));
  // Move both endpoints to the equator, using M(phi) < 6400000 meters/radian.
  length.error = __dadd_ru(length.error,
      magnitude(multiply(degree_radians(scale(latitude_sum, exponent)), exact(6400000))));
  return length;
}

static __device__ __noinline__ PointWithin ellipsoid_analytic(Point a, Point b, double radius) {
  const Ball longitude = wrapped_longitude(a, b);
  const Ball latitude_sum = add(exact(fabs(a.latitude)), exact(fabs(b.latitude)));
  const int equator_scale = comparison_scale(latitude_sum, longitude, radius);
  const auto result = sign(subtract(scale(exact(radius), equator_scale),
      equatorial_enclosure(a, b, longitude, equator_scale)));
  if (result != PointWithin::refine) return result;
  const bool opposite = longitude.center.hi == 180 && longitude.center.lo == 0;
  const Ball width = opposite ? exact(180) : Ball{num::two_sum(b.latitude, -a.latitude), 0};
  const int exponent = comparison_scale(width, exact(0), radius);
  return sign(subtract(scale(exact(radius), exponent), ellipsoid_axis_length(a, b, longitude, exponent)));
}

static __device__ __noinline__ PointWithin ellipsoid_local(Point a, Point b, double radius) {
  const double h = __ddiv_ru(radius, 6300000.);
  if (!(h < .125)) return PointWithin::refine;
  const Ball cosine = latitude_cosine(a.latitude);
  const double c = lower(cosine);
  if (!(c > __dmul_ru(2., h))) return PointWithin::refine;
  const Ball latitude = absolute(Ball{num::two_sum(b.latitude, -a.latitude), 0});
  const Ball longitude = wrapped_longitude(a, b);
  const int exponent = comparison_scale(latitude, longitude, radius);
  if ((latitude.center.hi != 0 || latitude.center.lo != 0) &&
      magnitude(degree_radians(scale(latitude, exponent))) > ldexp(h, exponent)) return PointWithin::refine;
  // Every path of length <= radius stays within h radians in latitude.
  // On this strip M/M0 and (N cos(phi))/(N0 cos(phi0)) lie in 1 +/- delta.
  const double delta = __dadd_ru(__dmul_ru(4., h), __ddiv_ru(__dmul_ru(2., h), c));
  if (!(delta < .5)) return PointWithin::refine;
  const Ball angle = degree_radians(exact(a.latitude));
  const Ball sine = multiply(angle, sinc(angle));
  const Ball q = subtract(exact(1), multiply(eccentricity(), square(sine)));
  const Ball prime = divide(exact(6378137), square_root(q));
  const Ball meridian = divide(multiply(prime, subtract(exact(1), eccentricity())), q);
  const Ball east = multiply(multiply(degree_radians(scale(longitude, exponent)), prime), cosine);
  const Ball north = multiply(degree_radians(scale(latitude, exponent)), meridian);
  const Ball norm_squared = add(square(east), square(north));
  const Ball allowed = square(scale(exact(radius), exponent));
  if (sign(subtract(allowed, multiply(square(add(exact(1), exact(delta))), norm_squared))) == PointWithin::within)
    return PointWithin::within;
  if (sign(subtract(allowed, multiply(square(subtract(exact(1), exact(delta))), norm_squared))) == PointWithin::outside)
    return PointWithin::outside;
  return PointWithin::refine;
}

__device__ inline Ball geodetic_sine(Ball degrees) {
  if (degrees.center.hi > 90) degrees = subtract(exact(180), degrees);
  const Ball angle = degree_radians(degrees);
  return multiply(angle, sinc(angle));
}

struct ReducedLatitude { Ball sine, cosine; };

static __device__ __noinline__ ReducedLatitude reduced_latitude(Ball latitude) {
  if (fabs(latitude.center.hi) == 90 && latitude.center.lo == 0 && latitude.error == 0)
    return {exact(copysign(1., latitude.center.hi)), exact(0)};
  const Ball angle = degree_radians(latitude);
  Ball sine = multiply(angle, sinc(angle));
  const Ball cosine = latitude.center.hi == 0 && latitude.center.lo == 0 && latitude.error == 0 ? exact(1) :
      sine_degrees(multiply(subtract(exact(90), absolute(latitude)), exact(2)), 0);
  sine = multiply(sine, subtract(exact(1), wgs84_flattening()));
  const Ball norm = square_root(add(square(sine), square(cosine)));
  return {divide(sine, norm), divide(cosine, norm)};
}

__device__ inline void canonical_latitudes(Ball& a, Ball& b) {
  const Ball first = absolute(a), second = absolute(b);
  if (first.center.hi < second.center.hi ||
      (first.center.hi == second.center.hi && first.center.lo < second.center.lo)) {
    const Ball temporary = a;
    a = b;
    b = temporary;
  }
  if (a.center.hi > 0 || (a.center.hi == 0 && a.center.lo > 0)) {
    a = negate(a);
    b = negate(b);
  }
}

struct ArcIntegrals { Ball distance, longitude; };

static __device__ __noinline__ ArcIntegrals arc_integrals(ReducedLatitude from, ReducedLatitude to,
                                                 Ball width, Ball cos_alpha_squared) {
  Ball harmonics[17], moments[17];
  const Ball cosine_sum = subtract(multiply(from.cosine, to.cosine), multiply(from.sine, to.sine));
  Ball previous = exact(1), current = cosine_sum;
  harmonics[0] = exact(1);
  for (int j = 1; j <= 16; ++j) {
    const Ball x = multiply(width, exact(j));
    const Ball cardinal = magnitude(x) < 2 ? sinc(x) : divide(sin_cos(x).sine, x);
    harmonics[j] = multiply(current, cardinal);
    const Ball next = subtract(multiply(multiply(exact(2), cosine_sum), current), previous);
    previous = current;
    current = next;
  }
  moments[0] = exact(1);
  Ball power = exact(1);
  for (int k = 1; k <= 16; ++k) {
    Ball moment = exact(ldexp(choose(2 * k, k), -2 * k));
    for (int j = 1; j <= k; ++j) {
      const double c = ldexp(choose(2 * k, k - j), 1 - 2 * k) * (j % 2 ? -1 : 1);
      moment = add(moment, multiply(exact(c), harmonics[j]));
    }
    power = multiply(power, cos_alpha_squared);
    moments[k] = multiply(power, moment);
  }
  const Ball e2 = eccentricity();
  Ball length = exact(1), correction = exact(.5), coefficient = exact(.5);
  for (int k = 1; k <= 16; ++k) {
    Ball moment = exact(1);
    for (int j = 1; j <= k; ++j)
      moment = add(moment, multiply(exact(choose(k, j) * (j % 2 ? -1 : 1)), moments[j]));
    const Ball distance_coefficient = multiply(coefficient, e2);
    length = subtract(length, multiply(distance_coefficient, moment));
    coefficient = divide(multiply(distance_coefficient, exact(k - .5)), exact(k + 1));
    correction = add(correction, multiply(coefficient, moment));
  }
  // Both binomial tails are bounded by sum_{k>=17} (e^2)^k < 2^-118.
  length.error = __dadd_ru(length.error, 0x1p-118);
  correction.error = __dadd_ru(correction.error, 0x1p-118);
  return {multiply(width, length), multiply(width, correction)};
}

struct EnclosedArc { Ball distance, longitude; };

static __device__ __noinline__ EnclosedArc evaluate_arc(ReducedLatitude from, ReducedLatitude to,
                                                Ball difference, Ball sine_difference, Ball fraction, bool equator) {
  if (!equator && fraction.center.hi == 0 && fraction.center.lo == 0 && fraction.error == 0 &&
      sine_difference.center.hi == 0 && sine_difference.center.lo == 0 && sine_difference.error == 0)
    return {exact(0), exact(0)};
  const SineCosine offset = sin_cos(multiply(multiply(radians_pi(), exact(.5)), fraction));
  const SineCosine azimuth{offset.cosine, negate(offset.sine)};
  const Ball sin_alpha = multiply(azimuth.sine, from.cosine);
  const Ball c1 = multiply(azimuth.cosine, from.cosine);
  const bool equal_magnitude = difference.center.hi == 0 && difference.center.lo == 0 && difference.error == 0;
  const Ball c2 = equal_magnitude ? absolute(c1) : square_root(add(square(c1), difference));
  const Ball cos_alpha_squared = add(square(from.sine), square(c1));
  ReducedLatitude first, last;
  Ball width, omega;
  if (equator) {
    first = {exact(0), exact(-1)};
    last = {exact(0), exact(1)};
    width = radians_pi();
    omega = radians_pi();
  } else {
    const Ball norm = square_root(cos_alpha_squared);
    first = {divide(from.sine, norm), divide(c1, norm)};
    last = {divide(to.sine, norm), divide(c2, norm)};
    Ball cross;
    if (c1.center.hi >= 0) {
      const Ball change = equal_magnitude ? exact(0) : divide(difference, add(c1, c2));
      cross = subtract(multiply(c1, sine_difference), multiply(from.sine, change));
    } else cross = subtract(multiply(c1, to.sine), multiply(from.sine, c2));
    const Ball cosine_product = multiply(c1, c2);
    const Ball sine_product = multiply(from.sine, to.sine);
    width = arc_angle(cross, add(cosine_product, sine_product));
    omega = arc_angle(multiply(sin_alpha, cross), add(cosine_product, multiply(square(sin_alpha), sine_product)));
  }
  const ArcIntegrals integral = arc_integrals(first, last, width, cos_alpha_squared);
  return {multiply(exact(6378137), integral.distance),
          subtract(omega, multiply(multiply(eccentricity(), sin_alpha), integral.longitude))};
}

__device__ inline bool equal_center(Ball a, Ball b) {
  return a.center.hi == b.center.hi && a.center.lo == b.center.lo;
}

struct LatitudeTerms { Ball difference, sine_difference; };

__device__ inline LatitudeTerms latitude_terms(Ball a, Ball b, ReducedLatitude from, ReducedLatitude to) {
  const Ball first = absolute(a), second = absolute(b);
  Ball difference = exact(0);
  if (!equal_center(first, second)) {
    const Ball sine1 = geodetic_sine(a), sine2 = geodetic_sine(b);
    const Ball q1 = subtract(exact(1), multiply(eccentricity(), square(sine1)));
    const Ball q2 = subtract(exact(1), multiply(eccentricity(), square(sine2)));
    difference = divide(multiply(square(subtract(exact(1), wgs84_flattening())),
        multiply(geodetic_sine(add(first, second)), geodetic_sine(subtract(first, second)))), multiply(q1, q2));
  }
  const bool north = b.center.hi > 0 || (b.center.hi == 0 && b.center.lo > 0);
  Ball sine_difference = equal_center(a, b) ? exact(0) : north ? subtract(to.sine, from.sine) :
      divide(difference, add(absolute(from.sine), absolute(to.sine)));
  // |d sin(beta)/d phi| <= 1/(1-f)^2 < 2 also bounds underflowed differences.
  const double bound = __dmul_ru(2., magnitude(degree_radians(subtract(b, a))));
  if (sine_difference.error > bound) sine_difference = {{0, 0}, bound};
  return {difference, sine_difference};
}

static __device__ __noinline__ Ball canonical_inverse(
    ReducedLatitude from, ReducedLatitude to, Ball difference, Ball sine_difference,
    Ball lambda, bool equator, double target, bool comparison, double angle) {
  DD low{equator ? 0. : -1., 0}, high{1, 0};
  Ball best{{10500000., 0}, 10500000.};
  const auto measure = [&](DD fraction, Ball& residual) {
    const auto arc=evaluate_arc(from, to, difference, sine_difference, Ball{fraction, 0}, equator);
    residual=subtract(lambda,arc.longitude);
    Ball result=arc.distance;
    // Canonical first-intersection paths minimize for their own longitude.
    result.error = __dadd_ru(result.error,
        __dmul_ru(__dmul_ru(6378137.,magnitude(to.cosine)), magnitude(residual)));
    return result;
  };
  if (!comparison) {
    // Only the directed residual can narrow the azimuth bracket.
    const DD fraction{fmax(low.hi, fmin(high.hi, angle)), 0};
    Ball residual;
    const Ball first = measure(fraction, residual);
    if (first.error <= target) return first;
    if (first.error < best.error) best=first;
    const int side = positive(residual) ? 1 : positive(negate(residual)) ? -1 : 0;
    if (side > 0) low = fraction;
    else if (side < 0) high = fraction;
    DD& near = side > 0 ? low : high;
    DD& far = side > 0 ? high : low;
    const auto below = [](DD x, DD y) { return x.hi < y.hi || (x.hi == y.hi && x.lo < y.lo); };
    // The binary64 seed leaves a longitude residual of a few 2^-52 rad, so an
    // unclipped seed lies within 2^-40 of the root wherever the longitude moves
    // faster than 2^-10 rad per unit fraction. Growth by 16 limits the walk
    // to 11 trials. Every trial is an enclosure.
    for (double step = 0x1p-40; side != 0 && fraction.hi == angle && step < 2; step *= 16) {
      const DD trial = num::two_sum(fraction.hi, side * step);
      if (!(side > 0 ? below(trial, far) : below(far, trial))) break;
      const Ball distance = measure(trial, residual);
      if (distance.error <= target) return distance;
      if (distance.error < best.error) best = distance;
      const Ball directed = side > 0 ? residual : negate(residual);
      if (positive(directed)) near = trial;
      else {
        if (positive(negate(directed))) far = trial;
        break;
      }
    }
  }
  for (int iteration = 0; iteration < 128; ++iteration) {
    bool advanced = false;
    for (int trial = 0; trial < 3; ++trial) {
      const double weight = trial == 0 ? .5 : trial == 1 ? .25 : .75;
      const DD middle = num::add(num::mul(low, 1 - weight), num::mul(high, weight));
      if ((middle.hi == low.hi && middle.lo == low.lo) || (middle.hi == high.hi && middle.lo == high.lo)) continue;
      Ball residual;
      const Ball distance = measure(middle, residual);
      if (distance.error < best.error) best = distance;
      if (comparison ? sign(subtract(exact(target), distance)) != PointWithin::refine : distance.error <= target)
        return distance;
      if (positive(residual)) low = middle;
      else if (positive(negate(residual))) high = middle;
      else continue;
      advanced = true;
      break;
    }
    if (!advanced) break;
  }
  return best;
}

static __device__ __noinline__ Ball ellipsoid_enclosure(Point a, Point b, double target, bool comparison) {
  Ball first = exact(a.latitude), second = exact(b.latitude);
  canonical_latitudes(first, second);
  a.latitude = first.center.hi;
  b.latitude = second.center.hi;
  const ReducedLatitude from = reduced_latitude(first), to = reduced_latitude(second);
  const Ball lambda = degree_radians(wrapped_longitude(a, b));
  const LatitudeTerms terms = latitude_terms(exact(a.latitude), exact(b.latitude), from, to);
  double angle = 0;
  if (!comparison) {
    Trig seed;
    const Ball degrees = wrapped_longitude(a, b);
    spheroidal(a, b, degrees.center.hi, &seed);
    angle = atan2(-seed.cosine, seed.sine) / (pi * .5);
  }
  return canonical_inverse(from, to, terms.difference, terms.sine_difference, lambda,
                           a.latitude == 0 && b.latitude == 0, target, comparison, angle);
}

__device__ inline PointWithin ellipsoid_general(Point a, Point b, double radius) {
  return sign(subtract(exact(radius), ellipsoid_enclosure(a, b, radius, true)));
}

__device__ inline Ball ellipsoid_ball(Point a, Point b, double requested_error) {
  const Ball longitude = wrapped_longitude(a, b);
  if (a.latitude == b.latitude &&
      ((longitude.center.hi == 0 && longitude.center.lo == 0) || fabs(a.latitude) == 90)) return exact(0);
  Ball result = ellipsoid_axis_length(a, b, longitude, 0);
  const Ball equator = equatorial_enclosure(a, b, longitude, 0);
  if (equator.error < result.error) result = equator;
  if (!(result.error <= requested_error)) {
    const Ball general = ellipsoid_enclosure(a, b, requested_error, false);
    if (general.error < result.error) result = general;
  }
  return result;
}

/** Enclose WGS84 distance in meters over the full product of the input Balls.
 * Centers are finite double-double degrees, longitudes in [-180,180], latitudes
 * in [-90,90]; errors are finite and nonnegative and latitude enclosures remain
 * in [-90,90]. Longitude enclosures may cross the dateline. The result retains
 * its double-double center. requested_error guides refinement, never the bound.
 * Invalid inputs or unresolved conditioning return the global distance Ball
 * 10500000 +/- 10500000 meters. No allocation or synchronization.
 */
static __device__ __noinline__ Ball ellipsoid_ball(PrecisePoint a, PrecisePoint b, double requested_error) {
  const Ball global{{10500000, 0}, 10500000};
  double uncertainty = 0;
  Ball* coordinates[] = {&a.longitude, &a.latitude, &b.longitude, &b.latitude};
  for (int i = 0; i < 4; ++i) {
    Ball& x = *coordinates[i];
    if (!isfinite(x.center.hi) || !isfinite(x.center.lo) || !isfinite(x.error) || x.error < 0) return global;
    x.center = num::two_sum(x.center.hi, x.center.lo);
    Ball domain = absolute(Ball{x.center, 0});
    if (i % 2) domain.error = x.error;
    if (sign(subtract(exact(i % 2 ? 90 : 180), domain)) != PointWithin::within) return global;
    uncertainty = __dadd_ru(uncertainty, x.error);
    x.error = 0;
  }
  // M(phi), N(phi) cos(phi) <= a/(1-f) < 6400000 m/rad. Move each
  // endpoint along a meridian and parallel, then use the triangle inequality.
  const auto motion = [](double degrees) {
    return magnitude(multiply(degree_radians(exact(degrees)), exact(6400000)));
  };
  const double input_error = motion(uncertainty);
  const Point rounded_a{a.longitude.center.hi, a.latitude.center.hi};
  const Point rounded_b{b.longitude.center.hi, b.latitude.center.hi};
  Ball result;
  const auto rounded = [&]() {
    Ball value = ellipsoid_ball(rounded_a, rounded_b, requested_error);
    double displacement = 0;
    for (int i = 0; i < 4; ++i) displacement = __dadd_ru(displacement, fabs(coordinates[i]->center.lo));
    value.error = __dadd_ru(value.error, motion(displacement));
    return value;
  };
  Ball lambda = subtract(b.longitude, a.longitude);
  if (lambda.center.hi < 0 || (lambda.center.hi == 0 && lambda.center.lo < 0)) lambda = negate(lambda);
  if (positive(subtract(lambda, exact(180)))) lambda = subtract(exact(360), lambda);
  // A branch-straddling arithmetic enclosure cannot be treated as a signed
  // angular separation. The rounded inverse plus endpoint motion encloses on every branch.
  if (!positive(lambda) || !positive(subtract(exact(180), lambda)) ||
      equal_center(absolute(a.latitude), exact(90)) || equal_center(absolute(b.latitude), exact(90)) ||
      (equal_center(a.latitude, exact(0)) && equal_center(b.latitude, exact(0)))) {
    result = rounded();
  } else {
    canonical_latitudes(a.latitude, b.latitude);
    const ReducedLatitude from = reduced_latitude(a.latitude), to = reduced_latitude(b.latitude);
    const LatitudeTerms terms = latitude_terms(a.latitude, b.latitude, from, to);
    // Binary64 coordinates provide only a trial azimuth; the enclosed residual
    // alone admits a bracket update or a returned distance.
    Trig seed;
    const Point seed_a{0, a.latitude.center.hi}, seed_b{lambda.center.hi, b.latitude.center.hi};
    spheroidal(seed_a, seed_b, lambda.center.hi, &seed);
    const double angle = atan2(-seed.cosine, seed.sine) / (pi * .5);
    result = canonical_inverse(from, to, terms.difference, terms.sine_difference, degree_radians(lambda),
                               false, requested_error, false, angle);
  }
  result.error = __dadd_ru(result.error, input_error);
  return isfinite(result.center.hi) && isfinite(result.center.lo) && isfinite(result.error) &&
         result.error < global.error ? result : global;
}

}  // namespace cugeo_geometry_cuda::geography::threshold

namespace cugeo_geometry_cuda::geography {

struct PointDistanceBounds { double lower, upper; };

/** Enclose mathematical WGS84 ellipsoid Point distance in meters.
 * Points are finite normalized longitude/latitude degrees. A finite nonnegative
 * requested_error asks the shared inverse to narrow its absolute error; it is
 * not a guarantee on returned width. Bounds always contain the distance, with
 * [0,21000000] as a conservative fallback. No allocation or synchronization.
 */
__device__ inline PointDistanceBounds point_distance_bounds(Point a, Point b, double requested_error) {
  using namespace threshold;
  const Ball result = ellipsoid_ball(a, b, requested_error);
  if (!isfinite(result.error)) return {0, 21000000};
  return {fmax(0., threshold::lower(result)),
          fmin(21000000., __dadd_ru(__dadd_ru(result.center.hi, result.center.lo), result.error))};
}

}  // namespace cugeo_geometry_cuda::geography
