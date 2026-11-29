// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "point_geography.cuh"
#include "rounded_trig.cuh"

namespace cugeo_geometry_cuda::geography {

enum class PointWithin { outside, within, refine };

namespace threshold {
namespace num = geometry::rounded_trig;
using num::DD;

// Encloses the real value by center.hi + center.lo +/- error.
struct Ball { DD center; double error; };

__device__ inline Ball exact(double x) { return {{x, 0}, 0}; }
__device__ inline Ball negate(Ball x) { return {num::neg(x.center), x.error}; }
__device__ inline double magnitude(Ball x) {
  return __dadd_ru(__dadd_ru(fabs(x.center.hi), fabs(x.center.lo)), x.error);
}

__device__ inline Ball insert(Ball a, double b) {
  const DD s = num::two_sum(a.center.hi, b);
  const DD t = num::two_sum(a.center.lo, s.lo);
  const DD u = num::two_sum(s.hi, t.hi);
  return {u, __dadd_ru(a.error, fabs(t.lo))};
}

__device__ inline Ball add(Ball a, Ball b) {
  Ball result = insert(insert(a, b.center.hi), b.center.lo);
  result.error = __dadd_ru(result.error, b.error);
  return result;
}

__device__ inline Ball subtract(Ball a, Ball b) { return add(a, negate(b)); }

__device__ inline Ball multiply(Ball a, Ball b) {
  Ball result = exact(0);
  const double av[] = {a.center.hi, a.center.lo};
  const double bv[] = {b.center.hi, b.center.lo};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      const DD p = num::two_prod(av[i], bv[j]);
      result = insert(insert(result, p.hi), p.lo);
      // The FMA product residual can round only in the subnormal range.
      result.error = __dadd_ru(result.error, 0x1p-1074);
    }
  }
  const double ac = __dadd_ru(fabs(a.center.hi), fabs(a.center.lo));
  result.error = __dadd_ru(result.error,
      __dadd_ru(__dmul_ru(ac, b.error), __dmul_ru(magnitude(b), a.error)));
  return result;
}

__device__ inline Ball square(Ball x) { return multiply(x, x); }

__device__ inline Ball scale(Ball x, int exponent) {
  return {{ldexp(x.center.hi, exponent), ldexp(x.center.lo, exponent)}, ldexp(x.error, exponent)};
}

__device__ inline PointWithin sign(Ball x) {
  const DD low = num::two_sum(x.center.hi, __dsub_rd(x.center.lo, x.error));
  if (low.hi > 0 || (low.hi == 0 && low.lo >= 0)) return PointWithin::within;
  const DD high = num::two_sum(x.center.hi, __dadd_ru(x.center.lo, x.error));
  if (high.hi < 0 || (high.hi == 0 && high.lo < 0)) return PointWithin::outside;
  return PointWithin::refine;
}

__device__ inline double lower(Ball x) {
  return __dsub_rd(__dadd_rd(x.center.hi, x.center.lo), x.error);
}

__device__ inline bool positive(Ball x) { return lower(x) > 0; }
__device__ inline Ball absolute(Ball x) {
  return x.center.hi < 0 || (x.center.hi == 0 && x.center.lo < 0) ? negate(x) : x;
}

__device__ inline Ball divide(Ball a, Ball b) {
  Ball denominator = absolute(b);
  const double minimum = lower(denominator);
  if (!(minimum > 0)) return {{0, 0}, double(INFINITY)};
  Ball quotient = exact(a.center.hi / b.center.hi);
  Ball residual = subtract(a, multiply(b, quotient));
  quotient = insert(quotient, residual.center.hi / b.center.hi);
  residual = subtract(a, multiply(b, quotient));
  quotient.error = __ddiv_ru(magnitude(residual), minimum);
  return quotient;
}

// |sqrt(x) - q| = |x - q*q| / (sqrt(x) + q) <= |x - q*q| / q.
__device__ inline Ball square_root(Ball x) {
  if (x.center.hi == 0 && x.center.lo == 0 && x.error == 0) return exact(0);
  Ball root = exact(sqrt(fmax(0., x.center.hi)));
  if (!(root.center.hi > 0)) return {{0, 0}, __dsqrt_ru(magnitude(x))};
  const Ball residual = subtract(x, square(root));
  root = insert(root, residual.center.hi / (2 * root.center.hi));
  const double minimum = lower(root);
  if (!(minimum > 0)) return {{0, 0}, double(INFINITY)};
  root.error = __ddiv_ru(magnitude(subtract(x, square(root))), minimum);
  return root;
}

__device__ inline Ball radians_pi() {
  return {{0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53}, 0x1p-105};
}

__device__ inline Ball wgs84_flattening() {
  return divide(exact(1000000000), exact(298257223563.));
}

__device__ inline Ball eccentricity() {
  const Ball f = wgs84_flattening();
  return multiply(f, subtract(exact(2), f));
}

__device__ inline Ball half_degrees() {
  return {{0x1.1df46a2529d39p-7, 0x1.5c1d8becdd291p-63}, 0x1p-115};
}

__device__ inline Ball sphere_inverse_diameter() {
  return {{0x1.51123af276ecfp-24, 0x1.8e21b07cc337cp-79}, 0x1p-131};
}

__device__ inline Ball sphere_maximum() {
  return {{0x1.31680a5a2bfcap+24, 0x1.8f10f6c6aff23p-31}, 0x1p-83};
}

__device__ inline Ball wrapped_longitude(Point a, Point b) {
  Ball x{num::two_sum(b.longitude, -a.longitude), 0};
  if (x.center.hi < 0) x = negate(x);
  if (x.center.hi > 180 || (x.center.hi == 180 && x.center.lo > 0))
    x = subtract(exact(360), x);
  return x;
}

// sin(x)/x for |x| < 2, including the limit at zero.
static __device__ __noinline__ Ball sinc(Ball x) {
  const double upper = magnitude(x);
  if (upper < 0x1p-128) return {{1, 0}, 0x1p-256};
  const Ball z = square(x);
  auto coefficient = [](int k) {
    const DD c = num::sin_coefficient(k);
    return Ball{c, k == 0 ? 0 : fabs(nextafter(c.lo, double(INFINITY)) - c.lo)};
  };
  Ball p = coefficient(15);
  for (int k = 14; k >= 0; --k) p = add(multiply(p, z), coefficient(k));
  double tail = 1;
  const double zmax = magnitude(z);
  for (int k = 0; k < 16; ++k) tail = __dmul_ru(tail, zmax);
  // Alternating-series remainder <= |x|^32/33!, and 33! > 2^122.
  p.error = __dadd_ru(p.error, __dmul_ru(tail, 0x1p-122));
  return p;
}

struct SineCosine { Ball sine, cosine; };

// Taylor enclosures after a pi/2 reduction; the chosen integer need not be exact.
static __device__ __noinline__ SineCosine sin_cos(Ball x) {
  if (!(fabs(x.center.hi) < 128)) return {{{0, 0}, double(INFINITY)}, {{0, 0}, double(INFINITY)}};
  const int k = int(rint(x.center.hi * 0x1.45f306dc9c883p-1));
  const Ball r = subtract(x, multiply(radians_pi(), exact(k * .5)));
  if (!(magnitude(r) < 2)) return {{{0, 0}, double(INFINITY)}, {{0, 0}, double(INFINITY)}};
  const Ball z = square(r);
  auto coefficient = [](int j) {
    const DD c = num::cos_coefficient(j);
    return Ball{c, j < 2 ? 0 : fabs(nextafter(c.lo, double(INFINITY)) - c.lo)};
  };
  Ball c = coefficient(15);
  for (int j = 14; j >= 0; --j) c = add(multiply(c, z), coefficient(j));
  double tail = 1;
  for (int j = 0; j < 16; ++j) tail = __dmul_ru(tail, magnitude(z));
  c.error = __dadd_ru(c.error, __dmul_ru(tail, 0x1p-117));
  const Ball s = multiply(r, sinc(r));
  switch ((k % 4 + 4) % 4) {
    case 0: return {s, c};
    case 1: return {c, negate(s)};
    case 2: return {negate(s), negate(c)};
    default: return {negate(c), s};
  }
}

// y is mathematically nonnegative; the result encloses the angle in [0, pi].
static __device__ __noinline__ Ball arc_angle(Ball y, Ball x) {
  const double estimate = atan2(fmax(0., y.center.hi), x.center.hi);
  SineCosine trig = sin_cos(exact(estimate));
  Ball cross = subtract(multiply(y, trig.cosine), multiply(x, trig.sine));
  Ball dot = add(multiply(x, trig.cosine), multiply(y, trig.sine));
  const Ball correction = divide(cross, dot);
  if (!positive(dot) || !(magnitude(correction) < .25)) return {{0, 0}, double(INFINITY)};
  Ball angle = add(exact(estimate), correction);
  angle.error = 0;
  trig = sin_cos(angle);
  cross = subtract(multiply(y, trig.cosine), multiply(x, trig.sine));
  dot = add(multiply(x, trig.cosine), multiply(y, trig.sine));
  const double minimum = lower(dot);
  if (!(minimum > 0)) return {{0, 0}, double(INFINITY)};
  // Positive dot fixes the branch; |atan(cross/dot)| <= |cross|/dot.
  angle.error = __ddiv_ru(magnitude(cross), minimum);
  return angle;
}

__device__ inline Ball sine_degrees(Ball degrees, int exponent) {
  const Ball angle = multiply(degrees, half_degrees());
  return multiply(multiply(scale(degrees, exponent), half_degrees()), sinc(angle));
}

__device__ inline Ball latitude_cosine(double latitude) {
  if (latitude == 0) return exact(1);
  if (fabs(latitude) == 90) return exact(0);
  return sine_degrees(multiply(Ball{num::two_sum(90, -fabs(latitude)), 0}, exact(2)), 0);
}

__device__ inline int comparison_scale(Ball latitude, Ball longitude, double radius) {
  int exponent = ilogb(radius) - 16;
  if (latitude.center.hi != 0) exponent = max(exponent, ilogb(fabs(latitude.center.hi)));
  if (longitude.center.hi != 0) exponent = max(exponent, ilogb(fabs(longitude.center.hi)));
  return exponent < 0 ? min(-exponent, 1074) : 0;
}

}  // namespace threshold
}  // namespace cugeo_geometry_cuda::geography
