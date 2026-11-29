// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "utm_trigonometry_table.cuh"

struct angle_pair final { double hi, lo; };

__device__ __forceinline__ angle_pair angle_sum(double a, double b) noexcept {
  const double s = __dadd_rn(a, b), v = __dsub_rn(s, a);
  return {s, __dadd_rn(__dsub_rn(a, __dsub_rn(s, v)), __dsub_rn(b, v))};
}

__device__ __forceinline__ angle_pair angle_add(angle_pair a, double b) noexcept {
  const auto s = angle_sum(a.hi, b);
  return angle_sum(s.hi, __dadd_rn(a.lo, s.lo));
}

__device__ __forceinline__ angle_pair angle_product(double a, double b) noexcept {
  const double h = __dmul_rn(a, b);
  return {h, fma(a, b, -h)};
}

// c + z*t for a two-word c with |z*t| < |c|, keeping the rounding of c + q.
__device__ __forceinline__ angle_pair series_head(double c, double c_tail, double z, double t) noexcept {
  const double q = __dmul_rn(z, t), s = __dadd_rn(c, q);
  return {s, __dadd_rn(__dadd_rn(__dsub_rn(c, s), q), c_tail)};
}

__device__ __forceinline__ angle_pair series_product(angle_pair a, angle_pair b) noexcept {
  const auto p = angle_product(a.hi, b.hi);
  return {p.hi, __dadd_rn(p.lo, fma(a.hi, b.lo, __dmul_rn(a.lo, b.hi)))};
}

// r = x - k*pi/2 as rh + rl, |rh| <= pi/4, for |x| <= utm_sincos_limit;
// quadrant = k mod 4. |rh + rl - r| <= 2^-104 |rh|.
struct reduced_angle final { double hi, lo; int quadrant; };

__device__ __forceinline__ reduced_angle reduce_quadrant(double x) noexcept {
  // One rounding of x*2/pi into the integer lane of 1.5*2^52 gives k, |k| <= 3,
  // and leaves k in the low word.
  const double shifted = fma(x, 2 / pi, 0x1.8p52);
  const double k = __dsub_rn(shifted, 0x1.8p52);
  // pi/2 = pi/2 (binary64) + middle + low within 2^-150, middle with 50
  // significant bits. For k != 0, x and k*(pi/2) are multiples of 2^-53 that
  // differ by less than 1, so r1 is exact; t = k*middle is exact, and r1 is 0
  // or at least |t|, so the fast two-sum below is exact.
  const double r1 = fma(-k, pi / 2, x);
  const double t = __dmul_rn(k, utm_half_pi_middle);
  const double rh = __dsub_rn(r1, t);
  return {rh, fma(-k, utm_half_pi_low, __dsub_rn(__dsub_rn(r1, rh), t)),
          __double2loint(shifted)};
}

// sin(a + e) = S cos e + C sin e and cos(a + e) = C cos e - S sin e for
// |r| = a + e <= pi/4 + 2^-50, a = j/128 the node nearest |r.hi|, S + sl and
// C + cl its two-word sine and cosine, e = d + dl with d = |r.hi| - a exact,
// |d| <= 2^-8. u ~ sin e - d and v ~ cos e - 1 to first order in dl.
struct node_expansion final { double sh, sl, ch, cl, d, u, v; };

__device__ __forceinline__ node_expansion expand_node(reduced_angle r) noexcept {
  const double m = fabs(r.hi), dl = r.hi < 0 ? -r.lo : r.lo;
  const double shifted = fma(m, 128., 0x1.8p52);
  const double* node = utm_angle_nodes[__double2loint(shifted)];
  // Sterbenz: m lies within 2^-8 of a = j/128 >= 2^-7, or a = 0.
  const double d = __dsub_rn(m, __dmul_rn(__dsub_rn(shifted, 0x1.8p52), 0x1p-7));
  const double z = __dmul_rn(d, d);
  const double s3 = __dmul_rn(__dmul_rn(d, z), fma(fma(z, utm_node_sine[2], utm_node_sine[1]), z, utm_node_sine[0]));
  const double c2 = __dmul_rn(z, fma(fma(z, utm_node_cosine[2], utm_node_cosine[1]), z, utm_node_cosine[0]));
  return {node[0], node[1], node[2], node[3], d, fma(dl, c2, __dadd_rn(dl, s3)), fma(-dl, d, c2)};
}

// sin|r| within 1.5 ulp and cos r within 0.51 ulp: the terms after S and C
// carry one rounding of at most 2^-53 |C d| <= 2^-61, which reaches 1 ulp of
// sin|r| only near |r| = 2^-8, and the omitted cl d and sl d are below 2^-62.
__device__ __forceinline__ void node_estimate(const node_expansion& n, double* sine, double* cosine) noexcept {
  *sine = __dadd_rn(n.sh, fma(n.ch, n.d, fma(n.ch, n.u, fma(n.sh, n.v, n.sl))));
  *cosine = __dadd_rn(n.ch, fma(-n.sh, n.d, fma(n.ch, n.v, fma(-n.sh, n.u, n.cl))));
}

// sin|r| and cos r correctly rounded, or false. s + s_lo and c + c_lo lie
// within utm_node_error of the exact values, relative to s and c. The bound
// is largest at j = 1, where S <= 2 sin|r|: the roundings of c2 and v, scaled
// by S, contribute about 2^-67; of s3, 2^-69.6; of the remaining fma and sums,
// 2^-70; the table pairs 2^-98, Taylor truncation 2^-78 and terms of second
// order in dl 2^-100. The generator checks the bound by emulation at every
// node. For a head h, low word lo and B >= E h, the exact value lies in
// [h + lo - B, h + lo + B], so RN(h + RD(lo - B)) <= RN(exact) <=
// RN(h + RU(lo + B)) because RN is monotone; when the ends agree for both
// results, they are the rounded exact values, else this returns false.
__device__ __forceinline__ bool node_sincos(const node_expansion& n, double* sine, double* cosine) noexcept {
  // |C d| <= 2^-8 <= S for j >= 1, S = 0 for j = 0, and C > 2|S d|, so both
  // fast two-sums are exact.
  const auto p = angle_product(n.ch, n.d), q = angle_product(n.sh, n.d);
  const double s = __dadd_rn(n.sh, p.hi), c = __dsub_rn(n.ch, q.hi);
  const double s_lo = __dadd_rn(__dadd_rn(__dsub_rn(n.sh, s), p.hi),
                                __dadd_rn(p.lo, fma(n.ch, n.u, fma(n.sh, n.v, fma(n.cl, n.d, n.sl)))));
  const double c_lo = __dadd_rn(__dsub_rn(__dsub_rn(n.ch, c), q.hi),
                                __dsub_rn(fma(n.ch, n.v, fma(-n.sh, n.u, fma(-n.sl, n.d, n.cl))), q.lo));
  // fma(h, E, 2^-1060) >= E h plus the absolute rounding of subnormal terms.
  const double bs = fma(s, utm_node_error, 0x1p-1060), bc = fma(c, utm_node_error, 0x1p-1060);
  const double s0 = __dadd_rn(s, __dadd_rd(s_lo, -bs)), s1 = __dadd_rn(s, __dadd_ru(s_lo, bs));
  const double c0 = __dadd_rn(c, __dadd_rd(c_lo, -bc)), c1 = __dadd_rn(c, __dadd_ru(c_lo, bc));
  *sine = s0;
  *cosine = c0;
  return s0 == s1 && c0 == c1;
}

// sin and cos of |r| <= pi/4 + 2^-50 by the Taylor series in r^2. The two-word
// value before the final rounding is within about 2^-59 relative of the exact
// one at |r| = pi/4, and the bound falls with r^4. sin carries the sign of r.hi.
__device__ __forceinline__ void series_sincos(reduced_angle r, double* sine, double* cosine) noexcept {
  const double rh = r.hi, rl = r.lo;
  // Truncated below 2^-67 relative. z is exact in two words; the r^3 and r^2,
  // r^4 terms and the final sums run in two words, the remaining terms in
  // binary64.
  const auto z = angle_product(rh, rh);
  double ts = utm_sine_taylor[8], tc = utm_cosine_taylor[7];
#pragma unroll
  for (int j = 7; j >= 1; --j) ts = fma(ts, z.hi, utm_sine_taylor[j]);
#pragma unroll
  for (int j = 6; j >= 1; --j) tc = fma(tc, z.hi, utm_cosine_taylor[j]);
  const auto s = series_head(utm_sine_taylor[0], utm_sine_taylor_tail, z.hi, ts);
  const auto h = series_head(utm_cosine_taylor[0], utm_cosine_taylor_tail, z.hi, tc);
  const auto p = angle_product(z.hi, h.hi);
  const double eh = __dadd_rn(-.5, p.hi);
  const angle_pair e{eh, __dadd_rn(__dadd_rn(__dsub_rn(-.5, eh), p.hi),
                                   __dadd_rn(p.lo, fma(z.hi, h.lo, __dmul_rn(z.lo, h.hi))))};
  // sin(r) = r + r*z*s and cos(r) = 1 + z*e; |r*z*s| < |r|/9, |z*e| < 1/3.
  const auto ys = series_product(z, s), yc = series_product(z, e);
  const auto w = angle_product(rh, ys.hi);
  const double sh = __dadd_rn(rh, w.hi), ch = __dadd_rn(1., yc.hi);
  const double sl = __dadd_rn(__dadd_rn(__dsub_rn(rh, sh), w.hi), fma(rh, ys.lo, w.lo));
  const double cl = __dadd_rn(__dadd_rn(__dsub_rn(1., ch), yc.hi), yc.lo);
  // First order in rl, since rl^2 < 2^-106 r^2. sin(r) has the sign of rh,
  // which the sum loses only for rh = -0.
  *sine = copysign(__dadd_rn(sh, fma(rl, ch, sl)), rh);
  *cosine = __dadd_rn(ch, fma(-rl, sh, cl));
}

// sin(x) and cos(x) of the exact binary64 x. For |x| <= utm_sincos_limit
// and rounded, they are node_sincos's results where it decides them, which
// are correctly rounded, else series_sincos's, which are correctly rounded
// except within about 2^-59 relative of a rounding midpoint. Without rounded,
// they are node_estimate's, both within 1.5 ulp; the one taken from cos r,
// the cosine in even quadrants and the sine in odd ones, within 0.51 ulp.
// Larger |x| and
// non-finite x take CUDA sincos (<= 2 ulp; NaN for NaN and infinities).
// sin(-x) == -sin(x), cos(-x) == cos(x) and sin(+-0) == +-0 bitwise. No
// rounding depends on FMA contraction.
__device__ __forceinline__ void precise_sincos(double x, double* sine, double* cosine,
                                               bool rounded = true) noexcept {
  if (!(fabs(x) <= utm_sincos_limit)) {
    sincos(x, sine, cosine);
    return;
  }
  const auto r = reduce_quadrant(x);
  const auto n = expand_node(r);
  double sin_r, cos_r;
  if (!rounded) node_estimate(n, &sin_r, &cos_r);
  else if (!node_sincos(n, &sin_r, &cos_r)) series_sincos(r, &sin_r, &cos_r);
  sin_r = copysign(sin_r, r.hi);
  const double a = r.quadrant & 1 ? cos_r : sin_r, b = r.quadrant & 1 ? sin_r : cos_r;
  *sine = r.quadrant & 2 ? -a : a;
  *cosine = (r.quadrant + 1) & 2 ? -b : b;
}

__device__ __forceinline__ angle_pair angle_dot(
    double a, double b, const double* row, bool difference) noexcept {
  auto p = angle_product(difference ? b : a, row[2]);
  const auto q = angle_product(difference ? a : b, row[0]);
  const double sign = difference ? -1. : 1.;
  p = angle_add(p, sign * q.hi);
  p = angle_add(p, sign * q.lo);
  p = angle_add(p, __dmul_rn(difference ? b : a, row[3]));
  return angle_add(p, sign * __dmul_rn(difference ? a : b, row[1]));
}

__device__ __forceinline__ bool normal_magnitude(double value) noexcept {
  return isfinite(value) && fabs(value) >= 0x1p-1022;
}

// Requires finite nonzero inputs. On success, exact reversible scaling places
// a in [1/2,1) and b in [DBL_MIN,a].
__device__ __forceinline__ bool normalize_magnitudes(
    double x, double y, double* a, double* b, int* exponent) noexcept {
  const double major = fmax(fabs(x), fabs(y)), minor = fmin(fabs(x), fabs(y));
  *a = frexp(major, exponent);
  *b = scalbn(minor, -*exponent);
  return normal_magnitude(*b) && scalbn(*b, *exponent) == minor;
}

__device__ __forceinline__ bool latitude_denominator_ok(double value) noexcept {
  return isfinite(value) && value >= .25 && value <= 2.;
}

__device__ __forceinline__ bool latitude_head_ok(double value) noexcept {
  return isfinite(value) && fabs(value) <= 0x1p-6 - 0x1p-55;
}

__device__ __forceinline__ bool latitude_tail_ok(double value) noexcept {
  return isfinite(value) && fabs(value) <= 0x1p-56;
}

__device__ __forceinline__ bool latitude_result_ok(double value) noexcept {
  return isfinite(value) && value > 0 && value <= pi;
}

// Exact reversible scaling places a in [1/2,1) and b in [DBL_MIN,a].
// forward_hypot's squared operands then neither overflow nor jointly underflow.
__device__ __forceinline__ double inverse_hypot(double x, double y) noexcept {
  if (!isfinite(x) || !isfinite(y) || x == 0 || y == 0) return hypot(x, y);
  int exponent;
  double a, b;
  if (!normalize_magnitudes(x, y, &a, &b, &exponent)) return hypot(x, y);
  const double root = forward_hypot(a, b, false), value = scalbn(root, exponent);
  if (!normal_magnitude(value) || scalbn(value, -exponent) != root) return hypot(x, y);
  return value;
}

// Returns a positive-angle expansion in radians, or false for native atan2.
// With binary64 RN/FMA and gradual underflow, reversible normalization and the
// guarded N/D and quotient imply |angle-exact atan2(|y|,x)| < 2^-66 before
// scalar rounding. Table pairs err by <=2^-106; compensated dots and quotient
// contribute <=128u^2+64eta and <=4096u^2+2048eta. The greatest node k/128
// leaves |q0|<R=1/64, |q1|<=8uR. Always evaluating the degree-13 residual gives
// E<=16uR^3+R^15/15+8192u^2+8208eta <6.776264e-21, u=2^-53, eta=2^-1074.
// Absolute RN floors cover zero/subnormal square, cubic and tail results.
// This conditional bound does not promise universal correctly rounded output.
__device__ __forceinline__ bool latitude_angle(
    double y, double x, angle_pair* angle) noexcept {
  if (!isfinite(x) || !isfinite(y) || x == 0 || y == 0) return false;
  const bool swap = fabs(y) > fabs(x);
  int exponent;
  double a, b;
  if (!normalize_magnitudes(x, y, &a, &b, &exponent)) return false;
  const double ratio = __ddiv_rn(b, a);
  int low = 0, high = 100;
  while (low < high) {
    const int k = (low + high + 1) / 2;
    if (__dmul_rn(ratio, utm_angle_nodes[k][2]) >= utm_angle_nodes[k][0]) low = k;
    else high = k - 1;
  }
  const auto row = utm_angle_nodes[low];
  const auto n = angle_dot(a, b, row, true), d = angle_dot(a, b, row, false);
  if (!isfinite(n.hi) || !isfinite(n.lo) || !isfinite(d.lo) ||
      !latitude_denominator_ok(d.hi)) return false;
  const double q0 = __ddiv_rn(n.hi, d.hi);
  if (!latitude_head_ok(q0)) return false;
  const double e0 = fma(-q0, d.hi, n.hi);
  const double e1 = __dsub_rn(__dadd_rn(e0, n.lo), __dmul_rn(q0, d.lo));
  const double q1 = __ddiv_rn(e1, d.hi);
  if (!latitude_tail_ok(q1)) return false;
  const double z = __dmul_rn(q0, q0);
  double h = utm_atan_residual[5];
#pragma unroll
  for (int j = 4; j >= 0; --j) h = fma(h, z, utm_atan_residual[j]);
  const double w = __dmul_rn(__dmul_rn(q0, z), h);
  const double c = __ddiv_rn(q1, __dadd_rn(1., z));
  const unsigned quadrant = x > 0 ? (swap ? 1 : 0) : (swap ? 1 : 2);
  const double sign = x > 0 ? (swap ? -1. : 1.) : (swap ? 1. : -1.);
  auto acc = angle_pair{0., 0.};
  acc = angle_add(acc, quadrant * (pi / 2));
  acc = angle_add(acc, quadrant * utm_half_pi_tail);
  acc = angle_add(acc, sign * (low * (1. / 128)));
  acc = angle_add(acc, sign * q0);
  acc = angle_add(acc, sign * w);
  acc = angle_add(acc, sign * c);
  const double value = __dadd_rn(acc.hi, acc.lo);
  if (!latitude_result_ok(value)) return false;
  *angle = acc;
  return true;
}

__device__ __forceinline__ double latitude_atan2(double y, double x) noexcept {
  angle_pair angle;
  if (!latitude_angle(y, x, &angle)) return atan2(y, x);
  return copysign(__dadd_rn(angle.hi, angle.lo), y);
}
