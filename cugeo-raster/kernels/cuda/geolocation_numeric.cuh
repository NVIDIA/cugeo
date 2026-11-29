// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/raster/geolocation_cuda.h"
#include <cmath>

namespace geolocation_numeric {
enum Reason : uint32_t {
  None, InvalidPrecondition, NonFinite, Underflow, Overflow, Capacity,
  Unsupported, Rounding, WorkLimit
};
__device__ inline bool checked(double value, uint32_t &reason) {
  if (!isfinite(value)) reason = Overflow;
  else if (value != 0.0 && fabs(value) < 0x1p-1022) reason = Underflow;
  return reason == None;
}
__device__ inline bool scalar(BoundsSlot &out, double value, uint32_t &reason) {
  if (!isfinite(value)) { reason = NonFinite; return false; }
  out.len = 0; out.padding = 0;
  if (!checked(value, reason)) return false;
  if (value != 0.0) out.terms[out.len++] = value;
  return true;
}
__device__ inline bool push(BoundsSlot &out, double value, uint32_t cap, uint32_t &reason) {
  if (value == 0.0) return true;
  if (out.len >= cap) { reason = Capacity; return false; }
  out.terms[out.len++] = value;
  return true;
}
__device__ inline bool two_sum(double a, double b, double &sum, double &error, uint32_t &r) {
  sum = a + b;
  if (!checked(sum, r)) return false;
  double bv = sum - a, av = sum - bv;
  double br = b - bv, ar = a - av;
  error = ar + br;
  return checked(bv, r) && checked(av, r) && checked(br, r) && checked(ar, r) && checked(error, r);
}
__device__ inline int least_bit(double value) {
  auto bits = static_cast<unsigned long long>(__double_as_longlong(value)) & ~(1ULL << 63);
  auto significand = (bits & ((1ULL << 52) - 1)) | (1ULL << 52);
  return static_cast<int>((bits >> 52) & 0x7ff) - 1023 - 52 + __ffsll(significand) - 1;
}
__device__ inline bool two_product(double a, double b, double &product, double &error, uint32_t &r) {
  product = error = 0.0;
  if (a == 0.0 || b == 0.0) return true;
  // The residual's exact dyadic grid must remain normal even if the product is normal.
  if (least_bit(a) + least_bit(b) < -1022) { r = Underflow; return false; }
  product = a * b;
  if (!checked(product, r)) return false;
  error = fma(a, b, -product);
  return checked(error, r);
}
// tmp is disjoint from x and all live source operands; only initialized terms are copied.
__device__ inline bool grow(BoundsSlot &x, double value, BoundsSlot &tmp, uint32_t cap, uint32_t &r) {
  tmp.len = 0; tmp.padding = 0;
  for (uint32_t i = 0; i < x.len; ++i) {
    double sum, error;
    if (!two_sum(value, x.terms[i], sum, error, r) || !push(tmp, error, cap, r)) return false;
    value = sum;
  }
  if (!push(tmp, value, cap, r)) return false;
  x.len = tmp.len; x.padding = 0;
  for (uint32_t i = 0; i < tmp.len; ++i) x.terms[i] = tmp.terms[i];
  return true;
}
// out and tmp are distinct from each other and from both immutable operands.
__device__ inline bool add(BoundsSlot &out, const BoundsSlot &a, const BoundsSlot &b,
                           bool subtract, BoundsSlot &tmp, uint32_t cap, uint32_t &r) {
  out.len = 0; out.padding = 0;
  for (uint32_t i = 0; i < a.len; ++i)
    if (!grow(out, a.terms[i], tmp, cap, r)) return false;
  for (uint32_t i = 0; i < b.len; ++i)
    if (!grow(out, subtract ? -b.terms[i] : b.terms[i], tmp, cap, r)) return false;
  return true;
}
__device__ inline bool mul(BoundsSlot &out, const BoundsSlot &a, const BoundsSlot &b,
                           BoundsSlot &tmp, uint32_t cap, uint32_t &r) {
  out.len = 0; out.padding = 0;
  for (uint32_t i = 0; i < a.len; ++i) for (uint32_t j = 0; j < b.len; ++j) {
    double product, error;
    if (!two_product(a.terms[i], b.terms[j], product, error, r) ||
        !grow(out, error, tmp, cap, r) || !grow(out, product, tmp, cap, r)) return false;
  }
  return true;
}
__device__ inline int sign(const BoundsSlot &x) {
  double v = x.len ? x.terms[x.len - 1] : 0.0;
  return (v > 0.0) - (v < 0.0);
}
__device__ inline bool round(const BoundsSlot &value, BoundsSlot &s, BoundsSlot &diff,
                             BoundsSlot &tmp, double *out, uint32_t cap, uint32_t &r) {
  double estimate = 0.0;
  for (uint32_t i = 0; i < value.len; ++i) {
    estimate += value.terms[i];
    if (!checked(estimate, r)) return false;
  }
  if (!scalar(s, estimate, r) || !add(diff, value, s, true, tmp, cap + 1, r)) return false;
  int direction = sign(diff);
  out[0] = out[1] = estimate;
  if (!direction) return true;
  auto bits = static_cast<unsigned long long>(__double_as_longlong(estimate));
  auto next = estimate == 0.0 ? (direction < 0 ? (1ULL << 63) | 1 : 1) :
      ((estimate > 0.0) == (direction > 0) ? bits + 1 : bits - 1);
  double neighbor = __longlong_as_double(next);
  if (!checked(neighbor, r) || !scalar(s, neighbor, r) ||
      !add(diff, value, s, true, tmp, cap + 1, r)) return false;
  if (sign(diff) == direction) { r = Rounding; return false; }
  out[direction > 0 ? 1 : 0] = neighbor;
  return true;
}
// Sixteen caller slots: A/B/C/D=0..3; construction scalars=4..5, last=12; u/bu/du=6..8;
// v/cv/duv=9..11; sums/value=12..13; grow=14; rounding difference=15.
// Rounding reuses dead sum 13 for its scalar; the difference dies before its remainder.
__device__ inline uint32_t world_bounds(const BoundsCell &cell, BoundsSlot *s,
                                        double out[2][2], uint32_t cap = 26) {
  uint32_t r = None;
  for (int k = 0; k < 2; ++k) {
    for (int j = 0; j < 2; ++j)
      if (!scalar(s[4], cell.parameters[k][j], r)) return r;
    if (cell.parameters[k][0] > cell.parameters[k][1]) return InvalidPrecondition;
  }
  for (int k = 0; k < 2; ++k) {
    if (!scalar(s[0], cell.nodes[0][k], r) || !scalar(s[4], cell.nodes[1][k], r) ||
        !add(s[1], s[4], s[0], true, s[14], cap, r) ||
        !scalar(s[4], cell.nodes[2][k], r) || !add(s[2], s[4], s[0], true, s[14], cap, r) ||
        !scalar(s[4], cell.nodes[3][k], r) || !scalar(s[5], cell.nodes[1][k], r) ||
        !add(s[12], s[4], s[5], true, s[14], cap, r) ||
        !add(s[3], s[12], s[2], true, s[14], cap, r)) return r;
    out[k][0] = INFINITY; out[k][1] = -INFINITY;
    for (int i = 0; i < 2; ++i) {
      if (!scalar(s[6], cell.parameters[0][i], r) || !mul(s[7], s[1], s[6], s[14], cap, r) ||
          !mul(s[8], s[3], s[6], s[14], cap, r)) return r;
      for (int j = 0; j < 2; ++j) {
        double corner[2];
        if (!scalar(s[9], cell.parameters[1][j], r) || !mul(s[10], s[2], s[9], s[14], cap, r) ||
            !mul(s[11], s[8], s[9], s[14], cap, r) ||
            !add(s[12], s[0], s[7], false, s[14], cap, r) ||
            !add(s[13], s[12], s[10], false, s[14], cap, r) ||
            !add(s[12], s[13], s[11], false, s[14], cap, r) ||
            !round(s[12], s[13], s[15], s[14], corner, cap, r)) return r;
        out[k][0] = fmin(out[k][0], corner[0]);
        out[k][1] = fmax(out[k][1], corner[1]);
      }
    }
  }
  return None;
}
} // namespace geolocation_numeric
