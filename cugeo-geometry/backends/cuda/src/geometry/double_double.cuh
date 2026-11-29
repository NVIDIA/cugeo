// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the engine's error-free transformations and double-double
// arithmetic, in binary64 rounded to nearest even. Dd is the unevaluated sum
// hi + lo.
// - two_sum(a, b): hi = fl(a + b), and hi + lo == a + b exactly when none
//   of its six operations overflows, whatever the operands' magnitudes,
//   subnormals included; lo is +0 when fl(a + b) is exact. Every operation
//   feeds lo, so an overflow anywhere leaves lo NaN or infinite, and a
//   finite lo certifies the exact sum. A finite hi does not: next to the
//   overflow threshold fl(a + b) can be finite while fl(fl(a + b) - a)
//   overflows, as in two_sum(-0x1.8p971, DBL_MAX). No operation overflows
//   when fl(a + b) is finite and |a|, |b| < 2^1023.
// - two_diff(a, b): the same for hi = fl(a - b) and hi + lo == a - b; its
//   threshold case is two_diff(-0x1.8p971, -DBL_MAX).
// - two_product(a, b): hi = fl(a b) and lo = fma(a, b, -hi), so
//   hi + lo == a b exactly when fl(a b) is finite and
//   ilogb(a) + ilogb(b) >= -970. Below that, lo is the error rounded to the
//   subnormal grid, within 2^-1075. Finite operands whose fl(a b) overflows
//   give lo = -hi.
// - detail::quick_two_sum(a, b): hi + lo == a + b exactly when |a| >= |b|
//   and fl(a + b) is finite, in three operations instead of six; otherwise
//   lo is not exact.
// - detail::dd_add, dd_sub, dd_mul and dd_div: double-double arithmetic,
//   renormalized by quick_two_sum, not exact. dd_add_unnormalized and
//   dd_mul_unnormalized state their bounds.
// Device only; every function is pure.
// They live here, not in CCCL's <cuda/fpmp>, because the CCCL floor
// (contracts/dependencies.json) predates fpmp (CCCL 3.6), and fpmp exposes
// TwoSum and TwoProduct only under internal names.
// Does not own: the expansion arithmetic built on these (region_region.cuh).

#include <cuda_runtime.h>
#include <cmath>

namespace cugeo_geometry_cuda::geometry::planar {

// The unevaluated sum hi + lo.
struct Dd {
    double hi, lo;
};

__device__ __forceinline__ Dd two_sum(double a, double b) {
    const double s = a + b, v = s - a;
    return {s, (a - (s - v)) + (b - v)};
}

__device__ __forceinline__ Dd two_diff(double a, double b) {
    const double d = a - b, b_virtual = a - d;
    return {d, (a - (d + b_virtual)) + (b_virtual - b)};
}

__device__ __forceinline__ Dd two_product(double a, double b) {
    const double p = a * b;
    return {p, fma(a, b, -p)};
}

namespace detail {

__device__ __forceinline__ Dd quick_two_sum(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}
__device__ __forceinline__ Dd dd_add(Dd a, Dd b) {
    const Dd s = two_sum(a.hi, b.hi), t = two_sum(a.lo, b.lo);
    const Dd u = quick_two_sum(s.hi, s.lo + t.hi);
    return quick_two_sum(u.hi, u.lo + t.lo);
}
__device__ __forceinline__ Dd dd_sub(Dd a, Dd b) { return dd_add(a, {-b.hi, -b.lo}); }
__device__ __forceinline__ Dd dd_mul(Dd a, Dd b) {
    const double p = a.hi * b.hi;
    const double e = fma(a.hi, b.hi, -p);
    return quick_two_sum(p, fma(a.hi, b.lo, fma(a.lo, b.hi, e)));
}
// dd_add and dd_mul without renormalizing: lo may exceed half an ulp of hi.
// For any operands, normalized or not, the sum is within about
// u (|a.lo| + |b.lo|) + u^2 |a.hi + b.hi| of a + b, and the product within
// about |a.lo b.lo| + u (|a.hi b.lo| + |a.lo b.hi|) + u^2 |a.hi b.hi| of a b.
// For per-vertex paths whose results enter compensated sums as two-part
// terms, where renormalizing is FP64 work on every vertex.
__device__ __forceinline__ Dd dd_add_unnormalized(Dd a, Dd b) {
    const Dd s = two_sum(a.hi, b.hi);
    return {s.hi, s.lo + (a.lo + b.lo)};
}
__device__ __forceinline__ Dd dd_mul_unnormalized(Dd a, Dd b) {
    const double p = a.hi * b.hi;
    return {p, fma(a.hi, b.lo, fma(a.lo, b.hi, fma(a.hi, b.hi, -p)))};
}
// Two quotient digits, the second dividing the first's remainder: about
// 104 correct bits.
__device__ __forceinline__ Dd dd_div(Dd a, Dd b) {
    const double q1 = a.hi / b.hi;
    const Dd r = dd_sub(a, dd_mul(b, {q1, 0.0}));
    return quick_two_sum(q1, r.hi / b.hi);
}

}  // namespace detail

}  // namespace cugeo_geometry_cuda::geometry::planar
