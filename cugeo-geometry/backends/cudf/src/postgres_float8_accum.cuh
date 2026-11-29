// SPDX-FileCopyrightText: Portions Copyright (c) 1996-2025, PostgreSQL Global Development Group
// SPDX-FileCopyrightText: Portions Copyright (c) 1994, Regents of the University of California
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND PostgreSQL
// float8_accum and float8_avg are adapted from PostgreSQL's float.c; see
// cugeo-geometry/NOTICE.

#pragma once

// Explicit round-to-nearest intrinsics prevent multiply-add contraction. See
// cugeo-geometry/backends/cudf/contracts/ordered-average.md.

namespace cugeo::geometry::cudf::detail {

__device__ __forceinline__ double float8_add(double left, double right) {
  return __dadd_rn(left, right);
}
__device__ __forceinline__ double float8_sub(double left, double right) {
  return __dsub_rn(left, right);
}
__device__ __forceinline__ double float8_mul(double left, double right) {
  return __dmul_rn(left, right);
}
__device__ __forceinline__ double float8_div(double left, double right) {
  return __ddiv_rn(left, right);
}

// Folds `value` into the state {N, Sx, Sxx} exactly as PostgreSQL's
// float8_accum (src/backend/utils/adt/float.c). Returns true when finite
// inputs overflowed the sum or the sum of squares, where PostgreSQL raises
// "value out of range: overflow"; the state is then no longer meaningful.
__device__ __forceinline__ bool postgres_float8_accum(double& count, double& sum,
                                                      double& sum_squares, double value) {
  auto const old_count = count;
  auto const old_sum = sum;
  count = float8_add(count, 1.0);
  sum = float8_add(sum, value);
  bool overflow = false;
  if (old_count > 0.0) {
    auto const temporary = float8_sub(float8_mul(value, count), sum);
    auto const square = float8_mul(temporary, temporary);
    auto const denominator = float8_mul(count, old_count);
    sum_squares = float8_add(sum_squares, float8_div(square, denominator));
    if (isinf(sum) || isinf(sum_squares)) {
      overflow = !isinf(old_sum) && !isinf(value);
      sum_squares = nan("");
    }
  } else if (isnan(value) || isinf(value)) {
    sum_squares = nan("");
  }
  return overflow;
}

// PostgreSQL float8_avg over a non-empty state (count > 0): Sx / N.
__device__ __forceinline__ double postgres_float8_average(double count, double sum) {
  return float8_div(sum, count);
}

}
