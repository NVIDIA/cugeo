// SPDX-FileCopyrightText: Copyright (c) 2001-2024 Python Software Foundation; All Rights Reserved
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND PSF-2.0
// ExactSum::rounded and fsum are adapted from math_fsum_impl in CPython 3.13
// Modules/mathmodule.c; see cugeo-geometry/NOTICE. Changes: ported from C to
// C++, reduced to finite inputs whose partials stay finite, and extended with
// exact products and a sign.

#pragma once

// Host oracle for exact sums of finite binary64 values: a nonoverlapping
// expansion (Shewchuk) that holds the sum without rounding.
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace exact_sum {

class ExactSum final {
 public:
  void add(double x)
  {
    std::size_t kept{};
    for (auto y : partials_) {
      if (std::fabs(x) < std::fabs(y)) std::swap(x, y);
      auto const high = x + y;
      auto const low = y - (high - x);
      if (low != 0.0) partials_[kept++] = low;
      x = high;
    }
    partials_.resize(kept);
    partials_.push_back(x);
  }
  // a * b, exactly.
  void add_product(double a, double b)
  {
    auto const product = a * b;
    add(product);
    add(std::fma(a, b, -product));
  }
  // Adds factor * (the sum so far of `other`), exactly.
  void add_scaled(ExactSum const& other, double factor)
  {
    for (auto const partial : other.partials_) add_product(partial, factor);
  }
  // The sign of the sum: the sign of its largest-magnitude, last, partial.
  [[nodiscard]] int sign() const
  {
    for (auto it = partials_.rbegin(); it != partials_.rend(); ++it) {
      if (*it != 0.0) return *it > 0.0 ? 1 : -1;
    }
    return 0;
  }
  // The sum rounded once to nearest, ties to even.
  [[nodiscard]] double rounded() const
  {
    auto n = partials_.size();
    double hi = 0.0;
    if (n > 0) {
      hi = partials_[--n];
      double lo = 0.0;
      while (n > 0) {
        auto const x = hi;
        auto const y = partials_[--n];
        hi = x + y;
        lo = y - (hi - x);
        if (lo != 0.0) break;
      }
      if (n > 0 && ((lo < 0.0 && partials_[n - 1] < 0.0) || (lo > 0.0 && partials_[n - 1] > 0.0))) {
        auto const y = lo * 2.0;
        auto const x = hi + y;
        if (y == x - hi) hi = x;
      }
    }
    return hi;
  }

 private:
  std::vector<double> partials_;
};

// The correctly rounded sum of finite doubles.
inline double fsum(std::vector<double> const& values)
{
  ExactSum sum;
  for (auto const x : values) sum.add(x);
  return sum.rounded();
}

}
