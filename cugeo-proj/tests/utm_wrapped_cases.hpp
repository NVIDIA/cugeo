// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <array>
#include <cmath>
#include <vector>

inline constexpr std::array<std::array<double, 2>, 2> wrapped_regression_seeds{{
    {-265.32708444132663, 2.2663697227203161},
    {91.683751610126762, -1.7643638885297057}}};

inline std::vector<std::array<double, 2>> wrapped_forward_cases(unsigned zone) {
  std::vector<std::array<double, 2>> rows;
  const double central = -183.0 + 6.0 * zone;
  for (const auto point : wrapped_regression_seeds)
    for (double wrap : {-360., 0., 360.})
      for (int a = -2; a <= 2; ++a) for (int b = -2; b <= 2; ++b) {
        double longitude = point[0] + central - 3. + wrap, latitude = point[1];
        for (int i = 0; i < std::abs(a); ++i)
          longitude = std::nextafter(longitude, a < 0 ? -INFINITY : INFINITY);
        for (int i = 0; i < std::abs(b); ++i)
          latitude = std::nextafter(latitude, b < 0 ? -INFINITY : INFINITY);
        rows.push_back({longitude, latitude});
      }
  return rows;
}
