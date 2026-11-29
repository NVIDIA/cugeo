// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/proj.hpp>

#include <array>
#include <iostream>

int main() {
  auto plan = cugeo::proj::plan::from_crs("EPSG:4326", "EPSG:32631");
  const std::array<double, 2> longitude{3.0, 3.1};
  const std::array<double, 2> latitude{0.0, 1.0};
  std::array<double, 2> easting{};
  std::array<double, 2> northing{};
  std::array<cugeo::proj::row_status, 2> status{};

  plan.transform({cugeo::proj::host_input_buffer(longitude),
                  cugeo::proj::host_input_buffer(latitude),
                  cugeo::proj::host_output_buffer(easting),
                  cugeo::proj::host_output_buffer(northing),
                  {},
                  {},
                  cugeo::proj::status_buffer(status),
                  {}});

  for (std::size_t row = 0; row < longitude.size(); ++row) {
    std::cout << easting[row] << ' ' << northing[row] << ' '
              << static_cast<unsigned>(status[row]) << '\n';
  }
}
