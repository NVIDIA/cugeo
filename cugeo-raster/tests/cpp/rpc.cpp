// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/rpc.hpp>
#include <array>
#include <cmath>
#include <iostream>

int main() {
  using namespace cugeo::raster;
  const std::string metadata = R"([
    ["LINE_OFF","0"],["SAMP_OFF","0"],["LAT_OFF","0"],["LONG_OFF","0"],
    ["HEIGHT_OFF","0"],["LINE_SCALE","1"],["SAMP_SCALE","1"],
    ["LAT_SCALE","1"],["LONG_SCALE","1"],["HEIGHT_SCALE","1"],
    ["LINE_NUM_COEFF","0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"],
    ["LINE_DEN_COEFF","1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"],
    ["SAMP_NUM_COEFF","0 1 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"],
    ["SAMP_DEN_COEFF","1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"]])";
  auto owner = rpc_transformer::create(metadata, CUGEO_RASTER_RPC_POINT_SNAPSHOT, R"([["RPC_HEIGHT","3"]])");
  const std::array<double, 3> x{-2., 0., 3.}, y{1., -4., 9.}, z{5., 0., -2.};
  const std::array<double, 3> columns{14.5, 6.5, 5.5}, rows{1.5, -3.5, 9.5};
  const auto forward = owner.transform_host(x, y, z);
  const auto inverse = owner.transform_host(columns, rows, z, 1);
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (forward.status[i] != 0 || inverse.status[i] != 0 ||
        std::abs(forward.x[i] - columns[i]) > 1e-10 ||
        std::abs(forward.y[i] - rows[i]) > 1e-10 ||
        std::abs(inverse.x[i] - x[i]) > 1e-9 ||
        std::abs(inverse.y[i] - y[i]) > 1e-9) return 1;
  }
  const std::array<double, 6> correction{.25, 1.25, .125, -.5, -.25, .75};
  auto corrected = rpc_transformer::create(metadata, CUGEO_RASTER_RPC_POINT_SNAPSHOT,
      R"([["RPC_HEIGHT","3"]])", 0, &correction);
  const std::array<double, 3> corrected_columns{10.25, 5.5, 1.5};
  const std::array<double, 3> corrected_rows{3.75, -3.5, 12.625};
  const auto corrected_forward = corrected.transform_host(x, y, z);
  const auto corrected_inverse = corrected.transform_host(corrected_columns, corrected_rows, z, 1);
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (corrected_forward.status[i] != 0 || corrected_inverse.status[i] != 0 ||
        std::abs(corrected_forward.x[i] - corrected_columns[i]) > 1e-10 ||
        std::abs(corrected_forward.y[i] - corrected_rows[i]) > 1e-10 ||
        std::abs(corrected_inverse.x[i] - x[i]) > 1e-9 ||
        std::abs(corrected_inverse.y[i] - y[i]) > 1e-9) return 5;
  }
  corrected.close();
  bool mismatch = false;
  try {
    owner.transform_host(std::span<const double>(x).first(2), y, z);
  } catch (const error &failure) {
    mismatch = failure.code() == error_code::invalid_argument;
  }
  if (!mismatch) return 2;
  owner.close();
  owner.close();
  try {
    owner.transform_host(x, y, z);
    return 3;
  } catch (const error &failure) {
    if (failure.code() != error_code::invalid_argument) return 4;
  }
  std::cout << "RPC C++ ordinary/corrected forward/inverse, mismatch and close passed\n";
}
