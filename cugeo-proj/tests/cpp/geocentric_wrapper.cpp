// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/geocentric.hpp>
#include <cugeo/proj/local_frame.hpp>

#include <array>
#include <cassert>
#include <cmath>
#include <string>
#include <limits>

int main() {
  const auto frame = cugeo::proj::wgs84_enu_frame::prepare({0, 0, -100});
  const auto copied = frame;
  assert((copied.to_local({6378044., 2., -3.}) == std::array<double, 3>{2., -3., 7.}));
  assert((copied.to_ecef({2., -3., 7.}) == std::array<double, 3>{6378044., 2., -3.}));
  bool rejected = false;
  try { (void)cugeo::proj::wgs84_enu_frame::prepare({181, 0, 0}); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  rejected = false;
  try { (void)frame.to_local({0, std::numeric_limits<double>::infinity(), 0}); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  const auto huge = cugeo::proj::wgs84_enu_frame::prepare({0, 0, std::numeric_limits<double>::max()});
  rejected = false;
  try { (void)huge.to_ecef({0, 0, std::numeric_limits<double>::max()}); }
  catch (const std::overflow_error&) { rejected = true; }
  assert(rejected);
  auto plan = cugeo::proj::geocentric_plan::create(cugeo::proj::geocentric_profile::wgs84);
  assert(plan.explain().find("EPSG:9602") != std::string::npos);

  const std::array<double, 1> longitude{0.0};
  const std::array<double, 1> latitude{0.0};
  const std::array<double, 1> height{0.0};
  std::array<double, 1> x{};
  std::array<double, 1> y{};
  std::array<double, 1> z{};
  std::array<cugeo::proj::row_status, 1> status{};
  plan.transform({cugeo::proj::host_input_buffer(longitude),
                  cugeo::proj::host_input_buffer(latitude),
                  cugeo::proj::host_input_buffer(height),
                  cugeo::proj::host_output_buffer(x),
                  cugeo::proj::host_output_buffer(y),
                  cugeo::proj::host_output_buffer(z),
                  {},
                  {},
                  cugeo::proj::status_buffer(status)});
  assert(status[0] == cugeo::proj::row_status::ok);
  assert(std::abs(x[0] - 6378137.0) < 1.0e-6);
  assert(std::abs(y[0]) < 1.0e-6);
  assert(std::abs(z[0]) < 1.0e-6);

  auto height_zero = cugeo::proj::geocentric_plan::create(
      cugeo::proj::geocentric_profile::wgs84_height_zero);
  height_zero.transform({cugeo::proj::host_input_buffer(longitude),
                         cugeo::proj::host_input_buffer(latitude),
                         {},
                         cugeo::proj::host_output_buffer(x),
                         cugeo::proj::host_output_buffer(y),
                         cugeo::proj::host_output_buffer(z),
                         {},
                         {},
                         cugeo::proj::status_buffer(status)});
  assert(status[0] == cugeo::proj::row_status::ok);
  assert(std::abs(x[0] - 6378137.0) < 1.0e-6);

  return 0;
}
