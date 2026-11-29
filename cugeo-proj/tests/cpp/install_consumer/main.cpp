// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/proj.hpp>
#include <cugeo/proj/arrow.hpp>
#include <cugeo/proj/frame.hpp>
#include <cugeo/proj/geocentric.hpp>
#include <cugeo/proj/local_frame.hpp>
#include <cugeo/proj/helmert.hpp>
#include <cugeo/proj/crs.h>

#include <array>
#include <cmath>
#include <type_traits>

int main() {
  const auto frame = cugeo::proj::wgs84_enu_frame::prepare({0, 0, 0});
  if (frame.to_local({6378138, 2, 3}) != std::array<double, 3>{2, 3, 1}) return 1;
  cugeo_proj_crs *crs = nullptr;
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  if (cugeo_proj_crs_create(
          "{\"format\":\"authority\",\"authority\":\"EPSG\",\"code\":\"6318\"}", 0, 0, NULL,
          &crs, &error) != CUGEO_PROJ_SUCCESS) return 1;
  size_t required = 0;
  const auto exported = cugeo_proj_crs_export(
      crs, CUGEO_PROJ_CRS_WKT2_2019, nullptr, 0, &required, &error);
  cugeo_proj_crs_release(crs);
  if (exported != CUGEO_PROJ_SUCCESS || required <= 1) return 1;
  static_assert(!std::is_copy_constructible_v<cugeo::proj::arrow_binding>);
  static_assert(std::is_copy_constructible_v<cugeo::proj::frame_plan>);
  static_assert(std::is_copy_constructible_v<cugeo::proj::geocentric_plan>);
  static_assert(std::is_copy_constructible_v<cugeo::proj::helmert_plan>);
  auto plan = cugeo::proj::plan::from_crs("EPSG:4326", "EPSG:32631");
  const std::array<double, 1> longitude{3.0};
  const std::array<double, 1> latitude{0.0};
  std::array<double, 1> easting{};
  std::array<double, 1> northing{};
  std::array<cugeo::proj::row_status, 1> status{};
  plan.transform({cugeo::proj::host_input_buffer(longitude),
                  cugeo::proj::host_input_buffer(latitude),
                  cugeo::proj::host_output_buffer(easting),
                  cugeo::proj::host_output_buffer(northing),
                  {},
                  {},
                  cugeo::proj::status_buffer(status),
                  {}});
  return status[0] == cugeo::proj::row_status::ok &&
                 std::abs(easting[0] - 500000.0) < 1.0e-6 &&
                 std::abs(northing[0]) < 1.0e-6
             ? 0
             : 1;
}
