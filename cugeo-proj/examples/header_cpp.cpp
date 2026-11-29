// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/proj.h"
#include "cugeo/proj/geocentric.h"
#include <type_traits>

static_assert(std::is_standard_layout_v<cugeo_proj_buffer>);
static_assert(std::is_standard_layout_v<cugeo_proj_crs_plan_options>);
static_assert(std::is_standard_layout_v<cugeo_proj_geocentric_plan_v1>);
static_assert(std::is_standard_layout_v<cugeo_proj_geocentric_io_v1>);
static_assert(CUGEO_PROJ_ABI_VERSION == 12u);
using create_crs_fn = cugeo_proj_error_code (*)(const cugeo_proj_crs_plan_options *,
                                             size_t, size_t, cugeo_proj_preparation_info *,
                                             cugeo_proj_plan **, cugeo_proj_error *);
using create_sized_workspace_fn = cugeo_proj_error_code (*)(
    const cugeo_proj_prepared *, size_t, size_t, size_t, cugeo_proj_preparation_info *,
    cugeo_proj_workspace **, cugeo_proj_error *);
static_assert(std::is_same_v<decltype(&cugeo_proj_plan_create_crs), create_crs_fn>);
static_assert(std::is_same_v<decltype(&cugeo_proj_workspace_create_for_count),
                             create_sized_workspace_fn>);
using create_geocentric_fn = cugeo_proj_error_code (*)(
    const cugeo_proj_geocentric_plan_options_v1 *, cugeo_proj_geocentric_plan_v1 *,
    cugeo_proj_error *);
static_assert(std::is_same_v<decltype(&cugeo_proj_geocentric_plan_create_v1),
                             create_geocentric_fn>);

int main() {
  if (cugeo_proj_abi_version() != CUGEO_PROJ_ABI_VERSION) return 1;
  cugeo_proj_crs_plan_options options = {
      sizeof(options), "EPSG:32631", "EPSG:3857", 2, 1, 0, 0, 0};
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  cugeo_proj_plan *plan = nullptr;
  if (cugeo_proj_plan_create_crs(&options, 0, 0, nullptr,  &plan, &error) != CUGEO_PROJ_SUCCESS)
    return 2;
  cugeo_proj_plan_release(plan);
  cugeo_proj_geocentric_plan_options_v1 geocentric_options = {
      sizeof(geocentric_options), CUGEO_PROJ_GEOCENTRIC_WGS84_EPSG_9602_V1,
      CUGEO_PROJ_GEOCENTRIC_FORWARD_V1, 3, 1, 0, 0, 0};
  cugeo_proj_geocentric_plan_v1 geocentric_plan = {};
  if (cugeo_proj_geocentric_plan_create_v1(&geocentric_options,
                                        &geocentric_plan,
                                        &error) != CUGEO_PROJ_SUCCESS)
    return 3;
  return 0;
}
