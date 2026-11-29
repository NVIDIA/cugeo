// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/device_route_experimental.h>
#include <cugeo/proj/device_utm_experimental.h>

_Static_assert(sizeof(cugeo_proj_device_utm_descriptor) == 288,
               "device descriptor layout changed");
_Static_assert(sizeof(cugeo_proj_device_route_step_v1) == 152,
               "device route step layout changed");
_Static_assert(sizeof(cugeo_proj_device_route_grid_v1) == 72,
               "device route grid layout changed");
_Static_assert(sizeof(cugeo_proj_device_route_view_v1) == 40,
               "device route view layout changed");

static cugeo_proj_error_code (*const export_function)(
    const cugeo_proj_plan*, cugeo_proj_device_utm_descriptor*, cugeo_proj_error*) =
    cugeo_proj_experimental_device_utm_export;

static cugeo_proj_error_code (*const lease_function)(
    const cugeo_proj_route_prepared*, cugeo_proj_device_route_view_v1*,
    cugeo_proj_device_route_lease_v1**, cugeo_proj_error*) =
    cugeo_proj_experimental_device_route_lease_v1;

static void (*const release_function)(cugeo_proj_device_route_lease_v1*) =
    cugeo_proj_experimental_device_route_lease_release_v1;

int main(void) {
  return export_function == 0 || lease_function == 0 || release_function == 0;
}
