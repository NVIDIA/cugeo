// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "physical.h"
#include <cugeo/raster/cuda_driver.hpp>
#include <cugeo/raster/extensions/sentinel2/physical.hpp>
int main(int argc, char **argv) {
  assert(argc == 10);
  using cugeo::raster::extensions::sentinel2::physical_model;
  if (strcmp(argv[9], "missing") == 0) {
    try { auto model = physical_model::prepare(argv[1]); (void)model; }
    catch (const cugeo::raster::error &error) {
      assert(error.code() == cugeo::raster::error_code::unsupported);
      missing_report(argv[8], "cpp"); return 0;
    }
    return 1;
  }
  assert(strcmp(argv[9], "produce") == 0);
  auto model = physical_model::prepare(argv[1]);
  auto inspection = model.inspect(); assert(!inspection.empty());
  CUdevice device; CUcontext context = caller_context(&device);
  auto request = request_from(argv), invalid = request; invalid.width = 0;
  bool rejected = false;
  try { auto grid = model.prepare_grid(invalid, cugeo::raster::context_ref(context), cugeo::raster::stream_ref(nullptr)); (void)grid; }
  catch (const cugeo::raster::error &error) { assert(error.code() == cugeo::raster::error_code::invalid_argument); rejected = true; }
  assert(rejected);
  auto grid = model.prepare_grid(request, cugeo::raster::context_ref(context), cugeo::raster::stream_ref(nullptr));
  model.close(); model.close();
  grid.enqueue(); grid.wait(); assert(grid.query());
  auto fields = grid.fields(); double values[3][4]; unsigned char status[4]; read_fields(&fields, values, status);
  auto geometry = grid.geolocation();
  auto registration = geometry.metadata(); geometry.close();
  grid.close(); grid.close();
  assert(cuCtxSetCurrent(NULL) == CUDA_SUCCESS);
  assert(cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS);
  verify_installed_origins();
  write_report(argv[8], "cpp", inspection.c_str(), registration.c_str(), values, status);
}
