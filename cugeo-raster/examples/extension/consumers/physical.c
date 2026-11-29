// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "physical.h"
int main(int argc, char **argv) {
  assert(argc == 10 && cugeo_raster_abi_version() == CUGEO_RASTER_ABI_VERSION);
  cugeo_raster_sentinel2_physical_model *model = NULL;
  cugeo_raster_error_code code = cugeo_raster_sentinel2_physical_prepare(argv[1], &model, NULL);
  if (strcmp(argv[9], "missing") == 0) {
    assert(code == CUGEO_RASTER_UNSUPPORTED && model == NULL);
    missing_report(argv[8], "c"); return 0;
  }
  assert(strcmp(argv[9], "produce") == 0 && code == CUGEO_RASTER_SUCCESS && model != NULL);
  size_t required = 0;
  code = cugeo_raster_sentinel2_physical_inspect(model, NULL, 0, &required, NULL);
  assert((code == CUGEO_RASTER_SUCCESS) && required > 1);
  char *inspection = (char *)malloc(required); assert(inspection != NULL);
  assert(cugeo_raster_sentinel2_physical_inspect(model, inspection, required, &required, NULL) == CUGEO_RASTER_SUCCESS);
  CUdevice device; CUcontext context = caller_context(&device);
  cugeo_raster_sentinel2_physical_grid_request request = request_from(argv), invalid = request;
  invalid.width = 0;
  cugeo_raster_sentinel2_physical_grid *grid = NULL;
  assert(cugeo_raster_sentinel2_physical_grid_prepare_cuda(model, &invalid, (uintptr_t)context, 0, &grid, NULL) == CUGEO_RASTER_INVALID_ARGUMENT && grid == NULL);
  assert(cugeo_raster_sentinel2_physical_grid_prepare_cuda(model, &request, (uintptr_t)context, 0, &grid, NULL) == CUGEO_RASTER_SUCCESS);
  assert(cugeo_raster_sentinel2_physical_close(&model, NULL) == CUGEO_RASTER_SUCCESS && model == NULL);
  assert(cugeo_raster_sentinel2_physical_close(&model, NULL) == CUGEO_RASTER_SUCCESS);
  assert(cugeo_raster_sentinel2_physical_grid_enqueue_cuda(grid, NULL) == CUGEO_RASTER_SUCCESS);
  assert(cugeo_raster_sentinel2_physical_grid_wait(grid, NULL) == CUGEO_RASTER_SUCCESS);
  uint32_t complete = 0;
  assert(cugeo_raster_sentinel2_physical_grid_query(grid, &complete, NULL) == CUGEO_RASTER_SUCCESS && complete == 1);
  cugeo_raster_sentinel2_physical_grid_fields fields;
  memset(&fields, 0, sizeof(fields)); fields.abi_size = sizeof(fields);
  assert(cugeo_raster_sentinel2_physical_grid_get_fields(grid, &fields, NULL) == CUGEO_RASTER_SUCCESS);
  double values[3][4]; unsigned char status[4]; read_fields(&fields, values, status);
  char *registration = registration_json(grid);
  assert(cugeo_raster_sentinel2_physical_grid_close(&grid, NULL) == CUGEO_RASTER_SUCCESS && grid == NULL);
  assert(cugeo_raster_sentinel2_physical_grid_close(&grid, NULL) == CUGEO_RASTER_SUCCESS);
  assert(cuCtxSetCurrent(NULL) == CUDA_SUCCESS);
  assert(cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS);
  verify_installed_origins();
  write_report(argv[8], "c", inspection, registration, values, status); free(registration); free(inspection);
  return 0;
}
