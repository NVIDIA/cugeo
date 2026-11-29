// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <cugeo/raster/raster.h>
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline double number(const char *text) {
  char *end = NULL;
  errno = 0;
  double value = strtod(text, &end);
  assert(errno == 0 && end != text && *end == '\0' && isfinite(value));
  return value;
}
static inline size_t count(const char *text) {
  char *end = NULL; errno = 0;
  unsigned long value = strtoul(text, &end, 10);
  assert(errno == 0 && text[0] != '-' && end != text && *end == '\0');
  return (size_t)value;
}
static inline cugeo_raster_sentinel2_physical_grid_request request_from(char **argv) {
  cugeo_raster_sentinel2_physical_grid_request r;
  memset(&r, 0, sizeof(r));
  r.abi_size = sizeof(r);
  size_t band = count(argv[2]); assert(band < 13);
  r.band = (uint32_t)band;
  r.granule = count(argv[3]);
  r.width = 2; r.height = 2;
  r.offsets[0] = number(argv[4]); r.offsets[1] = number(argv[5]);
  r.steps[0] = number(argv[6]); r.steps[1] = number(argv[7]);
  assert(r.band < 13 && r.steps[0] != 0 && r.steps[1] != 0);
  return r;
}
static inline CUcontext caller_context(CUdevice *device) {
  CUcontext context = NULL;
  assert(cuInit(0) == CUDA_SUCCESS);
  assert(cuDeviceGet(device, 0) == CUDA_SUCCESS);
  assert(cuDevicePrimaryCtxRetain(&context, *device) == CUDA_SUCCESS);
  assert(cuCtxSetCurrent(context) == CUDA_SUCCESS);
  return context;
}
static inline void read_fields(const cugeo_raster_sentinel2_physical_grid_fields *fields,
                               double values[3][4], unsigned char status[4]) {
  assert(fields->shape[0] == 2 && fields->shape[1] == 2);
  assert(fields->source_shape[0] > 0 && fields->source_shape[1] > 0);
  for (size_t k = 0; k < 3; ++k) {
    assert(cuMemcpyDtoH(values[k], (CUdeviceptr)fields->coordinates[k], 4 * sizeof(double)) == CUDA_SUCCESS);
    for (size_t i = 0; i < 4; ++i) assert(isfinite(values[k][i]));
  }
  assert(cuMemcpyDtoH(status, (CUdeviceptr)fields->status, 4) == CUDA_SUCCESS);
}
static inline char *registration_json(cugeo_raster_sentinel2_physical_grid *physical) {
  cugeo_raster_geolocation_grid *grid = NULL;
  assert(cugeo_raster_sentinel2_physical_grid_geolocation(physical, &grid, NULL) == CUGEO_RASTER_SUCCESS);
  size_t required = 0;
  assert(cugeo_raster_geolocation_grid_metadata(grid, NULL, 0, &required, NULL) == CUGEO_RASTER_SUCCESS && required > 1);
  char *result = (char *)malloc(required); assert(result != NULL);
  assert(cugeo_raster_geolocation_grid_metadata(grid, result, required, &required, NULL) == CUGEO_RASTER_SUCCESS);
  assert(cugeo_raster_geolocation_grid_close(&grid, NULL) == CUGEO_RASTER_SUCCESS && grid == NULL);
  return result;
}
static inline void missing_report(const char *path, const char *language) {
  FILE *stream = fopen(path, "wx"); assert(stream != NULL);
  assert(fprintf(stream, "{\"language\":\"%s\",\"unsupported\":true}\n", language) > 0);
  assert(fclose(stream) == 0);
}
static inline void write_report(const char *path, const char *language, const char *inspection, const char *registration,
                                double values[3][4], const unsigned char status[4]) {
  FILE *stream = fopen(path, "wx"); assert(stream != NULL);
  assert(fprintf(stream, "{\"language\":\"%s\",\"inspection\":%s,\"shape\":[2,2],\"values\":[", language, inspection) > 0);
  for (size_t k = 0; k < 3; ++k) {
    assert(fprintf(stream, "%s[%.17g,%.17g,%.17g,%.17g]", k ? "," : "", values[k][0], values[k][1], values[k][2], values[k][3]) > 0);
  }
  assert(fprintf(stream, " ],\"registration\":%s,\"status\":[%u,%u,%u,%u],\"model_closed_before_readback\":true,\"invalid_grid_code\":1}\n", registration, (unsigned)status[0], (unsigned)status[1], (unsigned)status[2], (unsigned)status[3]) > 0);
  assert(fclose(stream) == 0);
}
static inline void verify_installed_origins(void) {
  const char *prefix = getenv("CUGEO_RASTER_PREFIX"); assert(prefix != NULL);
  FILE *stream = fopen("/proc/self/maps", "r"); assert(stream != NULL);
  char line[4096]; unsigned seen = 0;
  while (fgets(line, sizeof(line), stream) != NULL) {
    if (strstr(line, "/libcugeo_raster.so") || strstr(line, "/libcugeo_proj.so")) {
      assert(strstr(line, prefix) != NULL); ++seen;
    }
  }
  assert(!ferror(stream) && seen > 0 && fclose(stream) == 0);
}
