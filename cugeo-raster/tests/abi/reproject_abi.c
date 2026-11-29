/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <proj.h>
#include <stdint.h>
#include <string.h>
#include "cugeo/raster/raster.h"

static void admission(const char *source, const char *destination,
                      cugeo_raster_error_code expected) {
  cugeo_raster_grid grid = {
      .abi_size = sizeof(grid), .width = 1, .height = 1,
      .transform = {0, 1, 0, 0, 0, -1}};
  cugeo_raster_reproject_options options = {
      .abi_size = sizeof(options), .source_crs = source,
      .destination_crs = destination, .dtype = CUGEO_RASTER_UINT16,
      .interpolation = CUGEO_RASTER_NEAREST, .bands = 1,
      .source_grid = grid, .destination_grid = grid};
  cugeo_raster_error error = {.abi_size = sizeof(error)};
  cugeo_raster_reproject_plan *plan = (cugeo_raster_reproject_plan *)(uintptr_t)1;
  assert(cugeo_raster_reproject_plan_create(&options, 0, 0, NULL,  &plan, &error) == expected);
  assert(error.code == expected);
  if (expected == CUGEO_RASTER_SUCCESS) {
    assert(plan != NULL);
    assert(cugeo_raster_reproject_plan_close_v1(&plan, &error) == CUGEO_RASTER_SUCCESS);
  }
  assert(plan == NULL);
}

static char *reference_wkt(PJ_CONTEXT *context, const char *definition) {
  PJ *crs = proj_create(context, definition);
  assert(crs);
  const char *wkt = proj_as_wkt(context, crs, PJ_WKT2_2019, NULL);
  assert(wkt);
  char *copy = malloc(strlen(wkt) + 1);
  assert(copy);
  strcpy(copy, wkt);
  proj_destroy(crs);
  return copy;
}

static void full_definition(void) {
  PJ_CONTEXT *context = proj_context_create();
  assert(context);
  const char *definitions[] = {"EPSG:4326",
    "+proj=tmerc +lat_0=10.25 +lon_0=93.25 +k=0.9999428 +x_0=304800 +y_0=304800 +datum=WGS84 +units=ft +type=crs"};
  const cugeo_raster_grid grids[] = {
    {.abi_size=sizeof(cugeo_raster_grid), .width=4, .height=3, .transform={93.23,.01,0,10.27,0,-.01}},
    {.abi_size=sizeof(cugeo_raster_grid), .width=4, .height=3, .transform={992000,2000,0,1008000,0,-2000}}};
  size_t compared = 0, valid_rows = 0;
  for (unsigned inverse = 0; inverse != 2; ++inverse) {
    unsigned target = 1 - inverse;
    char *source = reference_wkt(context, definitions[inverse]);
    char *destination = reference_wkt(context, definitions[target]);
    cugeo_raster_reproject_options options = {
      .abi_size=sizeof(options), .source_crs=source, .destination_crs=destination,
      .dtype=CUGEO_RASTER_UINT16, .interpolation=CUGEO_RASTER_NEAREST, .bands=2,
      .source_grid=grids[inverse], .destination_grid=grids[target]};
    cugeo_raster_reproject_plan *plan = NULL;
    cugeo_raster_error error = {.abi_size=sizeof(error)};
    assert(cugeo_raster_reproject_plan_create(&options, 0, 0, NULL,  &plan, &error) == CUGEO_RASTER_SUCCESS);
    assert(plan);
    free(source);
    free(destination);
    uint16_t input[24], output[24];
    uint8_t status[12], valid[2] = {0xa5,0xf5};
    for (unsigned i=0; i<24; ++i) { input[i]=(uint16_t)(i+1); output[i]=241; }
    cugeo_raster_raster raster = {.abi_size=sizeof(raster), .dtype=CUGEO_RASTER_UINT16,
      .data=input, .extent_bytes=sizeof(input), .width=4, .height=3, .bands=2,
      .row_stride_bytes=16, .pixel_stride_bytes=4, .band_stride_bytes=2};
    cugeo_raster_warp_io io = {.abi_size=sizeof(io), .source=raster, .destination=raster,
      .status=status, .status_bytes=sizeof(status), .destination_validity=valid,
      .destination_validity_bytes=sizeof(valid)};
    io.destination.data=output;
    assert(cugeo_raster_reproject_host(plan, &io, &error) == CUGEO_RASTER_SUCCESS);
    PJ *raw = proj_create_crs_to_crs(context, definitions[target], definitions[inverse], NULL);
    assert(raw);
    PJ *operation = proj_normalize_for_visualization(context, raw);
    proj_destroy(raw);
    assert(operation);
    for (unsigned row=0; row<3; ++row) for (unsigned column=0; column<4; ++column) {
      const double *dst = grids[target].transform, *src = grids[inverse].transform;
      PJ_COORD point=proj_trans(operation, PJ_FWD, proj_coord(dst[0]+dst[1]*(column+.5),dst[3]+dst[5]*(row+.5),0,0));
      double x=(point.xy.x-src[0])/src[1], y=(point.xy.y-src[3])/src[5];
      assert(isfinite(x) && isfinite(y));
      unsigned index=row*4+column;
      int covered=x>=0 && x<4 && y>=0 && y<3;
      assert(status[index] == (covered ? CUGEO_RASTER_PIXEL_VALID : CUGEO_RASTER_PIXEL_OUTSIDE_SOURCE));
      assert(((valid[index/8] >> (index%8)) & 1) == covered);
      for (unsigned band=0; band<2; ++band) {
        uint16_t expected=covered ? input[((unsigned)floor(y)*4+(unsigned)floor(x))*2+band] : 0;
        assert(output[index*2+band] == expected);
        ++compared;
      }
      valid_rows += covered ? 1U : 0U;
    }
    assert((valid[1] & 0xf0) == 0xf0);
    proj_destroy(operation);
    assert(cugeo_raster_reproject_plan_close_v1(&plan, &error) == CUGEO_RASTER_SUCCESS);
    assert(!plan);
  }
  assert(compared && valid_rows);
  printf("native complete CRS: %zu independent band samples/status/validity; PROJ %s\n", compared, proj_info().version);
  proj_context_destroy(context);
}

int main(int argc, char **argv) {
  assert(argc == 1 || (argc == 2 &&
      (strcmp(argv[1], "--mismatch-identity") == 0 ||
       strcmp(argv[1], "--mismatch-operation") == 0)));
  if (argc == 2) {
    admission("EPSG:32631", strcmp(argv[1], "--mismatch-identity") == 0 ? "EPSG:32631" : "EPSG:32632",
              CUGEO_RASTER_UNSUPPORTED);
  } else {
    admission("EPSG:32631", "EPSG:32631", CUGEO_RASTER_SUCCESS);
    admission("EPSG:32631", "EPSG:32632", CUGEO_RASTER_SUCCESS);
  }
  admission("EPSG:0", "EPSG:32631", argc == 1 ? CUGEO_RASTER_INVALID_ARGUMENT : CUGEO_RASTER_UNSUPPORTED);
  if (argc == 1) {
    full_definition();
    admission(NULL, "EPSG:4326", CUGEO_RASTER_INVALID_ARGUMENT);
    admission("EPSG:4326", NULL, CUGEO_RASTER_INVALID_ARGUMENT);
    admission("\xff", "EPSG:4326", CUGEO_RASTER_INVALID_ARGUMENT);
    admission("", "EPSG:4326", CUGEO_RASTER_INVALID_ARGUMENT);
    admission("OGC:CRS84", "EPSG:4326", CUGEO_RASTER_SUCCESS);
    admission("EPSG:4326+5703", "EPSG:4326+5703", CUGEO_RASTER_UNSUPPORTED);
    admission("EPSG:6318", "EPSG:4326", CUGEO_RASTER_UNSUPPORTED);
    admission("EPSG:99999999", "EPSG:99999999", CUGEO_RASTER_INVALID_ARGUMENT);
    admission("EPSG:99999999", "EPSG:32631", CUGEO_RASTER_INVALID_ARGUMENT);
    admission("EPSG:4979", "EPSG:4979", CUGEO_RASTER_UNSUPPORTED);
  }
  return 0;
}
