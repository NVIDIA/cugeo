// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/proj.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static cugeo_proj_buffer f64_buffer(double *data, size_t count) {
  cugeo_proj_buffer b = {sizeof(b), 0, data, count * sizeof(double), 0,
                      sizeof(double), count};
  return b;
}

int main(void) {
  cugeo_proj_plan_options options = {sizeof(options), 4326, 32631, 2, 1, 0, 0, 0};
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  cugeo_proj_plan *plan = NULL;
  if (cugeo_proj_plan_create(&options, 0, 0, NULL,  &plan, &error) != CUGEO_PROJ_SUCCESS) {
    fprintf(stderr, "%s\n", error.message); return 1;
  }
  double lon[] = {3.0, NAN}, lat[] = {0.0, 0.0};
  double east[] = {-1.0, -1.0}, north[] = {-1.0, -1.0};
  uint8_t status[] = {255, 255};
  cugeo_proj_transform_io io;
  memset(&io, 0, sizeof(io)); io.abi_size = sizeof(io);
  io.x=f64_buffer(lon,2);io.y=f64_buffer(lat,2);io.out_x=f64_buffer(east,2);io.out_y=f64_buffer(north,2);
  io.status=(cugeo_proj_status_buffer){sizeof(io.status),0,status,sizeof(status),0,1,2};
  if (cugeo_proj_transform_host(plan,&io, 0, 0, NULL, &error)!=CUGEO_PROJ_SUCCESS) {fprintf(stderr,"%s\n",error.message);cugeo_proj_plan_release(plan);return 2;}
  int ok=fabs(east[0]-500000.0)<=1e-6&&fabs(north[0])<=1e-6&&status[0]==CUGEO_PROJ_ROW_OK&&isnan(east[1])&&status[1]==CUGEO_PROJ_ROW_INVALID_INPUT;
  cugeo_proj_plan_release(plan);return ok?0:3;
}
