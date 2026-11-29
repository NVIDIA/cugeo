// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct cugeo_rpc_cuda_params {
  const double *x;
  const double *y;
  const double *z;
  double *out_x;
  double *out_y;
  uint8_t *status;
  double *dem_x;
  double *dem_y;
  double *heights;
  uint8_t *coordinate_status;
  const double *nodes;
  size_t count;
  size_t width;
  size_t height;
  double inverse[6];
  double rpc[92];
  double correction[6];
  double height_offset;
  double height_scale;
  double nodata;
  double missing;
  uint32_t flags;
  uint32_t interpolation;
  const double *nodes_aux;
  size_t node_windows[8];
} cugeo_rpc_cuda_params;
