// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "rpc.cuh"
#include "rpc_uncertainty_math.h"
#include <cuda_runtime.h>

struct RpcUncertaintyParams {
  const double *points, *noise;
  const uint8_t *known;
  double *values;
  uint32_t *statuses;
  double *coordinates;
  uint8_t *coordinate_status;
  size_t count;
  double rpc[92], correction[6], basis[9], step;
  double footprint[4];
  uint32_t has_footprint;
};

__global__ static void stencil(RpcUncertaintyParams p) {
  for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < p.count * 7;
       j += (size_t)gridDim.x * blockDim.x) {
    size_t row = j / 7, offset = j % 7, n = p.count * 7;
    for (unsigned axis = 0; axis < 3; ++axis) {
      double x = p.points[row * 3 + axis];
      if (offset == 1 + axis * 2)
        x += p.step;
      if (offset == 2 + axis * 2)
        x -= p.step;
      p.coordinates[n * axis + j] = x;
    }
  }
}

__device__ static bool inside(RpcUncertaintyParams const &p, double x, double y) {
  if (!p.has_footprint)
    return true;
  bool longitude = p.footprint[0] > p.footprint[2] ? x >= p.footprint[0] || x <= p.footprint[2]
                                                   : x >= p.footprint[0] && x <= p.footprint[2];
  return longitude && y >= p.footprint[1] && y <= p.footprint[3];
}

__device__ static void evaluate_row(RpcUncertaintyParams p, size_t row) {
  size_t n = p.count * 7;
  double *out = p.values + row * 37;
  uint32_t *status = p.statuses + row * 3;
  for (unsigned i = 0; i < 37; ++i)
    out[i] = nan("");
  status[0] = status[1] = 5;
  status[2] = 4;
  for (unsigned axis = 0; axis < 3; ++axis)
    if (!isfinite(p.points[row * 3 + axis])) {
      status[0] = status[1] = 7;
      status[2] = 5;
      return;
    }
  if (ru_stencil_degenerate(p.points[row * 3], p.points[row * 3 + 1], p.step, 0)) {
    status[0] = status[1] = 3;
    status[2] = 7;
    return;
  }
  for (unsigned i = 0; i < 7; ++i)
    if (p.coordinate_status[row * 7 + i] != 0)
      return;
  double chart[7];
  for (unsigned i = 0; i < 7; ++i)
    chart[i] = cugeo_rpc_longitude_delta(p.coordinates[3 * n + row * 7 + i], p.rpc[5]);
  if (ru_stencil_degenerate(p.points[row * 3], p.points[row * 3 + 1], p.step, chart)) {
    status[0] = status[1] = 3;
    status[2] = 7;
    return;
  }
  double pixel[14], centers[14], raw_sample = 0., raw_line = 0.;
  for (unsigned i = 0; i < 7; ++i) {
    size_t k = row * 7 + i;
    double lon = p.coordinates[3 * n + k], lat = p.coordinates[4 * n + k],
           height = p.coordinates[5 * n + k];
    if (!inside(p, lon, lat)) {
      status[0] = status[1] = i ? 4 : 6;
      status[2] = i ? 2 : 5;
      return;
    }
    double rs, rl;
    if (!cugeo_rpc_evaluate_centers(p.rpc, p.correction, lon, lat, height, pixel[2 * i],
                                    pixel[2 * i + 1], rs, rl)) {
      status[0] = status[1] = 4;
      status[2] = 2;
      return;
    }
    centers[2 * i] = rs;
    centers[2 * i + 1] = rl;
    if (i == 0) {
      raw_sample = rs;
      raw_line = rl;
    }
  }
  status[0] = status[1] = 4;
  status[2] = 2;
  out[0] = pixel[0];
  out[1] = pixel[1];
  for (unsigned axis = 0; axis < 3; ++axis) {
    double width = p.coordinates[axis * n + row * 7 + 1 + 2 * axis] -
                   p.coordinates[axis * n + row * 7 + 2 + 2 * axis];
    if (width == 0. || !isfinite(width))
      return;
    double ds = (centers[2 * (1 + 2 * axis)] - centers[2 * (2 + 2 * axis)]) / width;
    double dl = (centers[2 * (1 + 2 * axis) + 1] - centers[2 * (2 + 2 * axis) + 1]) / width;
    out[2 + axis] = p.correction[4] * dl + p.correction[5] * ds;
    out[5 + axis] = p.correction[1] * dl + p.correction[2] * ds;
  }
  for (unsigned r = 0; r < 2; ++r)
    for (unsigned axis = 0; axis < 3; ++axis) {
      out[8 + r * 3 + axis] = 0.;
      for (unsigned k = 0; k < 3; ++k)
        out[8 + r * 3 + axis] += out[2 + r * 3 + k] * p.basis[axis * 3 + k];
    }
  for (unsigned i = 14; i < 26; ++i)
    out[i] = 0.;
  out[17] = 1.;
  out[18] = raw_line;
  out[19] = raw_sample;
  out[20] = 1.;
  out[21] = raw_line;
  out[22] = raw_sample;
  for (unsigned i = 0; i < 26; ++i)
    if (!isfinite(out[i]))
      return;
  status[0] = 0;
  status[2] = 0;
  status[1] = ru_propagate(out + 8, out + 14, p.correction, p.noise + row * 41, p.known[row],
                           out + 26, status + 2);
}

__global__ static void evaluate(RpcUncertaintyParams p) {
  for (size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x; row < p.count;
       row += (size_t)gridDim.x * blockDim.x)
    evaluate_row(p, row);
}

extern "C" int cugeo_raster_uncertainty_cuda_impl(const RpcUncertaintyParams *p, unsigned stage,
                                                  uintptr_t stream) {
  if (!p->count)
    return 0;
  size_t count = stage == 0 ? p->count * 7 : p->count;
  unsigned blocks = (unsigned)((count + 63) / 64 > 65535 ? 65535 : (count + 63) / 64);
  if (stage == 0)
    stencil<<<blocks, 64, 0, (cudaStream_t)stream>>>(*p);
  else
    evaluate<<<blocks, 64, 0, (cudaStream_t)stream>>>(*p);
  return (int)cudaGetLastError();
}
