// SPDX-FileCopyrightText: Copyright 2013-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/* Terrain cell bounds and alternating subdivisions follow Rugged's
 * MinMaxTreeTile; see ../LICENSE and ../NOTICE.
 */
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#define NAN __longlong_as_double(0x7ff8000000000000LL)
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)

__device__ double maximum(double a, double b) {
  return (isnan(a) || isnan(b)) ? double(NAN) : max(a, b);
}
__device__ double minimum(double a, double b) {
  return (isnan(a) || isnan(b)) ? double(NAN) : min(a, b);
}
struct Bounds { double lo, hi; };
struct MergeBounds {
  __device__ Bounds operator()(Bounds a, Bounds b) const {
    return {minimum(a.lo, b.lo), maximum(a.hi, b.hi)};
  }
};
using Reduce = cub::BlockReduce<Bounds, 256>;

extern "C" __global__ void terrain_pack_events(
    int count, const int *simple, long long *events, long long *event_count) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ Scan::TempStorage storage;
  int i = threadIdx.x;
  int event = i < count && (i == 0 || simple[i] < 0 || simple[i] != simple[i - 1]);
  int prefix;
  Scan(storage).InclusiveSum(event, prefix);
  if (event) events[prefix - 1] = i;
  if (i == 255) *event_count = prefix;
}

extern "C" __global__ void terrain_pack_bounds(
    const char *source, long long rows, long long cols,
    long long row_stride, long long col_stride, double *packed, Bounds *partial) {
  __shared__ Reduce::TempStorage storage;
  Bounds bounds = {INFINITY, -INFINITY};
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < rows * cols; i += (long long)blockDim.x * gridDim.x) {
    double value = *reinterpret_cast<const double *>(
        source + (i / cols) * row_stride + (i % cols) * col_stride);
    packed[i] = value;
    bounds = MergeBounds{}(bounds, {value, value});
  }
  Bounds result = Reduce(storage).Reduce(bounds, MergeBounds{});
  if (threadIdx.x == 0) partial[blockIdx.x] = result;
}

extern "C" __global__ void terrain_bounds_metadata(
    const Bounds *partial, int count, double *metadata, long long cells) {
  __shared__ Reduce::TempStorage storage;
  Bounds bounds = {INFINITY, -INFINITY};
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    bounds = MergeBounds{}(bounds, partial[i]);
  Bounds result = Reduce(storage).Reduce(bounds, MergeBounds{});
  if (threadIdx.x == 0)
    for (long long i = 0; i < cells; ++i) {
      metadata[i * 64 + 6] = result.lo;
      metadata[i * 64 + 7] = result.hi;
    }
}

__device__ double cell_bound(const double *heights, long long rows,
                             long long cols, long long r, long long c) {
  long long east = min(c + 1, cols - 1), north = min(r + 1, rows - 1);
  return maximum(maximum(heights[r * cols + c], heights[r * cols + east]),
                 maximum(heights[north * cols + c], heights[north * cols + east]));
}

extern "C" __global__ void terrain_tree_base(
    const double *heights, long long rows, long long cols, double *output) {
  long long width = (cols + 1) / 2;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < rows * width; i += (long long)blockDim.x * gridDim.x) {
    long long r = i / width, c = (i % width) * 2;
    output[i] = maximum(cell_bound(heights, rows, cols, r, c),
                        cell_bound(heights, rows, cols, r, min(c + 1, cols - 1)));
  }
}

extern "C" __global__ void terrain_tree_level(
    const double *input, long long rows, long long cols, int axis, double *output) {
  long long height = axis ? (rows + 1) / 2 : rows;
  long long width = axis ? cols : (cols + 1) / 2;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < height * width; i += (long long)blockDim.x * gridDim.x) {
    long long r = i / width, c = i % width;
    long long a = axis ? (2 * r) * cols + c : r * cols + 2 * c;
    long long b = axis ? min(2 * r + 1, rows - 1) * cols + c
                       : r * cols + min(2 * c + 1, cols - 1);
    output[i] = maximum(input[a], input[b]);
  }
}

extern "C" __global__ void terrain_tree_tail(
    double *tree, const long long *plan, int start, int levels) {
  for (int level = start; level < levels; ++level) {
    long long rows = plan[(level - 1) * 3], cols = plan[(level - 1) * 3 + 1];
    const double *input = tree + plan[(level - 1) * 3 + 2];
    long long height = plan[level * 3], width = plan[level * 3 + 1];
    double *output = tree + plan[level * 3 + 2];
    for (long long i = threadIdx.x; i < height * width; i += blockDim.x) {
      long long r = i / width, c = i % width;
      long long a = level % 2 ? (2 * r) * cols + c : r * cols + 2 * c;
      long long b = level % 2 ? min(2 * r + 1, rows - 1) * cols + c
                              : r * cols + min(2 * c + 1, cols - 1);
      output[i] = maximum(input[a], input[b]);
    }
    __syncthreads();
  }
}

extern "C" __global__ void terrain_lift(
    const double *raw, const double *geoid, const long long *rows, const long long *cols,
    const double *wr, const double *wc, long long height, long long width,
    long long geoid_width, double *output) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < height * width; i += (long long)blockDim.x * gridDim.x) {
    long long r = i / width, c = i % width;
    long long at = (long long)rows[r] * geoid_width + cols[c];
    double undulation = (1.0 - wr[r]) *
        ((1.0 - wc[c]) * geoid[at] + wc[c] * geoid[at + 1]) +
        wr[r] * ((1.0 - wc[c]) * geoid[at + geoid_width] +
                 wc[c] * geoid[at + geoid_width + 1]);
    output[i] = raw[i] + undulation;
  }
}
