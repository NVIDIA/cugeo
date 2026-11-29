// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "affine_coordinates.cuh"

namespace {

struct Pixel {
  size_t column;
  size_t row;
};

struct Classify {
  const unsigned char *xy;
  Pixel *pixels;
  void *output;
  double inverse[6];
  size_t count;
  size_t start;
  size_t width;
  size_t height;
  size_t row_stride;
  size_t axis_stride;
  size_t bands;
  uint32_t coordinate_type;
  uint32_t output_type;
  double fill;
};

struct Mapping {
  size_t output_row;
  size_t source_offset;
};

template <class Coordinate, class Sample>
__global__ void classify(Classify p) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= p.count) return;
  const auto *point = p.xy + (p.start + i) * p.row_stride;
  const double x = *reinterpret_cast<const Coordinate *>(point);
  const double y = *reinterpret_cast<const Coordinate *>(point + p.axis_stride);
  double column, row;
  cugeo_raster::affine_coordinates(p.inverse, x, y, column, row);
  Pixel pixel{SIZE_MAX, SIZE_MAX};
  // Test finite half-open coverage before any floating-to-integer conversion.
  if (isfinite(x) && isfinite(y) && isfinite(column) && isfinite(row) &&
      column >= 0.0 && row >= 0.0 && column < double(p.width) &&
      row < double(p.height)) {
    pixel = {size_t(cugeo_raster::floor_coordinate(column)),
             size_t(cugeo_raster::floor_coordinate(row))};
  }
  p.pixels[i] = pixel;
  auto *out = static_cast<Sample *>(p.output) + (p.start + i) * p.bands;
  for (size_t band = 0; band < p.bands; ++band) out[band] = Sample(p.fill);
}

template <class Coordinate>
cudaError_t classify_type(const Classify &p, cudaStream_t stream) {
  const unsigned blocks = unsigned((p.count + 255) / 256);
  switch (p.output_type) {
    case 1: classify<Coordinate, uint8_t><<<blocks, 256, 0, stream>>>(p); break;
    case 2: classify<Coordinate, uint16_t><<<blocks, 256, 0, stream>>>(p); break;
    case 3: classify<Coordinate, float><<<blocks, 256, 0, stream>>>(p); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template <class Sample>
__global__ void gather(const unsigned char *arena, const Mapping *mapping,
                       const uint32_t *bands, size_t count, size_t band_count,
                       Sample *output) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count * band_count) return;
  const Mapping point = mapping[i / band_count];
  const size_t band = i % band_count;
  const auto *source = reinterpret_cast<const Sample *>(arena + point.source_offset);
  output[point.output_row * band_count + band] = source[bands[band]];
}

}  // namespace

extern "C" int cugeo_raster_point_classify_impl(const Classify *p, size_t stream) {
  if (!p || p->count == 0) return int(cudaErrorInvalidValue);
  return int(p->coordinate_type == 4
      ? classify_type<float>(*p, reinterpret_cast<cudaStream_t>(stream))
      : classify_type<double>(*p, reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int cugeo_raster_point_gather_impl(
    const void *arena, const Mapping *mapping, const uint32_t *bands,
    size_t count, size_t band_count, uint32_t dtype, void *output, size_t stream) {
  if (count == 0) return int(cudaSuccess);
  const unsigned blocks = unsigned((count * band_count + 255) / 256);
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  const auto *bytes = static_cast<const unsigned char *>(arena);
  switch (dtype) {
    case 1: gather<<<blocks, 256, 0, s>>>(bytes, mapping, bands, count, band_count, static_cast<uint8_t *>(output)); break;
    case 2: gather<<<blocks, 256, 0, s>>>(bytes, mapping, bands, count, band_count, static_cast<uint16_t *>(output)); break;
    case 3: gather<<<blocks, 256, 0, s>>>(bytes, mapping, bands, count, band_count, static_cast<float *>(output)); break;
    default: return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}
