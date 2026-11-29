// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact four-scene UInt16/C3 pitched-BIP affine sample-to-minimum leaf.

#include "cugeo/raster/sample_minimum_cuda.h"
#include "bilinear.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

enum : uint8_t { kValid = 0, kOutside = 1 };

__device__ uint16_t convert_u16(double value) {
  return static_cast<uint16_t>(
      __double2uint_rn(fmin(65535.0, fmax(0.0, value))));
}

__device__ uint8_t sample_u16_c3(
    const uint16_t *__restrict__ source, size_t source_width,
    size_t source_height, size_t source_row_values, double source_x,
    double source_y, uint32_t interpolation, uint16_t candidate[3]) {
  if (!isfinite(source_x) || !isfinite(source_y)) return kOutside;
  if (interpolation == 1 || source_width == 1 || source_height == 1) {
    if (source_x < 0.0 || source_y < 0.0 ||
        source_x >= static_cast<double>(source_width) ||
        source_y >= static_cast<double>(source_height))
      return kOutside;
    const size_t x = static_cast<size_t>(floor(source_x));
    const size_t y = static_cast<size_t>(floor(source_y));
    const auto *input = source + y * source_row_values + x * 3;
    candidate[0] = input[0];
    candidate[1] = input[1];
    candidate[2] = input[2];
    return kValid;
  }

  size_t x0, x1, y0, y1;
  double wx, wy;
  if (!cugeo_raster_sampling::bilinear_axis(source_x, source_width, x0, x1, wx) ||
      !cugeo_raster_sampling::bilinear_axis(source_y, source_height, y0, y1, wy))
    return kOutside;
  const auto *top_left = source + y0 * source_row_values + x0 * 3;
  const auto *top_right = source + y0 * source_row_values + x1 * 3;
  const auto *bottom_left = source + y1 * source_row_values + x0 * 3;
  const auto *bottom_right = source + y1 * source_row_values + x1 * 3;
  for (size_t band = 0; band < 3; ++band) {
    const double top = top_left[band] * (1.0 - wx) + top_right[band] * wx;
    const double bottom =
        bottom_left[band] * (1.0 - wx) + bottom_right[band] * wx;
    candidate[band] = convert_u16(top * (1.0 - wy) + bottom * wy);
  }
  return kValid;
}

__global__ void sample_minimum_scene(CugeoRasterSampleMinimumParams params,
                                     unsigned scene) {
  const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t pixel_count =
      params.destination_width * params.destination_height;
  if (index >= pixel_count) return;
  const size_t row = index / params.destination_width;
  const size_t column = index % params.destination_width;
  auto *output = reinterpret_cast<uint16_t *>(
                     reinterpret_cast<uint8_t *>(params.destination) +
                     row * params.destination_row_stride) +
                 column * 3;
  if (scene == 0) {
    output[0] = 0;
    output[1] = 0;
    output[2] = 0;
    params.status[index] = kOutside;
  }

  const double destination_x = static_cast<double>(column) + 0.5;
  const double destination_y = static_cast<double>(row) + 0.5;
  const auto *transform = params.destination_to_source[scene];
  const double source_x = transform[0] + transform[1] * destination_x +
                          transform[2] * destination_y;
  const double source_y = transform[3] + transform[4] * destination_x +
                          transform[5] * destination_y;
  uint16_t candidate[3];
  if (sample_u16_c3(
          params.sources[scene], params.source_widths[scene],
          params.source_heights[scene], params.source_row_strides[scene] / 2,
          source_x, source_y, params.interpolation, candidate) != kValid)
    return;
  if (params.status[index] != kValid) {
    output[0] = candidate[0];
    output[1] = candidate[1];
    output[2] = candidate[2];
    params.status[index] = kValid;
    return;
  }
  output[0] = min(output[0], candidate[0]);
  output[1] = min(output[1], candidate[1]);
  output[2] = min(output[2], candidate[2]);
}

bool checked_mul(size_t left, size_t right, size_t *value) {
  if (left != 0 && right > SIZE_MAX / left) return false;
  *value = left * right;
  return true;
}

}  // namespace

extern "C" int cugeo_raster_sample_minimum_cuda_enqueue(
    const CugeoRasterSampleMinimumParams *params, uintptr_t stream_value,
    void **event_out) {
  if (params == nullptr || event_out == nullptr) return cudaErrorInvalidValue;
  *event_out = nullptr;
  if (params->destination == nullptr ||
      params->status == nullptr || params->destination_width == 0 ||
      params->destination_height == 0 ||
      params->destination_row_stride % sizeof(uint16_t) != 0 ||
      params->interpolation < 1 || params->interpolation > 2)
    return cudaErrorInvalidValue;
  size_t pixels;
  size_t packed_destination;
  if (!checked_mul(params->destination_width, params->destination_height,
                   &pixels) ||
      !checked_mul(params->destination_width, size_t{6},
                   &packed_destination) ||
      params->destination_row_stride < packed_destination ||
      pixels > SIZE_MAX - 255)
    return cudaErrorInvalidValue;
  for (size_t scene = 0; scene < CUGEO_RASTER_SAMPLE_MINIMUM_SCENES; ++scene) {
    size_t packed_source;
    if (params->sources[scene] == nullptr ||
        params->source_widths[scene] == 0 ||
        params->source_heights[scene] == 0 ||
        params->source_row_strides[scene] % sizeof(uint16_t) != 0 ||
        !checked_mul(params->source_widths[scene], size_t{6}, &packed_source) ||
        params->source_row_strides[scene] < packed_source)
      return cudaErrorInvalidValue;
  }
  const size_t block_count = (pixels + 255) / 256;
  if (block_count > static_cast<size_t>(std::numeric_limits<unsigned>::max()))
    return cudaErrorInvalidValue;

  cudaEvent_t event = nullptr;
  cudaError_t result = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
  if (result != cudaSuccess) return result;
  auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  for (unsigned scene = 0; scene < CUGEO_RASTER_SAMPLE_MINIMUM_SCENES; ++scene) {
    sample_minimum_scene<<<static_cast<unsigned>(block_count), 256, 0, stream>>>(
        *params, scene);
    result = cudaPeekAtLastError();
    if (result != cudaSuccess) break;
  }
  if (result == cudaSuccess) result = cudaEventRecord(event, stream);
  if (result != cudaSuccess) {
    if (cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaEventDestroy(event) != cudaSuccess)
      std::abort();
    return result;
  }
  *event_out = event;
  return cudaSuccess;
}
