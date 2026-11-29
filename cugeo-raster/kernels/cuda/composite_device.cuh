// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Launch geometry and the bitmap, status, candidate-field, state and
// provenance helpers of the composite kernels. composite.cu and the other
// composite kernel headers include it.
#pragma once

#include "cugeo/raster/composite_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kMaximumBlocks = 65535;

__host__ bool checked_pixels(size_t width, size_t height, size_t *pixels) {
  if (width == 0 || height == 0 || width > SIZE_MAX / height) return false;
  *pixels = width * height;
  return true;
}

__host__ unsigned launch_blocks(size_t work_items) {
  size_t blocks = work_items / kThreads + (work_items % kThreads != 0);
  if (blocks > kMaximumBlocks) blocks = kMaximumBlocks;
  return static_cast<unsigned>(blocks);
}

__host__ __device__ size_t bitmap_bytes(size_t pixels) {
  return pixels / 8 + (pixels % 8 != 0);
}

__device__ bool bitmap_bit(const uint8_t *bitmap, size_t index) {
  return bitmap == nullptr ||
         (bitmap[index / 8] & (uint8_t{1} << (index % 8))) != 0;
}

__host__ __device__ constexpr uint8_t candidate_status_to_output(
    uint8_t status) {
  switch (status) {
    case CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_VALID:
      return CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_VALID;
    case CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_MASKED:
      return CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_MASKED;
    case CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_OUTSIDE_SOURCE:
      return CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_OUTSIDE_SOURCE;
    case CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_SOURCE_NODATA:
      return CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_SOURCE_NODATA;
    case CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_COORDINATE_FAILURE:
      return CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_COORDINATE_FAILURE;
    case CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_TERRAIN_FAILURE:
      return CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_TERRAIN_FAILURE;
    case CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_SENSOR_FAILURE:
      return CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_SENSOR_FAILURE;
    case CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_SOURCE_FAILURE:
    default:
      return CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_SOURCE_FAILURE;
  }
}

static_assert(candidate_status_to_output(
                  CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_OUTSIDE_SOURCE) ==
              CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_OUTSIDE_SOURCE);
static_assert(
    static_cast<uint8_t>(CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_OUTSIDE_SOURCE) ==
    static_cast<uint8_t>(CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_NUMERICAL_FAILURE));
static_assert(
    static_cast<uint8_t>(CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_OUTSIDE_SOURCE) !=
    static_cast<uint8_t>(CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_NUMERICAL_FAILURE));

__device__ bool declared_valid(const CugeoRasterCompositeCudaCandidate &candidate,
                               size_t index) {
  return bitmap_bit(candidate.validity, index) &&
         (candidate.status == nullptr ||
          candidate.status[index] ==
              CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_VALID);
}

__device__ void retain_upstream_status(
    const CugeoRasterCompositeCudaCandidate &candidate,
    const CugeoRasterCompositeCudaState &state, size_t index) {
  if (state.retained_upstream_status != nullptr &&
      candidate.status != nullptr &&
      candidate.status[index] != CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_VALID &&
      state.retained_upstream_status[index] ==
          CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_VALID)
    state.retained_upstream_status[index] =
        candidate_status_to_output(candidate.status[index]);
}

__device__ bool state_bit(const uint8_t *bitmap, size_t index) {
  return bitmap != nullptr && bitmap[index] != 0;
}

__device__ void set_state_bit(uint8_t *bitmap, size_t index, bool value) {
  if (bitmap == nullptr) return;
  bitmap[index] = value ? 1 : 0;
}

__device__ void mark_numerical_failure(
    const CugeoRasterCompositeCudaState &state, size_t index) {
  set_state_bit(state.numerical_failure, index, true);
  set_state_bit(state.validity, index, false);
  set_state_bit(state.selected, index, false);
  if (state.status != nullptr)
    state.status[index] = CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_NUMERICAL_FAILURE;
}

template <typename T>
__device__ T candidate_value(const CugeoRasterCompositeCudaCandidate &candidate,
                             size_t width, size_t index, size_t band) {
  const size_t row = index / width;
  const size_t column = index - row * width;
  const auto *address = static_cast<const uint8_t *>(candidate.values) +
                        row * candidate.value_row_stride_bytes +
                        column * candidate.value_pixel_stride_bytes +
                        band * candidate.value_band_stride_bytes;
  return *reinterpret_cast<const T *>(address);
}

template <typename T, int Bands, uint32_t Dispatch>
__device__ T dispatched_candidate_value(
    const CugeoRasterCompositeCudaCandidate &candidate, size_t width,
    size_t index, size_t band) {
  if constexpr (Dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP) {
    static_assert(Bands > 0,
                  "the BIP memory path requires a fixed band count");
    const size_t row = index / width;
    const size_t column = index - row * width;
    const auto *row_values = reinterpret_cast<const T *>(
        static_cast<const uint8_t *>(candidate.values) +
        row * candidate.value_row_stride_bytes);
    return row_values[column * static_cast<size_t>(Bands) + band];
  } else {
    return candidate_value<T>(candidate, width, index, band);
  }
}

__device__ double candidate_key(
    const CugeoRasterCompositeCudaCandidate &candidate, size_t width,
    size_t index) {
  const size_t row = index / width;
  const size_t column = index - row * width;
  const auto *address = reinterpret_cast<const uint8_t *>(candidate.key) +
                        row * candidate.key_row_stride_bytes +
                        column * candidate.key_pixel_stride_bytes;
  return *reinterpret_cast<const double *>(address);
}

__device__ double candidate_f64_field(const double *field, size_t row_stride,
                                      size_t pixel_stride, size_t width,
                                      size_t index) {
  const size_t row = index / width;
  const size_t column = index - row * width;
  const auto *address = reinterpret_cast<const uint8_t *>(field) +
                        row * row_stride + column * pixel_stride;
  return *reinterpret_cast<const double *>(address);
}

__device__ uint32_t candidate_qa(
    const CugeoRasterCompositeCudaCandidate &candidate, size_t width,
    size_t index) {
  const size_t row = index / width;
  const size_t column = index - row * width;
  const auto *address =
      reinterpret_cast<const uint8_t *>(candidate.qa_class) +
      row * candidate.qa_row_stride_bytes +
      column * candidate.qa_pixel_stride_bytes;
  return *reinterpret_cast<const uint32_t *>(address);
}

__device__ double candidate_score(
    const CugeoRasterCompositeCudaCandidate &candidate, size_t width,
    size_t index) {
  return candidate_f64_field(candidate.score, candidate.score_row_stride_bytes,
                             candidate.score_pixel_stride_bytes, width, index);
}

__device__ double candidate_metric(
    const CugeoRasterCompositeCudaCandidate &candidate, size_t width,
    size_t index) {
  return candidate_f64_field(candidate.metric,
                             candidate.metric_row_stride_bytes,
                             candidate.metric_pixel_stride_bytes, width,
                             index);
}

template <typename T>
__device__ T state_value(const CugeoRasterCompositeCudaState &state, size_t index,
                         size_t band) {
  const auto *address = static_cast<const uint8_t *>(state.selected_values) +
                        index * state.selected_pixel_stride_bytes +
                        band * state.selected_band_stride_bytes;
  return *reinterpret_cast<const T *>(address);
}

template <typename T>
__device__ void set_state_value(const CugeoRasterCompositeCudaState &state,
                                size_t index, size_t band, T value) {
  auto *address = static_cast<uint8_t *>(state.selected_values) +
                  index * state.selected_pixel_stride_bytes +
                  band * state.selected_band_stride_bytes;
  *reinterpret_cast<T *>(address) = value;
}

template <typename T>
__device__ bool finite_value(T) {
  return true;
}

template <>
__device__ bool finite_value<float>(float value) {
  return isfinite(value);
}

template <typename T, int Bands, uint32_t Dispatch>
__device__ bool finite_candidate(
    const CugeoRasterCompositeCudaAccumulateParams &params, size_t index) {
  const size_t bands = Bands == 0 ? params.bands : static_cast<size_t>(Bands);
  for (size_t band = 0; band < bands; ++band) {
    if (!finite_value(dispatched_candidate_value<T, Bands, Dispatch>(
            params.candidate, params.width, index, band)))
      return false;
  }
  return true;
}

template <typename T, int Bands, uint32_t Dispatch>
__device__ bool finite_medoid_candidate(
    const CugeoRasterCompositeCudaMedoidParams &params, size_t index) {
  const size_t bands = Bands == 0 ? params.bands : static_cast<size_t>(Bands);
  for (size_t band = 0; band < bands; ++band) {
    if (!finite_value(dispatched_candidate_value<T, Bands, Dispatch>(
            params.candidate, params.width, index, band)))
      return false;
  }
  return true;
}

__device__ bool next_count(const CugeoRasterCompositeCudaState &state,
                           size_t index, uint32_t *next) {
  if (state.count[index] == UINT32_MAX) {
    mark_numerical_failure(state, index);
    return false;
  }
  *next = state.count[index] + 1;
  state.count[index] = *next;
  set_state_bit(state.validity, index, true);
  if (state.status != nullptr)
    state.status[index] = CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_VALID;
  return true;
}

__device__ void set_provenance(
    const CugeoRasterCompositeCudaState &state,
    const CugeoRasterCompositeCudaCandidate &candidate, size_t index) {
  if (state.selected_ordinal != nullptr)
    state.selected_ordinal[index] = candidate.ordinal;
  if (state.selected_scene_id != nullptr)
    state.selected_scene_id[index] = candidate.scene_id;
  if (state.selected_timestamp != nullptr)
    state.selected_timestamp[index] = candidate.timestamp;
}

template <typename T, int Bands, uint32_t Dispatch>
__device__ void copy_candidate(
    const CugeoRasterCompositeCudaAccumulateParams &params, size_t index) {
  const size_t bands = Bands == 0 ? params.bands : static_cast<size_t>(Bands);
  for (size_t band = 0; band < bands; ++band)
    set_state_value<T>(params.state, index, band,
                       dispatched_candidate_value<T, Bands, Dispatch>(
                           params.candidate, params.width, index, band));
}

template <typename T, int Bands, uint32_t Dispatch>
__device__ void copy_medoid_candidate(
    const CugeoRasterCompositeCudaMedoidParams &params, size_t index) {
  const size_t bands = Bands == 0 ? params.bands : static_cast<size_t>(Bands);
  for (size_t band = 0; band < bands; ++band)
    set_state_value<T>(params.state, index, band,
                       dispatched_candidate_value<T, Bands, Dispatch>(
                           params.candidate, params.width, index, band));
}

__device__ bool provenance_tie_better(
    const CugeoRasterCompositeCudaState &state,
    const CugeoRasterCompositeCudaCandidate &candidate, size_t index,
    uint32_t time_tie, uint32_t ordinal_tie) {
  if (time_tie == CUGEO_RASTER_COMPOSITE_CUDA_TIME_EARLIEST &&
      candidate.timestamp != state.selected_timestamp[index])
    return candidate.timestamp < state.selected_timestamp[index];
  if (time_tie == CUGEO_RASTER_COMPOSITE_CUDA_TIME_LATEST &&
      candidate.timestamp != state.selected_timestamp[index])
    return candidate.timestamp > state.selected_timestamp[index];
  if (candidate.ordinal != state.selected_ordinal[index])
    return ordinal_tie == CUGEO_RASTER_COMPOSITE_CUDA_ORDINAL_LOWER
               ? candidate.ordinal < state.selected_ordinal[index]
               : candidate.ordinal > state.selected_ordinal[index];
  return candidate.scene_id < state.selected_scene_id[index];
}

template <typename T>
__device__ bool less_extreme(T candidate, T selected) {
  return candidate < selected;
}

template <typename T>
__device__ bool greater_extreme(T candidate, T selected) {
  return candidate > selected;
}

template <typename T>
__device__ int directed_compare(T candidate, T selected,
                                uint32_t direction) {
  if (candidate == selected) return 0;
  const bool better = direction == CUGEO_RASTER_COMPOSITE_CUDA_MINIMIZE
                          ? candidate < selected
                          : candidate > selected;
  return better ? 1 : -1;
}

__device__ uint64_t timestamp_distance(int64_t value, int64_t target) {
  return value >= target ? static_cast<uint64_t>(value) -
                               static_cast<uint64_t>(target)
                         : static_cast<uint64_t>(target) -
                               static_cast<uint64_t>(value);
}

}  // namespace
