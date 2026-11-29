// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Initialization, accumulation and medoid-selection kernels of the composite
// reducers. They use the helpers of composite_device.cuh.
#pragma once

#include "composite_device.cuh"

#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace {

template <typename T, int Bands, int Reducer, uint32_t Dispatch>
__global__ void accumulate_kernel(CugeoRasterCompositeCudaAccumulateParams params,
                                  size_t pixels) {
  if (params.validation_error != nullptr && *params.validation_error != 0) return;
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t bytes = bitmap_bytes(pixels);
  for (size_t byte_index = first; byte_index < bytes; byte_index += stride) {
    const size_t first_pixel = byte_index * 8;
    for (size_t lane = 0; lane < 8 && first_pixel + lane < pixels; ++lane) {
      const size_t index = first_pixel + lane;
      if (state_bit(params.state.numerical_failure, index)) continue;
      if (!declared_valid(params.candidate, index)) {
        retain_upstream_status(params.candidate, params.state, index);
        continue;
      }
      if (!finite_candidate<T, Bands, Dispatch>(params, index)) {
        mark_numerical_failure(params.state, index);
        continue;
      }
      double key = 0.0;
      double score = 0.0;
      double metric = 0.0;
      uint32_t qa_class = 0;
      if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MIN ||
                    Reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MAX) {
        key = candidate_key(params.candidate, params.width, index);
        if (!isfinite(key)) {
          mark_numerical_failure(params.state, index);
          continue;
        }
      } else if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_BEST_PIXEL) {
        qa_class = candidate_qa(params.candidate, params.width, index);
        score = candidate_score(params.candidate, params.width, index);
        metric = candidate_metric(params.candidate, params.width, index);
        if (!isfinite(score) || !isfinite(metric)) {
          mark_numerical_failure(params.state, index);
          continue;
        }
      } else if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_GAP_FILL) {
        qa_class = candidate_qa(params.candidate, params.width, index);
      }

      const bool had_value =
          (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_MIN ||
           Reducer == CUGEO_RASTER_COMPOSITE_CUDA_MAX ||
           Reducer == CUGEO_RASTER_COMPOSITE_CUDA_MOMENTS)
              ? state_bit(params.state.validity, index)
              : state_bit(params.state.selected, index);
      uint32_t updated_count;
      if (!next_count(params.state, index, &updated_count)) continue;

      if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_MOMENTS) {
        const size_t bands =
            Bands == 0 ? params.bands : static_cast<size_t>(Bands);
        const double count = static_cast<double>(updated_count);
        const bool accumulate_integer = params.state.integer_sum != nullptr;
        const bool accumulate_sum = params.state.sum != nullptr;
        const bool accumulate_welford =
            params.state.mean != nullptr && params.state.m2 != nullptr;
        bool finite = true;
        for (size_t band = 0; band < bands; ++band) {
          const size_t offset = index * params.bands + band;
          const double value = static_cast<double>(
              dispatched_candidate_value<T, Bands, Dispatch>(
                  params.candidate, params.width, index, band));
          if (accumulate_integer) {
            const uint64_t addend = static_cast<uint64_t>(value);
            finite = finite &&
                     params.state.integer_sum[offset] <= UINT64_MAX - addend;
          }
          if (accumulate_sum)
            finite = finite && isfinite(params.state.sum[offset] + value);
          if (accumulate_welford) {
            const double delta = value - params.state.mean[offset];
            const double mean = params.state.mean[offset] + delta / count;
            const double delta2 = value - mean;
            const double m2 = params.state.m2[offset] + delta * delta2;
            finite = finite && isfinite(mean) && isfinite(m2) && m2 >= 0.0;
          }
        }
        if (!finite) {
          mark_numerical_failure(params.state, index);
          continue;
        }
        for (size_t band = 0; band < bands; ++band) {
          const size_t offset = index * params.bands + band;
          const double value = static_cast<double>(
              dispatched_candidate_value<T, Bands, Dispatch>(
                  params.candidate, params.width, index, band));
          if (accumulate_integer)
            params.state.integer_sum[offset] += static_cast<uint64_t>(value);
          if (accumulate_sum) params.state.sum[offset] += value;
          if (accumulate_welford) {
            const double delta = value - params.state.mean[offset];
            params.state.mean[offset] += delta / count;
            const double delta2 = value - params.state.mean[offset];
            params.state.m2[offset] += delta * delta2;
          }
        }
        continue;
      }

      bool update = !had_value;
      if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_LAST) {
        update = true;
      } else if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MIN ||
                           Reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MAX) {
        if (!update) {
          const double selected = params.state.best_key[index];
          if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MIN)
            update = key < selected;
          else
            update = key > selected;
          if (key == selected)
            update = provenance_tie_better(
                params.state, params.candidate, index, params.time_tie,
                params.ordinal_tie);
        }
      } else if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_BEST_PIXEL) {
        if (!update) {
          int comparison = directed_compare(
              qa_class, params.state.selected_qa_class[index],
              params.qa_direction);
          if (comparison == 0)
            comparison = directed_compare(
                score, params.state.selected_score[index],
                params.score_direction);
          if (comparison == 0)
            comparison = directed_compare(
                metric, params.state.selected_metric[index],
                params.metric_direction);
          update = comparison > 0 ||
                   (comparison == 0 && provenance_tie_better(
                                           params.state, params.candidate,
                                           index, params.time_tie,
                                           params.ordinal_tie));
        }
      } else if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_GAP_FILL) {
        if (!update) {
          const int comparison = directed_compare(
              qa_class, params.state.selected_qa_class[index],
              params.qa_direction);
          if (comparison != 0) {
            update = comparison > 0;
          } else if (params.has_target_timestamp != 0) {
            const uint64_t candidate_distance = timestamp_distance(
                params.candidate.timestamp, params.target_timestamp);
            const uint64_t selected_distance = timestamp_distance(
                params.state.selected_timestamp[index],
                params.target_timestamp);
            update = candidate_distance != selected_distance
                         ? candidate_distance < selected_distance
                         : provenance_tie_better(
                               params.state, params.candidate, index,
                               params.time_tie, params.ordinal_tie);
          } else {
            update = provenance_tie_better(
                params.state, params.candidate, index, params.time_tie,
                params.ordinal_tie);
          }
        }
      }

      if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_MIN ||
                    Reducer == CUGEO_RASTER_COMPOSITE_CUDA_MAX) {
        const size_t bands =
            Bands == 0 ? params.bands : static_cast<size_t>(Bands);
        for (size_t band = 0; band < bands; ++band) {
          const T value = dispatched_candidate_value<T, Bands, Dispatch>(
              params.candidate, params.width, index, band);
          if (!had_value ||
              (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_MIN
                   ? less_extreme(value,
                                  state_value<T>(params.state, index, band))
                   : greater_extreme(value,
                                     state_value<T>(params.state, index, band))))
            set_state_value<T>(params.state, index, band, value);
        }
      } else if (update) {
        copy_candidate<T, Bands, Dispatch>(params, index);
        set_provenance(params.state, params.candidate, index);
        if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MIN ||
                      Reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MAX)
          params.state.best_key[index] = key;
        if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_BEST_PIXEL) {
          params.state.selected_qa_class[index] = qa_class;
          params.state.selected_score[index] = score;
          params.state.selected_metric[index] = metric;
          params.state.best_key[index] = score;
        }
        if constexpr (Reducer == CUGEO_RASTER_COMPOSITE_CUDA_GAP_FILL) {
          params.state.selected_qa_class[index] = qa_class;
          params.state.best_key[index] = static_cast<double>(qa_class);
        }
        set_state_bit(params.state.selected, index, true);
      }
    }
  }
}

__global__ void initialize_kernel(CugeoRasterCompositeCudaInitializeParams params,
                                  size_t pixels) {
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t bytes = bitmap_bytes(pixels);
  for (size_t byte_index = first; byte_index < bytes; byte_index += stride) {
    const size_t first_pixel = byte_index * 8;
    for (size_t lane = 0; lane < 8 && first_pixel + lane < pixels; ++lane) {
      const size_t index = first_pixel + lane;
      params.state.validity[index] = 0;
      if (params.state.selected != nullptr) params.state.selected[index] = 0;
      params.state.numerical_failure[index] = 0;
      params.state.count[index] = 0;
      params.state.status[index] =
          CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_NO_OBSERVATIONS;
      if (params.state.retained_upstream_status != nullptr)
        params.state.retained_upstream_status[index] =
            CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_VALID;
      if (params.state.selected_ordinal != nullptr)
        params.state.selected_ordinal[index] =
            CUGEO_RASTER_COMPOSITE_CUDA_NO_SCENE_ORDINAL;
      if (params.state.selected_scene_id != nullptr)
        params.state.selected_scene_id[index] =
            CUGEO_RASTER_COMPOSITE_CUDA_NO_SCENE_ID;
      if (params.state.selected_timestamp != nullptr)
        params.state.selected_timestamp[index] =
            CUGEO_RASTER_COMPOSITE_CUDA_NO_TIMESTAMP;
      if (params.state.best_key != nullptr) params.state.best_key[index] = 0.0;
      if (params.state.selected_qa_class != nullptr)
        params.state.selected_qa_class[index] = 0;
      if (params.state.selected_score != nullptr)
        params.state.selected_score[index] = 0.0;
      if (params.state.selected_metric != nullptr)
        params.state.selected_metric[index] = 0.0;
      if (params.state.best_distance != nullptr)
        params.state.best_distance[index] = 0.0;
      if (params.state.radix_prefix != nullptr)
        params.state.radix_prefix[index] = 0;
      if (params.state.radix_rank != nullptr)
        params.state.radix_rank[index] = 0;
      if (params.state.radix_zero_witness != nullptr)
        params.state.radix_zero_witness[index] = 0;
      if (params.state.radix_counters != nullptr) {
        for (unsigned digit = 0; digit < 16; ++digit)
          params.state.radix_counters[index * 16 + digit] = 0;
      }
      for (size_t band = 0; band < params.bands; ++band) {
        const size_t offset = index * params.bands + band;
        if (params.state.integer_sum != nullptr)
          params.state.integer_sum[offset] = 0;
        if (params.state.sum != nullptr) params.state.sum[offset] = 0.0;
        if (params.state.mean != nullptr) params.state.mean[offset] = 0.0;
        if (params.state.m2 != nullptr) params.state.m2[offset] = 0.0;
      }
    }
  }
}

__global__ void begin_medoid_kernel(
    CugeoRasterCompositeCudaInitializeParams params, size_t pixels) {
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t bytes = bitmap_bytes(pixels);
  for (size_t byte_index = first; byte_index < bytes; byte_index += stride) {
    const size_t first_pixel = byte_index * 8;
    for (size_t lane = 0; lane < 8 && first_pixel + lane < pixels; ++lane) {
      const size_t index = first_pixel + lane;
      params.state.selected[index] = 0;
      params.state.best_distance[index] = CUDART_INF;
      if (state_bit(params.state.validity, index) &&
          !state_bit(params.state.numerical_failure, index)) {
        bool finite = true;
        for (size_t band = 0; band < params.bands; ++band) {
          const size_t offset = index * params.bands + band;
          const double center =
              params.state.sum[offset] /
              static_cast<double>(params.state.count[index]);
          finite = finite && isfinite(center);
          params.state.mean[offset] = center;
        }
        if (!finite) mark_numerical_failure(params.state, index);
      }
      if (params.state.selected_ordinal != nullptr)
        params.state.selected_ordinal[index] =
            CUGEO_RASTER_COMPOSITE_CUDA_NO_SCENE_ORDINAL;
      if (params.state.selected_scene_id != nullptr)
        params.state.selected_scene_id[index] =
            CUGEO_RASTER_COMPOSITE_CUDA_NO_SCENE_ID;
      if (params.state.selected_timestamp != nullptr)
        params.state.selected_timestamp[index] =
            CUGEO_RASTER_COMPOSITE_CUDA_NO_TIMESTAMP;
    }
  }
}

template <typename T, int Bands, uint32_t Dispatch>
__global__ void medoid_kernel(CugeoRasterCompositeCudaMedoidParams params,
                              size_t pixels) {
  if (params.validation_error != nullptr && *params.validation_error != 0) return;
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t bytes = bitmap_bytes(pixels);
  for (size_t byte_index = first; byte_index < bytes; byte_index += stride) {
    const size_t first_pixel = byte_index * 8;
    for (size_t lane = 0; lane < 8 && first_pixel + lane < pixels; ++lane) {
      const size_t index = first_pixel + lane;
      if (state_bit(params.state.numerical_failure, index) ||
          params.state.count[index] == 0)
        continue;
      if (!declared_valid(params.candidate, index)) {
        retain_upstream_status(params.candidate, params.state, index);
        continue;
      }
      if (!finite_medoid_candidate<T, Bands, Dispatch>(params, index)) {
        mark_numerical_failure(params.state, index);
        continue;
      }
      const size_t bands =
          Bands == 0 ? params.bands : static_cast<size_t>(Bands);
      double distance = 0.0;
      for (size_t band = 0; band < bands; ++band) {
        const size_t offset = index * params.bands + band;
        const double delta = static_cast<double>(
                                 dispatched_candidate_value<T, Bands, Dispatch>(
                                     params.candidate, params.width, index,
                                     band)) -
                             params.state.mean[offset];
        distance += delta * delta;
      }
      if (!isfinite(distance)) {
        mark_numerical_failure(params.state, index);
        continue;
      }
      const bool had_selection = state_bit(params.state.selected, index);
      bool update = !had_selection ||
                    distance < params.state.best_distance[index];
      if (had_selection && distance == params.state.best_distance[index])
        update = provenance_tie_better(
            params.state, params.candidate, index, params.time_tie,
            params.ordinal_tie);
      if (update) {
        copy_medoid_candidate<T, Bands, Dispatch>(params, index);
        params.state.best_distance[index] = distance;
        set_provenance(params.state, params.candidate, index);
        set_state_bit(params.state.selected, index, true);
      }
    }
  }
}

}  // namespace
