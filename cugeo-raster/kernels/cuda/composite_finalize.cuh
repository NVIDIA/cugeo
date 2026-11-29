// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Output conversion and the finalize kernel of the composite reducers. They
// use the helpers of composite_device.cuh.
#pragma once

#include "composite_device.cuh"

#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace {

template <typename T>
__device__ T convert_output(double value);

template <>
__device__ uint8_t convert_output<uint8_t>(double value) {
  return static_cast<uint8_t>(
      __double2uint_rn(fmin(255.0, fmax(0.0, value))));
}

template <>
__device__ uint16_t convert_output<uint16_t>(double value) {
  return static_cast<uint16_t>(
      __double2uint_rn(fmin(65535.0, fmax(0.0, value))));
}

template <>
__device__ float convert_output<float>(double value) {
  return static_cast<float>(value);
}

template <>
__device__ double convert_output<double>(double value) {
  return value;
}

template <typename T>
__device__ bool representable_output(double value) {
  return isfinite(value);
}

template <>
__device__ bool representable_output<float>(double value) {
  return isfinite(value) && isfinite(static_cast<float>(value));
}

template <typename T, int Bands, uint32_t Dispatch>
__device__ void set_output_value(const CugeoRasterCompositeCudaFinalizeParams &p,
                                 size_t index, size_t band, T value) {
  const size_t row = index / p.width;
  const size_t column = index - row * p.width;
  auto *row_address = static_cast<uint8_t *>(p.output.values) +
                      row * p.output.value_row_stride_bytes;
  if constexpr (Dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP) {
    static_assert(Bands > 0,
                  "the BIP memory path requires a fixed band count");
    auto *row_values = reinterpret_cast<T *>(row_address);
    row_values[column * static_cast<size_t>(Bands) + band] = value;
  } else {
    auto *address = row_address +
                    column * p.output.value_pixel_stride_bytes +
                    band * p.output.value_band_stride_bytes;
    *reinterpret_cast<T *>(address) = value;
  }
}

__device__ double radix_value(const CugeoRasterCompositeCudaState &state,
                              size_t index, uint32_t encoded, uint32_t dtype) {
  if (dtype == CUGEO_RASTER_COMPOSITE_CUDA_UINT8)
    return static_cast<double>(encoded & 0xffu);
  if (dtype == CUGEO_RASTER_COMPOSITE_CUDA_UINT16)
    return static_cast<double>(encoded & 0xffffu);
  uint32_t bits = (encoded & 0x80000000u) != 0
                      ? encoded ^ 0x80000000u
                      : ~encoded;
  if (bits == 0 && state.radix_zero_witness != nullptr &&
      state.radix_zero_witness[index] == 2)
    bits = 0x80000000u;
  return static_cast<double>(__uint_as_float(bits));
}

template <int Result>
__device__ double finalize_value(
    const CugeoRasterCompositeCudaFinalizeParams &params, size_t index,
    size_t band) {
  const size_t offset = index * params.bands + band;
  if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SUM)
    return params.state.sum != nullptr
               ? params.state.sum[offset]
               : static_cast<double>(params.state.integer_sum[offset]);
  if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_MEAN)
    return params.state.mean != nullptr
               ? params.state.mean[offset]
               : (params.state.sum != nullptr
                      ? params.state.sum[offset]
                      : static_cast<double>(params.state.integer_sum[offset])) /
                     static_cast<double>(params.state.count[index]);
  if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_COUNT)
    return static_cast<double>(params.state.count[index]);
  if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_VARIANCE)
    return fmax(0.0, params.state.m2[offset] /
                         static_cast<double>(params.state.count[index]));
  if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_STDDEV)
    return sqrt(fmax(0.0, params.state.m2[offset] /
                              static_cast<double>(params.state.count[index])));
  if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_VARIANCE)
    return params.state.count[index] > 1
               ? fmax(0.0, params.state.m2[offset] /
                               static_cast<double>(params.state.count[index] - 1))
               : CUDART_NAN;
  if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_STDDEV)
    return params.state.count[index] > 1
               ? sqrt(fmax(
                     0.0, params.state.m2[offset] /
                              static_cast<double>(params.state.count[index] - 1)))
               : CUDART_NAN;
  if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_RADIX)
    return radix_value(params.state, index, params.state.radix_prefix[index],
                       params.dtype);
  return 0.0;
}

template <typename InputT, typename OutputT, int Bands, int Result>
__device__ bool finite_final_result(
    const CugeoRasterCompositeCudaFinalizeParams &params, size_t index) {
  if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SELECTED) {
    const size_t bands = Bands == 0 ? params.bands : static_cast<size_t>(Bands);
    for (size_t band = 0; band < bands; ++band) {
      const double value =
          static_cast<double>(state_value<InputT>(params.state, index, band));
      if (!representable_output<OutputT>(value)) return false;
    }
    return true;
  } else {
    const size_t bands = Bands == 0 ? params.bands : static_cast<size_t>(Bands);
    for (size_t band = 0; band < bands; ++band) {
      if (!representable_output<OutputT>(
              finalize_value<Result>(params, index, band)))
        return false;
    }
    return true;
  }
}

template <typename InputT, typename OutputT, int Bands, int Result,
          uint32_t Dispatch>
__global__ void finalize_kernel(CugeoRasterCompositeCudaFinalizeParams params,
                                size_t pixels, size_t bytes) {
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t byte_index = first; byte_index < bytes; byte_index += stride) {
    const size_t first_pixel = byte_index * 8;
    uint8_t validity =
        params.output.validity == nullptr ? 0 : params.output.validity[byte_index];
    for (size_t lane = 0; lane < 8 && first_pixel + lane < pixels; ++lane) {
      const size_t index = first_pixel + lane;
      const bool observed = state_bit(params.state.validity, index);
      if (observed && !state_bit(params.state.numerical_failure, index) &&
          params.state.selected != nullptr &&
          !state_bit(params.state.selected, index))
        mark_numerical_failure(params.state, index);
      bool valid = observed &&
                   !state_bit(params.state.numerical_failure, index);
      if (valid &&
          !finite_final_result<InputT, OutputT, Bands, Result>(params, index)) {
        mark_numerical_failure(params.state, index);
        valid = false;
      }
      const size_t bands =
          Bands == 0 ? params.bands : static_cast<size_t>(Bands);
      for (size_t band = 0; band < bands; ++band) {
        OutputT value;
        if (!valid) {
          value = convert_output<OutputT>(params.fill);
        } else if constexpr (Result ==
                             CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SELECTED) {
          value = convert_output<OutputT>(static_cast<double>(
              state_value<InputT>(params.state, index, band)));
        } else {
          value = convert_output<OutputT>(
              finalize_value<Result>(params, index, band));
        }
        set_output_value<OutputT, Bands, Dispatch>(params, index, band, value);
        if (params.output.uncertainty != nullptr) {
          double uncertainty = params.fill;
          if (valid && params.state.m2 != nullptr) {
            if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_VARIANCE ||
                          Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_STDDEV ||
                          Result ==
                              CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_VARIANCE ||
                          Result ==
                              CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_STDDEV)
              uncertainty = finalize_value<Result>(params, index, band);
          }
          params.output.uncertainty[index * params.bands + band] = uncertainty;
        }
      }

      if (params.output.status != nullptr) {
        uint8_t status =
            state_bit(params.state.numerical_failure, index)
                ? CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_NUMERICAL_FAILURE
                : (valid ? CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_VALID
                         : CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_NO_OBSERVATIONS);
        if (!valid && !state_bit(params.state.numerical_failure, index) &&
            params.state.retained_upstream_status != nullptr &&
            params.state.retained_upstream_status[index] !=
                CUGEO_RASTER_COMPOSITE_CUDA_OUTPUT_VALID)
          status = params.state.retained_upstream_status[index];
        params.output.status[index] = status;
      }
      if (params.output.count != nullptr)
        params.output.count[index] =
            static_cast<uint64_t>(params.state.count[index]);
      if (params.output.selected_ordinal != nullptr)
        params.output.selected_ordinal[index] =
            valid && params.state.selected_ordinal != nullptr
                ? params.state.selected_ordinal[index]
                : CUGEO_RASTER_COMPOSITE_CUDA_NO_SCENE_ORDINAL;
      if (params.output.selected_scene_id != nullptr)
        params.output.selected_scene_id[index] =
            valid && params.state.selected_scene_id != nullptr
                ? params.state.selected_scene_id[index]
                : CUGEO_RASTER_COMPOSITE_CUDA_NO_SCENE_ID;
      if (params.output.selected_timestamp != nullptr)
        params.output.selected_timestamp[index] =
            valid && params.state.selected_timestamp != nullptr
                ? params.state.selected_timestamp[index]
                : CUGEO_RASTER_COMPOSITE_CUDA_NO_TIMESTAMP;
      if (params.output.quality != nullptr) {
        double quality = CUDART_NAN;
        if (valid) {
          if constexpr (Result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_RADIX)
            quality = radix_value(params.state, index,
                                  params.state.radix_prefix[index],
                                  params.dtype);
          else if (params.state.best_distance != nullptr &&
                   params.state.best_key == nullptr)
            quality = params.state.best_distance[index];
          else if (params.state.best_key != nullptr)
            quality = params.state.best_key[index];
        }
        params.output.quality[index] = quality;
      }
      if (params.output.validity != nullptr) {
        const uint8_t mask = uint8_t{1} << lane;
        validity = valid ? validity | mask : validity & ~mask;
      }
    }
    if (params.output.validity != nullptr)
      params.output.validity[byte_index] = validity;
  }
}

}  // namespace
