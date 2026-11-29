// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/raster/composite_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <climits>
#include <cstddef>
#include <cstdint>

#include "composite_device.cuh"
#include "composite_accumulate.cuh"
#include "composite_radix.cuh"
#include "composite_finalize.cuh"

namespace {

template <typename T, int Bands, uint32_t Dispatch>
void launch_accumulate_reducer(const CugeoRasterCompositeCudaAccumulateParams &p,
                               size_t pixels, unsigned blocks,
                               cudaStream_t stream) {
  switch (p.reducer) {
    case CUGEO_RASTER_COMPOSITE_CUDA_FIRST:
      accumulate_kernel<T, Bands, CUGEO_RASTER_COMPOSITE_CUDA_FIRST, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_LAST:
      accumulate_kernel<T, Bands, CUGEO_RASTER_COMPOSITE_CUDA_LAST, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_MIN:
      accumulate_kernel<T, Bands, CUGEO_RASTER_COMPOSITE_CUDA_MIN, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_MAX:
      accumulate_kernel<T, Bands, CUGEO_RASTER_COMPOSITE_CUDA_MAX, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MIN:
      accumulate_kernel<T, Bands, CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MIN,
                        Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MAX:
      accumulate_kernel<T, Bands, CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MAX,
                        Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_MOMENTS:
      accumulate_kernel<T, Bands, CUGEO_RASTER_COMPOSITE_CUDA_MOMENTS, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_BEST_PIXEL:
      accumulate_kernel<T, Bands, CUGEO_RASTER_COMPOSITE_CUDA_BEST_PIXEL,
                        Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_GAP_FILL:
      accumulate_kernel<T, Bands, CUGEO_RASTER_COMPOSITE_CUDA_GAP_FILL, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
  }
}

template <typename T>
void launch_accumulate_bands(const CugeoRasterCompositeCudaAccumulateParams &p,
                             size_t pixels, unsigned blocks,
                             cudaStream_t stream) {
  if (p.dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC) {
    launch_accumulate_reducer<T, 0,
                              CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC>(
        p, pixels, blocks, stream);
    return;
  }
  switch (p.bands) {
    case 1:
      launch_accumulate_reducer<T, 1, CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>(
          p, pixels, blocks, stream);
      break;
    case 3:
      launch_accumulate_reducer<T, 3, CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>(
          p, pixels, blocks, stream);
      break;
    case 4:
      launch_accumulate_reducer<T, 4, CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>(
          p, pixels, blocks, stream);
      break;
    case 8:
      launch_accumulate_reducer<T, 8, CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>(
          p, pixels, blocks, stream);
      break;
    default:
      launch_accumulate_reducer<T, 0,
                                CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC>(
          p, pixels, blocks, stream);
      break;
  }
}

template <typename T>
void launch_medoid_bands(const CugeoRasterCompositeCudaMedoidParams &p,
                         size_t pixels, unsigned blocks, cudaStream_t stream) {
  if (p.dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC) {
    medoid_kernel<T, 0, CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC>
        <<<blocks, kThreads, 0, stream>>>(p, pixels);
    return;
  }
  switch (p.bands) {
    case 1:
      medoid_kernel<T, 1, CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case 3:
      medoid_kernel<T, 3, CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    case 4:
      medoid_kernel<T, 4, CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
    default:
      medoid_kernel<T, 0, CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC>
          <<<blocks, kThreads, 0, stream>>>(p, pixels);
      break;
  }
}

template <typename InputT, typename OutputT, int Bands, uint32_t Dispatch>
void launch_finalize_result(const CugeoRasterCompositeCudaFinalizeParams &p,
                            size_t pixels, size_t bytes, unsigned blocks,
                            cudaStream_t stream) {
  switch (p.result) {
    case CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SELECTED:
      finalize_kernel<InputT, OutputT, Bands,
                      CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SELECTED, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels, bytes);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SUM:
      finalize_kernel<InputT, OutputT, Bands,
                      CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SUM, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels, bytes);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_RESULT_MEAN:
      finalize_kernel<InputT, OutputT, Bands,
                      CUGEO_RASTER_COMPOSITE_CUDA_RESULT_MEAN, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels, bytes);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_RESULT_VARIANCE:
      finalize_kernel<InputT, OutputT, Bands,
                      CUGEO_RASTER_COMPOSITE_CUDA_RESULT_VARIANCE, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels, bytes);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_RESULT_STDDEV:
      finalize_kernel<InputT, OutputT, Bands,
                      CUGEO_RASTER_COMPOSITE_CUDA_RESULT_STDDEV, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels, bytes);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_RESULT_RADIX:
      finalize_kernel<InputT, OutputT, Bands,
                      CUGEO_RASTER_COMPOSITE_CUDA_RESULT_RADIX, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels, bytes);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_RESULT_COUNT:
      finalize_kernel<InputT, OutputT, Bands,
                      CUGEO_RASTER_COMPOSITE_CUDA_RESULT_COUNT, Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels, bytes);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_VARIANCE:
      finalize_kernel<InputT, OutputT, Bands,
                      CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_VARIANCE,
                      Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels, bytes);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_STDDEV:
      finalize_kernel<InputT, OutputT, Bands,
                      CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_STDDEV,
                      Dispatch>
          <<<blocks, kThreads, 0, stream>>>(p, pixels, bytes);
      break;
  }
}

template <typename InputT, typename OutputT>
void launch_finalize_bands(const CugeoRasterCompositeCudaFinalizeParams &p,
                           size_t pixels, size_t bytes, unsigned blocks,
                           cudaStream_t stream) {
  if (p.dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC) {
    launch_finalize_result<InputT, OutputT, 0,
                           CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC>(
        p, pixels, bytes, blocks, stream);
    return;
  }
  switch (p.bands) {
    case 1:
      launch_finalize_result<InputT, OutputT, 1,
                             CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>(
          p, pixels, bytes, blocks, stream);
      break;
    case 3:
      launch_finalize_result<InputT, OutputT, 3,
                             CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>(
          p, pixels, bytes, blocks, stream);
      break;
    case 4:
      launch_finalize_result<InputT, OutputT, 4,
                             CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP>(
          p, pixels, bytes, blocks, stream);
      break;
    default:
      launch_finalize_result<InputT, OutputT, 0,
                             CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC>(
          p, pixels, bytes, blocks, stream);
      break;
  }
}

template <typename InputT>
void launch_finalize_output(const CugeoRasterCompositeCudaFinalizeParams &p,
                            size_t pixels, size_t bytes, unsigned blocks,
                            cudaStream_t stream) {
  switch (p.output_dtype) {
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT8:
      launch_finalize_bands<InputT, uint8_t>(p, pixels, bytes, blocks, stream);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT16:
      launch_finalize_bands<InputT, uint16_t>(p, pixels, bytes, blocks, stream);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32:
      launch_finalize_bands<InputT, float>(p, pixels, bytes, blocks, stream);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_FLOAT64:
      launch_finalize_bands<InputT, double>(p, pixels, bytes, blocks, stream);
      break;
  }
}

bool valid_dtype(uint32_t dtype) {
  return dtype == CUGEO_RASTER_COMPOSITE_CUDA_UINT8 ||
         dtype == CUGEO_RASTER_COMPOSITE_CUDA_UINT16 ||
         dtype == CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32;
}

bool valid_output_dtype(uint32_t dtype) {
  return valid_dtype(dtype) || dtype == CUGEO_RASTER_COMPOSITE_CUDA_FLOAT64;
}

bool valid_time_tie(uint32_t time_tie) {
  return time_tie <= CUGEO_RASTER_COMPOSITE_CUDA_TIME_LATEST;
}

bool valid_ordinal_tie(uint32_t ordinal_tie) {
  return ordinal_tie <= CUGEO_RASTER_COMPOSITE_CUDA_ORDINAL_HIGHER;
}

bool valid_reducer(uint32_t reducer) {
  return reducer >= CUGEO_RASTER_COMPOSITE_CUDA_FIRST &&
         reducer <= CUGEO_RASTER_COMPOSITE_CUDA_GAP_FILL;
}

bool valid_direction(uint32_t direction) {
  return direction <= CUGEO_RASTER_COMPOSITE_CUDA_MAXIMIZE;
}

bool valid_result(uint32_t result) {
  return result >= CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SELECTED &&
         result <= CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_STDDEV;
}

bool valid_dispatch(uint32_t dispatch) {
  return dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC ||
         dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_BIP;
}

size_t dtype_bytes(uint32_t dtype) {
  switch (dtype) {
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT8:
      return 1;
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT16:
      return 2;
    case CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32:
      return 4;
    case CUGEO_RASTER_COMPOSITE_CUDA_FLOAT64:
      return 8;
    default:
      return 0;
  }
}

bool valid_bip_strides(size_t width, size_t bands, size_t element_bytes,
                       size_t row_stride, size_t pixel_stride,
                       size_t band_stride) {
  if (element_bytes == 0 || bands > SIZE_MAX / element_bytes) return false;
  const size_t pixel_bytes = bands * element_bytes;
  if (width > SIZE_MAX / pixel_bytes) return false;
  return band_stride == element_bytes && pixel_stride == pixel_bytes &&
         row_stride >= width * pixel_bytes;
}

bool valid_accumulate_dispatch(
    const CugeoRasterCompositeCudaAccumulateParams &params) {
  if (params.dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC) return true;
  if (params.bands != 3 && params.bands != 4 && params.bands != 8)
    return false;
  return valid_bip_strides(
      params.width, params.bands, dtype_bytes(params.dtype),
      params.candidate.value_row_stride_bytes,
      params.candidate.value_pixel_stride_bytes,
      params.candidate.value_band_stride_bytes);
}

bool valid_medoid_dispatch(const CugeoRasterCompositeCudaMedoidParams &params) {
  if (params.dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC) return true;
  if (params.bands != 3 && params.bands != 4)
    return false;
  return valid_bip_strides(
      params.width, params.bands, dtype_bytes(params.dtype),
      params.candidate.value_row_stride_bytes,
      params.candidate.value_pixel_stride_bytes,
      params.candidate.value_band_stride_bytes);
}

bool valid_finalize_dispatch(const CugeoRasterCompositeCudaFinalizeParams &params) {
  if (params.dispatch == CUGEO_RASTER_COMPOSITE_CUDA_DISPATCH_GENERIC) return true;
  if (params.bands != 3 && params.bands != 4)
    return false;
  return valid_bip_strides(
      params.width, params.bands, dtype_bytes(params.output_dtype),
      params.output.value_row_stride_bytes,
      params.output.value_pixel_stride_bytes,
      params.output.value_band_stride_bytes);
}

bool valid_radix_shift(uint32_t dtype, uint32_t shift) {
  if ((shift & 3u) != 0) return false;
  if (dtype == CUGEO_RASTER_COMPOSITE_CUDA_UINT8) return shift <= 4;
  if (dtype == CUGEO_RASTER_COMPOSITE_CUDA_UINT16) return shift <= 12;
  return dtype == CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32 && shift <= 28;
}

__global__ void validate_status_kernel(
    CugeoRasterCompositeCudaStatusValidationParams params) {
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t index = first; index < params.pixels; index += stride) {
    if (params.status[index] > CUGEO_RASTER_COMPOSITE_CUDA_CANDIDATE_SOURCE_FAILURE) {
      atomicExch(params.error, uint32_t{1});
    }
  }
}

}  // namespace

extern "C" int cugeo_raster_composite_cuda_initialize(
    const CugeoRasterCompositeCudaInitializeParams *params,
    uintptr_t stream_value) {
  size_t pixels;
  if (params == nullptr || params->bands == 0 || !valid_dtype(params->dtype) ||
      !checked_pixels(params->width, params->height, &pixels) ||
      pixels > SIZE_MAX / params->bands || params->state.validity == nullptr ||
      params->state.numerical_failure == nullptr ||
      params->state.status == nullptr || params->state.count == nullptr)
    return cudaErrorInvalidValue;
  initialize_kernel<<<launch_blocks(bitmap_bytes(pixels)), kThreads, 0,
                      reinterpret_cast<cudaStream_t>(stream_value)>>>(*params,
                                                                      pixels);
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_composite_cuda_validate_status(
    const CugeoRasterCompositeCudaStatusValidationParams *params,
    uintptr_t stream_value) {
  if (params == nullptr || params->status == nullptr || params->error == nullptr ||
      params->pixels == 0)
    return cudaErrorInvalidValue;
  validate_status_kernel<<<launch_blocks(params->pixels), kThreads, 0,
                           reinterpret_cast<cudaStream_t>(stream_value)>>>(*params);
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_composite_cuda_accumulate(
    const CugeoRasterCompositeCudaAccumulateParams *params,
    uintptr_t stream_value) {
  size_t pixels;
  if (params == nullptr || params->candidate.values == nullptr ||
      params->state.validity == nullptr ||
      params->state.numerical_failure == nullptr ||
      params->state.status == nullptr || params->state.count == nullptr ||
      (params->candidate.status != nullptr &&
       params->validation_error == nullptr) ||
      params->bands == 0 ||
      !valid_dtype(params->dtype) || !valid_reducer(params->reducer) ||
      !valid_dispatch(params->dispatch) ||
      !valid_accumulate_dispatch(*params) ||
      !valid_time_tie(params->time_tie) ||
      !valid_ordinal_tie(params->ordinal_tie) ||
      !checked_pixels(params->width, params->height, &pixels) ||
      pixels > SIZE_MAX / params->bands)
    return cudaErrorInvalidValue;
  if (params->reducer != CUGEO_RASTER_COMPOSITE_CUDA_MOMENTS &&
      params->state.selected_values == nullptr)
    return cudaErrorInvalidValue;
  if ((params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_FIRST ||
       params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_LAST ||
       params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MIN ||
       params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MAX ||
       params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_BEST_PIXEL ||
       params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_GAP_FILL) &&
      params->state.selected == nullptr)
    return cudaErrorInvalidValue;
  if ((params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MIN ||
       params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_ARGBEST_MAX) &&
      (params->candidate.key == nullptr || params->state.best_key == nullptr ||
       params->state.selected_ordinal == nullptr ||
       params->state.selected_scene_id == nullptr ||
       params->state.selected_timestamp == nullptr))
    return cudaErrorInvalidValue;
  if (params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_BEST_PIXEL &&
      (params->candidate.qa_class == nullptr ||
       params->candidate.score == nullptr || params->candidate.metric == nullptr ||
       params->state.best_key == nullptr ||
       params->state.selected_qa_class == nullptr ||
       params->state.selected_score == nullptr ||
       params->state.selected_metric == nullptr ||
       params->state.selected_ordinal == nullptr ||
       params->state.selected_scene_id == nullptr ||
       params->state.selected_timestamp == nullptr ||
       !valid_direction(params->qa_direction) ||
       !valid_direction(params->score_direction) ||
       !valid_direction(params->metric_direction)))
    return cudaErrorInvalidValue;
  if (params->reducer == CUGEO_RASTER_COMPOSITE_CUDA_GAP_FILL &&
      (params->candidate.qa_class == nullptr ||
       params->state.best_key == nullptr ||
       params->state.selected_qa_class == nullptr ||
       params->state.selected_ordinal == nullptr ||
       params->state.selected_scene_id == nullptr ||
       params->state.selected_timestamp == nullptr ||
       !valid_direction(params->qa_direction) ||
       params->has_target_timestamp > 1))
    return cudaErrorInvalidValue;
  if ((params->state.mean == nullptr) != (params->state.m2 == nullptr))
    return cudaErrorInvalidValue;
  if (params->state.integer_sum != nullptr &&
      params->dtype == CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32)
    return cudaErrorInvalidValue;
  const unsigned blocks = launch_blocks(bitmap_bytes(pixels));
  auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  switch (params->dtype) {
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT8:
      launch_accumulate_bands<uint8_t>(*params, pixels, blocks, stream);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT16:
      launch_accumulate_bands<uint16_t>(*params, pixels, blocks, stream);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32:
      launch_accumulate_bands<float>(*params, pixels, blocks, stream);
      break;
  }
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_composite_cuda_radix_histogram(
    const CugeoRasterCompositeCudaRadixParams *params, uintptr_t stream_value) {
  size_t pixels;
  if (params == nullptr || params->candidate.values == nullptr ||
      params->state.validity == nullptr ||
      params->state.numerical_failure == nullptr ||
      params->state.status == nullptr || params->state.count == nullptr ||
      params->state.radix_counters == nullptr ||
      params->state.radix_prefix == nullptr ||
      (params->candidate.status != nullptr &&
       params->validation_error == nullptr) ||
      !valid_radix_shift(params->dtype, params->shift) ||
      !checked_pixels(params->width, params->height, &pixels) ||
      pixels > SIZE_MAX / 16)
    return cudaErrorInvalidValue;
  const unsigned blocks = launch_blocks(bitmap_bytes(pixels));
  auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  switch (params->dtype) {
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT8:
      radix_histogram_kernel<uint8_t><<<blocks, kThreads, 0, stream>>>(*params,
                                                                      pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT16:
      radix_histogram_kernel<uint16_t><<<blocks, kThreads, 0, stream>>>(*params,
                                                                       pixels);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32:
      radix_histogram_kernel<float><<<blocks, kThreads, 0, stream>>>(*params,
                                                                    pixels);
      break;
  }
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_composite_cuda_radix_select(
    const CugeoRasterCompositeCudaRadixParams *params, uintptr_t stream_value) {
  size_t pixels;
  if (params == nullptr || params->state.validity == nullptr ||
      params->state.numerical_failure == nullptr ||
      params->state.status == nullptr || params->state.count == nullptr ||
      params->state.radix_counters == nullptr ||
      params->state.radix_prefix == nullptr ||
      params->state.radix_rank == nullptr ||
      !valid_radix_shift(params->dtype, params->shift) ||
      !std::isfinite(params->quantile) || params->quantile < 0.0 ||
      params->quantile > 1.0 ||
      !checked_pixels(params->width, params->height, &pixels) ||
      pixels > SIZE_MAX / 16)
    return cudaErrorInvalidValue;
  radix_select_kernel<<<launch_blocks(bitmap_bytes(pixels)), kThreads, 0,
                        reinterpret_cast<cudaStream_t>(stream_value)>>>(*params,
                                                                        pixels);
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_composite_cuda_begin_medoid_selection(
    const CugeoRasterCompositeCudaInitializeParams *params,
    uintptr_t stream_value) {
  size_t pixels;
  if (params == nullptr || params->bands == 0 ||
      params->state.validity == nullptr || params->state.selected == nullptr ||
      params->state.numerical_failure == nullptr ||
      params->state.status == nullptr || params->state.count == nullptr ||
      params->state.sum == nullptr || params->state.mean == nullptr ||
      params->state.best_distance == nullptr ||
      !checked_pixels(params->width, params->height, &pixels) ||
      pixels > SIZE_MAX / params->bands)
    return cudaErrorInvalidValue;
  begin_medoid_kernel<<<launch_blocks(bitmap_bytes(pixels)), kThreads, 0,
                        reinterpret_cast<cudaStream_t>(stream_value)>>>(*params,
                                                                        pixels);
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_composite_cuda_medoid_accumulate(
    const CugeoRasterCompositeCudaMedoidParams *params, uintptr_t stream_value) {
  size_t pixels;
  if (params == nullptr || params->candidate.values == nullptr ||
      params->state.selected_values == nullptr ||
      params->state.validity == nullptr || params->state.selected == nullptr ||
      params->state.numerical_failure == nullptr ||
      params->state.status == nullptr || params->state.count == nullptr ||
      params->state.mean == nullptr ||
      params->state.best_distance == nullptr ||
      params->state.selected_ordinal == nullptr ||
      params->state.selected_scene_id == nullptr ||
      params->state.selected_timestamp == nullptr || params->bands == 0 ||
      (params->candidate.status != nullptr &&
       params->validation_error == nullptr) ||
      !valid_dtype(params->dtype) || !valid_time_tie(params->time_tie) ||
      !valid_ordinal_tie(params->ordinal_tie) ||
      !valid_dispatch(params->dispatch) ||
      !valid_medoid_dispatch(*params) ||
      !checked_pixels(params->width, params->height, &pixels) ||
      pixels > SIZE_MAX / params->bands)
    return cudaErrorInvalidValue;
  const unsigned blocks = launch_blocks(bitmap_bytes(pixels));
  auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  switch (params->dtype) {
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT8:
      launch_medoid_bands<uint8_t>(*params, pixels, blocks, stream);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT16:
      launch_medoid_bands<uint16_t>(*params, pixels, blocks, stream);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32:
      launch_medoid_bands<float>(*params, pixels, blocks, stream);
      break;
  }
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_composite_cuda_finalize(
    const CugeoRasterCompositeCudaFinalizeParams *params,
    uintptr_t stream_value) {
  size_t pixels;
  if (params == nullptr || params->output.values == nullptr ||
      params->state.validity == nullptr ||
      params->state.numerical_failure == nullptr ||
      params->state.status == nullptr || params->state.count == nullptr ||
      params->bands == 0 ||
      !valid_dtype(params->dtype) ||
      !valid_output_dtype(params->output_dtype) ||
      !valid_result(params->result) ||
      !valid_dispatch(params->dispatch) ||
      !valid_finalize_dispatch(*params) ||
      !checked_pixels(params->width, params->height, &pixels) ||
      pixels > SIZE_MAX / params->bands)
    return cudaErrorInvalidValue;
  if (params->result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SELECTED &&
      params->state.selected_values == nullptr)
    return cudaErrorInvalidValue;
  if ((params->result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SUM &&
       params->state.sum == nullptr && params->state.integer_sum == nullptr) ||
      (params->result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_MEAN &&
       params->state.mean == nullptr && params->state.sum == nullptr &&
       params->state.integer_sum == nullptr) ||
      ((params->result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_VARIANCE ||
        params->result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_STDDEV ||
        params->result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_VARIANCE ||
        params->result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_SAMPLE_STDDEV) &&
       params->state.m2 == nullptr) ||
      (params->result == CUGEO_RASTER_COMPOSITE_CUDA_RESULT_RADIX &&
       (params->bands != 1 || params->state.radix_prefix == nullptr)))
    return cudaErrorInvalidValue;
  const size_t bytes = bitmap_bytes(pixels);
  const unsigned blocks = launch_blocks(bytes);
  auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  switch (params->dtype) {
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT8:
      launch_finalize_output<uint8_t>(*params, pixels, bytes, blocks, stream);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_UINT16:
      launch_finalize_output<uint16_t>(*params, pixels, bytes, blocks, stream);
      break;
    case CUGEO_RASTER_COMPOSITE_CUDA_FLOAT32:
      launch_finalize_output<float>(*params, pixels, bytes, blocks, stream);
      break;
  }
  return cudaPeekAtLastError();
}
