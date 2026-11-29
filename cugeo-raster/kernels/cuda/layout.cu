// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include "sample_conversion.cuh"

#include "cugeo/raster/layout_cuda_internal.h"

#include <climits>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace {

struct Execution {
  cudaEvent_t start;
  cudaEvent_t end;
  bool completion_observed;
  void *scratch;
};

constexpr size_t kThreads = 256;
// CUDA devices support at least 65,535 blocks in grid dimension x. Keeping the
// launch bounded and iterating in the kernel also avoids truncating enormous
// logical rasters on devices whose maximum grid is larger.
constexpr size_t kMaximumBlocks = 65535;

std::atomic<unsigned> fail_start_destroy{0};
std::atomic<unsigned> fail_end_destroy{0};
std::atomic<unsigned> fail_free{0};
thread_local int fail_allocation_status = 0;
thread_local int fail_order_after = -1;
std::atomic<uint64_t> start_destroy_calls{0};
std::atomic<uint64_t> end_destroy_calls{0};
std::atomic<uint64_t> free_calls{0};
std::atomic<uint64_t> start_destroy_successes{0};
std::atomic<uint64_t> end_destroy_successes{0};
std::atomic<uint64_t> free_successes{0};

bool consume_failure(std::atomic<unsigned> *remaining) {
  unsigned value = remaining->load(std::memory_order_relaxed);
  while (value != 0) {
    if (remaining->compare_exchange_weak(value, value - 1,
                                         std::memory_order_relaxed))
      return true;
  }
  return false;
}

size_t grid_blocks(size_t samples) {
  if (samples > SIZE_MAX - (kThreads - 1)) return 0;
  const size_t needed = (samples + kThreads - 1) / kThreads;
  return needed < kMaximumBlocks ? needed : kMaximumBlocks;
}

bool checked_mul(size_t left, size_t right, size_t *value) {
  if (left != 0 && right > SIZE_MAX / left) return false;
  *value = left * right;
  return true;
}

bool checked_add(size_t left, size_t right, size_t *value) {
  if (right > SIZE_MAX - left) return false;
  *value = left + right;
  return true;
}

struct WriterPackParams {
  const uint8_t *source;
  uint8_t *destination;
  size_t width;
  size_t bands;
  size_t samples;
  size_t row_stride;
  size_t pixel_stride;
  size_t band_stride;
  uint32_t source_type;
  uint32_t destination_type;
};

template <typename T>
__global__ void pack_writer_samples(WriterPackParams params) {
  auto *destination = reinterpret_cast<T *>(params.destination);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < params.samples; i += stride) {
    const size_t pixel = i / params.bands;
    const uint8_t *source = params.source +
        (pixel / params.width) * params.row_stride +
        (pixel % params.width) * params.pixel_stride +
        (i % params.bands) * params.band_stride;
    const double value = cugeo_raster_samples::load(source, params.source_type);
    destination[i] = cugeo_raster_samples::write_convert<T>(value);
  }
}

template <typename T, size_t Bands>
__global__ void bip_to_bsq(CugeoRasterLayoutCudaParams params) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t pixels = params.width * params.height;
  const size_t bands = Bands == 0 ? params.output_bands : Bands;
  const size_t samples = pixels * bands;
  for (; index < samples; index += grid_stride) {
    const size_t band = index / pixels;
    const size_t pixel = index - band * pixels;
    const size_t row = pixel / params.width;
    const size_t column = pixel - row * params.width;
    const auto *source = static_cast<const uint8_t *>(params.source) +
                         row * params.source_row_stride +
                         column * params.source_pixel_stride +
                         band * params.source_band_stride;
    auto *destination = static_cast<uint8_t *>(params.destination) +
                        row * params.destination_row_stride +
                        column * params.destination_pixel_stride +
                        band * params.destination_band_stride;
    *reinterpret_cast<T *>(destination) =
        *reinterpret_cast<const T *>(source);
  }
}

template <typename T, size_t Bands, bool Mapped = false>
__global__ void bsq_to_bip(CugeoRasterLayoutCudaParams params) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t bands = Bands == 0 ? params.output_bands : Bands;
  const size_t pixels = params.width * params.height;
  const size_t samples = pixels * bands;
  for (; index < samples; index += grid_stride) {
    const size_t pixel = index / bands;
    const size_t band = index - pixel * bands;
    const size_t row = pixel / params.width;
    const size_t column = pixel - row * params.width;
    const auto *source = static_cast<const uint8_t *>(params.source) +
                         row * params.source_row_stride +
                         column * params.source_pixel_stride +
                         (Mapped ? params.band_map[band] : band) * params.source_band_stride;
    auto *destination = static_cast<uint8_t *>(params.destination) +
                        row * params.destination_row_stride +
                        column * params.destination_pixel_stride +
                        band * params.destination_band_stride;
    *reinterpret_cast<T *>(destination) =
        *reinterpret_cast<const T *>(source);
  }
}

template <typename T, size_t Bands>
void launch_conversion(const CugeoRasterLayoutCudaParams &params, unsigned blocks,
                       cudaStream_t stream) {
  if (params.direction == CUGEO_RASTER_LAYOUT_CUDA_BIP_TO_BSQ)
    bip_to_bsq<T, Bands><<<blocks, kThreads, 0, stream>>>(params);
  else
    bsq_to_bip<T, Bands><<<blocks, kThreads, 0, stream>>>(params);
}

template <typename T>
void launch_dtype(const CugeoRasterLayoutCudaParams &params, unsigned blocks,
                  cudaStream_t stream) {
  if (params.band_map != nullptr) {
    bsq_to_bip<T, 0, true><<<blocks, kThreads, 0, stream>>>(params);
    return;
  }
  switch (params.specialization) {
    case 1:
      launch_conversion<T, 1>(params, blocks, stream);
      break;
    case 3:
      launch_conversion<T, 3>(params, blocks, stream);
      break;
    case 4:
      launch_conversion<T, 4>(params, blocks, stream);
      break;
    case 8:
      launch_conversion<T, 8>(params, blocks, stream);
      break;
    default:
      launch_conversion<T, 0>(params, blocks, stream);
      break;
  }
}

template <typename T, bool Bsq>
__global__ void gather_jpeg2000_batch(
    CugeoRasterJpeg2000BatchGatherParams params,
    const uint32_t *__restrict__ mappings) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t chip_pixels = params.chip_width * params.chip_height;
  const size_t samples_per_request = chip_pixels * params.output_bands;
  const size_t samples = params.request_count * samples_per_request;
  const uint32_t *tile_slots = mappings;
  const uint32_t *source_x = tile_slots + params.request_count;
  const uint32_t *source_y = source_x + params.request_count;
  const uint32_t *destination_requests = source_y + params.request_count;
  for (; index < samples; index += grid_stride) {
    const size_t request = index / samples_per_request;
    const size_t within_request = index - request * samples_per_request;
    size_t pixel;
    size_t band;
    if constexpr (Bsq) {
      band = within_request / chip_pixels;
      pixel = within_request - band * chip_pixels;
    } else {
      pixel = within_request / params.output_bands;
      band = within_request - pixel * params.output_bands;
    }
    const size_t row = pixel / params.chip_width;
    const size_t column = pixel - row * params.chip_width;
    const auto *source = static_cast<const uint8_t *>(params.tile_arena)
        + static_cast<size_t>(tile_slots[request]) * params.tile_slot_stride
        + (static_cast<size_t>(source_y[request]) + row) * params.tile_row_stride
        + (static_cast<size_t>(source_x[request]) + column) * params.tile_pixel_stride
        + (params.band_map == nullptr ? band : params.band_map[band]) * params.tile_band_stride;
    auto *destination = static_cast<uint8_t *>(params.destination)
        + static_cast<size_t>(destination_requests[request])
              * params.destination_batch_stride
        + row * params.destination_row_stride
        + column * params.destination_pixel_stride
        + band * params.destination_band_stride;
    const T value = *reinterpret_cast<const T *>(source);
    if (params.destination_dtype == params.dtype)
      *reinterpret_cast<T *>(destination) = value;
    else
      cugeo_raster_samples::read_store(destination, params.destination_dtype, static_cast<double>(value));
  }
}

cudaError_t destroy_execution(Execution *execution) {
  if (execution == nullptr) return cudaSuccess;
  cudaError_t first = cudaSuccess;
  if (execution->start != nullptr) {
    start_destroy_calls.fetch_add(1, std::memory_order_relaxed);
    const cudaError_t result = consume_failure(&fail_start_destroy)
                                   ? cudaErrorUnknown
                                   : cudaEventDestroy(execution->start);
    if (result == cudaSuccess) {
      start_destroy_successes.fetch_add(1, std::memory_order_relaxed);
      execution->start = nullptr;
    }
    if (first == cudaSuccess) first = result;
  }
  if (execution->end != nullptr) {
    end_destroy_calls.fetch_add(1, std::memory_order_relaxed);
    const cudaError_t result = consume_failure(&fail_end_destroy)
                                   ? cudaErrorUnknown
                                   : cudaEventDestroy(execution->end);
    if (result == cudaSuccess) {
      end_destroy_successes.fetch_add(1, std::memory_order_relaxed);
      execution->end = nullptr;
    }
    if (first == cudaSuccess) first = result;
  }
  if (execution->scratch != nullptr) {
    const cudaError_t result = cudaFree(execution->scratch);
    if (result == cudaSuccess) execution->scratch = nullptr;
    if (first == cudaSuccess) first = result;
  }
  if (execution->start == nullptr && execution->end == nullptr &&
      execution->scratch == nullptr)
    delete execution;
  return first;
}

}  // namespace

extern "C" size_t cugeo_raster_layout_cuda_record_bytes_impl() {
  return sizeof(Execution);
}

extern "C" int cugeo_raster_writer_pack_cast_impl(
    const WriterPackParams *params, uintptr_t stream_value) {
  const auto blocks = static_cast<unsigned>(grid_blocks(params->samples));
  if (blocks == 0) return cudaErrorInvalidValue;
  const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  switch (params->destination_type) {
    case 1: pack_writer_samples<uint8_t><<<blocks, kThreads, 0, stream>>>(*params); break;
    case 2: pack_writer_samples<uint16_t><<<blocks, kThreads, 0, stream>>>(*params); break;
    case 5: pack_writer_samples<float><<<blocks, kThreads, 0, stream>>>(*params); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaPeekAtLastError();
}

static_assert(sizeof(CugeoRasterLayoutCudaParams) == 120);

extern "C" int cugeo_raster_layout_cuda_enqueue_impl(
    const CugeoRasterLayoutCudaParams *params, uintptr_t stream_value,
    void **execution_out) {
  if (execution_out != nullptr) *execution_out = nullptr;
  if (params == nullptr || execution_out == nullptr ||
      params->source == nullptr || params->destination == nullptr ||
      params->width == 0 || params->height == 0 || params->output_bands == 0 ||
      params->source_bands == 0 || params->reserved != 0 ||
      (params->band_map == nullptr && params->source_bands != params->output_bands) ||
      (params->band_map != nullptr && params->direction != CUGEO_RASTER_LAYOUT_CUDA_BSQ_TO_BIP))
    return cudaErrorInvalidValue;
  if (params->direction < CUGEO_RASTER_LAYOUT_CUDA_DIRECT_BIP ||
      params->direction > CUGEO_RASTER_LAYOUT_CUDA_BSQ_TO_BIP)
    return cudaErrorInvalidValue;
  const size_t item_size =
      params->dtype == 1 ? 1 : (params->dtype == 2 ? 2 :
                               (params->dtype == 3 ? 4 : 0));
  if (item_size == 0) return cudaErrorInvalidValue;
  size_t pixels;
  size_t samples;
  if (!checked_mul(params->width, params->height, &pixels) ||
      !checked_mul(pixels, params->output_bands, &samples) || samples == 0)
    return cudaErrorInvalidValue;

  auto *execution = new (std::nothrow) Execution{nullptr, nullptr, false, nullptr};
  if (execution == nullptr) return cudaErrorMemoryAllocation;
  cudaError_t result = cudaEventCreate(&execution->start);
  if (result == cudaSuccess) result = cudaEventCreate(&execution->end);
  auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  if (result == cudaSuccess) result = cudaEventRecord(execution->start, stream);
  if (result == cudaSuccess &&
      params->direction == CUGEO_RASTER_LAYOUT_CUDA_DIRECT_BIP) {
    size_t row_bytes;
    if (!checked_mul(params->width, params->source_pixel_stride, &row_bytes))
      result = cudaErrorInvalidValue;
    else
      result = cudaMemcpy2DAsync(
          params->destination, params->destination_row_stride, params->source,
          params->source_row_stride, row_bytes, params->height,
          cudaMemcpyDeviceToDevice, stream);
  } else if (result == cudaSuccess &&
             params->direction == CUGEO_RASTER_LAYOUT_CUDA_DIRECT_BSQ) {
    size_t row_bytes;
    if (!checked_mul(params->width, item_size, &row_bytes)) {
      result = cudaErrorInvalidValue;
    } else {
      for (size_t band = 0; band < params->output_bands && result == cudaSuccess;
           ++band) {
        const auto *source = static_cast<const uint8_t *>(params->source) +
                             band * params->source_band_stride;
        auto *destination = static_cast<uint8_t *>(params->destination) +
                            band * params->destination_band_stride;
        result = cudaMemcpy2DAsync(
            destination, params->destination_row_stride, source,
            params->source_row_stride, row_bytes, params->height,
            cudaMemcpyDeviceToDevice, stream);
      }
    }
  } else if (result == cudaSuccess) {
    const size_t block_count = grid_blocks(samples);
    if (block_count == 0) {
      result = cudaErrorInvalidValue;
    } else {
        const unsigned blocks = static_cast<unsigned>(block_count);
        switch (params->dtype) {
          case 1:
            launch_dtype<uint8_t>(*params, blocks, stream);
            break;
          case 2:
            launch_dtype<uint16_t>(*params, blocks, stream);
            break;
          case 3:
            launch_dtype<uint32_t>(*params, blocks, stream);
            break;
        }
        result = cudaPeekAtLastError();
    }
  }
  if (result == cudaSuccess) result = cudaEventRecord(execution->end, stream);
  if (result != cudaSuccess) {
    const cudaError_t drain = cudaStreamSynchronize(stream);
    if (drain != cudaSuccess) {
      // Submission may already have touched the caller's destination, but no
      // execution handle can be returned from this error path.
      std::abort();
    }
    if (destroy_execution(execution) != cudaSuccess) std::abort();
    return result;
  }
  *execution_out = execution;
  return cudaSuccess;
}

static_assert(sizeof(CugeoRasterJpeg2000BatchGatherParams) == 232);

extern "C" int cugeo_raster_jpeg2000_batch_gather_enqueue_impl(
    const CugeoRasterJpeg2000BatchGatherParams *params, uintptr_t stream_value,
    const uint32_t *mapping_host, void *mapping_device, void **execution_out) {
  if (execution_out != nullptr) *execution_out = nullptr;
  if (params == nullptr || execution_out == nullptr ||
      mapping_host == nullptr || mapping_device == nullptr ||
      params->tile_arena == nullptr || params->destination == nullptr ||
      params->tile_slots == nullptr || params->source_x == nullptr ||
      params->source_y == nullptr || params->destination_requests == nullptr ||
      params->request_count == 0 || params->total_destination_requests == 0 ||
      params->chip_width == 0 || params->chip_height == 0 ||
      params->output_bands == 0 || params->source_bands == 0 ||
      (params->band_map == nullptr && params->source_bands != params->output_bands) ||
      params->tile_width == 0 ||
      params->tile_height == 0 || params->tile_slot_count == 0 ||
      params->reserved[0] != 0 || params->reserved[1] != 0 ||
      (params->destination_layout != 1 && params->destination_layout != 2))
    return cudaErrorInvalidValue;
  const size_t item_size = params->dtype == 1 ? 1 : (params->dtype == 2 ? 2 : 0);
  const size_t destination_item = params->destination_dtype == 1 ? 1 :
      (params->destination_dtype <= 3 ? 2 : (params->destination_dtype <= 5 ? 4 :
      (params->destination_dtype == 6 ? 8 : 0)));
  size_t packed_tile_pixel = 0;
  if (item_size == 0 || destination_item == 0 || params->destination_dtype == 0 ||
      params->destination_band_stride == 0 ||
      params->destination_band_stride % destination_item != 0 ||
      !checked_mul(params->source_bands, item_size, &packed_tile_pixel) ||
      params->tile_band_stride != item_size ||
      params->tile_pixel_stride != packed_tile_pixel)
    return cudaErrorInvalidValue;
  size_t chip_pixels = 0, samples_per_request = 0, samples = 0;
  if (!checked_mul(params->chip_width, params->chip_height, &chip_pixels) ||
      !checked_mul(chip_pixels, params->output_bands, &samples_per_request) ||
      !checked_mul(samples_per_request, params->request_count, &samples) ||
      samples == 0)
    return cudaErrorInvalidValue;
  size_t tile_row_min = 0, tile_last_row = 0, tile_last_pixel = 0;
  size_t tile_last_band = 0, tile_extent = 0, arena_last_slot = 0;
  if (!checked_mul(params->tile_width, packed_tile_pixel, &tile_row_min) ||
      params->tile_row_stride < tile_row_min ||
      !checked_mul(params->tile_height - 1, params->tile_row_stride,
                   &tile_last_row) ||
      !checked_mul(params->tile_width - 1, params->tile_pixel_stride,
                   &tile_last_pixel) ||
      !checked_mul(params->source_bands - 1, params->tile_band_stride,
                   &tile_last_band) ||
      !checked_add(tile_last_row, tile_last_pixel, &tile_extent) ||
      !checked_add(tile_extent, tile_last_band, &tile_extent) ||
      !checked_add(tile_extent, item_size, &tile_extent) ||
      params->tile_slot_stride < tile_extent ||
      !checked_mul(params->tile_slot_count - 1, params->tile_slot_stride,
                   &arena_last_slot) ||
      !checked_add(arena_last_slot, tile_extent, &tile_extent) ||
      params->tile_arena_extent < tile_extent)
    return cudaErrorInvalidValue;
  size_t packed_destination_pixel = 0;
  if (!checked_mul(params->output_bands, destination_item, &packed_destination_pixel))
    return cudaErrorInvalidValue;
  const bool interleaved = params->destination_layout == 1;
  const size_t pixel = interleaved ? packed_destination_pixel : destination_item;
  size_t row = 0, plane = 0, last_band = 0, destination_request_extent = 0;
  if (params->destination_pixel_stride != pixel ||
      !checked_mul(params->chip_width, pixel, &row) ||
      params->destination_row_stride < row ||
      !checked_mul(params->chip_height - 1, params->destination_row_stride, &plane) ||
      !checked_add(plane, row, &plane) ||
      (params->output_bands > 1 && (interleaved
          ? params->destination_band_stride != destination_item
          : params->destination_band_stride < plane)) ||
      !checked_mul(interleaved ? 0 : params->output_bands - 1,
                   params->destination_band_stride, &last_band) ||
      !checked_add(plane, last_band, &destination_request_extent))
    return cudaErrorInvalidValue;
  size_t destination_last_batch = 0, destination_required = 0;
  if (params->destination_batch_stride < destination_request_extent ||
      !checked_mul(params->total_destination_requests - 1,
                   params->destination_batch_stride,
                   &destination_last_batch) ||
      !checked_add(destination_last_batch, destination_request_extent,
                   &destination_required) ||
      params->destination_extent < destination_required)
    return cudaErrorInvalidValue;
  for (size_t request = 0; request < params->request_count; ++request) {
    const size_t slot = params->tile_slots[request];
    const size_t x = params->source_x[request];
    const size_t y = params->source_y[request];
    const size_t destination_request = params->destination_requests[request];
    if (slot >= params->tile_slot_count ||
        destination_request >= params->total_destination_requests ||
        x > params->tile_width || y > params->tile_height ||
        params->chip_width > params->tile_width - x ||
        params->chip_height > params->tile_height - y)
      return cudaErrorInvalidValue;
  }
  size_t mapping_values = 0, mapping_bytes = 0;
  if (!checked_mul(params->request_count, static_cast<size_t>(4), &mapping_values) ||
      !checked_mul(mapping_values, sizeof(uint32_t), &mapping_bytes))
    return cudaErrorInvalidValue;
  auto *execution = new (std::nothrow) Execution{nullptr, nullptr, false, nullptr};
  if (execution == nullptr) return cudaErrorMemoryAllocation;
  cudaError_t result = cudaEventCreate(&execution->start);
  if (result == cudaSuccess) result = cudaEventCreate(&execution->end);
  auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  if (result == cudaSuccess) result = cudaEventRecord(execution->start, stream);
  if (result == cudaSuccess)
    result = cudaMemcpyAsync(mapping_device, mapping_host, mapping_bytes,
                             cudaMemcpyHostToDevice, stream);
  if (result == cudaSuccess) {
    const size_t block_count = grid_blocks(samples);
    if (block_count == 0) {
      result = cudaErrorInvalidValue;
    } else if (params->dtype == 1 && params->destination_layout == 1) {
      gather_jpeg2000_batch<uint8_t, false>
          <<<static_cast<unsigned>(block_count), kThreads, 0, stream>>>(
              *params, static_cast<const uint32_t *>(mapping_device));
    } else if (params->dtype == 1) {
      gather_jpeg2000_batch<uint8_t, true>
          <<<static_cast<unsigned>(block_count), kThreads, 0, stream>>>(
              *params, static_cast<const uint32_t *>(mapping_device));
    } else if (params->destination_layout == 1) {
      gather_jpeg2000_batch<uint16_t, false>
          <<<static_cast<unsigned>(block_count), kThreads, 0, stream>>>(
              *params, static_cast<const uint32_t *>(mapping_device));
    } else {
      gather_jpeg2000_batch<uint16_t, true>
          <<<static_cast<unsigned>(block_count), kThreads, 0, stream>>>(
              *params, static_cast<const uint32_t *>(mapping_device));
    }
    if (result == cudaSuccess) result = cudaPeekAtLastError();
  }
  if (result == cudaSuccess) result = cudaEventRecord(execution->end, stream);
  if (result != cudaSuccess) {
    const cudaError_t drain = cudaStreamSynchronize(stream);
    if (drain != cudaSuccess || destroy_execution(execution) != cudaSuccess)
      std::abort();
    return result;
  }
  *execution_out = execution;
  return cudaSuccess;
}

extern "C" int cugeo_raster_jpeg2000_batch_gather_execution_query_impl(
    void *execution, int *complete) {
  return cugeo_raster_layout_cuda_execution_query_impl(execution, complete);
}

extern "C" int cugeo_raster_jpeg2000_batch_gather_execution_wait_impl(
    void *execution) {
  return cugeo_raster_layout_cuda_execution_wait_impl(execution);
}

extern "C" int cugeo_raster_jpeg2000_batch_gather_execution_release_impl(
    void *execution) {
  return cugeo_raster_layout_cuda_execution_release_impl(execution);
}

extern "C" int cugeo_raster_layout_cuda_execution_query_impl(void *value,
                                                          int *complete) {
  if (value == nullptr || complete == nullptr) return cudaErrorInvalidValue;
  auto *execution = static_cast<Execution *>(value);
  if (execution->completion_observed) {
    *complete = 1;
    return cudaSuccess;
  }
  const cudaError_t result = cudaEventQuery(execution->end);
  if (result == cudaSuccess) {
    execution->completion_observed = true;
    *complete = 1;
    return cudaSuccess;
  }
  if (result == cudaErrorNotReady) {
    *complete = 0;
    return cudaSuccess;
  }
  return result;
}

extern "C" int cugeo_raster_layout_cuda_execution_wait_impl(void *value) {
  if (value == nullptr) return cudaErrorInvalidValue;
  auto *execution = static_cast<Execution *>(value);
  if (execution->completion_observed) return cudaSuccess;
  const cudaError_t result = cudaEventSynchronize(execution->end);
  if (result == cudaSuccess) execution->completion_observed = true;
  return result;
}

extern "C" int cugeo_raster_layout_cuda_execution_order_on_impl(
    void *value, uintptr_t stream_value) {
  if (value == nullptr) return cudaErrorInvalidValue;
  auto *execution = static_cast<Execution *>(value);
  if (execution->end == nullptr) return cudaErrorInvalidResourceHandle;
  if (fail_order_after == 0) {
    fail_order_after = -1;
    return cudaErrorUnknown;
  }
  if (fail_order_after > 0) --fail_order_after;
  return cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream_value),
                            execution->end, 0);
}

extern "C" void cugeo_raster_layout_cuda_test_fail_order_after(int accepted) {
  fail_order_after = accepted;
}

extern "C" int cugeo_raster_layout_cuda_execution_time_ns_impl(
    void *value, uint64_t *time_ns) {
  if (value == nullptr || time_ns == nullptr) return cudaErrorInvalidValue;
  auto *execution = static_cast<Execution *>(value);
  const cudaError_t ready = cudaEventQuery(execution->end);
  if (ready != cudaSuccess) return ready;
  execution->completion_observed = true;
  float milliseconds = 0.0F;
  const cudaError_t result =
      cudaEventElapsedTime(&milliseconds, execution->start, execution->end);
  if (result != cudaSuccess) return result;
  const double nanoseconds = static_cast<double>(milliseconds) * 1000000.0;
  *time_ns = nanoseconds >= static_cast<double>(UINT64_MAX)
                 ? UINT64_MAX
                 : static_cast<uint64_t>(nanoseconds + 0.5);
  return cudaSuccess;
}

extern "C" int cugeo_raster_layout_cuda_execution_release_impl(void *value) {
  if (value == nullptr) return cudaSuccess;
  auto *execution = static_cast<Execution *>(value);
  if (!execution->completion_observed) {
    const cudaError_t wait = cudaEventSynchronize(execution->end);
    if (wait != cudaSuccess) return wait;
    execution->completion_observed = true;
  }
  return destroy_execution(execution);
}

extern "C" int cugeo_raster_layout_cuda_malloc_impl(size_t bytes,
                                                 void **pointer_out) {
  if (bytes == 0 || pointer_out == nullptr) return cudaErrorInvalidValue;
  *pointer_out = nullptr;
  const int injected = fail_allocation_status;
  fail_allocation_status = 0;
  if (injected != 0) return injected;
  return cudaMalloc(pointer_out, bytes);
}

extern "C" void cugeo_raster_layout_cuda_test_inject_allocation_status(
    int status) {
  fail_allocation_status = status;
}

extern "C" int cugeo_raster_layout_cuda_free_impl(void *pointer) {
  if (pointer == nullptr) return cudaSuccess;
  free_calls.fetch_add(1, std::memory_order_relaxed);
  if (consume_failure(&fail_free)) return cudaErrorUnknown;
  const cudaError_t result = cudaFree(pointer);
  if (result == cudaSuccess)
    free_successes.fetch_add(1, std::memory_order_relaxed);
  return result;
}

extern "C" void cugeo_raster_layout_cuda_test_inject_failures(
    unsigned start_destroy, unsigned end_destroy, unsigned free_count) {
  fail_start_destroy.store(start_destroy, std::memory_order_relaxed);
  fail_end_destroy.store(end_destroy, std::memory_order_relaxed);
  fail_free.store(free_count, std::memory_order_relaxed);
  start_destroy_calls.store(0, std::memory_order_relaxed);
  end_destroy_calls.store(0, std::memory_order_relaxed);
  free_calls.store(0, std::memory_order_relaxed);
  start_destroy_successes.store(0, std::memory_order_relaxed);
  end_destroy_successes.store(0, std::memory_order_relaxed);
  free_successes.store(0, std::memory_order_relaxed);
}

extern "C" void cugeo_raster_layout_cuda_test_success_counts(
    uint64_t *start_destroy, uint64_t *end_destroy, uint64_t *free_count) {
  if (start_destroy != nullptr)
    *start_destroy = start_destroy_successes.load(std::memory_order_relaxed);
  if (end_destroy != nullptr)
    *end_destroy = end_destroy_successes.load(std::memory_order_relaxed);
  if (free_count != nullptr)
    *free_count = free_successes.load(std::memory_order_relaxed);
}

extern "C" void cugeo_raster_layout_cuda_test_call_counts(
    uint64_t *start_destroy, uint64_t *end_destroy, uint64_t *free_count) {
  if (start_destroy != nullptr)
    *start_destroy = start_destroy_calls.load(std::memory_order_relaxed);
  if (end_destroy != nullptr)
    *end_destroy = end_destroy_calls.load(std::memory_order_relaxed);
  if (free_count != nullptr)
    *free_count = free_calls.load(std::memory_order_relaxed);
}

extern "C" size_t cugeo_raster_layout_cuda_test_grid_blocks(size_t samples) {
  return grid_blocks(samples);
}
