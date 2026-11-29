// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <nvtiff.h>

#if NVTIFF_VER_MAJOR == 0 && NVTIFF_VER_MINOR < 9
#error "cugeo-raster requires nvTIFF 0.9 or newer"
#endif

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#include "io_common.hpp"

extern "C" int cugeo_raster_memory_resource_codec_allocate_impl(
    void *resource, void **pointer, size_t bytes, cudaStream_t stream);
extern "C" int cugeo_raster_memory_resource_codec_free_impl(
    void *resource, void *pointer, size_t bytes, cudaStream_t stream);

namespace {

using cugeo::raster::io_internal::cuda_error;
using cugeo::raster::io_internal::set_error;

struct NativeImageMetadata {
  size_t ifd_offset;
  size_t width;
  size_t height;
  size_t bands;
  uint16_t bits_per_sample[MAX_NUM_SAMPLES];
  uint32_t sample_format[MAX_NUM_SAMPLES];
  uint32_t planar_configuration;
  uint32_t compression;
  uint32_t photometric;
};

struct NativeBatchRequest {
  size_t source_x;
  size_t source_y;
  size_t source_width;
  size_t source_height;
  void *destination;
  size_t destination_extent;
  size_t width;
  size_t height;
  size_t bands;
  size_t row_stride;
  size_t pixel_stride;
  size_t band_stride;
  uint32_t dtype;
};

struct NativeAllocatorResourceStats {
  uint64_t hard_capacity_bytes;
  uint64_t configured_pool_max_size_bytes;
  uint64_t record_capacity;
  uint64_t allocation_calls;
  uint64_t successful_allocations;
  uint64_t free_calls;
  uint64_t successful_frees;
  uint64_t requested_bytes;
  uint64_t freed_bytes;
  uint64_t current_bytes;
  uint64_t peak_bytes;
  uint64_t largest_request_bytes;
  uint64_t allocation_failures;
  uint64_t free_failures;
  uint64_t tracker_failures;
  uint64_t invalid_free_count;
  uint64_t pending_frees;
  uint64_t epoch_start_bytes;
  uint64_t epoch_allocation_calls;
  uint64_t epoch_free_calls;
  uint64_t epoch_requested_bytes;
  uint64_t epoch_peak_bytes;
  uint64_t epoch_failures;
  uint64_t epoch_tracker_failures;
  uint64_t pool_reserved_current;
  uint64_t pool_reserved_high;
  uint64_t pool_used_current;
  uint64_t pool_used_high;
  uint64_t pool_attribute_failures;
  uint64_t pool_max_size_enabled;
  uint64_t pool_max_size_exact_bytes;
  uint64_t location_kind;
};

struct NativeAllocatorStats {
  NativeAllocatorResourceStats device;
  NativeAllocatorResourceStats pinned;
  uint64_t bounded;
  uint64_t context;
  uint64_t device_ordinal;
  uint64_t stream;
  uint64_t generation;
  uint64_t active_generation;
  uint64_t completion_snapshot;
};

constexpr int kAllocatorGenerationExhausted = 2001;
constexpr int kAllocatorGenerationMismatch = 2002;
constexpr int kDecoderWouldBlock = 2004;

static_assert(sizeof(size_t) == 8,
              "cugeo-raster nvTIFF batching supports 64-bit targets");
static_assert(sizeof(NativeBatchRequest) == 104,
              "Rust/C++ nvTIFF batch request layout changed");
static_assert(sizeof(NativeAllocatorResourceStats) == 256,
              "Rust/C++ nvTIFF resource stats layout changed");
static_assert(sizeof(NativeAllocatorStats) == 568,
              "Rust/C++ nvTIFF allocator stats layout changed");

}  // namespace

#include "nvtiff/allocator.hpp"

namespace {

struct DecoderState {
  nvtiffStream_t tiff = nullptr;
  nvtiffDecoder_t decoder = nullptr;
  nvtiffDecodeParams_t params = nullptr;
  cudaStream_t stream = nullptr;
  nvtiffImageInfo_t info{};
  NativeImageMetadata native_info{};
  bool has_native_info = false;
  std::atomic<bool> leased{false};
  CUcontext context = nullptr;
  int device_ordinal = -1;
  std::unique_ptr<CappedPoolResource> device_resource;
  std::unique_ptr<CappedPoolResource> pinned_resource;
  void *external_device_resource = nullptr;
  void *external_pinned_resource = nullptr;
  nvtiffDeviceAllocator_t device_allocator{};
  nvtiffPinnedAllocator_t pinned_allocator{};

  bool has_private_allocators() const {
    return device_resource != nullptr && pinned_resource != nullptr;
  }

  bool has_external_allocators() const {
    return external_device_resource != nullptr &&
           external_pinned_resource != nullptr;
  }

  bool has_bounded_allocators() const {
    return has_private_allocators() || has_external_allocators();
  }

  bool begin_allocator_epoch(uint64_t *generation) {
    if (generation == nullptr || !has_bounded_allocators()) return false;
    std::lock_guard<std::mutex> lock(generation_mutex);
    if (active_generation != 0 || next_generation == 0) return false;
    *generation = next_generation;
    active_generation = next_generation;
    next_generation = next_generation == std::numeric_limits<uint64_t>::max()
                          ? 0
                          : next_generation + 1;
    if (has_private_allocators()) {
      device_resource->BeginEpoch();
      pinned_resource->BeginEpoch();
    }
    return true;
  }

  void reconcile_allocator_frees() {
    if (has_private_allocators()) {
      device_resource->ReconcileCompleted();
      pinned_resource->ReconcileCompleted();
    }
  }

  NativeAllocatorStats allocator_stats(uint64_t generation = 0,
                                       bool completion_snapshot = false) {
    std::lock_guard<std::mutex> lock(generation_mutex);
    return allocator_stats_locked(generation, completion_snapshot);
  }

  bool complete_allocator_epoch(uint64_t generation,
                                NativeAllocatorStats *output) {
    if (generation == 0 || output == nullptr) return false;
    std::lock_guard<std::mutex> lock(generation_mutex);
    if (active_generation != generation) return false;
    reconcile_allocator_frees();
    active_generation = 0;
    *output = allocator_stats_locked(generation, true);
    return true;
  }

  bool set_next_generation_for_test(uint64_t generation) {
    std::lock_guard<std::mutex> lock(generation_mutex);
    if (generation == 0 || active_generation != 0 ||
        leased.load(std::memory_order_acquire))
      return false;
    next_generation = generation;
    return true;
  }

  NativeAllocatorStats allocator_stats_locked(uint64_t generation,
                                              bool completion_snapshot) {
    NativeAllocatorStats result{};
    if (!has_bounded_allocators()) return result;
    if (has_private_allocators()) {
      result.device = device_resource->Snapshot();
      result.pinned = pinned_resource->Snapshot();
    }
    result.bounded = 1;
    result.context = reinterpret_cast<uintptr_t>(context);
    result.device_ordinal = static_cast<uint64_t>(device_ordinal);
    result.stream = reinterpret_cast<uintptr_t>(stream);
    result.generation = generation;
    result.active_generation = active_generation;
    result.completion_snapshot = completion_snapshot ? 1 : 0;
    return result;
  }

  int validate_allocator_free_contract(bool pinned) {
    if (!has_private_allocators()) return 2;
    return (pinned ? pinned_resource.get() : device_resource.get())
        ->ValidateFreeContract();
  }

  ~DecoderState() {
    if (decoder != nullptr) {
      // nvTIFF requires completion before decoder reuse or destruction even
      // when its submission API returned an error. A bounded resource must
      // never be destroyed after an unproven completion boundary because its
      // allocation records and pools are the retained memory lease. There is
      // no fallible C++ destructor surface, so fail closed like the Rust batch
      // owner instead of returning and releasing that lease.
      if (cudaStreamSynchronize(stream) != cudaSuccess) std::abort();
      if (active_generation != 0) std::abort();
      const nvtiffStatus_t destroy_status =
          nvtiffDecoderDestroy(decoder, stream);
      if (destroy_status != NVTIFF_STATUS_SUCCESS) std::abort();
      if (cudaStreamSynchronize(stream) != cudaSuccess) std::abort();
      reconcile_allocator_frees();
    }
    if (params != nullptr &&
        nvtiffDecodeParamsDestroy(params) != NVTIFF_STATUS_SUCCESS)
      std::abort();
    if (tiff != nullptr && nvtiffStreamClose(tiff) != NVTIFF_STATUS_SUCCESS)
      std::abort();
    device_resource.reset();
    pinned_resource.reset();
    if (stream != nullptr && cudaStreamDestroy(stream) != cudaSuccess)
      std::abort();
  }

  std::mutex generation_mutex;
  uint64_t next_generation = 1;
  uint64_t active_generation = 0;
};

struct Prepared {
  std::shared_ptr<DecoderState> state;
  cudaStream_t caller_stream;
};

struct DestinationStorage {
  void *plane = nullptr;
  size_t pitch = 0;
};

struct Decode {
  std::shared_ptr<DecoderState> state;
  cudaEvent_t producer = nullptr;
  cudaEvent_t complete = nullptr;
  bool submitted = false;
  bool prepared_lease = false;
  bool completion_observed = false;
  bool has_allocator_completion_stats = false;
  uint64_t allocator_generation = 0;
  NativeAllocatorStats allocator_completion_stats{};
  // Pointer-bearing descriptors outlive asynchronous SDK work.
  nvtiffDecodeRegion_t scalar_region{};
  DestinationStorage scalar_destination{};
  nvtiffImage_t scalar_image{};
  std::vector<nvtiffDecodeRegion_t> regions;
  std::vector<DestinationStorage> destinations;
  std::vector<nvtiffImage_t> images;
};

constexpr int kScalarRecordBudgetExceeded = 2003;

constexpr size_t scalar_execution_record_bytes() { return sizeof(Decode); }

int nvtiff_error(char *error, size_t capacity, const char *operation,
                 nvtiffStatus_t status, int *raw_status = nullptr) {
  if (raw_status != nullptr) *raw_status = static_cast<int>(status);
  if (error != nullptr && capacity != 0 &&
      status == NVTIFF_STATUS_BATCH_INCOMPATIBLE) {
    std::snprintf(error, capacity,
                  "%s failed with nvTIFF status 14 (batch incompatible)",
                  operation);
  } else {
    set_error(error, capacity, operation, static_cast<int>(status));
  }
  return static_cast<int>(status);
}

bool caller_context_matches(cudaStream_t stream) {
  CUcontext current = nullptr;
  CUcontext owner = nullptr;
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != nullptr &&
         cuStreamGetCtx(reinterpret_cast<CUstream>(stream), &owner) ==
             CUDA_SUCCESS &&
         owner == current;
}

void release_prepared_lease(Decode *value) {
  if (value->prepared_lease && value->state != nullptr) {
    value->state->leased.store(false, std::memory_order_release);
    value->prepared_lease = false;
  }
}

bool observe_decode_completion(Decode *value) {
  if (value->completion_observed) return true;
  if (value->allocator_generation != 0) {
    NativeAllocatorStats snapshot{};
    if (!value->state->complete_allocator_epoch(value->allocator_generation,
                                                &snapshot))
      return false;
    value->allocator_completion_stats = snapshot;
    value->has_allocator_completion_stats = true;
  }
  value->completion_observed = true;
  release_prepared_lease(value);
  return true;
}

void discard_completed(Decode *value) {
  if (value == nullptr) return;
  // Every bounded generation must be reconciled and snapshotted before its
  // owners or lease can be released. An unexpected mismatch has no retryable
  // caller during submission failure. Neither silently leaking an unreachable
  // decode nor releasing its borrowed destinations is a recoverable outcome.
  if (value->allocator_generation != 0 && !value->completion_observed)
    std::abort();
  if (value->complete != nullptr &&
      cudaEventDestroy(value->complete) != cudaSuccess)
    std::abort();
  if (value->producer != nullptr &&
      cudaEventDestroy(value->producer) != cudaSuccess)
    std::abort();
  release_prepared_lease(value);
  delete value;
}

int close_decode(Decode *value) {
  if (value == nullptr) return 2;
  if (value->submitted && !value->completion_observed) {
    const cudaError_t wait_status = cudaEventSynchronize(value->complete);
    if (wait_status != cudaSuccess) return static_cast<int>(wait_status);
    if (!observe_decode_completion(value)) return kAllocatorGenerationMismatch;
  }
  if (value->complete != nullptr) {
    const cudaError_t destroy_status = cudaEventDestroy(value->complete);
    if (destroy_status != cudaSuccess) return static_cast<int>(destroy_status);
    value->complete = nullptr;
  }
  if (value->producer != nullptr) {
    const cudaError_t status = cudaEventDestroy(value->producer);
    if (status != cudaSuccess) return static_cast<int>(status);
    value->producer = nullptr;
  }
  if (!value->completion_observed) {
    if (!observe_decode_completion(value)) return kAllocatorGenerationMismatch;
  }
  delete value;
  return 0;
}

void release(Decode *value) {
  if (value == nullptr) return;
  // A void destructor cannot return the exact handle on failure. Returning
  // after an unproven drain would falsely end caller-owned destination and
  // resource lifetimes, so this compatibility fallback is fail-stop.
  if (close_decode(value) != 0) std::abort();
}

bool checked_product(size_t left, size_t right, size_t *result) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left)
    return false;
  *result = left * right;
  return true;
}

bool addressed_extent(const NativeBatchRequest &request, size_t sample_bytes,
                       size_t *required) {
  size_t row_end = 0;
  size_t pixel_end = 0;
  size_t band_end = 0;
  if (!checked_product(request.height - 1, request.row_stride, &row_end) ||
      !checked_product(request.width - 1, request.pixel_stride, &pixel_end) ||
      !checked_product(request.bands - 1, request.band_stride, &band_end) ||
      row_end > std::numeric_limits<size_t>::max() - pixel_end ||
      row_end + pixel_end > std::numeric_limits<size_t>::max() - band_end ||
      row_end + pixel_end + band_end >
          std::numeric_limits<size_t>::max() - sample_bytes) {
    return false;
  }
  *required = row_end + pixel_end + band_end + sample_bytes;
  return true;
}

int bind_source(DecoderState &target, const char *path,
                const NativeImageMetadata *native_info, char *error,
                size_t error_capacity, int *raw_status) {
  DecoderState parsed;
  auto *state = &parsed;
  nvtiffStatus_t status = nvtiffStreamOpenFromFile(path, &state->tiff);
  if (status == NVTIFF_STATUS_SUCCESS)
    status = nvtiffStreamGetImageInfo(state->tiff, native_info == nullptr ? 0 : native_info->ifd_offset, &state->info);
  if (status != NVTIFF_STATUS_SUCCESS)
    return nvtiff_error(error, error_capacity, "nvTIFF stream preparation",
                        status, raw_status);

  if (native_info != nullptr) {
    state->native_info = *native_info;
    state->has_native_info = true;
    bool matches = state->info.image_width == native_info->width &&
                   state->info.image_height == native_info->height &&
                   state->info.samples_per_pixel == native_info->bands &&
                   state->info.planar_config == native_info->planar_configuration &&
                   static_cast<uint32_t>(state->info.compression) ==
                       native_info->compression &&
                   static_cast<uint32_t>(state->info.photometric_int) ==
                       native_info->photometric;
    for (size_t band = 0; band < native_info->bands && matches; ++band) {
      matches = state->info.bits_per_sample[band] ==
                    native_info->bits_per_sample[band] &&
                static_cast<uint32_t>(state->info.sample_format[band]) ==
                    native_info->sample_format[band];
    }
    if (!matches) {
      if (error != nullptr && error_capacity != 0)
        std::snprintf(
            error, error_capacity,
            "native TIFF base-image metadata disagrees with nvTIFF validation metadata");
      return 4;
    }
  }

  std::swap(target.tiff, parsed.tiff);
  target.info = parsed.info;
  target.native_info = parsed.native_info;
  target.has_native_info = parsed.has_native_info;
  return 0;
}

int create_state(const char *path,
                 const NativeImageMetadata *native_info,
                 size_t device_capacity, size_t pinned_capacity,
                 size_t record_capacity, void *external_device_resource,
                 void *external_pinned_resource,
                 std::shared_ptr<DecoderState> *output, char *error,
                 size_t error_capacity, int *raw_status) {
  output->reset();
  std::shared_ptr<DecoderState> state;
  try {
    state = std::make_shared<DecoderState>();
  } catch (const std::bad_alloc &) {
    set_error(error, error_capacity, "allocate nvTIFF decoder state", 5);
    return 5;
  }
  if (cuCtxGetCurrent(&state->context) != CUDA_SUCCESS ||
      state->context == nullptr ||
      cudaGetDevice(&state->device_ordinal) != cudaSuccess) {
    set_error(error, error_capacity, "capture nvTIFF CUDA identity", 2);
    return 2;
  }
  const cudaError_t lane_status =
      cudaStreamCreateWithFlags(&state->stream, cudaStreamNonBlocking);
  if (lane_status != cudaSuccess)
    return cuda_error(error, error_capacity, "create nvTIFF work stream",
                      lane_status);
  const cudaStream_t stream = state->stream;
  const int binding_status = bind_source(*state, path, native_info, error, error_capacity, raw_status);
  if (binding_status != 0) return binding_status;
  nvtiffStatus_t status = NVTIFF_STATUS_SUCCESS;

  const bool external = external_device_resource != nullptr ||
                        external_pinned_resource != nullptr;
  const bool bounded = device_capacity != 0 || pinned_capacity != 0 ||
                       record_capacity != 0;
  if (external &&
      (external_device_resource == nullptr ||
       external_pinned_resource == nullptr || bounded)) {
    set_error(error, error_capacity, "external nvTIFF allocator arguments", 2);
    return 2;
  }
  if (bounded) {
    if (device_capacity == 0 || pinned_capacity == 0 ||
        record_capacity == 0) {
      set_error(error, error_capacity, "bounded nvTIFF allocator arguments", 2);
      return 2;
    }
    try {
      state->device_resource = std::make_unique<CappedPoolResource>(
          false, device_capacity, record_capacity, state->context,
          state->device_ordinal, stream);
      state->pinned_resource = std::make_unique<CappedPoolResource>(
          true, pinned_capacity, record_capacity, state->context,
          state->device_ordinal, stream);
    } catch (const std::bad_alloc &) {
      set_error(error, error_capacity, "allocate bounded nvTIFF resources", 5);
      return 5;
    }
    cudaError_t cuda_status = state->device_resource->Initialize();
    if (cuda_status == cudaSuccess)
      cuda_status = state->pinned_resource->Initialize();
    if (cuda_status != cudaSuccess)
      return cuda_error(error, error_capacity,
                        "create bounded nvTIFF memory pools", cuda_status);
    state->device_allocator = nvtiffDeviceAllocator_t{
        device_malloc_callback, device_free_callback,
        state->device_resource.get()};
    state->pinned_allocator = nvtiffPinnedAllocator_t{
        device_malloc_callback, device_free_callback,
        state->pinned_resource.get()};
    status = nvtiffDecoderCreate(&state->decoder, &state->device_allocator,
                                 &state->pinned_allocator, stream);
  } else if (external) {
    state->external_device_resource = external_device_resource;
    state->external_pinned_resource = external_pinned_resource;
    state->device_allocator = nvtiffDeviceAllocator_t{
        cugeo_raster_memory_resource_codec_allocate_impl,
        cugeo_raster_memory_resource_codec_free_impl,
        state->external_device_resource};
    state->pinned_allocator = nvtiffPinnedAllocator_t{
        cugeo_raster_memory_resource_codec_allocate_impl,
        cugeo_raster_memory_resource_codec_free_impl,
        state->external_pinned_resource};
    status = nvtiffDecoderCreate(&state->decoder, &state->device_allocator,
                                 &state->pinned_allocator, stream);
  } else {
    status = nvtiffDecoderCreateSimple(&state->decoder, stream);
  }
  if (status == NVTIFF_STATUS_SUCCESS)
    status = nvtiffDecodeParamsCreate(&state->params);
  if (status != NVTIFF_STATUS_SUCCESS) {
    const auto stats = state->allocator_stats();
    const int result = nvtiff_error(error, error_capacity,
                                    "nvTIFF decoder preparation", status, raw_status);
    return stats.device.allocation_failures != 0 ||
                   stats.pinned.allocation_failures != 0
               ? 5
               : result;
  }
  *output = std::move(state);
  return 0;
}

}  // namespace

#include "nvtiff/enqueue.hpp"

namespace {

bool native_image_metadata(size_t ifd_offset, size_t width, size_t height, size_t bands,
                           const uint16_t *bits_per_sample,
                           const uint32_t *sample_format,
                           uint32_t planar_configuration, uint32_t compression,
                           uint32_t photometric, NativeImageMetadata *output) {
  if (width == 0 || height == 0 || bands == 0 || bands > MAX_NUM_SAMPLES ||
      bits_per_sample == nullptr || sample_format == nullptr)
    return false;
  output->ifd_offset = ifd_offset;
  output->width = width;
  output->height = height;
  output->bands = bands;
  output->planar_configuration = planar_configuration;
  output->compression = compression;
  output->photometric = photometric;
  for (size_t band = 0; band < bands; ++band) {
    output->bits_per_sample[band] = bits_per_sample[band];
    output->sample_format[band] = sample_format[band];
  }
  return true;
}

int prepare_handle(const char *path, uintptr_t stream, size_t native_ifd_offset, size_t native_width,
                   size_t native_height, size_t native_bands,
                   const uint16_t *native_bits_per_sample,
                   const uint32_t *native_sample_format,
                   uint32_t native_planar_configuration,
                   uint32_t native_compression, uint32_t native_photometric,
                   size_t device_capacity, size_t pinned_capacity,
                   size_t record_capacity, void *external_device_resource,
                   void *external_pinned_resource, void **output, char *error,
                   size_t error_capacity, int *raw_status) {
  *raw_status = 0;
  if (error != nullptr && error_capacity != 0) error[0] = '\0';
  if (output == nullptr) {
    set_error(error, error_capacity, "nvTIFF prepared output pointer", 2);
    return 2;
  }
  *output = nullptr;
  NativeImageMetadata native_info{};
  if (path == nullptr ||
      !caller_context_matches(reinterpret_cast<cudaStream_t>(stream)) ||
      !native_image_metadata(native_ifd_offset, native_width, native_height, native_bands,
                             native_bits_per_sample, native_sample_format,
                             native_planar_configuration, native_compression,
                             native_photometric, &native_info)) {
    set_error(error, error_capacity, "nvTIFF prepare arguments", 2);
    return 2;
  }
  std::shared_ptr<DecoderState> state;
  const int status = create_state(
      path, &native_info,
      device_capacity, pinned_capacity, record_capacity,
      external_device_resource, external_pinned_resource, &state, error,
      error_capacity, raw_status);
  if (status != 0) return status;
  auto *prepared = new (std::nothrow)
      Prepared{std::move(state), reinterpret_cast<cudaStream_t>(stream)};
  if (prepared == nullptr) {
    set_error(error, error_capacity, "allocate nvTIFF prepared handle", 5);
    return 5;
  }
  *output = prepared;
  return 0;
}

}  // namespace

extern "C" int cugeo_raster_nvtiff_prepare_bounded_impl(
    const char *path, uintptr_t stream, size_t native_ifd_offset, size_t native_width,
    size_t native_height, size_t native_bands,
    const uint16_t *native_bits_per_sample,
    const uint32_t *native_sample_format,
    uint32_t native_planar_configuration, uint32_t native_compression,
    uint32_t native_photometric, size_t device_capacity,
    size_t pinned_capacity, size_t record_capacity, void **output, char *error,
    size_t error_capacity, int *raw_status) {
  return prepare_handle(path, stream, native_ifd_offset, native_width, native_height, native_bands,
                        native_bits_per_sample, native_sample_format,
                        native_planar_configuration, native_compression,
                        native_photometric, device_capacity,
                        pinned_capacity, record_capacity, nullptr, nullptr,
                        output, error, error_capacity, raw_status);
}

extern "C" int cugeo_raster_nvtiff_prepare_resources_impl(
    const char *path, uintptr_t stream, size_t native_ifd_offset, size_t native_width,
    size_t native_height, size_t native_bands,
    const uint16_t *native_bits_per_sample,
    const uint32_t *native_sample_format,
    uint32_t native_planar_configuration, uint32_t native_compression,
    uint32_t native_photometric, void *device_resource,
    void *pinned_resource, void **output, char *error,
    size_t error_capacity, int *raw_status) {
  return prepare_handle(path, stream, native_ifd_offset, native_width, native_height, native_bands,
                        native_bits_per_sample, native_sample_format,
                        native_planar_configuration, native_compression,
                        native_photometric, 0, 0, 0, device_resource,
                        pinned_resource, output, error, error_capacity, raw_status);
}

extern "C" void cugeo_raster_nvtiff_clear_caller_impl(void *opaque) {
  static_cast<Prepared *>(opaque)->caller_stream = nullptr;
}

extern "C" int cugeo_raster_nvtiff_rebind_impl(
    void *opaque, const char *path, uintptr_t stream, size_t native_ifd_offset, size_t native_width,
    size_t native_height, size_t native_bands, const uint16_t *native_bits_per_sample,
    const uint32_t *native_sample_format, uint32_t native_planar_configuration,
    uint32_t native_compression, uint32_t native_photometric, char *error,
    size_t error_capacity, int *raw_status) {
  *raw_status = 0;
  if (opaque == nullptr || path == nullptr ||
      !caller_context_matches(reinterpret_cast<cudaStream_t>(stream))) return 2;
  auto *prepared = static_cast<Prepared *>(opaque);
  NativeImageMetadata native_info{};
  if (prepared->state->leased.load(std::memory_order_acquire) ||
      !native_image_metadata(native_ifd_offset, native_width, native_height, native_bands,
          native_bits_per_sample, native_sample_format, native_planar_configuration,
          native_compression, native_photometric, &native_info)) return 2;
  const int result = bind_source(*prepared->state, path, &native_info, error, error_capacity, raw_status);
  if (result == 0) prepared->caller_stream = reinterpret_cast<cudaStream_t>(stream);
  return result;
}

extern "C" int cugeo_raster_nvtiff_scalar_record_bytes_impl(size_t *output) {
  if (output == nullptr) return 2;
  *output = scalar_execution_record_bytes();
  return 0;
}

extern "C" int cugeo_raster_nvtiff_prepared_decode_impl(
    void *opaque, size_t source_x, size_t source_y, size_t source_width,
    size_t source_height, void *destination, size_t destination_extent,
    size_t width, size_t height, size_t bands, size_t row_stride,
    size_t pixel_stride, size_t band_stride, uint32_t dtype,
    size_t admitted_record_bytes, void **output, char *error, size_t error_capacity) {
  if (opaque == nullptr) {
    set_error(error, error_capacity, "nvTIFF prepared handle", 2);
    return 2;
  }
  auto *prepared = static_cast<Prepared *>(opaque);
  return enqueue_decode(prepared->state, prepared->caller_stream, true, source_x,
                        source_y, source_width, source_height, destination,
                        destination_extent, width, height, bands, row_stride,
                        pixel_stride, band_stride, dtype, admitted_record_bytes, output, error,
                        error_capacity);
}

extern "C" int cugeo_raster_nvtiff_prepared_decode_batch_impl(
    void *opaque, const NativeBatchRequest *requests, uint32_t request_count,
    void **output, int *raw_status, char *error, size_t error_capacity) {
  *raw_status = 0;
  if (opaque == nullptr) {
    set_error(error, error_capacity, "nvTIFF prepared handle", 2);
    return 2;
  }
  auto *prepared = static_cast<Prepared *>(opaque);
  return enqueue_batch(prepared->state, prepared->caller_stream, requests,
                       request_count, output, raw_status, error, error_capacity);
}

extern "C" int cugeo_raster_nvtiff_prepared_allocator_stats_impl(
    void *opaque, NativeAllocatorStats *output) {
  if (output == nullptr) return 2;
  *output = NativeAllocatorStats{};
  if (opaque == nullptr) return 2;
  const std::shared_ptr<DecoderState> &state =
      static_cast<Prepared *>(opaque)->state;
  if (state == nullptr || !state->has_bounded_allocators()) return 2;
  *output = state->allocator_stats();
  return 0;
}

extern "C" int cugeo_raster_nvtiff_decode_allocator_stats_impl(
    void *opaque, NativeAllocatorStats *output) {
  if (output == nullptr) return 2;
  *output = NativeAllocatorStats{};
  if (opaque == nullptr) return 2;
  Decode *decode = static_cast<Decode *>(opaque);
  if (decode->state == nullptr || !decode->state->has_bounded_allocators())
    return 2;
  if (decode->has_allocator_completion_stats) {
    *output = decode->allocator_completion_stats;
    return 0;
  }
  *output = decode->state->allocator_stats(decode->allocator_generation, false);
  if (output->active_generation != decode->allocator_generation)
    return kAllocatorGenerationMismatch;
  return 0;
}

extern "C" int cugeo_raster_nvtiff_prepared_allocator_free_validation_impl(
    void *opaque, int pinned, NativeAllocatorStats *output) {
  if (output == nullptr) return 2;
  *output = NativeAllocatorStats{};
  if (opaque == nullptr) return 2;
  const std::shared_ptr<DecoderState> &state =
      static_cast<Prepared *>(opaque)->state;
  if (state == nullptr || !state->has_bounded_allocators()) return 2;
  const int status = state->validate_allocator_free_contract(pinned != 0);
  *output = state->allocator_stats();
  return status;
}

extern "C" int cugeo_raster_nvtiff_prepared_set_generation_for_test_impl(
    void *opaque, uint64_t next_generation) {
  if (opaque == nullptr) return 2;
  const std::shared_ptr<DecoderState> &state =
      static_cast<Prepared *>(opaque)->state;
  if (state == nullptr || !state->has_bounded_allocators()) return 2;
  return state->set_next_generation_for_test(next_generation) ? 0 : 2;
}

extern "C" int cugeo_raster_nvtiff_prepared_probe_ifd_offsets_for_test_impl(
    void *opaque, const size_t *ifd_offsets, uint32_t count) {
  if (opaque == nullptr || ifd_offsets == nullptr || count == 0) return 2;
  const std::shared_ptr<DecoderState> &state =
      static_cast<Prepared *>(opaque)->state;
  if (state == nullptr) return 2;
  bool expected = false;
  if (!state->leased.compare_exchange_strong(expected, true,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire))
    return 2;
  std::vector<nvtiffDecodeRegion_t> regions;
  try {
    regions.resize(count);
  } catch (const std::bad_alloc &) {
    state->leased.store(false, std::memory_order_release);
    return 5;
  }
  for (uint32_t index = 0; index < count; ++index)
    regions[index] = nvtiffDecodeRegion_t{ifd_offsets[index], 0, 0, 0, 0};
  nvtiffStatus_t status =
      nvtiffDecodeParamsSetRegions(state->params, regions.data(), count);
  if (status == NVTIFF_STATUS_SUCCESS)
    status = nvtiffDecodeCheckSupported(state->tiff, state->decoder,
                                        state->params, nullptr);
  const nvtiffStatus_t reset =
      nvtiffDecodeParamsSetRegions(state->params, nullptr, 0);
  state->leased.store(false, std::memory_order_release);
  return reset == NVTIFF_STATUS_SUCCESS ? static_cast<int>(status)
                                        : static_cast<int>(reset);
}

extern "C" void cugeo_raster_nvtiff_prepared_release_impl(void *opaque) {
  delete static_cast<Prepared *>(opaque);
}

extern "C" int cugeo_raster_nvtiff_decode_query_impl(void *opaque, int *complete) {
  if (opaque == nullptr || complete == nullptr) return 2;
  auto *value = static_cast<Decode *>(opaque);
  if (value->completion_observed) {
    *complete = 1;
    return 0;
  }
  const cudaError_t status = cudaEventQuery(value->complete);
  if (status == cudaSuccess) {
    *complete = 1;
    return observe_decode_completion(value) ? 0
                                            : kAllocatorGenerationMismatch;
  }
  if (status == cudaErrorNotReady) {
    *complete = 0;
    return 0;
  }
  return 1000 + static_cast<int>(status);
}

extern "C" int cugeo_raster_nvtiff_decode_wait_impl(void *opaque) {
  if (opaque == nullptr) return 2;
  auto *value = static_cast<Decode *>(opaque);
  if (value->completion_observed) return 0;
  const cudaError_t status = cudaEventSynchronize(value->complete);
  if (status == cudaSuccess && !observe_decode_completion(value))
    return kAllocatorGenerationMismatch;
  return static_cast<int>(status);
}

extern "C" int cugeo_raster_nvtiff_decode_close_impl(void *opaque) {
  return close_decode(static_cast<Decode *>(opaque));
}

extern "C" void cugeo_raster_nvtiff_decode_release_impl(void *opaque) {
  release(static_cast<Decode *>(opaque));
}

#include "nvtiff/encode.hpp"

extern "C" int cugeo_raster_nvtiff_error_for_test_impl(
    int status, int *raw_status, char *error, size_t capacity) {
  return nvtiff_error(error, capacity, "injected nvTIFF failure",
                      static_cast<nvtiffStatus_t>(status), raw_status);
}
