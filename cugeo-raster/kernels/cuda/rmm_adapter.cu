// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/version_config.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <unistd.h>

namespace {

constexpr uint32_t kSuccess = 0;
constexpr uint32_t kInvalid = 1;
constexpr uint32_t kResourceLimit = 8;
constexpr uint32_t kCudaUnavailable = 5;
constexpr uint32_t kCuda = 6;
constexpr uint32_t kInternal = 255;
constexpr uint32_t kCudaDevice = 3;
constexpr size_t kRmmAlignment = 256;

struct NativeRmmOptions {
  uintptr_t cuda_context;
  int32_t device_ordinal;
  uint32_t reserved0;
  size_t initial_pool_size_bytes;
  size_t maximum_pool_size_bytes;
};

struct NativeRmmInfo {
  uint32_t version_major;
  uint32_t version_minor;
  uint32_t version_patch;
  uint32_t cccl_version;
  uintptr_t cuda_context;
  int32_t device_ordinal;
  uint32_t reserved0;
  uint64_t initial_pool_size_bytes;
  uint64_t maximum_pool_size_bytes;
  uint64_t current_pool_size_bytes;
  uint64_t allocation_calls;
  uint64_t deallocation_calls;
  uint64_t allocation_failures;
  char git_commit[41];
  char license[16];
};

bool IsPowerOfTwo(size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

uint32_t CheckBinding(const NativeRmmOptions &options) noexcept {
  if (options.reserved0 != 0 || options.cuda_context == 0 ||
      options.device_ordinal < 0 ||
      options.initial_pool_size_bytes == 0 ||
      options.initial_pool_size_bytes > options.maximum_pool_size_bytes ||
      options.initial_pool_size_bytes % kRmmAlignment != 0 ||
      options.maximum_pool_size_bytes % kRmmAlignment != 0)
    return kInvalid;
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current == nullptr)
    return kCudaUnavailable;
  if (reinterpret_cast<uintptr_t>(current) != options.cuda_context)
    return kCudaUnavailable;
  CUdevice device = -1;
  if (cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      device != options.device_ordinal)
    return kCudaUnavailable;
  // CUDA does not provide a process-safe way to validate an arbitrary raw
  // stream handle: probing a stale or fabricated handle can crash in the
  // driver. Stream ownership and lifetime are therefore caller preconditions.
  return kSuccess;
}

class RmmAdapter {
 public:
  explicit RmmAdapter(const NativeRmmOptions &options)
      : context_(reinterpret_cast<CUcontext>(options.cuda_context)),
        device_ordinal_(options.device_ordinal),
        creator_pid_(getpid()),
        initial_pool_size_(options.initial_pool_size_bytes),
        maximum_pool_size_(options.maximum_pool_size_bytes),
        upstream_(std::make_unique<rmm::mr::cuda_memory_resource>()),
        pool_(std::make_unique<rmm::mr::pool_memory_resource>(
            *upstream_, initial_pool_size_, maximum_pool_size_)) {}

  void Retain() noexcept {
    if (getpid() != creator_pid_) std::abort();
    references_.fetch_add(1, std::memory_order_relaxed);
  }

  void Release() noexcept {
    if (getpid() != creator_pid_) std::abort();
    if (references_.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this;
  }

  uint32_t Allocate(uintptr_t context, int32_t device, uint32_t residency,
                    size_t bytes, size_t alignment, uintptr_t stream,
                    void **output) noexcept {
    if (output != nullptr) *output = nullptr;
    const auto binding = CheckCurrent();
    if (binding != kSuccess) return binding;
    allocation_calls_.fetch_add(1, std::memory_order_relaxed);
    if (output == nullptr || context != reinterpret_cast<uintptr_t>(context_) ||
        device != device_ordinal_ || residency != kCudaDevice ||
        bytes == 0 ||
        !IsPowerOfTwo(alignment) || alignment > kRmmAlignment) {
      allocation_failures_.fetch_add(1, std::memory_order_relaxed);
      return kInvalid;
    }
    try {
      std::lock_guard<std::mutex> lock(pool_mutex_);
      const auto stream_ref =
          static_cast<cuda::stream_ref>(rmm::cuda_stream_view(reinterpret_cast<cudaStream_t>(stream)));
      *output = pool_->allocate(stream_ref, bytes, alignment);
      return *output == nullptr ? kInternal : kSuccess;
    } catch (const std::bad_alloc &) {
      allocation_failures_.fetch_add(1, std::memory_order_relaxed);
      return kResourceLimit;
    } catch (...) {
      allocation_failures_.fetch_add(1, std::memory_order_relaxed);
      return kCuda;
    }
  }

  uint32_t Deallocate(uintptr_t context, int32_t device, uint32_t residency,
                      void *pointer, size_t bytes, size_t alignment,
                      uintptr_t stream) noexcept {
    const auto binding = CheckCurrent();
    if (binding != kSuccess) return binding;
    deallocation_calls_.fetch_add(1, std::memory_order_relaxed);
    if (context != reinterpret_cast<uintptr_t>(context_) ||
        device != device_ordinal_ || residency != kCudaDevice ||
        pointer == nullptr ||
        bytes == 0 || !IsPowerOfTwo(alignment) || alignment > kRmmAlignment)
      return kInvalid;
    try {
      std::lock_guard<std::mutex> lock(pool_mutex_);
      const auto stream_ref =
          static_cast<cuda::stream_ref>(rmm::cuda_stream_view(reinterpret_cast<cudaStream_t>(stream)));
      pool_->deallocate(stream_ref, pointer, bytes, alignment);
      return kSuccess;
    } catch (...) {
      return kCuda;
    }
  }

  uint32_t Info(NativeRmmInfo *output) const noexcept {
    if (output == nullptr) return kInvalid;
    *output = NativeRmmInfo{};
    const auto binding = CheckCurrent();
    if (binding != kSuccess) return binding;
    try {
      std::lock_guard<std::mutex> lock(pool_mutex_);
      output->version_major = RMM_VERSION_MAJOR;
      output->version_minor = RMM_VERSION_MINOR;
      output->version_patch = RMM_VERSION_PATCH;
      output->cccl_version = CCCL_VERSION;
      output->cuda_context = reinterpret_cast<uintptr_t>(context_);
      output->device_ordinal = device_ordinal_;
      output->initial_pool_size_bytes = initial_pool_size_;
      output->maximum_pool_size_bytes = maximum_pool_size_;
      output->current_pool_size_bytes = pool_->pool_size();
      output->allocation_calls =
          allocation_calls_.load(std::memory_order_relaxed);
      output->deallocation_calls =
          deallocation_calls_.load(std::memory_order_relaxed);
      output->allocation_failures =
          allocation_failures_.load(std::memory_order_relaxed);
      CopyLiteral(CUGEO_RASTER_RMM_GIT_COMMIT, output->git_commit);
      CopyLiteral("Apache-2.0", output->license);
      return kSuccess;
    } catch (...) {
      return kInternal;
    }
  }

 private:
  uint32_t CheckCurrent() const noexcept {
    if (getpid() != creator_pid_) return kInvalid;
    CUcontext current = nullptr;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context_)
      return kCudaUnavailable;
    CUdevice device = -1;
    if (cuCtxGetDevice(&device) != CUDA_SUCCESS || device != device_ordinal_)
      return kCudaUnavailable;
    return kSuccess;
  }

  template <size_t Source, size_t Destination>
  static void CopyLiteral(const char (&source)[Source],
                          char (&destination)[Destination]) noexcept {
    static_assert(Source <= Destination, "RMM provenance literal is too long");
    for (size_t index = 0; index < Source; ++index)
      destination[index] = source[index];
  }

  ~RmmAdapter() = default;

  std::atomic<uint64_t> references_{1};
  CUcontext context_;
  int32_t device_ordinal_;
  pid_t creator_pid_;
  size_t initial_pool_size_;
  size_t maximum_pool_size_;
  std::unique_ptr<rmm::mr::cuda_memory_resource> upstream_;
  std::unique_ptr<rmm::mr::pool_memory_resource> pool_;
  mutable std::mutex pool_mutex_;
  std::atomic<uint64_t> allocation_calls_{0};
  std::atomic<uint64_t> deallocation_calls_{0};
  std::atomic<uint64_t> allocation_failures_{0};
};

RmmAdapter *AsAdapter(void *value) { return static_cast<RmmAdapter *>(value); }

}  // namespace

extern "C" uint32_t cugeo_raster_rmm_adapter_create_impl(
    const NativeRmmOptions *options, void **output) noexcept {
  if (output != nullptr) *output = nullptr;
  if (options == nullptr || output == nullptr) return kInvalid;
  const uint32_t binding = CheckBinding(*options);
  if (binding != kSuccess) return binding;
  try {
    *output = new RmmAdapter(*options);
    return kSuccess;
  } catch (const std::bad_alloc &) {
    return kResourceLimit;
  } catch (...) {
    return kCuda;
  }
}

extern "C" void cugeo_raster_rmm_adapter_retain_impl(void *owner) noexcept {
  if (owner != nullptr) AsAdapter(owner)->Retain();
}

extern "C" void cugeo_raster_rmm_adapter_release_impl(void *owner) noexcept {
  if (owner != nullptr) AsAdapter(owner)->Release();
}

extern "C" uint32_t cugeo_raster_rmm_adapter_allocate_impl(
    void *owner, uintptr_t context, int32_t device, uint32_t residency,
    size_t bytes, size_t alignment, uintptr_t stream, void **output) noexcept {
  if (output != nullptr) *output = nullptr;
  return owner == nullptr
             ? kInvalid
             : AsAdapter(owner)->Allocate(context, device, residency, bytes,
                                          alignment, stream, output);
}

extern "C" uint32_t cugeo_raster_rmm_adapter_free_impl(
    void *owner, uintptr_t context, int32_t device, uint32_t residency,
    void *pointer, size_t bytes, size_t alignment, uintptr_t stream) noexcept {
  return owner == nullptr
             ? kInvalid
             : AsAdapter(owner)->Deallocate(context, device, residency, pointer,
                                            bytes, alignment, stream);
}

extern "C" uint32_t cugeo_raster_rmm_adapter_info_impl(
    void *owner, NativeRmmInfo *output) noexcept {
  return owner == nullptr ? kInvalid : AsAdapter(owner)->Info(output);
}
