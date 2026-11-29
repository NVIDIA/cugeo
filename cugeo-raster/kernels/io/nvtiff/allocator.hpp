// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Capped stream-ordered pool resource and its nvTIFF allocator callbacks.
// Part of nvtiff.cpp's translation unit; uses its allocator stats record.

namespace {

enum class AllocationState : uint8_t { Empty, Active, PendingFree };

struct AllocationRecord {
  void *pointer = nullptr;
  size_t size = 0;
  AllocationState state = AllocationState::Empty;
};

class CappedPoolResource {
 public:
  CappedPoolResource(bool host_location, size_t hard_capacity,
                     size_t record_capacity, CUcontext context,
                     int device_ordinal, cudaStream_t stream)
      : host_location_(host_location),
        hard_capacity_(hard_capacity),
        record_capacity_(record_capacity),
        context_(context),
        device_ordinal_(device_ordinal),
        stream_(stream) {}

  ~CappedPoolResource() {
    if (current_bytes_ != 0 || pending_frees_ != 0) std::abort();
    if (pool_ != nullptr && cudaMemPoolDestroy(pool_) != cudaSuccess)
      std::abort();
  }

  CappedPoolResource(const CappedPoolResource &) = delete;
  CappedPoolResource &operator=(const CappedPoolResource &) = delete;

  cudaError_t Initialize() {
    if (hard_capacity_ == 0 || record_capacity_ == 0)
      return cudaErrorInvalidValue;
    try {
      records_ = std::make_unique<AllocationRecord[]>(record_capacity_);
    } catch (const std::bad_alloc &) {
      return cudaErrorMemoryAllocation;
    }
    cudaMemPoolProps properties{};
    properties.allocType = cudaMemAllocationTypePinned;
    properties.handleTypes = cudaMemHandleTypeNone;
    properties.location.type = host_location_ ? cudaMemLocationTypeHost
                                               : cudaMemLocationTypeDevice;
    properties.location.id = host_location_ ? 0 : device_ordinal_;
    properties.maxSize = hard_capacity_;
    cudaError_t status = cudaMemPoolCreate(&pool_, &properties);
    if (status != cudaSuccess) return status;
    uint64_t threshold = hard_capacity_;
    status = cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold,
                                     &threshold);
    if (status != cudaSuccess) return status;
    return cudaSuccess;
  }

  int Allocate(void **pointer, size_t size, cudaStream_t stream) noexcept {
    if (pointer != nullptr) *pointer = nullptr;
    std::lock_guard<std::mutex> lock(mutex_);
    ++allocation_calls_;
    ++epoch_allocation_calls_;
    largest_request_bytes_ = std::max(largest_request_bytes_, size);
    if (!CanAdd(requested_bytes_, size) ||
        !CanAdd(epoch_requested_bytes_, size)) {
      ++allocation_failures_;
      ++tracker_failures_;
      ++epoch_failures_;
      ++epoch_tracker_failures_;
      return 1;
    }
    requested_bytes_ += size;
    epoch_requested_bytes_ += size;
    if (pointer == nullptr || size == 0 || !MatchesExecution(stream)) {
      ++allocation_failures_;
      ++epoch_failures_;
      return 1;
    }
    if (size > hard_capacity_ || current_bytes_ > hard_capacity_ - size) {
      ++allocation_failures_;
      ++epoch_failures_;
      return 1;
    }
    AllocationRecord *record = nullptr;
    for (size_t index = 0; index < record_capacity_; ++index) {
      if (records_[index].state == AllocationState::Empty) {
        record = &records_[index];
        break;
      }
    }
    if (record == nullptr) {
      ++allocation_failures_;
      ++tracker_failures_;
      ++epoch_failures_;
      ++epoch_tracker_failures_;
      return 1;
    }
    void *allocated = nullptr;
    const cudaError_t status =
        cudaMallocFromPoolAsync(&allocated, size, pool_, stream);
    if (status != cudaSuccess || allocated == nullptr) {
      ++allocation_failures_;
      ++epoch_failures_;
      return 1;
    }
    record->pointer = allocated;
    record->size = size;
    record->state = AllocationState::Active;
    ++successful_allocations_;
    current_bytes_ += size;
    peak_bytes_ = std::max(peak_bytes_, current_bytes_);
    epoch_peak_bytes_ = std::max(epoch_peak_bytes_, current_bytes_);
    *pointer = allocated;
    return 0;
  }

  int Free(void *pointer, size_t size, cudaStream_t stream) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    ++free_calls_;
    ++epoch_free_calls_;
    if (pointer == nullptr || size == 0 || !MatchesExecution(stream)) {
      ++free_failures_;
      ++invalid_free_count_;
      ++tracker_failures_;
      ++epoch_failures_;
      ++epoch_tracker_failures_;
      return 1;
    }
    AllocationRecord *record = nullptr;
    for (size_t index = 0; index < record_capacity_; ++index) {
      if (records_[index].pointer == pointer) {
        record = &records_[index];
        break;
      }
    }
    if (record == nullptr || record->state != AllocationState::Active ||
        record->size != size) {
      ++free_failures_;
      ++invalid_free_count_;
      ++tracker_failures_;
      ++epoch_failures_;
      ++epoch_tracker_failures_;
      return 1;
    }
    const cudaError_t status = cudaFreeAsync(pointer, stream);
    if (status != cudaSuccess) {
      ++free_failures_;
      ++epoch_failures_;
      return 1;
    }
    record->state = AllocationState::PendingFree;
    ++successful_frees_;
    ++pending_frees_;
    if (!Add(&freed_bytes_, size)) {
      ++tracker_failures_;
      ++epoch_tracker_failures_;
    }
    return 0;
  }

  void BeginEpoch() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    epoch_start_bytes_ = current_bytes_;
    epoch_allocation_calls_ = 0;
    epoch_free_calls_ = 0;
    epoch_requested_bytes_ = 0;
    epoch_peak_bytes_ = current_bytes_;
    epoch_failures_ = 0;
    epoch_tracker_failures_ = 0;
    uint64_t reset = 0;
    if (cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReservedMemHigh,
                                &reset) != cudaSuccess)
      ++pool_attribute_failures_;
    if (cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrUsedMemHigh, &reset) !=
        cudaSuccess)
      ++pool_attribute_failures_;
  }

  void ReconcileCompleted() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t index = 0; index < record_capacity_; ++index) {
      AllocationRecord &record = records_[index];
      if (record.state != AllocationState::PendingFree) continue;
      if (record.size > current_bytes_ || pending_frees_ == 0) {
        ++tracker_failures_;
        ++epoch_tracker_failures_;
      } else {
        current_bytes_ -= record.size;
        --pending_frees_;
      }
      record = AllocationRecord{};
    }
  }

  NativeAllocatorResourceStats Snapshot() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    NativeAllocatorResourceStats result{};
    result.hard_capacity_bytes = hard_capacity_;
    result.configured_pool_max_size_bytes = hard_capacity_;
    result.record_capacity = record_capacity_;
    result.allocation_calls = allocation_calls_;
    result.successful_allocations = successful_allocations_;
    result.free_calls = free_calls_;
    result.successful_frees = successful_frees_;
    result.requested_bytes = requested_bytes_;
    result.freed_bytes = freed_bytes_;
    result.current_bytes = current_bytes_;
    result.peak_bytes = peak_bytes_;
    result.largest_request_bytes = largest_request_bytes_;
    result.allocation_failures = allocation_failures_;
    result.free_failures = free_failures_;
    result.tracker_failures = tracker_failures_;
    result.invalid_free_count = invalid_free_count_;
    result.pending_frees = pending_frees_;
    result.epoch_start_bytes = epoch_start_bytes_;
    result.epoch_allocation_calls = epoch_allocation_calls_;
    result.epoch_free_calls = epoch_free_calls_;
    result.epoch_requested_bytes = epoch_requested_bytes_;
    result.epoch_peak_bytes = epoch_peak_bytes_;
    result.epoch_failures = epoch_failures_;
    result.epoch_tracker_failures = epoch_tracker_failures_;
    result.pool_attribute_failures = pool_attribute_failures_;
    result.pool_max_size_enabled = 1;
    // CUDA may round maxSize to its backing-allocation granularity. The exact
    // byte boundary is supplied by current_bytes_ admission above, not claimed
    // for physical reserved memory.
    result.pool_max_size_exact_bytes = 0;
    result.location_kind = host_location_ ? 2 : 1;
    GetPoolAttribute(cudaMemPoolAttrReservedMemCurrent,
                     &result.pool_reserved_current);
    GetPoolAttribute(cudaMemPoolAttrReservedMemHigh,
                     &result.pool_reserved_high);
    GetPoolAttribute(cudaMemPoolAttrUsedMemCurrent, &result.pool_used_current);
    GetPoolAttribute(cudaMemPoolAttrUsedMemHigh, &result.pool_used_high);
    result.pool_attribute_failures = pool_attribute_failures_;
    return result;
  }

  // Test the exact callback contract against one real pool allocation. Both
  // pointer identity and the nvTIFF-provided allocation size must match before
  // cudaFreeAsync is allowed to reach CUDA.
  int ValidateFreeContract() noexcept {
    constexpr size_t kTestBytes = 4096;
    void *pointer = nullptr;
    if (Allocate(&pointer, kTestBytes, stream_) != 0 || pointer == nullptr)
      return 1;
    if (Free(pointer, kTestBytes + 1, stream_) == 0) return 2;
    auto *wrong_pointer = static_cast<unsigned char *>(pointer) + 1;
    if (Free(wrong_pointer, kTestBytes, stream_) == 0) return 3;
    if (Free(pointer, kTestBytes, stream_) != 0) return 4;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return 5;
    ReconcileCompleted();
    return 0;
  }

 private:
  static bool CanAdd(uint64_t value, size_t increment) noexcept {
    return increment <= std::numeric_limits<uint64_t>::max() - value;
  }

  static bool Add(uint64_t *value, size_t increment) noexcept {
    if (!CanAdd(*value, increment)) return false;
    *value += increment;
    return true;
  }

  bool MatchesExecution(cudaStream_t stream) const noexcept {
    if (stream != stream_) return false;
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context != context_)
      return false;
    int device = -1;
    return cudaGetDevice(&device) == cudaSuccess && device == device_ordinal_;
  }

  void GetPoolAttribute(cudaMemPoolAttr attribute, uint64_t *output) noexcept {
    unsigned long long value = 0;
    if (cudaMemPoolGetAttribute(pool_, attribute, &value) == cudaSuccess) {
      *output = value;
    } else {
      ++pool_attribute_failures_;
    }
  }

  bool host_location_;
  size_t hard_capacity_;
  size_t record_capacity_;
  CUcontext context_;
  int device_ordinal_;
  cudaStream_t stream_;
  cudaMemPool_t pool_ = nullptr;
  std::unique_ptr<AllocationRecord[]> records_;
  std::mutex mutex_;
  uint64_t allocation_calls_ = 0;
  uint64_t successful_allocations_ = 0;
  uint64_t free_calls_ = 0;
  uint64_t successful_frees_ = 0;
  uint64_t requested_bytes_ = 0;
  uint64_t freed_bytes_ = 0;
  uint64_t current_bytes_ = 0;
  uint64_t peak_bytes_ = 0;
  uint64_t largest_request_bytes_ = 0;
  uint64_t allocation_failures_ = 0;
  uint64_t free_failures_ = 0;
  uint64_t tracker_failures_ = 0;
  uint64_t invalid_free_count_ = 0;
  uint64_t pending_frees_ = 0;
  uint64_t epoch_start_bytes_ = 0;
  uint64_t epoch_allocation_calls_ = 0;
  uint64_t epoch_free_calls_ = 0;
  uint64_t epoch_requested_bytes_ = 0;
  uint64_t epoch_peak_bytes_ = 0;
  uint64_t epoch_failures_ = 0;
  uint64_t epoch_tracker_failures_ = 0;
  uint64_t pool_attribute_failures_ = 0;
};

int device_malloc_callback(void *context, void **pointer, size_t size,
                           cudaStream_t stream) {
  return context == nullptr
             ? 1
             : static_cast<CappedPoolResource *>(context)->Allocate(pointer,
                                                                     size,
                                                                     stream);
}

int device_free_callback(void *context, void *pointer, size_t size,
                         cudaStream_t stream) {
  return context == nullptr
             ? 1
             : static_cast<CappedPoolResource *>(context)->Free(pointer, size,
                                                                 stream);
}

}  // namespace
