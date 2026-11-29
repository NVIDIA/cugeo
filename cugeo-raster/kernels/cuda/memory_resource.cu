// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <unistd.h>

namespace {

constexpr int kSuccess = 0;
constexpr int kInvalid = 1;
constexpr int kCapacity = 2;
constexpr int kContext = 3;
constexpr int kCallbackRejected = 4;
constexpr int kBackingCapacity = 5;
constexpr int kCudaBase = 1000;
constexpr int kDriverBase = -1000;

int CallbackStatus(uint32_t status) {
  if (status == 0) return kSuccess;
  // The public callback ABI uses CUGEO_RASTER_RESOURCE_LIMIT=8 for a bounded
  // backing allocator rejection. Keep it distinct from this resource's own
  // logical-capacity counter.
  if (status == 8) return kBackingCapacity;
  return kCallbackRejected;
}

constexpr uint32_t kPreallocated = 1;
constexpr uint32_t kCudaAsyncPool = 2;
constexpr uint32_t kCallback = 3;
constexpr uint32_t kPinnedHost = 2;
constexpr uint32_t kCudaDevice = 3;

struct NativeOptions {
  uint32_t kind;
  uint32_t residency;
  uintptr_t cuda_context;
  int32_t device_ordinal;
  uint32_t reserved0;
  size_t guaranteed_alignment_bytes;
  size_t hard_capacity_bytes;
  size_t record_capacity;
};

using OwnerCallback = void (*)(void *);
using AllocateCallback = uint32_t (*)(void *, uintptr_t, int32_t, uint32_t,
                                      size_t, size_t, uintptr_t, void **);
using FreeCallback = uint32_t (*)(void *, uintptr_t, int32_t, uint32_t, void *,
                                  size_t, size_t, uintptr_t);

struct NativeCallbacks {
  void *owner;
  OwnerCallback retain;
  OwnerCallback release;
  AllocateCallback allocate;
  FreeCallback free;
};

struct NativeBudget {
  void *owner;
  int (*reserve)(void *, size_t);
  void (*release)(void *, size_t);
  void (*retain_owner)(const void *);
  void (*release_owner)(const void *);
};

struct NativePreallocated {
  void *data;
  size_t extent_bytes;
  size_t allocation_alignment;
  void *owner;
  OwnerCallback retain;
  OwnerCallback release;
};

struct NativeStats {
  uint32_t kind;
  uint32_t residency;
  uintptr_t cuda_context;
  int32_t device_ordinal;
  uint32_t closed;
  uint64_t creator_pid;
  uint64_t guaranteed_alignment_bytes;
  uint64_t hard_capacity_bytes;
  uint64_t record_capacity;
  uint64_t allocation_requests;
  uint64_t successful_allocations;
  uint64_t allocation_failures;
  uint64_t requested_bytes;
  uint64_t current_bytes;
  uint64_t peak_bytes;
  uint64_t largest_request_bytes;
  uint64_t free_requests;
  uint64_t successful_frees;
  uint64_t free_failures;
  uint64_t freed_bytes;
  uint64_t capacity_failures;
  uint64_t tracker_failures;
  uint64_t invalid_free_count;
  uint64_t pending_free_count;
  uint64_t live_allocation_count;
};

static_assert(sizeof(size_t) == 8,
              "cugeo-raster memory resources require a 64-bit size_t");
static_assert(sizeof(NativeOptions) == 48,
              "Rust/C++ memory-resource options layout changed");
static_assert(sizeof(NativeCallbacks) == 40,
              "Rust/C++ memory callback layout changed");
static_assert(sizeof(NativePreallocated) == 48,
              "Rust/C++ preallocated layout changed");
static_assert(sizeof(NativeStats) == 184,
              "Rust/C++ memory-resource stats layout changed");

// PendingFree has a freshly recorded completion event and may be reconciled
// with cudaEventQuery.  Quarantined means that ownership was handed to the
// backing free operation but recording its completion event failed.  Such a
// record remains charged and cannot be queried, reused, or freed again. Its
// stream is drained during the failing call, while the borrowed handle lives.
enum class RecordState : uint8_t {
  Empty,
  Allocating,
  Active,
  PendingFree,
  RetiringFree,
  TeardownPending,
  Quarantined
};

struct Record {
  void *pointer = nullptr;
  size_t size = 0;
  size_t alignment = 0;
  size_t offset = 0;
  cudaEvent_t completion = nullptr;
  bool completion_recorded = false;
  bool quarantined_complete = false;
  RecordState state = RecordState::Empty;
};

bool IsPowerOfTwo(size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

bool Add(uint64_t *value, size_t addition) {
  const uint64_t converted = static_cast<uint64_t>(addition);
  if (*value > std::numeric_limits<uint64_t>::max() - converted) return false;
  *value += converted;
  return true;
}

bool AddSize(size_t left, size_t right, size_t *output) {
  if (left > std::numeric_limits<size_t>::max() - right) return false;
  *output = left + right;
  return true;
}

bool AlignUp(size_t value, size_t alignment, size_t *output) {
  size_t sum = 0;
  if (!IsPowerOfTwo(alignment) ||
      !AddSize(value, alignment - 1, &sum))
    return false;
  *output = sum & ~(alignment - 1);
  return true;
}

int CudaStatus(cudaError_t status) {
  return status == cudaSuccess ? kSuccess
                               : kCudaBase + static_cast<int>(status);
}

int DriverStatus(CUresult status) {
  return status == CUDA_SUCCESS ? kSuccess
                                : kDriverBase - static_cast<int>(status);
}

std::atomic<uint32_t> g_event_record_failures{0};
thread_local int g_allocation_status = 0;

cudaError_t RecordCompletion(cudaEvent_t event, cudaStream_t stream) {
  uint32_t remaining = g_event_record_failures.load(std::memory_order_relaxed);
  while (remaining != 0) {
    if (g_event_record_failures.compare_exchange_weak(
            remaining, remaining - 1, std::memory_order_relaxed,
            std::memory_order_relaxed))
      return cudaErrorUnknown;
  }
  return cudaEventRecord(event, stream);
}

class Resource {
 public:
  explicit Resource(const NativeOptions &options)
      : kind_(options.kind),
        residency_(options.residency),
        context_(reinterpret_cast<CUcontext>(options.cuda_context)),
        device_ordinal_(options.device_ordinal),
        creator_pid_(getpid()),
        guaranteed_alignment_(options.guaranteed_alignment_bytes),
        hard_capacity_(options.hard_capacity_bytes),
        record_capacity_(options.record_capacity) {}

  Resource(const Resource &) = delete;
  Resource &operator=(const Resource &) = delete;

  int Admit(const NativeBudget &budget, size_t controls) noexcept {
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_ || kind_ != kCudaAsyncPool || budget_.owner != nullptr ||
        live_allocation_count_ != 0 || budget.owner == nullptr ||
        budget.reserve == nullptr || budget.release == nullptr ||
        budget.retain_owner == nullptr || budget.release_owner == nullptr)
      return kInvalid;
    budget_ = budget;
    budget_.retain_owner(budget_.owner);
    control_bytes_ = controls;
    return kSuccess;
  }

  ~Resource() {
    if (getpid() != creator_pid_) std::abort();
    if (!closed_ && common_initialized_ && ForceClose() != kSuccess)
      std::abort();
  }

  int InitializeCommon() noexcept {
    if (!ValidOptions()) return kInvalid;
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    records_.reset(new (std::nothrow) Record[record_capacity_]);
    if (records_ == nullptr) return kCapacity;
    for (size_t index = 0; index < record_capacity_; ++index) {
      const cudaError_t status =
          cudaEventCreateWithFlags(&records_[index].completion,
                                   cudaEventDisableTiming);
      if (status != cudaSuccess) {
        for (size_t previous = 0; previous < index; ++previous) {
          if (cudaEventDestroy(records_[previous].completion) != cudaSuccess)
            std::abort();
          records_[previous].completion = nullptr;
        }
        records_.reset();
        return CudaStatus(status);
      }
    }
    common_initialized_ = true;
    return kSuccess;
  }

  int InitializePool() noexcept {
    if (kind_ != kCudaAsyncPool) return kInvalid;
    // CUDA allocations are at least 256-byte aligned.  Do not accept a
    // stronger public guarantee than the allocator documents.
    if (guaranteed_alignment_ > 256) return kInvalid;
    const int common = InitializeCommon();
    if (common != kSuccess) return common;
    cudaMemPoolProps properties{};
    properties.allocType = cudaMemAllocationTypePinned;
    properties.handleTypes = cudaMemHandleTypeNone;
    properties.location.type = residency_ == kPinnedHost
                                   ? cudaMemLocationTypeHost
                                   : cudaMemLocationTypeDevice;
    properties.location.id =
        residency_ == kPinnedHost ? 0 : device_ordinal_;
    // Physical CUDA allocation granularity can exceed a small exact logical
    // cap.  The ledger below is the authoritative hard cap; leaving maxSize
    // unspecified avoids rejecting an exact-minimum request merely because
    // the driver must reserve a larger physical page.
    properties.maxSize = 0;
    cudaError_t status = cudaMemPoolCreate(&pool_, &properties);
    if (status != cudaSuccess) return CudaStatus(status);
    if (residency_ == kPinnedHost) {
      const int access_status = MapPoolForDevice();
      if (access_status != kSuccess) return access_status;
    }
    uint64_t threshold = hard_capacity_ == std::numeric_limits<size_t>::max()
                                   ? uint64_t{1} << 30
                                   : static_cast<uint64_t>(hard_capacity_);
    status = cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold,
                                     &threshold);
    return CudaStatus(status);
  }

  int InitializePreallocated(const NativePreallocated &memory) noexcept {
    if (kind_ != kPreallocated || memory.data == nullptr ||
        memory.owner == nullptr || memory.retain == nullptr ||
        memory.release == nullptr ||
        memory.extent_bytes < hard_capacity_ ||
        !IsPowerOfTwo(memory.allocation_alignment) ||
        memory.allocation_alignment < guaranteed_alignment_ ||
        reinterpret_cast<uintptr_t>(memory.data) %
                memory.allocation_alignment !=
            0)
      return kInvalid;
    const int common = InitializeCommon();
    if (common != kSuccess) return common;
    const int pointer_status = ValidatePointer(memory.data);
    if (pointer_status != kSuccess) return pointer_status;
    preallocated_base_ = static_cast<uint8_t *>(memory.data);
    preallocated_extent_ = memory.extent_bytes;
    owner_ = memory.owner;
    owner_retain_ = memory.retain;
    owner_release_ = memory.release;
    owner_retain_(owner_);
    owner_retained_ = true;
    return kSuccess;
  }

  int InitializeCallbacks(const NativeCallbacks &callbacks) noexcept {
    if (kind_ != kCallback || callbacks.owner == nullptr ||
        callbacks.retain == nullptr || callbacks.release == nullptr ||
        callbacks.allocate == nullptr || callbacks.free == nullptr)
      return kInvalid;
    const int common = InitializeCommon();
    if (common != kSuccess) return common;
    owner_ = callbacks.owner;
    owner_retain_ = callbacks.retain;
    owner_release_ = callbacks.release;
    allocate_callback_ = callbacks.allocate;
    free_callback_ = callbacks.free;
    owner_retain_(owner_);
    owner_retained_ = true;
    return kSuccess;
  }

  int Allocate(size_t bytes, size_t requested_alignment,
               uintptr_t stream_value, void **output) noexcept {
    if (output != nullptr) *output = nullptr;
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    std::unique_lock<std::mutex> lock(mutex_);
    ++allocation_requests_;
    largest_request_ = std::max(largest_request_, bytes);
    if (!Add(&requested_bytes_, bytes)) {
      ++allocation_failures_;
      ++tracker_failures_;
      return kCapacity;
    }
    const bool requested_alignment_valid =
        requested_alignment == 0 ||
        (IsPowerOfTwo(requested_alignment) &&
         requested_alignment <= guaranteed_alignment_);
    const size_t alignment = guaranteed_alignment_;
    if (output == nullptr || bytes == 0 || !requested_alignment_valid || closed_) {
      ++allocation_failures_;
      return kInvalid;
    }
    const int reconcile_status = ReconcileLocked();
    if (reconcile_status != kSuccess) {
      ++allocation_failures_;
      return reconcile_status;
    }
    if (bytes > hard_capacity_ || current_bytes_ > hard_capacity_ - bytes) {
      ++allocation_failures_;
      ++capacity_failures_;
      return kCapacity;
    }
    Record *record = EmptyRecord();
    if (record == nullptr && budget_.owner != nullptr) {
      const int grown = GrowRecordsLocked();
      if (grown != kSuccess) {
        ++allocation_failures_;
        ++tracker_failures_;
        return grown;
      }
      record = EmptyRecord();
    }
    if (record == nullptr) {
      ++allocation_failures_;
      ++tracker_failures_;
      return kCapacity;
    }
    if (budget_.owner != nullptr && !budget_.reserve(budget_.owner, bytes)) {
      ++allocation_failures_;
      ++capacity_failures_;
      return kCapacity;
    }

    void *pointer = nullptr;
    size_t offset = 0;
    int status = kSuccess;
    if (kind_ == kCudaAsyncPool) {
      const int injected = g_allocation_status;
      g_allocation_status = 0;
      status = CudaStatus(injected == 0
                              ? cudaMallocFromPoolAsync(&pointer, bytes, pool_, stream)
                              : static_cast<cudaError_t>(injected));
    } else if (kind_ == kPreallocated) {
      status = FindPreallocated(bytes, alignment, &offset);
      if (status == kSuccess)
        pointer = preallocated_base_ + offset;
    } else {
      const uint32_t callback_status = allocate_callback_(
          owner_, reinterpret_cast<uintptr_t>(context_), device_ordinal_,
          residency_, bytes, alignment, stream_value, &pointer);
      status = CallbackStatus(callback_status);
      if (status == kSuccess && pointer != nullptr && residency_ == kPinnedHost)
        status = ValidatePointer(pointer);
    }
    const bool duplicate = pointer != nullptr && HasPointer(pointer);
    if (status != kSuccess || pointer == nullptr ||
        reinterpret_cast<uintptr_t>(pointer) % alignment != 0 || duplicate) {
      // A callback that reports failure must leave output null, and returning
      // an already-live address is unrecoverable without risking a double
      // free.  Other rejected allocations are freed on the same stream and
      // retained in the ledger until an event proves cleanup complete.
      if (pointer != nullptr && !duplicate && kind_ != kPreallocated) {
        const int cleanup = QueueRejectedAllocationCleanup(
            record, pointer, bytes, alignment, stream_value, lock);
        if (cleanup != kSuccess) ++tracker_failures_;
      } else if (budget_.owner != nullptr) {
        budget_.release(budget_.owner, bytes);
      }
      ++allocation_failures_;
      if (status == kCapacity) ++capacity_failures_;
      return status == kSuccess ? kInvalid : status;
    }
    record->pointer = pointer;
    record->size = bytes;
    record->alignment = alignment;
    record->offset = offset;
    record->state = RecordState::Allocating;
    current_bytes_ += bytes;
    peak_bytes_ = std::max(peak_bytes_, current_bytes_);
    ++live_allocation_count_;
    // The reserved record keeps its pointer and event alive while a host
    // readiness wait releases the ledger lock.
    const cudaError_t ready = RecordCompletion(record->completion, stream);
    record->completion_recorded = ready == cudaSuccess;
    cudaError_t host_ready = cudaSuccess;
    if (ready != cudaSuccess ||
        (residency_ == kPinnedHost && kind_ != kPreallocated)) {
      lock.unlock();
      issued_host_waits_.fetch_add(1, std::memory_order_relaxed);
      host_ready = ready == cudaSuccess
                       ? cudaEventSynchronize(record->completion)
                       : cudaStreamSynchronize(stream);
      lock.lock();
    }
    if (ready != cudaSuccess || host_ready != cudaSuccess) {
      const int primary = CudaStatus(ready != cudaSuccess ? ready : host_ready);
      if (host_ready != cudaSuccess) std::abort();
      const int cleanup = QueueRejectedAllocationCleanup(
          record, pointer, bytes, alignment, stream_value, lock, false);
      if (cleanup != kSuccess) ++tracker_failures_;
      ++allocation_failures_;
      ++tracker_failures_;
      return primary;
    }
    record->state = RecordState::Active;
    ++successful_allocations_;
    *output = pointer;
    return kSuccess;
  }

  int Free(void *pointer, size_t bytes, size_t requested_alignment,
           uintptr_t stream_value, bool retire = false) noexcept {
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    std::unique_lock<std::mutex> lock(mutex_);
    ++free_requests_;
    if (pointer == nullptr || bytes == 0 || closed_) {
      return InvalidFree();
    }
    const int reconcile_status = ReconcileLocked();
    if (reconcile_status != kSuccess) {
      ++free_failures_;
      return reconcile_status;
    }
    Record *record = FindActive(pointer);
    if (record == nullptr || record->size != bytes ||
        (requested_alignment != 0 &&
         (!IsPowerOfTwo(requested_alignment) ||
          requested_alignment > record->alignment)))
      return InvalidFree();

    int status = kSuccess;
    if (record->completion_recorded) {
      status = CudaStatus(cudaStreamWaitEvent(stream, record->completion, 0));
      if (status != kSuccess) {
        ++free_failures_;
        return status;
      }
    }
    if (kind_ == kCudaAsyncPool) {
      status = CudaStatus(cudaFreeAsync(pointer, stream));
    } else if (kind_ == kCallback) {
      const uint32_t callback_status = free_callback_(
          owner_, reinterpret_cast<uintptr_t>(context_), device_ordinal_,
          residency_, pointer, bytes, record->alignment, stream_value);
      status = CallbackStatus(callback_status);
    }
    if (status != kSuccess) {
      ++free_failures_;
      return status;
    }
    const cudaError_t event_status =
        RecordCompletion(record->completion, stream);
    if (event_status != cudaSuccess) {
      // The free is already ordered, but this event still carries its prior
      // state.  Never expose it to ReconcileLocked: a stale successful query
      // could otherwise uncharge and reuse the allocation prematurely.
      record->state = RecordState::Quarantined;
      ++pending_free_count_;
      ++successful_frees_;
      ++free_failures_;
      ++tracker_failures_;
      lock.unlock();
      issued_host_waits_.fetch_add(1, std::memory_order_relaxed);
      const auto drained = cudaStreamSynchronize(stream);
      lock.lock();
      record->quarantined_complete = drained == cudaSuccess;
      return CudaStatus(event_status);
    }
    record->state = retire ? RecordState::RetiringFree : RecordState::PendingFree;
    ++pending_free_count_;
    ++successful_frees_;
    if (retire) {
      lock.unlock();
      issued_host_waits_.fetch_add(1, std::memory_order_relaxed);
      const auto completed = cudaEventSynchronize(record->completion);
      lock.lock();
      if (completed != cudaSuccess) {
        record->state = RecordState::Quarantined;
        ++free_failures_;
        ++tracker_failures_;
        return CudaStatus(completed);
      }
      return CompleteFreeLocked(*record);
    }
    return kSuccess;
  }

  int OrderAllocation(void *pointer, uintptr_t stream_value) noexcept {
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    std::lock_guard<std::mutex> lock(mutex_);
    Record *record = FindActive(pointer);
    if (closed_ || record == nullptr || !record->completion_recorded) return kInvalid;
    return CudaStatus(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream_value),
                                         record->completion, 0));
  }

  int ValidateActiveSpan(void *pointer, size_t bytes, size_t alignment) noexcept {
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) return kInvalid;
    Record *record = FindActive(pointer);
    if (record == nullptr || bytes == 0 ||
        !IsPowerOfTwo(alignment) || alignment > record->alignment ||
        reinterpret_cast<uintptr_t>(pointer) % alignment != 0)
      return kInvalid;
    if (bytes > record->size ||
        reinterpret_cast<uintptr_t>(pointer) >
            std::numeric_limits<uintptr_t>::max() - bytes)
      return kCapacity;
    return kSuccess;
  }

  int PreallocatedExtent(size_t *output) noexcept {
    if (output == nullptr) return kInvalid;
    *output = 0;
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_ || kind_ != kPreallocated) return kInvalid;
    *output = preallocated_extent_;
    return kSuccess;
  }

  int HostWaits(uint64_t *output) const noexcept {
    if (output == nullptr) return kInvalid;
    *output = 0;
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    *output = issued_host_waits_.load(std::memory_order_relaxed);
    return kSuccess;
  }

  int Info(NativeStats *output) noexcept {
    if (output == nullptr) return kInvalid;
    *output = NativeStats{};
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!closed_) {
      const int reconcile_status = ReconcileLocked();
      if (reconcile_status != kSuccess) return reconcile_status;
    }
    output->kind = kind_;
    output->residency = residency_;
    output->cuda_context = reinterpret_cast<uintptr_t>(context_);
    output->device_ordinal = device_ordinal_;
    output->closed = closed_ ? 1 : 0;
    output->creator_pid = static_cast<uint64_t>(creator_pid_);
    output->guaranteed_alignment_bytes = guaranteed_alignment_;
    output->hard_capacity_bytes = hard_capacity_;
    output->record_capacity = record_capacity_;
    output->allocation_requests = allocation_requests_;
    output->successful_allocations = successful_allocations_;
    output->allocation_failures = allocation_failures_;
    output->requested_bytes = requested_bytes_;
    output->current_bytes = current_bytes_;
    output->peak_bytes = peak_bytes_;
    output->largest_request_bytes = largest_request_;
    output->free_requests = free_requests_;
    output->successful_frees = successful_frees_;
    output->free_failures = free_failures_;
    output->freed_bytes = freed_bytes_;
    output->capacity_failures = capacity_failures_;
    output->tracker_failures = tracker_failures_;
    output->invalid_free_count = invalid_free_count_;
    output->pending_free_count = pending_free_count_;
    output->live_allocation_count = live_allocation_count_;
    return kSuccess;
  }

  int CheckProcess() const noexcept { return getpid() == creator_pid_ ? kSuccess : kInvalid; }

  int Retain() noexcept {
    const int status = CheckContext();
    if (status != kSuccess) return status;
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) return kInvalid;
    references_.fetch_add(1, std::memory_order_relaxed);
    return kSuccess;
  }

  void Release() noexcept {
    if (getpid() != creator_pid_) std::abort();
    if (references_.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this;
  }

  int Close() noexcept {
    const int context_status = CheckContext();
    if (context_status != kSuccess) return context_status;
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) return kSuccess;
    if (references_.load(std::memory_order_acquire) != 1) return kCapacity;
    const int reconcile_status = ReconcileLocked();
    if (reconcile_status != kSuccess) return reconcile_status;
    if (current_bytes_ != 0 || live_allocation_count_ != 0 ||
        pending_free_count_ != 0)
      return kCapacity;
    return DestroyLocked();
  }

 private:
  int GrowRecordsLocked() noexcept {
    for (size_t index = 0; index < record_capacity_; ++index)
      if (records_[index].state == RecordState::Allocating ||
          records_[index].state == RecordState::RetiringFree ||
          records_[index].state == RecordState::TeardownPending)
        return kCapacity;
    if (record_capacity_ > std::numeric_limits<size_t>::max() / 2 / sizeof(Record))
      return kCapacity;
    const size_t count = record_capacity_ * 2;
    const size_t bytes = count * sizeof(Record);
    if (!budget_.reserve(budget_.owner, bytes)) return kCapacity;
    std::unique_ptr<Record[]> grown(new (std::nothrow) Record[count]);
    if (grown == nullptr) {
      budget_.release(budget_.owner, bytes);
      return kCapacity;
    }
    for (size_t index = record_capacity_; index < count; ++index) {
      const auto status = cudaEventCreateWithFlags(&grown[index].completion,
                                                   cudaEventDisableTiming);
      if (status != cudaSuccess) {
        for (size_t previous = record_capacity_; previous < index; ++previous)
          if (cudaEventDestroy(grown[previous].completion) != cudaSuccess)
            std::abort();
        budget_.release(budget_.owner, bytes);
        return CudaStatus(status);
      }
    }
    for (size_t index = 0; index < record_capacity_; ++index)
      grown[index] = records_[index];
    const size_t retired = record_capacity_ * sizeof(Record);
    records_.swap(grown);
    grown.reset();
    budget_.release(budget_.owner, retired);
    control_bytes_ += bytes - retired;
    record_capacity_ = count;
    return kSuccess;
  }
  bool ValidOptions() const noexcept {
    return (kind_ == kPreallocated || kind_ == kCudaAsyncPool ||
            kind_ == kCallback) &&
           (residency_ == kPinnedHost || residency_ == kCudaDevice) &&
           context_ != nullptr && device_ordinal_ >= 0 &&
           IsPowerOfTwo(guaranteed_alignment_) && hard_capacity_ != 0 &&
           record_capacity_ != 0;
  }

  int CheckContext() const noexcept {
    if (getpid() != creator_pid_) return kInvalid;
    CUcontext current = nullptr;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS) return kContext;
    if (current != context_) return kContext;
    CUdevice context_device = -1;
    const CUresult driver_status = cuCtxGetDevice(&context_device);
    if (driver_status != CUDA_SUCCESS) return DriverStatus(driver_status);
    if (context_device != device_ordinal_) return kContext;
    int device = -1;
    const cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return CudaStatus(status);
    return device == device_ordinal_ ? kSuccess : kContext;
  }

  // A host-location pool is readable and writable by the host only until
  // device access is granted.  Unmapped, the runtime stages copies through it
  // like pageable memory, and a device-to-host copy then waits for all prior
  // work on the stream.  The grant is issued only when the device lacks
  // access, and the pool is refused with cudaErrorNotSupported unless the
  // device holds read-write access afterwards.
  int MapPoolForDevice() noexcept {
    cudaMemLocation device{};
    device.type = cudaMemLocationTypeDevice;
    device.id = device_ordinal_;
    cudaMemAccessFlags flags = cudaMemAccessFlagsProtNone;
    cudaError_t status = cudaMemPoolGetAccess(&flags, pool_, &device);
    if (status != cudaSuccess) return CudaStatus(status);
    if (flags == cudaMemAccessFlagsProtReadWrite) return kSuccess;
    cudaMemAccessDesc access{};
    access.location = device;
    access.flags = cudaMemAccessFlagsProtReadWrite;
    status = cudaMemPoolSetAccess(pool_, &access, 1);
    if (status != cudaSuccess) return CudaStatus(status);
    status = cudaMemPoolGetAccess(&flags, pool_, &device);
    if (status != cudaSuccess) return CudaStatus(status);
    return flags == cudaMemAccessFlagsProtReadWrite
               ? kSuccess
               : CudaStatus(cudaErrorNotSupported);
  }

  // Pinned-host memory must also be mapped for the device: copies to and
  // from unmapped host memory are staged like pageable copies and can block.
  int ValidatePointer(void *pointer) const noexcept {
    cudaPointerAttributes attributes{};
    const cudaError_t status = cudaPointerGetAttributes(&attributes, pointer);
    if (status != cudaSuccess) return CudaStatus(status);
    if (residency_ == kCudaDevice) {
      if (attributes.type != cudaMemoryTypeDevice ||
          attributes.device != device_ordinal_)
        return kInvalid;
    } else if (attributes.type != cudaMemoryTypeHost ||
               attributes.devicePointer == nullptr) {
      return kInvalid;
    }
    return kSuccess;
  }

  Record *EmptyRecord() noexcept {
    for (size_t index = 0; index < record_capacity_; ++index)
      if (records_[index].state == RecordState::Empty) return &records_[index];
    return nullptr;
  }

  bool HasPointer(void *pointer) const noexcept {
    for (size_t index = 0; index < record_capacity_; ++index) {
      const Record &record = records_[index];
      if (record.state != RecordState::Empty && record.pointer == pointer)
        return true;
    }
    return false;
  }

  Record *FindActive(void *pointer) noexcept {
    for (size_t index = 0; index < record_capacity_; ++index) {
      Record &record = records_[index];
      if (record.state == RecordState::Active && record.pointer == pointer)
        return &record;
    }
    return nullptr;
  }

  int FindPreallocated(size_t bytes, size_t alignment,
                       size_t *output) const noexcept {
    size_t cursor = 0;
    if (!AlignUp(cursor, alignment, &cursor)) return kCapacity;
    for (;;) {
      size_t end = 0;
      if (!AddSize(cursor, bytes, &end) || end > hard_capacity_)
        return kCapacity;
      const Record *collision = nullptr;
      for (size_t index = 0; index < record_capacity_; ++index) {
        const Record &record = records_[index];
        if (record.state == RecordState::Empty) continue;
        size_t record_end = 0;
        if (!AddSize(record.offset, record.size, &record_end)) return kCapacity;
        if (cursor < record_end && record.offset < end) {
          size_t collision_end = 0;
          if (!AddSize(record.offset, record.size, &collision_end))
            return kCapacity;
          size_t current_collision_end = 0;
          if (collision != nullptr &&
              !AddSize(collision->offset, collision->size,
                       &current_collision_end))
            return kCapacity;
          if (collision == nullptr || collision_end < current_collision_end)
            collision = &record;
        }
      }
      if (collision == nullptr) {
        *output = cursor;
        return kSuccess;
      }
      size_t collision_end = 0;
      if (!AddSize(collision->offset, collision->size, &collision_end) ||
          !AlignUp(collision_end, alignment, &cursor))
        return kCapacity;
    }
  }

  int InvalidFree() noexcept {
    ++free_failures_;
    ++invalid_free_count_;
    ++tracker_failures_;
    return kInvalid;
  }

  int ReconcileLocked() noexcept {
    if (records_ == nullptr) return kSuccess;
    for (size_t index = 0; index < record_capacity_; ++index) {
      Record &record = records_[index];
      if (record.state != RecordState::PendingFree) continue;
      const cudaError_t status = cudaEventQuery(record.completion);
      if (status == cudaErrorNotReady) continue;
      if (status != cudaSuccess) {
        ++tracker_failures_;
        return CudaStatus(status);
      }
      const int completed = CompleteFreeLocked(record);
      if (completed != kSuccess) return completed;
    }
    return kSuccess;
  }

  int CompleteFreeLocked(Record &record) noexcept {
    if (record.size > current_bytes_ || pending_free_count_ == 0 ||
        live_allocation_count_ == 0) std::abort();
    if (!Add(&freed_bytes_, record.size)) {
      ++tracker_failures_;
      return kCapacity;
    }
    current_bytes_ -= record.size;
    if (budget_.owner != nullptr) budget_.release(budget_.owner, record.size);
    --pending_free_count_;
    --live_allocation_count_;
    ClearRecord(&record);
    return kSuccess;
  }

  static void ClearRecord(Record *record) noexcept {
    record->pointer = nullptr;
    record->size = 0;
    record->alignment = 0;
    record->offset = 0;
    record->state = RecordState::Empty;
    record->completion_recorded = false;
    record->quarantined_complete = false;
  }

  int QueueRejectedAllocationCleanup(Record *record, void *pointer,
                                     size_t bytes, size_t alignment,
                                     uintptr_t stream_value,
                                     std::unique_lock<std::mutex> &lock,
                                     bool charge = true) noexcept {
    const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    int status = kSuccess;
    if (kind_ == kCudaAsyncPool) {
      status = CudaStatus(cudaFreeAsync(pointer, stream));
    } else if (kind_ == kCallback) {
      const uint32_t callback_status = free_callback_(
          owner_, reinterpret_cast<uintptr_t>(context_), device_ordinal_,
          residency_, pointer, bytes, alignment, stream_value);
      status = CallbackStatus(callback_status);
    }
    if (status != kSuccess) {
      // Native ownership was acquired but could not be released.  Keeping the
      // resource alive is safer than dropping its retained callback owner.
      record->pointer = pointer;
      record->size = bytes;
      record->alignment = alignment;
      record->state = RecordState::Allocating;
      record->completion_recorded = false;
      if (charge) current_bytes_ += bytes;
      peak_bytes_ = std::max(peak_bytes_, current_bytes_);
      if (charge) ++live_allocation_count_;
      // A rejected callback can have queued work before failing.
      lock.unlock();
      issued_host_waits_.fetch_add(1, std::memory_order_relaxed);
      if (cudaStreamSynchronize(stream) != cudaSuccess) std::abort();
      lock.lock();
      record->state = RecordState::Active;
      return status;
    }
    record->pointer = pointer;
    record->size = bytes;
    record->alignment = alignment;
    if (charge) current_bytes_ += bytes;
    peak_bytes_ = std::max(peak_bytes_, current_bytes_);
    if (charge) ++live_allocation_count_;
    ++pending_free_count_;
    ++successful_frees_;
    const cudaError_t event_status =
        RecordCompletion(record->completion, stream);
    if (event_status != cudaSuccess) {
      // Do not query the precreated event: it was not recorded for this free.
      record->state = RecordState::Quarantined;
      lock.unlock();
      issued_host_waits_.fetch_add(1, std::memory_order_relaxed);
      const auto drained = cudaStreamSynchronize(stream);
      lock.lock();
      record->quarantined_complete = drained == cudaSuccess;
      return CudaStatus(event_status);
    }
    record->state = RecordState::PendingFree;
    return kSuccess;
  }

  int DestroyLocked() noexcept {
    cudaError_t first = cudaSuccess;
    if (records_ != nullptr) {
      for (size_t index = 0; index < record_capacity_; ++index) {
        if (records_[index].completion == nullptr) continue;
        const cudaError_t status =
            cudaEventDestroy(records_[index].completion);
        if (first == cudaSuccess) first = status;
        if (status == cudaSuccess) records_[index].completion = nullptr;
      }
    }
    if (first != cudaSuccess) return CudaStatus(first);
    if (pool_ != nullptr) {
      const cudaError_t status = cudaMemPoolDestroy(pool_);
      if (status != cudaSuccess) return CudaStatus(status);
      pool_ = nullptr;
    }
    records_.reset();
    if (budget_.owner != nullptr) {
      budget_.release(budget_.owner, control_bytes_);
      budget_.release_owner(budget_.owner);
      budget_ = {};
    }
    if (owner_retained_) {
      owner_release_(owner_);
      owner_retained_ = false;
    }
    common_initialized_ = false;
    closed_ = true;
    return kSuccess;
  }

  int ForceClose() noexcept {
    if (getpid() != creator_pid_) return kInvalid;
    CUcontext previous = nullptr;
    if (cuCtxGetCurrent(&previous) != CUDA_SUCCESS) return kContext;
    const bool changed = previous != context_;
    if (changed && cuCtxSetCurrent(context_) != CUDA_SUCCESS) return kContext;
    int status = kSuccess;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      status = ForceDrainLocked();
      if (status == kSuccess) status = DestroyLocked();
    }
    if (changed && cuCtxSetCurrent(previous) != CUDA_SUCCESS) return kContext;
    return status;
  }

  int ForceDrainLocked() noexcept {
    if (records_ == nullptr) return kSuccess;
    if (current_bytes_ == 0 && live_allocation_count_ == 0 &&
        pending_free_count_ == 0)
      return kSuccess;
    bool teardown_queued = false;
    for (size_t index = 0; index < record_capacity_; ++index) {
      Record &record = records_[index];
      if (record.state != RecordState::Active) continue;
      if (record.completion_recorded) {
        issued_host_waits_.fetch_add(1, std::memory_order_relaxed);
        const auto ready = cudaEventSynchronize(record.completion);
        if (ready != cudaSuccess) return CudaStatus(ready);
      }
      int status = kSuccess;
      if (kind_ == kCudaAsyncPool) {
        status = CudaStatus(cudaFreeAsync(record.pointer, nullptr));
      } else if (kind_ == kCallback) {
        const uint32_t callback_status = free_callback_(
            owner_, reinterpret_cast<uintptr_t>(context_), device_ordinal_,
            residency_, record.pointer, record.size, record.alignment,
            0);
        status = CallbackStatus(callback_status);
      }
      if (status != kSuccess) return status;
      record.state = RecordState::TeardownPending;
      teardown_queued = true;
      ++pending_free_count_;
      ++successful_frees_;
    }
    if (teardown_queued) {
      issued_host_waits_.fetch_add(1, std::memory_order_relaxed);
      const auto status = cudaStreamSynchronize(nullptr);
      if (status != cudaSuccess) return CudaStatus(status);
      for (size_t index = 0; index < record_capacity_; ++index) {
        Record &record = records_[index];
        if (record.state != RecordState::TeardownPending) continue;
        record.state = RecordState::Quarantined;
        record.quarantined_complete = true;
      }
    }
    for (size_t index = 0; index < record_capacity_; ++index) {
      Record &record = records_[index];
      if (record.state != RecordState::PendingFree &&
          record.state != RecordState::Quarantined)
        continue;
      if (record.state == RecordState::PendingFree) {
        issued_host_waits_.fetch_add(1, std::memory_order_relaxed);
        const auto status = cudaEventSynchronize(record.completion);
        if (status != cudaSuccess) return CudaStatus(status);
      } else if (!record.quarantined_complete) {
        return CudaStatus(cudaErrorUnknown);
      }
      if (record.size > current_bytes_ || pending_free_count_ == 0 ||
          live_allocation_count_ == 0)
        std::abort();
      current_bytes_ -= record.size;
      if (budget_.owner != nullptr) budget_.release(budget_.owner, record.size);
      if (!Add(&freed_bytes_, record.size)) return kCapacity;
      --pending_free_count_;
      --live_allocation_count_;
      ClearRecord(&record);
    }
    return current_bytes_ == 0 && live_allocation_count_ == 0 &&
                   pending_free_count_ == 0
               ? kSuccess
               : kCapacity;
  }

  uint32_t kind_;
  uint32_t residency_;
  CUcontext context_;
  int32_t device_ordinal_;
  pid_t creator_pid_;
  size_t guaranteed_alignment_;
  size_t hard_capacity_;
  size_t record_capacity_;
  NativeBudget budget_{};
  size_t control_bytes_ = 0;
  std::unique_ptr<Record[]> records_;
  cudaMemPool_t pool_ = nullptr;
  uint8_t *preallocated_base_ = nullptr;
  size_t preallocated_extent_ = 0;
  void *owner_ = nullptr;
  OwnerCallback owner_retain_ = nullptr;
  OwnerCallback owner_release_ = nullptr;
  AllocateCallback allocate_callback_ = nullptr;
  FreeCallback free_callback_ = nullptr;
  bool owner_retained_ = false;
  bool common_initialized_ = false;
  bool closed_ = false;
  uint64_t allocation_requests_ = 0;
  uint64_t successful_allocations_ = 0;
  uint64_t allocation_failures_ = 0;
  uint64_t requested_bytes_ = 0;
  size_t current_bytes_ = 0;
  size_t peak_bytes_ = 0;
  size_t largest_request_ = 0;
  uint64_t free_requests_ = 0;
  uint64_t successful_frees_ = 0;
  uint64_t free_failures_ = 0;
  uint64_t freed_bytes_ = 0;
  uint64_t capacity_failures_ = 0;
  uint64_t tracker_failures_ = 0;
  uint64_t invalid_free_count_ = 0;
  uint64_t pending_free_count_ = 0;
  uint64_t live_allocation_count_ = 0;
  std::atomic<uint64_t> issued_host_waits_{0};
  std::atomic<size_t> references_{1};
  std::mutex mutex_;
};

Resource *AsResource(void *value) { return static_cast<Resource *>(value); }

}  // namespace

extern "C" int cugeo_raster_memory_resource_control_bytes_impl(
    size_t record_capacity, size_t *output) {
  if (output == nullptr) return kInvalid;
  *output = 0;
  if (record_capacity == 0) return kInvalid;
  if (record_capacity >
      (std::numeric_limits<size_t>::max() - sizeof(Resource)) / sizeof(Record))
    return kCapacity;
  *output = sizeof(Resource) + record_capacity * sizeof(Record);
  return kSuccess;
}

extern "C" int cugeo_raster_memory_resource_admit_impl(
    void *resource, const NativeBudget *budget, size_t controls) {
  if (resource == nullptr || budget == nullptr) return kInvalid;
  return AsResource(resource)->Admit(*budget, controls);
}

extern "C" int cugeo_raster_memory_resource_create_cuda_async_pool_impl(
    const NativeOptions *options, void **output) {
  if (output != nullptr) *output = nullptr;
  if (options == nullptr || output == nullptr || options->reserved0 != 0 ||
      options->kind != kCudaAsyncPool)
    return kInvalid;
  std::unique_ptr<Resource> resource(new (std::nothrow) Resource(*options));
  if (resource == nullptr) return kCapacity;
  const int status = resource->InitializePool();
  if (status != kSuccess) return status;
  *output = resource.release();
  return kSuccess;
}

extern "C" int cugeo_raster_memory_resource_create_preallocated_impl(
    const NativeOptions *options, const NativePreallocated *memory,
    void **output) {
  if (output != nullptr) *output = nullptr;
  if (options == nullptr || memory == nullptr || output == nullptr ||
      options->reserved0 != 0 || options->kind != kPreallocated)
    return kInvalid;
  std::unique_ptr<Resource> resource(new (std::nothrow) Resource(*options));
  if (resource == nullptr) return kCapacity;
  const int status = resource->InitializePreallocated(*memory);
  if (status != kSuccess) return status;
  *output = resource.release();
  return kSuccess;
}

extern "C" int cugeo_raster_memory_resource_create_callbacks_impl(
    const NativeOptions *options, const NativeCallbacks *callbacks,
    void **output) {
  if (output != nullptr) *output = nullptr;
  if (options == nullptr || callbacks == nullptr || output == nullptr ||
      options->reserved0 != 0 || options->kind != kCallback)
    return kInvalid;
  std::unique_ptr<Resource> resource(new (std::nothrow) Resource(*options));
  if (resource == nullptr) return kCapacity;
  const int status = resource->InitializeCallbacks(*callbacks);
  if (status != kSuccess) return status;
  *output = resource.release();
  return kSuccess;
}

extern "C" int cugeo_raster_memory_resource_get_info_impl(void *resource,
                                                        NativeStats *output) {
  return resource == nullptr ? kInvalid : AsResource(resource)->Info(output);
}

extern "C" int cugeo_raster_memory_resource_allocate_impl(
    void *resource, size_t bytes, size_t alignment, uintptr_t stream,
    void **output) {
  if (output != nullptr) *output = nullptr;
  return resource == nullptr
             ? kInvalid
             : AsResource(resource)->Allocate(bytes, alignment, stream, output);
}

extern "C" int cugeo_raster_memory_resource_free_impl(
    void *resource, void *pointer, size_t bytes, size_t alignment,
    uintptr_t stream) {
  return resource == nullptr
             ? kInvalid
             : AsResource(resource)->Free(pointer, bytes, alignment, stream);
}

extern "C" int cugeo_raster_memory_resource_retire_impl(
    void *resource, void *pointer, size_t bytes, size_t alignment,
    uintptr_t stream) {
  return resource == nullptr ? kInvalid
      : AsResource(resource)->Free(pointer, bytes, alignment, stream, true);
}

extern "C" int cugeo_raster_memory_resource_order_allocation_impl(
    void *resource, void *pointer, uintptr_t stream) {
  return resource == nullptr ? kInvalid : AsResource(resource)->OrderAllocation(pointer, stream);
}

extern "C" int cugeo_raster_memory_resource_validate_active_span_impl(
    void *resource, void *pointer, size_t bytes, size_t alignment) {
  return resource == nullptr ? kInvalid
      : AsResource(resource)->ValidateActiveSpan(pointer, bytes, alignment);
}

extern "C" int cugeo_raster_memory_resource_preallocated_extent_impl(
    void *resource, size_t *output) {
  if (output != nullptr) *output = 0;
  return resource == nullptr ? kInvalid : AsResource(resource)->PreallocatedExtent(output);
}

extern "C" int cugeo_raster_memory_resource_host_waits_impl(
    void *resource, uint64_t *output) {
  if (output != nullptr) *output = 0;
  return resource == nullptr ? kInvalid : AsResource(resource)->HostWaits(output);
}

// Stable native callback trampolines for foreign codecs whose allocator ABI
// supplies only size and stream. Exact resource statuses precede SDK translation.
// Zero alignment means the codec did not expose one; the resource guarantee applies.
extern "C" int cugeo_raster_memory_resource_codec_allocate_impl(
    void *resource, void **pointer, size_t bytes, cudaStream_t stream) {
  return cugeo_raster_memory_resource_allocate_impl(
             resource, bytes, 0, reinterpret_cast<uintptr_t>(stream), pointer);
}

extern "C" int cugeo_raster_memory_resource_codec_free_impl(
    void *resource, void *pointer, size_t bytes, cudaStream_t stream) {
  return cugeo_raster_memory_resource_free_impl(
             resource, pointer, bytes, 0,
             reinterpret_cast<uintptr_t>(stream));
}

extern "C" int cugeo_raster_memory_resource_close_impl(void *resource) {
  return resource == nullptr ? kInvalid : AsResource(resource)->Close();
}

extern "C" void cugeo_raster_memory_resource_release_impl(void *resource) {
  if (resource != nullptr) AsResource(resource)->Release();
}

// Linker-hidden deterministic seam used by the CUDA runtime qualification
// test.  It changes only future completion-event record calls.
extern "C" void cugeo_raster_memory_resource_test_inject_event_record_failures(
    uint32_t count) {
  g_event_record_failures.store(count, std::memory_order_relaxed);
}

extern "C" void cugeo_raster_memory_resource_test_inject_allocation_status(
    int status) {
  g_allocation_status = status;
}

extern "C" int cugeo_raster_memory_resource_retain_impl(void *resource) {
  return resource == nullptr ? kInvalid : AsResource(resource)->Retain();
}

extern "C" int cugeo_raster_memory_resource_codec_info_impl(
    void *resource, uintptr_t context, uint32_t residency, uint64_t *capacity,
    uint64_t *current, uint64_t *peak, uint64_t *allocations) {
  if (capacity == nullptr || current == nullptr || peak == nullptr ||
      allocations == nullptr || resource == nullptr) return kInvalid;
  NativeStats stats{};
  const int status = AsResource(resource)->Info(&stats);
  if (status != kSuccess) return status;
  if (stats.closed || stats.cuda_context != context || stats.residency != residency)
    return kInvalid;
  *capacity = stats.hard_capacity_bytes;
  *current = stats.current_bytes;
  *peak = stats.peak_bytes;
  *allocations = stats.successful_allocations;
  return kSuccess;
}

extern "C" int cugeo_raster_memory_resource_check_process_impl(void *resource) {
  return resource == nullptr ? kInvalid : AsResource(resource)->CheckProcess();
}
