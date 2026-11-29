// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Rust validates requests and snapshots. Native bindings retain the snapshots
// through codec completion; this adapter owns nvJPEG2000/CUDA cleanup.
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvjpeg2k.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <vector>
#include <unistd.h>
#include <utility>

#include "io_common.hpp"

extern "C" int cugeo_raster_memory_resource_codec_allocate_impl(
    void *, void **, size_t, cudaStream_t);
extern "C" int cugeo_raster_memory_resource_codec_free_impl(
    void *, void *, size_t, cudaStream_t);
extern "C" int cugeo_raster_memory_resource_retire_impl(void *, void *, size_t, size_t, uintptr_t);
extern "C" int cugeo_raster_memory_resource_retain_impl(void *);
extern "C" int cugeo_raster_memory_resource_check_process_impl(void *);
extern "C" void cugeo_raster_memory_resource_release_impl(void *);
extern "C" int cugeo_raster_memory_resource_codec_info_impl(
    void *, uintptr_t, uint32_t, uint64_t *, uint64_t *, uint64_t *, uint64_t *);

namespace {

using cugeo::raster::io_internal::cuda_error;
using cugeo::raster::io_internal::set_error;

constexpr int kInvalid = 2;
constexpr int kBusy = 2001;
constexpr int kMetadataMismatch = 2002;
constexpr int kInternalAllocation = 2003;
constexpr int kScratchCapacity = 2004;
constexpr int kNativeCapacity = 2005;
constexpr int kResourceConfiguration = 2006;
constexpr int kResourceStatusBase = 10000;

int resource_status(int status) noexcept {
  if (status == 0) return 0;
  if (status == 1) return kResourceConfiguration;
  return status < 0 ? status - kResourceStatusBase : status + kResourceStatusBase;
}

struct DeviceBudget {
  void *context = nullptr;
  int (*reserve)(void *, size_t) = nullptr;
  void (*release)(void *, size_t) = nullptr;
  void (*retain_owner)(const void *) = nullptr;
  void (*release_owner)(const void *) = nullptr;
};

struct NativeInfo {
  uint32_t width;
  uint32_t height;
  uint32_t tile_width;
  uint32_t tile_height;
  uint32_t tiles_x;
  uint32_t tiles_y;
  uint32_t components;
  uint32_t precision;
  uint32_t pixel_type;
  uint32_t resolution_levels;
  uint64_t compressed_host_bytes;
};

struct NativeMemory {
  uint64_t device_capacity_bytes;
  uint64_t device_current_bytes;
  uint64_t device_peak_bytes;
  uint64_t device_allocation_calls;
  uint64_t pinned_capacity_bytes;
  uint64_t pinned_current_bytes;
  uint64_t pinned_peak_bytes;
  uint64_t pinned_allocation_calls;
};

struct AllocationStats {
  uint64_t capacity = 0;  // zero means explicitly unknown/unbounded.
  std::atomic<uint64_t> current{0};
  std::atomic<uint64_t> peak{0};
  std::atomic<uint64_t> allocations{0};
  DeviceBudget budget;
  void *resource = nullptr;
};

struct RetirementScope {
  const AllocationStats *device, *pinned;
  RetirementScope *previous;
  static thread_local RetirementScope *active;
  RetirementScope(const AllocationStats &d, const AllocationStats &p)
      : device(&d), pinned(&p), previous(active) { active = this; }
  ~RetirementScope() { active = previous; }
  static bool contains(const AllocationStats &stats) {
    return active != nullptr && (active->device == &stats || active->pinned == &stats);
  }
};
thread_local RetirementScope *RetirementScope::active = nullptr;

struct State;
struct AllocationEvidence {
  const AllocationStats *device;
  const AllocationStats *pinned;
  bool native = false, scratch = false, allocation = false;
  AllocationEvidence *previous;
  static thread_local AllocationEvidence *active;

  explicit AllocationEvidence(const State &state);
  AllocationEvidence(const AllocationEvidence &) = delete;
  AllocationEvidence &operator=(const AllocationEvidence &) = delete;
  ~AllocationEvidence() { active = previous; }

  static void reject(const AllocationStats &stats, int kind) noexcept {
    auto *evidence = active;
    if (evidence == nullptr ||
        (evidence->device != &stats && evidence->pinned != &stats)) return;
    if (kind == kNativeCapacity) evidence->native = true;
    if (kind == kScratchCapacity) evidence->scratch = true;
    if (kind == 1000 + cudaErrorMemoryAllocation) evidence->allocation = true;
  }
};
thread_local AllocationEvidence *AllocationEvidence::active = nullptr;

bool reserve(AllocationStats &stats, size_t size) noexcept {
  uint64_t current = stats.current.load(std::memory_order_relaxed);
  while (true) {
    if (size > std::numeric_limits<uint64_t>::max() - current) {
      if (stats.capacity != 0)
        AllocationEvidence::reject(stats, kScratchCapacity);
      return false;
    }
    if (stats.capacity != 0 &&
        (current > stats.capacity || size > stats.capacity - current)) {
      AllocationEvidence::reject(stats, kScratchCapacity);
      return false;
    }
    if (stats.current.compare_exchange_weak(current, current + size,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
      uint64_t peak = stats.peak.load(std::memory_order_relaxed);
      while (peak < current + size &&
             !stats.peak.compare_exchange_weak(peak, current + size,
                                               std::memory_order_relaxed)) {}
      stats.allocations.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
  }
}

void unreserve(AllocationStats &stats, size_t size) noexcept {
  stats.current.fetch_sub(size, std::memory_order_acq_rel);
}

int resource_malloc(AllocationStats &stats, void **pointer, size_t size, cudaStream_t stream) {
  const int status = cugeo_raster_memory_resource_codec_allocate_impl(
      stats.resource, pointer, size, stream);
  if (status == 2 || status == 5) AllocationEvidence::reject(stats, kNativeCapacity);
  if (status == 1000 + cudaErrorMemoryAllocation)
    AllocationEvidence::reject(stats, status);
  return status == 0 ? 0 : 1;
}

int device_malloc(void *context, void **pointer, size_t size, cudaStream_t stream) {
  auto &stats = *static_cast<AllocationStats *>(context);
  if (stats.resource != nullptr) return resource_malloc(stats, pointer, size, stream);
  if (pointer == nullptr || size == 0)
    return static_cast<int>(cudaErrorInvalidValue);
  *pointer = nullptr;
  if (stats.budget.reserve != nullptr && !stats.budget.reserve(stats.budget.context, size)) {
    AllocationEvidence::reject(stats, kNativeCapacity);
    return static_cast<int>(cudaErrorMemoryAllocation);
  }
  if (!reserve(stats, size)) {
    if (stats.budget.release != nullptr) stats.budget.release(stats.budget.context, size);
    return static_cast<int>(cudaErrorMemoryAllocation);
  }
  const cudaError_t status = cudaMalloc(pointer, size);
  if (status != cudaSuccess) {
    if (status == cudaErrorMemoryAllocation)
      AllocationEvidence::reject(stats, 1000 + status);
    unreserve(stats, size);
    if (stats.budget.release != nullptr) stats.budget.release(stats.budget.context, size);
  }
  return static_cast<int>(status);
}

int device_free(void *context, void *pointer, size_t size, cudaStream_t stream) {
  auto &stats = *static_cast<AllocationStats *>(context);
  if (stats.resource != nullptr)
    return (RetirementScope::contains(stats)
        ? cugeo_raster_memory_resource_retire_impl(stats.resource, pointer, size, 0, reinterpret_cast<uintptr_t>(stream))
        : cugeo_raster_memory_resource_codec_free_impl(stats.resource, pointer, size, stream)) == 0 ? 0 : 1;
  const cudaError_t status = cudaFree(pointer);
  if (status == cudaSuccess) {
    auto &stats = *static_cast<AllocationStats *>(context);
    unreserve(stats, size);
    if (stats.budget.release != nullptr) stats.budget.release(stats.budget.context, size);
  }
  return static_cast<int>(status);
}

int pinned_malloc(void *context, void **pointer, size_t size, cudaStream_t stream) {
  auto &stats = *static_cast<AllocationStats *>(context);
  if (stats.resource != nullptr) return resource_malloc(stats, pointer, size, stream);
  if (pointer == nullptr || size == 0)
    return static_cast<int>(cudaErrorInvalidValue);
  *pointer = nullptr;
  if (stats.budget.reserve != nullptr && !stats.budget.reserve(stats.budget.context, size)) {
    AllocationEvidence::reject(stats, kNativeCapacity);
    return static_cast<int>(cudaErrorMemoryAllocation);
  }
  if (!reserve(stats, size)) {
    if (stats.budget.release != nullptr) stats.budget.release(stats.budget.context, size);
    return static_cast<int>(cudaErrorMemoryAllocation);
  }
  const cudaError_t status = cudaHostAlloc(pointer, size, cudaHostAllocDefault);
  if (status != cudaSuccess) {
    if (status == cudaErrorMemoryAllocation)
      AllocationEvidence::reject(stats, 1000 + status);
    unreserve(stats, size);
    if (stats.budget.release != nullptr) stats.budget.release(stats.budget.context, size);
  }
  return static_cast<int>(status);
}

int pinned_free(void *context, void *pointer, size_t size, cudaStream_t stream) {
  auto &stats = *static_cast<AllocationStats *>(context);
  if (stats.resource != nullptr)
    return (RetirementScope::contains(stats)
        ? cugeo_raster_memory_resource_retire_impl(stats.resource, pointer, size, 0, reinterpret_cast<uintptr_t>(stream))
        : cugeo_raster_memory_resource_codec_free_impl(stats.resource, pointer, size, stream)) == 0 ? 0 : 1;
  const cudaError_t status = cudaFreeHost(pointer);
  if (status == cudaSuccess) {
    unreserve(stats, size);
    if (stats.budget.release != nullptr) stats.budget.release(stats.budget.context, size);
  }
  return static_cast<int>(status);
}

int codec_error(char *error, size_t capacity, const char *operation,
                nvjpeg2kStatus_t status) {
  set_error(error, capacity, operation, static_cast<int>(status));
  return static_cast<int>(status);
}

struct SourceBytes {
  const unsigned char *data;
  size_t size;
  void *owner;
  void (*retain)(void *);
  void (*release)(void *);
};

struct Binding {
  SourceBytes source{};
  uint64_t generation = 0;
  nvjpeg2kStream_t codestream = nullptr;
  nvjpeg2kImageInfo_t image{};
  std::vector<nvjpeg2kImageComponentInfo_t> components;
  uint32_t resolution_levels = 0;
  nvjpeg2kImageType_t pixel_type = NVJPEG2K_UINT8;
  uint32_t precision = 0;

  int Close() noexcept {
    if (codestream == nullptr) return 0;
    // The SDK consumes a parsed stream even when destruction reports an error.
    const auto status = nvjpeg2kStreamDestroy(std::exchange(codestream, nullptr));
    return static_cast<int>(status);
  }
  ~Binding() {
    if (Close() != 0) std::abort();
    if (source.release != nullptr) source.release(source.owner);
  }
};

struct LaneStream {
  cudaStream_t value = nullptr;
  ~LaneStream() {
    if (value != nullptr && cudaStreamDestroy(value) != cudaSuccess) std::abort();
  }
};

struct Slot {
  nvjpeg2kDecodeState_t decoder = nullptr;
  std::atomic<bool> warmed{false};
  nvjpeg2kStream_t codestream = nullptr;
  std::shared_ptr<Binding> binding;
  std::atomic<bool> reserved{false};
  cudaStream_t last_stream = nullptr;
  bool has_last_stream = false;

  int Close() noexcept {
    if (decoder != nullptr) {
      warmed.store(false, std::memory_order_release);
      // A failed allocator free consumes the SDK state; its parent stays live.
      const auto status = nvjpeg2kDecodeStateDestroy(std::exchange(decoder, nullptr));
      if (status != NVJPEG2K_STATUS_SUCCESS) return static_cast<int>(status);
    }
    if (codestream != nullptr) {
      const auto status = nvjpeg2kStreamDestroy(std::exchange(codestream, nullptr));
      if (status != NVJPEG2K_STATUS_SUCCESS) return static_cast<int>(status);
    }
    if (binding && binding.use_count() == 1) {
      const int status = binding->Close();
      if (status != 0) return status;
    }
    binding.reset();
    last_stream = nullptr;
    has_last_stream = false;
    return 0;
  }
  ~Slot() { if (Close() != 0) std::abort(); }
};

struct Availability {
  const void *owner = nullptr;
  void (*retain)(const void *) = nullptr;
  void (*release)(const void *) = nullptr;
  void (*notify)(const void *) = nullptr;
};

struct State {
  nvjpeg2kHandle_t handle = nullptr;
  // Slot claims, binding publication and retirement are caller-serialized.
  // Codec work uses an exclusive reserved Slot outside that serialization.
  std::vector<std::shared_ptr<Slot>> slots;
  size_t slot_capacity = 1;
  uint64_t next_binding_generation = 1;
  Availability available{};
  std::vector<std::shared_ptr<LaneStream>> lane_streams;
  CUcontext context = nullptr;
  const pid_t creator_pid = getpid();
  AllocationStats device;
  AllocationStats pinned;
  bool closed = false;

  int CheckProcess() const noexcept { return getpid() == creator_pid ? 0 : kInvalid; }

  void NotifyAvailable() const noexcept {
    if (available.notify != nullptr) available.notify(available.owner);
  }

  size_t AvailableSlots() const noexcept {
    size_t free = slot_capacity - slots.size();
    for (const auto &slot : slots) free += !slot->reserved.load(std::memory_order_acquire);
    return free;
  }

  int TryAcquireSlots(size_t count, std::vector<std::shared_ptr<Slot>> &claimed) {
    claimed.clear();
    if (CheckProcess() != 0 || count == 0) return kInvalid;
    if (count > AvailableSlots()) return 0;
    try {
      claimed.reserve(count);
      for (const auto &slot : slots) {
        if (!slot->reserved.load(std::memory_order_acquire)) claimed.push_back(slot);
        if (claimed.size() == count) break;
      }
      const auto retained = claimed.size();
      while (claimed.size() < count) claimed.push_back(std::make_shared<Slot>());
      slots.reserve(slots.size() + count - retained);
      slots.insert(slots.end(), claimed.begin() + retained, claimed.end());
    } catch (const std::bad_alloc &) {
      claimed.clear();
      return kInternalAllocation;
    }
    for (const auto &slot : claimed) slot->reserved.store(true, std::memory_order_release);
    return 0;
  }

  ~State() {
    if (CheckProcess() != 0) std::abort();
    if (!closed || handle != nullptr)
      std::abort();
    cugeo_raster_memory_resource_release_impl(device.resource);
    cugeo_raster_memory_resource_release_impl(pinned.resource);
    if (device.budget.release_owner != nullptr) device.budget.release_owner(device.budget.context);
    if (available.release != nullptr) available.release(available.owner);
  }

  int Close(Binding *binding = nullptr) noexcept {
    if (CheckProcess() != 0) return kInvalid;
    if (closed) return 0;
    RetirementScope retiring(device, pinned);
    for (const auto &slot : slots) {
      const int status = slot->Close();
      if (status != 0) return status;
    }
    slots.clear();
    if (binding != nullptr) {
      const int status = binding->Close();
      if (status != 0) return status;
    }
    if (handle != nullptr) {
      nvjpeg2kStatus_t status = nvjpeg2kDestroy(handle);
      if (status != NVJPEG2K_STATUS_SUCCESS) return static_cast<int>(status);
      handle = nullptr;
    }
    lane_streams.clear();
    closed = true;
    return 0;
  }
};

// SDK allocation callbacks return on the submitting host thread. Scopes match
// the allocator owner as well as the thread, including nested preparations.
AllocationEvidence::AllocationEvidence(const State &state)
    : device(&state.device), pinned(&state.pinned), previous(active) {
  active = this;
}

int prepare_codec_error(const AllocationEvidence &evidence,
                        char *error, size_t capacity, const char *operation,
                        nvjpeg2kStatus_t status) {
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    if (evidence.native) {
      set_error(error, capacity, "nvJPEG2000 aggregate native capacity", kNativeCapacity);
      return kNativeCapacity;
    }
    if (evidence.scratch) {
      set_error(error, capacity, "direct nvJPEG2000 explicit scratch capacity", kScratchCapacity);
      return kScratchCapacity;
    }
    if (evidence.allocation)
      return cuda_error(error, capacity, operation, cudaErrorMemoryAllocation);
  }
  return codec_error(error, capacity, operation, status);
}

struct Decoder { std::shared_ptr<State> state; std::shared_ptr<Binding> binding; };
struct Prepared {
  std::shared_ptr<State> state;
  std::shared_ptr<Binding> binding;
  std::shared_ptr<std::atomic<bool>> leased;
  cudaStream_t stream = nullptr;
};

struct Decode {
  std::shared_ptr<State> state;
  std::shared_ptr<Binding> binding;
  nvjpeg2kDecodeParams_t params = nullptr;
  std::shared_ptr<Slot> slot;
  std::shared_ptr<std::atomic<bool>> prepared_lease;
  cudaStream_t stream = nullptr;
  cudaEvent_t complete = nullptr;
  void *planes[1]{};
  size_t pitches[1]{};
  nvjpeg2kImage_t image{};
  bool submitted = false;
  bool completion_observed = false;
  int completion_error = 0;
};

bool context_matches(const State &state) {
  if (state.CheckProcess() != 0) return false;
  CUcontext current = nullptr;
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != nullptr &&
         current == state.context;
}

void observe_completion(Decode *decode) {
  if (!decode->completion_observed) {
    decode->completion_observed = true;
  }
}

int close_decode(Decode *decode) noexcept {
  if (decode == nullptr || !context_matches(*decode->state)) return kInvalid;
  if (decode->submitted && !decode->completion_observed) {
    const cudaError_t wait = cudaEventSynchronize(decode->complete);
    if (wait != cudaSuccess) {
      decode->completion_observed = true;
      decode->completion_error = 1000 + static_cast<int>(wait);
      return decode->completion_error;
    }
    observe_completion(decode);
  }
  if (decode->submitted) {
    const auto status = cudaStreamSynchronize(decode->stream);
    if (status != cudaSuccess) return 1000 + static_cast<int>(status);
    decode->slot->has_last_stream = false;
  }
  if (decode->complete != nullptr) {
    const cudaError_t status = cudaEventDestroy(decode->complete);
    if (status != cudaSuccess) return 1000 + static_cast<int>(status);
    decode->complete = nullptr;
  }
  if (decode->params != nullptr) {
    const nvjpeg2kStatus_t status = nvjpeg2kDecodeParamsDestroy(decode->params);
    if (status != NVJPEG2K_STATUS_SUCCESS) return static_cast<int>(status);
    decode->params = nullptr;
  }
  observe_completion(decode);
  if (decode->state.use_count() == 1) {
    const int status = decode->state->Close();
    if (status != 0) return status;
  }
  decode->slot->reserved.store(false, std::memory_order_release);
  decode->prepared_lease->store(false, std::memory_order_release);
  decode->state->NotifyAvailable();
  delete decode;
  return 0;
}

int memory_snapshot(const State &state, NativeMemory *memory) {
  if (state.device.resource != nullptr) {
    int status = cugeo_raster_memory_resource_codec_info_impl(state.device.resource,
        reinterpret_cast<uintptr_t>(state.context), 3, &memory->device_capacity_bytes,
        &memory->device_current_bytes, &memory->device_peak_bytes, &memory->device_allocation_calls);
    if (status != 0) return resource_status(status);
    status = cugeo_raster_memory_resource_codec_info_impl(state.pinned.resource,
        reinterpret_cast<uintptr_t>(state.context), 2, &memory->pinned_capacity_bytes,
        &memory->pinned_current_bytes, &memory->pinned_peak_bytes, &memory->pinned_allocation_calls);
    return resource_status(status);
  }
  memory->device_capacity_bytes = state.device.capacity;
  memory->device_current_bytes = state.device.current.load();
  memory->device_peak_bytes = state.device.peak.load();
  memory->device_allocation_calls = state.device.allocations.load();
  memory->pinned_capacity_bytes = state.pinned.capacity;
  memory->pinned_current_bytes = state.pinned.current.load();
  memory->pinned_peak_bytes = state.pinned.peak.load();
  memory->pinned_allocation_calls = state.pinned.allocations.load();
  return 0;
}

}  // namespace

static int bind_source(State &state, SourceBytes source,
    std::shared_ptr<Binding> *output, NativeInfo *info, char *error, size_t error_capacity);

static int open_decoder(
    SourceBytes source,
    uint64_t device_capacity, uint64_t pinned_capacity, std::shared_ptr<State> *output,
    std::shared_ptr<Binding> *binding, NativeInfo *info, char *error, size_t error_capacity, DeviceBudget budget = {}, void *device_resource = nullptr, void *pinned_resource = nullptr) {
  if (error != nullptr && error_capacity != 0) error[0] = '\0';
  if (output == nullptr || info == nullptr) return kInvalid;
  *output = nullptr;
  *info = NativeInfo{};
  if ((device_resource == nullptr) != (pinned_resource == nullptr)) return kResourceConfiguration;
  for (auto *resource : {device_resource, pinned_resource})
    if (resource != nullptr && cugeo_raster_memory_resource_check_process_impl(resource) != 0)
      return kResourceConfiguration;
  std::shared_ptr<State> state;
  try {
    state = std::make_shared<State>();
  } catch (const std::bad_alloc &) {
    if (state) state->closed = true;
    return kInternalAllocation;
  }
  state->device.capacity = device_capacity;
  state->device.budget = budget;
  if (budget.retain_owner != nullptr) budget.retain_owner(budget.context);
  state->pinned.capacity = pinned_capacity;
  state->pinned.budget = budget;
  if (cuCtxGetCurrent(&state->context) != CUDA_SUCCESS || state->context == nullptr) {
    state->closed = true;
    return kInvalid;
  }
  if ((device_resource == nullptr) != (pinned_resource == nullptr)) {
    state->closed = true;
    return kInvalid;
  }
  for (auto entry : {std::make_pair(device_resource, &state->device),
                     std::make_pair(pinned_resource, &state->pinned)}) {
    if (entry.first == nullptr) continue;
    uint64_t values[4]{};
    const uint32_t residency = entry.second == &state->device ? 3 : 2;
    int status = cugeo_raster_memory_resource_codec_info_impl(entry.first,
        reinterpret_cast<uintptr_t>(state->context), residency, &values[0], &values[1], &values[2], &values[3]);
    if (status == 0 && entry.second->capacity != 0 && entry.second->capacity != values[0]) status = 1;
    if (status == 0) status = cugeo_raster_memory_resource_retain_impl(entry.first);
    if (status != 0) { state->closed = true; return resource_status(status); }
    entry.second->resource = entry.first;
  }
  nvjpeg2kDeviceAllocatorV2_t device_allocator{device_malloc, device_free,
                                               &state->device};
  nvjpeg2kPinnedAllocatorV2_t pinned_allocator{pinned_malloc, pinned_free,
                                               &state->pinned};
  AllocationEvidence rejections(*state);
  nvjpeg2kStatus_t status = nvjpeg2kCreateV2(
      NVJPEG2K_BACKEND_DEFAULT, &device_allocator, &pinned_allocator,
      &state->handle);
  int result = status == NVJPEG2K_STATUS_SUCCESS
      ? bind_source(*state, source, binding, info, error, error_capacity)
      : prepare_codec_error(rejections, error, error_capacity, "open nvJPEG2000", status);
  if (result != 0) {
    if (state->Close() != 0) std::abort();
    return result;
  }
  *output = std::move(state);
  return 0;
}

static int bind_source(State &state, SourceBytes source,
    std::shared_ptr<Binding> *output, NativeInfo *info, char *error, size_t error_capacity) {
  if (source.data == nullptr || source.size == 0 || source.owner == nullptr ||
      source.retain == nullptr || source.release == nullptr || info == nullptr) return kInvalid;
  std::shared_ptr<Binding> binding;
  try { binding = std::make_shared<Binding>(); }
  catch (const std::bad_alloc &) { return kInternalAllocation; }
  source.retain(source.owner);
  binding->source = source;
  AllocationEvidence rejections(state);
  auto status = nvjpeg2kStreamCreate(&binding->codestream);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kStreamParse(state.handle, source.data, source.size, 0,
                                0, binding->codestream);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kStreamGetImageInfo(binding->codestream, &binding->image);
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    const int result = prepare_codec_error(
        rejections, error, error_capacity, "direct nvJPEG2000 prepare", status);
    return result;
  }
  if (binding->image.image_width == 0 || binding->image.image_height == 0 ||
      binding->image.num_components == 0 ||
      binding->image.num_tiles_x == 0 || binding->image.num_tiles_y == 0) {
    set_error(error, error_capacity, "direct nvJPEG2000 image contract",
              kMetadataMismatch);
    return kMetadataMismatch;
  }
  try {
    binding->components.resize(binding->image.num_components);
  } catch (const std::bad_alloc &) {
    return kInternalAllocation;
  }
  for (uint32_t component = 0; component < binding->image.num_components;
       ++component) {
    status = nvjpeg2kStreamGetImageComponentInfo(
        binding->codestream, &binding->components[component], component);
    if (status != NVJPEG2K_STATUS_SUCCESS) {
      const int result = prepare_codec_error(
          rejections, error, error_capacity,
          "direct nvJPEG2000 component metadata", status);
      return result;
    }
  }
  const auto &first = binding->components.front();
  const bool uniform = std::all_of(
      binding->components.begin(), binding->components.end(),
      [&](const nvjpeg2kImageComponentInfo_t &component) {
        return component.component_width == binding->image.image_width &&
               component.component_height == binding->image.image_height &&
               component.precision == first.precision && component.sgn == 0;
      });
  if (!uniform || first.precision == 0 || first.precision > 16) {
    set_error(error, error_capacity,
              "direct nvJPEG2000 unsigned uniform component contract",
              kMetadataMismatch);
    return kMetadataMismatch;
  }
  binding->precision = first.precision;
  binding->pixel_type = first.precision <= 8 ? NVJPEG2K_UINT8 : NVJPEG2K_UINT16;
  const uint64_t tiles = static_cast<uint64_t>(binding->image.num_tiles_x) *
                         binding->image.num_tiles_y;
  for (uint64_t tile = 0; tile < tiles; ++tile) {
    uint32_t levels = 0;
    status = nvjpeg2kStreamGetResolutionsInTile(
        binding->codestream, static_cast<uint32_t>(tile), &levels);
    if (status != NVJPEG2K_STATUS_SUCCESS || levels == 0 ||
        (binding->resolution_levels != 0 && levels != binding->resolution_levels)) {
      const int result = status == NVJPEG2K_STATUS_SUCCESS
                             ? kMetadataMismatch
                             : prepare_codec_error(
                                   rejections, error, error_capacity,
                                   "direct nvJPEG2000 resolution metadata", status);
      if (status == NVJPEG2K_STATUS_SUCCESS)
        set_error(error, error_capacity,
                  "direct nvJPEG2000 uniform resolution contract", result);
      return result;
    }
    binding->resolution_levels = levels;
  }
  info->width = binding->image.image_width;
  info->height = binding->image.image_height;
  info->tile_width = binding->image.tile_width;
  info->tile_height = binding->image.tile_height;
  info->tiles_x = binding->image.num_tiles_x;
  info->tiles_y = binding->image.num_tiles_y;
  info->components = binding->image.num_components;
  info->precision = binding->precision;
  info->pixel_type = static_cast<uint32_t>(binding->pixel_type);
  info->resolution_levels = binding->resolution_levels;
  info->compressed_host_bytes = source.size;
  if (state.next_binding_generation == 0) return kInternalAllocation;
  binding->generation = state.next_binding_generation++;
  *output = std::move(binding);
  return 0;
}

// The caller serializes State mutation with lane construction and retirement.
// The current context and borrowed stream survive retained native work.
extern "C" int cugeo_raster_nvjpeg2k_prepare_impl(
    SourceBytes source, uintptr_t stream, void *owner, void **output,
    NativeInfo *info, char *error, size_t error_capacity) {
  if (output == nullptr || owner == nullptr) return kInvalid;
  *output = nullptr;
  auto *prepared = new (std::nothrow) Prepared();
  if (prepared == nullptr) return kInternalAllocation;
  try { prepared->leased = std::make_shared<std::atomic<bool>>(false); }
  catch (const std::bad_alloc &) { delete prepared; return kInternalAllocation; }
  prepared->stream = reinterpret_cast<cudaStream_t>(stream);
  prepared->state = static_cast<Decoder *>(owner)->state;
  const int status = context_matches(*prepared->state)
      ? bind_source(*prepared->state, source, &prepared->binding, info, error, error_capacity) : kInvalid;
  if (status != 0) { delete prepared; return status; }
  *output = prepared;
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_prepared_process_impl(const void *value) {
  const auto *prepared = static_cast<const Prepared *>(value);
  return prepared == nullptr || !prepared->state ? kInvalid : prepared->state->CheckProcess();
}

struct PreparedRecords {
  uintptr_t source_identity;
  size_t prepared_bytes, binding_bytes, component_capacity, component_bytes;
  size_t lease_bytes, execution_bytes;
};

extern "C" int cugeo_raster_nvjpeg2k_prepared_records_impl(
    const void *value, PreparedRecords *records) {
  if (records == nullptr) return kInvalid;
  *records = {};
  const auto *prepared = static_cast<const Prepared *>(value);
  if (prepared == nullptr || !prepared->state || !prepared->binding ||
      prepared->state->CheckProcess() != 0) return kInvalid;
  *records = {reinterpret_cast<uintptr_t>(prepared->binding->source.owner), sizeof(Prepared), sizeof(Binding),
              prepared->binding->components.capacity(), sizeof(nvjpeg2kImageComponentInfo_t),
              sizeof(std::atomic<bool>), sizeof(Decode)};
  return records->source_identity == 0 ? kInvalid : 0;
}

extern "C" int cugeo_raster_nvjpeg2k_execution_process_impl(const void *value) {
  const auto *execution = static_cast<const Decode *>(value);
  return execution == nullptr || !execution->state ? kInvalid : execution->state->CheckProcess();
}

extern "C" int cugeo_raster_nvjpeg2k_prepared_memory_impl(
    const void *value, NativeMemory *memory) {
  const auto *prepared = static_cast<const Prepared *>(value);
  if (prepared == nullptr || memory == nullptr || !prepared->state ||
      !context_matches(*prepared->state)) return kInvalid;
  return memory_snapshot(*prepared->state, memory);
}

static int bind_slot(State &owner, Slot &slot, const std::shared_ptr<Binding> &binding,
                     char *error, size_t cap);

extern "C" int cugeo_raster_nvjpeg2k_acquire_impl(void *value, void **output) {
  if (output == nullptr) return kInvalid;
  *output = nullptr;
  auto *prepared = static_cast<Prepared *>(value);
  if (prepared == nullptr || !prepared->state ||
      !context_matches(*prepared->state)) return kInvalid;
  State &state = *prepared->state;
  bool expected = false;
  if (!prepared->leased->compare_exchange_strong(expected, true, std::memory_order_acq_rel))
    return kBusy;
  std::vector<std::shared_ptr<Slot>> claimed;
  const int claim = state.TryAcquireSlots(1, claimed);
  if (claim != 0 || claimed.empty()) {
    prepared->leased->store(false);
    return claim;
  }
  auto *decode = new (std::nothrow) Decode();
  if (decode == nullptr) {
    claimed.front()->reserved.store(false, std::memory_order_release);
    prepared->leased->store(false, std::memory_order_release);
    state.NotifyAvailable();
    return kInternalAllocation;
  }
  decode->state = prepared->state;
  decode->binding = prepared->binding;
  decode->slot = std::move(claimed.front());
  decode->prepared_lease = prepared->leased;
  *output = decode;
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_enqueue_impl(
    void *value, uintptr_t stream, uint32_t discard_levels, size_t source_x, size_t source_y,
    size_t source_width, size_t source_height, void *destination,
    size_t destination_extent, size_t width, size_t height, size_t components,
    size_t row_stride, uint32_t pixel_type, void **output, char *error,
    size_t error_capacity) {
  auto cleanup = [](Decode *decode) {
    if (decode != nullptr && close_decode(decode) != 0) std::abort();
  };
  std::unique_ptr<Decode, decltype(cleanup)> owned(static_cast<Decode *>(value), cleanup);
  auto *decode = owned.get();
  if (error != nullptr && error_capacity != 0) error[0] = '\0';
  if (output == nullptr) return kInvalid;
  *output = nullptr;
  if (decode == nullptr || !decode->state ||
      !context_matches(*decode->state)) return kInvalid;
  State &state = *decode->state;
  const Binding &binding = *decode->binding;
  if (discard_levels >= binding.resolution_levels) return kInvalid;
  if (destination == nullptr || source_width == 0 || source_height == 0 ||
      width != source_width || height != source_height ||
      components != binding.image.num_components ||
      pixel_type != static_cast<uint32_t>(binding.pixel_type)) return kInvalid;
  const size_t sample_bytes = binding.pixel_type == NVJPEG2K_UINT8 ? 1 : 2;
  size_t row_bytes = 0;
  if (components > std::numeric_limits<size_t>::max() / sample_bytes ||
      width > std::numeric_limits<size_t>::max() / (components * sample_bytes))
    return kInvalid;
  row_bytes = width * components * sample_bytes;
  if (row_stride < row_bytes ||
      height - 1 > (std::numeric_limits<size_t>::max() - row_bytes) / row_stride ||
      (height - 1) * row_stride + row_bytes > destination_extent)
    return kInvalid;
  decode->stream = reinterpret_cast<cudaStream_t>(stream);
  const int bound = bind_slot(state, *decode->slot, decode->binding, error, error_capacity);
  if (bound != 0) {
    return bound;
  }
  nvjpeg2kStatus_t status = nvjpeg2kDecodeParamsCreate(&decode->params);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kDecodeParamsSetOutputFormat(
        decode->params, NVJPEG2K_FORMAT_INTERLEAVED);
  const bool full_native = source_x == 0 && source_y == 0 &&
                           source_width == binding.image.image_width &&
                           source_height == binding.image.image_height;
  if (status == NVJPEG2K_STATUS_SUCCESS && discard_levels == 0 && !full_native)
    status = nvjpeg2kDecodeParamsSetDecodeArea(
        decode->params, static_cast<uint32_t>(source_x),
        static_cast<uint32_t>(source_x + source_width),
        static_cast<uint32_t>(source_y),
        static_cast<uint32_t>(source_y + source_height));
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    const int result = codec_error(error, error_capacity,
                                   "direct nvJPEG2000 decode setup", status);
    return result;
  }
  decode->planes[0] = destination;
  decode->pitches[0] = row_stride;
  decode->image = nvjpeg2kImage_t{decode->planes, decode->pitches,
                                  binding.pixel_type,
                                  binding.image.num_components};
  bool work_may_have_submitted = false;
  AllocationEvidence decode_rejections(state);
  cudaError_t cuda_status =
      cudaEventCreateWithFlags(&decode->complete, cudaEventDisableTiming);
  if (cuda_status != cudaSuccess) {
    const int result = cuda_error(error, error_capacity,
                                  "create direct nvJPEG2000 event", cuda_status);
    return result;
  }
  if (discard_levels == 0) {
    work_may_have_submitted = true;
    decode->slot->last_stream = decode->stream;
    decode->slot->has_last_stream = true;
    const size_t tile_width = binding.image.tile_width;
    const size_t tile_height = binding.image.tile_height;
    // Scalar preparation requires a zero-origin reference grid, so physical
    // tile boundaries coincide with multiples of the nominal tile dimensions.
    const bool whole_tile = tile_width != 0 && tile_height != 0 &&
        source_x < binding.image.image_width && source_y < binding.image.image_height &&
        source_x % tile_width == 0 && source_y % tile_height == 0 &&
        source_width == std::min(tile_width, binding.image.image_width - source_x) &&
        source_height == std::min(tile_height, binding.image.image_height - source_y);
    if (whole_tile) {
      const uint32_t tile = static_cast<uint32_t>(
          (source_y / tile_height) * binding.image.num_tiles_x + source_x / tile_width);
      status = nvjpeg2kDecodeTile(state.handle, decode->slot->decoder,
          decode->slot->codestream, decode->params, tile, 0,
          &decode->image, decode->stream);
    } else {
      status = nvjpeg2kDecodeImage(state.handle, decode->slot->decoder, decode->slot->codestream,
                                  decode->params, &decode->image, decode->stream);
    }
  } else {
    const uint32_t decoded_levels = binding.resolution_levels - discard_levels;
    std::vector<uint32_t> column_widths;
    std::vector<uint32_t> row_heights;
    std::vector<uint64_t> column_offsets;
    std::vector<uint64_t> row_offsets;
    try {
      column_widths.assign(binding.image.num_tiles_x, 0);
      row_heights.assign(binding.image.num_tiles_y, 0);
      column_offsets.assign(binding.image.num_tiles_x + 1, 0);
      row_offsets.assign(binding.image.num_tiles_y + 1, 0);
    } catch (const std::bad_alloc &) {
      return kInternalAllocation;
    }
    uint64_t reduced_width = 0, reduced_height = 0;
    for (uint32_t column = 0; column < binding.image.num_tiles_x &&
                              status == NVJPEG2K_STATUS_SUCCESS; ++column) {
      uint32_t ignored = 0;
      status = nvjpeg2kStreamGetResolutionComponentDim(
          decode->slot->codestream, 0, column, decoded_levels - 1,
          &column_widths[column], &ignored);
      reduced_width += column_widths[column];
      column_offsets[column + 1] = reduced_width;
    }
    for (uint32_t row = 0; row < binding.image.num_tiles_y &&
                           status == NVJPEG2K_STATUS_SUCCESS; ++row) {
      uint32_t ignored = 0;
      const uint32_t tile = row * binding.image.num_tiles_x;
      status = nvjpeg2kStreamGetResolutionComponentDim(
          decode->slot->codestream, 0, tile, decoded_levels - 1, &ignored,
          &row_heights[row]);
      reduced_height += row_heights[row];
      row_offsets[row + 1] = reduced_height;
    }
    uint32_t first_column = 0, last_column = 0;
    uint32_t first_row = 0, last_row = 0;
    if (status == NVJPEG2K_STATUS_SUCCESS) {
      if (source_x > reduced_width || source_width > reduced_width - source_x ||
          source_y > reduced_height ||
          source_height > reduced_height - source_y) {
        status = NVJPEG2K_STATUS_INVALID_PARAMETER;
      } else {
        const uint64_t x_limit = source_x + source_width;
        const uint64_t y_limit = source_y + source_height;
        const auto x_begin = std::find(column_offsets.begin(),
                                       column_offsets.end(), source_x);
        const auto x_end = std::find(column_offsets.begin(),
                                     column_offsets.end(), x_limit);
        const auto y_begin =
            std::find(row_offsets.begin(), row_offsets.end(), source_y);
        const auto y_end =
            std::find(row_offsets.begin(), row_offsets.end(), y_limit);
        if (x_begin == column_offsets.end() || x_end == column_offsets.end() ||
            y_begin == row_offsets.end() || y_end == row_offsets.end() ||
            x_begin >= x_end || y_begin >= y_end) {
          status = NVJPEG2K_STATUS_INVALID_PARAMETER;
        } else {
          first_column = static_cast<uint32_t>(x_begin - column_offsets.begin());
          last_column = static_cast<uint32_t>(x_end - column_offsets.begin());
          first_row = static_cast<uint32_t>(y_begin - row_offsets.begin());
          last_row = static_cast<uint32_t>(y_end - row_offsets.begin());
        }
      }
    }
    uint64_t y = 0;
    for (uint32_t row = first_row; row < last_row &&
                           status == NVJPEG2K_STATUS_SUCCESS; ++row) {
      uint64_t x = 0;
      for (uint32_t column = first_column; column < last_column &&
                                status == NVJPEG2K_STATUS_SUCCESS; ++column) {
        const uint32_t tile = row * binding.image.num_tiles_x + column;
        if (work_may_have_submitted) {
          auto observed = cudaStreamSynchronize(decode->stream);
          if (observed != cudaSuccess) {
            if (cudaStreamSynchronize(decode->stream) != cudaSuccess) std::abort();
            decode->slot->has_last_stream = false;
            const int result = cuda_error(error, error_capacity, "quiesce reduced nvJPEG2000 tile", observed);
            return result;
          }
        }
        decode->planes[0] = static_cast<unsigned char *>(destination) +
                            y * row_stride + x * components * sample_bytes;
        work_may_have_submitted = true;
        decode->slot->last_stream = decode->stream;
        decode->slot->has_last_stream = true;
        status = nvjpeg2kDecodeTile(
            state.handle, decode->slot->decoder, decode->slot->codestream,
            decode->params, tile, decoded_levels, &decode->image, decode->stream);
        x += column_widths[column];
      }
      y += row_heights[row];
    }
    decode->planes[0] = destination;
  }
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    if (work_may_have_submitted &&
        cudaStreamSynchronize(decode->stream) != cudaSuccess)
      std::abort();
    if (work_may_have_submitted) decode->slot->has_last_stream = false;
    const int result = prepare_codec_error(decode_rejections, error, error_capacity,
                                   "direct nvJPEG2000 decode", status);
    return result;
  }
  decode->submitted = true;
  cuda_status = cudaEventRecord(decode->complete, decode->stream);
  if (cuda_status != cudaSuccess) {
    if (cudaStreamSynchronize(decode->stream) != cudaSuccess) std::abort();
    observe_completion(decode);
    const int result = cuda_error(error, error_capacity,
                                  "record direct nvJPEG2000 event", cuda_status);
    return result;
  }
  *output = owned.release();
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_execution_memory_impl(
    const void *value, NativeMemory *memory) {
  const auto *decode = static_cast<const Decode *>(value);
  if (decode == nullptr || memory == nullptr || !decode->state ||
      !context_matches(*decode->state)) return kInvalid;
  return memory_snapshot(*decode->state, memory);
}

extern "C" int cugeo_raster_nvjpeg2k_execution_query_impl(void *value,
                                                       int *complete) {
  auto *decode = static_cast<Decode *>(value);
  if (decode == nullptr || complete == nullptr || !decode->state ||
      !context_matches(*decode->state)) return kInvalid;
  if (decode->completion_observed) {
    if (decode->completion_error != 0) {
      return decode->completion_error;
    }
    *complete = 1;
    return 0;
  }
  const cudaError_t status = cudaEventQuery(decode->complete);
  if (status == cudaSuccess) {
    observe_completion(decode);
    *complete = 1;
    return 0;
  }
  if (status == cudaErrorNotReady) {
    *complete = 0;
    return 0;
  }
  decode->completion_observed = true;
  decode->completion_error = 1000 + static_cast<int>(status);
  return decode->completion_error;
}

extern "C" int cugeo_raster_nvjpeg2k_execution_wait_impl(void *value) {
  auto *decode = static_cast<Decode *>(value);
  if (decode == nullptr || !decode->state || !context_matches(*decode->state))
    return kInvalid;
  if (decode->completion_observed) {
    if (decode->completion_error != 0) {
      return decode->completion_error;
    }
    return 0;
  }
  const cudaError_t status = cudaEventSynchronize(decode->complete);
  if (status == cudaSuccess) {
    observe_completion(decode);
    return 0;
  }
  decode->completion_observed = true;
  decode->completion_error = 1000 + static_cast<int>(status);
  return decode->completion_error;
}

extern "C" int cugeo_raster_nvjpeg2k_execution_close_impl(void *value) {
  return close_decode(static_cast<Decode *>(value));
}

extern "C" int cugeo_raster_nvjpeg2k_prepared_close_impl(void *value) {
  auto *prepared = static_cast<Prepared *>(value);
  if (prepared == nullptr || !prepared->state ||
      !context_matches(*prepared->state)) return kInvalid;
  if (prepared->state.use_count() == 1) {
    const int status = prepared->state->Close(prepared->binding.get());
    if (status != 0) return status;
  }
  delete prepared;
  return 0;
}

#include "nvjpeg2k/encode.hpp"
#include "nvjpeg2k/lanes.hpp"
