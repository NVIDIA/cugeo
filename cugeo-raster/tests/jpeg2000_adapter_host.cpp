// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

// CUDA allocation errors cannot be provoked without a device in the host rail.
static cudaError_t allocation_status = cudaErrorMemoryAllocation;
static cudaError_t allocate(void **pointer, size_t) {
  *pointer = nullptr;
  return allocation_status;
}
static cudaError_t allocate_pinned(void **pointer, size_t size, unsigned) {
  return allocate(pointer, size);
}
#define cudaMalloc allocate
#define cudaHostAlloc allocate_pinned
#include "../kernels/io/nvjpeg2k.cpp"
#undef cudaMalloc
#undef cudaHostAlloc

#include <cassert>
#include <set>
#include <thread>

// On-demand via tools/test-jpeg2000-direct.sh, including --compile-only.
int main() {
  State state;
  state.closed = true;
  // Two banks share a total ceiling; a scalar consumes one of those same slots.
  for (size_t per_bank : {size_t{1}, size_t{3}, size_t{8}}) {
    State shared;
    shared.closed = true;
    shared.slot_capacity = 2 * per_bank;
    std::vector<std::shared_ptr<Slot>> first, second, scalar;
    assert(shared.TryAcquireSlots(per_bank, first) == 0 && first.size() == per_bank);
    assert(shared.TryAcquireSlots(per_bank, second) == 0 && second.size() == per_bank);
    assert(shared.TryAcquireSlots(1, scalar) == 0 && scalar.empty());
    first.front()->reserved.store(false);
    assert(shared.TryAcquireSlots(1, scalar) == 0 && scalar.size() == 1);
    for (const auto &slot : first) if (slot != scalar.front()) slot->reserved.store(false);
    for (const auto &slot : second) slot->reserved.store(false);
    std::vector<std::shared_ptr<Slot>> blocked;
    assert(shared.TryAcquireSlots(2 * per_bank, blocked) == 0 && blocked.empty());
    scalar.front()->reserved.store(false);
    assert(shared.TryAcquireSlots(2 * per_bank, blocked) == 0 && blocked.size() == 2 * per_bank);
    std::set<Slot *> distinct;
    for (const auto &slot : blocked) {
      assert(distinct.insert(slot.get()).second);
      slot->reserved.store(false);
    }
  }
  const auto classify = [](const AllocationEvidence &evidence,
                           nvjpeg2kStatus_t status) {
    return prepare_codec_error(evidence, nullptr, 0, "host probe", status);
  };
  for (auto status :
       {NVJPEG2K_STATUS_ALLOCATOR_FAILURE, NVJPEG2K_STATUS_EXECUTION_FAILED}) {
    {
      AllocationEvidence evidence(state);
      assert(classify(evidence, status) == static_cast<int>(status));
      state.device.budget.reserve = [](void *, size_t) { return 0; };
      void *pointer = nullptr;
      assert(device_malloc(&state.device, &pointer, 1, nullptr) ==
             cudaErrorMemoryAllocation);
      assert(pointer == nullptr && state.device.current.load() == 0);
      assert(classify(evidence, status) == kNativeCapacity);
      assert(classify(evidence, NVJPEG2K_STATUS_SUCCESS) == 0);
    }
    {
      AllocationEvidence evidence(state);
      assert(classify(evidence, status) == static_cast<int>(status));
      state.device.capacity = 1;
      assert(!reserve(state.device, 2));
      assert(classify(evidence, status) == kScratchCapacity);
    }
    {
      AllocationEvidence evidence(state);
      assert(classify(evidence, status) == static_cast<int>(status));
      state.pinned.capacity = 1;
      void *pointer = reinterpret_cast<void *>(1);
      assert(pinned_malloc(&state.pinned, &pointer, 2, nullptr) ==
             cudaErrorMemoryAllocation);
      assert(pointer == nullptr);
      assert(classify(evidence, status) == kScratchCapacity);
    }
  }
  state.device.capacity = state.pinned.capacity = 0;
  state.device.budget = {};
  for (auto allocator : {device_malloc, pinned_malloc}) {
    auto &stats = allocator == device_malloc ? state.device : state.pinned;
    size_t charged = 0;
    stats.budget = {&charged,
                    [](void *p, size_t n) {
                      *static_cast<size_t *>(p) += n;
                      return 1;
                    },
                    [](void *p, size_t n) { *static_cast<size_t *>(p) -= n; },
                    nullptr, nullptr};
    for (auto failure : {cudaErrorMemoryAllocation, cudaErrorInvalidValue,
                         cudaErrorLaunchFailure}) {
      AllocationEvidence evidence(state);
      allocation_status = failure;
      void *pointer = nullptr;
      assert(allocator(&stats, &pointer, 7, nullptr) == failure);
      assert(pointer == nullptr && stats.current.load() == 0 && charged == 0);
      assert(classify(evidence, NVJPEG2K_STATUS_EXECUTION_FAILED) ==
             (failure == cudaErrorMemoryAllocation ? 1002 : 6));
    }
    {
      AllocationEvidence evidence(state);
      void *pointer = nullptr;
      assert(allocator(&stats, nullptr, 1, nullptr) == cudaErrorInvalidValue);
      assert(allocator(&stats, &pointer, 0, nullptr) == cudaErrorInvalidValue);
      assert(classify(evidence, NVJPEG2K_STATUS_EXECUTION_FAILED) == 6);
    }
    stats.budget = {};
  }
  state.device.capacity = 1;
  {
    AllocationEvidence outer(state);
    {
      AllocationEvidence inner(state);
      assert(!reserve(state.device, 2));
      assert(classify(inner, NVJPEG2K_STATUS_EXECUTION_FAILED) ==
             kScratchCapacity);
    }
    assert(classify(outer, NVJPEG2K_STATUS_EXECUTION_FAILED) == 6);
    std::atomic<unsigned> phase{0};
    std::thread other([&] {
      AllocationEvidence concurrent(state);
      phase.store(1);
      while (phase.load() != 2)
        std::this_thread::yield();
      assert(classify(concurrent, NVJPEG2K_STATUS_EXECUTION_FAILED) == 6);
      assert(!reserve(state.device, 2));
      assert(classify(concurrent, NVJPEG2K_STATUS_EXECUTION_FAILED) ==
             kScratchCapacity);
    });
    while (phase.load() != 1)
      std::this_thread::yield();
    assert(classify(outer, NVJPEG2K_STATUS_EXECUTION_FAILED) == 6);
    State unrelated;
    unrelated.closed = true;
    unrelated.device.capacity = 1;
    assert(!reserve(unrelated.device, 2));
    assert(classify(outer, NVJPEG2K_STATUS_EXECUTION_FAILED) == 6);
    assert(!reserve(state.device, 2));
    assert(classify(outer, NVJPEG2K_STATUS_EXECUTION_FAILED) ==
           kScratchCapacity);
    phase.store(2);
    other.join();
  }
  for (uint64_t capacity : {uint64_t{0}, UINT64_MAX}) {
    state.device.capacity = capacity;
    state.device.current.store(UINT64_MAX);
    AllocationEvidence evidence(state);
    assert(!reserve(state.device, 1));
    assert(classify(evidence, NVJPEG2K_STATUS_EXECUTION_FAILED) ==
           (capacity == 0 ? 6 : kScratchCapacity));
  }
  std::puts("PASS allocator provenance, CUDA error kinds, rollback, "
            "stale/nested/concurrent/foreign evidence and overflow");
}
