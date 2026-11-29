// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// A host's device allocator for tests: a CCCL stream-ordered device pool
// behind cugeo_geometry_cuda_device_allocator callbacks, with a byte budget and a
// per-request size limit. Built with a reserve, the pool holds that many
// bytes from its creation and keeps every freed block (release threshold
// unbounded), and callbacks() reports its free reserve through available:
// reserved minus used bytes, at most the budget left.
//
// Owns: the pool, the record of every live allocation (pointer -> bytes),
// the bytes of every request in order, the bytes held (each rounded to 256,
// charged against the budget atomically before the pool allocates and
// returned when the pool refuses, so concurrent requests never pass it),
// their peak, the largest allocation, and counts of allocations, refusals and
// release calls. It checks that every
// free names a live allocation of the same size and that pointers meet the
// alignment.
// Does not own: the contexts that use it.
#include "cugeo/geometry/cuda/api.h"

#include <cuda/memory_pool>

#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace cugeo::geometry::cuda::test {

class HostAllocator {
public:
    HostAllocator() : pool_{::cuda::device_ref{0}} {}
    // Throws ::cuda::cuda_error when the device cannot hold `reserve` bytes.
    explicit HostAllocator(uint64_t reserve)
        : pool_{::cuda::device_ref{0}, ::cuda::memory_pool_properties{size_t(reserve)}},
          reports_(true) {}

    cugeo_geometry_cuda_device_allocator callbacks() {
        cugeo_geometry_cuda_device_allocator value = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_allocator);
        value.user_data = this;
        value.allocate = allocate;
        value.deallocate = deallocate;
        value.release = release;
        if (reports_) value.available = available;
        return value;
    }
    CUmemoryPool pool() const { return reinterpret_cast<CUmemoryPool>(pool_.get()); }
    uint64_t pool_used() const {
        return pool_.attribute(::cuda::memory_pool_attributes::used_mem_current);
    }

    std::atomic<uint64_t> budget{UINT64_MAX};
    // Requests of at least this many bytes are refused, whatever the budget.
    std::atomic<uint64_t> refuse_from{UINT64_MAX};
    // The request at this position of requested() is refused, whatever the
    // budget.
    std::atomic<uint64_t> refuse_request{UINT64_MAX};
    // Runs on the allocating thread before each refusal, for example to leave
    // a CUDA error pending as a pool that ran out of device memory does. Set
    // it while no request is in flight.
    std::function<void()> before_refusal;
    // The status a request past the budget gets.
    std::atomic<cugeo_geometry_cuda_status> refusal{CUGEO_GEOMETRY_CUDA_CAPACITY};
    std::atomic<uint64_t> live{0}, peak{0}, largest{0}, allocations{0}, refusals{0};
    std::atomic<int> releases{0};

    uint64_t outstanding() {
        std::lock_guard<std::mutex> lock(mutex_);
        return sizes_.size();
    }
    // The bytes of every request so far, refused ones included, in order.
    std::vector<uint64_t> requested() {
        std::lock_guard<std::mutex> lock(mutex_);
        return requested_;
    }

private:
    static uint64_t granules(uint64_t bytes) { return (bytes + 255) / 256 * 256; }
    [[noreturn]] static void fail(char const* message) {
        std::fprintf(stderr, "FAIL: host allocator: %s\n", message);
        std::abort();
    }

    // Adds `charged` (nonzero) to live unless the total would pass the budget,
    // in one compare-and-swap; returns the new total, or 0 when refused.
    uint64_t charge(uint64_t charged) {
        auto const limit = budget.load();
        auto held = live.load();
        do {
            if (charged > limit || held > limit - charged) return 0;
        } while (!live.compare_exchange_weak(held, held + charged));
        return held + charged;
    }

    static cugeo_geometry_cuda_status allocate(void* state, uint64_t bytes, uint64_t alignment,
                                 CUstream stream, void** out) {
        auto& self = *static_cast<HostAllocator*>(state);
        if (!out || !bytes || alignment < 256 || (alignment & (alignment - 1))) fail("bad request");
        auto const charged = granules(bytes);
        uint64_t position = 0;
        {
            std::lock_guard<std::mutex> lock(self.mutex_);
            position = self.requested_.size();
            self.requested_.push_back(bytes);
        }
        uint64_t now = 0;
        if (position == self.refuse_request.load() || bytes >= self.refuse_from.load() ||
            !(now = self.charge(charged))) {
            if (self.before_refusal) self.before_refusal();
            ++self.refusals;
            return self.refusal.load();
        }
        void* pointer = nullptr;
        try {
            pointer = self.pool_.allocate(::cuda::stream_ref{stream}, bytes, alignment);
        } catch (...) {
            self.live -= charged;
            ++self.refusals;
            return CUGEO_GEOMETRY_CUDA_CAPACITY;
        }
        if (reinterpret_cast<uintptr_t>(pointer) % alignment) fail("misaligned allocation");
        {
            std::lock_guard<std::mutex> lock(self.mutex_);
            self.sizes_.emplace(pointer, bytes);
        }
        auto seen = self.peak.load();
        while (now > seen && !self.peak.compare_exchange_weak(seen, now)) {}
        seen = self.largest.load();
        while (charged > seen && !self.largest.compare_exchange_weak(seen, charged)) {}
        ++self.allocations;
        *out = pointer;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }

    static void deallocate(void* state, void* pointer, uint64_t bytes, uint64_t alignment,
                           CUstream stream) {
        auto& self = *static_cast<HostAllocator*>(state);
        {
            std::lock_guard<std::mutex> lock(self.mutex_);
            auto const found = self.sizes_.find(pointer);
            if (found == self.sizes_.end() || found->second != bytes) fail("foreign deallocation");
            self.sizes_.erase(found);
        }
        self.pool_.deallocate(::cuda::stream_ref{stream}, pointer, bytes, alignment);
        self.live -= granules(bytes);
    }

    static void release(void* state) { ++static_cast<HostAllocator*>(state)->releases; }

    static uint64_t available(void* state) {
        auto& self = *static_cast<HostAllocator*>(state);
        const uint64_t reserved =
            self.pool_.attribute(::cuda::memory_pool_attributes::reserved_mem_current);
        const uint64_t used = self.pool_.attribute(::cuda::memory_pool_attributes::used_mem_current);
        const uint64_t budget = self.budget.load(), live = self.live.load();
        return std::min(reserved > used ? reserved - used : 0,
                        budget > live ? budget - live : 0);
    }

    ::cuda::device_memory_pool pool_;
    bool reports_ = false;
    std::mutex mutex_;
    std::unordered_map<void*, uint64_t> sizes_;
    std::vector<uint64_t> requested_;
};

}  // namespace cugeo::geometry::cuda::test
