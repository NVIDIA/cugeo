// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Scope tracking through the Workspace allocator boundary and bounded
// host allocation. workspace_tracking.cpp owns the operator new replacement.
#include "region_union_harness.hpp"
#include "src/device/workspace_scope.h"

#include <array>
#include <cstdlib>
#include <limits>
#include <new>

namespace workspace_tracking {
extern thread_local size_t remaining;

class HostBudget {
  public:
    explicit HostBudget(size_t bytes) : saved_(remaining) { remaining = bytes; }
    ~HostBudget() { remaining = saved_; }
    HostBudget(const HostBudget&) = delete;
    HostBudget& operator=(const HostBudget&) = delete;
  private:
    size_t saved_;
};
}  // namespace workspace_tracking

namespace workspace_tracking {
using buffer_fixture::expect;
namespace ru = cugeo_geometry_cuda::region_union;
class DeviceWorkspace : public union_harness::TestWorkspace {
  public:
    uint64_t live = 0, attempts = 0, fail_at = UINT64_MAX;
    void* allocate(uint64_t bytes) override {
        if (attempts++ == fail_at) throw std::bad_alloc();
        // The engine's bookkeeping budget excludes delegate allocator metadata.
        HostBudget allocator_metadata(std::numeric_limits<size_t>::max());
        void* p = union_harness::TestWorkspace::allocate(bytes);
        ++live;
        return p;
    }
    void release(void* p) override { union_harness::TestWorkspace::release(p); --live; }
    void download(void* h, const void* d, uint64_t bytes) override {
        buffer_fixture::checked(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, stream), "download");
        buffer_fixture::checked(cudaStreamSynchronize(stream), "download stream");
    }
};

constexpr size_t kAllocations = 2048;

// The tracker treats Workspace allocations as opaque pointers; fixed slots
// keep its host-allocation budget separate from delegated allocation.
class Slots final : public ru::Workspace {
  public:
    size_t attempts = 0, live = 0, fail_at = std::numeric_limits<size_t>::max();
    void* allocate(uint64_t) override {
        if (attempts++ == fail_at || next_ == storage_.size()) throw std::bad_alloc();
        held_[next_] = true;
        ++live;
        return &storage_[next_++];
    }
    void release(void* p) override {
        const auto at = reinterpret_cast<uintptr_t>(p);
        const auto begin = reinterpret_cast<uintptr_t>(storage_.data());
        if (at >= begin && at - begin < storage_.size() && held_[at - begin]) {
            held_[at - begin] = false;
            --live;
        }
    }
    void download(void*, const void*, uint64_t) override {}
  private:
    std::array<uint8_t, kAllocations> storage_{};
    std::array<bool, kAllocations> held_{};
    size_t next_ = 0;
};

inline void allocations(Slots& ws, bool delegated, size_t count) {
    if (delegated) {
        ru::ScopeWorkspace scope(ws);
        for (size_t i = 0; i < count; ++i) scope.allocate(1);
    } else {
        ru::Scope scope(ws);
        for (size_t i = 0; i < count; ++i) scope.get<uint8_t>(1);
    }
}

inline void run() {
    for (bool delegated : {false, true}) {
        Slots ws;
        bool failed = false;
        {
            // workspace_scope.h promises geometric growth: use a generous
            // linear byte budget, without requiring a particular capacity.
            HostBudget budget(64 * kAllocations * sizeof(void*));
            try { allocations(ws, delegated, kAllocations); }
            catch (const std::bad_alloc&) { failed = true; }
        }
        expect(!failed, "scope tracking fits a linear host-allocation budget");
        expect(ws.live == 0, "scope tracking releases every delegated allocation");
        for (size_t bytes : {size_t(0), size_t(64)}) {
            Slots partial;
            failed = false;
            {
                HostBudget budget(bytes);
                try { allocations(partial, delegated, kAllocations); }
                catch (const std::bad_alloc&) { failed = true; }
            }
            expect(failed && partial.live == 0, "host bookkeeping failure unwinds owned allocations");
            expect(bytes ? partial.attempts != 0 : partial.attempts == 0,
                   "bookkeeping precedes device allocation, including partial construction");
        }
        Slots device_failure;
        device_failure.fail_at = 17;
        failed = false;
        try { allocations(device_failure, delegated, kAllocations); }
        catch (const std::bad_alloc&) { failed = true; }
        expect(failed && device_failure.live == 0, "delegated failure unwinds partial construction");
    }
}
}  // namespace workspace_tracking
