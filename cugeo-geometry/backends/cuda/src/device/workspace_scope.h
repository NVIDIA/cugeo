// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: stage-scoped allocations and scoped Workspace delegation shared by
// the geometry engine passes and operations.
// Does not own: the Workspace contract (segments/workspace.h), scans
// (segments/primitives.cuh) or any pass.

#include "region_union.h"

#include <stdint.h>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <vector>

namespace cugeo_geometry_cuda::region_union {
namespace detail {

// Tracking grows geometrically, before device allocation, so bookkeeping
// failure cannot orphan device storage. max_size bounds the doubling.
inline void reserve_pointer_slot(std::vector<void*>& pointers) {
    if (pointers.size() < pointers.capacity()) return;
    const auto maximum = pointers.max_size();
    if (pointers.size() == maximum) throw std::length_error("workspace allocation tracking exhausted");
    const auto capacity = pointers.capacity();
    const auto next = capacity > maximum - capacity ? maximum : capacity ? 2 * capacity : 1;
    pointers.reserve(next);
}

}  // namespace detail

// Delegates allocations, stream-ordered releases, synchronous downloads and
// errors to a borrowed Workspace. Remaining allocations are released on scope
// exit, including partial helper construction on exception. Unknown/repeated
// releases are ignored. The stream is borrowed; launch/primitive totals are
// added to the underlying workspace on destruction.
class ScopeWorkspace final : public Workspace {
  public:
    explicit ScopeWorkspace(Workspace& ws) : ws_(ws) { stream = ws.stream; }
    ScopeWorkspace(const ScopeWorkspace&) = delete;
    ScopeWorkspace& operator=(const ScopeWorkspace&) = delete;
    ~ScopeWorkspace() {
        for (void* p : held_) ws_.release(p);
        ws_.launches += launches;
        ws_.primitive_calls += primitive_calls;
    }
    void* allocate(uint64_t bytes) override {
        detail::reserve_pointer_slot(held_);
        void* p = ws_.allocate(bytes);
        held_.push_back(p);
        return p;
    }
    void release(void* p) override {
        const auto found = std::find(held_.begin(), held_.end(), p);
        if (found == held_.end()) return;
        held_.erase(found);
        ws_.release(p);
    }
    void download(void* h, const void* d, uint64_t bytes) override { ws_.download(h, d, bytes); }
    [[noreturn]] void fail(cudaError_t s, const char* message) override {
        ws_.fail(s, message);
        std::terminate();
    }
    void drain() override { ws_.drain(); }
    bool exhausted(const std::exception& failure) const override {
        return ws_.exhausted(failure);
    }
  private:
    Workspace& ws_;
    std::vector<void*> held_;
};

// Allocations of one stage of a run, released together when the scope ends
// (a run's peak memory is the largest set of stages alive at once, not the
// sum of every stage).
class Scope {
  public:
    explicit Scope(Workspace& workspace) : workspace_(workspace) {}
    ~Scope() {
        for (auto it = pointers_.rbegin(); it != pointers_.rend(); ++it) workspace_.release(*it);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    template <class T>
    T* get(uint64_t count) {
        detail::reserve_pointer_slot(pointers_);
        void* p = workspace_.allocate((count ? count : 1) * sizeof(T));
        pointers_.push_back(p);
        return static_cast<T*>(p);
    }
    Workspace& workspace() const { return workspace_; }

  private:
    Workspace& workspace_;
    std::vector<void*> pointers_;
};

}  // namespace cugeo_geometry_cuda::region_union
