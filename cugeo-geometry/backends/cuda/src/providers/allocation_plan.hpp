// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Inside cugeo_geometry_cuda::cuda_cpp, after Context. This records reservations as they
// happen, before dependent launches; it is not a peak observer over the
// driver's free-memory query.
struct AllocationPlan {
    Context* owner;
    cugeo_geometry_cuda_stats* stats;
    uint64_t initial_owned;
    AllocationPlan* previous;
    AllocationPlan(Context* c,cugeo_geometry_cuda_stats* out):owner(c),stats(out),initial_owned(c->owned),previous(c->allocation_plan) {
        c->allocation_plan=this; reserve();
    }
    ~AllocationPlan() { owner->allocation_plan=previous; }
    void check(uint64_t future_owned) const {
        const uint64_t added=future_owned>initial_owned ? future_owned-initial_owned : 0;
        require(added<=UINT64_MAX-stats->runtime_baseline,CUGEO_GEOMETRY_CUDA_CAPACITY,"planned residency addition overflow");
    }
    void reserve() noexcept {
        const uint64_t added=owner->owned>initial_owned ? owner->owned-initial_owned : 0;
        // allocation_preflight checked this sum before any physical allocation
        // or list publication. The successful commit path cannot throw.
        stats->planned_peak=std::max(stats->planned_peak,stats->runtime_baseline+added);
    }
    AllocationPlan(const AllocationPlan&)=delete;
    AllocationPlan& operator=(const AllocationPlan&)=delete;
};
inline void Context::allocation_preflight(uint64_t bytes) const {
    const auto future=add(owned,bytes);
    for(auto* p=allocation_plan;p;p=p->previous)p->check(future);
}
inline void Context::allocation_committed(uint64_t bytes) noexcept {
    owned+=bytes; owned_peak=std::max(owned_peak,owned);
    for(auto* p=allocation_plan;p;p=p->previous)p->reserve();
    owned_changed();
}
