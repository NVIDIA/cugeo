// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

namespace preparation_test {
inline uint64_t memory_cap_with_headroom(uint64_t headroom) {
    using MemInfo=int(*)(std::size_t*,std::size_t*);
    const auto query=reinterpret_cast<MemInfo>(dlsym(RTLD_DEFAULT,"cudaMemGetInfo"));
    std::size_t free=0,total=0;
    if(!query || query(&free,&total))throw std::runtime_error("could not query CUDA memory for test admission");
    if(headroom>free)throw std::runtime_error("insufficient free CUDA memory for test headroom");
    // A legacy memory cap bounds only the operation's own allocations, so the
    // headroom itself is the cap; device-wide residency is not added.
    return headroom;
}
struct BudgetStats {uint64_t allowance,windows,launch_releases,scope_releases,live,peak,errors;};
using Begin=int(*)();using End=void(*)();using Read=void(*)(BudgetStats*);
inline Begin begin_budget(){return reinterpret_cast<Begin>(dlsym(RTLD_DEFAULT,"preparation_sanitizer_budget_begin"));}
inline End end_budget(){return reinterpret_cast<End>(dlsym(RTLD_DEFAULT,"preparation_sanitizer_budget_end"));}
inline Read read_budget(){return reinterpret_cast<Read>(dlsym(RTLD_DEFAULT,"preparation_sanitizer_budget_stats"));}
struct SanitizerBudget {
    End end=nullptr;
    SanitizerBudget() {
        const auto begin=begin_budget();end=end_budget();const auto read=read_budget();
        if(bool(begin)!=bool(end) || bool(begin)!=bool(read))throw std::runtime_error("incomplete sanitizer budget fixture");
        if(begin && begin())throw std::runtime_error("sanitizer budget reservation failed");
    }
    void finish(){if(end){end();end=nullptr;}}
    ~SanitizerBudget(){finish();}
    SanitizerBudget(const SanitizerBudget&)=delete;
};
inline std::string budget_json() {
    BudgetStats s{};if(auto read=read_budget())read(&s);
    if(s.live || s.errors || s.windows!=s.launch_releases+s.scope_releases)
        throw std::runtime_error("sanitizer budget leaked or failed");
    return "{\"allowance\":"+std::to_string(s.allowance)+",\"windows\":"+std::to_string(s.windows)
        +",\"launch_releases\":"+std::to_string(s.launch_releases)+",\"scope_releases\":"+std::to_string(s.scope_releases)
        +",\"live\":"+std::to_string(s.live)+",\"peak\":"+std::to_string(s.peak)+",\"errors\":"+std::to_string(s.errors)+"}";
}
}
