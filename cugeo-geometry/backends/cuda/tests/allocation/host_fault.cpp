// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"
#include <atomic>
#include <cstdlib>
std::atomic<bool> allocation_fail_descriptor{false};
std::atomic<bool> allocation_fail_runtime_buffer{false};
static_assert(sizeof(cugeo_geometry_cuda::cuda_cpp::LivePage)!=sizeof(sx::DeviceArena));
// Package-only descriptor and runtime-buffer allocation failures, with no SDK
// hook or export. The runtime buffer is one sx::DeviceArena.
void* operator new(std::size_t n) {
    if(n==sizeof(cugeo_geometry_cuda::cuda_cpp::LivePage) && allocation_fail_descriptor.exchange(false))throw std::bad_alloc();
    if(n==sizeof(sx::DeviceArena) && allocation_fail_runtime_buffer.exchange(false))throw std::bad_alloc();
    if(auto* p=std::malloc(n ? n : 1))return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept {std::free(p);}
void operator delete(void* p,std::size_t) noexcept {std::free(p);}
