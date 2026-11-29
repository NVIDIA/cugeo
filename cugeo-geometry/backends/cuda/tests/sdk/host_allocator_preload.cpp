// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Preloaded (LD_PRELOAD) into an unmodified SDK test so that every context it
// creates without a device allocator allocates through a test host allocator
// (host_allocator.hpp) instead: cugeo_geometry_cuda_context_create is interposed to attach
// one. The test's own oracle checks then hold with the allocator.
//
// Owns: the attachment and its exit checks. A process that loaded the SDK must
// have attached at least one context; a process without the SDK, such as a
// launcher or shell the preload also reaches, is not checked. At exit every
// allocation must be freed, release must have been called once per attached
// context, at least one allocation must have gone through the allocator, and
// the provider must not have created any VMM allocation (cuMemCreate is
// interposed and counted). Does not own: what the test checks.
#include "host_allocator.hpp"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <dlfcn.h>

#include <atomic>
#include <cstring>
#include <cstdio>
#include <cstdlib>

namespace {

std::atomic<uint64_t> attached{0}, vmm_creates{0};

cugeo::geometry::cuda::test::HostAllocator& allocator() {
    static auto* const value = new cugeo::geometry::cuda::test::HostAllocator;
    return *value;
}

__attribute__((destructor)) void finish() {
    if (!attached.load()) {
        if (dlsym(RTLD_NEXT, "cugeo_geometry_cuda_context_create")) {
            std::fprintf(stderr, "FAIL: host allocator attached no context\n");
            std::_Exit(1);
        }
        return;
    }
    auto& a = allocator();
    std::fprintf(stderr,
                 "host allocator: contexts %llu, releases %d, allocations %llu, refusals %llu, "
                 "peak %llu, live %llu, VMM creates %llu\n",
                 static_cast<unsigned long long>(attached.load()), a.releases.load(),
                 static_cast<unsigned long long>(a.allocations.load()),
                 static_cast<unsigned long long>(a.refusals.load()),
                 static_cast<unsigned long long>(a.peak.load()),
                 static_cast<unsigned long long>(a.live.load()),
                 static_cast<unsigned long long>(vmm_creates.load()));
    if (a.live.load() || a.outstanding() || a.allocations.load() == 0 || vmm_creates.load() ||
        static_cast<uint64_t>(a.releases.load()) != attached.load()) {
        std::fprintf(stderr, "FAIL: host allocator exit checks\n");
        std::_Exit(1);
    }
}

}  // namespace

extern "C" CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size,
                                CUmemAllocationProp const* properties,
                                unsigned long long flags) {
    using Create = CUresult (*)(CUmemGenericAllocationHandle*, size_t,
                                CUmemAllocationProp const*, unsigned long long);
    static auto const next = cugeo::geometry::cuda::test_support::next_symbol<Create>("cuMemCreate");
    ++vmm_creates;
    return next(handle, size, properties, flags);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_context_create(char const* expected, cugeo_geometry_cuda_context_options const* options,
                                             cugeo_geometry_cuda_context** out, cugeo_geometry_cuda_diagnostic* diagnostic) {
    using Create = cugeo_geometry_cuda_status (*)(char const*, cugeo_geometry_cuda_context_options const*, cugeo_geometry_cuda_context**,
                                    cugeo_geometry_cuda_diagnostic*);
    static auto const next = cugeo::geometry::cuda::test_support::next_symbol<Create>("cugeo_geometry_cuda_context_create");
    auto const* contract = cugeo_geometry_cuda_contract_digest();
    if (!expected || std::strcmp(expected,CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST)!=0 ||
        !contract || std::strcmp(contract,CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST)!=0) {
        if (out) *out=nullptr;
        return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
    }
    if (!options || options->struct_size < sizeof(*options) || options->device_allocator)
        return next(expected, options, out, diagnostic);
    static auto const callbacks = allocator().callbacks();
    auto copy = *options;
    copy.device_allocator = &callbacks;
    auto const status = next(expected, &copy, out, diagnostic);
    if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) ++attached;
    return status;
}
