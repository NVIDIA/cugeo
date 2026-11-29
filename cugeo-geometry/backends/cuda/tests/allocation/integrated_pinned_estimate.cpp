// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The integrated allocatable estimate against kept control-mirror blocks
// (contracts/allocation-accounting.md, the integrated estimate): on device 0,
// a context's allocatable figure (Context::device_free) with none kept and
// with N MiB kept, interleaved over three rounds. The kept blocks are pinned
// with cudaHostAlloc as a released control mirror leaves them. Swap cannot
// take them, so the figure must drop by at least N/2 MiB when they are kept
// in every round: the room that counts them as free does not grow by them.
//
// The drop shows the exclusion only where the sampled fields let the
// estimate see it: free swap, swap no smaller than the used bytes outside
// NvMapMemUsed (else swap bounds the estimate whatever is excluded), and an
// estimate above the driver's free figure (else that figure is read). These
// are read from the sampled fields, not through the code under test; when a
// round lacks one, the test exits 77, skipped, with the reason, never passing.
//
// Arguments: [N MiB, default 256] [--model-swap S]. With --model-swap the
// sources are a model of an integrated device with nvmap whose pins sit
// among the host's used bytes: 16 GiB total, 1 GiB NvMapMemUsed, 64 MiB of
// swappable host bytes plus the kept bytes, S MiB free swap and 512 MiB
// driver free, the kept blocks still pinned for real. Without it the sources
// are device 0's, and the test exits 77 on a discrete device or a kernel
// without NvMapMemUsed, where no exclusion applies.
#include "cuda_cpp_internal.hpp"

#include <cuda.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

using cugeo_geometry_cuda::cuda_cpp::Context;
using cugeo_geometry_cuda::cuda_cpp::Scope;
using cugeo_geometry_cuda::runtime::HostMeminfo;

namespace {

constexpr std::uint64_t kMib=1ull<<20;
constexpr int kSkipped=77;

void ensure(bool condition,const char* what) {
    if (!condition) throw std::runtime_error(what);
}

const Context* model_context=nullptr;
std::uint64_t model_swap=0;
CUresult model_mem_get_info(std::size_t* free_bytes,std::size_t* total_bytes) {
    *free_bytes=512*kMib; *total_bytes=16384*kMib; return CUDA_SUCCESS;
}
CUresult model_integrated(int* value) { *value=1; return CUDA_SUCCESS; }
std::optional<HostMeminfo> model_meminfo() {
    const auto kept=model_context ? model_context->mirror_free_bytes : 0;
    const auto used=1024*kMib+64*kMib+kept;
    return HostMeminfo{16384*kMib,16384*kMib-used,model_swap,1024*kMib,0};
}
const cugeo_geometry_cuda::runtime::FreeMemorySources model_sources{model_mem_get_info,model_integrated,model_meminfo};

void print_meminfo(const char* label,const HostMeminfo& m) {
    std::printf("%s meminfo MiB: MemTotal %" PRIu64 " MemAvailable %" PRIu64 " SwapFree %" PRIu64
                " NvMapMemUsed %" PRIu64 " Unevictable %" PRIu64 "\n",
                label,m.total/kMib,m.available/kMib,m.swap_free/kMib,m.nvmap_used.value_or(0)/kMib,
                m.unevictable/kMib);
}

struct Reading {
    std::uint64_t allocatable=0,driver_free=0,unexcluded=0;
    HostMeminfo meminfo{};
};

Reading read(Context& c) {
    c.forget_residency();
    Reading r;
    r.allocatable=c.device_free();
    r.driver_free=c.driver_sample.driver_free;
    const auto meminfo=c.free_memory_sources->host_meminfo();
    ensure(meminfo.has_value(),"/proc/meminfo is readable");
    r.meminfo=*meminfo;
    auto plain=r.meminfo;
    plain.unevictable=0;
    r.unexcluded=cugeo_geometry_cuda::runtime::integrated_free_bytes(r.driver_free,plain,0);
    return r;
}

void print_reading(const char* label,const Reading& r) {
    print_meminfo(label,r.meminfo);
    std::printf("%s MiB: allocatable %" PRIu64 " driver free %" PRIu64 " without page-locked exclusions %" PRIu64 "\n",
                label,r.allocatable/kMib,r.driver_free/kMib,r.unexcluded/kMib);
}

// Why the sampled fields of `r`, with `pinned` page-locked bytes (the kept
// ones and Unevictable), cannot show the exclusion; empty when they can.
std::string unobservable(const Reading& r,std::uint64_t pinned) {
    const auto& m=r.meminfo;
    const auto used=m.total>m.available ? m.total-m.available : 0;
    const auto host=used>m.nvmap_used.value_or(0) ? used-*m.nvmap_used : 0;
    char reason[256];
    if (m.swap_free==0) return "no free swap: the estimate takes no host bytes to exclude from";
    if (m.swap_free<host) {
        std::snprintf(reason,sizeof(reason),"free swap %" PRIu64 " MiB is below the %" PRIu64
                      " MiB used outside NvMapMemUsed: swap bounds the estimate",m.swap_free/kMib,host/kMib);
        return reason;
    }
    const auto excluded=m.available+(host>pinned ? host-pinned : 0);
    if (excluded<=r.driver_free) {
        std::snprintf(reason,sizeof(reason),"the driver's free %" PRIu64 " MiB is at least the estimate %" PRIu64
                      " MiB: the driver's figure is read",r.driver_free/kMib,excluded/kMib);
        return reason;
    }
    return {};
}

}  // namespace

int main(int argc,char** argv) {
    try {
        std::uint64_t kept_mib=256;
        bool model=false;
        for (int i=1; i<argc; ++i) {
            if (std::strcmp(argv[i],"--model-swap")==0 && i+1<argc) {
                model=true; model_swap=std::strtoull(argv[++i],nullptr,10)*kMib;
            } else {
                kept_mib=std::strtoull(argv[i],nullptr,10);
            }
        }
        ensure(kept_mib>0,"N MiB is positive");
        const std::uint64_t kept=kept_mib*kMib;
        cugeo_geometry_cuda::cuda_cpp::driver(cuInit(0));
        CUdevice device=0;
        cugeo_geometry_cuda::cuda_cpp::driver(cuDeviceGet(&device,0));
        int major=0,minor=0,sms=0;
        cugeo_geometry_cuda::cuda_cpp::driver(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device));
        cugeo_geometry_cuda::cuda_cpp::driver(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device));
        cugeo_geometry_cuda::cuda_cpp::driver(cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device));
        const auto& sources=model ? model_sources : cugeo_geometry_cuda::runtime::real_free_memory_sources();
        const bool integrated=cugeo_geometry_cuda::runtime::integrated_device(sources);
        const auto start=sources.host_meminfo();
        ensure(start.has_value(),"/proc/meminfo is readable");
        std::printf("device 0: sm_%d%d, %d SMs, integrated %d, NvMapMemUsed %s; kept N %" PRIu64 " MiB%s\n",major,
                    minor,sms,integrated ? 1 : 0,start->nvmap_used ? "reported" : "absent",kept_mib,
                    model ? "; modelled sources" : "");
        print_meminfo("start",*start);
        if (!integrated || !start->nvmap_used) {
            std::printf("SKIPPED: the page-locked exclusion applies only to an integrated device with NvMapMemUsed\n");
            return kSkipped;
        }

        auto c=std::make_unique<Context>();
        c->free_memory_sources=&sources;
        model_context=c.get();
        c->options.device_ordinal=0;
        c->options.owned_device_bytes=UINT64_MAX;
        c->options.host_output_bytes=kept;
        cugeo_geometry_cuda::cuda_cpp::driver(cuDevicePrimaryCtxRetain(&c->context,0));
        c->retained=true;
        {
            Scope scope(c.get());
            std::uint64_t identity=0;
            cugeo_geometry_cuda::cuda_cpp::check(cugeo_geometry_cuda_rt_runtime_identity(&identity,&c->granularity));
            cugeo_geometry_cuda::cuda_cpp::check(cugeo_geometry_cuda_rt_runtime_stream_create(&c->stream));
        }
        bool short_drop=false;
        std::string skip;
        for (int round=0; round<3; ++round) {
            const auto none=read(*c);
            {
                Scope scope(c.get());
                void* block=nullptr;
                c->reserve_host(kept,"kept blocks exceed the host budget");
                cugeo_geometry_cuda::cuda_cpp::check(cugeo_geometry_cuda_rt_runtime_host_allocate(kept,&block));
                c->keep_mirror(block,kept);
            }
            const auto held=read(*c);
            {
                Scope scope(c.get());
                c->free_mirrors(UINT64_MAX);
            }
            std::printf("round %d\n",round);
            print_reading("  none kept",none);
            print_reading("  N kept",held);
            const auto nvmap_delta=static_cast<std::int64_t>(held.meminfo.nvmap_used.value_or(0))-
                                   static_cast<std::int64_t>(none.meminfo.nvmap_used.value_or(0));
            const auto drop=static_cast<std::int64_t>(none.allocatable)-static_cast<std::int64_t>(held.allocatable);
            std::printf("  NvMapMemUsed change %" PRId64 " MiB, allocatable drop %" PRId64 " MiB\n",
                        nvmap_delta/static_cast<std::int64_t>(kMib),drop/static_cast<std::int64_t>(kMib));
            if (skip.empty()) skip=unobservable(none,none.meminfo.unevictable);
            if (skip.empty()) skip=unobservable(held,held.meminfo.unevictable+kept);
            short_drop=short_drop || drop<static_cast<std::int64_t>(kept/2);
        }
        if (!skip.empty()) {
            std::printf("SKIPPED: %s\n",skip.c_str());
            return kSkipped;
        }
        ensure(!short_drop,"the allocatable figure did not drop by the kept bytes: they were counted as swappable");
        std::printf("integrated pinned estimate: the figure dropped by at least %" PRIu64 " MiB with %" PRIu64
                    " MiB kept\n",kept_mib/2,kept_mib);
    } catch (const std::exception& error) {
        std::fprintf(stderr,"FAIL: %s\n",error.what());
        return 1;
    }
    return 0;
}
