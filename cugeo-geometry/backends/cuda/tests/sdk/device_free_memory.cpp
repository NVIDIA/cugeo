// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_device_free_memory_get on device 0 (cuda_interop/common.h): without
// a current context it reads the runtime's current device, device 0, as
// cudaMemGetInfo does; the reading follows the queried
// CU_DEVICE_ATTRIBUTE_INTEGRATED, a discrete device's allocatable figure is
// its driver free figure, the attribute is read once per device, and a bad
// record fails by status. cugeo_geometry_cuda_host_memory_get reports the host's total
// memory as sysinfo does. The injected-source cases are
// device_free_memory_sources.cpp.
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cuda.h>
#include <sys/sysinfo.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {

std::atomic<unsigned> sdk_attribute_reads{0};

unsigned checks=0;
void ensure(bool condition,const char* what) {
    ++checks;
    if (!condition) throw std::runtime_error(what);
}
void driver(CUresult status,const char* what) {
    if (status!=CUDA_SUCCESS) throw std::runtime_error(what);
}

cugeo_geometry_cuda_status get(cugeo_geometry_cuda_device_free_memory& memory) {
    memory=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_free_memory);
    cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto status=cugeo_geometry_cuda_device_free_memory_get(&memory,&diagnostic);
    ensure(diagnostic.status==status,"diagnostic carries the status");
    return status;
}

}  // namespace

// Counts the SDK's reads of the integrated attribute.
extern "C" CUresult cuDeviceGetAttribute(int* value,CUdevice_attribute attribute,CUdevice device) {
    static const auto real=cugeo::geometry::cuda::test_support::driver_symbol<CUresult(*)(int*,CUdevice_attribute,CUdevice)>(
        "cuDeviceGetAttribute");
    if (attribute==CU_DEVICE_ATTRIBUTE_INTEGRATED &&
        cugeo::geometry::cuda::test_support::called_from_sdk(__builtin_return_address(0))) {
        ++sdk_attribute_reads;
    }
    return real(value,attribute,device);
}

int main() {
    try {
        const auto* contract=cugeo_geometry_cuda_contract_digest();
        ensure(contract && std::strcmp(contract,CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST)==0,
               "cugeo-geometry-cuda public contract mismatch");
        driver(cuInit(0),"cuInit");
        CUdevice device=0;
        driver(cuDeviceGet(&device,0),"cuDeviceGet");
        int attribute=-1;
        driver(cuDeviceGetAttribute(&attribute,CU_DEVICE_ATTRIBUTE_INTEGRATED,device),"integrated attribute");
        const unsigned before=sdk_attribute_reads.load();
        CUcontext previous=nullptr;
        driver(cuCtxGetCurrent(&previous),"cuCtxGetCurrent");
        ensure(previous==nullptr,"the test starts without a current context");
        cugeo_geometry_cuda_device_free_memory memory;
        ensure(get(memory)==CUGEO_GEOMETRY_CUDA_SUCCESS,"no current context: the reading succeeds");
        const auto contextless=memory;

        CUcontext primary=nullptr;
        driver(cuDevicePrimaryCtxRetain(&primary,device),"cuDevicePrimaryCtxRetain");
        driver(cuCtxSetCurrent(primary),"cuCtxSetCurrent");
        std::size_t driver_free=0,driver_total=0;
        driver(cuMemGetInfo(&driver_free,&driver_total),"cuMemGetInfo");
        ensure(contextless.integrated==(attribute!=0 ? 1u : 0u) && contextless.driver_total_bytes==driver_total,
               "no current context: device 0's reading");
        ensure(get(memory)==CUGEO_GEOMETRY_CUDA_SUCCESS,"reading succeeds");
        std::printf("device 0: CU_DEVICE_ATTRIBUTE_INTEGRATED %d; reading: integrated %u, driver free %llu of %llu, "
                    "allocatable %llu\n",
                    attribute,memory.integrated,static_cast<unsigned long long>(memory.driver_free_bytes),
                    static_cast<unsigned long long>(memory.driver_total_bytes),
                    static_cast<unsigned long long>(memory.allocatable_bytes));
        ensure(memory.integrated==(attribute!=0 ? 1u : 0u),"integrated is the queried attribute");
        ensure(memory.driver_total_bytes==driver_total,"driver total is the driver's");
        ensure(memory.driver_free_bytes<=memory.driver_total_bytes,"driver free within total");
        if (attribute==0) {
            ensure(memory.allocatable_bytes==memory.driver_free_bytes,"discrete: allocatable is driver free");
        } else {
            ensure(memory.allocatable_bytes>=memory.driver_free_bytes,"integrated: at least driver free");
        }
        ensure(get(memory)==CUGEO_GEOMETRY_CUDA_SUCCESS,"third reading succeeds");
        // The first reading of the process reads the attribute; the others reuse it.
        ensure(sdk_attribute_reads.load()-before==1,"the attribute is read once per device");

        cugeo_geometry_cuda_device_free_memory short_record=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_free_memory);
        short_record.struct_size=8;
        ensure(cugeo_geometry_cuda_device_free_memory_get(&short_record,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"short record");
        cugeo_geometry_cuda_device_free_memory other_version=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_free_memory);
        other_version.struct_size=sizeof(other_version)-1;
        ensure(cugeo_geometry_cuda_device_free_memory_get(&other_version,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"record below current size");
        ensure(cugeo_geometry_cuda_device_free_memory_get(nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing record");

        cugeo_geometry_cuda_host_memory host=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_host_memory);
        cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        ensure(cugeo_geometry_cuda_host_memory_get(&host,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS,"host memory reading succeeds");
        struct sysinfo system{};
        ensure(sysinfo(&system)==0,"sysinfo");
        ensure(host.total_bytes==std::uint64_t{system.totalram}*system.mem_unit,"host total is the kernel's");
        ensure(host.available_bytes>0 && host.available_bytes<=host.total_bytes,"host available within total");
        cugeo_geometry_cuda_host_memory short_host=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_host_memory);
        short_host.struct_size=8;
        ensure(cugeo_geometry_cuda_host_memory_get(&short_host,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"short host record");
        ensure(cugeo_geometry_cuda_host_memory_get(nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing host record");

        driver(cuCtxSetCurrent(nullptr),"cuCtxSetCurrent");
        driver(cuDevicePrimaryCtxRelease(device),"cuDevicePrimaryCtxRelease");
    } catch (const std::exception& error) {
        std::fprintf(stderr,"FAIL after %u checks: %s\n",checks,error.what());
        return 1;
    }
    std::printf("device free memory: %u checks\n",checks);
    return 0;
}
