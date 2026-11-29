// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device_free_memory.hpp"

#include <cuda_runtime_api.h>

#include <atomic>
#include <memory>
#include <new>

namespace cugeo_geometry_cuda::runtime {
namespace {

// Per device ordinal: CU_DEVICE_ATTRIBUTE_INTEGRATED (0 unread, otherwise the
// attribute plus one) and the residency of the latest driver reading (0 before
// the first). Sized by the driver's device count when first used.
struct DeviceCache {
    int devices=0;
    std::unique_ptr<std::atomic<int>[]> integrated;
    std::unique_ptr<std::atomic<std::uint64_t>[]> residency;
};

const DeviceCache& device_cache() noexcept {
    static const DeviceCache cache=[] {
        DeviceCache value;
        int devices=0;
        if (cuDeviceGetCount(&devices)==CUDA_SUCCESS && devices>0) {
            const auto count=static_cast<std::size_t>(devices);
            value.integrated.reset(new (std::nothrow) std::atomic<int>[count]());
            value.residency.reset(new (std::nothrow) std::atomic<std::uint64_t>[count]());
            if (value.integrated && value.residency) value.devices=devices;
        }
        return value;
    }();
    return cache;
}

// Whether the calling thread has a current CUDA context.
bool context_current() {
    CUcontext current=nullptr;
    return cuCtxGetCurrent(&current)==CUDA_SUCCESS && current!=nullptr;
}

// The current context's device, or without one the CUDA runtime's current
// device, the one cudaMemGetInfo reads.
CUresult current_device(CUdevice* device) {
    if (context_current()) return cuCtxGetDevice(device);
    int ordinal=0;
    if (cudaGetDevice(&ordinal)!=cudaSuccess) return CUDA_ERROR_INVALID_DEVICE;
    return cuDeviceGet(device,ordinal);
}

CUresult current_integrated(int* value) {
    CUdevice device=0;
    if (const auto status=current_device(&device); status!=CUDA_SUCCESS) return status;
    const auto& cache=device_cache();
    std::atomic<int>* word=device>=0 && device<cache.devices ? &cache.integrated[device] : nullptr;
    if (word) {
        if (const auto known=word->load(std::memory_order_relaxed); known!=0) {
            *value=known-1;
            return CUDA_SUCCESS;
        }
    }
    const auto status=cuDeviceGetAttribute(value,CU_DEVICE_ATTRIBUTE_INTEGRATED,device);
    if (status==CUDA_SUCCESS && word) word->store(*value+1,std::memory_order_relaxed);
    return status;
}

CUresult mem_get_info(std::size_t* free_bytes,std::size_t* total_bytes) {
    if (context_current()) return cuMemGetInfo(free_bytes,total_bytes);
    // cudaMemGetInfo reads the runtime's current device through its primary
    // context, initializing the driver and that context as needed.
    const auto status=cudaMemGetInfo(free_bytes,total_bytes);
    return status==cudaSuccess                 ? CUDA_SUCCESS
           : status==cudaErrorMemoryAllocation ? CUDA_ERROR_OUT_OF_MEMORY
                                               : CUDA_ERROR_UNKNOWN;
}

// mem_get_info, keeping the reading's residency as its device's latest.
CUresult driver_mem_get_info(std::size_t* free_bytes,std::size_t* total_bytes) {
    if (const auto status=mem_get_info(free_bytes,total_bytes); status!=CUDA_SUCCESS) return status;
    CUdevice device=0;
    const auto& cache=device_cache();
    if (current_device(&device)==CUDA_SUCCESS && device>=0 && device<cache.devices)
        cache.residency[device].store(*total_bytes-*free_bytes,std::memory_order_relaxed);
    return CUDA_SUCCESS;
}

}  // namespace

const FreeMemorySources& real_free_memory_sources() noexcept {
    static const FreeMemorySources sources{driver_mem_get_info,current_integrated,read_host_meminfo};
    return sources;
}

std::uint64_t latest_residency(int device) noexcept {
    const auto& cache=device_cache();
    return device>=0 && device<cache.devices ? cache.residency[device].load(std::memory_order_relaxed) : 0;
}

CUresult read_driver_memory(DriverMemory& reading,const FreeMemorySources& sources) noexcept {
    std::size_t driver_free=0,driver_total=0;
    if (const auto status=sources.mem_get_info(&driver_free,&driver_total); status!=CUDA_SUCCESS) return status;
    reading.driver_free=driver_free;
    reading.driver_total=driver_total;
    return CUDA_SUCCESS;
}

bool integrated_device(const FreeMemorySources& sources) noexcept {
    int attribute=0;
    return sources.integrated(&attribute)==CUDA_SUCCESS && attribute!=0;
}

FreeMemory allocatable_memory(const DriverMemory& driver,std::uint64_t page_locked,
                              const FreeMemorySources& sources) noexcept {
    FreeMemory reading;
    static_cast<DriverMemory&>(reading)=driver;
    reading.integrated=integrated_device(sources);
    reading.allocatable=reading.integrated
                            ? integrated_free_bytes(driver.driver_free,sources.host_meminfo(),page_locked)
                            : driver.driver_free;
    return reading;
}

CUresult read_free_memory(FreeMemory& reading,const FreeMemorySources& sources) noexcept {
    DriverMemory driver;
    if (const auto status=read_driver_memory(driver,sources); status!=CUDA_SUCCESS) return status;
    reading=allocatable_memory(driver,0,sources);
    return CUDA_SUCCESS;
}

}  // namespace cugeo_geometry_cuda::runtime
