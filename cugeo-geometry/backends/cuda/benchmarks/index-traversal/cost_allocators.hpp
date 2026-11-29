// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the allocator configurations of the cost rows' measurement context,
// named by the run key `allocators`.
//   none: the context installs no allocator; the provider maps its own device
//   memory and pins its own host staging.
//   pooled-device: one PooledDevice per context, installed as its device
//   allocator, and no pinned allocator.
// PooledDevice is a private memory pool on one device with the properties
// cugeo-geometry-cudf's per-device pool is created with (backends/cudf/src/
// device_memory_pool.cpp): device-located, CU_MEM_ALLOCATION_TYPE_PINNED, no
// export handle type, maximum size the device's total memory, release
// threshold unbounded. A nonzero maximum given to the constructor replaces
// the device's total; the driver may round it up, and pool()'s
// CU_MEMPOOL_ATTR_MAX_POOL_SIZE reports the bound it applies. allocate is
// cuMemAllocFromPoolAsync on the provider's stream
// (CUDA_ERROR_OUT_OF_MEMORY is CUGEO_GEOMETRY_CUDA_CAPACITY, any other failure
// CUGEO_GEOMETRY_CUDA_DEVICE_ERROR), deallocate cuMemFreeAsync on the allocation's stream,
// and available the pool's unlent reserve (reserved_mem_current -
// used_mem_current, 0 when unreadable). release_reserve synchronizes the
// device's primary context and trims the pool to its live allocations, as
// cugeo-geometry-cudf's default reserve policy does at the end of each execution.
// The destructor does the same, then destroys the pool: it runs after every
// context using the callbacks is released, so no reserve outlives them. A
// failed free or teardown call aborts the process with a FAIL line: the
// callback and destructor cannot report it. The callbacks may run on any
// thread: allocate and deallocate make the primary context current for their
// driver calls, and available reads only the pool's attributes, which needs no
// current context.
// Does not own: the measurement context (cost_cursor.hpp).

#include "cugeo/geometry/cuda/api.h"

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace cost_allocators {

class PooledDevice {
public:
    // Throws std::runtime_error when the driver cannot create the pool.
    explicit PooledDevice(int ordinal = 0, uint64_t maximum = 0) {
        require(cuInit(0), "cuInit");
        require(cuDeviceGet(&device_, ordinal), "cuDeviceGet");
        require(cuDevicePrimaryCtxRetain(&primary_, device_), "cuDevicePrimaryCtxRetain");
        size_t total = 0;
        CUmemPoolProps props{};
        props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
        props.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
        props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        props.location.id = ordinal;
        cuuint64_t threshold = UINT64_MAX;
        const auto created = [&] {
            CUresult r = cuDeviceTotalMem(&total, device_);
            if (r != CUDA_SUCCESS) return r;
            props.maxSize = maximum ? maximum : total;
            if ((r = cuMemPoolCreate(&pool_, &props)) != CUDA_SUCCESS) return r;
            return cuMemPoolSetAttribute(pool_, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold);
        }();
        if (created != CUDA_SUCCESS) {
            if (pool_) cuMemPoolDestroy(pool_);
            cuDevicePrimaryCtxRelease(device_);
            require(created, "creating the pool");
        }
        callbacks_ = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_allocator);
        callbacks_.user_data = this;
        callbacks_.allocate = allocate;
        callbacks_.deallocate = deallocate;
        callbacks_.available = available;
    }
    ~PooledDevice() {
        release_reserve();
        if (cuMemPoolDestroy(pool_) != CUDA_SUCCESS) abort_with("cuMemPoolDestroy failed");
        cuDevicePrimaryCtxRelease(device_);
    }
    PooledDevice(const PooledDevice&) = delete;
    PooledDevice& operator=(const PooledDevice&) = delete;

    const cugeo_geometry_cuda_device_allocator* callbacks() const { return &callbacks_; }
    CUmemoryPool pool() const { return pool_; }

    // The pool's reserved_mem_current and used_mem_current; throws
    // std::runtime_error when the driver cannot read either.
    cuuint64_t reserved() const { return attribute(CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT); }
    cuuint64_t used() const { return attribute(CU_MEMPOOL_ATTR_USED_MEM_CURRENT); }

    void release_reserve() const {
        const Current current(primary_);
        if (!current.pushed || cuCtxSynchronize() != CUDA_SUCCESS ||
            cuMemPoolTrimTo(pool_, 0) != CUDA_SUCCESS)
            abort_with("releasing the pool's reserve failed");
    }

private:
    struct Current {
        explicit Current(CUcontext c) : pushed(cuCtxPushCurrent(c) == CUDA_SUCCESS) {}
        ~Current() {
            CUcontext popped = nullptr;
            if (pushed) cuCtxPopCurrent(&popped);
        }
        bool pushed;
    };

    cuuint64_t attribute(CUmemPool_attribute which) const {
        cuuint64_t value = 0;
        require(cuMemPoolGetAttribute(pool_, which, &value), "reading a pool attribute");
        return value;
    }
    static void require(CUresult result, const char* what) {
        if (result != CUDA_SUCCESS)
            throw std::runtime_error(std::string("pooled-device allocator: ") + what + " failed");
    }
    [[noreturn]] static void abort_with(const char* message) {
        std::fprintf(stderr, "FAIL: pooled-device allocator: %s\n", message);
        std::abort();
    }

    static cugeo_geometry_cuda_status allocate(void* self, uint64_t bytes, uint64_t alignment, CUstream stream,
                                 void** out) {
        auto& p = *static_cast<PooledDevice*>(self);
        const Current current(p.primary_);
        if (!current.pushed) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        CUdeviceptr pointer = 0;
        const CUresult result = cuMemAllocFromPoolAsync(&pointer, bytes, p.pool_, stream);
        if (result == CUDA_ERROR_OUT_OF_MEMORY) return CUGEO_GEOMETRY_CUDA_CAPACITY;
        if (result != CUDA_SUCCESS) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        if (alignment == 0 || pointer % alignment) {
            cuMemFreeAsync(pointer, stream);
            return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        }
        *out = reinterpret_cast<void*>(pointer);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }

    static void deallocate(void* self, void* pointer, uint64_t, uint64_t, CUstream stream) {
        const Current current(static_cast<PooledDevice*>(self)->primary_);
        if (!current.pushed ||
            cuMemFreeAsync(reinterpret_cast<CUdeviceptr>(pointer), stream) != CUDA_SUCCESS)
            abort_with("cuMemFreeAsync failed");
    }

    static uint64_t available(void* self) {
        auto& p = *static_cast<PooledDevice*>(self);
        cuuint64_t reserved = 0, used = 0;
        if (cuMemPoolGetAttribute(p.pool_, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &reserved) !=
                CUDA_SUCCESS ||
            cuMemPoolGetAttribute(p.pool_, CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &used) != CUDA_SUCCESS)
            return 0;
        return reserved > used ? reserved - used : 0;
    }

    CUdevice device_ = 0;
    CUcontext primary_ = nullptr;
    CUmemoryPool pool_ = nullptr;
    cugeo_geometry_cuda_device_allocator callbacks_{};
};

}  // namespace cost_allocators
