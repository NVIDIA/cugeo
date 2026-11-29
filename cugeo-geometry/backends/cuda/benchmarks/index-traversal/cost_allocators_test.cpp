// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: cugeo_geometry_cuda_cost_allocators_test, the contract test of PooledDevice
// (cost_allocators.hpp) on device 0, one case per argument.
//   lifecycle: available must equal the pool's reserved_mem_current -
//   used_mem_current, read from the driver apart from the callback, at four
//   points: before any allocation, while 1 MiB is lent, after that allocation
//   is freed and the stream synchronized, and after release_reserve; and at
//   the freed point also on a thread with no current context. The lent and
//   freed points must also hold a reserve, so a callback that reports 0
//   cannot pass by matching an empty pool; after release_reserve the pool
//   must reserve and lend 0 bytes. The pool's maximum size must be at least
//   the device's total memory. A pool built with a 1 MiB maximum must refuse
//   an allocation of one byte more than the maximum it reports
//   CUGEO_GEOMETRY_CUDA_CAPACITY. Destroying another pool that holds a 256 MiB idle reserve
//   must raise the device's free bytes by at least half of it; the margin
//   absorbs other processes' allocations meanwhile.
//   pressure: with 60% of the device's free memory idle in the pool's
//   reserve, a cuMemAlloc of that size outside the pool must succeed, and
//   the pool must reserve 0 bytes after it. Last, an allocation of one byte
//   more than the pool's maximum size must be refused CUGEO_GEOMETRY_CUDA_CAPACITY: on an
//   integrated device the driver backs nearly all host memory before it
//   refuses. Needs the device to itself.
// stdout: one line per check; exit 0 when every check of the case passes, 1
// otherwise or on an unknown case.

#include "cost_allocators.hpp"

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

void require(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " failed");
}

cuuint64_t attribute(CUmemoryPool pool, CUmemPool_attribute which) {
    cuuint64_t value = 0;
    require(cuMemPoolGetAttribute(pool, which, &value), "reading a pool attribute");
    return value;
}

struct Checks {
    int failures = 0, compared = 0;
    void operator()(bool ok, const std::string& line) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", line.c_str());
        failures += !ok;
        ++compared;
    }
    int result(int expected) const {
        if (compared != expected) {
            std::printf("FAIL: compared %d checks, not %d\n", compared, expected);
            return 1;
        }
        return failures ? 1 : 0;
    }
};

struct Primary {
    Primary() {
        require(cuInit(0), "cuInit");
        require(cuDeviceGet(&device, 0), "cuDeviceGet");
        require(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
        require(cuCtxSetCurrent(context), "cuCtxSetCurrent");
        require(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    }
    ~Primary() {
        cuStreamDestroy(stream);
        cuDevicePrimaryCtxRelease(device);
    }
    CUdevice device = 0;
    CUcontext context = nullptr;
    CUstream stream = nullptr;
};

int lifecycle() {
    cost_allocators::PooledDevice pooled;
    const auto& a = *pooled.callbacks();
    const Primary primary;
    Checks check;
    const auto unlent = [&] {
        return attribute(pooled.pool(), CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT) -
               attribute(pooled.pool(), CU_MEMPOOL_ATTR_USED_MEM_CURRENT);
    };
    const auto point = [&](const char* name, bool reserve_expected) {
        const uint64_t reported = a.available(a.user_data);
        const uint64_t driver = unlent();
        check(reported == driver && (!reserve_expected || driver > 0),
              std::string(name) + ": available " + std::to_string(reported) +
                  ", reserved - used " + std::to_string(driver));
    };
    point("before any allocation", false);
    void* lent = nullptr;
    const uint64_t bytes = uint64_t{1} << 20;
    if (a.allocate(a.user_data, bytes, 256, primary.stream, &lent) != CUGEO_GEOMETRY_CUDA_SUCCESS || !lent)
        throw std::runtime_error("allocate refused 1 MiB");
    require(cuStreamSynchronize(primary.stream), "cuStreamSynchronize");
    point("while 1 MiB is lent", true);
    a.deallocate(a.user_data, lent, bytes, 256, primary.stream);
    require(cuStreamSynchronize(primary.stream), "cuStreamSynchronize");
    point("after a synchronized release", true);
    uint64_t elsewhere = 0;
    CUresult current = CUDA_SUCCESS;
    std::thread([&] {
        CUcontext none = nullptr;
        current = cuCtxGetCurrent(&none);
        if (current == CUDA_SUCCESS && none) current = CUDA_ERROR_INVALID_CONTEXT;
        elsewhere = a.available(a.user_data);
    }).join();
    const uint64_t here = unlent();
    check(current == CUDA_SUCCESS && elsewhere == here && here > 0,
          "available on a thread with no current context " + std::to_string(elsewhere) +
              ", reserved - used " + std::to_string(here));
    pooled.release_reserve();
    point("after release_reserve", false);
    const auto reserved = attribute(pooled.pool(), CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
    const auto used = attribute(pooled.pool(), CU_MEMPOOL_ATTR_USED_MEM_CURRENT);
    check(reserved == 0 && used == 0, "after release_reserve: reserved " +
                                          std::to_string(reserved) + ", used " +
                                          std::to_string(used) + ", both must be 0");
    size_t total = 0;
    require(cuDeviceTotalMem(&total, primary.device), "cuDeviceTotalMem");
    const auto max = attribute(pooled.pool(), CU_MEMPOOL_ATTR_MAX_POOL_SIZE);
    check(max != 0 && max >= total, "maximum pool size " + std::to_string(max) +
                                        ", device total memory " + std::to_string(total));
    {
        const cost_allocators::PooledDevice small(0, uint64_t{1} << 20);
        const auto& s = *small.callbacks();
        const auto bound = attribute(small.pool(), CU_MEMPOOL_ATTR_MAX_POOL_SIZE);
        void* over = nullptr;
        const cugeo_geometry_cuda_status refused = s.allocate(s.user_data, bound + 1, 256, primary.stream, &over);
        if (refused == CUGEO_GEOMETRY_CUDA_SUCCESS) s.deallocate(s.user_data, over, bound + 1, 256, primary.stream);
        check(refused == CUGEO_GEOMETRY_CUDA_CAPACITY,
              "an allocation of a 1 MiB pool's maximum size " + std::to_string(bound) +
                  " + 1: status " + std::to_string(refused) + ", CUGEO_GEOMETRY_CUDA_CAPACITY expected");
    }
    std::optional<cost_allocators::PooledDevice> held(std::in_place);
    const auto& h = *held->callbacks();
    const uint64_t reserve = uint64_t{256} << 20;
    void* idle = nullptr;
    if (h.allocate(h.user_data, reserve, 256, primary.stream, &idle) != CUGEO_GEOMETRY_CUDA_SUCCESS || !idle)
        throw std::runtime_error("allocate refused 256 MiB");
    h.deallocate(h.user_data, idle, reserve, 256, primary.stream);
    require(cuStreamSynchronize(primary.stream), "cuStreamSynchronize");
    size_t before = 0, after = 0, ignored = 0;
    require(cuMemGetInfo(&before, &ignored), "cuMemGetInfo");
    held.reset();
    require(cuMemGetInfo(&after, &ignored), "cuMemGetInfo");
    check(after >= before + reserve / 2,
          "destroying a pool with a 256 MiB idle reserve: device free bytes " +
              std::to_string(before) + " before, " + std::to_string(after) + " after");
    return check.result(9);
}

int pressure() {
    cost_allocators::PooledDevice pooled;
    const auto& a = *pooled.callbacks();
    const Primary primary;
    Checks check;
    size_t free = 0, total = 0;
    require(cuMemGetInfo(&free, &total), "cuMemGetInfo");
    const uint64_t bytes = free / 10 * 6;
    void* lent = nullptr;
    if (a.allocate(a.user_data, bytes, 256, primary.stream, &lent) != CUGEO_GEOMETRY_CUDA_SUCCESS || !lent)
        throw std::runtime_error("allocate refused " + std::to_string(bytes) + " bytes");
    a.deallocate(a.user_data, lent, bytes, 256, primary.stream);
    require(cuStreamSynchronize(primary.stream), "cuStreamSynchronize");
    const auto idle = attribute(pooled.pool(), CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
    check(idle >= bytes, "idle reserve " + std::to_string(idle) + " of an allocation of " +
                             std::to_string(bytes));
    CUdeviceptr outside = 0;
    const CUresult r = cuMemAlloc(&outside, bytes);
    if (r == CUDA_SUCCESS) require(cuMemFree(outside), "cuMemFree");
    check(r == CUDA_SUCCESS, "cuMemAlloc of " + std::to_string(bytes) +
                                 " bytes outside the pool: CUresult " + std::to_string(r));
    const auto after = attribute(pooled.pool(), CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
    check(after == 0, "reserve after the outside allocation " + std::to_string(after));
    const auto max = attribute(pooled.pool(), CU_MEMPOOL_ATTR_MAX_POOL_SIZE);
    void* over = nullptr;
    const cugeo_geometry_cuda_status refused = a.allocate(a.user_data, max + 1, 256, primary.stream, &over);
    if (refused == CUGEO_GEOMETRY_CUDA_SUCCESS) a.deallocate(a.user_data, over, max + 1, 256, primary.stream);
    check(refused == CUGEO_GEOMETRY_CUDA_CAPACITY,
          "an allocation of the maximum pool size + 1: status " + std::to_string(refused) +
              ", CUGEO_GEOMETRY_CUDA_CAPACITY expected");
    return check.result(4);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "lifecycle") == 0) return lifecycle();
        if (argc == 2 && std::strcmp(argv[1], "pressure") == 0) return pressure();
        std::fprintf(stderr, "FAIL: usage: cugeo_geometry_cuda_cost_allocators_test lifecycle|pressure\n");
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
