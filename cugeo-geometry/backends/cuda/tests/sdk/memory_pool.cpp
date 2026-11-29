// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_context_options.device_memory_pool: device spans from the caller's
// stream-ordered pool, which the driver reports with no CUDA context, are
// admitted as the context's own (here a geometry gather's row-ID span); spans
// of another pool, or pool spans with no declared pool, are refused as
// foreign; ordinary context allocations are still admitted. The pool's free reserve counts as free device memory: before work
// the private runtime sizes from the device's free memory alone (an index
// preparation), the context returns as much of the reserve as its room needs.
// cugeo_geometry_cuda_device_allocator.owns: with a host allocator over an undeclared pool,
// a span its owns names is admitted, and one it does not name (another pool,
// a span running past the owned allocation, or no owns) is foreign.
// cugeo_geometry_cuda_geometry_fill_device with a host allocator that allocates in stream
// order: the producer stream is ordered after the allocation, so with the
// context's stream held at a gate after the allocation, the producer stream
// is still waiting when fill runs. Known-size allocations check owned budgets
// and let the host allocator decide capacity, with or without an optional
// available report, even for a request larger than the device holds free.
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../../examples/sample_data.h"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <cuda.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace cugeo::geometry::cuda;
namespace {

int checks = 0;
void expect(bool condition, char const* message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
    ++checks;
}
void gpu(CUresult status) {
    if (status != CUDA_SUCCESS) { std::fprintf(stderr, "CUDA driver error %d\n", status); std::exit(1); }
}

// A device pool that keeps every freed byte; `max_bytes` bounds it, and 0
// leaves it unbounded.
CUmemoryPool make_pool(size_t max_bytes = 0) {
    CUmemPoolProps properties{};
    properties.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
    properties.maxSize = max_bytes;
    CUmemoryPool pool{};
    gpu(cuMemPoolCreate(&pool, &properties));
    cuuint64_t unbounded = ~cuuint64_t{0};
    gpu(cuMemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &unbounded));
    return pool;
}

uint64_t reserve(CUmemoryPool pool) {
    cuuint64_t reserved = 0, used = 0;
    gpu(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &reserved));
    gpu(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &used));
    return reserved - used;
}

// One gather row ID (row 0) in device storage: from `pool`, or cuMemAlloc'd.
struct DeviceRow {
    CUdeviceptr storage{};
    CUstream stream{};
    bool pooled{};
    DeviceRow(CUstream s, CUmemoryPool pool) : stream(s), pooled(pool != nullptr) {
        if (pooled) gpu(cuMemAllocFromPoolAsync(&storage, 256, pool, stream));
        else gpu(cuMemAlloc(&storage, 256));
        uint64_t const row = 0;
        gpu(cuMemcpyHtoDAsync(storage, &row, sizeof(row), stream));
        gpu(cuStreamSynchronize(stream));
    }
    ~DeviceRow() {
        if (pooled) cuMemFreeAsync(storage, stream);
        else cuMemFree(storage);
        cuStreamSynchronize(stream);
    }
    // Gathers Point row 0 of a one-row upload in `c`, selected through this
    // span.
    cugeo_geometry_cuda_status gather(context const& c, CUcontext cuda) const {
        double const xy[4] = {1.0, 2.0, 0.0, 0.0};
        uint8_t const state = CUGEO_GEOMETRY_CUDA_NONEMPTY, dimension = CUGEO_GEOMETRY_CUDA_XY;
        auto g = descriptor<cugeo_geometry_cuda_geometry_desc>();
        g.kind = CUGEO_GEOMETRY_CUDA_POINT;
        g.rows = g.vertices = 1;
        g.coordinate_stride_bytes = 32;
        g.coordinates = xy;
        g.coordinates_bytes = 32;
        g.states = &state;
        g.states_bytes = 1;
        g.dimensions = &dimension;
        g.dimensions_bytes = 1;
        g.identity.hi = g.identity.assurance_hi = 77;
        g.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        g.identity.srid = 4326;
        auto const source = upload(c, g);
        auto selection = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
        selection.count = 1;
        selection.rows = reinterpret_cast<uint64_t const*>(storage);
        selection.rows_bytes = sizeof(uint64_t);
        selection.identity = g.identity;
        selection.identity.hi = selection.identity.assurance_hi = 78;
        selection.cuda_context = cuda;
        selection.producer_stream = stream;
        selection.device_ordinal = 0;
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        cugeo_geometry_cuda_geometry* sources[] = {source.get()};
        cugeo_geometry_cuda_geometry* out = nullptr;
        auto const status = cugeo_geometry_cuda_geometry_gather_device(c.get(), sources, 1, &selection, &out, &stats, &d);
        expect((status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out != nullptr), "gather output matches status");
        cugeo_geometry_cuda_geometry_release(out);
        return status;
    }
};

// A host allocator over `pool` whose owns names the one span `owned`
// covers.
struct OwningHost {
    CUmemoryPool pool{};
    CUdeviceptr owned{};
    uint64_t owned_bytes{};

    static cugeo_geometry_cuda_status allocate(void* state, uint64_t bytes, uint64_t, CUstream stream, void** out) {
        CUdeviceptr pointer{};
        if (cuMemAllocFromPoolAsync(&pointer, bytes, static_cast<OwningHost*>(state)->pool, stream) !=
            CUDA_SUCCESS)
            return CUGEO_GEOMETRY_CUDA_CAPACITY;
        *out = reinterpret_cast<void*>(pointer);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    static void deallocate(void*, void* pointer, uint64_t, uint64_t, CUstream stream) {
        cuMemFreeAsync(reinterpret_cast<CUdeviceptr>(pointer), stream);
    }
    static int32_t owns(void* state, void const* pointer, uint64_t bytes) {
        auto const& self = *static_cast<OwningHost*>(state);
        auto const address = reinterpret_cast<CUdeviceptr>(pointer);
        return address >= self.owned && address - self.owned <= self.owned_bytes &&
               bytes <= self.owned_bytes - (address - self.owned);
    }
    cugeo_geometry_cuda_device_allocator callbacks(bool with_owns) {
        auto value = descriptor<cugeo_geometry_cuda_device_allocator>();
        value.user_data = this;
        value.allocate = allocate;
        value.deallocate = deallocate;
        if (with_owns) value.owns = owns;
        return value;
    }
};

// A host allocator over `pool` that, once armed, holds the allocating stream
// at `gate` right after its next allocation.
struct GatedHost {
    CUmemoryPool pool{};
    std::atomic<bool> armed{false}, gated{false};
    cugeo::geometry::cuda::test_support::StreamGate gate{std::chrono::seconds(10)};

    static cugeo_geometry_cuda_status allocate(void* state, uint64_t bytes, uint64_t, CUstream stream, void** out) {
        auto& self = *static_cast<GatedHost*>(state);
        CUdeviceptr pointer{};
        if (cuMemAllocFromPoolAsync(&pointer, bytes, self.pool, stream) != CUDA_SUCCESS)
            return CUGEO_GEOMETRY_CUDA_CAPACITY;
        if (self.armed.exchange(false)) {
            expect(self.gate.hold(stream) == cudaSuccess, "the allocating stream is held");
            self.gated = true;
        }
        *out = reinterpret_cast<void*>(pointer);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    static void deallocate(void*, void* pointer, uint64_t, uint64_t, CUstream stream) {
        cuMemFreeAsync(reinterpret_cast<CUdeviceptr>(pointer), stream);
    }
    cugeo_geometry_cuda_device_allocator callbacks() {
        auto value = descriptor<cugeo_geometry_cuda_device_allocator>();
        value.user_data = this;
        value.allocate = allocate;
        value.deallocate = deallocate;
        return value;
    }
};

// A fill that records whether the gate held the allocating stream and the
// producer stream had work pending, opens the gate and abandons the geometry.
struct GateProbe {
    GatedHost* host{};
    bool called{}, held{};
    CUresult producer{CUDA_SUCCESS};

    static int fill(void* state, const cugeo_geometry_cuda_cuda_geometry_desc* storage) {
        auto& self = *static_cast<GateProbe*>(state);
        self.called = true;
        self.held = self.host->gate.wait_entered() && self.host->gate.held();
        self.producer = cuStreamQuery(storage->producer_stream);
        self.host->gate.open();
        return 1;
    }
};

// Fills a POINT geometry of `rows` rows in `c` from `producer`.
cugeo_geometry_cuda_status fill_points(context const& c, CUcontext cuda, CUstream producer, uint64_t rows,
                         cugeo_geometry_cuda_geometry_fill_fn fill, void* fill_state) {
    auto shape = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    auto& g = shape.geometry;
    g = descriptor<cugeo_geometry_cuda_geometry_desc>();
    g.kind = CUGEO_GEOMETRY_CUDA_POINT;
    g.rows = g.vertices = rows;
    g.coordinate_stride_bytes = 32;
    g.coordinates_bytes = rows * 32;
    g.states_bytes = rows;
    g.dimensions_bytes = rows;
    g.identity.hi = g.identity.assurance_hi = 79;
    g.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    g.identity.srid = 4326;
    shape.family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
    shape.axes_mask = CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
    shape.cuda_context = cuda;
    shape.producer_stream = producer;
    shape.device_ordinal = 0;
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    cugeo_geometry_cuda_geometry* out = nullptr;
    auto const status = cugeo_geometry_cuda_geometry_fill_device(c.get(), &shape, fill, fill_state, &out, &stats, &d);
    expect((status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out != nullptr), "fill output matches status");
    cugeo_geometry_cuda_geometry_release(out);
    return status;
}

// Fills a POINT geometry large enough for a dedicated allocation through a
// gated host allocator, from a producer stream with no work of its own.
void fill_waits_for_its_allocation(CUmemoryPool pool, CUcontext cuda) {
    GatedHost host{pool};
    auto const callbacks = host.callbacks();
    auto options = sample_options();
    options.device_allocator = &callbacks;
    auto const c = create_context(options);
    CUstream producer{};
    gpu(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING));
    GateProbe probe{&host};
    host.armed = true;
    auto const status = fill_points(c, cuda, producer, 1u << 17, GateProbe::fill, &probe);
    expect(status == CUGEO_GEOMETRY_CUDA_CANCELLED, "an abandoned fill is cancelled");
    expect(probe.called && host.gated.load(), "the fill's storage passed the gate");
    expect(probe.held, "the gate held the allocating stream when the fill ran");
    expect(!host.gate.expired(), "the gate opened before its limit");
    expect(probe.producer == CUDA_ERROR_NOT_READY,
           "the producer stream waits for the storage allocation");
    gpu(cuStreamSynchronize(producer));
    gpu(cuStreamDestroy(producer));
}

// A host allocator over `pool` that reports `reported` bytes available and
// records the largest allocation it was asked for.
struct ReportingHost {
    CUmemoryPool pool{};
    std::atomic<uint64_t> reported{0}, largest{0};

    static cugeo_geometry_cuda_status allocate(void* state, uint64_t bytes, uint64_t, CUstream stream, void** out) {
        auto& self = *static_cast<ReportingHost*>(state);
        auto seen = self.largest.load();
        while (bytes > seen && !self.largest.compare_exchange_weak(seen, bytes)) {}
        CUdeviceptr pointer{};
        if (cuMemAllocFromPoolAsync(&pointer, bytes, self.pool, stream) != CUDA_SUCCESS)
            return CUGEO_GEOMETRY_CUDA_CAPACITY;
        *out = reinterpret_cast<void*>(pointer);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    static void deallocate(void*, void* pointer, uint64_t, uint64_t, CUstream stream) {
        cuMemFreeAsync(reinterpret_cast<CUdeviceptr>(pointer), stream);
    }
    static uint64_t available(void* state) { return static_cast<ReportingHost*>(state)->reported.load(); }
    cugeo_geometry_cuda_device_allocator callbacks() {
        auto value = descriptor<cugeo_geometry_cuda_device_allocator>();
        value.user_data = this;
        value.allocate = allocate;
        value.deallocate = deallocate;
        value.available = available;
        return value;
    }
};

int never_fill(void*, const cugeo_geometry_cuda_cuda_geometry_desc*) { return 1; }

// A fill twice the device's free memory reaches the host allocator, whose pool's
// real capacity refusal decides the result independently of its report. The
// pool is bounded because an unbounded one that keeps its reserve grows over
// all the device's free memory before refusing, and holds it until destroyed
// from every other process on the device.
void known_allocations_use_allocator_capacity(CUcontext cuda) {
    size_t constexpr bound = size_t{64} << 20;
    auto const pool = make_pool(bound);
    ReportingHost host{pool};
    auto options = sample_options();
    options.owned_device_bytes = UINT64_MAX;
    CUstream producer{};
    gpu(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING));
    size_t free_bytes = 0, total = 0;
    gpu(cuMemGetInfo(&free_bytes, &total));
    uint64_t const rows = free_bytes / 17;
    expect(rows * 32 > free_bytes && free_bytes > bound, "the fill is larger than the device's free memory");
    uint64_t const coordinates = rows * 32;
    for(bool reports:{false,true}) {
        auto callbacks=host.callbacks();
        if(!reports)callbacks.available=nullptr;
        host.reported=reports ? uint64_t{1}<<50 : 0;host.largest=0;
        options.device_allocator=&callbacks;
        auto const c=create_context(options);
        expect(fill_points(c, cuda, producer, rows, never_fill, nullptr) == CUGEO_GEOMETRY_CUDA_CAPACITY,
               "the allocator refuses what its pool cannot hold");
        expect(host.largest.load() >= coordinates,
               "a known allocation reaches its capacity authority with or without an available callback");
    }
    gpu(cuStreamDestroy(producer));
    cuuint64_t high = 0;
    gpu(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH, &high));
    expect(high <= bound, "the refused fills held no more device memory than the pool's bound");
    gpu(cuMemPoolDestroy(pool));
}

}  // namespace

int main() {
    gpu(cuInit(0));
    CUdevice device{};
    gpu(cuDeviceGet(&device, 0));
    CUcontext cuda{};
    gpu(cuDevicePrimaryCtxRetain(&cuda, device));
    gpu(cuCtxSetCurrent(cuda));
    CUstream stream{};
    gpu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    auto const ours = make_pool();
    auto const other = make_pool();
    {
        auto options = sample_options();
        options.device_memory_pool = ours;
        auto const pooled = create_context(options);
        auto const plain = create_context(sample_options());
        DeviceRow const from_ours{stream, ours}, from_other{stream, other}, allocated{stream, nullptr};
        expect(from_ours.gather(pooled, cuda) == CUGEO_GEOMETRY_CUDA_SUCCESS, "the declared pool's span is admitted");
        expect(from_other.gather(pooled, cuda) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "another pool's span is foreign");
        expect(from_ours.gather(plain, cuda) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "a pool span needs a declared pool");
        expect(allocated.gather(pooled, cuda) == CUGEO_GEOMETRY_CUDA_SUCCESS, "a context allocation is still admitted");
        expect(allocated.gather(plain, cuda) == CUGEO_GEOMETRY_CUDA_SUCCESS, "a context allocation is admitted without a pool");

        OwningHost host{ours, from_ours.storage, 256};
        auto const owning = host.callbacks(true);
        auto const silent = host.callbacks(false);
        auto hosted = sample_options();
        hosted.device_allocator = &owning;
        auto const by_ownership = create_context(hosted);
        hosted.device_allocator = &silent;
        auto const without_owns = create_context(hosted);
        expect(from_ours.gather(by_ownership, cuda) == CUGEO_GEOMETRY_CUDA_SUCCESS,
               "a span the host allocator owns is admitted without a declared pool");
        expect(from_other.gather(by_ownership, cuda) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
               "a span the host allocator does not own is foreign");
        expect(from_ours.gather(without_owns, cuda) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
               "without owns a pool span still needs a declared pool");
        host.owned_bytes = 4;
        expect(from_ours.gather(by_ownership, cuda) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
               "a span past the owned allocation is foreign");
        expect(allocated.gather(by_ownership, cuda) == CUGEO_GEOMETRY_CUDA_SUCCESS,
               "a context allocation is still admitted with a host allocator");

        CUdeviceptr block{};
        gpu(cuMemAllocFromPoolAsync(&block, 64u << 20, ours, stream));
        gpu(cuMemFreeAsync(block, stream));
        gpu(cuStreamSynchronize(stream));
        expect(reserve(ours) >= (64u << 20), "the freed block stays in the reserve");
        sample_data data;
        sample_initialize(&data);
        auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
        keys.rows = 2;
        keys.values = data.keys;
        keys.validity = data.key_validity;
        {
            // A 512 MiB budget fits in the device's free memory: nothing is
            // returned.
            auto const regions = upload(pooled, data.region_desc);
            auto const prepared = prepare(pooled, regions, keys);
            expect(reserve(ours) >= (64u << 20), "a room the device holds keeps the reserve");
        }
        {
            // Unbounded, the room is all the free memory and the reserve.
            options.owned_device_bytes = UINT64_MAX;
            auto const unbounded = create_context(options);
            auto const regions = upload(unbounded, data.region_desc);
            auto const prepared = prepare(unbounded, regions, keys);
            expect(reserve(ours) < (64u << 20), "a room past the free memory returns the reserve");
        }
        fill_waits_for_its_allocation(ours, cuda);
        known_allocations_use_allocator_capacity(cuda);
    }
    gpu(cuMemPoolDestroy(ours));
    gpu(cuMemPoolDestroy(other));
    gpu(cuStreamDestroy(stream));
    gpu(cuDevicePrimaryCtxRelease(device));
    std::printf("memory_pool: %d checks PASS\n", checks);
    return 0;
}
