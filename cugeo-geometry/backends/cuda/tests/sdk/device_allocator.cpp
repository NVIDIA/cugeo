// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_context_options.device_allocator: a context given a host allocator
// (a CCCL device pool behind the callbacks, host_allocator.hpp) allocates
// every device byte through it and returns every byte before release.
//
// Owns: equality of a grid workload (upload, index preparation, prepared
// grouped counts, paired Intersects) with a host oracle and with a context
// without an allocator; owned bytes equal to the bytes the allocator holds,
// with HOST_ALLOCATOR evidence; release called once, after the last child,
// and never for a failed creation; a refusal failing as CUGEO_GEOMETRY_CUDA_CAPACITY and
// any other allocator status as CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, with the context still
// usable; owned_device_bytes still bounding requests; a
// budget sweep in which each budget either equals the oracle or fails with
// CUGEO_GEOMETRY_CUDA_CAPACITY, then equals it once lifted; the test allocator's budget
// holding under concurrent requests (admitted bytes never pass it, refusals
// equal the excess) and returning the charge of a request the pool refuses.
// Does not own: each provider's own results under an allocator (the
// *_host_allocator ctest variants).
#include "cugeo/geometry/cuda/api.hpp"
#include "../count_rows.hpp"
#include "host_allocator.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <thread>
#include <vector>

using namespace cugeo::geometry::cuda;
using cugeo::geometry::cuda::test::HostAllocator;

namespace {

int checks = 0;
#define EXPECT(condition, ...)                                              \
    do {                                                                    \
        if (!(condition)) {                                                 \
            std::fprintf(stderr, "FAIL line %d: %s: ", __LINE__, #condition); \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
            std::exit(1);                                                   \
        }                                                                   \
        ++checks;                                                           \
    } while (0)

constexpr unsigned kGrid = 48;
constexpr unsigned kRegions = kGrid * kGrid;
constexpr unsigned kPoints = 60000;

// kGrid x kGrid unit squares and Points strictly inside cells (never on an
// edge), some NULL and EMPTY.
struct Workload {
    std::vector<double> region_xy, point_xy;
    std::vector<uint8_t> region_states, region_dimensions, families, point_states,
        point_dimensions, key_validity;
    std::vector<uint64_t> row_parts, part_rings, ring_coordinates, targets;
    std::vector<int64_t> keys;
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    std::map<int64_t, int64_t> counts;
    std::vector<uint8_t> intersects, intersects_valid;

    Workload() {
        for (unsigned r = 0; r < kRegions; ++r) {
            double const x = r % kGrid, y = r / kGrid;
            double const ring[5][2] = {{x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}, {x, y}};
            for (auto const& v : ring) region_xy.insert(region_xy.end(), {v[0], v[1], 0, 0});
            region_states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
            region_dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            families.push_back(3);
            keys.push_back(1000 + r);
            key_validity.push_back(1);
        }
        for (unsigned r = 0; r <= kRegions; ++r) {
            row_parts.push_back(r);
            part_rings.push_back(r);
            ring_coordinates.push_back(5ull * r);
        }
        std::mt19937_64 random(7);
        std::uniform_real_distribution<double> offset(0.05, 0.95);
        for (unsigned p = 0; p < kPoints; ++p) {
            unsigned const cell = random() % kRegions;
            auto const state = p % 97 == 0 ? CUGEO_GEOMETRY_CUDA_NULL : p % 89 == 0 ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
            double const x = cell % kGrid + offset(random), y = cell / kGrid + offset(random);
            point_xy.insert(point_xy.end(), {x, y, 0, 0});
            point_states.push_back(state);
            point_dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            // Half the targets are the containing cell, half its neighbour.
            auto const target = p % 2 ? cell : (cell + 1) % kRegions;
            targets.push_back(target);
            if (state == CUGEO_GEOMETRY_CUDA_NONEMPTY) ++counts[keys[cell]];
            intersects.push_back(state == CUGEO_GEOMETRY_CUDA_NONEMPTY && target == cell);
            intersects_valid.push_back(state != CUGEO_GEOMETRY_CUDA_NULL);
        }
        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = regions.parts = regions.rings = kRegions;
        regions.vertices = 5ull * kRegions;
        regions.coordinate_stride_bytes = 32;
        regions.coordinates = region_xy.data();
        regions.coordinates_bytes = region_xy.size() * 8;
        regions.states = region_states.data();
        regions.dimensions = region_dimensions.data();
        regions.families = families.data();
        regions.states_bytes = regions.dimensions_bytes = regions.families_bytes = kRegions;
        regions.row_parts = row_parts.data();
        regions.part_rings = part_rings.data();
        regions.ring_coordinates = ring_coordinates.data();
        regions.row_parts_bytes = regions.part_rings_bytes = regions.ring_coordinates_bytes =
            (kRegions + 1ull) * 8;
        regions.identity.hi = regions.identity.assurance_hi = 11;
        regions.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        regions.identity.srid = 4326;
        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = kPoints;
        points.coordinate_stride_bytes = 32;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * 8;
        points.states = point_states.data();
        points.dimensions = point_dimensions.data();
        points.states_bytes = points.dimensions_bytes = kPoints;
        points.identity.hi = points.identity.assurance_hi = 12;
        points.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        points.identity.srid = 4326;
    }
};

cugeo_geometry_cuda_context_options options(cugeo_geometry_cuda_device_allocator const* allocator) {
    auto value = descriptor<cugeo_geometry_cuda_context_options>();
    value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    value.owned_device_bytes = 1ull << 30;

    value.host_output_bytes = 64ull << 20;
    value.output_rows = 1ull << 20;
    value.point_tile = 4096;
    value.work_per_launch = 1ull << 16;
    value.device_allocator = allocator;
    return value;
}

struct Outcome {
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    std::vector<int64_t> keys, counts;
    std::vector<uint8_t> key_valid, values, valid;
};

uint64_t owned(context const& c) {
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto out = descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(c.get(), &out, &d), d);
    return out.owned_device_bytes;
}

// Upload, prepare, prepared grouped counts and paired Intersects; the first
// failing status, or the results.
Outcome run(context const& c, Workload const& w) {
    Outcome out;
    try {
        auto regions = upload(c, w.regions);
        auto points = upload(c, w.points);
        auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
        keys.rows = kRegions;
        keys.values = w.keys.data();
        keys.validity = w.key_validity.data();
        auto prepared = prepare(c, regions, keys);
        auto counted = cugeo::geometry::cuda::test::count_rows(c, points, prepared);
        auto const rows = info(counted).length;
        out.keys.resize(rows);
        out.counts.resize(rows);
        out.key_valid.resize(rows);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_result_copy_counts_host(counted.get(), out.keys.data(), out.key_valid.data(),
                                            out.counts.data(), rows, &d),
              d);
        auto request = descriptor<cugeo_geometry_cuda_pairs_request>();
        request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        request.targets = w.targets.data();
        request.target_count = kPoints;
        auto paired = evaluate_pairs(c, points, regions, request);
        out.values.resize(kPoints);
        out.valid.resize(kPoints);
        check(cugeo_geometry_cuda_result_copy_booleans_host(paired.get(), out.values.data(), out.valid.data(),
                                              kPoints, &d),
              d);
    } catch (error const& e) {
        out.status = e.status();
    }
    return out;
}

void expect_oracle(Outcome const& got, Workload const& w, char const* label) {
    EXPECT(got.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "%s: status %d", label, got.status);
    std::map<int64_t, int64_t> counts;
    for (size_t i = 0; i < got.keys.size(); ++i) {
        EXPECT(got.key_valid[i], "%s: null key", label);
        if (got.counts[i]) counts[got.keys[i]] = got.counts[i];
    }
    EXPECT(counts == w.counts, "%s: grouped counts differ from the oracle", label);
    for (unsigned p = 0; p < kPoints; ++p) {
        EXPECT(got.valid[p] == w.intersects_valid[p], "%s: validity of row %u", label, p);
        if (got.valid[p])
            EXPECT(got.values[p] == w.intersects[p], "%s: Intersects of row %u", label, p);
    }
}

void lifecycle(Workload const& w, Outcome const& vmm) {
    HostAllocator host;
    auto const callbacks = host.callbacks();
    {
        // A creation that fails after validation never calls release.
        auto bad = options(&callbacks);
        bad.device_ordinal = 4096;
        cugeo_geometry_cuda_context* out = nullptr;
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        EXPECT(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&bad, &out, &d) != CUGEO_GEOMETRY_CUDA_SUCCESS && !out, "bad ordinal");
    }
    EXPECT(host.releases.load() == 0, "release after a failed creation");
    auto c = create_context(options(&callbacks));
    auto const got = run(c, w);
    expect_oracle(got, w, "allocator");
    EXPECT(got.keys == vmm.keys && got.counts == vmm.counts && got.values == vmm.values &&
               got.valid == vmm.valid,
           "allocator and VMM results differ");
    EXPECT(host.allocations.load() > 0 && host.live.load() == 0 && owned(c) == 0,
           "everything returned after the run: live %llu",
           static_cast<unsigned long long>(host.live.load()));

    auto regions = upload(c, w.regions);
    auto const region_info = info(c, regions);
    EXPECT(region_info.allocation_evidence == CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR,
           "evidence %u", region_info.allocation_evidence);
    EXPECT(region_info.owned_device_bytes % 256 == 0 &&
               region_info.owned_device_bytes == host.live.load() && owned(c) == host.live.load(),
           "owned %llu, held %llu", static_cast<unsigned long long>(owned(c)),
           static_cast<unsigned long long>(host.live.load()));
    auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
    keys.rows = kRegions;
    keys.values = w.keys.data();
    keys.validity = w.key_validity.data();
    auto prepared = prepare(c, regions, keys);
    EXPECT(owned(c) == host.live.load() && host.pool_used() >= host.live.load(),
           "owned %llu, held %llu, pool in use %llu",
           static_cast<unsigned long long>(owned(c)),
           static_cast<unsigned long long>(host.live.load()),
           static_cast<unsigned long long>(host.pool_used()));
    std::printf("held after preparation %llu in %llu allocations, peak %llu\n",
                static_cast<unsigned long long>(host.live.load()),
                static_cast<unsigned long long>(host.outstanding()),
                static_cast<unsigned long long>(host.peak.load()));

    // A refusal fails as CAPACITY and leaves the context usable.
    host.budget = host.live.load();
    auto points_desc = w.points;
    cugeo_geometry_cuda_geometry* refused = nullptr;
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto const refusals = host.refusals.load();
    EXPECT(cugeo_geometry_cuda_geometry_upload(c.get(), &points_desc, &refused, &d) == CUGEO_GEOMETRY_CUDA_CAPACITY && !refused,
           "refused upload: %s", d.message);
    EXPECT(host.refusals.load() > refusals, "the allocator was not asked");
    // Any other status is an allocator failure, not a refusal.
    host.refusal = CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
    EXPECT(cugeo_geometry_cuda_geometry_upload(c.get(), &points_desc, &refused, &d) == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR &&
               !refused,
           "failed upload: %s", d.message);
    host.refusal = CUGEO_GEOMETRY_CUDA_CAPACITY;
    host.budget = UINT64_MAX;
    auto points = upload(c, w.points);

    // owned_device_bytes still bounds what the provider asks for.
    {
        auto small = options(&callbacks);
        small.owned_device_bytes = 4096;
        auto bounded = create_context(small);
        auto const before = host.allocations.load();
        EXPECT(cugeo_geometry_cuda_geometry_upload(bounded.get(), &points_desc, &refused, &d) == CUGEO_GEOMETRY_CUDA_CAPACITY,
               "budgeted upload");
        EXPECT(host.allocations.load() == before, "a request past the budget reached the allocator");
    }
    EXPECT(host.releases.load() == 1, "release of the budgeted context");

    // Children retain the context: release waits for the last of them.
    auto counted = cugeo::geometry::cuda::test::count_rows(c, points, prepared);
    c.reset();
    regions.reset();
    points.reset();
    prepared.reset();
    EXPECT(host.releases.load() == 1 && host.live.load() != 0, "released before the last child");
    counted.reset();
    EXPECT(host.releases.load() == 2 && host.live.load() == 0 && host.outstanding() == 0,
           "releases %d, live %llu", host.releases.load(),
           static_cast<unsigned long long>(host.live.load()));
}

void budget_sweep(Workload const& w) {
    HostAllocator host;
    auto const callbacks = host.callbacks();
    {
        auto c = create_context(options(&callbacks));
        expect_oracle(run(c, w), w, "unbounded");
    }
    auto const peak = host.peak.load();
    std::printf("budget sweep: peak %llu\n", static_cast<unsigned long long>(peak));
    int failed = 0, passed = 0;
    for (unsigned step = 0; step <= 16; ++step) {
        auto const budget = peak * step / 16;
        auto c = create_context(options(&callbacks));
        host.budget = budget;
        auto const got = run(c, w);
        host.budget = UINT64_MAX;
        if (got.status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
            expect_oracle(got, w, "budgeted");
            ++passed;
        } else {
            EXPECT(got.status == CUGEO_GEOMETRY_CUDA_CAPACITY, "budget %llu: status %d",
                   static_cast<unsigned long long>(budget), got.status);
            ++failed;
        }
        EXPECT(host.live.load() == 0, "budget %llu: held %llu after the run",
               static_cast<unsigned long long>(budget),
               static_cast<unsigned long long>(host.live.load()));
        expect_oracle(run(c, w), w, "lifted");
        std::printf("budget %llu: status %d\n", static_cast<unsigned long long>(budget), got.status);
    }
    EXPECT(failed > 0 && passed > 0, "the sweep never crossed the peak (failed %d, passed %d)",
           failed, passed);
    EXPECT(host.releases.load() == 18 && host.live.load() == 0, "sweep releases %d",
           host.releases.load());
}

// Allocates from the callbacks directly, as a provider would.
cugeo_geometry_cuda_status allocate(cugeo_geometry_cuda_device_allocator const& a, uint64_t bytes, cudaStream_t stream,
                      void** out) {
    return a.allocate(a.user_data, bytes, 256, stream, out);
}

// kThreads requests of kBlock bytes released at once under a budget of
// kAdmitted blocks: exactly kAdmitted succeed, the rest are refused with
// CUGEO_GEOMETRY_CUDA_CAPACITY, and the bytes held never pass the budget. Repeated, since
// one round may not interleave the requests.
void concurrent_budget(cudaStream_t stream) {
    constexpr unsigned kThreads = 16, kAdmitted = 4, kRounds = 50;
    constexpr uint64_t kBlock = 1ull << 20;
    HostAllocator host;
    auto const callbacks = host.callbacks();
    host.budget = kAdmitted * kBlock;
    for (unsigned round = 0; round < kRounds; ++round) {
        auto const refusals = host.refusals.load();
        std::atomic<unsigned> ready{0};
        std::atomic<bool> go{false};
        std::vector<void*> pointers(kThreads, nullptr);
        std::vector<cugeo_geometry_cuda_status> statuses(kThreads, CUGEO_GEOMETRY_CUDA_SUCCESS);
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < kThreads; ++t)
            threads.emplace_back([&, t] {
                ++ready;
                while (!go.load()) {}
                statuses[t] = allocate(callbacks, kBlock, stream, &pointers[t]);
            });
        while (ready.load() != kThreads) {}
        go = true;
        for (auto& thread : threads) thread.join();
        unsigned admitted = 0;
        for (unsigned t = 0; t < kThreads; ++t) {
            if (statuses[t] == CUGEO_GEOMETRY_CUDA_SUCCESS) {
                EXPECT(pointers[t], "round %u: success with a null pointer", round);
                ++admitted;
            } else {
                EXPECT(statuses[t] == CUGEO_GEOMETRY_CUDA_CAPACITY, "round %u: status %d", round, statuses[t]);
            }
        }
        EXPECT(admitted * kBlock <= host.budget.load() && host.live.load() == admitted * kBlock &&
                   host.peak.load() <= host.budget.load(),
               "round %u: %u blocks admitted under a budget of %u, peak %llu", round, admitted,
               kAdmitted, static_cast<unsigned long long>(host.peak.load()));
        EXPECT(admitted == kAdmitted && host.refusals.load() - refusals == kThreads - kAdmitted,
               "round %u: admitted %u, refused %llu of %u requests", round, admitted,
               static_cast<unsigned long long>(host.refusals.load() - refusals), kThreads);
        for (unsigned t = 0; t < kThreads; ++t)
            if (statuses[t] == CUGEO_GEOMETRY_CUDA_SUCCESS)
                callbacks.deallocate(callbacks.user_data, pointers[t], kBlock, 256, stream);
        EXPECT(host.live.load() == 0 && host.outstanding() == 0, "round %u: held after release",
               round);
    }
    EXPECT(cudaStreamSynchronize(stream) == cudaSuccess, "concurrent budget stream");
}

// A request inside the budget that the pool cannot supply is refused with
// CUGEO_GEOMETRY_CUDA_CAPACITY and its charge is returned: the full budget stays available.
void pool_refusal_returns_charge(cudaStream_t stream) {
    constexpr uint64_t kBlock = 1ull << 20;
    HostAllocator host;
    auto const callbacks = host.callbacks();
    size_t free = 0, total = 0;
    EXPECT(cudaMemGetInfo(&free, &total) == cudaSuccess, "device memory info");
    uint64_t const past_device = uint64_t{total} * 4;
    host.budget = past_device + kBlock;
    void* pointer = nullptr;
    EXPECT(allocate(callbacks, past_device, stream, &pointer) == CUGEO_GEOMETRY_CUDA_CAPACITY,
           "a request past the device's memory");
    cudaGetLastError();
    EXPECT(host.live.load() == 0 && host.refusals.load() == 1 && host.allocations.load() == 0,
           "the refused request's charge was kept: live %llu",
           static_cast<unsigned long long>(host.live.load()));
    host.budget = kBlock;
    EXPECT(allocate(callbacks, kBlock, stream, &pointer) == CUGEO_GEOMETRY_CUDA_SUCCESS && pointer &&
               host.live.load() == kBlock,
           "the whole budget after a pool refusal");
    callbacks.deallocate(callbacks.user_data, pointer, kBlock, 256, stream);
    EXPECT(cudaStreamSynchronize(stream) == cudaSuccess && host.live.load() == 0,
           "pool refusal stream");
}

}  // namespace

int main() {
    CUdevice device{};
    CUcontext primary{};
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&primary, device) != CUDA_SUCCESS ||
        cuCtxSetCurrent(primary) != CUDA_SUCCESS) {
        std::fprintf(stderr, "no CUDA device\n");
        return 1;
    }
    Workload const w;
    Outcome vmm;
    {
        auto c = create_context(options(nullptr));
        vmm = run(c, w);
        expect_oracle(vmm, w, "VMM");
    }
    lifecycle(w, vmm);
    budget_sweep(w);
    cudaStream_t stream{};
    EXPECT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
    concurrent_budget(stream);
    pool_refusal_returns_charge(stream);
    EXPECT(cudaStreamDestroy(stream) == cudaSuccess, "stream release");
    cuDevicePrimaryCtxRelease(device);
    std::printf("device_allocator: %d checks PASS\n", checks);
    return 0;
}
