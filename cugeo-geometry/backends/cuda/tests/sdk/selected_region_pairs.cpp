// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_pair_relation_model.hpp"
#include "region_members_fixture.hpp"
#include "host_allocator.hpp"
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "cugeo_geometry_cuda_test_support/lease.hpp"
#include <cuda_runtime_api.h>
#include <cuda_profiler_api.h>
#include <iomanip>
#include <chrono>
#include <thread>

namespace {
namespace h = region_pair_fixture;
namespace s = cugeo::geometry::cuda;
using h::expect;
uint64_t occurrences = 0;
bool stream_controls = false;
void driver(CUresult status) {
    const char* name = nullptr; cuGetErrorName(status, &name);
    expect(status == CUDA_SUCCESS, name ? name : "CUDA driver failure");
}
cugeo_geometry_cuda_context_options options() {
    auto o = s::descriptor<cugeo_geometry_cuda_context_options>();
    o.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; o.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    o.owned_device_bytes = 1ull<<28;
    o.host_output_bytes = 1ull<<24; o.output_rows = 16384;
    o.point_tile = 128; o.work_per_launch = 2; return o;
}
struct Maps {
    CUdeviceptr device = 0; uint64_t* host = nullptr; uint64_t count;
    Maps(const std::vector<uint64_t>& l, const std::vector<uint64_t>& r, CUstream stream)
        : count(l.size()) {
        expect(l.size() == r.size(), "fixture maps differ in length");
        driver(cuMemAlloc(&device, std::max<uint64_t>(16, count*16)));
        driver(cuMemAllocHost(reinterpret_cast<void**>(&host), std::max<uint64_t>(16, count*16)));
        std::copy(l.begin(), l.end(), host); std::copy(r.begin(), r.end(), host+count);
        write(stream);
    }
    void write(CUstream stream) { if (count) driver(cuMemcpyHtoDAsync(device, host, count*16, stream)); }
    void release() { if (device) driver(cuMemFree(device)); device = 0; }
    ~Maps() { release(); if (host) cuMemFreeHost(host); }
};
struct Fixture {
    s::context context; s::geometry left, right; CUcontext native = nullptr; CUstream stream = nullptr;
    Fixture(const h::HostRegions& l, const h::HostRegions& r,
            cugeo_geometry_cuda_context_options o = options(), cugeo::geometry::cuda::test::HostAllocator* allocator = nullptr) {
        auto callbacks = allocator ? allocator->callbacks() : s::descriptor<cugeo_geometry_cuda_device_allocator>();
        if (allocator) o.device_allocator = &callbacks;
        context = s::create_context(o);
        auto d = s::descriptor<cugeo_geometry_cuda_diagnostic>(); int32_t device = -1;
        s::check(cugeo_geometry_cuda_context_cuda_identity(context.get(), &native, &device, &d), d);
        driver(cuDevicePrimaryCtxRetain(&native, device)); driver(cuCtxSetCurrent(native));
        driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        cugeo_geometry_cuda_geometry* raw = nullptr;
        s::check(region_members::fill(context.get(), native, device, stream, l.geometry(),
            &raw, nullptr, &d), d); left = s::geometry(raw);
        s::check(region_members::fill(context.get(), native, device, stream, r.geometry(),
            &raw, nullptr, &d), d); right = s::geometry(raw);
    }
    ~Fixture() { if (stream) cuStreamDestroy(stream); cuDevicePrimaryCtxRelease(0); }
    cugeo_geometry_cuda_cuda_region_pair_selection_desc selection(const Maps& maps) {
        auto q = s::descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
        q.count = maps.count; q.left_rows_bytes = q.right_rows_bytes = maps.count*8;
        q.left_rows = reinterpret_cast<const uint64_t*>(maps.device);
        q.right_rows = reinterpret_cast<const uint64_t*>(maps.device+maps.count*8);
        q.cuda_context = native; q.producer_stream = stream; return q;
    }
    cugeo_geometry_cuda_status run(uint32_t op, const cugeo_geometry_cuda_cuda_region_pair_selection_desc& q,
                     cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats* stats = nullptr, bool self = false) {
        auto d = s::descriptor<cugeo_geometry_cuda_diagnostic>();
        return cugeo_geometry_cuda_evaluate_selected_region_pairs_device(context.get(), left.get(), self ? left.get() : right.get(),
                                                   op, &q, out, stats, &d);
    }
    uint64_t used() {
        auto m = s::descriptor<cugeo_geometry_cuda_memory_info>(); auto d = s::descriptor<cugeo_geometry_cuda_diagnostic>();
        s::check(cugeo_geometry_cuda_context_get_memory_info(context.get(), &m, &d), d); return m.owned_device_bytes;
    }
};
h::HostRegions inputs() {
    using namespace h;
    return HostRegions({polygon(rectangle(0,0,6,6)), polygon(rectangle(1,1,2,2)),
        polygon(rectangle(5,5,8,8)), polygon(rectangle(6,0,9,6)), polygon(rectangle(6,6,7,7)),
        multipolygon({rectangle(20,20,21,21)}), polygon(rectangle(0,0,8,8), {rectangle(2,2,5,5)}),
        point(1.5,1.5), point(0,3), linestring({{0,0},{6,0}}), linestring({{1,1},{5,1}}),
        multipolygon({rectangle(0,0,2,2),rectangle(4,4,6,6)}), empty_polygon(),
        {CUGEO_GEOMETRY_CUDA_EMPTY,6,{}}, empty_linestring(), {CUGEO_GEOMETRY_CUDA_EMPTY,1,{}}, null_polygon()});
}
void compare(cugeo_geometry_cuda_result* result, uint32_t op, const h::HostRegions& l, const h::HostRegions& r,
             const std::vector<uint64_t>& lm, const std::vector<uint64_t>& rm) {
    auto d = s::descriptor<cugeo_geometry_cuda_diagnostic>(); auto info = s::descriptor<cugeo_geometry_cuda_result_info>();
    s::check(cugeo_geometry_cuda_result_get_info(result, &info, &d), d);
    expect(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS && info.length == lm.size(), "occurrence result kind/length");
    std::vector<uint8_t> values(lm.size()), validity(lm.size());
    s::check(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), lm.size(), &d), d);
    for (size_t i = 0; i < lm.size(); ++i) {
        const bool present = lm[i] != UINT64_MAX && rm[i] != UINT64_MAX &&
            l.rows[lm[i]].state != CUGEO_GEOMETRY_CUDA_NULL && r.rows[rm[i]].state != CUGEO_GEOMETRY_CUDA_NULL;
        expect(validity[i] == present, "occurrence NULL differs");
        if (present) expect(values[i] == (op == CUGEO_GEOMETRY_CUDA_INTERSECTS ?
            h::reference_intersects(l.rows[lm[i]], r.rows[rm[i]]) :
            region_pair_relation_model::oracle(l.rows[lm[i]], r.rows[rm[i]], true)),
            "independent occurrence value/order differs");
        ++occurrences;
    }
}
void refused(Fixture& f, uint32_t op, const cugeo_geometry_cuda_cuda_region_pair_selection_desc& q,
             cugeo_geometry_cuda_status expected) {
    const auto baseline = f.used(); cugeo_geometry_cuda_result* out = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    const auto status = f.run(op, q, &out);
    expect(status == expected && !out, "failure status/publication differs");
    expect(f.used() == baseline, "failure leaked accounted bytes");
}
}

void selected_region_pairs_contract(uint32_t op) {
    cugeo::geometry::cuda::test::HostAllocator allocator;
    auto rows = inputs(); Fixture f(rows, rows, options(), &allocator);
    std::vector<uint64_t> l, r;
    for (uint64_t i = 0; i < 4099; ++i) {
        l.push_back(i%19 == 0 ? UINT64_MAX : (i*7)%rows.rows.size());
        r.push_back(i%23 == 0 ? UINT64_MAX : (i/rows.rows.size())%rows.rows.size());
    }
    for (bool reverse : {false, true}) {
        const auto& lm = reverse ? r : l; const auto& rm = reverse ? l : r;
        Maps maps(lm, rm, f.stream); auto q = f.selection(maps);
        for (bool self : {false, true}) {
            const auto baseline = f.used(); cugeo_geometry_cuda_result* raw = nullptr;
            auto stats = s::descriptor<cugeo_geometry_cuda_stats>();
            expect(!f.run(op, q, &raw, &stats, self), "public selected predicate failed");
            expect(stats.h2d_bytes == 0, "selected predicate copied host bytes to the device");
            s::result out(raw); compare(out.get(), op, rows, rows, lm, rm);
            out.reset(); expect(f.used() == baseline, "result release leaked bytes");
        }
    }
    const auto baseline = f.used(), live = allocator.live.load();
    const auto refusals = allocator.refusals.load();
    allocator.budget = live + (96ull<<10);
    {
        Maps tight(l, r, f.stream); cugeo_geometry_cuda_result* raw = nullptr;
        auto stats = s::descriptor<cugeo_geometry_cuda_stats>();
        expect(f.run(op, f.selection(tight), &raw, &stats) == CUGEO_GEOMETRY_CUDA_SUCCESS && raw,
               "resource-limited selected predicate failed");
        expect(stats.h2d_bytes == 0, "windowed selected predicate copied host bytes to the device");
        s::result limited(raw); compare(raw, op, rows, rows, l, r);
    }
    expect(allocator.refusals.load() > refusals, "batch capacity backoff was not reached");
    expect(f.used() == baseline && allocator.live.load() == live, "batch retry leaked bytes");
    allocator.budget = UINT64_MAX;
    const std::vector<uint64_t> lm{0,1,UINT64_MAX,16,3,0}, rm{1,0,0,0,0,1};
    Maps maps(lm, rm, f.stream);
    cugeo_geometry_cuda_result* raw = nullptr; expect(!f.run(op, f.selection(maps), &raw), "lifetime producer failed");
    s::result out(raw); cugeo::geometry::cuda::test_support::OwnedLease lease;
    auto view = s::descriptor<cugeo_geometry_cuda_cuda_result_view>(); auto d = s::descriptor<cugeo_geometry_cuda_diagnostic>();
    s::check(cugeo_geometry_cuda_result_borrow_device(out.get(), f.stream, &view, lease.out(), &d), d);
    maps.release(); f.left.reset(); f.right.reset(); f.context.reset();
    compare(out.get(), op, rows, rows, lm, rm); out.reset();
    uint8_t *values = nullptr, *validity = nullptr;
    driver(cuMemAllocHost(reinterpret_cast<void**>(&values), 12)); validity = values+6;
    std::unique_ptr<cugeo::geometry::cuda::test_support::StreamGate> gate;
    if (stream_controls) gate = std::make_unique<cugeo::geometry::cuda::test_support::StreamGate>(
        reinterpret_cast<cudaStream_t>(f.stream));
    driver(cuMemcpyDtoHAsync(values, reinterpret_cast<CUdeviceptr>(view.values), 6, f.stream));
    driver(cuMemcpyDtoHAsync(validity, reinterpret_cast<CUdeviceptr>(view.validity), 6, f.stream));
    std::thread consumer;
    if (gate) consumer = std::thread([&] {
        gate->wait_entered(); std::this_thread::sleep_for(std::chrono::milliseconds(200)); gate->open();
    });
    s::check(lease.release(&d), d);
    if (consumer.joinable()) consumer.join();
    expect(!gate || !gate->expired(), "consumer release failed to drain");
    for (size_t i = 0; i < lm.size(); ++i) {
        const bool valid = lm[i] != UINT64_MAX && rows.rows[lm[i]].state != CUGEO_GEOMETRY_CUDA_NULL;
        expect(validity[i] == valid, "lease validity after parent release differs");
        if (valid) expect(values[i] == (op == CUGEO_GEOMETRY_CUDA_INTERSECTS ?
            h::reference_intersects(rows.rows[lm[i]], rows.rows[rm[i]]) :
            region_pair_relation_model::oracle(rows.rows[lm[i]], rows.rows[rm[i]], true)),
            "lease value after parent release differs");
    }
    driver(cuMemFreeHost(values));
    expect(allocator.live.load() == 0 && allocator.outstanding() == 0, "final lease release leaked bytes");
}

#ifndef CUGEO_GEOMETRY_CUDA_SELECTED_REGION_PAIRS_NO_MAIN
// contracts/region-pair-predicates.md: WKB is normalized before selected predicates.
void selected_region_layout_contract() {
    auto input = inputs(); Fixture f(input, input);
    Maps source({0}, {3}, f.stream); const auto selected = f.selection(source);
    auto request = s::descriptor<cugeo_geometry_cuda_cuda_geometry_overlay_desc>();
    request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION; request.count = source.count;
    request.left_rows = selected.left_rows; request.right_rows = selected.right_rows;
    request.left_rows_bytes = selected.left_rows_bytes; request.right_rows_bytes = selected.right_rows_bytes;
    request.identity.hi = 11; request.identity.lo = 12;
    request.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING; request.identity.srid = input.srid;
    request.cuda_context = f.native; request.producer_stream = f.stream;
    auto diagnostic = s::descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_geometry* geometry = nullptr;
    s::check(cugeo_geometry_cuda_geometry_overlay_device(f.context.get(), f.left.get(), f.right.get(),
        &request, &geometry, nullptr, &diagnostic), diagnostic);
    s::geometry wkb(geometry);
    auto info = s::descriptor<cugeo_geometry_cuda_geometry_info>();
    s::check(cugeo_geometry_cuda_geometry_get_info(f.context.get(), wkb.get(), &info, &diagnostic), diagnostic);
    expect(info.kind == CUGEO_GEOMETRY_CUDA_WKB, "contact producer did not exercise WKB storage");
    Maps rows({0}, {0}, f.stream); const auto query = f.selection(rows);
    for (bool reverse : {false, true}) {
        cugeo_geometry_cuda_result* raw = nullptr;
        const auto status = cugeo_geometry_cuda_evaluate_selected_region_pairs_device(f.context.get(),
            reverse ? f.right.get() : wkb.get(), reverse ? wkb.get() : f.right.get(),
            CUGEO_GEOMETRY_CUDA_INTERSECTS, &query, &raw, nullptr, &diagnostic);
        s::result out(raw);
        expect(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !raw, "selected predicate accepted WKB storage");
    }
}

// contracts/region-pair-predicates.md: host reads of control state do not grow
// with the number of refinement windows. Every occurrence is a demanded
// Intersects pair, so the unconstrained call refines in one window. An
// Intersects candidate takes about 17 batch bytes (a 16-byte candidate and a
// padded flag); a budget 11 bytes per occurrence below that call's peak
// refuses the whole and half batches, so the call halves its batch to a
// quarter or less and refines in at least 4 windows in the same attempt.
void selected_region_window_reads() {
    const auto pair = h::HostRegions({h::polygon(h::rectangle(0,0,6,6)),
                                     h::polygon(h::rectangle(1,1,2,2))});
    cugeo::geometry::cuda::test::HostAllocator allocator;
    Fixture f(pair, pair, options(), &allocator);
    const uint64_t count = 16384;
    std::vector<uint64_t> lm, rm;
    for (uint64_t i = 0; i < count; ++i) { lm.push_back(i%2); rm.push_back(1-i%2); }
    Maps maps(lm, rm, f.stream);
    const auto baseline = f.used(), live = allocator.live.load();
    uint64_t peak = 0;
    auto evaluate = [&] {
        auto stats = s::descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw = nullptr;
        allocator.peak = live;
        expect(f.run(CUGEO_GEOMETRY_CUDA_INTERSECTS, f.selection(maps), &raw, &stats) == CUGEO_GEOMETRY_CUDA_SUCCESS && raw,
               "windowed selected predicate failed");
        peak = allocator.peak.load();
        { s::result out(raw); compare(raw, CUGEO_GEOMETRY_CUDA_INTERSECTS, pair, pair, lm, rm); }
        expect(f.used() == baseline && allocator.live.load() == live, "windowed predicate leaked bytes");
        return stats.scalar_reads;
    };
    const auto whole = evaluate();
    const auto refusals = allocator.refusals.load();
    allocator.budget = peak - 11*count;
    const auto windowed = evaluate();
    allocator.budget = UINT64_MAX;
    expect(allocator.refusals.load() > refusals, "batch capacity control was not reached");
    expect(whole != 0 && windowed == whole, "host reads grew with the refinement windows: " +
           std::to_string(whole) + " whole, " + std::to_string(windowed) + " windowed");
}
void selected_region_demand_contract(uint32_t op) {
    std::vector<h::Row> many(8192, h::polygon(h::rectangle(0,0,4,4)));
    many[8189] = {CUGEO_GEOMETRY_CUDA_EMPTY,4,{}};
    many[8190] = h::polygon(h::rectangle(0,0,1e200,1e200));
    many[8191] = h::null_polygon();
    h::HostRegions large(many);
    cugeo::geometry::cuda::test::HostAllocator allocator;
    {
        Fixture f(large, large, options(), &allocator);
        const auto baseline = f.used(), live = allocator.live.load();
        allocator.budget = live + (96ull<<10);
        const std::vector<uint64_t> lm{0,UINT64_MAX,8189,8190,8191}, rm{0,0,8191,8191,0};
        Maps maps(lm, rm, f.stream);
        for (bool self : {false,true}) {
            cugeo_geometry_cuda_result* raw = nullptr;
            expect(f.run(op, f.selection(maps), &raw, nullptr, self) == CUGEO_GEOMETRY_CUDA_SUCCESS && raw,
                   "sparse demanded preparation exceeded its budget");
            s::result out(raw); compare(raw, op, large, large, lm, rm);
        }
        Maps absent({UINT64_MAX,8191}, {8190,8189}, f.stream);
        cugeo_geometry_cuda_result* raw = nullptr;
        expect(!f.run(op, f.selection(absent), &raw), "no-active preparation exceeded its budget");
        { s::result out(raw); compare(raw, op, large, large, {UINT64_MAX,8191}, {8190,8189}); }
        expect(f.used() == baseline && allocator.live.load() == live, "sparse preparation leaked bytes");
    }
    expect(!allocator.live.load() && !allocator.outstanding(), "sparse final release leaked bytes");
    allocator.budget = UINT64_MAX;
    h::Ring ring;
    for (const auto& corner : h::rectangle(0,0,4,4))
        for (unsigned repeat = 0; repeat < 205; ++repeat) ring.push_back(corner);
    h::HostRegions heavy({h::polygon(ring), h::null_polygon()});
    {
        Fixture f(heavy, heavy, options(), &allocator);
        const auto baseline = f.used(), live = allocator.live.load();
        allocator.budget = live + (80ull<<10);
        std::vector<uint64_t> lm(65,0), rm(65,0);
        lm[17] = UINT64_MAX; rm[33] = 1;
        Maps maps(lm, rm, f.stream); cugeo_geometry_cuda_result* raw = nullptr;
        expect(!f.run(op, f.selection(maps), &raw, nullptr, true), "self union preparation exceeded its budget");
        { s::result out(raw); compare(raw, op, heavy, heavy, lm, rm); }
        expect(f.used() == baseline && allocator.live.load() == live, "self preparation leaked bytes");
    }
    expect(!allocator.live.load() && !allocator.outstanding(), "self final release leaked bytes");
    allocator.budget = UINT64_MAX;
    {
        auto pair = h::HostRegions({h::polygon(h::rectangle(0,0,6,6)),
                                   h::polygon(h::rectangle(1,1,2,2))});
        Fixture f(pair, pair, options(), &allocator);
        const auto baseline = f.used(), live = allocator.live.load();
        const auto refusals = allocator.refusals.load();
        allocator.budget = live + (1ull<<20);
        std::vector<uint64_t> lm, rm;
        for (uint64_t i = 0; i < 16381; ++i) {
            lm.push_back((i >= 4095 && i < 8190) || i%4095 == 0 ? i%2 : UINT64_MAX);
            rm.push_back(1-i%2);
        }
        Maps maps(lm, rm, f.stream); cugeo_geometry_cuda_result* raw = nullptr;
        expect(!f.run(op, f.selection(maps), &raw), "device-prefix resource retry failed");
        { s::result out(raw); compare(raw, op, pair, pair, lm, rm); }
        expect(allocator.refusals.load() > refusals, "device-prefix capacity control was not reached");
        expect(f.used() == baseline && allocator.live.load() == live, "device-prefix release leaked bytes");
    }
    expect(!allocator.live.load() && !allocator.outstanding(), "device-prefix final release leaked bytes");
    std::vector<h::Row> full;
    for (unsigned i = 0; i < 65; ++i) full.push_back(h::polygon(h::rectangle(i,0,i+2,2)));
    h::HostRegions covered(full); Fixture f(covered, covered);
    std::vector<uint64_t> lm, rm;
    for (uint64_t i = 0; i < 259; ++i) { lm.push_back(i%65); rm.push_back(64-i%65); }
    Maps maps(lm, rm, f.stream);
    for (bool self : {false,true}) {
        cugeo_geometry_cuda_result* raw = nullptr;
        expect(!f.run(op, f.selection(maps), &raw, nullptr, self), "complete-coverage preparation failed");
        s::result out(raw); compare(raw, op, covered, covered, lm, rm);
    }
}

void selected_region_measure(const std::string& name, uint32_t op, bool profile) {
    const bool self = name == "self", heavy = name == "heavy" || name == "repeat";
    const uint64_t rows = name == "sparse" ? 65536 : name == "none" ? 8192 : 17;
    const uint64_t count = name == "zero" ? 0 : name == "sparse" ? 1 :
                           name == "many" ? 16381 : name == "heavy" ? 259 : 4099;
    std::vector<h::Row> l, r;
    for (uint64_t i = 0; i < rows; ++i) {
        auto ring = h::rectangle(i,0,i+2,2);
        if (heavy) {
            h::Ring expanded;
            for (const auto& point : ring) for (unsigned k = 0; k < 205; ++k) expanded.push_back(point);
            ring = std::move(expanded);
        }
        l.push_back(h::polygon(ring));
        r.push_back(name == "repeat" ? h::point(i+1,1) : h::polygon(ring));
    }
    h::HostRegions left(l), right(r);
    cugeo::geometry::cuda::test::HostAllocator allocator;
    Fixture f(left, right, options(), &allocator);
    std::vector<uint64_t> lm, rm;
    for (uint64_t i = 0; i < count; ++i) {
        const bool absent = name == "none";
        lm.push_back(absent ? UINT64_MAX : name == "repeat" || name == "sparse" ? 0 :
                     i % (name == "partial" || self ? 8 : rows));
        rm.push_back(absent ? UINT64_MAX : name == "repeat" || name == "sparse" ? 0 :
                     (count-i-1) % (name == "partial" || self ? 8 : rows));
    }
    uint64_t fingerprint = 14695981039346656037ull;
    auto mix = [&](const auto& vector) {
        const uint64_t bytes = vector.size()*sizeof(vector[0]);
        const auto* data = reinterpret_cast<const unsigned char*>(vector.data());
        const auto* length = reinterpret_cast<const unsigned char*>(&bytes);
        for (unsigned i = 0; i < sizeof(bytes); ++i) { fingerprint ^= length[i]; fingerprint *= 1099511628211ull; }
        for (uint64_t i = 0; i < bytes; ++i) { fingerprint ^= data[i]; fingerprint *= 1099511628211ull; }
    };
    for (const auto* input : {&left,&right}) {
        mix(input->coordinates); mix(input->row_parts); mix(input->part_rings);
        mix(input->ring_coordinates); mix(input->states); mix(input->families); mix(input->dimensions);
    }
    mix(lm); mix(rm);
    std::set<uint64_t> needed[2];
    for (size_t i = 0; i < lm.size(); ++i)
        if (lm[i] != UINT64_MAX && rm[i] != UINT64_MAX &&
            left.rows[lm[i]].state == CUGEO_GEOMETRY_CUDA_NONEMPTY && (self ? left : right).rows[rm[i]].state == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            needed[0].insert(lm[i]); needed[self ? 0 : 1].insert(rm[i]);
        }
    uint64_t vertices = 0;
    for (unsigned side = 0; side < (self ? 1u : 2u); ++side) {
        const auto& input = side ? right : left;
        for (const auto row : needed[side])
            vertices += input.ring_coordinates[input.part_rings[input.row_parts[row+1]]] -
                        input.ring_coordinates[input.part_rings[input.row_parts[row]]];
    }
    std::cout << "INPUT," << name << ',' << op << ",fnv1a64-native-le-lengths," << std::hex
              << fingerprint << std::dec << ',' << rows << ',' << count << ',' << self << ','
              << needed[0].size()+needed[1].size() << ',' << vertices << ',' << left.srid << ','
              << left.version << ',' << left.assurance << '\n';
    Maps maps(lm, rm, f.stream); auto q = f.selection(maps);
    const auto baseline = f.used(), live = allocator.live.load();
    if (name == "many") allocator.budget = live + (1536ull<<10);
    if (name == "fallback") allocator.budget = live + (96ull<<10);
    if (name == "self" || name == "partial") allocator.budget = live + (512ull<<10);
    for (unsigned sample = 0; sample < 5; ++sample) {
        allocator.peak = live;
        auto stats = s::descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw = nullptr;
        if (profile && sample == 4) expect(cudaProfilerStart() == cudaSuccess, "profiler capture start failed");
        const auto begin = std::chrono::steady_clock::now();
        const auto status = f.run(op, q, &raw, &stats, self);
        const auto end = std::chrono::steady_clock::now();
        if (profile && sample == 4) expect(cudaProfilerStop() == cudaSuccess, "profiler capture stop failed");
        s::result out(raw);
        if (!status) compare(raw, op, left, self ? left : right, lm, rm);
        else expect(!raw, "measurement failure published output");
        out.reset(); expect(f.used() == baseline && allocator.live.load() == live, "measurement release leaked bytes");
        const double us = std::chrono::duration<double,std::micro>(end-begin).count();
        std::cout << std::setprecision(10) << "MEASURE," << name << ',' << op << ',' << sample << ','
                  << status << ',' << us << ',' << stats.scalar_reads << ',' << stats.d2h_bytes << ','
                  << stats.d2d_bytes << ',' << stats.kernel_launches << ',' << stats.primitive_calls << ','
                  << stats.scratch_bytes << ',' << allocator.peak.load()-live << ',' << count << '\n';
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "measurement producer failed");
    }
}

int main(int argc, char** argv) {
    try {
        if (argc >= 3 && std::string(argv[1]) == "--measure") {
            const std::vector<std::string> cases{"zero","full","partial","repeat","self","heavy","sparse","none","many","fallback"};
            const std::string name = argv[2];
            expect(name == "all" || std::find(cases.begin(), cases.end(), name) != cases.end(), "unknown measurement case");
            expect(argc <= 5, "unexpected measurement arguments");
            const auto wanted = argc > 3 ? std::stoul(argv[3]) : 0;
            expect(!wanted || wanted == CUGEO_GEOMETRY_CUDA_INTERSECTS || wanted == CUGEO_GEOMETRY_CUDA_CONTAINS,
                   "unsupported measurement operation");
            const bool profile = argc > 4;
            expect(!profile || std::string(argv[4]) == "--profile", "unknown measurement flag");
            for (const auto& scenario : cases) if (name == "all" || name == scenario)
                for (uint32_t op : {CUGEO_GEOMETRY_CUDA_INTERSECTS,CUGEO_GEOMETRY_CUDA_CONTAINS})
                    if (!wanted || wanted == op) selected_region_measure(scenario, op, profile);
            return 0;
        }
        stream_controls = argc == 1;
        for (uint32_t op : {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS}) {
            selected_region_pairs_contract(op); selected_region_demand_contract(op);
        }
        selected_region_layout_contract();
        selected_region_window_reads();
        auto rows = inputs(); Fixture f(rows, rows); Maps maps({0,UINT64_MAX}, {1,0}, f.stream);
        const auto q = f.selection(maps);
        driver(cuCtxSetCurrent(nullptr)); cugeo_geometry_cuda_result* restored = nullptr;
        expect(!f.run(CUGEO_GEOMETRY_CUDA_INTERSECTS, q, &restored), "call from no current context failed");
        CUcontext current = f.native; driver(cuCtxGetCurrent(&current));
        expect(!current, "caller CUDA context was not restored");
        driver(cuCtxSetCurrent(f.native)); cugeo_geometry_cuda_result_release(restored);
        CUcontext other = nullptr; CUstream other_stream = nullptr;
        driver(cuCtxCreate(&other, nullptr, 0, 0)); driver(cuStreamCreate(&other_stream, CU_STREAM_NON_BLOCKING));
        driver(cuCtxSetCurrent(f.native)); auto foreign_stream = q; foreign_stream.producer_stream = other_stream;
        refused(f, CUGEO_GEOMETRY_CUDA_INTERSECTS, foreign_stream, CUGEO_GEOMETRY_CUDA_WRONG_OWNER);
        driver(cuStreamDestroy(other_stream)); driver(cuCtxDestroy(other)); driver(cuCtxSetCurrent(f.native));
        Fixture other_owner(rows, rows); auto d = s::descriptor<cugeo_geometry_cuda_diagnostic>();
        restored = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        expect(cugeo_geometry_cuda_evaluate_selected_region_pairs_device(f.context.get(), f.left.get(), other_owner.right.get(),
            CUGEO_GEOMETRY_CUDA_INTERSECTS, &q, &restored, nullptr, &d) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !restored,
            "foreign geometry was admitted");
        for (int fault = 0; fault < 12; ++fault) {
            auto bad = q;
            switch (fault) {
                case 0: bad.struct_size = 0; break; case 1: bad.struct_size--; break;
                case 2: bad.flags = 1; break; case 3: bad.reserved0 = 1; break;
                case 4: bad.reserved1 = 1; break; case 5: bad.reserved[3] = 1; break;
                case 6: bad.left_rows_bytes--; break; case 7: bad.right_rows = nullptr; break;
                case 8: bad.left_rows = reinterpret_cast<const uint64_t*>(maps.host); break;
                case 9: bad.left_rows = reinterpret_cast<const uint64_t*>(maps.device+4); break;
                case 10: bad.producer_stream = nullptr; break; case 11: bad.right_rows_bytes++; break;
            }
            refused(f, CUGEO_GEOMETRY_CUDA_INTERSECTS, bad, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        }
        for (unsigned word = 0; word < 4; ++word) {
            auto bad = q; bad.reserved[word] = 1; refused(f, CUGEO_GEOMETRY_CUDA_CONTAINS, bad, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        }
        for (uint32_t op : std::array<uint32_t,4>{CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_TOUCHES, 99})
            refused(f, op, q, CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        auto bad = q; bad.cuda_context = nullptr; refused(f, CUGEO_GEOMETRY_CUDA_CONTAINS, bad, CUGEO_GEOMETRY_CUDA_WRONG_OWNER);
        bad = q; bad.device_ordinal++; refused(f, CUGEO_GEOMETRY_CUDA_CONTAINS, bad, CUGEO_GEOMETRY_CUDA_WRONG_OWNER);
        bad = q; bad.count = UINT64_MAX; refused(f, CUGEO_GEOMETRY_CUDA_CONTAINS, bad, CUGEO_GEOMETRY_CUDA_CAPACITY);
        for (const auto& ids : {std::vector<uint64_t>{UINT64_MAX,UINT64_MAX}, std::vector<uint64_t>{999,0}}) {
            Maps outside(ids, {999,999}, f.stream); refused(f, CUGEO_GEOMETRY_CUDA_CONTAINS, f.selection(outside), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        }
        auto foreign = rows; foreign.srid = 3857; Fixture crs(rows, foreign);
        Maps priority({999,999}, {999,0}, crs.stream);
        restored = reinterpret_cast<cugeo_geometry_cuda_result*>(1); const auto range = crs.selection(priority);
        expect(cugeo_geometry_cuda_evaluate_selected_region_pairs_device(crs.context.get(), crs.left.get(), crs.right.get(),
            CUGEO_GEOMETRY_CUDA_CONTAINS, &range, &restored, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !restored &&
            std::string(d.message).find("occurrence 0") != std::string::npos &&
            std::string(d.message).find("left") != std::string::npos, "range precedence/left tie differs");
        for (uint64_t row : {uint64_t(0), uint64_t(12), uint64_t(13), uint64_t(14), uint64_t(15)}) {
            Maps present({row}, {row}, crs.stream); refused(crs, CUGEO_GEOMETRY_CUDA_CONTAINS, crs.selection(present), CUGEO_GEOMETRY_CUDA_CRS_MISMATCH);
        }
        Maps nulls({16,UINT64_MAX}, {0,12}, crs.stream); cugeo_geometry_cuda_result* raw = nullptr;
        expect(!crs.run(CUGEO_GEOMETRY_CUDA_CONTAINS, crs.selection(nulls), &raw), "NULL must suppress CRS");
        s::result suppressed(raw); compare(raw, CUGEO_GEOMETRY_CUDA_CONTAINS, rows, foreign, {16,UINT64_MAX}, {0,12});
        Maps empty({}, {}, crs.stream); auto zero = crs.selection(empty); zero.left_rows = zero.right_rows = nullptr;
        expect(!crs.run(CUGEO_GEOMETRY_CUDA_CONTAINS, zero, &raw), "zero demand must suppress CRS"); s::result zero_result(raw);
        compare(raw, CUGEO_GEOMETRY_CUDA_CONTAINS, rows, foreign, {}, {});
        zero.producer_stream = nullptr; refused(crs, CUGEO_GEOMETRY_CUDA_CONTAINS, zero, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        zero = crs.selection(empty); zero.left_rows_bytes = 8;
        refused(crs, CUGEO_GEOMETRY_CUDA_CONTAINS, zero, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        zero = crs.selection(empty); zero.left_rows = reinterpret_cast<const uint64_t*>(4);
        refused(crs, CUGEO_GEOMETRY_CUDA_CONTAINS, zero, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        auto unusual = rows.rows; unusual.push_back(h::polygon(h::rectangle(0,0,1e200,1e200)));
        unusual.push_back({CUGEO_GEOMETRY_CUDA_EMPTY,4,{}}); h::HostRegions guarded(unusual); Fixture demand(guarded, rows);
        Maps quiet({0,17,18}, {1,16,16}, demand.stream);
        expect(!demand.run(CUGEO_GEOMETRY_CUDA_CONTAINS, demand.selection(quiet), &raw), "NULL-suppressed family/numeric rejected");
        s::result quiet_result(raw); compare(raw, CUGEO_GEOMETRY_CUDA_CONTAINS, guarded, rows, {0,17,18}, {1,16,16});
        Maps numeric({17}, {1}, demand.stream); refused(demand, CUGEO_GEOMETRY_CUDA_CONTAINS, demand.selection(numeric), CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        Maps family({18}, {1}, demand.stream); refused(demand, CUGEO_GEOMETRY_CUDA_CONTAINS, demand.selection(family), CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        Fixture family_crs(guarded, foreign); Maps unsupported({18}, {12}, family_crs.stream);
        refused(family_crs, CUGEO_GEOMETRY_CUDA_CONTAINS, family_crs.selection(unsupported), CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        expect(!demand.run(CUGEO_GEOMETRY_CUDA_CONTAINS, demand.selection(empty), &raw), "zero domain evaluated a bad row");
        s::result no_demand(raw);
        auto cap = options(); cap.output_rows = 1; Fixture bounded(rows, rows, cap);
        Maps over({0,0}, {1,1}, bounded.stream); refused(bounded, CUGEO_GEOMETRY_CUDA_CONTAINS, bounded.selection(over), CUGEO_GEOMETRY_CUDA_CAPACITY);
        Maps invalid({UINT64_MAX,999}, {999,UINT64_MAX}, bounded.stream);
        for (uint32_t op : {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS})
            refused(bounded, op, bounded.selection(invalid), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        cugeo::geometry::cuda::test::HostAllocator allocator;
        {
            Fixture allocated(rows, rows, options(), &allocator); Maps selected({0}, {1}, allocated.stream);
            allocator.budget = allocator.live.load();
            refused(allocated, CUGEO_GEOMETRY_CUDA_CONTAINS, allocated.selection(selected), CUGEO_GEOMETRY_CUDA_CAPACITY);
            allocator.refusal = CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
            refused(allocated, CUGEO_GEOMETRY_CUDA_CONTAINS, allocated.selection(selected), CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
            allocator.budget = UINT64_MAX; allocator.refusal = CUGEO_GEOMETRY_CUDA_CAPACITY;
            expect(!allocated.run(CUGEO_GEOMETRY_CUDA_CONTAINS, allocated.selection(selected), &raw), "allocator recovery failed");
            s::result recovered(raw); recovered.reset();
        }
        expect(allocator.live.load() == 0 && allocator.outstanding() == 0, "final allocator release leaked bytes");
        if (argc == 1) {
            Maps delayed({UINT64_MAX,UINT64_MAX}, {UINT64_MAX,UINT64_MAX}, f.stream);
            driver(cuStreamSynchronize(f.stream));
            cugeo::geometry::cuda::test_support::StreamGate gate(reinterpret_cast<cudaStream_t>(f.stream));
            delayed.host[0] = 0; delayed.host[1] = 1; delayed.host[2] = 1; delayed.host[3] = 0;
            delayed.write(f.stream);
            std::thread opener([&] { gate.wait_entered(); std::this_thread::sleep_for(std::chrono::milliseconds(200)); gate.open(); });
            const auto status = f.run(CUGEO_GEOMETRY_CUDA_CONTAINS, f.selection(delayed), &raw); opener.join();
            s::result produced(raw); expect(!status && !gate.expired(), "delayed producer failed");
            compare(raw, CUGEO_GEOMETRY_CUDA_CONTAINS, rows, rows, {0,1}, {1,0});
        }
        std::cout << "selected Region occurrence checks=" << occurrences << " PASS\n"; return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
#endif
