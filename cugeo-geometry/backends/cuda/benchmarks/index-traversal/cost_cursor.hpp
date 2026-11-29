// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: driving one corpus shape's region-pair cursors through the public SDK
// for the candidate benchmarks: device 0's primary context, its run
// attributes and its measured copy bandwidth, the measurement context, an uploaded shape that prepares a
// fresh index pair and its request on demand, and one cursor created,
// drained page by page and synchronized, timed from create to that sync.
// CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE is set to the cursor's knob before its
// create, or unset for production selection; the SDK reads it at each create.
// Does not own: the corpus (cost_corpus.hpp), the allocator configurations
// (cost_allocators.hpp), the grids' arms or their output.

#include "cost_corpus.hpp"

#include <cuda.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cost_cursor {

using region_pair_fixture::call;
using region_pair_fixture::descriptor;
using region_pair_fixture::expect;
using Clock = std::chrono::steady_clock;
using Pairs = std::vector<std::pair<uint64_t, uint64_t>>;
template <class T>
using Owned = std::unique_ptr<T, void (*)(T*)>;

constexpr uint64_t kRows = uint64_t{1} << 20;  // output_rows and every page's capacity

inline const char* strategy_name(cugeo_geometry_cuda_candidate_strategy ran) {
    switch (ran) {
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE: return "none";
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH: return "binary_bvh";
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR: return "packed_str";
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE: return "quadtree";
        default: return "unknown";
    }
}
inline const char* decline_name(cugeo_geometry_cuda_candidate_decline decline) {
    switch (decline) {
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE: return "none";
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE: return "nonfinite";
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY: return "capacity";
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_EMPTY: return "empty";
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_DEGENERATE_EXTENT: return "degenerate_extent";
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CONSTRUCTION_FAILED: return "construction_failed";
        default: return "unknown";
    }
}

inline void driver(CUresult result, const char* what) {
    expect(result == CUDA_SUCCESS, std::string("CUDA driver call failed: ") + what);
}

// Device 0's primary context, which the SDK's contexts use.
struct Device {
    CUdevice device = 0;
    CUcontext primary = nullptr;
    Device() {
        driver(cuInit(0), "cuInit");
        driver(cuDeviceGet(&device, 0), "cuDeviceGet");
        driver(cuDevicePrimaryCtxRetain(&primary, device), "cuDevicePrimaryCtxRetain");
    }
    ~Device() { cuDevicePrimaryCtxRelease(device); }
    template <class F>
    void in(F f, const char* what) {
        driver(cuCtxPushCurrent(primary), "cuCtxPushCurrent");
        const CUresult result = f();
        CUcontext popped = nullptr;
        cuCtxPopCurrent(&popped);
        driver(result, what);
    }
    void synchronize() {
        in([] { return cuCtxSynchronize(); }, "cuCtxSynchronize");
    }
    uint64_t free_bytes() {
        size_t free = 0, total = 0;
        in([&] { return cuMemGetInfo(&free, &total); }, "cuMemGetInfo");
        return free;
    }
    // The attribute, or -1 when the driver does not report it.
    int64_t attribute(CUdevice_attribute a) const {
        int value = 0;
        return cuDeviceGetAttribute(&value, a, device) == CUDA_SUCCESS ? value : -1;
    }
};

// The measured device-to-device copy bandwidth in bytes per second: 2 * 256
// MiB (each byte read once and written once) over the median of 11
// cuMemcpyDtoDAsync copies of 256 MiB on the null stream, each timed between
// two CUDA events, after one untimed copy.
inline uint64_t copy_bandwidth(Device& d) {
    constexpr uint64_t kCopyBytes = uint64_t{1} << 28;
    constexpr int kCopyReps = 11;
    struct Scope {
        CUdeviceptr from = 0, to = 0;
        CUevent marks[kCopyReps + 1]{};
        explicit Scope(CUcontext c) { driver(cuCtxPushCurrent(c), "cuCtxPushCurrent"); }
        ~Scope() {
            for (auto mark : marks)
                if (mark) cuEventDestroy(mark);
            if (to) cuMemFree(to);
            if (from) cuMemFree(from);
            CUcontext popped = nullptr;
            cuCtxPopCurrent(&popped);
        }
    } s(d.primary);
    driver(cuMemAlloc(&s.from, kCopyBytes), "cuMemAlloc");
    driver(cuMemAlloc(&s.to, kCopyBytes), "cuMemAlloc");
    driver(cuMemsetD8Async(s.from, 0x5a, kCopyBytes, nullptr), "cuMemsetD8Async");
    for (auto& mark : s.marks) driver(cuEventCreate(&mark, CU_EVENT_DEFAULT), "cuEventCreate");
    driver(cuMemcpyDtoDAsync(s.to, s.from, kCopyBytes, nullptr), "cuMemcpyDtoDAsync");
    driver(cuEventRecord(s.marks[0], nullptr), "cuEventRecord");
    for (int i = 1; i <= kCopyReps; ++i) {
        driver(cuMemcpyDtoDAsync(s.to, s.from, kCopyBytes, nullptr), "cuMemcpyDtoDAsync");
        driver(cuEventRecord(s.marks[i], nullptr), "cuEventRecord");
    }
    driver(cuEventSynchronize(s.marks[kCopyReps]), "cuEventSynchronize");
    std::vector<float> ms(kCopyReps);
    for (int i = 0; i < kCopyReps; ++i)
        driver(cuEventElapsedTime(&ms[i], s.marks[i], s.marks[i + 1]), "cuEventElapsedTime");
    std::nth_element(ms.begin(), ms.begin() + kCopyReps / 2, ms.end());
    const double seconds = ms[kCopyReps / 2] * 1e-3;
    expect(seconds > 0, "a timed device-to-device copy took no time");
    return uint64_t(2.0 * double(kCopyBytes) / seconds);
}

inline std::string json_string(const std::string& json, const std::string& key) {
    auto at = json.find("\"" + key + "\"");
    expect(at != std::string::npos, "the build contract has no " + key);
    at = json.find('"', json.find(':', at) + 1) + 1;
    return json.substr(at, json.find('"', at) - at);
}

// Compute processes other than this one, or empty without nvidia-smi.
inline std::string other_processes() {
    FILE* pipe = popen("nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null", "r");
    if (!pipe) return "";
    int count = 0;
    char line[128];
    while (std::fgets(line, sizeof(line), pipe))
        count += std::atol(line) > 0 && std::atol(line) != long(getpid());
    return pclose(pipe) == 0 ? std::to_string(count) : "";
}

// `<prefix> key=value` lines to `out`: the driver attributes, the derived bandwidth,
// lanes and L2, recorded diagnostics, build identity and context options.
inline void print_run(std::ostream& out, const Device& d, const char* prefix) {
    const auto* sdk_contract = cugeo_geometry_cuda_contract_digest();
    expect(sdk_contract && std::strcmp(sdk_contract, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) == 0,
           "cugeo-geometry-cuda public contract mismatch");
    const auto put = [&](const char* key, const auto& value) {
        out << prefix << ' ' << key << '=' << value << '\n';
    };
    const auto read = [&](CUdevice_attribute a, const char* key) {
        const auto value = d.attribute(a);
        expect(value >= 0, std::string("the driver does not report ") + key);
        put(key, value);
        return uint64_t(value);
    };
    const uint64_t clock = read(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, "memory_clock_rate_khz");
    const uint64_t bus = read(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, "global_memory_bus_width_bits");
    const uint64_t sms = read(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, "multiprocessor_count");
    const uint64_t threads =
        read(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, "max_threads_per_multiprocessor");
    const uint64_t l2 = read(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, "l2_cache_bytes");
    put("bandwidth_bytes_per_second", 2 * clock * 1000 * bus / 8);
    put("lanes", sms * threads);
    put("l2_bytes", l2);
    put("compute_capability", std::to_string(d.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)) +
                                  "." +
                                  std::to_string(d.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)));
    const std::pair<CUdevice_attribute, const char*> recorded[] = {
        {CU_DEVICE_ATTRIBUTE_CLOCK_RATE, "clock_rate_khz"},
        {CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO, "fp32_fp64_ratio"},
        {CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, "persisting_l2_bytes"},
        {CU_DEVICE_ATTRIBUTE_INTEGRATED, "integrated"},
        {CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, "pageable_memory_access"},
        {CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, "concurrent_managed_access"},
        {CU_DEVICE_ATTRIBUTE_NUMA_CONFIG, "numa_config"},
        {CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, "cooperative_launch"}};
    for (const auto& [a, key] : recorded) put(key, d.attribute(a));
    char name[256]{};
    driver(cuDeviceGetName(name, sizeof(name), d.device), "cuDeviceGetName");
    std::string device_name(name);
    for (auto& c : device_name) c = c == ',' ? ' ' : c;
    put("device_name", device_name);
    int version = 0;
    driver(cuDriverGetVersion(&version), "cuDriverGetVersion");
    put("driver_version", version);
    auto info = descriptor<cugeo_geometry_cuda_build_info_t>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_build_info(CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP, &info, &diagnostic), diagnostic, "build info");
    const std::string contract = info.build_contract_json;
    put("source_sha256", json_string(contract, "kernel_source_sha256"));
    put("build_sha256", json_string(contract, "build_sha256"));
    put("cuda_compiler", json_string(contract, "cuda_compiler"));
    put("other_compute_processes", other_processes());
    put("owned_device_bytes", UINT64_MAX);
    put("output_rows", kRows);
}

// The measurement context, with `allocator` as its device allocator (null:
// none) and no pinned allocator.
inline Owned<cugeo_geometry_cuda_context> make_context(const cugeo_geometry_cuda_device_allocator* allocator = nullptr) {
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.device_allocator = allocator;
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = UINT64_MAX;
    options.host_output_bytes = uint64_t{1} << 26;
    options.output_rows = kRows;
    options.point_tile = uint64_t{1} << 16;
    options.work_per_launch = uint64_t{1} << 20;
    cugeo_geometry_cuda_context* context = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic, "context create");
    return {context, cugeo_geometry_cuda_context_release};
}

inline Owned<cugeo_geometry_cuda_geometry> upload(cugeo_geometry_cuda_context* c, const cost_corpus::Column& column,
                                    uint64_t version) {
    cugeo_geometry_cuda_geometry* out = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto geometry = column.geometry(version);
    call(cugeo_geometry_cuda_geometry_upload(c, &geometry, &out, &diagnostic), diagnostic, "geometry upload");
    return {out, cugeo_geometry_cuda_geometry_release};
}

inline Owned<cugeo_geometry_cuda_index> prepare(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* g, uint64_t rows) {
    auto group_keys = descriptor<cugeo_geometry_cuda_group_keys>();
    group_keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
    group_keys.rows = rows;
    cugeo_geometry_cuda_index* out = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_index_prepare(c, g, &group_keys, &out, nullptr, &diagnostic), diagnostic,
         "index prepare");
    return {out, cugeo_geometry_cuda_index_release};
}

inline cugeo_geometry_cuda_index_info info_of(cugeo_geometry_cuda_index* index) {
    auto info = descriptor<cugeo_geometry_cuda_index_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_index_get_info(index, &info, &diagnostic), diagnostic, "index info");
    return info;
}

// A freshly prepared right index and, unless the shape is a self-join, left index.
struct Indexes {
    Owned<cugeo_geometry_cuda_index> right, left;
    cugeo_geometry_cuda_index* l() const { return left ? left.get() : right.get(); }
};

// One shape's columns uploaded once into its own measurement context, whose
// device allocator is `allocator` (null: none).
struct Uploaded {
    const cost_corpus::Shape& shape;
    const cost_corpus::Data& data;
    const cugeo_geometry_cuda_device_allocator* allocator = nullptr;
    Owned<cugeo_geometry_cuda_context> context = make_context(allocator);
    Owned<cugeo_geometry_cuda_geometry> right = upload(context.get(), data.right, 71);
    Owned<cugeo_geometry_cuda_geometry> left = shape.probe == cost_corpus::Probe::Self
                                     ? Owned<cugeo_geometry_cuda_geometry>(nullptr, cugeo_geometry_cuda_geometry_release)
                                     : upload(context.get(), data.left, 72);
    cugeo_geometry_cuda_context* c() const { return context.get(); }
    Indexes fresh() const {
        return {prepare(c(), right.get(), shape.n),
                left ? prepare(c(), left.get(), shape.q)
                     : Owned<cugeo_geometry_cuda_index>(nullptr, cugeo_geometry_cuda_index_release)};
    }
    cugeo_geometry_cuda_region_pair_request request(const Indexes& ix) const {
        auto out = descriptor<cugeo_geometry_cuda_region_pair_request>();
        const auto l = info_of(ix.l()), r = info_of(ix.right.get());
        out.operation = shape.operation;
        out.key_relation = shape.key;
        out.left_count = shape.q;
        out.radius = shape.operation == CUGEO_GEOMETRY_CUDA_DWITHIN ? data.radius : 0;
        out.expected_left_identity = l.region_identity;
        out.expected_right_identity = r.region_identity;
        if (shape.key == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING)
            out.expected_key_version_hi = l.key_version_hi,
            out.expected_key_version_lo = l.key_version_lo;
        return out;
    }
};

// The work a cursor's create and every next report in their cugeo_geometry_cuda_stats.
struct Work {
    uint64_t kernel_launches = 0, primitive_calls = 0, scalar_reads = 0, d2h_bytes = 0;
};

struct Run {
    uint64_t create_ns, total_ns, peak_growth = 0;
    cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry;
    Work work{};
};

// Calls each(left, right) for every pair of `page`, read back to the host.
template <class Each>
void read_pairs(cugeo_geometry_cuda_result* page, Each&& each) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto info = descriptor<cugeo_geometry_cuda_result_info>();
    call(cugeo_geometry_cuda_result_get_info(page, &info, &diagnostic), diagnostic, "page info");
    std::vector<uint64_t> l(info.length), r(info.length);
    call(cugeo_geometry_cuda_result_copy_pairs_host(page, l.data(), r.data(), l.size(), &diagnostic), diagnostic,
         "copy pairs");
    for (uint64_t i = 0; i < l.size(); ++i) each(l[i], r[i]);
}

// One cursor with CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE set to `knob`, or unset when
// it is null, drained page by page; on_page(page) runs on every page, inside
// t_total, before the page is released. t_create times the create; t_total
// the create, every page drained and the device synchronized. peak_growth is,
// over the create and every next, the largest planned_peak - runtime_baseline
// of its cugeo_geometry_cuda_stats; work their sum.
template <class OnPage>
Run cursor_pages(Device& device, cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
                 const cugeo_geometry_cuda_region_pair_request& request, const char* knob, OnPage&& on_page) {
    expect((knob ? setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", knob, 1)
                 : unsetenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE")) == 0,
           "candidate evidence knob");
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* raw = nullptr;
    uint64_t peak_growth = 0;
    Work work;
    const auto grew = [&](const cugeo_geometry_cuda_stats& stats) {
        work.kernel_launches += stats.kernel_launches;
        work.primitive_calls += stats.primitive_calls;
        work.scalar_reads += stats.scalar_reads;
        work.d2h_bytes += stats.d2h_bytes;
        if (stats.planned_peak > stats.runtime_baseline)
            peak_growth = std::max(peak_growth, stats.planned_peak - stats.runtime_baseline);
    };
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    const auto start = Clock::now();
    call(cugeo_geometry_cuda_region_pair_cursor_create(c, left, right, &request, &raw, &stats, &diagnostic),
         diagnostic, "region-pair cursor create");
    const auto created = Clock::now();
    grew(stats);
    Owned<cugeo_geometry_cuda_region_pair_cursor> owned(raw, cugeo_geometry_cuda_region_pair_cursor_release);
    for (;;) {
        auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_info(raw, &info, &diagnostic), diagnostic, "cursor info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        cugeo_geometry_cuda_result* page = nullptr;
        stats = descriptor<cugeo_geometry_cuda_stats>();
        call(cugeo_geometry_cuda_region_pair_cursor_next(raw, kRows, &page, &stats, &diagnostic), diagnostic,
             "region-pair cursor next");
        Owned<cugeo_geometry_cuda_result> result(page, cugeo_geometry_cuda_result_release);
        grew(stats);
        on_page(page);
    }
    device.synchronize();
    const auto end = Clock::now();
    Run out{uint64_t(std::chrono::nanoseconds(created - start).count()),
            uint64_t(std::chrono::nanoseconds(end - start).count()), peak_growth,
            descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>()};
    call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(raw, &out.telemetry, &diagnostic), diagnostic,
         "telemetry");
    out.work = work;
    return out;
}

// cursor_pages, its pairs appended to `bag` if given. A bag's readback
// falls inside t_total, so a timed cursor passes none.
inline Run cursor(Device& device, cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
                  const cugeo_geometry_cuda_region_pair_request& request, const char* knob, Pairs* bag) {
    return cursor_pages(device, c, left, right, request, knob, [&](cugeo_geometry_cuda_result* page) {
        if (bag) read_pairs(page, [&](uint64_t l, uint64_t r) { bag->emplace_back(l, r); });
    });
}

}  // namespace cost_cursor
