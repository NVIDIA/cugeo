// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The box facts index preparation reduces (contracts/candidate-index-selection.md,
// "Guards"; cugeo_geometry_cuda_prepared_view's box_facts) equal, bit for bit, the facts
// reduction over the prepared view's rows (cugeo_geometry_cuda_cpp_region_pair_box_facts),
// as a reduction of all rows but the first equals the frozen one over the
// same rows; and they equal an oracle
// computed from the input coordinates: the count and bounds of the NONEMPTY
// rows with vertices, and how many of their boxes reach the binary32 clamp.
// An index without rows carries none. Both also equal a binary64-accumulator
// reduction frozen below: the counts bit for bit, the bounds by value; also
// at a size whose CUB grid follows the partial kernel's occupancy.
#include "runtime/query_internal.h"
#include "device/region_pair_facts.h"
#include "device/region_pair_reach.cuh"
#include "fragments/prepared_view.h"
#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using cugeo_geometry_cuda::runtime::RunContext;
using cugeo_geometry_cuda::runtime::RunScope;
using sx::check;
#include "sanitizer_budget.h"

namespace proof {
using Facts = cugeo_geometry_cuda_region_pair_box_facts;
uint64_t checks = 0;
void expect(bool value, const std::string& why) {
    ++checks;
    if (!value) throw std::runtime_error(why);
}

// The binary32 bound of x rounded outward, clamped to +-FLT_MAX.
float directed(double x, bool upper) {
    const auto clamped = std::max(-double(FLT_MAX), std::min(double(FLT_MAX), x));
    float rounded = static_cast<float>(clamped);
    if (upper ? double(rounded) < clamped : double(rounded) > clamped)
        rounded = std::nextafter(rounded, upper ? INFINITY : -INFINITY);
    return rounded;
}

// The facts reduction of cugeo_geometry_cuda_cpp_region_pair_box_facts with a binary64
// accumulator (device/region_pair_facts.h). Frozen: it must not follow the
// product.
namespace frozen {
using cugeo_geometry_cuda::geometry::Box;

constexpr Facts kNone{INFINITY, INFINITY, -INFINITY, -INFINITY, 0, 0};

struct RowFacts {
    cugeo_geometry_cuda_prepared_view view;
    uint64_t first;
    __device__ Facts operator()(uint64_t i) const {
        const auto row = first + i;
        const auto b = static_cast<const Box*>(view.bounds)[row];
        if (view.regions.states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY || !cugeo_geometry_cuda::geometry::present(b))
            return kNone;
        return {b.xmin, b.ymin, b.xmax, b.ymax, 1, cugeo_geometry_cuda::distance::clamped(b) ? 1u : 0u};
    }
};

struct Combine {
    __device__ Facts operator()(const Facts& a, const Facts& b) const {
        return {fmin(a.xmin, b.xmin), fmin(a.ymin, b.ymin), fmax(a.xmax, b.xmax),
                fmax(a.ymax, b.ymax), a.rows + b.rows, a.clamped + b.clamped};
    }
};

Facts facts(const cugeo_geometry_cuda_prepared_view& view, uint64_t first, uint64_t count, cudaStream_t stream) {
    const auto rows =
        cuda::transform_iterator(cuda::counting_iterator<uint64_t>{0}, RowFacts{view, first});
    Facts* out = nullptr;
    void* scratch = nullptr;
    size_t bytes = 0;
    check(cub::DeviceReduce::Reduce(scratch, bytes, rows, out, count, Combine{}, kNone, stream));
    check(cudaMalloc(&out, sizeof(Facts)));
    check(cudaMalloc(&scratch, bytes));
    check(cub::DeviceReduce::Reduce(scratch, bytes, rows, out, count, Combine{}, kNone, stream));
    Facts host{};
    check(cudaMemcpyAsync(&host, out, sizeof(Facts), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    cudaFree(scratch), cudaFree(out);
    return host;
}
}  // namespace frozen

enum class Kind { mixed, empty, unclamped };

// Rows of one closed four-vertex ring each, at a fixed seed: every ninth row
// NULL and every ninth EMPTY, the others boxes of mixed magnitudes, every
// thirteenth reaching past FLT_MAX unless `unclamped`; all EMPTY when
// `empty`; and `oracle` their facts.
struct Rows {
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::vector<uint8_t> states, families, dimensions, valid;
    std::vector<int64_t> keys;
    Facts oracle{INFINITY, INFINITY, -INFINITY, -INFINITY, 0, 0};
    Rows(uint64_t n, Kind kind) {
        std::mt19937_64 random(n);
        std::uniform_real_distribution<double> unit(-1., 1.);
        for (uint64_t r = 0; r < n; ++r) {
            const uint8_t state = kind == Kind::empty ? 1 : r % 9 == 3 ? 0 : r % 9 == 4 ? 1 : 2;
            states.push_back(state), families.push_back(3), dimensions.push_back(0);
            valid.push_back(1), keys.push_back(int64_t(r));
            if (state == 2) {
                const double scale = std::ldexp(1., int(r % 41) - 20);
                double x0 = unit(random) * 1e3, y0 = unit(random) * 1e3;
                double x1 = x0 + std::fabs(unit(random)) * scale, y1 = y0 + std::fabs(unit(random)) * scale;
                if (kind == Kind::mixed && r % 13 == 5) x1 = 1e39, y0 = -1e39;
                const double ring[5][2] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}};
                for (const auto& v : ring)
                    for (double c : {v[0], v[1], 0., 0.}) coordinates.push_back(c);
                part_rings.push_back(part_rings.back() + 1);
                ring_coordinates.push_back(ring_coordinates.back() + 5);
                const float xmin = directed(x0, false), xmax = directed(x1, true);
                const float ymin = directed(y0, false), ymax = directed(y1, true);
                oracle.xmin = std::fmin(oracle.xmin, xmin), oracle.ymin = std::fmin(oracle.ymin, ymin);
                oracle.xmax = std::fmax(oracle.xmax, xmax), oracle.ymax = std::fmax(oracle.ymax, ymax);
                ++oracle.rows;
                oracle.clamped += std::fmax(std::fmax(std::fabs(xmin), std::fabs(xmax)),
                                            std::fmax(std::fabs(ymin), std::fabs(ymax))) >= FLT_MAX;
            }
            row_parts.push_back(part_rings.size() - 1);
        }
    }
    cugeo_geometry_cuda_rt_zones view() const {
        const auto n = keys.size(), parts = part_rings.size() - 1;
        return {coordinates.data(), row_parts.data(), part_rings.data(), ring_coordinates.data(),
                states.data(), families.data(), dimensions.data(), keys.data(), valid.data(), n,
                parts, parts, coordinates.size() / 4, {2, 0, 2, 0, 1, 4326}};
    }
};

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};
// Device copy of a host fixture, written on the stream the prepare waits on.
struct DeviceCopy {
    cudaStream_t stream;
    std::vector<void*> blocks;
    cugeo_geometry_cuda_rt_zones z;
    DeviceCopy(const cugeo_geometry_cuda_rt_zones& source, cudaStream_t s) : stream(s), z(source) {
        z.coordinates = copy(source.coordinates, source.vertices * 4);
        z.row_parts = copy(source.row_parts, source.rows + 1);
        z.part_rings = copy(source.part_rings, source.parts + 1);
        z.ring_coordinates = copy(source.ring_coordinates, source.rings + 1);
        z.states = copy(source.states, source.rows), z.families = copy(source.families, source.rows);
        z.dimensions = copy(source.dimensions, source.rows), z.ids = copy(source.ids, source.rows);
        z.id_valid = copy(source.id_valid, source.rows);
        check(cudaStreamSynchronize(stream));
    }
    ~DeviceCopy() {
        cudaStreamSynchronize(stream);
        for (auto* p : blocks) cudaFree(p);
    }
    template <class T> const T* copy(const T* host, uint64_t count) {
        if (!count) return host;
        void* device = nullptr;
        check(cudaMalloc(&device, count * sizeof(T)));
        blocks.push_back(device);
        check(cudaMemcpyAsync(device, host, count * sizeof(T), cudaMemcpyHostToDevice, stream));
        return static_cast<const T*>(device);
    }
};
struct Session {
    cugeo_geometry_cuda_rt_query_session* raw = nullptr;
    ~Session() {
        if (raw) cugeo_geometry_cuda_rt_release_zones(raw);
    }
};
struct DeviceFacts {
    Facts* address = nullptr;
    DeviceFacts() { check(cudaMalloc(&address, sizeof(Facts))); }
    ~DeviceFacts() { cudaFree(address); }
};

bool same_bits(const Facts& a, const Facts& b) { return !std::memcmp(&a, &b, sizeof(Facts)); }
// Counts bit for bit; bounds by value, as min and max may return either zero
// of a +0 and -0 pair.
bool frozen_equal(const Facts& a, const Facts& b) {
    return a.rows == b.rows && a.clamped == b.clamped && a.xmin == b.xmin && a.ymin == b.ymin &&
           a.xmax == b.xmax && a.ymax == b.ymax;
}

void facts_of(uint64_t n, Kind kind, bool device_input, cudaStream_t stream) {
    const std::string label = std::to_string(n) +
                              (kind == Kind::empty ? " EMPTY" : kind == Kind::unclamped ? " unclamped" : "") +
                              " rows" + (device_input ? ", device input: " : ", host input: ");
    const Rows rows(n, kind);
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(2ull << 30), 128, 32768};
    std::unique_ptr<DeviceCopy> device;
    if (device_input) device = std::make_unique<DeviceCopy>(rows.view(), stream);
    const auto input = device_input ? device->z : rows.view();
    Session session;
    cugeo_geometry_cuda_rt_query_stats stats{};
    int status;
    if (device_input) {
        uint64_t copied = 0;
        status = cugeo_geometry_cuda_rt_prepare_zones_stream(&input, &options, stream, nullptr, &session.raw, &stats, &copied);
    } else {
        RunContext context;
        RunScope scope(context);
        status = cugeo_geometry_cuda_rt_prepare_zones(&input, &options, &session.raw, &stats);
    }
    expect(!status, label + "prepare: " + cugeo_geometry_cuda_rt_query_error());
    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view), view.abi_version = 1;
    expect(!cugeo_geometry_cuda_cpp_get_prepared_view(session.raw, &view), label + "no prepared view");
    if (!n) {
        expect(!view.box_facts, label + "an index without rows carries facts");
        return;
    }
    expect(view.box_facts, label + "the prepared view carries no facts");
    const auto* prepared = static_cast<const Facts*>(view.box_facts);
    DeviceFacts alone, most;
    // The scratch a reduction needs depends on its row count, not only
    // growing with it, so each count is queried and the largest kept.
    size_t bytes = 0;
    for (const uint64_t count : {n, n - 1}) {
        size_t needed = 0;
        expect(!cugeo_geometry_cuda_cpp_region_pair_box_facts(&view, 0, count, nullptr, nullptr, &needed, stream),
               label + "facts scratch query");
        bytes = std::max(bytes, needed);
    }
    void* scratch = nullptr;
    check(cudaMalloc(&scratch, bytes));
    expect(!cugeo_geometry_cuda_cpp_region_pair_box_facts(&view, 0, n, alone.address, scratch, &bytes, stream) &&
               !cugeo_geometry_cuda_cpp_region_pair_box_facts(&view, 1, n - 1, most.address, scratch, &bytes, stream),
           label + "facts reduction");
    Facts host[3]{};
    check(cudaMemcpyAsync(host, prepared, sizeof(Facts), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(host + 1, alone.address, sizeof(Facts), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(host + 2, most.address, sizeof(Facts), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    cudaFree(scratch);
    const auto& facts = host[0];
    expect(same_bits(facts, host[1]), label + "the prepared facts differ from the facts reduction");
    expect(frozen_equal(facts, frozen::facts(view, 0, n, stream)),
           label + "the prepared facts differ from the frozen binary64 reduction");
    expect(frozen_equal(host[2], frozen::facts(view, 1, n - 1, stream)),
           label + "the reduction of all rows but the first differs from the frozen binary64 "
                   "reduction");
    const auto& o = rows.oracle;
    expect(facts.rows == o.rows && facts.clamped == o.clamped,
           label + std::to_string(facts.rows) + " rows and " + std::to_string(facts.clamped) +
               " clamped against " + std::to_string(o.rows) + " and " + std::to_string(o.clamped));
    expect(facts.xmin == o.xmin && facts.ymin == o.ymin && facts.xmax == o.xmax && facts.ymax == o.ymax,
           label + "the facts' bounds differ from the rows' union");
}

void run() {
    Stream stream;
    // One row, a single tile, and several tiles of the reduction.
    for (bool device_input : {false, true}) {
        for (uint64_t n : {0, 1, 7, 1500, 20001}) facts_of(n, Kind::mixed, device_input, stream.value);
        facts_of(5, Kind::empty, device_input, stream.value);
    }
    // CUB's grid is min(tiles of 256 rows, 5 x SMs x resident blocks per SM):
    // a size whose grid is the occupancy bound for any kernel the SM holds.
    int sms = 0, threads = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    check(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, 0));
    const uint64_t occupied = std::max<uint64_t>(1ull << 20, 5ull * sms * threads + 1);
    for (bool device_input : {false, true})
        facts_of(occupied, Kind::unclamped, device_input, stream.value);
    std::cout << "{\"passed\":true,\"assertions\":" << checks << ",\"qualification\":false}\n";
}
}  // namespace proof
int main() {
    try {
        check(cudaSetDevice(0));
        check(cudaFree(nullptr));
        proof::run();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
