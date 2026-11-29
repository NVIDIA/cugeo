// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: cugeo_geometry_cuda_point_dwithin_passes, the comparison of three passes of
// one point/region ST_DWithin over the same inputs (point_dwithin_corpus.hpp):
//   point_region: cugeo_geometry_cuda_pair_cursor over the Point column and the prepared
//     Region index, as the provider selects its path
//     (select_point_dwithin_range, src/index/selection.h);
//   binary_bvh, packed_str: cugeo_geometry_cuda_region_pair_cursor with the Point column's
//     own prepared index on its left and the Region index on its right, the
//     strategy forced by CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE.
// Every cell's columns are uploaded once into one measurement context under
// the allocator configuration --allocators names (cost_allocators.hpp:
// none, or pooled-device with one PooledDevice per cell, whose reserve is
// released before every cold cursor, as cugeo-geometry-cudf releases it after each
// execution; the run fails when the uploaded columns hold none of the pool).
// Each pass first runs one untimed check over a
// fresh Region index, then --reps repetitions in rotated pass order, each
// a fresh untimed Region index, a timed cold cursor and a timed warm cursor
// on the same indexes. Cold: point_region creates its cursor on the fresh
// Region index, so it includes any overlay its selection builds there; the
// region-pair passes also prepare the Point index inside the timed interval,
// and packed_str builds its overlay of the Region index in its create. Warm:
// the indexes and every overlay built by the cold cursor are held. Each
// timed interval ends after every page is drained and the device
// synchronized.
// Every page of a timed cursor is fingerprinted on the device, inside its
// timed interval, by one CUB reduction on a consumer stream through a rows
// lease, into the page's slot of a device array, and released at once; the
// slots are read back and summed after the interval ends.
// Checks, any failure exits 1: a region-pair cursor's telemetry reports the
// forced strategy; point_region's check bag is nonempty and, on the smoke
// grid, equal to the host oracle of point_dwithin_corpus.hpp; the bag of every
// other check run equals point_region's check bag (on the smoke grid row by
// row; elsewhere by its fingerprint: the count and two order-independent
// 64-bit sums of hashed pairs); every check run's device fingerprint equals
// its host one; every timed cursor's device fingerprint equals
// point_region's check bag's. No timing is asserted.
// stdout: PIP_RUN key=value lines (the driver attributes, measured copy
// bandwidth, build identity, context options, grid, allocators and reps),
// one PIP_COLUMNS line, one PIP_ROW CSV line per timed cursor (t_ns is
// t_prepare_ns + t_total_ns), and per cell, pass and regime one PIP_CELL
// line: the median, min and max t_ns over the repetitions, and the median,
// min and max over the repetitions of the pass's t_ns over point_region's
// t_ns of the same repetition and regime.
// --n, --q and --radii keep only the cells whose n, q or radius in median
// sides is in the comma-separated list, so a grid splits into windows; a
// listed value no selected cell holds fails the run.
// Does not own: the cells (point_dwithin_corpus.hpp), the measurement context
// and region-pair cursor driver (cost_cursor.hpp).

#include "cost_allocators.hpp"
#include "cost_cursor.hpp"
#include "point_dwithin_corpus.hpp"

#include "device/segments/primitives.cuh"

#include <cub/device/device_reduce.cuh>
#include <cugeo/geometry/cuda/cuda_interop/leases.h>

#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace cost_cursor;
using point_dwithin_corpus::Cell;

struct Pass {
    const char* name;
    const char* knob;  // null: the point/region cursor
    cugeo_geometry_cuda_candidate_strategy ran;
};
constexpr Pass kPasses[] = {{"point_region", nullptr, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE},
                            {"binary_bvh", "binary_bvh", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH},
                            {"packed_str", "packed_str", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR}};
constexpr size_t kPassCount = std::size(kPasses);

const char* branch_name(cugeo_geometry_cuda_point_region_branch branch) {
    switch (branch) {
        case CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC: return "dwithin_dynamic";
        case CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_MORTON_RANGE: return "dwithin_morton_range";
        case CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS: return "dwithin_point_groups";
        default: return "other";
    }
}

__host__ __device__ uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// A pair bag's fingerprint: its count and two order-independent sums of
// hashed pairs. A different bag of the same count matches it by chance with
// probability about 2^-128.
struct Print {
    uint64_t count = 0, sum = 0, mixed = 0;

    __host__ __device__ static Print of(uint64_t l, uint64_t r) {
        const uint64_t h = mix(mix(l + 0x9e3779b97f4a7c15ull) ^ r);
        return {1, h, mix(h ^ 0x5851f42d4c957f2dull)};
    }
    __host__ __device__ Print operator+(const Print& o) const {
        return {count + o.count, sum + o.sum, mixed + o.mixed};
    }
    bool operator==(const Print& o) const {
        return count == o.count && sum == o.sum && mixed == o.mixed;
    }
};

// A pair bag's fingerprint and, when `exact`, its pairs, sorted by sorted().
struct Bag {
    bool exact;
    Print print{};
    Pairs pairs{};

    void add(uint64_t l, uint64_t r) {
        print = print + Print::of(l, r);
        if (exact) pairs.emplace_back(l, r);
    }
    Bag& sorted() {
        std::sort(pairs.begin(), pairs.end());
        return *this;
    }
};

struct PairPrint {
    const uint64_t *left, *right;
    __device__ Print operator()(uint64_t i) const { return Print::of(left[i], right[i]); }
};
struct Add {
    __device__ Print operator()(const Print& a, const Print& b) const { return a + b; }
};

// Fingerprints result pages on the device: each page's Print into its own
// slot, ordered on one consumer stream, with temporary storage sized once for
// a page of kRows pairs. The device memory is allocated at construction.
class DevicePrint {
    static constexpr uint64_t kSlots = 4096;
    // The workspace segments::cub_call takes, serving the storage held here.
    struct Workspace {
        void* storage;
        size_t bytes;
        cudaStream_t stream;
        uint64_t primitive_calls = 0;
        void* allocate(size_t n) {
            expect(n <= bytes, "a page's reduction needs more storage than a page of kRows pairs");
            return storage;
        }
        void release(void*) {}
    };
    cudaStream_t stream_ = nullptr;
    Print* slots_ = nullptr;
    void* temp_ = nullptr;
    size_t temp_bytes_ = 0;
    uint64_t pages_ = 0;

    static void runtime(cudaError_t status, const char* what) {
        expect(status == cudaSuccess, std::string("CUDA runtime call failed: ") + what);
    }
    cudaError_t reduce(const uint64_t* l, const uint64_t* r, uint64_t n, Print* out, void* temp,
                       size_t& bytes) {
        return cub::DeviceReduce::TransformReduce(temp, bytes, cuda::counting_iterator<uint64_t>(0),
                                                  out, n, Add{}, PairPrint{l, r}, Print{}, stream_);
    }

  public:
    DevicePrint() {
        runtime(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
        runtime(cudaMalloc(&slots_, kSlots * sizeof(Print)), "cudaMalloc");
        runtime(reduce(nullptr, nullptr, kRows, slots_, nullptr, temp_bytes_), "reduction sizing");
        runtime(cudaMalloc(&temp_, temp_bytes_ ? temp_bytes_ : 1), "cudaMalloc");
    }
    ~DevicePrint() {
        cudaFree(temp_);
        cudaFree(slots_);
        cudaStreamDestroy(stream_);
    }
    DevicePrint(const DevicePrint&) = delete;
    DevicePrint& operator=(const DevicePrint&) = delete;

    void restart() { pages_ = 0; }
    // Fingerprints `page` into the next slot and releases the lease, which
    // waits for the consumer stream.
    void operator()(cugeo_geometry_cuda_result* page) {
        expect(pages_ < kSlots, "a cursor emits more pages than the device fingerprint has slots");
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto view = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
        cugeo_geometry_cuda_device_lease* lease = nullptr;
        call(cugeo_geometry_cuda_result_borrow_rows_device(page, stream_, &view, &lease, &diagnostic), diagnostic,
             "borrow page rows");
        expect(view.length <= kRows, "a page holds more than kRows pairs");
        Workspace ws{temp_, temp_bytes_, stream_};
        Print* const slot = slots_ + pages_++;
        runtime(cudaError_t(cugeo_geometry_cuda::segments::cub_call(ws, [&](void* temp, size_t& bytes) {
                    return reduce(view.left_rows, view.right_rows, view.length, slot, temp, bytes);
                })),
                "page fingerprint");
        call(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic, "page lease release");
    }
    // The sum of the slots filled since restart().
    Print total() {
        std::vector<Print> host(pages_);
        runtime(cudaMemcpy(host.data(), slots_, pages_ * sizeof(Print), cudaMemcpyDeviceToHost),
                "slot readback");
        Print out;
        for (const auto& p : host) out = out + p;
        return out;
    }
};

struct Timed {
    uint64_t prepare_ns = 0, create_ns = 0, total_ns = 0, emitted = 0, candidates = 0,
             retained = 0;
    std::string ran, detail;
};

cugeo_geometry_cuda_prepared_request point_request(const Cell& cell, cugeo_geometry_cuda_index* regions, double radius) {
    const auto info = info_of(regions);
    auto out = descriptor<cugeo_geometry_cuda_prepared_request>();
    out.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    out.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    out.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    out.left_count = cell.q;
    out.expected_region_identity = info.region_identity;
    out.expected_key_version_hi = info.key_version_hi;
    out.expected_key_version_lo = info.key_version_lo;
    out.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    out.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    out.radius.scalar_validity = 1;
    out.radius.scalar_value = radius;
    out.radius.count = 1;
    return out;
}

// One point/region cursor drained page by page, timed from its create to the
// device synchronization after its last page; on_page(page) runs on every
// page, inside the timed interval, before the page is released.
template <class OnPage>
Timed point_region(Device& device, cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* regions,
                   const cugeo_geometry_cuda_prepared_request& request, OnPage&& on_page) {
    expect(unsetenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE") == 0, "candidate evidence knob");
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_pair_cursor* raw = nullptr;
    const auto start = Clock::now();
    call(cugeo_geometry_cuda_pair_cursor_create(c, points, regions, &request, &raw, nullptr, &diagnostic),
         diagnostic, "point/region cursor create");
    const auto created = Clock::now();
    Owned<cugeo_geometry_cuda_pair_cursor> owned(raw, cugeo_geometry_cuda_pair_cursor_release);
    for (;;) {
        auto info = descriptor<cugeo_geometry_cuda_pair_cursor_info>();
        call(cugeo_geometry_cuda_pair_cursor_get_info(raw, &info, &diagnostic), diagnostic, "cursor info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        cugeo_geometry_cuda_result* page = nullptr;
        call(cugeo_geometry_cuda_pair_cursor_next(raw, kRows, &page, nullptr, &diagnostic), diagnostic,
             "point/region cursor next");
        Owned<cugeo_geometry_cuda_result> result(page, cugeo_geometry_cuda_result_release);
        on_page(page);
    }
    device.synchronize();
    const auto end = Clock::now();
    auto t = descriptor<cugeo_geometry_cuda_pair_cursor_telemetry>();
    call(cugeo_geometry_cuda_pair_cursor_get_telemetry(raw, &t, &diagnostic), diagnostic, "telemetry");
    Timed out;
    out.create_ns = uint64_t(std::chrono::nanoseconds(created - start).count());
    out.total_ns = uint64_t(std::chrono::nanoseconds(end - start).count());
    out.emitted = t.emitted_pairs;
    out.candidates = t.candidate_pairs;
    out.retained = t.retained_index_bytes;
    out.ran = branch_name(t.branch);
    out.detail = "fallback=" + std::to_string(t.fallback_reason) +
                 ";point_order_pages=" + std::to_string(t.point_order_pages);
    return out;
}

// One cell's columns, uploaded once, and the indexes of one repetition.
struct Inputs {
    const Cell& cell;
    const point_dwithin_corpus::Data& data;
    const cugeo_geometry_cuda_device_allocator* allocator = nullptr;
    Owned<cugeo_geometry_cuda_context> context = make_context(allocator);
    Owned<cugeo_geometry_cuda_geometry> regions = upload(context.get(), data.regions, 71);
    Owned<cugeo_geometry_cuda_geometry> points = upload_points();

    Owned<cugeo_geometry_cuda_geometry> upload_points() {
        cugeo_geometry_cuda_geometry* out = nullptr;
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto desc = data.points(72);
        call(cugeo_geometry_cuda_geometry_upload(context.get(), &desc, &out, &diagnostic), diagnostic,
             "Point upload");
        return {out, cugeo_geometry_cuda_geometry_release};
    }
    cugeo_geometry_cuda_context* c() const { return context.get(); }
    Owned<cugeo_geometry_cuda_index> region_index() const { return prepare(c(), regions.get(), cell.n); }

    cugeo_geometry_cuda_region_pair_request pair_request(cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right) const {
        auto out = descriptor<cugeo_geometry_cuda_region_pair_request>();
        const auto l = info_of(left), r = info_of(right);
        out.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
        out.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
        out.left_count = cell.q;
        out.radius = data.radius;
        out.expected_left_identity = l.region_identity;
        out.expected_right_identity = r.region_identity;
        return out;
    }
};

// One pass's cold cursor, or its warm one when `point_index` is held, on
// `regions`; the region-pair passes prepare the Point index inside the timed
// interval when it is not held; on_page as in point_region.
template <class OnPage>
Timed run(Device& device, Inputs& in, const Pass& pass, cugeo_geometry_cuda_index* regions,
          Owned<cugeo_geometry_cuda_index>& point_index, OnPage&& on_page) {
    if (!pass.knob)
        return point_region(device, in.c(), in.points.get(), regions,
                            point_request(in.cell, regions, in.data.radius), on_page);
    Timed out;
    if (!point_index) {
        const auto start = Clock::now();
        point_index = prepare(in.c(), in.points.get(), in.cell.q);
        device.synchronize();
        out.prepare_ns = uint64_t(std::chrono::nanoseconds(Clock::now() - start).count());
    }
    const auto request = in.pair_request(point_index.get(), regions);
    const auto r =
        cursor_pages(device, in.c(), point_index.get(), regions, request, pass.knob, on_page);
    expect(r.telemetry.candidate_strategy == pass.ran,
           in.cell.name() + ": forced " + pass.knob + " but the cursor ran " +
               strategy_name(r.telemetry.candidate_strategy));
    out.create_ns = r.create_ns;
    out.total_ns = r.total_ns;
    out.emitted = r.telemetry.emitted_pairs;
    out.candidates = r.telemetry.bbox_candidate_pairs;
    out.retained = r.telemetry.retained_index_bytes;
    out.ran = strategy_name(r.telemetry.candidate_strategy);
    out.detail = std::string("decline=") + decline_name(r.telemetry.candidate_decline);
    return out;
}

void print_run(Device& d, const std::string& grid, const std::string& allocators, int reps) {
    cost_cursor::print_run(std::cout, d, "PIP_RUN");
    std::cout << "PIP_RUN copy_bandwidth_bytes_per_second=" << copy_bandwidth(d) << '\n'
              << "PIP_RUN grid=" << grid << "\nPIP_RUN allocators=" << allocators
              << "\nPIP_RUN reps=" << reps << '\n'
              << "PIP_COLUMNS,cell,n,q,distribution,radius_sides,median_side,radius,pass,ran,"
                 "detail,regime,rep,t_prepare_ns,t_create_ns,t_total_ns,t_ns,emitted_pairs,"
                 "candidate_pairs,retained_index_bytes,free_bytes\n";
}

struct Spread {
    double median, low, high;
};
Spread spread(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return {v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2, v.front(), v.back()};
}

uint64_t measure(Device& device, DevicePrint& prints, const Cell& cell, bool exact, int reps,
                 bool pooled) {
    const auto data = point_dwithin_corpus::generate(cell);
    const auto pool = pooled ? std::make_unique<cost_allocators::PooledDevice>() : nullptr;
    Inputs in{cell, data, pool ? pool->callbacks() : nullptr};
    expect(!pool || pool->used() > 0, cell.name() + ": the uploaded columns hold none of the pool");
    Bag reference{exact};
    const auto same = [&](const std::string& run, const Pass& pass, const Print& print) {
        expect(print == reference.print,
               cell.name() + ": " + run + " " + pass.name +
                   " cursor emits another pair bag than point_region (count " +
                   std::to_string(print.count) + " against " +
                   std::to_string(reference.print.count) + ")");
    };
    for (const auto& pass : kPasses) {
        const auto regions = in.region_index();
        Owned<cugeo_geometry_cuda_index> point_index(nullptr, cugeo_geometry_cuda_index_release);
        Bag bag{exact};
        prints.restart();
        run(device, in, pass, regions.get(), point_index, [&](cugeo_geometry_cuda_result* page) {
            prints(page);
            read_pairs(page, [&](uint64_t l, uint64_t r) { bag.add(l, r); });
        });
        expect(prints.total() == bag.print, cell.name() + ": " + pass.name +
                                                "'s device fingerprint differs from its host one");
        bag.sorted();
        if (pass.knob) {
            same("the check", pass, bag.print);
            expect(bag.pairs == reference.pairs, cell.name() + ": the check " + pass.name +
                                                     " cursor emits other pairs than point_region");
            continue;
        }
        expect(bag.print.count > 0,
               cell.name() + ": point_region emits no pair, so the bags compare nothing");
        expect(!exact || bag.pairs == point_dwithin_corpus::oracle(data),
               cell.name() + ": point_region's pair bag differs from the host oracle");
        reference = std::move(bag);
    }
    std::ostringstream fixed;
    fixed << std::setprecision(10) << cell.name() << ',' << cell.n << ',' << cell.q << ','
          << cell.distribution() << ',' << cell.radius_sides << ',' << data.median_side << ','
          << data.radius;
    // t_ns per pass and regime (0 cold, 1 warm), in repetition order.
    std::array<std::array<std::vector<double>, 2>, kPassCount> times;
    uint64_t rows = 0;
    for (int rep = 0; rep < reps; ++rep)
        for (size_t i = 0; i < kPassCount; ++i) {
            const size_t p = (i + size_t(rep)) % kPassCount;
            const auto& pass = kPasses[p];
            const auto regions = in.region_index();
            Owned<cugeo_geometry_cuda_index> point_index(nullptr, cugeo_geometry_cuda_index_release);
            for (int regime = 0; regime < 2; ++regime) {
                if (pool && regime == 0) pool->release_reserve();
                const auto free = device.free_bytes();
                prints.restart();
                const auto t = run(device, in, pass, regions.get(), point_index, prints);
                same(std::string("a timed ") + (regime ? "warm" : "cold"), pass, prints.total());
                const uint64_t t_ns = t.prepare_ns + t.total_ns;
                times[p][regime].push_back(double(t_ns));
                std::cout << "PIP_ROW," << fixed.str() << ',' << pass.name << ',' << t.ran << ','
                          << t.detail << ',' << (regime ? "warm" : "cold") << ',' << rep << ','
                          << t.prepare_ns << ',' << t.create_ns << ',' << t.total_ns << ','
                          << t_ns << ',' << t.emitted << ',' << t.candidates << ','
                          << t.retained << ',' << free << '\n';
                ++rows;
            }
        }
    for (size_t p = 0; p < kPassCount; ++p)
        for (int regime = 0; regime < 2; ++regime) {
            std::vector<double> ratios;
            for (int rep = 0; rep < reps; ++rep)
                ratios.push_back(times[p][regime][rep] / times[0][regime][rep]);
            const auto t = spread(times[p][regime]), ratio = spread(ratios);
            std::cout << std::setprecision(6) << "PIP_CELL," << cell.name() << ',' << kPasses[p].name
                      << ',' << (regime ? "warm" : "cold") << ",t_ms_median=" << t.median * 1e-6
                      << ",t_ms_min=" << t.low * 1e-6 << ",t_ms_max=" << t.high * 1e-6
                      << ",ratio_median=" << ratio.median << ",ratio_min=" << ratio.low
                      << ",ratio_max=" << ratio.high << '\n';
        }
    std::cout.flush();
    return rows;
}

template <class T>
std::vector<T> numbers(const std::string& list) {
    std::vector<T> out;
    std::stringstream in(list);
    for (std::string item; std::getline(in, item, ',');) {
        size_t used = 0;
        T value = 0;
        try {
            if constexpr (std::is_same_v<T, double>) value = std::stod(item, &used);
            else value = std::stoull(item, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        expect(used == item.size() && value > 0, "not a positive number: '" + item + "'");
        out.push_back(value);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string grid, allocators;
        std::vector<uint64_t> ns, qs;
        std::vector<double> radii;
        int reps = 5;
        for (int i = 1; i + 1 < argc; i += 2) {
            const std::string flag = argv[i], value = argv[i + 1];
            if (flag == "--grid") grid = value;
            else if (flag == "--allocators") allocators = value;
            else if (flag == "--n") ns = numbers<uint64_t>(value);
            else if (flag == "--q") qs = numbers<uint64_t>(value);
            else if (flag == "--radii") radii = numbers<double>(value);
            else if (flag == "--reps") reps = int(numbers<uint64_t>(value).at(0));
            else expect(false, "unknown argument " + flag);
        }
        expect(argc % 2 == 1 && !grid.empty() &&
                   (allocators == "none" || allocators == "pooled-device"),
               "usage: cugeo_geometry_cuda_point_dwithin_passes --grid smoke|full "
               "--allocators none|pooled-device "
               "[--n N,...] [--q Q,...] [--radii R,...] [--reps R]");
        std::vector<Cell> cells;
        const auto in = [](const auto& list, auto v) {
            return list.empty() || std::find(list.begin(), list.end(), v) != list.end();
        };
        for (const auto& cell : point_dwithin_corpus::grid(grid))
            if (in(ns, cell.n) && in(qs, cell.q) && in(radii, cell.radius_sides))
                cells.push_back(cell);
        expect(!cells.empty(), "the grid and filters select no cell");
        const auto selects = [&](const auto& list, auto field, const char* flag) {
            for (const auto v : list)
                expect(std::any_of(cells.begin(), cells.end(),
                                   [&](const Cell& c) { return c.*field == v; }),
                       std::string(flag) + " names a value the grid's selected cells do not hold");
        };
        selects(ns, &Cell::n, "--n");
        selects(qs, &Cell::q, "--q");
        selects(radii, &Cell::radius_sides, "--radii");
        Device device;
        DevicePrint prints;
        print_run(device, grid, allocators, reps);
        uint64_t rows = 0;
        for (const auto& cell : cells) rows += measure(device, prints, cell, grid == "smoke", reps, allocators == "pooled-device");
        std::cout << "PIP_DONE cells=" << cells.size() << " rows=" << rows << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
