// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: cugeo_geometry_cuda_candidate_cost_rows, the measurement instrument of the
// region-pair candidate strategies. For each shape of a grid (--grid
// smoke|crossing|deep; --families a list such as F1,F2) it
// uploads the shape once into a context under one allocator configuration
// (--allocators none|pooled-device, cost_allocators.hpp) and, under each strategy
// CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE forces (outside the smoke grid the BVH and
// packed STR only), runs one untimed warm-up cursor that collects the pair
// bag; then 5 repetitions in rotated strategy order, each a fresh untimed
// index followed by a timed cold and a timed warm cursor. Under pooled-device
// each shape's context has its own PooledDevice, destroyed after the context;
// a cold cursor starts an execution, so its pool's reserve is released before
// it, untimed, and the run fails when a second trim there would release more;
// the warm cursor reuses the reserve the cold one built.
// After upload the run fails unless each geometry's allocation_evidence is
// CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR under pooled-device and
// CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN under none. t_create times the
// create; t_total the create, every page drained and the device
// synchronized. The run fails when a cursor's telemetry reports a strategy
// other than the forced one, when two strategies' pair bags differ, or when
// the first strategy's bag is empty.
// Before the device is touched, every selected shape is counted on the host,
// and the run fails naming the first whose right or left coordinates exceed
// kMaxCoordinateBytes (first_oversize, cost_corpus.hpp).
// call_peak_growth_bytes is, over the timed cursor's create and every next,
// the largest planned_peak - runtime_baseline of its cugeo_geometry_cuda_stats: the most
// the context's owned device bytes grew above their level at a call's start.
// copy_bandwidth_bytes_per_second is the measured device-to-device copy
// bandwidth (cost_cursor::copy_bandwidth), before any shape.
// stdout: COST_RUN key=value lines (the driver attributes, the derived and
// measured bandwidths, lanes and L2, recorded diagnostics, build identity,
// context options and the allocator configuration), one COST_COLUMNS line and one COST_ROW CSV line per timed
// cursor, read by tools/candidate_cost_rows.py ingest. No timing is asserted.
// Does not own: the corpus (cost_corpus.hpp), or the build rule it checks
// (src/index/selection.h).

#include "cost_allocators.hpp"
#include "cost_cursor.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

namespace {

using namespace cost_corpus;
using namespace cost_cursor;
using cost_allocators::PooledDevice;

// The strategies the knob forces; a points_only strategy runs only on shapes
// whose right rows are Points, and only in the smoke grid: the others time
// the two strategies the ST_DWithin build rule chooses between.
struct Strategy {
    const char* knob;
    cugeo_geometry_cuda_candidate_strategy ran;
    bool points_only;
};
constexpr Strategy kStrategies[] = {{"binary_bvh", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH, false},
                                    {"packed_str", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR, false},
                                    {"quadtree", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE, true}};
constexpr int kReps = 5;
void print_run(Device& d, const std::string& grid, const std::string& families,
               const std::string& allocators) {
    cost_cursor::print_run(std::cout, d, "COST_RUN");
    std::cout << "COST_RUN copy_bandwidth_bytes_per_second=" << copy_bandwidth(d) << '\n';
    std::cout << "COST_RUN grid=" << grid << "\nCOST_RUN families=" << families << '\n';
    std::cout << "COST_RUN allocators=" << allocators << '\n';
    std::cout << "COST_COLUMNS,family,shape,params,seed,n,q,c_hat,k_hat,measured_k,emitted_pairs,"
                 "operation,radius,key_relation,strategy_forced,strategy_ran,decline,regime,"
                 "reuse_ordinal,rep,t_create_ns,t_total_ns,free_bytes,retained_bytes,"
                 "call_peak_growth_bytes\n";
}

// One cursor under `s`; fails when its telemetry reports another strategy.
Run cursor(Device& device, cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
           const cugeo_geometry_cuda_region_pair_request& request, const Strategy& s, Pairs* bag) {
    auto out = cost_cursor::cursor(device, c, left, right, request, s.knob, bag);
    expect(out.telemetry.candidate_strategy == s.ran,
           std::string("forced ") + s.knob + " but the cursor ran " +
               strategy_name(out.telemetry.candidate_strategy));
    return out;
}

void expect_evidence(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* g, cugeo_geometry_cuda_geometry_allocation expected,
                     const std::string& what) {
    auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_geometry_get_info(c, g, &info, &diagnostic), diagnostic, "geometry info");
    expect(info.allocation_evidence == expected,
           what + " reports allocation evidence " + std::to_string(info.allocation_evidence) +
               ", not the configuration's " + std::to_string(expected));
}

uint64_t measure(Device& device, const Shape& s, const std::string& grid, bool pooled) {
    const auto d = generate(s);
    const double k_hat = d.c_hat * s.q;
    const auto pool = pooled ? std::make_unique<PooledDevice>() : nullptr;
    const Uploaded up{s, d, pool ? pool->callbacks() : nullptr};
    auto* c = up.c();
    const cugeo_geometry_cuda_geometry_allocation evidence = pooled ? CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR
                                                      : CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN;
    expect_evidence(c, up.right.get(), evidence, s.name() + ": the right column");
    if (up.left) expect_evidence(c, up.left.get(), evidence, s.name() + ": the left column");
    std::vector<const Strategy*> strategies;
    for (const auto& strategy : kStrategies)
        if (!strategy.points_only || (s.points && grid == "smoke"))
            strategies.push_back(&strategy);
    Pairs first;
    for (const auto* strategy : strategies) {
        const auto ix = up.fresh();
        Pairs bag;
        cursor(device, c, ix.l(), ix.right.get(), up.request(ix), *strategy, &bag);
        std::sort(bag.begin(), bag.end());
        if (strategy == strategies.front()) {
            expect(!bag.empty(),
                   s.name() + ": " + strategy->knob + " emits no pair, so the bags compare nothing");
            first = std::move(bag);
        } else
            expect(bag == first, s.name() + ": " + strategy->knob + " emits another pair bag than " +
                                     strategies.front()->knob);
    }
    std::ostringstream fixed;
    fixed << std::setprecision(10) << s.family << ',' << s.name() << ',' << d.params << ','
          << seed_of(s.name()) << ',' << s.n << ',' << s.q << ',' << d.c_hat << ',' << k_hat;
    uint64_t rows = 0;
    for (int rep = 0; rep < kReps; ++rep)
        for (size_t i = 0; i < strategies.size(); ++i) {
            const auto& strategy = *strategies[(i + rep) % strategies.size()];
            const auto ix = up.fresh();
            const auto request = up.request(ix);
            for (const char* regime : {"cold", "warm"}) {
                if (pool && regime == std::string("cold")) {
                    pool->release_reserve();
                    const auto reserve = pool->reserved();
                    expect(cuMemPoolTrimTo(pool->pool(), 0) == CUDA_SUCCESS &&
                               pool->reserved() == reserve,
                           s.name() + ": the pool's reserve of " + std::to_string(reserve) +
                               " bytes at a cold cursor's start is not trimmed to its live "
                               "allocations");
                }
                const auto free = device.free_bytes();
                const auto run = cursor(device, c, ix.l(), ix.right.get(), request, strategy, nullptr);
                const auto& t = run.telemetry;
                std::cout << std::setprecision(10) << "COST_ROW," << fixed.str() << ','
                          << t.bbox_candidate_pairs << ',' << t.emitted_pairs << ','
                          << (s.operation == CUGEO_GEOMETRY_CUDA_DWITHIN ? "dwithin" : "intersects") << ','
                          << request.radius << ','
                          << (s.key == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE ? "none" : "strict_ascending")
                          << ',' << strategy.knob << ',' << strategy_name(t.candidate_strategy)
                          << ',' << decline_name(t.candidate_decline) << ',' << regime << ','
                          << t.index_reuse_count << ',' << rep << ',' << run.create_ns << ','
                          << run.total_ns << ',' << free << ',' << t.retained_index_bytes << ','
                          << run.peak_growth << '\n';
                ++rows;
            }
        }
    std::cout.flush();
    return rows;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string grid, families = "F", allocators;
        for (int i = 1; i + 1 < argc; i += 2) {
            const std::string flag = argv[i];
            expect(flag == "--grid" || flag == "--families" || flag == "--allocators",
                   "unknown argument " + flag);
            (flag == "--grid" ? grid : flag == "--families" ? families : allocators) = argv[i + 1];
        }
        expect(argc % 2 == 1 && !grid.empty() &&
                   (allocators == "none" || allocators == "pooled-device"),
               "usage: cugeo_geometry_cuda_candidate_cost_rows --grid smoke|crossing|deep "
               "--allocators none|pooled-device [--families F|<family>,...]");
        std::vector<Shape> shapes;
        for (const auto& shape : cost_corpus::grid(grid))
            if (selected(shape.family, families)) shapes.push_back(shape);
        expect(!shapes.empty(), "the grid and families select no shape");
        const auto over = first_oversize(shapes, kMaxCoordinateBytes);
        expect(!over, over ? over->shape + " holds " + std::to_string(over->bytes) +
                                 " coordinate bytes in one column, above the bound of " +
                                 std::to_string(kMaxCoordinateBytes)
                           : "");
        Device device;
        print_run(device, grid, families, allocators);
        uint64_t rows = 0;
        for (const auto& shape : shapes)
            rows += measure(device, shape, grid, allocators == "pooled-device");
        std::cout << "COST_DONE shapes=" << shapes.size() << " rows=" << rows << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
