// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_stats of a region-pair cursor on the packed-STR and quadtree
// candidate paths against an independent count: the preparation faults interposer
// (launch_tally.h) names every kernel the call launches and sees every
// device-to-host copy it makes. kernel_launches must equal the launches
// outside CCCL, and scalar_reads and d2h_bytes the copies, for creation on
// first use of the right index, creation on its reuse, every next of a
// matching self-join, every next of a domain no right row meets, and a next
// that fails when the runtime rejects one of its launches: the packed-STR
// selection of candidate pairs (the CUB kernel over PagePair), the batch
// cursor's selection of queries with candidates (the first CUB select kernel
// of the next, rejected as a launch failure or as out of memory), or the
// batch cursor's count pass before its scan; and
// for the quadtree, creation on first use and reuse of a Point index and
// every next of its self-join; and per strategy a next over 16 candidate pages;
// and creation whose differing SRIDs search both sides for a non-NULL row,
// over a NULL-only right index and, refused, over a present one.
// A cursor that selects packed STR makes the work of one forced onto it, and
// on the index's first use one more copy, of its preparation's facts, and one
// more stream synchronization; one below the build rule, a forced BVH's.
// primitive_calls counts CUB calls, which the tally sees only as CCCL kernels:
// it is nonzero exactly when CCCL kernels ran or were rejected, and at most
// their number.

#include "region_pair_cursor_fixture.hpp"
#include "../preparation/launch_tally.h"
#include "../../src/index/selection.h"

#include <cuda_runtime_api.h>

#include <cstdlib>

using namespace region_pair_fixture;

namespace {

std::string failures;
uint64_t compared = 0;

// Every counter of every call is compared, so one run shows each that differs.
void compare(const std::string& call, const cugeo_geometry_cuda_stats& stats, const LaunchCounts& seen) {
    ++compared;
    const auto differs = [&](const char* counter, uint64_t reported, uint64_t observed) {
        if (reported != observed)
            failures += call + ": " + counter + " " + std::to_string(reported) +
                        ", observed " + std::to_string(observed) + "\n";
    };
    differs("kernel_launches", stats.kernel_launches, seen.custom);
    differs("scalar_reads", stats.scalar_reads, seen.reads);
    differs("d2h_bytes", stats.d2h_bytes, seen.read_bytes);
    if (seen.unnamed || seen.projections)
        failures += call + ": the tally did not classify every launch and copy\n";
    if (bool(stats.primitive_calls) != bool(seen.cccl) || stats.primitive_calls > seen.cccl)
        failures += call + ": primitive_calls " + std::to_string(stats.primitive_calls) +
                    " against " + std::to_string(seen.cccl) + " CCCL kernels\n";
}

std::vector<Row> squares(uint64_t rows, double origin, double size) {
    std::vector<Row> out;
    for (uint64_t i = 0; i < rows; ++i) {
        const double x = origin + double(i % 64), y = double(i / 64);
        out.push_back(polygon(rectangle(x, y, x + size, y + size)));
    }
    return out;
}

void prepare(Handles& handles, cugeo_geometry_cuda_context* context, const HostRegions& regions) {
    handles.context = context;
    upload_and_prepare(handles, regions);
}

// A cursor over `left` rows [0, rows) and `right`, created under a tally;
// `status` and `diagnostic` are the create's, and `telemetry` is read only
// when it succeeded.
struct Created {
    cugeo_geometry_cuda_region_pair_cursor* cursor;
    cugeo_geometry_cuda_stats stats;
    LaunchCounts seen;
    cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry;
    cugeo_geometry_cuda_status status;
    cugeo_geometry_cuda_diagnostic diagnostic;
};
Created tallied_attempt(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_index* left, uint64_t rows,
                        cugeo_geometry_cuda_index* right, uint32_t operation = CUGEO_GEOMETRY_CUDA_INTERSECTS) {
    auto request = region_pair_fixture::request(left, rows);
    request.operation = operation;
    auto info = descriptor<cugeo_geometry_cuda_index_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    ::call(cugeo_geometry_cuda_index_get_info(right, &info, &diagnostic), diagnostic, "right index info");
    request.expected_right_identity = info.region_identity;
    request.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
    request.expected_key_version_hi = request.expected_key_version_lo = 0;
    Created out{nullptr, descriptor<cugeo_geometry_cuda_stats>(), {},
                descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>(), CUGEO_GEOMETRY_CUDA_SUCCESS,
                descriptor<cugeo_geometry_cuda_diagnostic>()};
    preparation_test::LaunchTally tally;
    out.status = cugeo_geometry_cuda_region_pair_cursor_create(context, left, right, &request, &out.cursor,
                                                 &out.stats, &out.diagnostic);
    out.seen = tally.finish();
    if (out.status == CUGEO_GEOMETRY_CUDA_SUCCESS)
        ::call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(out.cursor, &out.telemetry, &diagnostic),
               diagnostic, "telemetry");
    return out;
}
Created tallied_create(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_index* left, uint64_t rows,
                       cugeo_geometry_cuda_index* right, uint32_t operation = CUGEO_GEOMETRY_CUDA_INTERSECTS) {
    const auto out = tallied_attempt(context, left, rows, right, operation);
    ::call(out.status, out.diagnostic, "region-pair cursor create");
    return out;
}

cugeo_geometry_cuda_region_pair_cursor* create(
    const std::string& call, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_index* left, uint64_t rows,
    cugeo_geometry_cuda_index* right, cugeo_geometry_cuda_candidate_strategy strategy = CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR) {
    const auto created = tallied_create(context, left, rows, right);
    if (created.telemetry.candidate_strategy != strategy) {
        cugeo_geometry_cuda_region_pair_cursor_release(created.cursor);
        fail(call + ": the cursor did not run the forced strategy");
    }
    expect(created.seen.custom && created.seen.reads, call + ": the tally saw no launch or read");
    compare(call, created.stats, created.seen);
    return created.cursor;
}

// Drains the cursor one tallied next at a time; returns the pairs emitted.
uint64_t drain(const std::string& call, cugeo_geometry_cuda_region_pair_cursor* cursor) {
    uint64_t pairs = 0;
    for (uint64_t calls = 0;; ++calls) {
        expect(calls < 10000, call + ": the cursor made no bounded progress");
        auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        ::call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic), diagnostic, "info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) return pairs;
        cugeo_geometry_cuda_result* page = nullptr;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        preparation_test::LaunchTally tally;
        const auto status = cugeo_geometry_cuda_region_pair_cursor_next(cursor, 64, &page, &stats, &diagnostic);
        const auto seen = tally.finish();
        ::call(status, diagnostic, "region-pair cursor next");
        auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
        ::call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic, "page info");
        pairs += page_info.length;
        cugeo_geometry_cuda_result_release(page);
        expect(seen.custom, call + ": the tally saw no launch");
        compare(call + " next " + std::to_string(calls), stats, seen);
    }
}

// One next whose first launch of `kernel` (CCCL's unless `cccl` is false)
// the runtime rejects with `error`; the call fails, and its stats still equal
// what the tally saw it submit, a rejected CCCL kernel included. A CUB call
// rejected with cudaErrorMemoryAllocation returns CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY.
void failed_next(const std::string& call, cugeo_geometry_cuda_region_pair_cursor* cursor, const char* kernel,
                 bool cccl = true, cudaError_t error = cudaErrorLaunchOutOfResources) {
    cugeo_geometry_cuda_result* page = nullptr;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    preparation_test::LaunchFailure failure(kernel, error);
    preparation_test::LaunchTally tally;
    const auto status = cugeo_geometry_cuda_region_pair_cursor_next(cursor, 64, &page, &stats, &diagnostic);
    auto seen = tally.finish();
    seen.cccl += cccl;
    expect(failure.fired(), call + ": no launch of " + kernel + " was rejected");
    expect(status != CUGEO_GEOMETRY_CUDA_SUCCESS && !page, call + ": the next did not fail");
    expect(seen.custom, call + ": the tally saw no launch");
    compare(call, stats, seen);
}

// One left square over 1,024 right squares or Points: its first next refines
// one batch of its 1,024 candidates, 16 pages of output_rows (64). The next
// reads the device three times (the batch plan, the candidate plan and the
// refinement) and synchronizes the stream at most four times.
void paged(const std::string& call, bool points, cugeo_geometry_cuda_candidate_strategy strategy) {
    std::vector<Row> square{polygon(rectangle(-1, -1, 100, 100))}, rows;
    for (uint64_t i = 0; i < 1024; ++i) {
        const double x = double(i % 32) * 3, y = double(i / 32) * 3;
        rows.push_back(points ? point(x + 0.5, y + 0.5) : polygon(rectangle(x, y, x + 1, y + 1)));
    }
    Handles left, right;
    prepare(left, create_context(), HostRegions(std::move(square)));
    prepare(right, left.context, HostRegions(std::move(rows)));
    right.context = nullptr;
    auto* cursor = create(call + " create", left.context, left.index, 1, right.index, strategy);
    cugeo_geometry_cuda_result* page = nullptr;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    preparation_test::LaunchTally tally;
    const auto status = cugeo_geometry_cuda_region_pair_cursor_next(cursor, 64, &page, &stats, &diagnostic);
    const auto seen = tally.finish();
    ::call(status, diagnostic, "region-pair cursor next");
    cugeo_geometry_cuda_result_release(page);
    auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
    ::call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic), diagnostic,
           "telemetry");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    expect(telemetry.bbox_candidate_pairs == 1024, call + ": the batch is not 16 pages");
    compare(call + " next", stats, seen);
    if (seen.reads > 3 || seen.syncs > 4)
        failures += call + ": a next of 16 candidate pages read the device " +
                    std::to_string(seen.reads) + " times and synchronized " +
                    std::to_string(seen.syncs) + " times\n";
}

// Candidate selection reads only the facts the right index's preparation
// reduced, once per index: an ST_DWithin cursor of 65,536 / α probes over
// 65,536 disjoint squares (q·α = n) builds packed STR and, against a cursor forced
// onto packed STR over an equal index, its creation makes the same launches,
// one more device-to-host copy, of 48 bytes, and one more stream
// synchronization on the index's first use, and the same work on its reuse,
// with no device-address query. One probe fewer runs the BVH with the work
// of a cursor forced onto it.
void selection_reads() {
    constexpr uint64_t kSquares = 65536, kBuild = kSquares / cugeo_geometry_cuda::index::packed_str_build_alpha;
    static_assert(kBuild * cugeo_geometry_cuda::index::packed_str_build_alpha == kSquares);
    Handles selecting, forcing;
    prepare(selecting, create_context(), HostRegions(squares(kSquares, 0, 0.5)));
    prepare(forcing, create_context(), HostRegions(squares(kSquares, 0, 0.5)));
    const auto created_under = [&](Handles& side, const char* forced, uint64_t probes,
                                   cugeo_geometry_cuda_candidate_strategy strategy) {
        expect(!(forced ? setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", forced, 1)
                        : unsetenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE")),
               "candidate evidence knob");
        auto created = tallied_create(side.context, side.index, probes, side.index, CUGEO_GEOMETRY_CUDA_DWITHIN);
        cugeo_geometry_cuda_region_pair_cursor_release(created.cursor);
        expect(created.telemetry.candidate_strategy == strategy &&
                   created.telemetry.candidate_decline == CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE,
               std::string(forced ? forced : "selection") + ": the cursor ran strategy " +
                   std::to_string(created.telemetry.candidate_strategy));
        return created;
    };
    const auto same = [](const LaunchCounts& a, const LaunchCounts& b, uint64_t reads) {
        return a.custom == b.custom && a.cccl == b.cccl && a.reads == b.reads + reads &&
               a.read_bytes == b.read_bytes + 48 * reads && a.syncs == b.syncs + reads &&
               a.waits == b.waits && a.mappings == 0 && b.mappings == 0;
    };
    for (const uint64_t first : {1, 0}) {
        const std::string call = first ? "selection on first use" : "selection on reuse";
        const auto forced =
            created_under(forcing, "packed_str", kBuild, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR);
        const auto selected =
            created_under(selecting, nullptr, kBuild, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR);
        compare(call, selected.stats, selected.seen);
        ++compared;
        if (!same(selected.seen, forced.seen, first))
            failures += call + ": " + std::to_string(selected.seen.reads) + " copies, " +
                        std::to_string(selected.seen.syncs) + " synchronizations and " +
                        std::to_string(selected.seen.mappings) + " device-address queries against " +
                        std::to_string(forced.seen.reads) + ", " +
                        std::to_string(forced.seen.syncs) + " and " +
                        std::to_string(forced.seen.mappings) + " for forced packed STR\n";
    }
    Handles cold;
    prepare(cold, create_context(), HostRegions(squares(kSquares, 0, 0.5)));
    const auto forced =
        created_under(cold, "binary_bvh", kBuild - 1, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH);
    const auto below = created_under(cold, nullptr, kBuild - 1, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH);
    expect(!unsetenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE"), "candidate evidence knob");
    ++compared;
    if (!same(below.seen, forced.seen, 0))
        failures += "a cursor below the build rule did work a forced BVH cursor does not\n";
}

// The request's value errors search both sides for their first non-NULL
// row only under a negative ST_DWithin radius or differing SRIDs. Over a
// NULL-only right index of another SRID the search runs and raises nothing:
// against an equal cursor whose SRIDs match, its creation makes the same
// custom launches, at least one more CUB call and at most one per CCCL kernel
// the tally sees more, and one more device-to-host copy, of 16 bytes: the
// two row indexes. Over a right index of another SRID that holds a present
// row the create is refused, and its stats still equal what the tally saw
// it submit and read.
void value_error_search() {
    Handles left, same, mixed, present;
    prepare(left, create_context(), HostRegions(squares(16, 0, 0.5)));
    const std::vector<Row> nulls{null_polygon(), null_polygon()};
    prepare(same, left.context, HostRegions(nulls, 4326));
    prepare(mixed, left.context, HostRegions(nulls, 3857));
    prepare(present, left.context,
            HostRegions({null_polygon(), polygon(rectangle(0, 0, 1, 1))}, 3857));
    same.context = mixed.context = present.context = nullptr;
    const auto control = tallied_create(left.context, left.index, 16, same.index);
    const auto searched = tallied_create(left.context, left.index, 16, mixed.index);
    cugeo_geometry_cuda_region_pair_cursor_release(control.cursor);
    cugeo_geometry_cuda_region_pair_cursor_release(searched.cursor);
    const std::string call = "differing SRIDs over a NULL-only right index";
    compare(call, searched.stats, searched.seen);
    const auto calls = searched.stats.primitive_calls - control.stats.primitive_calls;
    const auto kernels = searched.seen.cccl - control.seen.cccl;
    if (searched.seen.custom != control.seen.custom ||
        control.stats.primitive_calls > searched.stats.primitive_calls || !calls ||
        calls > kernels || searched.seen.reads != control.seen.reads + 1 ||
        searched.seen.read_bytes != control.seen.read_bytes + 16)
        failures += call + ": " + std::to_string(searched.seen.custom) + " custom launches, " +
                    std::to_string(searched.stats.primitive_calls) + " CUB calls over " +
                    std::to_string(searched.seen.cccl) + " CCCL kernels and " +
                    std::to_string(searched.seen.reads) + " copies of " +
                    std::to_string(searched.seen.read_bytes) + " bytes against " +
                    std::to_string(control.seen.custom) + ", " +
                    std::to_string(control.stats.primitive_calls) + " over " +
                    std::to_string(control.seen.cccl) + " and " +
                    std::to_string(control.seen.reads) + " of " +
                    std::to_string(control.seen.read_bytes) + " with matching SRIDs\n";
    const auto refused = tallied_attempt(left.context, left.index, 16, present.index);
    if (refused.cursor) cugeo_geometry_cuda_region_pair_cursor_release(refused.cursor);
    expect(refused.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
           "differing SRIDs over a present right row were not refused: " +
               std::string(refused.diagnostic.message));
    compare("differing SRIDs over a present right row", refused.stats, refused.seen);
}

void run() {
    expect(!setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", "packed_str", 1), "candidate evidence knob");
    // Overlapping squares: each meets its row and column neighbours.
    const HostRegions grid(squares(1024, 0, 1.5));
    Handles self;
    prepare(self, create_context(), grid);
    auto* first = create("self-join create, first use", self.context, self.index, 1024, self.index);
    const auto matched = drain("self-join", first);
    cugeo_geometry_cuda_region_pair_cursor_release(first);
    expect(matched > 1024, "the self-join emitted too few pairs to page");
    auto* reuse = create("self-join create, reuse", self.context, self.index, 1024, self.index);
    failed_next("next failing the selection", reuse, "PagePair");
    cugeo_geometry_cuda_region_pair_cursor_release(reuse);
    reuse = create("self-join create, plan reuse", self.context, self.index, 1024, self.index);
    failed_next("next failing the plan's selection", reuse, "DeviceSelectSweepKernel");
    cugeo_geometry_cuda_region_pair_cursor_release(reuse);
    reuse = create("self-join create, init reuse", self.context, self.index, 1024, self.index);
    failed_next("next failing the plan's select init", reuse, "DeviceCompactInitKernel");
    cugeo_geometry_cuda_region_pair_cursor_release(reuse);
    reuse = create("self-join create, init capacity reuse", self.context, self.index, 1024,
                   self.index);
    failed_next("next out of memory in the plan's select init", reuse,
                "DeviceCompactInitKernel", true, cudaErrorMemoryAllocation);
    cugeo_geometry_cuda_region_pair_cursor_release(reuse);
    reuse = create("self-join create, sweep capacity reuse", self.context, self.index, 1024,
                   self.index);
    failed_next("next out of memory in the plan's selection", reuse, "DeviceSelectSweepKernel",
                true, cudaErrorMemoryAllocation);
    cugeo_geometry_cuda_region_pair_cursor_release(reuse);
    reuse = create("self-join create, second reuse", self.context, self.index, 1024, self.index);
    failed_next("next failing the batch count", reuse, "count_candidates", false);
    cugeo_geometry_cuda_region_pair_cursor_release(reuse);

    // 5,000 left rows far from every right row: every batch matches nothing.
    const HostRegions far(squares(5000, 0, 0.5)), right(squares(64, 1000, 0.5));
    Handles left, other;
    prepare(left, create_context(), far);
    prepare(other, left.context, right);
    other.context = nullptr;
    auto* none = create("zero-match create", left.context, left.index, 5000, other.index);
    expect(drain("zero-match", none) == 0, "the zero-match domain emitted pairs");
    cugeo_geometry_cuda_region_pair_cursor_release(none);

    // Points on a 64-column grid, each twice: every row meets itself and its
    // twin.
    expect(!setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", "quadtree", 1), "candidate evidence knob");
    std::vector<Row> twins;
    for (uint64_t i = 0; i < 1024; ++i) twins.push_back(point(double(i / 2 % 64), double(i / 128)));
    Handles points;
    prepare(points, create_context(), HostRegions(twins));
    auto* quadtree = create("Point self-join create, first use", points.context, points.index,
                            1024, points.index, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE);
    expect(drain("Point self-join", quadtree) == 2048, "the Point self-join missed twins");
    cugeo_geometry_cuda_region_pair_cursor_release(quadtree);
    cugeo_geometry_cuda_region_pair_cursor_release(create("Point self-join create, reuse", points.context,
                                            points.index, 1024, points.index,
                                            CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE));

    paged("quadtree pages", true, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE);
    expect(!setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", "packed_str", 1), "candidate evidence knob");
    paged("packed-STR pages", false, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR);
    selection_reads();
    value_error_search();

    if (!failures.empty()) throw std::runtime_error(failures);
    std::cout << "{\"passed\":true,\"calls\":" << compared << "}\n";
}

}  // namespace

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
