// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Candidate selection in the prepared Region pair cursor
// (contracts/candidate-index-selection.md; the rule table of
// src/index/selection.h), through the public API: the strategy and decline
// each cursor reports (cugeo_geometry_cuda_candidate_strategy and cugeo_geometry_cuda_candidate_decline),
// its pairs against a model of disjoint unit squares and grid Points, each of
// which meets only itself, the work the cursor's creation reports
// (cugeo_geometry_cuda_stats), and the bytes its creation asks of a host allocator
// (host_allocator.hpp) and the index and context keep.
// CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE forces a strategy,
// CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE refuses a build, and the runtime fault
// seam (runtime_faults.hpp), preloaded for --runtime-faults and
// --runtime-fault-sweep, fails a creation's CUDA calls by the call site the
// SDK marks (src/primitives/call_site.h).

#include "host_allocator.hpp"
#include "region_pair_cursor_fixture.hpp"
#include "runtime_faults.hpp"

#include "../../src/index/selection.h"
#include "../../src/primitives/call_site.h"

#include <algorithm>
#include <cfloat>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime.h>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>

using namespace region_pair_fixture;

namespace {

// kProbes is the fewest left rows whose cold ST_DWithin cursor over kRows
// right rows builds packed STR: q·α = n.
constexpr uint64_t kRows = 65536, kPage = 4096;
constexpr uint64_t kProbes = kRows / cugeo_geometry_cuda::index::packed_str_build_alpha;
static_assert(kProbes * cugeo_geometry_cuda::index::packed_str_build_alpha == kRows);

constexpr uint32_t kTopology[] = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN,
                                  CUGEO_GEOMETRY_CUDA_COVERS,     CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES};

void set(const char* name, const char* value) {
    expect((value ? setenv(name, value, 1) : unsetenv(name)) == 0, name);
}
// The strategy CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE forces, or none when null.
void force(const char* knob) { set("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", knob); }

struct Ran {
    cugeo_geometry_cuda_candidate_strategy strategy;
    cugeo_geometry_cuda_candidate_decline decline;
};
constexpr Ran kStr{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE};
constexpr Ran kQuadtree{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE};
constexpr Ran bvh(cugeo_geometry_cuda_candidate_decline decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE) {
    return {CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH, decline};
}

// Disjoint unit squares or, with `points`, Points, 3 apart on a grid 1000
// wide; `on_line` puts every row on y = 0. Rows from `empty` on are EMPTY.
std::vector<Row> grid(uint64_t rows, bool points, bool on_line = false,
                      uint64_t empty = UINT64_MAX) {
    std::vector<Row> out;
    for (uint64_t i = 0; i < rows; ++i) {
        const double x = double(on_line ? i : i % 1000) * 3;
        const double y = on_line ? 0. : double(i / 1000) * 3;
        out.push_back(i >= empty ? Row{CUGEO_GEOMETRY_CUDA_EMPTY, uint8_t(points ? 1 : 3), {}}
                      : points   ? point(x, y)
                                 : polygon(rectangle(x, y, x + 1, y + 1)));
    }
    return out;
}

// A context whose device allocator is `allocator` when given, whose shared
// limit (owned_device_limit) is *limit owned bytes when `limit` is given, and
// whose pages hold at most `output_rows` rows.
cugeo_geometry_cuda_context* context_of(const cugeo_geometry_cuda_device_allocator* allocator, const uint64_t* limit,
                          uint64_t output_rows) {
    cugeo_geometry_cuda_context* context = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = 1ull << 30;
    options.device_allocator = allocator;
    if (limit) {
        options.owned_device_limit = [](void* state, uint64_t) {
            return *static_cast<const uint64_t*>(state);
        };
        options.owned_device_limit_state = const_cast<uint64_t*>(limit);
    }
    options.host_output_bytes = 1ull << 24;
    options.output_rows = output_rows;
    options.point_tile = 3;
    options.work_per_launch = 2;
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic, "context create");
    return context;
}

// One prepared index in its own context_of(allocator, limit, output_rows);
// `validity` is its keys' validity, all valid when empty. Cursors join it with
// itself or, after with_left, with another index of the same context on the
// left.
struct SelfJoin {
    Handles handles, left;
    explicit SelfJoin(std::vector<Row> rows, std::vector<uint8_t> validity = {},
                      const cugeo_geometry_cuda_device_allocator* allocator = nullptr,
                      const uint64_t* limit = nullptr, uint64_t output_rows = kPage) {
        handles.context = context_of(allocator, limit, output_rows);
        load(handles, std::move(rows), std::move(validity));
    }
    uint64_t retained() const {
        auto info = descriptor<cugeo_geometry_cuda_index_info>();
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_index_get_info(handles.index, &info, &diagnostic), diagnostic, "index info");
        return info.retained_device_bytes;
    }
    uint64_t owned() const {
        auto info = descriptor<cugeo_geometry_cuda_memory_info>();
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_context_get_memory_info(handles.context, &info, &diagnostic), diagnostic,
             "memory info");
        return info.owned_device_bytes;
    }
    ~SelfJoin() { left.context = nullptr; }
    void with_left(std::vector<Row> rows) {
        left.context = handles.context;
        load(left, std::move(rows), {});
    }
    // Keyed by row ordinal; with `validity`, VALUES keys of the row ordinal
    // that are NULL where `validity` is 0.
    static void load(Handles& side, std::vector<Row> rows, std::vector<uint8_t> validity) {
        const auto n = rows.size();
        if (validity.empty()) {
            upload_and_prepare(side, HostRegions(std::move(rows), 4326, 71));
            return;
        }
        std::vector<int64_t> keys(n);
        for (size_t i = 0; i < n; ++i) keys[i] = int64_t(i);
        upload_and_prepare(side, HostRegions(std::move(rows), 4326, 71), keys, validity);
    }
    // A request over left rows [offset, offset + count), under
    // STRICT_ASCENDING when `strict`.
    cugeo_geometry_cuda_region_pair_request request(uint64_t offset, uint64_t count,
                                      uint32_t operation = CUGEO_GEOMETRY_CUDA_DWITHIN, double radius = 0,
                                      bool strict = false) const {
        auto out = region_pair_fixture::request(handles.index, count);
        if (left.index)
            out.expected_left_identity =
                region_pair_fixture::request(left.index, count).expected_left_identity;
        if (!strict) {
            out.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
            out.expected_key_version_hi = out.expected_key_version_lo = 0;
        }
        out.left_offset = offset;
        out.operation = operation;
        out.radius = radius;
        return out;
    }
    cugeo_geometry_cuda_status create(const cugeo_geometry_cuda_region_pair_request& request, cugeo_geometry_cuda_region_pair_cursor** cursor,
                        cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) const {
        return cugeo_geometry_cuda_region_pair_cursor_create(handles.context,
                                               left.index ? left.index : handles.index,
                                               handles.index, &request, cursor, stats, diagnostic);
    }
    // Drains the cursor `request` creates, which must run `ran`, and returns
    // its pairs; `stats`, when given, receives the work of its creation,
    // `on_create`, when given, runs between its creation and its first page,
    // and `sequence`, when given, receives the pairs in emission order.
    PairBag run(const cugeo_geometry_cuda_region_pair_request& request, Ran ran, cugeo_geometry_cuda_stats* stats = nullptr,
                const std::function<void()>& on_create = {},
                PairSequence* sequence = nullptr) const {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        auto created = descriptor<cugeo_geometry_cuda_stats>();
        call(create(request, &cursor, &created, &diagnostic), diagnostic,
             "region-pair cursor create");
        if (on_create) on_create();
        struct Owned {
            cugeo_geometry_cuda_region_pair_cursor* cursor;
            ~Owned() { cugeo_geometry_cuda_region_pair_cursor_release(cursor); }
        } owned{cursor};
        const auto bag = drain(cursor, kPage, false, sequence);
        auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic), diagnostic,
             "telemetry");
        expect(telemetry.candidate_strategy == ran.strategy &&
                   telemetry.candidate_decline == ran.decline,
               "the cursor ran strategy " + std::to_string(telemetry.candidate_strategy) +
                   " with decline " + std::to_string(telemetry.candidate_decline) +
                   ", not strategy " + std::to_string(ran.strategy) + " with decline " +
                   std::to_string(ran.decline));
        if (stats) *stats = created;
        return bag;
    }
    PairBag run(uint64_t offset, uint64_t count, Ran ran, uint32_t operation = CUGEO_GEOMETRY_CUDA_DWITHIN,
                double radius = 0, cugeo_geometry_cuda_stats* stats = nullptr) const {
        return run(request(offset, count, operation, radius), ran, stats);
    }
};

// Each left row of [offset, offset + count) paired with itself.
PairBag diagonal(uint64_t offset, uint64_t count) {
    PairBag out;
    for (uint64_t i = offset; i < offset + count; ++i) out.emplace(i, i);
    return out;
}

// Every pair of left rows [0, count) with right rows [0, rows).
PairBag every(uint64_t count, uint64_t rows) {
    PairBag out;
    for (uint64_t l = 0; l < count; ++l)
        for (uint64_t r = 0; r < rows; ++r) out.emplace(l, r);
    return out;
}

// Whether `a` and `b` count the same launches, primitive calls, scalar
// reads and device-to-host bytes, apart from `facts` reads of the right
// index's 48 bytes of facts, one scalar read each.
bool same_work(const cugeo_geometry_cuda_stats& a, const cugeo_geometry_cuda_stats& b, uint64_t facts = 0) {
    return a.kernel_launches == b.kernel_launches && a.primitive_calls == b.primitive_calls &&
           a.scalar_reads == b.scalar_reads + facts && a.d2h_bytes == b.d2h_bytes + facts * 48;
}

// The work of a cursor of `operation` over side's left rows [0, probes) that
// CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE forces onto `knob`, running `ran`.
cugeo_geometry_cuda_stats forced(const SelfJoin& side, uint64_t probes, uint32_t operation = CUGEO_GEOMETRY_CUDA_DWITHIN,
                   const char* knob = "binary_bvh", Ran ran = bvh()) {
    force(knob);
    cugeo_geometry_cuda_stats out{};
    side.run(0, probes, ran, operation, 0, &out);
    force(nullptr);
    return out;
}

// Rows 7 and 15 of the table, cold: without an overlay the right index holds,
// a cursor of every topology predicate, whatever its left rows, and an
// ST_DWithin cursor with q·α < n (n − α, and n − 1 over kRows + 1 rows) run the
// BVH with the work of a forced BVH cursor, so read no facts and build
// nothing. At q·α = n packed STR is built, with one read of the facts the
// right index's preparation reduced beyond a forced packed-STR cursor's work;
// a later cursor, whatever its q, reuses the overlay and reads nothing more.
// Over Points the same holds: the quadtree never runs unforced.
void cold() {
    for (const bool points : {false, true}) {
        const auto model = points ? "the Point model" : "the square model";
        SelfJoin side(grid(kRows, points));
        const auto before = side.retained();
        for (const auto operation : kTopology) {
            forced(side, 2 * kProbes, operation);
            const auto bvh_work = forced(side, 2 * kProbes, operation);
            cugeo_geometry_cuda_stats cold{};
            // A square touches no square: they are 2 apart, and its own
            // interior meets itself. A Point has no boundary.
            const auto pairs =
                operation == CUGEO_GEOMETRY_CUDA_TOUCHES ? PairBag{} : diagonal(0, 2 * kProbes);
            expect(side.run(0, 2 * kProbes, bvh(), operation, 0, &cold) == pairs,
                   std::string("a cold overlap cursor differs from ") + model);
            expect(same_work(cold, bvh_work),
                   "a cold overlap cursor did work a forced BVH cursor does not");
        }
        forced(side, kProbes - 1);
        const auto below_work = forced(side, kProbes - 1);
        cugeo_geometry_cuda_stats below{};
        expect(side.run(0, kProbes - 1, bvh(), CUGEO_GEOMETRY_CUDA_DWITHIN, 0, &below) ==
                       diagonal(0, kProbes - 1) &&
                   same_work(below, below_work),
               "at q·α = n − α a cold ST_DWithin cursor did not run the BVH as forced");
        expect(side.retained() == before, "a cursor that runs the BVH built an overlay");
        SelfJoin odd(grid(kRows + 1, points));
        forced(odd, kProbes);
        const auto odd_work = forced(odd, kProbes);
        cugeo_geometry_cuda_stats short_by_one{};
        expect(odd.run(0, kProbes, bvh(), CUGEO_GEOMETRY_CUDA_DWITHIN, 0, &short_by_one) ==
                       diagonal(0, kProbes) &&
                   same_work(short_by_one, odd_work),
               "at q·α = n − 1 a cold ST_DWithin cursor did not run the BVH as forced");

        SelfJoin by_knob(grid(kRows, points)), selected(grid(kRows, points));
        const auto forced_cold = forced(by_knob, kProbes, CUGEO_GEOMETRY_CUDA_DWITHIN, "packed_str", kStr);
        const auto forced_warm = forced(by_knob, kProbes, CUGEO_GEOMETRY_CUDA_DWITHIN, "packed_str", kStr);
        cugeo_geometry_cuda_stats first{}, second{};
        expect(selected.run(0, kProbes, kStr, CUGEO_GEOMETRY_CUDA_DWITHIN, 0, &first) == diagonal(0, kProbes),
               std::string("packed STR at q·α = n differs from ") + model);
        const auto overlay = selected.retained();
        expect(overlay > before, "packed STR at q·α = n retained no overlay");
        expect(selected.run(0, kProbes, kStr, CUGEO_GEOMETRY_CUDA_DWITHIN, 0, &second) == diagonal(0, kProbes),
               std::string("a warm packed STR cursor differs from ") + model);
        expect(same_work(first, forced_cold, 1) && same_work(second, forced_warm),
               "selection did not read the right facts once per index, beyond a forced "
               "packed-STR cursor's work");
        expect(selected.run(kProbes, 1, kStr) == diagonal(kProbes, 1) &&
                   selected.retained() == overlay,
               "a cursor of one left row did not reuse the held overlay");
    }
}

// Row 11, warm: once the right index holds packed STR, a cursor of every
// topology predicate runs it, whatever its left rows.
void warm() {
    SelfJoin squares(grid(kRows, false));
    expect(squares.run(0, kProbes, kStr) == diagonal(0, kProbes), "packed STR was not built");
    const auto overlay = squares.retained();
    for (const auto operation : kTopology) {
        const auto pairs = operation == CUGEO_GEOMETRY_CUDA_TOUCHES ? PairBag{} : diagonal(0, 8);
        expect(squares.run(0, 8, kStr, operation) == pairs,
               "a warm overlap cursor differs from the square model");
    }
    expect(squares.retained() == overlay, "a warm cursor built another overlay");
}

// Rows 8 to 10, the guards, which read the facts the right index's
// preparation reduced and decline only packed STR: no present right row
// (EMPTY); under ST_DWithin a radius of FLT_MAX or a present right box at the
// binary32 clamp (NONFINITE), also when the index holds packed STR, which an
// ST_Intersects cursor runs over the same rows; right bounds without width or
// height (DEGENERATE_EXTENT). A left box at the clamp and left rows without a
// valid key under STRICT_ASCENDING run packed STR.
void guards() {
    SelfJoin empty(grid(kRows, false, false, 0));
    expect(empty.run(0, kProbes, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_EMPTY)).empty(),
           "EMPTY rows paired");
    // The fewest left rows whose cold ST_DWithin cursor over kNear right rows
    // selects packed STR, so the guard, not the rule, runs the BVH.
    constexpr uint64_t kNear = 64, kNearProbes = kNear / cugeo_geometry_cuda::index::packed_str_build_alpha;
    static_assert(kNearProbes * cugeo_geometry_cuda::index::packed_str_build_alpha == kNear);
    SelfJoin near(grid(kNear, false));
    expect(near.run(0, kNearProbes, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE), CUGEO_GEOMETRY_CUDA_DWITHIN,
                    double(FLT_MAX)) == every(kNearProbes, kNear),
           "a radius of FLT_MAX does not reach every row");
    // A Point at x = 1e39 reaches the binary32 clamp and meets no other row;
    // a radius of 1 reaches no other grid Point.
    auto far = grid(kRows, true);
    far.back() = point(1e39, 0);
    SelfJoin far_right(far);
    expect(far_right.run(0, kProbes, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE), CUGEO_GEOMETRY_CUDA_DWITHIN, 1) ==
               diagonal(0, kProbes),
           "a right box at the clamp under ST_DWithin did not run the BVH");
    force("packed_str");
    expect(far_right.run(0, kProbes, kStr, CUGEO_GEOMETRY_CUDA_INTERSECTS) == diagonal(0, kProbes),
           "forced packed STR differs from the Point model");
    force(nullptr);
    expect(far_right.run(0, kProbes, kStr, CUGEO_GEOMETRY_CUDA_INTERSECTS) == diagonal(0, kProbes),
           "a held packed STR did not run under ST_Intersects with a right box at the clamp");
    expect(far_right.run(0, 1, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE), CUGEO_GEOMETRY_CUDA_DWITHIN, 1) ==
               diagonal(0, 1),
           "a held packed STR ran under ST_DWithin with a right box at the clamp");
    std::swap(far.front(), far.back());
    SelfJoin far_left(grid(kRows, true));
    far_left.with_left(std::move(far));
    expect(far_left.run(0, kProbes, kStr, CUGEO_GEOMETRY_CUDA_DWITHIN, 1) == diagonal(1, kProbes - 1),
           "packed STR over a left box at the clamp differs from the Point model");
    SelfJoin line(grid(kRows, true, true));
    expect(line.run(0, kProbes, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_DEGENERATE_EXTENT)) ==
               diagonal(0, kProbes),
           "Points on a horizontal line do not each meet only themselves");
    std::vector<Row> column;
    for (uint64_t i = 0; i < kRows; ++i) column.push_back(point(0, 3. * double(i)));
    SelfJoin vertical(std::move(column));
    expect(vertical.run(0, kProbes, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_DEGENERATE_EXTENT)) ==
               diagonal(0, kProbes),
           "Points on a vertical line do not each meet only themselves");
    SelfJoin invalid(grid(kRows, false), std::vector<uint8_t>(kRows, 0));
    expect(invalid.run(invalid.request(0, kProbes, CUGEO_GEOMETRY_CUDA_DWITHIN, 0, true), kStr).empty(),
           "left rows without a valid key paired under STRICT_ASCENDING");
}

// Rows 1, 2 and 6: each strategy the knob forces runs whatever q and n, the
// quadtree only over Points; over squares it runs the BVH with decline NONE.
void forced_strategies() {
    for (const bool points : {false, true}) {
        SelfJoin side(grid(kRows, points));
        for (const auto operation : {uint32_t(CUGEO_GEOMETRY_CUDA_DWITHIN), uint32_t(CUGEO_GEOMETRY_CUDA_INTERSECTS)}) {
            const std::pair<const char*, Ran> knobs[] = {
                {"binary_bvh", bvh()}, {"packed_str", kStr}, {"quadtree", points ? kQuadtree : bvh()}};
            for (const auto& [knob, ran] : knobs) {
                force(knob);
                expect(side.run(0, 8, ran, operation) == diagonal(0, 8),
                       std::string(knob) + " forced differs from the model");
                force(nullptr);
            }
        }
    }
}

// What an ST_DWithin cursor at `radius` over `side`'s left rows [0, probes)
// ran, strategy NONE when its creation fails, and the owned bytes its creation
// committed at its peak beyond those at its start (cugeo_geometry_cuda_stats planned_peak
// beyond runtime_baseline).
struct Created {
    cugeo_geometry_cuda_candidate_strategy strategy = CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE;
    cugeo_geometry_cuda_candidate_decline decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE;
    uint64_t peak = 0;
};
Created created(const SelfJoin& side, uint64_t probes, double radius = 0) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    if (side.create(side.request(0, probes, CUGEO_GEOMETRY_CUDA_DWITHIN, radius), &cursor, &stats,
                    &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS)
        return {};
    auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
    const auto status = cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    call(status, diagnostic, "telemetry");
    return {telemetry.candidate_strategy, telemetry.candidate_decline,
            stats.planned_peak - stats.runtime_baseline};
}

// Admission charges what a build, its first page and its refinement batch
// commit (contracts/candidate-index-selection.md, Admission): under a shared
// limit at the owned peak of a creation that builds packed STR, selection
// builds again to the same peak; one byte below, it declines with CAPACITY at
// the peak of a forced BVH cursor, so before any build, keeps nothing, and
// returns the BVH's pairs.
void admission() {
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    for (const bool points : {false, true}) {
        uint64_t limit = UINT64_MAX;
        SelfJoin reference(grid(kRows, points), {}, &callbacks, &limit),
            unlimited(grid(kRows, points), {}, &callbacks, &limit),
            at_peak(grid(kRows, points), {}, &callbacks, &limit),
            below(grid(kRows, points), {}, &callbacks, &limit);
        const auto owned = reference.owned();
        expect(allocator.live.load() == 4 * owned && unlimited.owned() == owned &&
                   at_peak.owned() == owned && below.owned() == owned,
               "equal indexes own unequal bytes, or not the allocator's");
        force("binary_bvh");
        const auto bvh_side = created(reference, kProbes);
        force(nullptr);
        const auto selected = created(unlimited, kProbes);
        expect(bvh_side.strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH &&
                   selected.strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR &&
                   selected.decline == CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE,
               "the unlimited cursors did not run the BVH and packed STR");
        limit = owned + selected.peak;
        const auto admitted = created(at_peak, kProbes);
        expect(admitted.strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR &&
                   admitted.peak == selected.peak,
               "selection at the limit of the build's peak did not build as without one");
        limit = owned + selected.peak - 1;
        const auto retained = below.retained();
        const auto declined = created(below, kProbes);
        expect(declined.strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH &&
                   declined.decline == CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY,
               "one byte below the build's peak, the cursor ran strategy " +
                   std::to_string(declined.strategy) + " with decline " +
                   std::to_string(declined.decline));
        expect(declined.peak == bvh_side.peak,
               "a build admission declines peaked at " + std::to_string(declined.peak) +
                   " bytes, a forced BVH cursor at " + std::to_string(bvh_side.peak));
        expect(below.retained() == retained && below.owned() == owned,
               "a declined strategy left bytes in the index or context");
        expect(below.run(0, kProbes, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY)) ==
                   diagonal(0, kProbes),
               "the BVH after a refused overlay differs from the model");
    }
}

// Admission prices packed STR's footprint as the context commits it, so a
// build that fits is not refused and one that does not is declined before
// it (contracts/candidate-index-selection.md, Admission). Over a fresh index
// of kRows squares or, with `points`, Points, in its own context with the
// device allocator `allocator` (the default VMM mode when null) and pages of
// `output_rows` pairs, holding `probes` squares on the left when `probes`
// exceeds kProbes: the least room beyond the context's own owned bytes under
// which a selecting cursor runs packed STR equals, to the byte, the least
// under which a cursor CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE forces onto it runs it;
// and one byte below, the selecting cursor declines with CAPACITY at the
// creation peak of a forced BVH cursor under the same room, so it attempted
// no build: a footprint priced a byte short of what the build, workspace or
// refinement batch commits fails here on any device.
void admission_threshold(bool points, const cugeo_geometry_cuda_device_allocator* allocator, uint64_t probes,
                         uint64_t output_rows) {
    const auto name = std::string("packed STR over ") + (points ? "Points, " : "squares, ") +
                      std::to_string(probes) + " probes, pages of " + std::to_string(output_rows) +
                      (allocator ? ", caller allocator" : ", VMM");
    const auto at = [&](uint64_t room) {
        uint64_t limit = UINT64_MAX;
        SelfJoin side(grid(kRows, points), {}, allocator, &limit, output_rows);
        if (probes > kProbes) side.with_left(grid(probes, false));
        limit = side.owned() + room;
        return created(side, probes);
    };
    const auto threshold = [&] {
        uint64_t refused = 0, fits = uint64_t{64} << 20;
        expect(at(fits).strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR &&
                   at(refused).strategy != CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR,
               name + ": packed STR ran without room, or not in 64 MiB");
        while (fits - refused > 1) {
            const auto room = refused + (fits - refused) / 2;
            (at(room).strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR ? fits : refused) = room;
        }
        return fits;
    };
    force("packed_str");
    const auto by_knob = threshold();
    force(nullptr);
    const auto selected = threshold();
    expect(selected == by_knob, name + " is selected from " + std::to_string(selected) +
                                    " bytes of room but runs forced from " +
                                    std::to_string(by_knob));
    const auto declined = at(selected - 1);
    force("binary_bvh");
    const auto bvh_side = at(selected - 1);
    force(nullptr);
    expect(declined.strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH &&
               declined.decline == CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY &&
               bvh_side.strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH,
           name + ": a byte below the threshold, the cursor ran strategy " +
               std::to_string(declined.strategy) + " with decline " +
               std::to_string(declined.decline));
    expect(declined.peak == bvh_side.peak,
           name + ": a declined cursor peaked at " + std::to_string(declined.peak) +
               " bytes, a forced BVH cursor at " + std::to_string(bvh_side.peak));
}

// admission_threshold in the default VMM mode, where a buffer below the
// allocation granularity takes a slot of a shared page, over squares and
// Points; and under a caller allocator over twice as many probes as indexed
// squares, whose workspace exceeds packed STR's build staging, with pages of
// kPage pairs and of up to 2^16, which near the threshold leave the first
// page below output_rows, following the room left beside the overlay.
void admission_thresholds() {
    admission_threshold(false, nullptr, kProbes, kPage);
    admission_threshold(true, nullptr, kProbes, kPage);
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    admission_threshold(false, &callbacks, 2 * kRows, kPage);
    admission_threshold(false, &callbacks, 2 * kRows, uint64_t{1} << 16);
}

// Each left row's right rows in emission order.
std::map<uint64_t, std::vector<uint64_t>> by_left_row(const PairSequence& pairs) {
    std::map<uint64_t, std::vector<uint64_t>> out;
    for (const auto& [left, right] : pairs) out[left].push_back(right);
    return out;
}

// A refinement batch the device allocator refuses after packed STR, selected,
// or the quadtree, forced, counted (contracts/candidate-index-selection.md, Admission): the
// cursor releases the overlay's workspace and storage and the overlay it
// built, reruns its storage, count and batch with the BVH, and reports
// CAPACITY. Each left row then has the right rows of a forced BVH cursor in
// the same order, the cursor owns what that cursor owns, and its release
// returns the context to what it owned before. An overlay an earlier cursor
// built, which that cursor still uses, stays with the index, and the earlier
// cursor drains its pairs. With `pending_errors` the refusal also leaves
// cudaErrorMemoryAllocation pending, as a pool out of device memory does. An
// allocator failure (a status other than CUGEO_GEOMETRY_CUDA_CAPACITY) at the batch fails
// creation with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR. A refused BVH batch, of a forced BVH or
// after the overlay's, fails creation with CUGEO_GEOMETRY_CUDA_CAPACITY. A creation's batch
// is its last request; a reference creation in the same state locates it.
void refused_batch(bool pending_errors) {
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    // Under a radius of 3.5 each grid Point meets itself and up to four
    // neighbours.
    const auto request = [](const SelfJoin& side) {
        return side.request(0, kProbes, CUGEO_GEOMETRY_CUDA_DWITHIN, 3.5);
    };
    // The bytes side's context owns beyond its own while the cursor of
    // `request` runs `ran`, its pairs, and the number of requests its creation
    // makes; once released, the context owns only that and what the index
    // retains beyond its own.
    struct Grown {
        uint64_t bytes = 0, requests = 0;
    };
    const auto owned_growth = [&](const SelfJoin& side, Ran ran, PairSequence* pairs) {
        const auto owned = side.owned(), retained = side.retained();
        const auto from = allocator.requested().size();
        Grown out;
        side.run(request(side), ran, nullptr, [&] {
            out.bytes = side.owned() - owned;
            out.requests = allocator.requested().size() - from;
        }, pairs);
        expect(side.owned() - owned == side.retained() - retained,
               "a released cursor left bytes in the context");
        return out;
    };
    // The status of creating side's cursor with request `at` of it refused
    // with `refusal`, `before` running as the allocator refuses, and then the
    // request `second` after it too when nonzero.
    const auto refused_at = [&](const SelfJoin& side, uint64_t at, std::function<void()> before,
                                uint64_t second = 0, cugeo_geometry_cuda_status refusal = CUGEO_GEOMETRY_CUDA_CAPACITY) {
        allocator.refusal = refusal;
        allocator.refuse_request = allocator.requested().size() + at;
        allocator.before_refusal = [&, before, second] {
            if (before) before();
            if (second) allocator.refuse_request = allocator.refuse_request.load() + second;
        };
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        const auto status = side.create(request(side), &cursor, nullptr, &diagnostic);
        if (cursor) cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        allocator.refuse_request = UINT64_MAX;
        allocator.before_refusal = nullptr;
        allocator.refusal = CUGEO_GEOMETRY_CUDA_CAPACITY;
        return status;
    };
    SelfJoin by_knob(grid(kRows, true), {}, &callbacks);
    PairSequence bvh_pairs;
    force("binary_bvh");
    const auto bvh_growth = owned_growth(by_knob, bvh(), &bvh_pairs);
    expect(refused_at(by_knob, bvh_growth.requests - 1, nullptr) == CUGEO_GEOMETRY_CUDA_CAPACITY,
           "a forced BVH whose batch is refused did not fail with CUGEO_GEOMETRY_CUDA_CAPACITY");
    force(nullptr);
    expect(bvh_pairs.size() > kProbes, "the radius paired no neighbours");
    const PairBag bvh_bag(bvh_pairs.begin(), bvh_pairs.end());
    // Runs `ran` with the batch of its creation, request `batch`, refused.
    const auto refused_run = [&](const SelfJoin& side, uint64_t batch, PairSequence* pairs) {
        allocator.refuse_request = allocator.requested().size() + batch;
        const auto growth = owned_growth(side, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY), pairs);
        allocator.refuse_request = UINT64_MAX;
        allocator.before_refusal = nullptr;
        return growth;
    };
    for (const bool quadtree : {false, true}) {
        const auto ran = quadtree ? kQuadtree : kStr;
        force(quadtree ? "quadtree" : nullptr);
        SelfJoin selected(grid(kRows, true), {}, &callbacks),
            refused(grid(kRows, true), {}, &callbacks),
            out_of_memory(grid(kRows, true), {}, &callbacks),
            other(grid(kRows, true), {}, &callbacks), both(grid(kRows, true), {}, &callbacks),
            held_reference(grid(kRows, true), {}, &callbacks),
            held(grid(kRows, true), {}, &callbacks);
        PairSequence unused;
        const auto batch = owned_growth(selected, ran, &unused).requests - 1;
        const auto refusals = allocator.refusals.load();
        for (const auto* side : {&refused, &out_of_memory}) {
            if (side == &out_of_memory && !pending_errors) continue;
            allocator.before_refusal = side == &refused ? std::function<void()>() : [] {
                void* never = nullptr;
                expect(cudaMalloc(&never, size_t{1} << 62) == cudaErrorMemoryAllocation,
                       "an impossible cudaMalloc did not run out of memory");
            };
            const auto retained = side->retained();
            PairSequence pairs;
            const auto growth = refused_run(*side, batch, &pairs);
            expect(growth.bytes == bvh_growth.bytes && side->retained() == retained,
                   "the refused batch's cursor kept the overlay's workspace or overlay");
            expect(by_left_row(pairs) == by_left_row(bvh_pairs),
                   "the BVH after a refused batch differs from a forced BVH");
        }
        // A cursor that built the overlay stays live while another's batch,
        // over the overlay it holds, is refused.
        const auto earlier_of = [&](const SelfJoin& side) {
            auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
            call(side.create(request(side), &cursor, nullptr, &diagnostic), diagnostic,
                 "earlier cursor create");
            return std::unique_ptr<cugeo_geometry_cuda_region_pair_cursor, void (*)(cugeo_geometry_cuda_region_pair_cursor*)>(
                cursor, [](cugeo_geometry_cuda_region_pair_cursor* c) { cugeo_geometry_cuda_region_pair_cursor_release(c); });
        };
        uint64_t held_batch = 0;
        {
            const auto earlier = earlier_of(held_reference);
            held_batch = owned_growth(held_reference, ran, &unused).requests - 1;
        }
        {
            const auto earlier = earlier_of(held);
            const auto retained = held.retained();
            PairSequence pairs;
            refused_run(held, held_batch, &pairs);
            expect(held.retained() == retained,
                   "a refused batch released an overlay an earlier cursor built");
            expect(by_left_row(pairs) == by_left_row(bvh_pairs),
                   "the BVH after a refused batch over a held overlay differs from a forced BVH");
            expect(drain(earlier.get(), kPage, false) == bvh_bag,
                   "the cursor that built the overlay differs from a forced BVH after another's "
                   "batch was refused");
        }
        const auto failed = refused_at(other, batch, nullptr, 0, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
        expect(failed == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "an allocator failure at the batch gave status " +
                                                 std::to_string(failed) +
                                                 ", not CUGEO_GEOMETRY_CUDA_DEVICE_ERROR");
        // The rerun BVH's batch is the last of a forced BVH's requests.
        const auto status = refused_at(both, batch, nullptr, bvh_growth.requests);
        expect(status == CUGEO_GEOMETRY_CUDA_CAPACITY, "a refused BVH batch gave status " +
                                             std::to_string(status) + ", not CUGEO_GEOMETRY_CUDA_CAPACITY");
        expect(allocator.refusals.load() - refusals == (pending_errors ? 6u : 5u),
               "the allocator did not refuse each batch once");
    }
    force(nullptr);
}

// Rows 4 and 14: a build that refuses runs the BVH with CONSTRUCTION_FAILED
// and keeps nothing of the failed build, also when the index holds another
// overlay. CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE refuses packed STR or the
// quadtree after its allocations and, with `refused_launches`, the quadtree
// build's first kernel launch, which the driver refuses as an invalid
// configuration; memcheck reports that deliberate API error, so the
// sanitizer entries run without it.
void build_failure(bool refused_launches) {
    set("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE", "packed_str");
    SelfJoin squares(grid(kRows, false));
    const auto owned = squares.owned();
    const auto index = squares.retained();
    expect(squares.run(0, kProbes, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CONSTRUCTION_FAILED)) ==
               diagonal(0, kProbes),
           "the BVH after a failed packed-STR build differs from the square model");
    expect(squares.retained() == index && squares.owned() == owned,
           "a failed build left bytes in the index or context");
    set("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE", "quadtree");
    SelfJoin points(grid(kRows, true));
    expect(points.run(0, kProbes, kStr) == diagonal(0, kProbes),
           "selected packed STR differs from the Point model");
    const auto overlay = points.retained();
    force("quadtree");
    expect(points.run(0, kProbes, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CONSTRUCTION_FAILED)) ==
               diagonal(0, kProbes),
           "the BVH after a failed quadtree build differs from the Point model");
    expect(points.retained() == overlay, "a failed quadtree build left bytes in the index");
    if (refused_launches) {
        set("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE", "quadtree_launch");
        expect(points.run(0, kProbes, bvh(CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CONSTRUCTION_FAILED)) ==
                   diagonal(0, kProbes),
               "the BVH after a refused quadtree launch differs from the Point model");
        expect(points.retained() == overlay, "a refused quadtree launch left bytes in the index");
        set("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE", nullptr);
        expect(points.run(0, kProbes, kQuadtree) == diagonal(0, kProbes),
               "the quadtree after a refused launch differs from the Point model");
    }
    force(nullptr);
    set("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE", nullptr);
}

// A device allocator that returns an allocator failure status, not
// CUGEO_GEOMETRY_CUDA_CAPACITY, for the first or second request of a selected packed-STR or
// forced quadtree build fails creation with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR (cugeo_geometry_cuda_device_allocator,
// api.h) and keeps nothing of the build: only a build's own refusal falls back
// with CONSTRUCTION_FAILED (build_failure).
void failed_build_allocation() {
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    const auto requests = [&](const SelfJoin& side, Ran ran) {
        const auto from = allocator.requested().size();
        side.run(0, kProbes, ran);
        const auto all = allocator.requested();
        return std::vector<uint64_t>(all.begin() + std::ptrdiff_t(from), all.end());
    };
    for (const bool quadtree : {false, true}) {
        SelfJoin bvh_side(grid(kRows, quadtree), {}, &callbacks),
            selected(grid(kRows, quadtree), {}, &callbacks);
        force("binary_bvh");
        const auto bvh_requests = requests(bvh_side, bvh());
        force(quadtree ? "quadtree" : nullptr);
        const auto overlay_requests = requests(selected, quadtree ? kQuadtree : kStr);
        const auto build = uint64_t(std::mismatch(overlay_requests.begin(), overlay_requests.end(),
                                                  bvh_requests.begin(), bvh_requests.end())
                                        .first -
                                    overlay_requests.begin());
        expect(build + 1 < overlay_requests.size(), "the build made fewer than two requests");
        for (const uint64_t at : {build, build + 1}) {
            SelfJoin failing(grid(kRows, quadtree), {}, &callbacks);
            const auto owned = failing.owned();
            const auto retained = failing.retained();
            const auto refusals = allocator.refusals.load();
            allocator.refusal = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
            allocator.refuse_request = allocator.requested().size() + at;
            auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
            const auto status =
                failing.create(failing.request(0, kProbes), &cursor, nullptr, &diagnostic);
            if (cursor) cugeo_geometry_cuda_region_pair_cursor_release(cursor);
            allocator.refuse_request = UINT64_MAX;
            allocator.refusal = CUGEO_GEOMETRY_CUDA_CAPACITY;
            expect(status == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                   std::string(quadtree ? "a quadtree" : "a packed-STR") +
                       " build allocator failure gave status " + std::to_string(status) +
                       ", not CUGEO_GEOMETRY_CUDA_DEVICE_ERROR");
            expect(allocator.refusals.load() - refusals == 1,
                   "the allocator did not fail the build's request");
            expect(failing.owned() == owned && failing.retained() == retained,
                   "a build allocator failure left bytes in the index or context");
        }
    }
    force(nullptr);
}

using cugeo_geometry_cuda::primitives::CallSite;

// The bit of `site` in the runtime fault seam's site masks.
constexpr uint32_t bit(CallSite site) { return uint32_t{1} << static_cast<uint32_t>(site); }

// What a creation that selects packed STR over squares (or, with `quadtree`,
// is forced onto the quadtree over Points) on a fresh index did when the call `arm` arms
// failed with cudaErrorInvalidValue.
struct FailedCall {
    std::string where;
    cugeo_geometry_cuda_status status;
    uint32_t sites;
    cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry;
    bool model_pairs;
    uint64_t kept, owned;
};
FailedCall fail_call(const cugeo::geometry::cuda::test::RuntimeFaults& faults, bool quadtree,
                     const std::function<void()>& arm, const std::string& where) {
    SelfJoin failing(grid(kRows, quadtree));
    const auto owned = failing.owned();
    const auto retained = failing.retained();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    arm();
    const auto status = failing.create(failing.request(0, kProbes), &cursor, nullptr, &diagnostic);
    const bool fired = faults.fired();
    faults.disarm();
    FailedCall out{where, status, faults.fired_sites(), descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>(),
                   false, 0, 0};
    expect(fired, where + ": the call was not made");
    if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
        call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &out.telemetry, &diagnostic), diagnostic,
             "telemetry");
        out.model_pairs = drain(cursor, kPage, false) == diagonal(0, kProbes);
    }
    if (cursor) cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    out.kept = failing.retained() - retained;
    out.owned = failing.owned() - owned;
    out.where += " (sites " + std::to_string(out.sites) + ")";
    return out;
}

// Asserts that `failed` failed creation with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR and kept
// nothing in the index or context.
void expect_device_error(const FailedCall& failed) {
    expect(failed.status == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, failed.where + ": status " +
                                                    std::to_string(failed.status) +
                                                    ", not CUGEO_GEOMETRY_CUDA_DEVICE_ERROR");
    expect(failed.kept == 0 && failed.owned == 0, failed.where + ": bytes left in the index or context");
}

// A creation as fail_call makes it, with no call failed: the site mask of
// each of its calls to `api`, and the bytes its overlay keeps with the index.
// It must run packed STR, or the forced quadtree, with the model's pairs.
struct Traced {
    std::vector<uint32_t> sites;
    uint64_t overlay;
};
Traced trace_creation(const cugeo::geometry::cuda::test::RuntimeFaults& faults, bool quadtree, int api,
                      const std::string& name) {
    const auto selected = quadtree ? kQuadtree : kStr;
    SelfJoin held(grid(kRows, quadtree));
    const auto retained = held.retained();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    faults.reset();
    call(held.create(held.request(0, kProbes), &cursor, nullptr, &diagnostic), diagnostic,
         "region-pair cursor create");
    Traced out{{}, 0};
    for (uint64_t nth = 1; nth <= faults.calls(api); ++nth) out.sites.push_back(faults.call_sites(api, nth));
    auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
    call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic), diagnostic,
         "telemetry");
    const bool model = drain(cursor, kPage, false) == diagonal(0, kProbes);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    expect(telemetry.candidate_strategy == selected.strategy &&
               telemetry.candidate_decline == selected.decline && model,
           name + ": the traced creation did not run the selected strategy");
    out.overlay = held.retained() - retained;
    return out;
}

// The failed CUDA calls of failed_build_call's merge-tier entry, each the
// first call of its API made inside the call site `at` (src/primitives/
// call_site.h) and none of `outside`, or with `every` each such call in
// turn, so each names the code it fails wherever that code places it. Packed
// STR: its build-context check's device query, first reached in admission's
// size query; every device query of its sequence's bridge call; the build's
// own first memset and copy, outside any primitive; the stream check of the
// first primitive call, in admission's size query, and the span check of
// the first primitive execute; and with `admission` every device query of
// its batch cursor's requirement query in admission (the bridge's and CCCL's
// own), the calls of the site before the creation's first call of the API
// inside the overlay's construction. That query makes no device attribute
// query: CUB's size query returns before it reads the SM count, and its PTX
// version query uses cudaFuncGetAttributes. And, `published`, the first
// device query of its batch cursor's start, in its requirement query, and the
// first outside that query, in the start's own layout query. The quadtree: its size query's device
// query; its build's first memset and device query outside any primitive or
// size query; and its overlay construction's first copy, as the build itself
// makes none. Each: the stream query of the creation's final synchronize,
// `published`. A `published` call comes after the overlay's publication, which
// keeps the overlay with the index (contracts/candidate-index-selection.md)
// and nothing of the cursor.
struct Representative {
    bool quadtree;
    int api;
    CallSite at;
    uint32_t outside;
    bool every = false;
    bool published = false;
    bool admission = false;
};
constexpr uint32_t kNested = bit(CallSite::Primitive) | bit(CallSite::PackedStrSequence) |
                             bit(CallSite::CursorWindow) | bit(CallSite::PackedStrBuildContext) |
                             bit(CallSite::QuadtreeSizeQuery);
constexpr Representative kRepresentatives[] = {
    {false, cugeo::geometry::cuda::test::kGetDevice, CallSite::PackedStrBuildContext, 0},
    {false, cugeo::geometry::cuda::test::kGetDevice, CallSite::PackedStrSequence, 0, true},
    {false, cugeo::geometry::cuda::test::kMemsetAsync, CallSite::PackedStrBuild, kNested},
    {false, cugeo::geometry::cuda::test::kMemcpyAsync, CallSite::PackedStrBuild, kNested},
    {false, cugeo::geometry::cuda::test::kStreamGetCtx, CallSite::Primitive, 0},
    {false, cugeo::geometry::cuda::test::kPointerGetAttributes, CallSite::Primitive, 0},
    {false, cugeo::geometry::cuda::test::kGetDevice, CallSite::BatchRequirements, 0, true, false, true},
    {false, cugeo::geometry::cuda::test::kGetDevice, CallSite::BatchCursor, 0, false, true},
    {false, cugeo::geometry::cuda::test::kGetDevice, CallSite::BatchCursor, bit(CallSite::BatchRequirements),
     false, true},
    {true, cugeo::geometry::cuda::test::kGetDevice, CallSite::QuadtreeSizeQuery, 0},
    {true, cugeo::geometry::cuda::test::kMemsetAsync, CallSite::QuadtreeBuild, kNested},
    {true, cugeo::geometry::cuda::test::kMemcpyAsync, CallSite::Overlay, kNested},
    {true, cugeo::geometry::cuda::test::kGetDevice, CallSite::QuadtreeBuild, kNested},
    {false, cugeo::geometry::cuda::test::kStreamGetCtx, CallSite::CreationSynchronize, 0, false, true},
    {true, cugeo::geometry::cuda::test::kStreamGetCtx, CallSite::CreationSynchronize, 0, false, true},
};

// kAbsorbing: the sites at which a failed call may still let creation
// succeed with the model's pairs, running the strategy with decline NONE and
// keeping its overlay: a cursor window's device query (cursor_window_ctas
// plans a window of one CTA). kBatch: a batch cursor's requirement query and
// its start, plan and pages (src/primitives/call_site.h), whose failed calls
// are device errors, never a decline or a refusal.
constexpr uint32_t kAbsorbing = bit(CallSite::CursorWindow);
constexpr uint32_t kBatch = bit(CallSite::BatchRequirements) | bit(CallSite::BatchCursor);

// A packed-STR selecting creation whose batch cursor requirement query sees
// another device current: the seam's misreport_device makes the bridge's
// device check in the query's first primitive size query (the site's first
// cudaGetDevice) report the next ordinal, which the primitive does not accept
// (CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID). That is misuse, not a resource limit, so it is
// never a CAPACITY decline (contracts/candidate-index-selection.md,
// Admission): in admission it fails creation with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR keeping
// nothing; in the workspace's query, after the overlay's publication, with
// CUGEO_GEOMETRY_CUDA_DEVICE_ERROR keeping the published overlay with the index.
void mismatched_device(const cugeo::geometry::cuda::test::RuntimeFaults& faults) {
    using namespace cugeo::geometry::cuda::test;
    force(nullptr);
    int device = -1;
    expect(cudaGetDevice(&device) == cudaSuccess, "cudaGetDevice");
    const auto traced = trace_creation(faults, false, kGetDevice, "packed-STR");
    uint64_t admission = 0;
    for (const auto sites : traced.sites) {
        if (sites & bit(CallSite::Overlay)) break;
        admission += (sites & bit(CallSite::BatchRequirements)) != 0;
    }
    expect(admission > 0 && admission < traced.sites.size(),
           "packed-STR: no requirement query in admission, or no overlay construction");
    const uint32_t outside = bit(CallSite::BatchCursor);
    for (const bool published : {false, true}) {
        const uint64_t nth = published ? admission + 1 : 1;
        faults.misreport_device(device + 1);
        const auto failed = fail_call(faults, false, [&] {
            faults.arm_at(kGetDevice, bit(CallSite::BatchRequirements), outside, nth,
                          int(cudaErrorInvalidValue));
        }, std::string("packed-STR creation, another device current in the ") +
               (published ? "workspace's" : "admission's") + " batch requirement query");
        faults.misreport_device(-1);
        expect(failed.status == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
               failed.where + ": status " + std::to_string(failed.status) + ", decline " +
                   std::to_string(failed.telemetry.candidate_decline) + ", not CUGEO_GEOMETRY_CUDA_DEVICE_ERROR");
        expect(failed.owned == failed.kept && failed.kept == (published ? traced.overlay : 0),
               failed.where + ": kept other than " +
                   (published ? "the published overlay" : "nothing"));
    }
}

// A failed CUDA call (cudaErrorInvalidValue, or CUDA_ERROR_INVALID_VALUE for
// cuStreamGetCtx, from the preloaded runtime fault seam, runtime_faults.hpp)
// in a creation that selects packed STR over squares or is forced onto the
// quadtree over Points fails creation with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR: a failed CUDA call of a
// build or its size query is never its refusal (build_failure). Without
// `sweep`, each kRepresentatives call fails: one before the overlay's
// publication keeps nothing, and one after it, `published`, keeps the
// published overlay with the index and nothing else. With
// `sweep` (the nightly entry), every call of the creation to each API but
// cudaFuncGetAttributes fails in turn, each on a fresh index, and the seam
// reports the sites it was made inside, which must be those of the same call
// in a traced creation. Each fails creation with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, keeping
// nothing or, once the build has published, the overlay with the index; the
// failures that keep nothing come first. Only a call at a kAbsorbing site may
// succeed: each build reaches its cursor window and every failed query there
// succeeds. Per strategy, each kBatch site makes a call whose failure is
// CUGEO_GEOMETRY_CUDA_DEVICE_ERROR. The sweep runs on the device as it reports itself and
// again as one without cooperative launch, whose cursor window queries
// differ.
void failed_build_call(bool sweep) {
    using namespace cugeo::geometry::cuda::test;
    const auto faults = load_runtime_faults();
    const auto invalid = [](int api) {
        return api == kStreamGetCtx ? int(CUDA_ERROR_INVALID_VALUE) : int(cudaErrorInvalidValue);
    };
    if (!sweep) {
        for (const bool quadtree : {false, true}) {
            force(quadtree ? "quadtree" : nullptr);
            const auto name = std::string(quadtree ? "quadtree" : "packed-STR");
            for (const auto& fault : kRepresentatives) {
                if (fault.quadtree != quadtree) continue;
                uint64_t calls = 1, overlay = 0;
                if (fault.every || fault.published) {
                    const auto traced = trace_creation(faults, quadtree, fault.api, name);
                    overlay = traced.overlay;
                    calls = 0;
                    bool built = false;
                    for (const auto sites : traced.sites) {
                        built = built || (sites & bit(CallSite::Overlay));
                        if (fault.admission && built) break;
                        calls += (sites & bit(fault.at)) && !(sites & fault.outside);
                    }
                    expect(!fault.admission || built,
                           name + ": no " + kApiNames[fault.api] + " call in the overlay's construction");
                    if (!fault.every) calls = std::min<uint64_t>(calls, 1);
                    expect(calls > 0, name + ": no " + kApiNames[fault.api] + " call of site " +
                                          std::to_string(static_cast<uint32_t>(fault.at)));
                }
                for (uint64_t nth = 1; nth <= calls; ++nth) {
                    const auto where = name + " creation, failed " +
                                       (fault.every ? std::string(kApiNames[fault.api]) + " " +
                                                          std::to_string(nth)
                                                    : "first " + std::string(kApiNames[fault.api])) +
                                       " of site " + std::to_string(static_cast<uint32_t>(fault.at));
                    const auto failed = fail_call(faults, quadtree, [&] {
                        faults.arm_at(fault.api, bit(fault.at), fault.outside, nth, invalid(fault.api));
                    }, where);
                    if (!fault.published) {
                        expect_device_error(failed);
                        continue;
                    }
                    expect(failed.status == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                           failed.where + ": status " + std::to_string(failed.status) +
                               ", not CUGEO_GEOMETRY_CUDA_DEVICE_ERROR");
                    expect(overlay > 0 && failed.kept == overlay && failed.owned == failed.kept,
                           failed.where + ": kept other than the published overlay");
                }
            }
        }
        mismatched_device(faults);
        force(nullptr);
        return;
    }
    for (const bool cooperative : {true, false})
    for (const bool quadtree : {false, true}) {
        faults.without_cooperative_launch(!cooperative);
        const auto name = std::string(quadtree ? "quadtree" : "packed-STR") +
                          (cooperative ? "" : " without cooperative launch");
        const auto selected = quadtree ? kQuadtree : kStr;
        force(quadtree ? "quadtree" : nullptr);
        uint32_t batch_errors = 0;
        for (const int api : {kMemsetAsync, kMemcpyAsync, kGetDevice, kDeviceGetAttribute,
                              kPointerGetAttributes, kStreamGetCtx}) {
            const auto [traced, overlay] = trace_creation(faults, quadtree, api, name);
            expect(overlay > 0, name + ": the traced creation built no overlay");
            bool kept_overlay = false;
            uint64_t errors = 0, in_build = 0, absorbed = 0, windows = 0;
            for (uint64_t nth = 1; nth <= traced.size(); ++nth) {
                const auto failed = fail_call(faults, quadtree, [&] { faults.arm(api, nth, invalid(api)); },
                                              name + " creation, failed " + kApiNames[api] + " " +
                                                  std::to_string(nth));
                expect(failed.sites == traced[nth - 1],
                       failed.where + ": made at other sites than the traced creation's call");
                if (failed.status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
                    expect(failed.sites & kAbsorbing, failed.where + ": a creation succeeded");
                    expect(failed.telemetry.candidate_strategy == selected.strategy &&
                               failed.telemetry.candidate_decline == selected.decline &&
                               failed.model_pairs && failed.owned == failed.kept,
                           failed.where + ": a creation that succeeded ran strategy " +
                               std::to_string(failed.telemetry.candidate_strategy) +
                               " with decline " +
                               std::to_string(failed.telemetry.candidate_decline));
                    expect(failed.kept == overlay,
                           failed.where + ": an absorbed failure did not keep its overlay");
                    ++absorbed;
                    windows += (failed.sites & bit(CallSite::CursorWindow)) != 0;
                    continue;
                }
                expect(failed.status == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                       failed.where + ": status " + std::to_string(failed.status) +
                           ", not CUGEO_GEOMETRY_CUDA_DEVICE_ERROR");
                expect(failed.owned == failed.kept && (failed.kept == 0 || failed.kept == overlay),
                       failed.where + ": bytes left in the index or context");
                expect(!(kept_overlay && failed.kept == 0),
                       failed.where + ": kept nothing after an earlier failure kept the overlay");
                kept_overlay = kept_overlay || failed.kept;
                batch_errors |= failed.sites & kBatch;
                ++errors;
                in_build += (failed.sites & bit(CallSite::Overlay)) && !failed.kept;
            }
            uint64_t window_calls = 0;
            for (const auto sites : traced) window_calls += (sites & bit(CallSite::CursorWindow)) != 0;
            expect(api != kDeviceGetAttribute || (window_calls > 0 && windows == window_calls),
                   name + ": the build's cursor window queries were not reached, or not all "
                          "absorbed (" + std::to_string(windows) + " of " +
                          std::to_string(window_calls) + ")");
            expect(api == kStreamGetCtx || in_build > 0,
                   name + ": no failed " + kApiNames[api] + " call fell inside the build");
            std::cout << name << " creation: failed " << traced.size() << ' ' << kApiNames[api]
                      << " calls: " << errors << " CUGEO_GEOMETRY_CUDA_DEVICE_ERROR (" << in_build
                      << " in the overlay's construction, keeping nothing), " << absorbed
                      << " absorbed (" << windows << " at cursor windows)\n";
        }
        expect(batch_errors == kBatch, name + ": a batch cursor site made no failed call (failed at " +
                                           std::to_string(batch_errors) + ")");
    }
    faults.without_cooperative_launch(0);
    force(nullptr);
}

}  // namespace

int main(int argc, char** argv) {
    // --sanitizer: the compute-sanitizer entries, without the cases that make
    // deliberate CUDA API errors and without admission_thresholds, whose
    // searches build over a hundred fresh contexts; `--sanitizer rules` runs
    // the rule table's cold, warm and forced cases alone, `--sanitizer guards`
    // its guards alone and `--sanitizer failures` the admission, refusal and
    // failure cases alone. --runtime-faults and
    // --runtime-fault-sweep: failed_build_call alone, its representative
    // faults or its sweep, in the entries that preload the runtime fault seam.
    const std::string mode = argc > 1 ? argv[1] : "";
    const bool sanitizer = mode == "--sanitizer";
    const std::string part = sanitizer && argc > 2 ? argv[2] : "";
    if (!part.empty() && part != "rules" && part != "guards" && part != "failures") {
        std::cerr << "usage: " << argv[0] << " [--sanitizer [rules|guards|failures]]\n";
        return 2;
    }
    try {
        force(nullptr);
        set("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE", nullptr);
        if (mode == "--runtime-faults" || mode == "--runtime-fault-sweep") {
            failed_build_call(mode == "--runtime-fault-sweep");
            std::cout << "region-pair candidate selection runtime faults passed\n";
            return 0;
        }
        if (part.empty() || part == "rules") {
            cold();
            warm();
        }
        if (part.empty() || part == "guards") guards();
        if (part.empty() || part == "rules") forced_strategies();
        if (part.empty() || part == "failures") {
            admission();
            if (!sanitizer) admission_thresholds();
            build_failure(!sanitizer);
            refused_batch(!sanitizer);
            failed_build_allocation();
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "region-pair candidate selection passed\n";
    return 0;
}
