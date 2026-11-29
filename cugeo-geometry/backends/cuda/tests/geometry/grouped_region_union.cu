// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_union_harness.hpp"
#include "src/device/grouped_region_union.h"
#include "src/device/workspace_scope.h"
#include "tests/geometry/overlay_tolerance.hpp"
#include "workspace_tracking.hpp"

#include <cstdio>
#include <iostream>
#include <limits>

namespace {
using namespace union_harness;

struct Launched {
    ru::Result result;
    bool exhausted = false;
    uint64_t allocations = 0, peak = 0, requested = 0;
};

// Refuses an allocation that would hold more than `cap` bytes at once, as a
// device budget does. When `deferred`, a release keeps its memory charged
// until the next download or drain, as a workspace that defers its
// releases does (segments/workspace.h).
class CappedWorkspace final : public workspace_tracking::DeviceWorkspace {
  public:
    uint64_t cap = UINT64_MAX;
    bool deferred = false;
    void* allocate(uint64_t bytes) override {
        if (bytes > cap - held()) throw std::bad_alloc();
        return DeviceWorkspace::allocate(bytes);
    }
    void release(void* p) override {
        if (deferred) retired_.push_back(p);
        else DeviceWorkspace::release(p);
    }
    void download(void* h, const void* d, uint64_t bytes) override {
        DeviceWorkspace::download(h, d, bytes);
        free_retired();
    }
    void drain() override {
        checked(cudaStreamSynchronize(stream), "drain stream");
        free_retired();
    }

  private:
    void free_retired() {
        for (void* p : retired_) DeviceWorkspace::release(p);
        retired_.clear();
    }
    std::vector<void*> retired_;
};

// The grouped union of `host` on a stream of its own, its output ready;
// every scratch allocation is released whether it succeeds or fails.
Launched launch(const HostColumn& host, const std::vector<uint64_t>& offsets,
                ru::OutputSink& sink, const ru::Options& options, uint64_t fail_at,
                uint64_t cap = UINT64_MAX, bool deferred = false) {
    DeviceColumn device(host);
    DeviceArray<uint64_t> groups(offsets);
    const cugeo_geometry_cuda::geometry::GeometryColumn in{
        device.coordinates.data, device.row_parts.data, device.part_rings.data,
        device.ring_coordinates.data, device.states.data, device.families.data,
        device.dimensions.data, device.rows, device.parts, device.rings, device.vertices};
    cudaStream_t stream;
    cudaEvent_t ready;
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    checked(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "event");
    checked(cudaEventRecord(ready, nullptr), "uploads ready");
    checked(cudaStreamWaitEvent(stream, ready), "order uploads");
    Launched out;
    {
        CappedWorkspace ws;
        ws.stream = stream;
        ws.fail_at = fail_at;
        ws.cap = cap;
        ws.deferred = deferred;
        try {
            out.result = cugeo_geometry_cuda::grouped_region_union::run(in, groups.data, offsets.size() - 1,
                                                          ws, sink, options);
        } catch (const std::bad_alloc&) { out.exhausted = true; }
        ws.drain();
        expect(ws.live == 0, "scratch released after success or allocation failure");
        out.allocations = ws.attempts;
        out.peak = ws.peak();
        out.requested = ws.requested();
    }
    checked(cudaStreamSynchronize(stream), "output ready after scratch release");
    checked(cudaEventDestroy(ready), "destroy event");
    checked(cudaStreamDestroy(stream), "destroy stream");
    return out;
}

// The rows of a run that was not refused match `expected`.
Launched check(const HostColumn& host, const std::vector<uint64_t>& offsets,
               const std::vector<Geometry>& expected, const ru::Options& options = {},
               uint64_t fail_at = UINT64_MAX, uint64_t cap = UINT64_MAX,
               bool deferred = false) {
    expect(offsets.size() == expected.size() + 1, "group count");
    TestSink sink(expected.size());
    const auto run = launch(host, offsets, sink, options, fail_at, cap, deferred);
    expect(!run.exhausted || fail_at != UINT64_MAX || cap != UINT64_MAX,
           "no allocation refused without a failure or a cap");
    if (run.exhausted) return run;
    expect(run.result.cuda_status == 0 && run.result.failure == ru::kNone &&
           !run.result.exceeds_points, "grouped union status");
    const auto rows = sink.rows();
    expect(rows.size() == expected.size(), "every group survives");
    for (size_t g = 0; g < expected.size(); ++g) {
        bool present = false;
        overlay_tolerance::Operands operands;
        for (uint64_t m = offsets[g]; m < offsets[g + 1]; ++m) {
            present = present || host.states[m] != 0;
            if (host.states[m] != 2) continue;
            const uint64_t begin = host.ring_coordinates[host.part_rings[host.row_parts[m]]];
            const uint64_t end = host.ring_coordinates[host.part_rings[host.row_parts[m + 1]]];
            for (uint64_t v = begin; v < end; ++v)
                operands.add(P{host.coordinates[4 * v], host.coordinates[4 * v + 1]});
        }
        const uint8_t state = !present ? 0 : expected[g].empty() ? 1 : 2;
        expect(rows[g].first == state, "group presence " + std::to_string(g));
        const auto diff = overlay_tolerance::compare_unordered(
            expected[g].parts, rows[g].second, operands);
        expect(diff.empty(), "group " + std::to_string(g) + ": " + diff);
    }
    return run;
}
// A sink that also takes each row's RowStatus.
class StatusSink : public TestSink {
  public:
    explicit StatusSink(uint64_t rows) : TestSink(rows), rows_(rows), status_(rows) {}
    ru::Output allocate(const ru::Totals& t) override {
        ++allocations;
        return TestSink::allocate(t);
    }
    uint32_t* row_status(uint64_t rows) override {
        expect(rows == rows_, "status sink row count");
        return status_.data;
    }
    std::vector<uint32_t> statuses() const { return status_.host(rows_); }
    int allocations = 0;

  private:
    uint64_t rows_;
    DeviceArray<uint32_t> status_;
};

// Groups [valid, failing, valid], the failing group of `members` members
// with one nonfinite member, against region-union.md's row failures: under
// kDropRows the failing group's row is NULL with its status and the valid
// groups publish their union; under kStop nothing publishes. A group over
// the fan-in must give what a group under it gives.
void failing_group(const Geometry& valid, const ru::Options& options) {
    const double inf = std::numeric_limits<double>::infinity();
    const Geometry bad{3, {Polygon{Ring{{0, 0}, {inf, 0}, {1, 1}, {0, 1}, {0, 0}}}}};
    std::vector<uint32_t> control;
    ru::Result first;
    for (uint64_t members : {uint64_t(2), cugeo_geometry_cuda::grouped_region_union::kFanIn + 1}) {
        HostColumn host;
        host.add(valid);
        for (uint64_t i = 1; i < members; ++i) host.add(valid);
        host.add(bad);
        host.add(valid);
        const std::vector<uint64_t> offsets{0, 1, 1 + members, 2 + members};
        StatusSink sink(3);
        const auto run = launch(host, offsets, sink, options, UINT64_MAX);
        const auto& r = run.result;
        expect(r.cuda_status == 0 && !r.exceeds_points && r.failure == ru::kNumericRange &&
               r.failed_row == 1, "the failing group names the failure");
        const auto statuses = sink.statuses();
        expect(statuses[0] == ru::kRowOk && statuses[2] == ru::kRowOk &&
               statuses[1] == ((r.failed_stage << 8) | r.failure), "group statuses");
        if (members == 2) {
            control = statuses;
            first = r;
        } else {
            expect(statuses == control && r.failed_stage == first.failed_stage,
                   "a group over the fan-in fails as a group under it");
        }
        const bool stop = options.on_failure == ru::OnFailure::kStop;
        expect(sink.allocations == (stop ? 0 : 1), "kDropRows publishes once, kStop does not");
        if (stop) continue;
        const auto rows = sink.rows();
        overlay_tolerance::Operands operands;
        operands.add(valid.parts);
        expect(rows[1].first == 0, "the failing group is NULL");
        for (size_t g : {size_t(0), size_t(2)}) {
            expect(rows[g].first == 2, "valid group publishes");
            const auto diff = overlay_tolerance::compare_unordered(valid.parts, rows[g].second,
                                                                   operands);
            expect(diff.empty(), "valid group " + std::to_string(g) + ": " + diff);
        }
    }
}

Geometry box(double x0, double y0, double x1, double y1) {
    return Geometry{3, {Polygon{Ring{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}}}}};
}

// `count` rectangles centred at (0.5, 0.5), 0.8 by 0.01, at angles
// 0.3 + k 1e-10 (k < count): a floating run fails on the seven and on the
// first four, and nodes any two.
void add_near_parallel_rectangles(HostColumn& host, int count = 7) {
    for (int k = 0; k < count; ++k) {
        const double c = std::cos(0.3 + k * 1e-10), s = std::sin(0.3 + k * 1e-10);
        Ring ring;
        for (const auto& [x, y] : {std::pair{-0.4, -0.005}, {0.4, -0.005}, {0.4, 0.005},
                                   {-0.4, 0.005}, {-0.4, -0.005}})
            ring.push_back({0.5 + c * x - s * y, 0.5 + s * x + c * y});
        host.add(Geometry{3, {Polygon{ring}}});
    }
}

// A refused group of 32 members, which STR order splits into two chunks:
// seven rectangles centred at (0.5, 0.5), 0.8 by 0.01, at angles
// 0.3 + k 1e-10 (no floating run nodes them), box A and eight boxes, all
// under 1; then box B, a box at 10 and fourteen boxes beyond 2. A lies on
// B along y = c + 2^-43 - 2^-48, c a multiple of 2^-42. On the group's one
// grid (pixels of 2^-42, from its largest |ordinate|) both copies of that
// edge take c and A and B stay one part; on a grid of A's chunk alone
// (pixels of 2^-46) A's copy would take c + 2^-43 there and c + 2^-42 in
// the last run, a pixel from B's, splitting them. A second group, the
// boxes alone, nodes cleanly and keeps its floating answer bit for bit
// (grouped-region-union.md, "Passes").
void refused_group_grid() {
    const double y = std::ldexp(std::rint(std::ldexp(0.75, 42)), -42) + 0x1p-43 - 0x1p-48;
    std::vector<Geometry> boxes{box(0.3, y, 0.6, y + 0.02)};
    for (int k = 0; k < 8; ++k) boxes.push_back(box(0.01 + 0.05 * k, 0.9, 0.04 + 0.05 * k, 0.93));
    boxes.push_back(box(0.5, y - 0.02, 0.95, y));
    boxes.push_back(box(10.0, 10.0, 10.1, 10.1));
    for (int k = 0; k < 14; ++k) boxes.push_back(box(2.0 + 0.1 * k, 0.01, 2.05 + 0.1 * k, 0.04));
    HostColumn host;
    add_near_parallel_rectangles(host);
    for (const auto& b : boxes) host.add(b);
    for (const auto& b : boxes) host.add(b);
    const std::vector<uint64_t> offsets{0, 32, 57};
    ru::Options options;
    options.renode = ru::Renode::kSnapRounding;
    StatusSink sink(2);
    const auto run = launch(host, offsets, sink, options, UINT64_MAX);
    expect(run.result.cuda_status == 0 && run.result.failure == ru::kNone &&
               !run.result.exceeds_points && run.result.renoded == 1 && sink.allocations == 1,
           "the refused group alone is united again, the column written once");
    const auto rows = sink.rows();
    expect(rows[0].first == 2 && rows[0].second.size() == 1 + 1 + 8 + 1 + 14,
           "the refused group: the rectangles, A and B joined, and 23 boxes, as parts");
    for (const auto& polygon : rows[0].second)
        for (const auto& ring : polygon)
            for (const auto& p : ring)
                expect(std::ldexp(p.x, 42) == std::rint(std::ldexp(p.x, 42)) &&
                           std::ldexp(p.y, 42) == std::rint(std::ldexp(p.y, 42)),
                       "a refused group's vertex off its grid");
    overlay_tolerance::Operands operands;
    std::vector<Polygon> clean;
    for (const auto& b : boxes) {
        operands.add(b.parts);
        Ring ring = b.parts.front().front();
        std::reverse(ring.begin(), ring.end());  // shells clockwise, as the union writes them
        clean.push_back({ring});
    }
    // A and B join in the clean group too.
    clean.erase(clean.begin() + 9);
    clean.front() = {Ring{{0.3, y}, {0.3, y + 0.02}, {0.6, y + 0.02}, {0.6, y}, {0.95, y},
                          {0.95, y - 0.02}, {0.5, y - 0.02}, {0.5, y}, {0.3, y}}};
    const auto diff = overlay_tolerance::compare_unordered(clean, rows[1].second, operands);
    expect(rows[1].first == 2 && diff.empty(),
           "a group whose runs node cleanly keeps its floating answer: " + diff);
}

// The refused group of the seven rectangles alone, beside a NULL member and
// beside an EMPTY member, each of those two keeping a square's storage at
// 1e12: a member that contributes nothing to the union leaves the group's
// grid, so its answer, unchanged bit for bit (NULL and EMPTY members
// contribute nothing, "Results"). A group with a member whose ordinate is
// NaN fails as the floating noder fails it (kNumericRange).
void refused_group_members() {
    const Geometry far{3, {Polygon{Ring{{1e12, 1e12}, {1e12 + 1, 1e12}, {1e12 + 1, 1e12 + 1},
                                        {1e12, 1e12 + 1}, {1e12, 1e12}}}}};
    HostColumn host;
    std::vector<uint64_t> offsets{0};
    for (const uint8_t state : {uint8_t(2), uint8_t(0), uint8_t(1)}) {
        add_near_parallel_rectangles(host);
        if (state != 2) {
            host.add(far);
            host.states.back() = state;
        }
        offsets.push_back(host.states.size());
    }
    ru::Options options;
    options.renode = ru::Renode::kSnapRounding;
    StatusSink sink(3);
    const auto run = launch(host, offsets, sink, options, UINT64_MAX);
    expect(run.result.cuda_status == 0 && run.result.failure == ru::kNone &&
               !run.result.exceeds_points && run.result.renoded == 3 && sink.allocations == 1,
           "the three refused groups are united again, the column written once");
    const auto rows = sink.rows();
    for (const size_t g : {size_t(1), size_t(2)})
        expect(rows[g].first == 2 && row_digest(rows[g].first, rows[g].second) ==
                                         row_digest(rows[0].first, rows[0].second),
               std::string("a refused group beside ") + (g == 1 ? "a NULL" : "an EMPTY") +
                   " member's storage differs from the group alone");
    // Beside a clean group of a 16380-gon, over max_points 2^14 together:
    // the floating run goes in row ranges (region_union::run), the refused
    // groups in one and the 16380-gon in the other, with the same bits.
    const int sides = 16380;
    const double step = 2 * std::acos(-1.0) / sides;
    Ring polygon;
    for (int k = 0; k < sides; ++k)
        polygon.push_back({5 + std::cos(k * step), 5 + std::sin(k * step)});
    polygon.push_back(polygon.front());
    host.add(Geometry{3, {Polygon{polygon}}});
    offsets.push_back(host.states.size());
    ru::Options ranged = options;
    ranged.max_points = 1 << 14;
    StatusSink ranges(4);
    const auto split = launch(host, offsets, ranges, ranged, UINT64_MAX);
    expect(split.result.cuda_status == 0 && split.result.failure == ru::kNone &&
               split.result.renoded == 3 && split.result.ranges >= 3 && ranges.allocations == 1,
           "refused groups run in ranges are united again, the column written once");
    const auto split_rows = ranges.rows();
    for (size_t g = 0; g < 3; ++g)
        expect(row_digest(split_rows[g].first, split_rows[g].second) ==
                   row_digest(rows[g].first, rows[g].second),
               "a refused group run in ranges differs from the whole run");
    expect(split_rows[3].first == 2 && split_rows[3].second.size() == 1 &&
               split_rows[3].second[0].size() == 1 &&
               split_rows[3].second[0][0].size() == sides + 1,
           "the clean 16380-gon group");
    HostColumn nan;
    add_near_parallel_rectangles(nan);
    nan.add(Geometry{3, {Polygon{Ring{{2, 2}, {3, 2}, {std::nan(""), 3}, {2, 3}, {2, 2}}}}});
    StatusSink failing(1);
    const auto stopped = launch(nan, {0, nan.states.size()}, failing, options, UINT64_MAX);
    expect(stopped.result.cuda_status == 0 && stopped.result.failure == ru::kNumericRange &&
               stopped.result.failed_row == 0 && failing.allocations == 0,
           "a refused group with a NaN ordinate fails as kNumericRange");
}

// A group of 18 members whose last run alone fails. Its STR order
// (str_order.cuh: two slices of 9 members by x, each in y order) puts nine
// boxes in the first slice, and five boxes below four near-parallel
// rectangles in the second, so the chunks of 16 and of 2 members each hold
// two rectangles. No floating run fails on two of them, so the chunks node
// cleanly; the last run, which unites the chunks' unions, fails. The group
// is united again, its column written once.
void refused_last_run() {
    HostColumn host;
    for (int k = 0; k < 9; ++k) host.add(box(0.01 + 0.02 * k, 0.9, 0.02 + 0.02 * k, 0.92));
    for (int k = 0; k < 5; ++k) host.add(box(0.6 + 0.05 * k, 0.01, 0.62 + 0.05 * k, 0.03));
    add_near_parallel_rectangles(host, 4);
    ru::Options options;
    options.renode = ru::Renode::kSnapRounding;
    StatusSink sink(1);
    const auto run = launch(host, {0, 18}, sink, options, UINT64_MAX);
    expect(run.result.cuda_status == 0 && run.result.failure == ru::kNone &&
               !run.result.exceeds_points && run.result.renoded == 1 && sink.allocations == 1,
           "a group whose last run fails is united again, the column written once");
    const auto rows = sink.rows();
    expect(rows[0].first == 2 && rows[0].second.size() == 15,
           "the group: 14 boxes and the rectangles joined, as parts");
}

void workspace_scope() {
    workspace_tracking::DeviceWorkspace ws;
    void* foreign = ws.allocate(8);
    checked(cudaMemsetAsync(foreign, 42, 8, ws.stream), "foreign contents");
    {
        ru::ScopeWorkspace scoped(ws);
        void* owned = scoped.allocate(8);
        scoped.release(foreign);
        scoped.release(owned);
        scoped.release(owned);
        scoped.release(nullptr);
        scoped.allocate(8);
    }
    expect(ws.live == 1, "unknown releases preserve the caller's allocation");
    uint8_t contents[8];
    ws.download(contents, foreign, sizeof(contents));
    expect(std::all_of(std::begin(contents), std::end(contents),
                       [](uint8_t v) { return v == 42; }), "foreign contents remain readable");
    ws.release(foreign);
    expect(ws.live == 0, "scope cleanup releases only owned scratch");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto cases = read_tsv(argc > 1 ? argv[1] : std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
            "/tests/geometry/fixtures/region-union-oracle.tsv");
        expect(!cases.empty(), "no independent oracle cases");
        workspace_tracking::run();
        workspace_scope();
        refused_group_grid();
        refused_group_members();
        refused_last_run();
        HostColumn host;
        std::vector<uint64_t> offsets{0};
        std::vector<Geometry> expected;
        uint64_t crossing_controls = 0, operand_controls = 0, hole_controls = 0;
        for (const auto& c : cases) {
            const auto input = parse_wkb_hex(c.at("input_wkb"));
            const auto answer = parse_wkb_hex(c.at("union_wkb"));
            expect(!input.empty() && !answer.empty(), "unexamined oracle geometry");
            overlay_tolerance::Operands original;
            original.add(input.parts);
            auto rounded = answer.parts;
            for (auto& part : rounded)
                for (auto& ring : part)
                    for (auto& p : ring)
                        if (!original.is_vertex(p)) {
                            p.x = std::nextafter(p.x, INFINITY);
                            ++crossing_controls;
                        }
            expect(overlay_tolerance::compare_unordered(answer.parts, rounded, original).empty(),
                   "computed crossings retain their existing tolerance");
            expect(!answer.parts.front().empty() && answer.parts.front().front().size() >= 4,
                   "oracle has a closed areal shell");
            auto swapped = answer.parts;
            std::swap(swapped.front().front()[1], swapped.front().front()[2]);
            expect(!overlay_tolerance::compare_unordered(answer.parts, swapped, original).empty(),
                   "swapped shell vertices are rejected");
            auto open = answer.parts;
            open.front().front().back().x = std::nextafter(open.front().front().back().x, INFINITY);
            expect(!overlay_tolerance::compare_unordered(answer.parts, open, original).empty(),
                   "unclosed ring is rejected");
            auto shifted = answer.parts;
            uint64_t moved = 0;
            for (auto& part : shifted)
                for (auto& ring : part)
                    for (auto& p : ring)
                        if (original.is_vertex(p)) {
                            p.x = std::nextafter(p.x, INFINITY);
                            ++moved;
                        }
            operand_controls += moved;
            if (moved) expect(!overlay_tolerance::compare_unordered(
                answer.parts, shifted, original).empty(), "operand vertex drift is rejected");
            for (size_t p = 0; p < answer.parts.size(); ++p)
                for (size_t h = 1; h < answer.parts[p].size(); ++h) {
                    auto reversed = answer.parts;
                    std::reverse(reversed[p][h].begin(), reversed[p][h].end());
                    expect(!overlay_tolerance::compare_unordered(
                        answer.parts, reversed, original).empty(), "reversed hole is rejected");
                    ++hole_controls;
                }
            for (int variant = 0; variant < 7; ++variant) {
                if (variant == 3) {
                    host.add_null();
                    host.add(Geometry{3, {}});
                    host.add(Geometry{6, {{}}});
                }
                if (variant == 6) {
                    const double cover = 2 * original.scale() + 1;
                    host.add(Geometry{3, {Polygon{Ring{{-cover, -cover}, {cover, -cover},
                        {cover, cover}, {-cover, cover}, {-cover, -cover}}}}});
                    host.states.back() = 0;
                }
                if (variant == 2) host.add(answer);
                else for (auto part : input.parts) {
                    if (variant == 1) for (auto& ring : part) {
                        std::reverse(ring.begin(), ring.end());
                        ring.insert(ring.begin(), ring.front());
                    }
                    if (variant == 5) for (size_t h = 1; h < part.size(); ++h)
                        std::reverse(part[h].begin(), part[h].end());
                    host.add(variant == 4 ? Geometry{6, {{}, part, {}}} : Geometry{3, {part}});
                    if (variant == 1) host.add(Geometry{3, {part}});
                }
                offsets.push_back(host.states.size());
                expected.push_back(answer);
            }
        }
        expect(crossing_controls != 0 && operand_controls != 0 && hole_controls != 0,
               "crossing, operand and hole controls ran");
        const Geometry empty{3, {}};
        auto finish = [&](const Geometry& answer) {
            offsets.push_back(host.states.size());
            expected.push_back(answer);
        };
        finish(empty);
        host.add_null(); finish(empty);
        host.add_null(); host.add(empty); finish(empty);
        host.add(Geometry{6, {}}); finish(empty);
        host.add(Geometry{6, {{}}}); finish(empty);
        for (int i = 0; i < 40; ++i) host.add_null();
        host.add(empty); finish(empty);
        const auto first = parse_wkb_hex(cases.front().at("input_wkb"));
        for (int i = 0; i < 33; ++i)
            for (const auto& part : first.parts) host.add(Geometry{3, {part}});
        finish(parse_wkb_hex(cases.front().at("union_wkb")));
        check(host, offsets, expected);
        ru::Options alternate;
        alternate.depth = ru::DepthStrategy::kTreeRays;
        alternate.block_noding_points = alternate.ray_row_points = 0;
        alternate.max_points = 1000;
        alternate.renode = ru::Renode::kSnapRounding;
        check(host, offsets, expected, alternate);
        check(HostColumn{}, {0}, {});
        check(HostColumn{}, {0, 0, 0}, {empty, empty});
        uint64_t preparation_cases = 0;
        for (bool hidden : {false, true}) {
            HostColumn preparation;
            auto add_members = [&](bool null) {
                for (const auto& part : first.parts) {
                    preparation.add(Geometry{3, {part}});
                    if (null) preparation.states.back() = 0;
                }
            };
            for (int i = 0; i < (hidden ? 512 : 128); ++i) add_members(hidden);
            if (hidden) add_members(false);
            check(preparation, {0, preparation.states.size()}, {expected.front()});
            ++preparation_cases;
        }
        HostColumn small;
        small.add(parse_wkb_hex(cases.front().at("union_wkb")));
        for (uint64_t fail_at : {0, 8, 20, 40})
            expect(check(small, {0, 1}, {expected.front()}, {}, fail_at).exhausted,
                   "a group in one run fails on an allocation failure");
        // A group over the fan-in runs in levels: an allocation failure in
        // any of them releases every level's scratch, and a refused run is
        // run again at a narrower width (grouped_region_union.h).
        HostColumn levels;
        for (uint64_t i = 0; i < 2 * cugeo_geometry_cuda::grouped_region_union::kFanIn + 1; ++i)
            for (const auto& part : first.parts) levels.add(Geometry{3, {part}});
        const uint64_t allocations =
            check(levels, {0, levels.states.size()}, {expected.front()}).allocations;
        expect(allocations != 0, "a leveled group allocates");
        uint64_t rerun = 0;
        for (uint64_t fail_at : {uint64_t(0), allocations / 4, allocations / 2,
                                 3 * allocations / 4, allocations - 1})
            rerun += !check(levels, {0, levels.states.size()}, {expected.front()}, {}, fail_at)
                          .exhausted;
        expect(rerun != 0, "a refused run is run again");
        // Under a cap one byte below the peak of merge width kFanIn, a
        // narrower width completes the group, also when released memory
        // stays charged until the workspace drains it.
        HostColumn capped;
        for (uint64_t i = 0; i < 1024; ++i)
            capped.add(Geometry{3, {first.parts[i % first.parts.size()]}});
        const std::vector<uint64_t> whole{0, capped.states.size()};
        for (bool deferred : {false, true}) {
            const uint64_t peak =
                check(capped, whole, {expected.front()}, {}, UINT64_MAX, UINT64_MAX, deferred).peak;
            expect(!check(capped, whole, {expected.front()}, {}, UINT64_MAX, peak - 1, deferred)
                        .exhausted,
                   "a narrower merge width fits under the cap");
        }
        // Only groups over the fan-in run in levels; the others reach the
        // last run as they are (contracts/grouped-region-union.md, Passes
        // 3): beside one group in levels, single-member groups request at
        // most twice the bytes of a call of their own, which runs once.
        HostColumn mixed, big, singles;
        std::vector<uint64_t> mixed_offsets{0}, big_offsets{0}, single_offsets{0};
        std::vector<Geometry> mixed_expected, single_expected;
        const uint64_t members = argc > 2 && std::string(argv[2]) == "small" ? 4096 : 65536;
        auto add_singles = [&] {
            for (int repeat = 0; repeat < 256; ++repeat)
                for (const auto& c : cases) {
                    const auto answer = parse_wkb_hex(c.at("union_wkb"));
                    for (auto* column : {&mixed, &singles}) column->add(answer);
                    mixed_offsets.push_back(mixed.states.size());
                    single_offsets.push_back(singles.states.size());
                    mixed_expected.push_back(answer);
                    single_expected.push_back(answer);
                }
        };
        add_singles();
        for (uint64_t i = 0; i < members; ++i)
            for (auto* column : {&mixed, &big})
                column->add(Geometry{3, {first.parts[i % first.parts.size()]}});
        mixed_offsets.push_back(mixed.states.size());
        big_offsets.push_back(big.states.size());
        mixed_expected.push_back(expected.front());
        add_singles();
        const auto together = check(mixed, mixed_offsets, mixed_expected);
        const auto alone = check(big, big_offsets, {expected.front()});
        const auto own = check(singles, single_offsets, single_expected);
        expect(together.requested - alone.requested <= 2 * own.requested,
               "single-member groups run once");
        // Per-group options reach every chunk of a group over the fan-in.
        const auto& answer = expected.front();
        HostColumn tolerant;
        for (uint64_t i = 0; i < cugeo_geometry_cuda::grouped_region_union::kFanIn + 3; ++i) tolerant.add(answer);
        DeviceArray<double> tolerance(std::vector<double>{1e-9, 2e-9, 3e-9});
        ru::Options per_group;
        per_group.noder = ru::Noder::kTolerance;
        per_group.tolerance = tolerance.data;
        check(tolerant, {0, 1, 1 + cugeo_geometry_cuda::grouped_region_union::kFanIn + 1,
                         cugeo_geometry_cuda::grouped_region_union::kFanIn + 3},
              {answer, answer, answer}, per_group);
        ru::Options drop;
        drop.on_failure = ru::OnFailure::kDropRows;
        failing_group(answer, drop);
        failing_group(answer, {});
        std::printf("grouped region union: %zu oracle cases, %zu groups x 2, zero groups, "
                    "9 allocation failures, a capped merge width with immediate and deferred "
                    "release, a group of %llu members "
                    "beside single-member groups, per-group tolerance, failing groups, "
                    "%llu preparation cases, "
                    "%llu crossing/%llu operand/%llu hole controls\n",
                    cases.size(), expected.size(), static_cast<unsigned long long>(members),
                    static_cast<unsigned long long>(preparation_cases),
                    static_cast<unsigned long long>(crossing_controls),
                    static_cast<unsigned long long>(operand_controls),
                    static_cast<unsigned long long>(hole_controls));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
