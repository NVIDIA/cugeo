// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The grouped region union's scalar cascade (run_cascade and its STR order)
// against the pinned reference's scalar unary-union records, exact models
// of disjoint and repeated squares, and a host model of the STR order's
// definition.
#include "scalar_union_support.hpp"
#include "src/device/grouped_region_union.h"
#include "src/device/segments/str_order.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <tuple>
#include <type_traits>
#include <unordered_map>

namespace {
namespace uf = unary_union_fixture;
namespace gru = cugeo_geometry_cuda::grouped_region_union;
using namespace union_harness;
using namespace scalar_union_support;

std::vector<Ring> rings_of(const uf::Geometry& polygon) {
    std::vector<Ring> rings;
    if (polygon.empty) return rings;
    for (const auto& ring : polygon.polygons.front()) {
        Ring xy;
        for (const auto& p : ring) xy.push_back({p[0], p[1]});
        rings.push_back(std::move(xy));
    }
    return rings;
}

// A record's nonempty polygons: its own for a Polygon, else its nonempty
// components.
std::vector<const uf::Geometry*> leaves_of(const uf::Geometry& input) {
    std::vector<const uf::Geometry*> leaves;
    if (input.family == 3 && !input.empty) leaves.push_back(&input);
    for (const auto& child : input.children)
        if (!child.empty) leaves.push_back(&child);
    return leaves;
}

// Member rows of groups, in group order.
struct Members {
    HostColumn column;
    std::vector<uint64_t> offsets{0};
    void member(const uf::Geometry& g) {
        Geometry row{uint8_t(g.family), {}};
        if (g.family == 3) row.parts.push_back(rings_of(g));
        for (const auto& child : g.children) row.parts.push_back(rings_of(child));
        column.add(row);
    }
    // Each component as a member of its own, EMPTY components included; a
    // Polygon is its own component.
    void components(const uf::Geometry& g) {
        if (g.family == 3) member(g);
        for (const auto& child : g.children) member(child);
    }
    void null() { column.add_null(); }
    void close() { offsets.push_back(column.states.size()); }
    uint64_t groups() const { return offsets.size() - 1; }
};

// Releases poison their memory in stream order, so a read of retired
// scratch reads garbage instead of the bytes it held.
class PoisonWorkspace : public workspace_tracking::DeviceWorkspace {
  public:
    void* allocate(uint64_t bytes) override {
        void* p = DeviceWorkspace::allocate(bytes);
        workspace_tracking::HostBudget metadata(std::numeric_limits<size_t>::max());
        sizes_[p] = bytes ? bytes : 1;
        return p;
    }
    void release(void* p) override {
        const auto found = sizes_.find(p);
        if (found != sizes_.end()) {
            checked(cudaMemsetAsync(p, 0xff, found->second, stream), "poison released scratch");
            sizes_.erase(found);
        }
        DeviceWorkspace::release(p);
    }

  private:
    std::unordered_map<void*, uint64_t> sizes_;
};

cugeo_geometry_cuda::geometry::GeometryColumn view(const DeviceColumn& d) {
    return {d.coordinates.data, d.row_parts.data, d.part_rings.data, d.ring_coordinates.data,
            d.states.data, d.families.data, d.dimensions.data, d.rows, d.parts, d.rings,
            d.vertices};
}

struct Cascade {
    ru::Result result;
    std::unique_ptr<Sink> sink;
    std::vector<uint32_t> status;
};

Cascade cascade(const Members& members, const ru::Options& options, int32_t srid = 0) {
    DeviceColumn device(members.column);
    DeviceArray<uint64_t> offsets(members.offsets);
    Cascade out;
    out.sink = std::make_unique<Sink>(members.groups(), srid);
    {
        PoisonWorkspace ws;
        out.result = gru::run_cascade(view(device), offsets.data, members.groups(), ws,
                                      *out.sink, options);
        checked(cudaStreamSynchronize(ws.stream), "cascade output ready");
        expect(ws.live == 0, "cascade scratch released");
    }
    expect(out.result.cuda_status == 0,
           "cascade runtime status " + std::to_string(out.result.cuda_status));
    out.status = out.sink->statuses(members.groups());
    return out;
}

ru::Options reference_options(ru::OnFailure failure = ru::OnFailure::kStop) {
    ru::Options options;
    options.ordering = ru::OrderingPolicy::kReferenceOrder;
    options.renode = ru::Renode::kSnapRounding;
    options.on_failure = failure;
    return options;
}

uint32_t status_of(const ru::Result& result) {
    return (result.failed_stage << 8) | result.failure;
}

// Every row's state, family and exact output bits.
std::vector<std::pair<uint64_t, uint8_t>> fingerprint(const Sink& sink, uint64_t groups) {
    const auto rows = sink.rows();
    std::vector<uint8_t> families(groups);
    if (groups)
        checked(cudaMemcpy(families.data(), sink.output.families, groups, cudaMemcpyDeviceToHost),
                "output families");
    std::vector<std::pair<uint64_t, uint8_t>> out;
    for (uint64_t g = 0; g < groups; ++g)
        out.emplace_back(row_digest(rows[g].first, rows[g].second), families[g]);
    return out;
}

enum Route { kCascade, kNullRow, kAxes, kFamily, kNoPolygon, kRoutes };
const char* const kRouteNames[] = {"cascade", "NULL", "Z/M axes", "other family",
                                   "without a nonempty polygon"};

Route route_of(const uf::Geometry& input) {
    if (input.null) return kNullRow;
    if (input.zm) return kAxes;
    if (input.family != 3 && input.family != 6) return kFamily;
    return leaves_of(input).empty() ? kNoPolygon : kCascade;
}

uint64_t points_of(const uf::Geometry& input) {
    uint64_t points = 0;
    for (const auto& polygon : uf::xy_polygons(input))
        for (const auto& ring : polygon) points += ring.size();
    return points;
}

// One record as a group alone, its row as one MultiPolygon member and as one
// member per component: the reference's answer, or its error as the group's
// typed failure with nothing published.
void alone(const uf::Observation& o) {
    Members whole, parts;
    whole.member(o.input);
    whole.close();
    parts.components(o.input);
    parts.close();
    const auto a = cascade(whole, reference_options(), o.input.srid);
    const auto b = cascade(parts, reference_options(), o.input.srid);
    const bool error = o.outcome == uf::Outcome::reference_error;
    for (const auto* run : {&a, &b}) {
        expect(!run->result.exceeds_points, o.name + ": within the point limit");
        if (error) {
            expect(run->result.failure != ru::kNone && run->result.failed_row == 0 &&
                       run->sink->allocations == 0 && run->status[0] != ru::kRowOk &&
                       run->status[0] == status_of(run->result),
                   o.name + ": reference error is its group's typed failure, unpublished");
        } else {
            expect(run->result.failure == ru::kNone && run->sink->allocations == 1 &&
                       run->status[0] == ru::kRowOk,
                   o.name + ": reference answer published");
            check_reference(o, snapshot(*run->sink, 0), run->sink->column_srid());
        }
    }
    expect(status_of(a.result) == status_of(b.result),
           o.name + ": members and components fail alike");
    if (!error)
        expect(fingerprint(*a.sink, 1) == fingerprint(*b.sink, 1),
               o.name + ": members and components give the same bits");
}

struct Expected {
    const uf::Observation* observation = nullptr;
    uint8_t state = 0;
    std::vector<Ring> copy;  // a single-polygon group's polygon
};

bool is_error(const Expected& e) {
    return e.observation && e.observation->outcome == uf::Outcome::reference_error;
}

void check_batch(const Cascade& run, const std::vector<Expected>& expected,
                 const std::string& label) {
    expect(run.sink->allocations == 1 && !run.result.exceeds_points, label + ": published");
    const auto rows = run.sink->rows();
    unsigned mask = 0;
    bool errors = false;
    for (size_t g = 0; g < expected.size(); ++g) {
        const auto& e = expected[g];
        const auto actual = snapshot(*run.sink, g);
        mask |= actual.family == 6 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
        const std::string at = label + " group " + std::to_string(g);
        if (is_error(e)) {
            errors = true;
            expect(rows[g].first == 0 && rows[g].second.empty() && run.status[g] != ru::kRowOk,
                   at + ": failed group is NULL with its typed failure");
        } else if (e.observation) {
            expect(run.status[g] == ru::kRowOk, at + ": answer status");
            check_reference(*e.observation, actual, e.observation->input.srid);
        } else if (!e.copy.empty()) {
            expect(rows[g].first == 2 && actual.family == 3 && run.status[g] == ru::kRowOk &&
                       overlay_tolerance::identical(rows[g].second, {e.copy}),
                   at + ": a single polygon is copied bit for bit");
        } else {
            expect(rows[g].first == e.state && rows[g].second.empty() &&
                       run.status[g] == ru::kRowOk,
                   at + ": NULL or EMPTY group");
        }
    }
    expect(mask == run.result.family_mask, label + ": family mask");
    expect(errors == (run.result.failure != ru::kNone), label + ": failure presence");
    if (errors)
        expect(is_error(expected.at(run.result.failed_row)) &&
                   run.status[run.result.failed_row] == status_of(run.result),
               label + ": the named failure is a failed group's");
}

// Every eligible record as a group of one batch with NULL, EMPTY,
// single-polygon and memberless groups, under both noders, the depth
// strategies and forced row ranges (small: one ranged setting), and with the
// groups reversed: the bits agree across them and follow their groups.
uint64_t batch(const std::vector<const uf::Observation*>& eligible, bool small) {
    std::vector<std::function<void(Members&)>> builders;
    std::vector<Expected> expected;
    builders.push_back([](Members&) {});
    expected.push_back({});
    builders.push_back([](Members& m) { m.null(); });
    expected.push_back({});
    builders.push_back([](Members& m) {
        m.column.add(Geometry{3, {}});
        m.column.add(Geometry{6, {{}}});
        m.null();
    });
    expected.push_back({nullptr, 1, {}});
    // Every level up to the deepest answer runs once without ranges.
    uint64_t max_points = 0, levels = 0;
    bool components = false;
    for (const auto* o : eligible) {
        if (components) {
            builders.push_back([o](Members& m) {
                m.null();
                m.components(o->input);
                m.column.add(Geometry{3, {}});
            });
        } else {
            builders.push_back([o](Members& m) { m.member(o->input); });
        }
        components = !components;
        expected.push_back({o});
        max_points = std::max(max_points, points_of(o->input));
        if (o->outcome == uf::Outcome::answer) {
            const auto leaves = leaves_of(o->input).size();
            levels = std::max(levels, uint64_t(std::ceil(std::log2(double(leaves)))));
        }
    }
    const auto& single = *leaves_of(eligible.front()->input).front();
    builders.push_back([&single](Members& m) {
        m.column.add(Geometry{6, {{}}});
        m.member(single);
        m.null();
    });
    expected.push_back({nullptr, 2, rings_of(single)});
    Members m, reversed;
    for (const auto& build : builders) {
        build(m);
        m.close();
    }
    for (size_t g = builders.size(); g-- > 0;) {
        builders[g](reversed);
        reversed.close();
    }
    const auto dropped = reference_options(ru::OnFailure::kDropRows);
    const auto base = cascade(m, dropped);
    check_batch(base, expected, "batch");
    const auto bits = fingerprint(*base.sink, expected.size());
    {
        const auto run = cascade(reversed, dropped);
        auto backwards = bits;
        std::reverse(backwards.begin(), backwards.end());
        auto statuses = base.status;
        std::reverse(statuses.begin(), statuses.end());
        expect(fingerprint(*run.sink, expected.size()) == backwards && run.status == statuses,
               "reversed groups keep each group's bits and failure");
    }
    uint64_t variants = 0;
    for (const auto noding : {ru::NodingStrategy::kTree, ru::NodingStrategy::kBlocks}) {
        for (const auto depth : {ru::DepthStrategy::kPropagate, ru::DepthStrategy::kTreeRays,
                                 ru::DepthStrategy::kBlockRays}) {
            auto options = dropped;
            options.noding = noding;
            options.depth = depth;
            options.block_noding_points = options.ray_row_points = 0;
            for (const uint64_t limit : {options.max_points, 3 * max_points}) {
                const bool ranged = limit != ru::Options{}.max_points;
                if (small && !(ranged && noding == ru::NodingStrategy::kTree &&
                               depth == ru::DepthStrategy::kPropagate))
                    continue;
                options.max_points = limit;
                const auto run = cascade(m, options);
                const std::string label = "batch setting " + std::to_string(variants++);
                check_batch(run, expected, label);
                expect(fingerprint(*run.sink, expected.size()) == bits &&
                           status_of(run.result) == status_of(base.result) &&
                           run.status == base.status,
                       label + ": same bits and failures as the default batch");
                if (ranged) expect(run.result.ranges > levels, label + ": forced row ranges");
            }
        }
    }
    const auto stopped = cascade(m, reference_options());
    expect(stopped.sink->allocations == 0 && stopped.result.failure != ru::kNone &&
               is_error(expected.at(stopped.result.failed_row)) &&
               stopped.status[stopped.result.failed_row] == status_of(stopped.result),
           "stopped batch publishes nothing and names a failed group");
    std::tuple<uint32_t, uint64_t, uint32_t> least{UINT32_MAX, 0, 0};
    for (size_t g = 0; g < expected.size(); ++g) {
        expect(stopped.status[g] == ru::kRowOk || is_error(expected[g]),
               "stopped batch fails only reference-error groups");
        if (stopped.status[g] != ru::kRowOk)
            least = std::min(least, std::tuple{stopped.status[g] >> 8, uint64_t(g),
                                               stopped.status[g] & 0xffu});
    }
    expect(least == std::tuple{stopped.result.failed_stage, stopped.result.failed_row,
                               stopped.result.failure},
           "stopped batch names its least (stage, group, reason)");
    auto tiny = dropped;
    tiny.max_points = 4;
    const auto exceeded = cascade(m, tiny);
    expect(exceeded.result.exceeds_points && exceeded.sink->allocations == 0 &&
               expected.at(exceeded.result.exceeding_row).observation != nullptr,
           "a merge over max_points names its group and publishes nothing");
    return expected.size();
}

Ring square(double x, double y, double side, bool clockwise) {
    if (clockwise) return {{x, y}, {x, y + side}, {x + side, y + side}, {x + side, y}, {x, y}};
    return {{x, y}, {x + side, y}, {x + side, y + side}, {x, y + side}, {x, y}};
}

// Rows of up to thousands of disjoint squares on a grid (equal centre sums in
// every column and row) and of one square repeated: their unions are the
// squares themselves, shells clockwise, every vertex an operand's.
uint64_t squares(bool small) {
    Members m;
    std::vector<std::vector<Polygon>> expected;
    std::vector<std::pair<uint64_t, uint64_t>> shapes{{37, 6}, {100, 10}, {3, 3}};
    if (!small) shapes.insert(shapes.begin(), {{1024, 32}, {999, 40}});
    for (const auto& [count, columns] : shapes) {
        Geometry row{6, {}};
        std::vector<Polygon> answer;
        for (uint64_t i = 0; i < count; ++i) {
            const double x = double(i % columns), y = double(i / columns);
            row.parts.push_back({square(x, y, 0.5, false)});
            answer.push_back({square(x, y, 0.5, true)});
        }
        m.column.add(row);
        m.close();
        expected.push_back(std::move(answer));
    }
    for (int i = 0; i < 40; ++i) m.column.add(Geometry{3, {{square(-3, -3, 1, i % 2)}}});
    m.close();
    expected.push_back({{square(-3, -3, 1, true)}});
    const auto run = cascade(m, reference_options(ru::OnFailure::kDropRows));
    expect(run.result.failure == ru::kNone && run.sink->allocations == 1, "squares published");
    const auto rows = run.sink->rows();
    for (size_t g = 0; g < expected.size(); ++g) {
        overlay_tolerance::Operands operands;
        operands.add(expected[g]);
        const auto diff = overlay_tolerance::compare_unordered(expected[g], rows[g].second, operands);
        expect(rows[g].first == 2 && diff.empty(), "squares group " + std::to_string(g) + ": " + diff);
    }
    return expected.size();
}

// Contract order of one axis key: -0 equals +0, NaN (any sign or payload)
// equal to every NaN and above +Inf.
bool key_less(double a, double b) {
    if (std::isnan(a)) return false;
    return std::isnan(b) || a < b;
}

// The STR order of contracts/grouped-region-union.md by its definition: per
// group of n items, slice = floor(rank_x / ceil(n / s)) with s the least
// s >= 1 such that s * s >= ceil(n / 10) and rank_x the item's position by
// (x, index); then items by (slice, y, x, index).
std::vector<uint64_t> host_order(const std::vector<double>& x, const std::vector<double>& y,
                                 const std::vector<uint64_t>& first) {
    std::vector<uint64_t> order;
    for (size_t g = 0; g + 1 < first.size(); ++g) {
        const uint64_t begin = first[g], n = first[g + 1] - begin;
        if (!n) continue;
        std::vector<uint64_t> by_x(n);
        std::iota(by_x.begin(), by_x.end(), begin);
        std::sort(by_x.begin(), by_x.end(), [&](uint64_t a, uint64_t b) {
            if (key_less(x[a], x[b]) || key_less(x[b], x[a])) return key_less(x[a], x[b]);
            return a < b;
        });
        uint64_t s = 1;
        while (s * s < (n + 9) / 10) ++s;
        const uint64_t per = (n + s - 1) / s;
        std::vector<uint64_t> slice(n);
        for (uint64_t rank = 0; rank < n; ++rank) slice[by_x[rank] - begin] = rank / per;
        std::vector<uint64_t> items(n);
        std::iota(items.begin(), items.end(), begin);
        std::sort(items.begin(), items.end(), [&](uint64_t a, uint64_t b) {
            const auto key = [&](uint64_t i) { return slice[i - begin]; };
            if (key(a) != key(b)) return key(a) < key(b);
            if (key_less(y[a], y[b]) || key_less(y[b], y[a])) return key_less(y[a], y[b]);
            if (key_less(x[a], x[b]) || key_less(x[b], x[a])) return key_less(x[a], x[b]);
            return a < b;
        });
        order.insert(order.end(), items.begin(), items.end());
    }
    return order;
}

std::vector<uint64_t> device_order(const std::vector<double>& x, const std::vector<double>& y,
                                   const std::vector<uint64_t>& first) {
    DeviceArray<double> dx(x), dy(y);
    DeviceArray<uint64_t> df(first), order(x.size());
    PoisonWorkspace ws;
    expect(cugeo_geometry_cuda::segments::str_order(dx.data, dy.data, df.data, first.size() - 1, x.size(),
                                      order.data, ws) == 0, "str_order status");
    checked(cudaStreamSynchronize(ws.stream), "order ready");
    expect(ws.live == 0, "str_order scratch released");
    return order.host(x.size());
}

uint64_t str_orders(bool small) {
    std::mt19937_64 random(1800);
    std::vector<double> x, y;
    std::vector<uint64_t> first{0};
    auto group = [&](size_t n, const std::function<double()>& key_x,
                     const std::function<double()>& key_y) {
        for (size_t i = 0; i < n; ++i) {
            x.push_back(key_x());
            y.push_back(key_y());
        }
        first.push_back(x.size());
    };
    auto tied = [&](int values) {
        return [&random, values] { return double(std::uniform_int_distribution<int>(0, values - 1)(random)); };
    };
    const std::vector<size_t> sizes = small
        ? std::vector<size_t>{0, 1, 2, 3, 10, 11, 16, 17, 33, 101}
        : std::vector<size_t>{0, 1, 2, 3, 9, 10, 11, 16, 17, 18, 32, 33, 64, 100, 101, 257, 1000, 4097};
    for (size_t n : sizes) {
        group(n, tied(4), tied(4));
        group(n, tied(int(n / 3 + 1)), tied(2));
    }
    const double zeros[] = {-0.0, 0.0, 1.0, -1.0};
    const double extremes[] = {-INFINITY, INFINITY, DBL_MAX, -DBL_MAX, 0.0, -0.0};
    const double tiny[] = {-0.0, 0.0, DBL_TRUE_MIN, -DBL_TRUE_MIN};
    const double nans[] = {std::nan(""), -std::nan(""), std::nan("7"), -std::nan("12345"),
                           INFINITY, -INFINITY, 0.0, -0.0, 1.0};
    auto pick = [&](const double* values, int count) {
        return [&random, values, count] {
            return values[std::uniform_int_distribution<int>(0, count - 1)(random)];
        };
    };
    group(12, pick(zeros, 4), pick(zeros, 4));
    group(small ? 40 : 400, pick(zeros, 4), pick(zeros, 4));
    group(small ? 40 : 400, pick(extremes, 6), pick(extremes, 6));
    group(small ? 40 : 400, pick(tiny, 4), pick(tiny, 4));
    group(40, pick(nans, 9), pick(nans, 9));
    group(small ? 300 : 3000, pick(nans, 9), pick(nans, 2));
    group(small ? 30 : 5000, [] { return 7.0; }, [] { return -0.0; });
    // Equal keys up to the sign of zero: input order.
    const uint64_t zeros_at = x.size();
    group(small ? 40 : 1000, pick(extremes + 4, 2), pick(extremes + 4, 2));
    const uint64_t zeros_end = x.size();
    // Three x keys whose runs of equal keys straddle the slice boundaries
    // (250 items: slices of 50).
    std::vector<double> straddle(250);
    for (size_t i = 0; i < straddle.size(); ++i) straddle[i] = i < 40 ? 0.0 : i < 160 ? 1.0 : 2.0;
    std::shuffle(straddle.begin(), straddle.end(), random);
    group(straddle.size(), [&, i = size_t(0)]() mutable { return straddle[i++]; }, tied(2));
    const size_t distinct = small ? 1000 : 100000;
    group(distinct, [&] { return std::uniform_real_distribution<double>(-1, 1)(random); },
          [&] { return std::uniform_real_distribution<double>(-1, 1)(random); });
    expect(device_order({}, {}, {0, 0, 0}).empty(), "groups without items order nothing");
    const auto expected = host_order(x, y, first);
    const auto order = device_order(x, y, first);
    expect(order == expected, "STR order matches the contract model");
    for (uint64_t i = zeros_at; i < zeros_end; ++i)
        expect(order[i] == i, "equal keys keep input order");
    for (int signs = 0; signs < 2; ++signs) {
        auto flipped = x;
        for (auto& k : flipped) if (k == 0.0) k = signs ? -0.0 : 0.0;
        for (auto& k : flipped) if (std::isnan(k)) k = signs ? -std::nan("3") : std::nan("");
        expect(device_order(flipped, y, first) == expected, "signed zeros and NaN payloads order alike");
    }
    return x.size();
}

// Allocation failures at early, middle and late positions, with the stream
// held behind live scratch, and host bookkeeping failures: each unwinds every
// allocation, publishes nothing and leaves the inputs for a retry with the
// same bits.
uint64_t resources(const std::vector<const uf::Observation*>& rows) {
    Members m;
    for (const auto* o : rows) {
        m.member(o->input);
        m.close();
    }
    DeviceColumn device(m.column);
    DeviceArray<uint64_t> offsets(m.offsets);
    const auto options = reference_options(ru::OnFailure::kDropRows);
    cudaStream_t raw_stream;
    checked(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking), "resource stream");
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
        stream(raw_stream, cudaStreamDestroy);
    checked(cudaDeviceSynchronize(), "inputs ready");
    auto attempt = [&](ru::Workspace& ws, Sink& sink) {
        return gru::run_cascade(view(device), offsets.data, m.groups(), ws, sink, options);
    };
    uint64_t allocations = 0;
    std::vector<std::pair<uint64_t, uint8_t>> bits;
    {
        workspace_tracking::DeviceWorkspace ws;
        ws.stream = stream.get();
        Sink sink(m.groups());
        const auto result = attempt(ws, sink);
        checked(cudaStreamSynchronize(ws.stream), "resource trace");
        expect(result.cuda_status == 0 && result.failure == ru::kNone && ws.live == 0,
               "resource trace succeeds");
        for (size_t g = 0; g < rows.size(); ++g)
            check_reference(*rows[g], snapshot(sink, g), rows[g]->input.srid);
        allocations = ws.attempts;
        bits = fingerprint(sink, m.groups());
    }
    expect(allocations > 8, "resource trace spans its frontier");
    DeviceArray<unsigned char> observed(std::vector<unsigned char>{0}, stream.get());
    int device_id = 0;
    checked(cudaGetDevice(&device_id), "resource device");
    for (uint64_t fail_at : {uint64_t(0), allocations / 4, allocations / 2, 3 * allocations / 4,
                             allocations - 1}) {
        HeldWorkspace ws;
        ws.stream = stream.get();
        ws.fail_at = fail_at;
        ws.observed = observed.data;
        checked(cudaMemsetAsync(observed.data, 0, 1, ws.stream), "reset scratch witness");
        Sink sink(m.groups());
        cugeo::geometry::cuda::test_support::StreamGate gate(std::chrono::seconds(60));
        std::promise<void> holding;
        auto entered = holding.get_future();
        if (fail_at >= allocations / 2) {
            ws.gate = &gate;
            ws.holding = &holding;
        }
        auto operation = std::async(std::launch::async, [&] {
            checked(cudaSetDevice(device_id), "resource worker device");
            try { (void)attempt(ws, sink); }
            catch (const std::bad_alloc&) { return true; }
            return false;
        });
        if (ws.gate) {
            expect(entered.wait_for(std::chrono::seconds(20)) == std::future_status::ready,
                   "failure reaches its live scratch gate");
            expect(gate.held() && !gate.expired(), "scratch use waits behind its stream gate");
            gate.open();
        }
        const bool failed = operation.get();
        expect(failed && ws.attempts == fail_at + 1 && ws.live == 0 && sink.allocations == 0,
               "allocation failure unwinds the frontier and publishes nothing");
        checked(cudaStreamSynchronize(ws.stream), "retirement after unwind");
        expect(!gate.expired(), "held-stream scratch retires without gate expiry");
        if (ws.gate)
            expect(ws.held && observed.host(1).front() == 0x5a,
                   "scratch remains readable through its last queued use");
    }
    for (size_t bytes : {size_t(0), size_t(8), size_t(4096)}) {
        workspace_tracking::DeviceWorkspace ws;
        ws.stream = stream.get();
        Sink sink(m.groups());
        bool failed = false;
        {
            workspace_tracking::HostBudget budget(bytes);
            try { (void)attempt(ws, sink); }
            catch (const std::bad_alloc&) { failed = true; }
        }
        checked(cudaStreamSynchronize(ws.stream), "host bookkeeping retirement");
        expect(failed && ws.live == 0 && sink.allocations == 0,
               "host bookkeeping failure unwinds delegated allocations");
    }
    workspace_tracking::DeviceWorkspace ws;
    ws.stream = stream.get();
    Sink sink(m.groups());
    const auto retried = attempt(ws, sink);
    checked(cudaStreamSynchronize(ws.stream), "retry");
    expect(retried.failure == ru::kNone && ws.live == 0 && fingerprint(sink, m.groups()) == bits,
           "a retry after the failures gives the same bits");
    return allocations;
}

void zero_groups() {
    Members m;
    const auto none = cascade(m, reference_options());
    expect(none.sink->allocations == 1 && none.result.failure == ru::kNone &&
               none.result.totals.parts == 0 && none.result.family_mask == 0,
           "zero groups publish an empty column");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        expect(argc == 2 || (argc == 3 && std::string(argv[2]) == "small"),
               "usage: grouped_region_union_cascade <fixture directory> [small]");
        const bool small = argc == 3;
        const auto inventory = uf::read_corpus(argv[1]);
        const auto keys = str_orders(small);
        uint64_t routes[kRoutes] = {}, records = 0, errors = 0;
        std::vector<const uf::Observation*> eligible, answers;
        const uf::Observation *ring = nullptr, *ties = nullptr;
        for (const auto* corpus : {&inventory.original, &inventory.scalar, &inventory.supplement}) {
            for (const auto& o : *corpus) {
                ++records;
                const auto route = route_of(o.input);
                ++routes[route];
                if (route != kCascade) continue;
                eligible.push_back(&o);
                if (o.outcome == uf::Outcome::reference_error) ++errors;
                else answers.push_back(&o);
                if (o.name == "cascade-ring-36") ring = &o;
                if (o.name == "cascade-x-ties-disjoint") ties = &o;
            }
        }
        expect(ring != nullptr && ties != nullptr && errors != 0 && answers.size() > 2,
               "cascade corpus present");
        expect(std::accumulate(std::begin(routes), std::end(routes), uint64_t(0)) == records,
               "every record has a route");
        std::vector<const uf::Observation*> compared = eligible;
        if (small) {
            const auto error = std::find_if(eligible.begin(), eligible.end(), [](const auto* o) {
                return o->outcome == uf::Outcome::reference_error &&
                       leaves_of(o->input).size() > 2;
            });
            expect(error != eligible.end(), "small scope has a cascade error");
            compared = {ring, *error, answers.front()};
        }
        for (const auto* o : compared) alone(*o);
        const auto groups = batch(compared, small);
        const auto square_groups = squares(small);
        const auto allocations = resources({ring, answers.front(), ties});
        zero_groups();
        std::cout << "grouped region union cascade: " << compared.size() << " of " << eligible.size()
                  << " cascade records (" << errors << " errors, " << inventory.divergent.size()
                  << " reference divergences) alone and in a "
                  << groups << "-group batch (default, reversed, "
                  << (small ? "1 ranged setting" : "12 noder/depth/range settings")
                  << ", Stop, point limit);"
                  << " excluded lower routes:";
        for (int r = kNullRow; r < kRoutes; ++r)
            std::cout << ' ' << routes[r] << ' ' << kRouteNames[r] << ';';
        std::cout << ' ' << square_groups << " square groups; " << keys
                  << " STR keys against the contract model; " << allocations
                  << " allocation positions with held-stream and host failures\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
