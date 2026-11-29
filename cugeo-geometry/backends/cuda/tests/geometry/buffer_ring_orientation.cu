// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the buffer's ring orientation against an exact model
// (contracts/region-union.md, "Buffer curves"): each deduplicated ring of 4
// or more points is counterclockwise iff its exact signed area is positive,
// either answer accepted where |area| <= 2^-40 W L (W its box's larger side,
// L its edges' summed |dx| + |dy|), planar::counterclockwise where an
// ordinate is not finite or the box's width times height overflows. Also
// that every fold strategy (tiles, segments, cut segments, a block per ring)
// gives the same folds and orientations, that the strategies take the
// routes their limits name, and that both the fold's proof and the
// compensated recount decide some rings.
// Does not own: the other ring facts (buffer_curves_reference.cu) or the
// non-finite rows' agreement with the reference (buffer_nonfinite.cu).

#include "buffer_curve_model.cuh"
#include "exact_area.hpp"
#include "region_union_harness.hpp"
#include "ring_corpus.hpp"
#include "src/device/buffer_internal.cuh"
#include "tests/sdk/case_selection.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <string>

namespace {

using namespace buffer_fixture;
using union_harness::TestWorkspace;
namespace buffer = cugeo_geometry_cuda::buffer;
namespace detail = cugeo_geometry_cuda::buffer::detail;
namespace curve = cugeo_geometry_cuda::geometry::buffer_curve;
namespace seg = cugeo_geometry_cuda::segments;

struct Case {
    std::string name;
    Ring stored;
};

struct HostPoints {
    const double* xy;
    __device__ cugeo_geometry_cuda::geometry::planar::Point operator[](uint64_t i) const {
        return {xy[2 * i], xy[2 * i + 1]};
    }
};

// The oracle's turn rule: planar::counterclockwise for each ring the model
// hands to it.
__global__ void turn_kernel(const double* xy, const uint64_t* offsets, const uint8_t* model,
                            uint64_t rings, uint8_t* ccw) {
    for (uint64_t r = seg::thread_index(); r < rings; r += seg::thread_count()) {
        const uint64_t n = offsets[r + 1] - offsets[r];
        ccw[r] = model[r] == buffer_model::kTurn
                     ? cugeo_geometry_cuda::geometry::planar::counterclockwise(HostPoints{xy + 2 * offsets[r]}, n)
                     : model[r] == buffer_model::kCounterclockwise;
    }
}

Ring deduplicated(const Ring& stored) {
    Ring out;
    for (const P& p : stored)
        if (out.empty() || !(p == out.back())) out.push_back(p);
    return out;
}

// Whether the deduplicated ring's exact area (closed from its last point to
// its first) is nonzero and within 2^-40 W L of zero, where either
// orientation is accepted; an exactly flat ring is clockwise.
bool near_tie(const Ring& d) {
    if (d.size() < 4) return false;
    long double min_x = d[0].x, max_x = min_x, min_y = d[0].y, max_y = min_y, length = 0;
    exact_area::ExactSum twice;
    for (size_t i = 0; i < d.size(); ++i) {
        const size_t j = i + 1 < d.size() ? i + 1 : 0;
        min_x = std::min<long double>(min_x, d[i].x);
        max_x = std::max<long double>(max_x, d[i].x);
        min_y = std::min<long double>(min_y, d[i].y);
        max_y = std::max<long double>(max_y, d[i].y);
        length += std::fabs((long double)d[j].x - d[i].x) +
                  std::fabs((long double)d[j].y - d[i].y);
        twice.add_product(d[i].x, d[j].y);
        twice.add_product(-d[j].x, d[i].y);
    }
    bool negative;
    const auto magnitude = twice.magnitude(&negative);
    if (std::all_of(magnitude.limb.begin(), magnitude.limb.end(),
                    [](uint64_t limb) { return limb == 0; }))
        return false;
    return magnitude.wide_value(-1) <= 0x1p-40L * std::max(max_x - min_x, max_y - min_y) * length;
}

// Twice its area 2ab, from two terms ab.
Ring rectangle(double a, double b) {
    return {{0, 0}, {a, 0}, {a, b}, {0, b}, {0, 0}};
}

Ring reversed(Ring r) {
    std::reverse(r.begin(), r.end());
    return r;
}

// A counterclockwise a x b rectangle from the origin, then a clockwise
// a x (b - 1) one: twice-area terms ab, ab, -a(b - 1), -a(b - 1), so twice
// the area, 2a, is 1 / (2b - 1) of the terms' magnitude. The fold proves the
// sign for b below about 2^53 / 88 counterclockwise and 2^53 / 52 clockwise
// and leaves it to the recount above.
Ring double_loop(double a, double b) {
    const double c = b - 1;
    return {{0, 0}, {a, 0}, {a, b}, {0, b}, {0, 0}, {0, c}, {a, c}, {a, 0}, {0, 0}};
}

std::vector<Case> hand_built(bool large) {
    const double tiny = 0x1p-537, sub = 0x1p-530, t = 0x1p-540;
    const double b = 0x1p48 + 1, c = 0x1p48 - 1;
    std::vector<Case> cases = {
        {"ccw square", rectangle(1, 1)},
        {"cw square", reversed(rectangle(1, 1))},
        {"zero area", {{0, 0}, {1, 1}, {2, 2}, {1, 1}, {0, 0}}},
        {"collinear", {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {0, 0}}},
        {"signed zeros", {{0, 0}, {-0.0, 1}, {0, 2}, {-0.0, 1}, {0, 0}}},
        {"repeated points",
         {{0, 0}, {0, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 1}, {0, 1}, {0, 1}, {0, 0}, {0, 0}}},
        {"signed-zero repeat", {{0, 0}, {1, 0}, {1, 1}, {0, 1}, {-0.0, 1}, {0, 0}}},
        {"cancelling, proven", double_loop(3, 0x1p46)},
        {"cancelling, unproven", double_loop(3, 0x1p48)},
        {"cancelling cw, proven", reversed(double_loop(3, 0x1p46))},
        {"cancelling cw, unproven", reversed(double_loop(3, 0x1p48))},
        {"cancelling, terms 2^48 +- 1",
         {{0, 0}, {1, 0}, {1, b}, {0, b}, {0, c}, {1, c}, {1, 0}, {0, 0}}},
        {"magnitude 2^-900", rectangle(0x1p-450, 0x1p-451)},
        {"magnitude 2^-901", rectangle(0x1p-451, 0x1p-451)},
        {"magnitude 2^1000", rectangle(0x1p500, 0x1p499)},
        {"magnitude 2^1001", rectangle(0x1p500, 0x1p500)},
        {"twice-area +2^-1074, counterclockwise", {{0, 0}, {tiny, 0}, {0, tiny}, {0, 0}}},
        {"twice-area -2^-1074, clockwise", {{0, 0}, {0, tiny}, {tiny, 0}, {0, 0}}},
        {"flat, rounded fold terms sum to 0",
         {{0, 0}, {2 * t, 2 * t}, {17 * t, 17 * t}, {t, t}, {0, 0}}},
        {"subnormal terms", rectangle(sub, sub)},
        {"terms -2^-537 and 1", {{0, 0}, {tiny, tiny}, {1, tiny}, {1, 1}, {0, 1}, {0, 0}}},
        {"terms beyond 2^1000", rectangle(0x1p501, 0x1p501)},
        {"sum overflows", rectangle(1.2e154, 1.2e154)},
        {"terms overflow", rectangle(1e200, 1e200)},
        {"repeated peak, box overflows",
         {{0, 0}, {2e200, 0}, {2e200, 2e200}, {2e200, 2e200}, {1e200, 1e200}, {0, 2e200}, {0, 0}}},
        {"infinite vertex", {{0, 0}, {INFINITY, 0}, {INFINITY, 1}, {0, 1}, {0, 0}}},
        {"NaN vertex", {{0, 0}, {1, 0}, {1, NAN}, {0, 1}, {0, 0}}},
        {"NaN last vertex, ring not closed", {{0, 0}, {1, 0}, {1, 1}, {0, 1}, {NAN, 0}}},
        {"all NaN", {{NAN, NAN}, {NAN, NAN}, {NAN, NAN}, {NAN, NAN}}},
        {"no points", {}},
        {"three points", {{0, 0}, {1, 0}, {0, 0}}},
    };
    // Exactly flat rings out and back along a line of decimal slope, whose
    // rounded twice-area sums need not be 0: clockwise all the same.
    ring_corpus::Rng flat(77);
    for (int k = 0; k < 16; ++k) {
        Ring r;
        const double sx = flat.range(0.1, 3.0), sy = flat.range(-3.0, 3.0);
        const P o{flat.range(-50, 50), flat.range(-50, 50)};
        for (int i = 0; i <= 6; ++i) r.push_back({o.x + i * sx * 0.37, o.y + i * sy * 0.37});
        for (int i = 5; i >= 0; --i) r.push_back(r[i]);
        cases.push_back({"flat out and back " + std::to_string(k), std::move(r)});
    }
    if (large) {
        ring_corpus::Rng rng(934);
        Case c{"large star", {}};
        for (const auto& p : ring_corpus::star(rng, {5, 5}, 100000, 1.0, 30.0))
            c.stored.push_back({p.x, p.y});
        cases.push_back(std::move(c));
    }
    return cases;
}

// A counterclockwise 3 x h rectangle, then a clockwise 3 x (h - 1) one
// (double_loop) with every vertical edge in unit steps, then repeats of
// its first point up to n stored points: its fan terms are 0 on x = 0,
// +-3 a step on x = 3, and 3 h and -3 (h - 1) on its edges along y = h and
// y = h - 1, summing to 6, so the terms of a tile on x = 3 lost or counted
// twice flip the sum's sign.
Ring stepped_loop(uint64_t n) {
    const uint64_t h = (n - 9) / 4;
    const double a = 3, c = double(h - 1);
    Ring r{{0, 0}, {a, 0}};
    for (uint64_t y = 1; y <= h; ++y) r.push_back({a, double(y)});
    r.push_back({0, double(h)});
    for (uint64_t y = h; y-- > 0;) r.push_back({0, double(y)});
    for (uint64_t y = 1; y <= h - 1; ++y) r.push_back({0, double(y)});
    r.push_back({a, c});
    for (uint64_t y = h - 1; y-- > 0;) r.push_back({a, double(y)});
    while (r.size() < n) r.push_back({0, 0});
    return r;
}

// Short stars of `points` stored points at random centres.
void add_stars(std::vector<Case>& cases, ring_corpus::Rng& rng, uint64_t count,
               uint64_t points) {
    for (uint64_t i = 0; i < count; ++i) {
        Case c{"short ring " + std::to_string(cases.size()), {}};
        const ring_corpus::P centre{rng.range(-100, 100), rng.range(-100, 100)};
        for (const auto& p : ring_corpus::star(rng, centre, points - 1, 1.0, 3.0))
            c.stored.push_back({p.x, p.y});
        if (rng.chance(0.5)) std::reverse(c.stored.begin(), c.stored.end());
        cases.push_back(std::move(c));
    }
}

std::vector<Case> corpus(uint64_t rings);

// Rings against tiles of up to kUnit stored vertices: tile boundaries are
// multiples of the width, so every one of a power-of-two width up to kUnit
// falls on each multiple of kUnit.
std::vector<Case> tiled(uint64_t short_rings) {
    constexpr uint64_t kUnit = uint64_t(1) << 13;
    ring_corpus::Rng rng(1001);
    std::vector<Case> cases;
    add_stars(cases, rng, short_rings / 2, 9);
    uint64_t at = 9 * cases.size();
    const auto add = [&](std::string name, Ring stored) {
        at += stored.size();
        cases.push_back({std::move(name), std::move(stored)});
    };
    const auto star = [&](std::string name, uint64_t n) {
        Ring r;
        for (const auto& p : ring_corpus::star(rng, {0, 0}, n - 1, 1.0, 30.0))
            r.push_back({p.x, p.y});
        add(std::move(name), std::move(r));
    };
    star("filler to a boundary", (at / kUnit + 2) * kUnit - at);  // kUnit + 1 to 2 kUnit points
    add("two whole tiles", stepped_loop(2 * kUnit));
    add("empty on a boundary", {});
    star("one whole tile", kUnit);
    star("one short of a boundary", kUnit - 1);
    star("a vertex either side of a tile", kUnit + 2);  // from a tile's last vertex
    add("from one past a boundary", reversed(stepped_loop(2 * kUnit - 2)));
    {
        // From a tile's last vertex: its first pair of equal points
        // crosses a boundary.
        Ring r;
        for (const auto& p : ring_corpus::star(rng, {0, 0}, kUnit, 1.0, 30.0)) {
            r.push_back({p.x, p.y});
            r.push_back({p.x, p.y});
        }
        add("repeats across boundaries", std::move(r));
    }
    for (uint64_t points = 2; points <= 64; ++points) add_stars(cases, rng, 1, points);
    add("empty inside a tile", {});
    add_stars(cases, rng, short_rings - short_rings / 2, 9);
    for (auto& c : corpus(64)) cases.push_back(std::move(c));
    return cases;
}

// Stepped loops of 64 stored points, each from a multiple of 4: at width 4
// a loop's first segment holds its terms 3, 3, 3 of the sum 6, so a join
// that drops it flips the sum's sign. Joined on one
// block, the loops fall to warps past their first stride; each loop has 15
// tails, few enough for lanes to join.
std::vector<Case> stepped_loops() {
    std::vector<Case> cases;
    for (int k = 0; k < 64; ++k)
        cases.push_back({"stepped loop " + std::to_string(k), stepped_loop(64)});
    return cases;
}

// stepped_loop with its first three steps on x = 3 two units high (no
// (3, 1), (3, 3) or (3, 5)): at width 4 its first segment holds its terms
// 6, 6, 6 of the sum 6, so a join that folds its tails (summing to -12)
// twice flips the sum's sign.
std::vector<Case> steep_loops() {
    std::vector<Case> cases;
    for (int k = 0; k < 64; ++k) {
        Ring r = stepped_loop(64);
        for (const int i : {6, 4, 2}) r.erase(r.begin() + i);
        while (r.size() < 64) r.push_back({0, 0});
        cases.push_back({"steep loop " + std::to_string(k), std::move(r)});
    }
    return cases;
}

// Stepped loops of 4096 stored points among short rings, 8 before each: at
// width 4 each loop has 1023 tails, enough for a warp to join.
std::vector<Case> long_loops() {
    ring_corpus::Rng rng(1004);
    std::vector<Case> cases;
    for (int k = 0; k < 4; ++k) {
        add_stars(cases, rng, 8, 5);
        cases.push_back({"long loop " + std::to_string(k), stepped_loop(4096)});
    }
    return cases;
}

std::vector<Case> corpus(uint64_t rings) {
    std::vector<Case> cases;
    const auto mixed = ring_corpus::mixed(934, rings);
    for (const auto& column : mixed.column)
        for (uint64_t r = 0; r < column.rings(); ++r) {
            Case c{mixed.name + " ring " + std::to_string(cases.size()), {}};
            for (const auto& p : column.ring(r)) c.stored.push_back({p.x, p.y});
            cases.push_back(std::move(c));
        }
    return cases;
}

template <class T>
std::vector<T> host(const T* device, uint64_t n) {
    std::vector<T> out(n);
    if (n) checked(cudaMemcpy(out.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return out;
}

// Rings of 4 or more points under the area sign: [0] decided by the
// fold's proof, [1] left to the compensated recount.
uint64_t g_paths[2] = {0, 0};

// The orientation first given to each ring in the near-tie band, by its
// deduplicated points' bytes: every later fold of the ring must repeat it.
std::map<std::string, uint8_t> g_ties;

uint64_t sm_count() {
    int device = 0, sms = 0;
    checked(cudaGetDevice(&device), "device");
    checked(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
    return uint64_t(sms);
}

struct Folded {
    bool cut;          // a ring cut by fold_by_cut
    bool tails;        // tails handed to ring_facts to join
    uint64_t joined;   // rings joined
    uint64_t by_warp;  // rings joined by a warp
};

// How check folds a column: by fold_rings, or given a width by fold_by_cut
// at that width, cutting each ring longer than `whole` widths, or by
// fold_by_segment at that width when `segment`; the pass that joins on
// `blocks` blocks when nonzero.
struct Fold {
    uint64_t width = 0, whole = 1;
    bool segment = false;
    uint64_t blocks = 0;
};

// Checks the column of `cases` folded as `how` states, and that fold_rings
// took the strategy folds_by_tile names for it, then returns whether it
// folded by segment, and how into `folded` when set. Checks that the
// segments wrote every tail of each cut ring and, given a width, no other
// tail, and that each cut ring, and no other, was joined once.
bool check(const std::vector<Case>& cases, Fold how = {}, Folded* folded = nullptr) {
    const uint64_t width = how.width;
    HostColumn column;
    std::vector<double> dedup_xy;
    std::vector<uint64_t> dedup_offsets{0};
    for (const auto& c : cases) {
        Geometry g;
        g.family = 3;
        g.parts.push_back({c.stored});
        column.add(g);
        for (const P& p : deduplicated(c.stored)) dedup_xy.insert(dedup_xy.end(), {p.x, p.y});
        dedup_offsets.push_back(dedup_xy.size() / 2);
    }
    const DeviceColumn device(column);
    const uint64_t rings = device.rings, vertices = device.vertices;

    std::vector<uint8_t> model(rings);
    for (uint64_t r = 0; r < rings; ++r)
        model[r] = buffer_model::ring_orientation(
            reinterpret_cast<const P*>(dedup_xy.data()) + dedup_offsets[r],
            dedup_offsets[r + 1] - dedup_offsets[r]);
    DeviceArray<double> oracle_xy(dedup_xy);
    DeviceArray<uint64_t> oracle_offsets(dedup_offsets);
    DeviceArray<uint8_t> oracle_model(model);
    DeviceArray<uint8_t> oracle(rings);
    turn_kernel<<<seg::grid(rings), seg::kThreads>>>(oracle_xy.data, oracle_offsets.data,
                                                     oracle_model.data, rings, oracle.data);
    checked(cudaDeviceSynchronize(), "oracle turns");
    const auto want_ccw = oracle.host(rings);

    buffer::Operand operand{};
    operand.region = true;
    operand.column = {device.coordinates.data, device.row_parts.data, device.part_rings.data,
                      device.ring_coordinates.data, device.states.data, device.families.data,
                      device.dimensions.data, device.rows, device.parts, rings, vertices};
    TestWorkspace ws;
    DeviceArray<uint64_t> position(vertices + 1);
    DeviceArray<detail::Point> dedup(vertices);
    DeviceArray<detail::RingFold> folds(rings);
    DeviceArray<detail::RingFacts> facts(rings);
    uint64_t launches = 0;
    checked(cudaError_t(detail::mark_repeats(operand, vertices, position.data, ws.stream,
                                             &launches)),
            "mark_repeats");
    checked(cudaError_t(seg::exclusive_sum(position.data, vertices + 1, ws)), "positions");
    checked(cudaError_t(detail::write_deduplicated(operand, vertices, position.data, dedup.data,
                                                   ws.stream, &launches)),
            "write_deduplicated");
    const uint64_t primitives = ws.primitive_calls;
    detail::Scope scope(ws);
    detail::Tails tails;
    DeviceArray<detail::RingFold> forced_tails(
        std::max<uint64_t>(width && vertices ? (vertices - 1) / width : 0, 1));
    checked(cudaMemset(forced_tails.data, 0xff, forced_tails.count * sizeof(detail::RingFold)),
            "unwritten tails");
    DeviceArray<unsigned> joins(std::vector<unsigned>(rings + 1, 0));
    if (width && how.segment) {
        checked(cudaError_t(detail::fold_by_segment(operand, position.data, dedup.data,
                                                    folds.data, width, ws,
                                                    {how.blocks, forced_tails.data, joins.data})),
                "fold_by_segment");
    } else if (width) {
        tails = {forced_tails.data, how.whole * width, unsigned(__builtin_ctzll(width))};
        checked(cudaError_t(detail::fold_by_cut(operand, position.data, dedup.data, folds.data,
                                                tails, ws)),
                "fold_by_cut");
    } else {
        checked(cudaError_t(detail::fold_rings(operand, position.data, dedup.data, folds.data,
                                               tails, scope, ws)),
                "fold_rings");
    }
    // Only fold_by_segment calls CUB, and only fold_by_cut leaves tails.
    const bool by_segment = ws.primitive_calls != primitives || tails.folds;
    expect(width || !rings || by_segment != detail::folds_by_tile(rings, vertices, sm_count()),
           "fold_rings took the strategy folds_by_tile does not name");
    checked(cudaError_t(detail::ring_facts(operand, rings, 0.1, position.data, dedup.data,
                                           folds.data, tails, facts.data, ws.stream, &launches,
                                           {how.blocks, joins.data, joins.data + rings})),
            "ring_facts");
    checked(cudaDeviceSynchronize(), "ring facts");
    const auto got_joins = joins.host(rings + 1);
    bool cut = false;
    const unsigned shift = width ? unsigned(__builtin_ctzll(width)) : 0;
    const uint64_t whole = width && how.segment ? width : tails.folds ? tails.whole : UINT64_MAX;
    std::vector<bool> of_cut(width && vertices ? (vertices - 1) >> shift : 0, false);
    for (uint64_t r = 0, vb = 0; r < rings; vb += cases[r++].stored.size()) {
        const uint64_t ve = vb + cases[r].stored.size();
        const bool cut_ring = ve - vb > whole;
        cut |= cut_ring && tails.folds;
        expect(got_joins[r] == unsigned(cut_ring),
               cases[r].name + ": joined " + std::to_string(got_joins[r]) + " times");
        if (cut_ring && width)
            for (uint64_t t = vb >> shift; t < (ve - 1) >> shift; ++t) of_cut[t] = true;
    }
    // fold_by_segment writes every tail, an empty one's as the empty fold.
    const auto written = host(forced_tails.data, of_cut.size());
    for (uint64_t t = 0; t < of_cut.size(); ++t)
        expect((written[t].peak.v != ~uint64_t(0)) == of_cut[t] || (how.segment && !of_cut[t]),
               "tail " + std::to_string(t) + (of_cut[t] ? " of a cut ring was left unwritten"
                                                        : " of no cut ring was written"));
    const auto got_folds = folds.host(rings);
    const auto got = facts.host(rings);

    const seg::RingColumn ring_column{device.coordinates.data, device.ring_coordinates.data,
                                      rings, 4};
    seg::RingFacts boxes;
    checked(cudaError_t(seg::ring_chunks(ring_column, nullptr, boxes, ws, &launches)),
            "ring_chunks");
    ws.download(&boxes.chunks, boxes.ring_chunks + rings, sizeof(uint64_t));
    checked(cudaError_t(seg::ring_chunk_facts(ring_column, seg::Box{NAN, NAN, NAN, NAN}, boxes,
                                              ws, &launches, seg::Extent::kBoxes)),
            "ring_chunk_facts");
    const auto want_box = host(boxes.box, rings);
    const auto want_peak = host(boxes.peak, rings);
    seg::release(boxes, ws);

    for (uint64_t r = 0; r < rings; ++r) {
        const std::string what = cases[r].name + ": ";
        const Ring ring = deduplicated(cases[r].stored);
        expect(std::memcmp(&got_folds[r].box, &want_box[r], sizeof(seg::Box)) == 0,
               what + "fold box differs from ring_chunk_facts");
        expect(std::memcmp(&got_folds[r].peak, &want_peak[r], sizeof(seg::Peak)) == 0,
               what + "fold peak differs from ring_chunk_facts");
        expect(got[r].n == ring.size(), what + "deduplicated point count differs");
        if (ring.size() < 4) {
            expect(!got[r].ccw && !got[r].unproven, what + "a ring below 4 points was oriented");
            continue;
        }
        if (model[r] != buffer_model::kTurn) ++g_paths[got[r].unproven ? 1 : 0];
        if (model[r] == buffer_model::kTurn || !near_tie(ring)) {
            expect(got[r].ccw == want_ccw[r],
                   what + "orientation " + std::to_string(got[r].ccw) + " (" +
                       (got[r].unproven ? "recounted" : "fold") + ", fold sum " +
                       std::to_string(got_folds[r].sum) + " of " +
                       std::to_string(got_folds[r].magnitude) + ", " +
                       std::to_string(ring.size()) + " points) differs from the exact model's " +
                       std::to_string(want_ccw[r]) + " (rule " + std::to_string(model[r]) + ")");
            continue;
        }
        const std::string key(reinterpret_cast<const char*>(ring.data()), ring.size() * sizeof(P));
        const auto [first, inserted] = g_ties.emplace(key, got[r].ccw);
        expect(inserted || first->second == got[r].ccw,
               what + "a near tie's orientation differs between folds");
    }
    if (folded)
        *folded = {cut, tails.folds != nullptr,
                    uint64_t(std::count(got_joins.begin(), got_joins.end() - 1, 1u)),
                    got_joins[rings]};
    return by_segment;
}

// The fold the gate of contracts/region-union.md routes a column to, restated
// with buffer_rings.cu's limits: tiles where folds_by_tile holds; else
// segments of W stored vertices, W = 2^14 times the greatest power of two
// with 4 segments per SM within the column (1 when none fits), where the
// column holds at least W stored vertices per SM, or 2 W per ring; else cut
// segments where it holds more than 2 W; else a block per ring.
enum class Route { tile, segment, cut, ring };

uint64_t gate_width(uint64_t vertices, uint64_t sms) {
    uint64_t width = uint64_t(1) << 14;
    while (2 * width * 4 * sms <= vertices) width *= 2;
    return width;
}

Route route(uint64_t rings, uint64_t vertices, uint64_t sms) {
    if (detail::folds_by_tile(rings, vertices, sms)) return Route::tile;
    const uint64_t width = gate_width(vertices, sms);
    if (vertices >= width * std::min(sms, 2 * rings)) return Route::segment;
    return vertices > 2 * width ? Route::cut : Route::ring;
}

// Columns sized from the SM count, each folded by fold_rings by the route
// its rings, stored vertices and SM count give: `sms` short rings around a
// ring of 2 W + 1 stored points, which the cut route cuts, or of 2 W, which
// it leaves whole; two rings of 2 W; the short rings alone. With 3 or more
// SMs these take the cut, cut, segment and block-per-ring routes.
void check_routes(uint64_t sms) {
    ring_corpus::Rng rng(1003);
    std::vector<Case> short_rings;
    add_stars(short_rings, rng, sms, 5);
    uint64_t short_vertices = 0;
    for (const Case& c : short_rings) short_vertices += c.stored.size();
    const uint64_t w = gate_width(short_vertices + 2 * (uint64_t(1) << 14) + 1, sms);
    const auto around = [&](const char* name, uint64_t n) {
        std::vector<Case> cases(short_rings.begin(), short_rings.begin() + sms / 2);
        cases.push_back({name, stepped_loop(n)});
        cases.insert(cases.end(), short_rings.begin() + sms / 2, short_rings.end());
        return cases;
    };
    const std::vector<std::vector<Case>> columns{
        around("a ring of two widths and one more", 2 * w + 1),
        around("a ring of two widths", 2 * w),
        {{"a ring of two widths", stepped_loop(2 * w)},
         {"another", reversed(stepped_loop(2 * w))}},
        short_rings};
    const Route reached[] = {Route::cut, Route::cut, Route::segment, Route::ring};
    for (size_t i = 0; i < columns.size(); ++i) {
        const auto& cases = columns[i];
        uint64_t vertices = 0;
        for (const Case& c : cases) vertices += c.stored.size();
        const Route want = route(cases.size(), vertices, sms);
        const std::string what = "column " + std::to_string(i) + " of the routes: ";
        expect(sms < 3 || want == reached[i], what + "sized for another route");
        Folded folded{};
        const bool by_segment = check(cases, {}, &folded);
        expect(folded.tails == (want == Route::cut),
               what + (folded.tails ? "folded by cut segments" : "not folded by cut segments"));
        expect(by_segment == (want != Route::tile), what + "folded by the wrong strategy");
        if (want == Route::cut)
            expect(folded.cut == (i == 0), what + (folded.cut ? "cut a ring of two widths"
                                                              : "did not cut a ring past two widths"));
    }
}

constexpr uint64_t kSearchCap = uint64_t(1) << 30;

// The least n <= kSearchCap for which `holds` does, given it holds for every
// larger n and not for 0.
template <class F>
uint64_t least(F holds) {
    uint64_t lo = 0, hi = kSearchCap;
    expect(!holds(lo) && holds(hi), "folds_by_tile has no limit to test");
    while (hi - lo > 1) (holds(lo + (hi - lo) / 2) ? hi : lo) = lo + (hi - lo) / 2;
    return hi;
}

// The fewest rings of 4 points folds_by_tile folds by tile on this device.
uint64_t fewest_tiled_short_rings() {
    return least([sms = sm_count()](uint64_t r) { return detail::folds_by_tile(r, 4 * r, sms); });
}

// Columns either side of each limit of folds_by_tile on this device, each
// folded by the strategy its side assigns. A device too small to fold any one ring by tile
// has no long-ring limits: a long ring there folds by segment. Every SM count
// has the short-ring limits.
void check_strategy_limits() {
    const auto tile = [sms = sm_count()](uint64_t rings, uint64_t vertices) {
        return detail::folds_by_tile(rings, vertices, sms);
    };
    if (tile(1, kSearchCap)) {
        const uint64_t long_mean = least([&](uint64_t v) { return tile(1, v); });
        const uint64_t long_rings =
            least([&](uint64_t r) { return !tile(r + 1, (r + 1) * long_mean); });
        expect(check({{"one ring short of the long limit", stepped_loop(long_mean - 1)}}),
               "a ring short of the long limit folded by tile");
        std::vector<Case> long_column;
        for (uint64_t r = 0; r < long_rings; ++r)
            long_column.push_back({"long ring " + std::to_string(r), stepped_loop(long_mean)});
        expect(!check(long_column), "the most long rings folds_by_tile admits folded by segment");
        long_column.push_back({"one long ring too many", reversed(stepped_loop(long_mean))});
        expect(check(long_column), "one long ring past the limit folded by tile");
    } else {
        expect(check({{"a long ring", stepped_loop(uint64_t(1) << 16)}}),
               "a long ring folded by tile on a device without long-ring limits");
    }
    const uint64_t short_rings = fewest_tiled_short_rings();
    const uint64_t short_vertices = least([&](uint64_t v) { return !tile(short_rings, v); }) - 1;
    ring_corpus::Rng rng(1002);
    std::vector<Case> few;
    add_stars(few, rng, short_rings - 1, 4);
    expect(check(few), "one short ring short of the limit folded by tile");
    add_stars(few, rng, 1, 4);
    expect(!check(few), "the fewest short rings folds_by_tile admits folded by segment");
    few.back() = {"the mean's last ring", stepped_loop(short_vertices - 4 * (short_rings - 1))};
    expect(!check(few), "short rings at the mean limit folded by segment");
    few.back().stored.push_back(few.back().stored.front());
    expect(check(few), "short rings past the mean limit folded by tile");
}

bool g_small = false;

// The tiled column: beside the tiled rings 600000 short ones (more than 2^16
// blocks of 8 warps), or under `small` 4096, or the fewest folds_by_tile
// folds by tile if more.
const std::vector<Case>& tiled_column() {
    static const auto column =
        tiled(g_small ? std::max<uint64_t>(fewest_tiled_short_rings(), 4096) : 600000);
    return column;
}

const cugeo::geometry::cuda::test::Case kCases[] = {
    {"empty",
     [] {
         check({});
         check({}, {1});
         check({}, {1, 1, true});
     }},
    {"hand_built",
     [] {
         const uint64_t fold = g_paths[0], recount = g_paths[1];
         const auto cases = hand_built(!g_small);
         check(cases);
         check(cases, {2});
         check(cases, {2, 2});
         check(cases, {2, 1, true});
         expect(g_paths[0] != fold && g_paths[1] != recount,
                "the fold's proof and the recount did not both decide rings");
     }},
    {"corpus",
     [] {
         const auto cases = corpus(g_small ? 64 : 2000);
         check(cases);
         check(cases, {4});
         check(cases, {4, 1, true});
     }},
    {"strategy_limits", [] { check_strategy_limits(); }},
    {"tiled", [] { expect(!check(tiled_column()), "the tiled column folded by segment"); }},
    // At width w: tiled_cut_w folds by fold_by_cut, cutting rings past one
    // width, tiled_cut_twice_w past two, and tiled_segment_w by fold_by_segment.
    {"tiled_cut_1", [] { check(tiled_column(), {1}); }},
    {"tiled_cut_twice_1", [] { check(tiled_column(), {1, 2}); }},
    {"tiled_segment_1", [] { check(tiled_column(), {1, 1, true}); }},
    {"tiled_cut_2", [] { check(tiled_column(), {2}); }},
    {"tiled_cut_twice_2", [] { check(tiled_column(), {2, 2}); }},
    {"tiled_segment_2", [] { check(tiled_column(), {2, 1, true}); }},
    {"tiled_cut_64", [] { check(tiled_column(), {64}); }},
    {"tiled_cut_twice_64", [] { check(tiled_column(), {64, 2}); }},
    {"tiled_segment_64", [] { check(tiled_column(), {64, 1, true}); }},
    {"tiled_cut_8192", [] { check(tiled_column(), {uint64_t(1) << 13}); }},
    {"tiled_cut_twice_8192", [] { check(tiled_column(), {uint64_t(1) << 13, 2}); }},
    {"tiled_segment_8192", [] { check(tiled_column(), {uint64_t(1) << 13, 1, true}); }},
    {"joins",
     [] {
         check(stepped_loops(), {4, 1, true, 1});
         check(steep_loops(), {4, 1, true, 1});
         Folded folded{};
         check(stepped_loops(), {4, 1, false, 1}, &folded);
         expect(folded.cut && folded.joined > folded.by_warp, "no lane joined a ring's tails");
         check(steep_loops(), {4, 1, false, 1}, &folded);
         expect(folded.cut && folded.joined > folded.by_warp, "no lane joined a steep loop's tails");
         check(long_loops(), {4, 1, false, 1}, &folded);
         expect(folded.by_warp != 0, "no warp joined a ring's tails");
     }},
    {"routes", [] { check_routes(sm_count()); }},
};

}  // namespace

// usage: cugeo_geometry_cuda_buffer_ring_orientation [small] [case...]
//        cugeo_geometry_cuda_buffer_ring_orientation --registered case...
// Runs the named cases of kCases, or every case when none is named;
// `--registered` fails unless the names are exactly the cases of kCases.
// `small` (the sanitizer runs) checks the hand-built rings without the
// large one, 64 corpus rings instead of 2000, and the small tiled column
// (tiled_column).
int main(int argc, char** argv) {
    g_small = argc > 1 && std::strcmp(argv[1], "small") == 0;
    try {
        if (g_small)
            cugeo::geometry::cuda::test::run_selected_cases(argc - 1, argv + 1, kCases);
        else
            cugeo::geometry::cuda::test::run_selected_cases(argc, argv, kCases);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::printf("PASS: fold %llu, recount %llu rings\n",
                (unsigned long long)g_paths[0], (unsigned long long)g_paths[1]);
    return 0;
}
