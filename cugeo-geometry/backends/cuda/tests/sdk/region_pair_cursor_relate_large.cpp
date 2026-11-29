// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the containment contracts of the prepared Region pair cursor
// (CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY) on large
// rows whose pairs split into many work items: equal rows, rows sharing a
// long boundary stretch (a comb and its variants, a hole shaped like the
// comb), a long self-crossing LineString and lines it carries through its
// crossings; one left row pairs with enough rows that the batch holds more
// work items than the device holds warps, so the claiming kernel wraps.
// Every operation runs at page capacities 1, 7 and 64 and on a sliced left
// domain, against a CPU oracle. Rows of more than 32 superblocks pair with
// small rows at many places, so that item plans descend the hyperblocks.
// Does not own: small-row and adversarial boundary cases, refusals
// (region_pair_cursor_relate.cpp), ST_Intersects pairs.
//
// The oracle is exact for its fixture: areal rows are rectilinear with
// integer vertices, so every open unit cell, open unit grid edge and grid
// point has one location against every areal row, read by a scanline
// locator (sorted crossings per half-grid row); LineStrings have integer
// vertices and split into pieces at integer x and y.

#include "region_pair_relation_model.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <tuple>

namespace {

using namespace region_pair_fixture;
using region_pair_relation_model::along;
using region_pair_relation_model::areal;
using region_pair_relation_model::box;
using region_pair_relation_model::holds;
using region_pair_relation_model::piece_midpoints;

// Location of half-grid points against a rectilinear areal row with integer
// vertices: 0 exterior, 1 boundary, 2 interior.
class Locator {
public:
    explicit Locator(const Row& row) {
        for (const auto* ring : rings(row))
            for (size_t i = 1; i < ring->size(); ++i) {
                const auto a = (*ring)[i - 1], b = (*ring)[i];
                if (a.second == b.second && a.first != b.first) {
                    horizontal_[key(a.second)].emplace_back(std::min(a.first, b.first),
                                                            std::max(a.first, b.first));
                } else if (a.first == b.first && a.second != b.second) {
                    const double low = std::min(a.second, b.second);
                    const double high = std::max(a.second, b.second);
                    vertical_[key(a.first)].emplace_back(low, high);
                    // Rows y = low, low + 0.5, ... below high (half-open).
                    for (long y = key(low); y < key(high); ++y) crossings_[y].push_back(a.first);
                } else if (a != b) {
                    fail("Locator needs a rectilinear row");
                }
            }
        for (auto& [y, xs] : crossings_) std::sort(xs.begin(), xs.end());
        merge(horizontal_);
        merge(vertical_);
    }

    uint8_t locate(Point p) const {
        if (on(horizontal_, p.second, p.first) || on(vertical_, p.first, p.second)) return 1;
        const auto row = crossings_.find(key(p.second));
        if (row == crossings_.end()) return 0;
        const auto east = row->second.end() -
                          std::upper_bound(row->second.begin(), row->second.end(), p.first);
        return east % 2 ? 2 : 0;
    }

private:
    using Spans = std::map<long, std::vector<std::pair<double, double>>>;
    static long key(double v) { return std::lround(v * 2); }
    // Sorted, disjoint closed spans per grid line.
    static void merge(Spans& spans) {
        for (auto& [at, line] : spans) {
            std::sort(line.begin(), line.end());
            std::vector<std::pair<double, double>> merged;
            for (const auto& span : line) {
                if (!merged.empty() && span.first <= merged.back().second)
                    merged.back().second = std::max(merged.back().second, span.second);
                else
                    merged.push_back(span);
            }
            line = std::move(merged);
        }
    }
    static bool on(const Spans& spans, double at, double along) {
        if (std::fmod(at, 1.0) != 0.0) return false;
        const auto line = spans.find(key(at));
        if (line == spans.end()) return false;
        const auto next = std::upper_bound(line->second.begin(), line->second.end(),
                                           std::make_pair(along, double(INFINITY)));
        return next != line->second.begin() && along <= std::prev(next)->second;
    }
    Spans horizontal_, vertical_;
    std::map<long, std::vector<double>> crossings_;
};

bool half_grid(Point p) {
    return p.first * 2 == std::round(p.first * 2) && p.second * 2 == std::round(p.second * 2);
}

// Covers(a, b), or Contains(a, b) when `strict`; no Point rows here.
bool oracle(const Row& a, const Locator* la, const Row& b, const Locator* lb, bool strict) {
    if (!holds(box(a), box(b))) return false;
    if (a.family == 2) {
        if (b.family != 2) return false;
        // Only nonzero segments reach along, so its zero-length branch is unreachable.
        for (const auto& [u, v] : segments(b))
            if (u != v && !along(a, u, v)) return false;
        return true;
    }
    auto locate_a = [&](Point p) { return half_grid(p) ? la->locate(p) : classify_row(a, p); };
    if (b.family == 2) {
        bool interior = false;
        for (const auto& [u, v] : segments(b)) {
            auto pieces = piece_midpoints(u, v);
            pieces.push_back(u);
            pieces.push_back(v);
            for (const auto& p : pieces) {
                const auto location = locate_a(p);
                if (location == 0) return false;
                interior |= location == 2;
            }
        }
        return !strict || interior;
    }
    const auto extent = box(b);
    for (double x = extent.xmin; x <= extent.xmax; x += 0.5)
        for (double y = extent.ymin; y <= extent.ymax; y += 0.5)
            if (lb->locate({x, y}) != 0 && la->locate({x, y}) == 0) return false;
    return true;
}

// A rectilinear polygon over unit columns [x + k, x + k + 1] whose tops
// are `heights[k]` above y: 2 * columns + 3 vertices.
Ring columns(double x, double y, const std::vector<int>& heights) {
    const int n = static_cast<int>(heights.size());
    Ring ring{{x, y}, {x + n, y}};
    for (int k = n - 1; k >= 0; --k) {
        ring.emplace_back(x + k + 1, y + heights[k]);
        ring.emplace_back(x + k, y + heights[k]);
    }
    ring.emplace_back(x, y);
    return ring;
}

std::vector<int> alternating(int n) {
    std::vector<int> heights(n);
    for (int k = 0; k < n; ++k) heights[k] = 2 + k % 2;
    return heights;
}

constexpr int kColumns = 2000;
constexpr int kBows = 600;

// The distinct rows; the right side repeats them.
std::vector<Row> distinct_rows() {
    const auto comb = alternating(kColumns);
    auto bumped = comb, dented = comb;
    bumped[kColumns / 2] = 4;
    dented[kColumns / 2] = 1;
    auto shorter = comb;
    shorter.pop_back();
    Ring hole = columns(0, 0, comb);
    std::reverse(hole.begin(), hole.end());
    // A long self-crossing line: a bow over every two units, with a retrace.
    Ring bows{{0, 0}};
    Ring zigzag{{0, 0}}, lifted{{0, 0}};
    for (int k = 0; k < kBows; ++k) {
        const double x = 2.0 * k;
        for (const Point p : {Point{x + 2, 2}, Point{x + 2, 0}, Point{x, 2}, Point{x + 2, 2},
                              Point{x + 2, 0}})
            bows.push_back(p);
        // (x, 0)-(x + 2, 2) and (x + 2, 2)-(x + 4, 0) cross other bow segments.
        zigzag.push_back(k % 2 ? Point{x + 2, 0} : Point{x + 2, 2});
        lifted.push_back(k == kBows / 2 ? Point{x + 2, 3} : zigzag.back());
    }
    Ring outline = columns(0, 0, comb);
    return {
        polygon(columns(0, 0, comb)),                                // 0 the comb
        polygon(columns(0, 0, bumped)),                              // 1 one column taller
        polygon(columns(0, 0, dented)),                              // 2 one column lower
        polygon(columns(0, 0, shorter)),                             // 3 all but the last column
        polygon(rectangle(0, 0, kColumns, 2)),                       // 4 under the teeth
        polygon(rectangle(-1, -1, kColumns + 1, 5), {hole}),         // 5 a comb-shaped hole
        polygon(rectangle(-1, 3, kColumns + 1, 5)),                  // 6 over the teeth
        linestring(outline),                                         // 7 the comb's outline
        linestring(bows),                                            // 8 self-crossing bows
        linestring(zigzag),                                          // 9 carried by 8
        linestring(lifted),                                          // 10 one vertex off 8
        polygon(rectangle(0, 0, 2 * kBows, 2)),                      // 11 holds 8, 9
        multipolygon({rectangle(0, 0, 1, 2), rectangle(kColumns - 1, 0, kColumns, 3)}),  // 12
    };
}

// Lower bound on the warps the device can hold at once.
uint64_t resident_warps() {
    CUdevice device = 0;
    int sms = 0, threads = 0;
    expect(cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
               cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) ==
                   CUDA_SUCCESS &&
               cuDeviceGetAttribute(&threads,
                                    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
                                    device) == CUDA_SUCCESS,
           "device attributes");
    return uint64_t(sms) * uint64_t(threads) / 32;
}

uint64_t vertices(const Row& row) {
    uint64_t n = 0;
    for (const auto* ring : rings(row)) n += ring->size();
    return n;
}

const char* name(uint32_t operation) {
    switch (operation) {
        case CUGEO_GEOMETRY_CUDA_CONTAINS: return "Contains";
        case CUGEO_GEOMETRY_CUDA_COVERS: return "Covers";
        case CUGEO_GEOMETRY_CUDA_WITHIN: return "Within";
        default: return "CoveredBy";
    }
}

// One context holding a left and a right index, and containment cursors
// over them.
struct Pairing {
    HostRegions left, right;
    Handles l, r;
    Pairing(const std::vector<Row>& left_rows, const std::vector<Row>& right_rows,
            uint64_t version)
        : left(left_rows, 4326, version), right(right_rows, 4326, version + 1) {
        l.context = create_context();
        r.context = l.context;  // shared; only the left handles release it
        upload_and_prepare(l, left);
        upload_and_prepare(r, right);
    }
    ~Pairing() { r.context = nullptr; }
    // `swapped`: the right index is the cursor's left one.
    cugeo_geometry_cuda_region_pair_request request(uint32_t operation, uint64_t offset, uint64_t count,
                                      bool swapped = false) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto li = descriptor<cugeo_geometry_cuda_index_info>(), ri = descriptor<cugeo_geometry_cuda_index_info>();
        call(cugeo_geometry_cuda_index_get_info(swapped ? r.index : l.index, &li, &diagnostic), diagnostic,
             "left info");
        call(cugeo_geometry_cuda_index_get_info(swapped ? l.index : r.index, &ri, &diagnostic), diagnostic,
             "right info");
        auto out = descriptor<cugeo_geometry_cuda_region_pair_request>();
        out.operation = operation;
        out.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
        out.left_offset = offset;
        out.left_count = count;
        out.expected_left_identity = li.region_identity;
        out.expected_right_identity = ri.region_identity;
        return out;
    }
    PairBag run(const cugeo_geometry_cuda_region_pair_request& req, uint64_t capacity, bool swapped = false) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_region_pair_cursor_create(l.context, swapped ? r.index : l.index,
                                             swapped ? l.index : r.index, &req, &cursor, nullptr,
                                             &diagnostic),
             diagnostic, "large relate cursor create");
        auto bag = drain(cursor, capacity, false);
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        return bag;
    }
};

void large_rows() {
    const auto rows = distinct_rows();
    const size_t d = rows.size();
    std::vector<std::unique_ptr<Locator>> locators;
    for (const auto& row : rows)
        locators.push_back(areal(row) ? std::make_unique<Locator>(row) : nullptr);
    // covers[strict][a][b] over the distinct rows.
    std::vector<std::vector<std::vector<bool>>> covers(
        2, std::vector<std::vector<bool>>(d, std::vector<bool>(d)));
    for (int strict = 0; strict < 2; ++strict)
        for (size_t a = 0; a < d; ++a)
            for (size_t b = 0; b < d; ++b)
                covers[strict][a][b] = oracle(rows[a], locators[a].get(), rows[b],
                                              locators[b].get(), strict);
    // Hand-checked answers the oracle must reproduce.
    expect(covers[1][0][0] && covers[0][1][0] && !covers[0][0][1] && covers[0][0][2] &&
               !covers[0][2][0] && covers[0][0][3] && covers[1][0][4] && !covers[0][2][4] &&
               !covers[0][5][0] && covers[1][5][6] && covers[0][0][7] && !covers[1][0][7] &&
               covers[1][8][9] && !covers[0][8][10] && covers[1][11][8] && covers[1][11][9] &&
               covers[1][0][12] && !covers[0][12][0],
           "large-row oracle disagrees with the hand-checked answers");
    // Left: every distinct row; right: enough copies that the left row whose
    // box holds every other (row 5) alone brings more work items than the
    // device holds warps (a lower bound: one item per 32-vertex block of the
    // smaller row of each pair).
    uint64_t per_copy = 0;
    for (const auto& row : rows)
        if (holds(box(rows[5]), box(row)))
            per_copy += (std::min(vertices(rows[5]), vertices(row)) - 1) / 32;
    const auto copies = std::max<uint64_t>(2, 2 * resident_warps() / per_copy + 1);
    std::vector<Row> right_rows;
    for (uint64_t c = 0; c < copies; ++c)
        right_rows.insert(right_rows.end(), rows.begin(), rows.end());
    Pairing pairing(rows, right_rows, 81);
    auto expected = [&](uint32_t operation, uint64_t offset, uint64_t count) {
        PairBag bag;
        for (uint64_t i = offset; i < offset + count; ++i)
            for (uint64_t j = 0; j < right_rows.size(); ++j) {
                const auto k = j % d;
                const bool hit = operation == CUGEO_GEOMETRY_CUDA_CONTAINS ? covers[1][i][k]
                                 : operation == CUGEO_GEOMETRY_CUDA_COVERS ? covers[0][i][k]
                                 : operation == CUGEO_GEOMETRY_CUDA_WITHIN ? covers[1][k][i]
                                                             : covers[0][k][i];
                if (hit) bag.emplace(i, j);
            }
        return bag;
    };
    auto request = [&](uint32_t operation, uint64_t offset, uint64_t count) {
        return pairing.request(operation, offset, count);
    };
    auto run = [&](const cugeo_geometry_cuda_region_pair_request& req, uint64_t capacity) {
        return pairing.run(req, capacity);
    };
    for (const auto operation : {CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY}) {
        const auto full = expected(operation, 0, d);
        for (const auto capacity : {uint64_t{1}, uint64_t{7}, uint64_t{64}})
            expect(run(request(operation, 0, d), capacity) == full,
                   std::string(name(operation)) + " large-row pairs differ from the oracle " +
                       "(capacity " + std::to_string(capacity) + ")");
        expect(run(request(operation, 4, 6), 5) == expected(operation, 4, 6),
               std::string(name(operation)) + " sliced large-row pairs differ from the oracle");
    }
}

// Rows of more than 32 superblocks, so that the item plan of a pair
// descends hyperblocks. Each comb holder is alone in its index, so its
// hyperblocks start at its first vertex. Its ring starts at the top of its
// last column, so the long bottom edge closes it: a comb of 20000 columns
// has 40003 vertices, and its first hyperblock (vertices 0-32767, and 32768
// that its last block also holds) is exactly the tops of columns
// 3616-19999; the second holds the rest and the bottom edge. The holders (the comb, a rectangle with a comb-shaped hole, and
// dented combs) pair with small rows at many places and widths, whose
// windows hold a hyperblock or superblock whole, cut through one, or meet a
// few blocks. A dent (a column of height 1) under a held row is the only
// thing that uncovers it, and only the holder's block at the dent sees it,
// so dents in the first and last block of a hyperblock show a block item
// that a whole-node count loses or misplaces. Both argument orders, against
// the oracle.
void hierarchy_windows() {
    constexpr int kTeeth = 20000;
    const auto heights = alternating(kTeeth);
    Ring hole = columns(0, 0, heights);
    std::reverse(hole.begin(), hole.end());
    auto dented = heights, last_dent = heights, first_dent = heights;
    for (const int x : {0, 2, 20, 700, 3616, 9030, 16390, 19999}) dented[x] = 1;
    last_dent[3616] = 1;   // vertices 32766 and 32767
    first_dent[19998] = 1;  // vertices 2 and 3 (the last column meets the right edge)
    // The comb's ring from the top of its last column: the bottom edge last.
    auto rotated = [](const std::vector<int>& tops) {
        const Ring ring = columns(0, 0, tops);
        Ring out(ring.begin() + 2, ring.end());
        out.insert(out.end(), ring.begin() + 1, ring.begin() + 3);
        return polygon(out);
    };
    const std::vector<Row> holders{rotated(heights),
                                   polygon(rectangle(-1, -1, kTeeth + 1, 5), {hole}),
                                   rotated(dented), rotated(last_dent), rotated(first_dent)};
    std::vector<Row> held;
    std::vector<std::pair<int, int>> places;  // (x, width)
    for (const int x : {0, 1, 777, 3616, 9000, 16383, 19990})
        for (const int width : {1, 3, 40, 1500}) places.emplace_back(x, std::min(width, kTeeth - x));
    places.emplace_back(3000, 17000);  // holds the first hyperblock whole
    places.emplace_back(0, 4000);      // cuts it
    std::map<std::tuple<int, int, int>, size_t> at;  // (x, width, shape) -> held row
    auto add = [&](int x, int w, int shape, Row row) {
        at[{x, w, shape}] = held.size();
        held.push_back(std::move(row));
    };
    for (const auto& [x, w] : places) {
        const std::vector<int> tops(heights.begin() + x, heights.begin() + x + w);
        Ring top;  // the comb's top over [x, x + w]
        for (int k = w - 1; k >= 0; --k) {
            top.emplace_back(x + k + 1, tops[k]);
            top.emplace_back(x + k, tops[k]);
        }
        add(x, w, 0, polygon(rectangle(x, 0, x + w, 2)));      // under the teeth
        add(x, w, 1, polygon(rectangle(x, 1, x + w, 3)));      // through them
        add(x, w, 2, polygon(columns(x, 0, tops)));            // the comb's own columns
        add(x, w, 3, polygon(rectangle(x, 3, x + w, 4)));      // over them
        if (w <= 40) add(x, w, 4, linestring(top));            // along the top
    }
    held.push_back(multipolygon({rectangle(0, 0, 1, 2), rectangle(kTeeth - 1, 0, kTeeth, 2)}));
    std::vector<std::unique_ptr<Locator>> held_locators;
    for (const auto& row : held)
        held_locators.push_back(areal(row) ? std::make_unique<Locator>(row) : nullptr);
    for (size_t h = 0; h < holders.size(); ++h) {
        const Locator locator(holders[h]);
        std::vector<bool> covers(held.size()), contains(held.size());
        for (size_t j = 0; j < held.size(); ++j) {
            covers[j] = oracle(holders[h], &locator, held[j], held_locators[j].get(), false);
            // An areal row covered by an areal row is contained by it.
            contains[j] = areal(held[j])
                              ? covers[j]
                              : oracle(holders[h], &locator, held[j], nullptr, true);
        }
        auto row = [&](int x, int w, int shape) { return at.at({x, w, shape}); };
        if (h == 0)
            expect(contains[row(0, 1, 0)] && !covers[row(0, 1, 1)] && covers[row(0, 1, 2)] &&
                       covers[row(0, 1, 4)] && !contains[row(0, 1, 4)],
                   "hierarchy-window oracle disagrees with the hand-checked answers");
        if (h == 3)  // the dent at column 3616
            expect(covers[row(0, 1500, 0)] && !covers[row(3616, 1, 0)] &&
                       !covers[row(3000, 17000, 2)] && covers[row(16383, 1, 0)],
                   "dented hierarchy-window oracle disagrees with the hand-checked answers");
        Pairing pairing({holders[h]}, held, 91 + 2 * h);
        for (const auto operation :
             {CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY}) {
            const bool strict = operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_WITHIN;
            const bool holder_left = operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_COVERS;
            PairBag expected;
            for (size_t j = 0; j < held.size(); ++j)
                if (strict ? contains[j] : covers[j])
                    holder_left ? expected.emplace(0, j) : expected.emplace(j, 0);
            const uint64_t left_count = holder_left ? 1 : held.size();
            expect(pairing.run(pairing.request(operation, 0, left_count, !holder_left), 64,
                               !holder_left) == expected,
                   std::string(name(operation)) + " hierarchy-window pairs of holder " +
                       std::to_string(h) + " differ from the oracle");
        }
    }
}

// Rings of more than 4096 vertices, whose lowest vertex the cursor finds
// across several blocks: a comb over unit columns whose bottom edge stops at
// every integer x, so that thousands of vertices share the lowest y, and
// whose lowest leftmost vertex (0, 0) repeats at two consecutive indices.
// The holder's index puts a far rectangle first, so that the ring starts
// past a 4096-vertex boundary; the repeats are its vertices 4095 and 4096 of
// the index, on either side of the next one. The ring runs both ways, starts
// at (0, 0) itself (its closing vertex repeats it at the other end), and is
// the hole of a rectangle both ways. Held rows lie under, through, on and
// over the teeth and below the bottom edge, at places along it; both
// argument orders, against the oracle.
void lowest_vertex_ties() {
    constexpr int kTeeth = 3000;
    const auto heights = alternating(kTeeth);
    // The comb's vertices once each, counterclockwise from (0, 0).
    Ring cycle;
    for (int x = 0; x <= kTeeth; ++x) cycle.emplace_back(x, 0);
    for (int k = kTeeth - 1; k >= 0; --k) {
        cycle.emplace_back(k + 1, heights[k]);
        cycle.emplace_back(k, heights[k]);
    }
    const Ring far = rectangle(-100, 100, -99, 101);
    // The ring from cycle[start], with (0, 0) twice at ring index `at`.
    auto ring_from = [&](size_t start, bool repeat) {
        Ring ring(cycle.begin() + start, cycle.end());
        ring.insert(ring.end(), cycle.begin(), cycle.begin() + start);
        if (repeat) {
            const auto origin = std::find(ring.begin(), ring.end(), Point{0, 0});
            ring.insert(origin, Point{0, 0});
        }
        ring.push_back(ring.front());
        return ring;
    };
    const size_t at = 4095 - far.size();  // (0, 0) at index vertex 4095
    const Ring rotated = ring_from(cycle.size() - at, true);
    expect(rotated[at] == Point(0, 0) && rotated[at + 1] == Point(0, 0) &&
               rotated[at - 1] != Point(0, 0) && rotated.size() > 4096,
           "lowest-vertex tie fixture does not straddle the boundary");
    Ring clockwise = rotated;
    std::reverse(clockwise.begin(), clockwise.end());
    const Ring from_origin = ring_from(0, false);
    const std::vector<Row> holders{
        polygon(rotated), polygon(clockwise), polygon(from_origin),
        polygon(rectangle(-1, -1, kTeeth + 1, 5), {clockwise}),
        polygon(rectangle(-1, -1, kTeeth + 1, 5), {rotated})};
    std::vector<Row> held;
    for (const int x : {0, 1, 682, 683, 2000, kTeeth - 3})
        for (const int w : {1, 3}) {
            held.push_back(polygon(rectangle(x, 0, x + w, 2)));    // under the teeth
            held.push_back(polygon(rectangle(x, 1, x + w, 3)));    // through them
            held.push_back(polygon(columns(x, 0, std::vector<int>(
                                                     heights.begin() + x,
                                                     heights.begin() + x + w))));  // on them
            held.push_back(polygon(rectangle(x, 3, x + w, 4)));    // over them
            held.push_back(polygon(rectangle(x, -1, x + w, 0)));   // below the bottom edge
            held.push_back(linestring({{double(x), 0}, {double(x + w), 0}}));  // along it
        }
    std::vector<std::unique_ptr<Locator>> held_locators;
    for (const auto& row : held)
        held_locators.push_back(areal(row) ? std::make_unique<Locator>(row) : nullptr);
    for (size_t h = 0; h < holders.size(); ++h) {
        const Locator locator(holders[h]);
        std::vector<bool> covers(held.size()), contains(held.size());
        for (size_t j = 0; j < held.size(); ++j) {
            covers[j] = oracle(holders[h], &locator, held[j], held_locators[j].get(), false);
            contains[j] = areal(held[j])
                              ? covers[j]
                              : oracle(holders[h], &locator, held[j], nullptr, true);
        }
        const bool comb = h < 3;
        expect(covers[0] == comb && !covers[1] && covers[2] == comb && covers[3] == !comb &&
                   covers[4] == !comb && covers[5] && !contains[5],
               "lowest-vertex tie oracle disagrees with the hand-checked answers");
        Pairing pairing({polygon(far), holders[h]}, held, 101 + 2 * h);
        for (const auto operation :
             {CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY}) {
            const bool strict = operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_WITHIN;
            const bool holder_left = operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_COVERS;
            PairBag expected;
            for (size_t j = 0; j < held.size(); ++j)
                if (strict ? contains[j] : covers[j])
                    holder_left ? expected.emplace(1, j) : expected.emplace(j, 1);
            const auto request = holder_left ? pairing.request(operation, 1, 1)
                                             : pairing.request(operation, 0, held.size(), true);
            expect(pairing.run(request, 64, !holder_left) == expected,
                   std::string(name(operation)) + " lowest-vertex tie pairs of holder " +
                       std::to_string(h) + " differ from the oracle");
        }
    }
}

}  // namespace

int main() {
    try {
        large_rows();
        hierarchy_windows();
        lowest_vertex_ties();
        std::cout << "prepared Region containment pair cursor large-row contracts pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
