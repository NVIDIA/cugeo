// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "generated_rows.hpp"
#include "region_union_harness.hpp"
#include "snap_order.hpp"
#include "src/device/region_overlay.h"
#include "src/device/region_union_noder.cuh"
#include "tests/support/cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <cstdlib>
#include <array>
#include <numeric>
#include <optional>
#include <algorithm>
#include <future>
#include <tuple>

namespace {

using namespace union_harness;
using namespace generated_rows;

ru::DepthStats totals{};
int compared = 0;

bool same_outcome(const Outcome& a, const Outcome& b, std::string& why) {
    if (a.result.failure != b.result.failure || a.result.failed_row != b.result.failed_row) {
        why = "failure " + std::to_string(a.result.failure) + "@" +
              std::to_string(a.result.failed_row) + " vs " + std::to_string(b.result.failure) +
              "@" + std::to_string(b.result.failed_row);
        return false;
    }
    if (a.direction != b.direction || a.depths != b.depths || a.edge_rows != b.edge_rows) {
        why = "observed edges differ";
        return false;
    }
    if (a.result.failure != ru::kNone) return true;
    const auto& x = a.result.totals;
    const auto& y = b.result.totals;
    if (x.parts != y.parts || x.rings != y.rings || x.vertices != y.vertices) {
        why = "totals differ";
        return false;
    }
    if (a.result.family_mask != b.result.family_mask) {
        why = "family mask differs";
        return false;
    }
    if (a.rows.size() != b.rows.size()) {
        why = "row count differs";
        return false;
    }
    for (size_t row = 0; row < a.rows.size(); ++row) {
        const auto& left = a.rows[row];
        const auto& right = b.rows[row];
        if (left.first != right.first || left.second.size() != right.second.size()) {
            why = "row state or polygon count differs";
            return false;
        }
        for (size_t part = 0; part < left.second.size(); ++part) {
            const auto& lp = left.second[part];
            const auto& rp = right.second[part];
            if (lp.size() != rp.size()) {
                why = "ring count differs";
                return false;
            }
            for (size_t ring = 0; ring < lp.size(); ++ring) {
                if (lp[ring].size() != rp[ring].size()) {
                    why = "vertex count differs";
                    return false;
                }
                for (size_t vertex = 0; vertex < lp[ring].size(); ++vertex) {
                    const auto& x = lp[ring][vertex];
                    const auto& y = rp[ring][vertex];
                    if (std::memcmp(&x.x, &y.x, sizeof(double)) != 0 ||
                        std::memcmp(&x.y, &y.y, sizeof(double)) != 0) {
                        why = "coordinate bits differ";
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

void comparison_negative_controls() {
    Outcome original;
    Ring ring{{-0.0, 0.0}, {1.0, 2.0}, {3.0, 4.0}};
    const uint64_t nan_bits = 0x7ff8000000000001ull;
    std::memcpy(&ring[0].y, &nan_bits, sizeof(double));
    original.rows.emplace_back(1, std::vector<Polygon>{Polygon{ring}});
    std::string why;
    expect(same_outcome(original, original, why), "comparator rejected identical NaN/signed-zero bits");
    auto reject = [&](const Outcome& changed) {
        expect(!same_outcome(original, changed, why), "comparator accepted a deliberate output violation");
    };
    auto changed = original;
    changed.rows[0].second[0][0][0].x = 0.0;
    reject(changed);
    changed = original;
    const uint64_t other_nan = nan_bits + 1;
    std::memcpy(&changed.rows[0].second[0][0][0].y, &other_nan, sizeof(double));
    reject(changed);
    changed = original;
    changed.rows[0].second[0][0][1].x = std::nextafter(1.0, INFINITY);
    reject(changed);
    changed = original;
    changed.rows[0].first ^= 1u;
    reject(changed);
    changed = original;
    changed.rows[0].second[0][0].pop_back();
    reject(changed);
    changed = original;
    changed.rows[0].second[0].push_back(ring);
    reject(changed);
    changed = original;
    changed.rows[0].second.push_back(Polygon{ring});
    reject(changed);
    changed = original;
    changed.rows.clear();
    reject(changed);
}

// Runs `make` under every strategy, each row and run by its strategy
// whatever its size, and under the default options (small rows by block
// rays, small runs noded by blocks); returns the number of settings that
// differ from the first.
int agree(const std::string& name, const std::function<Outcome(const ru::Options&)>& make) {
    ru::Options options;
    options.ray_row_points = 0;
    options.block_noding_points = 0;
    const Outcome base = make(options);
    const auto& d = base.result.depth;
    totals.propagated += d.propagated;
    totals.rays += d.rays;
    totals.improper += d.improper;
    totals.block_rows += d.block_rows;
    ++compared;
    int failures = 0;
    ru::Options others[] = {
        {ru::DepthStrategy::kTreeRays, ru::NodingStrategy::kTree},
        {ru::DepthStrategy::kTreeRays, ru::NodingStrategy::kTree},
        {ru::DepthStrategy::kBlockRays, ru::NodingStrategy::kTree},
        {ru::DepthStrategy::kPropagate, ru::NodingStrategy::kBlocks},
        {ru::DepthStrategy::kBlockRays, ru::NodingStrategy::kBlocks},
        // many sector chunks and candidate pair chunks, seed rays by two
        // warps
        {ru::DepthStrategy::kPropagate, ru::NodingStrategy::kTree, 7, 1000},
        {},
        // rows up to 40 points by block rays, the others propagating, all
        // noding through trees
        {},
    };
    const size_t settings = sizeof(others) / sizeof(others[0]);
    for (size_t i = 0; i + 2 < settings; ++i)
        others[i].ray_row_points = others[i].block_noding_points = 0;
    others[0].ray_warps = 1;
    others[1].ray_warps = 8;
    others[5].ray_warps = 2;
    others[settings - 1].ray_row_points = 40;
    others[settings - 1].block_noding_points = 0;
    for (const auto& other : others) {
        std::string why;
        if (!same_outcome(base, make(other), why)) {
            std::cerr << name << ": depth strategy " << int(other.depth) << ", noding strategy "
                      << int(other.noding) << ", sector chunks of " << other.sector_chunk_runs
                      << " runs, pair chunks of " << other.chunk_pairs << ", "
                      << other.ray_warps << " warps per ray (0: chosen)"
                      << ", block rays up to " << other.ray_row_points
                      << " points per row, block noding up to " << other.block_noding_points
                      << " points differ: " << why << "\n";
            ++failures;
        }
    }
    return failures;
}

int buffer_agrees(const std::string& name, const std::vector<Geometry>& rows, double distance) {
    HostColumn host;
    for (const auto& g : rows) host.add(g);
    DeviceColumn column(host);
    const buffer::Params params{distance, 8};
    return agree(name, [&](const ru::Options& o) { return buffer_of(column, params, o); });
}

// The cases `part`, `part + parts`, ...
int midpoint_strategies(size_t part = 0, size_t parts = 1) {
    const Polygon square{{{0, 0}, {0, 16}, {16, 16}, {16, 0}, {0, 0}}};
    const Polygon adjacent{{{16, 0}, {16, 16}, {32, 16}, {32, 0}, {16, 0}}};
    const Polygon diamond{{{0, 8}, {8, 16}, {16, 8}, {8, 0}, {0, 8}}};
    const Polygon triangle{{{0, 0}, {16, 16}, {16, 0}, {0, 0}}};
    const Polygon displaced{{{0, 32}, {16, 48}, {16, 32}, {0, 32}}};
    // Segments 0 and 2 meet across the zero-length segment 1; the closing
    // and first segments of `wrapped` meet at its start mid-edge.
    const Polygon repeated{{{0, 0}, {0, 16}, {0, 16}, {16, 16}, {16, 0}, {0, 0}}};
    const Polygon wrapped{{{24, 0}, {16, 0}, {16, 16}, {32, 16}, {32, 0}, {24, 0}}};
    struct Case {
        const char* name;
        std::vector<Polygon> polygons;
        double area;
    };
    const std::vector<Case> cases{
        {"horizontal and vertical copies", {square, square}, 256},
        {"reversed shared vertical edge", {square, adjacent}, 512},
        {"sloping copies", {diamond, diamond}, 128},
        {"ray-separated boxes", {triangle, displaced}, 256},
        {"repeated vertex and wrapped ring start", {repeated, wrapped, diamond}, 512},
    };
    if (part >= parts || part >= cases.size()) {
        std::cerr << "midpoint strategies part " << part << "/" << parts << " selects no case\n";
        return 1;
    }
    int failures = 0;
    for (size_t i = part; i < cases.size(); i += parts) {
        const auto& c = cases[i];
        ru::Options tree;
        tree.depth = ru::DepthStrategy::kTreeRays;
        tree.ray_row_points = tree.block_noding_points = 0;
        const Outcome reached = polygons_under(c.polygons, {}, at_least(1), tree, true);
        expect(reached.result.failure == ru::kNone && reached.result.depth.rays > 0,
               "midpoint strategy case did not reach successful certified tree rays");
        expect(!reached.direction.empty() && !reached.depths.empty() && reached.rows.size() == 1,
               "midpoint strategy case observed no edges or output rows");
        expect(exact_area::of(reached.rows[0].second) == c.area,
               "midpoint strategy case differs from analytic union area");
        failures += agree(c.name, [&](const ru::Options& options) {
            return polygons_under(c.polygons, {}, at_least(1), options, true);
        });
    }
    return failures;
}

int fixtures() {
    int failures = 0;
    const std::string root = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/";
    for (const auto& c : read_tsv(root + "region-union-oracle.tsv")) {
        const auto input = parse_wkb_hex(c.at("input_wkb"));
        failures += agree(c.at("name"), [&](const ru::Options& o) {
            return union_of_polygons(input.parts, {}, 1, o);
        });
    }
    for (const auto& c : read_tsv(root + "region-overlay-oracle.tsv")) {
        std::vector<Polygon> pair = polygons_of(parse_wkb_hex(c.at("a_wkb")));
        const size_t first = pair.size();
        for (const auto& p : polygons_of(parse_wkb_hex(c.at("b_wkb")))) pair.push_back(p);
        std::vector<int8_t> plus(pair.size(), 1), minus(pair.size(), 1);
        for (size_t k = first; k < pair.size(); ++k) minus[k] = -1;
        failures += agree(c.at("name") + " (intersection)", [&](const ru::Options& o) {
            return union_of_polygons(pair, plus, 2, o);
        });
        failures += agree(c.at("name") + " (difference)", [&](const ru::Options& o) {
            return union_of_polygons(pair, minus, 1, o);
        });
    }
    std::vector<Geometry> column;
    for (const char* file : {"buffer-oracle.tsv", "buffer-snap-oracle.tsv"}) {
        for (const auto& c : read_tsv(root + file)) {
            const auto g = parse_wkb_hex(c.at("input_wkb"));
            column.push_back(g);
            const int quad = c.count("quad_segs") ? std::stoi(c.at("quad_segs")) : 8;
            HostColumn host;
            host.add(g);
            DeviceColumn one(host);
            const buffer::Params params{std::stod(c.at("distance")), quad};
            failures += agree(c.at("name"),
                              [&](const ru::Options& o) { return buffer_of(one, params, o); });
        }
    }
    failures += buffer_agrees("oracle inputs as one column at 0.5", column, 0.5);
    failures += buffer_agrees("oracle inputs as one column at -0.3", column, -0.3);
    return failures;
}

// zigzag 400, some of whose rays open at least 256 nodes of the row's
// segment tree, so that eight warps split those walks: some of the 8-warp
// setting's tree rays and the default's single seed ray, which gets eight
// warps on every device. `sanitizer`: only the default and two warps per
// seed ray, both splitting the walk, must agree.
int split_rays(bool sanitizer) {
    if (!sanitizer) return buffer_agrees("zigzag 400", {zigzag(400, 400)}, 0.05);
    HostColumn host;
    host.add(zigzag(400, 400));
    DeviceColumn column(host);
    const buffer::Params params{0.05, 8};
    ru::Options eight;
    eight.ray_row_points = eight.block_noding_points = 0;
    ru::Options two = eight;
    two.ray_warps = 2;
    std::string why;
    if (!same_outcome(buffer_of(column, params, eight), buffer_of(column, params, two), why)) {
        std::cerr << "zigzag 400: two warps per seed ray differ from the default: " << why << "\n";
        return 1;
    }
    std::printf("zigzag 400: two warps per seed ray and the default agree\n");
    return 0;
}

int generated() {
    int failures = 0;
    for (const int n : {300, 2000})
        failures += buffer_agrees("star " + std::to_string(n), {star(n, n)}, 0.1);
    for (const int n : {60, 150})
        failures += buffer_agrees("zigzag " + std::to_string(n), {zigzag(n, n)}, 0.05);
    failures += split_rays(false);
    failures += buffer_agrees("random walks", {walk(400, 1), walk(400, 2), walk(1500, 3)}, 0.3);
    // Overlapping random triangles in one row: union, and a two-set
    // intersection.
    Random random{7};
    std::vector<Polygon> triangles;
    for (int i = 0; i < 300; ++i) {
        const double x = random.next(), y = random.next();
        Ring ring{{x, y}, {x + random.range(0.01, 0.2), y + random.range(-0.05, 0.05)},
                  {x + random.range(-0.05, 0.05), y + random.range(0.01, 0.2)}};
        ring.push_back(ring.front());
        triangles.push_back({ring});
    }
    failures += agree("random triangles", [&](const ru::Options& o) {
        return union_of_polygons(triangles, {}, 1, o);
    });
    failures += agree("random triangles, depth 2", [&](const ru::Options& o) {
        return union_of_polygons(triangles, {}, 2, o);
    });
    // Thin triangles whose apexes nearly coincide: crossings close to many
    // other edges, where floating-point noding can leave improper contacts.
    for (const uint64_t seed : {11u, 12u, 13u, 14u}) {
        Random fan{seed};
        std::vector<Polygon> blades;
        for (int i = 0; i < 64; ++i) {
            const double t = fan.range(0.0, 2.0 * M_PI), u = t + fan.range(0.001, 0.05);
            const P apex{fan.range(-1e-12, 1e-12), fan.range(-1e-12, 1e-12)};
            Ring ring{{apex.x, apex.y}, {std::cos(t), std::sin(t)}, {std::cos(u), std::sin(u)}};
            ring.push_back(ring.front());
            blades.push_back({ring});
        }
        failures += agree("fan " + std::to_string(seed), [&](const ru::Options& o) {
            return union_of_polygons(blades, {}, 1, o);
        });
    }
    // Overlapping blades sharing one apex exactly, half of them written with
    // -0.0: a node of a hundred edge ends, zero of either sign one node.
    {
        Random pin{15};
        std::vector<Polygon> blades;
        for (int i = 0; i < 60; ++i) {
            const double t = pin.range(0.0, 2.0 * M_PI), u = t + pin.range(0.05, 0.6);
            const double zero = i % 2 ? -0.0 : 0.0;
            Ring ring{{zero, zero}, {std::cos(t), std::sin(t)}, {std::cos(u), std::sin(u)}};
            ring.push_back(ring.front());
            blades.push_back({ring});
        }
        failures += agree("shared apex", [&](const ru::Options& o) {
            return union_of_polygons(blades, {}, 1, o);
        });
        failures += agree("shared apex, depth 3", [&](const ru::Options& o) {
            return union_of_polygons(blades, {}, 3, o);
        });
    }
    // Many rows of very different sizes in one column.
    std::vector<Geometry> mixed;
    for (int i = 0; i < 200; ++i)
        mixed.push_back(i % 50 == 7 ? star(1200, i) : star(8 + i % 13, i));
    failures += buffer_agrees("mixed sizes", mixed, 0.4);
    // Shapes far from the origin in every quadrant, where single precision
    // cannot tell a row's vertices apart.
    for (const P o : {P{1e7, 1e7}, P{-1e7, -1e7}, P{1e7, -1e7}, P{-1e9, 1e9}}) {
        const std::string at = " at (" + std::to_string(o.x) + ", " + std::to_string(o.y) + ")";
        auto moved = [&](std::vector<Ring> rings) {
            for (auto& ring : rings)
                for (auto& p : ring) p = {p.x + o.x, p.y + o.y};
            return rings;
        };
        std::vector<Geometry> rows{star(300, 300), zigzag(60, 60), star(40, 1)};
        for (auto& g : rows)
            for (auto& part : g.parts) part = moved(part);
        failures += buffer_agrees("stars and a zigzag" + at, rows, 0.1);
        std::vector<Polygon> far;
        for (const auto& t : triangles) far.push_back(moved(t));
        failures += agree("random triangles" + at, [&](const ru::Options& opt) {
            return union_of_polygons(far, {}, 1, opt);
        });
    }
    return failures;
}

namespace ov = cugeo_geometry_cuda::overlay;

// Two operands overlaid under the overlay's rule for `operation`, the probed
// edges observed. Returns the default run's failure through `failure`.
int overlay_agrees(const std::string& name, const std::vector<Polygon>& left,
                   const std::vector<Polygon>& right, uint32_t operation,
                   uint32_t* failure = nullptr) {
    std::vector<Polygon> both = left;
    both.insert(both.end(), right.begin(), right.end());
    std::vector<int8_t> weights(both.size(), ov::kLeftWeight);
    for (size_t k = left.size(); k < both.size(); ++k) weights[k] = ov::kRightWeight;
    const ru::Rule rule = ov::rule_of(operation);
    if (failure) *failure = polygons_under(both, weights, rule, {}, true).result.failure;
    return agree(name + " (operation " + std::to_string(operation) + ")", [&](const ru::Options& o) {
        return polygons_under(both, weights, rule, o, true);
    });
}

uint32_t operation_of(const std::string& name) {
    if (name == "intersection") return ov::kIntersection;
    if (name == "difference") return ov::kDifference;
    if (name == "union") return ov::kUnion;
    if (name == "symdifference") return ov::kSymDifference;
    return 0;
}

int overlays() {
    int failures = 0;
    const std::string root = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/";
    for (const auto& c : read_tsv(root + "geometry-overlay-oracle.tsv")) {
        const uint32_t operation = operation_of(c.at("operation"));
        if (!operation || c.at("a_wkb").empty() || c.at("b_wkb").empty()) continue;
        std::vector<Polygon> a, b;
        try {
            a = polygons_of(parse_wkb_hex(c.at("a_wkb")));
            b = polygons_of(parse_wkb_hex(c.at("b_wkb")));
        } catch (const std::exception&) {
            continue;  // not WKB the fixture reader takes (a NULL operand)
        }
        if (a.empty() || b.empty()) continue;
        failures += overlay_agrees(c.at("name"), a, b, operation);
    }
    // Large operands: two noisy stars, offset.
    const auto left = star(3000, 21).parts;
    auto right = star(2500, 22).parts;
    for (auto& ring : right[0])
        for (auto& p : ring) p = {0.8 * p.x + 3.0, 0.8 * p.y - 1.0};
    for (const uint32_t op : {ov::kIntersection, ov::kDifference, ov::kUnion, ov::kSymDifference})
        failures += overlay_agrees("large stars", left, right, op);
    {
        auto far = [](std::vector<Polygon> polygons) {
            for (auto& polygon : polygons)
                for (auto& ring : polygon)
                    for (auto& p : ring) p = {p.x - 1e7, p.y + 1e7};
            return polygons;
        };
        for (const uint32_t op : {ov::kIntersection, ov::kSymDifference})
            failures += overlay_agrees("large stars at (-1e7, 1e7)", far(left), far(right), op);
    }
    // Operands whose own polygons overlap: invalid operand depths (2, 8),
    // which the default run must report as kInvalidOperand.
    Random random{31};
    std::vector<Polygon> triangles;
    for (int i = 0; i < 200; ++i) {
        const double x = random.next(), y = random.next();
        Ring ring{{x, y}, {x + random.range(0.01, 0.2), y + random.range(-0.05, 0.05)},
                  {x + random.range(-0.05, 0.05), y + random.range(0.01, 0.2)}};
        ring.push_back(ring.front());
        triangles.push_back({ring});
    }
    const std::vector<Polygon> first(triangles.begin(), triangles.begin() + 100);
    const std::vector<Polygon> second(triangles.begin() + 100, triangles.end());
    uint32_t failure = ru::kNone;
    failures += overlay_agrees("overlapping operand rings", first, second, ov::kUnion, &failure);
    if (failure != ru::kInvalidOperand) {
        std::cerr << "overlapping operand rings: failure " << failure
                  << ", expected kInvalidOperand\n";
        ++failures;
    }
    return failures;
}

// Rows that cannot propagate beside rows that can: an open curve in a union
// row, and buffers whose coordinates leave the exact predicates' safe range.
int fallbacks() {
    int failures = 0;
    {
        // Row 0: a closed triangle; row 1: a closed square and an open
        // polyline crossing it.
        const std::vector<double> xy{0, 0, 0, 1, 1, 0, 0, 0,                       // row 0
                                     0, 0, 0, 2, 2, 2, 2, 0, 0, 0, -1, 1, 3, 1.5};  // row 1
        const std::vector<uint64_t> curves{0, 4, 9, 11};
        const std::vector<uint64_t> rows{0, 1, 3};
        DeviceArray<double> d_xy(xy);
        DeviceArray<uint64_t> d_curves(curves), d_rows(rows);
        failures += agree("open curve", [&](const ru::Options& o) {
            return union_of(d_xy.data, xy.size() / 2, d_curves.data, 3, d_rows.data, 2, nullptr,
                            nullptr, 1, o);
        });
    }
    std::vector<Geometry> rows{star(40, 1), star(40, 2), zigzag(30, 3)};
    for (auto& p : rows[1].parts[0][0]) p = {p.x * 0x1p-1000, p.y * 0x1p-1000};
    for (auto& p : rows[2].parts[0][0]) p = {p.x * 0x1p400, p.y * 0x1p400};
    HostColumn host;
    for (const auto& g : rows) host.add(g);
    DeviceColumn column(host);
    for (const double distance : {0.3 * 0x1p-1000, 0.05, 0.05 * 0x1p400}) {
        const buffer::Params params{distance, 8};
        failures += agree("out of range at " + std::to_string(distance),
                          [&](const ru::Options& o) { return buffer_of(column, params, o); });
    }
    // NaN and infinite coordinates, each row alone and all in one column.
    const auto odd = non_finite_rows();
    for (const double distance : {0.05, 0.3, -0.1}) {
        for (size_t i = 0; i < odd.size(); ++i)
            failures += buffer_agrees("non-finite row " + std::to_string(i) + " at " +
                                          std::to_string(distance),
                                      {odd[i]}, distance);
        failures += buffer_agrees("non-finite rows at " + std::to_string(distance), odd, distance);
    }
    return failures;
}

template <class T>
std::vector<T> noder_read(const T* device, uint64_t count, ru::Workspace& ws) {
    std::vector<T> host(count);
    if (count) ws.download(host.data(), device, count * sizeof(T));
    return host;
}

struct NoderCase {
    std::string name;
    std::vector<Ring> curves;
    double parameter;
    std::vector<std::pair<uint64_t, Ring>> edges;
    bool numeric_failure = false;
    bool exact_bits = false;
};

// Independent model of the tolerance noder's event set (contracts/
// region-union.md, "Tolerance noder"): representatives
// brute force in snap order (vertices, then the crossings no vertex
// representative is within t of), then the nodes as sets (the one common
// point of every segment pair that has one, every vertex of a curve with a
// segment strictly near every segment, curve endpoints), sorted along each
// curve and split. Nothing depends on the
// order in which pairs are visited. Snap distances are compared as the
// contract states (squares of differences scaled by 2^-ilogb(t)); the
// inputs are small dyadic coordinates, where those and the orientations
// are exact, and so is a crossing of a horizontal and a vertical segment.
// A case that leaves the model's domain stops the test: a crossing of a
// slanted segment that no vertex representative is clearly nearest to, or
// a vertex collapse the split would add nodes for.
namespace tolerance_model {

double scaled_distance2(P p, P q, double t) {
    const int k = t > 0 ? -std::ilogb(t) : 0;
    const double sx = std::ldexp(std::fabs(p.x - q.x), k), sy = std::ldexp(std::fabs(p.y - q.y), k);
    return sx * sx + sy * sy;
}

bool within(P p, P q, double t) {
    if (!(std::fabs(p.x - q.x) <= t && std::fabs(p.y - q.y) <= t)) return false;
    const double ts = t > 0 ? std::ldexp(t, -std::ilogb(t)) : 0.0;
    return scaled_distance2(p, q, t) <= ts * ts;
}

// The greedy maximal set of `points` pairwise not within t, in snap order,
// skipping the points within t of a member of `cover`.
std::vector<P> greedy(std::vector<P> points, const std::vector<P>& cover, double t) {
    std::sort(points.begin(), points.end(),
              [](P a, P b) { return snap_order::priority(a) < snap_order::priority(b); });
    std::vector<P> chosen;
    for (P p : points) {
        auto near = [&](P q) { return within(p, q, t); };
        if (std::none_of(cover.begin(), cover.end(), near) &&
            std::none_of(chosen.begin(), chosen.end(), near))
            chosen.push_back(p);
    }
    return chosen;
}

// The nearest of `reps` within t of p; equal distances: lower x, then lower y.
P nearest(P p, const std::vector<P>& reps, double t) {
    std::optional<P> best;
    double best_d = 0;
    for (P q : reps) {
        if (!within(p, q, t)) continue;
        const double d = scaled_distance2(p, q, t);
        if (!best || d < best_d || (d == best_d && std::tie(q.x, q.y) < std::tie(best->x, best->y))) {
            best = q;
            best_d = d;
        }
    }
    expect(best.has_value(), "tolerance model: a point without a representative");
    return *best;
}

double distance(P a, P b) { return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)); }

// The distance from p to the closed segment [a, b] (the contract's
// planar::point_to_segment).
double point_to_segment(P p, P a, P b) {
    const double dx = b.x - a.x, dy = b.y - a.y, px = p.x - a.x, py = p.y - a.y;
    const double along = px * dx + py * dy, length2 = dx * dx + dy * dy;
    if (along <= 0) return distance(p, a);
    if (along >= length2) return distance(p, b);
    return std::fabs(px * dy - py * dx) / std::sqrt(length2);
}

// a + b rounded toward +inf (up) or -inf, from the round-to-nearest sum
// and its exact error (TwoSum); a finite sum that overflows rounds to the
// largest finite value away from its sign.
double directed_sum(double a, double b, bool up) {
    const double s = a + b;
    if (std::isinf(s) && std::isfinite(a) && std::isfinite(b))
        return (s > 0) == up ? s : std::copysign(DBL_MAX, s);
    const double bb = s - a, e = (a - (s - bb)) + (b - bb);
    return (up ? e > 0 : e < 0) ? std::nextafter(s, up ? INFINITY : -INFINITY) : s;
}

// The contract's box test: on each axis, p's interval grown by t with
// outward rounding meets the segment's, and p lies in the segment's
// interval grown by t with outward rounding.
bool near_box(P p, P a, P b, double t) {
    auto axis = [&](double v, double e0, double e1) {
        const double lo = std::fmin(e0, e1), hi = std::fmax(e0, e1);
        return directed_sum(v, -t, false) <= hi && directed_sum(v, t, true) >= lo &&
               directed_sum(lo, -t, false) <= v && directed_sum(hi, t, true) >= v;
    };
    return axis(p.x, a.x, b.x) && axis(p.y, a.y, b.y);
}

bool strictly_near(P p, P a, P b, double t) {
    return near_box(p, a, b, t) && point_to_segment(p, a, b) < t && distance(p, a) >= t &&
           distance(p, b) >= t;
}

struct Segment {
    size_t curve, i;
    P a, b;
};

struct Common {
    std::vector<P> points;
    bool proper = false;
    bool exact = true;  // a proper crossing's point is exact
};

// The sign of (b - a) x (q - a), exact for the model's small dyadic inputs.
int turn(P a, P b, P q) {
    const long double v = (long double)(b.x - a.x) * (q.y - a.y) - (long double)(b.y - a.y) * (q.x - a.x);
    return (v > 0) - (v < 0);
}

bool in_closed_box(P a, P b, P q) {
    return std::min(a.x, b.x) <= q.x && q.x <= std::max(a.x, b.x) &&
           std::min(a.y, b.y) <= q.y && q.y <= std::max(a.y, b.y);
}

// The common points of two segments: the collinear overlap's ends, an end
// on the other segment, or a proper crossing (exact when both segments are
// axis-parallel, otherwise rounded).
Common common(const Segment& s, const Segment& u) {
    Common out;
    if (!(std::max(s.a.x, s.b.x) >= std::min(u.a.x, u.b.x) && std::max(u.a.x, u.b.x) >= std::min(s.a.x, s.b.x) &&
          std::max(s.a.y, s.b.y) >= std::min(u.a.y, u.b.y) && std::max(u.a.y, u.b.y) >= std::min(s.a.y, s.b.y)))
        return out;
    const int o1 = turn(s.a, s.b, u.a), o2 = turn(s.a, s.b, u.b);
    const int o3 = turn(u.a, u.b, s.a), o4 = turn(u.a, u.b, s.b);
    if (o1 * o2 > 0 || o3 * o4 > 0) return out;
    if (!o1 && !o2 && !o3 && !o4) {
        for (P p : {u.a, u.b, s.a, s.b}) {
            const bool on = in_closed_box(s.a, s.b, p) && in_closed_box(u.a, u.b, p);
            if (on && std::none_of(out.points.begin(), out.points.end(), [&](P q) { return q == p; }))
                out.points.push_back(p);
        }
        return out;
    }
    if (!o1 || !o2 || !o3 || !o4) {
        out.points.push_back(!o3 ? s.a : !o4 ? s.b : !o1 ? u.a : u.b);
        return out;
    }
    out.proper = true;
    const bool sh = s.a.y == s.b.y, sv = s.a.x == s.b.x, uh = u.a.y == u.b.y, uv = u.a.x == u.b.x;
    if ((sh && uv) || (sv && uh)) {
        out.points.push_back(sh ? P{u.a.x, s.a.y} : P{s.a.x, u.a.y});
        return out;
    }
    const long double dx = s.b.x - s.a.x, dy = s.b.y - s.a.y, ex = u.b.x - u.a.x, ey = u.b.y - u.a.y;
    const long double r = ((long double)(u.a.x - s.a.x) * ey - (long double)(u.a.y - s.a.y) * ex) / (dx * ey - dy * ex);
    out.points.push_back({double(s.a.x + r * dx), double(s.a.y + r * dy)});
    out.exact = false;
    return out;
}

// The representative of a rounded crossing, which a vertex representative
// is within t of (so it is no representative itself): the nearest of
// `reps`, where the decisions hold for every point within 1e-6 t of it; the
// case leaves the model's domain otherwise.
P rounded_crossing(const std::string& name, P p, const std::vector<P>& vertex_reps,
                   const std::vector<P>& reps, double t) {
    expect(std::any_of(vertex_reps.begin(), vertex_reps.end(), [&](P q) { return distance(p, q) < t; }),
           name + ": a rounded crossing that no vertex representative is within t of");
    std::optional<P> best;
    double best_d = INFINITY, second = INFINITY;
    for (P q : reps) {
        const double d = distance(p, q);
        expect(std::fabs(d - t) > 1e-6 * t, name + ": a rounded crossing at distance t from a representative");
        if (d >= t) continue;
        if (d < best_d) { second = best_d; best_d = d; best = q; }
        else second = std::min(second, d);
    }
    expect(best.has_value() && second - best_d > 2e-6 * t,
           name + ": a rounded crossing without one clearly nearest vertex representative");
    return *best;
}

struct Node {
    size_t vertex;
    P p;
    bool interior;
    int octant;
};

int octant(double dx, double dy) {
    return int(dx < 0) | int(dy < 0) << 1 | int(std::fabs(dy) > std::fabs(dx)) << 2;
}

// The order along a segment of octant `oct` (the dominant axis, then the
// other, each in the direction of travel).
bool along_less(int oct, P a, P b) {
    const bool y_major = oct & 4;
    const double a1 = y_major ? a.y : a.x, b1 = y_major ? b.y : b.x;
    const double a2 = y_major ? a.x : a.y, b2 = y_major ? b.x : b.y;
    const bool down1 = oct & (y_major ? 2 : 1), down2 = oct & (y_major ? 1 : 2);
    if (a1 != b1) return down1 ? a1 > b1 : a1 < b1;
    return down2 ? a2 > b2 : a2 < b2;
}

NoderCase run(std::string name, std::vector<Ring> curves, double t) {
    std::vector<P> vertices;
    for (const Ring& curve : curves) vertices.insert(vertices.end(), curve.begin(), curve.end());
    const std::vector<P> vertex_reps = greedy(vertices, {}, t);
    std::vector<Ring> snapped(curves.size());
    for (size_t c = 0; c < curves.size(); ++c)
        for (P p : curves[c]) {
            const P q = nearest(p, vertex_reps, t);
            if (snapped[c].empty() || !(snapped[c].back() == q)) snapped[c].push_back(q);
        }
    std::vector<Segment> segments;
    for (size_t c = 0; c < snapped.size(); ++c)
        for (size_t i = 0; i + 1 < snapped[c].size(); ++i) {
            const P a = snapped[c][i], b = snapped[c][i + 1];
            expect(!(i + 2 < snapped[c].size() && snapped[c][i + 2] == a),
                   name + ": tolerance model does not split vertex collapses");
            segments.push_back({c, i, a, b});
        }
    std::vector<std::tuple<size_t, size_t, P>> crossings, rounded;  // (segment, segment, point)
    std::vector<std::vector<Node>> nodes(snapped.size());
    auto add = [&](const Segment& s, P p) {
        const auto& curve = snapped[s.curve];
        if (p == curve[s.i + 1]) nodes[s.curve].push_back({s.i + 1, p, false, 0});
        else if (p == curve[s.i]) nodes[s.curve].push_back({s.i, p, false, 0});
        else nodes[s.curve].push_back({s.i, p, true, octant(s.b.x - s.a.x, s.b.y - s.a.y)});
    };
    for (size_t j = 0; j < segments.size(); ++j)
        for (size_t k = j + 1; k < segments.size(); ++k) {
            const Segment &s = segments[j], &u = segments[k];
            const Common hit = common(s, u);
            if (hit.points.size() != 1 || (s.curve == u.curve && u.i == s.i + 1)) continue;
            if (!hit.proper) {
                add(s, hit.points[0]);
                add(u, hit.points[0]);
            } else if (hit.exact) {
                crossings.emplace_back(j, k, hit.points[0]);
            } else {
                rounded.emplace_back(j, k, hit.points[0]);
            }
        }
    for (size_t c = 0; c < snapped.size(); ++c)
        for (size_t i = 0; snapped[c].size() > 1 && i < snapped[c].size(); ++i) {
            const P p = snapped[c][i];
            bool near = false;
            for (const Segment& s : segments)
                if (strictly_near(p, s.a, s.b, t)) {
                    add(s, p);
                    near = true;
                }
            if (near) nodes[c].push_back({i, p, false, 0});
        }
    std::vector<P> points;
    for (const auto& x : crossings) points.push_back(std::get<2>(x));
    std::vector<P> reps = greedy(points, vertex_reps, t);
    reps.insert(reps.end(), vertex_reps.begin(), vertex_reps.end());
    for (const auto& [j, k, p] : crossings) {
        const P q = nearest(p, reps, t);
        add(segments[j], q);
        add(segments[k], q);
    }
    for (const auto& [j, k, p] : rounded) {
        const P q = rounded_crossing(name, p, vertex_reps, reps, t);
        add(segments[j], q);
        add(segments[k], q);
    }
    NoderCase out{std::move(name), std::move(curves), t, {}};
    for (size_t c = 0; c < snapped.size(); ++c) {
        const Ring& curve = snapped[c];
        if (curve.size() < 2) continue;
        auto& list = nodes[c];
        list.push_back({0, curve.front(), false, 0});
        list.push_back({curve.size() - 1, curve.back(), false, 0});
        std::sort(list.begin(), list.end(), [](const Node& a, const Node& b) {
            if (a.vertex != b.vertex) return a.vertex < b.vertex;
            if (a.p == b.p) return false;
            if (!a.interior) return true;
            if (!b.interior) return false;
            return along_less(a.octant, a.p, b.p);
        });
        list.erase(std::unique(list.begin(), list.end(), [](const Node& a, const Node& b) {
            return a.vertex == b.vertex && a.p == b.p;
        }), list.end());
        for (size_t n = 0; n + 1 < list.size(); ++n) {
            Ring edge{list[n].p};
            auto push = [&](P p) { if (!(edge.back() == p)) edge.push_back(p); };
            for (size_t v = list[n].vertex + 1; v <= list[n + 1].vertex; ++v) push(curve[v]);
            push(list[n + 1].p);
            expect(!(edge.size() == 3 && edge.front() == edge.back()),
                   out.name + ": tolerance model does not split vertex collapses");
            if (edge.size() > 1) out.edges.emplace_back(c, std::move(edge));
        }
    }
    return out;
}

}  // namespace tolerance_model

std::vector<NoderCase> tolerance_cases() {
    // Crossings (0, 0), (0.75, 0) and (1.5, 0) at t = 1: in snap order
    // (0, 0) and (1.5, 0) are representatives and (0.75, 0), equally near
    // both, snaps to the lower x.
    std::vector<NoderCase> cases{{"chained intersection representatives",
        {{{-1000, 0}, {1000, 0}}, {{.75, -202}, {.75, 200}},
         {{0, -101}, {0, 100}}, {{1.5, -303}, {1.5, 300}}}, 1,
        {{0, {{-1000, 0}, {0, 0}}}, {0, {{0, 0}, {1.5, 0}}},
         {0, {{1.5, 0}, {1000, 0}}}, {1, {{.75, -202}, {0, -101}}},
         {1, {{0, -101}, {0, 0}}}, {1, {{0, 0}, {0, 100}}},
         {1, {{0, 100}, {.75, 200}}}, {2, {{0, -101}, {0, 0}}},
         {2, {{0, 0}, {0, 100}}}, {3, {{1.5, -303}, {.75, -202}}},
         {3, {{.75, -202}, {1.5, 0}}}, {3, {{1.5, 0}, {.75, 200}}},
         {3, {{.75, 200}, {1.5, 300}}}}},
        {"both near-segment endpoints", {{{-10, 0}, {10, 0}}, {{-1, .75}, {1, .75}}}, 1,
         {{0, {{-10, 0}, {-1, .75}}}, {0, {{-1, .75}, {1, .75}}},
          {0, {{1, .75}, {10, 0}}}, {1, {{-1, .75}, {1, .75}}}}}};
    for (const auto& c : cases)
        expect(tolerance_model::run(c.name, c.curves, c.parameter).edges == c.edges,
               "tolerance model disagrees with the explicit edges");
    cases.push_back(tolerance_model::run("intersection coordinate tie", {
        {{-10, 0}, {10, 0}}, {{1, -10}, {1, 10}}, {{2, 0}}, {{0, 0}}}, 1));
    cases.push_back(tolerance_model::run("closest accepted intersection", {
        {{-1000, 0}, {1000, 0}}, {{3, -202}, {3, 200}},
        {{1.6, -101}, {1.6, 100}}, {{0, -303}, {0, 300}}}, 2));
    cases.push_back(tolerance_model::run("chain of points within t in turn",
        {{{0, 0}, {.75, 0}, {1.5, 0}, {2.25, 0}, {3, 0}, {3.75, 0}}, {{1.25, -5}, {1.25, 5}},
         {{2.5, 5}, {2.5, .5}}}, 1));
    cases.push_back(tolerance_model::run("zero tolerance keeps points 1e-162 apart",
                                         {{{3e-162, 0}, {0, 0}, {1.5e-162, 0}}}, 0));
    // Contacts: one common point nodes both segments at any t; a collinear
    // overlap nodes only through its ends near the other segment (t > 0).
    for (auto [name, curves, t] : std::vector<std::tuple<std::string, std::vector<Ring>, double>>{
             {"end on interior at zero tolerance", {{{-10, 0}, {10, 0}}, {{0, 0}, {0, 10}}}, 0},
             {"collinear overlap at zero tolerance", {{{0, 0}, {10, 0}}, {{5, 0}, {15, 0}}}, 0},
             {"contained collinear overlap", {{{0, 0}, {10, 0}}, {{3, 0}, {7, 0}}}, 0},
             {"collinear overlap ends near", {{{0, 0}, {10, 0}}, {{5, 0}, {15, 0}}}, 1},
             {"end on an interior vertex", {{{0, 0}, {5, 0}, {10, 0}}, {{5, -5}, {5, 0}}}, 1},
             {"curve overlapping itself", {{{0, 0}, {10, 0}, {10, 5}, {5, 5}, {5, 0}, {7, 0}}}, 0},
             {"overlap from a shared end", {{{0, 0}, {0, 10}}, {{0, 10}, {0, 4}, {3, 4}}}, 0},
             {"curve ending on itself", {{{-10, 0}, {10, 0}, {10, 5}, {0, 5}, {0, 0}}}, 0},
             {"vertex near its own curve", {{{0, 0}, {10, 0}, {10, 5}, {5, 5}, {5, .5}}}, 1},
             {"interior vertex near another curve", {{{-10, 0}, {10, 0}}, {{-5, 5}, {0, .5}, {5, 5}}}, 1},
             {"self-crossing curve", {{{0, 0}, {10, 0}, {10, 10}, {5, 10}, {5, -5}}}, 0}})
        cases.push_back(tolerance_model::run(name, curves, t));
    // Near vertices where binary64 point_to_segment misplaces them: a
    // squared length of 1e310 or 2^1040 (inf) or a cross product of 1e-350
    // (0) puts the far vertices at distance 0, and a squared length of
    // 1e-340 (0) puts the near vertex on an end. Each vertex is near iff it
    // passes the box test on its far axis. The model must agree with the
    // edges written out here.
    const double up = 1e155, down = 1e-100, wide = 0x1p520;
    const double below1 = std::nextafter(1.0, 0.0), below2 = std::nextafter(2.0, 0.0);
    for (NoderCase c : std::vector<NoderCase>{
             {"squared length overflows, far vertex", {{{0, 0}, {up, 0}}, {{1, 1.5e-10}, {1, 2}}}, 1e-10,
              {{0, {{0, 0}, {up, 0}}}, {1, {{1, 1.5e-10}, {1, 2}}}}},
             {"squared length overflows, far vertex on y", {{{0, 0}, {0, up}}, {{1.5e-10, 1}, {2, 1}}}, 1e-10,
              {{0, {{0, 0}, {0, up}}}, {1, {{1.5e-10, 1}, {2, 1}}}}},
             {"squared length overflows, near vertex", {{{0, 0}, {up, 0}}, {{1, 5e-11}, {1, 2}}}, 1e-10,
              {{0, {{0, 0}, {1, 5e-11}}}, {0, {{1, 5e-11}, {up, 0}}}, {1, {{1, 5e-11}, {1, 2}}}}},
             {"cross product underflows, far vertex",
              {{{0, 0}, {down, 0}}, {{down / 2, 1e-250}, {down / 2, 10 * down}}}, 1e-260,
              {{0, {{0, 0}, {down, 0}}}, {1, {{down / 2, 1e-250}, {down / 2, 10 * down}}}}},
             {"cross product underflows, near vertex",
              {{{0, 0}, {down, 0}}, {{down / 2, 1e-261}, {down / 2, 10 * down}}}, 1e-260,
              {{0, {{0, 0}, {down / 2, 1e-261}}}, {0, {{down / 2, 1e-261}, {down, 0}}},
               {1, {{down / 2, 1e-261}, {down / 2, 10 * down}}}}},
             {"squared length underflows", {{{0, 0}, {1e-170, 0}}, {{5e-171, 1e-180}, {5e-171, 1e-160}}}, 1e-175,
              {{0, {{0, 0}, {1e-170, 0}}}, {1, {{5e-171, 1e-180}, {5e-171, 1e-160}}}}},
             // Outward rounding decides: (1, 2) is near at t one ulp below 1,
             // and (1, 1.5) at t = 0.5 - 3 * 2^-54, whose bounds 1 + 3 * 2^-54
             // and 1.5 - 3 * 2^-54 round to nearest past the box; (1, -1)
             // fails only the grown segment interval and (1, 3) only the
             // grown vertex interval at t one ulp below 2; (10, 2.5) is near.
             {"outward rounding admits a vertex", {{{0, 1}, {wide, 1}}, {{1, 2}, {10, 10}}}, below1,
              {{0, {{0, 1}, {1, 2}}}, {0, {{1, 2}, {wide, 1}}}, {1, {{1, 2}, {10, 10}}}}},
             {"outward rounding beyond the nearest bound", {{{0, 1}, {wide, 1}}, {{1, 1.5}, {10, 10}}},
              0.5 - 0x3p-54, {{0, {{0, 1}, {1, 1.5}}}, {0, {{1, 1.5}, {wide, 1}}}, {1, {{1, 1.5}, {10, 10}}}}},
             {"vertex outside the grown segment interval", {{{0, -3}, {wide, -3}}, {{1, -1}, {10, 10}}},
              below2, {{0, {{0, -3}, {wide, -3}}}, {1, {{1, -1}, {10, 10}}}}},
             {"vertex interval grown misses the segment", {{{0, 1}, {wide, 1}}, {{1, 3}, {10, 2.5}}}, below2,
              {{0, {{0, 1}, {10, 2.5}}}, {0, {{10, 2.5}, {wide, 1}}}, {1, {{1, 3}, {10, 2.5}}}}}}) {
        expect(tolerance_model::run(c.name, c.curves, c.parameter).edges == c.edges,
               c.name + ": the tolerance model disagrees with its written edges");
        cases.push_back(std::move(c));
    }
    cases.push_back({"signed zero source coordinate", {{{-0.0, 7}, {2, 7}}}, 0,
                     {{0, {{-0.0, 7}, {2, 7}}}}, false, true});
    for (unsigned count : {125u, 141u}) {
        auto curves = cases[0].curves;
        curves[1].back().y = 202;
        curves[2].back().y = 101;
        curves[3].back().y = 303;
        for (unsigned i = 4; i < count; ++i)
            curves.push_back({{100.0 + 10 * i, -1000.0 - 20 * i},
                              {100.0 + 10 * i, 1000.0 + 20 * i}});
        cases.push_back(tolerance_model::run("crossing verticals " + std::to_string(count), curves, 1));
        curves[0] = {{-1000, 0}, {-500, 0}, {500, 0}, {1000, 0}};
        curves.push_back({{-600, -500}, {-600, 500}, {-400, 500}, {-400, -500}});
        for (unsigned i = 0; i < 23; ++i) {
            const P p{5000.0 + 10 * i, 0};
            curves.push_back({p, p});
        }
        cases.push_back(tolerance_model::run("polyline, box and one-point curves " +
                                              std::to_string(count), curves, 1));
    }
    for (double gap : {std::nextafter(1.0, 0.0), 1.0, std::nextafter(1.0, INFINITY)}) {
        NoderCase c{"strict near-segment boundary", {{{-10, 0}, {10, 0}}, {{0, gap}, {0, 10}}}, 1, {}};
        if (gap < 1) c.edges = {{0, {{-10, 0}, {0, gap}}}, {0, {{0, gap}, {10, 0}}},
                               {1, {{0, gap}, {0, 10}}}};
        else c.edges = {{0, c.curves[0]}, {1, c.curves[1]}};
        cases.push_back(std::move(c));
    }
    cases.push_back({"EMPTY does not demand tolerance", {}, NAN, {}});
    cases.push_back({"empty and one-point curves", {{}, {{2, 3}}, {}}, 0, {}});
    cases.push_back({"complete vertex collapse", {{{0, 0}, {.75, 0}}}, 1, {}});
    cases.push_back({"source collapse", {{{-2, 0}, {0, 0}, {-2, 0}}}, 0,
                     {{0, {{-2, 0}, {0, 0}}}, {0, {{0, 0}, {-2, 0}}}}});
    auto large = cases[0];
    large.name = "large world tolerance";
    large.parameter *= 0x1p200;
    for (auto& curve : large.curves) for (auto& p : curve) { p.x *= 0x1p200; p.y *= 0x1p200; }
    for (auto& edge : large.edges) for (auto& p : edge.second) { p.x *= 0x1p200; p.y *= 0x1p200; }
    cases.push_back(std::move(large));
    // Boxes grown by t overflow; endpoints max / 64 apart stay apart at
    // t = max / 128.
    const double max = 0x1.fffffffffffffp+1023;
    NoderCase extreme{"boxes grown by t overflow", {}, max / 128, {}};
    for (unsigned i = 0; i < 40; ++i) {
        const double y = (double(i) - 20) * (max / 64);
        extreme.curves.push_back({{-max, y}, {max, y}});
        extreme.edges.emplace_back(i, extreme.curves.back());
    }
    // At t = max the left endpoints are pairwise within t (|dy| <= 39 max /
    // 64), as are the right ones, while left and right are 2 max apart: every
    // curve snaps to the first left and the first right endpoint in snap order.
    NoderCase limit{"tolerance at the binary64 limit", extreme.curves, max, {}};
    P left = extreme.curves[0][0], right = extreme.curves[0][1];
    for (const auto& curve : extreme.curves) {
        if (snap_order::priority(curve[0]) < snap_order::priority(left)) left = curve[0];
        if (snap_order::priority(curve[1]) < snap_order::priority(right)) right = curve[1];
    }
    for (unsigned i = 0; i < 40; ++i) limit.edges.emplace_back(i, Ring{left, right});
    cases.push_back(std::move(extreme));
    cases.push_back(std::move(limit));
    cases.push_back({"nonfinite coordinates are numeric", {{{0, 0}, {INFINITY, 0}}}, 1, {}, true});
    cases.push_back({"NaN coordinates are numeric", {{{0, 0}, {1, NAN}}}, 1, {}, true});
    cases.push_back({"nonfinite tolerance is numeric", {{{0, 0}, {10, 0}}}, INFINITY, {}, true});
    cases.push_back({"negative tolerance is numeric", {{{0, 0}, {10, 0}}}, -1, {}, true});
    return cases;
}

// Independent layer facts: normalized integral coordinates and required whole
// between-node runs. The tiny T distinguishes grouping despite equal primitives.
std::vector<NoderCase> decimal_cases() {
    std::vector<NoderCase> cases{
        {"tiny exact-key junction", {{{0, 0}, {1e-250, 0}, {2e-250, 0}},
                                    {{1e-250, 4e-263}, {1e-250, 2e-250}}}, 1e250,
         {{0, {{0, 0}, {1, 0}}}, {0, {{1, 0}, {2, 0}}}, {1, {{1, 0}, {1, 2}}}}},
        {"inactive vertex keeps whole run", {{{0, 0}, {1, 0}, {2, 0}}}, 1,
         {{0, {{0, 0}, {1, 0}, {2, 0}}}}},
        {"original diagonal enters pixel", {{{-.375, .625}, {.625, -.375}}, {{0, 0}}}, 1,
         {{0, {{0, 1}, {0, 0}}}, {0, {{0, 0}, {1, 0}}}}},
        {"upper corner excluded", {{{0, 1}, {1, 0}}, {{0, 0}}}, 1,
         {{0, {{0, 1}, {1, 0}}}}},
        {"lower corner included", {{{-1, 0}, {0, -1}}, {{0, 0}}}, 1,
         {{0, {{-1, 0}, {0, 0}}}, {0, {{0, 0}, {0, -1}}}}},
        {"upper side excluded", {{{-2, .5}, {2, .5}}, {{0, 0}}}, 1,
         {{0, {{-2, 1}, {2, 1}}}}},
        {"lower side included", {{{-2, -.5}, {2, -.5}}, {{0, 0}}}, 1,
         {{0, {{-2, 0}, {0, 0}}}, {0, {{0, 0}, {2, 0}}}}},
        {"original near event outside target pixel", {{{-10, .501}, {10, .501}},
                                                      {{0, .499}, {0, -5}}}, 1,
         {{0, {{-10, 1}, {0, 0}}}, {0, {{0, 0}, {10, 1}}}, {1, {{0, 0}, {0, -5}}}}},
        {"original proper intersection", {{{-2, -.4}, {2, .4}}, {{0, -2}, {0, 2}}}, 1,
         {{0, {{-2, 0}, {0, 0}}}, {0, {{0, 0}, {2, 0}}},
          {1, {{0, -2}, {0, 0}}}, {1, {{0, 0}, {0, 2}}}}},
        {"duplicate-key activation", {{{0, 0}, {1, 0}, {1, 0}, {2, 0}}}, 1,
         {{0, {{0, 0}, {1, 0}}}, {0, {{1, 0}, {2, 0}}}}},
        {"negative half and signed zero", {{{-.5, -.5}, {-1.5, -1.5}}}, 1,
         {{0, {{-0.0, -0.0}, {-1, -1}}}}, false, true},
        {"fine decimal frame", {{{-.25, 0}, {0, 0}, {.25, 0}}}, 10,
         {{0, {{-2, 0}, {0, 0}, {3, 0}}}}},
        {"coarse decimal frame", {{{-25, 0}, {0, 0}, {25, 0}}}, .1,
         {{0, {{-2, 0}, {0, 0}, {3, 0}}}}},
        {"rounded collapse", {{{0, 0}, {.1, 0}, {.2, 0}}}, 1, {}},
        {"zero magnitude SafeScale", {{{0, 0}, {-0.0, 0}, {0, -0.0}}}, 0, {}},
        {"source collapse", {{{-2, 0}, {0, 0}, {-2, 0}}}, 1,
         {{0, {{-2, 0}, {0, 0}}}, {0, {{0, 0}, {-2, 0}}}}},
        {"decimal EMPTY", {}, NAN, {}},
        {"decimal empty/one point", {{}, {{1, 1}}, {}}, 1, {}},
        {"decimal nonfinite point", {{{0, 0}, {INFINITY, 0}}}, 1, {}, true},
        {"decimal nonfinite scale", {{{0, 0}, {1, 0}}}, INFINITY, {}, true},
        {"decimal NaN scale", {{{0, 0}, {1, 0}}}, NAN, {}, true},
        {"decimal negative scale", {{{0, 0}, {1, 0}}}, -1, {}, true},
        {"decimal NaN point", {{{0, 0}, {1, NAN}}}, 1, {}, true},
        {"decimal zero scale", {{{0, 0}, {1, 0}}}, 0, {}, true}};
    auto normal = cases.front();
    normal.name = "normal exact-key junction";
    normal.parameter = 1;
    normal.curves = {{{0, 0}, {1, 0}, {2, 0}}, {{1, 0}, {1, 2}}};
    cases.push_back(normal);
    auto tiny_safe = cases.front();
    tiny_safe.name = "tiny SafeScale exact-key junction";
    tiny_safe.parameter = 1e262;
    for (auto& edge : tiny_safe.edges) for (auto& p : edge.second) { p.x *= 1e12; p.y *= 1e12; }
    cases.push_back(std::move(tiny_safe));
    auto normal_safe = normal;
    normal_safe.name = "normal SafeScale exact-key junction";
    normal_safe.parameter = 1e13;
    normal_safe.curves[1][0].y = 4e-14;
    for (auto& edge : normal_safe.edges) for (auto& p : edge.second) { p.x *= 1e13; p.y *= 1e13; }
    cases.push_back(std::move(normal_safe));
    cases.push_back({"large coarse frame", {{{-1e300, 0}, {1e300, 0}}}, 1e-287,
                     {{0, {{-1e13, 0}, {1e13, 0}}}}});
    cases.push_back({"small fine frame", {{{-1e-300, 0}, {1e-300, 0}}}, 1e300,
                     {{0, {{-1, 0}, {1, 0}}}}});
    cases.push_back({"closed multi-segment whole runs", {
        {{0, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}}, {{2, -1}, {2, 5}}}, 1,
        {{0, {{0, 0}, {2, 0}}}, {0, {{2, 0}, {4, 0}, {4, 4}, {2, 4}}},
         {0, {{2, 4}, {0, 4}, {0, 0}}}, {1, {{2, -1}, {2, 0}}},
         {1, {{2, 0}, {2, 4}}}, {1, {{2, 4}, {2, 5}}}}});
    cases.push_back({"original collinear overlap", {{{0, 0}, {4, 0}}, {{1, 0}, {3, 0}}}, 1,
        {{0, {{0, 0}, {1, 0}}}, {0, {{1, 0}, {3, 0}}}, {0, {{3, 0}, {4, 0}}},
         {1, {{1, 0}, {3, 0}}}}});
    cases.push_back({"self-cross whole loop", {{{-2, -2}, {2, 2}, {-2, 2}, {2, -2}}}, 1,
        {{0, {{-2, -2}, {0, 0}}}, {0, {{0, 0}, {2, 2}, {-2, 2}, {0, 0}}},
         {0, {{0, 0}, {2, -2}}}}});
    auto near_nodes = cases[7];
    near_nodes.name = "pre-rounding near-node incidence";
    near_nodes.curves.push_back({{0, 1}});
    cases.push_back(std::move(near_nodes));
    for (double y : {std::nextafter(49.1, INFINITY), 49.1, std::nextafter(49.1, -INFINITY)}) {
        NoderCase boundary{"strict decimal near boundary", {{{-1000, 50.1}, {1000, 50.1}},
                                                             {{0, y}, {0, -500}}}, .01, {}};
        if (y > 49.1) boundary.edges = {{0, {{-10, 1}, {0, 0}}}, {0, {{0, 0}, {10, 1}}},
                                        {1, {{0, 0}, {0, -5}}}};
        else boundary.edges = {{0, {{-10, 1}, {10, 1}}}, {1, {{0, 0}, {0, -5}}}};
        cases.push_back(std::move(boundary));
    }
    // A segment ending at (0, .499), strictly near the horizontal's interior
    // and outside its pixel row, routes the horizontal through pixel (0, 0)
    // whichever end it is and whichever segment comes first in the row.
    const Ring horizontal{{-10, .501}, {10, .501}}, down{{0, .499}, {0, -5}},
        up{{0, -5}, {0, .499}};
    cases.push_back({"near event from the later segment's last point", {horizontal, up}, 1,
                     {{0, {{-10, 1}, {0, 0}}}, {0, {{0, 0}, {10, 1}}}, {1, {{0, -5}, {0, 0}}}}});
    cases.push_back({"near event from the earlier segment's first point", {down, horizontal}, 1,
                     {{0, {{0, 0}, {0, -5}}}, {1, {{-10, 1}, {0, 0}}}, {1, {{0, 0}, {10, 1}}}}});
    cases.push_back({"near event from the earlier segment's last point", {up, horizontal}, 1,
                     {{0, {{0, -5}, {0, 0}}}, {1, {{-10, 1}, {0, 0}}}, {1, {{0, 0}, {10, 1}}}}});
    // The steep segment crosses the horizontal in pixel (0, 1) and its lower
    // end is strictly near the horizontal's interior. A crossing pair adds
    // only its crossing, so the horizontal stays out of pixel (0, 0).
    cases.push_back({"crossing pair adds no near event", {horizontal, {{0, .499}, {.2, 2.4}}}, 1,
                     {{0, {{-10, 1}, {0, 1}}}, {0, {{0, 1}, {10, 1}}},
                      {1, {{0, 0}, {0, 1}}}, {1, {{0, 1}, {0, 2}}}}});
    // Repetition across rows tests activation/key isolation, with different
    // source maps and enough work to exercise a forced one-block grid stride.
    for (unsigned i = 0; i < 73; ++i) {
        auto row = i % 2 ? cases[1] : normal;
        row.curves.insert(row.curves.begin(), Ring{});
        for (auto& edge : row.edges) ++edge.first;
        row.name += " row " + std::to_string(i);
        cases.push_back(std::move(row));
    }
    return cases;
}

__global__ void noder_world_kernel(cugeo_geometry_cuda::region_union::detail::Lines runs,
                                   cugeo_geometry_cuda::region_union::detail::CoordinateFrame frame,
                                   cugeo_geometry_cuda::region_union::detail::Point* world) {
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < runs.points;
         v += uint64_t(gridDim.x) * blockDim.x)
        world[v] = frame.world(runs.xy[v], runs.row_of(runs.line_of[v]));
}

double decimal_world_model(double unit, double scale) {
    volatile double size = 1.0 / scale;
    if (scale < 1 && std::abs(size - std::round(size)) < 1e-5) size = std::round(size);
    volatile double result = size > 1 ? unit * size : unit / scale;
    return result;
}

void check_noder_cases(const std::vector<NoderCase>& cases, unsigned variants, bool decimal = false,
                       unsigned first_variant = 0) {
    namespace nd = cugeo_geometry_cuda::region_union::detail;
    std::vector<nd::Point> xy;
    std::vector<uint64_t> lines{0}, rows{0}, owners, source;
    std::vector<double> tolerance;
    for (const auto& c : cases) {
        source.push_back(lines.size() - 1);
        for (const auto& curve : c.curves) {
            for (P p : curve) { xy.push_back({p.x, p.y}); owners.push_back(lines.size() - 1); }
            lines.push_back(xy.size());
        }
        rows.push_back(lines.size() - 1);
        tolerance.push_back(c.parameter);
    }
    DeviceArray<nd::Point> d_xy(xy);
    DeviceArray<uint64_t> d_lines(lines), d_rows(rows), d_owners(owners);
    DeviceArray<double> d_tolerance(tolerance);
    const nd::Lines input{d_xy.data, d_lines.data, d_rows.data, d_owners.data,
                           cases.size(), lines.size() - 1, xy.size()};
    for (unsigned variant = first_variant; variant < variants; ++variant) {
        ru::Options parameters;
        parameters.chunk_pairs = 7;
        parameters.block_noding_points = 0;
        if (variant) {
            parameters.tolerance_grid_blocks = 1;
            if (decimal) {
                parameters.decimal_grid_blocks = 1;
                parameters.decimal_index_segments = 31;
            }
        }
        DeviceArray<uint64_t> word(std::vector<uint64_t>{UINT64_MAX});
        DeviceArray<uint32_t> status(std::vector<uint32_t>(cases.size(), ru::kRowOk));
        TestWorkspace ws;
        ru::Scope keep(ws);
        nd::NodedEdges out;
        const int result = decimal
            ? nd::SnapRounder(parameters).node_decimal(input, d_tolerance.data, {word.data, status.data, 1}, keep, out)
            : nd::FloatingNoder(parameters).node_tolerance(
                input, d_tolerance.data, {word.data, status.data, 1}, keep, out);
        expect(result == 0, "tolerance noder returned a CUDA error");
        expect(out.frame.binary_unit == nullptr && (out.frame.decimal_scale != nullptr) == decimal,
               "noder returned the wrong precision frame kind");
        expect(out.runs.rows == cases.size(), "tolerance noding changed the row domain");
        const auto row_lines = noder_read(out.runs.row_lines, out.runs.rows + 1, ws);
        const auto offsets = noder_read(out.runs.line_points, out.runs.lines + 1, ws);
        const auto curves = noder_read(out.run_curve, out.runs.lines, ws);
        const auto points = noder_read(out.runs.xy, out.runs.points, ws);
        auto* world = keep.get<nd::Point>(out.runs.points);
        if (decimal && out.runs.points) {
            noder_world_kernel<<<unsigned((out.runs.points + 255) / 256), 256, 0, ws.stream>>>(
                out.runs, out.frame, world);
            checked(cudaGetLastError(), "decimal world frame conversion");
        }
        const auto world_points = decimal ? noder_read(world, out.runs.points, ws) : points;
        const auto failures = status.host(cases.size());
        uint64_t compared_edges = 0;
        uint64_t expected_failure = UINT64_MAX;
        for (size_t r = 0; r < cases.size(); ++r) {
            std::vector<std::pair<uint64_t, Ring>> actual;
            std::vector<std::pair<uint64_t, Ring>> actual_world;
            for (uint64_t e = row_lines[r]; e < row_lines[r + 1]; ++e) {
                if (curves[e] == nd::kNone64) continue;
                Ring edge;
                for (uint64_t p = offsets[e]; p < offsets[e + 1]; ++p)
                    edge.push_back({points[p].x, points[p].y});
                actual.emplace_back(curves[e] - source[r], std::move(edge));
                Ring world_edge;
                for (uint64_t p = offsets[e]; p < offsets[e + 1]; ++p)
                    world_edge.push_back({world_points[p].x, world_points[p].y});
                actual_world.emplace_back(curves[e] - source[r], std::move(world_edge));
            }
            const uint32_t expected_status = cases[r].numeric_failure ? (1u << 8) | ru::kNumericRange : ru::kRowOk;
            expect(failures[r] == expected_status, cases[r].name + ": numeric/resource distinction changed");
            if (cases[r].numeric_failure)
                expected_failure = std::min(expected_failure, (uint64_t(r) << 4) | ru::kNumericRange);
            if (actual != cases[r].edges)
                std::cerr << cases[r].name << ": " << actual.size() << " actual edges, "
                          << cases[r].edges.size() << " independently expected edges\n";
            expect(actual == cases[r].edges, cases[r].name + ": full noded edges/source ids differ");
            auto expected_world = cases[r].edges;
            if (decimal) for (auto& edge : expected_world) for (auto& p : edge.second)
                p = {decimal_world_model(p.x, cases[r].parameter),
                     decimal_world_model(p.y, cases[r].parameter)};
            expect(actual_world == expected_world, cases[r].name + ": whole world runs/frame association differ");
            if (cases[r].exact_bits)
                for (size_t e = 0; e < actual.size(); ++e)
                    for (size_t p = 0; p < actual[e].second.size(); ++p) {
                        const P a = actual[e].second[p], b = cases[r].edges[e].second[p];
                        expect(std::memcmp(&a.x, &b.x, sizeof(double)) == 0 &&
                               std::memcmp(&a.y, &b.y, sizeof(double)) == 0,
                               cases[r].name + ": source coordinate bits changed");
                        const P wa = actual_world[e].second[p], wb = expected_world[e].second[p];
                        expect(std::memcmp(&wa.x, &wb.x, sizeof(double)) == 0 &&
                               std::memcmp(&wa.y, &wb.y, sizeof(double)) == 0,
                               cases[r].name + ": world coordinate bits changed");
                    }
            compared_edges += actual.size();
        }
        expect(word.host(1)[0] == expected_failure, "tolerance failure winner lost row association");
        if (decimal) {
            nd::SegmentIndex index;
            expect(nd::build_segment_index(out.runs, keep, index) == 0 && index.usable,
                   "decimal graph certification index failed");
            nd::Certification cert{keep.get<uint8_t>(out.runs.lines), keep.get<uint64_t>(1)};
            expect(nd::FloatingNoder(parameters).certify(out, index, nullptr, nullptr, {}, cert, ws) == 0,
                   "decimal graph certification returned a CUDA error");
            expect(noder_read(cert.count, 1, ws)[0] == 0, "decimal whole-run endpoints leave uncertified graph junctions");
        }
        std::printf("%s noding mode %u: %zu rows, %llu full source-associated edges match independent inputs\n",
                    decimal ? "decimal" : "tolerance", variant, cases.size(),
                    static_cast<unsigned long long>(compared_edges));
    }
}

struct ToleranceCapacity { cudaError_t status; };

class ToleranceWorkspace : public TestWorkspace {
  public:
    size_t attempts = 0, live = 0, fail_at = SIZE_MAX;
    std::promise<void>* downloading = nullptr;
    cugeo::geometry::cuda::test_support::StreamGate* gate = nullptr;
    void* allocate(uint64_t bytes) override {
        if (attempts++ == fail_at) throw ToleranceCapacity{cudaErrorMemoryAllocation};
        void* p = TestWorkspace::allocate(bytes);
        ++live;
        return p;
    }
    void release(void* p) override {
        TestWorkspace::release(p);
        --live;
    }
    void download(void* host, const void* device, uint64_t bytes) override {
        if (downloading) {
            auto* notify = downloading;
            downloading = nullptr;
            checked(gate->hold(stream), "tolerance readback gate");
            expect(gate->wait_entered(), "tolerance readback gate was not entered");
            notify->set_value();
        }
        checked(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream),
                "tolerance workspace download");
        checked(cudaStreamSynchronize(stream), "tolerance workspace download retirement");
    }
};

void noder_lifetimes(const NoderCase& c, bool decimal = false) {
    namespace nd = cugeo_geometry_cuda::region_union::detail;
    std::vector<nd::Point> xy;
    std::vector<uint64_t> lines{0}, owners;
    for (const Ring& curve : c.curves) {
        for (P p : curve) { xy.push_back({p.x, p.y}); owners.push_back(lines.size() - 1); }
        lines.push_back(xy.size());
    }
    DeviceArray<nd::Point> d_xy(xy);
    DeviceArray<uint64_t> d_lines(lines), d_owners(owners), d_rows(std::vector<uint64_t>{0, c.curves.size()});
    DeviceArray<double> tolerance(std::vector<double>{c.parameter});
    DeviceArray<uint64_t> word(std::vector<uint64_t>{UINT64_MAX});
    DeviceArray<uint32_t> status(std::vector<uint32_t>{ru::kRowOk});
    const nd::Lines input{d_xy.data, d_lines.data, d_rows.data, d_owners.data, 1, c.curves.size(), xy.size()};
    ru::Options parameters;
    parameters.chunk_pairs = 7;
    parameters.block_noding_points = 0;
    auto run = [&](ToleranceWorkspace& ws) {
        ru::Scope keep(ws);
        nd::NodedEdges out;
        const int result = decimal
            ? nd::SnapRounder(parameters).node_decimal(input, tolerance.data, {word.data, status.data, 1}, keep, out)
            : nd::FloatingNoder(parameters).node_tolerance(
                input, tolerance.data, {word.data, status.data, 1}, keep, out);
        expect(result == 0, "lifetime control returned a CUDA error");
        const auto rows = noder_read(out.runs.row_lines, 2, ws);
        const auto offsets = noder_read(out.runs.line_points, out.runs.lines + 1, ws);
        const auto ids = noder_read(out.run_curve, out.runs.lines, ws);
        const auto points = noder_read(out.runs.xy, out.runs.points, ws);
        std::vector<std::pair<uint64_t, Ring>> edges;
        for (uint64_t e = rows[0]; e < rows[1]; ++e) {
            if (ids[e] == nd::kNone64) continue;
            Ring edge;
            for (uint64_t p = offsets[e]; p < offsets[e + 1]; ++p) edge.push_back({points[p].x, points[p].y});
            edges.emplace_back(ids[e], std::move(edge));
        }
        expect(edges == c.edges, "workspace/stream mode changed full tolerance edges");
    };
    ToleranceWorkspace measured;
    run(measured);
    expect(measured.live == 0 && measured.attempts != 0, "successful noder retained workspace allocations");
    size_t exhausted = 0;
    for (size_t at : {size_t(0), measured.attempts / 2, measured.attempts - 1}) {
        ToleranceWorkspace failed;
        failed.fail_at = at;
        bool caught = false;
        try { run(failed); }
        catch (const ToleranceCapacity& error) {
            expect(error.status == cudaErrorMemoryAllocation, "capacity changed to numeric failure");
            caught = true;
        }
        checked(cudaStreamSynchronize(failed.stream), "failed tolerance allocation retirement");
        expect(caught && failed.live == 0, "partial tolerance allocation failure retained workspace storage");
        expect(word.host(1)[0] == UINT64_MAX && status.host(1)[0] == ru::kRowOk,
               "workspace exhaustion became a row numeric failure");
        ++exhausted;
    }
    cudaStream_t stream = nullptr;
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "tolerance nonblocking stream");
    {
        ToleranceWorkspace held;
        held.stream = stream;
        // Holding readback leaves allocation API progress unconstrained.
        cugeo::geometry::cuda::test_support::StreamGate gate(std::chrono::seconds(30));
        held.gate = &gate;
        std::promise<void> downloading;
        auto entered = downloading.get_future();
        held.downloading = &downloading;
        int device = 0;
        checked(cudaGetDevice(&device), "tolerance stream device");
        auto future = std::async(std::launch::async, [&] {
            checked(cudaSetDevice(device), "tolerance worker device");
            run(held);
        });
        expect(entered.wait_for(std::chrono::seconds(20)) == std::future_status::ready,
               "tolerance noder did not reach its readback gate");
        expect(gate.held() && !gate.expired() &&
                   future.wait_for(std::chrono::seconds(0)) == std::future_status::timeout,
               "tolerance noder completed before its held stream work");
        gate.open();
        future.get();
        checked(cudaStreamSynchronize(stream), "tolerance held-stream final retirement");
        expect(held.live == 0 && !gate.expired(), "held-stream noder retained allocations or expired");
    }
    checked(cudaStreamDestroy(stream), "tolerance stream destruction");
    std::printf("%s lifetimes: %zu injected Workspace capacity failures, successful baseline and held stream checked\n",
                decimal ? "decimal" : "tolerance", exhausted);
}

// `sanitizer`, for racecheck: the column runs without the single-row controls.
int tolerance_noding(bool sanitizer) {
    const auto cases = tolerance_cases();
    check_noder_cases(cases, 2);
    if (!sanitizer) {
        for (const auto& c : cases) check_noder_cases({c}, 1);
        std::printf("tolerance row-domain controls: %zu independently checked single-row runs\n", cases.size());
    }
    noder_lifetimes(cases.front());
    return 0;
}

// `sanitizer`, for racecheck: the column runs without the single-row controls.
int decimal_noding(bool sanitizer) {
    const auto cases = decimal_cases();
    check_noder_cases(cases, 2, true);
    if (!sanitizer) {
        for (size_t i = 0; i < cases.size(); ++i)
            check_noder_cases({cases[i]}, 1, true);
        std::printf("decimal row-domain controls: %zu independently checked single-row runs\n", cases.size());
    }
    noder_lifetimes(cases.front(), true);
    return 0;
}

}  // namespace

// Open curves whose consecutive segments overlap on a line: (0,0) (2,0)
// (1,0) and its reverse. Their two common points are not a trivial contact
// (contracts/region-union.md, "Weighted-mode fidelity"), so each is a node
// of both segments and the curve splits at (1,0) and (2,0). Floating noding
// through segment trees and through blocks must give these edges.
int open_overlap_noding() {
    namespace nd = cugeo_geometry_cuda::region_union::detail;
    const std::vector<nd::Point> xy{{0, 0}, {2, 0}, {1, 0}, {1, 0}, {2, 0}, {0, 0}};
    const std::vector<std::vector<std::pair<uint64_t, Ring>>> expected{
        {{0, {{0, 0}, {1, 0}}}, {0, {{1, 0}, {2, 0}}}, {0, {{2, 0}, {1, 0}}}},
        {{1, {{1, 0}, {2, 0}}}, {1, {{2, 0}, {1, 0}}}, {1, {{1, 0}, {0, 0}}}}};
    DeviceArray<nd::Point> d_xy(xy);
    DeviceArray<uint64_t> lines(std::vector<uint64_t>{0, 3, 6}), rows(std::vector<uint64_t>{0, 1, 2}),
        owners(std::vector<uint64_t>{0, 0, 0, 1, 1, 1});
    const nd::Lines input{d_xy.data, lines.data, rows.data, owners.data, 2, 2, xy.size()};
    int failures = 0;
    for (auto strategy : {ru::NodingStrategy::kTree, ru::NodingStrategy::kBlocks}) {
        ru::Options options;
        options.noding = strategy;
        options.block_noding_points = 0;
        TestWorkspace ws;
        ru::Scope keep(ws);
        nd::NodedEdges out;
        expect(nd::FloatingNoder(options).node(input, nd::CoordinateFrame{}, keep, out) == 0,
               "open overlap noding returned a CUDA error");
        const auto row_lines = noder_read(out.runs.row_lines, out.runs.rows + 1, ws);
        const auto offsets = noder_read(out.runs.line_points, out.runs.lines + 1, ws);
        const auto curves = noder_read(out.run_curve, out.runs.lines, ws);
        const auto points = noder_read(out.runs.xy, out.runs.points, ws);
        for (size_t r = 0; r < expected.size(); ++r) {
            std::vector<std::pair<uint64_t, Ring>> actual;
            for (uint64_t e = row_lines[r]; e < row_lines[r + 1]; ++e) {
                if (curves[e] == nd::kNone64) continue;
                Ring edge;
                for (uint64_t p = offsets[e]; p < offsets[e + 1]; ++p)
                    edge.push_back({points[p].x, points[p].y});
                actual.emplace_back(curves[e], std::move(edge));
            }
            if (actual != expected[r]) {
                ++failures;
                std::cerr << "open overlap row " << r << " under noding strategy " << int(strategy)
                          << ": " << actual.size() << " edges, expected " << expected[r].size()
                          << ":";
                for (const auto& [curve, edge] : actual) {
                    std::cerr << " curve " << curve;
                    for (const auto& p : edge) std::cerr << " (" << p.x << "," << p.y << ")";
                    std::cerr << ";";
                }
                std::cerr << "\n";
            }
        }
    }
    if (!failures) std::printf("open overlap noding: tree and block edges match\n");
    return failures;
}

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        const bool noder = mode == "--tolerance-only" || mode == "--decimal-only";
        // --strategies-<i>: share i of kStrategyShares of the midpoint cases.
        constexpr size_t kStrategyShares = 3;
        int share = -1;
        for (size_t i = 0; i < kStrategyShares; ++i)
            if (mode == "--strategies-" + std::to_string(i)) share = int(i);
        const bool sanitizer = noder && argc == 3 && std::string(argv[2]) == "--sanitizer";
        expect(argc == 1 ||
                   (argc == 2 && (mode == "--midpoint-only" || share >= 0 ||
                                  mode == "--open-overlap-only" || mode == "--split-rays-only" ||
                                  mode == "--comparison-only" || noder)) ||
                   sanitizer,
               "usage: cugeo_geometry_cuda_region_union_strategies [--midpoint-only|--strategies-<0..2>|"
               "--open-overlap-only|--split-rays-only|--comparison-only|"
               "--tolerance-only [--sanitizer]|--decimal-only [--sanitizer]]");
        comparison_negative_controls();
        if (argc == 2 && std::string(argv[1]) == "--comparison-only") {
            std::printf("region union comparison negative controls: pass\n");
            return 0;
        }
        if (mode == "--tolerance-only") return tolerance_noding(sanitizer);
        if (mode == "--decimal-only") return decimal_noding(sanitizer);
        if (mode == "--split-rays-only") return split_rays(true);
        // --midpoint-only runs both; --strategies-<i> and --open-overlap-only
        // each a part, for racecheck's per-entry budget.
        int failures = mode == "--open-overlap-only" ? 0
                       : share >= 0                  ? midpoint_strategies(share, kStrategyShares)
                                                     : midpoint_strategies();
        if (share < 0) failures += open_overlap_noding();
        if (argc == 1) {
            failures += tolerance_noding(false);
            failures += decimal_noding(false);
            failures += fixtures();
            failures += generated();
            failures += fallbacks();
            failures += overlays();
        }
        std::printf("%d inputs under 8 strategy settings; propagating run: %llu edges propagated, "
                    "%llu tree rays (%llu improper edges), %llu rows of block rays\n",
                    compared, static_cast<unsigned long long>(totals.propagated),
                    static_cast<unsigned long long>(totals.rays),
                    static_cast<unsigned long long>(totals.improper),
                    static_cast<unsigned long long>(totals.block_rows));
        if (failures) {
            std::cerr << failures << " difference(s)\n";
            return 1;
        }
        std::printf("region union strategies: all outputs identical\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
