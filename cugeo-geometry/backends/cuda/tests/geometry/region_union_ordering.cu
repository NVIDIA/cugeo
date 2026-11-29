// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Ordering answers come from Shapely's geometry library 3.13.1, equal on
// these cases to the SQL reference's linked library 3.14.1. Captured reference
// defects are excluded; computed crossings use the overlay tolerance, and
// the cases the floating noder refuses (overlay_tolerance::retried) the
// snap-rounding retry's rule.

#include "region_union_harness.hpp"
#include "tests/geometry/overlay_tolerance.hpp"
#include "cugeo/geometry/cuda/api.h"
#include "src/device/region_overlay.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <tuple>

namespace {

using namespace union_harness;
namespace ov = cugeo_geometry_cuda::overlay;
using ru::OrderingPolicy;

uint64_t bits(double v) {
    uint64_t b;
    std::memcpy(&b, &v, 8);
    return b;
}

bool identical(const std::vector<Polygon>& a, const std::vector<Polygon>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) return false;
        for (size_t r = 0; r < a[i].size(); ++r) {
            if (a[i][r].size() != b[i][r].size()) return false;
            for (size_t k = 0; k < a[i][r].size(); ++k)
                if (bits(a[i][r][k].x) != bits(b[i][r][k].x) ||
                    bits(a[i][r][k].y) != bits(b[i][r][k].y))
                    return false;
        }
    }
    return true;
}

// A ring as its cyclic vertex sequence rotated to the least start (exact
// bits), so rings equal up to their start compare equal.
using Key = std::vector<std::pair<uint64_t, uint64_t>>;
Key cyclic(const Ring& ring) {
    Key body;
    for (size_t k = 0; k + 1 < ring.size(); ++k) body.emplace_back(bits(ring[k].x), bits(ring[k].y));
    Key best = body;
    for (size_t k = 1; k < body.size(); ++k) {
        Key r(body.begin() + k, body.end());
        r.insert(r.end(), body.begin(), body.begin() + k);
        best = std::min(best, r);
    }
    return best;
}
// Polygons up to ring starts, hole order and part order.
std::vector<std::vector<Key>> canonical(const std::vector<Polygon>& polygons) {
    std::vector<std::vector<Key>> out;
    for (const auto& polygon : polygons) {
        std::vector<Key> rings;
        for (const auto& ring : polygon) rings.push_back(cyclic(ring));
        std::sort(rings.begin() + 1, rings.end());
        out.push_back(std::move(rings));
    }
    std::sort(out.begin(), out.end());
    return out;
}

double signed_area(const Ring& ring) {
    double sum = 0.0;
    for (size_t k = 0; k + 1 < ring.size(); ++k)
        sum += (ring[k].x - ring[0].x) * (ring[k + 1].y - ring[0].y) -
               (ring[k + 1].x - ring[0].x) * (ring[k].y - ring[0].y);
    return sum;
}

// Rows of curves in the order the reference's overlay noder takes them without
// a clip envelope: the left operand's rings, then the right's, each polygon's
// shell then holes, without consecutive repeated points, weighted by the
// operand weight and signed by orientation.
struct Column {
    std::vector<double> xy;
    std::vector<uint64_t> curve_points{0}, row_curves{0};
    std::vector<int8_t> weights;
    void add_row(const std::vector<Polygon>& left, const std::vector<Polygon>& right) {
        for (int side = 0; side < 2; ++side) {
            const int8_t weight = side == 0 ? ov::kLeftWeight : ov::kRightWeight;
            for (const auto& polygon : side == 0 ? left : right) {
                for (size_t i = 0; i < polygon.size(); ++i) {
                    Ring ring;
                    for (const auto& p : polygon[i])
                        if (ring.empty() || !(ring.back() == p)) ring.push_back(p);
                    const bool ccw = signed_area(ring) > 0;
                    const bool oriented = i == 0 ? !ccw : ccw;
                    for (const auto& p : ring) xy.insert(xy.end(), {p.x, p.y});
                    curve_points.push_back(xy.size() / 2);
                    weights.push_back(oriented ? weight : int8_t(-weight));
                }
            }
        }
        row_curves.push_back(curve_points.size() - 1);
    }
    uint64_t rows() const { return row_curves.size() - 1; }
};

Outcome run(const Column& c, uint32_t operation, const ru::Options& options) {
    DeviceArray<double> xy(c.xy);
    DeviceArray<uint64_t> offsets(c.curve_points), rows(c.row_curves);
    DeviceArray<int8_t> weights(c.weights);
    return union_under(xy.data, c.xy.size() / 2, offsets.data, c.curve_points.size() - 1,
                       rows.data, c.rows(), nullptr, weights.data, ov::rule_of(operation),
                       options);
}

bool boxes_disjoint(const Geometry& a, const Geometry& b) {
    auto box = [](const Geometry& g) {
        double b[4] = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        for (const auto& part : g.parts)
            for (const auto& ring : part)
                for (const auto& p : ring) {
                    b[0] = std::min(b[0], p.x), b[1] = std::min(b[1], p.y);
                    b[2] = std::max(b[2], p.x), b[3] = std::max(b[3], p.y);
                }
        return std::make_tuple(b[0], b[1], b[2], b[3]);
    };
    const auto [ax0, ay0, ax1, ay1] = box(a);
    const auto [bx0, by0, bx1, by1] = box(b);
    return ax0 > bx1 || bx0 > ax1 || ay0 > by1 || by0 > ay1;
}

struct Case {
    std::string name;
    std::vector<Polygon> a, b;
    std::map<std::string, std::vector<Polygon>> expected;
    bool reference_defect;
    bool retried;
};

// The fixture rows the geometry oracle answers by its overlay (the SQL oracle answers EMPTY
// operands and disjoint boxes itself).
std::vector<Case> geos_cases() {
    std::vector<Case> out;
    const auto defects = overlay_tolerance::reference_defects(CUGEO_GEOMETRY_CUDA_SOURCE_DIR);
    for (const auto& row : read_tsv(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                    "/tests/geometry/fixtures/geometry-overlay-order.tsv")) {
        const auto a = parse_wkb_hex(row.at("a_wkb")), b = parse_wkb_hex(row.at("b_wkb"));
        if (a.empty() || b.empty() || boxes_disjoint(a, b)) continue;
        Case c{row.at("name"), polygons_of(a), polygons_of(b), {},
               defects.count(row.at("name")) != 0, overlay_tolerance::retried(row.at("name"))};
        for (const char* op : {"union", "symdifference"})
            c.expected[op] = polygons_of(parse_wkb_hex(row.at(op)));
        out.push_back(std::move(c));
    }
    return out;
}

const std::pair<const char*, uint32_t> kOps[] = {{"union", ov::kUnion},
                                                 {"symdifference", ov::kSymDifference}};

// Rows `order` of the cases in one column; with `invalid`, an overlapping
// pair of squares (a depth no valid operands produce) before every case.
// Under Options::renode a retried case is the retry's answer; without it,
// a dropped row (kDropRows), as its floating attempt is refused.
int check_column(const std::vector<Case>& cases, const std::vector<size_t>& order,
                 const ru::Options& options, bool invalid, const char* label) {
    int failures = 0, exact = 0, within = 0, checked = 0, defect = 0;
    double largest = 0.0;
    const Polygon square{{{0, 0}, {0, 2}, {2, 2}, {2, 0}, {0, 0}}};
    const Polygon shifted{{{1, 1}, {1, 3}, {3, 3}, {3, 1}, {1, 1}}};
    for (const auto& [op, code] : kOps) {
        Column column;
        for (size_t i : order) {
            if (invalid) column.add_row({square, shifted}, {square});
            column.add_row(cases[i].a, cases[i].b);
        }
        const auto got = run(column, code, options);
        if (got.result.exceeds_points || (invalid ? got.result.failed_row != 0
                                                  : got.result.failure != ru::kNone)) {
            std::cerr << label << " " << op << ": engine failure " << got.result.failure
                      << " at row " << got.result.failed_row << "\n";
            ++failures;
            continue;
        }
        // The run in ranges of rows when max_points is lowered.
        if (options.max_points < ru::Options{}.max_points && got.result.ranges < 2) {
            std::cerr << label << " " << op << ": one range\n";
            ++failures;
        }
        for (size_t k = 0; k < order.size(); ++k) {
            const size_t row = invalid ? 2 * k + 1 : k;
            const Case& c = cases[order[k]];
            if (invalid && got.rows[2 * k].first != CUGEO_GEOMETRY_CUDA_NULL) {
                ++failures;
                std::cerr << label << " " << op << " " << c.name << ": invalid row not NULL\n";
            }
            if (c.reference_defect) {
                ++defect;
                continue;
            }
            ++checked;
            if (c.retried && options.renode == ru::Renode::kNone) {
                if (got.rows[row].first != CUGEO_GEOMETRY_CUDA_NULL) {
                    ++failures;
                    std::cerr << label << " " << op << " " << c.name
                              << ": floating attempt not refused\n";
                }
                continue;
            }
            if (identical(c.expected.at(op), got.rows[row].second)) {
                ++exact;
                continue;
            }
            overlay_tolerance::Operands operands;
            operands.add(c.a);
            operands.add(c.b);
            if (c.retried) operands.snapped(overlay_tolerance::boundary_length(c.expected.at(op)));
            const auto diff = overlay_tolerance::compare_in_order(
                c.expected.at(op), got.rows[row].second, operands, &largest);
            if (diff.empty()) {
                ++within;
                continue;
            }
            if (++failures <= 20)
                std::cerr << label << " " << op << " " << c.name << ": not GEOS's answer ("
                          << diff << ")"
                          << (canonical(c.expected.at(op)) == canonical(got.rows[row].second)
                                  ? " (same polygons)"
                                  : "")
                          << "\n";
        }
    }
    std::printf("%s: %d of %d rows exact, %d in order with computed vertices within 4 eps x S "
                "(largest %.2g S), %d reference-defect rows not compared\n",
                label, exact, checked, within, largest, defect);
    return failures;
}

int geos_order() {
    const auto cases = geos_cases();
    std::vector<size_t> forward(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) forward[i] = i;
    const std::vector<size_t> reversed(forward.rbegin(), forward.rend());
    ru::Options options;
    options.ordering = OrderingPolicy::kReferenceOrder;
    options.renode = ru::Renode::kSnapRounding;
    int failures = check_column(cases, forward, options, false, "reference order");
    failures += check_column(cases, reversed, options, false, "reference order, reversed rows");
    ru::Options ranges = options;
    ranges.max_points = 2048;
    failures += check_column(cases, forward, ranges, false, "reference order, row ranges");
    ru::Options drop = options;
    drop.renode = ru::Renode::kNone;
    drop.on_failure = ru::OnFailure::kDropRows;
    failures += check_column(cases, forward, drop, true, "reference order, invalid rows dropped");
    return failures;
}

// Both policies' outputs of the same curves: the same polygons.
int differential(const char* label, const std::vector<Outcome>& edge,
                 const std::vector<Outcome>& reference_order) {
    int failures = 0, rows = 0, reordered = 0;
    for (size_t k = 0; k < edge.size(); ++k) {
        if (edge[k].result.failure != reference_order[k].result.failure) {
            ++failures;
            std::cerr << label << " case " << k << ": failures differ\n";
            continue;
        }
        for (size_t r = 0; r < edge[k].rows.size(); ++r, ++rows) {
            const auto& a = edge[k].rows[r];
            const auto& b = reference_order[k].rows[r];
            if (a.first != b.first || canonical(a.second) != canonical(b.second)) {
                if (++failures <= 20) std::cerr << label << " case " << k << ": polygons differ\n";
            } else if (!identical(a.second, b.second)) {
                ++reordered;
            }
        }
    }
    std::printf("%s: %d rows the same polygons (%d in another order)\n", label, rows - failures,
                reordered);
    return failures;
}

int policy_differential() {
    ru::Options edge, reference_order;
    reference_order.ordering = OrderingPolicy::kReferenceOrder;
    std::vector<Outcome> a, b;
    for (const auto& c : geos_cases())
        for (const auto& [op, code] : kOps) {
            Column column;
            column.add_row(c.a, c.b);
            a.push_back(run(column, code, edge));
            b.push_back(run(column, code, reference_order));
        }
    int failures = differential("policies on the order fixture", a, b);
    a.clear(), b.clear();
    for (const auto& c :
         read_tsv(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/region-union-oracle.tsv")) {
        const auto input = parse_wkb_hex(c.at("input_wkb"));
        a.push_back(union_of_polygons(input.parts, {}, 1, edge));
        b.push_back(union_of_polygons(input.parts, {}, 1, reference_order));
    }
    failures += differential("policies on the union oracle", a, b);
    a.clear(), b.clear();
    for (const auto& c : read_tsv(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                  "/tests/geometry/fixtures/region-overlay-oracle.tsv")) {
        std::vector<Polygon> pair = polygons_of(parse_wkb_hex(c.at("a_wkb")));
        const size_t left = pair.size();
        for (const auto& p : polygons_of(parse_wkb_hex(c.at("b_wkb")))) pair.push_back(p);
        std::vector<int8_t> minus(pair.size(), 1);
        for (size_t k = left; k < pair.size(); ++k) minus[k] = -1;
        a.push_back(union_of_polygons(pair, {}, 2, edge));
        b.push_back(union_of_polygons(pair, {}, 2, reference_order));
        a.push_back(union_of_polygons(pair, minus, 1, edge));
        b.push_back(union_of_polygons(pair, minus, 1, reference_order));
    }
    failures += differential("policies on the overlay oracle", a, b);
    return failures;
}

}  // namespace

int main() {
    try {
        int failures = geos_order();
        failures += policy_differential();
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("region union ordering: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
