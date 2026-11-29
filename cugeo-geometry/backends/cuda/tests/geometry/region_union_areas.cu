// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the region union's area output (OutputSink::row_areas) and the
// paired area check's operand areas (contracts/region-union.md, "Area
// output"): every row's area equals, bit for bit, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA
// of the column the same run writes (the shipped row measure,
// region_row_measure.cuh), and the operand areas those of each side's
// polygons; each lies within the tolerance B (exact_area::bound) of the exact area of
// its polygons (exact_area::of), the independent oracle. Inputs: the overlay
// order fixture's pairs under every operation, with invalid, EMPTY and NULL
// rows; the union and overlay oracles' inputs; rows at both ends of the
// binary64 range. Runs: both ordering policies, whole and in row ranges,
// stopping and dropping failing rows.
// Does not own: agreement with the reference (tests/sdk/geometry_overlay.cpp)
// or the overlay operation's areas (tests/sdk/region_pair_area.cpp).

#include "region_union_harness.hpp"
#include "cugeo/geometry/cuda/api.h"
#include "src/device/region_overlay.h"
#include "src/device/region_union_internal.cuh"
#include "src/geometry/region_row_measure.cuh"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

namespace {

using namespace union_harness;
namespace ov = cugeo_geometry_cuda::overlay;

uint64_t bits(double v) {
    uint64_t b;
    std::memcpy(&b, &v, 8);
    return b;
}

// Rows of weighted polygons (each polygon's rings with their interior on the
// right, as rows_under builds them) plus a per-row state.
struct Column {
    std::vector<double> xy;
    std::vector<uint64_t> curve_points{0}, row_curves{0};
    std::vector<int8_t> weights;
    std::vector<uint8_t> states;
    void add(const std::vector<Polygon>& polygons, const std::vector<int8_t>& polygon_weights,
             uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        std::vector<Polygon> stored;
        for (size_t k = 0; k < polygons.size(); ++k) {
            stored.emplace_back();
            for (size_t i = 0; i < polygons[k].size(); ++i) {
                Ring ring = polygons[k][i];
                const bool ccw = ring_area(ring) > 0;
                if (ccw == (i == 0)) std::reverse(ring.begin(), ring.end());
                for (const auto& p : ring) xy.insert(xy.end(), {p.x, p.y});
                curve_points.push_back(xy.size() / 2);
                weights.push_back(polygon_weights.empty() ? 1 : polygon_weights[k]);
                roles.push_back(i == 0 ? ru::RingRole::kShell : ru::RingRole::kHole);
                stored.back().push_back(std::move(ring));
            }
        }
        row_curves.push_back(curve_points.size() - 1);
        states.push_back(state);
        middle.push_back(curve_points.size() - 1);
        sides.push_back({stored, {}});
    }
    // A pair of operands with the overlay's weights.
    void add_pair(const std::vector<Polygon>& a, const std::vector<Polygon>& b) {
        std::vector<Polygon> polygons = a;
        polygons.insert(polygons.end(), b.begin(), b.end());
        std::vector<int8_t> w(a.size(), ov::kLeftWeight);
        w.insert(w.end(), b.size(), ov::kRightWeight);
        add(polygons, w);
        middle.back() -= row_rings(b);
        auto& stored = sides.back();
        stored[1].assign(stored[0].begin() + a.size(), stored[0].end());
        stored[0].resize(a.size());
    }
    uint64_t rows() const { return states.size(); }
    // Per row: the first curve of operand b (every curve before it is a's),
    // and the polygons of a and of b; per curve its role.
    std::vector<uint64_t> middle;
    std::vector<std::array<std::vector<Polygon>, 2>> sides;
    std::vector<ru::RingRole> roles;

  private:
    static uint64_t row_rings(const std::vector<Polygon>& polygons) {
        uint64_t n = 0;
        for (const auto& polygon : polygons) n += polygon.size();
        return n;
    }
};

__global__ void measure_rings_kernel(cugeo_geometry_cuda::geometry::RegionView regions,
                                     cugeo_geometry_cuda::geometry::RingArea* ring_area) {
    const unsigned lane = threadIdx.x & 31;
    for (uint64_t ring = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         ring < regions.rings; ring += (uint64_t(gridDim.x) * blockDim.x) >> 5) {
        const auto area = cugeo_geometry_cuda::geometry::warp_region_ring_area(regions, ring, lane);
        if (lane == 0) ring_area[ring] = area;
    }
}

__global__ void measure_rows_kernel(cugeo_geometry_cuda::geometry::RegionView regions,
                                    const cugeo_geometry_cuda::geometry::RingArea* ring_area, double* areas) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < regions.rows;
         row += uint64_t(gridDim.x) * blockDim.x)
        areas[row] = cugeo_geometry_cuda::geometry::row_area(
            regions, row, ring_area + cugeo_geometry_cuda::geometry::area_rings(regions, row).begin);
}

// The shipped row measure (region_row_measure.cuh) of each row of polygons.
std::vector<double> measured_areas(const std::vector<std::vector<Polygon>>& rows_of_polygons) {
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::vector<uint8_t> families;
    for (const auto& polygons : rows_of_polygons) {
        for (const auto& polygon : polygons) {
            for (const auto& ring : polygon) {
                for (const auto& p : ring) coordinates.insert(coordinates.end(), {p.x, p.y, 0, 0});
                ring_coordinates.push_back(coordinates.size() / 4);
            }
            part_rings.push_back(ring_coordinates.size() - 1);
        }
        row_parts.push_back(part_rings.size() - 1);
        families.push_back(polygons.size() == 1 ? 3 : 6);
    }
    const uint64_t rows = families.size();
    if (!rows) return {};
    DeviceArray<double> d_coordinates(coordinates), areas(size_t{rows});
    DeviceArray<uint64_t> d_row_parts(row_parts), d_part_rings(part_rings),
        d_ring_coordinates(ring_coordinates);
    DeviceArray<uint8_t> d_families(families);
    cugeo_geometry_cuda::geometry::GeometryColumn column{d_coordinates.data, d_row_parts.data,
                                           d_part_rings.data, d_ring_coordinates.data, nullptr,
                                           d_families.data, nullptr, rows,
                                           part_rings.size() - 1, ring_coordinates.size() - 1,
                                           coordinates.size() / 4};
    const cugeo_geometry_cuda::geometry::RegionView regions(column);
    DeviceArray<cugeo_geometry_cuda::geometry::RingArea> ring_area(size_t{regions.rings});
    const auto ring_blocks = std::max<uint64_t>(1, (regions.rings + 7) / 8);
    measure_rings_kernel<<<unsigned(ring_blocks), 256>>>(regions, ring_area.data);
    measure_rows_kernel<<<unsigned((rows + 255) / 256), 256>>>(regions, ring_area.data,
                                                              areas.data);
    checked(cudaDeviceSynchronize(), "row measure");
    return DeviceView<double>{areas.data}.host(rows);
}

// The shipped row measure of each row of a geometry run (NULL rows 0).
std::vector<double> measured_areas(const Outcome& geometry) {
    std::vector<std::vector<Polygon>> rows;
    for (const auto& [state, polygons] : geometry.rows) rows.push_back(polygons);
    return measured_areas(rows);
}

// detail::operand_areas of the column's pairs, against the row measure of
// each side's polygons (bit for bit) and their exact areas (within B); a
// NULL row's are 0.
int compare_operands(const char* label, const Column& c) {
    DeviceArray<double> xy(c.xy), areas(size_t{2 * c.rows()});
    DeviceArray<uint64_t> offsets(c.curve_points), rows(c.row_curves), middle(c.middle);
    DeviceArray<uint8_t> states(c.states);
    DeviceArray<ru::RingRole> roles(c.roles);
    const ru::Curves curves{xy.data, offsets.data, rows.data, nullptr, states.data, c.rows(),
                            c.curve_points.size() - 1, c.xy.size() / 2};
    TestWorkspace ws;
    checked(cudaError_t(cugeo_geometry_cuda::region_union::detail::operand_areas(
                curves, ru::OperandLayout{middle.data, roles.data}, areas.data, ws)),
            "operand_areas");
    checked(cudaDeviceSynchronize(), "operand areas");
    const auto got = DeviceView<double>{areas.data}.host(2 * c.rows());
    std::vector<std::vector<Polygon>> side_rows;
    for (const auto& side : c.sides) side_rows.insert(side_rows.end(), {side[0], side[1]});
    const auto measured = measured_areas(side_rows);
    int failures = 0;
    for (uint64_t k = 0; k < 2 * c.rows(); ++k) {
        const bool null = c.states[k / 2] == CUGEO_GEOMETRY_CUDA_NULL;
        const auto& polygons = c.sides[k / 2][k % 2];
        const double want = null ? 0.0 : measured[k];
        const bool exact = null || std::fabs(got[k] - exact_area::of(polygons)) <=
                                       exact_area::bound(polygons);
        if (bits(got[k]) != bits(want) || !exact) {
            if (++failures <= 10)
                std::cerr << label << ": operand area " << k << " " << got[k] << " vs "
                          << want << " (row measure), exact " << exact_area::of(polygons)
                          << "\n";
        }
    }
    return failures;
}

Outcome run(const Column& c, const ru::Rule& rule, const ru::Options& options, bool areas) {
    DeviceArray<double> xy(c.xy);
    DeviceArray<uint64_t> offsets(c.curve_points), rows(c.row_curves);
    DeviceArray<int8_t> weights(c.weights);
    DeviceArray<uint8_t> states(c.states);
    return union_under(xy.data, c.xy.size() / 2, offsets.data, c.curve_points.size() - 1,
                       rows.data, c.rows(), states.data, weights.data, rule, options, false,
                       areas);
}

// One column under one rule and options: the area run against ST_Area of
// the geometry run.
int compare(const char* label, const Column& c, const ru::Rule& rule,
            const ru::Options& options, uint64_t* rows_checked) {
    const Outcome geometry = run(c, rule, options, false);
    const Outcome area = run(c, rule, options, true);
    int failures = 0;
    auto bad = [&](const std::string& what) {
        if (++failures <= 10) std::cerr << label << ": " << what << "\n";
    };
    const auto& g = geometry.result;
    const auto& a = area.result;
    if (g.failure != a.failure || g.failed_row != a.failed_row ||
        g.failed_stage != a.failed_stage || g.exceeds_points != a.exceeds_points)
        bad("failure differs");
    if (options.max_points < ru::Options{}.max_points && a.ranges < 2) bad("one range");
    const bool output = g.failure == ru::kNone || options.on_failure == ru::OnFailure::kDropRows;
    if (!output) return failures;
    if (g.totals.parts != a.totals.parts || g.totals.rings != a.totals.rings ||
        g.totals.vertices != a.totals.vertices || g.family_mask != a.family_mask)
        bad("totals or families differ");
    const auto measured = measured_areas(geometry);
    for (uint64_t row = 0; row < c.rows(); ++row) {
        ++*rows_checked;
        const auto& [state, polygons] = geometry.rows[row];
        const double expected = state == CUGEO_GEOMETRY_CUDA_NULL ? 0.0 : measured[row];
        if (bits(area.areas[row]) != bits(expected))
            bad("row " + std::to_string(row) + " area " + std::to_string(area.areas[row]) +
                " vs the row measure's " + std::to_string(expected));
        const double exact = state == CUGEO_GEOMETRY_CUDA_NULL ? 0.0 : exact_area::of(polygons);
        if (!(std::fabs(area.areas[row] - exact) <= exact_area::bound(polygons)))
            bad("row " + std::to_string(row) + " area " + std::to_string(area.areas[row]) +
                " outside the bound of the exact area " + std::to_string(exact));
        // A NULL row is a failed one or a NULL input.
        const bool failed = area.statuses[row] != ru::kRowOk;
        if ((state == CUGEO_GEOMETRY_CUDA_NULL) != (failed || c.states[row] == CUGEO_GEOMETRY_CUDA_NULL))
            bad("row " + std::to_string(row) + " status");
    }
    return failures;
}

// Every column under the option variants.
int sweep(const char* name, const Column& c, const ru::Rule& rule, uint64_t* rows_checked) {
    int failures = 0;
    for (auto ordering : {ru::OrderingPolicy::kEdgeOrder, ru::OrderingPolicy::kReferenceOrder}) {
        const char* policy = ordering == ru::OrderingPolicy::kEdgeOrder ? "edge" : "reference";
        ru::Options whole;
        whole.ordering = ordering;
        ru::Options ranges = whole;
        ranges.max_points = 2048;
        ru::Options dropped = whole;
        dropped.on_failure = ru::OnFailure::kDropRows;
        ru::Options dropped_ranges = ranges;
        dropped_ranges.on_failure = ru::OnFailure::kDropRows;
        const std::string base = std::string(name) + " (" + policy;
        failures += compare((base + ")").c_str(), c, rule, whole, rows_checked);
        if (c.xy.size() / 2 > 4096)
            failures += compare((base + ", ranges)").c_str(), c, rule, ranges, rows_checked);
        failures += compare((base + ", drop)").c_str(), c, rule, dropped, rows_checked);
        if (c.xy.size() / 2 > 4096)
            failures += compare((base + ", drop, ranges)").c_str(), c, rule, dropped_ranges,
                                rows_checked);
    }
    return failures;
}

// Rows that are not plain answers: an overlapping pair of squares (a depth
// no valid operands produce), a row without curves, a NULL row.
void add_specials(Column& c) {
    const Polygon square{{{0, 0}, {0, 2}, {2, 2}, {2, 0}, {0, 0}}};
    const Polygon shifted{{{1, 1}, {1, 3}, {3, 3}, {3, 1}, {1, 1}}};
    c.add({square, shifted, square},
          {ov::kLeftWeight, ov::kLeftWeight, ov::kRightWeight});
    c.add({}, {});
    c.add({square}, {ov::kLeftWeight}, CUGEO_GEOMETRY_CUDA_NULL);
}

// Rows at the ends of the binary64 range: a rectangle at origin
// (2^700, 2^400) with sides (2^648, 2^348), whose shoelace products
// overflow while its area, 2^996, does not (ST_Area agrees); and
// sixteen disjoint squares of side 2^-538, each of area 2^-1076, below the
// least subnormal, together 2^-1072.
int range_controls(uint64_t* rows_checked) {
    const double x = 0x1p700, y = 0x1p400, w = 0x1p648, h = 0x1p348;
    const std::vector<Polygon> rectangle{{{{x, y}, {x, y + h}, {x + w, y + h}, {x + w, y}, {x, y}}}};
    std::vector<Polygon> squares;
    const double side = 0x1p-538;
    for (int k = 0; k < 16; ++k) {
        const double left = 4 * k * side;
        squares.push_back({{{left, 0}, {left, side}, {left + side, side}, {left + side, 0}, {left, 0}}});
    }
    int failures = 0;
    auto expect = [&](bool ok, const char* what) {
        if (!ok) {
            ++failures;
            std::cerr << "range controls: " << what << "\n";
        }
    };
    expect(exact_area::of(rectangle) == 0x1p996, "rectangle's exact area is not 2^996");
    expect(std::isfinite(exact_area::bound(rectangle)), "rectangle's bound is not finite");
    expect(exact_area::of(squares) == 0x1p-1072, "squares' exact area is not 2^-1072");
    expect(exact_area::bound(squares) >= 0x1p-1072, "squares' bound excludes an area of 0");
    Column c;
    c.add(rectangle, {});
    c.add(squares, {});
    failures += sweep("binary64 range", c, at_least(1), rows_checked);
    failures += compare_operands("binary64 range", c);
    return failures;
}

}  // namespace

int main() {
    try {
        int failures = 0;
        uint64_t rows = 0;
        const std::string dir = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/";
        // The overlay order fixture: every operation's rule over the pairs.
        Column pairs, pairs_special;
        for (const auto& row : read_tsv(dir + "geometry-overlay-order.tsv")) {
            const auto a = parse_wkb_hex(row.at("a_wkb")), b = parse_wkb_hex(row.at("b_wkb"));
            pairs.add_pair(polygons_of(a), polygons_of(b));
            pairs_special.add_pair(polygons_of(a), polygons_of(b));
            if (pairs_special.rows() % 16 == 0) add_specials(pairs_special);
        }
        for (uint32_t op : {ov::kIntersection, ov::kDifference, ov::kUnion, ov::kSymDifference}) {
            const std::string name = "order fixture op " + std::to_string(op);
            failures += sweep(name.c_str(), pairs, ov::rule_of(op), &rows);
            failures += sweep((name + " with invalid, empty and NULL rows").c_str(),
                              pairs_special, ov::rule_of(op), &rows);
        }
        // The union oracle: one row per input under depth >= 1.
        Column unions;
        for (const auto& row : read_tsv(dir + "region-union-oracle.tsv"))
            unions.add(parse_wkb_hex(row.at("input_wkb")).parts, {});
        failures += sweep("union oracle", unions, at_least(1), &rows);
        // The overlay oracle's pairs, intersected.
        Column overlay;
        for (const auto& row : read_tsv(dir + "region-overlay-oracle.tsv"))
            overlay.add_pair(polygons_of(parse_wkb_hex(row.at("a_wkb"))),
                             polygons_of(parse_wkb_hex(row.at("b_wkb"))));
        add_specials(overlay);
        failures += sweep("overlay oracle", overlay, ov::rule_of(ov::kIntersection), &rows);
        failures += range_controls(&rows);
        failures += compare_operands("order fixture", pairs_special);
        failures += compare_operands("union oracle", unions);
        failures += compare_operands("overlay oracle", overlay);
        // Stopped runs: the area run fails at the same row and check.
        ru::Options stop;
        failures += compare("order fixture, stopped", pairs_special,
                            ov::rule_of(ov::kIntersection), stop, &rows);
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("region union areas: %llu rows equal ST_Area of the column bit for bit\n",
                    static_cast<unsigned long long>(rows));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
