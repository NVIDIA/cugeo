// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// SQL spatial extension 3.6.4 / linked geometry library 3.14.1 answers are
// stored in geometry-overlay-constant-oracle.tsv. The large constant operand
// may be charged once, never per row: only nearby rings enter each overlay.
#include "tests/geometry/overlay_tolerance.hpp"
#include "tests/sdk/overlay_fixture.hpp"

#include <cstdio>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace overlay_fixture;

constexpr int kCells = 230, kNearCells = 60;
constexpr uint64_t kRows = 1024, kMoreRows = 8192;

struct Case {
    std::string name, a;  // a: WKB hex, empty for NULL
    std::map<std::string, Row> op;
};

Geometry constant_operand(int cells) {
    Geometry g;
    g.family = 6;
    for (int y = 0; y < cells; ++y)
        for (int x = 0; x < cells; ++x) {
            const double x0 = 2.0 * x, y0 = 2.0 * y;
            g.parts.push_back({{{x0, y0}, {x0, y0 + 1}, {x0 + 1, y0 + 1}, {x0 + 1, y0}, {x0, y0}}});
        }
    return g;
}

bool same_rings(const std::vector<Ring>& a, const std::vector<Ring>& b) {
    return overlay_tolerance::identical({a}, {b});
}

int run(Fixture& f, const std::vector<Case>& cases, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
        const Geometry& b, const std::string& operation, uint64_t n, uint64_t& scratch) {
    std::vector<uint64_t> left_rows(n), right_rows(n, 0);
    for (uint64_t i = 0; i < n; ++i) left_rows[i] = i % cases.size();
    const uint32_t code = operation == "intersection" ? CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION
                                                      : CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE;
    std::vector<uint8_t> contacts;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    Handle out;
    check(f.overlay(left, right, code, &left_rows, &right_rows, n, &contacts, out, 4326, &stats),
          f.diagnostic);
    scratch = stats.scratch_bytes;
    int failures = 0;
    if (scratch == 0) ++failures, std::cerr << operation << ": scratch_bytes not reported\n";
    const auto rows = f.rows(out.value);
    const auto areas = f.measure<double>(out.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, n);
    const auto npoints = f.measure<int32_t>(out.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, n);
    std::vector<overlay_tolerance::Operands> operands(cases.size());
    for (size_t k = 0; k < cases.size(); ++k) {
        if (!cases[k].a.empty()) operands[k].add(polygons_of(parse_wkb_hex(cases[k].a)));
        operands[k].add(b.parts);
    }
    for (uint64_t i = 0; i < n; ++i) {
        const Case& c = cases[left_rows[i]];
        const Row& e = c.op.at(operation);
        const auto name = operation + " " + c.name + " (row " + std::to_string(i) + ")";
        if (e.at("outcome") == "null") {
            if (rows.states[i] != 0) ++failures, std::cerr << name << ": not NULL\n";
            continue;
        }
        const bool has_contacts = e.at("contacts") == "true";
        if (contacts[i] != uint8_t(has_contacts))
            ++failures, std::cerr << name << ": contacts " << int(contacts[i]) << "\n";
        const auto expected = polygons_of(parse_wkb_hex(e.at("polygonal_wkb")));
        const auto got = rows.polygons(i);
        const auto& ops = operands[left_rows[i]];
        const auto diff = overlay_tolerance::compare_in_order(expected, got, ops);
        if (!diff.empty()) {
            ++failures, std::cerr << name << ": " << diff << "\n";
            continue;
        }
        const double area = std::stod(e.at("area"));
        if (!overlay_tolerance::area_within(
                areas[i], area, ops, overlay_tolerance::identical(expected, got) ? &got : nullptr))
            ++failures, std::cerr << name << ": area " << std::setprecision(17) << areas[i]
                                  << " vs " << area << "\n";
        if (!has_contacts) {
            if (npoints[i] != std::stoi(e.at("npoints")))
                ++failures, std::cerr << name << ": npoints " << npoints[i] << "\n";
            if ((rows.states[i] == 1) != (e.at("is_empty") == "true"))
                ++failures, std::cerr << name << ": emptiness\n";
        }
    }
    std::printf("%s: %llu rows, scratch %llu bytes, %d failures\n", operation.c_str(),
                (unsigned long long)n, (unsigned long long)scratch, failures);
    return failures;
}

}  // namespace

int main() {
    try {
        Row constant;
        std::vector<Case> cases;
        for (const auto& row : read_tsv(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                        "/tests/geometry/fixtures/geometry-overlay-constant-oracle.tsv")) {
            if (row.at("name") == "constant") {
                constant = row;
                continue;
            }
            if (cases.empty() || cases.back().name != row.at("name"))
                cases.push_back({row.at("name"), row.at("a_wkb"), {}});
            cases.back().op[row.at("operation")] = row;
        }
        expect(!constant.empty() && cases.size() > 1, "the fixture lacks the operand or cases");

        const Geometry b = constant_operand(kCells), near = constant_operand(kNearCells);
        expect(same_rings(b.parts.front(), parse_wkb_hex(constant.at("a_wkb")).parts.front()) &&
                   same_rings(b.parts.back(),
                              parse_wkb_hex(constant.at("polygonal_wkb")).parts.front()),
               "the operand's first or last member differs from the generator's");
        HostColumn bh, nh;
        bh.add(b);
        nh.add(near);
        const uint64_t b_bytes = bh.coordinates.size() * sizeof(double);
        HostColumn lh;
        for (const auto& c : cases) {
            if (c.a.empty()) lh.add_null();
            else lh.add(parse_wkb_hex(c.a));
        }

        Fixture f;
        const Handle right = f.upload(bh), small = f.upload(nh);
        const Handle left = f.upload(lh);
        const auto b_area = f.measure<double>(right.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, 1);
        const auto b_points = f.measure<int32_t>(right.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, 1);
        expect(b_area[0] == std::stod(constant.at("area")) &&
                   b_points[0] == std::stoi(constant.at("npoints")),
               "the operand's area or point count differs from the generator's");

        int failures = 0;
        for (const std::string operation : {"intersection", "difference"}) {
            uint64_t grown[2]{};
            for (int large = 0; large < 2; ++large) {
                cugeo_geometry_cuda_geometry* operand = large ? right.value : small.value;
                const Geometry& g = large ? b : near;
                uint64_t scratch = 0, more = 0;
                failures += run(f, cases, left.value, operand, g, operation, kRows, scratch);
                failures += run(f, cases, left.value, operand, g, operation, kMoreRows, more);
                grown[large] = more > scratch ? more - scratch : 0;
            }
            std::printf("%s: scratch grew %llu bytes over %llu added rows against %d x %d "
                        "cells, %llu against %d x %d (%llu coordinate bytes)\n",
                        operation.c_str(), (unsigned long long)grown[0],
                        (unsigned long long)(kMoreRows - kRows), kNearCells, kNearCells,
                        (unsigned long long)grown[1], kCells, kCells,
                        (unsigned long long)b_bytes);
            if (grown[1] > grown[0] + b_bytes)
                ++failures, std::cerr << operation << ": scratch grows with the operand per row\n";
        }
        if (failures) {
            std::cerr << failures << " failures\n";
            return 1;
        }
        std::printf("geometry overlay against one large operand: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "geometry overlay against one large operand: " << e.what() << "\n";
        return 1;
    }
}
