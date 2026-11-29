// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Ring-order answers: Shapely 2.1.2 / linked geometry library 3.13.1, equal
// on these cases to SQL spatial extension 3.6.4 / linked library 3.14.1.
// Operand vertices are exact; crossings use overlay_tolerance.hpp. Areas
// allow 8 eps x S^2 plus B for the computed rings (exact_area.hpp).
// Captured reference-defect rings are not authorities.
// Usage: cugeo_geometry_cuda_sdk_geometry_overlay_order [fixture.tsv]
//        cugeo_geometry_cuda_sdk_geometry_overlay_order dump pairs.tsv out.tsv [reps]
// A refused dump batch is retried per row so refusals remain attributable.
#include "tests/geometry/exact_area.hpp"
#include "tests/geometry/overlay_tolerance.hpp"
#include "tests/sdk/overlay_fixture.hpp"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace overlay_fixture;

uint32_t code_of(const std::string& operation) {
    if (operation == "intersection") return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION;
    if (operation == "difference") return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE;
    if (operation == "union") return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION;
    return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_SYM_DIFFERENCE;
}

uint64_t bits(double v) {
    uint64_t b;
    std::memcpy(&b, &v, 8);
    return b;
}

// Little-endian hex of a 32-bit unsigned value and of a binary64.
void put_u32(std::string& out, uint32_t v) {
    char hex[9];
    std::snprintf(hex, sizeof hex, "%02x%02x%02x%02x", unsigned(v & 0xff), unsigned(v >> 8 & 0xff),
                  unsigned(v >> 16 & 0xff), unsigned(v >> 24));
    out += hex;
}

void put_f64(std::string& out, double v) {
    const uint64_t b = bits(v);
    put_u32(out, uint32_t(b));
    put_u32(out, uint32_t(b >> 32));
}

// Little-endian XY WKB of a Polygon: its ring count, then each ring's point
// count and points.
void put_polygon(std::string& out, const Polygon& polygon) {
    out += "01";
    put_u32(out, 3);
    put_u32(out, uint32_t(polygon.size()));
    for (const auto& ring : polygon) {
        put_u32(out, uint32_t(ring.size()));
        for (const auto& p : ring) {
            put_f64(out, p.x);
            put_f64(out, p.y);
        }
    }
}

// Little-endian XY WKB of a Polygon (family 3) or MultiPolygon (6) row.
std::string wkb_hex(uint8_t family, const std::vector<Polygon>& polygons) {
    std::string out;
    if (family == 3) {
        if (polygons.empty()) put_polygon(out, {});
        else put_polygon(out, polygons[0]);
        return out;
    }
    out += "01";
    put_u32(out, 6);
    put_u32(out, uint32_t(polygons.size()));
    for (const auto& polygon : polygons) put_polygon(out, polygon);
    return out;
}

struct Output {
    Rows rows;
    std::vector<double> areas;
    double ms = 0;
};

// One call over rows `selected` of both operands (row i of each).
cugeo_geometry_cuda_status overlay(Fixture& f, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
                     const std::string& operation, const std::vector<uint64_t>& selected,
                     Output& out) {
    std::vector<uint8_t> contacts;
    Handle result;
    checked(cudaDeviceSynchronize(), "sync");
    const auto t0 = std::chrono::steady_clock::now();
    const auto status = f.overlay(left, right, code_of(operation), &selected, &selected,
                                  selected.size(), &contacts, result);
    checked(cudaDeviceSynchronize(), "sync");
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                 .count();
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return status;
    out.rows = f.rows(result.value);
    out.areas = f.measure<double>(result.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, selected.size());
    return status;
}

int check_fixture(const std::string& path) {
    const auto cases = read_tsv(path);
    const auto defects = overlay_tolerance::reference_defects(CUGEO_GEOMETRY_CUDA_SOURCE_DIR);
    Fixture f;
    std::vector<std::string> a, b;
    for (const auto& c : cases) {
        a.push_back(c.at("a_wkb"));
        b.push_back(c.at("b_wkb"));
    }
    auto left = f.upload(a), right = f.upload(b);
    std::vector<uint64_t> forward(cases.size());
    for (uint64_t i = 0; i < cases.size(); ++i) forward[i] = i;
    const std::vector<uint64_t> reversed(forward.rbegin(), forward.rend());
    const std::vector<uint64_t>* orders[] = {&forward, &reversed};
    int failures = 0;
    for (const auto& operation : kOperations) {
        int exact = 0, within = 0, reported = 0, defect = 0;
        double largest = 0.0;
        for (const auto* selected : orders) {
            Output out;
            const auto status = overlay(f, left.value, right.value, operation, *selected, out);
            if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
                std::cerr << operation << ": refused (" << status << ") " << f.diagnostic.message
                          << "\n";
                ++failures;
                continue;
            }
            for (uint64_t i = 0; i < selected->size(); ++i) {
                const auto& c = cases[(*selected)[i]];
                if (defects.count(c.at("name"))) {
                    ++defect;
                    continue;
                }
                const auto expected = polygons_of(parse_wkb_hex(c.at(operation)));
                const auto got = out.rows.polygons(i);
                overlay_tolerance::Operands operands;
                operands.add(polygons_of(parse_wkb_hex(c.at("a_wkb"))));
                operands.add(polygons_of(parse_wkb_hex(c.at("b_wkb"))));
                if (overlay_tolerance::retried(c.at("name")))
                    operands.snapped(overlay_tolerance::boundary_length(expected));
                const auto diff =
                    overlay_tolerance::compare_in_order(expected, got, operands, &largest);
                const bool same = overlay_tolerance::identical(expected, got);
                const bool area = std::fabs(out.areas[i] - exact_area::of(expected)) <=
                                  operands.area_tolerance() + exact_area::bound(got);
                if (diff.empty() && area) {
                    ++(same ? exact : within);
                    continue;
                }
                ++failures;
                if (++reported <= 20)
                    std::cerr << operation << " " << c.at("name") << ": "
                              << (diff.empty() ? "area outside the tolerance" : diff) << "\n";
            }
        }
        std::printf("%s: %d of %zu rows exact, %d in order with computed vertices within "
                    "4 eps x S (largest %.2g S), %d reference-defect rows not compared\n",
                    operation.c_str(), exact, 2 * cases.size() - defect, within, largest, defect);
    }
    return failures;
}

// Every row's output for the dump: WKB hex ("" for NULL, "refused" when the
// SDK refuses the row alone) and its area bits.
int dump(const std::string& pairs, const std::string& path, int reps) {
    const auto rows = read_tsv(pairs);
    Fixture f(UINT64_C(20) << 30, UINT64_C(8) << 30);
    std::vector<std::string> a, b;
    for (const auto& r : rows) {
        a.push_back(r.at("left_wkb"));
        b.push_back(r.at("right_wkb"));
    }
    auto left = f.upload(a), right = f.upload(b);
    std::vector<uint64_t> all(rows.size());
    for (uint64_t i = 0; i < rows.size(); ++i) all[i] = i;
    std::ofstream out(path);
    out << "row\toperation\twkb\tarea_bits\n";
    for (const auto& operation : kOperations) {
        Output whole;
        std::vector<double> times;
        cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
        for (int rep = 0; rep < reps && status == CUGEO_GEOMETRY_CUDA_SUCCESS; ++rep) {
            status = overlay(f, left.value, right.value, operation, all, whole);
            times.push_back(whole.ms);
        }
        std::fprintf(stderr, "%s:", operation.c_str());
        for (double t : times) std::fprintf(stderr, " %.3f", t);
        std::fprintf(stderr, " ms%s\n", status == CUGEO_GEOMETRY_CUDA_SUCCESS ? "" : " (refused; row by row)");
        for (uint64_t i = 0; i < rows.size(); ++i) {
            Output one;
            const Output* source = &whole;
            uint64_t at = i;
            if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
                if (overlay(f, left.value, right.value, operation, {i}, one) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
                    out << i << "\t" << operation << "\trefused\t\n";
                    continue;
                }
                source = &one;
                at = 0;
            }
            const auto& r = source->rows;
            out << i << "\t" << operation << "\t";
            if (r.states[at] != 0) out << wkb_hex(r.families[at], r.polygons(at));
            char area[17];
            std::snprintf(area, sizeof(area), "%016" PRIx64, bits(source->areas[at]));
            out << "\t" << area << "\n";
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 4 && std::string(argv[1]) == "dump")
            return dump(argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 1);
        const std::string path =
            argc > 1 ? argv[1]
                     : std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                           "/tests/geometry/fixtures/geometry-overlay-order.tsv";
        const int failures = check_fixture(path);
        if (failures) {
            std::cerr << failures << " failures\n";
            return 1;
        }
        std::printf("geometry overlay order: every row within the contract\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
