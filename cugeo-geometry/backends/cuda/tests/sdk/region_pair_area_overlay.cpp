// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Overlap matches CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA of the intersection bit for bit.
// Q9 areas compare with captured answers within 2B (exact_area.hpp).

#include "overlay_fixture.hpp"
#include "tests/geometry/exact_area.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>

namespace {

using namespace overlay_fixture;

uint64_t bits(double v) {
    uint64_t b;
    std::memcpy(&b, &v, 8);
    return b;
}

std::vector<uint64_t> iota(uint64_t n) {
    std::vector<uint64_t> rows(n);
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

// Pairs a[i], b[i]: the pair areas against the overlay's intersection,
// measured. A batch the overlay refuses is compared pair by pair.
int differential(Fixture& f, const std::string& name, const std::vector<std::string>& a,
                 const std::vector<std::string>& b, uint64_t* compared) {
    int failures = 0;
    auto bad = [&](const std::string& what) {
        if (++failures <= 10) std::cerr << name << ": " << what << "\n";
    };
    const uint64_t n = a.size();
    Handle left = f.upload(a), right = f.upload(b);
    const auto rows = iota(n);
    const auto pairs = f.pair_areas(left.value, right.value, rows, rows);
    std::vector<uint8_t> contacts;
    Handle out;
    const auto overlaid = f.overlay(left.value, right.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION,
                                    &rows, &rows, n, &contacts, out);
    if (overlaid == CUGEO_GEOMETRY_CUDA_SUCCESS) {
        if (pairs.status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
            bad("pair areas refused what the overlay answers: " + pairs.message);
            return failures;
        }
        const auto areas = f.measure<double>(out.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, n);
        for (uint64_t i = 0; i < n; ++i, ++*compared)
            if (bits(pairs.overlap[i]) != bits(areas[i]) || !pairs.overlap_valid[i])
                bad("pair " + std::to_string(i));
        return failures;
    }
    // Pair by pair: the same answers, and the batch fails at the lowest
    // pair the overlay fails.
    uint64_t lowest = UINT64_MAX;
    for (uint64_t i = 0; i < n; ++i) {
        const std::vector<uint64_t> one{i};
        const auto pair = f.pair_areas(left.value, right.value, one, one);
        Handle single;
        std::vector<uint8_t> contact;
        if (f.overlay(left.value, right.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION, &one, &one, 1,
                      &contact, single) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
            const std::string reason = f.diagnostic.message;
            // An operand the overlay does not take: a lower-dimension one
            // bounds no area (+0); one with Z or M has its XY area.
            if (reason.find("not a Polygon or MultiPolygon") != std::string::npos) {
                if (pair.status != CUGEO_GEOMETRY_CUDA_SUCCESS || bits(pair.overlap[0]) != 0)
                    bad("pair " + std::to_string(i) + " lower-dimension area");
                ++*compared;
                continue;
            }
            if (reason.find("Z or M") != std::string::npos) continue;
            if (pair.status == CUGEO_GEOMETRY_CUDA_SUCCESS) bad("pair " + std::to_string(i) + " answered");
            if (lowest == UINT64_MAX) lowest = i;
            continue;
        }
        const double area = f.measure<double>(single.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, 1)[0];
        if (pair.status != CUGEO_GEOMETRY_CUDA_SUCCESS || bits(pair.overlap[0]) != bits(area))
            bad("pair " + std::to_string(i) + " alone");
        ++*compared;
    }
    const std::string at = "pair position " + std::to_string(lowest) + " ";
    if (lowest == UINT64_MAX ? pairs.status != CUGEO_GEOMETRY_CUDA_SUCCESS
                             : pairs.status == CUGEO_GEOMETRY_CUDA_SUCCESS ||
                                   pairs.message.find(at) == std::string::npos)
        bad("batch failure (lowest overlay failure " + at + "): " + pairs.message);
    std::cout << name << ": " << (lowest == UINT64_MAX ? "no" : "a") << " failing pair\n";
    return failures;
}

std::vector<std::string> column(const std::vector<Row>& rows, const char* name) {
    std::vector<std::string> out;
    for (const auto& row : rows) out.push_back(row.at(name));
    return out;
}

// A row (WKB hex, "" for NULL) with an EMPTY member: a part with no ring.
bool holds_empty_member(const std::string& hex) {
    if (hex.empty()) return false;
    const auto g = parse_wkb_hex(hex);
    return std::any_of(g.parts.begin(), g.parts.end(), [](const auto& p) { return p.empty(); });
}

int fixtures(Fixture& f, uint64_t* compared) {
    const std::string dir = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/";
    int failures = 0;
    for (const char* file : {"geometry-overlay-order.tsv", "region-overlay-oracle.tsv"}) {
        const auto rows = read_tsv(dir + file);
        failures += differential(f, file, column(rows, "a_wkb"), column(rows, "b_wkb"), compared);
    }
    std::vector<std::string> a_members, b_members;
    for (const auto& row : read_tsv(dir + "geometry-overlay-oracle.tsv")) {
        const auto &a = row.at("a_wkb"), &b = row.at("b_wkb");
        if (row.at("operation") != "intersection" ||
            !(holds_empty_member(a) || holds_empty_member(b)))
            continue;
        a_members.push_back(a);
        b_members.push_back(b);
    }
    expect(!a_members.empty(), "the overlay oracle lists operands with EMPTY members");
    failures += differential(f, "geometry-overlay-oracle.tsv EMPTY members", a_members, b_members,
                             compared);
    // Q9 compares the stored area over matching rings within 2B.
    const auto q9 = read_tsv(dir + "spatialbench-q9-sf1.tsv");
    const auto a = column(q9, "left_wkb"), b = column(q9, "right_wkb");
    failures += differential(f, "spatialbench-q9-sf1", a, b, compared);
    Handle left = f.upload(a), right = f.upload(b);
    const auto rows = iota(a.size());
    const auto pairs = f.pair_areas(left.value, right.value, rows, rows);
    expect(pairs.status == CUGEO_GEOMETRY_CUDA_SUCCESS && pairs.overlap.size() == 37, "Q9 pair areas");
    std::vector<uint8_t> contacts;
    Handle out;
    expect(f.overlay(left.value, right.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION, &rows, &rows,
                     rows.size(), &contacts, out) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "Q9 intersections");
    const auto rings = f.rows(out.value);
    for (uint64_t i = 0; i < rows.size(); ++i) {
        uint64_t expected = 0;
        const auto& hex = q9[i].at("overlap_bits_le");
        for (int k = 7; k >= 0; --k) expected = expected << 8 | std::stoull(hex.substr(2 * k, 2), nullptr, 16);
        double recorded;
        std::memcpy(&recorded, &expected, sizeof recorded);
        if (!(std::fabs((long double)pairs.overlap[i] - recorded) <=
              2 * exact_area::bound(rings.polygons(i))))
            ++failures, std::cerr << "Q9 pair " << i << " is not within 2B of the recorded area\n";
    }
    return failures;
}

Ring rect(double x0, double y0, double x1, double y1) {
    return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}};
}
Geometry poly(Ring shell, std::vector<Ring> holes = {}) {
    Polygon p{std::move(shell)};
    p.insert(p.end(), holes.begin(), holes.end());
    return {3, {p}};
}
Geometry multi(std::vector<Ring> shells) {
    Geometry g{6, {}};
    for (auto& s : shells) g.parts.push_back({s});
    return g;
}

int shapes(Fixture& f) {
    struct Case {
        const char* name;
        Geometry a, b;
        double area;
        bool may_refuse = false;
    };
    const Ring concave{{0, 0}, {4, 0}, {4, 1}, {1, 1}, {1, 4}, {0, 4}, {0, 0}};
    const Ring triangle{{2, 1}, {3, 0}, {3, 2}, {2, 1}};
    const Geometry big = poly(rect(-10, -10, 10, 10));
    const std::vector<Case> cases{
        {"concave", poly(concave), poly(rect(0.5, 0.5, 3, 3)), 2.25},
        {"hole inside", poly(rect(0, 0, 10, 10), {rect(3, 3, 7, 7)}), poly(rect(-1, -1, 11, 11)),
         84},
        {"clipped hole", poly(rect(0, 0, 10, 10), {rect(3, 3, 7, 7)}), poly(rect(5, -1, 11, 11)),
         42},
        {"multipart", multi({rect(0, 0, 2, 2), rect(4, 0, 6, 2)}), poly(rect(1, -1, 5, 3)), 4},
        {"edge touch", poly(rect(0, 0, 1, 1)), poly(rect(1, 0, 2, 1)), 0},
        {"point touch", poly(rect(0, 0, 1, 1)), poly(rect(1, 1, 2, 2)), 0},
        {"identical", poly(rect(0, 0, 2, 2)), poly(rect(0, 0, 2, 2)), 4},
        {"parts touching at a point", multi({rect(0, 0, 1, 1), rect(1, 1, 2, 2)}),
         poly(rect(-1, -1, 3, 3)), 2},
        {"T-touch", multi({rect(0, 0, 2, 2), triangle}), poly(rect(-1, -1, 4, 3)), 5},
        {"partial coincident edge", poly(rect(0, 0, 2, 2)), poly(rect(1, 0, 3, 1)), 1},
        {"collapsed shell", poly({{0, 0}, {1, 1}, {2, 2}, {0, 0}}), poly(rect(0, 0, 2, 2)), 0},
        {"collapsed hole", poly(rect(0, 0, 4, 4), {{{1, 1}, {2, 2}, {3, 3}, {1, 1}}}),
         poly(rect(-1, -1, 5, 5)), 16},
        {"collapsed part beside an areal part",
         multi({rect(0, 0, 2, 2), {{3, 3}, {4, 4}, {5, 5}, {3, 3}}}), big, 4},
        {"collapsed shell with a collapsed hole",
         poly({{0, 0}, {2, 2}, {4, 4}, {0, 0}}, {{{1, 1}, {2, 2}, {3, 3}, {1, 1}}}), big, 0},
        {"collapsed shell that doubles back", poly({{0, 0}, {3, 3}, {1, 1}, {2, 2}, {0, 0}}), big,
         0},
        {"collapsed hole leaving its shell",
         poly(rect(0, 0, 4, 4), {{{1, 1}, {6, 6}, {3, 3}, {1, 1}}}), big, 16},
        {"outward spike", poly({{0, 0}, {2, 0}, {2, 1}, {4, 1}, {2, 1}, {2, 2}, {0, 2}, {0, 0}}),
         big, 4, true},
        {"inward spike", poly({{0, 0}, {2, 0}, {2, 1}, {1, 1}, {2, 1}, {2, 2}, {0, 2}, {0, 0}}),
         big, 4, true},
        {"spike at the lowest vertex",
         poly({{-1, -1}, {1, 1}, {3, 1}, {3, 3}, {1, 3}, {1, 1}, {-1, -1}}), big, 4, true},
    };
    int failures = 0;
    HostColumn column;
    for (const auto& c : cases) {
        column.add(c.a);
        column.add(c.b);
    }
    Handle g = f.upload(column);
    for (uint64_t i = 0; i < cases.size(); ++i) {
        const auto& c = cases[i];
        for (const bool swapped : {false, true}) {
            const std::vector<uint64_t> a{2 * i + (swapped ? 1 : 0)}, b{2 * i + (swapped ? 0 : 1)};
            const auto pair = f.pair_areas(g.value, g.value, a, b);
            const std::string name = std::string(c.name) + (swapped ? " (swapped)" : "");
            if (pair.status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
                if (!c.may_refuse) ++failures, std::cerr << name << ": " << pair.message << "\n";
                else std::cout << name << ": refused (" << pair.message << ")\n";
                continue;
            }
            if (pair.overlap[0] != c.area || bits(pair.overlap[0]) == bits(-0.0))
                ++failures, std::cerr << name << ": " << pair.overlap[0] << "\n";
        }
    }
    // Bound the overlap error by 2B over these captured intersection rings.
    const Ring left{{-20.060437872, 37.577273267}, {-20.059532547, 37.580016369},
                    {-20.060446963, 37.581577026}, {-20.064817088, 37.581774673},
                    {-20.066034223, 37.579334029}, {-20.066008054, 37.579029846},
                    {-20.06238102, 37.576413053},  {-20.060437872, 37.577273267}};
    const Ring right{{-20.059662611, 37.578395358}, {-20.059947842, 37.580996066},
                     {-20.06263839, 37.582446517},  {-20.065441906, 37.581157199},
                     {-20.065544035, 37.577827733}, {-20.065485431, 37.577743579},
                     {-20.06151151, 37.576618017},  {-20.059662611, 37.578395358}};
    const Ring geos{{-0x1.40f6ceb0abd4dp+4, 0x1.2c9f62d3857e8p+5},
                    {-0x1.40fa87a11d61ep+4, 0x1.2c9d98cc2644ap+5},
                    {-0x1.40fcf7705b2ffp+4, 0x1.2c9d0eb854f20p+5},
                    {-0x1.4103baf1e598dp+4, 0x1.2c9e03eef6789p+5},
                    {-0x1.410c5c9bd5eebp+4, 0x1.2ca1210919998p+5},
                    {-0x1.410c229701d09p+4, 0x1.2ca4d2c29cce3p+5},
                    {-0x1.410a5da52ac8ap+4, 0x1.2ca698e412361p+5},
                    {-0x1.4106d056df896p+4, 0x1.2ca769fb920a8p+5},
                    {-0x1.40fa2d70092c0p+4, 0x1.2ca720d49ab29p+5},
                    {-0x1.40f67f25f18e7p+4, 0x1.2ca622d7294b8p+5},
                    {-0x1.40f5658a1e242p+4, 0x1.2ca53286afcadp+5},
                    {-0x1.40f4caafe4c01p+4, 0x1.2ca2708fc0155p+5},
                    {-0x1.40f6ceb0abd4dp+4, 0x1.2c9f62d3857e8p+5}};
    const uint64_t reference_bits = UINT64_C(0x3ef7e481676c2783);
    double reference;
    std::memcpy(&reference, &reference_bits, sizeof(reference));
    HostColumn pair;
    pair.add(poly(left));
    pair.add(poly(right));
    Handle p = f.upload(pair);
    const auto q = f.pair_areas(p.value, p.value, {0}, {1});
    const std::vector<std::vector<Ring>> intersection{{geos}};
    if (q.status != CUGEO_GEOMETRY_CUDA_SUCCESS ||
        !(std::fabs((long double)q.overlap[0] - reference) <= 2 * exact_area::bound(intersection)))
        ++failures, std::cerr << "SpatialBench pair area against PostGIS's\n";
    return failures;
}

// A failing pair is attributed by position: the lowest pair that fails,
// whether its overlap or its row ids fail, and whatever fails after it.
int attribution(Fixture& f) {
    HostColumn column;
    column.add(poly(rect(0, 0, 2, 2)));                          // 0
    column.add(poly(rect(1, 1, 3, 3)));                          // 1
    column.add(poly({{0, 0}, {2, 2}, {0, 2}, {2, 0}, {0, 0}}));  // 2: a bow tie
    column.add(poly(rect(2, 0, 4, 2)));                          // 3
    // 4: an areal hole in a collapsed shell
    column.add(poly({{0, 0}, {2, 2}, {4, 4}, {0, 0}}, {rect(1, 1, 2, 2)}));
    Handle g = f.upload(column);
    struct Case {
        std::vector<uint64_t> a, b;
        cugeo_geometry_cuda_status status;
        const char* text;
    };
    const std::vector<Case> cases{
        {{0, 0, 2, 0, 2}, {1, 1, 1, 9, 1}, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
         "pair position 2 received invalid polygon topology"},
        {{0, 0, 2}, {1, 9, 1}, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "right region row 9 at position 1"},
        {{0, 2, 9}, {1, 0, 1}, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "pair position 1 received invalid"},
        // A box that only touches the bow tie's: no overlap to fail.
        {{0, 2}, {1, 3}, CUGEO_GEOMETRY_CUDA_SUCCESS, ""},
        {{0, 4}, {1, 0}, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "pair position 1 received invalid"},
    };
    int failures = 0;
    for (const auto& c : cases) {
        const auto pair = f.pair_areas(g.value, g.value, c.a, c.b);
        if (pair.status != c.status || pair.message.find(c.text) == std::string::npos)
            ++failures, std::cerr << "attribution: expected '" << c.text << "', got " << pair.status
                                  << " " << pair.message << "\n";
    }
    return failures;
}

}  // namespace

int main() {
    try {
        Fixture f;
        uint64_t compared = 0;
        int failures = fixtures(f, &compared);
        failures += shapes(f);
        failures += attribution(f);
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("region pair overlap: %llu pairs equal ST_Area of the overlay bit for bit\n",
                    static_cast<unsigned long long>(compared));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
