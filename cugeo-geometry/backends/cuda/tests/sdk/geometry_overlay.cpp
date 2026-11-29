// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Expected overlay rows are SQL spatial extension 3.6.4 / linked geometry
// library 3.14.1 captures (tools/geometry_overlay_oracle.py).
// `members` selects EMPTY-member cases; `lower` selects mixed-dimensional results.
#include "tests/geometry/overlay_tolerance.hpp"
#include "tests/sdk/geometry_spans.hpp"
#include "tests/sdk/overlay_fixture.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace overlay_fixture;

struct Case {
    std::string name;
    std::string a, b;               // WKB hex, empty for NULL
    std::map<std::string, Row> op;  // by operation
};

std::vector<Case> read_cases(const char* fixture = "geometry-overlay-oracle.tsv") {
    std::vector<Case> cases;
    const auto rows = read_tsv(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/" +
                               fixture);
    for (const auto& row : rows) {
        if (cases.empty() || cases.back().name != row.at("name"))
            cases.push_back({row.at("name"), row.at("a_wkb"), row.at("b_wkb"), {}});
        cases.back().op[row.at("operation")] = row;
    }
    return cases;
}

uint32_t code_of(const std::string& operation) {
    if (operation == "intersection") return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION;
    if (operation == "difference") return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE;
    if (operation == "union") return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION;
    return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_SYM_DIFFERENCE;
}

bool invalid(const Case& c) { return c.name.rfind("invalid-", 0) == 0; }

// An operand row is EMPTY (POLYGON EMPTY, or a MultiPolygon whose members are
// all EMPTY); the SQL oracle returns an operand verbatim then.
bool empty_operand(const Case& c) {
    for (const auto* hex : {&c.a, &c.b})
        if (!hex->empty() && parse_wkb_hex(*hex).empty()) return true;
    return false;
}

bool holds_empty_member(const Case& c) {
    for (const auto* hex : {&c.a, &c.b}) {
        if (hex->empty()) continue;
        const auto g = parse_wkb_hex(*hex);
        for (const auto& part : g.parts)
            if (part.empty()) return true;
    }
    return false;
}

// An operand has an ordinate of magnitude at least 2^1023, past the range of
// the snap-rounding noder's exact predicates; each such row of the oracle
// keeps the ordinate under every operation, so the engine refuses it, naming
// the row, "even snap-rounded" (contracts/geometry-overlay.md).
bool out_of_range(const Case& c) {
    for (const auto* hex : {&c.a, &c.b}) {
        if (hex->empty()) continue;
        for (const auto& part : parse_wkb_hex(*hex).parts)
            for (const auto& ring : part)
                for (const auto& p : ring)
                    if (std::fabs(p.x) >= 0x1p1023 || std::fabs(p.y) >= 0x1p1023) return true;
    }
    return false;
}

bool overlaid(const Case& c, const Row& expected) {
    if (expected.at("outcome") == "error") return false;
    if (invalid(c) || out_of_range(c)) return false;
    for (const auto* hex : {&c.a, &c.b}) {
        if (hex->empty()) continue;
        const auto g = parse_wkb_hex(*hex);
        if (!g.empty() && g.family != 3 && g.family != 6) return false;
    }
    return true;
}

// The row's reference answer violates the operation's definition; it holds
// an exact model's answer, which has no reference ring order, so the row is
// compared with parts and ring starts free (tools/geometry_overlay_oracle.py,
// REFERENCE_DEFECTS).
bool reference_defect(const Row& expected) {
    return !expected.at("reference_defect").empty();
}

// Rings of members as polygons, for compare_in_order.
std::vector<Polygon> rings_of(const std::vector<Member>& members) {
    std::vector<Polygon> out;
    for (const auto& m : members) out.push_back(m.rings);
    return out;
}

// Points compare as a set because the independent oracle emits hash order.
// Polygon and line order remain significant under the overlay tolerance.
std::string compare_result(const Result& expected, const Result& got,
                           const overlay_tolerance::Operands& operands, double* largest) {
    if (got.family != expected.family)
        return "type " + std::to_string(got.family) + " != " + std::to_string(expected.family);
    if (got.members.size() != expected.members.size())
        return "members " + std::to_string(got.members.size()) + " != " +
               std::to_string(expected.members.size());
    std::vector<Member> e_points, g_points;
    std::vector<Member> e_other, g_other;
    for (size_t i = 0; i < got.members.size(); ++i) {
        if (got.members[i].family != expected.members[i].family)
            return "member " + std::to_string(i) + " type " +
                   std::to_string(got.members[i].family);
        const bool point = got.members[i].family == 1;
        (point ? e_points : e_other).push_back(expected.members[i]);
        (point ? g_points : g_other).push_back(got.members[i]);
    }
    const auto by_xy = [](const Member& a, const Member& b) {
        if (a.rings.empty() || b.rings.empty()) return a.rings.size() < b.rings.size();
        const P p = a.rings[0][0], q = b.rings[0][0];
        return p.x != q.x ? p.x < q.x : p.y < q.y;
    };
    std::sort(e_points.begin(), e_points.end(), by_xy);
    std::sort(g_points.begin(), g_points.end(), by_xy);
    auto diff = overlay_tolerance::compare_in_order(rings_of(e_other), rings_of(g_other),
                                                    operands, largest);
    if (diff.empty())
        diff = overlay_tolerance::compare_in_order(rings_of(e_points), rings_of(g_points),
                                                   operands, largest);
    return diff;
}

// Without a contact span: each row's whole result, in a WKB column exactly
// when a selected row has lines or points.
int whole_results(Fixture& f, const std::vector<Case>& cases, cugeo_geometry_cuda_geometry* left,
                  cugeo_geometry_cuda_geometry* right, const std::string& operation,
                  const std::vector<uint64_t>& left_rows, const std::vector<uint64_t>& right_rows) {
    int failures = 0, lower = 0;
    const uint64_t n = left_rows.size();
    Handle out;
    check(f.overlay(left, right, code_of(operation), &left_rows, &right_rows, n, nullptr, out),
          f.diagnostic);
    const auto rows = f.wkb(out.value, n);
    bool any_lower = false;
    double largest = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        const auto label = operation + " whole row " + std::to_string(i);
        const bool null_row = left_rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW ||
                              cases[left_rows[i]].op.at(operation).at("outcome") == "null";
        if (null_row) {
            if (!rows.nulls[i]) ++failures, std::cerr << label << ": not NULL\n";
            continue;
        }
        const Case& c = cases[left_rows[i]];
        const Row& e = c.op.at(operation);
        const auto name = operation + " whole " + c.name;
        if (rows.nulls[i]) {
            ++failures, std::cerr << name << ": NULL\n";
            continue;
        }
        if (e.at("contacts") == "true") any_lower = true, ++lower;
        overlay_tolerance::Operands operands;
        for (const auto* hex : {&c.a, &c.b})
            if (!hex->empty()) operands.add(polygons_of(parse_wkb_hex(*hex)));
        const Result expected = ResultReader(decode_hex(e.at("result_wkb"))).read();
        const Result got = ResultReader(rows.rows[i]).read();
        if (overlay_tolerance::retried(c.name))
            operands.snapped(overlay_tolerance::boundary_length(rings_of(expected.members)));
        std::string diff;
        if (!reference_defect(e))
            diff = compare_result(expected, got, operands, &largest);
        else if (got.family != expected.family)
            diff = "type " + std::to_string(got.family) + " != " + std::to_string(expected.family);
        else
            diff = overlay_tolerance::compare_unordered(rings_of(expected.members),
                                                        rings_of(got.members), operands);
        if (!diff.empty()) ++failures, std::cerr << name << ": " << diff << "\n";
    }
    const auto kind = f.kind(out.value);
    if (kind != (any_lower ? CUGEO_GEOMETRY_CUDA_WKB : CUGEO_GEOMETRY_CUDA_REGION))
        ++failures, std::cerr << operation << ": output kind " << kind << "\n";
    std::printf("%s whole results: %llu rows, %d with lines or points, largest computed vertex "
                "%.2g S, %d failures\n",
                operation.c_str(), (unsigned long long)n, lower, largest, failures);
    return failures;
}

int run_operation(Fixture& f, const std::vector<Case>& cases, cugeo_geometry_cuda_geometry* left,
                  cugeo_geometry_cuda_geometry* right, const std::string& operation) {
    int failures = 0;
    std::vector<uint64_t> selected;
    for (uint64_t i = 0; i < cases.size(); ++i)
        if (overlaid(cases[i], cases[i].op.at(operation))) selected.push_back(i);
    // Reversed order with a NULL row and a duplicate at the end.
    std::vector<uint64_t> left_rows(selected.rbegin(), selected.rend());
    std::vector<uint64_t> right_rows = left_rows;
    left_rows.push_back(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW);
    right_rows.push_back(selected.front());
    left_rows.push_back(selected.front());
    right_rows.push_back(selected.front());
    const uint64_t n = left_rows.size();
    std::vector<uint8_t> contacts;
    Handle out;
    check(f.overlay(left, right, code_of(operation), &left_rows, &right_rows, n, &contacts, out),
          f.diagnostic);
    const auto rows = f.rows(out.value);
    const auto areas = f.measure<double>(out.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, n);
    const auto npoints = f.measure<int32_t>(out.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, n);
    int exact = 0, within = 0, checked_rows = 0;
    double largest = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        const auto label = operation + " row " + std::to_string(i);
        if (left_rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) {
            if (rows.states[i] != 0) ++failures, std::cerr << label << ": not NULL\n";
            continue;
        }
        const Case& c = cases[left_rows[i]];
        const Row& e = c.op.at(operation);
        const auto name = operation + " " + c.name;
        ++checked_rows;
        if (e.at("outcome") == "null") {
            if (rows.states[i] != 0) ++failures, std::cerr << name << ": not NULL\n";
            continue;
        }
        const bool has_contacts = e.at("contacts") == "true";
        if (contacts[i] != uint8_t(has_contacts))
            ++failures, std::cerr << name << ": contacts " << int(contacts[i]) << "\n";
        const auto expected = parse_wkb_hex(e.at("polygonal_wkb"));
        const auto got = rows.polygons(i);
        overlay_tolerance::Operands operands;
        for (const auto* hex : {&c.a, &c.b})
            if (!hex->empty()) operands.add(polygons_of(parse_wkb_hex(*hex)));
        if (overlay_tolerance::retried(c.name))
            operands.snapped(overlay_tolerance::boundary_length(polygons_of(expected)));
        const auto diff =
            reference_defect(e)
                ? overlay_tolerance::compare_unordered(polygons_of(expected), got, operands)
                : overlay_tolerance::compare_in_order(polygons_of(expected), got, operands, &largest);
        if (!diff.empty()) {
            ++failures;
            std::cerr << name << ": " << diff << "\n";
            continue;
        }
        const bool same = overlay_tolerance::identical(polygons_of(expected), got);
        if (same) ++exact;
        else ++within;
        // EMPTY operands and disjoint unions are copied verbatim.
        const bool disjoint_boxes =
            c.name == "disjoint" || c.name == "disjoint-multi" || c.name == "boxes-touch";
        const bool copied = e.at("verbatim") == "true" &&
                            (empty_operand(c) ||
                             (disjoint_boxes && operation != "intersection" &&
                              operation != "difference"));
        if (copied && !same)
            ++failures, std::cerr << name << ": not a verbatim copy\n";
        const double area = std::stod(e.at("area"));
        if (!overlay_tolerance::area_within(areas[i], area, operands,
                                             same && !reference_defect(e) ? &got : nullptr))
            ++failures, std::cerr << name << ": area " << std::setprecision(17) << areas[i]
                                  << " vs " << area << "\n";
        if (!has_contacts) {
            if (npoints[i] != std::stoi(e.at("npoints")))
                ++failures, std::cerr << name << ": npoints " << npoints[i] << "\n";
            const bool empty = rows.states[i] == 1;
            if (empty != (e.at("is_empty") == "true"))
                ++failures, std::cerr << name << ": emptiness\n";
            if (rows.families[i] != expected.family)
                ++failures, std::cerr << name << ": family " << int(rows.families[i]) << "\n";
        }
    }
    std::printf("%s: %d rows, %d exact, %d in order with computed vertices within 4 eps x S "
                "(largest %.2g S), %d failures\n",
                operation.c_str(), checked_rows, exact, within, largest, failures);
    return failures + whole_results(f, cases, left, right, operation, left_rows, right_rows);
}

int demanded_refusal(Fixture& f, const std::vector<Case>& cases, cugeo_geometry_cuda_geometry* left,
                     cugeo_geometry_cuda_geometry* right) {
    uint64_t answered = cases.size(), far = cases.size();
    for (uint64_t i = 0; i < cases.size(); ++i) {
        if (out_of_range(cases[i]) && !invalid(cases[i])) far = std::min(far, i);
        bool every = true;
        for (const auto& operation : kOperations)
            every = every && overlaid(cases[i], cases[i].op.at(operation));
        if (every) answered = std::min(answered, i);
    }
    if (far == cases.size() || answered == cases.size()) {
        std::cerr << "demanded refusal: the fixture lacks an out-of-range or an overlaid case\n";
        return 1;
    }
    int failures = 0;
    for (const auto& operation : kOperations) {
        const std::vector<uint64_t> rows{answered, far};
        Handle failed;
        const auto status = f.overlay(left, right, code_of(operation), &rows, &rows, 2, nullptr,
                                      failed);
        const std::string message = f.diagnostic.message;
        if (status != CUGEO_GEOMETRY_CUDA_UNSUPPORTED || failed.value ||
            message.find(" of row 1: ") == std::string::npos) {
            ++failures;
            std::cerr << operation << " demanded refusal: expected a refusal naming row 1, got "
                      << status << " " << message << "\n";
        }
        const std::vector<uint64_t> suppressed{answered, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW};
        Handle out;
        const auto kept = f.overlay(left, right, code_of(operation), &suppressed, &rows, 2,
                                    nullptr, out);
        if (kept != CUGEO_GEOMETRY_CUDA_SUCCESS) {
            ++failures;
            std::cerr << operation << " suppressed refusal: status " << kept << " "
                      << f.diagnostic.message << "\n";
            continue;
        }
        const auto got = f.wkb(out.value, 2);
        if (got.nulls[0] || !got.nulls[1]) {
            ++failures;
            std::cerr << operation << " suppressed refusal: expected rows (present, NULL)\n";
        }
    }
    std::printf("demanded refusal: %s and %s, %d failures\n", cases[far].name.c_str(),
                cases[answered].name.c_str(), failures);
    return failures;
}

int refusals(Fixture& f, const std::vector<Case>& cases, cugeo_geometry_cuda_geometry* left,
             cugeo_geometry_cuda_geometry* right) {
    int failures = 0, raised = 0, answered = 0, far = 0;
    for (uint64_t i = 0; i < cases.size(); ++i) {
        for (const auto& operation : kOperations) {
            const Row& e = cases[i].op.at(operation);
            const bool postgis_raises = e.at("outcome") == "error";
            if (postgis_raises && (!invalid(cases[i]) || e.at("sqlstate") != "XX000")) {
                ++failures;
                std::cerr << operation << " " << cases[i].name << ": PostGIS raises "
                          << e.at("sqlstate") << " on a case not named invalid-\n";
            }
            if (invalid(cases[i])) ++(postgis_raises ? raised : answered);
            if (overlaid(cases[i], e)) continue;
            const bool range = out_of_range(cases[i]);
            far += range;
            std::vector<uint64_t> rows{i};
            Handle out;
            const auto status =
                f.overlay(left, right, code_of(operation), &rows, &rows, 1, nullptr, out);
            const std::string message = f.diagnostic.message;
            const bool named = message.find("row 0") != std::string::npos;
            const bool geos_claim = message.find("TopologyException") != std::string::npos;
            const bool snapped = message.find("even snap-rounded") != std::string::npos;
            if (status != CUGEO_GEOMETRY_CUDA_UNSUPPORTED || out.value || !named || geos_claim ||
                range != snapped) {
                ++failures;
                std::cerr << operation << " " << cases[i].name << ": expected a refusal, got "
                          << status << " " << message << "\n";
            }
        }
    }
    std::printf("refusals: invalid operands %d raised by PostGIS (XX000), %d answered; %d "
                "out of range; %d failures\n",
                raised, answered, far, failures);
    return failures + demanded_refusal(f, cases, left, right);
}

// The rows without lines or points alone make a region column, and the
// same rows beside one with lines or points a WKB column whose bytes for
// them are the region column's (both exported as EWKB).
int region_rows(Fixture& f, const std::vector<Case>& cases, cugeo_geometry_cuda_geometry* left,
                cugeo_geometry_cuda_geometry* right) {
    std::vector<uint64_t> plain, touching;
    for (uint64_t i = 0; i < cases.size(); ++i) {
        const Row& e = cases[i].op.at("intersection");
        if (!overlaid(cases[i], e)) continue;
        (e.at("contacts") == "true" ? touching : plain).push_back(i);
    }
    if (plain.empty() || touching.empty()) {
        std::cerr << "region rows: the cases lack rows with and without lines or points\n";
        return 1;
    }
    std::vector<uint64_t> mixed = plain;
    mixed.push_back(touching.front());
    Handle region, wkb;
    check(f.overlay(left, right, code_of("intersection"), &plain, &plain, plain.size(), nullptr,
                    region),
          f.diagnostic);
    check(f.overlay(left, right, code_of("intersection"), &mixed, &mixed, mixed.size(), nullptr,
                    wkb),
          f.diagnostic);
    int failures = 0;
    if (f.kind(region.value) != CUGEO_GEOMETRY_CUDA_REGION || f.kind(wkb.value) != CUGEO_GEOMETRY_CUDA_WKB)
        ++failures, std::cerr << "region rows: output kinds\n";
    const auto a = f.wkb(region.value, plain.size()), b = f.wkb(wkb.value, mixed.size());
    for (size_t i = 0; i < plain.size(); ++i)
        if (a.nulls[i] != b.nulls[i] || a.rows[i] != b.rows[i])
            ++failures, std::cerr << "region rows: " << cases[plain[i]].name << " differs\n";
    std::printf("region rows: %zu rows, %d failures\n", plain.size(), failures);
    return failures;
}

// Little-endian XY WKB writers for the NaN-Point column.
void put(std::vector<uint8_t>& out, const void* value, size_t bytes) {
    const auto* b = static_cast<const uint8_t*>(value);
    out.insert(out.end(), b, b + bytes);
}
void put_header(std::vector<uint8_t>& out, uint32_t family) {
    out.push_back(1);
    put(out, &family, 4);
}
void put_point(std::vector<uint8_t>& out, double x, double y) {
    put_header(out, 1);
    put(out, &x, 8);
    put(out, &y, 8);
}

// A computed NaN-XY Point with nan_points set is logically NONEMPTY, unlike
// the same WKB decoded without that fact; copying must retain the vertex.
int nan_points(Fixture& f) {
    const double nan = std::nan("");
    std::vector<uint8_t> payload;
    std::vector<int64_t> offsets{0};
    std::vector<uint64_t> claims{0};
    put_point(payload, nan, nan);
    offsets.push_back(payload.size());
    put_header(payload, 4);
    const uint32_t two = 2;
    put(payload, &two, 4);
    put_point(payload, 1, 2);
    claims.push_back(payload.size());
    put_point(payload, nan, nan);
    offsets.push_back(payload.size());
    const std::vector<std::pair<double, double>> spike{{0, 0}, {4, 0}, {4, 4}, {0, 4},
                                                       {0, 2}, {-2, 2}, {0, 2}, {0, 0}};
    put_header(payload, 3);
    const uint32_t one = 1, count = uint32_t(spike.size());
    put(payload, &one, 4);
    put(payload, &count, 4);
    for (const auto& [x, y] : spike) put(payload, &x, 8), put(payload, &y, 8);
    offsets.push_back(payload.size());
    std::vector<uint8_t> states(3, CUGEO_GEOMETRY_CUDA_NONEMPTY), dimensions(3, CUGEO_GEOMETRY_CUDA_XY), families{1, 4, 3};
    auto source = descriptor<cugeo_geometry_cuda_geometry_desc>();
    source.kind = CUGEO_GEOMETRY_CUDA_WKB;
    source.rows = 3;
    source.parts = 4;
    source.rings = 1;
    source.vertices = 3 + spike.size();
    source.states = states.data();
    source.states_bytes = 3;
    source.dimensions = dimensions.data();
    source.dimensions_bytes = 3;
    source.families = families.data();
    source.families_bytes = 3;
    source.wkb_offsets = offsets.data();
    source.wkb_offsets_bytes = offsets.size() * 8;
    source.wkb_payload = payload.data();
    source.wkb_payload_bytes = payload.size();
    source.wkb_nan_points = claims.data();
    source.wkb_nan_points_bytes = claims.size() * 8;
    source.identity = identity(300);
    auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(
        source, {CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, 1u},
        f.native, reinterpret_cast<CUstream>(f.stream), f.ordinal);
    Handle left;
    check(cugeo_geometry_cuda_geometry_fill_device(f.context, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                     &source, &left.value, nullptr, &f.diagnostic),
          f.diagnostic);
    using buffer_fixture::Geometry;
    const Geometry empty{3, {}}, box{3, {{{{1, 0}, {5, 0}, {5, 4}, {1, 4}, {1, 0}}}}};
    HostColumn r;
    for (const auto* g : {&empty, &empty, &box}) r.add(*g);
    const Handle right = f.upload(r);
    int failures = 0;
    for (const char* operation : {"difference", "union", "symdifference"}) {
        Handle out;
        const auto status = f.overlay(left.value, right.value, code_of(operation), nullptr,
                                      nullptr, 3, nullptr, out);
        if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || f.kind(out.value) != CUGEO_GEOMETRY_CUDA_WKB) {
            ++failures, std::cerr << "NaN points: " << operation << " status " << status << "\n";
            continue;
        }
        // The copies' bytes are the input's, so their claims are the input's.
        if (f.claims(out.value) != claims || f.states(out.value) != states)
            ++failures, std::cerr << "NaN points: " << operation << " claims or states\n";
    }
    std::printf("NaN points: 3 operations, %d failures\n", failures);
    return failures;
}

int descriptors(Fixture& f, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right, uint64_t rows) {
    int failures = 0;
    Handle out;
    std::vector<uint64_t> bad{rows};
    if (f.overlay(left, right, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION, &bad, &bad, 1, nullptr, out) !=
        CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR)
        ++failures, std::cerr << "an out-of-range row was accepted\n";
    Handle out2;
    if (f.overlay(left, right, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION, nullptr, nullptr, rows + 1, nullptr,
                  out2) != CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR)
        ++failures, std::cerr << "a count past the operands was accepted\n";
    Handle out3;
    if (f.overlay(left, right, 9, nullptr, nullptr, 1, nullptr, out3) != CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR)
        ++failures, std::cerr << "an unknown operation was accepted\n";
    Handle out4;
    if (f.overlay(left, right, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION, nullptr, nullptr, 1, nullptr, out4,
                  3857) != CUGEO_GEOMETRY_CUDA_CRS_MISMATCH)
        ++failures, std::cerr << "a foreign SRID was accepted\n";
    Handle empty;
    if (f.overlay(left, right, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION, nullptr, nullptr, 0, nullptr,
                  empty) != CUGEO_GEOMETRY_CUDA_SUCCESS ||
        f.rows(empty.value).states.size() != 0)
        ++failures, std::cerr << "a zero-row overlay failed\n";
    std::printf("descriptors: %d failures\n", failures);
    return failures;
}

// Operands of any layout are admitted, row by row: with a Point-layout
// operand (a Point-only column decoded with CUGEO_GEOMETRY_CUDA_ANY), rows that read a
// NULL row or CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW are NULL for every operation, on either
// side, and a demanded Point row is CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming its output row
// and its family.
// Whether `message` holds `family` as a whole word: no letter or digit adjoins
// either end, so `Point` does not match `MultiPoint`.
bool names_family(const std::string& message, const std::string& family) {
    const auto word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; };
    for (auto at = message.find(family); at != std::string::npos; at = message.find(family, at + 1)) {
        const auto end = at + family.size();
        if ((at == 0 || !word(message[at - 1])) && (end == message.size() || !word(message[end])))
            return true;
    }
    return false;
}

// The difference of a Point XYZ row and a Polygon row with an EMPTY operand
// copies both verbatim; the output records its Point rows' dimensions, so a
// zero-row Point-layout gather of it reports Point XYZ without a device read.
int copied_point_axes(Fixture& f) {
    int failures = 0;
    auto payload = decode_hex("01e9030000000000000000f03f00000000000000400000000000000840");
    const auto square = decode_hex(
        "0103000000010000000500000000000000000000000000000000000000000000000000244000000000000000"
        "00000000000000244000000000000024400000000000000000000000000000244000000000000000000000"
        "000000000000");
    std::vector<int32_t> offsets{0, int32_t(payload.size())};
    payload.insert(payload.end(), square.begin(), square.end());
    offsets.push_back(int32_t(payload.size()));
    auto in = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    in.kind = CUGEO_GEOMETRY_CUDA_ANY;
    in.rows = 2;
    in.payload = payload.data();
    in.payload_bytes = payload.size();
    in.offsets = offsets.data();
    in.offsets_bytes = offsets.size() * 4;
    in.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;
    in.identity = identity(100, 4326);
    Handle left;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context, &in, &left.value, nullptr, &f.diagnostic), f.diagnostic);
    const Handle right = f.upload(std::vector<std::string>{"010300000000000000"});
    const std::vector<uint64_t> lefts{0, 1}, rights{0, 0};
    Handle out;
    if (f.overlay(left.value, right.value, code_of("difference"), &lefts, &rights, 2, nullptr, out) !=
        CUGEO_GEOMETRY_CUDA_SUCCESS)
        return ++failures, std::cerr << "copied Point axes: overlay " << f.diagnostic.message << "\n", failures;
    auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(f.context, out.value, &info, &f.diagnostic), f.diagnostic);
    if (info.present_family_mask != (CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON))
        ++failures, std::cerr << "copied Point axes: present families " << info.present_family_mask << "\n";
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    request.flags = CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT;
    request.identity = identity(201, 4326);
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    cugeo_geometry_cuda_geometry* sources[]{out.value};
    Handle none;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    const auto status =
        cugeo_geometry_cuda_geometry_gather_device(f.context, sources, 1, &request, &none.value, &stats, &f.diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        return ++failures, std::cerr << "copied Point axes: zero-row Point gather " << status << " "
                                     << f.diagnostic.message << "\n", failures;
    check(cugeo_geometry_cuda_geometry_get_info(f.context, none.value, &info, &f.diagnostic), f.diagnostic);
    if (info.present_family_mask != CUGEO_GEOMETRY_CUDA_FAMILY_POINT || info.present_axes_mask != CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ ||
        stats.scalar_reads != 0)
        ++failures, std::cerr << "copied Point axes: zero-row Point gather masks " << info.present_family_mask
                              << "/" << info.present_axes_mask << ", " << stats.scalar_reads << " reads\n";
    std::printf("copied Point axes: %d failures\n", failures);
    return failures;
}

int point_layout(Fixture& f) {
    int failures = 0;
    if (names_family("an operand is a MultiPoint, not", "Point") ||
        !names_family("an operand is a Point, not", "Point"))
        ++failures, std::cerr << "names_family does not match whole family names\n";
    const auto point = decode_hex("0101000000000000000000f03f0000000000000040");
    std::vector<int32_t> offsets{0, int32_t(point.size()), int32_t(point.size())};
    std::vector<uint8_t> validity{1};
    auto in = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    in.kind = CUGEO_GEOMETRY_CUDA_ANY;
    in.rows = 2;
    in.payload = point.data();
    in.payload_bytes = point.size();
    in.offsets = offsets.data();
    in.offsets_bytes = offsets.size() * 4;
    in.validity = validity.data();
    in.validity_bytes = validity.size();
    in.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    in.identity = identity(100, 4326);
    Handle points;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context, &in, &points.value, nullptr, &f.diagnostic),
          f.diagnostic);
    auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(f.context, points.value, &info, &f.diagnostic), f.diagnostic);
    if (info.kind != CUGEO_GEOMETRY_CUDA_POINT) ++failures, std::cerr << "Point-only column kind " << info.kind << "\n";
    const Handle square = f.upload(std::vector<std::string>{
        "0103000000010000000500000000000000000000000000000000000000000000000000244000000000000000"
        "00000000000000244000000000000024400000000000000000000000000000244000000000000000000000"
        "000000000000"});
    const std::vector<uint64_t> nulls{1, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW}, squares{0, 0};
    for (const auto& operation : kOperations) {
        for (const bool point_left : {true, false}) {
            Handle out;
            const auto status =
                point_left ? f.overlay(points.value, square.value, code_of(operation), &nulls,
                                       &squares, 2, nullptr, out)
                           : f.overlay(square.value, points.value, code_of(operation), &squares,
                                       &nulls, 2, nullptr, out);
            if (status != CUGEO_GEOMETRY_CUDA_SUCCESS ||
                f.rows(out.value).states != std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NULL})
                ++failures, std::cerr << operation << (point_left ? " left" : " right")
                                      << " Point layout, NULL rows: " << status << " "
                                      << f.diagnostic.message << "\n";
        }
        const std::vector<uint64_t> demanded{1, 0};
        Handle out;
        const auto status = f.overlay(points.value, square.value, code_of(operation), &demanded,
                                      &squares, 2, nullptr, out);
        const std::string message = f.diagnostic.message;
        if (status != CUGEO_GEOMETRY_CUDA_UNSUPPORTED || out.value || message.find("row 1") == std::string::npos ||
            !names_family(message, "Point"))
            ++failures, std::cerr << operation << " demanded Point row: " << status << " "
                                  << message << "\n";
    }
    std::printf("Point layout: %d failures\n", failures);
    return failures;
}

int mixed_srids(Fixture& f, const std::vector<Case>& cases) {
    std::vector<std::string> one;
    for (const auto& c : cases) {
        if (!c.a.empty()) {
            one.push_back(c.a);
            break;
        }
    }
    if (one.empty()) {
        std::cerr << "mixed SRIDs: no case holds a left operand\n";
        return 1;
    }
    const Handle left = f.upload(one, 0), right = f.upload(one, 4326);
    const struct {
        uint32_t operation;
        const char* message;
    } expected[] = {
        {CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION,
         "lwgeom_intersection_prec: Operation on mixed SRID geometries (0 != 4326)"},
        {CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE,
         "lwgeom_difference_prec: Operation on mixed SRID geometries (0 != 4326)"},
        {CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION,
         "lwgeom_union_prec: Operation on mixed SRID geometries (0 != 4326)"},
        {CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_SYM_DIFFERENCE,
         "lwgeom_symdifference_prec: Operation on mixed SRID geometries (0 != 4326)"},
    };
    int failures = 0;
    for (const auto& e : expected) {
        Handle out;
        const auto status =
            f.overlay(left.value, right.value, e.operation, nullptr, nullptr, 1, nullptr, out, 0);
        if (status != CUGEO_GEOMETRY_CUDA_CRS_MISMATCH || out.value || std::string(f.diagnostic.message) != e.message) {
            ++failures;
            std::cerr << "mixed SRIDs: " << status << " " << f.diagnostic.message << ", expected "
                      << e.message << "\n";
        }
    }
    std::printf("mixed SRIDs: %d failures\n", failures);
    return failures;
}

// The cases' left and right operands, uploaded.
struct Columns {
    Handle left, right;
};
Columns upload(Fixture& f, const std::vector<Case>& cases) {
    std::vector<std::string> a, b;
    for (const auto& c : cases) {
        a.push_back(c.a);
        b.push_back(c.b);
    }
    return {f.upload(a), f.upload(b)};
}

// Operands with an infinite or NaN ordinate (geometry-overlay-nonfinite-oracle.tsv),
// which only a WKB column carries (a region upload refuses them,
// CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR), each case alone (contracts/geometry-overlay.md,
// "Clip box"): a row whose clip box drops every ring with a non-finite
// ordinate (a far ring, under an intersection, and under a difference when
// it is b's) is answered as the reference answers the operands without that
// ring (nonfinite-dropped); every other row keeps the ordinate and is
// refused, naming the row, as rows that fail even snap-rounded are. On
// these operands the reference answers the same rows the same way when the
// ordinate is infinite, answers EMPTY in place of the refusals, and raises
// XX000 on a NaN ordinate.
int nonfinite(Fixture& f) {
    const auto cases = read_cases("geometry-overlay-nonfinite-oracle.tsv");
    const std::map<std::string, std::vector<std::string>> answered{
        {"nonfinite-dropped", {"intersection", "difference", "union", "symdifference"}},
        {"nonfinite-far-inf", {"intersection", "difference"}},
        {"nonfinite-far-neg-inf", {"intersection", "difference"}},
        {"nonfinite-far-nan", {"intersection", "difference"}},
        {"nonfinite-a-far-inf", {"intersection"}},
        {"nonfinite-near-inf", {}},
        {"nonfinite-near-nan", {}}};
    if (cases.size() != answered.size() || cases.front().name != "nonfinite-dropped") {
        std::cerr << "non-finite operands: the fixture's cases are not the expected ones\n";
        return 1;
    }
    auto wkb_column = [&](bool left) {
        std::vector<uint8_t> payload;
        std::vector<int64_t> offsets{0};
        std::vector<uint8_t> states, dimensions, families;
        auto source = descriptor<cugeo_geometry_cuda_geometry_desc>();
        uint32_t mask = 0;
        for (const auto& c : cases) {
            const std::string& hex = left ? c.a : c.b;
            const auto bytes = decode_hex(hex);
            payload.insert(payload.end(), bytes.begin(), bytes.end());
            offsets.push_back(int64_t(payload.size()));
            const auto g = parse_wkb_hex(hex);
            states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
            dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            families.push_back(g.family);
            mask |= g.family == 3 ? CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON : CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
            for (const auto& part : g.parts) {
                ++source.parts;
                for (const auto& ring : part) ++source.rings, source.vertices += ring.size();
            }
        }
        source.kind = CUGEO_GEOMETRY_CUDA_WKB;
        source.rows = cases.size();
        source.states = states.data();
        source.states_bytes = states.size();
        source.dimensions = dimensions.data();
        source.dimensions_bytes = dimensions.size();
        source.families = families.data();
        source.families_bytes = families.size();
        source.wkb_offsets = offsets.data();
        source.wkb_offsets_bytes = offsets.size() * 8;
        source.wkb_payload = payload.data();
        source.wkb_payload_bytes = payload.size();
        source.identity = identity(left ? 400 : 401);
        auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(source, {mask, 1u}, f.native,
                                                       reinterpret_cast<CUstream>(f.stream),
                                                       f.ordinal);
        Handle out;
        check(cugeo_geometry_cuda_geometry_fill_device(f.context, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                         &source, &out.value, nullptr, &f.diagnostic),
              f.diagnostic);
        return out;
    };
    const Handle left = wkb_column(true), right = wkb_column(false);
    int failures = 0, answers = 0, refusals = 0;
    for (uint64_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        bool finite = true;
        for (const auto* hex : {&c.a, &c.b})
            for (const auto& part : parse_wkb_hex(*hex).parts)
                for (const auto& ring : part)
                    for (const auto& p : ring)
                        finite = finite && std::isfinite(p.x) && std::isfinite(p.y);
        if (!finite) {
            HostColumn h;
            h.add(parse_wkb_hex(c.b == cases.front().b ? c.a : c.b));
            const bool refused = [&] {
                try {
                    f.upload(h);
                    return false;
                } catch (const Failure& e) {
                    return e.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
                }
            }();
            if (!refused)
                ++failures, std::cerr << c.name << ": a region upload took a non-finite ordinate\n";
        }
        const auto& ops = answered.at(c.name);
        const bool nan = c.name.find("-nan") != std::string::npos;
        for (const auto& operation : kOperations) {
            const auto name = operation + " " + c.name;
            const bool answers_row = std::find(ops.begin(), ops.end(), operation) != ops.end();
            const Row& e = c.op.at(operation);
            const Row& without = cases.front().op.at(operation);
            const bool recorded =
                !finite && nan ? e.at("outcome") == "error" && e.at("sqlstate") == "XX000"
                : answers_row  ? e.at("outcome") == "ok" && e.at("result_wkb") == without.at("result_wkb")
                               : e.at("outcome") == "ok" && e.at("is_empty") == "true";
            if (!recorded)
                ++failures, std::cerr << name << ": the reference's answer " << e.at("outcome")
                                      << " is not the one recorded\n";
            std::vector<uint64_t> rows{i};
            Handle out;
            const auto status = f.overlay(left.value, right.value, code_of(operation), &rows, &rows,
                                          1, nullptr, out);
            const std::string message = f.diagnostic.message;
            if (!answers_row) {
                ++refusals;
                if (status != CUGEO_GEOMETRY_CUDA_UNSUPPORTED || out.value ||
                    message.find("row 0") == std::string::npos ||
                    message.find("even snap-rounded") == std::string::npos)
                    ++failures, std::cerr << name << ": expected a refusal, got " << status << " "
                                          << message << "\n";
                continue;
            }
            ++answers;
            if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
                ++failures, std::cerr << name << ": status " << status << " " << message << "\n";
                continue;
            }
            overlay_tolerance::Operands operands;
            for (const auto* hex : {&cases.front().a, &cases.front().b})
                operands.add(polygons_of(parse_wkb_hex(*hex)));
            const auto got = f.wkb(out.value, 1);
            double largest = 0.0;
            const auto diff =
                got.nulls[0] ? std::string("NULL")
                             : compare_result(ResultReader(decode_hex(without.at("result_wkb"))).read(),
                                              ResultReader(got.rows[0]).read(), operands, &largest);
            if (!diff.empty()) ++failures, std::cerr << name << ": " << diff << "\n";
        }
    }
    std::printf("non-finite operands: %d answered, %d refused, %d failures\n", answers, refusals,
                failures);
    return failures;
}

int run_operations(Fixture& f, const std::vector<Case>& cases, const Columns& columns) {
    int failures = 0;
    for (const auto& operation : kOperations)
        failures += run_operation(f, cases, columns.left.value, columns.right.value, operation);
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        const bool members_only = mode == "members";
        Fixture f;
        std::vector<Case> cases, members, lower;
        for (auto& c : read_cases()) {
            (holds_empty_member(c) ? members : cases).push_back(c);
            for (const auto& [operation, row] : c.op)
                if (row.at("contacts") == "true" && overlaid(c, row)) {
                    lower.push_back(c);
                    break;
                }
        }
        if (mode == "lower") {
            if (lower.empty()) {
                std::cerr << "the fixture lacks cases with lines or points\n";
                return 1;
            }
            const int failures = run_operations(f, lower, upload(f, lower)) + nan_points(f);
            if (failures) {
                std::cerr << failures << " failures\n";
                return 1;
            }
            std::printf("geometry overlay (lines and points): all checks passed\n");
            return 0;
        }
        if (members.empty() || cases.empty()) {
            std::cerr << "the fixture lacks cases with and without EMPTY members\n";
            return 1;
        }
        std::printf("EMPTY members:\n");
        int failures = run_operations(f, members, upload(f, members));
        if (members_only) {
            if (failures) {
                std::cerr << failures << " failures\n";
                return 1;
            }
            std::printf("geometry overlay (EMPTY members): all checks passed\n");
            return 0;
        }
        std::printf("no EMPTY member:\n");
        const Columns columns = upload(f, cases);
        failures += run_operations(f, cases, columns);
        const auto left = columns.left.value, right = columns.right.value;
        failures += refusals(f, cases, left, right);
        failures += region_rows(f, cases, left, right);
        failures += descriptors(f, left, right, cases.size());
        failures += point_layout(f);
        failures += copied_point_axes(f);
        failures += mixed_srids(f, cases);
        failures += nonfinite(f);
        if (failures) {
            std::cerr << failures << " failures\n";
            return 1;
        }
        std::printf("geometry overlay: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
