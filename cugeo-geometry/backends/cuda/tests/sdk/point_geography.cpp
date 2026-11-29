// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "distance_pairs_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <algorithm>
#include <iomanip>
#include <limits>

using namespace distance_test;

namespace {

struct ReferenceRow {
    std::string name, left, right;
    cugeo_geometry_cuda_distance_mode mode;
    std::optional<double> expected;
};

std::vector<ReferenceRow> read_rows(const char* path) {
    std::ifstream in(path);
    expect(bool(in), "cannot open frozen geography rows");
    std::vector<ReferenceRow> rows;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        const auto fields = split(line);
        expect(fields.size() == 5, "malformed geography row");
        expect(fields[1] == "sphere" || fields[1] == "spheroid" || fields[1] == "default",
               "unknown frozen geography mode");
        ReferenceRow row{fields[0], fields[2], fields[3],
                         fields[1] == "sphere" ? CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE
                                                : CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID, {}};
        if (fields[4] != "NULL") row.expected = number(fields[4]);
        rows.push_back(row);
    }
    expect(!rows.empty(), "no frozen geography rows");
    return rows;
}

std::optional<std::string> wkt(const std::string& value) {
    return value == "NULL" ? std::nullopt : std::make_optional(value);
}

Geometry wkb_points(Fixture& f, const std::vector<std::optional<std::string>>& rows) {
    std::vector<std::uint8_t> payload, states, dimensions, families;
    std::vector<std::int64_t> offsets{0};
    std::uint64_t nonempty = 0;
    for (const auto& wkt : rows) {
        const bool empty = wkt && wkt->find("EMPTY") != std::string::npos;
        const bool z = wkt && wkt->find('Z') != std::string::npos;
        const bool m = wkt && wkt->find('M') != std::string::npos;
        states.push_back(!wkt ? CUGEO_GEOMETRY_CUDA_NULL : empty ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
        dimensions.push_back(z ? (m ? CUGEO_GEOMETRY_CUDA_XYZM : CUGEO_GEOMETRY_CUDA_XYZ) : m ? CUGEO_GEOMETRY_CUDA_XYM : CUGEO_GEOMETRY_CUDA_XY);
        families.push_back(wkt ? 1 : 0);
        if (wkt) {
            payload.push_back(1);
            const std::uint32_t type = 1 + 1000 * (z + 2 * m);
            for (unsigned j = 0; j < 4; ++j) payload.push_back(type >> (8 * j));
            std::vector<double> ordinates;
            if (empty) ordinates.assign(2 + z + m, std::nan(""));
            else {
                const auto first = wkt->find('(');
                std::istringstream values(wkt->substr(first + 1, wkt->size() - first - 2));
                for (std::string value; values >> value;) ordinates.push_back(number(value));
                ++nonempty;
            }
            expect(ordinates.size() == 2u + z + m, "WKB Point input dimension");
            for (double value : ordinates) {
                std::uint64_t bits;
                std::memcpy(&bits, &value, 8);
                for (unsigned j = 0; j < 8; ++j) payload.push_back(bits >> (8 * j));
            }
        }
        offsets.push_back(payload.size());
    }
    auto input = descriptor<cugeo_geometry_cuda_geometry_desc>();
    input.kind = CUGEO_GEOMETRY_CUDA_WKB;
    input.rows = rows.size();
    input.parts = std::count_if(rows.begin(), rows.end(), [](const auto& row) { return bool(row); });
    input.vertices = nonempty;
    input.states = states.data(); input.states_bytes = states.size();
    input.dimensions = dimensions.data(); input.dimensions_bytes = dimensions.size();
    input.families = families.data(); input.families_bytes = families.size();
    input.wkb_offsets = offsets.data(); input.wkb_offsets_bytes = offsets.size() * 8;
    input.wkb_payload = payload.data(); input.wkb_payload_bytes = payload.size();
    input.identity = identity(900, 4326);
    Geometry out;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(region_members::fill(f.context, f.native, f.ordinal, reinterpret_cast<CUstream>(f.stream),
                              input, &out.value, &stats, &f.diagnostic), f.diagnostic);
    return out;
}

Geometry region_points(Fixture& f, cugeo_geometry_cuda_geometry* points, std::uint64_t rows) {
    Device map = device_copy(iota(rows));
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    request.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
    request.count = rows;
    request.rows = static_cast<const std::uint64_t*>(map.pointer);
    request.rows_bytes = rows * 8;
    request.identity = identity(850, 4326);
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    Geometry out;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_gather_device(f.context, &points, 1, &request, &out.value,
                                       &stats, &f.diagnostic), f.diagnostic);
    return out;
}

std::uint64_t checked = 0;
double maximum[3]{};

void compare(const Outcome& out, const std::vector<ReferenceRow>& rows,
             const std::vector<std::uint64_t>& order) {
    check(out.status, descriptor<cugeo_geometry_cuda_diagnostic>());
    expect(out.valid.size() == order.size(), "geography output extent");
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto& row = rows[order[i]];
        expect(bool(out.valid[i]) == bool(row.expected), row.name + ": NULL/EMPTY");
        if (row.expected) {
            const double error = std::fabs(out.distances[i] - *row.expected);
            expect(std::isfinite(out.distances[i]) && error <= 1e-6,
                   row.name + ": meter residual " + std::to_string(error));
            maximum[row.mode] = std::max(maximum[row.mode], error);
        }
        ++checked;
    }
}

void corpus(Fixture& f, const std::vector<ReferenceRow>& rows) {
    std::vector<std::optional<std::string>> left, right;
    for (const auto& row : rows) {
        left.push_back(wkt(row.left));
        right.push_back(wkt(row.right));
    }
    for (auto kind : {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_WKB}) {
        auto a = kind == CUGEO_GEOMETRY_CUDA_WKB ? wkb_points(f, left) : f.decode(left, CUGEO_GEOMETRY_CUDA_POINT);
        auto b = kind == CUGEO_GEOMETRY_CUDA_WKB ? wkb_points(f, right) : f.decode(right, CUGEO_GEOMETRY_CUDA_POINT);
        if (kind == CUGEO_GEOMETRY_CUDA_REGION) {
            a = region_points(f, a.value, rows.size());
            b = region_points(f, b.value, rows.size());
        }
        auto mixed = kind == CUGEO_GEOMETRY_CUDA_POINT ? wkb_points(f, right) : f.decode(right, CUGEO_GEOMETRY_CUDA_POINT);
        for (auto mode : {CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE, CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID}) {
            Pairs pairs;
            pairs.distance_mode = mode;
            pairs.left_rows.emplace();
            for (std::uint64_t i = 0; i < rows.size(); ++i)
                if (rows[i].mode == mode) pairs.left_rows->push_back(i);
            pairs.right_rows = pairs.left_rows;
            pairs.count = pairs.left_rows->size();
            compare(f.run(a.value, b.value, pairs), rows, *pairs.left_rows);
            compare(f.run(a.value, mixed.value, pairs), rows, *pairs.left_rows);
            // A sliced, permuted map with duplicates keeps occurrence order.
            std::reverse(pairs.left_rows->begin(), pairs.left_rows->end());
            pairs.left_rows->erase(pairs.left_rows->begin());
            pairs.left_rows->push_back(pairs.left_rows->front());
            pairs.right_rows = pairs.left_rows;
            compare(f.run(a.value, b.value, pairs), rows, *pairs.left_rows);
            // Numeric sweeps use the batched maps; base cases also cover scalar delivery.
            for (auto i : *pairs.left_rows) {
                if (rows[i].name.rfind("sweep/", 0) == 0) continue;
                Pairs one;
                one.distance_mode = mode;
                one.count = 3;
                one.left_row = one.right_row = i;
                compare(f.run(a.value, b.value, one), rows, {i, i, i});
            }
            Pairs empty;
            empty.distance_mode = mode;
            empty.left_row = empty.right_row = UINT64_MAX;
            check(f.run(a.value, b.value, empty).status, f.diagnostic);
        }
        // One per-pair call measures every row in its own frozen mode; a 0
        // mode byte makes that occurrence NULL.
        Pairs each;
        each.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR;
        each.left_rows.emplace();
        each.modes.emplace();
        for (std::uint64_t i = 0; i < rows.size(); ++i) {
            each.left_rows->push_back(i);
            each.modes->push_back(static_cast<std::uint8_t>(rows[i].mode));
        }
        each.right_rows = each.left_rows;
        each.count = rows.size();
        for (unsigned nulls = 0; nulls < 2; ++nulls) {
            std::vector<std::uint64_t> measured;
            std::uint64_t valid = 0;
            for (std::uint64_t i = 0; i < rows.size(); ++i) {
                if (nulls && i % 3 == 1) (*each.modes)[i] = 0;
                if (!(*each.modes)[i]) continue;
                measured.push_back(i);
                valid += rows[i].expected.has_value();
            }
            for (auto* right : {b.value, mixed.value}) {
                auto out = f.run(a.value, right, each);
                check(out.status, f.diagnostic);
                expect(out.stats.matched_pairs == valid, "per-pair mode valid pair count");
                Outcome picked;
                for (std::uint64_t i = 0; i < rows.size(); ++i) {
                    if (!(*each.modes)[i]) {
                        expect(!out.valid[i], rows[i].name + ": NULL mode byte");
                        continue;
                    }
                    picked.valid.push_back(out.valid[i]);
                    picked.distances.push_back(out.distances[i]);
                }
                compare(picked, rows, measured);
            }
        }
    }
}

struct WithinRow {
    std::string name, left, right;
    cugeo_geometry_cuda_distance_mode mode;
    double radius;
    std::uint8_t radius_valid;
    int expected;
};

std::vector<WithinRow> read_within_rows(const char* path) {
    std::ifstream in(path);
    expect(bool(in), "cannot open geography DWithin rows");
    std::vector<WithinRow> rows;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        const auto fields = split(line);
        expect(fields.size() == 7, "malformed geography DWithin row");
        expect(fields[1] == "sphere" || fields[1] == "spheroid", "DWithin mode");
        expect(fields[5] == "0" || fields[5] == "1", "DWithin radius validity");
        expect(fields[6] == "NULL" || fields[6] == "0" || fields[6] == "1", "DWithin answer");
        rows.push_back({fields[0], fields[2], fields[3],
                        fields[1] == "sphere" ? CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE
                                               : CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID,
                        number(fields[4]), static_cast<std::uint8_t>(fields[5] == "1"),
                        fields[6] == "NULL" ? -1 : fields[6] == "1" ? 1 : 0});
    }
    expect(!rows.empty(), "no geography DWithin rows");
    return rows;
}

std::vector<WithinRow> read_threshold_rows(const char* path) {
    std::ifstream in(path);
    expect(bool(in), "cannot open mathematical Point thresholds");
    std::vector<WithinRow> rows;
    const auto point = [](const std::string& x, const std::string& y) {
        std::ostringstream out;
        out << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "POINT(" << number(x) << ' ' << number(y) << ')';
        return out.str();
    };
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        const auto fields = split(line);
        expect(fields.size() == 8, "malformed mathematical Point threshold");
        expect(fields[5] == "0" || fields[5] == "1", "threshold mode");
        expect(fields[6] == "0" || fields[6] == "1", "threshold answer");
        expect(fields[7] == "0" || fields[7] == "1", "threshold decision policy");
        rows.push_back({"threshold/" + std::to_string(rows.size()),
                        point(fields[0], fields[1]), point(fields[2], fields[3]),
                        fields[5] == "1" ? CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE
                                          : CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID,
                        number(fields[4]), 1, fields[6] == "1" ? 1 : 0});
    }
    expect(in.eof() && !rows.empty(), "no complete mathematical Point thresholds");
    return rows;
}

void compare_within(Fixture& f, const Outcome& out, const std::vector<WithinRow>& rows,
                    const std::vector<std::uint64_t>& order) {
    check(out.status, f.diagnostic);
    expect(out.valid.size() == order.size(), "DWithin result extent");
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto& row = rows[order[i]];
        expect(bool(out.valid[i]) == (row.expected >= 0), row.name + ": strict NULL");
        if (row.expected >= 0)
            expect(out.booleans[i] == row.expected, row.name + ": exact DWithin Boolean");
        ++checked;
    }
}

void within_corpus(Fixture& f, const std::vector<WithinRow>& rows, bool all_scalar) {
    std::vector<std::optional<std::string>> left, right;
    for (const auto& row : rows) {
        left.push_back(wkt(row.left));
        right.push_back(wkt(row.right));
    }
    for (auto kind : {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_WKB}) {
        auto a = kind == CUGEO_GEOMETRY_CUDA_WKB ? wkb_points(f, left) : f.decode(left, CUGEO_GEOMETRY_CUDA_POINT);
        auto b = kind == CUGEO_GEOMETRY_CUDA_WKB ? wkb_points(f, right) : f.decode(right, CUGEO_GEOMETRY_CUDA_POINT);
        if (kind == CUGEO_GEOMETRY_CUDA_REGION) {
            a = region_points(f, a.value, rows.size());
            b = region_points(f, b.value, rows.size());
        }
        auto mixed = kind == CUGEO_GEOMETRY_CUDA_POINT ? wkb_points(f, right) : f.decode(right, CUGEO_GEOMETRY_CUDA_POINT);
        for (auto mode : {CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE, CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID}) {
            std::vector<std::uint64_t> order;
            for (std::uint64_t i = 0; i < rows.size(); ++i)
                if (rows[i].mode == mode) order.push_back(i);
            expect(!order.empty(), "no DWithin rows for a declared mode");
            for (unsigned permutation = 0; permutation < 2; ++permutation) {
                Pairs pairs;
                pairs.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
                pairs.distance_mode = mode;
                pairs.count = order.size();
                pairs.left_rows = pairs.right_rows = order;
                pairs.radii.emplace();
                pairs.radii_valid.emplace();
                for (auto i : order) {
                    pairs.radii->push_back(rows[i].radius);
                    pairs.radii_valid->push_back(rows[i].radius_valid);
                }
                compare_within(f, f.run(a.value, b.value, pairs), rows, order);
                if (permutation == 0)
                    compare_within(f, f.run(a.value, mixed.value, pairs), rows, order);
                std::reverse(order.begin(), order.end());
                order.erase(order.begin());
                order.push_back(order.front());
            }
            for (std::size_t position = 0; position < order.size(); ++position) {
                if (!all_scalar && position != 0 && position != order.size() / 2 &&
                    position + 1 != order.size()) continue;
                const auto i = order[position];
                Pairs pairs;
                pairs.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
                pairs.distance_mode = mode;
                pairs.count = 3;
                pairs.left_row = pairs.right_row = i;
                pairs.radius = rows[i].radius;
                pairs.radii_valid = std::vector<std::uint8_t>(3, rows[i].radius_valid);
                compare_within(f, f.run(a.value, b.value, pairs), rows, {i, i, i});
                pairs.left_rows = std::vector<std::uint64_t>(3, i);
                compare_within(f, f.run(a.value, b.value, pairs), rows, {i, i, i});
                pairs.left_rows.reset();
                pairs.right_rows = std::vector<std::uint64_t>(3, i);
                compare_within(f, f.run(a.value, b.value, pairs), rows, {i, i, i});
            }
        }
        // One per-pair call over every row in its own mode, a NULL radius
        // folded into a 0 mode byte.
        Pairs each;
        each.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        each.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR;
        each.left_rows.emplace();
        each.radii.emplace();
        each.modes.emplace();
        std::uint64_t valid = 0;
        for (std::uint64_t i = 0; i < rows.size(); ++i) {
            each.left_rows->push_back(i);
            each.radii->push_back(rows[i].radius);
            each.modes->push_back(rows[i].radius_valid ? static_cast<std::uint8_t>(rows[i].mode) : 0);
            valid += rows[i].expected >= 0;
        }
        each.right_rows = each.left_rows;
        each.count = rows.size();
        const auto out = f.run(a.value, b.value, each);
        compare_within(f, out, rows, *each.left_rows);
        expect(out.stats.matched_pairs == valid, "per-pair DWithin valid pair count");
    }
    {
        auto a = f.decode({"POINT(0 0)"}, CUGEO_GEOMETRY_CUDA_POINT);
        auto b = f.decode({"POINT(1 0)"}, CUGEO_GEOMETRY_CUDA_POINT, 4269);
        Pairs pairs;
        pairs.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        pairs.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR;
        pairs.count = 2;
        pairs.radius = 1;
        pairs.modes = std::vector<std::uint8_t>{0, 0};
        auto out = f.run(a.value, b.value, pairs);
        check(out.status, f.diagnostic);
        expect(!out.valid[0] && !out.valid[1] && out.stats.matched_pairs == 0,
               "NULL mode bytes suppress mismatched SRID");
        (*pairs.modes)[1] = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE;
        expect(f.run(a.value, b.value, pairs).status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
               "a present per-pair mode raises mismatched SRID");
    }
    auto a = f.decode({"POINT(0 0)", "POINT EMPTY", std::nullopt}, CUGEO_GEOMETRY_CUDA_POINT);
    auto b = f.decode({"POINT(1 0)", "POINT EMPTY", std::nullopt}, CUGEO_GEOMETRY_CUDA_POINT, 4269);
    for (auto mode : {CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE, CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID}) {
        Pairs pairs;
        pairs.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        pairs.distance_mode = mode;
        pairs.count = 1;
        for (double radius : {-1., std::nan(""), std::numeric_limits<double>::infinity()}) {
            pairs.radius = radius;
            for (std::uint64_t empty : {0, 1}) {
                pairs.left_row = empty;
                expect(f.run(a.value, b.value, pairs).status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                       "geography mixed SRID precedes radius and EMPTY");
            }
        }
        pairs.left_row = 2;
        auto out = f.run(a.value, b.value, pairs);
        check(out.status, f.diagnostic);
        expect(!out.valid[0], "NULL operand suppresses mismatched SRID");
        pairs.left_row = 0;
        pairs.radii_valid = std::vector<std::uint8_t>{0};
        out = f.run(a.value, b.value, pairs);
        check(out.status, f.diagnostic);
        expect(!out.valid[0], "NULL radius suppresses mismatched SRID");
        pairs.radii_valid.reset();
        pairs.count = 0;
        check(f.run(a.value, b.value, pairs).status, f.diagnostic);
    }
}

void null_radius_payload(Fixture& f) {
    auto a = f.decode({"POINT(0 0)"}, CUGEO_GEOMETRY_CUDA_POINT);
    Device radius(sizeof(double)), values(1), valid(1);
    auto present = device_copy(std::vector<std::uint8_t>{0});
    auto request = descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
    request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    request.count = 1;
    request.radii = static_cast<const double*>(radius.pointer);
    request.radii_bytes = sizeof(double);
    request.radii_valid = static_cast<const std::uint8_t*>(present.pointer);
    request.radii_valid_bytes = 1;
    request.values = values.pointer;
    request.values_bytes = 1;
    request.valid = static_cast<std::uint8_t*>(valid.pointer);
    request.valid_bytes = 1;
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    for (auto mode : {CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR, CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE,
                      CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID}) {
        request.distance_mode = mode;
        check(cugeo_geometry_cuda_measure_distance_pairs_device(f.context, a.value, a.value, &request,
                                                  &stats, &f.diagnostic), f.diagnostic);
        expect(!download<std::uint8_t>(valid.pointer, 1)[0], "NULL radius without payload read");
        ++checked;
    }
}

void guards(Fixture& f, std::uint32_t operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE) {
    auto a = f.decode({"POINT(0 0)", "POINT EMPTY", std::nullopt}, CUGEO_GEOMETRY_CUDA_POINT);
    auto b = f.decode({"POINT(1 0)", "POINT EMPTY", std::nullopt}, CUGEO_GEOMETRY_CUDA_POINT, 4269);
    auto polygon = f.decode({"POLYGON((0 0,1 0,1 1,0 0))"});
    auto multi = f.decode({"MULTIPOINT((0 0),(1 0))"});
    auto zero = f.decode({}, CUGEO_GEOMETRY_CUDA_POINT);
    auto zero_wkb = wkb_points(f, {});
    auto zero_region = region_points(f, zero.value, 0);
    const double coordinates[12] = {std::nan(""), 0, 0, 0, 181, 0, 0, 0, 0, 91, 0, 0};
    const std::uint8_t states[3] = {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
    const std::uint8_t dimensions[3] = {CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY};
    auto invalid_desc = descriptor<cugeo_geometry_cuda_geometry_desc>();
    invalid_desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
    invalid_desc.rows = invalid_desc.vertices = 3;
    invalid_desc.coordinate_stride_bytes = 32;
    invalid_desc.coordinates = coordinates; invalid_desc.coordinates_bytes = sizeof(coordinates);
    invalid_desc.states = states; invalid_desc.states_bytes = sizeof(states);
    invalid_desc.dimensions = dimensions; invalid_desc.dimensions_bytes = sizeof(dimensions);
    invalid_desc.identity = identity(901, 4326);
    auto invalid = f.upload(invalid_desc);
    for (auto mode : {CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE, CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID}) {
        Pairs p;
        p.operation = operation;
        p.distance_mode = mode;
        for (auto left : {zero.value, zero_wkb.value, zero_region.value})
            for (auto right : {zero.value, zero_wkb.value, zero_region.value})
                check(f.run(left, right, p).status, f.diagnostic);
        check(f.run(polygon.value, zero_wkb.value, p).status, f.diagnostic);
        p.count = 1;
        for (auto other : {polygon.value, multi.value}) {
            for (const auto& membership : {f.run(a.value, other, p), f.run(other, a.value, p)}) {
                check(membership.status, f.diagnostic);
                expect(membership.valid[0], "Point and containing geography are present");
                if (operation == CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN)
                    expect(membership.booleans[0], "Point belongs to the geography at zero radius");
                else
                    expect(membership.distances[0] == 0., "Point has zero distance to the geography");
            }
        }
        // The frozen mixed/* and mixed-empty/* rows of tests/fixtures/geography-point/base.jsonl.
        const std::string mixed = std::string(operation == CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN ? "geography_dwithin"
                                                                                       : "geography_distance") +
                                  ": Operation on mixed SRID geometries (Point, 4326) != (Point, 4269)";
        for (std::uint64_t i : {0, 1}) {
            p.left_row = i;
            const auto out = f.run(a.value, b.value, p);
            expect(out.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "present and EMPTY mixed SRIDs map to XX000 status");
            expect(out.message == mixed, "mixed SRID diagnostic: " + out.message);
        }
        p.left_row = 2;
        auto out = f.run(a.value, b.value, p);
        check(out.status, f.diagnostic);
        expect(!out.valid[0], "NULL suppresses CRS mismatch");
        p.left_row = 0;
        expect(f.run(b.value, b.value, p).status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "equal non-WGS84 SRIDs");
        const auto radii = operation == CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN
            ? std::vector<double>{0., -1., std::nan(""), std::numeric_limits<double>::infinity()}
            : std::vector<double>{0.};
        for (double radius : radii) {
            p.radius = radius;
            for (std::uint64_t i : {0, 1, 2}) {
                p.right_row = i;
                expect(f.run(a.value, invalid.value, p).status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                       "demanded invalid geography coordinates precede radius guards");
                p.left_row = 1;
                out = f.run(a.value, invalid.value, p);
                check(out.status, f.diagnostic);
                if (operation == CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN)
                    expect(out.valid[0] && !out.booleans[0], "EMPTY DWithin avoids invalid coordinate payload");
                else
                    expect(!out.valid[0], "EMPTY avoids invalid coordinate payload");
                p.left_row = 2;
                out = f.run(a.value, invalid.value, p);
                check(out.status, f.diagnostic);
                expect(!out.valid[0], "NULL avoids invalid coordinate payload");
                p.left_row = 0;
            }
        }
        p.radius = 0;
        p.right_row = 0;
        p.left_rows = std::vector<std::uint64_t>{3};
        expect(f.run(a.value, b.value, p).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
               "map bounds precede CRS error");
        p.left_rows = std::vector<std::uint64_t>{UINT64_MAX};
        out = f.run(a.value, b.value, p);
        check(out.status, f.diagnostic);
        expect(!out.valid[0], "missing map operand is NULL");
        p.left_rows.reset();
        p.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        out = f.run(a.value, a.value, p);
        check(out.status, f.diagnostic);
        expect(out.valid[0] && out.booleans[0] == 1, "exact zero Point geography identity");
    }
    Pairs planar;
    planar.count = 1;
    auto c = f.decode({"POINT(1 0)"}, CUGEO_GEOMETRY_CUDA_POINT);
    auto out = f.run(a.value, c.value, planar);
    check(out.status, f.diagnostic);
    expect(out.valid[0] && out.distances[0] == 1, "SRID 4326 stays planar without explicit mode");
    planar.distance_mode = 99;
    expect(f.run(a.value, a.value, planar).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown mode");
}

void stream_and_lifetime(Fixture& f, const std::vector<ReferenceRow>& rows) {
    const auto it = std::find_if(rows.begin(), rows.end(), [](const auto& r) {
        return r.name == "meridian/lr/sphere/distance";
    });
    expect(it != rows.end() && it->expected, "missing stream oracle");
    auto a = f.decode({"POINT(0 0)", wkt(it->left)}, CUGEO_GEOMETRY_CUDA_POINT);
    auto b = f.decode({"POINT(0 0)", wkt(it->right)}, CUGEO_GEOMETRY_CUDA_POINT);
    Device map = device_copy(std::vector<std::uint64_t>{0}), values(8), valid(1);
    auto request = descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
    request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
    request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE;
    request.count = 1;
    request.left_rows = request.right_rows = static_cast<const std::uint64_t*>(map.pointer);
    request.left_rows_bytes = request.right_rows_bytes = 8;
    request.values = values.pointer;
    request.values_bytes = 8;
    request.valid = static_cast<std::uint8_t*>(valid.pointer);
    request.valid_bytes = 1;
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    cugeo::geometry::cuda::test_support::StreamGate gate(f.stream);
    cuda(cudaMemsetAsync(map.pointer, 0, 8, f.stream), "clear map");
    cuda(cudaMemsetAsync(map.pointer, 1, 1, f.stream), "delayed map");
    cugeo::geometry::cuda::test_support::GateOpener opener(gate, std::chrono::milliseconds(100));
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_measure_distance_pairs_device(f.context, a.value, b.value, &request, &stats,
                                              &f.diagnostic), f.diagnostic);
    expect(!gate.expired(), "producer gate expired");
    a = Geometry{};
    b = Geometry{};
    expect(download<std::uint8_t>(valid.pointer, 1)[0] &&
               std::fabs(download<double>(values.pointer, 1)[0] - *it->expected) <= 1e-6,
           "nondefault producer order and caller-owned output lifetime");
    ++checked;
}

void budget() {
    std::uint64_t limit = UINT64_MAX;
    Fixture f(UINT64_C(1) << 20, 128, &limit);
    const std::uint64_t rows = UINT64_C(1) << 17;
    const std::vector<double> coordinates(rows * 4, 0);
    const std::vector<std::uint8_t> states(rows, CUGEO_GEOMETRY_CUDA_NONEMPTY), dimensions(rows, CUGEO_GEOMETRY_CUDA_XY);
    auto input = descriptor<cugeo_geometry_cuda_geometry_desc>();
    input.kind = CUGEO_GEOMETRY_CUDA_POINT; input.rows = input.vertices = rows;
    input.coordinate_stride_bytes = 32;
    input.coordinates = coordinates.data(); input.coordinates_bytes = coordinates.size() * 8;
    input.states = states.data(); input.states_bytes = states.size();
    input.dimensions = dimensions.data(); input.dimensions_bytes = dimensions.size();
    input.identity = identity(902, 4326);
    auto a = f.upload(input);
    auto before = descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(f.context, &before, &f.diagnostic), f.diagnostic);
    Pairs pairs;
    pairs.count = 1;
    pairs.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID;
    limit = 0;
    expect(f.run(a.value, a.value, pairs).status == CUGEO_GEOMETRY_CUDA_CAPACITY,
           "context budget refuses geography scratch");
    limit = UINT64_MAX;
    auto out = f.run(a.value, a.value, pairs);
    check(out.status, f.diagnostic);
    expect(out.valid[0] && out.distances[0] == 0, "same request retries after capacity");
    auto after = descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(f.context, &after, &f.diagnostic), f.diagnostic);
    expect(after.owned_device_bytes == before.owned_device_bytes,
           "blocking pair call releases its context scratch");
    ++checked;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && (std::string(argv[1]) == "--within" ||
                          std::string(argv[1]) == "--within-full" ||
                          std::string(argv[1]) == "--thresholds")) {
            const bool mathematical = std::string(argv[1]) == "--thresholds";
            const auto rows = mathematical ? read_threshold_rows(argv[2]) : read_within_rows(argv[2]);
            Fixture fixture;
            within_corpus(fixture, rows, std::string(argv[1]) == "--within-full");
            null_radius_payload(fixture);
            guards(fixture, CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN);
            std::cout << "PASS geography DWithin: " << rows.size()
                      << (mathematical ? " mathematical rows, " : " frozen guard rows, ")
                      << checked << " exact SDK occurrences\n";
            return 0;
        }
        expect(argc == 2, "expected frozen geography TSV");
        const auto rows = read_rows(argv[1]);
        Fixture fixture;
        corpus(fixture, rows);
        guards(fixture);
        stream_and_lifetime(fixture, rows);
        budget();
        std::cout << std::setprecision(12) << "PASS geography Distance: " << rows.size()
                  << " frozen rows, " << checked << " SDK result occurrences; max sphere "
                  << maximum[CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE] << " m, spheroid "
                  << maximum[CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID] << " m\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
