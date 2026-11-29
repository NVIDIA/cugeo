// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The host entry is independently held to the stored proximity SQL corpus;
// this device-map differential uses the same oracle.
#include "distance_pairs_fixture.hpp"

#include <cmath>
#include <iostream>
#include <random>

using namespace distance_test;

namespace {

struct Oracle {
    cugeo_geometry_cuda_status status{};
    std::string message;
    std::vector<std::uint8_t> values, valid;
    cugeo_geometry_cuda_stats stats{};
};

// The host entry over the device request's maps and radius: a radius span or
// a validity span becomes a per-pair radius with explicit 0/1 validity.
Oracle host(Fixture& f, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right, const Pairs& p) {
    auto request = descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
    request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
    request.pair_count = p.count;
    request.left_indices = p.left_rows->data();
    request.right_indices = p.right_rows->data();
    request.left_indices_bytes = request.right_indices_bytes = p.count * 8;
    request.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    std::vector<double> radii;
    std::vector<std::uint8_t> validity;
    if (p.radii || p.radii_valid) {
        radii = p.radii ? *p.radii : std::vector<double>(p.count, p.radius);
        for (std::uint64_t i = 0; i < p.count; ++i)
            validity.push_back(!p.radii_valid || (*p.radii_valid)[i] ? 1 : 0);
        request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR;
        request.radius.count = p.count;
        request.radius.host_values = radii.data();
        request.radius.host_validity = validity.data();
        request.radius.host_values_bytes = p.count * 8;
        request.radius.host_validity_bytes = p.count;
    } else {
        request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
        request.radius.count = 1;
        request.radius.scalar_validity = 1;
        request.radius.scalar_value = p.radius;
    }
    Oracle out;
    out.stats = descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* result = nullptr;
    out.status = cugeo_geometry_cuda_evaluate_dwithin_pairs(f.context, left, right, &request, &result,
                                              &out.stats, &diagnostic);
    out.message = diagnostic.message;
    if (out.status != CUGEO_GEOMETRY_CUDA_SUCCESS) return out;
    out.values.resize(p.count);
    out.valid.resize(p.count);
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto copied = cugeo_geometry_cuda_result_copy_booleans_host(result, out.values.data(),
                                                        out.valid.data(), p.count, &diagnostic);
    cugeo_geometry_cuda_result_release(result);
    check(copied, diagnostic);
    return out;
}

// Equal status, validity, and values where valid (neither contract defines
// the value of a NULL row), and for the evaluation errors equal text, which
// names the earliest failing pair's operands. The device entry
// copies nothing from the host; the map bytes the host entry stages show that
// h2d_bytes counts such copies.
Outcome same(Fixture& f, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right, const Pairs& p,
             const std::string& label) {
    const auto device = f.run(left, right, p);
    const auto oracle = host(f, left, right, p);
    expect(device.status == oracle.status,
           label + ": status " + std::to_string(device.status) + " (" + device.message +
               "), host entry " + std::to_string(oracle.status) + " (" + oracle.message + ")");
    if (oracle.status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
        expect(device.valid == oracle.valid, label + ": validity differs from the host entry");
        for (std::uint64_t i = 0; i < p.count; ++i)
            expect(!oracle.valid[i] || device.booleans[i] == oracle.values[i],
                   label + ": pair " + std::to_string(i) + " differs from the host entry");
    } else if (oracle.status != CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR)
        expect(device.message == oracle.message,
               label + ": diagnostic " + device.message + ", host entry " + oracle.message);
    expect(device.stats.h2d_bytes == 0, label + ": device maps or radii copied to the device");
    expect(oracle.status != CUGEO_GEOMETRY_CUDA_SUCCESS || oracle.stats.h2d_bytes >= 16 * p.count,
           label + ": host entry stats count no staged maps");
    return device;
}

// Seeded maps: missing operands on either side, duplicates, rows in no order.
Pairs random_pairs(std::uint64_t left_rows, std::uint64_t right_rows, std::uint32_t seed) {
    std::mt19937_64 random(seed);
    Pairs p;
    p.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    p.count = 1000;
    p.left_rows.emplace();
    p.right_rows.emplace();
    for (std::uint64_t i = 0; i < p.count; ++i) {
        p.left_rows->push_back(random() % 10 == 0 ? UINT64_MAX : random() % left_rows);
        p.right_rows->push_back(random() % 10 == 0 ? UINT64_MAX : random() % right_rows);
    }
    return p;
}

// Radii at and around the fixtures' distances, NaN, infinities and -0, with
// NULL radii and validity bytes of 2, which the device entry reads non-NULL.
void radius_spans(Pairs& p, std::uint32_t seed, bool values, bool validity) {
    const double radii[] = {0, 0.5, 1, std::sqrt(2.0), 2.5, 5, 50, std::nan(""), INFINITY, -0.0};
    std::mt19937_64 random(seed);
    if (values) p.radii.emplace();
    if (validity) p.radii_valid.emplace();
    for (std::uint64_t i = 0; i < p.count; ++i) {
        if (values) p.radii->push_back(radii[random() % 10]);
        if (validity) p.radii_valid->push_back(std::uint8_t(random() % 8 == 0 ? 0 : 1 + i % 2));
    }
}

void parity(Fixture& f, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right, std::uint64_t left_rows,
            std::uint64_t right_rows, const std::string& family) {
    for (std::uint32_t seed = 1; seed <= 2; ++seed) {
        const auto label = family + " seed " + std::to_string(seed);
        auto p = random_pairs(left_rows, right_rows, 844 + seed);
        p.radius = 1.5;
        same(f, left, right, p, label + " scalar radius");
        radius_spans(p, seed, true, true);
        p.radius = 0;
        same(f, left, right, p, label + " per-pair radii and validity");
        auto values = p;
        values.radii_valid.reset();
        same(f, left, right, values, label + " per-pair radii");
        auto validity = p;
        validity.radii.reset();
        validity.radius = 2.5;
        same(f, left, right, validity, label + " scalar radius, per-pair validity");
        // A NULL radius is never an error, even below zero.
        validity.radius = -1;
        validity.radii_valid->assign(p.count, 0);
        const auto nulls = same(f, left, right, validity, label + " NULL radii");
        for (auto v : nulls.valid) expect(!v, label + ": a NULL radius is not NULL");
        // A negative radius of a present pair (row 0 is nonempty on every
        // side), in a later host-entry tile.
        (*p.left_rows)[700] = (*p.right_rows)[700] = 0;
        (*p.radii)[700] = -1;
        (*p.radii_valid)[700] = 1;
        const auto negative = same(f, left, right, p, label + " negative radius");
        expect(negative.status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS, label + ": negative radius accepted");
    }
}

// Pairs that fail on mixed SRIDs, in either operand order of `point` and
// `other`: the earliest present pair decides and names its region family.
void mixed_srids(Fixture& f, cugeo_geometry_cuda_geometry* point, cugeo_geometry_cuda_geometry* other, std::uint64_t first,
                 const std::string& expected) {
    Pairs p;
    p.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    p.count = 300;
    p.left_rows = std::vector<std::uint64_t>(p.count, UINT64_MAX);
    p.right_rows = std::vector<std::uint64_t>(p.count, 0);
    (*p.left_rows)[129] = 0;
    (*p.right_rows)[129] = first;
    (*p.left_rows)[200] = 0;
    p.radius = 1;
    for (int order = 0; order < 2; ++order) {
        auto q = p;
        if (order) std::swap(q.left_rows, q.right_rows);
        const auto label = "mixed SRIDs order " + std::to_string(order);
        auto* l = order ? other : point;
        auto* r = order ? point : other;
        const auto out = same(f, l, r, q, label);
        expect(out.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && out.message.find(expected) != std::string::npos,
               label + ": the diagnostic does not name pair 129's " + expected + ": " +
                   out.message);
        // A negative radius at a later present pair, in the same 32-pair step
        // or a later one, does not precede the earlier pair's SRID error; at
        // an earlier one it does.
        q.radius = 0;
        q.radii = std::vector<double>(p.count, 1);
        (*q.left_rows)[130] = (*q.right_rows)[130] = 0;
        for (const std::uint64_t later : {130, 200}) {
            (*q.radii)[later] = -1;
            expect(same(f, l, r, q, label + " later negative").status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                   label + ": a later negative radius preceded the SRID error");
            (*q.radii)[later] = 1;
        }
        (*q.radii)[129] = -1;
        expect(same(f, l, r, q, label + " earlier negative").status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
               label + ": the SRID error preceded an earlier negative radius");
        // A map entry outside its geometry, in the last tile, precedes both.
        (order ? *q.left_rows : *q.right_rows)[299] = 99;
        const auto range = same(f, l, r, q, label + " range");
        const auto side = order ? "left" : "right";
        expect(range.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   range.message ==
                       "distance pair 299 names a " + std::string(side) +
                           " row outside the geometry extent",
               label + ": range diagnostic " + range.message);
    }
}

}  // namespace

int main() {
    try {
        Fixture f;
        const std::vector<std::optional<std::string>> point_rows{
            "POINT(0 0)", std::nullopt,  "POINT EMPTY", "POINT(3 4)",
            "POINT(0.5 0.5)", "POINT(10 10)", "POINT(-1 2)", "POINT(6 6.5)"};
        const std::vector<std::optional<std::string>> region_rows{
            "POLYGON((0 0,1 0,1 1,0 1,0 0))",
            "MULTIPOLYGON(((5 5,6 5,6 6,5 6,5 5)),((8 8,9 8,9 9,8 9,8 8)))",
            std::nullopt,
            "POLYGON EMPTY",
            "POINT(2 2)",
            "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,8 2,8 8,2 8,2 2))"};
        auto points = f.decode(point_rows, CUGEO_GEOMETRY_CUDA_POINT);
        auto others = f.decode({"POINT(1 1)", "POINT EMPTY", std::nullopt, "POINT(5 5)",
                                "POINT(-3 -4)", "POINT(0 0)"},
                               CUGEO_GEOMETRY_CUDA_POINT);
        auto regions = f.decode(region_rows);
        const auto np = point_rows.size(), nr = region_rows.size();
        parity(f, points.value, others.value, np, 6, "Point/Point");
        parity(f, points.value, regions.value, np, nr, "Point/region");
        parity(f, regions.value, points.value, nr, np, "region/Point");
        auto foreign_points = f.decode(point_rows, CUGEO_GEOMETRY_CUDA_POINT, 3857);
        auto foreign_regions = f.decode(region_rows, CUGEO_GEOMETRY_CUDA_ANY, 3857);
        mixed_srids(f, points.value, foreign_points.value, 3, "(Point, 3857)");
        mixed_srids(f, points.value, foreign_regions.value, 1, "MultiPolygon");
        std::cout << "device DWithin pairs equal the host entry over Point/Point and both "
                     "Point/region orders\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
