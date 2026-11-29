// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Stored thresholds in tests/proximity/postgis-*.bin follow postgis_fixture.hpp
// comparison bands; radius zero uses the independent exact intersection model.
#include "../proximity/postgis_fixture.hpp"
#include "distance_pairs_fixture.hpp"

#include <cfloat>
#include <iostream>
#include <map>
#include <tuple>

using namespace distance_test;
using proximity_fixture::Case;

namespace {

// One column of the batch: Points, or regions in the four-slot layout.
struct Column {
    bool region = false;
    std::int32_t srid = 0;
    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, dimensions, families;
    std::vector<std::uint64_t> rows{0}, parts{0}, rings{0};

    std::uint64_t point(const std::array<double, 4>& xy, std::uint8_t state,
                        std::uint8_t dimension) {
        coordinates.insert(coordinates.end(), xy.begin(), xy.end());
        states.push_back(state);
        dimensions.push_back(dimension);
        return states.size() - 1;
    }
    std::uint64_t shape(const Case& c) {
        const auto ring_base = rings.size() - 1, vertex_base = coordinates.size() / 4;
        for (std::size_t j = 1; j < c.parts.size(); ++j) parts.push_back(ring_base + c.parts[j]);
        for (std::size_t j = 1; j < c.rings.size(); ++j) rings.push_back(vertex_base + c.rings[j]);
        rows.push_back(parts.size() - 1);
        coordinates.insert(coordinates.end(), c.coordinates.begin(), c.coordinates.end());
        states.push_back(c.rs);
        dimensions.push_back(c.rd);
        families.push_back(c.kind);
        return states.size() - 1;
    }
    Geometry upload(Fixture& f, std::uint64_t id) const {
        auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
        d.kind = region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
        d.rows = states.size();
        d.vertices = coordinates.size() / 4;
        d.coordinate_stride_bytes = 32;
        d.coordinates = coordinates.data();
        d.coordinates_bytes = coordinates.size() * 8;
        d.states = states.data();
        d.dimensions = dimensions.data();
        d.states_bytes = d.dimensions_bytes = states.size();
        d.identity = identity(id, srid);
        if (region) {
            d.parts = parts.size() - 1;
            d.rings = rings.size() - 1;
            d.families = families.data();
            d.families_bytes = families.size();
            d.row_parts = rows.data();
            d.part_rings = parts.data();
            d.ring_coordinates = rings.data();
            d.row_parts_bytes = rows.size() * 8;
            d.part_rings_bytes = parts.size() * 8;
            d.ring_coordinates_bytes = rings.size() * 8;
        }
        return f.upload(d);
    }
};

// One DWithin observation of a pair of the batch.
struct Entry {
    std::uint64_t point, other;
    proximity_fixture::Observation observation;
    bool nonempty;
    const std::string* name;
};

std::uint64_t observations = 0;
proximity_fixture::Coverage coverage;

void replay(Fixture& f, const Column& points, const Column& others,
            const std::vector<Entry>& entries) {
    if (entries.empty()) return;
    auto p = points.upload(f, 1), o = others.upload(f, 2);
    Pairs within;
    within.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    within.count = entries.size();
    within.left_rows.emplace();
    within.right_rows.emplace();
    within.radii.emplace();
    within.radii_valid.emplace();
    for (const auto& e : entries) {
        within.left_rows->push_back(e.point);
        within.right_rows->push_back(e.other);
        within.radii->push_back(e.observation.radius);
        within.radii_valid->push_back(e.observation.valid);
    }
    Pairs measure;
    measure.count = entries.size();
    measure.left_rows = within.left_rows;
    measure.right_rows = within.right_rows;
    for (int order = 0; order < 2; ++order) {
        Pairs w = within, m = measure;
        if (order) {
            std::swap(w.left_rows, w.right_rows);
            std::swap(m.left_rows, m.right_rows);
        }
        auto* left = order ? o.value : p.value;
        auto* right = order ? p.value : o.value;
        const auto booleans = f.run(left, right, w);
        check(booleans.status, f.diagnostic);
        const auto distances = f.run(left, right, m);
        check(distances.status, f.diagnostic);
        for (std::size_t k = 0; k < entries.size(); ++k) {
            const auto& e = entries[k];
            const auto& o = e.observation;
            const int actual = booleans.valid[k] ? booleans.booleans[k] : -1;
            ++observations;
            coverage.count(o, order);
            if (o.owed[order] != proximity_fixture::either && actual != o.owed[order]) {
                std::cerr << *e.name << " order=" << order << " radius=" << std::hexfloat
                          << o.radius << " owed=" << int(o.owed[order]) << " actual=" << actual
                          << "\n";
                throw std::runtime_error("DWithin corpus mismatch");
            }
            if (!e.nonempty || !o.valid || actual < 0) continue;
            const double accumulator =
                distances.valid[k] ? distances.distances[k] : double(FLT_MAX);
            if (int(o.radius >= accumulator) != actual) {
                std::cerr << *e.name << " order=" << order << " radius=" << std::hexfloat
                          << o.radius << " distance=" << accumulator << "\n";
                throw std::runtime_error("DWithin differs from radius >= ST_Distance");
            }
            ++observations;
        }
    }
}

// A guard case: one pair, a scalar radius, an expected error or answer.
void guard(Fixture& f, const Case& c, const proximity_fixture::Radius& r) {
    for (int order = 0; order < 2; ++order) {
        Column points, others;
        others.region = c.kind != 1;
        points.srid = c.srid[0];
        others.srid = c.srid[1];
        points.point(c.point, c.ps, c.pd);
        if (others.region) others.shape(c);
        else others.point(c.other, c.rs, c.rd);
        auto p = points.upload(f, 1), o = others.upload(f, 2);
        Pairs one;
        one.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        one.count = 1;
        std::memcpy(&one.radius, &r.bits, 8);
        if (!r.valid) {
            one.radius = 0;
            one.radii_valid = std::vector<std::uint8_t>{0};
        }
        const auto out = order ? f.run(o.value, p.value, one) : f.run(p.value, o.value, one);
        const int expected = r.expected[order];
        if (expected == -3) expect(out.status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS, c.name + " radius error");
        else if (expected == -2) expect(out.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, c.name + " CRS error");
        else {
            check(out.status, f.diagnostic);
            expect((out.valid[0] ? int(out.booleans[0]) : -1) == expected, c.name + " guard");
        }
        ++observations;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        expect(argc > 1, "proximity fixture paths required");
        Fixture f;
        std::uint64_t cases = 0;
        for (int arg = 1; arg < argc; ++arg) {
            const auto corpus = proximity_fixture::fixture(argv[arg]);
            // Batches by (other is a Point, SRID).
            using Key = std::tuple<bool, std::int32_t>;
            std::map<Key, std::tuple<Column, Column, std::vector<Entry>>> batches;
            for (const auto& c : corpus) {
                ++cases;
                if (c.guard) {
                    for (const auto& r : c.radii) guard(f, c, r);
                    continue;
                }
                auto& [points, others, entries] = batches[{c.kind == 1, c.srid[0]}];
                points.srid = others.srid = c.srid[0];
                others.region = c.kind != 1;
                const auto p = points.point(c.point, c.ps, c.pd);
                const auto o = others.region ? others.shape(c) : others.point(c.other, c.rs, c.rd);
                const bool nonempty = c.ps == CUGEO_GEOMETRY_CUDA_NONEMPTY && c.rs == CUGEO_GEOMETRY_CUDA_NONEMPTY;
                for (const auto& observation : proximity_fixture::observations(c))
                    entries.push_back({p, o, observation, nonempty, &c.name});
            }
            for (const auto& [key, batch] : batches)
                replay(f, std::get<0>(batch), std::get<1>(batch), std::get<2>(batch));
        }
        coverage.report("proximity corpora, " + std::to_string(cases) + " cases, both orders");
        std::cout << "{\"passed\":true,\"cases\":" << cases << ",\"observations\":" << observations
                  << "}\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
