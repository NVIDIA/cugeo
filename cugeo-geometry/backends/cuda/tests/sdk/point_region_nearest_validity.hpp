// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Captured validity shapes and distance-Point rankings; needs CUGEO_GEOMETRY_CUDA_SOURCE_DIR.

#include "../geometry/exact_distance_reference.hpp"
#include "point_region_nearest_fixture.hpp"
#include "validity_shapes.hpp"

#include <algorithm>

namespace {

// Assurance is MISSING because these captured validity shapes include invalid polygons.
struct ValidityTargets {
    HostPoints points;
    HostRegions regions;
    uint64_t targets = 0;
    std::vector<std::vector<Row>> ranked;

    // The reference band `2^-45 S + 2^-510` of Point `query` and row
    // `target`, S their largest finite coordinate magnitude
    // (contracts/distance-pairs.md).
    double band(uint64_t query, uint64_t target) const {
        double scale = 0;
        for (const double c : {points.coordinates[4 * query], points.coordinates[4 * query + 1]})
            if (std::isfinite(c)) scale = std::fmax(scale, std::fabs(c));
        for (auto part = regions.row_parts[target]; part < regions.row_parts[target + 1]; ++part)
            for (auto ring = regions.part_rings[part]; ring < regions.part_rings[part + 1]; ++ring)
                for (auto v = regions.ring_coordinates[ring]; v < regions.ring_coordinates[ring + 1];
                     ++v)
                    for (const double c :
                         {regions.coordinates[4 * v], regions.coordinates[4 * v + 1]})
                        if (std::isfinite(c)) scale = std::fmax(scale, std::fabs(c));
        return exact_distance::reference_band(scale);
    }
};

ValidityTargets validity_targets() {
    const std::string directory = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/validity";
    const auto shapes = validity::shapes(directory + "/shapes.tsv");
    const auto queries = validity::points(directory, "distance");
    const auto distances = validity::distances(directory);
    std::vector<RegionRow> rows;
    for (const auto& shape : shapes)
        rows.push_back({shape.empty() ? uint8_t(CUGEO_GEOMETRY_CUDA_EMPTY) : uint8_t(CUGEO_GEOMETRY_CUDA_NONEMPTY),
                        shape.family(), shape.parts});
    std::vector<PointRow> points;
    for (const auto& [x, y] : queries) points.push_back({x, y});
    ValidityTargets out{HostPoints(points), HostRegions(rows), rows.size(), {}};
    out.regions.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    out.ranked.resize(queries.size());
    for (uint64_t q = 0; q < queries.size(); ++q) {
        for (uint64_t t = 0; t < shapes.size(); ++t)
            if (const auto& d = distances.at({shapes[t].id, q})) out.ranked[q].push_back({q, t, *d});
        std::stable_sort(out.ranked[q].begin(), out.ranked[q].end(),
                         [](const Row& a, const Row& b) { return a.distance < b.distance; });
    }
    return out;
}

}  // namespace
