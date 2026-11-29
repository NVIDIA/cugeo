// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exactness and contract tests for cugeo_geometry_cuda_count_scalar_region_points.
//
// The oracle is cugeo_geometry_cuda_evaluate_point_region with every Point targeting the
// same region row: the independent per-pair classifier that already defines
// strict NULL, typed-empty, CRS and orientation semantics. The fused count
// must equal the number of valid TRUE booleans for every operation, both SQL
// orientations, light (per-thread) and heavy (warp-cooperative) regions,
// holes, multipart islands, boundary points, vertices, NULL/EMPTY rows and
// partial Point ranges.
#include "cugeo/geometry/cuda/api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kTopology[] = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN,
                                      CUGEO_GEOMETRY_CUDA_COVERS,     CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES};


void expect(bool condition, std::string const& message) {
    if (!condition) throw std::runtime_error(message);
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);

    return value;
}

void check(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
}

struct GeometryOwner {
    cugeo_geometry_cuda_geometry* value{};
    ~GeometryOwner() { cugeo_geometry_cuda_geometry_release(value); }
};
struct ResultOwner {
    cugeo_geometry_cuda_result* value{};
    ~ResultOwner() { cugeo_geometry_cuda_result_release(value); }
};
struct ContextOwner {
    cugeo_geometry_cuda_context* value{};
    ~ContextOwner() { cugeo_geometry_cuda_context_release(value); }
};

struct Regions {
    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, families, dimensions;
    std::vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};

    using Ring = std::vector<std::pair<double, double>>;
    void ring(Ring const& vertices) {
        for (auto [x, y] : vertices) coordinates.insert(coordinates.end(), {x, y, 0, 0});
        ring_coordinates.push_back(coordinates.size() / 4);
    }
    void row(std::vector<std::vector<Ring>> const& parts, std::uint8_t family,
             std::uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        for (auto const& part : parts) {
            for (auto const& r : part) ring(r);
            part_rings.push_back(ring_coordinates.size() - 1);
        }
        row_parts.push_back(part_rings.size() - 1);
        states.push_back(state);
        families.push_back(family);
        dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    }
    cugeo_geometry_cuda_geometry_desc desc(std::uint64_t identity, std::int32_t srid) const {
        auto result = descriptor<cugeo_geometry_cuda_geometry_desc>();
        result.kind = CUGEO_GEOMETRY_CUDA_REGION;
        result.rows = states.size();
        result.parts = part_rings.size() - 1;
        result.rings = ring_coordinates.size() - 1;
        result.vertices = coordinates.size() / 4;
        result.coordinate_stride_bytes = 4 * sizeof(double);
        result.coordinates_bytes = coordinates.size() * sizeof(double);
        result.states_bytes = result.dimensions_bytes = result.families_bytes = states.size();
        result.row_parts_bytes = row_parts.size() * sizeof(std::uint64_t);
        result.part_rings_bytes = part_rings.size() * sizeof(std::uint64_t);
        result.ring_coordinates_bytes = ring_coordinates.size() * sizeof(std::uint64_t);
        result.coordinates = coordinates.data();
        result.states = states.data();
        result.families = families.data();
        result.dimensions = dimensions.data();
        result.row_parts = row_parts.data();
        result.part_rings = part_rings.data();
        result.ring_coordinates = ring_coordinates.data();
        result.identity.hi = result.identity.assurance_hi = identity;
        result.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        result.identity.srid = srid;
        return result;
    }
};

Regions::Ring square(double x0, double y0, double x1, double y1, bool clockwise = false) {
    Regions::Ring r = clockwise ? Regions::Ring{{x0, y0}, {x0, y1}, {x1, y1}, {x1, y0}, {x0, y0}}
                                : Regions::Ring{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}};
    return r;
}

// Densify every edge into `pieces` collinear segments; the region is
// unchanged but its vertex count forces the warp-cooperative schedule.
Regions::Ring densify(Regions::Ring const& ring, int pieces) {
    Regions::Ring out;
    for (std::size_t i = 0; i + 1 < ring.size(); ++i)
        for (int k = 0; k < pieces; ++k) {
            double const t = double(k) / pieces;
            out.push_back({ring[i].first + t * (ring[i + 1].first - ring[i].first),
                           ring[i].second + t * (ring[i + 1].second - ring[i].second)});
        }
    out.push_back(ring.back());
    return out;
}

Regions::Ring circle(double cx, double cy, double radius, int vertices) {
    Regions::Ring out;
    for (int i = 0; i < vertices; ++i) {
        double const a = 2 * 3.141592653589793 * i / vertices;
        out.push_back({cx + radius * std::cos(a), cy + radius * std::sin(a)});
    }
    out.push_back(out.front());
    return out;
}

cugeo_geometry_cuda_geometry_desc point_desc(std::vector<double> const& coordinates,
                               std::vector<std::uint8_t> const& states,
                               std::vector<std::uint8_t> const& dimensions,
                               std::uint64_t identity, std::int32_t srid) {
    auto result = descriptor<cugeo_geometry_cuda_geometry_desc>();
    result.kind = CUGEO_GEOMETRY_CUDA_POINT;
    result.rows = result.vertices = states.size();
    result.coordinate_stride_bytes = 4 * sizeof(double);
    result.coordinates_bytes = coordinates.size() * sizeof(double);
    result.states_bytes = result.dimensions_bytes = states.size();
    result.coordinates = coordinates.data();
    result.states = states.data();
    result.dimensions = dimensions.data();
    result.identity.hi = result.identity.assurance_hi = identity;
    result.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.identity.srid = srid;
    return result;
}

struct Outcome {
    cugeo_geometry_cuda_status status;
    std::uint64_t count;
    std::string message;
    // Per-Point values and validity over the requested range (mask calls and
    // the oracle only).
    std::vector<std::uint8_t> values{};
    std::vector<std::uint8_t> validity{};
};

Outcome oracle(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions,
               std::uint64_t rows, std::uint64_t region_row, std::uint32_t operation,
               std::uint32_t order, std::uint64_t first, std::uint64_t count) {
    std::vector<std::uint64_t> targets(rows, region_row);
    auto request = descriptor<cugeo_geometry_cuda_point_region_request>();
    request.operation = operation;
    request.operand_order = order;
    request.targets = targets.data();
    request.target_count = rows;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    ResultOwner result;
    auto const status = cugeo_geometry_cuda_evaluate_point_region(context, points, regions, &request,
                                                    &result.value, nullptr, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return {status, 0, diagnostic.message};
    std::vector<std::uint8_t> values(rows), validity(rows);
    check(cugeo_geometry_cuda_result_copy_booleans_host(result.value, values.data(), validity.data(), rows,
                                          &diagnostic),
          diagnostic);
    std::uint64_t total = 0;
    for (std::uint64_t i = first; i < first + count; ++i) total += values[i] && validity[i];
    Outcome outcome{CUGEO_GEOMETRY_CUDA_SUCCESS, total, {}};
    for (std::uint64_t i = first; i < first + count; ++i) {
        outcome.validity.push_back(validity[i] != 0);
        outcome.values.push_back(validity[i] != 0 && values[i] != 0);
    }
    return outcome;
}

// cugeo_geometry_cuda_evaluate_scalar_region_points: the per-Point result of the same pass.
Outcome fused_mask(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions,
                   std::uint64_t region_row, std::uint32_t operation, std::uint32_t order,
                   std::uint64_t first, std::uint64_t count) {
    auto request = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    request.operation = operation;
    request.operand_order = order;
    request.region_row = region_row;
    request.first_point = first;
    request.point_count = count;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    ResultOwner result;
    auto const status = cugeo_geometry_cuda_evaluate_scalar_region_points(context, points, regions, &request,
                                                            &result.value, nullptr, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
        expect(result.value == nullptr, "a failed mask call must not return a result");
        return {status, 0, diagnostic.message};
    }
    auto info = descriptor<cugeo_geometry_cuda_result_info>();
    check(cugeo_geometry_cuda_result_get_info(result.value, &info, &diagnostic), diagnostic);
    expect(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS && info.length == count, "mask result shape");
    std::vector<std::uint8_t> values(count), validity(count);
    if (count != 0) {
        check(cugeo_geometry_cuda_result_copy_booleans_host(result.value, values.data(), validity.data(), count,
                                              &diagnostic),
              diagnostic);
    }
    Outcome outcome{CUGEO_GEOMETRY_CUDA_SUCCESS, 0, {}};
    for (std::uint64_t i = 0; i < count; ++i) {
        outcome.validity.push_back(validity[i] != 0);
        outcome.values.push_back(validity[i] != 0 && values[i] != 0);
        outcome.count += outcome.values.back();
    }
    return outcome;
}

Outcome fused(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions,
              std::uint64_t region_row, std::uint32_t operation, std::uint32_t order,
              std::uint64_t first, std::uint64_t count, cugeo_geometry_cuda_stats* stats = nullptr) {
    auto request = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    request.operation = operation;
    request.operand_order = order;
    request.region_row = region_row;
    request.first_point = first;
    request.point_count = count;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::uint64_t value = UINT64_MAX;
    auto const status = cugeo_geometry_cuda_count_scalar_region_points(context, points, regions, &request,
                                                         &value, stats, &diagnostic);
    // The output is zeroed at entry, then written with the count on success.
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) expect(value == 0, "failure must leave the zeroed count");
    return {status, value, diagnostic.message};
}

// DWithin radius argument: nullopt is SQL NULL.
using Radius = std::optional<double>;

void set_radius(cugeo_geometry_cuda_scalar_region_point_count_request& request, Radius radius) {
    if (radius) {
        request.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS;
        std::memcpy(&request.reserved[0], &*radius, sizeof(double));
    } else {
        request.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_NULL_RADIUS;
    }
}

// The existing DWithin path: cugeo_geometry_cuda_evaluate_dwithin_pairs with explicit
// (Point, region_row) index maps in SQL operand order. A NULL radius is the
// scalar descriptor with validity 0.
Outcome dwithin_oracle(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions,
                       std::uint64_t rows, std::uint64_t region_row, std::uint32_t order,
                       Radius radius, std::uint64_t first, std::uint64_t count) {
    std::vector<std::uint64_t> point_map(rows), region_map(rows, region_row);
    for (std::uint64_t i = 0; i < rows; ++i) point_map[i] = i;
    bool const region_left = order == CUGEO_GEOMETRY_CUDA_REGION_POINT;
    auto request = descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
    request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
    request.pair_count = rows;
    request.left_indices = region_left ? region_map.data() : point_map.data();
    request.right_indices = region_left ? point_map.data() : region_map.data();
    request.left_indices_bytes = request.right_indices_bytes = rows * sizeof(std::uint64_t);
    request.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    request.radius.count = 1;
    request.radius.scalar_validity = radius.has_value();
    request.radius.scalar_value = radius.value_or(0);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    ResultOwner result;
    auto const status = cugeo_geometry_cuda_evaluate_dwithin_pairs(
        context, region_left ? regions : points, region_left ? points : regions, &request,
        &result.value, nullptr, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return {status, 0, diagnostic.message};
    std::vector<std::uint8_t> values(rows), validity(rows);
    check(cugeo_geometry_cuda_result_copy_booleans_host(result.value, values.data(), validity.data(), rows,
                                          &diagnostic),
          diagnostic);
    Outcome outcome{CUGEO_GEOMETRY_CUDA_SUCCESS, 0, {}};
    for (std::uint64_t i = first; i < first + count; ++i) {
        outcome.validity.push_back(validity[i] != 0);
        outcome.values.push_back(validity[i] != 0 && values[i] != 0);
        outcome.count += outcome.values.back();
    }
    return outcome;
}

Outcome dwithin_mask(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions,
                     std::uint64_t region_row, std::uint32_t order, Radius radius,
                     std::uint64_t first, std::uint64_t count, cugeo_geometry_cuda_stats* stats = nullptr) {
    auto request = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.operand_order = order;
    request.region_row = region_row;
    request.first_point = first;
    request.point_count = count;
    set_radius(request, radius);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    ResultOwner result;
    auto const status = cugeo_geometry_cuda_evaluate_scalar_region_points(context, points, regions, &request,
                                                            &result.value, stats, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
        expect(result.value == nullptr, "a failed DWithin mask call must not return a result");
        return {status, 0, diagnostic.message};
    }
    std::vector<std::uint8_t> values(count), validity(count);
    if (count != 0) {
        check(cugeo_geometry_cuda_result_copy_booleans_host(result.value, values.data(), validity.data(), count,
                                              &diagnostic),
              diagnostic);
    }
    Outcome outcome{CUGEO_GEOMETRY_CUDA_SUCCESS, 0, {}};
    for (std::uint64_t i = 0; i < count; ++i) {
        outcome.validity.push_back(validity[i] != 0);
        outcome.values.push_back(validity[i] != 0 && values[i] != 0);
        outcome.count += outcome.values.back();
    }
    return outcome;
}

Outcome dwithin_count(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions,
                      std::uint64_t region_row, std::uint32_t order, Radius radius,
                      std::uint64_t first, std::uint64_t count, cugeo_geometry_cuda_stats* stats = nullptr) {
    auto request = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.operand_order = order;
    request.region_row = region_row;
    request.first_point = first;
    request.point_count = count;
    set_radius(request, radius);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::uint64_t value = UINT64_MAX;
    auto const status = cugeo_geometry_cuda_count_scalar_region_points(context, points, regions, &request,
                                                         &value, stats, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) expect(value == 0, "failure must leave the zeroed count");
    return {status, value, diagnostic.message};
}

std::string radius_label(Radius radius) {
    if (!radius) return "NULL";
    char text[64];
    std::snprintf(text, sizeof(text), "%a", *radius);
    return text;
}

}  // namespace

int main() try {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = UINT64_C(256) * 1024 * 1024;

    options.host_output_bytes = 16 * 1024 * 1024;
    options.output_rows = 1 << 20;
    options.point_tile = 4096;
    options.work_per_launch = 4096;
    ContextOwner context;
    check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context.value, &diagnostic), diagnostic);

    Regions regions;
    // 0: light square (per-thread schedule).
    regions.row({{square(0, 0, 10, 10)}}, 3);
    // 1: heavy circle with a clockwise square hole (warp schedule).
    regions.row({{circle(50, 50, 20, 400), square(45, 45, 55, 55, true)}}, 3);
    // 2: light MultiPolygon: shell with hole plus an island inside the hole.
    regions.row({{square(100, 100, 110, 110), square(103, 103, 107, 107, true)},
                 {square(104, 104, 106, 106)}},
                6);
    // 3: the same MultiPolygon densified to force the warp schedule.
    regions.row({{densify(square(100, 100, 110, 110), 12),
                  densify(square(103, 103, 107, 107, true), 12)},
                 {densify(square(104, 104, 106, 106), 12)}},
                6);
    // 4: NULL row. 5: typed EMPTY row.
    regions.row({}, 3, CUGEO_GEOMETRY_CUDA_NULL);
    regions.row({}, 3, CUGEO_GEOMETRY_CUDA_EMPTY);
    // 6: heavy concave comb (deep teeth) to stress winding across lanes.
    {
        Regions::Ring comb{{200, 200}};
        for (int tooth = 0; tooth < 40; ++tooth) {
            double const x = 200 + tooth;
            comb.push_back({x + 0.5, 200});
            comb.push_back({x + 0.5, 230});
            comb.push_back({x + 1.0, 230});
            comb.push_back({x + 1.0, 200.5});
        }
        comb.push_back({240, 199});
        comb.push_back({200, 199});
        comb.push_back({200, 200});
        regions.row({{comb}}, 3);
    }
    constexpr std::uint64_t region_rows = 7;

    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, dimensions;
    auto add = [&](double x, double y, std::uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        coordinates.insert(coordinates.end(), {x, y, 0, 0});
        states.push_back(state);
        dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    };
    // Every region vertex (boundary by construction).
    for (std::size_t v = 0; v < regions.coordinates.size(); v += 4)
        add(regions.coordinates[v], regions.coordinates[v + 1]);
    // Half-unit lattices over each region's envelope: edges, hole boundaries,
    // island boundaries and comb teeth all land on lattice points.
    for (auto [x0, x1, y0, y1] : std::vector<std::array<double, 4>>{
             {-2, 12, -2, 12}, {28, 72, 28, 72}, {98, 112, 98, 112}, {198, 242, 197, 232}})
        for (double x = x0; x <= x1; x += 0.5)
            for (double y = y0; y <= y1; y += 0.5) add(x, y);
    std::mt19937_64 random(20260922);
    std::uniform_real_distribution<double> uniform(-5, 245);
    for (int i = 0; i < 20000; ++i) add(uniform(random), uniform(random));
    for (int i = 0; i < 97; ++i) add(5, 5, CUGEO_GEOMETRY_CUDA_NULL);
    for (int i = 0; i < 53; ++i) add(std::nan(""), std::nan(""), CUGEO_GEOMETRY_CUDA_EMPTY);
    std::uint64_t const point_rows = states.size();

    auto const region_desc = regions.desc(701, 3857);
    GeometryOwner region_geometry;
    check(cugeo_geometry_cuda_geometry_upload(context.value, &region_desc, &region_geometry.value, &diagnostic),
          diagnostic);
    auto const points_desc = point_desc(coordinates, states, dimensions, 702, 3857);
    GeometryOwner point_geometry;
    check(cugeo_geometry_cuda_geometry_upload(context.value, &points_desc, &point_geometry.value, &diagnostic),
          diagnostic);

    std::uint64_t cases = 0, nonzero = 0;
    for (std::uint64_t row = 0; row < region_rows; ++row)
        for (std::uint32_t operation : kTopology)
            for (std::uint32_t order = CUGEO_GEOMETRY_CUDA_POINT_REGION; order <= CUGEO_GEOMETRY_CUDA_REGION_POINT; ++order) {
                for (auto [first, count] : std::vector<std::pair<std::uint64_t, std::uint64_t>>{
                         {0, point_rows}, {37, point_rows / 3}, {point_rows - 150, 150}, {11, 0}}) {
                    auto const expected = oracle(context.value, point_geometry.value,
                                                 region_geometry.value, point_rows, row,
                                                 operation, order, first, count);
                    cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
                    auto const actual = fused(context.value, point_geometry.value,
                                              region_geometry.value, row, operation, order,
                                              first, count, &stats);
                    auto const label = "row " + std::to_string(row) + " op " +
                                       std::to_string(operation) + " order " +
                                       std::to_string(order) + " range " +
                                       std::to_string(first) + "+" + std::to_string(count);
                    expect(expected.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "oracle failed: " + label + ": " + expected.message);
                    expect(actual.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "fused failed: " + label + ": " + actual.message);
                    expect(actual.count == expected.count,
                           "count mismatch " + label + ": fused " + std::to_string(actual.count) +
                               " oracle " + std::to_string(expected.count));
                    expect(stats.matched_pairs == actual.count &&
                               stats.refinement_pairs >= stats.matched_pairs &&
                               stats.candidate_pairs >= stats.refinement_pairs &&
                               stats.kernel_launches == (count ? 3u : 0u),
                           "telemetry: " + label);
                    // The per-Point mask of the same pass equals the oracle row
                    // for row (value and SQL NULL), not just in total.
                    auto const mask = fused_mask(context.value, point_geometry.value,
                                                 region_geometry.value, row, operation, order,
                                                 first, count);
                    expect(mask.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "mask failed: " + label + ": " + mask.message);
                    expect(mask.values == expected.values && mask.validity == expected.validity &&
                               mask.count == expected.count,
                           "mask mismatch " + label);
                    ++cases;
                    nonzero += actual.count != 0;
                }
            }
    expect(nonzero >= 60, "exactness matrix must exercise nonzero counts: " + std::to_string(nonzero));

    // Densified MultiPolygon is the same point set as the light one.
    for (std::uint32_t operation : kTopology) {
        auto const light = fused(context.value, point_geometry.value, region_geometry.value, 2,
                                 operation, CUGEO_GEOMETRY_CUDA_POINT_REGION, 0, point_rows);
        auto const heavy = fused(context.value, point_geometry.value, region_geometry.value, 3,
                                 operation, CUGEO_GEOMETRY_CUDA_POINT_REGION, 0, point_rows);
        expect(light.status == CUGEO_GEOMETRY_CUDA_SUCCESS && heavy.status == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                   light.count == heavy.count,
               "light and warp schedules must agree on identical geometry");
    }

    // CRS: strict NULL precedes CRS; Covers typed-empty precedes CRS; any
    // other present pair rejects the complete call exactly like the oracle.
    auto const foreign_desc = point_desc(coordinates, states, dimensions, 703, 4326);
    GeometryOwner foreign;
    check(cugeo_geometry_cuda_geometry_upload(context.value, &foreign_desc, &foreign.value, &diagnostic),
          diagnostic);
    for (std::uint64_t row = 0; row < region_rows; ++row)
        for (std::uint32_t operation : kTopology)
            for (std::uint32_t order = CUGEO_GEOMETRY_CUDA_POINT_REGION; order <= CUGEO_GEOMETRY_CUDA_REGION_POINT; ++order) {
                auto const expected = oracle(context.value, foreign.value, region_geometry.value,
                                             point_rows, row, operation, order, 0, point_rows);
                auto const actual = fused(context.value, foreign.value, region_geometry.value, row,
                                          operation, order, 0, point_rows);
                auto const label = "crs row " + std::to_string(row) + " op " +
                                   std::to_string(operation) + " order " + std::to_string(order);
                expect(actual.status == expected.status,
                       "CRS status mismatch " + label + ": fused " +
                           std::to_string(actual.status) + " oracle " +
                           std::to_string(expected.status));
                if (actual.status == CUGEO_GEOMETRY_CUDA_SUCCESS)
                    expect(actual.count == expected.count, "CRS count mismatch " + label);
                auto const mask = fused_mask(context.value, foreign.value, region_geometry.value,
                                             row, operation, order, 0, point_rows);
                expect(mask.status == expected.status, "CRS mask status mismatch " + label);
                if (mask.status == CUGEO_GEOMETRY_CUDA_SUCCESS)
                    expect(mask.values == expected.values && mask.validity == expected.validity,
                           "CRS mask mismatch " + label);
                ++cases;
            }
    expect(fused(context.value, foreign.value, region_geometry.value, 0, CUGEO_GEOMETRY_CUDA_INTERSECTS,
                 CUGEO_GEOMETRY_CUDA_POINT_REGION, 0, point_rows)
                   .status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
           "present mixed-SRID pairs must raise CRS mismatch");
    expect(fused(context.value, foreign.value, region_geometry.value, 4, CUGEO_GEOMETRY_CUDA_INTERSECTS,
                 CUGEO_GEOMETRY_CUDA_POINT_REGION, 0, point_rows)
                   .count == 0,
           "a NULL scalar region counts zero before CRS");

    // Descriptor contract.
    auto invalid = [&](auto mutate, cugeo_geometry_cuda_status expected, char const* label) {
        auto request = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
        request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        request.region_row = 0;
        request.point_count = point_rows;
        std::uint64_t value = UINT64_MAX;
        std::uint64_t* output = &value;
        mutate(request, output);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto const status = cugeo_geometry_cuda_count_scalar_region_points(
            context.value, point_geometry.value, region_geometry.value, &request, output, nullptr,
            &d);
        expect(status == expected, std::string("descriptor contract: ") + label + " returned " +
                                       std::to_string(status));
        if (output != nullptr)
            expect(value == 0, std::string("descriptor contract: ") + label +
                                   " must zero the count at entry");
    };
    using Request = cugeo_geometry_cuda_scalar_region_point_count_request;
    invalid([](Request& r, std::uint64_t*&) { r.region_row = region_rows; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "region row extent");
    invalid([](Request& r, std::uint64_t*&) { r.first_point = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "point range extent");
    invalid([](Request& r, std::uint64_t*&) { r.operation = CUGEO_GEOMETRY_CUDA_DWITHIN; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "DWithin without a radius flag");
    invalid([](Request& r, std::uint64_t*&) {
                r.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
                r.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS | CUGEO_GEOMETRY_CUDA_SCALAR_REGION_NULL_RADIUS;
            },
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "DWithin with both radius flags");
    invalid([](Request& r, std::uint64_t*&) {
                r.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
                r.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_NULL_RADIUS;
                r.reserved[0] = 1;
            },
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "NULL radius with radius bits");
    invalid([](Request& r, std::uint64_t*&) {
                r.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
                r.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS;
                r.reserved[1] = 1;
            },
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "DWithin reserved[1]");
    invalid([](Request& r, std::uint64_t*&) {
                r.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
                r.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS | 4;
            },
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown flag bit");
    invalid([](Request& r, std::uint64_t*&) {
                r.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS;
                r.reserved[0] = 1;
            },
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "topology with a radius");
    invalid([](Request& r, std::uint64_t*&) {
                r.operation = 8;
                r.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS;
            },
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "operation 8 with a radius flag");
    invalid([](Request& r, std::uint64_t*&) { r.operation = 8; }, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "operation 8");
    invalid([](Request& r, std::uint64_t*&) { r.operation = 0; }, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "operation zero");
    invalid([](Request& r, std::uint64_t*&) { r.operand_order = 2; }, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "orientation");
    invalid([](Request& r, std::uint64_t*&) { r.flags = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "flags");
    invalid([](Request& r, std::uint64_t*&) { r.reserved[3] = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "reserved");
    invalid([](Request&, std::uint64_t*& output) { output = nullptr; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "missing output");
    invalid([](Request& r, std::uint64_t*&) { r.struct_size = 8; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "short descriptor");
    // The mask entry shares the descriptor contract.
    {
        auto mask_invalid = [&](auto mutate, cugeo_geometry_cuda_status expected, char const* label) {
            auto request = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
            request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            request.point_count = point_rows;
            mutate(request);
            cugeo_geometry_cuda_result* out = nullptr;
            auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
            auto const status = cugeo_geometry_cuda_evaluate_scalar_region_points(
                context.value, point_geometry.value, region_geometry.value, &request, &out,
                nullptr, &d);
            expect(status == expected && out == nullptr,
                   std::string("mask descriptor contract: ") + label);
        };
        mask_invalid([](Request& r) { r.region_row = region_rows; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                     "region row extent");
        mask_invalid([](Request& r) { r.first_point = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                     "point range extent");
        mask_invalid([](Request& r) { r.operation = CUGEO_GEOMETRY_CUDA_DWITHIN; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                     "DWithin without a radius flag");
        mask_invalid(
            [](Request& r) {
                r.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
                r.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_NULL_RADIUS;
                r.reserved[0] = 1;
            },
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "NULL radius with radius bits");
        mask_invalid([](Request& r) { r.flags = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "flags");
        mask_invalid([](Request& r) { r.reserved[0] = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved");
    }
    {
        auto request = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
        request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        std::uint64_t value = 0;
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        expect(cugeo_geometry_cuda_count_scalar_region_points(context.value, region_geometry.value,
                                                point_geometry.value, &request, &value, nullptr,
                                                &d) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
               "swapped geometry kinds must be unsupported");
    }

    // ---- DWithin mode ------------------------------------------------------
    // Oracle: cugeo_geometry_cuda_evaluate_dwithin_pairs (the proximity pairs classifier),
    // point by point, value and SQL NULL, for every region row of both
    // geometries, both SQL orientations and a radius matrix spanning 0, -0,
    // subnormal, tiny, the Q3 radius, huge, FLT_MAX (the sentinel), +inf,
    // NaN and NULL; negative radii and CRS must fail exactly like it. The
    // extra rows break the coarse-box premises (coordinates beyond binary32,
    // vertex steps below 2^-400) or sit at extreme scales, each in a light
    // (per-thread) and a densified heavy (warp) form.
    std::uint64_t dwithin_cases = 0, dwithin_nonzero = 0, dwithin_rejecting = 0;
    {
        Regions extra;
        auto both = [&](Regions::Ring const& ring) {
            extra.row({{ring}}, 3);
            extra.row({{densify(ring, 20)}}, 3);
        };
        both(square(1e300, 1e300, 1.5e300, 1.5e300));   // 0,1 beyond binary32: no box
        both(square(0, 0, 1e-125, 1e-125));             // 2,3 steps below 2^-400: no box
        both(square(0, 0, 1e-100, 1e-100));             // 4,5 tiny but conditioned
        both(square(1e30, 1e30, 1e30 + 1e17, 1e30 + 1e17));  // 6,7 large within binary32
        both(square(0, 0, 10, 10));                     // 8,9 the unit test square
        constexpr std::uint64_t extra_rows = 10;

        double const flt_max = std::numeric_limits<float>::max();
        std::vector<Radius> radii{0.0, -0.0, std::numeric_limits<double>::denorm_min(), 1e-300,
                                  1e-125, 1e-100, 1e-9, 0.045, 0.5, 1.0, 3.0, 1e6, 1e17,
                                  std::nextafter(flt_max, 0.0), flt_max, 1e300,
                                  std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::quiet_NaN(), std::nullopt};

        // Points: the topology matrix plus points straddling every radius
        // around every box (edge midpoints and corners, relative offsets
        // down to one ulp and around the coarse margin).
        auto dw_coordinates = coordinates;
        auto dw_states = states;
        auto dw_dimensions = dimensions;
        auto dw_add = [&](double x, double y) {
            if (!std::isfinite(x) || !std::isfinite(y)) return;
            dw_coordinates.insert(dw_coordinates.end(), {x, y, 0, 0});
            dw_states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
            dw_dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
        };
        std::vector<std::array<double, 4>> boxes{
            {0, 0, 10, 10}, {1e300, 1e300, 1.5e300, 1.5e300}, {0, 0, 1e-125, 1e-125},
            {0, 0, 1e-100, 1e-100}, {1e30, 1e30, 1e30 + 1e17, 1e30 + 1e17},
            {100, 100, 110, 110}, {103, 103, 107, 107}, {104, 104, 106, 106}, {45, 45, 55, 55}};
        std::vector<double> factors{0.5, 1 - 0x1p-20, 1 - 0x1p-45, 1 - 0x1p-52, 1, 1 + 0x1p-52,
                                    1 + 0x1p-45, 1 + 0x1p-41, 1 + 0x1p-39, 1 + 0x1p-35, 1 + 0x1p-20, 2};
        for (auto [x0, y0, x1, y1] : boxes) {
            double const mx = x0 / 2 + x1 / 2, my = y0 / 2 + y1 / 2;
            dw_add(mx, my);
            for (auto const& radius : radii) {
                if (!radius || !(*radius > 0) || !std::isfinite(*radius)) continue;
                double const r = *radius;
                for (double f : factors) {
                    dw_add(x1 + r * f, my);
                    dw_add(x0 - r * f, my);
                    dw_add(mx, y1 + r * f);
                    dw_add(mx, y0 - r * f);
                    dw_add(x1 + r * f * 0.7071067811865476, y1 + r * f * 0.7071067811865476);
                    // Inside the box, r*f from an edge (holes and islands).
                    dw_add(x1 - r * f, my);
                    dw_add(mx, y0 + r * f);
                }
                dw_add(std::nextafter(x1 + r, INFINITY), my);
                dw_add(std::nextafter(x1 + r, -INFINITY), my);
                // Around the coarse margin: radius + (radius + M) * 2^-40.
                double const m = std::max({std::fabs(x0), std::fabs(x1), std::fabs(y0), std::fabs(y1)});
                for (double k : {0.25, 0.5, 1.0, 2.0, 4.0})
                    dw_add(x1 + r + (r + std::max(m, std::fabs(x1 + r))) * 0x1p-40 * k, my);
            }
        }
        std::uint64_t const dw_rows = dw_states.size();

        auto const extra_desc = extra.desc(711, 3857);
        GeometryOwner extra_geometry;
        check(cugeo_geometry_cuda_geometry_upload(context.value, &extra_desc, &extra_geometry.value, &diagnostic),
              diagnostic);
        auto const dw_desc = point_desc(dw_coordinates, dw_states, dw_dimensions, 712, 3857);
        GeometryOwner dw_points;
        check(cugeo_geometry_cuda_geometry_upload(context.value, &dw_desc, &dw_points.value, &diagnostic),
              diagnostic);

        struct Target { cugeo_geometry_cuda_geometry* geometry; std::uint64_t rows; char const* name; };
        for (auto const& target : {Target{region_geometry.value, region_rows, "base"},
                                   Target{extra_geometry.value, extra_rows, "extra"}})
            for (std::uint64_t row = 0; row < target.rows; ++row)
                for (std::uint32_t order = CUGEO_GEOMETRY_CUDA_POINT_REGION; order <= CUGEO_GEOMETRY_CUDA_REGION_POINT; ++order)
                    for (auto const& radius : radii) {
                        auto const expected = dwithin_oracle(context.value, dw_points.value,
                                                             target.geometry, dw_rows, row, order,
                                                             radius, 0, dw_rows);
                        auto const label = std::string(target.name) + " row " + std::to_string(row) +
                                           " order " + std::to_string(order) + " radius " +
                                           radius_label(radius);
                        expect(expected.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "DWithin oracle failed: " + label + ": " + expected.message);
                        for (auto [first, count] : std::vector<std::pair<std::uint64_t, std::uint64_t>>{
                                 {0, dw_rows}, {37, dw_rows / 3}, {dw_rows - 150, 150}, {11, 0}}) {
                            auto const range = label + " range " + std::to_string(first) + "+" +
                                               std::to_string(count);
                            std::vector<std::uint8_t> values(expected.values.begin() + first,
                                                             expected.values.begin() + first + count);
                            std::vector<std::uint8_t> validity(expected.validity.begin() + first,
                                                               expected.validity.begin() + first + count);
                            std::uint64_t total = 0;
                            for (auto v : values) total += v;
                            cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
                            auto const mask = dwithin_mask(context.value, dw_points.value,
                                                           target.geometry, row, order, radius,
                                                           first, count, &stats);
                            expect(mask.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
                                   "DWithin mask failed: " + range + ": " + mask.message);
                            if (mask.values != values || mask.validity != validity) {
                                for (std::uint64_t i = 0; i < count; ++i)
                                    if (mask.values[i] != values[i] || mask.validity[i] != validity[i]) {
                                        char where[160];
                                        std::snprintf(where, sizeof(where), " point %llu (%a, %a): %d/%d vs oracle %d/%d",
                                                      static_cast<unsigned long long>(first + i),
                                                      dw_coordinates[4 * (first + i)],
                                                      dw_coordinates[4 * (first + i) + 1],
                                                      mask.values[i], mask.validity[i], values[i],
                                                      validity[i]);
                                        throw std::runtime_error("DWithin mask mismatch " + range + where);
                                    }
                            }
                            // Two launches and one host synchronization per call.
                            expect(stats.kernel_launches == (count ? 2u : 0u) && stats.scalar_reads == 1 &&
                                       stats.matched_pairs == total &&
                                       stats.refinement_pairs >= stats.matched_pairs &&
                                       stats.candidate_pairs >= stats.refinement_pairs,
                                   "DWithin telemetry: " + range);
                            dwithin_rejecting += stats.refinement_pairs < stats.candidate_pairs;
                            auto const counted = dwithin_count(context.value, dw_points.value,
                                                               target.geometry, row, order, radius,
                                                               first, count);
                            expect(counted.status == CUGEO_GEOMETRY_CUDA_SUCCESS && counted.count == total,
                                   "DWithin count mismatch " + range);
                            ++dwithin_cases;
                            dwithin_nonzero += total != 0;
                        }
                    }
        expect(dwithin_nonzero >= 200 && dwithin_rejecting >= 100,
               "DWithin matrix must exercise TRUE results and box rejection: " +
                   std::to_string(dwithin_nonzero) + " / " + std::to_string(dwithin_rejecting));
        // Box premises: rows beyond binary32 or with sub-2^-400 steps never
        // reject; the conditioned rows do.
        for (std::uint64_t row : {0u, 1u, 2u, 3u, 4u, 8u}) {
            cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
            auto const outcome = dwithin_mask(context.value, dw_points.value, extra_geometry.value,
                                              row, CUGEO_GEOMETRY_CUDA_POINT_REGION, 0.5, 0, dw_rows, &stats);
            expect(outcome.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "premise probe");
            bool const rejects = stats.refinement_pairs < stats.candidate_pairs;
            expect(rejects == (row >= 4), "coarse-box premise for extra row " + std::to_string(row));
        }

        // Negative radius: fails exactly like the pairs classifier (message
        // included) whenever a present pair exists; a NULL region row or a
        // NULL radius yields all NULL instead.
        GeometryOwner foreign;
        auto const foreign_desc = point_desc(dw_coordinates, dw_states, dw_dimensions, 713, 4326);
        check(cugeo_geometry_cuda_geometry_upload(context.value, &foreign_desc, &foreign.value, &diagnostic),
              diagnostic);
        for (cugeo_geometry_cuda_geometry* pts : {dw_points.value, foreign.value})
            for (std::uint64_t row = 0; row < region_rows; ++row)
                for (std::uint32_t order = CUGEO_GEOMETRY_CUDA_POINT_REGION; order <= CUGEO_GEOMETRY_CUDA_REGION_POINT; ++order)
                    for (Radius radius : {Radius{-1.0}, Radius{-std::numeric_limits<double>::denorm_min()},
                                          Radius{-std::numeric_limits<double>::infinity()}, Radius{1.0},
                                          Radius{std::numeric_limits<double>::quiet_NaN()}, Radius{}}) {
                        auto const label = std::string(pts == foreign.value ? "foreign" : "same") +
                                           " row " + std::to_string(row) + " order " +
                                           std::to_string(order) + " radius " + radius_label(radius);
                        auto const expected = dwithin_oracle(context.value, pts, region_geometry.value,
                                                             dw_rows, row, order, radius, 0, dw_rows);
                        auto const mask = dwithin_mask(context.value, pts, region_geometry.value, row,
                                                       order, radius, 0, dw_rows);
                        auto const counted = dwithin_count(context.value, pts, region_geometry.value,
                                                           row, order, radius, 0, dw_rows);
                        expect(mask.status == expected.status && counted.status == expected.status,
                               "DWithin error status " + label + ": mask " + std::to_string(mask.status) +
                                   " count " + std::to_string(counted.status) + " oracle " +
                                   std::to_string(expected.status) + " (" + expected.message + ")");
                        if (expected.status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
                            expect(mask.values == expected.values && mask.validity == expected.validity &&
                                       counted.count == expected.count,
                                   "DWithin error-matrix values " + label);
                        } else {
                            expect(mask.message == expected.message && counted.message == expected.message,
                                   "DWithin error message " + label + ": '" + mask.message + "' vs '" +
                                       expected.message + "'");
                        }
                        ++dwithin_cases;
                    }
        expect(dwithin_mask(context.value, dw_points.value, region_geometry.value, 0,
                            CUGEO_GEOMETRY_CUDA_POINT_REGION, -1.0, 0, dw_rows)
                       .status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
               "a negative radius on present pairs must fail");
        expect(dwithin_mask(context.value, foreign.value, region_geometry.value, 0,
                            CUGEO_GEOMETRY_CUDA_REGION_POINT, 1.0, 0, dw_rows)
                       .status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
               "present mixed-SRID DWithin pairs must fail");
        // The exact SQL oracle text (pinned reference image), operands in SQL
        // order: ST_DWithin(point, region) and ST_DWithin(region, point).
        for (auto [order, text] : std::vector<std::pair<std::uint32_t, std::string>>{
                 {CUGEO_GEOMETRY_CUDA_POINT_REGION,
                  "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 4326) != (Polygon, 3857)"},
                 {CUGEO_GEOMETRY_CUDA_REGION_POINT,
                  "LWGEOM_dwithin: Operation on mixed SRID geometries (Polygon, 3857) != (Point, 4326)"}}) {
            auto const mask = dwithin_mask(context.value, foreign.value, region_geometry.value, 0,
                                           order, 1.0, 0, dw_rows);
            auto const counted = dwithin_count(context.value, foreign.value, region_geometry.value, 0,
                                               order, 1.0, 0, dw_rows);
            expect(mask.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && mask.message == text &&
                       counted.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && counted.message == text,
                   "DWithin CRS message in SQL operand order: '" + mask.message + "' / '" +
                       counted.message + "' want '" + text + "'");
        }
    }
    std::cout << "scalar-region DWithin: " << dwithin_cases << " oracle cases, " << dwithin_nonzero
              << " nonzero, " << dwithin_rejecting << " with box rejections\n";
    std::cout << "scalar-region Point count and mask: " << cases << " oracle cases, " << point_rows
              << " points, " << nonzero << " nonzero\n";
    return 0;
} catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
