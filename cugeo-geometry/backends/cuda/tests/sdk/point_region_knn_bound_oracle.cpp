// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Certificates are compared with PostgreSQL float8 aggregation of the exact
// cursor's output, independently of the bound approximation.
#include "point_region_nearest_fixture.hpp"
#include "point_region_nearest_validity.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdio>
#include <random>
#include <set>

namespace {

// Rows compared with an oracle value so far, for main to see that a fixture
// checked something.
uint64_t cases = 0;

constexpr uint32_t kAggregates[] = {CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG, CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM,
                                    CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN, CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX};
constexpr uint32_t kDirections[] = {CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER,
                                    CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER};

const char* aggregate_name(uint32_t aggregate) {
    switch (aggregate) {
    case CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG: return "AVG";
    case CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM: return "SUM";
    case CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN: return "MIN";
    default: return "MAX";
    }
}

cugeo_geometry_cuda_point_region_knn_bound_request bound_request(
    const Handles& handles, uint64_t count, uint64_t k, uint32_t aggregate,
    uint32_t direction, uint32_t flags, double lower_range = 0.0) {
    const auto nearest = request(handles, 0, count, k);
    auto out = descriptor<cugeo_geometry_cuda_point_region_knn_bound_request>();
    out.distance_mode = nearest.distance_mode;
    out.aggregate = aggregate;
    out.direction = direction;
    out.flags = flags;
    out.query_count = count;
    out.k = k;
    out.lower_range = lower_range;
    out.expected_query_identity = nearest.expected_query_identity;
    out.expected_region_identity = nearest.expected_region_identity;
    return out;
}

// Exact output distances per query, in the cursor's consumption order.
std::vector<std::vector<double>> exact_sequences(Handles& handles,
                                                 uint64_t count, uint64_t k) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto nearest = request(handles, 0, count, k);
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &nearest,
             &cursor, nullptr, &diagnostic),
         diagnostic, "oracle exact cursor create");
    const auto rows = drain(cursor, 64, 1ull << 30);
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    std::vector<std::vector<double>> output(count);
    for (const auto& row : rows) {
        // A zero distance is +0, so MAX and MIN folds need no sign rule.
        expect(!std::signbit(row.distance), "exact distance with a sign bit");
        output[row.query].push_back(row.distance);
    }
    return output;
}

// PostgreSQL float8 aggregate of an ascending exact sequence: float8_accum /
// float8pl add in binary64 round-to-nearest in consumption order.
double postgres_value(const std::vector<double>& sequence,
                      uint32_t aggregate) {
    volatile double sum = 0.0;
    for (double value : sequence) sum = sum + value;
    switch (aggregate) {
    case CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG: return sum / double(sequence.size());
    case CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM: return sum;
    case CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN: return sequence.front();
    default: return sequence.back();
    }
}

std::vector<double> certificates(Handles& handles, uint64_t count, uint64_t k,
                                 uint32_t aggregate, uint32_t direction,
                                 cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry*
                                     telemetry_out = nullptr,
                                 uint32_t flags = 0,
                                 double lower_range = 0.0) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto bound = bound_request(handles, count, k, aggregate, direction,
                               flags, lower_range);
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             handles.context, handles.queries, handles.index, &bound, &cursor,
             nullptr, &diagnostic),
         diagnostic, "oracle bound cursor create");
    auto telemetry =
        descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_telemetry(
             cursor, &telemetry, &diagnostic),
         diagnostic, "oracle bound telemetry");
    // Two pages whenever possible, so page offsets are exercised.
    const uint64_t capacity = std::max<uint64_t>(
        1, std::min<uint64_t>(telemetry.admitted_page_rows,
                              (count + 1) / 2));
    std::vector<double> output(count, std::nan(""));
    for (;;) {
        auto info = descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_info>();
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(cursor, &info,
                                                         &diagnostic),
             diagnostic, "oracle bound cursor info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        cugeo_geometry_cuda_result* page = nullptr;
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
                 cursor, capacity, &page, nullptr, &diagnostic),
             diagnostic, "oracle bound cursor next");
        auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
        call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic),
             diagnostic, "oracle bound page info");
        std::vector<uint64_t> rows(page_info.length);
        std::vector<double> values(page_info.length);
        call(cugeo_geometry_cuda_result_copy_point_region_knn_bound_host(
                 page, rows.data(), values.data(), page_info.length,
                 &diagnostic),
             diagnostic, "oracle bound page copy");
        for (uint64_t i = 0; i < page_info.length; ++i) {
            expect(rows[i] < count && std::isnan(output[rows[i]]),
                   "bound cursor emitted a row twice or out of range");
            output[rows[i]] = values[i];
        }
        cugeo_geometry_cuda_result_release(page);
    }
    if (telemetry_out) {
        *telemetry_out =
            descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry>();
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_telemetry(
                 cursor, telemetry_out, &diagnostic),
             diagnostic, "oracle bound final telemetry");
    }
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
    return output;
}

struct Coverage {
    uint64_t complete = 0;  // queries with exactly k exact outputs
    uint64_t proved = 0;    // of those, finite certificates
};

// Checks every kind and direction for one k and returns, per direction, how
// many complete queries received a finite certificate.
std::array<Coverage, 2> check_every_kind(const std::string& label,
                                         Handles& handles, uint64_t count,
                                         uint64_t k, uint32_t flags = 0) {
    std::cerr << "oracle " << label << " k=" << k << " flags=" << flags
              << " queries=" << count << '\n';
    const auto exact = exact_sequences(handles, count, k);
    std::array<Coverage, 2> coverage{};
    for (int d = 0; d < 2; ++d) {
        const auto direction = kDirections[d];
        const bool upper = direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER;
        for (const auto aggregate : kAggregates) {
            cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry telemetry{};
            const auto values = certificates(handles, count, k, aggregate,
                                             direction, &telemetry, flags);
            const auto where = label + " k=" + std::to_string(k) + " " +
                               aggregate_name(aggregate) +
                               (upper ? " UPPER" : " LOWER");
            expect(telemetry.completed_query_rows == count &&
                       telemetry.aggregate == aggregate &&
                       telemetry.direction == direction &&
                       telemetry.finite_certificates +
                               telemetry.fallback_certificates ==
                           count,
                   where + ": telemetry mismatch");
            // UPPER retains a 16 x 16 x k seed directory up to k = 32, and
            // without TIGHT up to k = 4096; seed telemetry is zero for every
            // other request (contracts/point-region-knn-bound.md, "Two
            // execution paths" and "Execution and lifetime").
            const bool seeds = upper && (k <= 32 || (!flags && k <= 4096));
            expect(seeds ? telemetry.grid_cells == 256 &&
                               telemetry.retained_seed_rows == 256 * k
                         : telemetry.grid_cells == 0 &&
                               telemetry.retained_seed_rows == 0 &&
                               telemetry.seed_score_passes == 0,
                   where + ": seed telemetry mismatch");
            uint64_t finite = 0;
            for (uint64_t row = 0; row < count; ++row) {
                const double value = values[row];
                const auto at = where + " row " + std::to_string(row);
                ++cases;
                expect(!std::isnan(value), at + ": NaN or missing certificate");
                const bool unproved =
                    std::isinf(value) && (upper ? value > 0 : value < 0);
                expect(unproved || std::isfinite(value),
                       at + ": certificate infinite in the wrong direction");
                if (!unproved) ++finite;
                if (exact[row].size() != k) {
                    expect(unproved, at + ": finite certificate for " +
                                         std::to_string(exact[row].size()) +
                                         " exact outputs");
                    continue;
                }
                if (unproved) continue;
                const double oracle = postgres_value(exact[row], aggregate);
                char message[256];
                std::snprintf(message, sizeof(message),
                              ": certificate %a vs exact %a", value, oracle);
                expect(upper ? value >= oracle : value <= oracle,
                       at + message);
                if (aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG) {
                    ++coverage[d].complete;
                    ++coverage[d].proved;
                }
            }
            if (aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG)
                for (uint64_t row = 0; row < count; ++row)
                    if (exact[row].size() == k && !std::isfinite(values[row]))
                        ++coverage[d].complete;
            expect(telemetry.finite_certificates == finite,
                   where + ": finite certificate count mismatch");
        }
    }
    return coverage;
}

// Sorting perturbs no distance by more than the widest input band, so the
// stored ST_Distance sequence uses that band for aggregate certificates.
void validity_shapes(uint32_t flags) {
    const auto fixture = validity_targets();
    auto handles = prepare(fixture.points, fixture.regions, 1ull << 30, 4326, 4326, 1024, 1024);
    const auto queries = fixture.ranked.size();
    for (const uint64_t k : {uint64_t{1}, uint64_t{3}, uint64_t{8}, fixture.targets}) {
        const auto exact = exact_sequences(handles, queries, k);
        for (uint64_t q = 0; q < queries; ++q) {
            std::vector<double> postgis;
            double band = 0;
            for (const auto& row : fixture.ranked[q]) {
                if (postgis.size() < k) postgis.push_back(row.distance);
                band = std::fmax(band, fixture.band(q, row.target));
            }
            bool within = exact[q].size() == postgis.size();
            for (size_t i = 0; within && i < postgis.size(); ++i)
                within = std::fabs(exact[q][i] - postgis[i]) <= band;
            expect(within, "exact distances of validity query " + std::to_string(q) +
                               " differ from PostGIS beyond the band at k=" + std::to_string(k));
        }
        check_every_kind(flags ? "validity tight" : "validity", handles, queries, k, flags);
    }
}

// Targets whose holes do not lie in their shells, as unchecked
// (MISSING) rows. The evaluated distance of a part is to one of its rings:
// the shell for a Point outside it, else the first hole holding the Point,
// else zero; so a vertex of another ring need not bound it. Every
// certificate must still bound the exact cursor, which must equal the
// brute-force ring rule. The first case is the two-target query whose AVG
// UPPER fell below the exact AVG: a Point in a hole outside its shell and in
// a square of the same extent.
void invalid_hole_witnesses(uint32_t flags) {
    const auto outside_hole =
        polygon(rectangle(0, 0, 10, 10), {rectangle(20, 20, 30, 30)});
    const auto square = polygon(rectangle(20, 20, 30, 30));
    const auto check = [&](const std::string& label, const std::vector<RegionRow>& rows,
                           const std::vector<PointRow>& points) {
        HostRegions regions(rows);
        regions.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
        auto handles = prepare(HostPoints(points), regions, 1ull << 30, 4326, 4326, 1024, 1024);
        const auto distances = measured(points, rows);
        for (uint64_t k = 1; k <= rows.size(); ++k) {
            const auto exact = exact_sequences(handles, points.size(), k);
            for (size_t q = 0; q < points.size(); ++q) {
                std::vector<double> brute_force;
                for (size_t t = 0; t < rows.size(); ++t)
                    if (!rows[t].parts.empty())
                        brute_force.push_back(distances[q * rows.size() + t]);
                std::sort(brute_force.begin(), brute_force.end());
                brute_force.resize(std::min<size_t>(k, brute_force.size()));
                expect(exact[q] == brute_force, label + " exact cursor differs from the ring "
                                                        "rule at query " + std::to_string(q));
            }
            check_every_kind(label, handles, points.size(), k, flags);
        }
    };
    check("outside hole, two targets", {outside_hole, square}, {{25, 25}});

    RegionRow beside_empty{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6,
                           {Part{rectangle(0, 40, 10, 50), rectangle(20, 40, 30, 50)}, Part{}}};
    std::vector<PointRow> grid;
    for (double x = -15; x <= 55; x += 2.5)
        for (double y = -15; y <= 55; y += 2.5) grid.push_back({x, y});
    check("invalid holes grid",
          {outside_hole, square,
           polygon(rectangle(40, 0, 41, 1), {rectangle(30, -10, 50, 10)}), beside_empty},
          grid);
}

std::vector<RegionRow> random_targets(std::mt19937_64& random, int count,
                                      double spread, double scale) {
    std::uniform_real_distribution<double> near(-spread, spread);
    std::uniform_real_distribution<double> size(0.01 * scale, 3.0 * scale);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<RegionRow> rows;
    for (int target = 0; target < count; ++target) {
        const double x = near(random), y = near(random);
        const double w = size(random), h = size(random);
        switch (target % 5) {
        case 0:
            rows.push_back(polygon(rectangle(x, y, x + w, y + h)));
            break;
        case 1:  // long thin box
            rows.push_back(
                polygon(rectangle(x, y, x + 8.0 * w, y + 0.01 * scale)));
            break;
        case 2: {  // triangle touching its box at three points only
            Ring ring{{x, y}, {x + w, y + unit(random) * h},
                      {x + unit(random) * w, y + h}, {x, y}};
            rows.push_back(polygon(ring));
            break;
        }
        case 3:  // ring with a hole a query may sit inside
            rows.push_back(polygon(
                rectangle(x, y, x + 4.0 * w, y + 4.0 * h),
                {rectangle(x + w, y + h, x + 3.0 * w, y + 3.0 * h)}));
            break;
        default:
            rows.push_back(multipolygon(
                {rectangle(x, y, x + w, y + h),
                 rectangle(x + 5.0 * scale, y - 4.0 * scale,
                           x + 5.0 * scale + h, y - 4.0 * scale + w)}));
        }
    }
    return rows;
}

void random_fixture_every_kind(uint32_t flags) {
    std::mt19937_64 random(0x6b6e6e42ULL);
    auto rows = random_targets(random, 400, 20.0, 1.0);
    // Duplicate target rows stay distinct outputs, and NULL/EMPTY targets
    // are never eligible.
    for (int copy = 0; copy < 6; ++copy) rows.push_back(rows[copy]);
    rows.push_back(null_polygon());
    rows.push_back(empty_polygon());
    std::uniform_real_distribution<double> near(-20.0, 20.0);
    std::vector<PointRow> points;
    for (int query = 0; query < 1500; ++query) {
        if (query % 50 == 0)
            points.push_back({near(random) * 10.0, near(random) * 10.0});
        else
            points.push_back({near(random), near(random)});
    }
    points.push_back({0, 0, CUGEO_GEOMETRY_CUDA_NULL});
    points.push_back({0, 0, CUGEO_GEOMETRY_CUDA_EMPTY});
    points.push_back(points[3]);  // duplicate query row
    // A vertex and an edge point of the first rectangle: exact distance 0.
    points.push_back({rows[0].parts[0][0][0].first, rows[0].parts[0][0][0].second});
    points.push_back({(rows[0].parts[0][0][0].first + rows[0].parts[0][0][1].first) /
                          2.0,
                      rows[0].parts[0][0][0].second});
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024);
    for (uint64_t k : {1ull, 5ull, 32ull, 33ull, 64ull, 200ull}) {
        const auto coverage =
            check_every_kind(flags ? "random tight" : "random", handles,
                             points.size(), k, flags);
        // Every NONEMPTY query here is admitted, so every complete one is
        // proved in both directions.
        for (const auto& direction : coverage)
            expect(direction.proved == direction.complete,
                   "random fixture left admitted queries unproved at k=" +
                       std::to_string(k));
        if (!flags) continue;
        // TIGHT keys its witnesses over every target and VERTICES only
        // lowers them, so no UPPER AVG is looser than the ordinary one
        // beyond fold rounding.
        const auto ordinary =
            certificates(handles, points.size(), k, CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG,
                         CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER);
        const auto tight =
            certificates(handles, points.size(), k, CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG,
                         CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER, nullptr, flags);
        uint64_t tighter = 0;
        for (size_t row = 0; row < points.size(); ++row) {
            if (!std::isfinite(ordinary[row])) continue;
            expect(std::isfinite(tight[row]) &&
                       tight[row] <= ordinary[row] * (1.0 + 0x1p-40),
                   "tight UPPER looser than the ordinary one at k=" +
                       std::to_string(k) + " row " + std::to_string(row));
            tighter += tight[row] < ordinary[row];
        }
        // Beyond k = 32 the ordinary UPPER may already hold the k smallest
        // witnesses; only VERTICES is sure to improve it.
        if (k <= 32 || (flags & CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES))
            expect(tighter, "tight UPPER never improved at k=" +
                                std::to_string(k));
    }
}

// Many equal distances: stacked copies of one square, a lattice of equal
// squares around symmetric queries, and queries exactly between targets.
void ties_and_duplicates() {
    std::vector<RegionRow> rows;
    for (int copy = 0; copy < 40; ++copy)
        rows.push_back(polygon(rectangle(0.0, 0.0, 1.0, 1.0)));
    for (int i = -4; i <= 4; ++i)
        for (int j = -4; j <= 4; ++j)
            rows.push_back(polygon(rectangle(10.0 * i + 20.0, 10.0 * j,
                                             10.0 * i + 21.0,
                                             10.0 * j + 1.0)));
    std::vector<PointRow> points{{0.5, 0.5},  {0.5, 3.0},  {20.5, 0.5},
                                 {25.5, 0.5}, {25.5, 5.5}, {-3.0, -3.0},
                                 {20.5, 0.5}, {1.0, 1.0}};
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024);
    for (uint64_t k : {1ull, 5ull, 32ull, 33ull, 40ull, 41ull, 64ull, 121ull})
        check_every_kind("ties", handles, points.size(), k);
}

// k at or beyond the eligible targets, zero targets and zero queries.
void small_and_empty_domains() {
    std::vector<RegionRow> rows;
    for (int i = 0; i < 10; ++i)
        rows.push_back(polygon(rectangle(3.0 * i, 0.0, 3.0 * i + 1.0, 1.0)));
    rows.push_back(null_polygon());
    rows.push_back(empty_polygon());
    std::vector<PointRow> points{{0.0, 5.0}, {14.0, -2.0}, {100.0, 100.0}};
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024);
    for (uint64_t k : {10ull, 11ull, 33ull, 64ull, 1ull << 20}) {
        check_every_kind("small", handles, points.size(), k);
        if (k > 10)
            for (const auto direction : kDirections)
                for (const double value :
                     certificates(handles, points.size(), k,
                                  CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG, direction))
                    expect(std::isinf(value),
                           "k beyond the eligible targets was proved");
    }

    auto no_targets = prepare(HostPoints(points), HostRegions({}));
    for (uint64_t k : {1ull, 40ull})
        for (const auto direction : kDirections)
            for (const double value :
                 certificates(no_targets, points.size(), k,
                              CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX, direction))
                expect(std::isinf(value), "empty target index was proved");

    for (uint64_t k : {1ull, 40ull})
        for (const auto direction : kDirections) {
            cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry telemetry{};
            expect(certificates(handles, 0, k, CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM,
                                direction, &telemetry)
                           .empty() &&
                       !telemetry.grid_cells && !telemetry.retained_seed_rows,
                   "empty query domain retained work");
        }
}

// Coordinates far from the origin, at the edge of the FP32 range, on the
// fixed lattice and in the subnormal range, where rounding in the bounds and
// in the guard matters most.
void extreme_coordinates() {
    std::mt19937_64 random(0x6b6e6e43ULL);
    struct Scale {
        const char* label;
        double offset;
        double spread;
        double scale;
    };
    const Scale scales[] = {
        {"far", 1.0e30, 1.0e24, 1.0e23},
        {"fp32-edge", 3.0e38, 1.0e36, 1.0e35},
        {"tiny", 0.0, 1.0e-300, 1.0e-301},
        {"subnormal", 0.0, 1.0e-310, 1.0e-311},
        {"mixed-sign", -1.0e8, 1.0e8, 1.0e6},
    };
    for (const auto& scale : scales) {
        auto rows = random_targets(random, 120, scale.spread, scale.scale);
        for (auto& row : rows)
            for (auto& part : row.parts)
                for (auto& ring : part)
                    for (auto& vertex : ring) vertex.first += scale.offset;
        std::uniform_real_distribution<double> near(-scale.spread,
                                                    scale.spread);
        std::vector<PointRow> points;
        for (int query = 0; query < 200; ++query)
            points.push_back({scale.offset + near(random), near(random)});
        points.push_back({scale.offset * 2.0 + scale.spread, 0.0});
        auto handles = prepare(HostPoints(points), HostRegions(rows),
                               1ull << 30, 4326, 4326, 1024, 1024);
        for (uint64_t k : {1ull, 7ull, 40ull})
            check_every_kind(scale.label, handles, points.size(), k);
    }

    // Every vertex and query on the 1/32 lattice, so the exact lattice proof
    // (not the general guard) bounds each target.
    std::vector<RegionRow> lattice;
    std::uniform_int_distribution<int> cell(-4096, 4096);
    std::uniform_int_distribution<int> extent(1, 64);
    for (int target = 0; target < 150; ++target) {
        const double x = cell(random) / 32.0, y = cell(random) / 32.0;
        lattice.push_back(polygon(rectangle(x, y, x + extent(random) / 32.0,
                                            y + extent(random) / 32.0)));
    }
    std::vector<PointRow> lattice_points;
    for (int query = 0; query < 300; ++query)
        lattice_points.push_back({cell(random) / 32.0, cell(random) / 32.0});
    auto handles = prepare(HostPoints(lattice_points), HostRegions(lattice),
                           1ull << 30, 4326, 4326, 1024, 1024);
    for (uint64_t k : {1ull, 5ull, 33ull, 100ull})
        check_every_kind("lattice", handles, lattice_points.size(), k);

    // Targets at or beyond the binary32 maximum from a query are ineligible
    // (ST_Distance NULL), so that query can have fewer than k exact outputs;
    // the oracle requires it unproved. A query whose farthest root corner
    // stays below the maximum keeps every target eligible and is proved.
    constexpr double far = 3.0e38, outer = 3.1e38;
    auto beyond = prepare(
        HostPoints({{0.5, 0.5}, {-2.95e38, 0.0}, {3.05e38, 0.0}, {1.0e38, 0.0}}),
        HostRegions({polygon(rectangle(-outer, -1, -2.9e38, 1)),
                     polygon(rectangle(far, -1, outer, 1)),
                     polygon(rectangle(0, 0, 1, 1)),
                     polygon(rectangle(2, 2, 3, 3))}));
    for (uint64_t k : {1ull, 2ull, 3ull, 4ull})
        check_every_kind("beyond the binary32 maximum", beyond, 4, k);
    const auto short_rows = exact_sequences(beyond, 4, 4);
    expect(short_rows[0].size() == 4 && short_rows[1].size() == 3 &&
               short_rows[2].size() == 3,
           "binary32 fixture lost its ineligible targets");
    for (const auto direction : kDirections) {
        const auto values =
            certificates(beyond, 4, 4, CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX, direction);
        expect(std::isfinite(values[0]),
               "a query within reach of every target was not proved");
    }

    // Queries outside the FP32 range are unproved in both directions.
    auto outside = prepare(
        HostPoints({{0.5, 0.5}, {double(FLT_MAX) * 4.0, 0.0}}),
        HostRegions({polygon(rectangle(0, 0, 1, 1)),
                     polygon(rectangle(2, 2, 3, 3))}));
    for (const auto direction : kDirections) {
        const auto values =
            certificates(outside, 2, 1, CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG, direction);
        expect(std::isfinite(values[0]) && std::isinf(values[1]),
               "a query outside the FP32 range was proved");
    }

    // The cutoff counts the guard over the root's magnitude: a query whose
    // reach to the root box's farthest corner is below FLT_MAX by less than
    // that guard is unproved (contracts/point-region-knn-bound.md, "Admitted
    // profile"). The query at (1, 0) beside it is proved.
    auto reach = prepare(
        HostPoints({{1.0, 0.0}, {0x1.fffffdffffff8p+127, 0.0}}),
        HostRegions({polygon(rectangle(0, 0, 0, 0)),
                     polygon(rectangle(0, 0, 0, 0))}));
    for (const auto direction : kDirections) {
        const bool upper = direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER;
        const auto values =
            certificates(reach, 2, 1, CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG, direction);
        expect(std::isfinite(values[0]) &&
                   (upper ? values[0] >= 1.0 : values[0] <= 1.0),
               "query at (1, 0) lost its finite certificate");
        expect(values[1] == (upper ? INFINITY : -INFINITY),
               "query within the root guard of FLT_MAX is not the signed infinity");
    }
}

// The LOWER certificate is only useful if it is tight where the exact
// distance equals the box gap: axis-aligned rectangles on both sides.
// Adversarial witnesses for the TIGHT and VERTICES walks: polygons with
// thousands of vertices (the vertex search exhausts its budget), concave
// combs whose box strip is loose, square holes with queries at their
// centres (outside the polygon, where no coverage cell may certify a zero
// witness), islands inside holes, and queries exactly on vertices and edge
// midpoints. Repeated at offsets near 1e30 and near the FP32 limit.
void adversarial_witnesses(uint32_t flags) {
    std::mt19937_64 random(0x61647665ULL ^ flags);
    struct Scale {
        const char* label;
        double offset;
        double unit;
    };
    const Scale scales[] = {{"unit", 0.0, 1.0},
                            {"far", 1.0e30, 1.0e24},
                            {"fp32-edge", 3.0e38, 1.0e33}};
    for (const auto& scale : scales) {
        const auto at = [&](double x, double y) {
            return Point{scale.offset + x * scale.unit, y * scale.unit};
        };
        std::vector<RegionRow> rows;
        std::vector<PointRow> points;
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (int target = 0; target < 24; ++target) {
            const double cx = 40.0 * (target % 6), cy = 40.0 * (target / 6);
            if (target % 3 == 0) {
                // A comb: 2400 vertices, teeth 0.05 wide and 10 deep.
                Ring ring;
                ring.push_back(at(cx, cy));
                const int teeth = 600;
                for (int t = 0; t < teeth; ++t) {
                    const double x0 = cx + 30.0 * t / teeth;
                    const double x1 = cx + 30.0 * (t + 0.5) / teeth;
                    ring.push_back(at(x0, cy + 20.0));
                    ring.push_back(at(x1, cy + 20.0));
                    ring.push_back(at(x1, cy + 10.0));
                    ring.push_back(at(x0 + 30.0 / teeth, cy + 10.0));
                }
                ring.push_back(at(cx + 30.0, cy));
                ring.push_back(at(cx, cy));
                rows.push_back(polygon(ring));
                for (int q = 0; q < 12; ++q) {
                    const auto p = at(cx + 30.0 * unit(random),
                                      cy + 25.0 * unit(random));
                    points.push_back({p.first, p.second});
                }
                // Exactly on vertices and in a tooth gap.
                for (int v = 1; v < 40; v += 7)
                    points.push_back({ring[v].first, ring[v].second});
            } else if (target % 3 == 1) {
                // A dense square with a grid of square holes; an island
                // polygon sits inside the first hole as its own row.
                Ring shell;
                const int side = 300;
                for (int i = 0; i < side; ++i) shell.push_back(at(cx + 30.0 * i / side, cy));
                for (int i = 0; i < side; ++i) shell.push_back(at(cx + 30.0, cy + 30.0 * i / side));
                for (int i = 0; i < side; ++i) shell.push_back(at(cx + 30.0 - 30.0 * i / side, cy + 30.0));
                for (int i = 0; i < side; ++i) shell.push_back(at(cx, cy + 30.0 - 30.0 * i / side));
                shell.push_back(shell.front());
                std::vector<Ring> holes;
                for (int hx = 0; hx < 3; ++hx)
                    for (int hy = 0; hy < 3; ++hy) {
                        const double x0 = cx + 3.0 + 9.0 * hx;
                        const double y0 = cy + 3.0 + 9.0 * hy;
                        const auto a = at(x0, y0), b = at(x0 + 6.0, y0 + 6.0);
                        holes.push_back(rectangle(a.first, a.second, b.first, b.second));
                        const auto centre = at(x0 + 3.0, y0 + 3.0);
                        points.push_back({centre.first, centre.second});
                        const auto edge = at(x0 + 3.0, y0);
                        points.push_back({edge.first, edge.second});
                        const auto corner = at(x0, y0);
                        points.push_back({corner.first, corner.second});
                        const auto inside = at(x0 + 0.7, y0 - 0.3);
                        points.push_back({inside.first, inside.second});
                    }
                rows.push_back(polygon(shell, holes));
                const auto a = at(cx + 5.0, cy + 5.0), b = at(cx + 7.0, cy + 7.0);
                rows.push_back(polygon(rectangle(a.first, a.second, b.first, b.second)));
            } else {
                // A thin C whose box strip is loose against its gap.
                Ring ring{at(cx, cy), at(cx + 30.0, cy), at(cx + 30.0, cy + 1.0),
                          at(cx + 1.0, cy + 1.0), at(cx + 1.0, cy + 29.0),
                          at(cx + 30.0, cy + 29.0), at(cx + 30.0, cy + 30.0),
                          at(cx, cy + 30.0), at(cx, cy)};
                rows.push_back(polygon(ring));
                for (int q = 0; q < 8; ++q) {
                    const auto p = at(cx + 2.0 + 27.0 * unit(random),
                                      cy + 2.0 + 26.0 * unit(random));
                    points.push_back({p.first, p.second});
                }
            }
        }
        // Small boxes around the field, so k = 33 and 40 walk several tiles.
        for (int extra = 0; extra < 12; ++extra) {
            const auto a = at(-20.0 + 22.0 * extra, -15.0 - 3.0 * (extra % 4));
            const auto b = at(-18.0 + 22.0 * extra, -14.0 - 3.0 * (extra % 4));
            rows.push_back(polygon(rectangle(a.first, a.second, b.first, b.second)));
        }
        points.push_back({0.0, 0.0, CUGEO_GEOMETRY_CUDA_NULL});
        points.push_back({0.0, 0.0, CUGEO_GEOMETRY_CUDA_EMPTY});
        auto handles = prepare(HostPoints(points), HostRegions(rows),
                               1ull << 30, 4326, 4326, 1024, 1024);
        for (uint64_t k : {1ull, 3ull, 8ull, 32ull, 33ull, 40ull})
            check_every_kind(std::string("adversarial ") + scale.label,
                             handles, points.size(), k, flags);
    }
}

void lower_is_tight_for_rectangles() {
    std::vector<RegionRow> rows;
    for (int i = 0; i < 64; ++i)
        rows.push_back(polygon(rectangle(4.0 * i, 0.0, 4.0 * i + 1.0, 1.0)));
    std::vector<PointRow> points;
    for (int i = 0; i < 64; ++i) points.push_back({4.0 * i + 0.5, 3.25});
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024);
    for (uint64_t k : {1ull, 3ull, 40ull}) {
        const auto exact = exact_sequences(handles, points.size(), k);
        const auto lower = certificates(handles, points.size(), k,
                                        CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG,
                                        CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER);
        for (uint64_t row = 0; row < points.size(); ++row) {
            ++cases;
            const double oracle =
                postgres_value(exact[row], CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG);
            expect(lower[row] <= oracle &&
                       lower[row] >= oracle * (1.0 - 1.0e-12),
                   "LOWER AVG is not tight for axis-aligned rectangles");
        }
    }
}


// Every certificate against a brute force over every (query, target) pair.
// The exact cursor's distances must match the brute force bit for bit, and
// each certificate must bound the PostgreSQL value of the k smallest brute
// distances: in ascending order, and for the order-free certificates (every
// LOWER, and UPPER beyond the seeded k <= 32) in descending order too.
void brute_force_oracle(uint32_t flags) {
    std::mt19937_64 random(0x62727574ULL);
    auto rows = random_targets(random, 55, 12.0, 1.0);
    std::uniform_real_distribution<double> near(-12.0, 12.0);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (int slanted = 0; slanted < 5; ++slanted) {
        const double x = near(random), y = near(random);
        rows.push_back(polygon({{x, y},
                                {x + 3.0 * unit(random), y + unit(random)},
                                {x + 2.0 * unit(random), y + 3.0},
                                {x - unit(random), y + 1.5 * unit(random)},
                                {x, y}}));
    }
    rows.push_back(null_polygon());
    rows.push_back(empty_polygon());
    std::vector<PointRow> points;
    for (int query = 0; query < 250; ++query)
        points.push_back({near(random) * 1.2, near(random) * 1.2});
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024);

    std::vector<std::vector<double>> all(points.size());
    const auto distances = measured(points, rows);
    for (size_t query = 0; query < points.size(); ++query) {
        for (size_t target = 0; target < rows.size(); ++target)
            if (rows[target].state == CUGEO_GEOMETRY_CUDA_NONEMPTY)
                all[query].push_back(distances[query * rows.size() + target]);
        std::sort(all[query].begin(), all[query].end());
    }
    const uint64_t eligible = all[0].size();
    for (const uint64_t k : std::vector<uint64_t>{1, 7, 32, 33, eligible, eligible + 1}) {
        const auto exact = exact_sequences(handles, points.size(), k);
        for (size_t query = 0; query < points.size(); ++query) {
            const auto take = std::min<uint64_t>(k, eligible);
            const std::vector<double> expected(all[query].begin(),
                                               all[query].begin() + take);
            expect(exact[query] == expected,
                   "exact cursor differs from the brute force at query " +
                       std::to_string(query) + " k=" + std::to_string(k));
        }
        for (const auto direction : kDirections) {
            const bool upper = direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER;
            const bool order_free = !upper || k > 32 || flags;
            for (const auto aggregate : kAggregates) {
                const auto values =
                    certificates(handles, points.size(), k, aggregate,
                                 direction, nullptr, flags);
                for (size_t query = 0; query < points.size(); ++query) {
                    const double value = values[query];
                    const auto at = std::string("brute force k=") +
                                    std::to_string(k) + " " +
                                    aggregate_name(aggregate) +
                                    (upper ? " UPPER" : " LOWER") +
                                    " query " + std::to_string(query);
                    ++cases;
                    if (k > eligible) {
                        expect(std::isinf(value) &&
                                   (upper ? value > 0 : value < 0),
                               at + ": k beyond the targets was proved");
                        continue;
                    }
                    expect(std::isfinite(value), at + ": unproved");
                    std::vector<double> ascending(all[query].begin(),
                                                  all[query].begin() + k);
                    std::vector<double> descending(ascending.rbegin(),
                                                   ascending.rend());
                    double oracle = postgres_value(ascending, aggregate);
                    if (order_free && aggregate != CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN &&
                        aggregate != CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX) {
                        const double reversed =
                            aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG
                                ? postgres_value(descending,
                                                 CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM) /
                                      double(k)
                                : postgres_value(descending,
                                                 CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM);
                        oracle = upper ? std::max(oracle, reversed)
                                       : std::min(oracle, reversed);
                    }
                    char message[128];
                    std::snprintf(message, sizeof(message),
                                  ": certificate %a vs brute force %a", value,
                                  oracle);
                    expect(upper ? value >= oracle : value <= oracle,
                           at + message);
                }
            }
        }
    }
}

// The UPPER witness of a vertex sitting on an FP32 box side has no float
// slack, and an edge through that vertex can take the evaluator's interior
// branch and round a few ulps above the vertex distance. The sliver ring
// (1,0), (0,2^-10), (1,0) with queries on the zero-projection line through
// (0,2^-10) pins queries where an unguarded witness is one ulp below the
// evaluated distance, on the seeded path (k=1) and, with 33 copies, the
// tree walk (k=33).
void sliver_vertex_witness_dominates_evaluator(uint32_t flags) {
    const double h = 0x1p-10;
    const Ring sliver{{1.0, 0.0}, {0.0, h}, {1.0, 0.0}, {1.0, 0.0}};
    std::vector<PointRow> points{
        {-0x1.00086a7088823p-10, -0x1.ff90d4e298f62p-1},
        {-0x1.00102bcd9735p-10, -0x1.ffa0579ec0d68p-1},
        {-0x1.0009eeda8ad7ep-10, -0x1.ff93ddb6eb34ap-1},
        {-0x1.0017eea590cf3p-10, -0x1.ffafdd4ed736ap-1},
        {-0x1.00086a7088823p+0, -0x1.00085a714c7b1p+10},
        {-0x1.00102bcd9735p+0, -0x1.00101bcf606b4p+10},
        {-0x1.00161fa5c1b9p+0, -0x1.00160fa76bb9bp+10},
    };
    // A sweep near the same line adds further no-slack queries.
    std::mt19937_64 random(0x736c6976ULL);
    std::uniform_real_distribution<double> along(-5.0e-4, 5.0e-4);
    std::uniform_real_distribution<double> across(-0.5e-12, 0.5e-12);
    const double norm = std::sqrt(1.0 + h * h);
    for (int query = 0; query < 4000; ++query) {
        const double t = 1.0 + along(random), off = across(random);
        points.push_back({-h * t / norm + off / norm, h - t / norm - h * off / norm});
    }
    for (const int copies : {1, 33}) {
        const uint64_t k = uint64_t(copies);
        std::vector<RegionRow> rows(copies, polygon(sliver));
        rows.push_back(polygon(rectangle(1000.0, 1000.0, 1001.0, 1001.0)));
        auto handles = prepare(HostPoints(points), HostRegions(rows),
                               1ull << 30, 4326, 4326, 1024, 1024);
        const auto exact = exact_sequences(handles, points.size(), k);
        const auto distances = measured(points, rows);
        for (const auto aggregate : kAggregates) {
            const auto values =
                certificates(handles, points.size(), k, aggregate,
                             CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER, nullptr, flags);
            for (size_t query = 0; query < points.size(); ++query) {
                ++cases;
                expect(exact[query].size() == k,
                       "sliver query lost its exact outputs");
                const double evaluated = distances[query * rows.size()];
                expect(exact[query].back() == evaluated,
                       "sliver exact cursor differs from the brute force");
                const double oracle =
                    postgres_value(exact[query], aggregate);
                char message[160];
                std::snprintf(message, sizeof(message),
                              "sliver k=%d %s UPPER %a below exact %a at "
                              "query %zu",
                              copies, aggregate_name(aggregate),
                              values[query], oracle, query);
                expect(std::isfinite(values[query]) &&
                           values[query] >= oracle,
                       message);
            }
        }
    }
}

// A LOWER range folds the range for every rank beyond it: MAX becomes
// min(unranged, range) exactly, every kind equals the unranged certificate
// when the k-th proved lower distance is within the range, and is never
// above it otherwise. Invalid ranges are refused.
void lower_range_folds_the_range() {
    std::mt19937_64 random(0x72616e67ULL);
    auto rows = random_targets(random, 300, 20.0, 1.0);
    rows.push_back(null_polygon());
    std::uniform_real_distribution<double> near(-20.0, 20.0);
    std::vector<PointRow> points;
    for (int query = 0; query < 600; ++query)
        points.push_back({near(random), near(random)});
    points.push_back({0, 0, CUGEO_GEOMETRY_CUDA_EMPTY});
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024);
    const auto count = points.size();
    uint64_t capped = 0;
    uint64_t kept = 0;
    for (const uint64_t k : {1ull, 5ull, 33ull, 64ull}) {
        const auto kth = certificates(handles, count, k, CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX,
                                      CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER);
        for (const double range : {0.25, 2.0, 6.0, double(INFINITY)}) {
            for (const auto aggregate : kAggregates) {
                const auto where = std::string("lower range k=") +
                                   std::to_string(k) + " " +
                                   aggregate_name(aggregate) + " range " +
                                   std::to_string(range);
                const auto unranged = certificates(
                    handles, count, k, aggregate, CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER);
                const auto ranged =
                    certificates(handles, count, k, aggregate,
                                 CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER, nullptr, 0, range);
                for (size_t row = 0; row < count; ++row) {
                    const auto at = where + " row " + std::to_string(row);
                    ++cases;
                    if (!std::isfinite(unranged[row])) {
                        expect(ranged[row] == unranged[row],
                               at + ": admission differs");
                        continue;
                    }
                    if (kth[row] <= range) {
                        expect(ranged[row] == unranged[row],
                               at + ": in-range certificate differs");
                        kept += aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX;
                        continue;
                    }
                    capped += aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX;
                    expect(ranged[row] <= unranged[row],
                           at + ": ranged LOWER above the unranged one");
                    if (aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX)
                        expect(ranged[row] == range,
                               at + ": capped MAX is not the range");
                }
            }
        }
    }
    expect(capped && kept, "lower range fixture missed a capped or kept row");

    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const struct {
        uint32_t direction;
        double range;
    } refused[] = {{CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER, -1.0},
                   {CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER, std::nan("")},
                   {CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER, 1.0}};
    for (const auto& bad : refused) {
        auto bound = bound_request(handles, count, 5, CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG,
                                   bad.direction, 0, bad.range);
        cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
        expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
                   handles.context, handles.queries, handles.index, &bound,
                   &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   !cursor,
               "invalid lower range was accepted");
    }
}

// The UPPER subtree path at its limits: k up to the seed directory's 4096
// and just past it, k at and beyond the eligible targets, over a cluster of
// identical targets (so seeds and subtree leaves tie and overlap) beside a
// sparse spread; and a LOWER range at large k.
// `boundary`: only the seeded/unseeded boundary, k = 4096 (seeded) and 4097
// (tree walk), over 12 queries instead of 63 and without the LOWER range
// sweep.
void large_k_over_clustered_duplicates(bool boundary) {
    std::mt19937_64 random(0x6c61726bULL);
    auto rows = random_targets(random, 300, 50.0, 1.0);
    for (int copy = 0; copy < 3000; ++copy)
        rows.push_back(polygon(rectangle(2.0, 2.0, 2.5, 2.5)));
    std::uniform_real_distribution<double> tight(1.9, 2.6);
    for (int target = 0; target < 1000; ++target) {
        const double x = tight(random), y = tight(random);
        rows.push_back(polygon(rectangle(x, y, x + 0.01, y + 0.01)));
    }
    rows.push_back(null_polygon());
    const uint64_t eligible = rows.size() - 1;
    std::uniform_real_distribution<double> near(-60.0, 60.0);
    std::vector<PointRow> points{{2.25, 2.25}, {2.0, 2.0}, {1e4, -1e4}};
    for (int query = 0; query < (boundary ? 9 : 60); ++query)
        points.push_back(query % 3 ? PointRow{near(random), near(random)}
                                   : PointRow{tight(random), tight(random)});
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024);
    const auto ks = boundary
                        ? std::vector<uint64_t>{4096, 4097}
                        : std::vector<uint64_t>{33, 1000, 3001, 4096, 4097,
                                                eligible, eligible + 1};
    for (const uint64_t k : ks) {
        const auto coverage = check_every_kind(
            "large k", handles, points.size(), k);
        if (k <= eligible)
            for (const auto& direction : coverage)
                expect(direction.proved == direction.complete,
                       "large k left queries unproved at k=" +
                           std::to_string(k));
    }
    if (boundary) return;
    for (const uint64_t k : {1000ull, 4096ull}) {
        const auto exact = exact_sequences(handles, points.size(), k);
        for (const auto aggregate : kAggregates)
            for (const double range : {0.0, 0.3, 40.0}) {
                const auto values = certificates(
                    handles, points.size(), k, aggregate,
                    CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER, nullptr, 0, range);
                for (size_t row = 0; row < points.size(); ++row) {
                    ++cases;
                    expect(exact[row].size() == k &&
                               values[row] <=
                                   postgres_value(exact[row], aggregate),
                           "large k LOWER range above the exact value at k=" +
                               std::to_string(k) + " row " +
                               std::to_string(row));
                }
            }
    }
}

// The vertex witness of the VERTICES walk has the no-slack case of
// sliver_vertex_witness_dominates_evaluator. A hole on the sliver sends the
// target to the box corner bound, which is loose for queries near
// (0,2^-10), so the walk bounds the target by the directed-up distance to
// that vertex plus the guard. The pinned queries, near the zero-projection
// line through it, evaluate one ulp above the unguarded directed-up
// distance. It runs under TIGHT|VERTICES whatever --flags selects, so the
// small form runs it too.
void sliver_hole_vertex_witness_dominates_evaluator() {
    const uint32_t flags = CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT | CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES;
    const double h = 0x1p-10;
    const Ring sliver{{1.0, 0.0}, {0.0, h}, {1.0, 0.0}, {1.0, 0.0}};
    const Ring hole{{1.0, 0.0}, {1.0, 0.0}, {0.0, h}, {1.0, 0.0}};
    const std::vector<PointRow> points{
        {-0x1.8b93d2b8c7932p-13, -0x1.8993d2bb7f7f2p-3},
        {-0x1.0a58cc6da01d7p-14, -0x1.0658cc6e67558p-4},
        {-0x1.59ca1b0b82f0fp-14, -0x1.55ca1b16377aep-4},
        {-0x1.0b4d5eb186414p-12, -0x1.0a4d5eb86c31p-2},
        {-0x1.213fe0cb85795p-13, -0x1.1f3fe0cc715p-3},
        {-0x1.0ccd426e8938fp-12, -0x1.0bcd42765ded6p-2},
        {-0x1.3056ecb795f45p-13, -0x1.2e56ecc675448p-3},
        {-0x1.5b50d3bba9a99p-14, -0x1.5750d3be7463fp-4},
        {-0x1.0a95bec388ceep-14, -0x1.0695bec778f24p-4},
        {-0x1.8bd0acf7adac7p-12, -0x1.8ad0acf865aacp-2},
        {-0x1.6895e72498dd5p-12, -0x1.6795e7296d461p-2},
        {-0x1.14123943a6d73p-12, -0x1.1312394754676p-2},
    };
    for (const int copies : {1, 33}) {
        const uint64_t k = uint64_t(copies);
        std::vector<RegionRow> rows(copies, polygon(sliver, {hole}));
        rows.push_back(polygon(rectangle(1000.0, 1000.0, 1001.0, 1001.0)));
        auto handles = prepare(HostPoints(points), HostRegions(rows),
                               1ull << 30, 4326, 4326, 1024, 1024);
        const auto exact = exact_sequences(handles, points.size(), k);
        const auto distances = measured(points, rows);
        for (const auto aggregate : kAggregates) {
            const auto values =
                certificates(handles, points.size(), k, aggregate,
                             CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER, nullptr, flags);
            for (size_t query = 0; query < points.size(); ++query) {
                ++cases;
                expect(exact[query].size() == k,
                       "sliver hole query lost its exact outputs");
                const double evaluated = distances[query * rows.size()];
                expect(exact[query].back() == evaluated,
                       "sliver hole exact cursor differs from the brute force");
                const double oracle =
                    postgres_value(exact[query], aggregate);
                char message[160];
                std::snprintf(message, sizeof(message),
                              "sliver hole k=%d %s UPPER %a below exact %a at "
                              "query %zu",
                              copies, aggregate_name(aggregate),
                              values[query], oracle, query);
                expect(std::isfinite(values[query]) &&
                           values[query] >= oracle,
                       message);
            }
        }
    }
}

}  // namespace

// No arguments: the flag-dependent fixtures under flags 0, TIGHT and
// TIGHT|VERTICES, then the flag-independent fixtures. `--flags N`: the
// flag-dependent fixtures under flag set N only. `--large-k-boundary`: the
// large-k fixture at the seeded/unseeded boundary only. `--fixture NAME`
// (repeatable): only the fixtures named, by their function names here; a name
// that matches no fixture is an error, and so is a fixture that runs and
// checks nothing.
int main(int argc, char** argv) {
    try {
        std::vector<uint32_t> flag_sets{
            0u, uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT),
            uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT | CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES)};
        bool large_k_boundary = false;
        std::set<std::string> only, ran;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--flags" && i + 1 < argc)
                flag_sets = {uint32_t(std::stoul(argv[++i]))};
            else if (arg == "--large-k-boundary")
                large_k_boundary = true;
            else if (arg == "--fixture" && i + 1 < argc)
                only.insert(argv[++i]);
            else
                throw std::runtime_error(
                    "usage: [--flags N] [--large-k-boundary] "
                    "[--fixture NAME]...");
        }
        const auto run = [&](const char* name, const auto& fixture) {
            if (!only.empty()) {
                if (!only.count(name)) return;
                ran.insert(name);
            }
            const uint64_t before = cases;
            fixture();
            if (cases == before)
                throw std::runtime_error(std::string(name) +
                                         " checked no case");
        };
#define FIXTURE(name, ...) run(#name, [&] { name(__VA_ARGS__); })
        for (const uint32_t flags : flag_sets) {
            FIXTURE(random_fixture_every_kind, flags);
            FIXTURE(sliver_vertex_witness_dominates_evaluator, flags);
            FIXTURE(brute_force_oracle, flags);
            FIXTURE(adversarial_witnesses, flags);
            FIXTURE(validity_shapes, flags);
            FIXTURE(invalid_hole_witnesses, flags);
        }
        FIXTURE(sliver_hole_vertex_witness_dominates_evaluator);
        FIXTURE(ties_and_duplicates);
        FIXTURE(small_and_empty_domains);
        FIXTURE(extreme_coordinates);
        FIXTURE(lower_is_tight_for_rectangles);
        FIXTURE(lower_range_folds_the_range);
        FIXTURE(large_k_over_clustered_duplicates, large_k_boundary);
#undef FIXTURE
        if (ran.size() != only.size())
            throw std::runtime_error("--fixture names no fixture");
        std::cout << "KNN bound certificates match the exhaustive oracle\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
