// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include "case_selection.hpp"
#include "row_ordinal_index.hpp"
#include "cugeo_geometry_cuda_test_support/pair_digest.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cuda;
using cugeo::geometry::cuda::test_support::pair_digest;

#define EXPECT(value)                                                         \
    do {                                                                      \
        if (!(value))                                                         \
            throw std::runtime_error("line " + std::to_string(__LINE__) +    \
                                     ": " #value);                           \
    } while (0)
#define CUDA(value) EXPECT((value) == cudaSuccess)

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

cugeo_geometry_cuda_context_options options(uint64_t point_tile, uint64_t work) {
    auto value = descriptor<cugeo_geometry_cuda_context_options>();
    value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    value.owned_device_bytes = 1ull << 30;

    value.host_output_bytes = 64ull << 20;
    value.output_rows = 1ull << 24;
    value.point_tile = point_tile;
    value.work_per_launch = work;
    return value;
}

struct Rect {
    double x0, y0, x1, y1;
    bool null;
};

// The root's upper corner quantizes beside the NULL/EMPTY key. Mix them
// in one leaf to expose present-prefix boundaries inside a group.
enum class Corner { none, runs, cluster };

// Axis-aligned rectangles as single-ring Polygons; Points on a half-unit grid
// so many lie exactly on region boundaries. NULL and EMPTY Points carry
// coordinates inside nested rectangles, which they must never match.
struct Scene {
    std::vector<Rect> rects;
    std::vector<double> point_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    std::vector<double> region_xy;
    std::vector<uint8_t> region_states, region_dimensions, region_families;
    std::vector<uint64_t> row_parts, part_rings, ring_coordinates;
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();

    Scene(uint64_t point_count, uint64_t seed, uint64_t stacked = 0,
          Corner corner = Corner::none) {
        std::mt19937_64 random(seed);
        auto grid = [&](int limit) {
            return 0.5 * double(random() % uint64_t(2 * limit + 1));
        };
        // Nested, overlapping, disjoint, duplicated and NULL regions.
        rects = {{0, 0, 10, 10, false}, {1, 1, 9, 9, false},
                 {2, 2, 5, 5, false},   {2, 2, 5, 5, false},
                 {4, 4, 7, 7, false},   {11, 11, 14, 14, false},
                 {3, 3, 4, 4, true},    {0, 0, 10, 10, false},
                 {6, 1, 8, 3, false},   {12, 0, 14, 2, false}};
        for (int extra = 0; extra < 14; ++extra) {
            const double x = grid(12), y = grid(12);
            const double w = 0.5 + grid(3), h = 0.5 + grid(3);
            rects.push_back({x, y, x + w, y + h, extra % 7 == 3});
        }
        if (corner != Corner::none) rects.push_back({16, 16, 20, 20, false});
        for (uint64_t copy = 0; copy < stacked; ++copy)
            rects.push_back({20, 20, 21, 21, false});
        const auto region_count = rects.size();
        region_states.resize(region_count);
        region_dimensions.assign(region_count, 0);
        region_families.assign(region_count, 3);
        row_parts.resize(region_count + 1);
        uint64_t parts = 0;
        for (uint64_t row = 0; row < region_count; ++row) {
            row_parts[row] = parts;
            region_states[row] = rects[row].null ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_NONEMPTY;
            if (rects[row].null) continue;
            const auto& r = rects[row];
            const double ring[10] = {r.x0, r.y0, r.x1, r.y0, r.x1,
                                     r.y1, r.x0, r.y1, r.x0, r.y0};
            for (int vertex = 0; vertex < 5; ++vertex) {
                region_xy.push_back(ring[2 * vertex]);
                region_xy.push_back(ring[2 * vertex + 1]);
                region_xy.push_back(kNaN);
                region_xy.push_back(kNaN);
            }
            ++parts;
        }
        row_parts[region_count] = parts;
        for (uint64_t part = 0; part <= parts; ++part) {
            part_rings.push_back(part);
            ring_coordinates.push_back(part * 5);
        }

        point_xy.assign(point_count * 4, kNaN);
        point_states.resize(point_count);
        point_dimensions.assign(point_count, 0);
        for (uint64_t row = 0; row < point_count; ++row) {
            const auto kind = random() % 64;
            if (kind < 2) {
                point_states[row] = kind ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NULL;
                point_xy[4 * row] = 4.5 + 0.5 * double(row % 2);
                point_xy[4 * row + 1] = 4.5;
            } else {
                point_states[row] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
                point_xy[4 * row] = grid(15) - 0.5;
                point_xy[4 * row + 1] = grid(15) - 0.5;
            }
        }
        const auto place = [&](uint64_t row, uint8_t state, double x,
                               double y) {
            point_states[row] = state;
            point_xy[4 * row] = x;
            point_xy[4 * row + 1] = y;
        };
        double top_x = -INFINITY, top_y = -INFINITY;
        for (const auto& r : rects)
            if (!r.null) {
                top_x = std::max(top_x, r.x1);
                top_y = std::max(top_y, r.y1);
            }
        const double inside = 1.0 / 4096;
        if (corner == Corner::runs) {
            for (uint64_t row = 0; row + 6 <= point_count; row += 61) {
                place(row, CUGEO_GEOMETRY_CUDA_NULL, 4.5, 4.5);
                place(row + 1, CUGEO_GEOMETRY_CUDA_NONEMPTY, top_x, top_y);
                place(row + 2, CUGEO_GEOMETRY_CUDA_NONEMPTY, top_x - inside, top_y - inside);
                place(row + 3, CUGEO_GEOMETRY_CUDA_EMPTY, 5.0, 4.5);
                place(row + 4, CUGEO_GEOMETRY_CUDA_NONEMPTY, top_x + 0.5, top_y + 0.5);
                place(row + 5, CUGEO_GEOMETRY_CUDA_NULL, top_x, top_y);
            }
        } else if (corner == Corner::cluster) {
            EXPECT(!stacked && point_count >= 400);
            for (uint64_t row = 0; row < point_count; ++row)
                point_states[row] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
            for (uint64_t k = 0; k < 20; ++k)
                place(k * (point_count / 20) + 7,
                      k % 2 ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NULL, 4.5, 4.5);
            const double cluster[8][2] = {
                {top_x, top_y}, {top_x - inside, top_y - inside},
                {19.5, 19.5},   {19.5, 20},
                {20, 19.5},     {18, 18},
                {16, 16},       {17.5, 19}};
            for (uint64_t k = 0; k < 8; ++k)
                place(point_count / 2 + 11 + k, CUGEO_GEOMETRY_CUDA_NONEMPTY, cluster[k][0],
                      cluster[k][1]);
        }

        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_count;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {seed + 1, 202, seed + 1, 202, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                           4326};

        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = region_count;
        regions.parts = regions.rings = parts;
        regions.vertices = parts * 5;
        regions.coordinates = region_xy.data();
        regions.coordinates_bytes = region_xy.size() * sizeof(double);
        regions.coordinate_stride_bytes = 4 * sizeof(double);
        regions.states = region_states.data();
        regions.states_bytes = region_states.size();
        regions.dimensions = region_dimensions.data();
        regions.dimensions_bytes = region_dimensions.size();
        regions.families = region_families.data();
        regions.families_bytes = region_families.size();
        regions.row_parts = row_parts.data();
        regions.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        regions.part_rings = part_rings.data();
        regions.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        regions.ring_coordinates = ring_coordinates.data();
        regions.ring_coordinates_bytes =
            ring_coordinates.size() * sizeof(uint64_t);
        regions.identity = {seed + 7, 602, seed + 7, 602,
                            CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }


    // Within excludes the boundary; Intersects includes it.
    std::vector<uint64_t> oracle(uint64_t point, uint32_t operation) const {
        std::vector<uint64_t> out;
        if (point_states[point] != CUGEO_GEOMETRY_CUDA_NONEMPTY) return out;
        const double x = point_xy[4 * point], y = point_xy[4 * point + 1];
        for (uint64_t row = 0; row < rects.size(); ++row) {
            const auto& r = rects[row];
            if (r.null) continue;
            const bool hit = operation == CUGEO_GEOMETRY_CUDA_WITHIN
                                 ? x > r.x0 && x < r.x1 && y > r.y0 && y < r.y1
                                 : x >= r.x0 && x <= r.x1 && y >= r.y0 &&
                                       y <= r.y1;
            if (hit) out.push_back(row);
        }
        return out;
    }
};

cugeo_geometry_cuda_prepared_request spatial_request(const index& prepared,
                                       uint32_t operation, uint64_t first,
                                       uint64_t count) {
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto metadata = descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(prepared.get(), &metadata, &d), d);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = operation;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.left_offset = first;
    request.left_count = count;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    return request;
}

struct Classified {
    std::vector<uint32_t> counts;
    std::vector<uint64_t> first;
    std::vector<uint64_t> multi_points, multi_offsets, multi_regions;
    cugeo_geometry_cuda_point_region_reduction_telemetry telemetry{};
    cugeo_geometry_cuda_stats stats{};
    uint64_t first_point = 0;
};

Classified classify(const context& owner, const geometry& points,
                    const index& prepared,
                    const cugeo_geometry_cuda_prepared_request& spatial,
                    const cugeo_geometry_cuda_geometry_identity& point_identity) {
    auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
    request.spatial = spatial;
    request.expected_point_identity = point_identity;
    Classified out;
    out.telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* raw = nullptr;
    check(cugeo_geometry_cuda_classify_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &request, &raw,
              &out.telemetry, &stats, &d),
          d);
    result owned(raw);
    // Pair telemetry counts each distinct (Point, Region) pair once even
    // though multi-match Points are traversed again by the expansion pass.
    EXPECT(stats.matched_pairs == out.telemetry.exact_match_pairs);
    EXPECT(stats.candidate_pairs == out.telemetry.candidate_pairs);
    EXPECT(stats.refinement_pairs <= stats.candidate_pairs);
    EXPECT(stats.matched_pairs <= stats.refinement_pairs);
    out.stats = stats;
    auto view =
        descriptor<cugeo_geometry_cuda_cuda_point_region_classification_result_view>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    cudaStream_t stream{};
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cugeo_geometry_cuda_result_borrow_point_region_classifications_device(
              owned.get(), reinterpret_cast<CUstream>(stream), &view, &lease,
              &d),
          d);
    EXPECT(view.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS);
    EXPECT(view.point_count == spatial.left_count);
    EXPECT(view.first_point == spatial.left_offset);
    out.first_point = view.first_point;
    out.counts.resize(view.point_count);
    out.first.resize(view.point_count);
    out.multi_points.resize(view.multi_point_count);
    out.multi_offsets.resize(view.multi_point_count ? view.multi_point_count + 1
                                                    : 0);
    out.multi_regions.resize(view.multi_match_count);
    auto copy = [&](void* host, const void* device, size_t bytes) {
        if (bytes)
            CUDA(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost,
                                 stream));
    };
    copy(out.counts.data(), view.match_counts, out.counts.size() * 4);
    copy(out.first.data(), view.first_regions, out.first.size() * 8);
    copy(out.multi_points.data(), view.multi_points,
         out.multi_points.size() * 8);
    copy(out.multi_offsets.data(), view.multi_offsets,
         out.multi_offsets.size() * 8);
    copy(out.multi_regions.data(), view.multi_regions,
         out.multi_regions.size() * 8);
    CUDA(cudaStreamSynchronize(stream));
    check(cugeo_geometry_cuda_device_lease_release(lease, &d), d);
    CUDA(cudaStreamDestroy(stream));
    return out;
}

// TRUE regions beyond each Point's first.
uint64_t extra_regions(const Classified& got) {
    uint64_t extras = 0;
    for (const auto count : got.counts) extras += count > 1 ? count - 1 : 0;
    return extras;
}

// Returns the number of multi-match Points checked.
uint64_t verify(const Scene& scene, const Classified& got, uint32_t operation) {
    uint64_t multi_seen = 0, matches = 0;
    for (uint64_t offset = 0; offset < got.counts.size(); ++offset) {
        const auto point = got.first_point + offset;
        auto expected = scene.oracle(point, operation);
        matches += expected.size();
        EXPECT(got.counts[offset] == expected.size());
        if (expected.empty()) {
            EXPECT(got.first[offset] == UINT64_MAX);
            continue;
        }
        EXPECT(std::find(expected.begin(), expected.end(),
                         got.first[offset]) != expected.end());
        const auto entry = std::lower_bound(got.multi_points.begin(),
                                            got.multi_points.end(), offset);
        const bool listed =
            entry != got.multi_points.end() && *entry == offset;
        EXPECT(listed == (expected.size() > 1));
        if (!listed) continue;
        ++multi_seen;
        const auto j = uint64_t(entry - got.multi_points.begin());
        std::vector<uint64_t> regions(
            got.multi_regions.begin() + got.multi_offsets[j],
            got.multi_regions.begin() + got.multi_offsets[j + 1]);
        std::sort(regions.begin(), regions.end());
        EXPECT(regions == expected);
    }
    EXPECT(std::is_sorted(got.multi_points.begin(), got.multi_points.end()));
    EXPECT(multi_seen == got.multi_points.size());
    EXPECT(got.telemetry.exact_match_pairs == matches);
    return multi_seen;
}

std::vector<std::pair<uint64_t, uint64_t>> cursor_pairs(
    const context& owner, const geometry& points, const index& prepared,
    cugeo_geometry_cuda_prepared_request request) {
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    auto cursor = create_cursor(owner, points, prepared, request);
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::vector<std::pair<uint64_t, uint64_t>> pairs;
    do {
        auto batch = next(cursor, 1 << 16);
        const auto length = info(batch).length;
        std::vector<uint64_t> left(length), right(length);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(),
                                           right.data(), length, &d),
              d);
        for (uint64_t row = 0; row < length; ++row)
            pairs.emplace_back(left[row], right[row]);
    } while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

std::vector<std::pair<uint64_t, uint64_t>> classified_pairs(
    const Classified& got) {
    std::vector<std::pair<uint64_t, uint64_t>> pairs;
    for (uint64_t offset = 0; offset < got.counts.size(); ++offset) {
        if (got.counts[offset] == 1)
            pairs.emplace_back(got.first_point + offset, got.first[offset]);
    }
    for (uint64_t j = 0; j < got.multi_points.size(); ++j)
        for (auto k = got.multi_offsets[j]; k < got.multi_offsets[j + 1]; ++k)
            pairs.emplace_back(got.first_point + got.multi_points[j],
                               got.multi_regions[k]);
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

// contracts/prepared-point-region-classification.md: exact binary32 Points
// and half-unit rectangle corners make closed-box telemetry counts
// independent of topology.
void verify_totals(const Scene& scene, const Classified& got) {
    uint64_t closed = 0;
    for (uint64_t offset = 0; offset < got.counts.size(); ++offset)
        closed +=
            scene.oracle(got.first_point + offset, CUGEO_GEOMETRY_CUDA_INTERSECTS).size();
    EXPECT(got.telemetry.candidate_pairs == closed);
    EXPECT(got.telemetry.refinement_pairs == closed);
}

void report(const char* name, uint32_t operation, uint64_t first,
            uint64_t count, uint64_t work, const Classified& got) {
    const auto pairs = classified_pairs(got);
    std::cout << name << " op " << operation << " [" << first << ", +"
              << count << ") work " << work << ": pairs " << pairs.size()
              << " digest " << std::hex << pair_digest(pairs) << std::dec
              << " candidates " << got.telemetry.candidate_pairs
              << " refinements " << got.telemetry.refinement_pairs
              << " matches " << got.telemetry.exact_match_pairs << '\n';
}

void run(uint64_t point_count, uint64_t point_tile, uint64_t work,
         uint64_t seed, bool cross_check, bool expect_fewer_lanes) {
    auto owner = create_context(options(point_tile, work));
    Scene scene(point_count, seed);
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto identity = info(owner, points).identity;
    for (const uint32_t operation : {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_INTERSECTS}) {
        const uint64_t ranges[3][2] = {
            {0, point_count},
            {point_count / 3, point_count / 2},
            {point_count, 0}};
        for (const auto& range : ranges) {
            const auto spatial =
                spatial_request(prepared, operation, range[0], range[1]);
            const auto got =
                classify(owner, points, prepared, spatial, identity);
            const auto multi = verify(scene, got, operation);
            if (range[1] == point_count) {
                EXPECT(multi > 0);
                // One pass; a second only when the extra regions exceed
                // the first guess of one per Point.
                EXPECT(got.telemetry.point_tiles ==
                       (extra_regions(got) > point_count ? 2u : 1u));
                if (expect_fewer_lanes)
                    EXPECT(got.telemetry.admitted_point_tile_rows <
                           point_count);
            }
            if (cross_check)
                EXPECT(classified_pairs(got) ==
                       cursor_pairs(owner, points, prepared, spatial));
        }
    }
    // DWithin is not a topology classification.
    auto spatial = spatial_request(prepared, CUGEO_GEOMETRY_CUDA_WITHIN, 0, point_count);
    spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    spatial.radius.scalar_validity = 1;
    spatial.radius.scalar_value = 1.0;
    spatial.radius.count = 1;
    bool rejected = false;
    try {
        (void)classify(owner, points, prepared, spatial, identity);
    } catch (const error& failure) {
        rejected = failure.status() == CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
    }
    EXPECT(rejected);
    // A stale Point identity is refused before any work.
    auto stale = identity;
    ++stale.lo;
    rejected = false;
    try {
        (void)classify(owner, points, prepared,
                       spatial_request(prepared, CUGEO_GEOMETRY_CUDA_WITHIN, 0, point_count),
                       stale);
    } catch (const error& failure) {
        rejected = failure.status() == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE;
    }
    EXPECT(rejected);
}

// The shell crosses minimum_indexed_part_edges to admit the Y-directory path.
void y_directory() {
    constexpr uint64_t subdivisions = 500000;
    std::vector<double> xy;
    auto vertex = [&](double x, double y) {
        xy.insert(xy.end(), {x, y, 0, 0});
    };
    std::vector<uint64_t> ring_coordinates{0};
    auto square = [&](double x0, double y0, double x1, double y1) {
        vertex(x0, y0);
        vertex(x1, y0);
        vertex(x1, y1);
        vertex(x0, y1);
        vertex(x0, y0);
        ring_coordinates.push_back(xy.size() / 4);
    };
    vertex(0, 0);
    for (uint64_t i = 1; i <= subdivisions; ++i)
        vertex(100.0 * double(i) / double(subdivisions), 0);
    vertex(100, 100);
    for (uint64_t i = 1; i <= subdivisions; ++i)
        vertex(100.0 - 100.0 * double(i) / double(subdivisions), 100);
    vertex(0, 0);
    ring_coordinates.push_back(xy.size() / 4);
    square(40, 40, 60, 60);     // hole of part 0
    square(200, 0, 220, 20);    // part 1
    square(10, 10, 30, 30);     // region 1
    square(10, 10, 30, 30);     // region 2 (duplicate)
    square(205, 5, 215, 15);    // region 3
    std::vector<uint64_t> row_parts{0, 2, 3, 4, 5, 5};
    std::vector<uint64_t> part_rings{0, 2, 3, 4, 5, 6};
    std::vector<uint8_t> region_states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                       CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                       CUGEO_GEOMETRY_CUDA_NULL};
    std::vector<uint8_t> region_dimensions(5, 0), region_families{6, 3, 3, 3,
                                                                  3};
    auto regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
    regions.rows = 5;
    regions.parts = 5;
    regions.rings = 6;
    regions.vertices = xy.size() / 4;
    regions.coordinates = xy.data();
    regions.coordinates_bytes = xy.size() * sizeof(double);
    regions.coordinate_stride_bytes = 4 * sizeof(double);
    regions.states = region_states.data();
    regions.states_bytes = region_states.size();
    regions.dimensions = region_dimensions.data();
    regions.dimensions_bytes = region_dimensions.size();
    regions.families = region_families.data();
    regions.families_bytes = region_families.size();
    regions.row_parts = row_parts.data();
    regions.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
    regions.part_rings = part_rings.data();
    regions.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
    regions.ring_coordinates = ring_coordinates.data();
    regions.ring_coordinates_bytes = ring_coordinates.size() * sizeof(uint64_t);
    regions.identity = {901, 902, 901, 902, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};

    // Half-unit grid over [-5, 225] x [-5, 105]: interiors, every ring
    // boundary, the hole, and the gap between the two parts.
    std::vector<double> point_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    for (int ix = -10; ix <= 450; ++ix)
        for (int iy = -10; iy <= 210; ++iy) {
            point_xy.insert(point_xy.end(), {0.5 * ix, 0.5 * iy, kNaN, kNaN});
            point_states.push_back((ix * 7 + iy) % 97 == 0 ? CUGEO_GEOMETRY_CUDA_NULL
                                                           : CUGEO_GEOMETRY_CUDA_NONEMPTY);
            if (point_states.back() == CUGEO_GEOMETRY_CUDA_NULL)
                point_xy[point_xy.size() - 4] = point_xy[point_xy.size() - 3] =
                    kNaN;
        }
    const uint64_t point_count = point_states.size();
    point_dimensions.assign(point_count, 0);
    auto points_desc = descriptor<cugeo_geometry_cuda_geometry_desc>();
    points_desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
    points_desc.rows = points_desc.vertices = point_count;
    points_desc.coordinates = point_xy.data();
    points_desc.coordinates_bytes = point_xy.size() * sizeof(double);
    points_desc.coordinate_stride_bytes = 4 * sizeof(double);
    points_desc.states = point_states.data();
    points_desc.states_bytes = point_states.size();
    points_desc.dimensions = point_dimensions.data();
    points_desc.dimensions_bytes = point_dimensions.size();
    points_desc.identity = {903, 904, 903, 904, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};

    auto open_in = [](double x, double y, double x0, double y0, double x1,
                      double y1) {
        return x > x0 && x < x1 && y > y0 && y < y1;
    };
    auto oracle = [&](uint64_t row) {
        std::vector<uint64_t> out;
        if (point_states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) return out;
        const double x = point_xy[4 * row], y = point_xy[4 * row + 1];
        const bool in_hole_closed = x >= 40 && x <= 60 && y >= 40 && y <= 60;
        if ((open_in(x, y, 0, 0, 100, 100) && !in_hole_closed) ||
            open_in(x, y, 200, 0, 220, 20))
            out.push_back(0);
        if (open_in(x, y, 10, 10, 30, 30)) {
            out.push_back(1);
            out.push_back(2);
        }
        if (open_in(x, y, 205, 5, 215, 15)) out.push_back(3);
        return out;
    };


    for (const auto& [tile, work] : {std::pair<uint64_t, uint64_t>{3, 7},
                                     std::pair<uint64_t, uint64_t>{4096, 128}}) {
        auto owner = create_context(options(tile, work));
        auto points = upload(owner, points_desc);
        auto region_geometry = upload(owner, regions);
        auto prepared = row_ordinal_index::prepare(owner, region_geometry);
        const auto identity = info(owner, points).identity;
        const auto spatial =
            spatial_request(prepared, CUGEO_GEOMETRY_CUDA_WITHIN, 0, point_count);
        const auto got = classify(owner, points, prepared, spatial, identity);
        EXPECT(got.telemetry.branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_PART_Y_DIRECTORY);
        EXPECT(got.stats.point_region_path.branch == got.telemetry.branch);
        EXPECT(got.telemetry.point_tiles ==
               (extra_regions(got) > point_count ? 2u : 1u));
        uint64_t multi = 0, matches = 0;
        for (uint64_t row = 0; row < point_count; ++row) {
            const auto expected = oracle(row);
            matches += expected.size();
            EXPECT(got.counts[row] == expected.size());
            if (expected.empty()) {
                EXPECT(got.first[row] == UINT64_MAX);
                continue;
            }
            EXPECT(std::find(expected.begin(), expected.end(),
                             got.first[row]) != expected.end());
            if (expected.size() < 2) continue;
            ++multi;
            const auto entry = std::lower_bound(got.multi_points.begin(),
                                                got.multi_points.end(), row);
            EXPECT(entry != got.multi_points.end() && *entry == row);
            const auto j = uint64_t(entry - got.multi_points.begin());
            std::vector<uint64_t> regions_of(
                got.multi_regions.begin() + got.multi_offsets[j],
                got.multi_regions.begin() + got.multi_offsets[j + 1]);
            std::sort(regions_of.begin(), regions_of.end());
            EXPECT(regions_of == expected);
        }
        EXPECT(multi > 0 && multi == got.multi_points.size());
        EXPECT(got.telemetry.exact_match_pairs == matches);
        EXPECT(classified_pairs(got) ==
               cursor_pairs(owner, points, prepared, spatial));
    }
}

struct PolygonScene {
    std::vector<double> point_xy, region_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    std::vector<uint8_t> region_states, region_dimensions, region_families;
    std::vector<uint64_t> row_parts, part_rings, ring_coordinates;
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    uint64_t rows = 0;

    static double snap(double value, double grid) {
        return std::round(value * grid) / grid;
    }
    void vertex(double x, double y) {
        region_xy.insert(region_xy.end(), {x, y, kNaN, kNaN});
    }
    void close_ring() { ring_coordinates.push_back(region_xy.size() / 4); }
    void close_part() { part_rings.push_back(ring_coordinates.size() - 1); }
    void star(std::mt19937_64& random, double cx, double cy, double radius,
              uint64_t n, bool reverse) {
        std::uniform_real_distribution<double> unit(0.5, 1.0);
        std::vector<std::pair<double, double>> ring;
        for (uint64_t i = 0; i < n; ++i) {
            const double angle = 2 * 3.141592653589793 * double(i) / double(n);
            const double r = radius * unit(random);
            ring.emplace_back(snap(cx + r * std::cos(angle), 64),
                              snap(cy + r * std::sin(angle), 64));
        }
        if (reverse) std::reverse(ring.begin(), ring.end());
        ring.push_back(ring.front());
        for (const auto& [x, y] : ring) vertex(x, y);
        close_ring();
    }
    void begin_row(uint8_t state, uint8_t family) {
        row_parts.push_back(part_rings.size() - 1);
        region_states.push_back(state);
        region_families.push_back(family);
        ++rows;
    }

    PolygonScene(uint64_t point_count, uint64_t seed) {
        std::mt19937_64 random(seed);
        std::uniform_real_distribution<double> place(4.0, 60.0);
        ring_coordinates.push_back(0);
        part_rings.push_back(0);
        // Star Polygons, every third with a hole, every seventh a
        // two-part MultiPolygon; then duplicates of the first four.
        std::vector<std::array<double, 4>> stars;
        for (int i = 0; i < 40; ++i)
            stars.push_back({place(random), place(random),
                             1.0 + double(random() % 9),
                             double(8 + random() % 400)});
        for (int i = 0; i < 44; ++i) {
            const auto& d = stars[i % 40];
            random.seed(seed * 1000 + uint64_t(i % 40));
            const bool multi = i % 7 == 6;
            begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, multi ? 6 : 3);
            star(random, d[0], d[1], d[2], uint64_t(d[3]), false);
            if (i % 3 == 0)
                star(random, d[0], d[1], 0.3 * d[2], uint64_t(d[3]) / 2 + 4,
                     true);
            close_part();
            if (multi) {
                star(random, d[0] + 2.5 * d[2], d[1], 0.5 * d[2], 16, false);
                close_part();
            }
        }
        random.seed(seed + 99);
        // One large ring with a hole: superblock skipping inside one ring.
        begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        star(random, 32, 32, 20, 60000, false);
        star(random, 32, 32, 4, 3000, true);
        close_part();
        // 1,500 island parts: part superblocks.
        begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 6);
        for (int i = 0; i < 1500; ++i) {
            const double x = 0.5 * double(i % 40) + 8, y = 0.5 * double(i / 40) + 8;
            vertex(x, y);
            vertex(x + 0.25, y);
            vertex(x + 0.25, y + 0.25);
            vertex(x, y + 0.25);
            vertex(x, y);
            close_ring();
            close_part();
        }
        begin_row(CUGEO_GEOMETRY_CUDA_NULL, 3);
        begin_row(CUGEO_GEOMETRY_CUDA_EMPTY, 3);
        row_parts.push_back(part_rings.size() - 1);
        region_dimensions.assign(rows, 0);

        const auto vertices = region_xy.size() / 4;
        std::uniform_real_distribution<double> uniform(-2.0, 70.0);
        std::normal_distribution<double> spread(0.0, 0.4);
        point_xy.assign(point_count * 4, kNaN);
        point_states.assign(point_count, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        point_dimensions.assign(point_count, 0);
        for (uint64_t row = 0; row < point_count; ++row) {
            double x = 0, y = 0;
            const auto kind = random() % 12;
            if (kind == 0) {
                point_states[row] = row % 2 ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY;
                continue;
            } else if (kind <= 4) {
                x = uniform(random);
                y = uniform(random);
            } else if (kind <= 8) {
                const auto& d = stars[random() % 5];
                x = d[0] + spread(random);
                y = d[1] + spread(random);
            } else {
                // A region vertex, or the midpoint of an edge.
                const auto v = random() % (vertices - 1);
                x = region_xy[4 * v];
                y = region_xy[4 * v + 1];
                if (kind >= 11 && std::isfinite(region_xy[4 * v + 4])) {
                    x = 0.5 * (x + region_xy[4 * v + 4]);
                    y = 0.5 * (y + region_xy[4 * v + 5]);
                }
            }
            point_xy[4 * row] = snap(x, 128);
            point_xy[4 * row + 1] = snap(y, 128);
        }

        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_count;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {seed + 31, 702, seed + 31, 702,
                           CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};

        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = rows;
        regions.parts = part_rings.size() - 1;
        regions.rings = ring_coordinates.size() - 1;
        regions.vertices = vertices;
        regions.coordinates = region_xy.data();
        regions.coordinates_bytes = region_xy.size() * sizeof(double);
        regions.coordinate_stride_bytes = 4 * sizeof(double);
        regions.states = region_states.data();
        regions.states_bytes = region_states.size();
        regions.dimensions = region_dimensions.data();
        regions.dimensions_bytes = region_dimensions.size();
        regions.families = region_families.data();
        regions.families_bytes = region_families.size();
        regions.row_parts = row_parts.data();
        regions.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        regions.part_rings = part_rings.data();
        regions.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        regions.ring_coordinates = ring_coordinates.data();
        regions.ring_coordinates_bytes =
            ring_coordinates.size() * sizeof(uint64_t);
        regions.identity = {seed + 37, 802, seed + 37, 802,
                            CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

};

std::vector<uint64_t> reduced_counts(const context& owner,
                                     const geometry& points,
                                     const index& prepared,
                                     const cugeo_geometry_cuda_prepared_request& spatial,
                                     const cugeo_geometry_cuda_geometry_identity& identity,
                                     uint64_t region_count,
                                     cugeo_geometry_cuda_point_region_reduction_telemetry*
                                         reported = nullptr) {
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    request.spatial = spatial;
    request.expected_point_identity = identity;
    request.accumulators = &count;
    request.accumulator_count = 1;
    request.accumulators_bytes = sizeof(count);
    cudaStream_t producer{};
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    request.producer_stream = reinterpret_cast<CUstream>(producer);
    check(cugeo_geometry_cuda_context_cuda_identity(owner.get(), &request.cuda_context,
                                      &request.device_ordinal, &d),
          d);
    auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    cugeo_geometry_cuda_result* raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &request, &raw,
              &telemetry, nullptr, &d),
          d);
    result output(raw);
    std::vector<uint64_t> rows(region_count), valid(region_count);
    std::vector<int64_t> values(region_count);
    std::vector<uint8_t> validity(region_count);
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              output.get(), rows.data(), values.data(), valid.data(),
              validity.data(), 1, region_count, &d),
          d);
    CUDA(cudaStreamDestroy(producer));
    if (reported) *reported = telemetry;
    return valid;
}

void polygon_differential(uint64_t point_count, uint64_t work, uint64_t seed,
                          bool expect_fewer_lanes = true) {
    auto owner = create_context(options(3, work));
    PolygonScene scene(point_count, seed);
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto identity = info(owner, points).identity;
    std::vector<uint64_t> totals;
    for (const uint32_t operation :
         {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_COVERED_BY}) {
        const auto spatial =
            spatial_request(prepared, operation, 0, point_count);
        const auto expected = cursor_pairs(owner, points, prepared, spatial);
        const auto got = classify(owner, points, prepared, spatial, identity);
        if (expect_fewer_lanes)
            EXPECT(got.telemetry.admitted_point_tile_rows < point_count);
        EXPECT(classified_pairs(got) == expected);
        std::vector<uint64_t> per_region(scene.rows);
        for (const auto& pair : expected) ++per_region[pair.second];
        EXPECT(reduced_counts(owner, points, prepared, spatial, identity,
                              scene.rows) == per_region);
        EXPECT(!expected.empty());
        totals.push_back(expected.size());
    }
    // On-vertex and on-edge Points really are Boundary cases: Intersects and
    // CoveredBy admit them, Within does not.
    EXPECT(totals[1] > totals[0] && totals[2] == totals[1]);
    std::cout << "polygon differential: " << totals[0] << " Within, "
              << totals[1] << " Intersects pairs\n";
}

// Dyadic coordinates below 128 give exact binary64 cross products;
// disjoint rings and nested holes permit a CPU model without traversal state.
struct PolygonOracle {
    const PolygonScene& scene;
    std::vector<uint8_t> locations;  // point-major, one per region row

    std::vector<std::array<double, 4>> ring_boxes;

    explicit PolygonOracle(const PolygonScene& value) : scene(value) {
        for (uint64_t ring = 0; ring + 1 < scene.ring_coordinates.size();
             ++ring) {
            std::array<double, 4> box{INFINITY, INFINITY, -INFINITY,
                                      -INFINITY};
            for (auto v = scene.ring_coordinates[ring];
                 v < scene.ring_coordinates[ring + 1]; ++v) {
                box[0] = std::min(box[0], scene.region_xy[4 * v]);
                box[1] = std::min(box[1], scene.region_xy[4 * v + 1]);
                box[2] = std::max(box[2], scene.region_xy[4 * v]);
                box[3] = std::max(box[3], scene.region_xy[4 * v + 1]);
            }
            ring_boxes.push_back(box);
        }
        const auto point_count = scene.point_states.size();
        locations.assign(point_count * scene.rows, 0);
        for (uint64_t point = 0; point < point_count; ++point) {
            if (scene.point_states[point] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            for (uint64_t row = 0; row < scene.rows; ++row)
                locations[point * scene.rows + row] =
                    uint8_t(locate(row, scene.point_xy[4 * point],
                                   scene.point_xy[4 * point + 1]));
        }
    }

    int ring_location(uint64_t ring, double x, double y) const {
        const auto& s = scene;
        const auto first = s.ring_coordinates[ring];
        const auto last = s.ring_coordinates[ring + 1];
        // A Point outside the ring's box is Outside (no edge can reach it).
        const auto& box = ring_boxes[ring];
        if (x < box[0] || y < box[1] || x > box[2] || y > box[3]) return 0;
        int64_t winding = 0;
        for (auto v = first; v + 1 < last; ++v) {
            const double ax = s.region_xy[4 * v], ay = s.region_xy[4 * v + 1];
            const double bx = s.region_xy[4 * v + 4],
                         by = s.region_xy[4 * v + 5];
            const double cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
            if (cross == 0 && x >= std::min(ax, bx) && x <= std::max(ax, bx) &&
                y >= std::min(ay, by) && y <= std::max(ay, by))
                return 2;  // Boundary
            if (ay <= y && by > y && cross > 0) ++winding;
            if (by <= y && ay > y && cross < 0) --winding;
        }
        return winding != 0 ? 1 : 0;  // Interior : Outside
    }

    // 0 Outside, 1 Interior, 2 Boundary.
    int locate(uint64_t row, double x, double y) const {
        const auto& s = scene;
        if (s.region_states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) return 0;
        for (auto part = s.row_parts[row]; part < s.row_parts[row + 1];
             ++part) {
            const auto shell = s.part_rings[part];
            const auto end = s.part_rings[part + 1];
            if (shell == end) continue;
            const auto outer = ring_location(shell, x, y);
            if (outer == 2) return 2;
            if (outer == 0) continue;
            int location = 1;
            for (auto hole = shell + 1; hole < end && location == 1; ++hole) {
                const auto inner = ring_location(hole, x, y);
                location = inner == 2 ? 2 : inner == 1 ? 0 : 1;
            }
            if (location) return location;
        }
        return 0;
    }

    // Sorted (absolute Point, region row) pairs of [first, first + count).
    std::vector<std::pair<uint64_t, uint64_t>> pairs(uint64_t first,
                                                     uint64_t count,
                                                     uint32_t operation) const {
        EXPECT(first <= scene.point_states.size());
        EXPECT(count <= scene.point_states.size() - first);
        std::vector<std::pair<uint64_t, uint64_t>> out;
        for (auto point = first; point < first + count; ++point) {
            if (scene.point_states[point] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            for (uint64_t row = 0; row < scene.rows; ++row) {
                const auto location = locations[point * scene.rows + row];
                if (location == 1 ||
                    (location == 2 && operation != CUGEO_GEOMETRY_CUDA_WITHIN))
                    out.emplace_back(point, row);
            }
        }
        return out;
    }
};

// Tiny domains leave inactive lanes inside participating warps; those
// lanes must contribute identities across continuations.
void small_selection_polygons(uint64_t seed, uint64_t scene_points) {
    PolygonScene scene(scene_points, seed);
    const PolygonOracle oracle{scene};
    const auto extent = scene.points.rows;
    std::vector<std::array<uint64_t, 2>> ranges = {
        {0, 1},    {1234, 1},  {5, 2},     {100, 31}, {200, 32},
        {300, 33}, {400, 37},  {1000, 64}, {2000, 100}, {17, 250},
        {0, 1000}, {2999, 1},  {0, extent}};
    if (extent > 3000)
        ranges = {{0, extent}, {extent / 3, extent / 2}};
    for (auto& range : ranges) {
        range[1] = std::min(range[1], extent);
        range[0] = std::min(range[0], extent - range[1]);
    }
    for (const uint64_t work : {1u, 8192u}) {
        auto owner = create_context(options(4096, work));
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto identity = info(owner, points).identity;
        uint64_t checked = 0;
        uint64_t compared = 0;
        for (const auto& range : ranges) {
            for (const uint32_t operation :
                 {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_COVERED_BY}) {
                const auto spatial =
                    spatial_request(prepared, operation, range[0], range[1]);
                const auto expected =
                    oracle.pairs(range[0], range[1], operation);
                const auto got =
                    classify(owner, points, prepared, spatial, identity);
                EXPECT(got.telemetry.point_count == range[1]);
                EXPECT(got.telemetry.admitted_point_tile_rows <= range[1]);
                EXPECT(classified_pairs(got) == expected);
                std::vector<uint64_t> per_region(scene.rows);
                for (const auto& pair : expected) ++per_region[pair.second];
                EXPECT(reduced_counts(owner, points, prepared, spatial,
                                      identity, scene.rows) == per_region);
                checked += expected.size();
                ++compared;
            }
        }
        EXPECT(compared > 0);
        if (extent) EXPECT(checked > 0);
        else EXPECT(checked == 0);
        std::cout << "small selection polygons (points " << extent
                  << ", work " << work
                  << "): " << checked << " oracle pairs\n";
    }
}

// Mid-size domains whose groups outnumber the admitted warps at a leaf
// capacity between 1 and 32, so warps claim several groups each, checked
// against the rectangle scene's CPU oracle (classification and reduction).
void small_selection_capacities(uint64_t resident, uint64_t seed) {
    const auto warps = std::max<uint64_t>(resident / 32, 1);
    for (const uint64_t point_count :
         {warps / 2 + 3, warps * 3 + 17, warps * 17 + 5}) {
        for (const uint64_t work : {3u, 8192u}) {
            auto owner = create_context(options(4096, work));
            Scene scene(point_count, seed + point_count);
            auto points = upload(owner, scene.points);
            auto regions = upload(owner, scene.regions);
            auto prepared = row_ordinal_index::prepare(owner, regions);
            const auto identity = info(owner, points).identity;
            for (const uint32_t operation : {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_INTERSECTS}) {
                const uint64_t ranges[2][2] = {
                    {0, point_count}, {point_count / 3, point_count / 2}};
                for (const auto& range : ranges) {
                    const auto spatial = spatial_request(
                        prepared, operation, range[0], range[1]);
                    const auto got =
                        classify(owner, points, prepared, spatial, identity);
                    verify(scene, got, operation);
                    std::vector<uint64_t> per_region(scene.rects.size());
                    for (auto point = range[0]; point < range[0] + range[1];
                         ++point)
                        for (const auto row : scene.oracle(point, operation))
                            ++per_region[row];
                    EXPECT(reduced_counts(owner, points, prepared, spatial,
                                          identity, scene.rects.size()) ==
                           per_region);
                }
            }
        }
    }
}


// Budgets within one allocation granule admit the same physical storage.
struct BudgetLimit {
    uint64_t owned = 0, base = 0, budget = 0, peak = 0, granule = 0;
    bool armed = false;
};

uint64_t budget_limit(void* state, uint64_t owned) {
    auto& limit = *static_cast<BudgetLimit*>(state);
    limit.owned = owned;
    limit.granule = std::gcd(limit.granule, owned);
    if (!limit.armed) return UINT64_MAX;
    limit.peak = std::max(limit.peak, owned);
    return limit.base + limit.budget;
}

struct BudgetRun {
    uint64_t budget = 0;
    cugeo_geometry_cuda_point_region_reduction_telemetry telemetry{};
};

constexpr uint64_t kLaunchesPerRead = 64;

// Progress reads of one pass that makes `launches` continuation launches: a
// read follows each whole batch of 1, 2, 4, ... launches, up to
// kLaunchesPerRead.
uint64_t ramp_reads(uint64_t launches) {
    uint64_t reads = 0;
    for (uint64_t batch = 1; launches;
         batch = std::min(kLaunchesPerRead, 2 * batch)) {
        EXPECT(launches >= batch);
        launches -= batch;
        ++reads;
    }
    return reads;
}

// contracts/prepared-point-region-classification.md, Execution: telemetry merges rerun launches, so the progress-read ramp bound applies here only to single-pass runs.
void checkpoint_ramp(uint64_t seed) {
    PolygonScene scene(3000, seed);
    auto owner = create_context(options(4096, 1));
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto identity = info(owner, points).identity;
    uint64_t compared = 0, deepest = 0;
    for (const uint32_t operation :
         {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_COVERED_BY}) {
        const auto spatial = spatial_request(prepared, operation, 0, 3000);
        const auto& t = classify(owner, points, prepared, spatial, identity)
                            .telemetry;
        if (t.point_tiles != 1) continue;
        const auto reads = ramp_reads(t.continuation_launches);
        EXPECT(t.maximum_continuation_rounds == reads);
        ++compared;
        deepest = std::max(deepest, reads);
    }
    // Four reads issue a batch of eight, which a ramp capped below eight
    // never issues.
    EXPECT(compared > 0 && deepest >= 4);
    std::cout << "checkpoint ramp: " << compared << " passes, up to "
              << deepest << " reads\n";
}

template <class Run>
std::pair<cugeo_geometry_cuda_point_region_reduction_telemetry, std::vector<BudgetRun>>
budget_sweep(BudgetLimit& limit, uint64_t rows, Run&& run,
             uint64_t deepest = 24ull << 20, uint64_t step = 128 << 10) {
    const auto arm = [&](uint64_t budget) {
        limit.base = limit.peak = limit.owned;
        limit.budget = budget;
        limit.armed = true;
    };
    arm(UINT64_MAX / 2);
    const auto reference = run();
    limit.armed = false;
    const auto needed = limit.peak - limit.base;
    EXPECT(reference.point_order_pages == 1 &&
           reference.point_order_declines == 0);
    std::vector<BudgetRun> runs;
    for (uint64_t cut = step; cut < needed && cut <= deepest; cut += step) {
        arm(needed - cut);
        cugeo_geometry_cuda_point_region_reduction_telemetry t{};
        try {
            t = run();
        } catch (const error& failure) {
            limit.armed = false;
            EXPECT(failure.status() == CUGEO_GEOMETRY_CUDA_CAPACITY);
            continue;
        }
        limit.armed = false;
        EXPECT(limit.peak - limit.base <= needed - cut);
        EXPECT(t.exact_match_pairs == reference.exact_match_pairs);
        EXPECT(t.point_order_declines == (t.point_order_pages ? 0u : 1u));
        runs.push_back({needed - cut, t});
        if (t.point_order_pages < 2) continue;
        // Each page adds setup work; scale continuation bounds by the admitted
        // lane count before comparing budgets.
        const auto further = t.point_tiles - 1;
        const auto narrowed = (reference.admitted_point_tile_rows - 1) /
                                  t.admitted_point_tile_rows +
                              1;
        EXPECT(t.point_order_pages <= rows / (uint64_t(1) << 15) + 1);
        EXPECT(t.kernel_launches - t.continuation_launches <=
               reference.kernel_launches - reference.continuation_launches +
                   6 * t.point_order_pages + 4 * further);
        EXPECT(t.continuation_launches <=
               t.point_tiles * (2 * reference.continuation_launches * narrowed +
                                8 + kLaunchesPerRead));
    }
    return {reference, runs};
}

// Earliest possible first reads maximize the doubling-ramp launch bound
// for the observed read count.
uint64_t page_launch_bound(uint64_t pages, uint64_t reads, uint64_t rounds,
                           uint64_t first) {
    EXPECT(pages && rounds && pages <= reads && reads <= pages * rounds);
    uint64_t bound = 0, page = 0;
    for (uint64_t read = 0; read < reads; ++read) {
        const auto ramp = std::min(kLaunchesPerRead,
                                   uint64_t(1) << std::min<uint64_t>(read, 6));
        const bool opens =
            page < pages &&
            read >= std::max(page, reads - std::min(reads,
                                                    rounds * (pages - page)));
        page += opens;
        bound += opens ? std::min(ramp, first) : ramp;
    }
    return bound;
}

uint64_t granules(uint64_t bytes, uint64_t granularity) {
    return (bytes + granularity - 1) / granularity * granularity;
}

// Runs at each budget: {paged, unordered}.
std::pair<uint64_t, uint64_t> order_counts(const std::vector<BudgetRun>& runs) {
    std::pair<uint64_t, uint64_t> counts{};
    for (const auto& run : runs) {
        counts.first += run.telemetry.point_order_pages > 1;
        counts.second += run.telemetry.point_order_declines;
    }
    return counts;
}

// Classifies Points [first, first + count) at falling budgets down to the
// first that cannot classify, against the oracle and the unbudgeted result.
std::pair<cugeo_geometry_cuda_point_region_reduction_telemetry, std::vector<BudgetRun>>
classification_sweep(BudgetLimit& limit, const context& owner,
                     const Scene& scene, const geometry& points,
                     const index& prepared,
                     const cugeo_geometry_cuda_geometry_identity& identity, uint64_t first,
                     uint64_t count, uint64_t step = 128 << 10) {
    const auto spatial =
        spatial_request(prepared, CUGEO_GEOMETRY_CUDA_INTERSECTS, first, count);
    Classified reference;
    bool have_reference = false;
    return budget_sweep(
        limit, count,
        [&] {
            auto got = classify(owner, points, prepared, spatial, identity);
            if (!have_reference) {
                EXPECT(verify(scene, got, CUGEO_GEOMETRY_CUDA_INTERSECTS) > 0);
                reference = got;
                have_reference = true;
            }
            EXPECT(got.counts == reference.counts &&
                   got.first == reference.first &&
                   got.multi_points == reference.multi_points &&
                   got.multi_offsets == reference.multi_offsets &&
                   got.multi_regions == reference.multi_regions);
            return got.telemetry;
        },
        UINT64_MAX, step);
}

// Sort-storage estimate for choosing budget scales; reached page sizes and
// declines are checked against the SDK telemetry.
uint64_t sort_bytes(uint64_t rows) { return 16 * (rows + 1) + 8 + (64 << 10); }

// The rows of the last page above the floor that a `count`-Point domain's
// order halves through (from half the domain, rows / 2 + 1 at each step),
// or 0 when its first page is the floor.
uint64_t above_floor(uint64_t count) {
    const auto floor = std::min<uint64_t>(1 << 15, count / 2 + 1);
    uint64_t above = 0;
    for (auto page = count / 2 + 1; page > floor;
         page = std::max(floor, page / 2 + 1))
        above = page;
    return above;
}

// Just below a power of two, the floor-adjacent page's two sort words
// per row plus scratch exceed 1 MiB and leave a partial final page.
uint64_t widest(uint64_t rows) {
    for (uint64_t scale = 2;; scale *= 2)
        if (scale * 65534 + 1 >= rows) {
            const auto count = std::max(rows, scale * 65502 + 2);
            EXPECT(above_floor(count) >= 65504 && count % (1 << 15));
            return count;
        }
}

// Records the largest allocation and refuses any of at least `refuse_from`
// bytes, so the provider fits its optional and halving allocations below it.
struct SizingAllocator {
    uint64_t refuse_from = UINT64_MAX, largest = 0;
    static cugeo_geometry_cuda_status allocate(void* state, uint64_t bytes, uint64_t,
                                 CUstream_st* stream, void** out) {
        auto& self = *static_cast<SizingAllocator*>(state);
        if (bytes >= self.refuse_from ||
            cudaMallocAsync(out, bytes, stream) != cudaSuccess)
            return CUGEO_GEOMETRY_CUDA_CAPACITY;
        self.largest = std::max(self.largest, bytes);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    static void deallocate(void*, void* pointer, uint64_t, uint64_t,
                           CUstream_st* stream) {
        cudaFreeAsync(pointer, stream);
    }
};

// Exclude larger requests so sort storage, not lane state or extras,
// becomes the limiting allocation.
class SortStorageBytes {
public:
    explicit SortStorageBytes(Scene& scene)
        : scene_(scene), owner_(create_context([&] {
              callbacks_.user_data = &sizing_;
              callbacks_.allocate = SizingAllocator::allocate;
              callbacks_.deallocate = SizingAllocator::deallocate;
              auto value = options(4096, 1);
              value.device_allocator = &callbacks_;
              return value;
          }())),
          points_(upload(owner_, scene.points)),
          regions_(upload(owner_, scene.regions)),
          prepared_(row_ordinal_index::prepare(owner_, regions_)),
          identity_(info(owner_, points_).identity) {}

    uint64_t operator()(uint64_t rows) {
        EXPECT(rows <= scene_.point_states.size());
        sizing_.refuse_from = 16 * (rows + 1) + (256 << 10);
        for (;;) {
            sizing_.largest = 0;
            const auto t =
                classify(owner_, points_, prepared_,
                         spatial_request(prepared_, CUGEO_GEOMETRY_CUDA_INTERSECTS, 0, rows),
                         identity_)
                    .telemetry;
            EXPECT(t.point_order_pages == 1 &&
                   sizing_.largest >= 16 * (rows + 1));
            const auto lanes = (t.adaptive_state_logical_bytes + 255) / 256 * 256;
            if (sizing_.largest != lanes) return sizing_.largest;
            sizing_.refuse_from = lanes;
        }
    }

private:
    Scene& scene_;
    SizingAllocator sizing_;
    cugeo_geometry_cuda_device_allocator callbacks_ = descriptor<cugeo_geometry_cuda_device_allocator>();
    context owner_;
    geometry points_, regions_;
    index prepared_;
    cugeo_geometry_cuda_geometry_identity identity_;
};

// Sub-granule spans can share a live page; larger spans take whole
// granules. Separate the floor and larger layout by physical charge.
bool parted(uint64_t floor_bytes, uint64_t above_bytes, uint64_t granule) {
    if (above_bytes < granule) return true;
    return std::max(granule, granules(floor_bytes, granule)) <
           granules(above_bytes, granule);
}

struct PagePasses {
    uint64_t kept = 0, multi_launch = 0, overflowed = 0, floor = 0,
             floor_lanes = 0, declined = 0;
    std::vector<cugeo_geometry_cuda_point_region_reduction_telemetry> kept_runs;
};

// contracts/prepared-point-region-classification.md, Execution: page passes share one progress-read ramp capped at 64 launches and decline ordering only below the floor-page capacity.
PagePasses page_passes(
    const std::pair<cugeo_geometry_cuda_point_region_reduction_telemetry,
                    std::vector<BudgetRun>>& sweep,
    uint64_t count, uint64_t step, uint64_t granularity) {
    const auto& [reference, runs] = sweep;
    EXPECT(!runs.empty() && granularity);
    const auto floor_rows =
        std::min<uint64_t>(uint64_t(1) << 15, count / 2 + 1);
    const auto floor_pages = (count - 1) / floor_rows + 1;
    const auto page_bytes = [&](uint64_t rows) {
        return granules(sort_bytes(rows), granularity);
    };
    PagePasses passes;
    uint64_t highest_decline = 0, lowest_decline = UINT64_MAX,
             decline_lanes = 0;
    for (const auto& run : runs) {
        const auto& t = run.telemetry;
        // No fallback walks the domain unordered or twice.
        EXPECT(t.edge_visits <= 2 * reference.edge_visits + 1024);
        if (t.point_order_declines) {
            ++passes.declined;
            highest_decline = std::max(highest_decline, run.budget);
            lowest_decline = std::min(lowest_decline, run.budget);
            decline_lanes =
                std::max(decline_lanes, t.adaptive_state_logical_bytes);
            continue;
        }
        if (t.point_order_pages == floor_pages) {
            ++passes.floor;
            passes.floor_lanes =
                std::max(passes.floor_lanes, t.admitted_point_tile_rows);
        }
        // A whole layout makes one pass (two when it reran); page passes
        // make one per page and one further per page of the paged
        // reassembly.
        if (t.point_order_pages < 2 || t.point_tiles < t.point_order_pages)
            continue;
        if (t.point_tiles > t.point_order_pages) {
            ++passes.overflowed;
            // The paged reassembly, not a rerun: beside the summary and the
            // compaction's two reads, one bound read per reassembly page.
            EXPECT(t.scalar_reads - t.progress_scalar_reads ==
                   3 + t.point_tiles - t.point_order_pages);
            continue;
        }
        ++passes.kept;
        passes.kept_runs.push_back(t);
        const auto later = t.progress_scalar_reads - t.point_order_pages - 1;
        EXPECT(t.progress_scalar_reads > t.point_order_pages &&
               t.progress_scalar_reads <=
                   t.point_order_pages + 6 +
                       t.continuation_launches / kLaunchesPerRead + 1);
        EXPECT(t.continuation_launches <=
               (count - 1) / t.admitted_point_tile_rows + t.point_order_pages +
                   kLaunchesPerRead * later);
        passes.multi_launch +=
            t.continuation_launches >= 4 * t.point_order_pages;
    }
    // The order declines only one budget step below a run whose pages took
    // no more than a floor page, and over less than a floor page and the
    // lanes the smaller budgets shed.
    if (passes.declined) {
        const auto above =
            std::find_if(runs.begin(), runs.end(), [&](const BudgetRun& run) {
                return run.budget == highest_decline + step;
            });
        EXPECT(above != runs.end() && !above->telemetry.point_order_declines);
        const auto pages = above->telemetry.point_order_pages;
        EXPECT(pages > 1 &&
               page_bytes((count - 1) / pages + 1) <= page_bytes(floor_rows));
        EXPECT(highest_decline - lowest_decline <
               page_bytes(floor_rows) + granules(decline_lanes, granularity));
    }
    std::cout << "  " << runs.size() << " budgets: " << passes.kept
              << " kept their extras (" << passes.multi_launch
              << " over several launches per page), " << passes.overflowed
              << " overflowed, " << passes.floor << " floor, "
              << passes.declined << " declined\n";
    return passes;
}

// Points on opposite sides of stacked rectangles share a group box
// that overlaps every rectangle although neither Point matches.
Scene page_scene(uint64_t point_count, uint64_t seed, bool dense,
                 std::initializer_list<uint64_t> matching,
                 uint64_t stacked = 0) {
    Scene scene(point_count, seed, stacked);
    uint64_t need = 0;
    const auto inside = [&](uint64_t row) {
        scene.point_states[row] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
        scene.point_xy[4 * row] = scene.point_xy[4 * row + 1] = 2.5;
    };
    const auto extras = [&](uint64_t row) {
        const auto matches = scene.oracle(row, CUGEO_GEOMETRY_CUDA_INTERSECTS).size();
        return matches ? matches - 1 : 0;
    };
    for (uint64_t row = 0; row < point_count; ++row)
        if (!dense || row % 8) scene.point_xy[4 * row] += 1000.;
        else need += extras(row);
    for (const auto row : matching) inside(row);
    // NULL and EMPTY Points sort last, after the corner the copies sit in,
    // and would split the pairs: here they are far Points.
    for (uint64_t row = 0; stacked && row < point_count; ++row)
        if (scene.point_states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            scene.point_states[row] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
            scene.point_xy[4 * row] = 1000;
            scene.point_xy[4 * row + 1] = 0;
        }
    for (uint64_t row = 7; stacked && row + 1 < point_count; row += 1 << 15) {
        scene.point_states[row] = scene.point_states[row + 1] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
        scene.point_xy[4 * row] = scene.point_xy[4 * row + 5] = 19.5;
        scene.point_xy[4 * row + 1] = scene.point_xy[4 * row + 4] = 20.5;
    }
    for (uint64_t row = 3; dense && need <= point_count / 4; row += 8) {
        inside(row);
        need += extras(row);
    }
    return scene;
}

// A budgeted context of `point_tile` lanes and the smallest work quantum,
// so pages take several launches each.
context page_context(BudgetLimit& limit, uint64_t point_tile) {
    auto value = options(point_tile, 1);
    value.owned_device_limit = budget_limit;
    value.owned_device_limit_state = &limit;
    return create_context(value);
}

// Whole-granule charging makes sub-granule budget differences immaterial.
std::vector<PagePasses>
page_sweeps(uint64_t point_tile, Scene& scene,
            std::initializer_list<std::pair<uint64_t, uint64_t>> domains,
            uint64_t step) {
    BudgetLimit limit;
    const auto owner = page_context(limit, point_tile);
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto identity = info(owner, points).identity;
    std::vector<PagePasses> passes;
    for (const auto& [first, count] : domains) {
        const auto step_of = [&](uint64_t granule) {
            return step ? step : std::max(granule, 2 * count);
        };
        const auto by = step_of(limit.granule);
        passes.push_back(page_passes(
            classification_sweep(limit, owner, scene, points, prepared,
                                 identity, first, count, by),
            count, by, limit.granule));
        // The granule seen before the sweep is a multiple of the one its
        // allocations refine it to: a step from the coarser one would skip
        // granule counts.
        EXPECT(by == step_of(limit.granule));
    }
    return passes;
}

// For sub-granule layouts, only a gap beside live lane storage separates
// them. Search lane counts around that gap; independent granules need no search.
PagePasses floor_sweep(Scene& scene, uint64_t first, uint64_t count,
                       uint64_t step, uint64_t granule, double lane_bytes,
                       uint64_t floor_bytes, uint64_t above_bytes) {
    EXPECT(floor_bytes < above_bytes &&
           parted(floor_bytes, above_bytes, granule));
    const auto lanes = [&](uint64_t room) {
        return std::max<uint64_t>(4096,
                                  uint64_t(double(granule - room) / lane_bytes));
    };
    uint64_t lower = 4096, upper = 4096, tile = 4096;
    if (above_bytes < granule) {
        upper = lanes(floor_bytes);
        tile = std::min(upper, lanes(above_bytes) + 1);
        EXPECT(upper < count);
    }
    while (lower <= upper) {
        std::cout << "  [" << first << ", +" << count << "): pages of "
                  << above_floor(count) << " rows (" << above_bytes
                  << " B) above the floor, " << tile << " lanes\n";
        auto passes = page_sweeps(tile, scene, {{first, count}}, step)[0];
        EXPECT(passes.kept && !passes.overflowed);
        if (passes.floor) {
            std::cout << "  floor pages at " << passes.floor_lanes
                      << " admitted lanes\n";
            return passes;
        }
        if (passes.declined)
            upper = tile - 1;
        else
            lower = tile + 1;
        tile = lower + (upper - lower) / 2;
    }
    throw std::runtime_error("no lane request reached the floor pages");
}

// The context's allocation granule, lane state bytes per lane and admitted
// lanes, from one unbudgeted classification of `scene`.
std::tuple<uint64_t, double, uint64_t> page_footprint(Scene& scene) {
    BudgetLimit limit;
    const auto owner = page_context(limit, 4096);
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto t =
        classify(owner, points, prepared,
                 spatial_request(prepared, CUGEO_GEOMETRY_CUDA_INTERSECTS, 0,
                                 scene.point_states.size()),
                 info(owner, points).identity)
            .telemetry;
    return {limit.granule,
            double(t.adaptive_state_logical_bytes) /
                double(t.admitted_point_tile_rows),
            t.admitted_point_tile_rows};
}

void paged_point_order(uint64_t point_count, uint64_t seed) {
    constexpr uint64_t step = 128 << 10;
    auto probes = page_scene(point_count, seed, false,
                             {0, point_count - 1}, 3000);
    // Initial lane requests from the observed granule and lane footprint.
    // Floor coverage is calibrated with the complete live workspace below.
    const auto [granule, lane_bytes, lanes] = page_footprint(probes);
    const auto tile = [&](uint64_t room, double per_lane) {
        return std::max<uint64_t>(
            4096, granule > room ? uint64_t(double(granule - room) /
                                            per_lane)
                                 : 0);
    };
    const auto floor_page = sort_bytes(1 << 15);
    const auto decline_tile = tile(floor_page * 3 / 4, lane_bytes);
    auto sizing_scene = page_scene(1 << 16, seed, false, {0});
    SortStorageBytes sort_storage(sizing_scene);
    const auto floor_bytes = sort_storage(1 << 15);
    // Sparse matches keep extras below sort storage, isolating ordering admission.
    const auto most_lanes =
        granule > floor_bytes
            ? uint64_t(double(granule - floor_bytes) / lane_bytes) + 8
            : 0;
    const auto count = widest(std::max(point_count * 4 / 5, most_lanes));
    // Leave a partial final page and a physical-charge gap above the floor.
    std::vector<uint64_t> multiples;
    for (uint64_t m = 3; m < 4096; m += 2) {
        uint64_t multiple = m << 15;
        while (multiple < std::max<uint64_t>(12 << 15, most_lanes))
            multiple *= 2;
        multiples.push_back(multiple);
    }
    std::sort(multiples.begin(), multiples.end());
    uint64_t divided = 0;
    for (const auto multiple : multiples) {
        // Sort storage takes its words and at most 256 KiB more: a multiple
        // whose storage is a granule or more even at that bound is not parted.
        const auto above = above_floor(multiple), words = 16 * (above + 1);
        if (above < 3 << 14 ||
            (words >= granule &&
             !parted(floor_bytes, words + (256 << 10), granule)))
            continue;
        if (parted(floor_bytes, sort_storage(above), granule)) {
            divided = multiple;
            break;
        }
    }
    EXPECT(divided);
    const auto rows = widest(
        std::max({point_count, decline_tile, count + 8, divided + 8}));
    const uint64_t first = (rows - count) / 2,
                   divided_first = rows - divided - 7;
    auto sparse = page_scene(
        rows, seed, false,
        {0, 1, rows - 2, rows - 1, first, first + 1, first + count - 2,
         first + count - 1, divided_first, divided_first + 1,
         divided_first + divided - 2, divided_first + divided - 1});
    std::cout << "paged_point_order floor pages (granule " << granule
              << ", floor page " << floor_bytes << " B):\n";
    for (const auto& [domain_first, domain_count] :
         {std::pair<uint64_t, uint64_t>{0, rows}, {first, count},
          {divided_first, divided}}) {
        const auto passes = floor_sweep(
            sparse, domain_first, domain_count, step, granule, lane_bytes,
            floor_bytes, sort_storage(above_floor(domain_count)));
        EXPECT(passes.kept && !passes.overflowed && passes.floor);
    }
    std::cout << "paged_point_order declines:\n";
    auto passes = page_sweeps(decline_tile, sparse, {{0, rows}}, step)[0];
    EXPECT(passes.kept && !passes.overflowed && passes.declined);
    // Stacked copies make every page take several launches, also where one
    // warp of lanes is admitted.
    std::cout << "paged_point_order one warp:\n";
    passes = page_sweeps(32, probes, {{0, point_count}}, step)[0];
    EXPECT(passes.kept && passes.multi_launch && !passes.overflowed);
    // Mix pages that complete at their first read with one that continues
    // the doubling ramp.
    uint64_t exact = uint64_t(1) << 16;
    while (exact < std::max<uint64_t>(lanes, granule / 32 + 1)) exact *= 2;
    std::cout << "paged_point_order exact pages (" << exact << " lanes):\n";
    auto exact_scene =
        page_scene(4 * exact - 6, seed, false, {0, 4 * exact - 7});
    passes =
        page_sweeps(exact, exact_scene, {{0, 4 * exact - 6}}, step)[0];
    uint64_t exact_runs = 0, most_launches = 0, most_reads = 0;
    for (const auto& t : passes.kept_runs) {
        if (t.point_order_pages != 4) continue;
        ++exact_runs;
        // Beside the page passes' reads, the final read of the multi-match
        // Points at both ends.
        const auto reads = t.progress_scalar_reads - 1;
        EXPECT(t.admitted_point_tile_rows == exact &&
               t.continuation_launches <=
                   page_launch_bound(4, reads, t.maximum_continuation_rounds,
                                     (exact - 1) / t.admitted_point_tile_rows +
                                         1));
        most_launches = std::max(most_launches, t.continuation_launches);
        most_reads = std::max(most_reads, reads);
    }
    std::cout << "  " << exact_runs << " runs of four pages, up to "
              << most_launches << " launches and " << most_reads
              << " reads\n";
    EXPECT(exact_runs);
    // Dense matches make extras, rather than Point ordering, bind the budget.
    std::cout << "paged_point_order overflow:\n";
    const auto dense = std::max(
        {point_count, decline_tile,
         (std::max(4 * granule, sort_bytes(0)) - sort_bytes(0)) / 16});
    auto scene = page_scene(dense, seed, true, {0, 1, dense - 1});
    passes = page_sweeps(4096, scene, {{0, dense}}, step)[0];
    EXPECT(passes.kept && passes.overflowed);

    // At coarse granules, reach paged ordering through a live-page gap;
    // leave less than a floor page to force the unordered fallback.
    const auto reduction = [&](uint64_t requested) {
        BudgetLimit limit;
        const auto owner = page_context(limit, requested);
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto identity = info(owner, points).identity;
        std::vector<uint64_t> per_region(scene.rects.size());
        for (uint64_t point = 0; point < dense; ++point)
            for (const auto row : scene.oracle(point, CUGEO_GEOMETRY_CUDA_INTERSECTS))
                ++per_region[row];
        const auto spatial =
            spatial_request(prepared, CUGEO_GEOMETRY_CUDA_INTERSECTS, 0, dense);
        const auto sweep = budget_sweep(
            limit, dense,
            [&] {
                cugeo_geometry_cuda_point_region_reduction_telemetry t{};
                EXPECT(reduced_counts(owner, points, prepared, spatial,
                                      identity, scene.rects.size(),
                                      &t) == per_region);
                return t;
            },
            sort_bytes(dense) + 2 * granule, std::max(step, granule / 16));
        const auto reduced = order_counts(sweep.second);
        std::cout << "  reduction (" << requested << " lanes) " << reduced.first
                  << " paged / " << reduced.second << " unordered\n";
        return std::make_pair(sweep.first, reduced);
    };
    const auto [reference, paged] = reduction(4096);
    EXPECT(paged.first);
    // The reduction's lanes hold other state than classification's: the
    // unordered lanes come from the reference run's bytes per lane.
    EXPECT(reduction(tile(floor_page * 3 / 4,
                          double(reference.adaptive_state_logical_bytes) /
                              double(reference.admitted_point_tile_rows)))
               .second.second);
}

// A granule-sized order leaves room to reject overestimated extras
// independently of the neighboring lane-storage alignment.
void page_passes_small(uint64_t point_count, uint64_t seed) {
    auto scene = page_scene(point_count, seed, true, {0, point_count - 1});
    const auto passes =
        page_sweeps(4096, scene, {{0, point_count}}, 0).front();
    EXPECT(passes.kept && passes.overflowed);
}

void paged_extras(uint64_t point_count, uint64_t seed) {
    BudgetLimit limit;
    auto context_options = options(4096, 8192);
    context_options.owned_device_limit = budget_limit;
    context_options.owned_device_limit_state = &limit;
    auto owner = create_context(context_options);
    Scene scene(point_count, seed);
    // Inside the nested and duplicated rectangles: five or more matches.
    for (uint64_t row = 0; row < point_count; ++row) {
        scene.point_xy[4 * row] = 2.5 + 0.5 * double(row % 5);
        scene.point_xy[4 * row + 1] = 2.5 + 0.5 * double(row / 5 % 5);
    }
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto identity = info(owner, points).identity;
    const auto spatial =
        spatial_request(prepared, CUGEO_GEOMETRY_CUDA_INTERSECTS, 0, point_count);

    limit.base = limit.peak = limit.owned;
    limit.budget = UINT64_MAX / 2;
    limit.armed = true;
    const auto reference = classify(owner, points, prepared, spatial, identity);
    limit.armed = false;
    const auto needed = limit.peak - limit.base;
    EXPECT(verify(scene, reference, CUGEO_GEOMETRY_CUDA_INTERSECTS) > point_count / 4);
    EXPECT(reference.multi_regions.size() -
               reference.multi_points.size() > 3 * point_count);
    uint64_t paged = 0, declined = 0, most_pages = 0;
    // Budgets fall: once one declines, every lower one must too.
    bool refused = false;
    constexpr uint64_t steps = 64;
    for (uint64_t step = 1; step < steps; ++step) {
        limit.base = limit.peak = limit.owned;
        // The limit sees residency before each allocation, so `needed`
        // omits the last one: sweep from twice it.
        limit.budget = 2 * needed - needed / (steps / 2) * step;
        limit.armed = true;
        Classified got;
        try {
            got = classify(owner, points, prepared, spatial, identity);
        } catch (const error& failure) {
            limit.armed = false;
            EXPECT(failure.status() == CUGEO_GEOMETRY_CUDA_CAPACITY);
            refused = true;
            ++declined;
            continue;
        }
        limit.armed = false;
        EXPECT(!refused);
        EXPECT(limit.peak - limit.base <= limit.budget);
        verify(scene, got, CUGEO_GEOMETRY_CUDA_INTERSECTS);
        EXPECT(got.counts == reference.counts &&
               got.multi_points == reference.multi_points &&
               got.multi_offsets == reference.multi_offsets);
        EXPECT(got.telemetry.exact_match_pairs ==
               reference.telemetry.exact_match_pairs);
        if (got.telemetry.point_tiles > 2) {
            ++paged;
            most_pages = std::max(most_pages, got.telemetry.point_tiles - 1);
        }
    }
    std::cout << "paged_extras: " << paged << " paged (up to " << most_pages
              << " pages), " << declined << " declined of " << steps - 1
              << " budgets\n";
    EXPECT(paged > 0 && most_pages > 2);
}

// Skewed extras: a few Points inside `stacked` identical regions need more
// extras each than whole pages hold, between runs of ordinary Points with
// 0-5 matches; also over an offset range whose first Point is not 0.
void paged_extras_skewed(uint64_t point_count, uint64_t stacked,
                         uint64_t seed) {
    BudgetLimit limit;
    auto context_options = options(4096, 8192);
    context_options.owned_device_limit = budget_limit;
    context_options.owned_device_limit_state = &limit;
    auto owner = create_context(context_options);
    Scene scene(point_count, seed, stacked);
    const uint64_t heavy[] = {3, 4, point_count / 3 + 1, point_count / 2,
                              point_count / 2 + 7, point_count - 1};
    for (const auto row : heavy) {
        scene.point_states[row] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
        scene.point_xy[4 * row] = 20.5;
        scene.point_xy[4 * row + 1] = 20.5;
    }
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto identity = info(owner, points).identity;
    const uint64_t ranges[2][2] = {{0, point_count},
                                   {point_count / 3, point_count / 2}};
    for (const auto& range : ranges) {
        const auto spatial =
            spatial_request(prepared, CUGEO_GEOMETRY_CUDA_INTERSECTS, range[0], range[1]);
        limit.base = limit.peak = limit.owned;
        limit.budget = UINT64_MAX / 2;
        limit.armed = true;
        const auto reference =
            classify(owner, points, prepared, spatial, identity);
        limit.armed = false;
        const auto needed = limit.peak - limit.base;
        verify(scene, reference, CUGEO_GEOMETRY_CUDA_INTERSECTS);
        uint64_t paged = 0, declined = 0, most_pages = 0;
        // Budgets fall: once one declines, every lower one must too.
        bool refused = false;
        constexpr uint64_t steps = 32;
        for (uint64_t step = 1; step < steps; ++step) {
            limit.base = limit.peak = limit.owned;
            limit.budget = 2 * needed - needed / (steps / 2) * step;
            limit.armed = true;
            Classified got;
            try {
                got = classify(owner, points, prepared, spatial, identity);
            } catch (const error& failure) {
                limit.armed = false;
                EXPECT(failure.status() == CUGEO_GEOMETRY_CUDA_CAPACITY);
                refused = true;
                ++declined;
                continue;
            }
            limit.armed = false;
            EXPECT(!refused);
            EXPECT(limit.peak - limit.base <= limit.budget);
            verify(scene, got, CUGEO_GEOMETRY_CUDA_INTERSECTS);
            EXPECT(got.counts == reference.counts &&
                   got.multi_points == reference.multi_points &&
                   got.multi_offsets == reference.multi_offsets);
            if (got.telemetry.point_tiles > 2) {
                ++paged;
                most_pages =
                    std::max(most_pages, got.telemetry.point_tiles - 1);
            }
        }
        std::cout << "paged_extras_skewed [" << range[0] << ", +" << range[1]
                  << "): " << paged << " paged (up to " << most_pages
                  << " pages), " << declined << " declined of " << steps - 1
                  << " budgets\n";
        EXPECT(paged > 0);
    }
}

// The oracle's matches of Points [first, first + count) per Region row.
std::vector<uint64_t> region_counts(const Scene& scene, uint64_t first,
                                    uint64_t count, uint32_t operation) {
    std::vector<uint64_t> per_region(scene.rects.size());
    for (auto point = first; point < first + count; ++point)
        for (const auto row : scene.oracle(point, operation)) ++per_region[row];
    return per_region;
}

void present_prefix(uint64_t point_count, uint64_t seed) {
    Scene scene(point_count, seed, 0, Corner::runs);
    const uint64_t domains[][2] = {
        {0, point_count},       {61 * 3 + 1, 1},  {61 * 5, 7},
        {61 * 7 + 1, 8},        {61 * 11 - 13, 32}, {61 * 13 - 27, 33},
        {point_count / 3, point_count / 2}};
    for (const uint64_t work : {1u, 8192u}) {
        auto owner = create_context(options(4096, work));
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto identity = info(owner, points).identity;
        for (const uint32_t operation :
             {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_COVERED_BY}) {
            for (const auto& domain : domains) {
                const auto spatial = spatial_request(prepared, operation,
                                                     domain[0], domain[1]);
                const auto got =
                    classify(owner, points, prepared, spatial, identity);
                verify(scene, got, operation);
                verify_totals(scene, got);
                EXPECT(reduced_counts(owner, points, prepared, spatial,
                                      identity, scene.rects.size()) ==
                       region_counts(scene, domain[0], domain[1], operation));
                if (operation != CUGEO_GEOMETRY_CUDA_COVERED_BY)
                    EXPECT(classified_pairs(got) ==
                           cursor_pairs(owner, points, prepared, spatial));
                report("present_prefix", operation, domain[0], domain[1],
                       work, got);
            }
        }
    }
}

// Outnumber resident warps to park current and next groups; include a
// present-prefix boundary inside a Morton leaf.
void present_prefix_wide(uint64_t resident, uint64_t seed) {
    const std::pair<Corner, uint64_t> scenes[] = {
        {Corner::runs, 2 * resident + 1234}, {Corner::cluster, resident}};
    for (const auto& [corner, point_count] : scenes) {
        Scene scene(point_count, seed, 0, corner);
        auto owner = create_context(options(4096, 1));
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto identity = info(owner, points).identity;
        const uint64_t domains[][2] = {{0, point_count},
                                       {1009, point_count - 1009 - 37}};
        for (const uint32_t operation : {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_INTERSECTS})
            for (const auto& domain : domains) {
                const auto spatial = spatial_request(prepared, operation,
                                                     domain[0], domain[1]);
                const auto got =
                    classify(owner, points, prepared, spatial, identity);
                EXPECT(verify(scene, got, operation) > 0);
                verify_totals(scene, got);
                EXPECT(got.telemetry.admitted_point_tile_rows < domain[1]);
                EXPECT(reduced_counts(owner, points, prepared, spatial,
                                      identity, scene.rects.size()) ==
                       region_counts(scene, domain[0], domain[1], operation));
                report(corner == Corner::runs ? "present_prefix_wide runs"
                                              : "present_prefix_wide cluster",
                       operation, domain[0], domain[1], 1, got);
            }
    }
}

void present_prefix_pages(uint64_t point_count, uint64_t seed) {
    Scene scene(point_count, seed, 0, Corner::runs);
    const auto footprint = page_footprint(scene);
    const auto granule = std::get<0>(footprint);
    const auto floor_page = sort_bytes(1 << 15);
    uint64_t page_passes = 0;
    {
        BudgetLimit limit;
        const auto owner = page_context(limit, 4096);
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto identity = info(owner, points).identity;
        const auto spatial =
            spatial_request(prepared, CUGEO_GEOMETRY_CUDA_INTERSECTS, 0, point_count);
        Classified reference;
        bool have_reference = false;
        const auto sweep = budget_sweep(
            limit, point_count,
            [&] {
                auto got =
                    classify(owner, points, prepared, spatial, identity);
                verify_totals(scene, got);
                if (!have_reference) {
                    EXPECT(verify(scene, got, CUGEO_GEOMETRY_CUDA_INTERSECTS) > 0);
                    reference = got;
                    have_reference = true;
                }
                EXPECT(got.counts == reference.counts &&
                       got.multi_points == reference.multi_points &&
                       got.multi_offsets == reference.multi_offsets);
                EXPECT(classified_pairs(got) == classified_pairs(reference));
                return got.telemetry;
            },
            UINT64_MAX, 512 << 10);
        for (const auto& run : sweep.second)
            page_passes += run.telemetry.point_order_pages > 1 &&
                           run.telemetry.point_tiles >=
                               run.telemetry.point_order_pages;
    }
    const auto per_region =
        region_counts(scene, 0, point_count, CUGEO_GEOMETRY_CUDA_INTERSECTS);
    const auto reduction = [&](uint64_t tile) {
        BudgetLimit limit;
        const auto owner = page_context(limit, tile);
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto identity = info(owner, points).identity;
        const auto spatial =
            spatial_request(prepared, CUGEO_GEOMETRY_CUDA_INTERSECTS, 0, point_count);
        return budget_sweep(
            limit, point_count,
            [&] {
                cugeo_geometry_cuda_point_region_reduction_telemetry t{};
                EXPECT(reduced_counts(owner, points, prepared, spatial,
                                      identity, scene.rects.size(),
                                      &t) == per_region);
                return t;
            },
            sort_bytes(point_count) + 2 * granule,
            std::max<uint64_t>(128 << 10, granule / 16));
    };
    const auto wide = reduction(4096);
    const auto paged = order_counts(wide.second);
    const auto lane_bytes =
        double(wide.first.adaptive_state_logical_bytes) /
        double(wide.first.admitted_point_tile_rows);
    const auto decline_tile = std::max<uint64_t>(
        4096, granule > floor_page * 3 / 4
                  ? uint64_t(double(granule - floor_page * 3 / 4) / lane_bytes)
                  : 0);
    const auto unordered = order_counts(reduction(decline_tile).second);
    std::cout << "present_prefix_pages: " << page_passes
              << " classification page passes, " << paged.first
              << " reduction row-page layouts, " << unordered.second
              << " unordered reductions\n";
    EXPECT(page_passes && paged.first && unordered.second);
}

// Counts the bytes a context's device allocator holds.
struct CountingAllocator {
    int64_t outstanding = 0;
    static cugeo_geometry_cuda_status allocate(void* state, uint64_t bytes, uint64_t,
                                 CUstream_st* stream, void** out) {
        if (cudaMallocAsync(out, bytes, stream) != cudaSuccess)
            return CUGEO_GEOMETRY_CUDA_CAPACITY;
        static_cast<CountingAllocator*>(state)->outstanding += int64_t(bytes);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    static void deallocate(void* state, void* pointer, uint64_t bytes,
                           uint64_t, CUstream_st* stream) {
        cudaFreeAsync(pointer, stream);
        static_cast<CountingAllocator*>(state)->outstanding -= int64_t(bytes);
    }
};

// contracts/allocation-accounting.md: the final slice releases its physical page.
void allocation_lifetime(uint64_t resident, uint64_t seed) {
    const auto point_count = 2 * resident + 1234;
    Scene scene(point_count, seed, 0, Corner::runs);
    CountingAllocator counting;
    auto callbacks = descriptor<cugeo_geometry_cuda_device_allocator>();
    callbacks.user_data = &counting;
    callbacks.allocate = CountingAllocator::allocate;
    callbacks.deallocate = CountingAllocator::deallocate;
    auto value = options(4096, 1);
    value.device_allocator = &callbacks;
    auto owner = create_context(value);
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto identity = info(owner, points).identity;
    const auto owned = [&] {
        auto memory = descriptor<cugeo_geometry_cuda_memory_info>();
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_context_get_memory_info(owner.get(), &memory, &d), d);
        return memory.owned_device_bytes;
    };
    for (const uint32_t operation : {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_INTERSECTS}) {
        auto request =
            descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
        request.spatial =
            spatial_request(prepared, operation, 0, point_count);
        request.expected_point_identity = identity;
        const auto owned_before = owned();
        const auto held_before = counting.outstanding;
        auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_classify_prepared_point_regions_device(
                  owner.get(), points.get(), prepared.get(), &request, &raw,
                  &telemetry, &stats, &d),
              d);
        {
            result live(raw);
            auto pinned = descriptor<cugeo_geometry_cuda_result_info>();
            check(cugeo_geometry_cuda_result_get_info(live.get(), &pinned, &d), d);
            const auto owned_live = owned();
            const auto held_live = counting.outstanding;
            std::cout << "allocation_lifetime op " << operation
                      << ": owned " << owned_before << " -> " << owned_live
                      << ", held " << held_before << " -> " << held_live
                      << ", result pins " << pinned.owned_device_bytes
                      << ", workspace peak "
                      << telemetry.logical_workspace_peak_bytes << '\n';
            EXPECT(pinned.owned_device_bytes > 0);
            EXPECT(owned_live >= owned_before &&
                   owned_live - owned_before <= pinned.owned_device_bytes);
            EXPECT(held_live >= held_before &&
                   uint64_t(held_live - held_before) <=
                       pinned.owned_device_bytes);
        }
        EXPECT(owned() == owned_before);
        EXPECT(counting.outstanding == held_before);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int device = 0, multiprocessors = 0, threads = 0;
        CUDA(cudaGetDevice(&device));
        CUDA(cudaDeviceGetAttribute(&multiprocessors,
                                    cudaDevAttrMultiProcessorCount, device));
        CUDA(cudaDeviceGetAttribute(
            &threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
        const auto resident = uint64_t(multiprocessors) * uint64_t(threads);
        // Optional case names run only those cases (sanitizer gates use the
        // small ones); an unknown name fails (tests/sdk/case_selection.hpp).
        const cugeo::geometry::cuda::test::Case cases[] = {
            // Tiny tiles and work quanta: many launches, claims and
            // continuations.
            {"small_tiles", [] { run(3000, 3, 7, 11, true, false); }},
            {"wide_tiles", [] { run(3000, 4096, 128, 12, true, false); }},
            // More Points than resident lanes: lanes are reused
            // through claims across launches and the result must be exact.
            {"lanes_below_points",
             [&] { run(resident * 2 + 1234, 4096, 128, 13, false, true); }},
            {"y_directory", [] { y_directory(); }},
            // Warp groups against the single-Point path on complex
            // Polygons, with more Points than resident lanes and two work
            // quanta.
            {"polygon_differential",
             [&] {
                 polygon_differential(resident * 2 + 777, 7, 21);
                 polygon_differential(resident + 4321, 1, 22);
             }},
            {"polygon_differential_small",
             [] { polygon_differential(20000, 1, 23, false); }},
            // The launches per progress read double from one.
            {"checkpoint_ramp", [] { checkpoint_ramp(24); }},
            // Small selections: one warp per Point and partial groups
            // against the sequential CPU oracle.
            {"small_selection",
             [&] {
                 small_selection_polygons(49, 0);
                 small_selection_polygons(50, 65);
                 small_selection_polygons(51, 3000);
                 // Groups outnumber the warps: leaf capacity above one.
                 small_selection_polygons(
                     52, std::max<uint64_t>(resident / 32, 1) * 3 + 17);
             }},
            // 2^19 - 4 rows: the page halving from half the domain passes a
            // two-granule page (131,072 rows) before the one-granule ones.
            {"paged_point_order",
             [] { paged_point_order((uint64_t(1) << 19) - 4, 71); }},
            // 2^18 - 4 rows: the whole order's layout takes about a 2 MiB
            // granule.
            {"page_passes_small",
             [] { page_passes_small((uint64_t(1) << 18) - 4, 83); }},
            {"paged_extras", [] { paged_extras(uint64_t(1) << 16, 73); }},
            {"paged_extras_skewed",
             [] { paged_extras_skewed(uint64_t(1) << 16, 3000, 79); }},
            {"small_selection_capacities",
             [&] { small_selection_capacities(resident, 61); }},
            // NULL, EMPTY and root-corner Points through the present
            // prefix, the next-group claim and the row-page and unordered
            // passes, and the allocations that outlive the call.
            {"present_prefix", [] { present_prefix(3000, 91); }},
            {"present_prefix_wide",
             [&] { present_prefix_wide(resident, 92); }},
            {"present_prefix_pages",
             [] { present_prefix_pages((uint64_t(1) << 18) - 4, 93); }},
            {"allocation_lifetime",
             [&] { allocation_lifetime(resident, 94); }},
        };
        // The small polygon differential runs only when named.
        std::vector<char*> args(argv, argv + argc);
        if (argc < 2)
            for (const auto& entry : cases)
                if (std::string(entry.first) != "polygon_differential_small")
                    args.push_back(const_cast<char*>(entry.first));
        cugeo::geometry::cuda::test::run_selected_cases(static_cast<int>(args.size()),
                                              args.data(), cases);
        std::cout << "point-region classification: ok\n";
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "point-region classification: " << failure.what() << '\n';
        return 1;
    }
}
