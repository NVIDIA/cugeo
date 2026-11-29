// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the exhaustive oracle test of the prepared DWithin pair cursor and
// dense reduction under Morton-ordered Point claims
// (fragments/proximity_query.cu, device/point_region_reduction.cu) and the
// division-free window quantization of the proximity Morton overlay
// (geometry/proximity_morton.cuh, fragments/proximity_traversal.cuh).
// Does not own: size-class enumeration against large mixed-size regions
// (proximity_size_classes.cpp) or coverage certificates
// (proximity_coverage_certificates.cpp).
//
// Adversarial scene: a lattice of touching squares (shared edges and
// vertices, so every lattice Point ties several rows at distance zero),
// holes, duplicate rows, zero-area and spike rings, rows of many size
// classes, a MultiPolygon with far parts, and NULL and EMPTY rows. Points sit
// on vertices, edge midpoints, hole centers, far outside, on exact radius
// offsets, repeated, at the prepared root's top-right corner, and NULL or
// EMPTY. Every radius (zero, tiny, lattice
// multiples, a radius that takes the BVH) and every radius status (negative,
// -inf, NaN, +inf) is compared with the unindexed pairs evaluator: bags for
// the cursor in both operand orders (small pages; configured work 1, which
// runs 64 units per launch, and 8,192 units) and per-region counts for the
// reduction, including a domain with more Points than resident lanes. Every
// Point window that starts past the first Point is checked for both the
// cursor and the reduction.
//
// Boundary scenes: square rows with Points at exactly half-width + radius
// from each center on both axes, one ulp inside and outside, on the box
// edges and on the corner diagonals, so window corners land on row centers;
// float-exact, negative, tiny-radius, large, non-float-representable and
// geographic coordinate regimes and a radius far beyond the extent, with
// mixed size classes.
#include "cugeo/geometry/cuda/api.hpp"
#include "row_ordinal_index.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "case_selection.hpp"
#include "cugeo_geometry_cuda_test_support/pair_digest.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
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
constexpr double kInf = std::numeric_limits<double>::infinity();
using Pairs = std::vector<std::pair<uint64_t, uint64_t>>;

cugeo_geometry_cuda_context_options options(uint64_t work, uint64_t tile = 7) {
    auto value = descriptor<cugeo_geometry_cuda_context_options>();
    value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    value.owned_device_bytes = 2ull << 30;

    value.host_output_bytes = 256ull << 20;
    value.output_rows = 1ull << 24;
    value.point_tile = tile;
    value.work_per_launch = work;
    return value;
}

struct Scene {
    std::vector<double> point_xy, region_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    std::vector<uint8_t> region_states, region_dimensions, region_families;
    std::vector<uint64_t> row_parts{}, part_rings{0}, ring_coordinates{0};
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    uint64_t rows = 0;

    void vertex(double x, double y) {
        region_xy.insert(region_xy.end(), {x, y, kNaN, kNaN});
    }
    void ring(std::initializer_list<std::pair<double, double>> xy) {
        for (const auto& [x, y] : xy) vertex(x, y);
        vertex(xy.begin()->first, xy.begin()->second);
        ring_coordinates.push_back(region_xy.size() / 4);
    }
    void close_part() { part_rings.push_back(ring_coordinates.size() - 1); }
    void begin_row(uint8_t state, uint8_t family) {
        row_parts.push_back(part_rings.size() - 1);
        region_states.push_back(state);
        region_families.push_back(family);
        ++rows;
    }
    void square(double x, double y, double side, bool hole) {
        begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        ring({{x, y}, {x + side, y}, {x + side, y + side}, {x, y + side}});
        if (hole) {
            const double a = x + side / 4, b = x + 3 * side / 4;
            const double c = y + side / 4, d = y + 3 * side / 4;
            ring({{a, c}, {a, d}, {b, d}, {b, c}});
        }
        close_part();
    }
    void point(double x, double y, uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        point_xy.insert(point_xy.end(), {x, y, kNaN, kNaN});
        point_states.push_back(state);
        point_dimensions.push_back(0);
    }

    void box(double x0, double y0, double x1, double y1) {
        begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        ring({{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}});
        close_part();
    }
    void finish_rows() {
        row_parts.push_back(part_rings.size() - 1);
        region_dimensions.assign(rows, 0);
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    struct Lattice {
        uint64_t extra_points, seed;
    };
    // n x n boxes of half-width h (8h on every seventh when mixed) at pitch
    // `pitch` from (origin, origin), with Points at h + r from each center.
    struct Boundary {
        double origin, pitch, h;
        int n;
        double r;
        bool mixed;
        uint64_t seed;
    };

    explicit Scene(const Boundary& b) {
        std::mt19937_64 random(b.seed);
        for (int j = 0; j < b.n; ++j)
            for (int i = 0; i < b.n; ++i) {
                const double cx = b.origin + b.pitch * i;
                const double cy = b.origin + b.pitch * j;
                const double h = b.mixed && (i + j) % 7 == 0 ? b.h * 8 : b.h;
                box(cx - h, cy - h, cx + h, cy + h);
                const double d = h + b.r, e = b.r / std::sqrt(2.0);
                for (const double s : {-1.0, 1.0}) {
                    const double x = cx + s * d, y = cy + s * d;
                    point(x, cy);
                    point(std::nextafter(x, cx), cy);
                    point(std::nextafter(x, x + s), cy);
                    point(x, cy + h);
                    point(x, cy - h);
                    point(cx, y);
                    point(cx, std::nextafter(y, cy));
                    point(cx, std::nextafter(y, y + s));
                    point(cx + h, y);
                    point(cx - h, y);
                    point(cx + s * (h + e), cy + s * (h + e));
                    point(cx + s * (h + e), cy - s * (h + e));
                }
            }
        std::uniform_real_distribution<double> u(
            b.origin - 3 * b.pitch, b.origin + b.pitch * (b.n + 2));
        for (int k = 0; k < (b.n < 16 ? 500 : 4000); ++k)
            point(u(random), u(random));
        finish_rows();
        describe(b.seed);
    }

    explicit Scene(const Lattice& l) {
        const auto extra_points = l.extra_points;
        const auto seed = l.seed;
        std::mt19937_64 random(seed);
        // 20 x 20 unit lattice at 1/4 spacing offsets: touching squares.
        for (int i = 0; i < 400; ++i)
            square(double(i % 20), double(i / 20), 1.0, i % 5 == 2);
        // Exact duplicates (ties on every Point) and nested copies.
        for (int i = 0; i < 40; ++i)
            square(double((7 * i) % 20), double((3 * i) % 20), 1.0, false);
        // Tiny rows of the smallest classes, on lattice vertices.
        for (int i = 0; i < 120; ++i)
            square(double(i % 12) * 1.5 + 0.5, double(i / 12) * 1.5 + 0.5,
                   1.0 / 1024, false);
        // Zero-area and spike rings.
        begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        ring({{3, 3}, {4, 3}, {5, 3}});
        close_part();
        begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        ring({{8, 8}, {9, 8}, {9, 9}, {8.5, 12}, {8.5, 9}, {8, 9}});
        close_part();
        // Large rows of the widest classes, one with a hole.
        square(-2, -2, 24, true);
        square(5, 5, 10, false);
        // A MultiPolygon with far parts.
        begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 6);
        ring({{-6, -6}, {-5, -6}, {-5, -5}, {-6, -5}});
        close_part();
        ring({{25, 25}, {26, 25}, {26, 26}, {25, 26}});
        close_part();
        begin_row(CUGEO_GEOMETRY_CUDA_NULL, 3);
        begin_row(CUGEO_GEOMETRY_CUDA_EMPTY, 3);
        finish_rows();

        // Lattice vertices, edge midpoints, centers, hole centers and exact
        // radius offsets (1/4, 1/2 from an edge), plus NULL and EMPTY.
        for (int y = -1; y <= 21; ++y)
            for (int x = -1; x <= 21; ++x) {
                point(x, y);
                point(x + 0.5, y);
                point(x + 0.5, y + 0.5);
                point(x - 0.25, y + 0.5);
            }
        point(0, 0, CUGEO_GEOMETRY_CUDA_NULL);
        point(0, 0, CUGEO_GEOMETRY_CUDA_EMPTY);
        point(4.5, 3);  // on the zero-area ring
        point(8.5, 11.5);
        point(-30, -30);
        // The prepared root box's top-right corner (a vertex of the far
        // part), a Point 2^-12 inside it and one beyond it, beside NULL and
        // EMPTY Points: the Point order quantizes positions to 2^16 cells per
        // axis of the root, all three fall in its last cell, and each takes
        // the key one below the NULL and EMPTY Points' key, so they sort last
        // among the present Points, next to them.
        point(26, 26, CUGEO_GEOMETRY_CUDA_NULL);
        point(26, 26);
        point(26 - 1.0 / 4096, 26 - 1.0 / 4096);
        point(27, 27);
        point(26, 26, CUGEO_GEOMETRY_CUDA_EMPTY);
        std::uniform_real_distribution<double> near(-3.0, 23.0);
        for (uint64_t i = 0; i < extra_points; ++i) {
            const auto kind = random() % 8;
            if (!kind) {
                point(0, 0, i % 2 ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY);
            } else if (kind < 3) {
                // A lattice vertex again: duplicates and ties.
                point(double(random() % 21), double(random() % 21));
            } else {
                point(std::round(near(random) * 512) / 512,
                      std::round(near(random) * 512) / 512);
            }
        }
        describe(seed);
    }

    void describe(uint64_t seed) {
        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_states.size();
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {seed + 51, 902, seed + 51, 902,
                           CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = rows;
        regions.parts = part_rings.size() - 1;
        regions.rings = ring_coordinates.size() - 1;
        regions.vertices = region_xy.size() / 4;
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
        regions.identity = {seed + 57, 912, seed + 57, 912,
                            CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

};

cugeo_geometry_cuda_radius_desc scalar_radius(double value) {
    auto radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    radius.scalar_validity = 1;
    radius.scalar_value = value;
    radius.count = 1;
    return radius;
}

// The unindexed pairs evaluator: every Point against a block of region rows
// per call. A failing radius status is returned instead of pairs.
std::pair<cugeo_geometry_cuda_status, Pairs> oracle_pairs(const context& owner,
                                            const geometry& points,
                                            const geometry& regions,
                                            uint64_t region_rows,
                                            uint64_t count, double radius) {
    Pairs out;
    const uint64_t block = std::max<uint64_t>(1, (uint64_t(1) << 22) / count);
    std::vector<uint64_t> left, right;
    std::vector<uint8_t> values, validity;
    for (uint64_t first = 0; first < region_rows; first += block) {
        const auto rows = std::min(block, region_rows - first);
        const auto pairs = rows * count;
        left.resize(pairs);
        right.resize(pairs);
        values.resize(pairs);
        validity.resize(pairs);
        for (uint64_t row = 0; row < rows; ++row)
            for (uint64_t i = 0; i < count; ++i) {
                left[row * count + i] = i;
                right[row * count + i] = first + row;
            }
        auto request = descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
        request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
        request.pair_count = pairs;
        request.left_indices = left.data();
        request.right_indices = right.data();
        request.left_indices_bytes = request.right_indices_bytes = pairs * 8;
        request.radius = scalar_radius(radius);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result* raw = nullptr;
        const auto status = cugeo_geometry_cuda_evaluate_dwithin_pairs(
            owner.get(), points.get(), regions.get(), &request, &raw, nullptr,
            &d);
        if (status) return {status, {}};
        result owned(raw);
        check(cugeo_geometry_cuda_result_copy_booleans_host(owned.get(), values.data(),
                                              validity.data(), pairs, &d),
              d);
        for (uint64_t k = 0; k < pairs; ++k)
            if (validity[k] && values[k]) out.emplace_back(left[k], right[k]);
    }
    std::sort(out.begin(), out.end());
    return {CUGEO_GEOMETRY_CUDA_SUCCESS, out};
}

cugeo_geometry_cuda_prepared_request prepared_request(const index& prepared, uint64_t count,
                                        double radius) {
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto metadata = descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(prepared.get(), &metadata, &d), d);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    request.left_count = count;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    request.radius = scalar_radius(radius);
    return request;
}

// Cursor bag with small pages, so claims continue across pages and full
// pages defer matches; CUGEO_GEOMETRY_CUDA_POINT_REGION or the swapped operand order.
std::pair<cugeo_geometry_cuda_status, Pairs> cursor_pairs(const context& owner,
                                            const geometry& points,
                                            const index& prepared,
                                            cugeo_geometry_cuda_prepared_request request,
                                            uint32_t order, uint64_t page,
                                            uint64_t region_rows) {
    // The SQL-left domain is the regions in the swapped order.
    request.operand_order = order;
    if (order == CUGEO_GEOMETRY_CUDA_REGION_POINT) request.left_count = region_rows;
    Pairs pairs;
    try {
        auto cursor = create_cursor(owner, points, prepared, request);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        do {
            auto batch = next(cursor, page);
            const auto length = info(batch).length;
            std::vector<uint64_t> left(length), right(length);
            check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(),
                                               right.data(), length, &d),
                  d);
            for (uint64_t row = 0; row < length; ++row)
                pairs.emplace_back(order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? left[row]
                                                               : right[row],
                                   order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? right[row]
                                                               : left[row]);
        } while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
    } catch (const error& failure) {
        return {failure.status(), {}};
    }
    std::sort(pairs.begin(), pairs.end());
    return {CUGEO_GEOMETRY_CUDA_SUCCESS, pairs};
}

std::pair<cugeo_geometry_cuda_status, std::vector<uint64_t>> reduced_counts(
    const context& owner, const geometry& points, const index& prepared,
    cugeo_geometry_cuda_prepared_request spatial, uint64_t region_rows) {
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    spatial.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    request.spatial = spatial;
    request.expected_point_identity = info(owner, points).identity;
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
    const auto status = cugeo_geometry_cuda_reduce_prepared_point_regions_device(
        owner.get(), points.get(), prepared.get(), &request, &raw, &telemetry,
        nullptr, &d);
    CUDA(cudaStreamDestroy(producer));
    if (status) return {status, {}};
    result output(raw);
    std::vector<uint64_t> rows(region_rows), valid(region_rows);
    std::vector<int64_t> values(region_rows);
    std::vector<uint8_t> validity(region_rows);
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              output.get(), rows.data(), values.data(), valid.data(),
              validity.data(), 1, region_rows, &d),
          d);
    return {CUGEO_GEOMETRY_CUDA_SUCCESS, valid};
}

// Every radius: exact bags and counts against the oracle; every radius
// status: the cursor and reduction fail exactly as the evaluator does.
template <class Shape>
void differential(const Shape& shape, std::initializer_list<uint64_t> works,
                  std::initializer_list<uint64_t> pages,
                  std::initializer_list<double> radii) {
    Scene scene(shape);
    const auto count = scene.point_states.size();
    // The oracle runs in its own wide-quantum context: its launches do not
    // depend on the cursor options under test.
    std::vector<std::pair<cugeo_geometry_cuda_status, Pairs>> oracle;
    {
        auto owner = create_context(options(8192, 4096));
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        for (const double radius : radii)
            oracle.push_back(oracle_pairs(owner, points, regions, scene.rows,
                                          count, radius));
    }
    for (const auto work : works) {
        auto owner = create_context(options(work));
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        for (size_t r = 0; r < radii.size(); ++r) {
            const double radius = radii.begin()[r];
            const auto& [status, expected] = oracle[r];
            const auto spatial = prepared_request(prepared, count, radius);
            if (radius < 0) EXPECT(status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS);
            std::vector<uint64_t> per_region(scene.rows);
            for (const auto& pair : expected) ++per_region[pair.second];
            const auto reduced = reduced_counts(owner, points, prepared,
                                                spatial, scene.rows);
            // The reduction admits only a finite radius once the evaluator
            // would evaluate.
            const bool reducible = status || std::isfinite(radius);
            EXPECT(reduced.first == (reducible ? status : CUGEO_GEOMETRY_CUDA_UNSUPPORTED));
            if (!status && reducible) EXPECT(reduced.second == per_region);
            for (const auto page : pages)
                for (const uint32_t order :
                     {uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION),
                      uint32_t(CUGEO_GEOMETRY_CUDA_REGION_POINT)}) {
                    const auto got = cursor_pairs(owner, points, prepared,
                                                  spatial, order, page,
                                                  scene.rows);
                    EXPECT(got.first == status);
                    if (!status) EXPECT(got.second == expected);
                }
            // A Point window that starts past the first Point: ordered claims
            // of the cursor and the reduction stay relative to the window.
            if (!status && count > 2000) {
                auto window = spatial;
                window.left_offset = 1009;
                window.left_count = count - 1009 - 37;
                Pairs inside;
                for (const auto& pair : expected)
                    if (pair.first >= window.left_offset &&
                        pair.first < window.left_offset + window.left_count)
                        inside.push_back(pair);
                const auto got = cursor_pairs(owner, points, prepared, window,
                                              CUGEO_GEOMETRY_CUDA_POINT_REGION, 1 << 20,
                                              scene.rows);
                EXPECT(got.first == CUGEO_GEOMETRY_CUDA_SUCCESS && got.second == inside);
                if (reducible) {
                    std::vector<uint64_t> inside_counts(scene.rows);
                    for (const auto& pair : inside) ++inside_counts[pair.second];
                    const auto windowed = reduced_counts(
                        owner, points, prepared, window, scene.rows);
                    EXPECT(windowed.first == CUGEO_GEOMETRY_CUDA_SUCCESS);
                    EXPECT(windowed.second == inside_counts);
                }
            }
            std::cout << "claim order: points " << count << " work " << work
                      << " radius " << radius << ": status " << status
                      << ", " << expected.size() << " pairs, digest "
                      << std::hex << pair_digest(expected) << std::dec
                      << '\n';
        }
    }
}

const Scene::Boundary kBoundaries[] = {
    {0.0, 1.0, 0.125, 16, 0.25, false, 100},
    {0.0, 1.0, 0.125, 16, 0.0, false, 102},
    {0.0, 1.0, 0.125, 16, 1.0 / 3, true, 103},
    {-1000.375, 0.5, 0.0625, 16, 0.1875, true, 104},
    {-77.03125, 0.25, 0.03125, 16, 1e-12, false, 105},
    {524288.125, 2.0, 0.25, 16, 0.75, true, 106},
    {1.0e7 + 0.3, 16.0, 2.0 + 1e-9, 16, 3.1, true, 107},
    {-73.99, 0.001, 0.0002, 16, 0.0045, true, 108},
    {-5.0, 1.0, 0.125, 8, 1e6, false, 109},
};

}  // namespace

int main(int argc, char** argv) {
    try {
        int device = 0, multiprocessors = 0, threads = 0;
        CUDA(cudaGetDevice(&device));
        CUDA(cudaDeviceGetAttribute(&multiprocessors,
                                    cudaDevAttrMultiProcessorCount, device));
        CUDA(cudaDeviceGetAttribute(
            &threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
        // Above the thread capacity of the device, so above every lane count.
        const auto resident = uint64_t(multiprocessors) * uint64_t(threads);
        const cugeo::geometry::cuda::test::Case cases[] = {
            // Configured work 1 (64 units per launch) and 8,192 units as
            // separate cases (run side by side), each over both page sizes
            // and every radius.
            {"radii_one_step",
             [] {
                 differential(Scene::Lattice{6000, 81}, {1}, {997, 1 << 20},
                              {0.0, 1.0 / 1024, 0.25, 0.5, 1.0, 3.0, 40.0});
             }},
            {"radii_wide",
             [] {
                 differential(Scene::Lattice{6000, 81}, {8192}, {997, 1 << 20},
                              {0.0, 1.0 / 1024, 0.25, 0.5, 1.0, 3.0, 40.0});
             }},
            {"statuses",
             [] {
                 differential(Scene::Lattice{500, 82}, {8192}, {1 << 20},
                              {-1.0, -kInf, kNaN, kInf, 1e300});
             }},
            // Lanes claim several Points each, in Morton order.
            {"lanes_below_points",
             [&] {
                 differential(Scene::Lattice{resident + 1009, 83}, {8192}, {1 << 20},
                              {0.0, 0.25});
             }},
            // Small cases, also run under compute-sanitizer.
            {"small",
             [] {
                 differential(Scene::Lattice{300, 84}, {1}, {61}, {0.0, 0.5});
             }},
            {"small_wide",
             [] {
                 differential(Scene::Lattice{300, 85}, {8192}, {1 << 20},
                              {0.25});
             }},
            // Window arithmetic does not depend on the work quantum; the
            // smallest quantum is covered by boundary_tiny and the lattice.
            {"boundary",
             [] {
                 for (const auto& b : kBoundaries)
                     differential(b, {8192}, {997}, {b.r});
             }},
            {"boundary_tiny",
             [] {
                 differential(Scene::Boundary{-3.0625, 1.0, 0.125, 12, 0.25,
                                              true, 101},
                              {1, 8192}, {997}, {0.25});
             }},
        };
        cugeo::geometry::cuda::test::run_selected_cases(argc, argv, cases);
        std::cout << "proximity claim order: ok\n";
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "proximity claim order: " << failure.what() << '\n';
        return 1;
    }
}
