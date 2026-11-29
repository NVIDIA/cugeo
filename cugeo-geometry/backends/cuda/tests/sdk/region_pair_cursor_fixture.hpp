// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "row_ordinal_index.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace region_pair_fixture {

using Point = std::pair<double, double>;
using Ring = std::vector<Point>;
using Part = std::vector<Ring>;

struct Row {
    uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    uint8_t family = 3;
    std::vector<Part> parts;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}
void expect(bool condition, const std::string& message) {
    if (!condition) fail(message);
}
void call(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic,
          const char* operation) {
    if (status)
        fail(std::string(operation) + ": " + diagnostic.message +
             " (status " + std::to_string(status) + ")");
}
template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(T);

    return value;
}

Ring rectangle(double xmin, double ymin, double xmax, double ymax) {
    return {{xmin, ymin}, {xmax, ymin}, {xmax, ymax},
            {xmin, ymax}, {xmin, ymin}};
}
Row polygon(Ring shell, std::vector<Ring> holes = {}) {
    Part part;
    part.push_back(std::move(shell));
    for (auto& hole : holes) part.push_back(std::move(hole));
    return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, {std::move(part)}};
}
Row multipolygon(std::vector<Ring> shells) {
    Row row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, {}};
    for (auto& shell : shells) row.parts.push_back(Part{std::move(shell)});
    return row;
}
Row linestring(Ring coordinates) {
    return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 2, {Part{std::move(coordinates)}}};
}
// A Point row of a mixed region-layout column: one single-vertex ring.
Row point(double x, double y) { return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 1, {Part{Ring{{x, y}}}}}; }
// A shell retracing rectangle(0, 0, 4, 4) `laps` times, even-odd by the
// region rule: none of its segments is lone.
Ring retraced(int laps) {
    Ring ring;
    for (int i = 0; i < laps; ++i) ring.insert(ring.end(), {{0, 0}, {4, 0}, {4, 4}, {0, 4}});
    ring.emplace_back(0, 0);
    return ring;
}
// The valid shell of a corridor 1 unit each side of a square spiral from
// (0, 0) along +x, turning left after legs of 4, 4, 8, 8, 12, ... units,
// with square ends. Every vertex block of it meets every other.
Ring spiral(int legs) {
    const double dx[] = {1, 0, -1, 0}, dy[] = {0, 1, 0, -1};
    Ring left, right;
    double x = 0, y = 0;
    for (int k = 0; k <= legs; ++k) {
        double nx = 0, ny = 0, ex = 0, ey = 0;  // the legs' left normals; an end's offset
        if (k > 0) nx -= dy[(k - 1) % 4], ny += dx[(k - 1) % 4];
        if (k < legs) nx -= dy[k % 4], ny += dx[k % 4];
        if (k == 0) ex = -1;
        if (k == legs) ex = dx[(k - 1) % 4], ey = dy[(k - 1) % 4];
        left.emplace_back(x + nx + ex, y + ny + ey);
        right.emplace_back(x - nx + ex, y - ny + ey);
        if (k < legs) x += dx[k % 4] * 4 * (k / 2 + 1), y += dy[k % 4] * 4 * (k / 2 + 1);
    }
    right.insert(right.end(), left.rbegin(), left.rend());
    right.push_back(right.front());
    return right;
}
// A square-wave comb: a base [0, 2n - 1] x [-1, 0] and n teeth
// [2k, 2k + 1] x [0, top]; with `gaps` the teeth fill the gaps
// [2k + 1, 2k + 2] x [low, top] under a bar [1, 2n - 2] x [top, top + 1]
// instead.
Ring square_wave_comb(int n, double top, bool gaps = false, double low = 0) {
    Ring ring;
    if (!gaps) {
        ring = {{0, -1}, {2.0 * n - 1, -1}};
        for (int k = n - 1; k >= 0; --k) {
            ring.insert(ring.end(), {{2.0 * k + 1, top}, {2.0 * k, top}});
            if (k) ring.insert(ring.end(), {{2.0 * k, 0}, {2.0 * k - 1, 0}});
        }
    } else {
        for (int k = 0; k + 1 < n; ++k)
            ring.insert(ring.end(), {{2.0 * k + 1, top}, {2.0 * k + 1, low}, {2.0 * k + 2, low},
                                     {2.0 * k + 2, top}});
        ring.insert(ring.end(), {{2.0 * n - 2, top + 1}, {1, top + 1}});
    }
    ring.push_back(ring.front());
    return ring;
}

constexpr double kPi = 3.14159265358979323846;

// Closed star-shaped ring; `wobble` adds concavities.
Ring star(double cx, double cy, double radius, int vertices, double wobble,
          bool clockwise = false) {
    Ring ring;
    for (int i = 0; i < vertices; ++i) {
        const double angle = (clockwise ? -2.0 : 2.0) * kPi * i / vertices;
        const double r = radius * (1.0 + wobble * std::sin(7.0 * angle));
        ring.emplace_back(cx + r * std::cos(angle), cy + r * std::sin(angle));
    }
    ring.push_back(ring.front());
    return ring;
}

Row null_linestring() { return {CUGEO_GEOMETRY_CUDA_NULL, 2, {}}; }
Row empty_linestring() { return {CUGEO_GEOMETRY_CUDA_EMPTY, 2, {}}; }
Row null_polygon() { return {CUGEO_GEOMETRY_CUDA_NULL, 3, {}}; }
Row empty_polygon() { return {CUGEO_GEOMETRY_CUDA_EMPTY, 3, {}}; }

struct HostRegions {
    std::vector<Row> rows;
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0};
    std::vector<uint64_t> part_rings{0};
    std::vector<uint64_t> ring_coordinates{0};
    std::vector<uint8_t> states;
    std::vector<uint8_t> families;
    std::vector<uint8_t> dimensions;

    int32_t srid = 4326;
    uint64_t version = 71;
    uint32_t assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;

    explicit HostRegions(std::vector<Row> input, int32_t srid = 4326, uint64_t version = 71)
        : rows(std::move(input)), srid(srid), version(version) {
        for (const auto& row : rows) {
            states.push_back(row.state);
            families.push_back(row.family);
            dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            for (const auto& part : row.parts) {
                for (const auto& ring : part) {
                    for (const auto& [x, y] : ring)
                        coordinates.insert(coordinates.end(), {x, y, 0, 0});
                    ring_coordinates.push_back(coordinates.size() / 4);
                }
                part_rings.push_back(ring_coordinates.size() - 1);
            }
            row_parts.push_back(part_rings.size() - 1);
        }
    }

    cugeo_geometry_cuda_geometry_desc geometry() const {
        auto out = descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_REGION;
        out.rows = rows.size();
        out.parts = part_rings.size() - 1;
        out.rings = ring_coordinates.size() - 1;
        out.vertices = coordinates.size() / 4;
        out.coordinate_stride_bytes = 32;
        out.coordinates_bytes = coordinates.size() * sizeof(double);
        out.states_bytes = states.size();
        out.dimensions_bytes = dimensions.size();
        out.families_bytes = families.size();
        out.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        out.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        out.ring_coordinates_bytes = ring_coordinates.size() * sizeof(uint64_t);
        out.coordinates = coordinates.data();
        out.states = states.data();
        out.dimensions = dimensions.data();
        out.families = families.data();
        out.row_parts = row_parts.data();
        out.part_rings = part_rings.data();
        out.ring_coordinates = ring_coordinates.data();
        out.identity = {version, 29, version, 29, assurance, srid};
        return out;
    }
};

int orient(Point a, Point b, Point c) {
    const long double determinant =
        (static_cast<long double>(b.first) - a.first) *
            (static_cast<long double>(c.second) - a.second) -
        (static_cast<long double>(b.second) - a.second) *
            (static_cast<long double>(c.first) - a.first);
    return determinant > 0 ? 1 : determinant < 0 ? -1 : 0;
}
bool on_segment(Point p, Point a, Point b) {
    return orient(a, b, p) == 0 &&
           p.first >= std::min(a.first, b.first) &&
           p.first <= std::max(a.first, b.first) &&
           p.second >= std::min(a.second, b.second) &&
           p.second <= std::max(a.second, b.second);
}
bool segment_contact(Point a, Point b, Point c, Point d) {
    if (std::max(a.first, b.first) < std::min(c.first, d.first) ||
        std::max(c.first, d.first) < std::min(a.first, b.first) ||
        std::max(a.second, b.second) < std::min(c.second, d.second) ||
        std::max(c.second, d.second) < std::min(a.second, b.second))
        return false;
    const int o1 = orient(a, b, c), o2 = orient(a, b, d);
    const int o3 = orient(c, d, a), o4 = orient(c, d, b);
    return (o1 * o2 < 0 && o3 * o4 < 0) ||
           (o1 == 0 && on_segment(c, a, b)) ||
           (o2 == 0 && on_segment(d, a, b)) ||
           (o3 == 0 && on_segment(a, c, d)) ||
           (o4 == 0 && on_segment(b, c, d));
}
uint8_t classify_ring(const Ring& ring, Point point) {
    bool inside = false;
    for (size_t current = 0, previous = ring.size() - 1;
         current < ring.size(); previous = current++) {
        const auto a = ring[previous], b = ring[current];
        const bool crosses = (a.second > point.second) !=
                             (b.second > point.second);
        const bool boundary_box =
            point.second >= std::min(a.second, b.second) &&
            point.second <= std::max(a.second, b.second) &&
            point.first >= std::min(a.first, b.first) &&
            point.first <= std::max(a.first, b.first);
        if (!crosses && !boundary_box) continue;
        if (crosses && point.first < std::min(a.first, b.first)) {
            inside = !inside;
            continue;
        }
        if (crosses && point.first > std::max(a.first, b.first)) continue;
        const int side = orient(a, b, point);
        if (boundary_box && side == 0) return 1;
        if (crosses && ((side > 0) == (b.second > a.second)))
            inside = !inside;
    }
    return inside ? 2 : 0;
}
// The region rule (contracts/validity.md): each ring even-odd on its own,
// any ring's edge is boundary, a part is its shell less its holes.
uint8_t classify_row(const Row& row, Point point) {
    for (const auto& part : row.parts) {
        bool inside = false;
        for (const auto& ring : part) {
            const auto location = classify_ring(ring, point);
            if (location == 1) return 1;
            if (location == 2) inside = &ring == &part.front();
        }
        if (inside) return 2;
    }
    return 0;
}
std::vector<const Ring*> rings(const Row& row) {
    std::vector<const Ring*> out;
    for (const auto& part : row.parts)
        for (const auto& ring : part) out.push_back(&ring);
    return out;
}
// The segments of a row: (v - 1, v) along each ring, or the degenerate
// segment (p, p) of a Point row.
std::vector<std::pair<Point, Point>> segments(const Row& row) {
    std::vector<std::pair<Point, Point>> out;
    for (const auto* ring : rings(row)) {
        if (row.family == 1) {
            for (const auto& p : *ring) out.emplace_back(p, p);
            continue;
        }
        for (size_t i = 1; i < ring->size(); ++i)
            out.emplace_back((*ring)[i - 1], (*ring)[i]);
    }
    return out;
}
// Vertices probed against an areal row: every vertex but each ring's last
// (which a segment reaches), or a Point row's vertex.
std::vector<Point> probes(const Row& row) {
    std::vector<Point> out;
    for (const auto* ring : rings(row)) {
        const auto count = row.family == 1 ? ring->size() : ring->size() - 1;
        for (size_t i = 0; i < count && i < ring->size(); ++i) out.push_back((*ring)[i]);
    }
    return out;
}
// The SQL oracle's box of a row (contracts/validity.md): the outward binary32 box
// of the shells of its areal parts, or of every vertex of another family.
std::array<float, 4> shell_box(const Row& row) {
    double box[4] = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    const bool areal_row = row.family == 3 || row.family == 6;
    for (const auto& part : row.parts)
        for (size_t r = 0; r < part.size() && (!areal_row || r == 0); ++r)
            for (const auto& [x, y] : part[r]) {
                box[0] = std::min(box[0], x);
                box[1] = std::min(box[1], y);
                box[2] = std::max(box[2], x);
                box[3] = std::max(box[3], y);
            }
    std::array<float, 4> out{};
    for (int k = 0; k < 4; ++k) {
        out[k] = static_cast<float>(box[k]);
        if (k < 2 && double(out[k]) > box[k]) out[k] = std::nextafter(out[k], -INFINITY);
        if (k >= 2 && double(out[k]) < box[k]) out[k] = std::nextafter(out[k], INFINITY);
    }
    return out;
}
bool reference_intersects(const Row& left, const Row& right) {
    if (left.state != CUGEO_GEOMETRY_CUDA_NONEMPTY || right.state != CUGEO_GEOMETRY_CUDA_NONEMPTY)
        return false;
    const auto a = shell_box(left), b = shell_box(right);
    if (a[0] > b[2] || b[0] > a[2] || a[1] > b[3] || b[1] > a[3]) return false;
    for (const auto& [a, b] : segments(left))
        for (const auto& [c, d] : segments(right))
            if (segment_contact(a, b, c, d)) return true;
    const auto areal = [](const Row& row) {
        return row.family == 3 || row.family == 6;
    };
    if (areal(right))
        for (const auto& p : probes(left))
            if (classify_row(right, p)) return true;
    if (areal(left))
        for (const auto& p : probes(right))
            if (classify_row(left, p)) return true;
    return false;
}

struct Handles {
    cugeo_geometry_cuda_context* context = nullptr;
    cugeo_geometry_cuda_geometry* geometry = nullptr;
    cugeo_geometry_cuda_index* index = nullptr;
    Handles() = default;
    Handles(const Handles&) = delete;
    Handles& operator=(const Handles&) = delete;
    Handles(Handles&& other) noexcept
        : context(other.context), geometry(other.geometry), index(other.index) {
        other.context = nullptr;
        other.geometry = nullptr;
        other.index = nullptr;
    }
    ~Handles() {
        cugeo_geometry_cuda_index_release(index);
        cugeo_geometry_cuda_geometry_release(geometry);
        cugeo_geometry_cuda_context_release(context);
    }
};

cugeo_geometry_cuda_context* create_context() {
    cugeo_geometry_cuda_context* context = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = 0;
    options.owned_device_bytes = 1ull << 30;

    options.host_output_bytes = 1ull << 24;
    options.output_rows = 64;
    options.point_tile = 3;
    options.work_per_launch = 2;
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic),
         diagnostic, "context create");
    return context;
}

// Uploads `geometry` into `handles.context` and prepares its index.
void upload_and_prepare(Handles& handles, cugeo_geometry_cuda_geometry_desc geometry,
                        const std::vector<int64_t>& keys,
                        const std::vector<uint8_t>& validity) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_geometry_upload(handles.context, &geometry, &handles.geometry,
                               &diagnostic),
         diagnostic, "geometry upload");
    auto group_keys = descriptor<cugeo_geometry_cuda_group_keys>();
    group_keys.values = keys.data();
    group_keys.validity = validity.data();
    group_keys.rows = keys.size();
    group_keys.version_hi = 101;
    group_keys.version_lo = 303;
    call(cugeo_geometry_cuda_index_prepare(handles.context, handles.geometry, &group_keys,
                             &handles.index, nullptr, &diagnostic),
         diagnostic, "index prepare");
}

void upload_and_prepare(Handles& handles, const HostRegions& regions,
                        const std::vector<int64_t>& keys,
                        const std::vector<uint8_t>& validity) {
    upload_and_prepare(handles, regions.geometry(), keys, validity);
}

Handles prepare(const HostRegions& regions, const std::vector<int64_t>& keys,
                const std::vector<uint8_t>& validity) {
    Handles handles;
    handles.context = create_context();
    upload_and_prepare(handles, regions, keys, validity);
    return handles;
}

// Uploads `geometry` into `handles.context` and prepares its index keyed by
// row ordinal.
void upload_and_prepare(Handles& handles, cugeo_geometry_cuda_geometry_desc geometry) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_geometry_upload(handles.context, &geometry, &handles.geometry,
                               &diagnostic),
         diagnostic, "geometry upload");
    call(row_ordinal_index::prepare(handles.context, handles.geometry, &handles.index, nullptr,
                                    &diagnostic),
         diagnostic, "index prepare");
}

void upload_and_prepare(Handles& handles, const HostRegions& regions) {
    upload_and_prepare(handles, regions.geometry());
}

Handles prepare(const HostRegions& regions) {
    Handles handles;
    handles.context = create_context();
    upload_and_prepare(handles, regions);
    return handles;
}

cugeo_geometry_cuda_region_pair_request request(cugeo_geometry_cuda_index* index, uint64_t rows) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(index, &info, &diagnostic), diagnostic,
         "index info");
    auto out = descriptor<cugeo_geometry_cuda_region_pair_request>();
    out.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    out.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING;
    out.left_count = rows;
    out.expected_left_identity = info.region_identity;
    out.expected_right_identity = info.region_identity;
    out.expected_key_version_hi = info.key_version_hi;
    out.expected_key_version_lo = info.key_version_lo;
    return out;
}

using PairBag = std::multiset<std::pair<uint64_t, uint64_t>>;
using PairSequence = std::vector<std::pair<uint64_t, uint64_t>>;

// Every pair the cursor emits until DONE; `sequence`, when given, receives
// them in emission order, and `scalar_reads` the sum of the scalar reads the
// nexts up to DONE report.
PairBag drain(cugeo_geometry_cuda_region_pair_cursor* cursor, uint64_t capacity,
              bool test_retry, PairSequence* sequence = nullptr,
              uint64_t* scalar_reads = nullptr) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    if (test_retry) {
        auto before = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &before, &diagnostic),
             diagnostic, "info before retry");
        cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t{1});
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        const auto status = cugeo_geometry_cuda_region_pair_cursor_next(
            cursor, 65, &rejected, &stats, &diagnostic);
        expect(status == CUGEO_GEOMETRY_CUDA_CAPACITY && rejected == nullptr,
               "oversized page was not a retryable capacity rejection");
        auto after = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &after, &diagnostic),
             diagnostic, "info after retry");
        expect(before.state == after.state && before.batches == after.batches &&
                   before.completed_left_rows == after.completed_left_rows &&
                   before.emitted_rows == after.emitted_rows,
               "capacity rejection advanced region-pair continuation");
    }

    PairBag bag;
    uint64_t calls = 0;
    for (;;) {
        auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic),
             diagnostic, "cursor info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE,
               "region-pair cursor entered unexpected state");
        cugeo_geometry_cuda_result* page = nullptr;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_region_pair_cursor_next(cursor, capacity, &page, &stats,
                                           &diagnostic),
             diagnostic, "cursor next");
        if (scalar_reads) *scalar_reads += stats.scalar_reads;
        auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
        call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic,
             "page info");
        expect(page_info.kind == CUGEO_GEOMETRY_CUDA_RESULT_PAIRS &&
                   page_info.length <= capacity,
               "region-pair page shape mismatch");
        std::vector<uint64_t> left(page_info.length), right(page_info.length);
        call(cugeo_geometry_cuda_result_copy_pairs_host(page, left.data(), right.data(),
                                          page_info.length, &diagnostic),
             diagnostic, "copy pairs");
        for (uint64_t i = 0; i < page_info.length; ++i) {
            bag.emplace(left[i], right[i]);
            if (sequence) sequence->emplace_back(left[i], right[i]);
        }
        cugeo_geometry_cuda_result_release(page);
        expect(++calls < 10000, "region-pair cursor made no bounded progress");
    }
    cugeo_geometry_cuda_result* terminal = nullptr;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_region_pair_cursor_next(cursor, capacity, &terminal, nullptr,
                                       &diagnostic),
         diagnostic, "terminal next");
    auto terminal_info = descriptor<cugeo_geometry_cuda_result_info>();
    call(cugeo_geometry_cuda_result_get_info(terminal, &terminal_info, &diagnostic),
         diagnostic, "terminal page info");
    expect(!terminal_info.length && !terminal_info.capacity,
           "DONE next did not return an empty immutable page");
    cugeo_geometry_cuda_result_release(terminal);
    return bag;
}

}  // namespace region_pair_fixture
