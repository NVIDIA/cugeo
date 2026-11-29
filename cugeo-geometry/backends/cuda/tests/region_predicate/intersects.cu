// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "src/device/region_intersects.h"
#include "src/geometry/region_region_warp.cuh"
#include "src/geometry/region_region_ordered.cuh"
#include "src/geometry/region_layout.h"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Point = std::pair<double, double>;
using Ring = std::vector<Point>;
using Part = std::vector<Ring>;

struct Row {
    uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    uint8_t family = 3;
    uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY;
    std::vector<Part> parts;
};

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }
void expect(bool condition, const std::string& message) {
    if (!condition) fail(message);
}
void checked(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) fail(std::string(operation) + ": " + cudaGetErrorString(status));
}

Ring rectangle(double xmin, double ymin, double xmax, double ymax) {
    return {{xmin, ymin}, {xmax, ymin}, {xmax, ymax}, {xmin, ymax}, {xmin, ymin}};
}
Row polygon(Ring shell, std::vector<Ring> holes = {}) {
    Part part;
    part.push_back(std::move(shell));
    for (auto& hole : holes) part.push_back(std::move(hole));
    return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {std::move(part)}};
}
Row multipolygon(std::vector<Ring> shells) {
    Row row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, CUGEO_GEOMETRY_CUDA_XY, {}};
    for (auto& shell : shells) row.parts.push_back(Part{std::move(shell)});
    return row;
}
Row point_row(double x, double y) { return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 1, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{{x, y}}}}}; }
Row empty_point_row() { return {CUGEO_GEOMETRY_CUDA_EMPTY, 1, CUGEO_GEOMETRY_CUDA_XY, {}}; }
Row line(Ring vertices) { return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 2, CUGEO_GEOMETRY_CUDA_XY, {Part{std::move(vertices)}}}; }
Row null_polygon() { return {CUGEO_GEOMETRY_CUDA_NULL, 3, CUGEO_GEOMETRY_CUDA_XY, {}}; }
Row empty_polygon() { return {CUGEO_GEOMETRY_CUDA_EMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {}}; }

struct HostRegions {
    std::vector<Row> logical_rows;
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0};
    std::vector<uint64_t> part_rings{0};
    std::vector<uint64_t> ring_coordinates{0};
    std::vector<uint8_t> states;
    std::vector<uint8_t> families;
    std::vector<uint8_t> dimensions;

    explicit HostRegions(std::vector<Row> rows) : logical_rows(std::move(rows)) {
        for (const auto& row : logical_rows) {
            states.push_back(row.state);
            families.push_back(row.family);
            dimensions.push_back(row.dimension);
            for (const auto& part : row.parts) {
                for (const auto& ring : part) {
                    for (const auto& [x, y] : ring) {
                        coordinates.insert(coordinates.end(), {x, y, 0.0, 0.0});
                    }
                    ring_coordinates.push_back(coordinates.size() / 4);
                }
                part_rings.push_back(ring_coordinates.size() - 1);
            }
            row_parts.push_back(part_rings.size() - 1);
        }
    }
};

template <class T>
struct Managed {
    T* data = nullptr;
    size_t size = 0;

    Managed() = default;
    explicit Managed(const std::vector<T>& values) : size(values.size()) {
        if (!size) return;
        checked(cudaMallocManaged(&data, size * sizeof(T)), "cudaMallocManaged");
        std::copy(values.begin(), values.end(), data);
    }
    explicit Managed(size_t count) : size(count) {
        if (!size) return;
        checked(cudaMallocManaged(&data, size * sizeof(T)), "cudaMallocManaged");
    }
    Managed(const Managed&) = delete;
    Managed& operator=(const Managed&) = delete;
    Managed(Managed&& other) noexcept : data(other.data), size(other.size) {
        other.data = nullptr;
        other.size = 0;
    }
    ~Managed() {
        if (data) cudaFree(data);
    }
    T& operator[](size_t index) { return data[index]; }
    const T& operator[](size_t index) const { return data[index]; }
};

struct DeviceRegions {
    Managed<double> coordinates;
    Managed<uint64_t> row_parts;
    Managed<uint64_t> part_rings;
    Managed<uint64_t> ring_coordinates;
    Managed<uint8_t> states;
    Managed<uint8_t> families;
    Managed<uint8_t> dimensions;
    cugeo_geometry_cuda::geometry::ZonesView view;

    explicit DeviceRegions(const HostRegions& source)
        : coordinates(source.coordinates),
          row_parts(source.row_parts),
          part_rings(source.part_rings),
          ring_coordinates(source.ring_coordinates),
          states(source.states),
          families(source.families),
          dimensions(source.dimensions) {
        view.coordinates = coordinates.data;
        view.row_parts = row_parts.data;
        view.part_rings = part_rings.data;
        view.ring_coordinates = ring_coordinates.data;
        view.states = states.data;
        view.families = families.data;
        view.dimensions = dimensions.data;
        view.rows = source.logical_rows.size();
        view.parts = source.part_rings.size() - 1;
        view.rings = source.ring_coordinates.size() - 1;
        view.vertices = source.coordinates.size() / 4;
        view.identity = {11, 29, 11, 29, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0};
        view.coordinate_stride = 4;
    }
};

struct Result {
    std::vector<uint64_t> source_rows;
    std::vector<uint8_t> mask;
    cugeo_geometry_cuda_region_intersects_control control{};
};

Result run(const cugeo_geometry_cuda::geometry::ZonesView& literal,
           const cugeo_geometry_cuda::geometry::ZonesView& rows,
           uint64_t literal_row = 0,
           uint64_t first_row = 0,
           uint64_t row_count = UINT64_MAX) {
    if (row_count == UINT64_MAX) row_count = rows.rows - first_row;
    Managed<uint64_t> source_rows(row_count);
    Managed<uint8_t> mask(row_count);
    Managed<cugeo_geometry_cuda_region_intersects_control> control(1);
    const cugeo_geometry_cuda_region_intersects_request request{literal_row, first_row, row_count};
    const int status = cugeo_geometry_cuda_cpp_region_intersects_launch(
        &literal, &rows, &request, source_rows.data, mask.data, control.data, nullptr);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "region Intersects launch status " + std::to_string(status));
    checked(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    Result result;
    result.source_rows.assign(source_rows.data, source_rows.data + row_count);
    result.mask.assign(mask.data, mask.data + row_count);
    result.control = control[0];
    return result;
}

int orient(Point a, Point b, Point c) {
    const long double determinant =
        (static_cast<long double>(b.first) - a.first) *
            (static_cast<long double>(c.second) - a.second) -
        (static_cast<long double>(b.second) - a.second) *
            (static_cast<long double>(c.first) - a.first);
    return determinant > 0 ? 1 : determinant < 0 ? -1 : 0;
}
bool on_segment(Point p, Point a, Point b) {
    return orient(a, b, p) == 0 && p.first >= std::min(a.first, b.first) &&
           p.first <= std::max(a.first, b.first) &&
           p.second >= std::min(a.second, b.second) &&
           p.second <= std::max(a.second, b.second);
}
bool segment_contact(Point a, Point b, Point c, Point d) {
    if (std::max(a.first, b.first) < std::min(c.first, d.first) ||
        std::max(c.first, d.first) < std::min(a.first, b.first) ||
        std::max(a.second, b.second) < std::min(c.second, d.second) ||
        std::max(c.second, d.second) < std::min(a.second, b.second)) {
        return false;
    }
    const int o1 = orient(a, b, c), o2 = orient(a, b, d);
    const int o3 = orient(c, d, a), o4 = orient(c, d, b);
    return (o1 * o2 < 0 && o3 * o4 < 0) || (o1 == 0 && on_segment(c, a, b)) ||
           (o2 == 0 && on_segment(d, a, b)) || (o3 == 0 && on_segment(a, c, d)) ||
           (o4 == 0 && on_segment(b, c, d));
}

uint8_t classify_ring(const Ring& ring, Point point) {
    bool inside = false;
    for (size_t current = 0, previous = ring.size() - 1; current < ring.size();
         previous = current++) {
        const auto a = ring[previous], b = ring[current];
        const bool crosses = (a.second > point.second) != (b.second > point.second);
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
        if (crosses && ((side > 0) == (b.second > a.second))) inside = !inside;
    }
    return inside ? 2 : 0;
}

// The ring rule: a hole subtracts only inside its shell.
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
    std::vector<const Ring*> result;
    for (const auto& part : row.parts)
        for (const auto& ring : part) result.push_back(&ring);
    return result;
}

bool reference_intersects(const Row& left, const Row& right) {
    if (left.state != CUGEO_GEOMETRY_CUDA_NONEMPTY || right.state != CUGEO_GEOMETRY_CUDA_NONEMPTY) return false;
    const auto left_rings = rings(left);
    const auto right_rings = rings(right);
    for (const auto* a : left_rings) {
        for (const auto* b : right_rings) {
            for (size_t ai = 1; ai < a->size(); ++ai)
                for (size_t bi = 1; bi < b->size(); ++bi)
                    if (segment_contact((*a)[ai - 1], (*a)[ai], (*b)[bi - 1],
                                        (*b)[bi]))
                        return true;
        }
    }
    for (const auto* ring : left_rings)
        for (size_t index = 0; index + 1 < ring->size(); ++index)
            if (classify_row(right, (*ring)[index])) return true;
    for (const auto* ring : right_rings)
        for (size_t index = 0; index + 1 < ring->size(); ++index)
            if (classify_row(left, (*ring)[index])) return true;
    return false;
}

// OGC Intersects with a Point operand, from its definition rather than the
// device's degenerate-segment form: equal Points; a Point on some segment of
// a LineString; a Point not outside a Polygon (boundary included).
bool reference_point_intersects(Point point, const Row& other) {
    if (other.state != CUGEO_GEOMETRY_CUDA_NONEMPTY) return false;
    if (other.family == 1) return other.parts[0][0][0] == point;
    if (other.family == 2) {
        const auto& vertices = other.parts[0][0];
        for (size_t index = 1; index < vertices.size(); ++index)
            if (on_segment(point, vertices[index - 1], vertices[index])) return true;
        return false;
    }
    return classify_row(other, point) != 0;
}

void mixed_family_cases() {
    // Every Point of a grid (shell and hole vertices, edges, interior, hole
    // and outside) and LineStrings against a holed literal Polygon.
    const Row literal_row = polygon(rectangle(0, 0, 10, 10), {rectangle(3, 3, 7, 7)});
    std::vector<Row> rows;
    for (int x = -1; x <= 11; ++x)
        for (int y = -1; y <= 11; ++y) rows.push_back(point_row(x, y));
    rows.push_back(point_row(-0.0, 5));
    rows.push_back(empty_point_row());
    rows.push_back(line({{4, 4}, {6, 6}}));       // inside the hole
    rows.push_back(line({{4, 4}, {6, 6}, {8, 8}}));  // leaves the hole
    rows.push_back(line({{-2, 5}, {-1, 5}}));     // outside
    rows.push_back(line({{-2, 5}, {0, 5}}));      // touches the shell
    HostRegions literal_host({literal_row}), rows_host(rows);
    DeviceRegions literal(literal_host), device(rows_host);
    const auto result = run(literal.view, device.view);
    expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK, "mixed rows errored");
    for (size_t index = 0; index < rows.size(); ++index) {
        const auto& row = rows[index];
        const bool expected = row.family == 1
            ? row.state == CUGEO_GEOMETRY_CUDA_NONEMPTY && reference_point_intersects(row.parts[0][0][0], literal_row)
            : reference_intersects(literal_row, row);
        expect(result.mask[index] == expected,
               "mixed row " + std::to_string(index) + " literal Intersects mismatch");
    }
    // Spot checks of the oracle itself: hole interior, hole boundary,
    // shell corner, outside, -0 on the shell.
    const auto at = [&](int x, int y) { return result.mask[size_t(x + 1) * 13 + size_t(y + 1)]; };
    expect(!at(5, 5) && at(3, 5) && at(0, 0) && !at(11, 5) && at(1, 1) && result.mask[169] == 1,
           "mixed Point semantics");

    // A Point row against holed and plain literal Polygons (the literal
    // operand is left): interior, hole, hole boundary, shell boundary.
    const std::vector<Row> literals{polygon(rectangle(1, 1, 3, 3)),
                                    polygon(rectangle(0, 0, 4, 4), {rectangle(0.25, 0.25, 0.75, 0.75)})};
    for (const auto& point : {Point{1, 1}, Point{2, 2}, Point{0.5, 0.5}, Point{0.25, 0.5}, Point{5, 5}}) {
        HostRegions single({point_row(point.first, point.second)});
        DeviceRegions single_device(single);
        for (const auto& polygon_row : literals) {
            HostRegions polygon_host({polygon_row});
            DeviceRegions polygon_device(polygon_host);
            const auto pair = run(polygon_device.view, single_device.view);
            expect(pair.mask[0] == reference_point_intersects(point, polygon_row),
                   "Point row x Polygon literal mismatch");
        }
    }
}

void collapsed_ring_point_cases() {
    for (auto const& p : {Point{2, 3}, Point{-0.0, 0.0}}) {
        HostRegions literal_host({polygon(Ring(4, p))});
        HostRegions rows_host({point_row(p.first, p.second),
                               point_row(p.first + 1, p.second), empty_point_row()});
        DeviceRegions literal(literal_host), rows(rows_host);
        literal.view.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID;
        auto const result = run(literal.view, rows.view);
        expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
                   result.mask == std::vector<uint8_t>({0, 0, 0}),
               "Point ring rule counted a zero-length edge as boundary");
    }
}

__global__ void image_pairs(cugeo_geometry_cuda::geometry::RegionView point,
                             cugeo_geometry_cuda::geometry::RegionView regions,
                             const cugeo_geometry_cuda::geometry::Box* boxes, uint8_t* values, bool ordered = false,
                             const uint32_t* point_starts = nullptr,
                             const uint32_t* region_starts = nullptr) {
    namespace scalar = cugeo_geometry_cuda::geometry::region_region;
    namespace warp = cugeo_geometry_cuda::geometry::region_region_warp;
    const auto row = uint64_t(blockIdx.x / 4);
    const bool reversed = blockIdx.x & 1, cooperative = blockIdx.x & 2;
    const auto lane = unsigned(threadIdx.x);
    scalar::OrientationSupport support = scalar::OrientationSupport::supported;
    bool hit = false;
    if (cooperative) {
        const warp::Topology pt{boxes, boxes, boxes, point_starts, nullptr, nullptr};
        const warp::Topology rt{boxes, boxes, boxes, region_starts, nullptr, nullptr};
        const warp::Side p{point, pt, boxes}, r{regions, rt, boxes};
        if (ordered) {
            namespace ordered_predicate = cugeo_geometry_cuda::geometry::region_region_ordered;
            hit = reversed ? ordered_predicate::intersects(r, row, p, 0, lane, support)
                           : ordered_predicate::intersects(p, 0, r, row, lane, support);
        } else hit = reversed ? warp::intersects(r, row, p, 0, lane, support, warp::Stage::whole)
                       : warp::intersects(p, 0, r, row, lane, support, warp::Stage::whole);
    } else if (!lane) {
        hit = reversed ? scalar::intersects(regions, row, point, 0, support)
                       : scalar::intersects(point, 0, regions, row, support);
    }
    if (!lane) values[blockIdx.x] = support == scalar::OrientationSupport::supported ? hit : 2;
}

void ordered_pair_case(const Row& left_row, const Row& right_row, uint8_t expected) {
    HostRegions lh({left_row}), rh({right_row});
    const auto starts = [](const HostRegions& h) {
        std::vector<uint32_t> bits((h.coordinates.size() / 4 + 31) / 32);
        for (size_t ring = 0; ring + 1 < h.ring_coordinates.size(); ++ring) {
            const auto v = h.ring_coordinates[ring];
            if (v < h.ring_coordinates[ring + 1]) bits[v >> 5] |= 1u << (v & 31);
        }
        if (h.families[0] == 2 || h.families[0] == 5)
            expect(cugeo_geometry_cuda::geometry::row_layout(h.states[0], h.families[0], h.row_parts.data(),
                       h.part_rings.data(), h.ring_coordinates.data(), 0, true),
                   "ordered linear fixture violates private singleton layout");
        return bits;
    };
    Managed<uint32_t> ls(starts(lh)), rs(starts(rh));
    DeviceRegions left(lh), right(rh);
    Managed<uint8_t> values(4);
    image_pairs<<<4, 32>>>(left.view, right.view, nullptr, values.data, true, ls.data, rs.data);
    checked(cudaGetLastError(), "ordered singleton pairs launch");
    checked(cudaDeviceSynchronize(), "ordered singleton pairs completion");
    for (unsigned i = 0; i < 4; ++i)
        expect(values[i] == expected, "ordered singleton scalar parity or exact result mismatch");
}

void singleton_family_cases() {
    const Row area_row = polygon(rectangle(0, 0, 10, 10), {rectangle(3, 3, 7, 7)});
    HostRegions area_host({area_row});
    DeviceRegions area(area_host);
    Managed<cugeo_geometry_cuda::geometry::Box> boxes(std::vector<cugeo_geometry_cuda::geometry::Box>(2,
        {-INFINITY, -INFINITY, INFINITY, INFINITY}));
    Managed<uint8_t> values(4);
    for (const auto& p : {Point{2, 5}, Point{0, 5}, Point{3, 5}, Point{5, 5}, Point{11, 5}}) {
        for (uint8_t family : {1, 2, 3, 5, 6}) {
            HostRegions singleton_host({Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, family, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{p}}}}});
            DeviceRegions singleton(singleton_host);
            image_pairs<<<4, 32>>>(singleton.view, area.view, boxes.data, values.data);
            checked(cudaGetLastError(), "singleton family pairs launch");
            checked(cudaDeviceSynchronize(), "singleton family pairs completion");
            // A singleton linear component has its vertex's set; a polygonal
            // ring without an edge supplies neither a segment nor a probe.
            const bool expected = (family == 1 || family == 2 || family == 5) &&
                                  reference_point_intersects(p, area_row);
            for (unsigned i = 0; i < 4; ++i)
                expect(values[i] == expected, "singleton family scalar/warp or operand-order mismatch");
            ordered_pair_case(singleton_host.logical_rows[0], area_row, expected);
        }
    }
}

void ordered_singleton_cases() {
    for (double scale : {1.0, 0x1p410}) {
        const Row area = polygon(rectangle(0, 0, 4 * scale, 4 * scale));
        const Row single = line({{2 * scale, 2 * scale}});
        ordered_pair_case(single, area, true);
        ordered_pair_case(single, line({{0, 0}, {4 * scale, 4 * scale}}), true);
        ordered_pair_case(single, single, true);
        ordered_pair_case(line({{0, 2 * scale}}), area, true);
        ordered_pair_case(line({{5 * scale, 2 * scale}}), area, false);
        ordered_pair_case(empty_point_row(), area, false);
        ordered_pair_case(Row{CUGEO_GEOMETRY_CUDA_EMPTY, 2, CUGEO_GEOMETRY_CUDA_XY, {}}, area, false);
        ordered_pair_case(Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 5, CUGEO_GEOMETRY_CUDA_XY,
            {Part{}, Part{Ring{{2 * scale, 2 * scale}}},
             Part{Ring{{10 * scale, 10 * scale}, {11 * scale, 11 * scale}}}, Part{}}}, area, true);
        ordered_pair_case(Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 5, CUGEO_GEOMETRY_CUDA_XY,
            {Part{Ring{{-scale, 2 * scale}}}, Part{}, Part{Ring{{5 * scale, 2 * scale}}}}}, area, false);
        for (bool inside : {false, true})
            ordered_pair_case(Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 5, CUGEO_GEOMETRY_CUDA_XY,
                {Part{Ring(33, {10 * scale, 10 * scale})}, Part{},
                 Part{Ring{{(inside ? 2 : 5) * scale, 2 * scale}}}}}, area, inside);
    }
    constexpr double big = 0x1p700;
    ordered_pair_case(line({{0, 0}, {4 * big, 4 * big}}),
                      polygon(rectangle(0, 0, 4 * big, 4 * big)), 2);
}

void image_point_cases(bool retain_context = true) {
    // Equal stored rings: raw MultiPolygon has no nonzero edge or winding;
    // the image of a collection containing the Point has that Point's set.
    HostRegions p({point_row(2, 3)}), r({multipolygon({Ring(4, {2, 3})}),
                                         multipolygon({Ring(4, {2, 3})})});
    DeviceRegions point(p), regions(r);
    Managed<uint8_t> families(std::vector<uint8_t>{6, 7}), values(8);
    Managed<cugeo_geometry_cuda::geometry::Box> boxes(std::vector<cugeo_geometry_cuda::geometry::Box>(2,
        {-INFINITY, -INFINITY, INFINITY, INFINITY}));
    regions.view.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    if (retain_context) regions.view.source_families = families.data;
    image_pairs<<<8, 32>>>(point.view, regions.view, boxes.data, values.data);
    checked(cudaGetLastError(), "image pairs launch");
    checked(cudaDeviceSynchronize(), "image pairs completion");
    for (unsigned i = 0; i < 8; ++i)
        expect(values[i] == uint8_t(i >= 4), "image/raw scalar/warp Point-set mismatch");
}

void contract_cases() {
    HostRegions literal_host({polygon(rectangle(0, 0, 10, 10))});
    HostRegions rows_host({
        polygon(rectangle(8, 8, 12, 12)),
        polygon(rectangle(20, 20, 21, 21)),
        polygon(rectangle(2, 2, 4, 4)),
        polygon(rectangle(-2, -2, 12, 12)),
        polygon(rectangle(10, 2, 12, 4)),
        polygon(rectangle(10, 10, 12, 12)),
        null_polygon(),
        empty_polygon(),
        polygon(rectangle(-2, -2, 12, 12), {rectangle(-1, -1, 11, 11)}),
        multipolygon({rectangle(20, 20, 21, 21), rectangle(1, 1, 2, 2)}),
        multipolygon({rectangle(20, 20, 21, 21), rectangle(30, 30, 31, 31)}),
        polygon(rectangle(8, 8, 12, 12)),
        polygon(rectangle(2, 2, 8, 8), {rectangle(3, 3, 7, 7)}),
    });
    DeviceRegions literal(literal_host), rows(rows_host);
    const auto result = run(literal.view, rows.view);
    const std::vector<uint8_t> expected{1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1};
    expect(result.mask == expected, "boundary/hole/MultiPolygon/null contract mismatch");
    expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK, "supported cases errored");
    expect(result.control.selected_rows == 8, "selected count mismatch");
    expect(result.control.processed_rows == expected.size(), "processed count mismatch");
    expect(result.control.refinement_rows == 11, "nonempty refinement count mismatch");
    for (size_t index = 0; index < result.source_rows.size(); ++index)
        expect(result.source_rows[index] == index, "source row identity changed");
    expect(result.source_rows[0] != result.source_rows[11] && result.mask[0] == result.mask[11],
           "duplicate occurrences collapsed");

    const auto subrange = run(literal.view, rows.view, 0, 8, 4);
    expect(subrange.source_rows == std::vector<uint64_t>({8, 9, 10, 11}),
           "subrange row IDs were compacted");
    expect(subrange.mask == std::vector<uint8_t>({0, 1, 0, 1}),
           "subrange mask mismatch");
}

void literal_hole_cases() {
    HostRegions literal_host({polygon(rectangle(0, 0, 10, 10),
                                        {rectangle(3, 3, 7, 7)})});
    HostRegions rows_host({
        polygon(rectangle(4, 4, 6, 6)),
        polygon(rectangle(2, 2, 4, 4)),
        polygon(rectangle(1, 1, 2, 2)),
        multipolygon({rectangle(4, 4, 6, 6), rectangle(20, 20, 21, 21)}),
        multipolygon({rectangle(4, 4, 6, 6), rectangle(1, 1, 2, 2)}),
        polygon(rectangle(3, 4, 4, 6)),
    });
    DeviceRegions literal(literal_host), rows(rows_host);
    const auto result = run(literal.view, rows.view);
    expect(result.mask == std::vector<uint8_t>({0, 1, 1, 0, 1, 1}),
           "literal-hole semantics mismatch");
    expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK, "literal hole errored");

    HostRegions absent_host({null_polygon(), empty_polygon()});
    DeviceRegions absent(absent_host);
    const auto absent_result = run(literal.view, absent.view);
    expect(absent_result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
               absent_result.mask == std::vector<uint8_t>({0, 0}),
           "all-null/empty zero-coordinate region input was rejected");
}

void donor_shape_bruteforce_differential() {
    const Row literal_row = polygon(rectangle(-12, -10, 13, 11),
                                    {rectangle(-3, -2, 4, 5)});
    std::vector<Row> rows;
    uint64_t state = 0x9e3779b97f4a7c15ull;
    auto next = [&]() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 0x2545f4914f6cdd1dull;
    };
    for (int index = 0; index < 192; ++index) {
        const double x = static_cast<int>(next() % 80) / 2.0 - 20.0;
        const double y = static_cast<int>(next() % 80) / 2.0 - 20.0;
        const double width = static_cast<int>(next() % 12 + 1) / 2.0;
        const double height = static_cast<int>(next() % 12 + 1) / 2.0;
        if (index % 17 == 0) {
            rows.push_back(multipolygon({rectangle(x, y, x + width, y + height),
                                         rectangle(x + 30, y + 30, x + 31, y + 31)}));
        } else if (index % 23 == 0 && width >= 2.0 && height >= 2.0) {
            rows.push_back(polygon(rectangle(x, y, x + width, y + height),
                                   {rectangle(x + 0.5, y + 0.5, x + width - 0.5,
                                              y + height - 0.5)}));
        } else {
            rows.push_back(polygon(rectangle(x, y, x + width, y + height)));
        }
    }
    rows.push_back(null_polygon());
    rows.push_back(empty_polygon());
    HostRegions literal_host({literal_row});
    HostRegions rows_host(rows);
    DeviceRegions literal(literal_host), device_rows(rows_host);
    const auto result = run(literal.view, device_rows.view);
    expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK,
           "donor-shape differential produced an error");
    for (size_t index = 0; index < rows.size(); ++index) {
        const auto expected = static_cast<uint8_t>(reference_intersects(literal_row, rows[index]));
        if (result.mask[index] != expected)
            fail("brute-force donor differential mismatch at row " + std::to_string(index));
    }
}

void geos_oracle_regressions() {
    // Recorded answers are independent of the brute-force traversal model.
    HostRegions concave_literal_host({polygon(
        {{0, 0}, {6, 0}, {6, 2}, {2, 2}, {2, 6}, {0, 6}, {0, 0}})});
    HostRegions concave_rows_host({
        polygon(rectangle(3, 3, 4, 4)),
        polygon(rectangle(1, 4, 3, 5)),
        polygon({{6, 2}, {7, 3}, {7, 1}, {6, 2}}),
    });
    DeviceRegions concave_literal(concave_literal_host), concave_rows(concave_rows_host);
    auto result = run(concave_literal.view, concave_rows.view);
    expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
               result.mask == std::vector<uint8_t>({0, 1, 1}),
           "pinned GEOS concavity/boundary oracle mismatch");

    constexpr double n = 9007199254740992.0;  // 2^53
    constexpr double half = 4503599627370496.0;
    HostRegions near_literal_host({polygon(
        {{0, 0}, {n, n + 2}, {n, 0}, {0, 0}})});
    HostRegions near_rows_host({
        polygon({{half, half + 1}, {half, half + 2}, {half - 1, half + 2},
                 {half, half + 1}}),
        polygon({{half, half + 2}, {half, half + 3}, {half - 1, half + 3},
                 {half, half + 2}}),
    });
    DeviceRegions near_literal(near_literal_host), near_rows(near_rows_host);
    result = run(near_literal.view, near_rows.view);
    expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
               result.mask == std::vector<uint8_t>({1, 0}),
           "pinned GEOS near-collinear exact-contact oracle mismatch");

    HostRegions square_literal_host({polygon(rectangle(0, 0, 10, 10))});
    Row multipart_with_hole{
        CUGEO_GEOMETRY_CUDA_NONEMPTY,
        6,
        CUGEO_GEOMETRY_CUDA_XY,
        {Part{rectangle(-2, -2, 12, 12), rectangle(-1, -1, 11, 11)},
         Part{rectangle(20, 20, 21, 21)}}};
    HostRegions multipart_rows_host({multipart_with_hole});
    DeviceRegions square_literal(square_literal_host), multipart_rows(multipart_rows_host);
    result = run(square_literal.view, multipart_rows.view);
    expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
               result.mask == std::vector<uint8_t>({0}),
           "pinned GEOS MultiPolygon-with-hole oracle mismatch");
}

void pruning_equivalence_cases() {
    const std::vector<Row> literals{
        polygon(rectangle(0, 0, 10, 10)),
        polygon(rectangle(0, 0, 10, 10), {rectangle(3, 3, 7, 7)}),
        polygon({{0, 0}, {6, 0}, {6, 2}, {2, 2}, {2, 6}, {0, 6}, {0, 0}}),
        polygon({{0, 0}, {10, 0}, {10, 0}, {0, 0}}),
        polygon({{0, 0}, {10, 10}, {10, 0}, {0, 0}}),
    };
    const std::vector<Row> rows{
        // Boxes meeting at exactly one vertex.
        polygon(rectangle(10, 10, 12, 12)),
        polygon(rectangle(-2, -2, 0, 0)),
        polygon({{10, 10}, {11, 9}, {11, 11}, {10, 10}}),
        polygon({{10, 0}, {12, -2}, {12, 2}, {10, 0}}),
        // Shared edges, full and partial.
        polygon(rectangle(10, 0, 12, 10)),
        polygon(rectangle(10, 2, 12, 8)),
        polygon(rectangle(-2, 0, 0, 10)),
        polygon(rectangle(0, 10, 10, 12)),
        // Containment with no boundary crossing, both directions.
        polygon(rectangle(2, 2, 8, 8)),
        polygon(rectangle(-100, -100, 100, 100)),
        polygon(rectangle(4, 4, 6, 6)),
        polygon(rectangle(3, 3, 7, 7)),
        // Disjoint shapes whose bounding boxes overlap.
        polygon({{11, -1}, {30, -1}, {30, 18}, {11, -1}}),
        polygon({{-0.5, 10.5}, {-0.5, 30}, {19, 30}, {-0.5, 10.5}}),
        polygon({{-1, 11}, {11, 11}, {11, 12}, {-1, 12}, {-1, 11}}),
        // Degenerate, zero-area and repeated-vertex rings.
        polygon({{5, 5}, {5, 5}, {5, 5}, {5, 5}}),
        polygon({{5, 5}, {6, 5}, {5, 5}}),
        polygon({{20, 20}, {21, 20}, {20, 20}}),
        polygon({{0, 0}, {0, 0}, {10, 10}, {10, 10}, {0, 0}}),
        polygon({{-1, 5}, {11, 5}, {-1, 5}}),
        polygon({{10, 10}, {10, 10}, {10, 10}}),
        // Multipart rows where only one part is anywhere near the literal.
        multipolygon({rectangle(20, 20, 21, 21), rectangle(1, 1, 2, 2)}),
        multipolygon({rectangle(20, 20, 21, 21), rectangle(30, 30, 31, 31)}),
        multipolygon({rectangle(10, 10, 11, 11), rectangle(40, 40, 41, 41)}),
        // Rows carrying their own holes.
        polygon(rectangle(-2, -2, 12, 12), {rectangle(-1, -1, 11, 11)}),
        polygon(rectangle(-2, -2, 12, 12), {rectangle(-1.5, -1.5, 11.5, 11.5)}),
        // Absent rows.
        null_polygon(),
        empty_polygon(),
    };
    HostRegions rows_host(rows);
    DeviceRegions device_rows(rows_host);
    for (size_t index = 0; index < literals.size(); ++index) {
        HostRegions literal_host({literals[index]});
        DeviceRegions literal(literal_host);
        const auto result = run(literal.view, device_rows.view);
        expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK,
               "pruning corpus errored for literal " + std::to_string(index));
        for (size_t row = 0; row < rows.size(); ++row) {
            const auto expected =
                static_cast<uint8_t>(reference_intersects(literals[index], rows[row]));
            if (result.mask[row] != expected)
                fail("bbox pruning changed row " + std::to_string(row) +
                     " for literal " + std::to_string(index));
        }
    }

    // Rows with no coordinates at all, which the brute-force reference cannot
    // walk. Pruning treats an unoccupied box as rejecting everything, so these
    // pin that an absent ring stays absent rather than becoming a contact.
    HostRegions square_host({polygon(rectangle(0, 0, 10, 10))});
    HostRegions degenerate_host({
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{}}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{{5.0, 5.0}}}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{}}, Part{rectangle(2, 2, 3, 3)}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{}}, Part{rectangle(20, 20, 21, 21)}}},
    });
    DeviceRegions square(square_host), degenerate(degenerate_host);
    const auto degenerate_result = run(square.view, degenerate.view);
    expect(degenerate_result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
               degenerate_result.mask == std::vector<uint8_t>({0, 0, 0, 1, 0}),
           "empty-ring and empty-part rows changed under bbox pruning");

    // NaN comparisons must not turn an unproved bound into a rejection.
    constexpr double nan_coordinate = std::numeric_limits<double>::quiet_NaN();
    constexpr double infinite_coordinate = std::numeric_limits<double>::infinity();
    HostRegions concave_host({polygon({{0, 0}, {6, 0}, {6, 2}, {2, 2}, {2, 6}, {0, 6}, {0, 0}})});
    HostRegions nan_host({polygon({{5, 5}, {6, 5}, {6, nan_coordinate}, {5, 5}})});
    DeviceRegions concave(concave_host), nan_rows(nan_host);
    expect(run(concave.view, nan_rows.view).control.error ==
               CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_NUMERIC,
           "NaN coordinates were pruned instead of failing closed");

    HostRegions infinite_host({polygon({{5, 5}, {6, 5}, {infinite_coordinate, 6}, {5, 5}})});
    DeviceRegions infinite_rows(infinite_host);
    expect(run(square.view, infinite_rows.view).control.error ==
               CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_NUMERIC,
           "infinite coordinates were pruned instead of failing closed");

    HostRegions out_of_band_host({
        polygon(rectangle(-1.0e308, -1.0e308, 1.0e308, 1.0e308)),
        polygon({{1e-320, 1e-320}, {2e-320, 1e-320}, {2e-320, 2e-320}, {1e-320, 1e-320}}),
    });
    DeviceRegions out_of_band(out_of_band_host);
    const auto out_of_band_result = run(square.view, out_of_band.view);
    expect(out_of_band_result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
               out_of_band_result.mask == std::vector<uint8_t>({1, 1}),
           "out-of-band magnitudes lost their unpruned answer");
}

// The pairwise segment oracle does not wrap; only containment probes
// exercise implicit ring closure.
void ring_closure_cases() {
    // A literal small enough that no explicit row segment comes near it: the
    // only way any of these rows can be selected is a containment probe.
    HostRegions literal_host({polygon(rectangle(0, 0, 4, 4))});

    // Only row 2 needs the closing edge to supply the probe's rightward crossing.
    const Ring open_box_wrap_right{{-30, -10}, {-30, 10}, {30, 10}, {30, -10}};
    const Ring open_box_wrap_left{{30, -10}, {30, 10}, {-30, 10}, {-30, -10}};
    const Ring open_box_wrap_is_only_crossing{{-30, 10}, {-30, -10}, {30, -10}, {30, 10}};

    HostRegions rows_host({
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{open_box_wrap_right}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{open_box_wrap_left}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{open_box_wrap_is_only_crossing}}},
        // Internal ring-rule cases include zero-vertex rings that WKB rejects.
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{}, rectangle(-30, -10, 30, 10)}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{rectangle(-30, -10, 30, 10), Ring{}}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY,
            {Part{rectangle(-30, -10, 30, 10), rectangle(-20, -5, 20, 5), Ring{}}}},
        // One- and two-vertex rings close onto themselves.
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{{2.0, 2.0}}}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{{-30.0, -10.0}}}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{{2.0, 2.0}, {3.0, 3.0}}}}},
        // Every vertex repeated: the closing segment is zero length too.
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY,
            {Part{Ring{{-30, -10}, {-30, -10}, {-30, 10}, {-30, 10}, {30, 10},
                       {30, 10}, {30, -10}, {30, -10}}}}},
    });
    DeviceRegions literal(literal_host), rows(rows_host);
    const auto result = run(literal.view, rows.view);
    expect(result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK,
           "ring closure corpus errored");
    const std::vector<uint8_t> expected{1, 1, 1, 0, 1, 0, 0, 0, 1, 1};
    expect(result.mask == expected, "implicit ring closure or empty-ring skip changed");

    // A row that is nothing but an empty ring, probed from both directions, and
    // an all-empty MultiPolygon: neither may become a contact.
    HostRegions hollow_host({
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{}}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{}}, Part{Ring{}}}},
        Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {Part{Ring{}, Ring{}}}},
    });
    DeviceRegions hollow(hollow_host);
    const auto hollow_result = run(literal.view, hollow.view);
    expect(hollow_result.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
               hollow_result.mask == std::vector<uint8_t>({0, 0, 0}),
           "vertexless rings became a contact");
}

void rejection_cases() {
    HostRegions literal_host({polygon(rectangle(0, 0, 10, 10))});
    HostRegions rows_host({polygon(rectangle(1, 1, 2, 2)),
                           polygon(rectangle(20, 20, 21, 21))});
    DeviceRegions literal(literal_host), rows(rows_host);

    rows.dimensions[1] = CUGEO_GEOMETRY_CUDA_XYZ;
    auto rejected = run(literal.view, rows.view);
    expect(rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_ROW &&
               rejected.control.error_row == 1 &&
               rejected.mask == std::vector<uint8_t>({0, 0}),
           "unsupported axes did not fail closed");
    rows.dimensions[1] = CUGEO_GEOMETRY_CUDA_XY;
    rows.families[0] = 4;  // MultiPoint: no region-layout family
    rejected = run(literal.view, rows.view);
    expect(rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_ROW &&
               rejected.control.error_row == 0 &&
               rejected.mask == std::vector<uint8_t>({0, 0}),
           "unsupported family did not fail closed");
    rows.families[0] = 3;

    rows.families[0] = 4;
    rows.states[1] = 3;
    rejected = run(literal.view, rows.view);
    const bool coupled_family =
        rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_ROW &&
        rejected.control.error_row == 0;
    const bool coupled_state =
        rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_BAD_STATE &&
        rejected.control.error_row == 1;
    expect((coupled_family || coupled_state) &&
               rejected.mask == std::vector<uint8_t>({0, 0}),
           "concurrent error kind and row were published from different failures");
    rows.families[0] = 3;
    rows.states[1] = CUGEO_GEOMETRY_CUDA_NONEMPTY;

    const auto assured = run(literal.view, rows.view);
    for (const auto tag : {CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID}) {
        auto unchecked = rows.view;
        unchecked.identity.assurance = tag;
        unchecked.identity.assurance_hi = 0;
        const auto answered = run(literal.view, unchecked);
        expect(answered.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
                   answered.mask == assured.mask,
               "an unchecked or INVALID row column is answered as a VALID one");
    }
    Managed<uint64_t> ids(2);
    Managed<uint8_t> mask(2);
    Managed<cugeo_geometry_cuda_region_intersects_control> control(1);
    const cugeo_geometry_cuda_region_intersects_request request{0, 0, 2};
    auto unknown = rows.view;
    unknown.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID + 1;
    expect(cugeo_geometry_cuda_cpp_region_intersects_launch(&literal.view, &unknown, &request, ids.data,
                                               mask.data, control.data, nullptr) ==
               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "an unknown assurance tag was accepted");
    auto stale = rows.view;
    ++stale.identity.assurance_hi;
    expect(cugeo_geometry_cuda_cpp_region_intersects_launch(&literal.view, &stale, &request, ids.data,
                                               mask.data, control.data, nullptr) ==
               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "stale VALID assurance was accepted");
    auto mismatched = rows.view;
    mismatched.identity.srid = 4326;
    rejected = run(literal.view, mismatched);
    expect(rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_CRS_MISMATCH &&
               rejected.control.error_row == 0 &&
               rejected.mask == std::vector<uint8_t>({0, 0}),
           "present-row CRS mismatch was accepted");

    HostRegions absent_host({null_polygon(), null_polygon()});
    DeviceRegions absent(absent_host);
    absent.view.identity.srid = 4326;
    rejected = run(literal.view, absent.view);
    expect(rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK &&
               rejected.mask == std::vector<uint8_t>({0, 0}),
           "strict NULL evaluation incorrectly raised a CRS error");

    HostRegions zero_host(std::vector<Row>{});
    DeviceRegions zero(zero_host);
    zero.view.identity.srid = 4326;
    Managed<cugeo_geometry_cuda_region_intersects_control> zero_control(1);
    const cugeo_geometry_cuda_region_intersects_request zero_request{0, 0, 0};
    expect(cugeo_geometry_cuda_cpp_region_intersects_launch(&literal.view, &zero.view, &zero_request,
                                               nullptr, nullptr, zero_control.data,
                                               nullptr) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "zero-row request was rejected before strict CRS evaluation");
    checked(cudaDeviceSynchronize(), "zero-row cudaDeviceSynchronize");
    expect(zero_control[0].error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK,
           "zero-row request raised a CRS error");

    HostRegions empty_host({empty_polygon()});
    DeviceRegions empty(empty_host);
    empty.view.identity.srid = 4326;
    rejected = run(literal.view, empty.view);
    expect(rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_CRS_MISMATCH &&
               rejected.control.error_row == 0 &&
               rejected.mask == std::vector<uint8_t>({0}),
           "present empty-row CRS mismatch was skipped");

    literal.families[0] = 6;
    rejected = run(literal.view, rows.view);
    expect(rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_LITERAL &&
               rejected.mask == std::vector<uint8_t>({0, 0}),
           "MultiPolygon literal was accepted by Polygon-only capability");
    literal.families[0] = 3;
    literal.states[0] = CUGEO_GEOMETRY_CUDA_EMPTY;
    rejected = run(literal.view, rows.view);
    expect(rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_LITERAL &&
               rejected.mask == std::vector<uint8_t>({0, 0}),
           "empty literal was accepted");

    // The exact expansion has a deliberately bounded numeric envelope. It
    // declines finite inputs whose coordinate differences overflow instead of
    // turning an indeterminate orientation into a boundary contact.
    HostRegions extreme_literal_host({polygon({{-1.0e308, -1.0e308},
                                               {1.0e308, 1.0e308},
                                               {1.0e308, -1.0e308},
                                               {-1.0e308, -1.0e308}})});
    HostRegions extreme_rows_host(
        {polygon(rectangle(-1.0, -1.0, 1.0, 1.0))});
    DeviceRegions extreme_literal(extreme_literal_host), extreme_rows(extreme_rows_host);
    rejected = run(extreme_literal.view, extreme_rows.view);
    expect(rejected.control.error == CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_NUMERIC &&
               rejected.control.error_row == 0 && rejected.mask == std::vector<uint8_t>({0}),
           "unsupported exact-orientation envelope did not fail closed");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 1) {
            expect(argc == 2 && std::string(argv[1]) == "--drop-image-context", "unknown control");
            image_point_cases(false);
            return 0;
        }
        expect(cugeo_geometry_cuda_cpp_region_intersects_ready() == cudaSuccess,
               "region Intersects kernels are not ready");
        contract_cases();
        literal_hole_cases();
        mixed_family_cases();
        collapsed_ring_point_cases();
        image_point_cases();
        singleton_family_cases();
        ordered_singleton_cases();
        donor_shape_bruteforce_differential();
        pruning_equivalence_cases();
        ring_closure_cases();
        geos_oracle_regressions();
        rejection_cases();
        std::cout << "region/region Intersects boundary, holes, MultiPolygon, row identity, "
                     "differential, bbox pruning equivalence, ring closure, and fail-closed "
                     "contracts pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
