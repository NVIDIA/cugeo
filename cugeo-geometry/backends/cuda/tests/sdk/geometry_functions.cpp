// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "centroid_tolerance.hpp"

#include "geometry_spans.hpp"
#include "tests/geometry/exact_area.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + what);
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);

    return value;
}

void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
}

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t value) {
    cugeo_geometry_cuda_geometry_identity result{};
    result.hi = result.assurance_hi = value;
    result.lo = result.assurance_lo = value + 1;
    result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.srid = 4326;
    return result;
}

using cugeo::geometry::cuda::test_support::Device;

// Read on `stream`: a lease's view is read on its consumer stream, ordered
// before the release that synchronizes that stream.
template <class T>
std::vector<T> download(const void* pointer, std::size_t count, cudaStream_t stream) {
    std::vector<T> host(count);
    if (!count) return host;
    cuda(cudaMemcpyAsync(host.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
         "download");
    cuda(cudaStreamSynchronize(stream), "download sync");
    return host;
}

struct Geometry {
    cugeo_geometry_cuda_geometry* value{};
    Geometry() = default;
    Geometry(Geometry&& other) noexcept : value(other.value) { other.value = nullptr; }
    Geometry(const Geometry&) = delete;
    ~Geometry() { cugeo_geometry_cuda_geometry_release(value); }
};

// One geometry's storage copied to the host.
struct Storage {
    std::uint32_t kind{};
    std::uint64_t rows{};
    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, families, dimensions;
    std::vector<std::uint64_t> row_parts, part_rings, ring_coordinates;
    // Row `row`'s XY vertices (region layout) or its point.
    std::vector<std::pair<double, double>> vertices(std::uint64_t row) const {
        std::vector<std::pair<double, double>> out;
        if (kind == CUGEO_GEOMETRY_CUDA_POINT) {
            out.emplace_back(coordinates[4 * row], coordinates[4 * row + 1]);
            return out;
        }
        const auto first = ring_coordinates[part_rings[row_parts[row]]];
        const auto last = ring_coordinates[part_rings[row_parts[row + 1]]];
        for (auto v = first; v < last; ++v)
            out.emplace_back(coordinates[4 * v], coordinates[4 * v + 1]);
        return out;
    }
};

// A region row for cugeo_geometry_cuda_geometry_upload and cugeo_geometry_cuda_geometry_fill_device: its
// family and parts, a part its sequences (none for a ringless part), a
// sequence its XY vertices.
using Ring = std::vector<std::pair<double, double>>;
using Part = std::vector<Ring>;
struct RegionRow {
    std::uint8_t family;
    std::vector<Part> parts;
};

// XY region rows laid out on the host, each NONEMPTY exactly when it holds a
// vertex.
struct HostRegion {
    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, families, dimensions;
    std::vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};

    explicit HostRegion(const std::vector<RegionRow>& rows) {
        for (const auto& row : rows) {
            const auto first = coordinates.size();
            families.push_back(row.family);
            dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            for (const auto& part : row.parts) {
                for (const auto& ring : part) {
                    for (auto [x, y] : ring) coordinates.insert(coordinates.end(), {x, y, 0, 0});
                    ring_coordinates.push_back(coordinates.size() / 4);
                }
                part_rings.push_back(ring_coordinates.size() - 1);
            }
            row_parts.push_back(part_rings.size() - 1);
            states.push_back(coordinates.size() > first ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY);
        }
    }
    cugeo_geometry_cuda_geometry_desc desc() const {
        auto desc = descriptor<cugeo_geometry_cuda_geometry_desc>();
        desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
        desc.rows = states.size();
        desc.parts = part_rings.size() - 1;
        desc.rings = ring_coordinates.size() - 1;
        desc.vertices = coordinates.size() / 4;
        desc.coordinate_stride_bytes = 32;
        desc.coordinates = coordinates.empty() ? nullptr : coordinates.data();
        desc.coordinates_bytes = coordinates.size() * sizeof(double);
        desc.states = states.data();
        desc.families = families.data();
        desc.dimensions = dimensions.data();
        desc.states_bytes = desc.families_bytes = desc.dimensions_bytes = states.size();
        desc.row_parts = row_parts.data();
        desc.row_parts_bytes = row_parts.size() * 8;
        desc.part_rings = part_rings.data();
        desc.part_rings_bytes = part_rings.size() * 8;
        desc.ring_coordinates = ring_coordinates.data();
        desc.ring_coordinates_bytes = ring_coordinates.size() * 8;
        desc.identity = identity(300);
        return desc;
    }
};

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_context* context{};
    CUcontext native{};
    int32_t ordinal{};
    cudaStream_t stream{};

    Fixture() {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = UINT64_C(512) * 1024 * 1024;

        options.host_output_bytes = UINT64_C(64) * 1024 * 1024;
        options.output_rows = UINT64_C(1) << 20;
        options.point_tile = 128;
        options.work_per_launch = 128;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic), diagnostic);
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    }
    ~Fixture() {
        cudaStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
    }

    // A WKT column (nullopt = NULL) decoded with CUGEO_GEOMETRY_CUDA_ANY.
    Geometry decode(const std::vector<std::optional<std::string>>& rows) {
        std::string chars;
        std::vector<std::int32_t> offsets{0};
        std::vector<std::uint8_t> validity((rows.size() + 7) / 8, 0);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (rows[i]) {
                chars += *rows[i];
                validity[i / 8] |= std::uint8_t(1u << (i % 8));
            }
            offsets.push_back(std::int32_t(chars.size()));
        }
        Device d_chars(chars.size()), d_offsets(offsets.size() * 4), d_validity(validity.size());
        // Uploaded on the producer stream: the SDK orders its reads after
        // that stream only, and a pageable cudaMemcpy may return before its
        // copy lands.
        cuda(cudaMemcpyAsync(d_chars.pointer, chars.data(), chars.size(), cudaMemcpyHostToDevice,
                             stream),
             "up");
        cuda(cudaMemcpyAsync(d_offsets.pointer, offsets.data(), offsets.size() * 4,
                             cudaMemcpyHostToDevice, stream),
             "up");
        cuda(cudaMemcpyAsync(d_validity.pointer, validity.data(), validity.size(),
                             cudaMemcpyHostToDevice, stream),
             "up");
        auto input = descriptor<cugeo_geometry_cuda_cuda_wkt_column_desc>();
        input.kind = CUGEO_GEOMETRY_CUDA_ANY;
        input.rows = rows.size();
        input.chars = static_cast<const std::uint8_t*>(d_chars.pointer);
        input.chars_bytes = chars.size();
        input.offsets = d_offsets.pointer;
        input.offsets_bytes = offsets.size() * 4;
        input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
        input.validity = static_cast<const std::uint8_t*>(d_validity.pointer);
        input.validity_bytes = validity.size();
        input.identity = identity(100);
        input.cuda_context = native;
        input.device_ordinal = ordinal;
        input.producer_stream = reinterpret_cast<CUstream>(stream);
        Geometry out;
        cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_decode_wkt_device(context, &input, &out.value, &stats, &diagnostic),
              diagnostic);
        return out;
    }

    template <class T>
    cugeo_geometry_cuda_status measure(cugeo_geometry_cuda_geometry* geometry, std::uint32_t kind, std::uint64_t rows,
                         std::vector<T>& values, std::vector<std::uint8_t>& valid,
                         std::vector<std::uint8_t> const* selected = nullptr,
                         std::uint32_t flags = 0) {
        Device d_values(rows * sizeof(T)), d_valid(rows);
        Device d_selected(selected ? selected->size() : 0);
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
        if (selected != nullptr) {
            cuda(cudaMemcpyAsync(d_selected.pointer, selected->data(), selected->size(),
                                 cudaMemcpyHostToDevice, stream), "upload selection");
            request.selected = static_cast<std::uint8_t const*>(d_selected.pointer);
            request.selected_bytes = selected->size();
        }
        request.measure = kind;
        request.flags = flags;
        request.values = d_values.pointer;
        request.values_bytes = rows * sizeof(T);
        request.valid = static_cast<std::uint8_t*>(d_valid.pointer);
        request.valid_bytes = rows;
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        const auto status =
            cugeo_geometry_cuda_geometry_measure_device(context, geometry, &request, nullptr, &diagnostic);
        if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return status;
        values = download<T>(d_values.pointer, rows, stream);
        valid = download<std::uint8_t>(d_valid.pointer, rows, stream);
        return status;
    }

    cugeo_geometry_cuda_status derive(cugeo_geometry_cuda_geometry* geometry, std::uint32_t operation, Geometry& out,
                        double distance = 0.0, std::uint32_t quadrant_segments = 0,
                        std::vector<std::uint8_t> const* selected = nullptr,
                        std::uint32_t flags = 0, cugeo_geometry_cuda_stats* stats = nullptr) {
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
        Device d_selected(selected ? selected->size() : 0);
        if (selected != nullptr) {
            cuda(cudaMemcpyAsync(d_selected.pointer, selected->data(), selected->size(),
                                 cudaMemcpyHostToDevice, stream),
                 "upload selection");
            request.selected = static_cast<std::uint8_t const*>(d_selected.pointer);
            request.selected_bytes = selected->size();
        }
        request.operation = operation;
        request.flags = flags;
        request.distance = distance;
        request.quadrant_segments = quadrant_segments;
        const auto bound = info(geometry).identity;
        request.identity = identity(200);
        request.identity.srid = bound.srid;
        request.identity.srid_mode = bound.srid_mode;
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        return cugeo_geometry_cuda_geometry_derive_device(context, geometry, &request, &out.value, stats,
                                            &diagnostic);
    }

    // XY region rows uploaded from the host.
    Geometry upload(const std::vector<RegionRow>& rows) {
        const HostRegion host(rows);
        const auto desc = host.desc();
        Geometry out;
        check(cugeo_geometry_cuda_geometry_upload(context, &desc, &out.value, &diagnostic), diagnostic);
        return out;
    }

    // A geometry of `source`'s shape and row evidence filled from its spans,
    // host or device.
    Geometry fill(cugeo_geometry_cuda_geometry_desc source) {
        const auto producer = reinterpret_cast<CUstream>(stream);
        const auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(
            source, cugeo::geometry::cuda::sdk_test::row_evidence(source, producer), native, producer,
            ordinal);
        Geometry out;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_fill_device(context, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                         &source, &out.value, &stats, &diagnostic),
              diagnostic);
        return out;
    }

    // XY region rows filled from the host.
    Geometry fill(const std::vector<RegionRow>& rows) {
        const HostRegion host(rows);
        return fill(host.desc());
    }

    // ST_Point(x, y) rows as owned CUGEO_GEOMETRY_CUDA_WKB storage (SRID 0).
    Geometry construct_points(const std::vector<double>& x, const std::vector<double>& y) {
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
        request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;
        request.rows = x.size();
        Device d_x(x.size() * 8), d_y(y.size() * 8);
        const std::vector<double>* host[2] = {&x, &y};
        Device* device[2] = {&d_x, &d_y};
        for (int a = 0; a < 2; ++a) {
            cuda(cudaMemcpyAsync(device[a]->pointer, host[a]->data(), x.size() * 8,
                                 cudaMemcpyHostToDevice, stream),
                 "up");
            auto& column = request.ordinates[a];
            column = descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
            column.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
            column.length = x.size();
            column.values_bytes = x.size() * 8;
            column.values = static_cast<const double*>(device[a]->pointer);
        }
        request.identity = identity(100);
        request.identity.srid = 0;
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        Geometry out;
        check(cugeo_geometry_cuda_geometry_construct_device(context, &request, &out.value, nullptr, &diagnostic),
              diagnostic);
        return out;
    }

    cugeo_geometry_cuda_geometry_info info(cugeo_geometry_cuda_geometry* geometry) {
        auto result = descriptor<cugeo_geometry_cuda_geometry_info>();
        check(cugeo_geometry_cuda_geometry_get_info(context, geometry, &result, &diagnostic), diagnostic);
        return result;
    }

    Storage storage(cugeo_geometry_cuda_geometry* geometry) {
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo_geometry_cuda_device_lease* lease{};
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, reinterpret_cast<CUstream>(stream),
                                                   &view, &lease, &diagnostic),
              diagnostic);
        const auto& g = view.geometry;
        Storage out;
        out.kind = g.kind;
        out.rows = g.rows;
        out.coordinates = download<double>(g.coordinates, g.coordinates_bytes / 8, stream);
        out.states = download<std::uint8_t>(g.states, g.states_bytes, stream);
        out.dimensions = download<std::uint8_t>(g.dimensions, g.dimensions_bytes, stream);
        if (g.kind == CUGEO_GEOMETRY_CUDA_REGION) {
            out.families = download<std::uint8_t>(g.families, g.families_bytes, stream);
            out.row_parts = download<std::uint64_t>(g.row_parts, g.row_parts_bytes / 8, stream);
            out.part_rings = download<std::uint64_t>(g.part_rings, g.part_rings_bytes / 8, stream);
            out.ring_coordinates =
                download<std::uint64_t>(g.ring_coordinates, g.ring_coordinates_bytes / 8, stream);
        }
        check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic);
        return out;
    }
};

const std::vector<std::optional<std::string>> kRows = {
    "POLYGON((0 0,4 0,4 4,0 4,0 0),(1 1,1 2,2 2,2 1,1 1))",
    "MULTIPOLYGON(((10 10,11 10,11 11,10 11,10 10)),((20 20,22 20,22 22,20 22,20 20),"
    "(20.5 20.5,20.5 21,21 21,21 20.5,20.5 20.5)))",
    std::nullopt,
    "POLYGON EMPTY",
    "LINESTRING(0 0,3 4,3 10)",
    "MULTIPOINT((0 0),(2 2),(2 2))",
    "POINT(5 -3)",
    "POLYGON((0 0,2 0,2 0,0 0))",
    "MULTILINESTRING((0 0,1 0),(5 5,5 5))",
    "POLYGON((-111.5 35.1,-111.2 35.1,-111.2 35.9,-111.5 35.1))",
    "LINESTRING(1 1,1 5)",
    "POINT EMPTY",
    "MULTIPOLYGON(((0.1 0.2,3.7 0.3,3.9 2.9,0.2 3.1,0.1 0.2),(1 1,2 1,2 2,1 1)),"
    "((5.5 5.25,7.125 5.5,6.0625 7.75,5.5 5.25)))",
};

// The SQL spatial extension 3.6.4: ST_X/ST_Y(ST_Centroid(g)) (NaN = POINT EMPTY, NULL row skipped).
const double kNull = -1e300;
const double kEmpty = NAN;
const double kCentroids[][2] = {
    {2.033333333333333, 2.033333333333333},
    {18.80263157894737, 18.80263157894737},
    {kNull, kNull},
    {kEmpty, kEmpty},
    {2.3181818181818183, 4.7272727272727275},
    {1.3333333333333333, 1.3333333333333333},
    {5, -3},
    {1, 0},
    {0.5, 0},
    {-111.3, 35.36666666666667},
    {1, 3},
    {kEmpty, kEmpty},
    {2.6849621345863093, 2.4184714413753765},
};

// Pinned SQL answers for kRows. Lengths are exact; decimal area rows 9 and 12
// allow 2B (contracts/geometry-functions.md, "Area").
const double kLengths[] = {0, 0, 0, 0, 11, 0, 0, 0, 1, 0, 4, 0, 0};
const std::int32_t kNPoints[] = {10, 15, 0, 0, 3, 3, 1, 4, 4, 4, 2, 0, 13};
const std::uint8_t kFamilies[] = {3, 6, 0, 3, 2, 4, 1, 3, 5, 3, 2, 1, 6};
const double kBoxes[][4] = {
    {0, 0, 4, 4},          {10, 10, 22, 22},  {0, 0, 0, 0},           {0, 0, 0, 0},
    {0, 0, 3, 10},         {0, 0, 2, 2},      {5, -3, 5, -3},         {0, 0, 2, 0},
    {0, 0, 5, 5},          {-111.5, 35.1, -111.2, 35.9},              {1, 1, 1, 5},
    {0, 0, 0, 0},          {0.1, 0.2, 7.125, 7.75},
};
const double kAreas[] = {15, 4.75, 0, 0, 0, 0, 0, 0, 0, 0x1.eb851eb851e48p-4, 0, 0,
                         0x1.7030a3d70a3d7p+3};

struct XY {
    double x, y;
};
using Polygons = std::vector<std::vector<std::vector<XY>>>;

// Row `row` of a region-layout storage as polygons of XY rings.
Polygons polygons_of(const Storage& s, std::uint64_t row) {
    Polygons out;
    for (auto part = s.row_parts[row]; part < s.row_parts[row + 1]; ++part) {
        out.emplace_back();
        for (auto ring = s.part_rings[part]; ring < s.part_rings[part + 1]; ++ring) {
            out.back().emplace_back();
            for (auto v = s.ring_coordinates[ring]; v < s.ring_coordinates[ring + 1]; ++v)
                out.back().back().push_back({s.coordinates[4 * v], s.coordinates[4 * v + 1]});
        }
    }
    return out;
}

// `area` within 2 B of the reference's (contracts/geometry-functions.md
// AREA) and within B of the exact area of the same polygons.
bool area_within(double area, double reference, const Polygons& polygons) {
    const long double b = exact_area::bound(polygons);
    return !std::signbit(area) && std::fabs((long double)area - reference) <= 2 * b &&
           std::fabs((long double)area - exact_area::of(polygons)) <= b;
}

void measures(Fixture& f) {
    auto geometry = f.decode(kRows);
    const std::size_t rows = kRows.size();
    std::vector<double> areas;
    std::vector<std::uint8_t> valid;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, rows, areas, valid),
          f.diagnostic);
    const auto stored = f.storage(geometry.value);
    for (std::size_t i = 0; i < rows; ++i) {
        expect(valid[i] == (i != 2), "area validity of row " + std::to_string(i));
        if (i == 2) continue;
        const bool exact = i != 9 && i != 12;
        expect(exact ? areas[i] == kAreas[i] && !std::signbit(areas[i])
                     : area_within(areas[i], kAreas[i], polygons_of(stored, i)),
               "area of row " + std::to_string(i) + " against PostGIS's");
    }
    std::vector<double> lengths;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH, rows, lengths, valid),
          f.diagnostic);
    for (std::size_t i = 0; i < rows; ++i) {
        expect(valid[i] == (i != 2), "length validity of row " + std::to_string(i));
        if (i == 2) continue;
        expect(lengths[i] == kLengths[i] && !std::signbit(lengths[i]),
               "length of row " + std::to_string(i) + " is PostGIS's exact value");
    }
    auto polygonal = f.decode({kRows[0], kRows[1], kRows[2], kRows[3], kRows[4], kRows[6], kRows[7]});
    const double perimeters[] = {20, 14, 0, 0, 0, 0, 4};
    check(f.measure(polygonal.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER, std::size(perimeters), lengths, valid),
          f.diagnostic);
    for (std::size_t i = 0; i < std::size(perimeters); ++i) {
        expect(valid[i] == (i != 2), "perimeter validity of row " + std::to_string(i));
        if (i != 2) expect(lengths[i] == perimeters[i], "rectangular boundary length of row " + std::to_string(i));
    }
    const std::vector<std::uint8_t> selected{0, 1, 1, 0, 1, 0, 1};
    check(f.measure(polygonal.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER, std::size(perimeters),
                    lengths, valid, &selected), f.diagnostic);
    for (std::size_t i = 0; i < std::size(perimeters); ++i) {
        const bool defined = selected[i] && i != 2;
        expect(valid[i] == defined && lengths[i] == (defined ? perimeters[i] : 0),
               "selected perimeter of row " + std::to_string(i));
    }
    std::ostringstream ring;
    ring << "POLYGON((";
    for (unsigned edge = 0; edge < 4; ++edge) {
        for (unsigned k = 0; k < 16; ++k) {
            const double along = k / 8.0;
            const double x = edge == 0 ? along : edge == 1 ? 2. : edge == 2 ? 2. - along : 0.;
            const double y = edge == 0 ? 0. : edge == 1 ? along : edge == 2 ? 2. : 2. - along;
            if (edge || k) ring << ',';
            ring << x << ' ' << y;
        }
    }
    ring << ",0 0))";
    auto long_boundary = f.decode({ring.str()});
    check(f.measure(long_boundary.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER, 1, lengths, valid),
          f.diagnostic);
    expect(valid[0] && lengths[0] == 8., "subdivided square boundary across warp tiles");
    std::vector<std::int32_t> counts;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, rows, counts, valid),
          f.diagnostic);
    for (std::size_t i = 0; i < rows; ++i)
        expect(valid[i] == (i != 2) && (i == 2 || counts[i] == kNPoints[i]),
               "npoints of row " + std::to_string(i));
    std::vector<std::uint8_t> types;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE, rows, types, valid),
          f.diagnostic);
    for (std::size_t i = 0; i < rows; ++i)
        expect(valid[i] == (i != 2) && (i == 2 || types[i] == kFamilies[i]),
               "type of row " + std::to_string(i));
    for (std::uint32_t k = 0; k < 4; ++k) {
        std::vector<double> ordinate;
        check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN + k, rows, ordinate, valid),
              f.diagnostic);
        for (std::size_t i = 0; i < rows; ++i) {
            const bool defined = i != 2 && i != 3 && i != 11;
            expect(valid[i] == defined && (!defined || ordinate[i] == kBoxes[i][k]),
                   "box ordinate " + std::to_string(k) + " of row " + std::to_string(i));
        }
    }
    // BOX: the four ordinates of one pass, plane k at element k * rows.
    struct Planes {
        double value[4];
    };
    std::vector<Planes> planes;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX, rows, planes, valid),
          f.diagnostic);
    auto const* box = planes.front().value;
    for (std::size_t i = 0; i < rows; ++i) {
        const bool defined = i != 2 && i != 3 && i != 11;
        expect(valid[i] == defined, "box validity of row " + std::to_string(i));
        for (std::size_t k = 0; defined && k < 4; ++k) {
            expect(box[k * rows + i] == kBoxes[i][k] &&
                       std::signbit(box[k * rows + i]) == std::signbit(kBoxes[i][k]),
                   "box plane " + std::to_string(k) + " of row " + std::to_string(i));
        }
    }
    std::vector<std::uint8_t> const first_only = [&] {
        std::vector<std::uint8_t> selected(rows, 0);
        selected[0] = 1;
        return selected;
    }();
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX, rows, planes, valid, &first_only),
          f.diagnostic);
    for (std::size_t i = 0; i < rows; ++i) {
        expect(valid[i] == (i == 0), "unselected box row " + std::to_string(i) + " is invalid");
    }
    expect(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX, rows, areas, valid) ==
               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "one binary64 per row is no box span");
    // Width and extent are checked.
    std::vector<double> wrong;
    expect(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, rows, wrong, valid) ==
               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "an 8-byte span for int32 counts is a descriptor error");
}

// Captured Presto ST_NumPoints (tests/fixtures/presto_scalar_oracle/generate.py).
const std::int32_t kNPointsOmitted[] = {8, 12, 0, 0, 3, 3, 1, 3, 4, 3, 2, 0, 10};

void npoints_ring_closures(Fixture& f) {
    auto geometry = f.decode(kRows);
    const auto rows = kRows.size();
    std::vector<std::int32_t> counts;
    std::vector<std::uint8_t> valid;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, rows, counts, valid, nullptr,
                    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES),
          f.diagnostic);
    for (std::size_t i = 0; i < rows; ++i)
        expect(valid[i] == (i != 2) && (i == 2 || counts[i] == kNPointsOmitted[i]),
               "npoints without ring closures of row " + std::to_string(i));
    std::vector<std::uint8_t> selected(rows, 1);
    selected[0] = selected[12] = 0;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, rows, counts, valid, &selected,
                    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES),
          f.diagnostic);
    for (std::size_t i = 0; i < rows; ++i) {
        const bool defined = selected[i] && i != 2;
        expect(valid[i] == defined && counts[i] == (defined ? kNPointsOmitted[i] : 0),
               "selected npoints without ring closures of row " + std::to_string(i));
    }
    struct Case {
        std::optional<std::string> wkt;
        std::int32_t counted, omitted;
    };
    const std::vector<std::vector<Case>> columns = {
        {{"POINT(1 2)", 1, 1}, {"POINT EMPTY", 0, 0}, {std::nullopt, 0, 0}},
        {{"POLYGON EMPTY", 0, 0},
         {"POLYGON((0 0,8 0,0 8,0 0))", 4, 3},
         {"POLYGON((0 0,8 0,0 8,0 0),(1 1,1 2,2 1,1 1))", 8, 6},
         {std::nullopt, 0, 0}},
    };
    for (const auto& column : columns) {
        std::vector<std::optional<std::string>> wkt;
        for (const auto& c : column) wkt.push_back(c.wkt);
        auto table = f.decode(wkt);
        for (std::uint32_t flags : {0u, std::uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES)}) {
            check(f.measure(table.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, wkt.size(), counts, valid,
                            nullptr, flags),
                  f.diagnostic);
            for (std::size_t i = 0; i < wkt.size(); ++i) {
                const auto& c = column[i];
                const auto name = c.wkt.value_or("NULL") + " under flags " + std::to_string(flags);
                expect(valid[i] == c.wkt.has_value() &&
                           (!c.wkt || counts[i] == (flags ? c.omitted : c.counted)),
                       "npoints of " + name);
            }
        }
    }
    std::vector<double> areas;
    expect(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, rows, areas, valid, nullptr,
                     CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "the ring-closure flag on AREA is a descriptor error");
    expect(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, rows, counts, valid, nullptr,
                     2u) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "an unknown measure flag is a descriptor error");
}

std::string ten_thousandths(long long value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%s%lld.%04lld", value < 0 ? "-" : "",
                  std::llabs(value) / 10000, std::llabs(value) % 10000);
    return text;
}

// A closed ring of n vertices around the square [0, side]^2 offset by
// (x0, y0), in ten-thousandths: vertex i at 4 side i / n along the
// perimeter, moved inward by (i seed mod 13) 7.
std::string square_ring(long long x0, long long y0, long long side, int n, int seed) {
    std::string text = "(", first;
    for (int i = 0; i < n; ++i) {
        const long long p = 4 * side * i / n, along = p % side, inset = (i * seed % 13) * 7LL;
        long long x = inset, y = side - along;
        switch (p / side) {
            case 0: x = along, y = inset; break;
            case 1: x = side - inset, y = along; break;
            case 2: x = side - along, y = side - inset; break;
        }
        const std::string point = ten_thousandths(x0 + x) + " " + ten_thousandths(y0 + y);
        if (i == 0) first = point;
        text += point + ",";
    }
    return text + first + ")";
}

// Decimal rings allow B against the exact area and 2B against pinned SQL ST_Area.
void postgis_area_tolerance(Fixture& f) {
    const std::vector<std::optional<std::string>> rows = {
        "POLYGON(" + square_ring(5000000000LL, 41000000000LL, 2000000, 1000, 3) + ")",
        "POLYGON(" + square_ring(-1115000, 351000, 3000, 37, 5) + ")",
        "POLYGON(" + square_ring(0, 0, 100000, 64, 7) + "," +
            square_ring(20000, 20000, 30000, 33, 11) + ")",
        "MULTIPOLYGON((" + square_ring(-1115000, 351000, 3000, 37, 5) + "),(" +
            square_ring(-1110000, 351000, 4000, 129, 2) + "))",
    };
    const std::uint64_t postgis[] = {0x40e38794afc973a4ull, 0x3fb5bd4fc1b43fd4ull,
                                     0x4056bb2eaf8b1d81ull, 0x3fce81f3a0204679ull};
    auto geometry = f.decode(rows);
    std::vector<double> areas;
    std::vector<std::uint8_t> valid;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, rows.size(), areas, valid),
          f.diagnostic);
    const auto stored = f.storage(geometry.value);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        double reference;
        std::memcpy(&reference, &postgis[i], sizeof(reference));
        expect(valid[i] && area_within(areas[i], reference, polygons_of(stored, i)),
               "area of decimal row " + std::to_string(i) + " against PostGIS's");
    }
}

// Intermediate differences or cross products overflow. The exact area rounds
// to finite, +inf, +0 and +inf; the pinned oracle returns +inf and three NaNs.
void overflowing_differences(Fixture& f) {
    const std::string m = "1.7976931348623157e308";
    char flat[256];
    const double s = 0x1p950;
    std::snprintf(flat, sizeof(flat), "POLYGON((0 0,%.17g %.17g,%.17g %.17g,%.17g %.17g,0 0))",
                  s, s, 7 * s, 7 * s, 0.2 * s, 0.2 * s);
    const std::vector<std::optional<std::string>> rows = {
        "POLYGON((-" + m + " 0," + m + " 0,0 1e-300,-" + m + " 0))",
        "POLYGON((-" + m + " 0," + m + " 0," + m + " " + m + ",-" + m + " 0))",
        std::string(flat),
        "POLYGON((-1e300 -1e300,1e300 -1e300,1e300 1e300,-1e300 1e300,-1e300 -1e300),"
        "(-5e299 -5e299,5e299 -5e299,5e299 5e299,-5e299 5e299,-5e299 -5e299))",
    };
    auto geometry = f.decode(rows);
    std::vector<double> areas;
    std::vector<std::uint8_t> valid;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, rows.size(), areas, valid),
          f.diagnostic);
    const auto stored = f.storage(geometry.value);
    const double finite = exact_area::of(polygons_of(stored, 0));
    expect(valid[0] && std::isfinite(finite) &&
               std::fabs(areas[0] - finite) <= 0x1p-40 * finite,
           "a finite area whose ordinate differences overflow");
    expect(valid[1] && std::isinf(exact_area::of(polygons_of(stored, 1))) &&
               areas[1] == INFINITY,
           "an area beyond binary64 is +inf");
    expect(valid[2] && exact_area::of(polygons_of(stored, 2)) == 0 && std::isfinite(areas[2]) &&
               areas[2] <= exact_area::bound(polygons_of(stored, 2)),
           "a flat ring at 2^950 has a finite area within B of 0");
    expect(valid[3] && std::isinf(exact_area::of(polygons_of(stored, 3))) &&
               areas[3] == INFINITY,
           "a shell and hole whose areas and difference exceed binary64 give +inf");
}

// Rectangles (0 0, s 0, s h, 0 h) of s = 2^512 a and h = 2^512 b whose
// exact area s h lies near 2^1024, where a row's rounded area exceeds
// binary64 before its bound decides whether the exact area does: beyond
// 2^1024 - 2^970 the area is +inf, else finite and within B of the exact.
// From the top: 20 ulps of 2^1024 above it, 2^968 below it, between the
// largest finite binary64 and 2^1024 - 2^970 (rounding to the largest
// finite), the largest finite binary64 itself, and 10 of its ulps below it.
// The last row is a 2^512 x 2^513 rectangle less a hole of area
// 2^1024 (1 + 2^-53 - 2^-105): the difference lies between the largest
// finite binary64 and 2^1024 - 2^970, though the hole's area rounds to
// 2^1024 and the shell's 2^1025 less that is 2^1024.
void near_overflow_rectangles(Fixture& f) {
    const double i = 41943040 * 0x1p-52;
    const struct {
        double a, b;
        bool beyond;
    } cases[] = {{1, 1 + 20 * 0x1p-52, true},
                 {1 + 0x1p-28, 1 - 0x1p-28, true},
                 {1 + i, 1 - i, false},
                 {1, 1 - 0x1p-53, false},
                 {1, 1 - 20 * 0x1p-53, false}};
    std::vector<std::optional<std::string>> rows;
    for (const auto& c : cases) {
        char wkt[256];
        const double s = 0x1p512 * c.a, h = 0x1p512 * c.b;
        std::snprintf(wkt, sizeof(wkt), "POLYGON((0 0,%.17g 0,%.17g %.17g,0 %.17g,0 0))", s, s,
                      h, h);
        rows.push_back(std::string(wkt));
    }
    char holed[512];
    const double s = 0x1p512, w = 0x1.0000000000001p511, h = 0x1.fffffffffffffp512;
    std::snprintf(holed, sizeof(holed),
                  "POLYGON((0 0,%.17g 0,%.17g %.17g,0 %.17g,0 0),(0 0,0 %.17g,%.17g %.17g,%.17g "
                  "0,0 0))",
                  s, s, 2 * s, 2 * s, h, w, h, w);
    rows.push_back(std::string(holed));
    auto geometry = f.decode(rows);
    std::vector<double> areas;
    std::vector<std::uint8_t> valid;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, rows.size(), areas, valid),
          f.diagnostic);
    const auto stored = f.storage(geometry.value);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto polygons = polygons_of(stored, r);
        const double exact = exact_area::of(polygons);
        const std::string name = "near-overflow rectangle " + std::to_string(r);
        const bool beyond = r < std::size(cases) && cases[r].beyond;
        expect(std::isinf(exact) == beyond, name + " lies on its side of binary64");
        expect(valid[r] && (beyond
                                ? areas[r] == INFINITY
                                : std::isfinite(areas[r]) &&
                                      std::fabs((long double)areas[r] - exact) <=
                                          exact_area::bound(polygons)),
               name + ": +inf beyond binary64, else within B of the exact area");
    }
}

// Thin triangles (x0 y0, x1 y1, x2 y2) whose exact area is
// 2^1024 - 2^970 - 2^866, which rounds to the largest finite binary64, but
// whose double-double measurement exceeds it by 2^920 and by 2^924, so
// that the area rounds beyond binary64 without the bound proving an
// overflow: the area is finite and within B of the exact. The first excess
// lies within the bound's fixed slack, the second only within the ring's
// own error bound. Each starts at its smallest x and runs counterclockwise,
// the order the hull of its points takes (grouped_point_hull's
// hull_uncertified_overflow_triangles).
void uncertified_overflow_triangles(Fixture& f) {
    const double triangles[][6] = {
        {0x1.1d495e4ab73dap+410, -0x1.1d495e4ab73d8p+411, 0x1.66288292f6c5fp+515,
         0x1.4cebbeb6849d0p+517, 0x1.65288292f6c5fp+515, 0x1.4d6bbeb6849d0p+517},
        {0x1.aa021527e22e6p+410, -0x1.aa021527e22e4p+411, 0x1.7c08e3fef8317p+515,
         0x1.41fb8e0083e74p+517, 0x1.7b08e3fef8317p+515, 0x1.427b8e0083e74p+517}};
    std::vector<std::optional<std::string>> rows;
    for (const auto& t : triangles) {
        char wkt[256];
        std::snprintf(wkt, sizeof(wkt),
                      "POLYGON((%.17g %.17g,%.17g %.17g,%.17g %.17g,%.17g %.17g))", t[0], t[1],
                      t[2], t[3], t[4], t[5], t[0], t[1]);
        rows.push_back(std::string(wkt));
    }
    auto geometry = f.decode(rows);
    std::vector<double> areas;
    std::vector<std::uint8_t> valid;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, rows.size(), areas, valid),
          f.diagnostic);
    const auto stored = f.storage(geometry.value);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto polygons = polygons_of(stored, r);
        const double exact = exact_area::of(polygons);
        const std::string name = "uncertified overflow triangle " + std::to_string(r);
        expect(exact == DBL_MAX, name + "'s exact area rounds to the largest finite binary64");
        expect(valid[r] && std::isfinite(areas[r]) &&
                   std::fabs((long double)areas[r] - exact) <= exact_area::bound(polygons),
               name + ": finite and within B of the exact area");
    }
}

// The LENGTH and PERIMETER guarantees (contracts/geometry-functions.md,
// "Length and perimeter"), L the exact length, R the SQL oracle's value and n the
// row's segment count: accuracy, |got - L| <= kLengthTolerance max(1, L);
// agreement, |got - R| <= kLengthTolerance max(1, R) + (n - 1) 2^-53 R for
// rows whose (n - 1) 2^-53 is at most kAgreementCap. Both keep +0 for a zero
// length and give +Inf for a length above DBL_MAX.
constexpr double kLengthTolerance = 1e-13;
constexpr double kAgreementCap = 5e-11;

// The outcome both guarantees fix exactly, if any: NaN and a set sign bit
// fail, a zero expected length wants +0, one above DBL_MAX wants +Inf.
std::optional<bool> exact_outcome(double got, long double expected) {
    if (std::signbit(got) || std::isnan(got)) return false;
    if (expected == 0) return got == 0;
    if (expected > static_cast<long double>(DBL_MAX)) return std::isinf(got);
    if (!std::isfinite(got)) return false;
    return std::nullopt;
}

bool within_length_tolerance(double got, long double exact) {
    if (const auto outcome = exact_outcome(got, exact)) return *outcome;
    return std::fabs(static_cast<long double>(got) - exact) <=
           kLengthTolerance * std::max<long double>(1, exact);
}

// `segments` bounds the row's segment count from above.
bool within_agreement_band(double got, double reference, std::uint64_t segments) {
    const double rounding = segments > 1 ? double(segments - 1) * 0x1p-53 : 0.0;
    expect(rounding <= kAgreementCap,
           "a row past the agreement cap is graded against the exact model only");
    if (const auto outcome = exact_outcome(got, reference)) return *outcome;
    const long double r = reference;
    return std::fabs(static_cast<long double>(got) - r) <=
           kLengthTolerance * std::max<long double>(1, r) + rounding * r;
}

// The exact length model: segment lengths in long double, whose precision
// (64 or 113 significand bits) and exponent range hold every difference and
// square of the rows below, summed with a two-sum error term, so the model's
// error stays near one long double rounding of the length for millions of
// segments.
long double model_length(const RegionRow& row, bool perimeter) {
    const bool linear = row.family == 2 || row.family == 5;
    const bool areal = row.family == 3 || row.family == 6;
    if (perimeter ? !areal : !linear) return 0;
    long double sum = 0, error = 0;
    for (const auto& part : row.parts)
        for (const auto& ring : part)
            for (std::size_t v = 1; v < ring.size(); ++v) {
                const long double dx = static_cast<long double>(ring[v].first) - ring[v - 1].first;
                const long double dy =
                    static_cast<long double>(ring[v].second) - ring[v - 1].second;
                const long double term = std::sqrt(dx * dx + dy * dy);
                const long double next = sum + term;
                const long double term_part = next - sum;
                error += (sum - (next - term_part)) + (term - term_part);
                sum = next;
            }
    return sum + error;
}

// Deterministic non-dyadic coordinates.
struct Scatter {
    std::uint64_t state;
    double next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return double(state >> 11) * 0x1p-53;
    }
};

// A line of `vertices` vertices from (x, y), steps of up to `step` in X and Y.
Ring walk(std::size_t vertices, double x, double y, double step, Scatter& s) {
    Ring ring;
    for (std::size_t v = 0; v < vertices; ++v) {
        ring.emplace_back(x, y);
        x += step * (s.next() - 0.3);
        y += step * (s.next() - 0.5);
    }
    return ring;
}

// A closed ring of `vertices` vertices (at least 4) around (x, y).
Ring loop(std::size_t vertices, double x, double y, double radius, Scatter& s) {
    Ring ring;
    for (std::size_t v = 0; v + 1 < vertices; ++v) {
        const double angle = 6.283185307179586 * double(v) / double(vertices - 1);
        const double r = radius * (0.5 + 0.5 * s.next());
        ring.emplace_back(x + r * std::cos(angle), y + r * std::sin(angle));
    }
    ring.push_back(ring.front());
    return ring;
}

// A line of `vertices` vertices alternating between (0, 0) and (x, y), (x, y)
// at odd positions: every segment has the same length, so a sequential sum
// rounds the same way at every step.
Ring alternating(std::size_t vertices, double x, double y) {
    Ring ring;
    for (std::size_t v = 0; v < vertices; ++v) ring.emplace_back(v % 2 ? x : 0.0, v % 2 ? y : 0.0);
    return ring;
}

struct LengthRow {
    std::string name;
    RegionRow row;
};

struct ReferenceLength {
    LengthRow row;
    double length;
    std::uint64_t segments;
};

std::vector<ReferenceLength> reference_lengths() {
    std::ifstream file(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                       "/tests/geometry/fixtures/length-rows-oracle.tsv");
    expect(bool(file), "length-rows-oracle.tsv opens");
    std::vector<ReferenceLength> out;
    std::string line;
    while (std::getline(file, line)) {
        std::vector<std::string> field;
        std::istringstream stream(line);
        for (std::string text; std::getline(stream, text, '\t');) field.push_back(text);
        expect(field.size() == 5 && field[4].size() == 16, "length oracle line: " + line);
        const auto vertices = std::stoull(field[1]);
        const std::uint64_t bits = std::stoull(field[4], nullptr, 16);
        double length;
        std::memcpy(&length, &bits, sizeof(length));
        out.push_back({{field[0], RegionRow{2, {Part{alternating(vertices, std::stod(field[2]),
                                                                  std::stod(field[3]))}}}},
                       length,
                       vertices - 1});
    }
    expect(out.size() == 3, "length-rows-oracle.tsv holds its three rows");
    return out;
}

std::vector<LengthRow> length_rows() {
    Scatter s{3448};
    std::vector<LengthRow> rows;
    const auto line = [&](std::string name, Ring ring) {
        rows.push_back({std::move(name), RegionRow{2, {Part{std::move(ring)}}}});
    };
    // Row sizes on both sides of each change of summation shape (one thread
    // up to 32 vertices, one warp up to 8192, the block beyond).
    for (const std::size_t n : {2, 3, 31, 32, 33, 40, 559, 4096, 8192, 8193, 20000, 100000})
        line("line of " + std::to_string(n), walk(n, 0.1, 0.2, 1.7, s));
    // Sums whose bits depend on the summation order: the moved rows below
    // keep their bits only if the order follows from the vertex count alone.
    for (std::size_t n = 33; n <= 64; ++n)
        line("order-sensitive line of " + std::to_string(n), walk(n, 3.3, 0.7, 0.37, s));
    line("UTM offset", walk(3000, 512345.678, 5123456.789, 10.0, s));
    line("UTM offset, short steps", walk(40, 499999.9, 4999999.9, 0.1, s));
    line("degree offset", walk(9000, -122.4194, 37.7749, 1e-4, s));
    line("repeated vertices", {{1.5, 2.25}, {1.5, 2.25}, {4.1, 2.25}, {4.1, 2.25}, {4.1, 7.3}});
    line("back and forth", {{0, 0}, {2, 0}, {0, 0}});
    line("one vertex repeated", {{5, 5}, {5, 5}, {5, 5}});
    line("Pythagorean", {{0, 0}, {3, 4}, {3, 16}, {8, 28}});
    line("subnormal difference", {{0, 0}, {1e-200, 0}});
    for (int exponent = 150; exponent <= 300; exponent += 25)
        line("1e" + std::to_string(exponent),
             {{0, 0}, {std::pow(10.0, exponent), 0}, {std::pow(10.0, exponent), 1}});
    line("diagonal 1e300", {{-1e300, -1e300}, {1e300, 1e300}});
    line("difference above DBL_MAX", {{-1e308, 0}, {1e308, 0}});
    rows.push_back({"sum above DBL_MAX",
                    RegionRow{5, {Part{{{0, 0}, {1e308, 0}}}, Part{{{0, 0}, {1e308, 0}}}}}});
    rows.push_back({"EMPTY members first, middle, last",
                    RegionRow{5, {Part{}, Part{{{0, 0}, {1, 1}}}, Part{},
                                  Part{{{2, 2}, {3, 3}, {4, 2}}}, Part{}}}});
    RegionRow many{5, {}};
    for (std::size_t m = 0; m < 3000; ++m)
        many.parts.push_back(m % 7 == 3 ? Part{} : Part{walk(2 + m % 4, double(m), 0.5, 0.9, s)});
    rows.push_back({"3000 members", many});
    rows.push_back({"coincident members",
                    RegionRow{5, {Part{{{0.1, 0.1}, {0.7, 0.3}}}, Part{{{0.1, 0.1}, {0.7, 0.3}}}}}});
    rows.push_back({"holed polygon",
                    RegionRow{3, {Part{loop(300, 10, 10, 5, s), loop(20, 10, 10, 1, s),
                                       loop(4, 12, 12, 0.5, s)}}}});
    RegionRow parts{6, {}};
    for (std::size_t p = 0; p < 2500; ++p)
        parts.parts.push_back(p % 11 == 5 ? Part{} : Part{loop(4 + p % 5, double(p), 3, 0.4, s)});
    rows.push_back({"2500-part MultiPolygon", parts});
    rows.push_back({"long ring", RegionRow{3, {Part{loop(50000, -71.1, 42.4, 0.01, s)}}}});
    rows.push_back({"rectangle", RegionRow{3, {Part{{{0, 0}, {4, 0}, {4, 3}, {0, 3}, {0, 0}}}}}});
    rows.push_back({"POINT", RegionRow{1, {Part{{{1, 2}}}}}});
    rows.push_back({"MULTIPOINT", RegionRow{4, {Part{{{1, 2}}}, Part{{{3, 4}}}}}});
    rows.push_back({"LINESTRING EMPTY", RegionRow{2, {}}});
    rows.push_back({"POLYGON EMPTY", RegionRow{3, {}}});
    // (n - 1) 2^-53 is above kAgreementCap: graded against the exact model
    // only. Its lanes each add about 7800 identical terms, which a sum
    // without an error term rounds by more than kLengthTolerance.
    line("alternating 2000001", alternating(2000001, 1.0, 0.1));
    // Sums above DBL_MAX in a warp row and in a block row.
    line("warp sum above DBL_MAX", alternating(40, 1e308, 0));
    line("block sum above DBL_MAX", alternating(9000, 1e308, 0));
    return rows;
}

std::uint64_t bits(double value) {
    std::uint64_t out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

void length_tolerance(Fixture& f) {
    auto cases = length_rows();
    const auto references = reference_lengths();
    const auto first_reference = cases.size();
    for (const auto& r : references) cases.push_back(r.row);
    std::vector<RegionRow> rows;
    for (const auto& c : cases) rows.push_back(c.row);
    auto geometry = f.fill(rows);
    const auto n = rows.size();
    std::vector<double> got[2];
    std::vector<std::uint8_t> valid;
    double worst = 0;
    for (const bool perimeter : {false, true}) {
        check(f.measure(geometry.value,
                        perimeter ? CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER : CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH,
                        n, got[perimeter], valid),
              f.diagnostic);
        for (std::size_t i = 0; i < n; ++i) {
            const auto exact = model_length(rows[i], perimeter);
            const double value = got[perimeter][i];
            expect(valid[i] && within_length_tolerance(value, exact),
                   (perimeter ? "PERIMETER of " : "LENGTH of ") + cases[i].name + ": " +
                       std::to_string(value) + " is not within the tolerance of the exact model");
            if (exact > 0 && exact <= static_cast<long double>(DBL_MAX))
                worst = std::max(worst, double(std::fabs(value - exact) /
                                               std::max<long double>(1, exact)));
        }
    }
    const auto exactly = [&](const std::string& name, bool perimeter, double expected) {
        for (std::size_t i = 0; i < n; ++i)
            if (cases[i].name == name)
                expect(bits(got[perimeter][i]) == bits(expected), name + " is exact");
    };
    exactly("back and forth", false, 4);
    exactly("one vertex repeated", false, 0);
    exactly("Pythagorean", false, 30);
    exactly("rectangle", true, 14);
    double worst_reference = 0;
    for (std::size_t k = 0; k < references.size(); ++k) {
        const double value = got[false][first_reference + k];
        const double reference = references[k].length;
        expect(within_agreement_band(value, reference, references[k].segments),
               "LENGTH of " + references[k].row.name + " agrees with PostGIS's");
        worst_reference =
            std::max(worst_reference, std::fabs(value - reference) / std::max(1.0, reference));
    }
    std::cout << "length: largest deviation from the exact model " << worst
              << " of max(1, length), from PostGIS " << worst_reference << '\n';

    // The same rows in another order, behind other rows and with others
    // unselected: each selected row keeps its bits.
    std::vector<RegionRow> shuffled{RegionRow{2, {Part{{{0, 0}, {1, 1}}}}}};
    std::vector<std::size_t> origin{n};
    for (std::size_t k = 0; k < n; ++k) {
        const auto i = (k * 7 + 3) % n;
        shuffled.push_back(rows[i]);
        origin.push_back(i);
    }
    auto moved = f.fill(shuffled);
    std::vector<std::uint8_t> selected(shuffled.size());
    for (std::size_t k = 0; k < selected.size(); ++k) selected[k] = k % 3 != 1;
    for (const bool perimeter : {false, true}) {
        std::vector<double> again;
        check(f.measure(moved.value,
                        perimeter ? CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER : CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH,
                        shuffled.size(), again, valid, &selected),
              f.diagnostic);
        for (std::size_t k = 1; k < shuffled.size(); ++k)
            expect(valid[k] == selected[k] &&
                       bits(again[k]) == (selected[k] ? bits(got[perimeter][origin[k]]) : 0),
                   "moved row " + cases[origin[k]].name + " keeps its bits");
    }

    std::vector<double> lengths;
    auto points = f.decode({"POINT(1 2)", std::nullopt, "POINT EMPTY"});
    check(f.measure(points.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH, 3, lengths, valid),
          f.diagnostic);
    expect(f.info(points.value).kind == CUGEO_GEOMETRY_CUDA_POINT, "a Point column has the Point layout");
    for (std::size_t i = 0; i < 3; ++i)
        expect(valid[i] == (i != 1) && (i == 1 || (lengths[i] == 0 && !std::signbit(lengths[i]))),
               "PostGIS ST_Length of Point row " + std::to_string(i));
}

// The launch seam's state (the interposers after this namespace): while
// grid_cap is nonzero, a kernel launch gets at most grid_cap blocks and
// capped_launches counts the launches it shrank.
std::atomic<unsigned> grid_cap{0};
std::atomic<unsigned> capped_launches{0};

dim3 capped(dim3 grid) {
    const unsigned cap = grid_cap.load();
    if (cap != 0 && grid.x > cap) {
        grid.x = cap;
        ++capped_launches;
    }
    return grid;
}

// LENGTH with its grid capped at one block: the block runs three grid-stride
// passes of 256 rows, each with long rows, so a later pass reuses the queue
// of long rows and the warp partials of an earlier one. Every row of the
// second pass is long, filling the queue: a count carried from the first
// pass would overrun it. Every row keeps the bits of the uncapped measure.
void length_grid_passes(Fixture& f) {
    Scatter s{3449};
    std::vector<RegionRow> rows;
    for (std::size_t k = 0; k < 3 * 256; ++k) {
        const std::size_t n = k % 16 == 0 || k / 256 == 1 ? 8193 + k % 300
                              : k % 3 == 0                ? 33 + k % 600
                                                          : 2 + k % 31;
        rows.push_back(RegionRow{2, {Part{walk(n, double(k), 0.5, 1.3, s)}}});
    }
    auto geometry = f.fill(rows);
    std::vector<double> whole, capped_values;
    std::vector<std::uint8_t> valid;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH, rows.size(), whole, valid),
          f.diagnostic);
    capped_launches = 0;
    grid_cap = 1;
    const auto status = f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH, rows.size(),
                                  capped_values, valid);
    grid_cap = 0;
    check(status, f.diagnostic);
    expect(capped_launches > 0, "the launch seam capped the measure's grid");
    for (std::size_t i = 0; i < rows.size(); ++i)
        expect(valid[i] && bits(capped_values[i]) == bits(whole[i]) &&
                   within_length_tolerance(capped_values[i], model_length(rows[i], false)),
               "row " + std::to_string(i) + " of a capped grid keeps its bits");
}

void type_codes(Fixture& f) {
    auto geometry = f.decode({"POLYGON M ((0 0 1,1 0 1,1 1 1,0 0 1))", "POINT ZM (1 2 3 4)",
                              "POINT Z (1 2 3)"});
    std::vector<std::uint8_t> types, valid;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE, 3, types, valid), f.diagnostic);
    expect(types[0] == (3 | (CUGEO_GEOMETRY_CUDA_XYM << 3)) && types[1] == (1 | (CUGEO_GEOMETRY_CUDA_XYZM << 3)) &&
               types[2] == (1 | (CUGEO_GEOMETRY_CUDA_XYZ << 3)),
           "type codes carry the dimension");
    // The centroid is XY: POINT Z (1 2 3) -> POINT(1 2).
    Geometry centroid;
    check(f.derive(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, centroid), f.diagnostic);
    const auto out = f.storage(centroid.value);
    expect(out.dimensions[2] == CUGEO_GEOMETRY_CUDA_XY && out.coordinates[8] == 1 && out.coordinates[9] == 2,
           "a Z centroid is its XY point");
}

void envelopes(Fixture& f) {
    auto geometry = f.decode(kRows);
    Geometry envelope;
    check(f.derive(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE, envelope), f.diagnostic);
    const auto out = f.storage(envelope.value);
    expect(out.kind == CUGEO_GEOMETRY_CUDA_REGION && out.rows == kRows.size(), "envelope layout");
    for (std::size_t i = 0; i < kRows.size(); ++i) {
        const auto name = "envelope of row " + std::to_string(i);
        if (i == 2) {
            expect(out.states[i] == CUGEO_GEOMETRY_CUDA_NULL, name);
            continue;
        }
        if (i == 3 || i == 11) {
            expect(out.states[i] == CUGEO_GEOMETRY_CUDA_EMPTY && out.families[i] == kFamilies[i] &&
                       out.vertices(i).empty(),
                   name + " keeps its EMPTY family");
            continue;
        }
        const auto* box = kBoxes[i];
        std::vector<std::pair<double, double>> want;
        std::uint8_t family = 3;
        if (box[0] == box[2] && box[1] == box[3]) {
            family = 1;
            want = {{box[0], box[1]}};
        } else if (box[0] == box[2] || box[1] == box[3]) {
            family = 2;
            want = {{box[0], box[1]}, {box[2], box[3]}};
        } else {
            want = {{box[0], box[1]}, {box[0], box[3]}, {box[2], box[3]}, {box[2], box[1]},
                    {box[0], box[1]}};
        }
        expect(out.states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY && out.families[i] == family &&
                   out.dimensions[i] == CUGEO_GEOMETRY_CUDA_XY && out.vertices(i) == want,
               name);
    }
}

void buffers(Fixture& f) {
    auto points = f.decode({"POINT(5 -3)", std::nullopt, "POINT EMPTY", "POINT(1 1)"});
    Geometry buffer;
    check(f.derive(points.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, buffer, 2.5, 8),
          f.diagnostic);
    auto out = f.storage(buffer.value);
    expect(out.states[0] == CUGEO_GEOMETRY_CUDA_NONEMPTY && out.states[1] == CUGEO_GEOMETRY_CUDA_NULL &&
               out.states[2] == CUGEO_GEOMETRY_CUDA_EMPTY && out.states[3] == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
               out.families[2] == 3,
           "buffer states");
    // SQL spatial extension 3.6.4 / linked geometry library 3.14.1 ST_AsBinary(ST_Buffer('POINT(5 -3)', 2.5)),
    // matched by the BUFFER tolerance (contracts/geometry-functions.md):
    // tau = 2^-46 max(S, |d|) = 2^-46 5, both circles starting at (x + d, y).
    const double ring[][2] = {
        {7.5, -3}, {7.451963201008076, -3.487725805040321},
        {7.309698831278217, -3.9567085809127245}, {7.078674030756363, -4.388925582549005},
        {6.767766952966369, -4.767766952966369}, {6.388925582549006, -5.078674030756363},
        {5.956708580912725, -5.309698831278217}, {5.487725805040321, -5.451963201008076},
        {5, -5.5}, {4.512274194959679, -5.451963201008076},
        {4.043291419087276, -5.309698831278217}, {3.611074417450995, -5.078674030756364},
        {3.232233047033631, -4.767766952966369}, {2.921325969243637, -4.388925582549005},
        {2.690301168721783, -3.956708580912725}, {2.548036798991924, -3.4877258050403217},
        {2.5, -3}, {2.548036798991924, -2.512274194959679},
        {2.690301168721783, -2.043291419087276}, {2.9213259692436364, -1.611074417450995},
        {3.2322330470336307, -1.2322330470336313}, {3.6110744174509946, -0.9213259692436369},
        {4.043291419087274, -0.6903011687217839}, {4.512274194959678, -0.5480367989919244},
        {5, -0.5}, {5.487725805040321, -0.5480367989919239},
        {5.956708580912725, -0.6903011687217835}, {6.388925582549005, -0.9213259692436364},
        {6.767766952966369, -1.2322330470336307}, {7.078674030756363, -1.6110744174509946},
        {7.309698831278216, -2.043291419087274}, {7.451963201008075, -2.5122741949596783},
        {7.5, -3}};
    const auto vertices = out.vertices(0);
    expect(vertices.size() == 33, "a quad_segs=8 circle has 33 vertices");
    const double tau = 0x1p-46 * 5.0;
    for (std::size_t k = 0; k < 33; ++k)
        expect(std::hypot(vertices[k].first - ring[k][0], vertices[k].second - ring[k][1]) <= tau,
               "buffer vertex " + std::to_string(k));
    expect(vertices.front() == vertices.back(), "the ring closes exactly");
    std::vector<double> areas;
    std::vector<std::uint8_t> valid;
    check(f.measure(buffer.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, 4, areas, valid), f.diagnostic);
    expect(valid[0] && !valid[1] && valid[2] && areas[2] == 0, "buffer areas");
    // The SQL oracle: ST_Area(ST_Buffer('POINT(5 -3)', 0.001)) = 3.1214451522583978e-06,
    // within tau times the circle's perimeter (below 2 pi 0.001) plus the
    // rounding of the 32 area terms about the ring's base point (each below
    // 2 (0.002)^2 in magnitude).
    Geometry small;
    check(f.derive(points.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, small, 0.001, 8),
          f.diagnostic);
    check(f.measure(small.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, 4, areas, valid), f.diagnostic);
    expect(std::fabs(areas[0] - 3.1214451522583978e-06) <=
               tau * 2 * M_PI * 0.001 + 8 * 33 * 0x1p-52 * 32 * 8e-6,
           "small buffer area");
    // A distance <= 0 buffers to POLYGON EMPTY.
    for (double distance : {0.0, -1.0}) {
        Geometry none;
        check(f.derive(points.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, none, distance, 8),
              f.diagnostic);
        out = f.storage(none.value);
        expect(out.states[0] == CUGEO_GEOMETRY_CUDA_EMPTY && out.states[1] == CUGEO_GEOMETRY_CUDA_NULL &&
                   out.states[3] == CUGEO_GEOMETRY_CUDA_EMPTY && out.families[0] == 3,
               "a nonpositive distance buffers to POLYGON EMPTY");
    }
    // Area/count answers were captured with SQL spatial extension 3 / linked geometry library 3.9.
    {
        auto mixed = f.decode({"POINT(0 0)", "LINESTRING(0 0,1 1)",
                               "POLYGON((0 0,4 0,4 4,0 4,0 0),(1 1,1 3,3 3,3 1,1 1))",
                               "MULTIPOINT((0 0),(1 0))",
                               "MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((5 5,6 5,6 6,5 6,5 5)))",
                               "POLYGON EMPTY", std::nullopt});
        const double want_area[] = {1.7558128981451542, 3.8771332417047963, 29.50581289814516,
                                    3.1303696109984838, 11.511625796290307, 0.0};
        const std::int32_t want_points[] = {33, 35, 42, 49, 74, 0};
        Geometry grown;
        check(f.derive(mixed.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, grown, 0.75, 8), f.diagnostic);
        auto const out = f.storage(grown.value);
        std::vector<double> grown_areas;
        std::vector<std::int32_t> grown_points;
        std::vector<std::uint8_t> grown_valid;
        check(f.measure(grown.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, 7, grown_areas, grown_valid),
              f.diagnostic);
        check(f.measure(grown.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, 7, grown_points,
                        grown_valid),
              f.diagnostic);
        for (std::size_t i = 0; i < 6; ++i) {
            expect(grown_valid[i] &&
                       std::fabs(grown_areas[i] - want_area[i]) <= 1e-12 * want_area[i] &&
                       grown_points[i] == want_points[i],
                   "buffer of mixed row " + std::to_string(i));
            expect(out.families[i] == (i == 4 ? 6 : 3) &&
                       out.states[i] == (i == 5 ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY),
                   "buffer family of mixed row " + std::to_string(i));
        }
        expect(out.states[6] == CUGEO_GEOMETRY_CUDA_NULL && !grown_valid[6], "a NULL row stays NULL");
        expect(out.part_rings[out.row_parts[2] + 1] - out.part_rings[out.row_parts[2]] == 2,
               "the polygon keeps its shrunk hole");
        auto square = f.decode({"POLYGON((0 0,4 0,4 4,0 4,0 0))"});
        Geometry eroded, gone;
        check(f.derive(square.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, eroded, -1.0, 8),
              f.diagnostic);
        check(f.derive(square.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, gone, -3.0, 8), f.diagnostic);
        expect(f.storage(eroded.value).vertices(0) ==
                   std::vector<std::pair<double, double>>{{1, 1}, {1, 3}, {3, 3}, {3, 1}, {1, 1}},
               "a negative distance erodes the square to (1 1, 3 3)");
        expect(f.storage(gone.value).states[0] == CUGEO_GEOMETRY_CUDA_EMPTY, "an eroded-away polygon is EMPTY");
        // A square from -1e308 to 1e308 eroded by 9e307 keeps the square from
        // -1e307 to 1e307, though its side and twice the distance overflow
        // binary64: buffered or refused, never EMPTY (contracts/geometry-functions.md
        // BUFFER, rows of extreme magnitude).
        auto wide = f.decode({"POLYGON((-1e308 -1e308,1e308 -1e308,1e308 1e308,-1e308 1e308,"
                              "-1e308 -1e308))"});
        Geometry kept;
        const cugeo_geometry_cuda_status kept_status =
            f.derive(wide.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, kept, -9e307, 8);
        expect(kept_status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED ||
                   (kept_status == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                    f.storage(kept.value).states[0] == CUGEO_GEOMETRY_CUDA_NONEMPTY),
               "a square eroded at the edge of binary64 is not EMPTY");
    }
    // Refusals: quadrant segments.
    Geometry refused;
    // A row outside the selection is NULL and never refused.
    {
        auto rows = f.decode({"POINT(1 2)", "POLYGON((0 0,1 0,1 1,0 0))", "POINT(3 4)"});
        std::vector<std::uint8_t> const selected{1, 0, 1};
        Geometry chosen, all;
        check(f.derive(rows.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, chosen, 1.0, 8, &selected),
              f.diagnostic);
        auto const out = f.storage(chosen.value);
        expect(out.rows == 3 && out.states[0] == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
                   out.states[1] == CUGEO_GEOMETRY_CUDA_NULL && out.states[2] == CUGEO_GEOMETRY_CUDA_NONEMPTY,
               "an unselected row derives NULL");
        expect(out.ring_coordinates.size() == 3 && out.ring_coordinates[1] == 33 &&
                   out.ring_coordinates[2] == 66,
               "the selected Points are buffered");
        // Region-layout Point rows: each circle starts at (x + d, y) of its
        // own row's vertex.
        expect(out.coordinates[0] == 2.0 && out.coordinates[1] == 2.0 &&
                   out.coordinates[4 * 33] == 4.0 && out.coordinates[4 * 33 + 1] == 4.0,
               "a region-layout Point is buffered around its own vertex");
        std::vector<std::uint8_t> const none{0, 0, 0};
        check(f.derive(rows.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, all, 0.0, 0, &none),
              f.diagnostic);
        auto const centroids = f.storage(all.value);
        expect(centroids.states[0] == CUGEO_GEOMETRY_CUDA_NULL && centroids.states[1] == CUGEO_GEOMETRY_CUDA_NULL &&
                   centroids.states[2] == CUGEO_GEOMETRY_CUDA_NULL,
               "an empty selection derives only NULL rows");
        std::vector<std::uint8_t> const short_selection{1, 1};
        Geometry refused_selection;
        expect(f.derive(rows.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, refused_selection, 0.0, 0,
                        &short_selection) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
               "a selection must cover every row");
    }
    expect(f.derive(points.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, refused, 1.0, 0) ==
               CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
           "zero quadrant segments are refused");
    expect(f.derive(points.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, refused, 1.0, 0) ==
               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a centroid takes no distance");
}

// A region row read from XY WKT of any family, laid out as
// cugeo_geometry_cuda_geometry_desc states: an EMPTY Point, LineString or Polygon holds no
// part, and an EMPTY member of a Multi row is a ringless part. A Multi
// row's point members are parenthesized.
class WktRow {
  public:
    explicit WktRow(const std::string& text) : s_(text) {}
    RegionRow read() {
        RegionRow out{};
        if (take("MULTIPOLYGON")) {
            out.family = 6;
            members(out, &WktRow::polygon);
        } else if (take("MULTILINESTRING")) {
            out.family = 5;
            members(out, &WktRow::member);
        } else if (take("MULTIPOINT")) {
            out.family = 4;
            members(out, &WktRow::member);
        } else if (take("POLYGON")) {
            out.family = 3;
            if (!take("EMPTY")) out.parts.push_back(polygon());
        } else if (take("LINESTRING")) {
            out.family = 2;
            if (!take("EMPTY")) out.parts.push_back({sequence()});
        } else if (take("POINT")) {
            out.family = 1;
            if (!take("EMPTY")) out.parts.push_back({sequence()});
        } else {
            fail("a geometry type");
        }
        skip();
        if (at_ != s_.size()) fail("the end");
        return out;
    }

  private:
    void skip() {
        while (at_ < s_.size() && s_[at_] == ' ') ++at_;
    }
    bool take(const char* word) {
        skip();
        const auto n = std::strlen(word);
        if (s_.compare(at_, n, word) != 0) return false;
        at_ += n;
        return true;
    }
    [[noreturn]] void fail(const std::string& wanted) const {
        throw std::runtime_error("WKT " + s_ + ": expected " + wanted + " at " +
                                 std::to_string(at_));
    }
    void need(const char* word) {
        if (!take(word)) fail(word);
    }
    double number() {
        skip();
        const char* begin = s_.c_str() + at_;
        char* end = nullptr;
        const double value = std::strtod(begin, &end);
        if (end == begin) fail("a number");
        at_ += std::size_t(end - begin);
        return value;
    }
    Ring sequence() {
        need("(");
        Ring out;
        do {
            const double x = number();
            out.emplace_back(x, number());
        } while (take(","));
        need(")");
        return out;
    }
    void members(RegionRow& row, Part (WktRow::*read)()) {
        if (take("EMPTY")) return;
        need("(");
        do row.parts.push_back((this->*read)());
        while (take(","));
        need(")");
    }
    Part member() {
        if (take("EMPTY")) return {};
        return {sequence()};
    }
    Part polygon() {
        if (take("EMPTY")) return {};
        need("(");
        Part out;
        do out.push_back(sequence());
        while (take(","));
        need(")");
        return out;
    }
    const std::string& s_;
    std::size_t at_ = 0;
};

centroid_tolerance::Scale centroid_scale(const RegionRow& row) {
    std::vector<std::vector<centroid_tolerance::Vertices>> parts;
    for (const auto& part : row.parts) parts.emplace_back(part.begin(), part.end());
    return centroid_tolerance::scale(parts, row.family == 3 || row.family == 6);
}

std::size_t vertex_count(const RegionRow& row) {
    std::size_t n = 0;
    for (const auto& part : row.parts)
        for (const auto& sequence : part) n += sequence.size();
    return n;
}

// Centroid deviations are scaled by K max(1, M).
double largest_centroid_deviation = 0.0;
double largest_reference_deviation = 0.0;

enum class Expected { kExact, kReference };

// Above kReferenceCap, only the exact-model answer is graded.
void expect_centroid(const Storage& out, std::size_t i, const RegionRow& source, double x,
                     double y, const std::string& name, Expected expected) {
    expect(out.states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY && out.dimensions[i] == CUGEO_GEOMETRY_CUDA_XY, name + " state");
    double allowed = centroid_tolerance::kCentroidRelative;
    if (expected == Expected::kReference) {
        const double rounding = centroid_tolerance::reference_rounding(vertex_count(source));
        expect(rounding <= centroid_tolerance::kReferenceCap,
               name + ": past the reference cap, graded only against an exact model");
        allowed += rounding;
    }
    const double got_x = out.coordinates[4 * i], got_y = out.coordinates[4 * i + 1];
    const double deviation =
        centroid_tolerance::deviation(got_x, got_y, x, y, centroid_scale(source));
    if (!(deviation <= allowed)) {
        char message[320];
        std::snprintf(message, sizeof(message),
                      "%s: %.17g %.17g, want %.17g %.17g (deviation %g, allowed %g)", name.c_str(),
                      got_x, got_y, x, y, deviation, allowed);
        throw std::runtime_error(message);
    }
    auto& largest = expected == Expected::kExact ? largest_centroid_deviation
                                                 : largest_reference_deviation;
    largest = std::max(largest, deviation);
}

void centroids(Fixture& f) {
    auto geometry = f.decode(kRows);
    Geometry centroid;
    check(f.derive(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, centroid), f.diagnostic);
    const auto out = f.storage(centroid.value);
    expect(out.kind == CUGEO_GEOMETRY_CUDA_POINT && out.rows == kRows.size(), "centroid layout");
    for (std::size_t i = 0; i < kRows.size(); ++i) {
        const auto x = kCentroids[i][0], y = kCentroids[i][1];
        const auto state = x == kNull ? CUGEO_GEOMETRY_CUDA_NULL : (std::isnan(x) ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
        const auto name = "centroid of row " + std::to_string(i);
        if (state != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            expect(out.states[i] == state && out.dimensions[i] == CUGEO_GEOMETRY_CUDA_XY, name + " state");
            continue;
        }
        expect_centroid(out, i, WktRow(*kRows[i]).read(), x, y, name, Expected::kReference);
    }
}

void centroid_empty_as_null(Fixture& f) {
    const auto flag = std::uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL);
    auto check_rows = [&](cugeo_geometry_cuda_geometry* geometry,
                          const std::vector<std::optional<std::string>>& wkts,
                          const std::vector<std::array<double, 2>>& want,
                          std::vector<std::uint8_t> const* selected, std::uint32_t flags,
                          const std::string& name) {
        const bool point_layout = f.storage(geometry).kind == CUGEO_GEOMETRY_CUDA_POINT;
        Geometry centroid;
        check(f.derive(geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, centroid, 0.0, 0, selected, flags),
              f.diagnostic);
        const auto out = f.storage(centroid.value);
        const auto info = f.info(centroid.value);
        expect(out.kind == CUGEO_GEOMETRY_CUDA_POINT && out.rows == want.size() &&
                   info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
                   info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
               name + ": a Point geometry of XY rows");
        bool present = false;
        for (std::size_t i = 0; i < want.size(); ++i) {
            const auto row = name + " row " + std::to_string(i);
            const auto x = want[i][0], y = want[i][1];
            const bool null = x == kNull || (selected && !(*selected)[i]) || (flags && std::isnan(x));
            const auto state = null ? CUGEO_GEOMETRY_CUDA_NULL : (std::isnan(x) ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
            present = present || state != CUGEO_GEOMETRY_CUDA_NULL;
            expect(out.states[i] == state, row + " state");
            if (state != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            if (point_layout)
                expect(out.dimensions[i] == CUGEO_GEOMETRY_CUDA_XY && bits(out.coordinates[4 * i]) == bits(x) &&
                           bits(out.coordinates[4 * i + 1]) == bits(y),
                       row + " centroid");
            else
                expect_centroid(out, i, WktRow(*wkts[i]).read(), x, y, row, Expected::kReference);
        }
        expect(info.present_family_mask == (present ? std::uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT) : 0u) &&
                   info.present_axes_mask == (present ? std::uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) : 0u),
               name + ": present masks are those of the output rows that are not NULL");
    };
    auto region = f.decode(kRows);
    std::vector<std::array<double, 2>> want;
    for (const auto& c : kCentroids) want.push_back({c[0], c[1]});
    std::vector<std::uint8_t> selected(kRows.size(), 1);
    selected[0] = selected[3] = 0;
    for (const auto flags : {0u, flag}) {
        const auto name = "kRows under flags " + std::to_string(flags);
        check_rows(region.value, kRows, want, nullptr, flags, name);
        check_rows(region.value, kRows, want, &selected, flags, "selected " + name);
    }
    const std::vector<std::optional<std::string>> point_rows = {"POINT(1 2)", "POINT EMPTY",
                                                                std::nullopt, "POINT(-0.5 3)"};
    auto points = f.decode(point_rows);
    expect(f.storage(points.value).kind == CUGEO_GEOMETRY_CUDA_POINT, "Point rows decode to the Point layout");
    for (const auto flags : {0u, flag})
        check_rows(points.value, point_rows, {{1, 2}, {kEmpty, kEmpty}, {kNull, kNull}, {-0.5, 3}},
                   nullptr, flags, "Points under flags " + std::to_string(flags));
    // Rows that are only EMPTY or NULL: under the flag every output row is NULL.
    const std::vector<std::optional<std::string>> empty_points = {"POINT EMPTY", std::nullopt};
    auto no_points = f.decode(empty_points);
    const std::vector<std::optional<std::string>> empty_regions = {"POLYGON EMPTY", std::nullopt};
    auto no_regions = f.decode(empty_regions);
    expect(f.storage(no_regions.value).kind == CUGEO_GEOMETRY_CUDA_REGION, "EMPTY Polygon rows decode to the region layout");
    for (const auto flags : {0u, flag}) {
        check_rows(no_points.value, empty_points, {{kEmpty, kEmpty}, {kNull, kNull}}, nullptr, flags,
                   "EMPTY Points under flags " + std::to_string(flags));
        check_rows(no_regions.value, empty_regions, {{kEmpty, kEmpty}, {kNull, kNull}}, nullptr, flags,
                   "EMPTY Polygons under flags " + std::to_string(flags));
    }
    Geometry refused;
    for (const auto operation : {CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION,
                                 CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND})
        expect(f.derive(region.value, operation, refused, 0.0, 0, nullptr, flag) ==
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
               "the EMPTY-as-NULL flag on derivation " + std::to_string(operation));
    expect(f.derive(points.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, refused, 1.0, 8, nullptr, flag) ==
               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "the EMPTY-as-NULL flag on BUFFER");
    for (const std::uint32_t flags :
         {std::uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS), flag | CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS,
          flag << 1})
        expect(f.derive(region.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, refused, 0.0, 0, nullptr,
                        flags) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
               "centroid flags " + std::to_string(flags));
}

// The closed ring that tools/geometry_centroid_oracle.py's zigzag builds:
// n + 1 vertices, an upper chain left to right and a lower chain right to
// left, in sixteenths, offset by (ox, oy).
Ring zigzag(long long n, double ox, double oy) {
    Ring upper, lower;
    for (long long i = 0; i < n / 2; ++i) {
        upper.emplace_back(ox + double(i) / 16, oy + double(1000 + i * i * 7 % 997) / 16);
        lower.emplace_back(ox + double(i) / 16, oy - double((i * 31 + 17) % 1009) / 16);
    }
    Ring ring(upper);
    ring.insert(ring.end(), lower.rbegin(), lower.rend());
    ring.push_back(ring.front());
    return ring;
}

// The grader fails closed: a NaN ordinate beside a matching one, a far wrong
// centroid of a row spanning the binary64 range, and an error just past the
// tolerance or the reference allowance are rejected.
void centroid_grader_fails_closed() {
    using namespace centroid_tolerance;
    const RegionRow square{3, {{{{-1e308, -1e308}, {1e308, -1e308}, {1e308, 1e308}, {-1e308, 1e308},
                                 {-1e308, -1e308}}}}};
    const auto wide = centroid_scale(square);
    expect(wide.floor == 1e308 && wide.k == 1.0, "grader: K and M of a square spanning the range");
    expect(!(deviation(1e300, 0.0, 0.0, 0.0, wide) <= kCentroidRelative),
           "grader: a far wrong centroid of a square spanning the range");
    const Scale unit;
    expect(!(deviation(1.0, NAN, 1.0, 2.0, unit) <= kCentroidRelative), "grader: a NaN Y");
    expect(!(deviation(NAN, 2.0, 1.0, 2.0, unit) <= kCentroidRelative), "grader: a NaN X");
    expect(!(deviation(1.0, 2.0, 1.0, INFINITY, unit) <= kCentroidRelative), "grader: an infinite Y");
    expect(deviation(1.0 + 0.5e-13, 2.0, 1.0, 2.0, unit) <= kCentroidRelative &&
               !(deviation(1.0, 2.0 + 2e-13, 1.0, 2.0, unit) <= kCentroidRelative),
           "grader: the tolerance's edge on either ordinate");
    expect(reference_rounding(5) == 4 * 0x1p-53 && reference_rounding(1) == 0.0,
           "grader: the reference rounding bound");
}

// The MultiPoint of tools/geometry_centroid_oracle.py's `repeat N X Y`:
// (0 0) and n copies of (x, y).
std::string repeat(long long n, double x, double y) {
    std::ostringstream wkt;
    wkt.precision(17);
    wkt << "MULTIPOINT((0 0)";
    for (long long k = 0; k < n; ++k) wkt << ",(" << x << ' ' << y << ')';
    wkt << ')';
    return wkt.str();
}

// tests/geometry/fixtures/centroid-oracle.tsv (tools/geometry_centroid_oracle.py):
// each case's centroid within CENTROID's tolerance of the exact model's. A
// case with a ring of nonzero area that is not simple (the generator's exact
// `simple` column) is the contract's divergence: its centroid is only
// NONEMPTY and finite. A stored reference centroid is a reference defect
// where it is not finite, and a reference rounding divergence where it lies
// farther from the exact one than its own rounding bound or that bound
// passes kReferenceCap; the fixture holds both kinds. A case with no stored
// reference centroid (`-`) has the exact model only. The cases decode from
// WKT and fill in one column. `named` keeps the named cases written as WKT,
// leaving out the generator's sweep (`sweep-`) and the cases given as
// `repeat` or `zigzag` specs (100k and 345k vertices).
void centroid_oracle(Fixture& f, const std::string& path, bool named) {
    struct Case {
        std::string name, wkt;
        RegionRow row;
        bool stored, simple;
        double reference[2], exact[2];
    };
    std::ifstream file(path);
    expect(bool(file), "cannot read " + path);
    std::vector<Case> cases;
    std::string line;
    std::getline(file, line);
    std::size_t listed = 0;
    while (std::getline(file, line)) {
        std::vector<std::string> field;
        std::stringstream stream(line);
        for (std::string item; std::getline(stream, item, '\t');) field.push_back(item);
        expect(field.size() == 7 && (field[6] == "true" || field[6] == "false"), "fixture line: " + line);
        ++listed;
        if (named && (field[0].rfind("sweep-", 0) == 0 || field[1].rfind("repeat ", 0) == 0 ||
                      field[1].rfind("zigzag ", 0) == 0))
            continue;
        Case c{field[0], field[1], {}, field[2] != "-", field[6] == "true", {}, {}};
        expect(c.stored == (field[3] != "-"), "fixture reference centroid: " + line);
        if (field[1].rfind("repeat ", 0) == 0) {
            std::stringstream spec(field[1].substr(7));
            long long n = 0;
            double x = 0, y = 0;
            spec >> n >> x >> y;
            expect(bool(spec) && n > 0, "fixture points " + field[1]);
            c.wkt = repeat(n, x, y);
        } else if (field[1].rfind("zigzag ", 0) == 0) {
            std::stringstream spec(field[1].substr(7));
            long long n = 0;
            double ox = 0, oy = 0;
            spec >> n >> ox >> oy;
            expect(bool(spec) && n > 0, "fixture ring " + field[1]);
            const auto ring = zigzag(n, ox, oy);
            std::ostringstream wkt;
            wkt.precision(17);
            wkt << "POLYGON((";
            for (std::size_t k = 0; k < ring.size(); ++k)
                wkt << (k ? "," : "") << ring[k].first << ' ' << ring[k].second;
            wkt << "))";
            c.wkt = wkt.str();
        }
        c.row = WktRow(c.wkt).read();
        for (int k = 0; k < 2; ++k) {
            c.reference[k] = std::strtod(field[2 + k].c_str(), nullptr);
            c.exact[k] = std::strtod(field[4 + k].c_str(), nullptr);
            expect(std::isfinite(c.exact[k]), "fixture exact centroid: " + line);
        }
        cases.push_back(std::move(c));
    }
    expect(!cases.empty(), path + " lists no case");
    std::cout << "geometry functions: centroid oracle " << cases.size() << " of " << listed
              << " cases\n";
    std::vector<RegionRow> rows;
    std::vector<std::optional<std::string>> wkts;
    for (const auto& c : cases) {
        rows.push_back(c.row);
        wkts.push_back(c.wkt);
    }
    std::size_t defects = 0, divergences = 0, crossing = 0;
    for (const auto& c : cases) {
        crossing += !c.simple;
        if (!c.stored) continue;
        const double off = centroid_tolerance::deviation(c.reference[0], c.reference[1], c.exact[0],
                                                         c.exact[1], centroid_scale(c.row));
        const double rounding = centroid_tolerance::reference_rounding(vertex_count(c.row));
        if (!std::isfinite(c.reference[0]) || !std::isfinite(c.reference[1]))
            ++defects;
        else if (rounding > centroid_tolerance::kReferenceCap || !(off <= rounding))
            ++divergences;
    }
    expect(defects != 0 && divergences != 0 && crossing != 0,
           "the centroid oracle holds a reference defect, a reference rounding divergence and a "
           "ring that is not simple");
    for (const bool filled : {false, true}) {
        auto geometry = filled ? f.fill(rows) : f.decode(wkts);
        Geometry centroid;
        check(f.derive(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, centroid), f.diagnostic);
        const auto out = f.storage(centroid.value);
        expect(out.kind == CUGEO_GEOMETRY_CUDA_POINT && out.rows == cases.size(), "centroid oracle layout");
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const auto name = cases[i].name + (filled ? " (filled)" : " (decoded)");
            if (cases[i].simple) {
                expect_centroid(out, i, cases[i].row, cases[i].exact[0], cases[i].exact[1], name,
                                Expected::kExact);
                continue;
            }
            expect(out.states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY && out.dimensions[i] == CUGEO_GEOMETRY_CUDA_XY &&
                       std::isfinite(out.coordinates[4 * i]) &&
                       std::isfinite(out.coordinates[4 * i + 1]),
                   name + ": a finite centroid");
        }
    }
}

// A column of more rows than a launch has warps (2^16 blocks of 8): every
// row's centroid within CENTROID's tolerance of its closed form (a
// rectangle's centre, the mean of three points, a segment's midpoint), and
// the same bits for the same row whatever its position or the selection.
void centroid_rows(Fixture& f) {
    constexpr std::size_t n = 600000;
    std::vector<RegionRow> rows;
    std::vector<std::pair<double, double>> want;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = 1e5 + double(i % 1000) * 0.5, y = -3e4 + double(i / 1000) * 0.25;
        const double w = 1 + double(i % 7) * 0.125, h = 2 + double(i % 5) * 0.5;
        switch (i % 3) {
            case 0:
                rows.push_back({3, {{{{x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}, {x, y}}}}});
                want.emplace_back(x + w / 2, y + h / 2);
                break;
            case 1:
                rows.push_back({4, {{{{x, y}}}, {{{x + 2 * w, y}}}, {{{x + w, y + 3 * h}}}}});
                want.emplace_back(x + w, y + h);
                break;
            default:
                rows.push_back({2, {{{{x, y}, {x + 2 * w, y + 2 * h}}}}});
                want.emplace_back(x + w, y + h);
        }
    }
    const auto derive = [&f](const std::vector<RegionRow>& column,
                             const std::vector<std::uint8_t>* selected) {
        auto geometry = f.fill(column);
        Geometry centroid;
        check(f.derive(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, centroid, 0.0, 0, selected),
              f.diagnostic);
        return f.storage(centroid.value);
    };
    const auto all = derive(rows, nullptr);
    for (std::size_t i = 0; i < n; ++i)
        expect_centroid(all, i, rows[i], want[i].first, want[i].second,
                        "centroid of many-row row " + std::to_string(i), Expected::kExact);
    std::vector<std::uint8_t> selected(n);
    for (std::size_t i = 0; i < n; ++i) selected[i] = i % 4 != 1;
    const auto some = derive(rows, &selected);
    const auto reversed = derive(std::vector<RegionRow>(rows.rbegin(), rows.rend()), nullptr);
    for (std::size_t i = 0; i < n; ++i) {
        const auto name = "many-row row " + std::to_string(i);
        expect(selected[i] ? some.states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY : some.states[i] == CUGEO_GEOMETRY_CUDA_NULL,
               name + ": selection state");
        const auto r = n - 1 - i;
        for (int k = 0; k < 2; ++k) {
            expect(!selected[i] || std::memcmp(&some.coordinates[4 * i + k],
                                               &all.coordinates[4 * i + k], 8) == 0,
                   name + ": selected centroid bits");
            expect(std::memcmp(&reversed.coordinates[4 * r + k], &all.coordinates[4 * i + k], 8) == 0,
                   name + ": centroid bits at another position");
        }
    }
}

// A fixture field that is not the number its column holds.
struct MalformedField : std::runtime_error {
    explicit MalformedField(const std::string& text)
        : std::runtime_error("malformed fixture field " + text), field(text) {}
    std::string field;
};

// Captured ST_Buffer answers: buffer-ringless-oracle.tsv (tools/geometry_buffer_oracle.py).
// Areas allow 1e-12 relative error; EMPTY members are ringless parts.
void ringless_parts(Fixture& f, const std::string& path) {
    const auto exact = [](double value) {
        std::ostringstream text;
        text.precision(17);
        text << value;
        return text.str();
    };
    std::ifstream file(path);
    expect(bool(file), "cannot read " + path);
    struct Want {
        std::uint64_t row;
        std::uint8_t family, state;
        std::int32_t points;
        double area;
    };
    struct Column {
        std::vector<std::string> rows;
        std::vector<std::pair<double, std::vector<Want>>> distances;
    };
    // A whole finite field; `nonnegative` also refuses a negative value.
    const auto number = [&](const std::string& text, bool nonnegative) {
        char* end = nullptr;
        const double value = std::strtod(text.c_str(), &end);
        if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(value) ||
            (nonnegative && value < 0))
            throw MalformedField(text);
        return value;
    };
    const auto count = [&](const std::string& text) {
        const double value = number(text, true);
        if (value != std::floor(value) || value > INT32_MAX) throw MalformedField(text);
        return value;
    };
    std::vector<std::string> order;
    std::map<std::string, Column> columns;
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        std::vector<std::string> field;
        std::stringstream fields(line);
        for (std::string value; std::getline(fields, value, '\t');) field.push_back(value);
        expect(field.size() == 8, "fixture line: " + line);
        if (!columns.count(field[0])) order.push_back(field[0]);
        auto& column = columns[field[0]];
        const auto row = std::uint64_t(count(field[1]));
        const double distance = number(field[2], false);
        if (row == column.rows.size()) column.rows.push_back(field[7]);
        expect(row < column.rows.size() && column.rows[row] == field[7],
               "fixture rows of " + field[0] + " are in order");
        auto at = std::find_if(column.distances.begin(), column.distances.end(),
                               [&](const auto& d) { return d.first == distance; });
        if (at == column.distances.end())
            at = column.distances.insert(column.distances.end(), {distance, {}});
        expect(field[3] == "ST_Polygon" || field[3] == "ST_MultiPolygon",
               "fixture type " + field[3]);
        expect(field[4] == "t" || field[4] == "f", "fixture emptiness " + field[4]);
        at->second.push_back({row, std::uint8_t(field[3] == "ST_Polygon" ? 3 : 6),
                              std::uint8_t(field[4] == "t" ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY),
                              std::int32_t(count(field[5])), number(field[6], true)});
    }
    expect(!order.empty(), path + " lists no case");
    for (const auto& name : order) {
        const auto& column = columns[name];
        std::vector<RegionRow> rows;
        for (const auto& text : column.rows) rows.push_back(WktRow(text).read());
        std::vector<std::pair<std::string, Geometry>> loaded;
        loaded.emplace_back("filled", f.fill(rows));
        if (std::all_of(rows.begin(), rows.end(), [](const RegionRow& row) {
                return row.family != 4 && row.family != 5;
            }))
            loaded.emplace_back("uploaded", f.upload(rows));
        for (const auto& [how, geometry] : loaded) {
            for (const auto& [distance, want] : column.distances) {
                const auto label = name + " " + how + " at distance " + std::to_string(distance);
                expect(want.size() == rows.size(), label + ": the fixture has every row");
                Geometry grown;
                check(f.derive(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, grown, distance, 8),
                      f.diagnostic);
                const auto out = f.storage(grown.value);
                std::vector<double> areas;
                std::vector<std::int32_t> points;
                std::vector<std::uint8_t> valid;
                check(f.measure(grown.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, rows.size(), areas,
                                valid),
                      f.diagnostic);
                expect(out.rows == rows.size() &&
                           valid == std::vector<std::uint8_t>(rows.size(), 1),
                       label + ": every row has an area");
                check(f.measure(grown.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, rows.size(), points,
                                valid),
                      f.diagnostic);
                for (std::size_t i = 0; i < want.size(); ++i) {
                    const auto& w = want[i];
                    const auto row = label + " row " + std::to_string(i);
                    expect(w.row == i, row + ": the fixture lists each row once, in order");
                    expect(out.states[i] == w.state && out.families[i] == w.family,
                           row + ": PostGIS's type and emptiness");
                    expect(valid[i] && points[i] == w.points &&
                               std::fabs(areas[i] - w.area) <= 1e-12 * w.area,
                           row + ": " + std::to_string(points[i]) + " points, area " +
                               exact(areas[i]) + "; PostGIS's are " + std::to_string(w.points) +
                               ", " + exact(w.area));
                }
            }
        }
    }
}

void empty_members(Fixture& f, const std::string& path) {
    const std::map<std::string, std::uint8_t> families{
        {"ST_Point", 1},      {"ST_LineString", 2},      {"ST_Polygon", 3},
        {"ST_MultiPoint", 4}, {"ST_MultiLineString", 5}, {"ST_MultiPolygon", 6}};
    const auto split = [](const std::string& text, char separator) {
        std::vector<std::string> out;
        std::stringstream stream(text);
        for (std::string field; std::getline(stream, field, separator);) out.push_back(field);
        return out;
    };
    const auto number = [](const std::string& text) {
        char* end = nullptr;
        const double value = std::strtod(text.c_str(), &end);
        expect(!text.empty() && end == text.c_str() + text.size() && std::isfinite(value),
               "fixture number " + text);
        return value;
    };
    const auto same = [](double a, double b) { return std::memcmp(&a, &b, sizeof(a)) == 0; };
    struct Case {
        std::string name;
        RegionRow row;
        std::uint8_t family;
        double area;
        std::int32_t points;
        std::optional<std::vector<double>> box;
        std::optional<std::pair<double, double>> centroid;
        std::uint8_t envelope_family, envelope_state;
        std::vector<Part> envelope;
        double length;
    };
    std::ifstream file(path);
    expect(bool(file), "cannot read " + path);
    std::vector<Case> cases;
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        const auto field = split(line, '\t');
        expect(field.size() == 15 && families.count(field[2]) && families.count(field[10]) &&
                   (field[11] == "t" || field[11] == "f"),
               "fixture line: " + line);
        Case c{field[0], WktRow(field[1]).read(), families.at(field[2]), number(field[3]),
               std::int32_t(number(field[4]))};
        if (field[5] != "NULL") {
            c.box.emplace();
            for (int k = 0; k < 4; ++k) c.box->push_back(number(field[5 + k]));
        }
        if (field[9] != "EMPTY") {
            const auto xy = split(field[9], ' ');
            expect(xy.size() == 2, "fixture centroid " + field[9]);
            c.centroid.emplace(number(xy[0]), number(xy[1]));
        }
        c.envelope_family = families.at(field[10]);
        c.envelope_state = field[11] == "t" ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
        if (field[13] != "-")
            for (const auto& member : split(field[13], '|')) {
                c.envelope.emplace_back();
                if (member == "EMPTY") continue;
                for (const auto& sequence : split(member, ';')) {
                    c.envelope.back().emplace_back();
                    for (const auto& point : split(sequence, ',')) {
                        const auto xy = split(point, ' ');
                        expect(xy.size() == 2, "fixture point " + point);
                        c.envelope.back().back().emplace_back(number(xy[0]), number(xy[1]));
                    }
                }
            }
        expect(std::to_string(c.envelope.size()) == field[12], "fixture member count: " + line);
        c.length = number(field[14]);
        cases.push_back(std::move(c));
    }
    expect(!cases.empty(), path + " lists no case");
    std::vector<RegionRow> rows;
    for (const auto& c : cases) rows.push_back(c.row);
    auto geometry = f.fill(rows);
    expect(f.info(geometry.value).empty_parts != 0, "the column holds EMPTY members");
    const auto n = rows.size();

    std::vector<std::uint8_t> valid;
    std::vector<double> areas;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, n, areas, valid), f.diagnostic);
    std::vector<std::uint8_t> area_valid = valid;
    std::vector<double> lengths;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH, n, lengths, valid),
          f.diagnostic);
    std::vector<std::uint8_t> length_valid = valid;
    std::vector<std::int32_t> points;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, n, points, valid),
          f.diagnostic);
    std::vector<std::uint8_t> point_valid = valid;
    std::vector<std::uint8_t> types;
    check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE, n, types, valid), f.diagnostic);
    std::vector<std::uint8_t> type_valid = valid;
    std::vector<std::vector<double>> box(4);
    std::vector<std::vector<std::uint8_t>> box_valid(4);
    for (std::uint32_t k = 0; k < 4; ++k)
        check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN + k, n, box[k], box_valid[k]),
              f.diagnostic);
    Geometry centroid, envelope;
    check(f.derive(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID, centroid), f.diagnostic);
    check(f.derive(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE, envelope), f.diagnostic);
    const auto centroids = f.storage(centroid.value);
    const auto envelopes = f.storage(envelope.value);

    std::uint64_t envelope_members = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& c = cases[i];
        const auto name = c.name + ": ";
        expect(area_valid[i] && same(areas[i], c.area), name + "ST_Area");
        expect(length_valid[i] &&
                   within_agreement_band(lengths[i], c.length,
                                         c.points > 0 ? std::uint64_t(c.points) - 1 : 0),
               name + "ST_Length");
        expect(point_valid[i] && points[i] == c.points, name + "ST_NPoints");
        expect(type_valid[i] && types[i] == (c.family | (CUGEO_GEOMETRY_CUDA_XY << 3)), name + "type code");
        for (int k = 0; k < 4; ++k)
            expect(box_valid[k][i] == c.box.has_value() &&
                       (!c.box || same(box[k][i], (*c.box)[k])),
                   name + "box ordinate " + std::to_string(k));
        if (c.centroid)
            expect_centroid(centroids, i, c.row, c.centroid->first, c.centroid->second,
                            name + "ST_Centroid", Expected::kReference);
        else
            expect(centroids.states[i] == CUGEO_GEOMETRY_CUDA_EMPTY, name + "ST_Centroid state");
        expect(envelopes.states[i] == c.envelope_state &&
                   envelopes.families[i] == c.envelope_family &&
                   envelopes.dimensions[i] == CUGEO_GEOMETRY_CUDA_XY,
               name + "ST_Envelope type and emptiness");
        const auto first = envelopes.row_parts[i], last = envelopes.row_parts[i + 1];
        expect(last - first == c.envelope.size(), name + "ST_Envelope member count");
        for (std::size_t m = 0; m < c.envelope.size(); ++m) {
            const auto part = first + m;
            const auto& member = c.envelope[m];
            envelope_members += member.empty();
            expect(envelopes.part_rings[part + 1] - envelopes.part_rings[part] == member.size(),
                   name + "ST_Envelope member " + std::to_string(m) + " sequences");
            for (std::size_t r = 0; r < member.size(); ++r) {
                const auto ring = envelopes.part_rings[part] + r;
                Ring got;
                for (auto v = envelopes.ring_coordinates[ring];
                     v < envelopes.ring_coordinates[ring + 1]; ++v)
                    got.emplace_back(envelopes.coordinates[4 * v],
                                     envelopes.coordinates[4 * v + 1]);
                expect(got == member[r], name + "ST_Envelope member " + std::to_string(m) +
                                             " sequence " + std::to_string(r));
            }
        }
    }
    expect(envelope_members != 0, "an envelope keeps EMPTY members");
    expect(f.info(envelope.value).empty_parts == envelope_members,
           "the envelope reports its EMPTY members as empty_parts");
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease{};
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(envelope.value, reinterpret_cast<CUstream>(f.stream),
                                               &view, &lease, &f.diagnostic),
          f.diagnostic);
    auto refilled = f.fill(view.geometry);
    check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
    expect(f.info(refilled.value).empty_parts == envelope_members,
           "the envelope's layout refills with its EMPTY members");
}

// ST_ConvexHull. The fixture at `path` (tests/geometry/fixtures/convex-hull-oracle.tsv,
// from tools/geometry_hull_oracle.py) holds each case's expected hull as
// type, emptiness, members and dimension: PostGIS 3.6.4 / GEOS 3.14.1's
// ST_ConvexHull, or the exact model's convex hull where PostGIS's is not
// the convex hull (`defect`) or GEOS reads past its input (`crashes`).
// The cases are read by the SDK's WKT decoder as one column, again repeated
// `copies` times (a multi-block grid and many sort segments), the XY cases also
// laid out from their WKT and filled, and the Point cases decoded as a
// Point-layout column; every hull row has the expected type, emptiness,
// dimension, members and vertices bit for bit, an all-EMPTY row keeping its
// EMPTY members (reported as empty_parts). An unselected row is NULL; a
// nonempty row with a Z ordinate is refused naming the lowest such row,
// while a Z EMPTY row is returned as stored.
void convex_hulls(Fixture& f, const std::string& path, int copies) {
    const std::map<std::string, std::uint8_t> families{
        {"ST_Point", 1},      {"ST_LineString", 2},      {"ST_Polygon", 3},
        {"ST_MultiPoint", 4}, {"ST_MultiLineString", 5}, {"ST_MultiPolygon", 6}};
    const std::map<std::string, std::uint8_t> dimensions{
        {"0", CUGEO_GEOMETRY_CUDA_XY}, {"1", CUGEO_GEOMETRY_CUDA_XYM}, {"2", CUGEO_GEOMETRY_CUDA_XYZ}, {"3", CUGEO_GEOMETRY_CUDA_XYZM}};
    const auto split = [](const std::string& text, char separator) {
        std::vector<std::string> out;
        std::stringstream stream(text);
        for (std::string field; std::getline(stream, field, separator);) out.push_back(field);
        return out;
    };
    const auto number = [](const std::string& text) {
        char* end = nullptr;
        const double value = std::strtod(text.c_str(), &end);
        expect(!text.empty() && end == text.c_str() + text.size() && std::isfinite(value),
               "fixture number " + text);
        return value;
    };
    const auto same = [](double a, double b) { return std::memcmp(&a, &b, sizeof(a)) == 0; };
    struct Case {
        std::string name, wkt;
        std::uint8_t family, state, dimension;
        std::vector<Part> hull;
    };
    std::ifstream file(path);
    expect(bool(file), "cannot read " + path);
    std::vector<Case> cases;
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        const auto field = split(line, '\t');
        const bool postgis = field.size() == 9 && field[7] == "postgis" && field[8] == "-";
        const bool modelled = field.size() == 9 &&
                              ((field[7] == "defect" && field[8] != "-") ||
                               (field[7] == "crashes" && field[8] == "-"));
        expect((postgis || modelled) && families.count(field[2]) && dimensions.count(field[6]) &&
                   (field[3] == "t" || field[3] == "f"),
               "fixture line: " + line.substr(0, 120));
        Case c{field[0], field[1], families.at(field[2]),
               std::uint8_t(field[3] == "t" ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY),
               dimensions.at(field[6]), {}};
        if (field[5] != "-")
            for (const auto& member : split(field[5], '|')) {
                c.hull.emplace_back();
                if (member == "EMPTY") continue;
                for (const auto& sequence : split(member, ';')) {
                    c.hull.back().emplace_back();
                    for (const auto& point : split(sequence, ',')) {
                        const auto xy = split(point, ' ');
                        expect(xy.size() == 2, "fixture point " + point);
                        c.hull.back().back().emplace_back(number(xy[0]), number(xy[1]));
                    }
                }
            }
        expect(std::to_string(c.hull.size()) == field[4], "fixture member count: " + c.name);
        cases.push_back(std::move(c));
    }
    expect(cases.size() >= 40, path + " lists every case");

    // Row i of `hulls` against cases[at[i]]; returns the EMPTY members seen.
    const auto compare = [&](const std::string& label, const Storage& hulls,
                             const std::vector<std::size_t>& at) {
        expect(hulls.kind == CUGEO_GEOMETRY_CUDA_REGION && hulls.rows == at.size(), label + ": layout");
        std::uint64_t empty_members = 0;
        for (std::size_t i = 0; i < at.size(); ++i) {
            const auto& c = cases[at[i]];
            const auto name = label + " " + c.name + ": ";
            expect(hulls.states[i] == c.state && hulls.families[i] == c.family &&
                       hulls.dimensions[i] == c.dimension,
                   name + "type, emptiness and dimension");
            const auto first = hulls.row_parts[i], last = hulls.row_parts[i + 1];
            expect(last - first == c.hull.size(), name + "member count");
            for (std::size_t m = 0; m < c.hull.size(); ++m) {
                const auto part = first + m;
                const auto& member = c.hull[m];
                empty_members += member.empty();
                expect(hulls.part_rings[part + 1] - hulls.part_rings[part] == member.size(),
                       name + "member " + std::to_string(m) + " sequences");
                for (std::size_t r = 0; r < member.size(); ++r) {
                    const auto ring = hulls.part_rings[part] + r;
                    const auto begin = hulls.ring_coordinates[ring];
                    expect(hulls.ring_coordinates[ring + 1] - begin == member[r].size(),
                           name + "vertex count");
                    for (std::size_t v = 0; v < member[r].size(); ++v)
                        expect(same(hulls.coordinates[4 * (begin + v)], member[r][v].first) &&
                                   same(hulls.coordinates[4 * (begin + v) + 1],
                                        member[r][v].second),
                               name + "vertex " + std::to_string(v) + " bit for bit");
                }
            }
        }
        return empty_members;
    };
    const auto hull_of = [&](cugeo_geometry_cuda_geometry* geometry, Geometry& out,
                             std::vector<std::uint8_t> const* selected = nullptr) {
        check(f.derive(geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL, out, 0.0, 0, selected),
              f.diagnostic);
        return f.storage(out.value);
    };

    std::vector<std::optional<std::string>> texts;
    std::vector<std::size_t> every;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        texts.push_back(cases[i].wkt);
        every.push_back(i);
    }
    {
        auto decoded = f.decode(texts);
        Geometry hulls;
        const auto members = compare("decoded", hull_of(decoded.value, hulls), every);
        expect(members != 0 && f.info(hulls.value).empty_parts == members,
               "the hulls report their EMPTY members as empty_parts");
        auto selected = std::vector<std::uint8_t>(cases.size(), 1);
        for (std::size_t i = 0; i < selected.size(); i += 3) selected[i] = 0;
        Geometry chosen;
        const auto out = hull_of(decoded.value, chosen, &selected);
        for (std::size_t i = 0; i < selected.size(); ++i)
            if (!selected[i])
                expect(out.states[i] == CUGEO_GEOMETRY_CUDA_NULL, cases[i].name + ": an unselected row is NULL");
    }
    {
        std::vector<std::optional<std::string>> repeated;
        std::vector<std::size_t> at;
        for (int copy = 0; copy < copies; ++copy)
            for (std::size_t i = 0; i < cases.size(); ++i) {
                repeated.push_back(cases[i].wkt);
                at.push_back(i);
            }
        auto decoded = f.decode(repeated);
        Geometry hulls;
        compare("repeated", hull_of(decoded.value, hulls), at);
    }
    {
        std::vector<RegionRow> rows;
        std::vector<std::size_t> at;
        for (std::size_t i = 0; i < cases.size(); ++i) {
            if (cases[i].wkt.find(" M") != std::string::npos) continue;
            rows.push_back(WktRow(cases[i].wkt).read());
            at.push_back(i);
        }
        auto filled = f.fill(rows);
        Geometry hulls;
        compare("filled", hull_of(filled.value, hulls), at);
    }
    {
        std::vector<std::optional<std::string>> points;
        std::vector<std::size_t> at;
        for (std::size_t i = 0; i < cases.size(); ++i)
            if (cases[i].wkt.rfind("POINT", 0) == 0 && cases[i].wkt.find(" M") == std::string::npos) {
                points.push_back(cases[i].wkt);
                at.push_back(i);
            }
        expect(at.size() >= 3, "the fixture has Point cases");
        auto decoded = f.decode(points);
        expect(f.storage(decoded.value).kind == CUGEO_GEOMETRY_CUDA_POINT, "Point cases decode as Points");
        Geometry hulls;
        compare("points", hull_of(decoded.value, hulls), at);
    }
    {
        auto z = f.decode({"POINT(1 1)", std::nullopt, "POLYGON Z EMPTY",
                           "LINESTRING Z (0 0 1,1 1 1,0 1 2)", "POINT Z (1 2 3)"});
        Geometry refused;
        expect(f.derive(z.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL, refused) ==
                       CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   std::string(f.diagnostic.message).find("row 3") != std::string::npos,
               "a Z row is refused naming the lowest such row");
        auto empty = f.decode({"POLYGON Z EMPTY", std::nullopt, "POINT(1 1)"});
        Geometry kept;
        const auto out = hull_of(empty.value, kept);
        expect(out.states[0] == CUGEO_GEOMETRY_CUDA_EMPTY && out.dimensions[0] == CUGEO_GEOMETRY_CUDA_XYZ &&
                   out.families[0] == 3 && out.states[1] == CUGEO_GEOMETRY_CUDA_NULL &&
                   out.states[2] == CUGEO_GEOMETRY_CUDA_NONEMPTY,
               "a Z EMPTY row is returned as stored");
        const auto info = f.info(kept.value);
        expect(info.present_family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON) &&
                   info.present_axes_mask == (CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ),
               "hull present masks are those of the rows that are not NULL");
        // A zero-row Point-layout gather reads the Point rows' dimensions the
        // hull recorded, not a row.
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
        request.flags = CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT;
        request.identity = identity(201);
        request.identity.srid = info.identity.srid;
        request.cuda_context = f.native;
        request.device_ordinal = f.ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(f.stream);
        cugeo_geometry_cuda_geometry* sources[]{kept.value};
        Geometry none;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_gather_device(f.context, sources, 1, &request, &none.value, &stats,
                                           &f.diagnostic),
              f.diagnostic);
        const auto gathered = f.info(none.value);
        expect(gathered.present_family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
                   gathered.present_axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY && stats.scalar_reads == 0,
               "a zero-row Point gather of hulls reports their Point rows' XY without a read");
    }
}

// allocation-accounting.md: scratch_bytes is the physical union of the call's
// simultaneous temporary buffers, a shared page counting once for all its
// slots, and context_owned_device_bytes the context's total once they are
// released. 131072 Point rows make the hull's scratch buffer, work buffer and
// output dedicated allocations, while its small workspace buffers share a
// page the call creates between them; a WKB column adds the operand the call
// normalizes it into. The context's high-water above its total after the
// call, the output being retained, is the bytes the temporaries held at once.
void convex_hull_scratch() {
    constexpr std::size_t rows = std::size_t(1) << 17;
    std::vector<std::optional<std::string>> texts;
    std::vector<double> x, y;
    for (std::size_t i = 0; i < rows; ++i) {
        texts.push_back("POINT(" + std::to_string(i) + " " + std::to_string(i % 977) + ")");
        x.push_back(double(i));
        y.push_back(double(i % 977));
    }
    const auto measured = [](Fixture& f, Geometry& column, std::uint32_t kind,
                             const std::string& name) {
        expect(f.info(column.value).kind == kind, name + ": SETUP input storage");
        const auto before = cugeo::geometry::cuda::test_support::memory(f.context);
        Geometry hulls;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        check(f.derive(column.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL, hulls, 0.0, 0, nullptr,
                       0, &stats),
              f.diagnostic);
        const auto after = cugeo::geometry::cuda::test_support::memory(f.context);
        expect(after.owned_device_bytes == before.owned_device_bytes + stats.retained_bytes,
               name + ": SETUP the temporaries are released and the output pins only its own "
                      "bytes");
        expect(after.owned_device_peak_bytes > before.owned_device_peak_bytes,
               name + ": SETUP the call raised the context's peak, so its temporaries are "
                      "measured");
        const auto temporaries = after.owned_device_peak_bytes - after.owned_device_bytes;
        expect(stats.scratch_bytes == temporaries,
               name + ": convex hull scratch_bytes " + std::to_string(stats.scratch_bytes) +
                   " is not the " + std::to_string(temporaries) +
                   " bytes its temporaries held at once");
        expect(stats.context_owned_device_bytes == after.owned_device_bytes,
               name + ": convex hull context_owned_device_bytes " +
                   std::to_string(stats.context_owned_device_bytes) + " is not the " +
                   std::to_string(after.owned_device_bytes) + " bytes the context owns after it");
    };
    {
        Fixture f;
        auto column = f.decode(texts);
        measured(f, column, CUGEO_GEOMETRY_CUDA_POINT, "Point layout");
    }
    {
        Fixture f;
        auto column = f.construct_points(x, y);
        measured(f, column, CUGEO_GEOMETRY_CUDA_WKB, "WKB storage");
    }
}

// allocation-accounting.md: retained_bytes is the physical union the output
// pins, and context_owned_device_bytes the context's total once the call's
// temporaries are released. A PER_VALUE hull's labels are a second output
// Buffer; on VMM pages four Point rows put the input, the hull and its labels
// on one page, so a footprint summed per Buffer counts that page twice. A
// host allocator has no pages (cugeo_geometry_cuda_device_allocator): each Buffer is its
// own allocation, and the output adds exactly the bytes it pins.
void convex_hull_label_footprint() {
    Fixture f;
    const std::vector<double> coordinates{0, 0, 0, 0, 1, 2, 0, 0, 3, 4, 0, 0, 5, 6, 0, 0};
    const std::vector<cugeo_geometry_cuda_row_state> states(4, CUGEO_GEOMETRY_CUDA_NONEMPTY);
    const std::vector<cugeo_geometry_cuda_dimension> dimensions(4, CUGEO_GEOMETRY_CUDA_XY);
    const std::vector<std::int32_t> labels{4326, 3857, 4326, 26918};
    auto input = descriptor<cugeo_geometry_cuda_geometry_desc>();
    input.kind = CUGEO_GEOMETRY_CUDA_POINT;
    input.rows = input.vertices = states.size();
    input.coordinate_stride_bytes = 32;
    input.coordinates = coordinates.data();
    input.coordinates_bytes = coordinates.size() * sizeof(double);
    input.states = states.data();
    input.states_bytes = states.size();
    input.dimensions = dimensions.data();
    input.dimensions_bytes = dimensions.size();
    input.identity = identity(100);
    input.identity.srid = 0;
    input.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
    input.row_srid = labels.data();
    input.row_srid_bytes = labels.size() * sizeof(std::int32_t);
    Geometry points;
    check(cugeo_geometry_cuda_geometry_upload(f.context, &input, &points.value, &f.diagnostic), f.diagnostic);
    const auto before = cugeo::geometry::cuda::test_support::memory(f.context);
    Geometry hulls;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(f.derive(points.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL, hulls, 0.0, 0, nullptr, 0,
                   &stats),
          f.diagnostic);
    const auto after = cugeo::geometry::cuda::test_support::memory(f.context);
    const auto output = f.info(hulls.value);
    expect(output.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE, "SETUP a PER_VALUE hull");
    if (f.info(points.value).allocation_evidence == CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR) {
        expect(output.allocation_evidence == CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR &&
                   after.owned_device_bytes ==
                       before.owned_device_bytes + output.owned_device_bytes,
               "host allocator: the PER_VALUE hull adds the bytes its output pins");
    } else {
        expect(after.owned_device_bytes == before.owned_device_bytes &&
                   output.owned_device_bytes == after.owned_device_bytes,
               "SETUP the hull and its labels take slots of the input's one page");
    }
    expect(stats.retained_bytes == output.owned_device_bytes,
           "PER_VALUE convex hull retained_bytes " + std::to_string(stats.retained_bytes) +
               " is not the " + std::to_string(output.owned_device_bytes) +
               " bytes its output pins");
    expect(stats.context_owned_device_bytes == after.owned_device_bytes,
           "PER_VALUE convex hull context_owned_device_bytes " +
               std::to_string(stats.context_owned_device_bytes) + " is not the " +
               std::to_string(after.owned_device_bytes) + " bytes the context owns after it");
}

// Non-finite distances error only for present nonempty rows; EMPTY/NULL
// operands absorb them under the SQL spatial extension 3.6.4 contract.
void non_finite_distances(Fixture& f) {
    const std::string message =
        "GEOSBuffer: IllegalArgumentException: BufferOp::getResultGeometry distance must be a "
        "finite value";
    auto points = f.decode({"POINT EMPTY", std::nullopt, "POINT(5 -3)"});
    auto regions = f.decode({"POLYGON EMPTY", std::nullopt, "LINESTRING(0 0,1 1)",
                             "MULTIPOLYGON EMPTY", "POINT EMPTY"});
    auto empty_points = f.decode({"POINT EMPTY", std::nullopt, "POINT EMPTY"});
    auto empty_regions = f.decode({"POLYGON EMPTY", std::nullopt, "LINESTRING EMPTY",
                                   "MULTIPOINT EMPTY", "MULTIPOLYGON EMPTY", "POINT EMPTY"});
    expect(f.storage(points.value).kind == CUGEO_GEOMETRY_CUDA_POINT &&
               f.storage(empty_points.value).kind == CUGEO_GEOMETRY_CUDA_POINT &&
               f.storage(regions.value).kind == CUGEO_GEOMETRY_CUDA_REGION &&
               f.storage(empty_regions.value).kind == CUGEO_GEOMETRY_CUDA_REGION,
           "both layouts are buffered");
    // Each row of `geometry` derived at `distance` with `selected`: NULL
    // where `nulls` names it, else POLYGON EMPTY.
    const auto answers = [&](cugeo_geometry_cuda_geometry* geometry, double distance,
                             std::vector<std::uint8_t> const* selected,
                             std::vector<bool> const& nulls, const std::string& name) {
        Geometry out;
        check(f.derive(geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, out, distance, 8, selected),
              f.diagnostic);
        const auto rows = f.storage(out.value);
        expect(rows.rows == nulls.size(), name + ": row count");
        for (std::size_t i = 0; i < nulls.size(); ++i) {
            if (nulls[i]) {
                expect(rows.states[i] == CUGEO_GEOMETRY_CUDA_NULL, name + ": NULL row " + std::to_string(i));
                continue;
            }
            expect(rows.states[i] == CUGEO_GEOMETRY_CUDA_EMPTY && rows.families[i] == 3 &&
                       rows.vertices(i).empty(),
                   name + ": POLYGON EMPTY row " + std::to_string(i));
        }
    };
    const auto raises = [&](cugeo_geometry_cuda_geometry* geometry, double distance,
                            std::vector<std::uint8_t> const* selected, const std::string& name) {
        Geometry out;
        expect(f.derive(geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER, out, distance, 8, selected) ==
                       CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE &&
                   out.value == nullptr && f.diagnostic.status == CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE &&
                   message == f.diagnostic.message,
               name + ": a row neither NULL nor EMPTY raises PostGIS's error");
    };
    for (const double distance : {double(NAN), double(INFINITY), double(-INFINITY)}) {
        const auto name = "distance " + std::to_string(distance);
        raises(points.value, distance, nullptr, name + ", Point layout");
        raises(regions.value, distance, nullptr, name + ", region layout");
        answers(empty_points.value, distance, nullptr, {false, true, false},
                name + ", EMPTY and NULL Points");
        answers(empty_regions.value, distance, nullptr, {false, true, false, false, false, false},
                name + ", EMPTY and NULL rows of every family");
        // Selection decides which rows are read: an unselected nonempty row
        // derives NULL without raising, a selected one raises.
        const std::vector<std::uint8_t> skip_point{1, 1, 0}, read_point{0, 0, 1};
        answers(points.value, distance, &skip_point, {false, true, true},
                name + ", nonempty Point unselected");
        raises(points.value, distance, &read_point, name + ", nonempty Point selected");
        const std::vector<std::uint8_t> skip_line{1, 1, 0, 1, 1}, read_line{0, 0, 1, 0, 0};
        answers(regions.value, distance, &skip_line, {false, true, true, false, false},
                name + ", nonempty line unselected");
        raises(regions.value, distance, &read_line, name + ", nonempty line selected");
    }
}

// Box ordinates of rows longer than a warp, with the deciding vertex on a
// lane other than 0, against the signed-zero rule of
// contracts/geometry-functions.md, "Box".
void signed_zero_boxes(Fixture& f) {
    Ring zeros(40, {0.0, -0.0}), negated(40, {-0.0, 0.0}), shell;
    zeros[37].first = -0.0;
    zeros[13].second = 0.0;
    negated[20].first = 0.0;
    negated[30].second = -0.0;
    for (int i = 0; i <= 36; ++i) shell.push_back({i == 21 ? -0.0 : 0.0, double(i)});
    shell.insert(shell.end(), {{1, 36}, {1, -0.0}, {0, 0}});
    auto geometry = f.upload({{2, {{zeros}}}, {2, {{negated}}}, {3, {{shell}}}});
    const double want[][4] = {
        {-0.0, -0.0, 0.0, 0.0}, {-0.0, -0.0, 0.0, 0.0}, {-0.0, -0.0, 1, 36}};
    for (std::uint32_t k = 0; k < 4; ++k) {
        std::vector<double> ordinate;
        std::vector<std::uint8_t> valid;
        check(f.measure(geometry.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN + k, 3, ordinate, valid),
              f.diagnostic);
        for (std::size_t i = 0; i < 3; ++i) {
            std::uint64_t got, expected;
            std::memcpy(&got, &ordinate[i], sizeof(got));
            std::memcpy(&expected, &want[i][k], sizeof(expected));
            expect(valid[i] && got == expected,
                   "box ordinate " + std::to_string(k) + " bits of signed-zero row " +
                       std::to_string(i));
        }
    }
}

}  // namespace

// The launch seam: the executable exports these, so the SDK's kernel launches
// resolve here before the CUDA runtime.
#undef cudaLaunchKernel
extern "C" __attribute__((visibility("default"))) cudaError_t
cudaLaunchKernel(const void* function, dim3 grid, dim3 block, void** args, size_t shared,
                 cudaStream_t stream) {
    using Launch = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
    static const auto real = cugeo::geometry::cuda::test_support::next_symbol<Launch>("cudaLaunchKernel");
    return real(function, capped(grid), block, args, shared, stream);
}
extern "C" __attribute__((visibility("default"))) cudaError_t
cudaLaunchKernel_ptsz(const void* function, dim3 grid, dim3 block, void** args, size_t shared,
                      cudaStream_t stream) {
    using Launch = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
    static const auto real =
        cugeo::geometry::cuda::test_support::next_symbol<Launch>("cudaLaunchKernel_ptsz");
    return real(function, capped(grid), block, args, shared, stream);
}
extern "C" __attribute__((visibility("default"))) cudaError_t
__cudaLaunchKernel(cudaKernel_t function, dim3 grid, dim3 block, void** args, size_t shared,
                   cudaStream_t stream) {
    using Launch = cudaError_t (*)(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
    static const auto real = cugeo::geometry::cuda::test_support::next_symbol<Launch>("__cudaLaunchKernel");
    return real(function, capped(grid), block, args, shared, stream);
}
extern "C" __attribute__((visibility("default"))) cudaError_t
__cudaLaunchKernel_ptsz(cudaKernel_t function, dim3 grid, dim3 block, void** args, size_t shared,
                        cudaStream_t stream) {
    using Launch = cudaError_t (*)(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
    static const auto real =
        cugeo::geometry::cuda::test_support::next_symbol<Launch>("__cudaLaunchKernel_ptsz");
    return real(function, capped(grid), block, args, shared, stream);
}

// Copies of the convex hull cases in the repeated column: 70, or with
// `--sampled` 6, whose 372 rows are still more segments than CUB's segmented
// sort partitions above (300) and a multi-block hull grid, for racecheck's
// time budget.
constexpr int kHullCopies = 70;
constexpr int kSampledHullCopies = 6;

// With no argument, every case against the checked-in fixtures;
// `--convex-hulls [--sampled]`, only the convex hull cases. With
// `--ringless-fixture PATH --refuses FIELD`, a negative control:
// ringless_parts must refuse PATH by its field FIELD before buffering.
// `--centroid-oracle named` runs the centroid oracle's named cases only, for
// the sanitizer entries' time budget.
int main(int argc, char** argv) {
    try {
        Fixture f;
        if (argc == 5 && std::string(argv[1]) == "--ringless-fixture" &&
            std::string(argv[3]) == "--refuses") {
            try {
                ringless_parts(f, argv[2]);
            } catch (const MalformedField& refused) {
                expect(refused.field == argv[4], refused.what() + std::string(", not ") + argv[4]);
                std::cout << "geometry functions: refused " << refused.field << "\n";
                return 0;
            }
            throw std::runtime_error(std::string(argv[2]) + " was read without refusing " +
                                     argv[4]);
        }
        const auto hulls = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                           "/tests/geometry/fixtures/convex-hull-oracle.tsv";
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--convex-hulls") {
            const bool sampled = argc == 3;
            expect(!sampled || std::string(argv[2]) == "--sampled",
                   "usage: --convex-hulls [--sampled]");
            convex_hulls(f, hulls, sampled ? kSampledHullCopies : kHullCopies);
            convex_hull_scratch();
            convex_hull_label_footprint();
            std::cout << "geometry functions: convex hulls ok\n";
            return 0;
        }
        const bool named = argc >= 3 && std::string(argv[1]) == "--centroid-oracle" &&
                           std::string(argv[2]) == "named";
        const bool hulls_elsewhere = named && argc == 4 && std::string(argv[3]) == "--no-convex-hulls";
        expect(argc == 1 || (named && (argc == 3 || hulls_elsewhere)),
               "usage: [--convex-hulls [--sampled] | --ringless-fixture PATH --refuses FIELD | "
               "--centroid-oracle named [--no-convex-hulls]]");
        measures(f);
        postgis_area_tolerance(f);
        overflowing_differences(f);
        near_overflow_rectangles(f);
        uncertified_overflow_triangles(f);
        npoints_ring_closures(f);
        length_tolerance(f);
        length_grid_passes(f);
        type_codes(f);
        signed_zero_boxes(f);
        centroids(f);
        centroid_empty_as_null(f);
        envelopes(f);
        buffers(f);
        ringless_parts(f, std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                              "/tests/geometry/fixtures/buffer-ringless-oracle.tsv");
        empty_members(f, std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                             "/tests/geometry/fixtures/empty-members-functions-oracle.tsv");
        if (!hulls_elsewhere) {
            convex_hulls(f, hulls, kHullCopies);
            convex_hull_scratch();
            convex_hull_label_footprint();
        }
        non_finite_distances(f);
        centroid_grader_fails_closed();
        centroid_oracle(f, std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                               "/tests/geometry/fixtures/centroid-oracle.tsv",
                        named);
        centroid_rows(f);
        std::cout << "geometry functions: largest centroid deviation " << largest_centroid_deviation
                  << " of K * max(1, M) from the exact centroid, " << largest_reference_deviation
                  << " from PostGIS's (tolerance " << centroid_tolerance::kCentroidRelative
                  << ")\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "geometry functions: ok\n";
    return 0;
}
