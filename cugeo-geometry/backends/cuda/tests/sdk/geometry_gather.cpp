// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_geometry_gather_device: selected rows of one or more geometries into
// one owned geometry. Region rows are compared with their sources through the
// exact per-row ST_Area (bit for bit) plus structure counts and row states;
// Point rows through their exact XY bits, in either layout
// (CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT gathers Point rows into the region layout,
// CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT the NULL and Point rows of region-layout sources
// into the Point layout).
#include "geometry_spans.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void expect_selected_diagnostic(const cugeo_geometry_cuda_diagnostic& diagnostic, std::uint32_t source,
                                std::uint64_t row, std::uint64_t position) {
    expect(diagnostic.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "gather diagnostic classification");
    const std::string message(diagnostic.message);
    const auto item = [&](const char* name, std::uint64_t value) {
        return message.find(std::string(name) + std::to_string(value) + " ") != std::string::npos;
    };
    expect(item("source ", source), "CONTRACT gather diagnostic source: " + message);
    expect(item("selected row ", row), "CONTRACT gather diagnostic row: " + message);
    expect(item("position ", position), "CONTRACT gather earliest position: " + message);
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

void driver(CUresult status, const char* what) {
    if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("CUDA driver: ") + what);
}

struct GeometryOwner {
    cugeo_geometry_cuda_geometry* value{};
    GeometryOwner() = default;
    GeometryOwner(GeometryOwner&& other) noexcept : value(other.value) { other.value = nullptr; }
    GeometryOwner(const GeometryOwner&) = delete;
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

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t value, std::int32_t srid = 3857) {
    cugeo_geometry_cuda_geometry_identity result{};
    result.hi = result.assurance_hi = value;
    result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.srid = srid;
    return result;
}

// Host region rows; a row is a list of parts, a part a list of closed rings.
using Ring = std::vector<std::pair<double, double>>;
using Part = std::vector<Ring>;
struct RegionRow {
    std::uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY, family = 3;
    std::vector<Part> parts;
};

Ring square(double x, double y, double side) {
    return {{x, y}, {x + side, y}, {x + side, y + side}, {x, y + side}, {x, y}};
}

struct RegionStorage {
    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, families, dimensions;
    std::vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    explicit RegionStorage(const std::vector<RegionRow>& rows) {
        for (const auto& row : rows) {
            states.push_back(row.state);
            families.push_back(row.family);
            dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            for (const auto& part : row.parts) {
                for (const auto& ring : part) {
                    for (auto [x, y] : ring) coordinates.insert(coordinates.end(), {x, y, 0.0, 0.0});
                    ring_coordinates.push_back(coordinates.size() / 4);
                }
                part_rings.push_back(ring_coordinates.size() - 1);
            }
            row_parts.push_back(part_rings.size() - 1);
        }
    }
    cugeo_geometry_cuda_geometry_desc desc(cugeo_geometry_cuda_geometry_identity id) const {
        auto result = descriptor<cugeo_geometry_cuda_geometry_desc>();
        result.kind = CUGEO_GEOMETRY_CUDA_REGION;
        result.rows = states.size();
        result.parts = part_rings.size() - 1;
        result.rings = ring_coordinates.size() - 1;
        result.vertices = coordinates.size() / 4;
        result.coordinate_stride_bytes = 32;
        result.coordinates_bytes = coordinates.size() * sizeof(double);
        result.states_bytes = result.dimensions_bytes = result.families_bytes = states.size();
        result.row_parts_bytes = row_parts.size() * 8;
        result.part_rings_bytes = part_rings.size() * 8;
        result.ring_coordinates_bytes = ring_coordinates.size() * 8;
        result.coordinates = coordinates.empty() ? nullptr : coordinates.data();
        result.states = states.data();
        result.families = families.data();
        result.dimensions = dimensions.data();
        result.row_parts = row_parts.data();
        result.part_rings = part_rings.data();
        result.ring_coordinates = ring_coordinates.data();
        result.identity = id;
        return result;
    }
    std::uint64_t parts(std::uint64_t row) const { return row_parts[row + 1] - row_parts[row]; }
    std::uint64_t rings(std::uint64_t row) const {
        return part_rings[row_parts[row + 1]] - part_rings[row_parts[row]];
    }
    std::uint64_t vertices(std::uint64_t row) const {
        return ring_coordinates[part_rings[row_parts[row + 1]]] -
               ring_coordinates[part_rings[row_parts[row]]];
    }
};

// Source A: a holed Polygon, a MultiPolygon with a holed part, NULL, EMPTY,
// a triangle, and a LineString-free Polygon with two holes.
std::vector<RegionRow> rows_a() {
    std::vector<RegionRow> rows(6);
    rows[0].parts = {{square(0, 0, 4), square(1, 1, 1)}};
    rows[1].family = 6;
    rows[1].parts = {{square(10, 10, 1)}, {square(20, 20, 2), square(20.5, 20.5, 0.5)}};
    rows[2].state = CUGEO_GEOMETRY_CUDA_NULL;
    rows[3].state = CUGEO_GEOMETRY_CUDA_EMPTY;
    rows[4].parts = {{{{30, 30}, {33, 30}, {30, 34}, {30, 30}}}};
    rows[5].parts = {{square(40, 40, 10), square(41, 41, 1), square(45, 45, 2)}};
    return rows;
}

// Source B: a three-part MultiPolygon and a Polygon.
std::vector<RegionRow> rows_b() {
    std::vector<RegionRow> rows(2);
    rows[0].family = 6;
    rows[0].parts = {{square(-5, -5, 1)}, {square(-8, -8, 2)}, {square(-12, -12, 3)}};
    rows[1].parts = {{square(100, 100, 0.25)}};
    return rows;
}

// Variable-size Polygons and MultiPolygons, for multi-block passes.
std::vector<RegionRow> rows_many(std::size_t count) {
    std::mt19937_64 random(7);
    std::vector<RegionRow> rows(count);
    for (std::size_t r = 0; r < count; ++r) {
        auto& row = rows[r];
        const double x = double(r % 97) * 30, y = double(r / 97) * 30;
        const auto kind = random() % 7;
        if (kind == 0) {
            row.state = CUGEO_GEOMETRY_CUDA_NULL;
            continue;
        }
        if (kind == 1) {
            row.state = CUGEO_GEOMETRY_CUDA_EMPTY;
            continue;
        }
        const auto parts = kind >= 5 ? 1 + random() % 4 : 1;
        row.family = kind >= 5 ? 6 : 3;
        for (std::uint64_t p = 0; p < parts; ++p) {
            const double side = 4 + double(random() % 3);
            Part part{square(x + 6.5 * p, y, side)};
            for (std::uint64_t h = 0; h < random() % 3; ++h)
                part.push_back(square(x + 6.5 * p + 0.5 + 1.2 * h, y + 0.5, 1));
            row.parts.push_back(part);
        }
    }
    return rows;
}

struct DeviceBuffer {
    CUdeviceptr value{};
    explicit DeviceBuffer(std::size_t bytes) {
        if (bytes) driver(cuMemAlloc(&value, bytes), "device alloc");
    }
    ~DeviceBuffer() {
        if (value) cuMemFree(value);
    }
    template <class T>
    const T* as() const {
        return reinterpret_cast<const T*>(value);
    }
};

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    ContextOwner context;
    CUcontext native{}, previous{};
    int32_t ordinal = -1;
    CUstream producer{};
    std::vector<std::unique_ptr<DeviceBuffer>> spans;

    explicit Fixture(std::uint64_t owned_device_bytes = UINT64_C(512) * 1024 * 1024) {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = owned_device_bytes;

        options.host_output_bytes = UINT64_C(64) * 1024 * 1024;
        options.output_rows = UINT64_C(1) << 20;
        options.point_tile = 128;
        options.work_per_launch = 128;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context.value, &diagnostic), diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context.value, &native, &ordinal, &diagnostic),
              diagnostic);
        driver(cuCtxGetCurrent(&previous), "current context");
        driver(cuCtxSetCurrent(native), "bind context");
        driver(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING), "producer stream");
    }
    ~Fixture() {
        cuCtxSetCurrent(native);
        if (producer) cuStreamSynchronize(producer);
        spans.clear();
        if (producer) cuStreamDestroy(producer);
        cuCtxSetCurrent(previous);
    }

    // Uploaded on the producer stream without synchronizing: the SDK call
    // must order itself after producer_stream.
    template <class T>
    const T* upload(const std::vector<T>& values) {
        if (values.empty()) return nullptr;
        spans.push_back(std::make_unique<DeviceBuffer>(values.size() * sizeof(T)));
        driver(cuMemcpyHtoDAsync(spans.back()->value, values.data(), values.size() * sizeof(T),
                                 producer),
               "span upload");
        return spans.back()->as<T>();
    }

    GeometryOwner upload(const cugeo_geometry_cuda_geometry_desc& desc) {
        GeometryOwner result;
        check(cugeo_geometry_cuda_geometry_upload(context.value, &desc, &result.value, &diagnostic), diagnostic);
        return result;
    }

    cugeo_geometry_cuda_cuda_geometry_gather_desc selection(const std::vector<std::uint64_t>& rows,
                                              const std::vector<std::uint32_t>& sources,
                                              cugeo_geometry_cuda_geometry_identity id) {
        auto result = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
        result.count = rows.size();
        result.rows = upload(rows);
        result.rows_bytes = rows.size() * 8;
        if (!sources.empty()) {
            result.source_of = upload(sources);
            result.source_of_bytes = sources.size() * 4;
        }
        result.identity = id;
        result.cuda_context = native;
        result.producer_stream = producer;
        result.device_ordinal = ordinal;
        return result;
    }

    cugeo_geometry_cuda_status gather(std::vector<cugeo_geometry_cuda_geometry*> sources, const std::vector<std::uint64_t>& rows,
                        const std::vector<std::uint32_t>& source_of, GeometryOwner& out,
                        cugeo_geometry_cuda_geometry_identity id = identity(900), cugeo_geometry_cuda_stats* stats = nullptr,
                        std::uint32_t flags = 0) {
        auto desc = selection(rows, source_of, id);
        desc.flags = flags;
        return cugeo_geometry_cuda_geometry_gather_device(context.value, sources.data(),
                                            static_cast<std::uint32_t>(sources.size()), &desc,
                                            &out.value, stats, &diagnostic);
    }

    std::uint64_t owned_bytes() {
        auto result = descriptor<cugeo_geometry_cuda_memory_info>();
        check(cugeo_geometry_cuda_context_get_memory_info(context.value, &result, &diagnostic), diagnostic);
        return result.owned_device_bytes;
    }

    cugeo_geometry_cuda_geometry_info info(cugeo_geometry_cuda_geometry* geometry) {
        auto result = descriptor<cugeo_geometry_cuda_geometry_info>();
        check(cugeo_geometry_cuda_geometry_get_info(context.value, geometry, &result, &diagnostic), diagnostic);
        return result;
    }

    std::vector<std::uint8_t> states(cugeo_geometry_cuda_geometry* geometry) {
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
        cugeo_geometry_cuda_device_lease* lease{};
        check(cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry, producer, &view, &lease, &diagnostic),
              diagnostic);
        std::vector<std::uint8_t> result(view.length);
        if (view.length)
            driver(cuMemcpyDtoHAsync(result.data(), reinterpret_cast<CUdeviceptr>(view.states),
                                     view.length, producer),
                   "state download");
        driver(cuStreamSynchronize(producer), "state sync");
        check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic);
        return result;
    }

    // ST_Area of left[left_rows[i]] and right[right_rows[i]] (value, validity).
    struct Areas {
        std::vector<double> left, right;
        std::vector<std::uint8_t> left_valid, right_valid;
    };
    Areas areas(cugeo_geometry_cuda_geometry* left, const std::vector<std::uint64_t>& left_rows,
                cugeo_geometry_cuda_geometry* right, const std::vector<std::uint64_t>& right_rows) {
        auto desc = descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
        desc.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY;
        desc.count = left_rows.size();
        desc.left_rows = upload(left_rows);
        desc.right_rows = upload(right_rows);
        desc.left_rows_bytes = desc.right_rows_bytes = left_rows.size() * 8;
        desc.cuda_context = native;
        desc.producer_stream = producer;
        desc.device_ordinal = ordinal;
        ResultOwner result;
        check(cugeo_geometry_cuda_measure_region_pair_areas_device(context.value, left, right, &desc,
                                                     &result.value, nullptr, &diagnostic),
              diagnostic);
        const auto n = left_rows.size();
        Areas out{std::vector<double>(n), std::vector<double>(n), std::vector<std::uint8_t>(n),
                  std::vector<std::uint8_t>(n)};
        std::vector<std::uint64_t> l(n), r(n);
        std::vector<double> overlap(n);
        std::vector<std::uint8_t> overlap_valid(n);
        check(cugeo_geometry_cuda_result_copy_region_pair_areas_host(
                  result.value, l.data(), r.data(), out.left.data(), out.right.data(),
                  overlap.data(), out.left_valid.data(), out.right_valid.data(),
                  overlap_valid.data(), n, &diagnostic),
              diagnostic);
        return out;
    }
};

// Gathered row i must equal row rows[i] of source source_of[i] exactly.
void expect_region_rows(Fixture& f, cugeo_geometry_cuda_geometry* gathered,
                        const std::vector<cugeo_geometry_cuda_geometry*>& sources,
                        const std::vector<const RegionStorage*>& storage,
                        const std::vector<std::uint64_t>& rows,
                        const std::vector<std::uint32_t>& source_of, const std::string& label) {
    const auto info = f.info(gathered);
    std::uint64_t parts = 0, rings = 0, vertices = 0;
    std::uint32_t families = 0;
    std::vector<std::uint8_t> expected_states;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto s = source_of.empty() ? 0u : source_of[i];
        if (rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) {
            expected_states.push_back(CUGEO_GEOMETRY_CUDA_NULL);
            families |= CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
            continue;
        }
        const auto& source = *storage[s];
        parts += source.parts(rows[i]);
        rings += source.rings(rows[i]);
        vertices += source.vertices(rows[i]);
        expected_states.push_back(source.states[rows[i]]);
        families |= source.families[rows[i]] == 6 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
    }
    expect(info.kind == CUGEO_GEOMETRY_CUDA_REGION && info.rows == rows.size() && info.parts == parts &&
               info.rings == rings && info.vertices == vertices,
           label + ": structure counts");
    expect(info.family_mask == families, label + ": family mask");
    expect(info.axes_mask == (rows.empty() ? 0u : unsigned(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY)),
           label + ": axes mask");
    expect(info.identity.hi == 900, label + ": identity");
    expect(f.states(gathered) == expected_states, label + ": row states");
    for (std::uint32_t s = 0; s < sources.size(); ++s) {
        std::vector<std::uint64_t> left, right;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if ((source_of.empty() ? 0u : source_of[i]) != s || rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW)
                continue;
            left.push_back(rows[i]);
            right.push_back(i);
        }
        if (left.empty()) continue;
        const auto areas = f.areas(sources[s], left, gathered, right);
        for (std::size_t k = 0; k < left.size(); ++k) {
            expect(areas.left_valid[k] == areas.right_valid[k] &&
                       std::memcmp(&areas.left[k], &areas.right[k], sizeof(double)) == 0,
                   label + ": area of gathered row " + std::to_string(right[k]));
        }
    }
}

void regions() {
    Fixture f;
    const RegionStorage a(rows_a()), b(rows_b());
    auto ga = f.upload(a.desc(identity(101)));
    auto gb = f.upload(b.desc(identity(102)));
    const std::vector<const RegionStorage*> both{&a, &b};
    for (const auto& sources : std::vector<std::vector<cugeo_geometry_cuda_geometry*>>{
             {ga.value}, {ga.value, gb.value}}) {
        GeometryOwner out;
        check(f.gather(sources, {}, {}, out), f.diagnostic);
        const auto info = f.info(out.value);
        expect(info.kind == CUGEO_GEOMETRY_CUDA_REGION && info.rows == 0 && info.parts == 0 &&
                   info.vertices == 0 && info.family_mask == 0,
               "empty region gather");
    }
    // Every row, in order.
    {
        std::vector<std::uint64_t> rows{0, 1, 2, 3, 4, 5};
        GeometryOwner out;
        check(f.gather({ga.value}, rows, {}, out), f.diagnostic);
        expect_region_rows(f, out.value, {ga.value}, both, rows, {}, "all rows");
    }
    // Repeats, reordering, holes, NULL and EMPTY rows.
    {
        std::vector<std::uint64_t> rows{4, 1, 1, 0, 4, 3, 2, 5, 0};
        GeometryOwner out;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        const auto before = cugeo::geometry::cuda::test_support::device_to_host_copies();
        check(f.gather({ga.value}, rows, {}, out, identity(900), &stats), f.diagnostic);
        const auto copied = cugeo::geometry::cuda::test_support::device_to_host_copies() - before;
        expect_region_rows(f, out.value, {ga.value}, both, rows, {}, "repeats");
        expect(stats.output_count == rows.size() && stats.retained_bytes > 0, "region stats");
        expect(copied.copies != 0 && copied.bytes != 0, "SETUP gather D2H observer");
        // api.h cugeo_geometry_cuda_stats includes control readbacks in d2h_bytes; this
        // gather's reported bytes must match the recorder's observed copies.
        expect(stats.d2h_bytes == copied.bytes, "CONTRACT gather d2h bytes: reported " +
                   std::to_string(stats.d2h_bytes) + ", observed " + std::to_string(copied.bytes));
        std::cout << "gather d2h reported=" << stats.d2h_bytes << " observed=" << copied.bytes << '\n';
    }
    // Two sources, mixed Polygon / MultiPolygon, NULL output rows.
    {
        std::vector<std::uint64_t> rows{0, 1, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 1, 0, 5, 0};
        std::vector<std::uint32_t> source_of{1, 0, 0, 1, 0, 0, 1};
        GeometryOwner out;
        check(f.gather({ga.value, gb.value}, rows, source_of, out), f.diagnostic);
        expect_region_rows(f, out.value, {ga.value, gb.value}, both, rows, source_of,
                           "two sources");
        // A gathered geometry is itself a source.
        std::vector<std::uint64_t> again{6, 2, 0, 0};
        GeometryOwner chained;
        check(f.gather({out.value}, again, {}, chained), f.diagnostic);
        std::vector<std::uint64_t> through{0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 0, 0};
        std::vector<std::uint32_t> through_source{1, 0, 1, 1};
        expect_region_rows(f, chained.value, {ga.value, gb.value}, both, through, through_source,
                           "chained");
    }
    // Only NULL rows.
    {
        std::vector<std::uint64_t> rows(3, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW);
        GeometryOwner out;
        check(f.gather({ga.value}, rows, {}, out), f.diagnostic);
        expect_region_rows(f, out.value, {ga.value}, both, rows, {}, "NULL rows");
    }
    // Many rows: multi-block passes and scans.
    {
        const RegionStorage many(rows_many(3000));
        auto gm = f.upload(many.desc(identity(103)));
        std::mt19937_64 random(11);
        std::vector<std::uint64_t> rows(20000);
        for (auto& row : rows) row = random() % 3000;
        GeometryOwner out;
        check(f.gather({gm.value}, rows, {}, out), f.diagnostic);
        expect_region_rows(f, out.value, {gm.value}, {&many}, rows, {}, "many rows");
    }
}

void refusals() {
    Fixture f;
    const RegionStorage a(rows_a()), b(rows_b());
    auto ga = f.upload(a.desc(identity(101)));
    auto gb = f.upload(b.desc(identity(102, 4326)));
    std::vector<double> xy{1, 2, 0, 0};
    std::vector<std::uint8_t> state{CUGEO_GEOMETRY_CUDA_NONEMPTY}, dimension{CUGEO_GEOMETRY_CUDA_XY};
    auto point_desc = descriptor<cugeo_geometry_cuda_geometry_desc>();
    point_desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
    point_desc.rows = point_desc.vertices = 1;
    point_desc.coordinate_stride_bytes = 32;
    point_desc.coordinates_bytes = 32;
    point_desc.states_bytes = point_desc.dimensions_bytes = 1;
    point_desc.coordinates = xy.data();
    point_desc.states = state.data();
    point_desc.dimensions = dimension.data();
    point_desc.identity = identity(104);
    auto gp = f.upload(point_desc);
    const auto refused = [&](cugeo_geometry_cuda_status expected, std::vector<cugeo_geometry_cuda_geometry*> sources,
                             std::vector<std::uint64_t> rows, std::vector<std::uint32_t> source_of,
                             cugeo_geometry_cuda_geometry_identity id, const std::string& needle,
                             const std::string& label, std::uint32_t flags = 0) {
        GeometryOwner out;
        out.value = reinterpret_cast<cugeo_geometry_cuda_geometry*>(1);
        const auto status = f.gather(sources, rows, source_of, out, id, nullptr, flags);
        const bool published = out.value != nullptr;
        out.value = nullptr;
        expect(status == expected && !published,
               label + ": status " + std::to_string(status) + " " + f.diagnostic.message);
        expect(std::string(f.diagnostic.message).find(needle) != std::string::npos,
               label + ": diagnostic " + f.diagnostic.message);
    };
    refused(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, {ga.value}, {1, 2, 6, 9}, {}, identity(900), "position 2",
            "row == extent");
    refused(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, {ga.value, ga.value}, {1, 2, 3}, {0, 1, 2}, identity(900),
            "position 2", "source index");
    refused(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, {ga.value, ga.value}, {1}, {}, identity(900),
            "per-row source", "several sources without source_of");
    refused(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, {ga.value, gp.value}, {0}, {0}, identity(900), "kinds",
            "mixed kinds");
    refused(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, {ga.value, gp.value}, {0, 1}, {0, 1}, identity(900),
            "position 1", "mixed kind invalid Point row", CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT);
    refused(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, {ga.value, gb.value}, {0}, {0}, identity(900), "SRID",
            "mixed SRID");
    auto stale = identity(900);
    stale.assurance_hi = 901;
    refused(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, {ga.value}, {0}, {}, stale, "another geometry version",
            "stale VALID output");
    auto unknown = identity(900);
    unknown.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID + 1;
    refused(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, {ga.value}, {0}, {}, unknown, "assurance tag",
            "unknown output tag");
    auto unchecked_id = identity(105);
    unchecked_id.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    unchecked_id.assurance_hi = 0;
    auto unchecked = f.upload(a.desc(unchecked_id));
    refused(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, {ga.value, unchecked.value}, {0, 0}, {0, 1}, identity(900),
            "VALID gather output needs VALID sources", "VALID output from an unchecked source");
    for (const auto tag : {CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID}) {
        auto output_id = identity(902);
        output_id.assurance = tag;
        output_id.assurance_hi = 0;
        GeometryOwner out;
        check(f.gather({ga.value, unchecked.value}, {0, 0}, {0, 1}, out, output_id),
              f.diagnostic);
        expect(f.info(out.value).identity.assurance == tag,
               "an unchecked or INVALID output takes any sources");
    }
    GeometryOwner out;
    std::vector<cugeo_geometry_cuda_geometry*> none;
    auto desc = f.selection({0}, {}, identity(900));
    expect(cugeo_geometry_cuda_geometry_gather_device(f.context.value, none.data(), 0, &desc, &out.value,
                                        nullptr, &f.diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               !out.value,
           "no source");
}

// MultiPoint/MultiLineString sources gather (rows are copied), and the
// output keeps their executable gate: an operation that does not execute
// those families still refuses it.
void decode_only_families() {
    Fixture f;
    // ISO WKB rows: MULTIPOINT((1 2), (3 4)), MULTILINESTRING((0 0, 1 1),
    // (2 2, 3 2)) and a 2 x 2 square POLYGON.
    std::vector<std::uint8_t> payload;
    const auto u8 = [&](std::uint8_t v) { payload.push_back(v); };
    const auto u32 = [&](std::uint32_t v) {
        for (int i = 0; i < 4; ++i) payload.push_back(std::uint8_t(v >> (8 * i)));
    };
    const auto f64 = [&](double v) {
        std::uint64_t bits;
        std::memcpy(&bits, &v, 8);
        for (int i = 0; i < 8; ++i) payload.push_back(std::uint8_t(bits >> (8 * i)));
    };
    std::vector<std::int32_t> offsets{0};
    u8(1); u32(4); u32(2);
    for (auto [x, y] : {std::pair{1.0, 2.0}, std::pair{3.0, 4.0}}) { u8(1); u32(1); f64(x); f64(y); }
    offsets.push_back(std::int32_t(payload.size()));
    u8(1); u32(5); u32(2);
    for (auto [x0, y0, x1, y1] : {std::array{0.0, 0.0, 1.0, 1.0}, std::array{2.0, 2.0, 3.0, 2.0}}) {
        u8(1); u32(2); u32(2);
        f64(x0); f64(y0); f64(x1); f64(y1);
    }
    offsets.push_back(std::int32_t(payload.size()));
    u8(1); u32(3); u32(1); u32(5);
    for (auto [x, y] : square(0, 0, 2)) { f64(x); f64(y); }
    offsets.push_back(std::int32_t(payload.size()));
    auto in = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    in.kind = CUGEO_GEOMETRY_CUDA_ANY;
    in.rows = 3;
    in.payload = payload.data();
    in.payload_bytes = payload.size();
    in.offsets = offsets.data();
    in.offsets_bytes = offsets.size() * 4;
    in.identity = identity(201);
    GeometryOwner source;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context.value, &in, &source.value, nullptr, &f.diagnostic),
          f.diagnostic);
    GeometryOwner out;
    check(f.gather({source.value}, {2, 0, 1, 0}, {}, out, identity(900)), f.diagnostic);
    const auto info = f.info(out.value);
    expect(info.rows == 4 && info.parts == 7 && info.vertices == 13 &&
               info.family_mask ==
                   (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON),
           "decode-only gather structure");
    bool refused = false;
    try {
        (void)f.areas(out.value, {0}, out.value, {0});
    } catch (const std::exception& error) {
        refused = std::string(error.what()).find("not executable") != std::string::npos;
    }
    expect(refused, "a gather of decode-only rows keeps the executable gate");
}

void points() {
    Fixture f;
    std::vector<double> xy_a{1.5, -2.25, 7, 8, 0, 0, 0, 0, 3.125, 4.5, 0, 0};
    std::vector<std::uint8_t> states_a{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY};
    std::vector<double> xy_b{-1e300, 5e-300, 0, 0};
    std::vector<std::uint8_t> states_b{CUGEO_GEOMETRY_CUDA_NONEMPTY};
    const auto desc = [](std::vector<double>& xy, std::vector<std::uint8_t>& states,
                         std::vector<std::uint8_t>& dims, std::uint64_t id) {
        dims.assign(states.size(), CUGEO_GEOMETRY_CUDA_XY);
        auto result = descriptor<cugeo_geometry_cuda_geometry_desc>();
        result.kind = CUGEO_GEOMETRY_CUDA_POINT;
        result.rows = result.vertices = states.size();
        result.coordinate_stride_bytes = 32;
        result.coordinates_bytes = xy.size() * sizeof(double);
        result.states_bytes = result.dimensions_bytes = states.size();
        result.coordinates = xy.data();
        result.states = states.data();
        result.dimensions = dims.data();
        result.identity = identity(id);
        return result;
    };
    std::vector<std::uint8_t> dims_a, dims_b;
    auto ga = f.upload(desc(xy_a, states_a, dims_a, 201));
    auto gb = f.upload(desc(xy_b, states_b, dims_b, 202));
    {
        GeometryOwner out;
        check(f.gather({ga.value}, {}, {}, out), f.diagnostic);
        const auto info = f.info(out.value);
        expect(info.kind == CUGEO_GEOMETRY_CUDA_POINT && info.rows == 0 && info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
               "empty point gather");
    }
    std::vector<std::uint64_t> rows{2, 0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 0, 1, 2, 0};
    std::vector<std::uint32_t> source_of{0, 1, 0, 0, 0, 0, 1};
    GeometryOwner out;
    check(f.gather({ga.value, gb.value}, rows, source_of, out), f.diagnostic);
    const auto info = f.info(out.value);
    expect(info.kind == CUGEO_GEOMETRY_CUDA_POINT && info.rows == rows.size() && info.vertices == rows.size() &&
               info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT && info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
           "point gather info");
    expect(f.states(out.value) == std::vector<std::uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                                           CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL,
                                                           CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY},
           "point gather states");
    auto selection = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    std::vector<std::uint64_t> all{0, 1, 2, 3, 4, 5, 6};
    selection.count = all.size();
    selection.rows = f.upload(all);
    selection.rows_bytes = all.size() * 8;
    selection.cuda_context = f.native;
    selection.producer_stream = f.producer;
    selection.device_ordinal = f.ordinal;
    ResultOwner coordinates;
    check(cugeo_geometry_cuda_gather_point_coordinates_device(f.context.value, out.value, &selection,
                                                &coordinates.value, nullptr, &f.diagnostic),
          f.diagnostic);
    std::vector<double> x(all.size()), y(all.size());
    std::vector<std::uint8_t> valid(all.size());
    check(cugeo_geometry_cuda_result_copy_point_coordinates_host(coordinates.value, x.data(), y.data(),
                                                   valid.data(), all.size(), &f.diagnostic),
          f.diagnostic);
    const std::vector<double> ex{3.125, -1e300, 0, 1.5, 0, 3.125, -1e300};
    const std::vector<double> ey{4.5, 5e-300, 0, -2.25, 0, 4.5, 5e-300};
    const std::vector<std::uint8_t> ev{1, 1, 0, 1, 0, 1, 1};
    expect(valid == ev, "point gather validity");
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (!ev[i]) continue;
        expect(std::memcmp(&x[i], &ex[i], 8) == 0 && std::memcmp(&y[i], &ey[i], 8) == 0,
               "point gather XY bits at " + std::to_string(i));
    }
}


// Adversarial selections: the earliest of several invalid positions across
// blocks, a NULL row with an out-of-range source, nothing published and no
// owned bytes kept after a refusal, EMPTY-only rows (no vertex), sources
// released before the output is read, mixed Point dimensions, a budget too
// small for the output (CUGEO_GEOMETRY_CUDA_CAPACITY, then a fitting gather succeeds), and
// large Point and region gathers.
void adversarial() {
    {
        Fixture f;
        const RegionStorage many(rows_many(3000));
        auto gm = f.upload(many.desc(identity(103)));
        const auto baseline = f.owned_bytes();
        std::vector<std::uint64_t> rows(20000);
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = i % 3000;
        rows[19990] = 3000;
        rows[15000] = UINT64_C(1) << 40;
        rows[17000] = 3000;
        const auto first_invalid = std::min({std::size_t(19990), std::size_t(15000),
                                              std::size_t(17000)});
        std::vector<std::uint32_t> source_of(rows.size(), 0);
        source_of[first_invalid] = 1;
        GeometryOwner out;
        expect(f.gather({gm.value, gm.value}, rows, source_of, out) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !out.value,
               "earliest invalid: status");
        expect_selected_diagnostic(f.diagnostic, source_of[first_invalid], rows[first_invalid],
                                   first_invalid);
        expect(f.owned_bytes() == baseline, "earliest invalid: owned bytes kept");
        // A NULL row naming a source that does not exist is refused too.
        GeometryOwner null_out;
        expect(f.gather({gm.value, gm.value}, {0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW}, {0, 2}, null_out) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   !null_out.value,
               std::string("NULL row, bad source: ") + f.diagnostic.message);
        expect_selected_diagnostic(f.diagnostic, 2, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 1);
        expect(f.owned_bytes() == baseline, "NULL row, bad source: owned bytes kept");
    }
    {
        Fixture f;
        const RegionStorage a(rows_a());
        std::vector<std::uint64_t> rows{3, 3, 2, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 3};
        GeometryOwner out;
        {
            auto ga = f.upload(a.desc(identity(101)));
            check(f.gather({ga.value}, rows, {}, out), f.diagnostic);
            const auto info = f.info(out.value);
            expect(info.rows == 5 && info.parts == 0 && info.rings == 0 && info.vertices == 0,
                   "EMPTY-only: counts");
            expect(f.states(out.value) == std::vector<std::uint8_t>{CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_EMPTY,
                                                                   CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NULL,
                                                                   CUGEO_GEOMETRY_CUDA_EMPTY},
                   "EMPTY-only: states");
        }
        // The output owns its rows: gather rows of a source, release it,
        // then compare against a fresh upload of the same rows.
        std::vector<std::uint64_t> kept{5, 0, 1, 4, 1};
        GeometryOwner gathered;
        {
            auto ga = f.upload(a.desc(identity(104)));
            check(f.gather({ga.value}, kept, {}, gathered), f.diagnostic);
        }
        auto fresh = f.upload(a.desc(identity(105)));
        expect_region_rows(f, gathered.value, {fresh.value}, {&a}, kept, {},
                           "released source");
    }
    {
        Fixture f;
        std::vector<double> xy{1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<std::uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY},
            dims{CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_XYZM};
        auto desc = descriptor<cugeo_geometry_cuda_geometry_desc>();
        desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
        desc.rows = desc.vertices = 2;
        desc.coordinate_stride_bytes = 32;
        desc.coordinates_bytes = xy.size() * sizeof(double);
        desc.states_bytes = desc.dimensions_bytes = 2;
        desc.coordinates = xy.data();
        desc.states = states.data();
        desc.dimensions = dims.data();
        desc.identity = identity(301);
        auto gp = f.upload(desc);
        GeometryOwner out;
        check(f.gather({gp.value}, {1, 1}, {}, out), f.diagnostic);
        expect(f.info(out.value).axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM, "Point XYZM axes");
        GeometryOwner mixed;
        check(f.gather({gp.value}, {0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW}, {}, mixed), f.diagnostic);
        expect(f.info(mixed.value).axes_mask == (CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ | CUGEO_GEOMETRY_CUDA_AXES_MASK_XY),
               "Point XYZ + NULL axes");
        const auto baseline = f.owned_bytes();
        GeometryOwner refused;
        expect(f.gather({gp.value}, {0, 2}, {}, refused) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   !refused.value && f.owned_bytes() == baseline,
               "Point out of range: refused, nothing kept");
        // Large Point gather: 4M rows, output row i is source row 999 - i % 1000.
        std::vector<double> big_xy(4 * 1000);
        std::vector<std::uint8_t> big_states(1000, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        for (std::size_t i = 0; i < 1000; ++i) big_xy[4 * i] = double(i);
        std::vector<std::uint8_t> big_dims;
        big_dims.assign(1000, CUGEO_GEOMETRY_CUDA_XY);
        auto big = desc;
        big.rows = big.vertices = 1000;
        big.coordinates_bytes = big_xy.size() * sizeof(double);
        big.states_bytes = big.dimensions_bytes = 1000;
        big.coordinates = big_xy.data();
        big.states = big_states.data();
        big.dimensions = big_dims.data();
        big.identity = identity(302);
        auto gb = f.upload(big);
        std::vector<std::uint64_t> rows(UINT64_C(4) << 20);
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = 999 - i % 1000;
        GeometryOwner large;
        check(f.gather({gb.value}, rows, {}, large), f.diagnostic);
        expect(f.info(large.value).rows == rows.size(), "large Point rows");
        auto selection = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        std::vector<std::uint64_t> probe{0, 1, 999, 1000, (UINT64_C(4) << 20) - 1};
        selection.count = probe.size();
        selection.rows = f.upload(probe);
        selection.rows_bytes = probe.size() * 8;
        selection.cuda_context = f.native;
        selection.producer_stream = f.producer;
        selection.device_ordinal = f.ordinal;
        ResultOwner coordinates;
        check(cugeo_geometry_cuda_gather_point_coordinates_device(f.context.value, large.value, &selection,
                                                    &coordinates.value, nullptr, &f.diagnostic),
              f.diagnostic);
        std::vector<double> x(probe.size()), y(probe.size());
        std::vector<std::uint8_t> valid(probe.size());
        check(cugeo_geometry_cuda_result_copy_point_coordinates_host(coordinates.value, x.data(), y.data(),
                                                       valid.data(), probe.size(), &f.diagnostic),
              f.diagnostic);
        for (std::size_t k = 0; k < probe.size(); ++k)
            expect(valid[k] && x[k] == double(999 - probe[k] % 1000),
                   "large Point row " + std::to_string(probe[k]));
    }
    {
        // Large region gather: 400000 rows over 3000 variable-size sources.
        Fixture f(UINT64_C(2) << 30);
        const RegionStorage many(rows_many(3000));
        auto gm = f.upload(many.desc(identity(103)));
        std::mt19937_64 random(13);
        std::vector<std::uint64_t> rows(400000);
        for (auto& row : rows) row = random() % 3001 == 3000 ? CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW : random() % 3000;
        GeometryOwner out;
        check(f.gather({gm.value}, rows, {}, out), f.diagnostic);
        expect_region_rows(f, out.value, {gm.value}, {&many}, rows, {}, "large region");
    }
    {
        // A budget that holds the sources but not the output.
        const RegionStorage many(rows_many(3000));
        std::uint64_t source_bytes = 0;
        {
            Fixture probe;
            const auto before = probe.owned_bytes();
            auto gm = probe.upload(many.desc(identity(103)));
            source_bytes = probe.owned_bytes() - before;
        }
        // The selection scratch (about 1.5 MiB) fits; the output (tens of MiB) does not.
        Fixture f(source_bytes + (UINT64_C(4) << 20));
        auto gm = f.upload(many.desc(identity(103)));
        const auto baseline = f.owned_bytes();
        std::vector<std::uint64_t> rows(60000);
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = i % 3000;
        GeometryOwner out;
        const auto status = f.gather({gm.value}, rows, {}, out);
        expect(status == CUGEO_GEOMETRY_CUDA_CAPACITY && !out.value,
               "small budget: status " + std::to_string(status) + " " + f.diagnostic.message);
        expect(f.owned_bytes() == baseline, "small budget: owned bytes kept");
        GeometryOwner fits;
        std::vector<std::uint64_t> few{5, 6, 7};
        check(f.gather({gm.value}, few, {}, fits), f.diagnostic);
        expect_region_rows(f, fits.value, {gm.value}, {&many}, few, {}, "small budget, fits");
    }
}

// Host Point-layout rows: state, dimension and the four coordinate slots.
struct PointRow {
    std::uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY, dimension = CUGEO_GEOMETRY_CUDA_XY;
    double x = 0, y = 0, z = 0, m = 0;
};

struct PointStorage {
    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, dimensions;
    explicit PointStorage(const std::vector<PointRow>& rows) {
        for (const auto& row : rows) {
            const bool present = row.state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
            if (present)
                coordinates.insert(coordinates.end(), {row.x, row.y, row.z, row.m});
            else
                coordinates.insert(coordinates.end(), {0.0, 0.0, 0.0, 0.0});
            states.push_back(row.state);
            dimensions.push_back(row.dimension);
        }
    }
    cugeo_geometry_cuda_geometry_desc desc(cugeo_geometry_cuda_geometry_identity id) const {
        auto result = descriptor<cugeo_geometry_cuda_geometry_desc>();
        result.kind = CUGEO_GEOMETRY_CUDA_POINT;
        result.rows = result.vertices = states.size();
        result.coordinate_stride_bytes = 32;
        result.coordinates_bytes = coordinates.size() * sizeof(double);
        result.states_bytes = result.dimensions_bytes = states.size();
        result.coordinates = coordinates.data();
        result.states = states.data();
        result.dimensions = dimensions.data();
        result.identity = id;
        return result;
    }
};

// Per-row measure `measure` of `geometry` (values of T, validity bytes).
template <class T>
std::pair<std::vector<T>, std::vector<std::uint8_t>> measure(Fixture& f, cugeo_geometry_cuda_geometry* geometry,
                                                             std::uint64_t rows,
                                                             cugeo_geometry_cuda_geometry_measure kind) {
    DeviceBuffer values(rows * sizeof(T)), valid(rows);
    auto desc = descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
    desc.measure = kind;
    desc.values = reinterpret_cast<void*>(values.value);
    desc.values_bytes = rows * sizeof(T);
    desc.valid = reinterpret_cast<std::uint8_t*>(valid.value);
    desc.valid_bytes = rows;
    desc.cuda_context = f.native;
    desc.producer_stream = f.producer;
    desc.device_ordinal = f.ordinal;
    check(cugeo_geometry_cuda_geometry_measure_device(f.context.value, geometry, &desc, nullptr, &f.diagnostic),
          f.diagnostic);
    std::pair<std::vector<T>, std::vector<std::uint8_t>> out{std::vector<T>(rows),
                                                             std::vector<std::uint8_t>(rows)};
    if (rows) {
        driver(cuMemcpyDtoH(out.first.data(), values.value, rows * sizeof(T)), "measure values");
        driver(cuMemcpyDtoH(out.second.data(), valid.value, rows), "measure validity");
    }
    return out;
}

// The family bit a decoder gives a NULL row of a region-layout column whose
// rows that are not NULL hold the families `present`: the lowest of them,
// else Polygon (a region decode's default).
std::uint32_t null_family_bit(std::uint32_t present) {
    return present ? present & (~present + 1u) : std::uint32_t{CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON};
}

std::uint8_t family_code(std::uint32_t bit) {
    std::uint8_t code = 1;
    while (bit > 1) {
        bit >>= 1;
        ++code;
    }
    return code;
}

std::uint32_t region_family_bit(std::uint8_t family) {
    return family == 6 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
}

template <class T>
std::vector<T> device_copy(const T* data, std::uint64_t count, CUstream stream) {
    std::vector<T> host(count);
    if (count == 0) return host;
    driver(cuMemcpyDtoHAsync(host.data(), reinterpret_cast<CUdeviceptr>(data), count * sizeof(T),
                             stream),
           "storage download");
    driver(cuStreamSynchronize(stream), "storage sync");
    return host;
}

// Fills a copy of `geometry` from its storage view (cugeo_geometry_cuda_geometry_fill_device
// validates every row's family and dimension, NULL rows included, against
// the published masks) and checks that the copy publishes the same evidence.
void expect_fill_copy(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const std::string& label) {
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease{};
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, f.producer, &view, &lease, &f.diagnostic),
          f.diagnostic);
    auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(view.geometry, {view.family_mask, view.axes_mask},
                                                    view.cuda_context, f.producer,
                                                    view.device_ordinal);
    GeometryOwner copy;
    const auto status =
        cugeo_geometry_cuda_geometry_fill_device(f.context.value, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                   &view.geometry, &copy.value, nullptr, &f.diagnostic);
    check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS && copy.value,
           label + ": fill from the storage view: status " + std::to_string(status) + " " +
               f.diagnostic.message);
    const auto before = f.info(geometry), after = f.info(copy.value);
    expect(after.family_mask == before.family_mask && after.axes_mask == before.axes_mask &&
               after.vertices == before.vertices,
           label + ": filled copy evidence");
}

// Gathered region-layout row i must equal row rows[i] of source source_of[i],
// read from the host inputs: a NONEMPTY or EMPTY Point-layout row as the
// region row of its Point (family Point and its dimension, one one-vertex part
// when NONEMPTY and X or Y is not NaN, else EMPTY), a NULL one as a decoder's
// NULL row (no part, XY, the family null_family_bit of the selection's rows
// that are not NULL), a region source's row exactly. Checks the structure
// counts, masks, states, ISO type codes (family | dimension << 3) and vertex
// counts of every row; through the storage view, every row's family and
// dimension bytes and the four coordinate slots of every NONEMPTY Point row,
// bit for bit; each region row's ST_Area against its source; and a fill of a
// copy from the storage view.
void expect_region_layout_rows(Fixture& f, cugeo_geometry_cuda_geometry* gathered,
                               const std::vector<cugeo_geometry_cuda_geometry*>& sources,
                               const std::vector<const RegionStorage*>& regions,
                               const std::vector<const PointStorage*>& points,
                               const std::vector<std::uint64_t>& rows,
                               const std::vector<std::uint32_t>& source_of,
                               const std::string& label) {
    const auto source_at = [&](std::size_t i) { return source_of.empty() ? 0u : source_of[i]; };
    const auto point_state = [](const PointStorage& p, std::uint64_t row) {
        return p.states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY && std::isnan(p.coordinates[4 * row]) &&
                       std::isnan(p.coordinates[4 * row + 1])
                   ? std::uint8_t{CUGEO_GEOMETRY_CUDA_EMPTY}
                   : p.states[row];
    };
    std::uint32_t present = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto s = source_at(i);
        const auto row = rows[i];
        if (row == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) continue;
        if (points[s] != nullptr) {
            if (points[s]->states[row] != CUGEO_GEOMETRY_CUDA_NULL) present |= CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
        } else if (regions[s]->states[row] != CUGEO_GEOMETRY_CUDA_NULL) {
            present |= region_family_bit(regions[s]->families[row]);
        }
    }
    const auto null_bit = null_family_bit(present);
    const auto info = f.info(gathered);
    std::uint64_t parts = 0, rings = 0, vertices = 0;
    std::uint32_t families = 0, axes = 0;
    std::vector<std::uint8_t> states, types, family_codes, dimensions;
    std::vector<std::int32_t> npoints;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto s = source_at(i);
        const auto row = rows[i];
        if (row == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) {
            states.push_back(CUGEO_GEOMETRY_CUDA_NULL);
            families |= CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
            axes |= CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
            family_codes.push_back(3);
            dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            types.push_back(0);
            npoints.push_back(0);
            continue;
        }
        if (points[s] != nullptr) {
            const auto& p = *points[s];
            const auto state = point_state(p, row);
            const auto present_row = std::uint64_t{state == CUGEO_GEOMETRY_CUDA_NONEMPTY};
            parts += present_row;
            rings += present_row;
            vertices += present_row;
            states.push_back(state);
            if (state == CUGEO_GEOMETRY_CUDA_NULL) {
                families |= null_bit;
                axes |= CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
                family_codes.push_back(family_code(null_bit));
                dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
                types.push_back(0);
                npoints.push_back(0);
                continue;
            }
            families |= CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
            axes |= 1u << p.dimensions[row];
            family_codes.push_back(1);
            dimensions.push_back(p.dimensions[row]);
            types.push_back(std::uint8_t(1 | p.dimensions[row] << 3));
            npoints.push_back(std::int32_t(present_row));
            continue;
        }
        const auto& r = *regions[s];
        parts += r.parts(row);
        rings += r.rings(row);
        vertices += r.vertices(row);
        states.push_back(r.states[row]);
        families |= region_family_bit(r.families[row]);
        axes |= CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
        family_codes.push_back(r.families[row]);
        dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
        types.push_back(r.families[row]);
        npoints.push_back(std::int32_t(r.vertices(row)));
    }
    expect(info.kind == CUGEO_GEOMETRY_CUDA_REGION && info.rows == rows.size() && info.parts == parts &&
               info.rings == rings && info.vertices == vertices && info.empty_parts == 0,
           label + ": region layout and structure counts");
    expect(info.family_mask == families, label + ": family mask " +
                                             std::to_string(info.family_mask) + ", expected " +
                                             std::to_string(families));
    expect(info.axes_mask == (rows.empty() ? 0u : axes),
           label + ": axes mask " + std::to_string(info.axes_mask) + ", expected " +
               std::to_string(axes));
    expect(f.states(gathered) == states, label + ": row states");
    const auto type = measure<std::uint8_t>(f, gathered, rows.size(), CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE);
    const auto count =
        measure<std::int32_t>(f, gathered, rows.size(), CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto at = label + ": row " + std::to_string(i);
        const bool present_row = states[i] != CUGEO_GEOMETRY_CUDA_NULL;
        expect(type.second[i] == present_row && (!present_row || type.first[i] == types[i]),
               at + " type code");
        expect(count.second[i] == present_row && (!present_row || count.first[i] == npoints[i]),
               at + " vertex count");
    }
    {
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo_geometry_cuda_device_lease* lease{};
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(gathered, f.producer, &view, &lease,
                                                   &f.diagnostic),
              f.diagnostic);
        const auto& g = view.geometry;
        const auto stored_families = device_copy(g.families, g.rows, f.producer);
        const auto stored_dimensions = device_copy(g.dimensions, g.rows, f.producer);
        const auto row_parts = device_copy(g.row_parts, g.rows + 1, f.producer);
        const auto part_rings = device_copy(g.part_rings, g.parts + 1, f.producer);
        const auto ring_coordinates = device_copy(g.ring_coordinates, g.rings + 1, f.producer);
        const auto coordinates = device_copy(g.coordinates, 4 * g.vertices, f.producer);
        check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
        expect(view.family_mask == families && view.axes_mask == info.axes_mask,
               label + ": storage view evidence");
        expect(stored_families == family_codes, label + ": row family bytes");
        expect(stored_dimensions == dimensions, label + ": row dimension bytes");
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto s = source_at(i);
            if (rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW || points[s] == nullptr) continue;
            const auto& p = *points[s];
            const auto at = label + ": row " + std::to_string(i);
            if (point_state(p, rows[i]) != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                expect(row_parts[i + 1] == row_parts[i], at + " holds no part");
                continue;
            }
            const auto vertex = ring_coordinates[part_rings[row_parts[i]]];
            expect(std::memcmp(&coordinates[4 * vertex], &p.coordinates[4 * rows[i]],
                               4 * sizeof(double)) == 0,
                   at + " X, Y, Z and M bits");
        }
    }
    for (std::uint32_t s = 0; s < sources.size(); ++s) {
        if (regions[s] == nullptr) continue;
        std::vector<std::uint64_t> left, right;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (source_at(i) != s || rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) continue;
            left.push_back(rows[i]);
            right.push_back(i);
        }
        if (left.empty()) continue;
        const auto areas = f.areas(sources[s], left, gathered, right);
        for (std::size_t k = 0; k < left.size(); ++k)
            expect(areas.left_valid[k] == areas.right_valid[k] &&
                       std::memcmp(&areas.left[k], &areas.right[k], sizeof(double)) == 0,
                   label + ": area of gathered row " + std::to_string(right[k]));
    }
    expect_fill_copy(f, gathered, label);
}

// CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT: Point-layout and region-layout sources gathered
// into one region-layout geometry (Point rows NONEMPTY, EMPTY and NULL in
// every dimension, distinct Z and M, repeats, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW), Point
// sources alone, NULL Points alone and beside Polygons or MultiPolygons only,
// a converted output gathered again, many rows over multi-block passes,
// NaN-XY Points of every dimension (EMPTY rows), and the refusals: mixed
// kinds without the flag, an unknown flag, a Point with one NaN or an
// infinite X or Y.
void region_layout() {
    Fixture f;
    const RegionStorage a(rows_a());
    const PointStorage p({{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 1.5, -2.25},
                          {CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_XY},
                          {CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_XY},
                          {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZ, -1e300, 5e-300, 7.5},
                          {CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_XYZM},
                          {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYM, 2, 3, 0, -4.5},
                          {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZM, -6, 8, 1e-3, 12}});
    auto ga = f.upload(a.desc(identity(301)));
    auto gp = f.upload(p.desc(identity(302)));
    auto region = [](GeometryOwner& out, Fixture& fx, std::vector<cugeo_geometry_cuda_geometry*> sources,
                     const std::vector<std::uint64_t>& rows,
                     const std::vector<std::uint32_t>& source_of) {
        auto desc = fx.selection(rows, source_of, identity(900));
        desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
        return cugeo_geometry_cuda_geometry_gather_device(fx.context.value, sources.data(),
                                            static_cast<std::uint32_t>(sources.size()), &desc,
                                            &out.value, nullptr, &fx.diagnostic);
    };
    // Mixed sources, every Point state and dimension, repeats and the NULL
    // sentinel.
    const std::vector<std::uint64_t> rows{0, 0, 1, 2, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 2, 1, 3,
                                          3, 4, 0, 0, 5, 5, 6};
    const std::vector<std::uint32_t> source_of{1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1};
    GeometryOwner mixed;
    check(region(mixed, f, {ga.value, gp.value}, rows, source_of), f.diagnostic);
    expect_region_layout_rows(f, mixed.value, {ga.value, gp.value}, {&a, nullptr}, {nullptr, &p},
                              rows, source_of, "mixed sources");
    // Point sources alone take the region layout too.
    {
        const std::vector<std::uint64_t> only{3, 2, 1, 0, 4, 0, 5, 6};
        GeometryOwner out;
        check(region(out, f, {gp.value}, only, {}), f.diagnostic);
        expect_region_layout_rows(f, out.value, {gp.value}, {nullptr}, {&p}, only, {},
                                  "Point source");
    }
    // NULL Points beside Points of Z and M only: the NULL rows alone are XY.
    {
        const std::vector<std::uint64_t> zm{3, 1, 6, 4, 5};
        GeometryOwner out;
        check(region(out, f, {gp.value}, zm, {}), f.diagnostic);
        expect_region_layout_rows(f, out.value, {gp.value}, {nullptr}, {&p}, zm, {},
                                  "NULL Points beside Z and M Points");
    }
    // NULL Points alone: XY Polygon-family NULL rows, as a region decode of
    // NULL rows gives them.
    {
        const std::vector<std::uint64_t> nulls{1, 4};
        GeometryOwner out;
        check(region(out, f, {gp.value}, nulls, {}), f.diagnostic);
        expect_region_layout_rows(f, out.value, {gp.value}, {nullptr}, {&p}, nulls, {},
                                  "NULL Points only");
    }
    // NULL Points beside Polygons and MultiPolygons, and beside MultiPolygons
    // only: the NULL rows take the lowest family of the other rows.
    {
        const std::vector<std::uint64_t> beside{1, 1, 0, 4, 2};
        const std::vector<std::uint32_t> beside_source{0, 1, 0, 1, 0};
        GeometryOwner out;
        check(region(out, f, {ga.value, gp.value}, beside, beside_source), f.diagnostic);
        expect_region_layout_rows(f, out.value, {ga.value, gp.value}, {&a, nullptr},
                                  {nullptr, &p}, beside, beside_source,
                                  "Polygons beside NULL Points");
        const std::vector<std::uint64_t> multi{4, 1, 1};
        const std::vector<std::uint32_t> multi_source{1, 0, 1};
        GeometryOwner multi_out;
        check(region(multi_out, f, {ga.value, gp.value}, multi, multi_source), f.diagnostic);
        expect_region_layout_rows(f, multi_out.value, {ga.value, gp.value}, {&a, nullptr},
                                  {nullptr, &p}, multi, multi_source,
                                  "MultiPolygons beside NULL Points");
    }
    // The output is an ordinary region source: its Point rows gather again,
    // with and without the flag.
    {
        const std::vector<std::uint64_t> again{7, 0, 2, 5, 13, 14};
        const std::vector<std::uint64_t> through{3, 0, 1, 2, 5, 6};
        const std::vector<std::uint32_t> through_source{1, 1, 1, 1, 1, 1};
        GeometryOwner chained, plain;
        check(region(chained, f, {mixed.value}, again, {}), f.diagnostic);
        check(f.gather({mixed.value}, again, {}, plain), f.diagnostic);
        for (auto* out : {chained.value, plain.value})
            expect_region_layout_rows(f, out, {ga.value, gp.value}, {&a, nullptr}, {nullptr, &p},
                                      through, through_source, "gathered again");
    }
    // Many rows, half of them Points of every dimension: multi-block counts,
    // scans and rebasing.
    {
        const RegionStorage many(rows_many(3000));
        std::vector<PointRow> point_rows(3000);
        std::mt19937_64 random(23);
        for (std::size_t i = 0; i < point_rows.size(); ++i) {
            const auto pick = random() % 8;
            point_rows[i].state = pick == 0 ? CUGEO_GEOMETRY_CUDA_NULL : pick == 1 ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
            point_rows[i].dimension = std::uint8_t(random() % 4);
            point_rows[i].x = double(i) * 0.25;
            point_rows[i].y = -double(i);
            point_rows[i].z = double(i) * 0.5;
            point_rows[i].m = -double(i) * 0.125;
        }
        const PointStorage many_points(point_rows);
        auto gm = f.upload(many.desc(identity(303)));
        auto gn = f.upload(many_points.desc(identity(304)));
        std::vector<std::uint64_t> selected(20000);
        std::vector<std::uint32_t> from(selected.size());
        for (std::size_t i = 0; i < selected.size(); ++i) {
            from[i] = std::uint32_t(random() % 2);
            selected[i] = random() % 3000;
        }
        GeometryOwner out;
        check(region(out, f, {gm.value, gn.value}, selected, from), f.diagnostic);
        expect_region_layout_rows(f, out.value, {gm.value, gn.value}, {&many, nullptr},
                                  {nullptr, &many_points}, selected, from, "many rows");
    }
    // SQL spatial extension 3.6.4 treats all-NaN XY as EMPTY regardless of Z/M.
    // Other non-finite Points have no finite-XY region representation.
    {
        const double nan = std::nan(""), inf = INFINITY;
        const PointStorage n({{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, nan, nan},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZ, nan, nan, 5},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYM, nan, nan, 0, 7},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZM, -nan, nan, 1, 2},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 1.5, 2},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, nan, 1},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 1, nan},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, inf, 1},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 1, -inf},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZ, nan, inf, nan}});
        auto gn = f.upload(n.desc(identity(302)));
        const std::vector<std::uint64_t> kept{0, 0, 1, 2, 3, 4, 2};
        const std::vector<std::uint32_t> kept_source{1, 0, 1, 1, 1, 1, 0};
        GeometryOwner out;
        check(region(out, f, {ga.value, gn.value}, kept, kept_source), f.diagnostic);
        expect_region_layout_rows(f, out.value, {ga.value, gn.value}, {&a, nullptr}, {nullptr, &n},
                                  kept, kept_source, "NaN-XY Points");
        for (const std::uint64_t row : {5, 6, 7, 8, 9})
            for (const bool after : {false, true}) {
                std::vector<std::uint64_t> rows{row};
                if (after) rows.insert(rows.begin(), {0, 4});
                GeometryOwner refused;
                expect(region(refused, f, {gn.value}, rows, {}) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !refused.value,
                       "non-finite Point " + std::to_string(row) + (after ? " after kept rows" : ""));
            }
    }
    // Refusals publish nothing.
    {
        GeometryOwner out;
        expect(f.gather({ga.value, gp.value}, {0}, {0}, out) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !out.value,
               "mixed kinds without CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT");
        auto desc = f.selection({0}, {}, identity(900));
        desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT << 1;
        cugeo_geometry_cuda_geometry* source = ga.value;
        expect(cugeo_geometry_cuda_geometry_gather_device(f.context.value, &source, 1, &desc, &out.value,
                                            nullptr, &f.diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   !out.value,
               "unknown gather flag");
    }
}

// The Point-layout row a decode writes for `row`: a NONEMPTY Point keeps
// its coordinates, state and dimension, an EMPTY one its state and dimension
// with zero coordinates, a NULL row is an XY NULL with zero coordinates.
PointRow point_layout_row(PointRow row) {
    if (row.state != CUGEO_GEOMETRY_CUDA_NONEMPTY) row.x = row.y = row.z = row.m = 0.0;
    if (row.state == CUGEO_GEOMETRY_CUDA_NULL) row.dimension = CUGEO_GEOMETRY_CUDA_XY;
    return row;
}

// Gathered Point-layout geometry whose row i must be exactly expected[i]
// (point_layout_row of a row read through a region-layout source): kind,
// counts and masks, row states and dimensions, the four coordinate slots of
// every row bit for bit through the storage view, and a fill of a copy.
void expect_point_layout_rows(Fixture& f, cugeo_geometry_cuda_geometry* gathered,
                              const std::vector<PointRow>& expected, const std::string& label) {
    std::uint32_t axes = 0;
    for (const auto& row : expected) axes |= 1u << row.dimension;
    const auto info = f.info(gathered);
    expect(info.kind == CUGEO_GEOMETRY_CUDA_POINT && info.rows == expected.size() &&
               info.vertices == expected.size() && info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
               info.axes_mask == axes,
           label + ": Point layout, counts and masks (axes " + std::to_string(info.axes_mask) +
               ", expected " + std::to_string(axes) + ")");
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease{};
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(gathered, f.producer, &view, &lease, &f.diagnostic),
          f.diagnostic);
    const auto& g = view.geometry;
    const auto states = device_copy(g.states, g.rows, f.producer);
    const auto dimensions = device_copy(g.dimensions, g.rows, f.producer);
    const auto coordinates = device_copy(g.coordinates, 4 * g.rows, f.producer);
    check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& want = expected[i];
        const auto at = label + ": row " + std::to_string(i);
        expect(states[i] == want.state, at + " state");
        expect(dimensions[i] == want.dimension, at + " dimension");
        const double slots[4] = {want.x, want.y, want.z, want.m};
        expect(std::memcmp(&coordinates[4 * i], slots, sizeof(slots)) == 0,
               at + " X, Y, Z and M bits");
    }
    expect_fill_copy(f, gathered, label);
}

// CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT: the NULL and Point rows of region-layout
// sources (Points of every state and dimension that a region-layout gather
// converted, a region NULL row, the NULL sentinel, repeats) gathered into
// the Point layout, beside a Point-layout source, a Point source alone (the
// bytes of a plain gather), many rows over multi-block passes, the Point
// rows of a decoded region column holding MultiPoints (the output executes
// Point operations), and the refusals: a Polygon, MultiPolygon or EMPTY
// Polygon row (CUGEO_GEOMETRY_CUDA_UNSUPPORTED at the earliest position, nothing
// published, no bytes kept), an out-of-range row before a non-Point one,
// both layout flags.
void point_layout() {
    Fixture f;
    const RegionStorage a(rows_a());
    const std::vector<PointRow> point_rows{{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 1.5, -2.25},
                                           {CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_XY},
                                           {CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_XYZ},
                                           {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZ, -1e300, 5e-300, 7.5},
                                           {CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_XYZM},
                                           {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYM, 2, 3, 0, -4.5},
                                           {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZM, -6, 8, 1e-3, 12}};
    const PointStorage p(point_rows);
    auto ga = f.upload(a.desc(identity(311)));
    auto gp = f.upload(p.desc(identity(312)));
    const auto gather = [&](GeometryOwner& out, std::vector<cugeo_geometry_cuda_geometry*> sources,
                            const std::vector<std::uint64_t>& rows,
                            const std::vector<std::uint32_t>& source_of, std::uint32_t flags) {
        auto desc = f.selection(rows, source_of, identity(910));
        desc.flags = flags;
        return cugeo_geometry_cuda_geometry_gather_device(f.context.value, sources.data(),
                                            static_cast<std::uint32_t>(sources.size()), &desc,
                                            &out.value, nullptr, &f.diagnostic);
    };
    // A region-layout geometry of Points, Polygons, a MultiPolygon, an EMPTY
    // Polygon and NULL rows; `mixed_rows` is each row's Point (std::nullopt
    // for a row of another family).
    const std::vector<std::uint64_t> rows{0, 0, 1, 2, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 2, 1, 3,
                                          3, 4, 0, 0, 5, 5, 6};
    const std::vector<std::uint32_t> source_of{1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1};
    GeometryOwner mixed;
    check(gather(mixed, {ga.value, gp.value}, rows, source_of, CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT),
          f.diagnostic);
    expect(f.info(mixed.value).kind == CUGEO_GEOMETRY_CUDA_REGION, "the mixed source has the region layout");
    std::vector<std::optional<PointRow>> mixed_rows;
    for (std::size_t k = 0; k < rows.size(); ++k) {
        if (rows[k] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW)
            mixed_rows.push_back(PointRow{CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_XY});
        else if (source_of[k] == 1)
            mixed_rows.push_back(point_layout_row(point_rows[rows[k]]));
        else if (a.states[rows[k]] == CUGEO_GEOMETRY_CUDA_NULL)
            mixed_rows.push_back(PointRow{CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_XY});
        else
            mixed_rows.push_back(std::nullopt);
    }
    const auto expected_of = [&](const std::vector<std::uint64_t>& selected) {
        std::vector<PointRow> out;
        for (const auto row : selected)
            out.push_back(row == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW ? PointRow{CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_XY}
                                                       : *mixed_rows[row]);
        return out;
    };
    // Every NULL and Point row of the region source, repeats, the sentinel.
    {
        const std::vector<std::uint64_t> selected{14, 0, 3, 5, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 4, 9,
                                                  7, 13, 2, 10, 0, 14};
        GeometryOwner out;
        check(gather(out, {mixed.value}, selected, {}, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT), f.diagnostic);
        expect_point_layout_rows(f, out.value, expected_of(selected), "region source");
    }
    // Region and Point sources together; a Point-layout row, NULL XYZM
    // included, keeps its bytes.
    {
        const std::vector<std::uint64_t> selected{0, 6, 7, 3, 2, 13, 4};
        const std::vector<std::uint32_t> from{0, 1, 0, 1, 1, 0, 1};
        GeometryOwner out;
        check(gather(out, {mixed.value, gp.value}, selected, from, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT),
              f.diagnostic);
        std::vector<PointRow> expected;
        for (std::size_t i = 0; i < selected.size(); ++i)
            expected.push_back(from[i] == 1 ? point_rows[selected[i]] : *mixed_rows[selected[i]]);
        expect_point_layout_rows(f, out.value, expected, "region and Point sources");
    }
    // A Point source alone: the bytes of a gather without the flag.
    {
        const std::vector<std::uint64_t> selected{6, 1, 0, 2, 5, 4, 3, 0};
        GeometryOwner flagged, plain;
        check(gather(flagged, {gp.value}, selected, {}, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT), f.diagnostic);
        check(gather(plain, {gp.value}, selected, {}, 0), f.diagnostic);
        std::vector<PointRow> expected;
        for (const auto row : selected) expected.push_back(point_rows[row]);
        expect_point_layout_rows(f, flagged.value, expected, "Point source, flagged");
        expect_point_layout_rows(f, plain.value, expected, "Point source, plain");
    }
    // An empty selection.
    {
        GeometryOwner out;
        check(gather(out, {mixed.value}, {}, {}, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT), f.diagnostic);
        expect_point_layout_rows(f, out.value, {}, "empty selection");
    }
    // Many rows: random Points of every state and dimension converted to the
    // region layout and gathered back, repeats included.
    {
        std::vector<PointRow> many(3000);
        std::mt19937_64 random(29);
        for (std::size_t i = 0; i < many.size(); ++i) {
            const auto pick = random() % 8;
            many[i].state = pick == 0 ? CUGEO_GEOMETRY_CUDA_NULL : pick == 1 ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
            many[i].dimension = std::uint8_t(random() % 4);
            many[i].x = double(i) * 0.25;
            many[i].y = -double(i);
            many[i].z = double(i) * 0.5;
            many[i].m = -double(i) * 0.125;
        }
        const PointStorage many_points(many);
        auto gn = f.upload(many_points.desc(identity(313)));
        std::vector<std::uint64_t> all(many.size());
        for (std::size_t i = 0; i < all.size(); ++i) all[i] = i;
        GeometryOwner region;
        check(gather(region, {gn.value}, all, {}, CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT), f.diagnostic);
        std::vector<std::uint64_t> selected(20000);
        std::vector<PointRow> expected;
        for (auto& row : selected) {
            row = random() % many.size();
            expected.push_back(point_layout_row(many[row]));
        }
        GeometryOwner out;
        check(gather(out, {region.value}, selected, {}, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT), f.diagnostic);
        expect_point_layout_rows(f, out.value, expected, "many rows");
    }
    // Refusals publish nothing and keep no bytes.
    {
        const auto refused = [&](const std::vector<std::uint64_t>& selected, std::uint32_t flags,
                                 cugeo_geometry_cuda_status status, const std::string& label,
                                 const char* position) {
            const auto before = f.owned_bytes();
            GeometryOwner out;
            const auto observed = gather(out, {mixed.value}, selected, {}, flags);
            const std::string message = f.diagnostic.message;
            expect(observed == status && !out.value,
                   label + ": status " + std::to_string(observed) + " " + message);
            expect(f.owned_bytes() == before, label + ": no bytes kept");
            if (position != nullptr)
                expect(message.find(position) != std::string::npos,
                       label + ": diagnostic " + message);
        };
        refused({0, 1}, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "a Polygon row",
                "position 1 ");
        refused({0, 3, 6}, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "a MultiPolygon row",
                "position 2 ");
        refused({8}, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "an EMPTY Polygon row",
                "position 0 ");
        std::vector<std::uint64_t> wide(5000, 0);
        wide[4000] = 11;
        wide[300] = 12;
        refused(wide, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "the earliest non-Point row",
                "position 300 ");
        wide[2000] = rows.size();
        refused(wide, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "an out-of-range row before a non-Point one", "position 2000");
        refused({0}, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT | CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "both layout flags", nullptr);
        refused({0}, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT << 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "an unknown flag",
                nullptr);
    }
    // The Point rows of a decoded region-layout column that holds a
    // MultiPoint (a decode-only family): the Point output executes the Point
    // coordinate gather.
    {
        std::vector<std::uint8_t> payload;
        const auto u32 = [&](std::uint32_t v) {
            for (int i = 0; i < 4; ++i) payload.push_back(std::uint8_t(v >> (8 * i)));
        };
        const auto f64 = [&](double v) {
            std::uint64_t bits;
            std::memcpy(&bits, &v, 8);
            for (int i = 0; i < 8; ++i) payload.push_back(std::uint8_t(bits >> (8 * i)));
        };
        const auto point = [&](double x, double y) {
            payload.push_back(1);
            u32(1);
            f64(x);
            f64(y);
        };
        std::vector<std::int32_t> offsets{0};
        point(1.25, -2.5);
        offsets.push_back(std::int32_t(payload.size()));
        payload.push_back(1);
        u32(4);
        u32(2);
        point(1, 2);
        point(3, 4);
        offsets.push_back(std::int32_t(payload.size()));
        point(std::nan(""), std::nan(""));
        offsets.push_back(std::int32_t(payload.size()));
        point(-7, 9.5);
        offsets.push_back(std::int32_t(payload.size()));
        auto in = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
        in.kind = CUGEO_GEOMETRY_CUDA_ANY;
        in.rows = 4;
        in.payload = payload.data();
        in.payload_bytes = payload.size();
        in.offsets = offsets.data();
        in.offsets_bytes = offsets.size() * 4;
        in.identity = identity(314);
        GeometryOwner decoded;
        check(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context.value, &in, &decoded.value, nullptr,
                                             &f.diagnostic),
              f.diagnostic);
        expect(f.info(decoded.value).kind == CUGEO_GEOMETRY_CUDA_REGION, "the decoded column's region layout");
        const std::vector<std::uint64_t> selected{3, 0, 2, 0};
        GeometryOwner out;
        auto desc = f.selection(selected, {}, identity(911));
        desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT;
        check(cugeo_geometry_cuda_geometry_gather_device(f.context.value, &decoded.value, 1, &desc, &out.value,
                                           nullptr, &f.diagnostic),
              f.diagnostic);
        expect_point_layout_rows(f, out.value,
                                 {{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, -7, 9.5},
                                  {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 1.25, -2.5},
                                  {CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_XY},
                                  {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 1.25, -2.5}},
                                 "decoded Points beside a MultiPoint");
        auto coordinates = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        const std::vector<std::uint64_t> all{0, 1, 2, 3};
        coordinates.count = all.size();
        coordinates.rows = f.upload(all);
        coordinates.rows_bytes = all.size() * 8;
        coordinates.cuda_context = f.native;
        coordinates.producer_stream = f.producer;
        coordinates.device_ordinal = f.ordinal;
        ResultOwner result;
        check(cugeo_geometry_cuda_gather_point_coordinates_device(f.context.value, out.value, &coordinates,
                                                    &result.value, nullptr, &f.diagnostic),
              f.diagnostic);
        std::vector<double> x(all.size()), y(all.size());
        std::vector<std::uint8_t> valid(all.size());
        check(cugeo_geometry_cuda_result_copy_point_coordinates_host(result.value, x.data(), y.data(),
                                                       valid.data(), all.size(), &f.diagnostic),
              f.diagnostic);
        expect(valid == std::vector<std::uint8_t>{1, 1, 0, 1} && x[0] == -7 && y[0] == 9.5 &&
                   x[1] == 1.25 && y[1] == -2.5 && x[3] == 1.25,
               "coordinates of the decoded Points");
        GeometryOwner multi;
        auto refused = f.selection({1}, {}, identity(912));
        refused.flags = CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT;
        expect(cugeo_geometry_cuda_geometry_gather_device(f.context.value, &decoded.value, 1, &refused,
                                            &multi.value, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   !multi.value,
               "a MultiPoint row has no Point layout");
    }
}

// A host column of ISO WKB rows (little endian), NULL rows marked in an
// Arrow validity bitmap.
struct WkbColumn {
    std::vector<std::uint8_t> payload, validity;
    std::vector<std::int32_t> offsets{0};
    std::uint64_t rows = 0;
    void polygon(const Ring& ring) {
        const auto u32 = [&](std::uint32_t v) {
            for (int i = 0; i < 4; ++i) payload.push_back(std::uint8_t(v >> (8 * i)));
        };
        const auto f64 = [&](double v) {
            std::uint64_t bits;
            std::memcpy(&bits, &v, 8);
            for (int i = 0; i < 8; ++i) payload.push_back(std::uint8_t(bits >> (8 * i)));
        };
        payload.push_back(1);
        u32(3);
        u32(1);
        u32(std::uint32_t(ring.size()));
        for (auto [x, y] : ring) {
            f64(x);
            f64(y);
        }
        end_row(true);
    }
    void null() { end_row(false); }
    void end_row(bool valid) {
        if (rows % 8 == 0) validity.push_back(0);
        if (valid) validity.back() |= std::uint8_t(1u << (rows % 8));
        ++rows;
        offsets.push_back(std::int32_t(payload.size()));
    }
    GeometryOwner decode(Fixture& f, std::uint64_t id) const {
        auto in = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
        in.kind = CUGEO_GEOMETRY_CUDA_ANY;
        in.rows = rows;
        in.payload = payload.data();
        in.payload_bytes = payload.size();
        in.offsets = offsets.data();
        in.offsets_bytes = offsets.size() * 4;
        in.validity = validity.data();
        in.validity_bytes = validity.size();
        in.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
        in.identity = identity(id);
        GeometryOwner out;
        check(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context.value, &in, &out.value, nullptr,
                                             &f.diagnostic),
              f.diagnostic);
        return out;
    }
};

// ST_Intersects of points[i] and regions row targets[i]
// (cugeo_geometry_cuda_evaluate_pairs): status, values and validity.
struct Intersections {
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    std::vector<std::uint8_t> values, valid;
};
Intersections intersects(Fixture& f, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions,
                         const std::vector<std::uint64_t>& targets) {
    auto request = descriptor<cugeo_geometry_cuda_pairs_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.targets = targets.data();
    request.target_count = targets.size();
    ResultOwner result;
    Intersections out;
    out.status = cugeo_geometry_cuda_evaluate_pairs(f.context.value, points, regions, &request, &result.value,
                                      nullptr, &f.diagnostic);
    if (out.status != CUGEO_GEOMETRY_CUDA_SUCCESS) return out;
    out.values.resize(targets.size());
    out.valid.resize(targets.size());
    check(cugeo_geometry_cuda_result_copy_booleans_host(result.value, out.values.data(), out.valid.data(),
                                          targets.size(), &f.diagnostic),
          f.diagnostic);
    return out;
}

// A CUGEO_GEOMETRY_CUDA_ANY column of Polygons and NULL rows decoded in parts, as the
// chunks of a stream decode it: the Polygon part in the region layout, the
// all-NULL part in the Point layout. Gathered into the region layout in the
// column's row order, the parts publish the families and axes of the whole
// column decoded at once, and a consumer of Polygon/MultiPolygon regions only
// (cugeo_geometry_cuda_evaluate_pairs) answers over them as over the whole column.
void null_point_parts() {
    Fixture f;
    WkbColumn whole, polygons, nulls;
    whole.polygon(square(0, 0, 2));
    whole.null();
    whole.polygon(square(5, 5, 1));
    whole.null();
    polygons.polygon(square(0, 0, 2));
    polygons.polygon(square(5, 5, 1));
    nulls.null();
    nulls.null();
    auto resident = whole.decode(f, 401);
    auto polygon_part = polygons.decode(f, 402);
    auto null_part = nulls.decode(f, 403);
    expect(f.info(polygon_part.value).kind == CUGEO_GEOMETRY_CUDA_REGION &&
               f.info(null_part.value).kind == CUGEO_GEOMETRY_CUDA_POINT,
           "the parts decode in the region and the Point layouts");
    GeometryOwner merged;
    auto desc = f.selection({0, 0, 1, 1}, {0, 1, 0, 1}, identity(900));
    desc.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
    cugeo_geometry_cuda_geometry* sources[] = {polygon_part.value, null_part.value};
    check(cugeo_geometry_cuda_geometry_gather_device(f.context.value, sources, 2, &desc, &merged.value, nullptr,
                                       &f.diagnostic),
          f.diagnostic);
    const auto whole_info = f.info(resident.value), merged_info = f.info(merged.value);
    expect(whole_info.kind == CUGEO_GEOMETRY_CUDA_REGION && merged_info.kind == CUGEO_GEOMETRY_CUDA_REGION &&
               merged_info.family_mask == whole_info.family_mask &&
               merged_info.axes_mask == whole_info.axes_mask,
           "NULL Point parts: masks " + std::to_string(merged_info.family_mask) + "/" +
               std::to_string(merged_info.axes_mask) + ", the whole column's " +
               std::to_string(whole_info.family_mask) + "/" +
               std::to_string(whole_info.axes_mask));
    expect(f.states(merged.value) == f.states(resident.value), "NULL Point parts: row states");
    expect_fill_copy(f, merged.value, "NULL Point parts");
    const PointStorage p({{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 1, 1},
                          {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 5.5, 5.5},
                          {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 1, 1},
                          {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 9, 9},
                          {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XY, 3, 3}});
    auto points = f.upload(p.desc(identity(404)));
    const std::vector<std::uint64_t> targets{0, 2, 1, 3, 0};
    const auto expected = intersects(f, points.value, resident.value, targets);
    const auto observed = intersects(f, points.value, merged.value, targets);
    expect(expected.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "NULL Point parts: the whole column's intersects");
    expect(observed.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "NULL Point parts: intersects over the merged parts: status " +
               std::to_string(observed.status) + " " + f.diagnostic.message);
    expect(observed.values == expected.values && observed.valid == expected.valid,
           "NULL Point parts: intersects equal to the whole column's");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        // Named sections alone (`region_layout`, `point_layout`): the
        // sanitizer runs' small fixtures. An unknown name fails.
        if (argc > 1) {
            for (int i = 1; i < argc; ++i) {
                const std::string section(argv[i]);
                if (section == "region_layout") {
                    region_layout();
                    null_point_parts();
                } else if (section == "point_layout") {
                    point_layout();
                } else {
                    throw std::runtime_error("unknown section " + section);
                }
                std::cout << "geometry gather " << section << ": ok\n";
            }
            return 0;
        }
        regions();
        region_layout();
        point_layout();
        null_point_parts();
        refusals();
        decode_only_families();
        points();
        adversarial();
        std::cout << "geometry gather: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "geometry gather: " << error.what() << '\n';
        return 1;
    }
}
