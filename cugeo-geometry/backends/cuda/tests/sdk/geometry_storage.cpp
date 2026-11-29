// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_geometry_borrow_storage_device: the storage view of an uploaded or
// a WKB-, Shapefile-, FlatGeobuf- or WKT-decoded geometry carries its published
// family/axes evidence, and copied span by span into a geometry
// cugeo_geometry_cuda_geometry_fill_device allocates, reproduces the geometry in
// provider-owned storage: equal kind, extents, identity, family/axes evidence
// and bytes, at its own addresses; the filled geometry's view round trips
// again. Empty, all-NULL and MultiPoint/MultiLineString geometries, a NULL
// row beside MultiPolygon rows (WKB and Shapefile) or beside MultiPolygon and
// LineString rows (FlatGeobuf, and WKT, whose text reader GeoJSON shares),
// and an all-NULL WKB region column declared Polygon | MultiPolygon, whose
// rows hold one family, round trip too (a filled MultiPoint/MultiLineString
// geometry, and its gather, stays non-executable by operations that do not
// execute those families, as decoded); the stream contract refuses like the
// row-state lease's. A fill reports the evidence its shape carries; a shape
// whose evidence leaves out a row's family or dimension, NULL rows included,
// or holds bits outside its kind is refused. An abandoned fill, invalid
// contents (bad offsets, a malformed MultiPoint),
// a shape with span pointers and a refused allocation publish nothing.
#include "geometry_spans.hpp"
#include "../io/flatgeobuf_fixture.hpp"
#include "../io/shapefile_fixture.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cstdint>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void expect(bool condition, const std::string& message) {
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

void driver(CUresult status, const char* what) {
    if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("CUDA driver: ") + what);
}

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t value) {
    cugeo_geometry_cuda_geometry_identity result{};
    result.hi = result.assurance_hi = value;
    result.lo = result.assurance_lo = 7;
    result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.srid = 4326;
    return result;
}

struct Geometry {
    cugeo_geometry_cuda_geometry* value{};
    Geometry() = default;
    Geometry(Geometry&& other) noexcept : value(other.value) { other.value = nullptr; }
    Geometry(const Geometry&) = delete;
    ~Geometry() { cugeo_geometry_cuda_geometry_release(value); }
};

struct DeviceBuffer {
    CUdeviceptr address{};
    explicit DeviceBuffer(std::uint64_t bytes) { driver(cuMemAlloc(&address, bytes), "allocate"); }
    ~DeviceBuffer() { cuMemFree(address); }
    template <class T>
    T* get() const { return reinterpret_cast<T*>(address); }
};

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_context* context{};
    CUcontext native{}, previous{};
    std::int32_t ordinal = -1;
    CUstream stream{};

    explicit Fixture(std::uint64_t owned_device_bytes = UINT64_C(256) * 1024 * 1024) {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = owned_device_bytes;

        options.host_output_bytes = UINT64_C(64) * 1024 * 1024;
        options.output_rows = UINT64_C(1) << 20;
        options.point_tile = 128;
        options.work_per_launch = 128;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic), diagnostic);
        driver(cuCtxGetCurrent(&previous), "current context");
        driver(cuCtxSetCurrent(native), "bind context");
        driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "stream");
    }
    ~Fixture() {
        cuStreamSynchronize(stream);
        cuStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
        cuCtxSetCurrent(previous);
    }
};

cugeo_geometry_cuda_geometry_info info(Fixture& f, cugeo_geometry_cuda_geometry* geometry) {
    auto result = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(f.context, geometry, &result, &f.diagnostic), f.diagnostic);
    return result;
}

std::vector<std::uint8_t> download(Fixture& f, const void* device, std::uint64_t bytes) {
    std::vector<std::uint8_t> host(bytes);
    if (bytes != 0) {
        driver(cuMemcpyDtoHAsync(host.data(), reinterpret_cast<CUdeviceptr>(device), bytes, f.stream),
               "download span");
        driver(cuStreamSynchronize(f.stream), "download span");
    }
    return host;
}

struct Spans {
    std::vector<std::vector<std::uint8_t>> bytes;
};

using cugeo::geometry::cuda::sdk_test::each_span;

cugeo_geometry_cuda_cuda_geometry_desc storage(Fixture& f, cugeo_geometry_cuda_geometry* geometry, Spans* spans) {
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease{};
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, f.stream, &view, &lease, &f.diagnostic),
          f.diagnostic);
    expect(lease != nullptr && view.struct_size == sizeof(view), "storage lease");
    expect(view.cuda_context == f.native && view.device_ordinal == f.ordinal &&
               view.producer_stream == nullptr && view.flags == 0,
           "storage view context");
    expect(view.geometry.struct_size == sizeof(cugeo_geometry_cuda_geometry_desc) &&
               view.geometry.coordinate_stride_bytes == 32,
           "storage view descriptor header");
    each_span(view.geometry, [&](const void *&pointer, std::uint64_t bytes, const char *) {
        expect((bytes == 0) == (pointer == nullptr), "storage span pointer/extent");
        if (spans != nullptr)
            spans->bytes.push_back(download(f, pointer, bytes));
    });
    check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
    return view;
}

// Copies `source`'s spans into the provider's storage on the fill stream.
struct Fill {
    cugeo_geometry_cuda_geometry_desc source{};
    CUstream stream{};
    int result = 0;
    bool corrupt = false;
    // Enqueue the writes, then abandon.
    bool abandon_after = false;
};

int fill_from(void* state, const cugeo_geometry_cuda_cuda_geometry_desc* storage) {
    auto& fill = *static_cast<Fill*>(state);
    if (fill.result != 0) return fill.result;
    auto target = storage->geometry;
    bool ok = storage->producer_stream == fill.stream;
    each_span(target, [&](const void *&pointer, std::uint64_t bytes, const char *) {
        ok = ok && (bytes == 0) == (pointer == nullptr);
    });
    ok = ok && cugeo::geometry::cuda::sdk_test::copy_spans(fill.source, *storage);
    // A row_parts endpoint past the part extent.
    if (ok && fill.corrupt)
        ok = cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(target.row_parts) + 8 * target.rows, 0xff, 8,
                             fill.stream) == CUDA_SUCCESS;
    return ok ? (fill.abandon_after ? 7 : 0) : 99;
}

cugeo_geometry_cuda_cuda_geometry_desc fill_shape(Fixture& f, const cugeo_geometry_cuda_cuda_geometry_desc& view) {
    return cugeo::geometry::cuda::sdk_test::fill_shape(view.geometry, {view.family_mask, view.axes_mask},
                                             view.cuda_context, f.stream, view.device_ordinal);
}

// Fills a provider-owned geometry from `view` and checks it reproduces the
// geometry `before`/`original` describe, at addresses of its own.
Geometry filled(Fixture& f, const cugeo_geometry_cuda_cuda_geometry_desc& view, const cugeo_geometry_cuda_geometry_info& before,
                const Spans& original, const std::string& what) {
    Fill fill{view.geometry, f.stream};
    auto const shape = fill_shape(f, view);
    Geometry owned;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_fill_device(f.context, &shape, fill_from, &fill, &owned.value, &stats,
                                     &f.diagnostic),
          f.diagnostic);
    auto const after = info(f, owned.value);
    expect(after.kind == before.kind && after.rows == before.rows &&
               after.parts == before.parts && after.rings == before.rings &&
               after.vertices == before.vertices && after.family_mask == before.family_mask &&
               after.axes_mask == before.axes_mask &&
               after.allocation_evidence == CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN &&
               std::memcmp(&after.identity, &before.identity, sizeof(before.identity)) == 0,
           what + ": filled geometry differs in kind, extent, evidence or identity");
    Spans copied;
    auto again = storage(f, owned.value, &copied);
    expect(copied.bytes == original.bytes, what + ": filled bytes differ");
    auto source = view.geometry;
    std::vector<const void*> addresses;
    each_span(source,
              [&](const void *&pointer, std::uint64_t, const char *) { addresses.push_back(pointer); });
    std::size_t span = 0;
    each_span(again.geometry, [&](const void *&pointer, std::uint64_t bytes, const char *) {
        expect(bytes == 0 || pointer != addresses[span], what + ": filled storage aliases its source");
        ++span;
    });
    return owned;
}

// Fills a copy of `source` from its storage view, then a copy of the copy.
void round_trip(Fixture& f, cugeo_geometry_cuda_geometry* source, const char* what) {
    Spans original;
    auto const view = storage(f, source, &original);
    auto const before = info(f, source);
    expect(view.family_mask == before.family_mask && view.axes_mask == before.axes_mask,
           std::string(what) + ": the storage view carries the published evidence");
    auto const copy = filled(f, view, before, original, what);
    auto const copy_view = storage(f, copy.value, nullptr);
    (void)filled(f, copy_view, before, original, std::string(what) + " (second generation)");
    std::cout << what << ": rows=" << before.rows << " vertices=" << before.vertices
              << " family_mask=" << before.family_mask << '\n';
}

Geometry upload(Fixture& f, const cugeo_geometry_cuda_geometry_desc& desc) {
    Geometry result;
    check(cugeo_geometry_cuda_geometry_upload(f.context, &desc, &result.value, &f.diagnostic), f.diagnostic);
    return result;
}

void uploaded(Fixture& f) {
    // Point rows: nonempty, NULL, EMPTY.
    std::vector<double> xy{1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 6, 0, 0};
    std::vector<std::uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
    std::vector<std::uint8_t> dimensions(4, CUGEO_GEOMETRY_CUDA_XY);
    auto points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    points.kind = CUGEO_GEOMETRY_CUDA_POINT;
    points.rows = points.vertices = 4;
    points.coordinate_stride_bytes = 32;
    points.coordinates = xy.data();
    points.coordinates_bytes = xy.size() * sizeof(double);
    points.states = states.data();
    points.states_bytes = points.dimensions_bytes = 4;
    points.dimensions = dimensions.data();
    points.identity = identity(11);
    auto point_geometry = upload(f, points);
    round_trip(f, point_geometry.value, "uploaded points");

    std::vector<std::int32_t> labels{4326, 0, 3857, 0};
    points.identity.srid = 0;
    points.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
    points.row_srid = labels.data();
    points.row_srid_bytes = labels.size() * sizeof(std::int32_t);
    auto labeled = upload(f, points);
    round_trip(f, labeled.value, "per-value points");
    auto const labeled_storage = storage(f, labeled.value, nullptr);
    auto const copied_labels = download(f, labeled_storage.geometry.row_srid, points.row_srid_bytes);
    expect(copied_labels.size() == points.row_srid_bytes &&
               std::memcmp(copied_labels.data(), labels.data(), copied_labels.size()) == 0,
           "actual per-value labels survive owned storage");
    auto refuse_labels = [&](cugeo_geometry_cuda_geometry_desc invalid) {
        cugeo_geometry_cuda_geometry* output = nullptr;
        auto const status = cugeo_geometry_cuda_geometry_upload(f.context, &invalid, &output, &f.diagnostic);
        expect(status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && output == nullptr,
               "inconsistent SRID descriptor published a geometry");
    };
    auto invalid = points;
    invalid.row_srid_bytes -= sizeof(std::int32_t);
    refuse_labels(invalid);
    invalid = points;
    invalid.identity.srid = 4326;
    refuse_labels(invalid);
    invalid = points;
    invalid.identity.srid_mode = 2;
    refuse_labels(invalid);
    labels[0] = -1;
    refuse_labels(points);
    labels[0] = 1000000;
    refuse_labels(points);
    labels[0] = 4326;
    auto restored = upload(f, points);
    round_trip(f, restored.value, "restored per-value points");

    // A holed Polygon, NULL, EMPTY and a two-part MultiPolygon.
    std::vector<double> coordinates;
    auto ring = [&](double x, double y, double side) {
        for (auto [px, py] : {std::pair{x, y}, {x + side, y}, {x + side, y + side}, {x, y + side}, {x, y}})
            coordinates.insert(coordinates.end(), {px, py, 0.0, 0.0});
    };
    ring(0, 0, 4); ring(1, 1, 1); ring(10, 10, 1); ring(20, 20, 2);
    std::vector<std::uint64_t> ring_coordinates{0, 5, 10, 15, 20};
    std::vector<std::uint64_t> part_rings{0, 2, 3, 4};
    std::vector<std::uint64_t> row_parts{0, 1, 1, 1, 3};
    std::vector<std::uint8_t> region_states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
    std::vector<std::uint8_t> families{3, 3, 3, 6};
    auto regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
    regions.rows = 4;
    regions.parts = 3;
    regions.rings = 4;
    regions.vertices = 20;
    regions.coordinate_stride_bytes = 32;
    regions.coordinates = coordinates.data();
    regions.coordinates_bytes = coordinates.size() * sizeof(double);
    regions.states = region_states.data();
    regions.dimensions = dimensions.data();
    regions.families = families.data();
    regions.states_bytes = regions.dimensions_bytes = regions.families_bytes = 4;
    regions.row_parts = row_parts.data();
    regions.row_parts_bytes = row_parts.size() * 8;
    regions.part_rings = part_rings.data();
    regions.part_rings_bytes = part_rings.size() * 8;
    regions.ring_coordinates = ring_coordinates.data();
    regions.ring_coordinates_bytes = ring_coordinates.size() * 8;
    regions.identity = identity(12);
    auto region_geometry = upload(f, regions);
    round_trip(f, region_geometry.value, "uploaded regions");

    // The view's spans are the uploaded bytes.
    Spans spans;
    (void)storage(f, region_geometry.value, &spans);
    expect(spans.bytes[0].size() == coordinates.size() * sizeof(double) &&
               std::memcmp(spans.bytes[0].data(), coordinates.data(), spans.bytes[0].size()) == 0 &&
               spans.bytes[4].size() == row_parts.size() * 8 &&
               std::memcmp(spans.bytes[4].data(), row_parts.data(), spans.bytes[4].size()) == 0,
           "region storage bytes");

    // No rows.
    std::vector<std::uint64_t> zero{0};
    auto empty = descriptor<cugeo_geometry_cuda_geometry_desc>();
    empty.kind = CUGEO_GEOMETRY_CUDA_REGION;
    empty.coordinate_stride_bytes = 32;
    empty.row_parts = empty.part_rings = empty.ring_coordinates = zero.data();
    empty.row_parts_bytes = empty.part_rings_bytes = empty.ring_coordinates_bytes = 8;
    empty.identity = identity(13);
    auto empty_geometry = upload(f, empty);
    round_trip(f, empty_geometry.value, "empty regions");
}

void le32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}
void le64(std::vector<std::uint8_t>& out, double value) {
    std::uint64_t bits;
    std::memcpy(&bits, &value, 8);
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
}
void polygon(std::vector<std::uint8_t>& out, double x, double y, double side) {
    out.push_back(1);
    le32(out, 3);
    le32(out, 1);
    le32(out, 5);
    for (auto [px, py] : {std::pair{x, y}, {x + side, y}, {x + side, y + side}, {x, y + side}, {x, y}}) {
        le64(out, px);
        le64(out, py);
    }
}

// A MultiPolygon of one square per corner, each of side `side`.
void multipolygon(std::vector<std::uint8_t>& out, std::vector<std::pair<double, double>> const& corners,
                  double side) {
    out.push_back(1);
    le32(out, 6);
    le32(out, static_cast<std::uint32_t>(corners.size()));
    for (auto [x, y] : corners) polygon(out, x, y, side);
}

void multipoint(std::vector<std::uint8_t>& out, std::vector<std::pair<double, double>> const& points) {
    out.push_back(1);
    le32(out, 4);
    le32(out, static_cast<std::uint32_t>(points.size()));
    for (auto [x, y] : points) {
        out.push_back(1);
        le32(out, 1);
        le64(out, x);
        le64(out, y);
    }
}
void multilinestring(std::vector<std::uint8_t>& out,
                     std::vector<std::vector<std::pair<double, double>>> const& lines) {
    out.push_back(1);
    le32(out, 5);
    le32(out, static_cast<std::uint32_t>(lines.size()));
    for (auto const& line : lines) {
        out.push_back(1);
        le32(out, 2);
        le32(out, static_cast<std::uint32_t>(line.size()));
        for (auto [x, y] : line) {
            le64(out, x);
            le64(out, y);
        }
    }
}

// An operation that does not execute MultiPoint/MultiLineString (region pair
// areas) refuses such a geometry as an operand before any work.
void expect_refused_operand(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const std::string& what) {
    auto selection = descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
    selection.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY;
    selection.cuda_context = f.native;
    selection.producer_stream = f.stream;
    selection.device_ordinal = f.ordinal;
    cugeo_geometry_cuda_result* result{};
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto const status = cugeo_geometry_cuda_measure_region_pair_areas_device(f.context, geometry, geometry,
                                                               &selection, &result, nullptr,
                                                               &diagnostic);
    if (result) cugeo_geometry_cuda_result_release(result);
    expect(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && result == nullptr &&
               std::string(diagnostic.message).find("not executable") != std::string::npos,
           what + ": a MultiPoint/MultiLineString geometry is an operand");
}

// A filled geometry holding MultiPoint/MultiLineString rows stays
// non-executable by the operations that do not execute those families, exactly
// as its decoded source. Gather copies such rows; its output keeps the family
// mask and the same gate.
void expect_not_executable(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const char* what) {
    expect_refused_operand(f, geometry, what);
    auto const source = info(f, geometry);
    std::vector<std::uint64_t> rows(source.rows);
    for (std::uint64_t row = 0; row < rows.size(); ++row) rows[row] = row;
    DeviceBuffer device_rows(rows.size() * 8);
    // On the producer stream, which the SDK orders its reads after.
    driver(cuMemcpyHtoDAsync(device_rows.address, rows.data(), rows.size() * 8, f.stream),
           "upload gather rows");
    auto selection = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    selection.count = rows.size();
    selection.rows = device_rows.get<const std::uint64_t>();
    selection.rows_bytes = rows.size() * 8;
    selection.identity = identity(99);
    selection.cuda_context = f.native;
    selection.producer_stream = f.stream;
    selection.device_ordinal = f.ordinal;
    Geometry out;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_gather_device(f.context, &geometry, 1, &selection, &out.value, &stats,
                                       &f.diagnostic),
          f.diagnostic);
    auto const gathered = info(f, out.value);
    expect(gathered.rows == source.rows && gathered.family_mask == source.family_mask,
           std::string(what) + ": gather keeps rows and family evidence");
    expect_refused_operand(f, out.value, std::string(what) + " gathered");
}

Geometry decode(Fixture& f, const std::vector<std::vector<std::uint8_t>>& rows, std::uint32_t kind,
                std::vector<std::unique_ptr<DeviceBuffer>>& inputs,
                cugeo_geometry_cuda_family_mask declared_family_mask = 0) {
    std::vector<std::uint8_t> payload;
    std::vector<std::int32_t> offsets{0};
    std::vector<std::uint8_t> validity((rows.size() + 7) / 8, 0);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        payload.insert(payload.end(), rows[row].begin(), rows[row].end());
        offsets.push_back(static_cast<std::int32_t>(payload.size()));
        if (!rows[row].empty()) validity[row / 8] |= std::uint8_t(1u << (row % 8));
    }
    auto put = [&](const void* host, std::uint64_t bytes) -> const void* {
        if (bytes == 0) return nullptr;
        inputs.push_back(std::make_unique<DeviceBuffer>(bytes));
        // On the producer stream, which the SDK orders its reads after.
        driver(cuMemcpyHtoDAsync(inputs.back()->address, host, bytes, f.stream), "upload WKB");
        return inputs.back()->get<const void>();
    };
    auto column = descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();
    column.kind = kind;
    column.rows = rows.size();
    column.payload_bytes = payload.size();
    column.payload = static_cast<const std::uint8_t*>(put(payload.data(), payload.size()));
    column.offsets_bytes = offsets.size() * 4;
    column.offsets = static_cast<const std::int32_t*>(put(offsets.data(), column.offsets_bytes));
    column.validity_bytes = validity.size();
    column.validity = static_cast<const std::uint8_t*>(put(validity.data(), validity.size()));
    column.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    column.declared_family_mask = declared_family_mask;
    column.identity = identity(20 + rows.size());
    column.cuda_context = f.native;
    column.producer_stream = f.stream;
    column.device_ordinal = f.ordinal;
    Geometry result;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_decode_wkb_device(f.context, &column, &result.value, &stats, &f.diagnostic),
          f.diagnostic);
    return result;
}

void decoded(Fixture& f) {
    std::vector<std::unique_ptr<DeviceBuffer>> inputs;
    std::vector<std::vector<std::uint8_t>> rows(4);
    polygon(rows[0], 0, 0, 2);
    polygon(rows[2], 5, 5, 1);
    polygon(rows[3], 9, 9, 3);
    auto regions = decode(f, rows, CUGEO_GEOMETRY_CUDA_ANY, inputs);
    round_trip(f, regions.value, "decoded regions");
    // Only NULL rows: laid out as Points.
    auto vacant = decode(f, std::vector<std::vector<std::uint8_t>>(3), CUGEO_GEOMETRY_CUDA_ANY, inputs);
    expect(info(f, vacant.value).kind == CUGEO_GEOMETRY_CUDA_POINT, "all-NULL decode layout");
    round_trip(f, vacant.value, "decoded all-NULL");

    // A NULL row beside rows of a family other than Polygon: its storage adds
    // no family to the evidence.
    std::vector<std::vector<std::uint8_t>> members(3);
    multipolygon(members[0], {{0, 0}, {5, 5}}, 1);
    multipolygon(members[2], {}, 1);
    auto mpoly = decode(f, members, CUGEO_GEOMETRY_CUDA_ANY, inputs);
    expect(info(f, mpoly.value).family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON,
           "MultiPolygon-with-NULL decode evidence");
    round_trip(f, mpoly.value, "decoded MultiPolygon with NULL");

    // No present row under a declaration of two families: the decode
    // publishes the declaration, which no single row family holds.
    constexpr cugeo_geometry_cuda_family_mask areal = CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
    auto declared = decode(f, std::vector<std::vector<std::uint8_t>>(3), CUGEO_GEOMETRY_CUDA_REGION, inputs, areal);
    auto const declared_info = info(f, declared.value);
    expect(declared_info.kind == CUGEO_GEOMETRY_CUDA_REGION && declared_info.family_mask == areal &&
               declared_info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
           "all-NULL declared Polygon | MultiPolygon decode evidence");
    round_trip(f, declared.value, "decoded all-NULL declared Polygon | MultiPolygon");

    // MultiPoint (one member EMPTY, which decode drops) and MultiLineString
    // rows next to a Polygon, a NULL and an EMPTY MultiPoint.
    std::vector<std::vector<std::uint8_t>> multi(5);
    multipoint(multi[0], {{1, 2}, {std::nan(""), std::nan("")}, {3, 4}});
    multilinestring(multi[1], {{{0, 0}, {1, 1}}, {{2, 2}, {3, 3}, {4, 2}}});
    polygon(multi[2], 0, 0, 2);
    multipoint(multi[4], {});
    auto mixed = decode(f, multi, CUGEO_GEOMETRY_CUDA_ANY, inputs);
    auto const mixed_info = info(f, mixed.value);
    expect(mixed_info.kind == CUGEO_GEOMETRY_CUDA_REGION &&
               mixed_info.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING |
                                          CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON),
           "MultiPoint/MultiLineString decode evidence");
    expect_not_executable(f, mixed.value, "decoded MultiPoint/MultiLineString");
    round_trip(f, mixed.value, "decoded MultiPoint/MultiLineString");
    Spans original;
    auto const view = storage(f, mixed.value, &original);
    auto const copy = filled(f, view, mixed_info, original, "filled MultiPoint/MultiLineString");
    expect_not_executable(f, copy.value, "filled MultiPoint/MultiLineString");
}

// A Shapefile region column of MultiPolygon records and a Null record: the
// decode publishes MultiPolygon alone (a NULL row adds no family), and the
// fill of its storage reports it.
void decoded_shapefile(Fixture& f) {
    using shapefile_fixture::cw_square;
    using shapefile_fixture::Record;
    const std::vector<Record> records{Record{5, {cw_square(0, 0, 1), cw_square(5, 5, 1)}}, Record{},
                                      Record{5, {cw_square(10, 0, 2), cw_square(20, 0, 2)}}};
    const auto files = shapefile_fixture::build(5, records);
    DeviceBuffer shp(files.shp.size());
    // On the producer stream, which the SDK orders its reads after.
    driver(cuMemcpyHtoDAsync(shp.address, files.shp.data(), files.shp.size(), f.stream), "upload .shp");
    auto desc = descriptor<cugeo_geometry_cuda_cuda_shapefile_desc>();
    desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
    desc.shp = shp.get<const std::uint8_t>();
    desc.shp_bytes = files.shp.size();
    desc.shx = files.shx.data();
    desc.shx_bytes = files.shx.size();
    desc.identity = identity(60);
    desc.cuda_context = f.native;
    desc.producer_stream = f.stream;
    desc.device_ordinal = f.ordinal;
    Geometry decoded;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_decode_shapefile_device(f.context, &desc, &decoded.value, &stats, &f.diagnostic),
          f.diagnostic);
    auto const published = info(f, decoded.value);
    expect(published.kind == CUGEO_GEOMETRY_CUDA_REGION && published.rows == 3 &&
               published.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON &&
               published.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
           "Shapefile MultiPolygon-with-NULL decode evidence");
    round_trip(f, decoded.value, "decoded Shapefile MultiPolygon with NULL");
}

constexpr cugeo_geometry_cuda_family_mask kLineAndMultiPolygon = CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;

// A FlatGeobuf region column under an Unknown header of a MultiPolygon, a
// feature without geometry and a LineString: the decode publishes
// LineString | MultiPolygon (a NULL row adds no family), and the fill of its
// storage reports it.
void decoded_flatgeobuf(Fixture& f) {
    using fgb_fixture::Feature;
    Feature multi;
    multi.g.type = 6;
    multi.g.parts = {fgb_fixture::polygon(0, 0, 1, 0, CUGEO_GEOMETRY_CUDA_XY), fgb_fixture::polygon(4, 4, 1, 0, CUGEO_GEOMETRY_CUDA_XY)};
    Feature absent;
    absent.geometry = false;
    Feature segment;
    segment.g = fgb_fixture::line(10, 0, 3, CUGEO_GEOMETRY_CUDA_XY, 2);
    fgb_fixture::Buffer buffer;
    for (const auto& feature : {multi, absent, segment}) buffer.add(feature);
    DeviceBuffer features(buffer.data.size()), offsets(buffer.offsets.size() * 8);
    // On the producer stream, which the SDK orders its reads after.
    driver(cuMemcpyHtoDAsync(features.address, buffer.data.data(), buffer.data.size(), f.stream),
           "upload FlatGeobuf features");
    driver(cuMemcpyHtoDAsync(offsets.address, buffer.offsets.data(), buffer.offsets.size() * 8, f.stream),
           "upload FlatGeobuf offsets");
    auto desc = descriptor<cugeo_geometry_cuda_cuda_flatgeobuf_desc>();
    desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
    desc.features = features.get<const std::uint8_t>();
    desc.features_bytes = buffer.data.size();
    desc.feature_offsets = offsets.get<const std::uint64_t>();
    desc.rows = buffer.offsets.size();
    desc.geometry_type = 0;
    desc.dimension = CUGEO_GEOMETRY_CUDA_XY;
    desc.identity = identity(61);
    desc.cuda_context = f.native;
    desc.producer_stream = f.stream;
    desc.device_ordinal = f.ordinal;
    Geometry decoded;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_decode_flatgeobuf_device(f.context, &desc, &decoded.value, &stats, &f.diagnostic),
          f.diagnostic);
    auto const published = info(f, decoded.value);
    expect(published.kind == CUGEO_GEOMETRY_CUDA_REGION && published.rows == 3 &&
               published.family_mask == kLineAndMultiPolygon && published.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
           "FlatGeobuf MultiPolygon/LineString-with-NULL decode evidence");
    round_trip(f, decoded.value, "decoded FlatGeobuf MultiPolygon/LineString with NULL");
}

// The WKT twin of decoded_flatgeobuf: a NULL row between a MultiPolygon and a
// LineString. GeoJSON decodes through the same text reader.
void decoded_wkt(Fixture& f) {
    const std::string chars =
        "MULTIPOLYGON(((0 0,1 0,1 1,0 0)),((4 4,5 4,5 5,4 4)))LINESTRING(10 0,11 0.5,12 1)";
    const std::vector<std::int32_t> offsets{0, 53, 53, std::int32_t(chars.size())};
    const std::uint8_t validity = 0x5;
    DeviceBuffer device_chars(chars.size()), device_offsets(offsets.size() * 4), device_validity(1);
    // On the producer stream, which the SDK orders its reads after.
    driver(cuMemcpyHtoDAsync(device_chars.address, chars.data(), chars.size(), f.stream), "upload WKT");
    driver(cuMemcpyHtoDAsync(device_offsets.address, offsets.data(), offsets.size() * 4, f.stream),
           "upload WKT offsets");
    driver(cuMemcpyHtoDAsync(device_validity.address, &validity, 1, f.stream), "upload WKT validity");
    auto desc = descriptor<cugeo_geometry_cuda_cuda_wkt_column_desc>();
    desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
    desc.rows = 3;
    desc.chars_bytes = chars.size();
    desc.chars = device_chars.get<const std::uint8_t>();
    desc.offsets = device_offsets.get<const void>();
    desc.offsets_bytes = offsets.size() * 4;
    desc.validity = device_validity.get<const std::uint8_t>();
    desc.validity_bytes = 1;
    desc.identity = identity(62);
    desc.cuda_context = f.native;
    desc.producer_stream = f.stream;
    desc.device_ordinal = f.ordinal;
    Geometry decoded;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_decode_wkt_device(f.context, &desc, &decoded.value, &stats, &f.diagnostic),
          f.diagnostic);
    auto const published = info(f, decoded.value);
    expect(published.kind == CUGEO_GEOMETRY_CUDA_REGION && published.rows == 3 &&
               published.family_mask == kLineAndMultiPolygon && published.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
           "WKT MultiPolygon/LineString-with-NULL decode evidence");
    round_trip(f, decoded.value, "decoded WKT MultiPolygon/LineString with NULL");
}

using cugeo::geometry::cuda::sdk_test::Evidence;

// Fills `host` (a host descriptor) under `evidence` and returns the status
// and geometry.
std::pair<cugeo_geometry_cuda_status, Geometry> fill_host(Fixture& f, const cugeo_geometry_cuda_geometry_desc& host,
                                            Evidence evidence) {
    auto const shape = cugeo::geometry::cuda::sdk_test::fill_shape(host, evidence, f.native, f.stream, f.ordinal);
    auto source = host;
    Geometry out;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto const status =
        cugeo_geometry_cuda_geometry_fill_device(f.context, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans, &source,
                                   &out.value, &stats, &diagnostic);
    expect((status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out.value != nullptr), "fill publication");
    return {status, std::move(out)};
}

// The GPU validation of filled contents, by row.
void fill_contents(Fixture& f) {
    const double nan = std::nan("");
    const double inf = std::numeric_limits<double>::infinity();
    // Points: NONEMPTY, EMPTY with NaN XY, NULL with garbage XY.
    std::vector<double> xy{1, 2, 0, 0, nan, nan, nan, nan, inf, 0, 0, 0};
    std::vector<std::uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL}, dimensions(3, CUGEO_GEOMETRY_CUDA_XY);
    auto points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    points.kind = CUGEO_GEOMETRY_CUDA_POINT;
    points.rows = points.vertices = 3;
    points.coordinate_stride_bytes = 32;
    points.coordinates = xy.data();
    points.coordinates_bytes = xy.size() * sizeof(double);
    points.states = states.data();
    points.dimensions = dimensions.data();
    points.states_bytes = points.dimensions_bytes = 3;
    points.identity = identity(50);
    const Evidence point_evidence{CUGEO_GEOMETRY_CUDA_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY};
    expect(fill_host(f, points, point_evidence).first == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "NaN XY of EMPTY and NULL Points is not read");
    for (double nonfinite : {nan, inf, -inf}) {
        auto row = xy;
        row[1] = nonfinite;
        points.coordinates = row.data();
        expect(fill_host(f, points, point_evidence).first == CUGEO_GEOMETRY_CUDA_SUCCESS,
               "a NONEMPTY Point admits NaN or infinite XY, as the reference does");
    }
    auto unknown = states;
    unknown[2] = 3;
    points.coordinates = xy.data();
    points.states = unknown.data();
    expect(fill_host(f, points, point_evidence).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "an unknown Point row state");

    // A MultiPoint of two Points and a MultiLineString of two lines.
    std::vector<double> coordinates;
    for (auto [x, y] : {std::pair{1.0, 2.0}, {3.0, 4.0}, {0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}, {3.0, 3.0}})
        coordinates.insert(coordinates.end(), {x, y, 0.0, 0.0});
    std::vector<std::uint64_t> row_parts{0, 2, 4}, part_rings{0, 1, 2, 3, 4}, ring_coordinates{0, 1, 2, 4, 6};
    std::vector<std::uint8_t> region_states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY}, region_dimensions(2, CUGEO_GEOMETRY_CUDA_XY),
        families{4, 5};
    auto multi = descriptor<cugeo_geometry_cuda_geometry_desc>();
    multi.kind = CUGEO_GEOMETRY_CUDA_REGION;
    multi.rows = 2;
    multi.parts = multi.rings = 4;
    multi.vertices = 6;
    multi.coordinate_stride_bytes = 32;
    multi.coordinates = coordinates.data();
    multi.coordinates_bytes = coordinates.size() * sizeof(double);
    multi.states = region_states.data();
    multi.dimensions = region_dimensions.data();
    multi.families = families.data();
    multi.states_bytes = multi.dimensions_bytes = multi.families_bytes = 2;
    multi.row_parts = row_parts.data();
    multi.part_rings = part_rings.data();
    multi.ring_coordinates = ring_coordinates.data();
    multi.row_parts_bytes = row_parts.size() * 8;
    multi.part_rings_bytes = part_rings.size() * 8;
    multi.ring_coordinates_bytes = ring_coordinates.size() * 8;
    multi.identity = identity(51);
    const Evidence multi_evidence{CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING,
                                  CUGEO_GEOMETRY_CUDA_AXES_MASK_XY};
    auto [status, geometry] = fill_host(f, multi, multi_evidence);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "filled MultiPoint/MultiLineString");
    expect(info(f, geometry.value).family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING),
           "filled MultiPoint/MultiLineString evidence");
    expect_not_executable(f, geometry.value, "host-filled MultiPoint/MultiLineString");
    // A MultiPoint part of two vertices, a MultiLineString part of one
    // vertex, a family code past MultiPolygon.
    auto two = ring_coordinates;
    two = {0, 2, 2, 4, 6};
    multi.ring_coordinates = two.data();
    expect(fill_host(f, multi, multi_evidence).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a two-vertex MultiPoint member");
    auto one = std::vector<std::uint64_t>{0, 1, 2, 3, 6};
    multi.ring_coordinates = one.data();
    expect(fill_host(f, multi, multi_evidence).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a one-vertex MultiLineString member");
    multi.ring_coordinates = ring_coordinates.data();
    auto seven = families;
    seven[1] = 7;
    multi.families = seven.data();
    expect(fill_host(f, multi, multi_evidence).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a GeometryCollection family code");

    // A mixed region-layout column: a Point row (family 1, one single-vertex
    // part) beside a Polygon row.
    std::vector<double> mixed_xy;
    for (auto [x, y] : {std::pair{5.0, 5.0}, {0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 0.0}})
        mixed_xy.insert(mixed_xy.end(), {x, y, 0.0, 0.0});
    std::vector<std::uint64_t> mixed_parts{0, 1, 2}, mixed_rings{0, 1, 2}, mixed_vertices{0, 1, 5};
    std::vector<std::uint8_t> mixed_families{1, 3};
    auto mixed = multi;
    mixed.parts = mixed.rings = 2;
    mixed.vertices = 5;
    mixed.coordinates = mixed_xy.data();
    mixed.coordinates_bytes = mixed_xy.size() * sizeof(double);
    mixed.families = mixed_families.data();
    mixed.row_parts = mixed_parts.data();
    mixed.part_rings = mixed_rings.data();
    mixed.ring_coordinates = mixed_vertices.data();
    mixed.row_parts_bytes = mixed.part_rings_bytes = mixed.ring_coordinates_bytes = 3 * 8;
    mixed.identity = identity(52);
    const Evidence mixed_evidence{CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY};
    auto [mixed_status, mixed_geometry] = fill_host(f, mixed, mixed_evidence);
    expect(mixed_status == CUGEO_GEOMETRY_CUDA_SUCCESS, "filled mixed Point/Polygon region column");
    expect(info(f, mixed_geometry.value).family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON),
           "filled mixed Point/Polygon evidence");
    // A Point row of two vertices beside the same valid Polygon ring.
    std::vector<double> wide_xy{6.0, 6.0, 0.0, 0.0};
    wide_xy.insert(wide_xy.end(), mixed_xy.begin(), mixed_xy.end());
    auto wide = std::vector<std::uint64_t>{0, 2, 6};
    mixed.vertices = 6;
    mixed.coordinates = wide_xy.data();
    mixed.coordinates_bytes = wide_xy.size() * sizeof(double);
    mixed.ring_coordinates = wide.data();
    expect(fill_host(f, mixed, mixed_evidence).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a two-vertex Point row");
    std::cout << "fill contents: ok\n";
}

// The evidence a fill shape carries: the fill reports it as given, wider than
// its rows included, and refuses, publishing nothing, a shape whose evidence
// leaves out a row's family or dimension (a NULL row's too) or holds a bit
// outside its kind.
void fill_evidence(Fixture& f) {
    // A two-part MultiPolygon row, then a NULL row holding family 3.
    std::vector<double> coordinates;
    for (double origin : {0.0, 5.0})
        for (auto [x, y] : {std::pair{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}, {0.0, 0.0}})
            coordinates.insert(coordinates.end(), {origin + x, origin + y, 0.0, 0.0});
    std::vector<std::uint64_t> row_parts{0, 2, 2}, part_rings{0, 1, 2}, ring_coordinates{0, 5, 10};
    std::vector<std::uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL}, dimensions{CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY},
        families{6, 3};
    auto regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
    regions.rows = 2;
    regions.parts = regions.rings = 2;
    regions.vertices = 10;
    regions.coordinate_stride_bytes = 32;
    regions.coordinates = coordinates.data();
    regions.coordinates_bytes = coordinates.size() * sizeof(double);
    regions.states = states.data();
    regions.dimensions = dimensions.data();
    regions.families = families.data();
    regions.states_bytes = regions.dimensions_bytes = regions.families_bytes = 2;
    regions.row_parts = row_parts.data();
    regions.part_rings = part_rings.data();
    regions.ring_coordinates = ring_coordinates.data();
    regions.row_parts_bytes = regions.part_rings_bytes = regions.ring_coordinates_bytes = 3 * 8;
    regions.identity = identity(70);
    constexpr cugeo_geometry_cuda_family_mask areal = CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;

    auto [status, geometry] = fill_host(f, regions, {areal, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY});
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "a fill whose evidence holds every row");
    auto const exact = info(f, geometry.value);
    expect(exact.family_mask == areal && exact.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
           "a fill reports its shape's evidence");
    const Evidence wider{areal | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ};
    auto [wide_status, wide] = fill_host(f, regions, wider);
    expect(wide_status == CUGEO_GEOMETRY_CUDA_SUCCESS, "a fill whose evidence is wider than its rows");
    auto const wide_info = info(f, wide.value);
    expect(wide_info.family_mask == wider.family_mask && wide_info.axes_mask == wider.axes_mask,
           "a fill reports evidence wider than its rows as given");

    auto refused = [&](const cugeo_geometry_cuda_geometry_desc& desc, Evidence evidence, const char* what) {
        expect(fill_host(f, desc, evidence).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, what);
    };
    refused(regions, {CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY},
            "a NULL row's family outside the evidence");
    refused(regions, {CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY},
            "a present row's family outside the evidence");
    refused(regions, {areal, CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ}, "the rows' dimension outside the evidence");
    refused(regions, {0, 0}, "empty evidence over rows");
    refused(regions, {areal | (1u << 6), CUGEO_GEOMETRY_CUDA_AXES_MASK_XY}, "a family bit past MultiPolygon");
    refused(regions, {areal, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | (1u << 4)}, "an axes bit past XYZM");
    auto null_xyz = dimensions;
    null_xyz[1] = CUGEO_GEOMETRY_CUDA_XYZ;
    regions.dimensions = null_xyz.data();
    refused(regions, {areal, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY}, "a NULL row's dimension outside the evidence");
    regions.dimensions = dimensions.data();

    std::vector<double> xy{1, 2, 0, 0};
    std::vector<std::uint8_t> point_states{CUGEO_GEOMETRY_CUDA_NONEMPTY}, point_dimensions{CUGEO_GEOMETRY_CUDA_XYZ};
    auto points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    points.kind = CUGEO_GEOMETRY_CUDA_POINT;
    points.rows = points.vertices = 1;
    points.coordinate_stride_bytes = 32;
    points.coordinates = xy.data();
    points.coordinates_bytes = 32;
    points.states = point_states.data();
    points.dimensions = point_dimensions.data();
    points.states_bytes = points.dimensions_bytes = 1;
    points.identity = identity(71);
    expect(fill_host(f, points, {CUGEO_GEOMETRY_CUDA_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ}).first == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "a Point fill under Point evidence");
    refused(points, {CUGEO_GEOMETRY_CUDA_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY}, "a Point row's dimension outside the evidence");
    refused(points, {CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ},
            "a Point geometry's evidence holding a region family");
    refused(points, {0, CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ}, "a Point geometry's evidence without Point");
    std::cout << "fill evidence: ok\n";
}

void refusals(Fixture& f) {
    std::vector<double> xy{1, 2, 0, 0};
    std::vector<std::uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY}, dimensions{CUGEO_GEOMETRY_CUDA_XY};
    auto points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    points.kind = CUGEO_GEOMETRY_CUDA_POINT;
    points.rows = points.vertices = 1;
    points.coordinate_stride_bytes = 32;
    points.coordinates = xy.data();
    points.coordinates_bytes = 32;
    points.states = states.data();
    points.dimensions = dimensions.data();
    points.states_bytes = points.dimensions_bytes = 1;
    points.identity = identity(30);
    auto geometry = upload(f, points);
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease{};
    expect(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry.value, nullptr, &view, &lease, nullptr) ==
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && lease == nullptr,
           "default stream refused");
    expect(cugeo_geometry_cuda_geometry_borrow_storage_device(nullptr, f.stream, &view, &lease, nullptr) ==
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && lease == nullptr,
           "null geometry refused");
    view.struct_size = 3;
    expect(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry.value, f.stream, &view, &lease, nullptr) ==
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && lease == nullptr,
           "bad view header refused");
}

void fill_refusals(Fixture& f, Fixture& small) {
    std::vector<double> coordinates;
    for (auto [px, py] : {std::pair{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}, {0.0, 0.0}})
        coordinates.insert(coordinates.end(), {px, py, 0.0, 0.0});
    std::vector<std::uint64_t> ring_coordinates{0, 5}, part_rings{0, 1}, row_parts{0, 1};
    std::vector<std::uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY}, dimensions{CUGEO_GEOMETRY_CUDA_XY}, families{3};
    auto regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
    regions.rows = regions.parts = regions.rings = 1;
    regions.vertices = 5;
    regions.coordinate_stride_bytes = 32;
    regions.coordinates = coordinates.data();
    regions.coordinates_bytes = coordinates.size() * sizeof(double);
    regions.states = states.data();
    regions.dimensions = dimensions.data();
    regions.families = families.data();
    regions.states_bytes = regions.dimensions_bytes = regions.families_bytes = 1;
    regions.row_parts = row_parts.data();
    regions.part_rings = part_rings.data();
    regions.ring_coordinates = ring_coordinates.data();
    regions.row_parts_bytes = regions.part_rings_bytes = regions.ring_coordinates_bytes = 16;
    regions.identity = identity(40);
    auto geometry = upload(f, regions);
    auto const view = storage(f, geometry.value, nullptr);
    auto const shape = fill_shape(f, view);
    auto attempt = [&](Fixture& on, const cugeo_geometry_cuda_cuda_geometry_desc& desc, Fill fill) {
        cugeo_geometry_cuda_geometry* out = reinterpret_cast<cugeo_geometry_cuda_geometry*>(&fill);
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto const status =
            cugeo_geometry_cuda_geometry_fill_device(on.context, &desc, fill_from, &fill, &out, &stats, &diagnostic);
        expect(out == nullptr, "a refused fill published a geometry");
        return status;
    };
    Fill abandoned{view.geometry, f.stream, 5};
    expect(attempt(f, shape, abandoned) == CUGEO_GEOMETRY_CUDA_CANCELLED, "abandoned fill");
    Fill late{view.geometry, f.stream, 0, false, true};
    expect(attempt(f, shape, late) == CUGEO_GEOMETRY_CUDA_CANCELLED, "fill abandoned after its writes");
    Fill corrupt{view.geometry, f.stream, 0, true};
    expect(attempt(f, shape, corrupt) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "invalid filled contents");
    expect(attempt(f, view, Fill{view.geometry, f.stream}) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a shape with span pointers");
    auto default_stream = shape;
    default_stream.producer_stream = nullptr;
    expect(attempt(f, default_stream, Fill{view.geometry, nullptr}) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "default stream refused");
    // A context whose owned budget is below the storage refuses the allocation.
    auto foreign = fill_shape(small, view);
    expect(attempt(small, foreign, Fill{view.geometry, small.stream}) == CUGEO_GEOMETRY_CUDA_CAPACITY,
           "fill past the owned budget");
}

}  // namespace

int main() {
    try {
        driver(cuInit(0), "init");
        Fixture f;
        uploaded(f);
        decoded(f);
        decoded_shapefile(f);
        decoded_flatgeobuf(f);
        decoded_wkt(f);
        refusals(f);
        fill_contents(f);
        fill_evidence(f);
        {
            Fixture small(1);
            fill_refusals(f, small);
        }
        std::cout << "geometry storage: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "geometry storage: " << error.what() << '\n';
        return 1;
    }
}
