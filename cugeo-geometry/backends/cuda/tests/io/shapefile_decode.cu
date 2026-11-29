// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Public Shapefile decode: extents, masks and row states against the host
// reference, a pairing differential against the same layout through host
// upload, Point coordinates, record selection, per-row status output,
// producer-stream readiness, non-executable families, typed rejections,
// record-span admission of overlapping records and
// CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED (alone with --admit).
#include "shapefile_fixture.hpp"
#include "../sdk/geometry_spans.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime.h>
#include <functional>
#include <iostream>
#include <memory>

using namespace shapefile_fixture;
namespace {
void cuda(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& d) {
    if (status) throw std::runtime_error(std::string("status ") + std::to_string(status) + ": " + d.message);
}
cugeo_geometry_cuda_geometry_identity identity(uint64_t version) {
    cugeo_geometry_cuda_geometry_identity out{};
    out.hi = out.assurance_hi = version; out.lo = out.assurance_lo = version + 11;
    out.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID; return out;
}

struct DeviceFile {
    uint8_t* shp = nullptr; uint64_t bytes = 0;
    DeviceFile(const std::vector<uint8_t>& host, cudaStream_t stream) : bytes(host.size()) {
        cuda(cudaMalloc(&shp, bytes ? bytes : 1));
        if (bytes) cuda(cudaMemcpyAsync(shp, host.data(), bytes, cudaMemcpyHostToDevice, stream));
    }
    ~DeviceFile() { cudaFree(shp); }
};

struct Decoded { cugeo_geometry_cuda_status status; cugeo_geometry_cuda_geometry* geometry; std::string message; cugeo_geometry_cuda_stats stats; };
struct Request {
    uint32_t kind = CUGEO_GEOMETRY_CUDA_ANY, flags = 0;
    const std::vector<uint64_t>* records = nullptr;
    uint8_t* row_status = nullptr; uint64_t row_status_bytes = 0;
    uint32_t assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
};
Decoded try_decode(cugeo_geometry_cuda_context* context, const Files& files, cudaStream_t stream, const Request& request = {},
                   const DeviceFile* device = nullptr) {
    std::unique_ptr<DeviceFile> owned;
    if (!device) { owned = std::make_unique<DeviceFile>(files.shp, stream); device = owned.get(); }
    cugeo_geometry_cuda_cuda_shapefile_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_shapefile_desc);
    desc.kind = request.kind; desc.flags = request.flags;
    desc.shp = device->shp; desc.shp_bytes = device->bytes; desc.shx = files.shx.data(); desc.shx_bytes = files.shx.size();
    // The record selection is device resident.
    std::unique_ptr<DeviceFile> selection;
    if (request.records) {
        std::vector<uint8_t> bytes(request.records->size() * 8);
        if (!bytes.empty()) std::memcpy(bytes.data(), request.records->data(), bytes.size());
        selection = std::make_unique<DeviceFile>(bytes, stream);
        desc.records = reinterpret_cast<const uint64_t*>(selection->shp);
        desc.record_count = request.records->size();
    }
    desc.row_status = request.row_status; desc.row_status_bytes = request.row_status_bytes;
    static uint64_t version = 1000;
    desc.identity = identity(++version);
    desc.identity.assurance = request.assurance;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context, &desc.cuda_context, &desc.device_ordinal, &d), d);
    desc.producer_stream = stream;
    Decoded out{}; out.stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    out.status = cugeo_geometry_cuda_geometry_decode_shapefile_device(context, &desc, &out.geometry, &out.stats, &d);
    out.message = d.message;
    expect((out.status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out.geometry != nullptr), "decode output/status agreement");
    return out;
}
cugeo_geometry_cuda_geometry* decode(cugeo_geometry_cuda_context* context, const Files& files, cudaStream_t stream, const Request& request = {}) {
    auto r = try_decode(context, files, stream, request);
    if (r.status) throw std::runtime_error("decode failed: " + r.message);
    return r.geometry;
}
void expect_rejected(cugeo_geometry_cuda_context* context, const Files& files, cudaStream_t stream, cugeo_geometry_cuda_status status, const char* what,
                     const Request& request = {}) {
    const auto r = try_decode(context, files, stream, request);
    if (r.status != status)
        throw std::runtime_error(std::string("rejection ") + what + ": got " + std::to_string(r.status) + " " + r.message);
}
cugeo_geometry_cuda_geometry_info info(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g) {
    cugeo_geometry_cuda_geometry_info out = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context, g, &out, &d), d); return out;
}
std::vector<uint8_t> states(cugeo_geometry_cuda_geometry* g, cudaStream_t stream) {
    cugeo_geometry_cuda_cuda_geometry_row_state_view view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
    cugeo_geometry_cuda_device_lease* lease = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_borrow_row_states_device(g, stream, &view, &lease, &d), d);
    std::vector<uint8_t> out(view.length);
    if (view.length) cuda(cudaMemcpyAsync(out.data(), view.states, view.length, cudaMemcpyDeviceToHost, stream));
    cuda(cudaStreamSynchronize(stream));
    check(cugeo_geometry_cuda_device_lease_release(lease, &d), d);
    return out;
}
cugeo_geometry_cuda_geometry* upload(cugeo_geometry_cuda_context* context, const Layout& n, uint32_t kind, uint64_t version) {
    cugeo_geometry_cuda_geometry_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
    const uint64_t rows = n.states.size();
    desc.kind = kind; desc.rows = rows; desc.vertices = n.vertices(); desc.coordinate_stride_bytes = 32;
    desc.coordinates = n.coordinates.empty() ? nullptr : n.coordinates.data(); desc.coordinates_bytes = n.coordinates.size() * 8;
    desc.states = rows ? n.states.data() : nullptr; desc.states_bytes = rows;
    desc.dimensions = rows ? n.dimensions.data() : nullptr; desc.dimensions_bytes = rows;
    if (kind == CUGEO_GEOMETRY_CUDA_REGION) {
        desc.parts = n.parts(); desc.rings = n.rings();
        desc.families = rows ? n.families.data() : nullptr; desc.families_bytes = rows;
        desc.row_parts = n.row_parts.data(); desc.row_parts_bytes = n.row_parts.size() * 8;
        desc.part_rings = n.part_rings.data(); desc.part_rings_bytes = n.part_rings.size() * 8;
        desc.ring_coordinates = n.ring_coordinates.data(); desc.ring_coordinates_bytes = n.ring_coordinates.size() * 8;
    }
    desc.identity = identity(version);
    cugeo_geometry_cuda_geometry* out = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_upload(context, &desc, &out, &d), d); return out;
}
cugeo_geometry_cuda_status pairing(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, uint64_t point_rows, cugeo_geometry_cuda_geometry* regions,
                     uint64_t region_rows, uint32_t operation, std::vector<uint8_t>& values) {
    std::vector<uint64_t> p, r;
    for (uint64_t i = 0; i < point_rows; ++i) for (uint64_t j = 0; j < region_rows; ++j) { p.push_back(i); r.push_back(j); }
    cugeo_geometry_cuda_pairing_request request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
    request.operation = operation; request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION; request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
    request.pair_count = p.size(); request.point_indices = p.data(); request.region_indices = r.data();
    request.point_indices_bytes = p.size() * 8; request.region_indices_bytes = r.size() * 8;
    cugeo_geometry_cuda_result* result = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto status = cugeo_geometry_cuda_evaluate_pairing(context, points, regions, &request, &result, nullptr, &d);
    if (status) return status;
    std::vector<uint8_t> v(p.size()), valid(p.size());
    check(cugeo_geometry_cuda_result_copy_booleans_host(result, v.data(), valid.data(), p.size(), &d), d);
    cugeo_geometry_cuda_result_release(result);
    values.resize(p.size());
    for (size_t i = 0; i < v.size(); ++i) values[i] = uint8_t(v[i] | (valid[i] << 1));
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

Record rec(int32_t type, std::vector<Ring> parts, bool m = true) { return Record{type, std::move(parts), m}; }
Record null_rec() { return Record{0, {}, true}; }
Ring line(std::initializer_list<std::pair<double, double>> points) {
    Ring r; for (auto [x, y] : points) r.push_back(c(x, y)); return r;
}

std::vector<Record> polygon_rows(int32_t t) {
    return {
        rec(t, {cw_square(0, 0, 10), ccw_square(2, 2, 2), cw_square(20, 0, 5)}), // two exteriors, the first with a hole
        null_rec(),
        rec(t, {cw_square(0, 0, 100), ccw_square(10, 10, 80), cw_square(20, 20, 60), ccw_square(40, 40, 10)}),
        rec(t, {ccw_square(3, 3, 3)}),
        rec(t, {}),
        rec(t, {cw_square(0, 0, 4)}, false),
    };
}

void polygons(cugeo_geometry_cuda_context* context, cudaStream_t stream, cugeo_geometry_cuda_geometry* probe, uint64_t probe_rows) {
    uint64_t version = 50;
    for (int32_t t : {5, 15, 25}) {
        const auto rows = polygon_rows(t);
        const auto files = build(t, rows, t == 15 ? 2 : 0);
        std::vector<uint8_t> status_host(rows.size(), 0xAA);
        uint8_t* status = nullptr; cuda(cudaMalloc(&status, rows.size()));
        Request request; request.kind = CUGEO_GEOMETRY_CUDA_REGION; request.row_status = status; request.row_status_bytes = rows.size();
        auto* decoded = decode(context, files, stream, request);
        cuda(cudaMemcpy(status_host.data(), status, rows.size(), cudaMemcpyDeviceToHost)); cudaFree(status);
        for (auto s : status_host) expect(s == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID, "valid row status bytes");
        const auto want = reference(t, rows, true);
        auto* uploaded = upload(context, want, CUGEO_GEOMETRY_CUDA_REGION, ++version);
        const auto a = info(context, decoded), b = info(context, uploaded);
        expect(a.kind == CUGEO_GEOMETRY_CUDA_REGION && a.rows == rows.size() && a.parts == want.parts() && a.rings == want.rings() &&
                   a.vertices == want.vertices(), "polygon extents");
        expect(a.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON) && a.family_mask == want.family_mask,
               "polygon family mask");
        expect(a.axes_mask == want.axes_mask && a.axes_mask == b.axes_mask, "polygon axes");
        expect(a.owned_device_bytes != 0, "owned storage");
        expect(states(decoded, stream) == want.states, "polygon row states");
        for (uint32_t op : {uint32_t(CUGEO_GEOMETRY_CUDA_INTERSECTS), uint32_t(CUGEO_GEOMETRY_CUDA_WITHIN), uint32_t(CUGEO_GEOMETRY_CUDA_COVERED_BY)}) {
            std::vector<uint8_t> x, y;
            check(pairing(context, probe, probe_rows, decoded, rows.size(), op, x), cugeo_geometry_cuda_diagnostic{});
            check(pairing(context, probe, probe_rows, uploaded, rows.size(), op, y), cugeo_geometry_cuda_diagnostic{});
            expect(x == y, "pairing differential against upload");
        }
        cugeo_geometry_cuda_geometry_release(uploaded); cugeo_geometry_cuda_geometry_release(decoded);
    }
    // Record selection: rows 0 and 3 of the file.
    const auto rows = polygon_rows(5);
    const std::vector<uint64_t> pick{0, 3};
    Request request; request.records = &pick;
    auto* decoded = decode(context, build(5, rows), stream, request);
    const auto want = reference(5, {rows[0], rows[3]}, true);
    const auto a = info(context, decoded);
    expect(a.rows == 2 && a.parts == want.parts() && a.rings == want.rings() && a.vertices == want.vertices(), "selection");
    cugeo_geometry_cuda_geometry_release(decoded);
}

void lines(cugeo_geometry_cuda_context* context, cudaStream_t stream, cugeo_geometry_cuda_geometry* probe, uint64_t probe_rows) {
    const std::vector<Record> multi{rec(13, {line({{0, 0}, {1, 1}}), line({{2, 2}, {3, 3}})}), rec(13, {line({{0, 0}, {5, 5}})})};
    auto* decoded = decode(context, build(13, multi), stream);
    const auto a = info(context, decoded);
    expect(a.kind == CUGEO_GEOMETRY_CUDA_REGION && a.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING) &&
               a.axes_mask == (1u << CUGEO_GEOMETRY_CUDA_XYZM) && a.parts == 3 && a.rings == 3 && a.vertices == 6, "PolyLineZ info");
    std::vector<uint8_t> values;
    expect(pairing(context, probe, probe_rows, decoded, 2, CUGEO_GEOMETRY_CUDA_INTERSECTS, values) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
           "MultiLineString geometry is not executable");
    cugeo_geometry_cuda_geometry_release(decoded);
    decoded = decode(context, build(3, {rec(3, {line({{0, 0}, {1, 1}})})}), stream);
    expect(info(context, decoded).family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING, "single-part PolyLine is a LineString");
    cugeo_geometry_cuda_geometry_release(decoded);
    decoded = decode(context, build(28, {rec(28, {line({{0, 0}, {1, 1}})}), rec(28, {}), null_rec()}), stream);
    const auto m = info(context, decoded);
    expect(m.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT && m.axes_mask == ((1u << CUGEO_GEOMETRY_CUDA_XY) | (1u << CUGEO_GEOMETRY_CUDA_XYM)) &&
               m.vertices == 2, "MultiPointM info (the Null record is an XY NULL row)");
    expect(m.present_family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT && m.present_axes_mask == (1u << CUGEO_GEOMETRY_CUDA_XYM),
           "MultiPointM present masks: the EMPTY row counts, the Null record does not");
    expect(states(decoded, stream) == std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL}), "MultiPoint states");
    cugeo_geometry_cuda_geometry_release(decoded);
    decoded = decode(context, build(13, {null_rec(), null_rec()}), stream);
    const auto n = info(context, decoded);
    expect(n.rows == 2 && n.present_family_mask == 0 && n.present_axes_mask == 0, "Null-only PolyLineZ has no present row");
    cugeo_geometry_cuda_geometry_release(decoded);
}

void points(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const std::vector<Record> rows{rec(11, {line({{1, 2}})}), null_rec(), rec(11, {line({{-5, 7}})}, false)};
    auto* decoded = decode(context, build(11, rows), stream);
    const auto a = info(context, decoded);
    expect(a.kind == CUGEO_GEOMETRY_CUDA_POINT && a.rows == 3 && a.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
               a.axes_mask == ((1u << CUGEO_GEOMETRY_CUDA_XY) | (1u << CUGEO_GEOMETRY_CUDA_XYZ) | (1u << CUGEO_GEOMETRY_CUDA_XYZM)),
           "PointZ info (the Null record is an XY NULL row)");
    expect(a.present_family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
               a.present_axes_mask == ((1u << CUGEO_GEOMETRY_CUDA_XYZ) | (1u << CUGEO_GEOMETRY_CUDA_XYZM)),
           "PointZ present masks leave out the Null record's XY");
    expect(states(decoded, stream) == std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY}), "PointZ states");
    std::vector<uint64_t> ids{0, 1, 2}; uint64_t* device_ids = nullptr;
    cuda(cudaMalloc(&device_ids, 24));
    cuda(cudaMemcpyAsync(device_ids, ids.data(), 24, cudaMemcpyHostToDevice, stream));
    cugeo_geometry_cuda_cuda_row_selection_desc selection = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_row_selection_desc);
    selection.count = 3; selection.rows = device_ids; selection.rows_bytes = 24; selection.producer_stream = stream;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context, &selection.cuda_context, &selection.device_ordinal, &d), d);
    cugeo_geometry_cuda_result* result = nullptr;
    check(cugeo_geometry_cuda_gather_point_coordinates_device(context, decoded, &selection, &result, nullptr, &d), d);
    std::vector<double> x(3), y(3); std::vector<uint8_t> v(3);
    check(cugeo_geometry_cuda_result_copy_point_coordinates_host(result, x.data(), y.data(), v.data(), 3, &d), d);
    cugeo_geometry_cuda_result_release(result); cudaFree(device_ids);
    expect(x[0] == 1 && y[0] == 2 && v[0] && !v[1] && x[2] == -5 && y[2] == 7 && v[2], "PointZ coordinates");
    cugeo_geometry_cuda_geometry_release(decoded);
    decoded = decode(context, build(11, {null_rec(), null_rec()}), stream);
    const auto n = info(context, decoded);
    expect(n.rows == 2 && n.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT && n.present_family_mask == 0 && n.present_axes_mask == 0,
           "Null-only PointZ has no present row");
    cugeo_geometry_cuda_geometry_release(decoded);
}

void failures(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const auto rows = polygon_rows(5);
    auto files = build(5, rows);
    // Row 3's record number and row 5's unclosed ring: the scan fails first
    // and reports row 3; row 5 is only examined by the later phase.
    const auto entry = [&](size_t row) {
        const uint8_t* p = files.shx.data() + 100 + 8 * row;
        return (uint64_t(p[0]) << 24 | uint64_t(p[1]) << 16 | uint64_t(p[2]) << 8 | p[3]) * 2;
    };
    files.shp[entry(3) + 3] = 42;
    uint8_t* status = nullptr; cuda(cudaMalloc(&status, rows.size()));
    Request request; request.row_status = status; request.row_status_bytes = rows.size();
    auto r = try_decode(context, files, stream, request);
    std::vector<uint8_t> got(rows.size());
    cuda(cudaMemcpy(got.data(), status, rows.size(), cudaMemcpyDeviceToHost));
    expect(r.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && r.message.find("row 3") != std::string::npos, "corrupt record diagnostic: " + r.message);
    expect(got == std::vector<uint8_t>({0, 0, 0, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_HEADER, 0, 0}), "per-row status bytes");
    // A coordinate-phase failure also reports through row_status.
    files = build(5, rows);
    const double far = 0.5; std::memcpy(&files.shp[entry(5) + 8 + 48 + 16 * 4], &far, 8);
    r = try_decode(context, files, stream, request);
    cuda(cudaMemcpy(got.data(), status, rows.size(), cudaMemcpyDeviceToHost));
    expect(r.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && got[5] == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_UNCLOSED_RING && got[0] == 0, "unclosed ring status");
    cudaFree(status);

    const auto good = build(5, rows);
    auto bad = good; bad.shx[32] = 31; bad.shp[32] = 31;
    expect_rejected(context, bad, stream, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "MultiPatch");
    bad = good; bad.shp[32] = 3;
    expect_rejected(context, bad, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, ".shp/.shx shape types differ");
    bad = good; bad.shp.resize(bad.shp.size() - 4);
    expect_rejected(context, bad, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "truncated .shp");
    bad = good; bad.shx.resize(bad.shx.size() - 8);
    expect_rejected(context, bad, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "truncated .shx");
    bad = good; bad.shx[0] = 1;
    expect_rejected(context, bad, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "file code");
    Request req; req.kind = CUGEO_GEOMETRY_CUDA_POINT;
    expect_rejected(context, good, stream, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "Point layout for polygons", req);
    req.kind = CUGEO_GEOMETRY_CUDA_REGION;
    expect_rejected(context, build(1, {rec(1, {line({{0, 0}})})}), stream, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "region layout for points", req);
    req = Request{}; req.flags = 2;
    expect_rejected(context, good, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "flags", req);
    const std::vector<uint64_t> unordered{2, 1}, outside{0, 6};
    req = Request{}; req.records = &unordered;
    expect_rejected(context, good, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unordered selection", req);
    req.records = &outside;
    expect_rejected(context, good, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "selection outside the index", req);
    req = Request{}; req.row_status_bytes = 3;
    expect_rejected(context, good, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row status without storage", req);
    req = Request{}; req.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID + 1;
    expect_rejected(context, good, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "assurance tag", req);
    for (const auto tag : {CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID}) {
        req = Request{}; req.assurance = tag;
        auto* unchecked = decode(context, good, stream, req);
        expect(info(context, unchecked).identity.assurance == tag, "decode keeps the caller's assurance");
        cugeo_geometry_cuda_geometry_release(unchecked);
    }
    req = Request{}; req.kind = 7;
    expect_rejected(context, good, stream, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "kind", req);
}

using Spans = std::vector<std::vector<uint8_t>>;
Spans spans_of(cugeo_geometry_cuda_geometry* geometry, cudaStream_t stream) {
    cugeo_geometry_cuda_cuda_geometry_desc view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc); cugeo_geometry_cuda_device_lease* lease = nullptr;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, stream, &view, &lease, &d), d);
    Spans out;
    cugeo::geometry::cuda::sdk_test::each_span(view.geometry, [&](const void*& pointer, uint64_t bytes, const char*) {
        out.emplace_back(bytes);
        if (bytes) cuda(cudaMemcpyAsync(out.back().data(), pointer, bytes, cudaMemcpyDeviceToHost, stream));
    });
    cuda(cudaStreamSynchronize(stream)); check(cugeo_geometry_cuda_device_lease_release(lease, &d), d); return out;
}
uint64_t entry(const Files& files, size_t row) {
    const uint8_t* p = files.shx.data() + 100 + 8 * row;
    return (uint64_t(p[0]) << 24 | uint64_t(p[1]) << 16 | uint64_t(p[2]) << 8 | p[3]) * 2;
}
void put_le32(Files& files, uint64_t at, int32_t value) { std::memcpy(&files.shp[at], &value, 4); }
// A decode with its row statuses.
Decoded decode_statuses(cugeo_geometry_cuda_context* context, const Files& files, cudaStream_t stream, Request request,
                        std::vector<uint8_t>& statuses) {
    const uint64_t rows = request.records ? request.records->size() : (files.shx.size() - 100) / 8;
    uint8_t* status = nullptr; cuda(cudaMalloc(&status, rows ? rows : 1));
    cuda(cudaMemset(status, 0xcc, rows ? rows : 1));
    request.row_status = status; request.row_status_bytes = rows;
    auto out = try_decode(context, files, stream, request);
    statuses.assign(rows, 0);
    if (rows) cuda(cudaMemcpy(statuses.data(), status, rows, cudaMemcpyDeviceToHost));
    cudaFree(status);
    return out;
}
// CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED. The oracle of each admitted decode is the
// decode, without the flag, of the same records with each malformed one
// written as a Null record. Each column holds malformed records the scan
// rejects and, where its shape has one, ones only the later phase rejects,
// each the only row of a family or dimension, so a fact that counted them
// would differ.
void admit_rejected(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    struct Case {
        const char* name; int32_t type; std::vector<Record> rows; std::vector<size_t> damaged;
        std::function<void(Files&)> damage; std::vector<uint8_t> statuses; const char* message;
        std::vector<uint64_t> records;
    };
    std::vector<Case> cases;
    {
        // PolygonZ: row 3 (the Polygon of a hole without an exterior) has a
        // wrong record number, row 5 (the only XYZ row and the other Polygon)
        // an unclosed ring.
        auto rows = polygon_rows(15);
        cases.push_back({"PolygonZ", 15, rows, {3, 5}, [](Files& f) {
                             f.shp[entry(f, 3) + 3] = 42;
                             const double far = 0.5; std::memcpy(&f.shp[entry(f, 5) + 8 + 48 + 16 * 4], &far, 8);
                         },
                         {0, 0, 0, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_HEADER, 0, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_UNCLOSED_RING},
                         "invalid Shapefile row 3: record number or content length differs from the .shx", {}});
        cases.push_back({"PolygonZ selection", 15, rows, {3, 5}, cases.back().damage,
                         {0, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_HEADER, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_UNCLOSED_RING},
                         "invalid Shapefile row 1: record number or content length differs from the .shx", {0, 3, 5}});
    }
    // PolyLine: row 0 (the only MultiLineString) has a part index past its
    // points.
    cases.push_back({"PolyLine", 3,
                     {rec(3, {line({{0, 0}, {1, 1}}), line({{2, 2}, {3, 3}})}), rec(3, {line({{0, 0}, {5, 5}})}), null_rec(),
                      rec(3, {line({{1, 0}, {0, 1}})})},
                     {0}, [](Files& f) { put_le32(f, entry(f, 0) + 8 + 48, 7); },
                     {CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_PART_INDEX, 0, 0, 0},
                     "invalid Shapefile row 0: parts[] is not zero-based, strictly increasing and in range", {}});
    // MultiPointZ: row 1 has a negative point count.
    cases.push_back({"MultiPointZ", 18,
                     {rec(18, {line({{0, 0}, {1, 1}})}), rec(18, {line({{2, 2}})}, false), rec(18, {line({{4, 4}})})},
                     {1}, [](Files& f) { put_le32(f, entry(f, 1) + 8 + 36, -1); },
                     {0, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_COUNTS, 0}, "invalid Shapefile row 1: negative or inconsistent part/point counts",
                     {}});
    // PointZ: row 1 (the only XYZ row) has a wrong record number; row 3 is a
    // PolyLine record in a Point file. A Point record keeps any XY.
    cases.push_back({"PointZ", 11,
                     {rec(11, {line({{1, 2}})}), rec(11, {line({{2, 1}})}, false), null_rec(), rec(3, {line({{5, 5}})}),
                      rec(11, {line({{3, 4}})})},
                     {1, 3}, [](Files& f) { f.shp[entry(f, 1) + 3] = 42; },
                     {0, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_HEADER, 0, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_SHAPE_TYPE, 0},
                     "invalid Shapefile row 1: record number or content length differs from the .shx", {}});
    for (const auto& k : cases) {
        const std::string what = std::string("admitted ") + k.name;
        auto files = build(k.type, k.rows);
        k.damage(files);
        auto cleared_rows = k.rows;
        for (auto row : k.damaged) cleared_rows[row] = null_rec();
        const auto cleared = build(k.type, cleared_rows);
        Request request;
        if (!k.records.empty()) request.records = &k.records;
        std::vector<uint8_t> failed_status, admitted_status, oracle_status;
        auto failed = decode_statuses(context, files, stream, request, failed_status);
        expect(failed.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && failed.message == k.message,
               what + ": without the flag: " + std::to_string(failed.status) + " " + failed.message);
        request.flags = CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED;
        auto admitted = decode_statuses(context, files, stream, request, admitted_status);
        expect(admitted.status == CUGEO_GEOMETRY_CUDA_SUCCESS && admitted.message == failed.message,
               what + ": " + std::to_string(admitted.status) + " " + admitted.message);
        expect(admitted_status == k.statuses, what + ": row_status");
        request.flags = 0;
        auto oracle = decode_statuses(context, cleared, stream, request, oracle_status);
        expect(oracle.status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": oracle " + oracle.message);
        const auto a = info(context, admitted.geometry), b = info(context, oracle.geometry);
        expect(a.kind == b.kind && a.family_mask == b.family_mask && a.axes_mask == b.axes_mask && a.rows == b.rows &&
                   a.parts == b.parts && a.rings == b.rings && a.vertices == b.vertices && a.empty_parts == b.empty_parts,
               what + ": info: family " + std::to_string(a.family_mask) + " want " + std::to_string(b.family_mask) +
                   ", axes " + std::to_string(a.axes_mask) + " want " + std::to_string(b.axes_mask));
        expect(spans_of(admitted.geometry, stream) == spans_of(oracle.geometry, stream), what + ": storage spans");
        cugeo_geometry_cuda_geometry_release(admitted.geometry); cugeo_geometry_cuda_geometry_release(oracle.geometry);
    }
    // A file without a malformed record decodes once, with the same work and
    // geometry with or without the flag.
    {
        const auto files = build(15, polygon_rows(15));
        Request plain_request, flagged_request; flagged_request.flags = CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED;
        auto plain = try_decode(context, files, stream, plain_request);
        auto flagged = try_decode(context, files, stream, flagged_request);
        expect(plain.status == CUGEO_GEOMETRY_CUDA_SUCCESS && flagged.status == CUGEO_GEOMETRY_CUDA_SUCCESS && flagged.message.empty(),
               "clean file under the flag: " + flagged.message);
        expect(spans_of(flagged.geometry, stream) == spans_of(plain.geometry, stream), "clean file under the flag: spans");
        expect(flagged.stats.kernel_launches == plain.stats.kernel_launches &&
                   flagged.stats.primitive_calls == plain.stats.primitive_calls &&
                   flagged.stats.d2h_bytes == plain.stats.d2h_bytes && flagged.stats.scalar_reads == plain.stats.scalar_reads &&
                   flagged.stats.scratch_bytes == plain.stats.scratch_bytes,
               "clean file under the flag: same work");
        cugeo_geometry_cuda_geometry_release(plain.geometry); cugeo_geometry_cuda_geometry_release(flagged.geometry);
    }
    // File-level refusals and an invalid selection still fail under the flag.
    {
        auto files = build(5, polygon_rows(5));
        files.shp[entry(files, 3) + 3] = 42;
        Request req; req.flags = CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED; req.kind = CUGEO_GEOMETRY_CUDA_POINT;
        expect_rejected(context, files, stream, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "Point layout for polygons under the flag", req);
        auto patch = files; patch.shx[32] = 31; patch.shp[32] = 31;
        req.kind = CUGEO_GEOMETRY_CUDA_ANY;
        expect_rejected(context, patch, stream, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "MultiPatch under the flag", req);
        const std::vector<uint64_t> outside{0, 6};
        req.records = &outside;
        expect_rejected(context, files, stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "selection outside the index under the flag", req);
    }
    std::cout << "admitted Shapefile rejections PASS\n";
}

// Records 0 and 1 of a file with gap bytes before each record, where record
// 0's content runs on over the gap and all of record 1. The selected spans
// exceed the record area exactly when gap < 8 + record 1's content bytes.
Files overlapping(int32_t type, const Record& outer, const Record& inner, uint32_t gap) {
    auto files = build(type, {outer, inner}, gap);
    const uint64_t a = content(type, outer).size(), b = content(type, inner).size();
    const auto words = uint32_t((a + gap + 8 + b) / 2);
    for (int k = 0; k < 4; ++k) {
        const auto byte = uint8_t(words >> (24 - 8 * k));
        files.shp[100 + gap + 4 + k] = byte;
        files.shx[100 + 4 + k] = byte;
    }
    return files;
}

void overlapping_records(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const auto rows = polygon_rows(5);
    const Record &outer = rows[0], &inner = rows[2];
    const auto fit = uint32_t(8 + content(5, inner).size());
    // At the bound both rows decode, in index order, as the same records
    // stored apart do.
    auto r = try_decode(context, overlapping(5, outer, inner, fit), stream);
    expect(r.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "overlapping records at the record area: " + r.message);
    const auto want = reference(5, {outer, inner}, true);
    const auto a = info(context, r.geometry);
    expect(a.rows == 2 && a.parts == want.parts() && a.rings == want.rings() && a.vertices == want.vertices(),
           "overlapping record extents");
    expect(states(r.geometry, stream) == want.states, "overlapping record states");
    auto* apart = decode(context, build(5, {outer, inner}), stream);
    expect(spans_of(r.geometry, stream) == spans_of(apart, stream), "overlapping records decode as stored apart");
    cugeo_geometry_cuda_geometry_release(apart); cugeo_geometry_cuda_geometry_release(r.geometry);
    // Two bytes over the bound, with or without the flag.
    const auto over = overlapping(5, outer, inner, fit - 2);
    expect_rejected(context, over, stream, CUGEO_GEOMETRY_CUDA_CAPACITY, "overlapping records over the record area");
    Request flagged; flagged.flags = CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED;
    expect_rejected(context, over, stream, CUGEO_GEOMETRY_CUDA_CAPACITY, "overlapping records under the flag", flagged);
    // Only selected rows charge their spans.
    for (const uint64_t pick : {0, 1}) {
        const std::vector<uint64_t> one{pick};
        Request request; request.records = &one;
        auto* selected = decode(context, over, stream, request);
        const auto alone = reference(5, {pick ? inner : outer}, true);
        const auto s = info(context, selected);
        expect(s.rows == 1 && s.rings == alone.rings() && s.vertices == alone.vertices(), "one overlapping record");
        cugeo_geometry_cuda_geometry_release(selected);
    }
    // Point files charge their records too.
    const auto point = rec(1, {line({{1, 2}})}), other = rec(1, {line({{3, 4}})});
    const auto point_fit = uint32_t(8 + content(1, other).size());
    auto* points = decode(context, overlapping(1, point, other, point_fit), stream);
    expect(info(context, points).rows == 2 && states(points, stream) == std::vector<uint8_t>(2, CUGEO_GEOMETRY_CUDA_NONEMPTY),
           "overlapping Point records at the record area");
    cugeo_geometry_cuda_geometry_release(points);
    expect_rejected(context, overlapping(1, point, other, point_fit - 2), stream, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "overlapping Point records over the record area");
    // A selection error is reported before the span refusal.
    const std::vector<uint64_t> repeated{0, 1, 1};
    Request invalid; invalid.records = &repeated;
    std::vector<uint8_t> statuses;
    const auto refused = decode_statuses(context, over, stream, invalid, statuses);
    expect(refused.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "invalid selection over the record area: got " +
                                                       std::to_string(refused.status));
    expect(statuses.size() == 3 && statuses[2] == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_BOUNDS,
           "invalid selection over the record area: row_status");
    invalid.kind = CUGEO_GEOMETRY_CUDA_POINT;
    expect_rejected(context, overlapping(1, point, other, point_fit - 2), stream, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "invalid Point selection over the record area", invalid);
}

// The decode waits for the producer stream: the .shp upload is still queued
// behind a long kernel when the call is made.
__global__ void spin(unsigned long long cycles) {
    const auto start = clock64();
    while (clock64() - start < (long long)cycles) {}
}
void readiness(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const auto rows = polygon_rows(5);
    const auto files = build(5, rows);
    std::vector<uint8_t> zero(files.shp.size(), 0);
    DeviceFile device(zero, stream);
    cuda(cudaStreamSynchronize(stream));
    spin<<<1, 1, 0, stream>>>(20000000ull);
    cuda(cudaMemcpyAsync(device.shp, files.shp.data(), files.shp.size(), cudaMemcpyHostToDevice, stream));
    auto r = try_decode(context, files, stream, Request{}, &device);
    expect(r.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "readiness decode: " + r.message);
    expect(info(context, r.geometry).parts == reference(5, rows, true).parts(), "readiness extents");
    cugeo_geometry_cuda_geometry_release(r.geometry);
}
} // namespace

int main(int argc, char** argv) {
    const bool admit_only = argc > 1 && std::string(argv[1]) == "--admit";
    try {
        cuda(cudaSetDevice(0));
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes = 512ull << 20;
         options.host_output_bytes = 16ull << 20; options.output_rows = 4096;
        options.point_tile = 128; options.work_per_launch = 1024;
        cugeo_geometry_cuda_context* context = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d), d);
        cudaStream_t stream = nullptr; cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (admit_only) admit_rejected(context, stream);
        else {
            // Inside an exterior, inside a hole, inside the island, on a
            // boundary, in the second exterior, and outside everything.
            Layout probe_layout;
            const double xy[][2] = {{1, 1}, {3, 3}, {30, 30}, {0, 5}, {22, 2}, {-50, -50}, {45, 45}, {4, 4}};
            for (const auto& p : xy) {
                probe_layout.coordinates.insert(probe_layout.coordinates.end(), {p[0], p[1], 0, 0});
                probe_layout.states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY); probe_layout.dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            }
            auto* probe = upload(context, probe_layout, CUGEO_GEOMETRY_CUDA_POINT, 1);
            polygons(context, stream, probe, 8);
            lines(context, stream, probe, 8);
            points(context, stream);
            failures(context, stream);
            overlapping_records(context, stream);
            admit_rejected(context, stream);
            readiness(context, stream);
            cugeo_geometry_cuda_geometry_release(probe);
        }
        cuda(cudaStreamDestroy(stream));
        cugeo_geometry_cuda_context_release(context);
        std::cout << "Shapefile decode PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
