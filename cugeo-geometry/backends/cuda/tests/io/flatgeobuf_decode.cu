// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Public FlatGeobuf decode: Point and region layouts through the C ABI, the
// MultiPolygon-with-holes regression observed through an exact predicate,
// CUGEO_GEOMETRY_CUDA_ANY discovery, CRS binding, row statuses, typed rejections and
// CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED and the MultiPolygon decode budget (alone with
// --admit).
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "flatgeobuf_fixture.hpp"
#include "../sdk/geometry_spans.hpp"
#include <cmath>
#include <functional>
#include <iostream>

using namespace fgb_fixture;
namespace {
void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& d) {
    if (status) throw std::runtime_error(std::string("status ") + std::to_string(status) + ": " + d.message);
}
cugeo_geometry_cuda_geometry_identity identity(uint64_t version, int32_t srid = 0) {
    cugeo_geometry_cuda_geometry_identity out{};
    out.hi = out.assurance_hi = version; out.lo = out.assurance_lo = version + 7;
    out.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID; out.srid = srid; return out;
}
// Uploaded on the decode's producer stream: a pageable cudaMemcpy may return
// before its DMA lands, and the legacy stream does not order a non-blocking one.
struct DeviceBuffer {
    uint8_t* data = nullptr; uint64_t* offsets = nullptr; uint64_t bytes = 0, rows = 0;
    DeviceBuffer(const Buffer& b, cudaStream_t stream) : bytes(b.data.size()), rows(b.offsets.size()) {
        if (bytes) { cuda(cudaMalloc(&data, bytes)); cuda(cudaMemcpyAsync(data, b.data.data(), bytes, cudaMemcpyHostToDevice, stream)); }
        if (rows) {
            cuda(cudaMalloc(&offsets, rows * 8));
            cuda(cudaMemcpyAsync(offsets, b.offsets.data(), rows * 8, cudaMemcpyHostToDevice, stream));
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data) cudaFree(data); if (offsets) cudaFree(offsets); }
};
struct Decoded { cugeo_geometry_cuda_status status; cugeo_geometry_cuda_geometry* geometry; std::string message; cugeo_geometry_cuda_stats stats; };
cugeo_geometry_cuda_cuda_flatgeobuf_desc descriptor(cugeo_geometry_cuda_context* context, const DeviceBuffer& b, unsigned header, unsigned dimension,
                                      uint32_t kind, uint64_t version, cudaStream_t stream) {
    cugeo_geometry_cuda_cuda_flatgeobuf_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_flatgeobuf_desc);
    desc.kind = kind; desc.features = b.data; desc.features_bytes = b.bytes; desc.feature_offsets = b.offsets;
    desc.rows = b.rows; desc.geometry_type = header; desc.dimension = dimension; desc.identity = identity(version);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context, &desc.cuda_context, &desc.device_ordinal, &d), d);
    desc.producer_stream = stream;
    return desc;
}
Decoded decode(cugeo_geometry_cuda_context* context, const cugeo_geometry_cuda_cuda_flatgeobuf_desc& desc) {
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    Decoded out{};
    out.status = cugeo_geometry_cuda_geometry_decode_flatgeobuf_device(context, &desc, &out.geometry, &stats, &d);
    out.message = d.message;
    out.stats = stats;
    expect((out.status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out.geometry != nullptr), "decode output/status agreement");
    if (!out.status) expect(stats.h2d_bytes == 0, "FlatGeobuf decode copied through the host");
    return out;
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
std::vector<uint8_t> intersects(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, uint64_t point_rows, cugeo_geometry_cuda_geometry* regions,
                                uint64_t region_rows) {
    std::vector<uint64_t> p, r;
    for (uint64_t i = 0; i < point_rows; ++i) for (uint64_t j = 0; j < region_rows; ++j) { p.push_back(i); r.push_back(j); }
    cugeo_geometry_cuda_pairing_request request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS; request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION; request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
    request.pair_count = p.size(); request.point_indices = p.data(); request.region_indices = r.data();
    request.point_indices_bytes = p.size() * 8; request.region_indices_bytes = r.size() * 8;
    cugeo_geometry_cuda_result* result = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_evaluate_pairing(context, points, regions, &request, &result, nullptr, &d), d);
    std::vector<uint8_t> values(p.size()), validity(p.size());
    check(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), p.size(), &d), d);
    cugeo_geometry_cuda_result_release(result);
    for (size_t i = 0; i < values.size(); ++i) values[i] = uint8_t(validity[i] ? values[i] : 2);
    return values;
}

// MultiPolygons whose parts have holes, probed by Points inside the holes:
// one-ring-per-part offsets turn every hole into a separate part, so hole
// Points match. They must not.
void holes(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    Buffer regions_buffer;
    {
        Feature a; a.g.parts = {polygon(0, 0, 10, 2, CUGEO_GEOMETRY_CUDA_XY), polygon(20, 0, 10, 1, CUGEO_GEOMETRY_CUDA_XY)};
        Feature null_row; null_row.geometry = false;
        Feature b; b.g.parts = {polygon(40, 0, 10, 0, CUGEO_GEOMETRY_CUDA_XY)};
        regions_buffer.add(a, 1); regions_buffer.add(null_row, 3); regions_buffer.add(b, 2);
    }
    Buffer points_buffer;
    // Inside part 1, in hole 1 of part 1 (square at 1..1.5), in hole 2 (3..3.5),
    // inside part 2, in its hole (21..21.5), inside feature b, outside all.
    for (auto xy : std::vector<std::pair<double, double>>{{5, 5}, {1.25, 1.25}, {3.25, 1.25}, {25, 5}, {21.25, 1.25}, {45, 5}, {15, 5}}) {
        Feature f; f.g = point(xy.first, xy.second, CUGEO_GEOMETRY_CUDA_XY); points_buffer.add(f, 3);
    }
    DeviceBuffer regions_device(regions_buffer, stream), points_device(points_buffer, stream);
    const auto r = decode(context, descriptor(context, regions_device, 6, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_REGION, 10, stream));
    check(r.status, cugeo_geometry_cuda_diagnostic{});
    const auto p = decode(context, descriptor(context, points_device, 1, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_ANY, 11, stream));
    check(p.status, cugeo_geometry_cuda_diagnostic{});
    const auto ri = info(context, r.geometry);
    expect(ri.kind == CUGEO_GEOMETRY_CUDA_REGION && ri.rows == 3 && ri.parts == 3 && ri.rings == 6 && ri.vertices == 30, "hole regions info");
    expect(ri.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON && ri.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY, "hole regions family/axes");
    expect(states(r.geometry, stream) == std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY}), "hole region states");
    expect(info(context, p.geometry).kind == CUGEO_GEOMETRY_CUDA_POINT, "points layout");
    const auto got = intersects(context, p.geometry, 7, r.geometry, 3);
    // Rows: points; columns: region rows (NULL region -> NULL result).
    const std::vector<uint8_t> want = {1, 2, 0,  0, 2, 0,  0, 2, 0,  1, 2, 0,  0, 2, 0,  0, 2, 1,  0, 2, 0};
    expect(got == want, "Intersects against MultiPolygon holes");
    cugeo_geometry_cuda_geometry_release(r.geometry); cugeo_geometry_cuda_geometry_release(p.geometry);
}

void layouts(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    // Z/M retained, and MultiLineString is decode-only (inspectable).
    Buffer lines;
    { Feature f; f.g = line(0, 0, 4, CUGEO_GEOMETRY_CUDA_XYZM); f.g.ends = {2, 4}; lines.add(f, 1); }
    { Feature f; f.g = line(1, 1, 3, CUGEO_GEOMETRY_CUDA_XYZM); lines.add(f, 0); }
    DeviceBuffer device(lines, stream);
    const auto d = decode(context, descriptor(context, device, 5, CUGEO_GEOMETRY_CUDA_XYZM, CUGEO_GEOMETRY_CUDA_ANY, 20, stream));
    check(d.status, cugeo_geometry_cuda_diagnostic{});
    const auto i = info(context, d.geometry);
    expect(i.kind == CUGEO_GEOMETRY_CUDA_REGION && i.parts == 3 && i.rings == 3 && i.vertices == 7, "MultiLineString counts");
    expect(i.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING && i.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM, "MultiLineString family/axes");
    cugeo_geometry_cuda_geometry_release(d.geometry);

    // NULL rows are XY and add no family, as for WKB: a Z file with a NULL row
    // reports XYZ and XY; an all-NULL file reports XY and its header family.
    Buffer with_null;
    { Feature f; f.g = line(0, 0, 3, CUGEO_GEOMETRY_CUDA_XYZ); with_null.add(f); }
    { Feature f; f.geometry = false; with_null.add(f, 2); }
    DeviceBuffer with_null_device(with_null, stream);
    const auto wn = decode(context, descriptor(context, with_null_device, 2, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_ANY, 23, stream));
    check(wn.status, cugeo_geometry_cuda_diagnostic{});
    const auto wi = info(context, wn.geometry);
    expect(wi.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING && wi.axes_mask == (CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ | CUGEO_GEOMETRY_CUDA_AXES_MASK_XY),
           "NULL row axes/family");
    cugeo_geometry_cuda_geometry_release(wn.geometry);
    Buffer all_null;
    for (int k = 0; k < 2; ++k) { Feature f; f.geometry = false; all_null.add(f); }
    DeviceBuffer all_null_device(all_null, stream);
    const auto an = decode(context, descriptor(context, all_null_device, 6, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_ANY, 24, stream));
    check(an.status, cugeo_geometry_cuda_diagnostic{});
    const auto ai = info(context, an.geometry);
    expect(ai.kind == CUGEO_GEOMETRY_CUDA_REGION && ai.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON && ai.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
           "all-NULL axes/family");
    cugeo_geometry_cuda_geometry_release(an.geometry);

    // Unknown header: CUGEO_GEOMETRY_CUDA_ANY discovers regions, Points among them included.
    Buffer mixed;
    { Feature f; f.g = line(0, 0, 3, CUGEO_GEOMETRY_CUDA_XY, 2); mixed.add(f); }
    { Feature f; f.g = polygon(0, 0, 5, 1, CUGEO_GEOMETRY_CUDA_XY, 3); mixed.add(f); }
    DeviceBuffer mixed_device(mixed, stream);
    const auto m = decode(context, descriptor(context, mixed_device, 0, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_ANY, 21, stream));
    check(m.status, cugeo_geometry_cuda_diagnostic{});
    expect(info(context, m.geometry).family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON), "Unknown header mask");
    cugeo_geometry_cuda_geometry_release(m.geometry);
    { Feature f; f.g = point(1, 1, CUGEO_GEOMETRY_CUDA_XY, 1); mixed.add(f); }
    DeviceBuffer mixed_point(mixed, stream);
    // A Point among regions: the region layout, the Point row one part of
    // one single-vertex sequence (its layout against WKB is the decode-layout
    // test's parity).
    const auto mp = decode(context, descriptor(context, mixed_point, 0, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_ANY, 22, stream));
    check(mp.status, cugeo_geometry_cuda_diagnostic{});
    const auto mi = info(context, mp.geometry);
    expect(mi.kind == CUGEO_GEOMETRY_CUDA_REGION &&
               mi.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON) &&
               mi.parts == 3 && mi.rings == 4,
           "Point+region mix region layout");
    expect(states(mp.geometry, stream) == std::vector<uint8_t>(3, CUGEO_GEOMETRY_CUDA_NONEMPTY), "Point+region mix states");
    cugeo_geometry_cuda_geometry_release(mp.geometry);

    // Zero rows.
    Buffer none;
    DeviceBuffer none_device(none, stream);
    const auto z = decode(context, descriptor(context, none_device, 3, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_REGION, 23, stream));
    check(z.status, cugeo_geometry_cuda_diagnostic{});
    expect(info(context, z.geometry).rows == 0, "zero rows");
    cugeo_geometry_cuda_geometry_release(z.geometry);
}

void crs(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    Buffer b; { Feature f; f.g = point(1, 2, CUGEO_GEOMETRY_CUDA_XY); b.add(f); }
    DeviceBuffer device(b, stream);
    auto desc = descriptor(context, device, 1, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_POINT, 30, stream);
    desc.source_srid = 4326; desc.identity.srid = 4326;
    auto ok = decode(context, desc);
    check(ok.status, cugeo_geometry_cuda_diagnostic{});
    expect(info(context, ok.geometry).identity.srid == 4326, "CRS bound");
    cugeo_geometry_cuda_geometry_release(ok.geometry);
    {
        auto unknown = desc;
        unknown.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID + 1;
        expect(decode(context, unknown).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown assurance tag");
        auto stale = desc;
        stale.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        stale.identity.assurance_lo = stale.identity.lo ^ 1;
        expect(decode(context, stale).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "VALID of another version");
    }
    for (const auto tag : {CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID}) {
        auto unchecked = desc;
        unchecked.identity.assurance = tag;
        const auto r = decode(context, unchecked);
        check(r.status, cugeo_geometry_cuda_diagnostic{});
        expect(info(context, r.geometry).identity.assurance == tag, "unchecked decode keeps its tag");
        cugeo_geometry_cuda_geometry_release(r.geometry);
    }
    desc.identity.srid = 0;
    const auto bad = decode(context, desc);
    expect(bad.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && bad.message.find("4326") != std::string::npos, "CRS mismatch: " + bad.message);
    desc.source_srid = 0; desc.identity.srid = 3857;
    auto inherited = decode(context, desc);
    check(inherited.status, cugeo_geometry_cuda_diagnostic{});
    expect(info(context, inherited.geometry).identity.srid == 3857, "CRS inherited");
    cugeo_geometry_cuda_geometry_release(inherited.geometry);
}

void rejections(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    Buffer b;
    for (int i = 0; i < 5; ++i) { Feature f; f.g = line(i, i, 3, CUGEO_GEOMETRY_CUDA_XY); b.add(f, unsigned(i)); }
    // Row 3: its xy vector claims 2^31-1 doubles.
    std::memcpy(b.data.data() + b.offsets[3] + b.written[3].xy_length, "\xff\xff\xff\x7f", 4);
    DeviceBuffer device(b, stream);
    uint8_t* status = nullptr; cuda(cudaMalloc(&status, 5));
    auto desc = descriptor(context, device, 2, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_REGION, 40, stream);
    desc.row_status = status; desc.row_status_bytes = 5;
    const auto bad = decode(context, desc);
    expect(bad.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && bad.message.find("invalid FlatGeobuf row 3") != std::string::npos,
           "corrupt row named: " + bad.message);
    std::vector<uint8_t> host(5);
    cuda(cudaMemcpy(host.data(), status, 5, cudaMemcpyDeviceToHost));
    expect(host == std::vector<uint8_t>({1, 1, 1, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, 1}), "row statuses of a failed decode");
    auto expect_status = [&](cugeo_geometry_cuda_cuda_flatgeobuf_desc d, cugeo_geometry_cuda_status want, const char* what) {
        const auto r = decode(context, d);
        if (r.status != want) throw std::runtime_error(std::string(what) + ": got " + std::to_string(r.status) + " " + r.message);
    };
    auto base = descriptor(context, device, 2, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_REGION, 41, stream);
    { auto d = base; d.row_status = status; d.row_status_bytes = 4; expect_status(d, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row status extent"); }
    { auto d = base; d.flags = 2; expect_status(d, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "flags"); }
    { auto d = base; d.reserved[2] = 1; expect_status(d, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved"); }
    { auto d = base; d.reserved0 = 1; expect_status(d, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved0"); }
    { auto d = base; d.geometry_type = 7; expect_status(d, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "GeometryCollection header"); }
    { auto d = base; d.dimension = 4; expect_status(d, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "dimension"); }
    { auto d = base; d.kind = CUGEO_GEOMETRY_CUDA_POINT; expect_status(d, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "kind outside the header family"); }
    { auto d = base; d.kind = 9; expect_status(d, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "kind"); }
    { auto d = base; d.feature_offsets = nullptr; expect_status(d, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing offsets"); }
    cuda(cudaFree(status));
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
// One feature of an admit case: its geometry, or none, and whether it is
// malformed (written without a geometry in the oracle). corrupt overwrites
// the feature's xy vector length after it is written.
struct Row { bool geometry = true; Geom g; bool malformed = false; bool corrupt = false; };
Buffer features(const std::vector<Row>& rows, bool oracle) {
    Buffer b;
    for (size_t i = 0; i < rows.size(); ++i) {
        Feature f; f.geometry = rows[i].geometry && !(oracle && rows[i].malformed); f.g = rows[i].g;
        b.add(f, unsigned(i % 3));
        if (rows[i].corrupt && !oracle)
            std::memcpy(b.data.data() + b.offsets[i] + b.written[i].xy_length, "\xff\xff\xff\x7f", 4);
    }
    return b;
}
// A decode with its row statuses.
Decoded decode_statuses(cugeo_geometry_cuda_context* context, const Buffer& b, unsigned header, unsigned dimension, uint32_t kind,
                        uint32_t flags, cudaStream_t stream, std::vector<uint8_t>& statuses) {
    static uint64_t version = 5000;
    DeviceBuffer device(b, stream);
    auto desc = descriptor(context, device, header, dimension, kind, version += 10, stream);
    desc.flags = flags;
    const uint64_t rows = b.offsets.size();
    uint8_t* status = nullptr; cuda(cudaMalloc(&status, rows ? rows : 1));
    cuda(cudaMemsetAsync(status, 0xcc, rows ? rows : 1, stream));
    desc.row_status = status; desc.row_status_bytes = rows;
    auto out = decode(context, desc);
    statuses.assign(rows, 0);
    if (rows) cuda(cudaMemcpy(statuses.data(), status, rows, cudaMemcpyDeviceToHost));
    cuda(cudaFree(status));
    return out;
}
// CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED. The oracle of each admitted decode is the decode,
// without the flag, of the same features with each malformed one written
// without a geometry. The malformed features include ones the structural scan
// rejects and ones only the vertex pass rejects (a non-finite ordinate of a
// MultiLineString, or of a Point among region rows), each the only row of its
// family, so a fact that counted them would differ.
void admit_rejected(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    auto unclosed = [](Geom g) { g.xy[g.xy.size() - 2] += 1; return g; };
    auto nan_x = [](Geom g, size_t vertex) { g.xy[2 * vertex] = NAN; return g; };
    auto nan_xy = [](Geom g) { g.xy[0] = g.xy[1] = NAN; return g; };
    Geom multiline = line(0, 0, 4, CUGEO_GEOMETRY_CUDA_XYZ, 5); multiline.ends = {2, 4};
    struct Case {
        const char* name; unsigned header, dimension; uint32_t kind; std::vector<Row> rows;
        std::vector<uint8_t> statuses; const char* message;
    };
    const std::vector<Case> cases{
        {"Unknown header, XYZ", 0, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_ANY,
         {{true, line(0, 0, 3, CUGEO_GEOMETRY_CUDA_XYZ, 2)},
          {true, nan_x(point(1, 1, CUGEO_GEOMETRY_CUDA_XYZ, 1), 0), true},
          {true, unclosed(polygon(0, 0, 5, 0, CUGEO_GEOMETRY_CUDA_XYZ, 3)), true},
          {true, nan_x(multiline, 1), true},
          {false, Geom{}},
          {true, line(2, 2, 2, CUGEO_GEOMETRY_CUDA_XYZ, 2)},
          {true, line(3, 3, 2, CUGEO_GEOMETRY_CUDA_XYZ, 2), true, true},
          {true, line(4, 4, 2, CUGEO_GEOMETRY_CUDA_XYZ), true}},
         {CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED, CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE, CUGEO_GEOMETRY_CUDA_FGB_ROW_RING_NOT_CLOSED, CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE,
          CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL, CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED, CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER, CUGEO_GEOMETRY_CUDA_FGB_ROW_GEOMETRY_TYPE},
         "invalid FlatGeobuf row 2: ring is not XY-closed"},
        // A Point-layout row keeps a NaN or infinite X or Y; NaN X and Y beside
        // a Z that is not NaN is no Point.
        {"Point header", 1, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_POINT,
         {{true, point(1, 1, CUGEO_GEOMETRY_CUDA_XYZ, 1)}, {true, nan_xy(point(2, 2, CUGEO_GEOMETRY_CUDA_XYZ, 1)), true}, {false, Geom{}},
          {true, point(3, 3, CUGEO_GEOMETRY_CUDA_XYZ, 1)}},
         {CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED, CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE, CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL, CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED},
         "invalid FlatGeobuf row 1: non-finite X or Y"},
        {"MultiLineString header, vertex pass only", 5, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_REGION,
         {{true, nan_x(multiline, 3), true}, {true, multiline}},
         {CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE, CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED}, "invalid FlatGeobuf row 0: non-finite X or Y"}};
    for (const auto& k : cases) {
        const std::string what = std::string("admitted ") + k.name;
        const auto source = features(k.rows, false), cleared = features(k.rows, true);
        std::vector<uint8_t> failed_status, admitted_status, oracle_status;
        auto failed = decode_statuses(context, source, k.header, k.dimension, k.kind, 0, stream, failed_status);
        expect(failed.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && failed.message == k.message,
               what + ": without the flag: " + std::to_string(failed.status) + " " + failed.message);
        auto admitted = decode_statuses(context, source, k.header, k.dimension, k.kind, CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED, stream,
                                        admitted_status);
        expect(admitted.status == CUGEO_GEOMETRY_CUDA_SUCCESS && admitted.message == failed.message,
               what + ": " + std::to_string(admitted.status) + " " + admitted.message);
        expect(admitted_status == k.statuses, what + ": row_status");
        auto oracle = decode_statuses(context, cleared, k.header, k.dimension, k.kind, 0, stream, oracle_status);
        expect(oracle.status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": oracle " + oracle.message);
        const auto a = info(context, admitted.geometry), b = info(context, oracle.geometry);
        expect(a.kind == b.kind && a.family_mask == b.family_mask && a.axes_mask == b.axes_mask && a.rows == b.rows &&
                   a.parts == b.parts && a.rings == b.rings && a.vertices == b.vertices && a.empty_parts == b.empty_parts,
               what + ": info: family " + std::to_string(a.family_mask) + " want " + std::to_string(b.family_mask) +
                   ", axes " + std::to_string(a.axes_mask) + " want " + std::to_string(b.axes_mask));
        expect(spans_of(admitted.geometry, stream) == spans_of(oracle.geometry, stream), what + ": storage spans");
        cugeo_geometry_cuda_geometry_release(admitted.geometry); cugeo_geometry_cuda_geometry_release(oracle.geometry);
    }
    // Unsupported features still fail, with what the features with the
    // malformed ones written without a geometry fail with.
    struct Failing {
        const char* name; uint32_t kind; std::vector<Row> rows; const char* message;
    };
    const std::vector<Failing> failing{
        {"family not requested", CUGEO_GEOMETRY_CUDA_POINT,
         {{true, point(1, 1, CUGEO_GEOMETRY_CUDA_XY, 1), true, true}, {true, point(2, 2, CUGEO_GEOMETRY_CUDA_XY, 1)}, {true, line(0, 0, 2, CUGEO_GEOMETRY_CUDA_XY, 2)}},
         "invalid FlatGeobuf row 2: geometry family is outside the requested kind"},
        {"GeometryCollection", CUGEO_GEOMETRY_CUDA_ANY,
         {{true, unclosed(polygon(0, 0, 5, 0, CUGEO_GEOMETRY_CUDA_XY, 3)), true}, {true, line(0, 0, 2, CUGEO_GEOMETRY_CUDA_XY, 2)},
          {true, line(0, 0, 2, CUGEO_GEOMETRY_CUDA_XY, 7)}},
         "invalid FlatGeobuf row 2: unsupported geometry type (GeometryCollection, curve or surface)"}};
    for (const auto& k : failing) {
        const std::string what = std::string("admitted with ") + k.name;
        const auto source = features(k.rows, false), cleared = features(k.rows, true);
        std::vector<uint8_t> failed_status, admitted_status, oracle_status;
        auto failed = decode_statuses(context, source, 0, CUGEO_GEOMETRY_CUDA_XY, k.kind, 0, stream, failed_status);
        expect(failed.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, what + ": without the flag row 0 fails first: " + failed.message);
        auto admitted = decode_statuses(context, source, 0, CUGEO_GEOMETRY_CUDA_XY, k.kind, CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED, stream,
                                        admitted_status);
        auto oracle = decode_statuses(context, cleared, 0, CUGEO_GEOMETRY_CUDA_XY, k.kind, 0, stream, oracle_status);
        expect(admitted.status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && admitted.message == k.message &&
                   oracle.status == admitted.status && oracle.message == admitted.message,
               what + ": " + std::to_string(admitted.status) + " " + admitted.message + ", want " + oracle.message);
        expect(admitted_status == failed_status, what + ": row_status names every row's own failure");
    }
    // Features without a malformed one decode once, with the same work and
    // geometry with or without the flag.
    {
        const std::vector<Row> rows{{true, line(0, 0, 3, CUGEO_GEOMETRY_CUDA_XYZ, 2)}, {false, Geom{}}, {true, multiline}};
        const auto b = features(rows, false);
        std::vector<uint8_t> plain_status, flagged_status;
        auto plain = decode_statuses(context, b, 0, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_ANY, 0, stream, plain_status);
        auto flagged = decode_statuses(context, b, 0, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED, stream, flagged_status);
        expect(plain.status == CUGEO_GEOMETRY_CUDA_SUCCESS && flagged.status == CUGEO_GEOMETRY_CUDA_SUCCESS && flagged.message.empty(),
               "clean features under the flag: " + flagged.message);
        expect(flagged_status == plain_status && spans_of(flagged.geometry, stream) == spans_of(plain.geometry, stream),
               "clean features under the flag: statuses and spans");
        expect(flagged.stats.kernel_launches == plain.stats.kernel_launches &&
                   flagged.stats.primitive_calls == plain.stats.primitive_calls &&
                   flagged.stats.d2h_bytes == plain.stats.d2h_bytes && flagged.stats.scalar_reads == plain.stats.scalar_reads &&
                   flagged.stats.scratch_bytes == plain.stats.scratch_bytes,
               "clean features under the flag: same work");
        cugeo_geometry_cuda_geometry_release(plain.geometry); cugeo_geometry_cuda_geometry_release(flagged.geometry);
    }
    std::cout << "admitted FlatGeobuf rejections PASS\n";
}
// The decode budget (file_decode.h): a MultiPolygon whose parts[] slots all
// reference one Polygon table of many rings is charged each slot before its
// rings are read and fails with CUGEO_GEOMETRY_CUDA_CAPACITY, its row status CAPACITY,
// with and without CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED; under the flag a malformed row
// before it still reads as a NULL row and keeps its own status. Decoded in
// full, the shared feature holds 4096 parts of 256 rings.
void decode_budget(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    Geom rings;
    {
        Coords c;
        for (unsigned k = 0; k < 256; ++k) { square(c, 2.0 * k, 0, 1); rings.ends.push_back(uint32_t(c.xy.size() / 2)); }
        apply(rings, c, CUGEO_GEOMETRY_CUDA_XY);
    }
    Geom shared; shared.type = 6; shared.parts = {rings}; shared.slots.assign(4096, 0);
    Geom apart; apart.type = 6; apart.parts = {polygon(0, 0, 10, 1, CUGEO_GEOMETRY_CUDA_XY)};
    Geom unclosed = apart; unclosed.parts[0].xy[0] += 1;
    const char* message = "invalid FlatGeobuf row 2: MultiPolygon parts exceed the feature's decode budget";
    struct Case { const char* name; uint32_t flags; std::vector<Row> rows; std::vector<uint8_t> statuses; };
    const std::vector<Case> cases{
        {"strict", 0, {{true, apart}, {false, Geom{}}, {true, shared}, {true, apart}},
         {CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED, CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL, CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY, CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED}},
        {"admitted", CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED, {{true, unclosed, true}, {true, apart}, {true, shared}, {true, apart}},
         {CUGEO_GEOMETRY_CUDA_FGB_ROW_RING_NOT_CLOSED, CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED, CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY, CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED}}};
    std::string failures;
    for (const auto& k : cases) {
        const std::string what = std::string("decode budget ") + k.name;
        std::vector<uint8_t> statuses;
        const auto r = decode_statuses(context, features(k.rows, false), 6, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_REGION, k.flags, stream, statuses);
        if (r.geometry) cugeo_geometry_cuda_geometry_release(r.geometry);
        if (r.status != CUGEO_GEOMETRY_CUDA_CAPACITY || r.message != message)
            failures += "; " + what + ": " + std::to_string(r.status) + " " + r.message;
        if (statuses != k.statuses) failures += "; " + what + ": row_status";
    }
    expect(failures.empty(), "decode budget" + failures);
    std::cout << "FlatGeobuf decode budget PASS\n";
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
        if (admit_only) { admit_rejected(context, stream); decode_budget(context, stream); }
        else {
            holes(context, stream);
            layouts(context, stream);
            crs(context, stream);
            rejections(context, stream);
            admit_rejected(context, stream);
            decode_budget(context, stream);
        }
        cuda(cudaStreamDestroy(stream));
        cugeo_geometry_cuda_context_release(context);
        std::cout << "FlatGeobuf decode PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
