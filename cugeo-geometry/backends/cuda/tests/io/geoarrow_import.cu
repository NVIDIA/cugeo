// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geoarrow_fixture.hpp"
#include "../sdk/empty_members_fixture.hpp"
#include "../sdk/row_ordinal_index.hpp"
#include "empty_members_wkb_fixture.hpp"
#include <algorithm>
#include <iostream>

using namespace geoarrow_fixture;
namespace {
void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& d) {
    if (status) throw std::runtime_error(std::string("status ") + std::to_string(status) + ": " + d.message);
}
cugeo_geometry_cuda_geometry_identity identity(uint64_t version, int32_t srid = 0) {
    cugeo_geometry_cuda_geometry_identity out{};
    out.hi = out.assurance_hi = version; out.lo = out.assurance_lo = version + 7;
    out.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID; out.srid = srid; return out;
}
struct Imported { cugeo_geometry_cuda_status status; cugeo_geometry_cuda_geometry* geometry; std::string message; cugeo_geometry_cuda_stats stats; };
Imported try_import(cugeo_geometry_cuda_context* context, const ArrowSchema* schema, const ArrowDeviceArray* array, uint32_t kind,
                    uint64_t version, uint32_t flags = 0, int32_t srid = 0) {
    cugeo_geometry_cuda_cuda_geoarrow_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
    desc.kind = kind; desc.flags = flags; desc.schema = schema; desc.array = array; desc.identity = identity(version, srid);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    Imported out{}; out.stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    out.status = cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &out.geometry, &out.stats, &d);
    out.message = d.message;
    expect((out.status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out.geometry != nullptr), "import output/status agreement");
    return out;
}
cugeo_geometry_cuda_geometry* import(cugeo_geometry_cuda_context* context, const Column& col, uint32_t kind, uint64_t version) {
    auto r = try_import(context, col.schema, &col.device_array, kind, version);
    if (r.status) throw std::runtime_error("import failed: " + r.message);
    expect(r.stats.h2d_bytes == 0, "GeoArrow import copied through the host");
    return r.geometry;
}
void expect_rejected(cugeo_geometry_cuda_context* context, const ArrowSchema* schema, const ArrowDeviceArray* array, uint32_t kind,
                     cugeo_geometry_cuda_status status, const char* what, uint32_t flags = 0) {
    const auto r = try_import(context, schema, array, kind, 90, flags);
    if (r.status != status)
        throw std::runtime_error(std::string("rejection ") + what + ": got " + std::to_string(r.status) + " " + r.message);
}
cugeo_geometry_cuda_geometry_info info(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g) {
    cugeo_geometry_cuda_geometry_info out = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context, g, &out, &d), d); return out;
}
// The EMPTY members of the valid Multi rows: a MultiPoint member with NaN XY,
// a MultiLineString member with no coordinate, a MultiPolygon member with no
// ring. Every importer keeps each as a ringless part (geometry_import.h).
uint64_t empty_members(const std::vector<Row>& rows, uint32_t family) {
    uint64_t count = 0;
    for (const auto& r : rows) {
        if (!r.valid || r.v.empty()) continue;
        if (family == 4 && !r.v[0].empty())
            for (const auto& c : r.v[0][0]) count += std::isnan(c[0]) && std::isnan(c[1]);
        if (family == 5) for (const auto& s : r.v[0]) count += s.empty();
        if (family == 6) for (const auto& member : r.v) count += member.empty();
    }
    return count;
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
cugeo_geometry_cuda_geometry* upload(cugeo_geometry_cuda_context* context, const Normalized& n, uint32_t kind, uint64_t version) {
    cugeo_geometry_cuda_geometry_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
    const uint64_t rows = n.states.size();
    desc.kind = kind; desc.rows = rows; desc.vertices = n.coordinates.size() / 4; desc.coordinate_stride_bytes = 32;
    desc.coordinates = n.coordinates.empty() ? nullptr : n.coordinates.data(); desc.coordinates_bytes = n.coordinates.size() * 8;
    desc.states = rows ? n.states.data() : nullptr; desc.states_bytes = rows;
    desc.dimensions = rows ? n.dimensions.data() : nullptr; desc.dimensions_bytes = rows;
    if (kind == CUGEO_GEOMETRY_CUDA_REGION) {
        desc.parts = n.part_rings.size() - 1; desc.rings = n.ring_coordinates.size() - 1;
        desc.families = rows ? n.families.data() : nullptr; desc.families_bytes = rows;
        desc.row_parts = n.row_parts.data(); desc.row_parts_bytes = n.row_parts.size() * 8;
        desc.part_rings = n.part_rings.data(); desc.part_rings_bytes = n.part_rings.size() * 8;
        desc.ring_coordinates = n.ring_coordinates.data(); desc.ring_coordinates_bytes = n.ring_coordinates.size() * 8;
    }
    desc.identity = identity(version);
    cugeo_geometry_cuda_geometry* out = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_upload(context, &desc, &out, &d), d); return out;
}
cugeo_geometry_cuda_geometry* decode_wkb(cugeo_geometry_cuda_context* context, const Column& col, uint32_t kind, uint64_t version, cudaStream_t stream) {
    const auto& a = col.device_array.array;
    cugeo_geometry_cuda_cuda_wkb_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    const bool large = std::string(col.schema->format) == "Z"; const uint64_t width = large ? 8 : 4;
    desc.kind = kind; desc.flags = large ? CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 : 0; desc.rows = uint64_t(a.length);
    int64_t last = 0;
    col.wait_host();
    const auto* offsets = static_cast<const uint8_t*>(a.buffers[1]) + uint64_t(a.offset) * width;
    cuda(cudaMemcpy(&last, offsets + uint64_t(a.length) * width, width, cudaMemcpyDeviceToHost));
    desc.payload = static_cast<const uint8_t*>(a.buffers[2]); desc.payload_bytes = uint64_t(last);
    desc.offsets = reinterpret_cast<const int32_t*>(offsets); desc.offsets_bytes = (uint64_t(a.length) + 1) * width;
    desc.validity = static_cast<const uint8_t*>(a.buffers[0]); desc.validity_bit_offset = uint64_t(a.offset);
    desc.validity_bytes = (uint64_t(a.offset) + uint64_t(a.length) + 7) / 8; desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    desc.identity = identity(version);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context, &desc.cuda_context, &desc.device_ordinal, &d), d);
    desc.producer_stream = stream;
    cugeo_geometry_cuda_geometry* out = nullptr;
    check(cugeo_geometry_cuda_geometry_decode_wkb_device(context, &desc, &out, nullptr, &d), d); return out;
}

// Probe Points (also imported through GeoArrow) and Intersects/CoveredBy/Within
// results for every probe x region row.
struct Probe { cugeo_geometry_cuda_geometry* points; uint64_t count; };
std::vector<uint8_t> pairing(cugeo_geometry_cuda_context* context, const Probe& probe, cugeo_geometry_cuda_geometry* regions, uint64_t region_rows, uint32_t operation) {
    std::vector<uint64_t> p, r;
    for (uint64_t i = 0; i < probe.count; ++i) for (uint64_t j = 0; j < region_rows; ++j) { p.push_back(i); r.push_back(j); }
    cugeo_geometry_cuda_pairing_request request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
    request.operation = operation; request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION; request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
    request.pair_count = p.size(); request.point_indices = p.data(); request.region_indices = r.data();
    request.point_indices_bytes = p.size() * 8; request.region_indices_bytes = r.size() * 8;
    cugeo_geometry_cuda_result* result = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_evaluate_pairing(context, probe.points, regions, &request, &result, nullptr, &d), d);
    std::vector<uint8_t> values(p.size()), validity(p.size());
    check(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), p.size(), &d), d);
    cugeo_geometry_cuda_result_release(result);
    for (size_t i = 0; i < values.size(); ++i) values[i] = uint8_t(values[i] | (validity[i] << 1));
    return values;
}
std::vector<double> point_coordinates(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, uint64_t rows, cudaStream_t stream) {
    std::vector<uint64_t> ids(rows); for (uint64_t i = 0; i < rows; ++i) ids[i] = i;
    uint64_t* device_ids = nullptr;
    if (rows) {
        cuda(cudaMalloc(&device_ids, rows * 8));
        cuda(cudaMemcpyAsync(device_ids, ids.data(), rows * 8, cudaMemcpyHostToDevice, stream));
    }
    cugeo_geometry_cuda_cuda_row_selection_desc selection = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_row_selection_desc);
    selection.count = rows; selection.rows = device_ids; selection.rows_bytes = rows * 8; selection.producer_stream = stream;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context, &selection.cuda_context, &selection.device_ordinal, &d), d);
    cugeo_geometry_cuda_result* result = nullptr;
    check(cugeo_geometry_cuda_gather_point_coordinates_device(context, points, &selection, &result, nullptr, &d), d);
    std::vector<double> x(rows), y(rows); std::vector<uint8_t> v(rows);
    check(cugeo_geometry_cuda_result_copy_point_coordinates_host(result, x.data(), y.data(), v.data(), rows, &d), d);
    cugeo_geometry_cuda_result_release(result); if (device_ids) cudaFree(device_ids);
    std::vector<double> out;
    for (uint64_t i = 0; i < rows; ++i) out.insert(out.end(), {x[i], y[i], double(v[i])});
    return out;
}
uint64_t owned(cugeo_geometry_cuda_context* context) {
    cugeo_geometry_cuda_memory_info m = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info); cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_get_memory_info(context, &m, &d), d); return m.owned_device_bytes;
}

std::vector<Row> xy_rows(uint32_t family) {
    switch (family) {
    case 1: return {point(1, 1), null_row(), empty_point(), point(3, 1), point(10, 10), point(0.5, 0.5)};
    case 2: return {seq_row(line({{0, 0}, {4, 4}})), seq_row({}), null_row(), seq_row(line({{1, 0}, {1, 3}, {2, 3}}))};
    case 3: return {seqs_row({square(0, 0, 4), square(1, 1, 1)}), seqs_row({}), null_row(), seqs_row({square(2, 0, 4)})};
    default: return {polys_row({{square(0, 0, 4), square(1, 1, 1)}, {}, {square(8, 8, 2)}}), polys_row({}), null_row(),
                     polys_row({{}, {square(2, 0, 4)}})};
    }
}

void differential(cugeo_geometry_cuda_context* context, cudaStream_t stream, const Probe& probe) {
    uint64_t version = 100, cases = 0;
    for (uint32_t family : {1u, 2u, 3u, 6u})
    for (uint32_t dimension : {uint32_t(CUGEO_GEOMETRY_CUDA_XY), uint32_t(CUGEO_GEOMETRY_CUDA_XYZ), uint32_t(CUGEO_GEOMETRY_CUDA_XYZM)})
    for (bool interleaved : {false, true})
    for (uint32_t width : {4u, 8u})
    for (uint64_t pad : {0u, 1u}) {
        Options o; o.family = family; o.dimension = dimension; o.interleaved = interleaved;
        o.widths[0] = o.widths[1] = o.widths[2] = width; o.pad = pad; o.child_pad = pad * 2;
        const auto real = xy_rows(family);
        std::vector<Row> all(pad, family == 1 ? point(kNaN, 1) : seq_row(line({{1, 1}})));
        if (family == 3) all.assign(pad, seqs_row({line({{0, 0}, {1, 0}, {1, 1}, {0, 2}})}));
        if (family == 6) all.assign(pad, polys_row({{line({{0, 0}, {1, 0}, {1, 1}, {0, 2}})}}));
        const auto poison = all;
        all.insert(all.end(), real.begin(), real.end()); all.insert(all.end(), poison.begin(), poison.end());
        auto col = build(all, o);
        const uint32_t kind = family == 1 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
        auto* imported = import(context, *col, family == 2 ? CUGEO_GEOMETRY_CUDA_ANY : kind, ++version);
        auto* uploaded = upload(context, reference(real, family, dimension), kind, ++version);
        std::vector<std::vector<uint8_t>> records; std::vector<bool> valid;
        for (const auto& r : real) { records.push_back(r.valid ? wkb(r, family) : std::vector<uint8_t>{}); valid.push_back(r.valid); }
        auto wkb_col = wkb_column(records, valid, width == 8, pad);
        auto* decoded = decode_wkb(context, *wkb_col, kind, ++version, stream);
        const auto a = info(context, imported), b = info(context, uploaded), c = info(context, decoded);
        expect(a.kind == kind && a.kind == b.kind && a.kind == c.kind && a.rows == real.size() && a.rows == b.rows &&
               a.rows == c.rows, "kind/rows");
        expect(a.parts == b.parts && a.rings == b.rings && a.vertices == b.vertices &&
               a.empty_parts == b.empty_parts && a.parts == c.parts && a.rings == c.rings &&
               a.vertices == c.vertices && a.empty_parts == c.empty_parts &&
               a.empty_parts == empty_members(real, family) && (family != 6 || a.empty_parts > 0), "extents");
        expect(a.family_mask == b.family_mask && a.axes_mask == b.axes_mask && a.axes_mask == (1u << dimension),
               "family/axes evidence against upload");
        expect(a.owned_device_bytes != 0, "owned storage");
        const auto sa = states(imported, stream);
        expect(sa == states(uploaded, stream) && sa == states(decoded, stream), "row states");
        if (family == 1) {
            const auto xa = point_coordinates(context, imported, a.rows, stream);
            expect(xa == point_coordinates(context, uploaded, a.rows, stream) &&
                   xa == point_coordinates(context, decoded, a.rows, stream), "point coordinates");
        } else if (family != 2) {
            for (uint32_t operation : {uint32_t(CUGEO_GEOMETRY_CUDA_INTERSECTS), uint32_t(CUGEO_GEOMETRY_CUDA_COVERED_BY), uint32_t(CUGEO_GEOMETRY_CUDA_WITHIN)}) {
                const auto pa = pairing(context, probe, imported, a.rows, operation);
                expect(pa == pairing(context, probe, uploaded, a.rows, operation) &&
                       pa == pairing(context, probe, decoded, a.rows, operation), "region predicates");
                expect(std::count(pa.begin(), pa.end(), uint8_t(3)) > 0, "predicate fixture has matches");
            }
        }
        cugeo_geometry_cuda_geometry_release(imported); cugeo_geometry_cuda_geometry_release(uploaded); cugeo_geometry_cuda_geometry_release(decoded);
        ++cases;
    }
    std::cout << "differential vs host upload and WKB decode: " << cases << " cases PASS\n";
}

void wkb_routing(cugeo_geometry_cuda_context* context, cudaStream_t stream, const Probe& probe) {
    const auto rows = xy_rows(6);
    std::vector<std::vector<uint8_t>> records; std::vector<bool> valid;
    for (const auto& r : rows) { records.push_back(r.valid ? wkb(r, 6) : std::vector<uint8_t>{}); valid.push_back(r.valid); }
    for (bool large : {false, true}) for (uint64_t pad : {0u, 3u}) for (uint32_t kind : {uint32_t(CUGEO_GEOMETRY_CUDA_REGION), uint32_t(CUGEO_GEOMETRY_CUDA_ANY)}) {
        auto col = wkb_column(records, valid, large, pad);
        auto* imported = import(context, *col, kind, 400);
        auto* decoded = decode_wkb(context, *col, kind, 401, stream);
        const auto a = info(context, imported), b = info(context, decoded);
        expect(empty_members(rows, 6) > 0 && a.empty_parts == empty_members(rows, 6) &&
               b.empty_parts == a.empty_parts, "geoarrow.wkb keeps the EMPTY members as ringless parts");
        expect(a.kind == CUGEO_GEOMETRY_CUDA_REGION && a.rows == b.rows && a.parts == b.parts && a.rings == b.rings &&
               a.vertices == b.vertices && a.family_mask == b.family_mask,
               "geoarrow.wkb extents: large " + std::to_string(large) + " pad " + std::to_string(pad) + " kind " +
               std::to_string(kind) + " got " + std::to_string(a.kind) + "/" + std::to_string(a.rows) + "/" +
               std::to_string(a.parts) + "/" + std::to_string(a.rings) + "/" + std::to_string(a.vertices) + "/" +
               std::to_string(a.family_mask) + " want " + std::to_string(b.kind) + "/" + std::to_string(b.rows) + "/" +
               std::to_string(b.parts) + "/" + std::to_string(b.rings) + "/" + std::to_string(b.vertices) + "/" +
               std::to_string(b.family_mask));
        expect(states(imported, stream) == states(decoded, stream), "geoarrow.wkb states");
        expect(pairing(context, probe, imported, a.rows, CUGEO_GEOMETRY_CUDA_INTERSECTS) ==
               pairing(context, probe, decoded, a.rows, CUGEO_GEOMETRY_CUDA_INTERSECTS), "geoarrow.wkb predicates");
        cugeo_geometry_cuda_geometry_release(imported); cugeo_geometry_cuda_geometry_release(decoded);
    }
    // Points through geoarrow.wkb, decoder errors pass through, and a
    // Point column under a Region request is a capability gap.
    const auto points = xy_rows(1);
    records.clear(); valid.clear();
    for (const auto& r : points) { records.push_back(r.valid ? wkb(r, 1) : std::vector<uint8_t>{}); valid.push_back(r.valid); }
    auto col = wkb_column(records, valid, false, 1);
    auto* imported = import(context, *col, CUGEO_GEOMETRY_CUDA_ANY, 402);
    expect(info(context, imported).kind == CUGEO_GEOMETRY_CUDA_POINT, "geoarrow.wkb ANY discovers Points");
    cugeo_geometry_cuda_geometry_release(imported);
    expect_rejected(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "WKB Point as region");
    records[0].resize(7);
    auto truncated = wkb_column(records, valid, true, 0);
    const auto r = try_import(context, truncated->schema, &truncated->device_array, CUGEO_GEOMETRY_CUDA_POINT, 403);
    expect(r.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && r.message.find("invalid WKB row 0") != std::string::npos, "WKB decode error passthrough");
    { auto view = wkb_column(records, valid, false, 0); view->schema->format = "vz";
      expect_rejected(context, view->schema, &view->device_array, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "binary_view WKB"); }
    std::cout << "geoarrow.wkb routing (binary, large_binary, sliced, ANY) PASS\n";
}

// geoarrow.wkb keeps Z/M (the route sets no CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY, as
// native GeoArrow import keeps dimensions) and enforces the decoder's SRID
// policy against the import identity: rows without an EWKB SRID inherit it, a
// differing EWKB SRID fails the import with CUGEO_GEOMETRY_CUDA_CRS_MISMATCH.
std::vector<uint8_t> wkb_point(uint32_t type, bool has_srid, int32_t srid, std::vector<double> ordinates) {
    std::vector<uint8_t> out{1};
    auto put = [&](const void* p, size_t n) { const auto* b = static_cast<const uint8_t*>(p); out.insert(out.end(), b, b + n); };
    put(&type, 4); if (has_srid) put(&srid, 4);
    for (double v : ordinates) put(&v, 8);
    return out;
}
void wkb_dimensions_and_srid(cugeo_geometry_cuda_context* context) {
    auto axes = [&](const std::vector<std::vector<uint8_t>>& records, int32_t srid) {
        auto col = wkb_column(records, std::vector<bool>(records.size(), true), false, 0);
        auto r = try_import(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, 410, 0, srid);
        if (r.status) throw std::runtime_error("geoarrow.wkb dimensional import: " + r.message);
        const auto i = info(context, r.geometry); cugeo_geometry_cuda_geometry_release(r.geometry);
        expect(i.kind == CUGEO_GEOMETRY_CUDA_POINT && i.rows == records.size(), "geoarrow.wkb dimensional points");
        return i.axes_mask;
    };
    expect(axes({wkb_point(1001, false, 0, {1, 2, 3}), wkb_point(1, false, 0, {4, 5})}, 0) ==
               (CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ | CUGEO_GEOMETRY_CUDA_AXES_MASK_XY), "geoarrow.wkb keeps ISO Z");
    expect(axes({wkb_point(0x60000001u, true, 4326, {1, 2, 4}), wkb_point(3001, false, 0, {1, 2, 3, 4})}, 4326) ==
               (CUGEO_GEOMETRY_CUDA_AXES_MASK_XYM | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM), "geoarrow.wkb keeps EWKB M and ISO ZM, SRID matches");
    expect(axes({wkb_point(1, false, 0, {1, 2})}, 3857) == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY, "geoarrow.wkb rows inherit the import SRID");
    auto mixed = wkb_column({wkb_point(0x20000001u, true, 4326, {1, 2}), wkb_point(0x20000001u, true, 3857, {3, 4})},
                            {true, true}, true, 1);
    const auto r = try_import(context, mixed->schema, &mixed->device_array, CUGEO_GEOMETRY_CUDA_POINT, 411, 0, 4326);
    expect(r.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               r.message.find("invalid WKB row 1: EWKB SRID differs from the column SRID") != std::string::npos,
           "geoarrow.wkb SRID mismatch: " + r.message);
    std::cout << "geoarrow.wkb keeps Z/M and enforces the EWKB SRID policy PASS\n";
}

void multi_families(cugeo_geometry_cuda_context* context, cudaStream_t stream, const Probe& probe) {
    for (uint32_t family : {4u, 5u}) {
        Options o; o.family = family; o.dimension = CUGEO_GEOMETRY_CUDA_XYZ;
        const std::vector<Row> rows = family == 4
            ? std::vector<Row>{seq_row(line({{0, 0}, {1, 1}})), seq_row({}), null_row()}
            : std::vector<Row>{seqs_row({line({{0, 0}, {1, 1}}), {}, line({{2, 2}, {3, 3}})}), seqs_row({}), null_row()};
        auto col = build(rows, o);
        expect_rejected(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "multi family as Point");
        auto* g = import(context, *col, CUGEO_GEOMETRY_CUDA_REGION, 500 + family);
        const auto i = info(context, g);
        expect(i.kind == CUGEO_GEOMETRY_CUDA_REGION && i.family_mask == (family == 4 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT : CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING) &&
               i.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ && i.rows == 3 && i.parts == (family == 4 ? 2u : 3u) &&
               i.rings == 2 && i.vertices == (family == 4 ? 2u : 4u) && i.empty_parts == (family == 4 ? 0u : 1u),
               "multi family info");
        expect(states(g, stream) == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL}, "multi family states");
        const cugeo_geometry_cuda_group_keys keys = row_ordinal_index::keys(3);
        cugeo_geometry_cuda_index* index = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        expect(cugeo_geometry_cuda_index_prepare(context, g, &keys, &index, nullptr, &d) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !index,
               "multi family is not executable by index preparation");
        cugeo_geometry_cuda_pairing_request request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
        request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS; request.mode = CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED; request.pair_count = 0;
        cugeo_geometry_cuda_result* result = nullptr;
        expect(cugeo_geometry_cuda_evaluate_pairing(context, probe.points, g, &request, &result, nullptr, &d) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !result,
               "multi family is not executable by pairing");
        cugeo_geometry_cuda_geometry_release(g);
    }
    std::cout << "MultiPoint/MultiLineString import, info and fail-closed execution PASS\n";
}

// EMPTY-member layout and export expectations are independent stored SQL
// captures from tools/geometry_empty_members_oracle.py.
namespace em = empty_members_fixture;
struct Exported {
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    cugeo_geometry_cuda_geometry_export_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_export_info);
    Exported() = default;
    Exported(const Exported&) = delete;
    Exported& operator=(const Exported&) = delete;
    ~Exported() {
        if (schema.release) schema.release(&schema);
        if (array.array.release) array.array.release(&array.array);
    }
};
std::unique_ptr<Exported> export_arrow(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g, uint32_t encoding, uint32_t flags,
                                       uint64_t rows, cudaStream_t stream = nullptr, uint64_t* outcome = nullptr) {
    auto out = std::make_unique<Exported>();
    cugeo_geometry_cuda_cuda_geometry_export_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
    desc.effective_srids = nullptr; desc.effective_srids_bytes = 0;
    desc.encoding = encoding; desc.flags = flags; desc.row_count = rows;
    desc.stream = reinterpret_cast<CUstream>(stream); desc.outcome = outcome;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, &out->schema, &out->array, &out->info, nullptr, &d), d);
    return out;
}
template<class T> std::vector<T> download(const void* device, uint64_t count) {
    std::vector<T> out(count);
    if (count) cuda(cudaMemcpy(out.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}
// The hex of each row of a WKB export of payload_bytes (empty for NULL).
std::vector<std::string> wkb_hex(const Exported& e, uint64_t payload_bytes) {
    const auto& a = e.array.array;
    const auto rows = uint64_t(a.length);
    std::vector<int64_t> offsets(rows + 1);
    if (std::string(e.schema.format) == "Z") offsets = download<int64_t>(a.buffers[1], rows + 1);
    else { const auto narrow = download<int32_t>(a.buffers[1], rows + 1); std::copy(narrow.begin(), narrow.end(), offsets.begin()); }
    expect(offsets[0] == 0 && uint64_t(offsets[rows]) == payload_bytes, "WKB export payload extent");
    const auto payload = download<uint8_t>(a.buffers[2], payload_bytes);
    const auto bits = a.buffers[0] ? download<uint8_t>(a.buffers[0], (rows + 7) / 8) : std::vector<uint8_t>{};
    static const char* digits = "0123456789abcdef";
    std::vector<std::string> out;
    for (uint64_t i = 0; i < rows; ++i) {
        out.emplace_back();
        if (!bits.empty() && !((bits[i / 8] >> (i % 8)) & 1)) continue;
        for (int64_t k = offsets[i]; k < offsets[i + 1]; ++k)
            out.back() += {digits[payload[size_t(k)] >> 4], digits[payload[size_t(k)] & 15]};
    }
    return out;
}
// The spans of g's storage, in descriptor order.
em::Spans stored(cugeo_geometry_cuda_geometry* g, cudaStream_t stream) {
    cugeo_geometry_cuda_cuda_geometry_desc view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
    cugeo_geometry_cuda_device_lease* lease = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(g, reinterpret_cast<CUstream>(stream), &view, &lease, &d), d);
    em::Spans out;
    em::each_span(view.geometry, [&](const void *&pointer, uint64_t bytes, const char *) {
        out.emplace_back(bytes);
        if (bytes)
            cuda(cudaMemcpyAsync(out.back().data(), pointer, bytes, cudaMemcpyDeviceToHost, stream));
    });
    cuda(cudaStreamSynchronize(stream));
    check(cugeo_geometry_cuda_device_lease_release(lease, &d), d);
    return out;
}
void expect_spans(const em::Spans& got, const em::Spans& want, const std::string& what) {
    cugeo_geometry_cuda_geometry_desc descriptor{};
    size_t k = 0;
    em::each_span(descriptor, [&](const void *&, uint64_t, const char *name) {
        expect(k < got.size() && k < want.size(), what + ": missing " + name);
        expect(got[k] == want[k], what + ": " + name);
        ++k;
    });
    expect(k == got.size() && k == want.size(), what + ": spans");
}
Coord lifted(double x, double y) { return {x, y, x + 100.5, y - 200.25}; }
Row geoarrow_row(const em::Row& r) {
    if (r.state == CUGEO_GEOMETRY_CUDA_NULL) return null_row();
    Row out{true, {}};
    if (r.family == 4) {
        Seq points;
        for (const auto& m : r.members) points.push_back(m.empty() ? empty_member() : lifted(m[0][0].x, m[0][0].y));
        out.v = {{points}};
    } else if (r.family == 5) {
        Poly lines;
        for (const auto& m : r.members) {
            lines.emplace_back();
            if (!m.empty()) for (const auto& v : m[0]) lines.back().push_back(lifted(v.x, v.y));
        }
        out.v = {lines};
    } else {
        for (const auto& m : r.members) {
            out.v.emplace_back();
            for (const auto& sequence : m) {
                out.v.back().emplace_back();
                for (const auto& v : sequence) out.v.back().back().push_back(lifted(v.x, v.y));
            }
        }
    }
    return out;
}
void postgis_empty_members(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const auto cases = em::read_cases(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                      "/tests/geometry/fixtures/empty-members-oracle.tsv");
    uint64_t version = 900, checked = 0;
    uint64_t* words = nullptr;  // the stream-ordered import's failure word, then the export's outcome words
    cuda(cudaMalloc(&words, 4 * sizeof(uint64_t)));
    for (uint32_t family = 4; family <= 6; ++family) {
        std::vector<em::Row> postgis{em::Row{}};
        for (const auto& [name, row] : cases) {
            if (row.family != family) continue;
            postgis.push_back(row);
            if (postgis.size() == 3) postgis.push_back(em::Row{});
        }
        postgis.push_back(em::Row{});
        std::vector<Row> rows;
        uint64_t empty_parts = 0;
        for (const auto& r : postgis) { rows.push_back(geoarrow_row(r)); empty_parts += em::empty_members(r); }
        expect(postgis.size() >= 8 && empty_parts >= 5, "the fixture lists the EMPTY-member cases");
        for (uint32_t dimension = CUGEO_GEOMETRY_CUDA_XY; dimension <= CUGEO_GEOMETRY_CUDA_XYZM; ++dimension) {
            // Stored members laid out in this dimension; a NULL row takes
            // the column's family and dimension.
            region_members::Layout layout(postgis);
            const bool z = dimension == CUGEO_GEOMETRY_CUDA_XYZ || dimension == CUGEO_GEOMETRY_CUDA_XYZM, m = dimension == CUGEO_GEOMETRY_CUDA_XYM || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
            for (size_t v = 0; v < layout.coordinates.size(); v += 4) {
                const Coord c = lifted(layout.coordinates[v], layout.coordinates[v + 1]);
                layout.coordinates[v + 2] = z ? c[2] : 0.0; layout.coordinates[v + 3] = m ? c[3] : 0.0;
            }
            std::fill(layout.dimensions.begin(), layout.dimensions.end(), uint8_t(dimension));
            std::fill(layout.families.begin(), layout.families.end(), uint8_t(family));
            const auto want = em::host_spans(layout.desc(identity(0)));
            for (bool interleaved : {false, true})
            for (uint32_t width : {4u, 8u}) {
                Options o; o.family = family; o.dimension = dimension; o.interleaved = interleaved;
                o.widths[0] = o.widths[1] = o.widths[2] = width;
                auto col = build(rows, o);
                const auto what = "EMPTY members family " + std::to_string(family) + " dimension " +
                                  std::to_string(dimension) + (interleaved ? " interleaved" : " separated") +
                                  " Int" + std::to_string(8 * width);
                auto* g = import(context, *col, CUGEO_GEOMETRY_CUDA_ANY, ++version);
                const auto gi = info(context, g);
                expect(gi.kind == CUGEO_GEOMETRY_CUDA_REGION && gi.rows == postgis.size() && gi.parts == layout.part_rings.size() - 1 &&
                       gi.rings == layout.ring_coordinates.size() - 1 && gi.vertices == layout.coordinates.size() / 4 &&
                       gi.empty_parts == empty_parts,
                       what + ": extents and empty_parts");
                const auto spans = stored(g, stream);
                expect_spans(spans, want, what + " against the PostGIS members");
                const auto ewkb = export_arrow(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, gi.rows);
                const auto ewkb_rows = wkb_hex(*ewkb, ewkb->info.payload_bytes);
                if (dimension == CUGEO_GEOMETRY_CUDA_XY)
                    for (size_t r = 0; r < postgis.size(); ++r)
                        expect(ewkb_rows[r] == static_cast<const em::Row&>(postgis[r]).ewkb,
                               what + ": row " + std::to_string(r) + " EWKB " + ewkb_rows[r] + ", PostGIS " +
                                   postgis[r].ewkb);
                for (uint32_t flags : {0u, uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS)}) {
                    const auto native = export_arrow(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, flags, gi.rows);
                    cugeo_geometry_cuda_cuda_geoarrow_desc again_desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
                    again_desc.kind = CUGEO_GEOMETRY_CUDA_ANY; again_desc.schema = &native->schema; again_desc.array = &native->array;
                    again_desc.identity = identity(++version);
                    cugeo_geometry_cuda_geometry* again = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
                    check(cugeo_geometry_cuda_geometry_import_arrow_device(context, &again_desc, &again, nullptr, &d), d);
                    expect(info(context, again).empty_parts == empty_parts, what + ": GeoArrow round trip empty_parts");
                    expect_spans(stored(again, stream), spans, what + ": GeoArrow round trip" + (flags ? " Int32" : ""));
                    cugeo_geometry_cuda_geometry_release(again);
                }
                cugeo_geometry_cuda_cuda_geoarrow_desc ordered = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
                ordered.kind = CUGEO_GEOMETRY_CUDA_ANY; ordered.schema = col->schema; ordered.array = &col->device_array;
                ordered.identity = identity(++version); ordered.stream = reinterpret_cast<CUstream>(stream);
                ordered.failure = words;
                cuda(cudaMemsetAsync(words, 0xff, 4 * sizeof(uint64_t), stream));
                cugeo_geometry_cuda_geometry* pending = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
                check(cugeo_geometry_cuda_geometry_import_arrow_device(context, &ordered, &pending, nullptr, &d), d);
                const auto written = export_arrow(context, pending, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,
                                                  CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS,
                                                  gi.rows, stream, words + 1);
                cugeo_geometry_cuda_geometry_release(pending);
                uint64_t host[4];
                cuda(cudaMemcpyAsync(host, words, sizeof(host), cudaMemcpyDeviceToHost, stream));
                cuda(cudaStreamSynchronize(stream));
                expect(host[0] == 0 && host[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == 0, what + ": stream-ordered failure words");
                expect(wkb_hex(*written, host[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES]) == ewkb_rows,
                       what + ": stream-ordered EWKB");
                cugeo_geometry_cuda_geometry_release(g);
                ++checked;
            }
        }
    }
    cuda(cudaFree(words));
    std::cout << "EMPTY Multi members against PostGIS: " << checked << " columns PASS\n";
}

std::string hex(const std::vector<uint8_t>& bytes) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    for (const auto b : bytes) out += {digits[b >> 4], digits[b & 15]};
    return out;
}
Row geoarrow_row(const empty_members_wkb::Case& c) {
    Row out{true, {}};
    if (c.family == 4) {
        Seq points;
        for (const auto& m : c.members) points.push_back(m.empty() ? empty_member() : m[0][0]);
        out.v = {{points}};
    } else if (c.family == 5) {
        Poly lines;
        for (const auto& m : c.members) lines.push_back(m.empty() ? Seq{} : m[0]);
        out.v = {lines};
    } else {
        for (const auto& m : c.members) out.v.push_back(m);
    }
    return out;
}
void postgis_wkb_dimensions(cugeo_geometry_cuda_context* context) {
    const auto cases = empty_members_wkb::read(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                               "/tests/geometry/fixtures/empty-members-wkb.tsv");
    uint64_t version = 1300, checked = 0;
    for (uint32_t family = 4; family <= 6; ++family)
        for (uint32_t dimension = CUGEO_GEOMETRY_CUDA_XY; dimension <= CUGEO_GEOMETRY_CUDA_XYZM; ++dimension) {
            std::vector<std::optional<empty_members_wkb::Case>> postgis{std::nullopt};
            uint64_t members = 0, empty_parts = 0;
            for (const auto& c : cases) {
                if (c.family != family || c.dimension != dimension) continue;
                postgis.push_back(c);
                members += c.members.size();
                for (const auto& m : c.members) empty_parts += m.empty();
                if (postgis.size() == 3) postgis.push_back(std::nullopt);
            }
            postgis.push_back(std::nullopt);
            expect(postgis.size() >= 8 && empty_parts >= 5, "the WKB fixture lists the EMPTY-member cases");
            std::vector<Row> rows;
            for (const auto& c : postgis) rows.push_back(c ? geoarrow_row(*c) : null_row());
            for (bool interleaved : {false, true}) {
                Options o; o.family = family; o.dimension = dimension; o.interleaved = interleaved;
                o.widths[0] = o.widths[1] = o.widths[2] = interleaved ? 8 : 4;
                auto col = build(rows, o);
                const auto what = "PostGIS WKB family " + std::to_string(family) + " dimension " +
                                  std::to_string(dimension) + (interleaved ? " interleaved" : " separated");
                auto* g = import(context, *col, CUGEO_GEOMETRY_CUDA_ANY, ++version);
                const auto gi = info(context, g);
                expect(gi.rows == postgis.size() && gi.parts == members && gi.empty_parts == empty_parts,
                       what + ": member count and empty_parts");
                for (const bool ewkb : {false, true}) {
                    const auto e = export_arrow(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,
                                                ewkb ? uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB) : 0u, gi.rows);
                    const auto got = wkb_hex(*e, e->info.payload_bytes);
                    for (size_t r = 0; r < postgis.size(); ++r) {
                        const auto want = postgis[r] ? hex(ewkb ? postgis[r]->ewkb : postgis[r]->iso) : std::string();
                        expect(got[r] == want, what + (ewkb ? ": ST_AsEWKB" : ": ST_AsBinary") + " of " +
                                                   (postgis[r] ? postgis[r]->name : std::string("NULL")) + ": " +
                                                   got[r] + ", PostGIS " + want);
                    }
                }
                cugeo_geometry_cuda_geometry_release(g);
                ++checked;
            }
        }
    std::cout << "EMPTY Multi members against PostGIS WKB in every dimension: " << checked << " columns PASS\n";
}

// Coordinate displacement is independent of list-offset alignment. Point
// NULL coordinates in these producer-owned allocations are never written.
void unaligned_coordinates(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const auto baseline = owned(context);
    const auto cases = empty_members_wkb::read(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                               "/tests/geometry/fixtures/empty-members-wkb.tsv");
    uint64_t* words = nullptr; cuda(cudaMalloc(&words, 4 * sizeof(uint64_t)));
    uint64_t version = 1600, checked = 0;
    for (uint32_t family = 1; family <= 6; ++family)
    for (uint32_t dimension = CUGEO_GEOMETRY_CUDA_XY; dimension <= CUGEO_GEOMETRY_CUDA_XYZM; ++dimension) {
        std::vector<Row> rows{null_row(), null_row()};
        std::vector<std::string> expected{std::string()}, expected_ewkb{std::string()};
        for (const auto& c : cases) {
            if (c.family != family || c.dimension != dimension) continue;
            rows.push_back(family == 1 && c.empty ? empty_point() : geoarrow_row(c));
            expected.push_back(hex(c.iso)); expected_ewkb.push_back(hex(c.ewkb));
        }
        rows.push_back(null_row()); rows.push_back(null_row()); expected.emplace_back(); expected_ewkb.emplace_back();
        for (bool interleaved : {false, true})
        for (unsigned displacement : {1u, 4u})
        for (bool ordered : {false, true}) {
            Options o; o.family = family; o.dimension = dimension; o.interleaved = interleaved;
            o.pad = 1; o.child_pad = 2;
            auto col = build(rows, o);
            auto* coordinates = &col->device_array.array;
            for (unsigned level = 0; level < depth_of(family); ++level) coordinates = coordinates->children[0];
            for (int64_t child = 0; child < coordinates->n_children; ++child) {
                auto* scalar = coordinates->children[child];
                const auto count = uint64_t(scalar->offset + scalar->length);
                uint8_t* allocation = nullptr; cuda(cudaMalloc(&allocation, count * 8 + displacement));
                col->device.push_back(allocation);
                auto* target = allocation + displacement;
                const auto* source = static_cast<const uint8_t*>(scalar->buffers[1]);
                if (family != 1) {
                    cuda(cudaMemcpyAsync(target, source, count * 8, cudaMemcpyDeviceToDevice, col->stream));
                } else for (uint64_t index = 0; index < count; ++index) {
                    if (index >= o.child_pad) {
                        const auto row = (index - o.child_pad) / (interleaved ? ordinates_of(dimension) : 1);
                        if (!rows.at(row).valid) continue;
                    }
                    cuda(cudaMemcpyAsync(target + index * 8, source + index * 8, 8,
                                         cudaMemcpyDeviceToDevice, col->stream));
                }
                scalar->buffers[1] = target;
            }
            cuda(cudaEventRecord(col->ready, col->stream));
            cugeo_geometry_cuda_cuda_geoarrow_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
            desc.kind = CUGEO_GEOMETRY_CUDA_ANY; desc.schema = col->schema; desc.array = &col->device_array;
            desc.identity = identity(++version);
            if (ordered) { desc.stream = reinterpret_cast<CUstream>(stream); desc.failure = words; }
            cugeo_geometry_cuda_geometry* g = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            check(cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &g, nullptr, &d), d);
            // Ordered import buffers stay borrowed through completion. The
            // normalized geometry/export then outlives its producer.
            cuda(cudaStreamSynchronize(stream));
            col.reset();
            for (bool ewkb : {false, true}) {
                const auto output = export_arrow(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,
                                                  ewkb ? uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB) : 0u,
                                                  expected.size(), ordered ? stream : nullptr,
                                                  ordered ? words + 1 : nullptr);
                cuda(cudaStreamSynchronize(stream));
                const auto outcome = ordered ? download<uint64_t>(words, 4) : std::vector<uint64_t>{};
                if (ordered) expect(outcome[0] == 0 && outcome[1] == 0, "ordered unaligned import/export status");
                const auto bytes = ordered ? outcome[3] : output->info.payload_bytes;
                expect(wkb_hex(*output, bytes) == (ewkb ? expected_ewkb : expected),
                       "displaced coordinates preserve pinned ISO/EWKB rows and members after producer release");
            }
            cugeo_geometry_cuda_geometry_release(g);
            ++checked;
        }
    }
    cuda(cudaFree(words));
    expect(owned(context) == baseline, "unaligned imports release provider storage");
    std::cout << "unaligned coordinates against PostGIS: " << checked << " columns PASS\n";
}

__global__ void delayed_fill(double* values, uint64_t count, double value, long long cycles) {
    const auto start = clock64(); while (clock64() - start < cycles) {}
    for (uint64_t i = threadIdx.x; i < count; i += blockDim.x) values[i] = value + double(i);
}

void readiness(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    // The producer fills x after a delay on its own stream; the import must
    // wait on the recorded sync_event rather than read stale bytes.
    Options o; o.family = 1;
    std::vector<Row> rows; for (int i = 0; i < 64; ++i) rows.push_back(point(-1, double(i)));
    auto col = build(rows, o);
    auto* x = const_cast<double*>(static_cast<const double*>(col->device_array.array.children[0]->buffers[1]));
    cudaEvent_t event; cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    col->wait(stream);
    delayed_fill<<<1, 64, 0, stream>>>(x, 64, 1000.0, 200000000ll);
    cuda(cudaGetLastError()); cuda(cudaEventRecord(event, stream));
    col->device_array.sync_event = &event;
    auto* g = import(context, *col, CUGEO_GEOMETRY_CUDA_POINT, 600);
    const auto xy = point_coordinates(context, g, 64, stream);
    for (int i = 0; i < 64; ++i) expect(xy[3 * i] == 1000.0 + i && xy[3 * i + 1] == double(i), "sync_event readiness");
    cugeo_geometry_cuda_geometry_release(g); cuda(cudaStreamSynchronize(stream)); cuda(cudaEventDestroy(event));
    std::cout << "sync_event readiness PASS\n";
}

void rejections(cugeo_geometry_cuda_context* context) {
    const auto baseline = owned(context);
    Options o; o.family = 3;
    auto col = build({seqs_row({square(0, 0, 1)}), seqs_row({line({{0, 0}, {1, 0}, {1, 1}, {0, 1}})})}, o);
    auto good = build({seqs_row({square(0, 0, 1)})}, o);
    const auto r = try_import(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_REGION, 700);
    expect(r.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && r.message.find("row 1") != std::string::npos &&
           r.message.find("XY-closed") != std::string::npos, "data error names the row: " + r.message);
    expect(owned(context) == baseline, "failed import released its storage");
    expect_rejected(context, good->schema, &good->device_array, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "Polygon as Point");
    expect_rejected(context, good->schema, &good->device_array, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "flags", 1);
    expect_rejected(context, good->schema, &good->device_array, 9, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unknown kind");
    expect_rejected(context, nullptr, &good->device_array, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing schema");
    {
        auto device = good->device_array; device.device_type = ARROW_DEVICE_CPU;
        expect_rejected(context, good->schema, &device, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "CPU device");
        device.device_type = ARROW_DEVICE_CUDA_MANAGED;
        expect_rejected(context, good->schema, &device, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "managed device");
        device.device_type = ARROW_DEVICE_CUDA; device.device_id = 1;
        expect_rejected(context, good->schema, &device, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "other device");
        device.device_id = 0; device.reserved[1] = 5;
        expect_rejected(context, good->schema, &device, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "ArrowDeviceArray reserved");
        device.reserved[1] = 0; device.array.release = nullptr;
        expect_rejected(context, good->schema, &device, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "released array");
    }
    {
        auto release = good->schema->release; good->schema->release = nullptr;
        expect_rejected(context, good->schema, &good->device_array, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "released schema");
        good->schema->release = release;
    }
    {
        // Host memory described as CUDA memory is not a mapped device span.
        std::vector<double> host(64, 1.0);
        auto bad = build({seqs_row({square(0, 0, 1)})}, o);
        auto* coords = bad->device_array.array.children[0]->children[0];
        coords->children[0]->buffers[1] = host.data();
        expect_rejected(context, bad->schema, &bad->device_array, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "host buffer");
        double* managed = nullptr; cuda(cudaMallocManaged(&managed, 64 * 8));
        coords->children[0]->buffers[1] = managed;
        expect_rejected(context, bad->schema, &bad->device_array, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "managed buffer");
        cuda(cudaFree(managed));
        CUdeviceptr base = 0; size_t bytes = 0;
        expect(cuMemGetAddressRange(&base, &bytes,
                   reinterpret_cast<CUdeviceptr>(coords->children[1]->buffers[1])) == CUDA_SUCCESS,
               "coordinate producer allocation range");
        coords->children[0]->buffers[1] = reinterpret_cast<const void*>(base + bytes - 4);
        expect_rejected(context, bad->schema, &bad->device_array, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "coordinate allocation overrun");
    }
    {
        auto bad = build({seqs_row({square(0, 0, 1)})}, o);
        auto& top = bad->device_array.array;
        uint8_t* allocation = nullptr; cuda(cudaMalloc(&allocation, 16));
        bad->device.push_back(allocation);
        cuda(cudaMemcpyAsync(allocation + 1, top.buffers[1], 8, cudaMemcpyDeviceToDevice, bad->stream));
        top.buffers[1] = allocation + 1;
        cuda(cudaEventRecord(bad->ready, bad->stream));
        expect_rejected(context, bad->schema, &bad->device_array, CUGEO_GEOMETRY_CUDA_REGION,
                        CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unaligned list offsets within allocation");
    }
    {
        cugeo_geometry_cuda_cuda_geoarrow_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
        desc.kind = CUGEO_GEOMETRY_CUDA_REGION; desc.schema = good->schema; desc.array = &good->device_array; desc.identity = identity(701);
        desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID + 1;
        cugeo_geometry_cuda_geometry* g = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        expect(cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &g, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !g, "assurance tag");
        desc.identity = identity(701); desc.identity.assurance_hi += 1;
        expect(cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &g, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !g, "stale VALID");
        desc.identity = identity(702); desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
        expect(cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &g, nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS && g, "unchecked import");
        cugeo_geometry_cuda_geometry_release(g); g = nullptr;
        desc.identity = identity(701); desc.reserved[2] = 1;
        expect(cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &g, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !g, "reserved");
    }
    expect(owned(context) == baseline, "rejections leave no provider storage");
    std::cout << "typed rejections PASS\n";
}

// A stream-ordered import descriptor the import refuses leaves no storage.
void stream_ordered_rejections(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const auto baseline = owned(context);
    Options o; o.family = 3;
    auto good = build({seqs_row({square(0, 0, 1)})}, o);
    uint64_t* device = nullptr; cuda(cudaMalloc(&device, 16));
    uint64_t host = 0;
    struct Case { const Column* col; cudaStream_t stream; uint64_t* failure; cugeo_geometry_cuda_status status; const char* what; uint64_t capacity=0; };
    const Case cases[] = {
        {good.get(), stream, device, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "WKB capacity on native input", 1},
        {good.get(), stream, nullptr, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "stream without a failure word"},
        {good.get(), stream, reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(device) + 4), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
         "misaligned failure word"},
        {good.get(), stream, &host, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "host failure word"},
        {good.get(), cudaStreamLegacy, device, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "legacy stream"},
        {good.get(), nullptr, device, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "failure word without a stream"},
    };
    for (const auto& c : cases) {
        cugeo_geometry_cuda_cuda_geoarrow_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
        desc.kind = CUGEO_GEOMETRY_CUDA_ANY; desc.schema = c.col->schema; desc.array = &c.col->device_array; desc.identity = identity(950);
        desc.stream = reinterpret_cast<CUstream>(c.stream); desc.failure = c.failure; desc.wkb_payload_bytes=c.capacity;
        cugeo_geometry_cuda_geometry* g = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        const auto status = cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &g, nullptr, &d);
        if (status != c.status || g != nullptr)
            throw std::runtime_error(std::string("rejection ") + c.what + ": got " + std::to_string(status) + " " + d.message);
    }
    cuda(cudaFree(device));
    expect(owned(context) == baseline, "stream-ordered rejections leave no provider storage");
    std::cout << "stream-ordered import rejections PASS\n";
}

// A stream-ordered WKB import of no row is pending like any other: metadata
// inspection and a GeoArrow export refuse it, so the masks it holds before
// its scan reaches no type decision. Arrow lets a zero-length Binary or
// LargeBinary array omit its offsets buffer: with or without it the import
// writes 0 to the failure word and a stream-ordered WKB export of it is the
// empty array, and later work on the stream succeeds.
void zero_row_ordered_wkb(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    uint64_t* words = nullptr;  // the import's failure word, then the export's outcome words
    cuda(cudaMalloc(&words, 4 * sizeof(uint64_t)));
    for (bool large : {false, true})
    for (bool omitted : {false, true}) {
        const std::string what = std::string("zero-row stream-ordered ") + (large ? "LargeBinary" : "Binary") +
                                 " WKB import" + (omitted ? " without buffers" : "");
        auto col = wkb_column({}, {}, large, 0);
        auto& a = col->device_array.array;
        if (omitted) a.buffers[0] = a.buffers[1] = a.buffers[2] = nullptr;
        cugeo_geometry_cuda_cuda_geoarrow_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
        desc.kind = CUGEO_GEOMETRY_CUDA_ANY; desc.schema = col->schema; desc.array = &col->device_array; desc.identity = identity(951);
        desc.stream = reinterpret_cast<CUstream>(stream); desc.failure = words;
        cuda(cudaMemsetAsync(words, 0xff, 4 * sizeof(uint64_t), stream));
        cugeo_geometry_cuda_geometry* pending = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &pending, nullptr, &d), d);
        cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
        expect(cugeo_geometry_cuda_geometry_get_info(context, pending, &info, &d) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
               what + ": metadata inspection refused");
        cugeo_geometry_cuda_cuda_geometry_export_desc request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
        request.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW;
        ArrowSchema schema{}; ArrowDeviceArray array{};
        cugeo_geometry_cuda_geometry_export_info exported = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_export_info);
        expect(cugeo_geometry_cuda_geometry_export_arrow_device(context, pending, &request, &schema, &array, &exported, nullptr, &d) ==
                   CUGEO_GEOMETRY_CUDA_UNSUPPORTED && schema.release == nullptr && array.array.release == nullptr,
               what + ": GeoArrow export refused");
        const auto written = export_arrow(context, pending, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 0, stream, words + 1);
        cugeo_geometry_cuda_geometry_release(pending);
        uint64_t host[4];
        cuda(cudaMemcpyAsync(host, words, sizeof(host), cudaMemcpyDeviceToHost, stream));
        cuda(cudaStreamSynchronize(stream));
        expect(host[0] == 0 && host[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == 0, what + ": failure words record success");
        expect(written->array.array.length == 0 && host[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES] == 0 &&
                   wkb_hex(*written, 0).empty(),
               what + ": stream-ordered WKB export is the empty array");
    }
    cuda(cudaFree(words));
    std::cout << "zero-row stream-ordered WKB import PASS\n";
}

// Hostile Arrow structure: extents that wrap uint64 byte counts, absent buffer
// arrays at every depth, unknown nested null counts and empty WKB columns.
void hardening(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const auto baseline = owned(context);
    auto expect_message = [&](const Column& col, uint32_t kind, const char* needle, const char* what) {
        const auto r = try_import(context, col.schema, &col.device_array, kind, 800);
        expect(r.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && r.message.find(needle) != std::string::npos,
               std::string(what) + ": got " + std::to_string(r.status) + " " + r.message);
    };
    Options polygon; polygon.family = 3;
    const std::vector<Row> squares{seqs_row({square(0, 0, 1)}), seqs_row({square(2, 2, 1)})};
    {
        // (offset + length) * 8 wraps to 32 bytes for a 5-coordinate ordinate.
        auto col = build(squares, polygon);
        auto* x = col->device_array.array.children[0]->children[0]->children[0];
        x->offset = (int64_t(1) << 61) - 1;
        expect_message(*col, CUGEO_GEOMETRY_CUDA_REGION, "overflows", "ordinate extent wraparound");
        // (offset + length + 1) * 4 wraps to 4 bytes for a one-row list.
        auto top = build({squares[0]}, polygon, false);
        top->device_array.array.offset = (int64_t(1) << 62) - 1;
        expect_message(*top, CUGEO_GEOMETRY_CUDA_REGION, "overflows", "offset extent wraparound");
    }
    {
        // Missing buffer arrays (null or zero-length) at every depth.
        auto col = build(squares, polygon);
        auto& top = col->device_array.array;
        ArrowArray* levels[] = {&top, top.children[0], top.children[0]->children[0], top.children[0]->children[0]->children[0]};
        Options point_options; point_options.family = 1;
        auto points = build({point(1, 1), point(2, 2)}, point_options);
        auto& point_top = points->device_array.array;
        ArrowArray* point_levels[] = {&point_top, point_top.children[0]};
        auto strip = [&](Column& c, ArrowArray* a, uint32_t kind, const char* what) {
            const auto buffers = a->buffers; const auto n = a->n_buffers;
            a->buffers = nullptr; expect_rejected(context, c.schema, &c.device_array, kind, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, what);
            a->buffers = buffers; a->n_buffers = 0;
            expect_rejected(context, c.schema, &c.device_array, kind, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, what);
            a->n_buffers = n;
        };
        for (auto* a : levels) strip(*col, a, CUGEO_GEOMETRY_CUDA_REGION, "polygon level without buffers");
        for (auto* a : point_levels) strip(*points, a, CUGEO_GEOMETRY_CUDA_POINT, "point level without buffers");
        cugeo_geometry_cuda_geometry_release(import(context, *col, CUGEO_GEOMETRY_CUDA_REGION, 801));
        cugeo_geometry_cuda_geometry_release(import(context, *points, CUGEO_GEOMETRY_CUDA_POINT, 802));
    }
    {
        // null_count == -1: unknown. Top level is always accepted; a nested
        // bitmap must be all-valid within its slice, whatever lies outside.
        Options sliced = polygon; sliced.child_pad = 3;
        auto reference_col = build(squares, sliced);
        auto* reference = import(context, *reference_col, CUGEO_GEOMETRY_CUDA_REGION, 803);
        auto col = build(squares, sliced);
        col->device_array.array.null_count = -1;
        auto* rings = col->device_array.array.children[0];
        const auto mask = [&](uint8_t first_byte) { return col->upload(std::vector<uint8_t>{first_byte, 0xff}); };
        rings->buffers[0] = mask(0xf8); rings->null_count = -1;          // bits 0..2 are padding
        auto* g = import(context, *col, CUGEO_GEOMETRY_CUDA_REGION, 804);
        const auto a = info(context, g), b = info(context, reference);
        expect(a.rows == b.rows && a.rings == b.rings && a.vertices == b.vertices &&
               states(g, stream) == states(reference, stream), "unknown null_count, all valid");
        cugeo_geometry_cuda_geometry_release(g); cugeo_geometry_cuda_geometry_release(reference);
        rings->buffers[0] = mask(0xf0);                                    // bit 3 is ring 0
        expect_message(*col, CUGEO_GEOMETRY_CUDA_REGION, "must not contain nulls", "unknown null_count hides a nested null");
        rings->buffers[0] = mask(0xf8); rings->null_count = 1;
        expect_message(*col, CUGEO_GEOMETRY_CUDA_REGION, "must not contain nulls", "counted nested null");
        rings->null_count = -2;
        expect_message(*col, CUGEO_GEOMETRY_CUDA_REGION, "null_count", "negative null_count");
        Options point_options; point_options.family = 1;
        auto points = build({point(1, 1), point(2, 2)}, point_options);
        auto* x = points->device_array.array.children[0];
        x->buffers[0] = points->upload(std::vector<uint8_t>{0x03}); x->null_count = -1;
        cugeo_geometry_cuda_geometry_release(import(context, *points, CUGEO_GEOMETRY_CUDA_POINT, 805));
        x->buffers[0] = points->upload(std::vector<uint8_t>{0x01});
        expect_message(*points, CUGEO_GEOMETRY_CUDA_POINT, "must not contain nulls", "unknown null_count ordinate");
    }
    for (bool large : {false, true}) {
        // A zero-length WKB column may omit every buffer.
        auto col = wkb_column({}, {}, large, 0);
        auto& a = col->device_array.array;
        a.buffers[0] = a.buffers[1] = a.buffers[2] = nullptr;
        for (uint32_t kind : {uint32_t(CUGEO_GEOMETRY_CUDA_POINT), uint32_t(CUGEO_GEOMETRY_CUDA_REGION), uint32_t(CUGEO_GEOMETRY_CUDA_ANY)}) {
            auto* g = import(context, *col, kind, 806);
            expect(info(context, g).rows == 0, "empty WKB column");
            cugeo_geometry_cuda_geometry_release(g);
        }
    }
    expect(owned(context) == baseline, "hardening leaves no provider storage");
    std::cout << "extent overflow, missing buffers, unknown null counts and empty WKB PASS\n";
}
} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc == 2 ? argv[1] : "";
    const bool unaligned = mode == "unaligned_coordinates", zero_row = mode == "zero_row_ordered_wkb";
    if (argc != 1 && !unaligned && !zero_row) return 2;
    try {
        cuda(cudaSetDevice(0));
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes = 512ull << 20;
         options.host_output_bytes = 16ull << 20; options.output_rows = 4096;
        options.point_tile = 128; options.work_per_launch = 1024;
        cugeo_geometry_cuda_context* context = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d), d);
        cudaStream_t stream = nullptr; cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (unaligned) {
            unaligned_coordinates(context, stream);
            rejections(context);
            stream_ordered_rejections(context, stream);
        } else if (zero_row) {
            zero_row_ordered_wkb(context, stream);
        } else {
            unaligned_coordinates(context, stream);
            Options o; o.family = 1;
            // Inside, on a boundary, inside a hole, outside, and far away.
            auto probe_col = build({point(0.5, 0.5), point(4, 2), point(1.5, 1.5), point(5, 1), point(9, 9), point(-20, 3)}, o);
            Probe probe{import(context, *probe_col, CUGEO_GEOMETRY_CUDA_POINT, 1), 6};
            differential(context, stream, probe);
            wkb_routing(context, stream, probe);
            wkb_dimensions_and_srid(context);
            multi_families(context, stream, probe);
            postgis_empty_members(context, stream);
            postgis_wkb_dimensions(context);
            readiness(context, stream);
            rejections(context);
            stream_ordered_rejections(context, stream);
            zero_row_ordered_wkb(context, stream);
            hardening(context, stream);
            cugeo_geometry_cuda_geometry_release(probe.points);
        }
        cuda(cudaStreamDestroy(stream));
        cugeo_geometry_cuda_context_release(context);
        std::cout << "GeoArrow C Device import PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
