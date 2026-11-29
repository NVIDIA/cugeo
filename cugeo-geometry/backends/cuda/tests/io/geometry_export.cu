// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Export bytes are checked against an independent host encoder and retained
// SQL EMPTY-member captures (tests/geometry/fixtures/empty-members-wkb.tsv).
// `--drop-producer-wait`, under libcugeo_geometry_cuda_stream_wait_faults, removes
// the producer event wait as the stream-ordering negative control.
#include "geoarrow_fixture.hpp"
#include "shapefile_fixture.hpp"
#include "flatgeobuf_fixture.hpp"
#include "empty_members_wkb_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <thread>

using namespace geoarrow_fixture;
using cugeo::geometry::cuda::test_support::StreamGate;
namespace {
void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& d) {
    if (status) throw std::runtime_error(std::string("status ") + std::to_string(status) + ": " + d.message);
}
cugeo_geometry_cuda_geometry_identity identity(uint64_t version, int32_t srid = 0) {
    cugeo_geometry_cuda_geometry_identity out{};
    out.hi = out.assurance_hi = version; out.lo = out.assurance_lo = version + 7;
    out.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID; out.srid = srid; return out;
}
const char* family_name(uint32_t f) {
    static const char* names[] = {"", "Point", "LineString", "Polygon", "MultiPoint", "MultiLineString", "MultiPolygon"};
    return names[f];
}
std::string label(uint32_t family, uint32_t dimension) {
    static const char* dims[] = {"XY", "XYZ", "XYM", "XYZM"};
    return std::string(family_name(family)) + " " + dims[dimension];
}

// EMPTY MultiPoint members encode quiet-NaN Points; EMPTY line/polygon
// members encode zero counts. EWKB retains every member; ISO WKB drops
// all members of a vertex-free Multi row, matching ST_AsBinary.
struct Encoder {
    bool ewkb = false, big = false; int32_t srid = 0;
    std::vector<uint8_t> out;
    void u8(uint8_t v) { out.push_back(v); }
    void word(uint64_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) out.push_back(uint8_t(v >> (8 * (big ? bytes - 1 - i : i))));
    }
    void u32(uint32_t v) { word(v, 4); }
    void f64(double v) { uint64_t b; std::memcpy(&b, &v, 8); word(b, 8); }
    void header(uint32_t family, uint32_t dim, bool root) {
        const bool z = dim == CUGEO_GEOMETRY_CUDA_XYZ || dim == CUGEO_GEOMETRY_CUDA_XYZM, m = dim == CUGEO_GEOMETRY_CUDA_XYM || dim == CUGEO_GEOMETRY_CUDA_XYZM;
        u8(big ? 0 : 1);
        if (!ewkb) { u32(family + (z ? 1000 : 0) + (m ? 2000 : 0)); return; }
        const bool with_srid = root && srid != 0;
        u32(family | (z ? 0x80000000u : 0) | (m ? 0x40000000u : 0) | (with_srid ? 0x20000000u : 0));
        if (with_srid) u32(uint32_t(srid));
    }
    void coord(const Coord& c, uint32_t dim) {
        f64(c[0]); f64(c[1]);
        if (dim == CUGEO_GEOMETRY_CUDA_XYZ || dim == CUGEO_GEOMETRY_CUDA_XYZM) f64(c[2]);
        if (dim == CUGEO_GEOMETRY_CUDA_XYM || dim == CUGEO_GEOMETRY_CUDA_XYZM) f64(c[3]);
    }
    void seq(const Seq& s, uint32_t dim) { u32(uint32_t(s.size())); for (const auto& c : s) coord(c, dim); }
    void polygon_body(const Poly& p, uint32_t dim) { u32(uint32_t(p.size())); for (const auto& s : p) seq(s, dim); }
};
Seq first_seq(const Row& r) { return r.v.empty() || r.v[0].empty() ? Seq{} : r.v[0][0]; }
Poly first_poly(const Row& r) { return r.v.empty() ? Poly{} : r.v[0]; }
Coord canonical_nan() {
    const uint64_t bits = 0x7ff8000000000000ull; double nan; std::memcpy(&nan, &bits, 8);
    return {nan, nan, nan, nan};
}

std::vector<uint8_t> reference_members_wkb(const std::vector<Poly>& members, uint32_t family, uint32_t dim,
                                           bool ewkb, int32_t srid, bool big = false) {
    Encoder e; e.ewkb = ewkb; e.srid = srid; e.big = big;
    e.header(family, dim, true);
    const Poly none;
    const Poly& one = members.empty() ? none : members[0];
    bool vertex = false;
    for (const auto& m : members) for (const auto& s : m) vertex = vertex || !s.empty();
    switch (family) {
    case 1: e.coord(one.empty() || one[0].empty() ? canonical_nan() : one[0][0], dim); return e.out;
    case 2: e.seq(one.empty() ? Seq{} : one[0], dim); return e.out;
    case 3: e.polygon_body(one, dim); return e.out;
    default: break;
    }
    const auto written = !ewkb && !vertex ? std::vector<Poly>{} : members;
    e.u32(uint32_t(written.size()));
    for (const auto& m : written) {
        e.header(family - 3, dim, false);
        if (family == 4) e.coord(m.empty() ? canonical_nan() : m[0][0], dim);
        else if (family == 5) e.seq(m.empty() ? Seq{} : m[0], dim);
        else e.polygon_body(m, dim);
    }
    return e.out;
}
// The members of a fixture row as the importers keep them: an all-NaN Point
// is EMPTY, and an EMPTY Multi member (an all-NaN MultiPoint coordinate, an
// empty MultiLineString sequence, a MultiPolygon member with no ring) a
// member with no sequence.
std::vector<Poly> imported_members(const Row& row, uint32_t family) {
    std::vector<Poly> out;
    switch (family) {
    case 1: {
        const Coord c = row.v[0][0][0];
        if (!(std::isnan(c[0]) && std::isnan(c[1]))) out.push_back({{c}});
        break;
    }
    case 2: if (!first_seq(row).empty()) out.push_back({first_seq(row)}); break;
    case 3: if (!first_poly(row).empty()) out.push_back(first_poly(row)); break;
    case 4: for (const auto& c : first_seq(row)) out.push_back(std::isnan(c[0]) && std::isnan(c[1]) ? Poly{} : Poly{{c}}); break;
    case 5: for (const auto& s : first_poly(row)) out.push_back(s.empty() ? Poly{} : Poly{s}); break;
    default: out = row.v; break;
    }
    return out;
}
std::vector<uint8_t> reference_wkb(const Row& row, uint32_t family, uint32_t dim, bool ewkb = false, int32_t srid = 0,
                                   bool big = false) {
    if (!row.valid) return {};
    return reference_members_wkb(imported_members(row, family), family, dim, ewkb, srid, big);
}
// Host reference bbox: nullopt for NULL/EMPTY rows.
std::optional<std::array<double, 4>> reference_bbox(const Row& row, uint32_t family) {
    if (!row.valid) return std::nullopt;
    std::array<double, 4> b{INFINITY, INFINITY, -INFINITY, -INFINITY}; bool any = false;
    auto add = [&](const Coord& c) {
        if (std::isnan(c[0]) && std::isnan(c[1])) return;
        b[0] = std::min(b[0], c[0]); b[1] = std::min(b[1], c[1]);
        b[2] = std::max(b[2], c[0]); b[3] = std::max(b[3], c[1]); any = true;
    };
    if (family == 1) add(row.v[0][0][0]);
    else for (const auto& p : row.v) for (const auto& s : p) for (const auto& c : s) add(c);
    if (!any) return std::nullopt;
    return b;
}
// The row's observed type bit, or 0 for NULL.
uint32_t type_bit(const Row& row, uint32_t family, uint32_t dim) {
    return row.valid ? 1u << ((family - 1) * 4 + dim) : 0u;
}

// ---------------------------------------------------------------------------
// Export plumbing.
struct Export {
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    cugeo_geometry_cuda_geometry_export_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_export_info);
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    std::string message;
    Export() = default;
    Export(const Export&) = delete;
    Export& operator=(const Export&) = delete;
    ~Export() {
        if (schema.release) schema.release(&schema);
        if (array.array.release) array.array.release(&array.array);
    }
};
std::unique_ptr<Export> try_export(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g, uint32_t encoding, uint32_t flags = 0,
                                   uint64_t first = 0, uint64_t count = UINT64_MAX, uint32_t geometry_type = 0,
                                   const int32_t* effective_srids = nullptr, uint64_t effective_srids_bytes = 0) {
    auto out = std::make_unique<Export>();
    if (count == UINT64_MAX) {
        cugeo_geometry_cuda_geometry_info gi = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_geometry_get_info(context, g, &gi, &d), d);
        count = gi.rows - first;
    }
    cugeo_geometry_cuda_cuda_geometry_export_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
    desc.effective_srids = nullptr; desc.effective_srids_bytes = 0;
    desc.encoding = encoding; desc.flags = flags; desc.first_row = first; desc.row_count = count;
    desc.geometry_type = geometry_type;
    desc.effective_srids = effective_srids; desc.effective_srids_bytes = effective_srids_bytes;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    out->status = cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, &out->schema, &out->array, &out->info,
                                                     &out->stats, &d);
    out->message = d.message;
    expect((out->status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out->schema.release != nullptr && out->array.array.release != nullptr),
           "export output/status agreement");
    return out;
}
std::unique_ptr<Export> export_of(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g, uint32_t encoding, uint32_t flags = 0,
                                  uint64_t first = 0, uint64_t count = UINT64_MAX, uint32_t geometry_type = 0) {
    auto out = try_export(context, g, encoding, flags, first, count, geometry_type);
    if (out->status) throw std::runtime_error("export failed: " + out->message);
    expect(out->array.device_type == ARROW_DEVICE_CUDA && out->array.device_id == 0 && !out->array.sync_event,
           "export device identity");
    expect(out->stats.h2d_bytes == 0, "export copied through the host");
    cugeo_geometry_cuda_memory_info memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info); cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_get_memory_info(context, &memory, &d), d);
    const auto allocation = out->info.allocation_bytes;
    expect(allocation % 256 == 0 && allocation <= out->stats.retained_bytes &&
           allocation <= memory.owned_device_bytes, "export allocation bytes within its pinned footprint");
    const auto base = reinterpret_cast<uintptr_t>(out->info.allocation_base);
    expect((allocation == 0) == (base == 0), "export allocation base");
    const auto& a = out->array.array;
    // A zero-length payload may start at the allocation's end.
    for (int64_t k = 0; k < a.n_buffers; ++k) {
        const auto address = reinterpret_cast<uintptr_t>(a.buffers[k]);
        expect(address == 0 || (address >= base && address <= base + allocation), "export buffer outside its allocation");
    }
    return out;
}
std::string extension_name(const ArrowSchema& s) {
    if (!s.metadata) return {};
    const char* p = s.metadata; int32_t n; std::memcpy(&n, p, 4); p += 4;
    for (int32_t i = 0; i < n; ++i) {
        int32_t k; std::memcpy(&k, p, 4); p += 4; std::string key(p, size_t(k)); p += k;
        int32_t v; std::memcpy(&v, p, 4); p += 4; std::string value(p, size_t(v)); p += v;
        if (key == "ARROW:extension:name") return value;
    }
    return {};
}
template<class T> std::vector<T> download(const void* device, uint64_t count) {
    std::vector<T> out(count);
    if (count) cuda(cudaMemcpy(out.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}
std::vector<bool> validity_of(const ArrowArray& a) {
    std::vector<bool> out(size_t(a.length), true);
    if (!a.buffers[0]) { expect(a.null_count == 0, "missing bitmap with nulls"); return out; }
    const auto bits = download<uint8_t>(a.buffers[0], (uint64_t(a.length) + 7) / 8);
    int64_t nulls = 0;
    for (int64_t i = 0; i < a.length; ++i) { out[size_t(i)] = (bits[size_t(i / 8)] >> (i % 8)) & 1; nulls += !out[size_t(i)]; }
    expect(nulls == a.null_count, "bitmap null count");
    return out;
}
// Rows of an exported WKB array (empty for NULL).
std::vector<std::vector<uint8_t>> wkb_rows(const Export& e) {
    const auto& a = e.array.array;
    const std::string format = e.schema.format;
    expect(format == "Z" || format == "z", "WKB export format");
    expect(a.n_buffers == 3 && a.offset == 0, "WKB export buffers");
    const bool large = format == "Z";
    std::vector<int64_t> offsets(size_t(a.length) + 1);
    if (large) offsets = download<int64_t>(a.buffers[1], uint64_t(a.length) + 1);
    else { auto narrow = download<int32_t>(a.buffers[1], uint64_t(a.length) + 1); std::copy(narrow.begin(), narrow.end(), offsets.begin()); }
    expect(offsets[0] == 0 && uint64_t(offsets.back()) == e.info.payload_bytes, "WKB export payload extent");
    // One allocation of 256-byte aligned slots: the 64-byte-padded validity
    // bitmap (allocated with or without nulls), the offsets, the payload.
    const auto slot = [](uint64_t bytes) { return (bytes + 255) / 256 * 256; };
    const uint64_t count = uint64_t(a.length);
    expect(e.info.allocation_bytes >= slot((count + 511) / 512 * 64) + slot((count + 1) * (large ? 8 : 4)) +
                                          e.info.payload_bytes,
           "WKB export allocation covers its padded buffers");
    const auto payload = download<uint8_t>(a.buffers[2], e.info.payload_bytes);
    const auto valid = validity_of(a);
    std::vector<std::vector<uint8_t>> rows;
    for (size_t i = 0; i < size_t(a.length); ++i) {
        expect(offsets[i] <= offsets[i + 1], "WKB export offsets monotone");
        if (!valid[i]) expect(offsets[i] == offsets[i + 1], "NULL WKB row has bytes");
        rows.emplace_back(payload.begin() + offsets[i], payload.begin() + offsets[i + 1]);
    }
    return rows;
}
std::string hex(const std::vector<uint8_t>& v) {
    static const char* digits = "0123456789abcdef"; std::string s;
    for (auto b : v) { s += digits[b >> 4]; s += digits[b & 15]; }
    return s;
}
void expect_rows(const std::vector<std::vector<uint8_t>>& got, const std::vector<std::vector<uint8_t>>& want,
                 const std::string& what) {
    expect(got.size() == want.size(), what + ": row count");
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i] != want[i])
            throw std::runtime_error(what + ": row " + std::to_string(i) + " got " + hex(got[i]) + " want " + hex(want[i]));
}

cugeo_geometry_cuda_geometry* import_arrow(cugeo_geometry_cuda_context* context, const ArrowSchema* schema, const ArrowDeviceArray* array,
                             uint32_t kind, uint64_t version, int32_t srid = 0) {
    cugeo_geometry_cuda_cuda_geoarrow_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
    desc.kind = kind; desc.schema = schema; desc.array = array; desc.identity = identity(version, srid);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    cugeo_geometry_cuda_geometry* out = nullptr;
    check(cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &out, nullptr, &d), d);
    return out;
}
cugeo_geometry_cuda_geometry_info info_of(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g) {
    cugeo_geometry_cuda_geometry_info out = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context, g, &out, &d), d); return out;
}

// Host upload of a mixed geometry: row r has family families[r] and
// dimension dims[r]. A Point row of a region-layout upload is one part of one
// one-vertex sequence.
cugeo_geometry_cuda_geometry* upload_mixed(cugeo_geometry_cuda_context* context, const std::vector<Row>& rows, const std::vector<uint32_t>& families,
                             const std::vector<uint32_t>& dims, uint32_t kind, uint64_t version, int32_t srid = 0) {
    Normalized all;
    for (size_t r = 0; r < rows.size(); ++r) {
        const bool region_point = kind == CUGEO_GEOMETRY_CUDA_REGION && families[r] == 1;
        const auto one = reference({rows[r]}, region_point ? 2 : families[r], dims[r]);
        const uint64_t v0 = all.coordinates.size() / 4, r0 = all.ring_coordinates.size() - 1, p0 = all.part_rings.size() - 1;
        all.coordinates.insert(all.coordinates.end(), one.coordinates.begin(), one.coordinates.end());
        all.states.push_back(one.states[0]); all.dimensions.push_back(one.dimensions[0]);
        all.families.push_back(region_point ? uint8_t(1) : one.families[0]);
        for (size_t i = 1; i < one.ring_coordinates.size(); ++i) all.ring_coordinates.push_back(v0 + one.ring_coordinates[i]);
        for (size_t i = 1; i < one.part_rings.size(); ++i) all.part_rings.push_back(r0 + one.part_rings[i]);
        all.row_parts.push_back(p0 + one.row_parts[1]);
    }
    cugeo_geometry_cuda_geometry_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
    const uint64_t n = all.states.size();
    desc.kind = kind; desc.rows = n; desc.vertices = all.coordinates.size() / 4; desc.coordinate_stride_bytes = 32;
    desc.coordinates = all.coordinates.empty() ? nullptr : all.coordinates.data(); desc.coordinates_bytes = all.coordinates.size() * 8;
    desc.states = n ? all.states.data() : nullptr; desc.states_bytes = n;
    desc.dimensions = n ? all.dimensions.data() : nullptr; desc.dimensions_bytes = n;
    if (kind == CUGEO_GEOMETRY_CUDA_REGION) {
        desc.parts = all.part_rings.size() - 1; desc.rings = all.ring_coordinates.size() - 1;
        desc.families = n ? all.families.data() : nullptr; desc.families_bytes = n;
        desc.row_parts = all.row_parts.data(); desc.row_parts_bytes = all.row_parts.size() * 8;
        desc.part_rings = all.part_rings.data(); desc.part_rings_bytes = all.part_rings.size() * 8;
        desc.ring_coordinates = all.ring_coordinates.data(); desc.ring_coordinates_bytes = all.ring_coordinates.size() * 8;
    }
    desc.identity = identity(version, srid);
    cugeo_geometry_cuda_geometry* out = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_upload(context, &desc, &out, &d), d); return out;
}

// ---------------------------------------------------------------------------
// Fixture rows for one family: NULL, EMPTY and nonempty rows, with the first
// row nonempty so the column is never all NULL.
std::vector<Row> rows_of(uint32_t family) {
    switch (family) {
    case 1: return {point(1, 2), null_row(), empty_point(), point(-3.5, 7.25), point(0, 0), null_row(), point(1e300, -1e-300)};
    case 2: return {seq_row(line({{0, 0}, {1, 1}, {2, 0}})), null_row(), seq_row({}), seq_row(line({{5, 5}, {6, 7}})),
                    seq_row(line({{-1, -2}, {-3, -4}, {-5, -6}, {-7, -8}}))};
    case 3: {
        Seq hole = {xy(1, 1), xy(1, 2), xy(2, 2), xy(2, 1), xy(1, 1)};
        return {seqs_row({square(0, 0, 4), hole}), null_row(), seqs_row({}), seqs_row({square(10, 10, 1)}),
                seqs_row({square(-5, -5, 2)})};
    }
    case 4: return {seq_row(line({{0, 0}, {3, 4}})), null_row(), seq_row({}), seq_row(line({{9, 9}})),
                    seq_row(line({{1, 2}, {3, 4}, {5, 6}}))};
    case 5: return {seqs_row({line({{0, 0}, {1, 1}}), line({{2, 2}, {3, 3}, {4, 4}})}), null_row(), seqs_row({}),
                    seqs_row({line({{7, 7}, {8, 9}}), {}, line({{1, 0}, {0, 1}})}), seqs_row({{}})};
    default: {
        Seq hole = {xy(1, 1), xy(1, 2), xy(2, 2), xy(2, 1), xy(1, 1)};
        return {polys_row({{square(0, 0, 4), hole}, {square(10, 0, 1)}}), null_row(), polys_row({}),
                polys_row({{}, {square(-3, -3, 1)}}), polys_row({{square(100, 100, 5)}}), polys_row({{}})};
    }
    }
}
std::vector<std::vector<uint8_t>> reference_rows(const std::vector<Row>& rows, uint32_t family, uint32_t dim,
                                                 bool ewkb = false, int32_t srid = 0, size_t first = 0,
                                                 size_t count = SIZE_MAX, bool big = false) {
    std::vector<std::vector<uint8_t>> out;
    for (size_t i = first; i < rows.size() && i - first < count; ++i)
        out.push_back(reference_wkb(rows[i], family, dim, ewkb, srid, big));
    return out;
}

void family_dimension_matrix(cugeo_geometry_cuda_context* context) {
    uint64_t version = 100;
    for (uint32_t family = 1; family <= 6; ++family) {
        for (uint32_t dim = CUGEO_GEOMETRY_CUDA_XY; dim <= CUGEO_GEOMETRY_CUDA_XYZM; ++dim) {
            const auto what = label(family, dim);
            const auto rows = rows_of(family);
            Options o; o.family = family; o.dimension = dim;
            auto col = build(rows, o);
            const int32_t srid = family % 2 ? 4326 : 0;
            cugeo_geometry_cuda_geometry* g = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, ++version, srid);
            uint32_t expected_mask = 0; uint64_t nulls = 0, empties = 0;
            for (const auto& r : rows) {
                expected_mask |= type_bit(r, family, dim); nulls += !r.valid;
                empties += r.valid && !reference_bbox(r, family);
            }

            // ISO WKB, Int64 and Int32 offsets, whole geometry and a range.
            auto iso = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
            expect(extension_name(iso->schema) == "geoarrow.wkb", what + ": WKB extension");
            expect_rows(wkb_rows(*iso), reference_rows(rows, family, dim), what + " ISO WKB");
            expect(iso->info.rows == rows.size() && iso->info.null_count == nulls && iso->info.empty_count == empties &&
                   iso->info.type_mask == expected_mask && std::isnan(iso->info.bounds[0]), what + ": WKB info");
            auto narrow = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS);
            expect(std::string(narrow->schema.format) == "z", what + ": Int32 WKB format");
            expect_rows(wkb_rows(*narrow), reference_rows(rows, family, dim), what + " ISO WKB Int32");
            auto range = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 1, rows.size() - 2);
            expect_rows(wkb_rows(*range), reference_rows(rows, family, dim, false, 0, 1, rows.size() - 2), what + " WKB range");

            // EWKB carries the column SRID on the root only.
            auto ewkb = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB);
            expect(extension_name(ewkb->schema).empty(), what + ": EWKB has no geoarrow extension");
            expect_rows(wkb_rows(*ewkb), reference_rows(rows, family, dim, true, srid), what + " EWKB");

            // Big-endian (XDR) ISO WKB and EWKB, and a big-endian range.
            constexpr uint32_t big = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN;
            auto xdr = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, big);
            expect(extension_name(xdr->schema) == "geoarrow.wkb", what + ": XDR WKB extension");
            expect(xdr->info.payload_bytes == iso->info.payload_bytes, what + ": XDR WKB payload");
            expect_rows(wkb_rows(*xdr), reference_rows(rows, family, dim, false, 0, 0, SIZE_MAX, true),
                        what + " XDR ISO WKB");
            auto xdr_ewkb = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,
                                      big | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS);
            expect_rows(wkb_rows(*xdr_ewkb), reference_rows(rows, family, dim, true, srid, 0, SIZE_MAX, true),
                        what + " XDR EWKB Int32");
            auto xdr_range = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, big, 1, rows.size() - 2);
            expect_rows(wkb_rows(*xdr_range), reference_rows(rows, family, dim, false, 0, 1, rows.size() - 2, true),
                        what + " XDR WKB range");

            // Native GeoArrow export, re-imported, re-exported as WKB.
            auto native = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW);
            expect(extension_name(native->schema) == extension_of(family), what + ": GeoArrow extension");
            expect(std::string(native->schema.format) == (family == 1 ? "+s" : "+L"), what + ": GeoArrow format");
            cugeo_geometry_cuda_geometry* again = import_arrow(context, &native->schema, &native->array, CUGEO_GEOMETRY_CUDA_ANY, ++version, srid);
            const auto gi = info_of(context, g), ai = info_of(context, again);
            expect(ai.rows == gi.rows && ai.parts == gi.parts && ai.rings == gi.rings && ai.vertices == gi.vertices &&
                   ai.empty_parts == gi.empty_parts && ai.family_mask == gi.family_mask && ai.axes_mask == gi.axes_mask,
                   what + ": GeoArrow round-trip extent");
            auto reencoded = export_of(context, again, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
            expect_rows(wkb_rows(*reencoded), reference_rows(rows, family, dim), what + " GeoArrow round trip");
            cugeo_geometry_cuda_geometry_release(again);
            // Int32 native offsets and a range import back too.
            auto native32 = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS, 1,
                                      rows.size() - 1);
            again = import_arrow(context, &native32->schema, &native32->array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
            reencoded = export_of(context, again, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
            expect_rows(wkb_rows(*reencoded), reference_rows(rows, family, dim, false, 0, 1), what + " GeoArrow Int32 range");
            cugeo_geometry_cuda_geometry_release(again);

            // Per-row bbox.
            auto box = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX);
            expect(std::string(box.get()->schema.format) == "+s" && box->schema.n_children == 4, what + ": bbox schema");
            const auto& ba = box->array.array;
            const auto valid = validity_of(ba);
            std::array<std::vector<double>, 4> children;
            for (int k = 0; k < 4; ++k) {
                expect(ba.children[k]->buffers[0] == ba.buffers[0], what + ": bbox child bitmap shared");
                children[size_t(k)] = download<double>(ba.children[k]->buffers[1], rows.size());
            }
            std::array<double, 4> total{INFINITY, INFINITY, -INFINITY, -INFINITY}; bool any = false;
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto want = reference_bbox(rows[i], family);
                expect(valid[i] == bool(want), what + ": bbox validity row " + std::to_string(i));
                for (int k = 0; k < 4; ++k)
                    expect(children[size_t(k)][i] == (want ? (*want)[size_t(k)] : 0.0), what + ": bbox value row " + std::to_string(i));
                if (want) {
                    any = true;
                    for (int k = 0; k < 2; ++k) total[size_t(k)] = std::min(total[size_t(k)], (*want)[size_t(k)]);
                    for (int k = 2; k < 4; ++k) total[size_t(k)] = std::max(total[size_t(k)], (*want)[size_t(k)]);
                }
            }
            expect(any, what + ": fixture has a nonempty row");
            for (int k = 0; k < 4; ++k) expect(box->info.bounds[k] == total[size_t(k)], what + ": bbox bounds");

            // WKB export -> the WKB decoder (through geoarrow.wkb import) ->
            // WKB export: every family and dimension reads back unchanged.
            {
                cugeo_geometry_cuda_geometry* back = import_arrow(context, &iso->schema, &iso->array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
                const auto bi = info_of(context, back);
                // The WKB decoder lays NULL rows out as XY, and axes_mask is
                // the union of every row's dimension.
                const uint32_t axes = gi.axes_mask | (nulls ? uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) : 0u);
                // ISO WKB writes no member of an EMPTY Multi row, so its
                // ringless parts do not reach the decoder.
                uint64_t unwritten = 0;
                for (const auto& row : rows) {
                    if (!row.valid || family < 4) continue;
                    const auto members = imported_members(row, family);
                    if (std::all_of(members.begin(), members.end(), [](const Poly& m) { return m.empty(); }))
                        unwritten += members.size();
                }
                const uint32_t present_family = 1u << (family - 1), present_axes = 1u << dim;
                expect(gi.present_family_mask == present_family && gi.present_axes_mask == present_axes &&
                           bi.present_family_mask == present_family && bi.present_axes_mask == present_axes,
                       what + ": present-row masks");
                expect(bi.rows == gi.rows && bi.parts == gi.parts - unwritten &&
                       bi.empty_parts == gi.empty_parts - unwritten &&
                       bi.rings == gi.rings && bi.vertices == gi.vertices && bi.family_mask == gi.family_mask &&
                       bi.axes_mask == axes,
                       what + ": WKB decoder round-trip extent");
                auto rewritten = export_of(context, back, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
                expect_rows(wkb_rows(*rewritten), reference_rows(rows, family, dim), what + " WKB decoder round trip");
                cugeo_geometry_cuda_geometry_release(back);
            }
            cugeo_geometry_cuda_geometry_release(g);
        }
    }
    std::cout << "family x dimension matrix PASS\n";
}

// Families mixed by row and dimensions mixed by row. Host upload builds them;
// it admits LineString, Polygon and MultiPolygon rows only, so the
// LineString + MultiLineString promotion reads its source through the WKB
// decoder.
void mixed(cugeo_geometry_cuda_context* context) {
    const Seq hole = {xy(1, 1), xy(1, 2), xy(2, 2), xy(2, 1), xy(1, 1)};
    const std::vector<Row> rows = {seq_row(line({{0, 0}, {1, 1}})), seqs_row({square(0, 0, 4), hole}), null_row(),
                                   polys_row({{square(5, 5, 1)}, {square(7, 7, 1)}}), seqs_row({}), seq_row({})};
    const std::vector<uint32_t> families = {2, 3, 3, 6, 3, 2};
    const std::vector<uint32_t> dims = {CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XYZM, CUGEO_GEOMETRY_CUDA_XYM, CUGEO_GEOMETRY_CUDA_XYZ};
    auto* g = upload_mixed(context, rows, families, dims, CUGEO_GEOMETRY_CUDA_REGION, 500, 3857);
    auto wkb = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
    std::vector<std::vector<uint8_t>> want, want_ewkb; uint32_t mask = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        want.push_back(reference_wkb(rows[i], families[i], dims[i]));
        want_ewkb.push_back(reference_wkb(rows[i], families[i], dims[i], true, 3857));
        mask |= type_bit(rows[i], families[i], dims[i]);
    }
    expect_rows(wkb_rows(*wkb), want, "mixed WKB");
    expect(wkb->info.type_mask == mask, "mixed type mask");
    expect_rows(wkb_rows(*export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB)), want_ewkb, "mixed EWKB");
    auto rejected = try_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW);
    expect(rejected->status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && rejected->schema.release == nullptr, "mixed families reject GeoArrow");
    cugeo_geometry_cuda_geometry_release(g);

    // One dimension: Polygon with MultiPolygon exports as MultiPolygon. In
    // the row model a Polygon row is exactly a one-member MultiPolygon row
    // (an EMPTY Polygon a MultiPolygon with one empty, omitted, member).
    const std::vector<Row> areal = {seqs_row({square(0, 0, 4), hole}), polys_row({{square(5, 5, 1)}, {square(7, 7, 1)}}),
                                    null_row(), seqs_row({})};
    auto* areal_g = upload_mixed(context, areal, {3, 6, 3, 3}, std::vector<uint32_t>(areal.size(), CUGEO_GEOMETRY_CUDA_XYZ),
                                 CUGEO_GEOMETRY_CUDA_REGION, 511);
    auto native = export_of(context, areal_g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW);
    expect(extension_name(native->schema) == "geoarrow.multipolygon", "Polygon + MultiPolygon exports MultiPolygon");
    auto* again = import_arrow(context, &native->schema, &native->array, CUGEO_GEOMETRY_CUDA_ANY, 512);
    expect_rows(wkb_rows(*export_of(context, again, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)), reference_rows(areal, 6, CUGEO_GEOMETRY_CUDA_XYZ),
                "promoted GeoArrow round trip");
    cugeo_geometry_cuda_geometry_release(again); cugeo_geometry_cuda_geometry_release(areal_g);

    // One dimension: LineString with MultiLineString, decoded from WKB,
    // exports as MultiLineString; a LineString row is a one-member
    // MultiLineString row (an EMPTY LineString has no member).
    const std::vector<Row> linear = {seq_row(line({{0, 0}, {1, 1}, {2, 3}})),
                                     seqs_row({line({{5, 5}, {6, 7}}), line({{8, 8}, {9, 9}, {10, 8}})}),
                                     null_row(), seq_row({}), seqs_row({line({{-1, -1}, {-2, -3}})})};
    const std::vector<uint32_t> linear_families = {2, 5, 2, 2, 5};
    std::vector<std::vector<uint8_t>> linear_wkb; std::vector<bool> linear_valid;
    for (size_t i = 0; i < linear.size(); ++i) {
        linear_wkb.push_back(linear[i].valid ? reference_wkb(linear[i], linear_families[i], CUGEO_GEOMETRY_CUDA_XYZ) : std::vector<uint8_t>{});
        linear_valid.push_back(linear[i].valid);
    }
    auto linear_col = wkb_column(linear_wkb, linear_valid);
    auto* linear_g = import_arrow(context, linear_col->schema, &linear_col->device_array, CUGEO_GEOMETRY_CUDA_ANY, 520);
    expect_rows(wkb_rows(*export_of(context, linear_g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)), linear_wkb,
                "LineString + MultiLineString WKB round trip");
    auto linear_native = export_of(context, linear_g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW);
    expect(extension_name(linear_native->schema) == "geoarrow.multilinestring",
           "LineString + MultiLineString exports MultiLineString");
    auto* linear_again = import_arrow(context, &linear_native->schema, &linear_native->array, CUGEO_GEOMETRY_CUDA_ANY, 521);
    expect_rows(wkb_rows(*export_of(context, linear_again, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)), reference_rows(linear, 5, CUGEO_GEOMETRY_CUDA_XYZ),
                "promoted MultiLineString GeoArrow round trip");
    cugeo_geometry_cuda_geometry_release(linear_again); cugeo_geometry_cuda_geometry_release(linear_g);

    // Mixed dimensions encode per row but reject a single GeoArrow type.
    const std::vector<Row> lines = {seq_row(line({{0, 0}, {1, 1}})), seq_row(line({{2, 2}, {3, 3}}))};
    auto* dims_g = upload_mixed(context, lines, {2, 2}, {CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XYM}, CUGEO_GEOMETRY_CUDA_REGION, 530);
    expect_rows(wkb_rows(*export_of(context, dims_g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)),
                {reference_wkb(lines[0], 2, CUGEO_GEOMETRY_CUDA_XY), reference_wkb(lines[1], 2, CUGEO_GEOMETRY_CUDA_XYM)}, "mixed-dimension WKB");
    expect(try_export(context, dims_g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW)->status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
           "mixed dimensions reject GeoArrow");
    cugeo_geometry_cuda_geometry_release(dims_g);
    std::cout << "mixed families and dimensions PASS\n";
}

// A declared GeoArrow type (the descriptor's geometry_type, ISO WKB code)
// fixes the exported type: a matching column exports as declared, LineString
// rows under a declared MultiLineString and Polygon rows under a declared
// MultiPolygon export as one-part Multi rows, any other row fails with
// CUGEO_GEOMETRY_CUDA_UNSUPPORTED, and zero-row and all-NULL ranges take the declared type.
void declared(cugeo_geometry_cuda_context* context) {
    static const char* extension[] = {"", "geoarrow.point", "geoarrow.linestring", "geoarrow.polygon",
                                      "geoarrow.multipoint", "geoarrow.multilinestring", "geoarrow.multipolygon"};
    uint64_t version = 900;
    for (uint32_t dim = CUGEO_GEOMETRY_CUDA_XY; dim <= CUGEO_GEOMETRY_CUDA_XYZM; ++dim)
        for (uint32_t family = 1; family <= 6; ++family) {
            const auto rows = rows_of(family);
            Options o; o.family = family; o.dimension = dim;
            auto col = build(rows, o);
            auto* g = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
            const auto what = "declared " + label(family, dim);
            const uint32_t promoted = family == 2 ? 5 : family == 3 ? 6 : family;
            for (uint32_t target : {family, promoted}) {
                auto native = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 0, UINT64_MAX, target + 1000 * dim);
                expect(extension_name(native->schema) == extension[target], what + " as " + family_name(target));
                auto* again = import_arrow(context, &native->schema, &native->array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
                expect_rows(wkb_rows(*export_of(context, again, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)),
                            reference_rows(rows, target, dim), what + " as " + family_name(target) + " round trip");
                cugeo_geometry_cuda_geometry_release(again);
            }
            for (uint32_t other_family = 1; other_family <= 6; ++other_family)
                for (uint32_t other_dim = CUGEO_GEOMETRY_CUDA_XY; other_dim <= CUGEO_GEOMETRY_CUDA_XYZM; ++other_dim) {
                    if (other_dim == dim && (other_family == family || other_family == promoted)) continue;
                    auto rejected = try_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 0, UINT64_MAX,
                                               other_family + 1000 * other_dim);
                    expect(rejected->status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && rejected->schema.release == nullptr,
                           what + " refuses " + label(other_family, other_dim));
                }
            cugeo_geometry_cuda_geometry_release(g);
        }

    // Zero rows and all-NULL rows take the declared type, whatever the
    // geometry's own family and axes.
    Options regions; regions.family = 3;
    auto nulls = build({null_row(), null_row(), null_row()}, regions);
    auto* all_null = import_arrow(context, nulls->schema, &nulls->device_array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
    for (uint32_t declared_type : {2u, 3u, 1005u, 3006u}) {
        auto native = export_of(context, all_null, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 0, UINT64_MAX, declared_type);
        expect(extension_name(native->schema) == extension[declared_type % 1000] &&
                   native->array.array.length == 3 && native->array.array.null_count == 3,
               "all-NULL range takes declared type " + std::to_string(declared_type));
        auto empty = export_of(context, all_null, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 1, 0, declared_type);
        expect(extension_name(empty->schema) == extension[declared_type % 1000] && empty->array.array.length == 0,
               "zero-row range takes declared type " + std::to_string(declared_type));
    }
    auto region_point = export_of(context, all_null, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 0, UINT64_MAX, 1);
    expect(extension_name(region_point->schema) == "geoarrow.point" && region_point->array.array.length == 3 &&
               region_point->array.array.null_count == 3,
           "all-NULL region range takes the declared Point");
    cugeo_geometry_cuda_geometry_release(all_null);
    auto points = build({null_row()}, Options{});
    auto* null_points = import_arrow(context, points->schema, &points->device_array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
    auto point_z = export_of(context, null_points, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 0, UINT64_MAX, 1001);
    expect(extension_name(point_z->schema) == "geoarrow.point" && point_z->schema.n_children == 3,
           "all-NULL Point range takes the declared dimension");
    expect(try_export(context, null_points, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 0, UINT64_MAX, 3)->status ==
               CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "declared Polygon over a Point geometry");
    cugeo_geometry_cuda_geometry_release(null_points);
    std::cout << "declared GeoArrow types PASS\n";
}

// Point rows of a column the WKB decoder lays out as regions (a LineString
// row first and last) export as geoarrow.point, undeclared and declared, at
// every dimension: one coordinate per row from the row's own vertex, NaN
// for EMPTY, NULL rows null. A range or declared type that holds the
// LineString rows mixes families and is CUGEO_GEOMETRY_CUDA_UNSUPPORTED.
void region_points(cugeo_geometry_cuda_context* context) {
    uint64_t version = 1500;
    const std::vector<Row> points = {point(1, 2), null_row(), empty_point(), point(-3.5, 7.25), null_row(),
                                     point(1e300, -1e-300), point(0, -0.0)};
    for (uint32_t dim = CUGEO_GEOMETRY_CUDA_XY; dim <= CUGEO_GEOMETRY_CUDA_XYZM; ++dim) {
        const auto what = "region-layout " + label(1, dim);
        std::vector<Row> rows = {seq_row(line({{0, 0}, {1, 1}, {2, 0}}))};
        rows.insert(rows.end(), points.begin(), points.end());
        rows.push_back(seq_row(line({{5, 5}, {6, 7}})));
        std::vector<std::vector<uint8_t>> records; std::vector<bool> valid;
        for (size_t i = 0; i < rows.size(); ++i) {
            const uint32_t family = i == 0 || i + 1 == rows.size() ? 2 : 1;
            records.push_back(reference_wkb(rows[i], family, dim)); valid.push_back(rows[i].valid);
        }
        auto col = wkb_column(records, valid);
        auto* g = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
        expect(info_of(context, g).family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING),
               what + ": decoded as a Point and LineString region column");
        const uint64_t first = 1, count = points.size();
        const unsigned ordinates = dim == CUGEO_GEOMETRY_CUDA_XY ? 2 : dim == CUGEO_GEOMETRY_CUDA_XYZM ? 4 : 3;
        for (uint32_t declared_type : {0u, 1 + 1000 * dim}) {
            const auto as = what + (declared_type ? " declared" : " undeclared");
            auto native = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, first, count, declared_type);
            const auto& a = native->array.array;
            expect(extension_name(native->schema) == "geoarrow.point" && std::string(native->schema.format) == "+s" &&
                       native->schema.n_children == int64_t(ordinates) && a.length == int64_t(count) &&
                       a.n_children == int64_t(ordinates),
                   as + ": geoarrow.point with one coordinate per row");
            const auto rows_valid = validity_of(a);
            for (unsigned k = 0; k < ordinates; ++k) {
                const auto values = download<double>(a.children[k]->buffers[1], count);
                const unsigned slot = dim == CUGEO_GEOMETRY_CUDA_XYM && k == 2 ? 3 : k;
                for (size_t i = 0; i < count; ++i) {
                    const auto& row = points[i];
                    const auto at = as + ": row " + std::to_string(i) + " ordinate " + std::to_string(k);
                    expect(rows_valid[i] == row.valid, at + " validity");
                    if (!row.valid) continue;
                    const double want = row.v[0][0][0][slot];
                    if (std::isnan(want)) { expect(std::isnan(values[i]), at + " EMPTY is NaN"); continue; }
                    uint64_t got_bits, want_bits;
                    std::memcpy(&got_bits, &values[i], 8); std::memcpy(&want_bits, &want, 8);
                    expect(got_bits == want_bits, at + " value");
                }
            }
            auto* again = import_arrow(context, &native->schema, &native->array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
            expect_rows(wkb_rows(*export_of(context, again, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)),
                        reference_rows(points, 1, dim), as + " round trip");
            cugeo_geometry_cuda_geometry_release(again);
        }
        auto nulls = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 2, 1, 1 + 1000 * dim);
        expect(extension_name(nulls->schema) == "geoarrow.point" && nulls->array.array.length == 1 &&
                   nulls->array.array.null_count == 1,
               what + ": all-NULL range takes the declared Point");
        expect(try_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW)->status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
               what + ": Point with LineString rows mixes families");
        expect(try_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 0, UINT64_MAX, 1 + 1000 * dim)->status ==
                   CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
               what + ": declared Point refuses a LineString row");
        expect(try_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, first, count, 4 + 1000 * dim)->status ==
                   CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
               what + ": declared MultiPoint refuses a Point row");
        cugeo_geometry_cuda_geometry_release(g);
    }
    std::cout << "region-layout Points PASS\n";
}

// Randomized regions large enough for multi-block row and vertex passes.
void randomized(cugeo_geometry_cuda_context* context) {
    std::mt19937_64 random(20260929);
    for (uint32_t family : {3u, 5u, 6u}) {
        std::vector<Row> rows;
        for (int i = 0; i < 6000; ++i) {
            const auto roll = random() % 20;
            if (roll == 0) { rows.push_back(null_row()); continue; }
            const double x = double(random() % 100000) / 7.0, y = -double(random() % 100000) / 3.0;
            if (family == 5) {
                Poly members;
                for (uint64_t m = 0, n = random() % 4; m < n; ++m) {
                    Seq s; for (uint64_t k = 0, len = 2 + random() % 40; k < len; ++k) s.push_back(xy(x + double(k), y + double(m)));
                    members.push_back(s);
                }
                rows.push_back(seqs_row(members));
            } else {
                std::vector<Poly> polys;
                for (uint64_t p = 0, n = family == 3 ? (roll == 1 ? 0 : 1) : random() % 4; p < n; ++p) {
                    Poly poly{square(x + 10.0 * double(p), y, 3)};
                    for (uint64_t h = 0, holes = random() % 3; h < holes; ++h) poly.push_back(square(x + 10.0 * double(p) + 1, y + 1, 0.5));
                    polys.push_back(poly);
                }
                rows.push_back(family == 3 ? seqs_row(polys.empty() ? Poly{} : polys[0]) : polys_row(polys));
            }
        }
        for (uint32_t dim : {uint32_t(CUGEO_GEOMETRY_CUDA_XY), uint32_t(CUGEO_GEOMETRY_CUDA_XYZM)}) {
            Options o; o.family = family; o.dimension = dim;
            auto col = build(rows, o);
            auto* g = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, 600 + family * 4 + dim);
            expect_rows(wkb_rows(*export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)), reference_rows(rows, family, dim),
                        "randomized " + label(family, dim));
            expect_rows(wkb_rows(*export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 1234, 3001)),
                        reference_rows(rows, family, dim, false, 0, 1234, 3001), "randomized range " + label(family, dim));
            auto box = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX, 0, 17, 5000);
            const auto xmin = download<double>(box->array.array.children[0]->buffers[1], 5000);
            const auto ymax = download<double>(box->array.array.children[3]->buffers[1], 5000);
            for (size_t i = 0; i < 5000; ++i) {
                const auto want = reference_bbox(rows[17 + i], family);
                expect(xmin[i] == (want ? (*want)[0] : 0.0) && ymax[i] == (want ? (*want)[3] : 0.0), "randomized bbox");
            }
            cugeo_geometry_cuda_geometry_release(g);
        }
    }
    std::cout << "randomized regions PASS\n";
}

using MemberCase = empty_members_wkb::Case;
// A filled region geometry of `rows` (nullopt: a NULL row), one part per
// member and one sequence per member sequence.
cugeo_geometry_cuda_geometry* fill_members(cugeo_geometry_cuda_context* context, cudaStream_t stream,
                             const std::vector<std::optional<MemberCase>>& rows, int32_t srid, uint64_t version) {
    const empty_members_wkb::Layout layout(rows);
    const auto& [coordinates, states, dimensions, families, row_parts, part_rings, ring_coordinates] = layout;
    cugeo_geometry_cuda_cuda_geometry_desc shape = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
    auto& d = shape.geometry;
    d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
    d.kind = CUGEO_GEOMETRY_CUDA_REGION; d.rows = states.size(); d.parts = part_rings.size() - 1;
    d.rings = ring_coordinates.size() - 1; d.vertices = coordinates.size() / 4; d.coordinate_stride_bytes = 32;
    d.coordinates_bytes = coordinates.size() * 8; d.states_bytes = d.dimensions_bytes = d.families_bytes = d.rows;
    d.row_parts_bytes = row_parts.size() * 8; d.part_rings_bytes = part_rings.size() * 8;
    d.ring_coordinates_bytes = ring_coordinates.size() * 8;
    d.identity = identity(version, srid);
    for (auto family : families) shape.family_mask |= 1u << (family - 1);
    for (auto dimension : dimensions) shape.axes_mask |= 1u << dimension;
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    int32_t ordinal = -1;
    check(cugeo_geometry_cuda_context_cuda_identity(context, &shape.cuda_context, &ordinal, &diagnostic), diagnostic);
    shape.device_ordinal = ordinal; shape.producer_stream = reinterpret_cast<CUstream>(stream);
    struct Source { const void* data[7]; };
    Source source{{coordinates.data(), states.data(), dimensions.data(), families.data(), row_parts.data(),
                   part_rings.data(), ring_coordinates.data()}};
    auto copy = [](void* state, const cugeo_geometry_cuda_cuda_geometry_desc* storage) {
        const auto& from = *static_cast<const Source*>(state);
        const auto& g = storage->geometry;
        const std::pair<const void*, uint64_t> to[7] = {
            {g.coordinates, g.coordinates_bytes}, {g.states, g.states_bytes}, {g.dimensions, g.dimensions_bytes},
            {g.families, g.families_bytes}, {g.row_parts, g.row_parts_bytes}, {g.part_rings, g.part_rings_bytes},
            {g.ring_coordinates, g.ring_coordinates_bytes}};
        for (int k = 0; k < 7; ++k)
            if (to[k].second && cudaMemcpyAsync(const_cast<void*>(to[k].first), from.data[k], to[k].second,
                                                cudaMemcpyDefault,
                                                reinterpret_cast<cudaStream_t>(storage->producer_stream)))
                return 99;
        return 0;
    };
    cugeo_geometry_cuda_geometry* out = nullptr; cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    check(cugeo_geometry_cuda_geometry_fill_device(context, &shape, copy, &source, &out, &stats, &diagnostic), diagnostic);
    return out;
}
// `sampled` exports each range length of one to three rows at the first and
// the last offset only.
void empty_members(cugeo_geometry_cuda_context* context, cudaStream_t stream, bool sampled) {
    const auto cases = empty_members_wkb::read(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                               "/tests/geometry/fixtures/empty-members-wkb.tsv");
    uint64_t version = 1800, checked = 0;
    for (uint32_t dim = CUGEO_GEOMETRY_CUDA_XY; dim <= CUGEO_GEOMETRY_CUDA_XYZM; ++dim) {
        std::vector<std::optional<MemberCase>> rows{std::nullopt};
        uint64_t empty_parts = 0;
        for (const auto& c : cases) {
            if (c.dimension != dim) continue;
            expect_rows({reference_members_wkb(c.members, c.family, dim, false, 0),
                         reference_members_wkb(c.members, c.family, dim, true, 0),
                         reference_members_wkb(c.members, c.family, dim, true, 4326),
                         reference_members_wkb(c.members, c.family, dim, false, 0, true),
                         reference_members_wkb(c.members, c.family, dim, true, 0, true)},
                        {c.iso, c.ewkb, c.ewkb_srid, c.iso_xdr, c.ewkb_xdr},
                        c.name + ": host encoder against PostGIS");
            if (c.family >= 4) for (const auto& m : c.members) empty_parts += m.empty();
            rows.push_back(c);
            if (rows.size() == 12) rows.push_back(std::nullopt);
        }
        rows.push_back(std::nullopt);
        expect(rows.size() > 3 && empty_parts > 0, "empty-member fixture lacks cases");
        for (int32_t srid : {0, 4326}) {
            cugeo_geometry_cuda_geometry* g = fill_members(context, stream, rows, srid, ++version);
            expect(info_of(context, g).empty_parts == empty_parts, "filled geometry empty_parts");
            const auto expect_range = [&](uint32_t flags, uint64_t first, uint64_t count) {
                const bool ewkb = flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
                const bool big = flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN;
                std::vector<std::vector<uint8_t>> want;
                uint64_t nulls = 0, empties = 0, payload = 0; uint32_t mask = 0;
                for (uint64_t i = first; i < first + count; ++i) {
                    const auto& row = rows[i];
                    // The fixture holds no SRID-4326 XDR EWKB, so that row is the
                    // host encoder's, which matches the fixture's stored bytes on
                    // every other encoding above.
                    want.push_back(!row          ? std::vector<uint8_t>{}
                                   : big && !ewkb ? row->iso_xdr
                                   : big && srid  ? reference_members_wkb(row->members, row->family, dim, true, srid, true)
                                   : big          ? row->ewkb_xdr
                                   : !ewkb        ? row->iso
                                   : srid         ? row->ewkb_srid
                                                  : row->ewkb);
                    nulls += !row; empties += row && row->empty; payload += want.back().size();
                    if (row) mask |= 1u << ((row->family - 1) * 4 + dim);
                }
                const auto what = std::string(big ? "XDR " : "") + (ewkb ? "EWKB" : "ISO WKB") + " SRID " +
                                  std::to_string(srid) +
                                  " dimension " + std::to_string(dim) + " rows [" + std::to_string(first) + ", " +
                                  std::to_string(first + count) + ")";
                auto e = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, flags, first, count);
                expect_rows(wkb_rows(*e), want, what);
                expect(e->info.rows == count && e->info.null_count == nulls && e->info.empty_count == empties &&
                       e->info.payload_bytes == payload && e->info.type_mask == mask, what + ": info");
                ++checked;
            };
            for (uint32_t flags : {0u, uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB), uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN),
                                   uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN)}) {
                expect_range(flags, 0, rows.size());
                expect_range(flags | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS, 0, rows.size());
                for (uint64_t count = 1; count <= 3; ++count)
                    for (uint64_t first = 0; first + count <= rows.size(); ++first)
                        if (!sampled || first == 0 || first + count == rows.size()) expect_range(flags, first, count);
            }
            cugeo_geometry_cuda_geometry_release(g);
        }
    }
    std::cout << "empty members PASS (" << checked << " exports)\n";
}

// Empty geometry, zero-row ranges and the Point-layout decoder route.
void edges(cugeo_geometry_cuda_context* context) {
    Options o; o.family = 3;
    auto col = build({}, o);
    auto* g = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, 700);
    for (uint32_t encoding : {1u, 2u, 3u}) {
        auto e = export_of(context, g, encoding);
        expect(e->array.array.length == 0 && e->array.array.null_count == 0, "empty geometry export");
    }
    cugeo_geometry_cuda_geometry_release(g);
    auto points = build(rows_of(1), Options{});
    g = import_arrow(context, points->schema, &points->device_array, CUGEO_GEOMETRY_CUDA_ANY, 701);
    for (uint64_t first : {0ull, 3ull, 7ull}) {
        auto e = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, first, 0);
        expect(e->array.array.length == 0 && wkb_rows(*e).empty(), "zero-row range");
    }
    // All-NULL rows.
    auto nulls = build({null_row(), null_row()}, o);
    auto* all_null = import_arrow(context, nulls->schema, &nulls->device_array, CUGEO_GEOMETRY_CUDA_ANY, 702);
    const auto ni = info_of(context, all_null);
    expect(ni.present_family_mask == 0 && ni.present_axes_mask == 0, "all-NULL import has no present row");
    auto e = export_of(context, all_null, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
    expect(e->info.null_count == 2 && e->info.type_mask == 0 && e->info.payload_bytes == 0, "all-NULL WKB");
    auto native = export_of(context, all_null, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW);
    expect(native->array.array.null_count == 2, "all-NULL GeoArrow");
    cugeo_geometry_cuda_geometry_release(all_null);
    cugeo_geometry_cuda_geometry_release(g);
    std::cout << "edges PASS\n";
}

// The ordinates of a native GeoArrow export's coordinate struct.
int64_t native_ordinates(const ArrowSchema& schema) {
    const ArrowSchema* s = &schema;
    while (std::string(s->format) != "+s") s = s->children[0];
    return s->n_children;
}
// Rows `rows` of `sources[source_of[i]]` gathered on the context's stream.
cugeo_geometry_cuda_geometry* gather_rows(cugeo_geometry_cuda_context* context, std::vector<cugeo_geometry_cuda_geometry*> sources,
                            const std::vector<uint64_t>& rows, const std::vector<uint32_t>& source_of,
                            uint64_t version, uint32_t flags = 0, cugeo_geometry_cuda_stats* stats = nullptr) {
    CUcontext native = nullptr; int32_t ordinal = 0;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &d), d);
    uint64_t* device_rows = nullptr; uint32_t* device_sources = nullptr;
    if (!rows.empty()) {
        cuda(cudaMalloc(&device_rows, rows.size() * 8));
        cuda(cudaMemcpy(device_rows, rows.data(), rows.size() * 8, cudaMemcpyHostToDevice));
    }
    if (!source_of.empty()) {
        cuda(cudaMalloc(&device_sources, source_of.size() * 4));
        cuda(cudaMemcpy(device_sources, source_of.data(), source_of.size() * 4, cudaMemcpyHostToDevice));
    }
    cugeo_geometry_cuda_cuda_geometry_gather_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_gather_desc);
    desc.count = rows.size(); desc.rows = device_rows; desc.rows_bytes = rows.size() * 8;
    desc.source_of = device_sources; desc.source_of_bytes = source_of.size() * 4; desc.flags = flags;
    cudaStream_t producer = nullptr; cuda(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    desc.identity = identity(version); desc.cuda_context = native; desc.device_ordinal = ordinal;
    desc.producer_stream = reinterpret_cast<CUstream>(producer);
    cugeo_geometry_cuda_geometry* out = nullptr;
    const auto status = cugeo_geometry_cuda_geometry_gather_device(context, sources.data(), uint32_t(sources.size()), &desc, &out,
                                                     stats, &d);
    cuda(cudaStreamSynchronize(producer)); cuda(cudaStreamDestroy(producer));
    cuda(cudaFree(device_rows)); cuda(cudaFree(device_sources));
    check(status, d);
    return out;
}

// Present-row masks: the families and dimensions of the rows that are not
// NULL, which a NULL row's stored family and XY never set, and which a gather
// of no row takes from its sources. A range without a present row exports
// GeoArrow of the type they give, Polygon XY when they are zero.
void present_rows(cugeo_geometry_cuda_context* context) {
    const auto masks = [&](cugeo_geometry_cuda_geometry* g) {
        const auto info = info_of(context, g);
        return std::make_pair(info.present_family_mask, info.present_axes_mask);
    };
    const auto native_type = [&](cugeo_geometry_cuda_geometry* g, uint64_t first, uint64_t count) {
        auto e = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, first, count);
        return std::make_pair(extension_name(e->schema), native_ordinates(e->schema));
    };
    using Type = std::pair<std::string, int64_t>;
    // A LineString NULL row beside an XYZ Polygon: the masks the rows were
    // laid out with mix families and dimensions; the present rows do not.
    auto* areas = upload_mixed(context, {null_row(), seqs_row({square(0, 0, 4)})}, {2, 3},
                               {CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XYZ}, CUGEO_GEOMETRY_CUDA_REGION, 1200);
    const auto ai = info_of(context, areas);
    expect(ai.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON) &&
               ai.axes_mask == (CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ),
           "upload: the layout masks hold the NULL row");
    expect(masks(areas) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON), uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ)),
           "upload: present masks");
    expect(native_type(areas, 0, 0) == Type{"geoarrow.polygon", 3}, "zero-row range: present masks");
    expect(native_type(areas, 0, 1) == Type{"geoarrow.polygon", 3}, "all-NULL range: present masks");
    auto* multi = upload_mixed(context, {polys_row({{square(5, 5, 1)}})}, {6}, {CUGEO_GEOMETRY_CUDA_XYZ}, CUGEO_GEOMETRY_CUDA_REGION, 1201);
    // A gather of no row keeps its sources' present rows, however they were split.
    auto* none = gather_rows(context, {areas}, {}, {}, 1202);
    expect(masks(none) == masks(areas) && native_type(none, 0, 0) == Type{"geoarrow.polygon", 3},
           "zero-row gather of one source");
    cugeo_geometry_cuda_stats both_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    auto* both = gather_rows(context, {areas, multi}, {}, {}, 1203, 0, &both_stats);
    expect(both_stats.kernel_launches == 0 && both_stats.d2h_bytes == 0 && both_stats.scalar_reads == 0,
           "zero-row gather: its present masks come from the sources' info, without a device read");
    expect(masks(both) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON),
                                         uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ)) &&
               native_type(both, 0, 0) == Type{"geoarrow.multipolygon", 3},
           "zero-row gather of two sources: their union");
    // Gathered rows that are all NULL have no present row, nor a gather of
    // none of them.
    auto* only_null = gather_rows(context, {areas, multi}, {0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW}, {0, 1}, 1204);
    expect(masks(only_null) == std::make_pair(0u, 0u) && native_type(only_null, 0, 2) == Type{"geoarrow.polygon", 2},
           "all-NULL gather: Polygon XY");
    auto* after_null = gather_rows(context, {only_null}, {}, {}, 1205);
    expect(masks(after_null) == std::make_pair(0u, 0u) && native_type(after_null, 0, 0) == Type{"geoarrow.polygon", 2},
           "zero-row gather of NULL rows: Polygon XY");
    expect(wkb_rows(*export_of(context, both, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)).empty(), "zero-row gather: no WKB row");
    // A Point-layout gather of no row keeps the dimensions of its sources'
    // Point rows, not those of their other rows.
    auto point_and_area_wkb = wkb_column({reference_wkb(point(1, 2), 1, CUGEO_GEOMETRY_CUDA_XY),
                                          reference_wkb(seqs_row({square(0, 0, 4)}), 3, CUGEO_GEOMETRY_CUDA_XYZ)},
                                         {true, true});
    auto* point_and_area =
        import_arrow(context, point_and_area_wkb->schema, &point_and_area_wkb->device_array, CUGEO_GEOMETRY_CUDA_ANY, 1209);
    expect(info_of(context, point_and_area).kind == CUGEO_GEOMETRY_CUDA_REGION &&
               masks(point_and_area) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON),
                                                       uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ)),
           "a Point XY row beside a Polygon XYZ row decodes to one region-layout source");
    // A gather of no row reads its sources' recorded masks only: no kernel,
    // no download, on every empty page.
    const auto no_work = [](const cugeo_geometry_cuda_stats& s) {
        return s.kernel_launches == 0 && s.scalar_reads == 0 && s.d2h_bytes == 0;
    };
    cugeo_geometry_cuda_stats no_point_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    auto* no_point = gather_rows(context, {point_and_area}, {}, {}, 1210, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, &no_point_stats);
    expect(no_work(no_point_stats),
           "zero-row Point gather of a source that mixes Point rows with others: no device work");
    expect(info_of(context, no_point).kind == CUGEO_GEOMETRY_CUDA_POINT &&
               masks(no_point) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT), uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY)) &&
               native_type(no_point, 0, 0) == Type{"geoarrow.point", 2},
           "zero-row Point gather: the dimensions of its sources' Point rows");
    auto area_and_point_wkb = wkb_column({reference_wkb(seqs_row({square(0, 0, 4)}), 3, CUGEO_GEOMETRY_CUDA_XY),
                                          reference_wkb(point(3, 4), 1, CUGEO_GEOMETRY_CUDA_XYZ)},
                                         {true, true});
    auto* area_and_point =
        import_arrow(context, area_and_point_wkb->schema, &area_and_point_wkb->device_array, CUGEO_GEOMETRY_CUDA_ANY, 1212);
    cugeo_geometry_cuda_stats mixed_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    auto* no_points = gather_rows(context, {point_and_area, area_and_point}, {}, {}, 1213,
                                  CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, &mixed_stats);
    expect(no_work(mixed_stats), "zero-row Point gather of two mixed sources: no device work");
    expect(masks(no_points) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT),
                                              uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ)),
           "zero-row Point gather of two mixed sources: the dimensions of both sources' Point rows");
    // Zero-row region gathers of a mixed source, as a stream's empty pages
    // make, keep its Point rows' dimensions, which a zero-row Point gather of
    // them then reports.
    std::vector<cugeo_geometry_cuda_geometry*> pages;
    for (uint64_t page = 0; page < 2; ++page) {
        cugeo_geometry_cuda_stats page_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        pages.push_back(gather_rows(context, {area_and_point}, {}, {}, 1214 + page, 0, &page_stats));
        expect(no_work(page_stats), "zero-row region gather of a mixed source: no device work");
        expect(masks(pages.back()) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON),
                                                     uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ)),
               "zero-row region gather of a mixed source: its present masks");
    }
    cugeo_geometry_cuda_stats kept_points_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    auto* kept_points = gather_rows(context, pages, {}, {}, 1216, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, &kept_points_stats);
    expect(no_work(kept_points_stats), "zero-row Point gather of zero-row gathers: no device work");
    expect(masks(kept_points) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT), uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ)) &&
               native_type(kept_points, 0, 0) == Type{"geoarrow.point", 3},
           "zero-row Point gather of zero-row gathers: the dimensions of the Point rows before them");
    // Every producer of region rows that can be Points records their
    // dimensions: an upload and a region gather of rows.
    auto* uploaded = upload_mixed(context, {seqs_row({square(0, 0, 4)}), point(5, 6)}, {3, 1},
                                  {CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XYZ}, CUGEO_GEOMETRY_CUDA_REGION, 1217);
    auto* gathered = gather_rows(context, {area_and_point}, {1, 0}, {0, 0}, 1218);
    for (auto* source : {uploaded, gathered}) {
        cugeo_geometry_cuda_stats source_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        auto* source_points = gather_rows(context, {source}, {}, {}, 1219, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, &source_stats);
        expect(no_work(source_stats) &&
                   masks(source_points) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT), uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ)),
               "zero-row Point gather of an uploaded or gathered mixed source: its Point rows' dimensions");
        cugeo_geometry_cuda_geometry_release(source_points);
    }
    auto* no_area = gather_rows(context, {areas}, {}, {}, 1211, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT);
    expect(masks(no_area) == std::make_pair(0u, 0u) && native_type(no_area, 0, 0) == Type{"geoarrow.point", 2},
           "zero-row Point gather of sources without a Point row: Point XY");
    auto* present = gather_rows(context, {areas, multi}, {0, 0}, {0, 1}, 1206);
    expect(masks(present) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON), uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ)),
           "gathered rows: their present rows only");
    // The WKB decoder: a NULL row adds XY to axes_mask but not to the present masks.
    auto iso = export_of(context, areas, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
    auto* decoded = import_arrow(context, &iso->schema, &iso->array, CUGEO_GEOMETRY_CUDA_ANY, 1207);
    expect(info_of(context, decoded).axes_mask == (CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ) &&
               masks(decoded) == std::make_pair(uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON), uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ)),
           "WKB decode: present masks");
    auto nulls = export_of(context, areas, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 0, 1);
    auto* decoded_null = import_arrow(context, &nulls->schema, &nulls->array, CUGEO_GEOMETRY_CUDA_ANY, 1208);
    expect(masks(decoded_null) == std::make_pair(0u, 0u), "WKB decode of NULL rows: no present row");
    for (auto* g : {areas, multi, none, both, point_and_area, no_point, area_and_point, no_points, pages[0],
                    pages[1], kept_points, uploaded, gathered, no_area,
                    only_null, after_null, present,
                    decoded, decoded_null})
        cugeo_geometry_cuda_geometry_release(g);
    std::cout << "present rows PASS\n";
}

void rejections(cugeo_geometry_cuda_context* context) {
    auto col = build(rows_of(2), Options{2});
    auto* g = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, 800);
    struct Case { uint32_t encoding, flags; uint64_t first, count; cugeo_geometry_cuda_status status; const char* what; uint32_t geometry_type = 0; };
    const Case cases[] = {
        {0, 0, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "encoding 0"},
        {6, 0, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "encoding 6"},
        {1, 16, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown flag"},
        {2, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "EWKB with GeoArrow"},
        {2, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "big-endian GeoArrow"},
        {3, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "big-endian bbox"},
        {4, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "big-endian order keys"},
        {3, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "EWKB with bbox"},
        {4, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "EWKB with order keys"},
        {1, 0, 6, 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "range start past the end"},
        {1, 0, 2, 4, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "range past the end"},
        {1, 0, 1, UINT64_MAX - 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "range overflow"},
        {2, 0, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "declared family 0", 1000},
        {2, 0, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "declared family 7", 7},
        {2, 0, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "declared dimension 4", 4002},
        {1, 0, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "declared type with WKB", 2},
        {3, 0, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "declared type with bbox", 2},
        {4, 0, 0, 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "declared type with order keys", 2},
    };
    for (const auto& c : cases) {
        auto e = try_export(context, g, c.encoding, c.flags, c.first, c.count, c.geometry_type);
        if (e->status != c.status)
            throw std::runtime_error(std::string("rejection ") + c.what + ": got " + std::to_string(e->status) + " " + e->message);
        expect(e->schema.release == nullptr && e->array.array.release == nullptr, std::string(c.what) + ": outputs released");
    }
    cugeo_geometry_cuda_cuda_geometry_export_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
    desc.effective_srids = nullptr; desc.effective_srids_bytes = 0;
    desc.encoding = 1; desc.row_count = 1; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    ArrowSchema schema{}; ArrowDeviceArray array{};
    expect(cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, nullptr, &array, nullptr, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "missing schema output");
    expect(cugeo_geometry_cuda_geometry_export_arrow_device(context, nullptr, &desc, &schema, &array, nullptr, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "missing geometry");
    desc.decimal_digits = 1;
    expect(cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, &schema, &array, nullptr, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "decimal digits outside WKT");
    desc.decimal_digits = 0; desc.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT;
    expect(cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, &schema, &array, nullptr, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "EWKT outside WKT");
    desc.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB; desc.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT;
    expect(cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, &schema, &array, nullptr, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "EWKB outside WKB");
    desc.flags = 0; desc.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB; desc.reserved[0] = 1;
    expect(cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, &schema, &array, nullptr, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "nonzero reserved word");
    cugeo_geometry_cuda_geometry_release(g);
    std::cout << "rejections PASS\n";
}

// Exports outlive the geometry and the caller's context reference, release
// independently and in any order, and moved children stay valid.
void lifetime() {
    cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes = 64ull << 20;
     options.host_output_bytes = 16ull << 20; options.output_rows = 4096;
    options.point_tile = 128; options.work_per_launch = 1024;
    cugeo_geometry_cuda_context* context = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d), d);
    const auto rows = rows_of(6);
    Options o; o.family = 6;
    auto col = build(rows, o);
    auto* g = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, 900);
    auto wkb = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
    auto native = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW);
    auto box = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX);
    cugeo_geometry_cuda_geometry_release(g);
    // Move the bbox xmin child out, then release its parent first.
    ArrowArray moved = *box->array.array.children[0]; box->array.array.children[0]->release = nullptr;
    box->array.array.release(&box->array.array);
    // Schemas carry no device state and release first here.
    native->schema.release(&native->schema);
    cugeo_geometry_cuda_context_release(context); // exports still hold the context
    expect_rows(wkb_rows(*wkb), reference_rows(rows, 6, CUGEO_GEOMETRY_CUDA_XY), "WKB after geometry and context release");
    const auto xmin = download<double>(moved.buffers[1], rows.size());
    expect(xmin[0] == 0.0, "moved bbox child after parent release");
    moved.release(&moved);
    expect(moved.release == nullptr, "moved child released");
    native.reset(); wkb.reset(); box.reset(); // the last export releases the context
    std::cout << "lifetime PASS\n";
}

// The device words of one stream-ordered import and WKB export: the import's
// failure word, then CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS outcome words.
struct StreamWords {
    uint64_t* device = nullptr;
    // cudaMemset runs on the legacy stream, which the calls' streams need
    // not wait for.
    StreamWords() {
        cuda(cudaMalloc(&device, 4 * sizeof(uint64_t)));
        cuda(cudaMemset(device, 0xff, 4 * sizeof(uint64_t)));
        cuda(cudaDeviceSynchronize());
    }
    StreamWords(const StreamWords&) = delete;
    StreamWords& operator=(const StreamWords&) = delete;
    ~StreamWords() { cudaFree(device); }
    uint64_t* failure() const { return device; }
    uint64_t* outcome() const { return device + 1; }
    std::array<uint64_t, 4> read(cudaStream_t stream) const {
        std::array<uint64_t, 4> host{};
        cuda(cudaMemcpyAsync(host.data(), device, sizeof(host), cudaMemcpyDeviceToHost, stream));
        cuda(cudaStreamSynchronize(stream));
        return host;
    }
};
cugeo_geometry_cuda_status ordered_import(cugeo_geometry_cuda_context* context, const Column& col, uint64_t version, int32_t srid,
                            cudaStream_t stream, uint64_t* failure, cugeo_geometry_cuda_geometry** out, std::string* message = nullptr) {
    cugeo_geometry_cuda_cuda_geoarrow_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
    desc.kind = CUGEO_GEOMETRY_CUDA_ANY; desc.schema = col.schema; desc.array = &col.device_array; desc.identity = identity(version, srid);
    desc.stream = reinterpret_cast<CUstream>(stream); desc.failure = failure;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    *out = nullptr;
    const auto status = cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, out, nullptr, &d);
    if (message) *message = d.message;
    expect((status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (*out != nullptr), "stream-ordered import output/status agreement");
    return status;
}
cugeo_geometry_cuda_geometry* ordered_geometry(cugeo_geometry_cuda_context* context, const Column& col, uint64_t version, int32_t srid,
                                 cudaStream_t stream, uint64_t* failure) {
    cugeo_geometry_cuda_geometry* g = nullptr; std::string message;
    if (ordered_import(context, col, version, srid, stream, failure, &g, &message))
        throw std::runtime_error("stream-ordered import refused: " + message);
    return g;
}
std::unique_ptr<Export> ordered_export(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g, uint32_t flags, uint64_t count,
                                       cudaStream_t stream, uint64_t* outcome,
                                       uint32_t encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, uint64_t first = 0,
                                       const int32_t* effective_srids = nullptr, uint64_t effective_srids_bytes = 0) {
    auto out = std::make_unique<Export>();
    cugeo_geometry_cuda_cuda_geometry_export_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
    desc.effective_srids = nullptr; desc.effective_srids_bytes = 0;
    desc.encoding = encoding; desc.flags = flags; desc.row_count = count; desc.first_row = first;
    desc.effective_srids = effective_srids; desc.effective_srids_bytes = effective_srids_bytes;
    desc.stream = reinterpret_cast<CUstream>(stream); desc.outcome = outcome;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    out->status = cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, &out->schema, &out->array, &out->info,
                                                     &out->stats, &d);
    out->message = d.message;
    expect((out->status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out->schema.release != nullptr && out->array.array.release != nullptr),
           "stream-ordered export output/status agreement");
    return out;
}
// Rows of a stream-ordered WKB export the stream has passed, with the NULL
// count and payload bytes of its outcome words.
std::vector<std::vector<uint8_t>> ordered_rows(const Export& e, uint64_t nulls, uint64_t payload_bytes) {
    const auto& a = e.array.array;
    const std::string format = e.schema.format;
    expect(format == "Z" || format == "z", "stream-ordered WKB format");
    expect(a.n_buffers == 3 && a.offset == 0 && a.null_count == -1 && a.buffers[0], "stream-ordered WKB buffers");
    const bool large = format == "Z";
    std::vector<int64_t> offsets(size_t(a.length) + 1);
    if (large) offsets = download<int64_t>(a.buffers[1], uint64_t(a.length) + 1);
    else { auto narrow = download<int32_t>(a.buffers[1], uint64_t(a.length) + 1); std::copy(narrow.begin(), narrow.end(), offsets.begin()); }
    expect(offsets[0] == 0 && uint64_t(offsets.back()) == payload_bytes, "stream-ordered WKB payload extent");
    const auto base = reinterpret_cast<uintptr_t>(e.info.allocation_base);
    expect(reinterpret_cast<uintptr_t>(a.buffers[2]) + payload_bytes <= base + e.info.allocation_bytes,
           "stream-ordered WKB payload within its allocation");
    const auto payload = download<uint8_t>(a.buffers[2], payload_bytes);
    const auto bits = download<uint8_t>(a.buffers[0], (uint64_t(a.length) + 7) / 8);
    uint64_t counted = 0;
    std::vector<std::vector<uint8_t>> rows;
    for (size_t i = 0; i < size_t(a.length); ++i) {
        const bool valid = (bits[i / 8] >> (i % 8)) & 1;
        counted += !valid;
        expect(offsets[i] <= offsets[i + 1] && (valid || offsets[i] == offsets[i + 1]), "stream-ordered WKB offsets");
        rows.emplace_back(payload.begin() + offsets[i], payload.begin() + offsets[i + 1]);
    }
    expect(counted == nulls, "stream-ordered WKB NULL count");
    return rows;
}
void CUDART_CB hold_stream(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }
// A device allocator whose every allocation holds 0xa5 bytes, in stream order,
// before the provider's work on it.
cugeo_geometry_cuda_status sentinel_allocate(void*, uint64_t bytes, uint64_t, CUstream_st* stream, void** out) {
    const auto s = reinterpret_cast<cudaStream_t>(stream);
    const auto allocated = cudaMallocAsync(out, bytes, s);
    if (allocated != cudaSuccess) {
        *out = nullptr;
        return allocated == cudaErrorMemoryAllocation ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
    }
    return cudaMemsetAsync(*out, 0xa5, bytes, s) == cudaSuccess ? CUGEO_GEOMETRY_CUDA_SUCCESS : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
}
void sentinel_deallocate(void*, void* pointer, uint64_t, uint64_t, CUstream_st* stream) {
    cudaFreeAsync(pointer, reinterpret_cast<cudaStream_t>(stream));
}

void stream_ordered(cugeo_geometry_cuda_context* context) {
    cudaStream_t stream = nullptr, consumer = nullptr;
    cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    uint64_t version = 2000;
    for (uint32_t family = 1; family <= 6; ++family) {
        for (uint32_t dim : {uint32_t(CUGEO_GEOMETRY_CUDA_XY), uint32_t(CUGEO_GEOMETRY_CUDA_XYZM)}) {
            const auto what = "stream-ordered " + label(family, dim);
            const auto rows = rows_of(family);
            Options o; o.family = family; o.dimension = dim;
            auto col = build(rows, o);
            const int32_t srid = family % 2 ? 4326 : 0;
            uint64_t nulls = 0;
            for (const auto& r : rows) nulls += !r.valid;
            StreamWords iso_words, ewkb_words, narrow_words;
            cugeo_geometry_cuda_geometry* g = ordered_geometry(context, *col, ++version, srid, stream, iso_words.failure());
            {
                cugeo_geometry_cuda_geometry_info gi = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
                expect(cugeo_geometry_cuda_geometry_get_info(context, g, &gi, &d) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED, what + ": pending geometry info refused");
                expect(try_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 0, rows.size())->status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                       what + ": pending geometry blocking export refused");
                auto native = ordered_export(context, g, 0, rows.size(), stream, iso_words.outcome(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW);
                expect(native->status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED, what + ": stream-ordered GeoArrow export refused");
            }
            auto iso = ordered_export(context, g, 0, rows.size(), stream, iso_words.outcome());
            auto ewkb = ordered_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, rows.size(), stream, ewkb_words.outcome());
            auto narrow = ordered_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS, rows.size(), stream,
                                         narrow_words.outcome());
            // Each export holds the geometry.
            cugeo_geometry_cuda_geometry_release(g);
            for (const auto* e : {iso.get(), ewkb.get(), narrow.get()}) {
                if (e->status) throw std::runtime_error(what + ": stream-ordered export failed: " + e->message);
                expect(e->array.array.null_count == -1 && e->array.sync_event != nullptr &&
                       e->array.device_type == ARROW_DEVICE_CUDA && e->array.device_id == 0, what + ": export device array");
                expect(e->info.rows == rows.size() && e->info.payload_bytes == 0 && e->info.null_count == 0 &&
                       e->info.type_mask == 0 && std::isnan(e->info.bounds[0]) && e->info.allocation_bytes > 0,
                       what + ": export info");
            }
            // The consumer stream reads after sync_event, not after the caller's stream.
            cuda(cudaStreamWaitEvent(consumer, *static_cast<cudaEvent_t*>(iso->array.sync_event), 0));
            const auto iso_read = iso_words.read(consumer);
            expect(iso_read[0] == 0 && iso_read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == 0 &&
                   iso_read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT] == nulls, what + ": ISO outcome words");
            expect_rows(ordered_rows(*iso, nulls, iso_read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES]),
                        reference_rows(rows, family, dim), what + " ISO WKB");
            cuda(cudaStreamSynchronize(stream));
            const auto ewkb_read = ewkb_words.read(stream), narrow_read = narrow_words.read(stream);
            expect(ewkb_read[1] == 0 && narrow_read[1] == 0, what + ": EWKB and Int32 failure words");
            expect_rows(ordered_rows(*ewkb, nulls, ewkb_read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES]),
                        reference_rows(rows, family, dim, true, srid), what + " EWKB");
            expect(std::string(narrow->schema.format) == "z", what + ": Int32 WKB format");
            expect_rows(ordered_rows(*narrow, nulls, narrow_read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES]),
                        reference_rows(rows, family, dim), what + " ISO WKB Int32");
            cugeo_geometry_cuda_geometry* blocking_geometry = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY,
                                                             ++version, srid);
            auto blocking = try_export(context, blocking_geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
            cugeo_geometry_cuda_geometry_release(blocking_geometry);
            if (blocking->status) throw std::runtime_error(what + ": blocking export failed: " + blocking->message);
            std::cout << "geometry_export: " << what << ": " << iso->stats.kernel_launches
                      << " launches stream-ordered, " << blocking->stats.kernel_launches << " blocking\n";
            expect(iso->stats.kernel_launches == blocking->stats.kernel_launches && iso->stats.scalar_reads == 0 &&
                   iso->stats.primitive_calls == blocking->stats.primitive_calls,
                   what + ": the stream-ordered export launches what the blocking export does and reads nothing");
        }
    }

    // Import row failures: the blocking import's status and message, from
    // the import's failure word and from the export's. Offsets that decrease
    // between rows, or under a NULL row, make the scanned totals exceed the
    // outputs the child lengths size; the import then writes within them
    // (the memcheck variant checks it). The export writes no offset or
    // payload byte of a failed import.
    {
        struct Failing { std::string what; std::unique_ptr<Column> col; };
        std::vector<Failing> cases;
        Options polygon; polygon.family = 3;
        const auto open_ring = line({{0, 0}, {1, 0}, {1, 1}, {0, 1}});
        cases.push_back({"an unclosed ring", build({seqs_row({square(0, 0, 1)}), seqs_row({open_ring})}, polygon)});
        const auto overwrite = [&](const void* device, const void* host, size_t bytes) {
            cuda(cudaMemcpyAsync(const_cast<void*>(device), host, bytes, cudaMemcpyHostToDevice, stream));
            cuda(cudaStreamSynchronize(stream));
        };
        for (uint32_t family : {2u, 4u}) {
            // 64 rows of two coordinates; offsets 0,K,0,K,...,K give every
            // even row the whole coordinate child.
            Options o; o.family = family;
            std::vector<Row> rows;
            for (int i = 0; i < 64; ++i) rows.push_back(seq_row(line({{double(i), 0}, {double(i), 1}})));
            auto col = build(rows, o);
            std::vector<int32_t> offsets(rows.size() + 1);
            for (size_t j = 0; j < offsets.size(); ++j) offsets[j] = j % 2 || j == rows.size() ? 128 : 0;
            col->wait_host();
            overwrite(col->device_array.array.buffers[1], offsets.data(), offsets.size() * 4);
            cases.push_back({"offsets decreasing between " + std::string(family_name(family)) + " rows", std::move(col)});
        }
        for (uint32_t family : {3u, 6u}) {
            Options o; o.family = family;
            auto shape = [&](double x) { return family == 3 ? seqs_row({square(x, x, 1)}) : polys_row({{square(x, x, 1)}}); };
            // The last row's ring then spans every coordinate and still
            // closes, so only the offsets under the NULL row are invalid.
            auto hidden = shape(2); hidden.valid = false;
            auto col = build({shape(0), hidden, shape(0)}, o);
            const auto* rings = col->device_array.array.children[0];
            if (family == 6) rings = rings->children[0];
            const int32_t zero = 0;
            col->wait_host();
            overwrite(static_cast<const int32_t*>(rings->buffers[1]) + 2, &zero, 4);
            cases.push_back({"a ring offset decreasing under a NULL " + std::string(family_name(family)) + " row",
                             std::move(col)});
        }
        cases.push_back({"an unclosed ring before a three-coordinate ring",
                         build({seqs_row({open_ring}), seqs_row({line({{0, 0}, {1, 0}, {0, 0}})})}, polygon)});
        cugeo_geometry_cuda_device_allocator sentinel = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_allocator);
        sentinel.allocate = sentinel_allocate; sentinel.deallocate = sentinel_deallocate;
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes = 256ull << 20;
        options.host_output_bytes = 16ull << 20; options.output_rows = 4096;
        options.point_tile = 128; options.work_per_launch = 1024; options.device_allocator = &sentinel;
        cugeo_geometry_cuda_context* filled = nullptr; cugeo_geometry_cuda_diagnostic created = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &filled, &created), created);
        for (const auto& [what, col] : cases) {
            cugeo_geometry_cuda_cuda_geoarrow_desc blocking = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
            blocking.kind = CUGEO_GEOMETRY_CUDA_ANY; blocking.schema = col->schema; blocking.array = &col->device_array;
            blocking.identity = identity(++version);
            cugeo_geometry_cuda_geometry* none = nullptr; cugeo_geometry_cuda_diagnostic want = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            const auto want_status = cugeo_geometry_cuda_geometry_import_arrow_device(context, &blocking, &none, nullptr, &want);
            expect(want_status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && none == nullptr, "blocking import of " + what);
            StreamWords words;
            cugeo_geometry_cuda_geometry* g = ordered_geometry(context, *col, ++version, 0, stream, words.failure());
            auto e = ordered_export(context, g, 0, uint64_t(col->device_array.array.length), stream, words.outcome());
            cugeo_geometry_cuda_geometry_release(g);
            if (e->status) throw std::runtime_error("export of " + what + ": " + e->message);
            const auto read = words.read(stream);
            expect(read[0] != 0 && read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == read[0],
                   what + ": the export's failure word carries the import's");
            StreamWords sentinel_words;
            cugeo_geometry_cuda_geometry* sg = ordered_geometry(filled, *col, ++version, 0, stream, sentinel_words.failure());
            auto se = ordered_export(filled, sg, 0, uint64_t(col->device_array.array.length), stream,
                                     sentinel_words.outcome());
            cugeo_geometry_cuda_geometry_release(sg);
            if (se->status) throw std::runtime_error("sentinel export of " + what + ": " + se->message);
            expect(sentinel_words.read(stream)[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == read[0],
                   what + ": the sentinel context's export fails as the other");
            const auto& a = se->array.array;
            const uint64_t offsets_bytes = (uint64_t(a.length) + 1) * (std::string(se->schema.format) == "Z" ? 8 : 4);
            const uint64_t payload_bytes = reinterpret_cast<uintptr_t>(se->info.allocation_base) +
                                           se->info.allocation_bytes - reinterpret_cast<uintptr_t>(a.buffers[2]);
            for (const auto& [slot, bytes] : {std::pair{a.buffers[1], offsets_bytes}, std::pair{a.buffers[2], payload_bytes}}) {
                std::vector<uint8_t> untouched(bytes);
                cuda(cudaMemcpyAsync(untouched.data(), slot, bytes, cudaMemcpyDeviceToHost, stream));
                cuda(cudaStreamSynchronize(stream));
                expect(!untouched.empty() && std::all_of(untouched.begin(), untouched.end(), [](uint8_t b) { return b == 0xa5; }),
                       what + ": the failed export leaves its offsets and payload unwritten");
            }
            for (const uint64_t word : {read[0], read[1]}) {
                cugeo_geometry_cuda_diagnostic got = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
                const auto got_status = cugeo_geometry_cuda_stream_failure_status(word, &got);
                expect(got_status == want_status && std::string(got.message) == std::string(want.message),
                       what + ": decoded import failure: " + got.message + " want " + want.message);
            }
        }
        cugeo_geometry_cuda_context_release(filled);
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        expect(cugeo_geometry_cuda_stream_failure_status(0, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "a zero failure word decodes to success");
        expect(cugeo_geometry_cuda_stream_failure_status(~uint64_t(0xfe), &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
               "a word no call writes decodes to CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR");
    }

    // An import given no sync_event reads its input after the caller's
    // stream's earlier work: coordinates restored on the stream behind a held
    // host function.
    {
        const auto rows = rows_of(2);
        Options o; o.family = 2;
        auto col = build(rows, o);
        uint64_t nulls = 0;
        for (const auto& r : rows) nulls += !r.valid;
        col->wait_host();
        const auto& x = *col->device_array.array.children[0]->children[0];
        const size_t bytes = size_t(x.offset + x.length) * 8;
        void* saved = nullptr;
        cuda(cudaMalloc(&saved, bytes));
        cuda(cudaMemcpy(saved, x.buffers[1], bytes, cudaMemcpyDeviceToDevice));
        cuda(cudaMemset(const_cast<void*>(x.buffers[1]), 0xff, bytes)); // NaN
        StreamWords words;
        cuda(cudaLaunchHostFunc(stream, hold_stream, nullptr));
        cuda(cudaMemcpyAsync(const_cast<void*>(x.buffers[1]), saved, bytes, cudaMemcpyDeviceToDevice, stream));
        col->device_array.sync_event = nullptr;
        cugeo_geometry_cuda_geometry* g = ordered_geometry(context, *col, ++version, 0, stream, words.failure());
        auto e = ordered_export(context, g, 0, rows.size(), stream, words.outcome());
        cugeo_geometry_cuda_geometry_release(g);
        if (e->status) throw std::runtime_error("export of an import ordered after the stream: " + e->message);
        const auto read = words.read(stream);
        cuda(cudaFree(saved));
        expect(read[0] == 0 && read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == 0,
               "an import ordered after the stream's writes: failure words");
        expect_rows(ordered_rows(*e, nulls, read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES]),
                    reference_rows(rows, 2, CUGEO_GEOMETRY_CUDA_XY), "an import ordered after the stream's writes");
    }

    // The export and the geometry released while the stream is held before
    // their work: their storage outlives that work, and the words arrive.
    {
        const auto rows = rows_of(6);
        Options o; o.family = 6;
        auto col = build(rows, o);
        uint64_t nulls = 0;
        for (const auto& r : rows) nulls += !r.valid;
        StreamWords words;
        cuda(cudaLaunchHostFunc(stream, hold_stream, nullptr));
        cugeo_geometry_cuda_geometry* g = ordered_geometry(context, *col, ++version, 0, stream, words.failure());
        auto e = ordered_export(context, g, 0, rows.size(), stream, words.outcome());
        if (e->status) throw std::runtime_error("held export: " + e->message);
        e.reset();
        cugeo_geometry_cuda_geometry_release(g);
        const auto read = words.read(stream);
        auto* again = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
        auto blocking = export_of(context, again, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
        cugeo_geometry_cuda_geometry_release(again);
        expect(read[0] == 0 && read[1] == 0 && read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT] == nulls &&
               read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES] == blocking->info.payload_bytes,
               "outcome words of an export released before its work ran");
    }

    // EMPTY MultiPoint members still need one NaN Point each in the EWKB bound.
    {
        const auto cases = empty_members_wkb::read(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                                   "/tests/geometry/fixtures/empty-members-wkb.tsv");
        std::vector<std::pair<uint32_t, std::vector<std::optional<MemberCase>>>> columns;
        for (uint32_t dim : {uint32_t(CUGEO_GEOMETRY_CUDA_XY), uint32_t(CUGEO_GEOMETRY_CUDA_XYZM)}) {
            std::vector<std::optional<MemberCase>> every{std::nullopt}, ringless;
            for (const auto& c : cases)
                if (c.dimension == dim) {
                    every.push_back(c);
                    if (c.name.rfind("multipoint-every ", 0) == 0) ringless.assign(4, c);
                }
            expect(!ringless.empty(), "fixture lacks multipoint-every for dimension " + std::to_string(dim));
            columns.emplace_back(dim, std::move(every));
            columns.emplace_back(dim, std::move(ringless));
        }
        for (const auto& [dim, rows] : columns) {
            uint64_t nulls = 0;
            for (const auto& row : rows) nulls += !row;
            for (int32_t srid : {0, 4326}) {
                cugeo_geometry_cuda_geometry* g = fill_members(context, stream, rows, srid, ++version);
                for (uint32_t flags : {0u, uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB)}) {
                    const bool ewkb = flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
                    const auto what = "stream-ordered " + std::string(ewkb ? "EWKB" : "ISO WKB") + " of " +
                                      std::to_string(rows.size()) + " rows with EMPTY members, SRID " +
                                      std::to_string(srid) + " dimension " + std::to_string(dim);
                    std::vector<std::vector<uint8_t>> want;
                    for (const auto& row : rows)
                        want.push_back(!row ? std::vector<uint8_t>{} : !ewkb ? row->iso : srid ? row->ewkb_srid : row->ewkb);
                    StreamWords words;
                    auto e = ordered_export(context, g, flags, rows.size(), stream, words.outcome());
                    if (e->status) throw std::runtime_error(what + ": " + e->message);
                    const auto read = words.read(stream);
                    expect(read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == 0 && read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT] == nulls,
                           what + ": outcome words");
                    expect_rows(ordered_rows(*e, nulls, read[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES]), want, what);
                }
                cugeo_geometry_cuda_geometry_release(g);
            }
        }
    }

    // Typed rejections.
    {
        auto col = build(rows_of(2), Options{2});
        StreamWords words;
        cugeo_geometry_cuda_geometry* g = ordered_geometry(context, *col, ++version, 0, stream, words.failure());
        const uint64_t count = rows_of(2).size();
        uint64_t host_words[4] = {};
        struct Case { cudaStream_t stream; uint64_t* outcome; uint32_t encoding; cugeo_geometry_cuda_status status; const char* what; };
        const Case cases[] = {
            {stream, words.outcome(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "stream-ordered bbox"},
            {stream, words.outcome(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "stream-ordered order keys"},
            {stream, words.outcome(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "stream-ordered WKT"},
            {stream, nullptr, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "stream without outcome words"},
            {stream, reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(words.outcome()) + 4), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,
             CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "misaligned outcome words"},
            {stream, host_words, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "host outcome words"},
            {cudaStreamLegacy, words.outcome(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "legacy stream"},
        };
        for (const auto& c : cases) {
            auto e = ordered_export(context, g, 0, count, c.stream, c.outcome, c.encoding);
            if (e->status != c.status)
                throw std::runtime_error(std::string("rejection ") + c.what + ": got " + std::to_string(e->status) + " " + e->message);
        }
        cugeo_geometry_cuda_geometry_release(g);
        // A pending geometry refuses every blocking call first, so the
        // outcome words without a stream are refused on a blocking import.
        auto* settled = import_arrow(context, col->schema, &col->device_array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
        auto e = ordered_export(context, settled, 0, count, nullptr, words.outcome());
        expect(e->status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "rejection outcome words without a stream: got " +
                                                      std::to_string(e->status) + " " + e->message);
        cugeo_geometry_cuda_geometry_release(settled);
        cuda(cudaStreamSynchronize(stream));
    }
    cuda(cudaStreamDestroy(consumer));
    cuda(cudaStreamDestroy(stream));
    std::cout << "stream-ordered import and WKB export PASS\n";
}
} // namespace

// ---------------------------------------------------------------------------
// Reader layouts. Each reader's geometry exports as the ISO WKB of its input,
// the WKB decoder reads that back into the same extents and masks (both lay
// NULL rows out as XY), and a single-type column exports as native GeoArrow.
void same_extent(const cugeo_geometry_cuda_geometry_info& a, const cugeo_geometry_cuda_geometry_info& b, const std::string& what) {
    expect(a.kind == b.kind && a.rows == b.rows && a.parts == b.parts && a.rings == b.rings && a.vertices == b.vertices &&
           a.family_mask == b.family_mask && a.axes_mask == b.axes_mask, what + ": extent and masks");
}
// native_want is the WKB of the native GeoArrow round trip (want promoted to
// the Multi family of a mixed LineString/Polygon column), or empty when the
// column has no single GeoArrow type.
void reader_round_trip(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g, const std::vector<std::vector<uint8_t>>& want,
                       const std::vector<std::vector<uint8_t>>& native_want, uint64_t& version, const std::string& what) {
    auto iso = export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB);
    expect_rows(wkb_rows(*iso), want, what + " ISO WKB");
    cugeo_geometry_cuda_geometry* back = import_arrow(context, &iso->schema, &iso->array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
    same_extent(info_of(context, back), info_of(context, g), what + " WKB decoder round trip");
    expect_rows(wkb_rows(*export_of(context, back, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)), want, what + " WKB re-export");
    cugeo_geometry_cuda_geometry_release(back);
    auto native = try_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW);
    if (native_want.empty()) {
        expect(native->status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED, what + ": mixed column rejects native GeoArrow");
        return;
    }
    expect(native->status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": native GeoArrow export: " + native->message);
    cugeo_geometry_cuda_geometry* again = import_arrow(context, &native->schema, &native->array, CUGEO_GEOMETRY_CUDA_ANY, ++version);
    expect_rows(wkb_rows(*export_of(context, again, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB)), native_want, what + " GeoArrow round trip");
    cugeo_geometry_cuda_geometry_release(again);
}

template<class T> struct DeviceBytes {
    void* p = nullptr;
    DeviceBytes(const std::vector<T>& host, cudaStream_t stream) {
        cuda(cudaMalloc(&p, std::max<size_t>(1, host.size() * sizeof(T))));
        if (!host.empty()) cuda(cudaMemcpyAsync(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    ~DeviceBytes() { cudaFree(p); }
};

// WKT text of a fixture row (Multi* rows without EMPTY members, which WKT
// rejects); %.17g round-trips binary64 exactly through the WKT parser.
std::string wkt_number(double v) { char b[40]; std::snprintf(b, sizeof(b), "%.17g", v); return b; }
std::string wkt_coord(const Coord& c, uint32_t dim) {
    std::string out = wkt_number(c[0]) + " " + wkt_number(c[1]);
    if (dim == CUGEO_GEOMETRY_CUDA_XYZ || dim == CUGEO_GEOMETRY_CUDA_XYZM) out += " " + wkt_number(c[2]);
    if (dim == CUGEO_GEOMETRY_CUDA_XYM || dim == CUGEO_GEOMETRY_CUDA_XYZM) out += " " + wkt_number(c[3]);
    return out;
}
std::string wkt_seq(const Seq& s, uint32_t dim, bool wrap_points = false) {
    std::string out = "(";
    for (size_t i = 0; i < s.size(); ++i)
        out += (i ? ", " : "") + (wrap_points ? "(" + wkt_coord(s[i], dim) + ")" : wkt_coord(s[i], dim));
    return out + ")";
}
std::string wkt_poly(const Poly& p, uint32_t dim) {
    std::string out = "(";
    for (size_t i = 0; i < p.size(); ++i) out += (i ? ", " : "") + wkt_seq(p[i], dim);
    return out + ")";
}
bool has_empty_member(const Row& r, uint32_t family) {
    if (family == 5) for (const auto& s : first_poly(r)) if (s.empty()) return true;
    if (family == 6) for (const auto& p : r.v) if (p.empty()) return true;
    return false;
}
std::string wkt_of(const Row& r, uint32_t family, uint32_t dim) {
    static const char* keywords[] = {"", "POINT", "LINESTRING", "POLYGON", "MULTIPOINT", "MULTILINESTRING", "MULTIPOLYGON"};
    static const char* dims[] = {"", " Z", " M", " ZM"};
    const std::string head = std::string(keywords[family]) + dims[dim] + " ";
    switch (family) {
    case 1: {
        const auto& c = r.v[0][0][0];
        return head + (std::isnan(c[0]) ? "EMPTY" : "(" + wkt_coord(c, dim) + ")");
    }
    case 2: case 4: { const auto s = first_seq(r); return head + (s.empty() ? "EMPTY" : wkt_seq(s, dim, family == 4)); }
    case 3: case 5: { const auto p = first_poly(r); return head + (p.empty() ? "EMPTY" : wkt_poly(p, dim)); }
    default: {
        if (r.v.empty()) return head + "EMPTY";
        std::string out = "(";
        for (size_t i = 0; i < r.v.size(); ++i) out += (i ? ", " : "") + wkt_poly(r.v[i], dim);
        return head + out + ")";
    }
    }
}
cugeo_geometry_cuda_geometry* decode_wkt(cugeo_geometry_cuda_context* context, const std::vector<std::string>& text, const std::vector<bool>& valid,
                           uint32_t kind, uint64_t version, int32_t srid, cudaStream_t stream) {
    std::vector<uint8_t> chars; std::vector<int32_t> offsets{0}; std::vector<uint8_t> bits((text.size() + 7) / 8, 0);
    for (size_t i = 0; i < text.size(); ++i) {
        if (valid[i]) { chars.insert(chars.end(), text[i].begin(), text[i].end()); bits[i / 8] |= uint8_t(1u << (i % 8)); }
        offsets.push_back(int32_t(chars.size()));
    }
    DeviceBytes<uint8_t> d_chars(chars, stream), d_bits(bits, stream);
    DeviceBytes<int32_t> d_offsets(offsets, stream);
    cugeo_geometry_cuda_cuda_wkt_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkt_column_desc);
    desc.kind = kind; desc.rows = text.size(); desc.chars_bytes = chars.size();
    desc.chars = static_cast<const uint8_t*>(d_chars.p); desc.offsets = d_offsets.p; desc.offsets_bytes = offsets.size() * 4;
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP; desc.validity = static_cast<const uint8_t*>(d_bits.p);
    desc.validity_bytes = bits.size(); desc.identity = identity(version, srid);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context, &desc.cuda_context, &desc.device_ordinal, &d), d);
    desc.producer_stream = stream;  // the uploads are ordered on it
    cugeo_geometry_cuda_geometry* out = nullptr;
    check(cugeo_geometry_cuda_geometry_decode_wkt_device(context, &desc, &out, nullptr, &d), d);
    return out;
}

void wkt_layouts(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    uint64_t version = 2000;
    // One column per (family, dimension), then one region column mixing every
    // region family and dimension row by row, then a Point column mixing
    // dimensions.
    std::vector<std::string> mixed_text; std::vector<bool> mixed_valid; std::vector<std::vector<uint8_t>> mixed_want, mixed_ewkb;
    std::vector<std::string> points_text; std::vector<bool> points_valid; std::vector<std::vector<uint8_t>> points_want;
    for (uint32_t family = 1; family <= 6; ++family) {
        for (uint32_t dim = CUGEO_GEOMETRY_CUDA_XY; dim <= CUGEO_GEOMETRY_CUDA_XYZM; ++dim) {
            std::vector<std::string> text; std::vector<bool> valid; std::vector<std::vector<uint8_t>> want, ewkb;
            for (const auto& r : rows_of(family)) {
                if (has_empty_member(r, family)) continue;
                text.push_back(r.valid ? wkt_of(r, family, dim) : std::string{}); valid.push_back(r.valid);
                want.push_back(reference_wkb(r, family, dim)); ewkb.push_back(reference_wkb(r, family, dim, true, 4326));
            }
            auto& t = family == 1 ? points_text : mixed_text; auto& v = family == 1 ? points_valid : mixed_valid;
            auto& w = family == 1 ? points_want : mixed_want;
            t.insert(t.end(), text.begin(), text.end()); v.insert(v.end(), valid.begin(), valid.end());
            w.insert(w.end(), want.begin(), want.end());
            if (family != 1) mixed_ewkb.insert(mixed_ewkb.end(), ewkb.begin(), ewkb.end());
            const auto what = "WKT " + label(family, dim);
            // The explicit kind: its NULL rows add no family, so the extents
            // and masks equal the WKB decoder's CUGEO_GEOMETRY_CUDA_ANY read-back.
            auto* g = decode_wkt(context, text, valid, family == 1 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION, ++version, 4326, stream);
            reader_round_trip(context, g, want, want, version, what);
            expect_rows(wkb_rows(*export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB)), ewkb,
                        what + " EWKB");
            cugeo_geometry_cuda_geometry_release(g);
        }
    }
    auto* mixed_g = decode_wkt(context, mixed_text, mixed_valid, CUGEO_GEOMETRY_CUDA_ANY, ++version, 4326, stream);
    reader_round_trip(context, mixed_g, mixed_want, {}, version, "WKT mixed region families and dimensions");
    expect_rows(wkb_rows(*export_of(context, mixed_g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB)), mixed_ewkb,
                "WKT mixed EWKB");
    cugeo_geometry_cuda_geometry_release(mixed_g);
    auto* points_g = decode_wkt(context, points_text, points_valid, CUGEO_GEOMETRY_CUDA_ANY, ++version, 0, stream);
    reader_round_trip(context, points_g, points_want, {}, version, "WKT Point mixed dimensions");
    cugeo_geometry_cuda_geometry_release(points_g);
    std::cout << "WKT reader layouts PASS\n";
}

void shapefile_layouts(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    namespace sf = shapefile_fixture;
    uint64_t version = 3000;
    std::mt19937_64 rng(20260930);
    for (int32_t t : {1, 11, 21, 8, 18, 28, 3, 13, 23, 5, 15, 25}) {
        const auto records = sf::random_records(t, 400, rng);
        const auto files = sf::build(t, records);
        std::vector<std::vector<uint8_t>> want, promoted;
        uint32_t families = 0, dims = 0;
        for (const auto& r : records) {
            want.push_back(r.type == 0 ? std::vector<uint8_t>{} : sf::wkb_encode::record(t, r));
            if (r.type == 0) continue;
            uint32_t code; std::memcpy(&code, want.back().data() + 1, 4);
            families |= 1u << (code % 1000); dims |= 1u << (code / 1000);
        }
        const bool promote = (families & (1u << 2 | 1u << 5)) == (1u << 2 | 1u << 5) ||
                             (families & (1u << 3 | 1u << 6)) == (1u << 3 | 1u << 6);
        for (const auto& r : records)
            promoted.push_back(r.type == 0 ? std::vector<uint8_t>{} : sf::wkb_encode::record(t, r, promote));
        // Z files with and without M sections mix dimensions: no GeoArrow type.
        if (dims & (dims - 1)) promoted.clear();
        DeviceBytes<uint8_t> shp(files.shp, stream);
        cugeo_geometry_cuda_cuda_shapefile_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_shapefile_desc);
        desc.kind = sf::base_of(t) == 1 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;  // Null records add no family
        desc.shp = static_cast<const uint8_t*>(shp.p); desc.shp_bytes = files.shp.size();
        desc.shx = files.shx.data(); desc.shx_bytes = files.shx.size();
        desc.identity = identity(++version, 32633);
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context, &desc.cuda_context, &desc.device_ordinal, &d), d);
        desc.producer_stream = stream;  // the upload is ordered on it
        cugeo_geometry_cuda_geometry* g = nullptr;
        check(cugeo_geometry_cuda_geometry_decode_shapefile_device(context, &desc, &g, nullptr, &d), d);
        reader_round_trip(context, g, want, promoted, version, "Shapefile type " + std::to_string(t));
        cugeo_geometry_cuda_geometry_release(g);
    }
    std::cout << "Shapefile reader layouts PASS\n";
}

// FlatGeobuf features of every family and dimension (NULL and EMPTY rows,
// holes, no empty Multi* members, which the export does not reproduce).
void flatgeobuf_layouts(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    namespace fg = fgb_fixture;
    uint64_t version = 4000;
    std::mt19937_64 rng(20261001);
    for (unsigned family = 1; family <= 6; ++family)
        for (unsigned dim = 0; dim < 4; ++dim) {
            auto features = fg::random_features(family, dim, 300, rng);
            for (int k = 0; k < 2; ++k) { fg::Feature empty; empty.g.type = int(family); features.push_back(empty); }
            fg::Buffer buffer;
            std::vector<std::vector<uint8_t>> want;
            for (size_t i = 0; i < features.size(); ++i) {
                buffer.add(features[i], unsigned(i % 5));
                want.push_back(features[i].geometry ? fg::wkb_of(features[i].g, family, dim) : std::vector<uint8_t>{});
            }
            DeviceBytes<uint8_t> data(buffer.data, stream);
            DeviceBytes<uint64_t> offsets(buffer.offsets, stream);
            cugeo_geometry_cuda_cuda_flatgeobuf_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_flatgeobuf_desc);
            desc.kind = family == 1 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
            desc.features = static_cast<const uint8_t*>(data.p); desc.features_bytes = buffer.data.size();
            desc.feature_offsets = static_cast<const uint64_t*>(offsets.p); desc.rows = buffer.offsets.size();
            desc.geometry_type = family; desc.dimension = dim; desc.source_srid = 4326;
            desc.identity = identity(++version, 4326);
            cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            check(cugeo_geometry_cuda_context_cuda_identity(context, &desc.cuda_context, &desc.device_ordinal, &d), d);
            desc.producer_stream = stream;  // the uploads are ordered on it
            cugeo_geometry_cuda_geometry* g = nullptr;
            check(cugeo_geometry_cuda_geometry_decode_flatgeobuf_device(context, &desc, &g, nullptr, &d), d);
            reader_round_trip(context, g, want, want, version, "FlatGeobuf " + label(family, dim));
            cugeo_geometry_cuda_geometry_release(g);
        }
    std::cout << "FlatGeobuf reader layouts PASS\n";
}

using MemberRows = std::vector<std::optional<MemberCase>>;

// The GeoArrow list levels and ordinates of `rows`, outermost level first.
struct NativeArrays { std::vector<std::vector<int64_t>> offsets; std::vector<std::vector<double>> ordinates; };
NativeArrays native_of(const MemberRows& rows, uint32_t family, uint32_t dimension) {
    NativeArrays out;
    out.offsets.assign(depth_of(family), std::vector<int64_t>{0});
    out.ordinates.resize(ordinates_of(dimension));
    auto point = [&](const Coord& c) {
        for (unsigned k = 0; k < out.ordinates.size(); ++k) out.ordinates[k].push_back(c[slot_of(dimension, k)]);
    };
    auto points = [&] { return int64_t(out.ordinates[0].size()); };
    for (const auto& row : rows) {
        if (row)
            for (const auto& m : row->members) {
                if (family == 4) {
                    point(m.empty() ? Coord{kNaN, kNaN, kNaN, kNaN} : m[0][0]);
                    continue;
                }
                for (const auto& ring : m) {
                    for (const auto& c : ring) point(c);
                    if (family == 6) out.offsets[2].push_back(points());
                }
                out.offsets[1].push_back(family == 5 ? points() : int64_t(out.offsets[2].size() - 1));
            }
        out.offsets[0].push_back(family == 4 ? points() : int64_t(out.offsets[1].size() - 1));
    }
    return out;
}
// `e` is the native GeoArrow export of `rows`.
void expect_native(const Export& e, const MemberRows& rows, uint32_t family, uint32_t dimension, bool narrow,
                   const std::string& what) {
    const auto want = native_of(rows, family, dimension);
    expect(extension_name(e.schema) == extension_of(family), what + ": extension");
    const ArrowArray* a = &e.array.array;
    const ArrowSchema* s = &e.schema;
    expect(a->length == int64_t(rows.size()), what + ": length");
    const auto valid = validity_of(*a);
    uint64_t nulls = 0, empties = 0; uint32_t mask = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        expect(valid[i] == bool(rows[i]), what + ": validity of row " + std::to_string(i));
        nulls += !rows[i]; empties += rows[i] && rows[i]->empty;
        if (rows[i]) mask |= 1u << ((family - 1) * 4 + dimension);
    }
    expect(e.info.null_count == nulls && e.info.empty_count == empties && e.info.type_mask == mask, what + ": info");
    for (size_t level = 0; level < want.offsets.size(); ++level) {
        const auto at = what + ": offsets level " + std::to_string(level);
        expect(std::string(s->format) == (narrow ? "+l" : "+L") && a->n_children == 1, at + " format");
        const auto& expected = want.offsets[level];
        std::vector<int64_t> got(expected.size());
        if (narrow) { const auto v = download<int32_t>(a->buffers[1], expected.size()); std::copy(v.begin(), v.end(), got.begin()); }
        else got = download<int64_t>(a->buffers[1], expected.size());
        expect(got == expected, at);
        a = a->children[0]; s = s->children[0];
        expect(a->length == int64_t(expected.back()), at + " child length");
    }
    expect(std::string(s->format) == "+s" && a->n_children == int64_t(want.ordinates.size()), what + ": coordinates");
    for (size_t k = 0; k < want.ordinates.size(); ++k) {
        const auto& expected = want.ordinates[k];
        const auto got = download<double>(a->children[k]->buffers[1], expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            const auto at = what + ": coordinate " + std::to_string(i) + " ordinate " + std::to_string(k);
            uint64_t got_bits, want_bits;
            std::memcpy(&got_bits, &got[i], 8); std::memcpy(&want_bits, &expected[i], 8);
            if (std::isnan(expected[i])) expect(std::isnan(got[i]) && (got_bits >> 51 & 1), at + " is quiet NaN");
            else expect(got_bits == want_bits, at);
        }
    }
}

void empty_members_geoarrow(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const auto cases = empty_members_wkb::read(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                               "/tests/geometry/fixtures/empty-members-wkb.tsv");
    uint64_t version = 2000;
    for (uint32_t family = 4; family <= 6; ++family)
        for (uint32_t dim = CUGEO_GEOMETRY_CUDA_XY; dim <= CUGEO_GEOMETRY_CUDA_XYZM; ++dim) {
            const auto what = label(family, dim) + " with EMPTY members";
            MemberRows rows{std::nullopt};
            uint64_t empty_parts = 0;
            for (const auto& c : cases) {
                if (c.family != family || c.dimension != dim) continue;
                rows.push_back(c);
                for (const auto& m : c.members) empty_parts += m.empty();
                if (rows.size() == 3) rows.push_back(std::nullopt);
            }
            expect(rows.size() > 4 && empty_parts, what + ": the fixture lists cases");
            cugeo_geometry_cuda_geometry* g = fill_members(context, stream, rows, 0, ++version);
            expect(info_of(context, g).empty_parts == empty_parts, what + ": the column holds the EMPTY members");
            const auto n = rows.size();
            const MemberRows range(rows.begin() + 2, rows.end());
            expect_native(*export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW), rows, family, dim, false, what);
            expect_native(*export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 2, n - 2), range, family, dim,
                          false, what + " rows 2..");
            expect_native(*export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS),
                          rows, family, dim, true, what + " Int32");
            expect_native(*export_of(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, 0, n, family + 1000 * dim), rows,
                          family, dim, false, what + " declared");
            cugeo_geometry_cuda_geometry_release(g);
        }
    std::cout << "EMPTY members GeoArrow PASS\n";
}

// ---------------------------------------------------------------------------
// The producer writes a MultiPolygon XYZM column's coordinates (rows_of(6))
// over stale ones behind a StreamGate and records the column's sync_event
// after the writes. Where a copy enqueued behind a held stream waits on the
// host, as under compute-sanitizer initcheck, no call can return while the
// producer is held, so only the rows are checked.

// What a form observed: whether it returned (blocking) or completed
// (stream-ordered) before the producer's writes, and the first row that
// differs from the producer's, empty when none does.
struct Ordering { bool early = false; std::string mismatch; };
using ArmWait = std::function<void(cudaEvent_t)>;

// Device ranges a stream copies into pinned host memory, readable once the
// stream is synchronized.
struct Staged {
    std::vector<std::pair<uint8_t*, size_t>> blocks;
    Staged() = default;
    Staged(const Staged&) = delete;
    Staged& operator=(const Staged&) = delete;
    ~Staged() { for (auto& block : blocks) cudaFreeHost(block.first); }
    size_t copy(const void* device, size_t bytes, cudaStream_t stream) {
        uint8_t* host = nullptr;
        cuda(cudaMallocHost(&host, bytes ? bytes : 1));
        blocks.emplace_back(host, bytes);
        if (bytes) cuda(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream));
        return blocks.size() - 1;
    }
    template<class T> std::vector<T> read(size_t i) const {
        std::vector<T> out(blocks[i].second / sizeof(T));
        if (!out.empty()) std::memcpy(out.data(), blocks[i].first, out.size() * sizeof(T));
        return out;
    }
};

using Opener=cugeo::geometry::cuda::test_support::GateOpener;

std::vector<Row> displaced(std::vector<Row> rows) {
    for (auto& r : rows)
        for (auto& p : r.v) for (auto& s : p) for (auto& c : s) c = {c[0] + 5000, c[1] - 5000, c[2] + 1, c[3] + 1};
    return rows;
}
std::vector<const ArrowArray*> ordinate_arrays(const Column& col, uint32_t family) {
    const ArrowArray* a = &col.device_array.array;
    for (uint32_t level = 0; level < depth_of(family); ++level) a = a->children[0];
    return std::vector<const ArrowArray*>(a->children, a->children + a->n_children);
}
// A producer's write; compute-sanitizer initcheck may make a device-to-device
// cudaMemcpyAsync wait on the host for the held stream.
__global__ void copy_ordinates(const double* from, double* to, uint64_t count) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) to[i] = from[i];
}
// Holds `producer` at the gate, then copies truth's ordinates over column's
// on it and records `event`, which column's sync_event then names.
void produce(const Column& truth, Column& column, cudaStream_t producer, StreamGate& gate, uint32_t family,
             cudaEvent_t& event) {
    truth.wait_host(); column.wait_host();
    // Loads the kernel, a load that may synchronize the device, before the hold.
    copy_ordinates<<<1, 1, 0, producer>>>(nullptr, nullptr, 0);
    cuda(cudaGetLastError()); cuda(cudaStreamSynchronize(producer));
    cuda(gate.hold(producer));
    const auto from = ordinate_arrays(truth, family), to = ordinate_arrays(column, family);
    expect(from.size() == to.size() && !to.empty(), "producer ordinates");
    for (size_t k = 0; k < to.size(); ++k) {
        expect(from[k]->offset == to[k]->offset && from[k]->length == to[k]->length, "producer ordinate extents");
        const auto count = uint64_t(to[k]->offset + to[k]->length);
        copy_ordinates<<<unsigned((count + 127) / 128), 128, 0, producer>>>(
            static_cast<const double*>(from[k]->buffers[1]), const_cast<double*>(static_cast<const double*>(to[k]->buffers[1])),
            count);
        cuda(cudaGetLastError());
    }
    cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    cuda(cudaEventRecord(event, producer));
    column.device_array.sync_event = &event;
}
std::string differs(size_t row, const std::string& got, const std::string& want) {
    return "row " + std::to_string(row) + " got " + got + " want " + want;
}
std::string coords_text(const std::vector<Poly>& members) {
    std::string out;
    for (const auto& p : members) {
        out += "(";
        for (const auto& s : p) {
            out += "(";
            for (const auto& c : s)
                out += std::to_string(c[0]) + " " + std::to_string(c[1]) + " " + std::to_string(c[2]) + " " +
                       std::to_string(c[3]) + ",";
            out += ")";
        }
        out += ")";
    }
    return out;
}

// The consumer stream copies a native MultiPolygon XYZM export out with no
// wait; the array is released after the copies complete. Returns the first
// row that differs from `rows`.
std::string consume_native(std::unique_ptr<Export> e, cudaStream_t consumer, const std::vector<Row>& rows) {
    const ArrowArray* level[4] = {&e->array.array, nullptr, nullptr, nullptr};
    const ArrowSchema* schema = &e->schema;
    for (int k = 0; k < 3; ++k) {
        expect(std::string(schema->format) == "+L" && level[k]->n_children == 1 && level[k]->offset == 0,
               "native MultiPolygon list level");
        schema = schema->children[0]; level[k + 1] = level[k]->children[0];
    }
    expect(std::string(schema->format) == "+s" && level[3]->n_children == 4, "native XYZM coordinates");
    expect(uint64_t(level[0]->length) == rows.size(), "native row count");
    Staged staged;
    const size_t validity = level[0]->buffers[0]
        ? staged.copy(level[0]->buffers[0], size_t(level[0]->length + 7) / 8, consumer) : SIZE_MAX;
    size_t offsets[3], ordinates[4];
    for (int k = 0; k < 3; ++k) offsets[k] = staged.copy(level[k]->buffers[1], size_t(level[k]->length + 1) * 8, consumer);
    for (int k = 0; k < 4; ++k)
        ordinates[k] = staged.copy(level[3]->children[k]->buffers[1], size_t(level[3]->length) * 8, consumer);
    cuda(cudaStreamSynchronize(consumer));
    e.reset();
    const auto bits = validity == SIZE_MAX ? std::vector<uint8_t>{} : staged.read<uint8_t>(validity);
    const auto polygons = staged.read<int64_t>(offsets[0]), rings = staged.read<int64_t>(offsets[1]),
               vertices = staged.read<int64_t>(offsets[2]);
    std::vector<double> ordinate[4];
    for (int k = 0; k < 4; ++k) ordinate[k] = staged.read<double>(ordinates[k]);
    const auto monotone = [](const std::vector<int64_t>& o, size_t extent) {
        return o.front() == 0 && uint64_t(o.back()) == extent && std::is_sorted(o.begin(), o.end());
    };
    if (!monotone(polygons, rings.size() - 1) || !monotone(rings, vertices.size() - 1) ||
        !monotone(vertices, ordinate[0].size()))
        return "list offsets outside their child arrays";
    for (size_t i = 0; i < rows.size(); ++i) {
        const bool valid = bits.empty() || ((bits[i / 8] >> (i % 8)) & 1);
        if (valid != rows[i].valid) return differs(i, valid ? "valid" : "NULL", rows[i].valid ? "valid" : "NULL");
        if (!valid) continue;
        std::vector<Poly> got;
        for (int64_t p = polygons[i]; p < polygons[i + 1]; ++p) {
            got.emplace_back();
            for (int64_t r = rings[size_t(p)]; r < rings[size_t(p) + 1]; ++r) {
                got.back().emplace_back();
                for (int64_t v = vertices[size_t(r)]; v < vertices[size_t(r) + 1]; ++v)
                    got.back().back().push_back({ordinate[0][size_t(v)], ordinate[1][size_t(v)], ordinate[2][size_t(v)],
                                                 ordinate[3][size_t(v)]});
            }
        }
        if (got != imported_members(rows[i], 6))
            return differs(i, coords_text(got), coords_text(imported_members(rows[i], 6)));
    }
    return {};
}

Ordering blocking_order(cugeo_geometry_cuda_context* context, cudaStream_t producer, cudaStream_t consumer,
                        const std::vector<Row>& rows, const Options& o, const ArmWait& arm, uint64_t version) {
    auto truth = build(rows, o), column = build(displaced(rows), o);
    StreamGate gate(std::chrono::seconds(10));
    // The gate opens once the import returned or after 500 ms, so a correct
    // import is still waiting for the producer when it opens.
    Opener opener(gate, std::chrono::milliseconds(500));
    Ordering out;
    cudaEvent_t event = nullptr;
    produce(*truth, *column, producer, gate, o.family, event);
    if (arm) arm(event);
    cugeo_geometry_cuda_cuda_geoarrow_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
    desc.kind = CUGEO_GEOMETRY_CUDA_ANY; desc.schema = column->schema; desc.array = &column->device_array; desc.identity = identity(version);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    cugeo_geometry_cuda_geometry* g = nullptr;
    const auto status = cugeo_geometry_cuda_geometry_import_arrow_device(context, &desc, &g, nullptr, &d);
    const auto written = cudaEventQuery(event);
    out.early = written == cudaErrorNotReady;
    opener.open();
    check(status, d);
    if (!out.early) cuda(written);
    expect(!gate.expired(), "blocking order: the producer gate opened");
    // The import borrowed the column and its event only until it returned.
    cuda(cudaEventDestroy(event));
    truth.reset(); column.reset();
    auto e = try_export(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW);
    cugeo_geometry_cuda_geometry_release(g);
    if (e->status) throw std::runtime_error("blocking order export: " + e->message);
    expect(e->array.sync_event == nullptr, "blocking order: a blocking export has no sync_event");
    out.mismatch = consume_native(std::move(e), consumer, rows);
    return out;
}

// host_waits: calls may wait on the host for the held producer, so the gate
// opens after 5 s; otherwise only after the calls and the poll.
Ordering stream_order(cugeo_geometry_cuda_context* context, cudaStream_t producer, cudaStream_t call, cudaStream_t consumer,
                      const std::vector<Row>& rows, const Options& o, const ArmWait& arm, uint64_t version,
                      bool host_waits) {
    auto truth = build(rows, o), column = build(displaced(rows), o);
    StreamWords words;
    StreamGate gate(std::chrono::seconds(10));
    Opener opener(gate, host_waits ? std::chrono::milliseconds(5000) : std::chrono::milliseconds(3600000));
    Ordering out;
    cudaEvent_t event = nullptr;
    produce(*truth, *column, producer, gate, o.family, event);
    if (arm) arm(event);
    cugeo_geometry_cuda_geometry* g = ordered_geometry(context, *column, version, 0, call, words.failure());
    // The import waited on the event and copied the Arrow structures before
    // it returned.
    cuda(cudaEventDestroy(event));
    column->schema->release(column->schema);
    column->device_array.array.release(&column->device_array.array);
    column->device_array = ArrowDeviceArray{};
    auto e = ordered_export(context, g, 0, rows.size(), call, words.outcome());
    cugeo_geometry_cuda_geometry_release(g);
    if (e->status) throw std::runtime_error("stream-ordered order export: " + e->message);
    expect(e->array.sync_event != nullptr, "stream-ordered order: the export has a sync_event");
    const cudaEvent_t ready = *static_cast<cudaEvent_t*>(e->array.sync_event);
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    for (;;) {
        const auto state = cudaEventQuery(ready);
        if (state == cudaSuccess) { out.early = true; break; }
        if (state != cudaErrorNotReady) cuda(state);
        if (std::chrono::steady_clock::now() >= until) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    expect(!gate.expired(), "stream-ordered order: the calls returned while the producer was held");
    opener.open();
    cuda(cudaStreamWaitEvent(consumer, ready, 0));
    const auto& a = e->array.array;
    const bool large = std::string(e->schema.format) == "Z";
    expect(large && a.n_buffers == 3 && a.offset == 0 && uint64_t(a.length) == rows.size(), "stream-ordered order WKB");
    std::array<uint64_t, 4> word{};
    std::vector<uint8_t> bits;
    std::vector<int64_t> offsets;
    {
        Staged staged;
        const auto w = staged.copy(words.device, sizeof(word), consumer);
        const auto v = staged.copy(a.buffers[0], (rows.size() + 7) / 8, consumer);
        const auto f = staged.copy(a.buffers[1], (rows.size() + 1) * 8, consumer);
        cuda(cudaStreamSynchronize(consumer));
        const auto host = staged.read<uint64_t>(w);
        std::copy(host.begin(), host.end(), word.begin());
        bits = staged.read<uint8_t>(v); offsets = staged.read<int64_t>(f);
    }
    expect(word[0] == 0 && word[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == 0, "stream-ordered order: failure words");
    const uint64_t payload_bytes = word[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES];
    expect(offsets.front() == 0 && uint64_t(offsets.back()) == payload_bytes &&
               std::is_sorted(offsets.begin(), offsets.end()), "stream-ordered order: payload extent");
    std::vector<uint8_t> payload;
    {
        Staged staged;
        const auto p = staged.copy(a.buffers[2], payload_bytes, consumer);
        cuda(cudaStreamSynchronize(consumer));
        payload = staged.read<uint8_t>(p);
    }
    e.reset();
    // The buffers stay borrowed until the call's stream passes the export.
    cuda(cudaStreamSynchronize(call));
    truth.reset(); column.reset();
    uint64_t nulls = 0;
    const auto want = reference_rows(rows, o.family, o.dimension);
    for (size_t i = 0; i < rows.size(); ++i) {
        const bool valid = (bits[i / 8] >> (i % 8)) & 1;
        nulls += !valid;
        const std::vector<uint8_t> got(payload.begin() + offsets[i], payload.begin() + offsets[i + 1]);
        if (valid != rows[i].valid || (valid && got != want[i])) {
            out.mismatch = differs(i, valid ? hex(got) : "NULL", rows[i].valid ? hex(want[i]) : "NULL");
            break;
        }
    }
    if (out.mismatch.empty() && nulls != word[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT])
        out.mismatch = "NULL count " + std::to_string(word[1 + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT]) + " want " +
                       std::to_string(nulls);
    return out;
}

// Whether a device-to-host copy enqueued behind a held stream waits on the
// host until the hold ends, as under compute-sanitizer initcheck. Where it
// does, a call that copies to the host cannot return while a producer it
// follows is held, so the order of the producer's writes is not observable.
bool host_waits_for_held_streams() {
    cudaStream_t stream = nullptr;
    cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    uint64_t* device = nullptr;
    uint64_t* host = nullptr;
    cuda(cudaMalloc(&device, 8)); cuda(cudaMallocHost(&host, 8));
    cuda(cudaMemsetAsync(device, 0, 8, stream)); cuda(cudaStreamSynchronize(stream));
    bool waited = false;
    {
        StreamGate gate(stream, std::chrono::seconds(10));
        Opener opener(gate, std::chrono::milliseconds(200));
        cuda(cudaMemcpyAsync(host, device, 8, cudaMemcpyDeviceToHost, stream));
        waited = opener.opened();
    }
    cuda(cudaStreamSynchronize(stream));
    cuda(cudaFreeHost(host)); cuda(cudaFree(device)); cuda(cudaStreamDestroy(stream));
    return waited;
}

void producer_consumer_order(cugeo_geometry_cuda_context* context, bool drop_wait) {
    using Arm = void (*)(CUevent);
    using Disarm = void (*)();
    using Dropped = uint64_t (*)();
    ArmWait arm;
    Disarm disarm = nullptr;
    Dropped dropped = nullptr;
    if (drop_wait) {
        const char* hint = "--drop-producer-wait needs libcugeo_geometry_cuda_stream_wait_faults preloaded";
        const auto arm_seam = cugeo::geometry::cuda::test_support::seam_symbol<Arm>("stream_wait_fault_arm", hint);
        disarm = cugeo::geometry::cuda::test_support::seam_symbol<Disarm>("stream_wait_fault_disarm", hint);
        dropped = cugeo::geometry::cuda::test_support::seam_symbol<Dropped>("stream_wait_fault_dropped", hint);
        arm = [arm_seam](cudaEvent_t event) { arm_seam(reinterpret_cast<CUevent>(event)); };
    }
    cudaStream_t producer = nullptr, call = nullptr, consumer = nullptr;
    for (auto* s : {&producer, &call, &consumer}) cuda(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
    const auto rows = rows_of(6);
    Options o; o.family = 6; o.dimension = CUGEO_GEOMETRY_CUDA_XYZM;
    uint64_t version = 5000;
    const bool host_waits = host_waits_for_held_streams();
    if (host_waits) {
        expect(!drop_wait, "--drop-producer-wait: copies behind a held stream wait on the host");
        std::cout << "geometry_export: copies behind a held stream wait on the host here, so the order of the "
                  << "producer's writes is not observed; rows checked\n";
    }
    for (const bool ordered : {false, true}) {
        const std::string what = ordered ? "stream-ordered import and WKB export" : "blocking import and GeoArrow export";
        const auto seen = ordered ? stream_order(context, producer, call, consumer, rows, o, arm, ++version, host_waits)
                                  : blocking_order(context, producer, consumer, rows, o, arm, ++version);
        if (!drop_wait) {
            if (!host_waits) expect(!seen.early, what + ": finished before the producer's writes");
            expect(seen.mismatch.empty(), what + ": " + seen.mismatch);
            continue;
        }
        const auto count = dropped();
        disarm();
        std::cout << "geometry_export: dropped producer wait, " << what << ": " << count << " waits dropped, "
                  << (seen.early ? "finished before the producer's writes" : "finished after the producer's writes")
                  << ", " << (seen.mismatch.empty() ? "rows match" : seen.mismatch.substr(0, seen.mismatch.find(" got ")) +
                                                          " differs from the producer's") << '\n';
        expect(count != 0, what + ": the seam dropped no SDK wait on the producer's event");
        expect(seen.early || !seen.mismatch.empty(), what + ": a dropped producer wait went unobserved");
    }
    for (auto* s : {producer, call, consumer}) cuda(cudaStreamDestroy(s));
    std::cout << (drop_wait ? "dropped producer wait observed PASS\n" : "producer, export and consumer streams PASS\n");
}

#include "geometry_export_srids.hpp"

int main(int argc, char** argv) {
    try {
        cuda(cudaSetDevice(0));
        if (argc == 2 && (std::string(argv[1]) == "--point-allocation" ||
                          std::string(argv[1]) == "--point-allocation-small")) {
            point_export_allocations(std::string(argv[1]) == "--point-allocation" ? 1048576 : 65536);
            return 0;
        }
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes = 1024ull << 20;
         options.host_output_bytes = 16ull << 20; options.output_rows = 4096;
        options.point_tile = 128; options.work_per_launch = 1024;
        cugeo_geometry_cuda_context* context = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d), d);
        if (argc == 2 && std::string(argv[1]) == "--effective-srids") {
            effective_srid_exports(context);
            effective_srid_lifetime();
            cugeo_geometry_cuda_context_release(context);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--drop-producer-wait") {
            // The unarmed run first: it passes, and its lazy module loads,
            // which synchronize the device and would wait for the held
            // producer, are done before the seam drops a wait.
            producer_consumer_order(context, false);
            producer_consumer_order(context, true);
            cugeo_geometry_cuda_context_release(context);
            return 0;
        }
        // --sampled, for racecheck: the empty-member ranges sampled and no
        // reader layouts, whose readers have racecheck entries of their own.
        const bool sampled = argc == 2 && std::string(argv[1]) == "--sampled";
        expect(argc == 1 || sampled, "usage: cugeo_geometry_cuda_geometry_export [--drop-producer-wait|--sampled]");
        family_dimension_matrix(context);
        mixed(context);
        declared(context);
        region_points(context);
        randomized(context);
        edges(context);
        present_rows(context);
        rejections(context);
        stream_ordered(context);
        producer_consumer_order(context, false);
        {
            cudaStream_t stream = nullptr; cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            empty_members(context, stream, sampled);
            if (!sampled) {
                wkt_layouts(context, stream);
                shapefile_layouts(context, stream);
                flatgeobuf_layouts(context, stream);
            }
            empty_members_geoarrow(context, stream);
            cuda(cudaStreamSynchronize(stream)); cuda(cudaStreamDestroy(stream));
        }
        cugeo_geometry_cuda_context_release(context);
        lifetime();
        std::cout << "geometry export PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
