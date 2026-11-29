// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Host model, GeoArrow device builder and reference normalized layout for the
// GeoArrow import tests. A column is a list of rows; each row is a nested
// polygon -> sequence -> coordinate list whose used depth follows the family:
//   Point: v[0][0][0] (all-NaN ordinates spell EMPTY)
//   LineString / MultiPoint: v[0][0] (an all-NaN coordinate spells an EMPTY
//     MultiPoint member)
//   Polygon / MultiLineString: v[0] (an empty sequence is an EMPTY
//     MultiLineString member)
//   MultiPolygon: v (an empty polygon is an EMPTY member)
// The builder writes every row (including poison rows used as slice padding)
// and slices the top-level array to [pad, rows-pad). Nested arrays are also
// sliced by child_pad poison elements.
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace geoarrow_fixture {
inline void expect(bool value, const std::string& message) { if (!value) throw std::runtime_error(message); }
inline void cuda(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }

using Coord = std::array<double, 4>; // x, y, z, m
using Seq = std::vector<Coord>;
using Poly = std::vector<Seq>;
struct Row { bool valid = true; std::vector<Poly> v; };

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
inline Coord xy(double x, double y) { return {x, y, 100 + x, 200 + y}; }
inline Row null_row() { Row r; r.valid = false; return r; }
inline Row point(double x, double y) { return Row{true, {{{xy(x, y)}}}}; }
inline Row empty_point() { return Row{true, {{{Coord{kNaN, kNaN, kNaN, kNaN}}}}}; }
inline Coord empty_member() { return {kNaN, kNaN, kNaN, kNaN}; }
inline Row seq_row(Seq s) { return Row{true, {{std::move(s)}}}; }
inline Row seqs_row(Poly p) { return Row{true, {std::move(p)}}; }
inline Row polys_row(std::vector<Poly> p) { return Row{true, std::move(p)}; }
inline Seq square(double x0, double y0, double size) {
    return {xy(x0, y0), xy(x0 + size, y0), xy(x0 + size, y0 + size), xy(x0, y0 + size), xy(x0, y0)};
}
inline Seq line(std::initializer_list<std::pair<double, double>> points) {
    Seq s; for (auto [x, y] : points) s.push_back(xy(x, y)); return s;
}

inline uint32_t depth_of(uint32_t family) {
    static const uint32_t depth[] = {0, 0, 1, 2, 1, 2, 3};
    return depth[family];
}
inline const char* extension_of(uint32_t family) {
    static const char* names[] = {"", "geoarrow.point", "geoarrow.linestring", "geoarrow.polygon",
                                  "geoarrow.multipoint", "geoarrow.multilinestring", "geoarrow.multipolygon"};
    return names[family];
}
inline uint32_t ordinates_of(uint32_t dimension) { return dimension == CUGEO_GEOMETRY_CUDA_XY ? 2 : dimension == CUGEO_GEOMETRY_CUDA_XYZM ? 4 : 3; }
// Logical coordinate slot read for ordinate k of a dimension.
inline unsigned slot_of(uint32_t dimension, unsigned k) { return dimension == CUGEO_GEOMETRY_CUDA_XYM && k == 2 ? 3 : k; }

struct Options {
    uint32_t family = 1, dimension = CUGEO_GEOMETRY_CUDA_XY;
    bool interleaved = false;
    uint32_t widths[3] = {4, 4, 4};
    uint64_t pad = 0;        // poison rows before and after the slice
    uint64_t child_pad = 0;  // poison elements before every nested array
    std::string extension_metadata;
    bool has_extension_metadata = false;
};

// Nested sequences of the family's depth, flattened for one level.
struct Levels {
    std::vector<int64_t> offsets[3];
    std::vector<Coord> coordinates;
};
inline Levels flatten(const std::vector<Row>& rows, uint32_t family) {
    Levels out; const auto depth = depth_of(family);
    for (int level = 0; level < 3; ++level) out.offsets[level].push_back(0);
    auto add_seq = [&](const Seq& s) { out.coordinates.insert(out.coordinates.end(), s.begin(), s.end()); };
    for (const auto& row : rows) {
        switch (depth) {
        case 0: add_seq(row.v.empty() || row.v[0].empty() || row.v[0][0].empty()
                            ? Seq{Coord{0, 0, 0, 0}} : Seq{row.v[0][0][0]}); break;
        case 1:
            if (!row.v.empty() && !row.v[0].empty()) add_seq(row.v[0][0]);
            out.offsets[0].push_back(int64_t(out.coordinates.size()));
            break;
        case 2:
            if (!row.v.empty()) for (const auto& s : row.v[0]) {
                add_seq(s); out.offsets[1].push_back(int64_t(out.coordinates.size()));
            }
            out.offsets[0].push_back(int64_t(out.offsets[1].size() - 1));
            break;
        default:
            for (const auto& p : row.v) {
                for (const auto& s : p) { add_seq(s); out.offsets[2].push_back(int64_t(out.coordinates.size())); }
                out.offsets[1].push_back(int64_t(out.offsets[2].size() - 1));
            }
            out.offsets[0].push_back(int64_t(out.offsets[1].size() - 1));
            break;
        }
    }
    return out;
}

// Owns device buffers and the Arrow C structures that point at them. Uploads
// are asynchronous on the column's own non-blocking stream, and each one
// re-records `ready`, so `ready` always follows every upload, including one
// that replaces a buffer after publish(). publish() sets
// device_array.sync_event to `ready`, so an importer must wait on it. Anything
// else that touches the buffers first calls wait(stream) or wait_host().
struct Column {
    std::deque<ArrowSchema> schemas;
    std::deque<ArrowArray> arrays;
    std::deque<std::vector<const void*>> buffers;
    std::deque<std::vector<ArrowSchema*>> schema_children;
    std::deque<std::vector<ArrowArray*>> array_children;
    std::deque<std::string> strings;
    std::vector<void*> device;
    ArrowDeviceArray device_array{};
    ArrowSchema* schema = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    Column() {
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    }
    Column(const Column&) = delete;
    Column& operator=(const Column&) = delete;
    ~Column() {
        cudaStreamSynchronize(stream);
        for (auto* p : device) cudaFree(p);
        cudaEventDestroy(ready); cudaStreamDestroy(stream);
    }
    void publish() { device_array.sync_event = &ready; }
    void wait(cudaStream_t consumer) const { cuda(cudaStreamWaitEvent(consumer, ready, 0)); }
    void wait_host() const { cuda(cudaEventSynchronize(ready)); }

    static void release_schema(ArrowSchema* s) { s->release = nullptr; }
    static void release_array(ArrowArray* a) { a->release = nullptr; }
    const char* keep(std::string s) { strings.push_back(std::move(s)); return strings.back().c_str(); }
    template<class T> const void* upload(const std::vector<T>& host) {
        if (host.empty()) return nullptr;
        void* p = nullptr; cuda(cudaMalloc(&p, host.size() * sizeof(T)));
        device.push_back(p);
        // Pageable source: the call returns once the bytes are staged, so the
        // host vector may be freed; completion is ordered only on `stream`.
        cuda(cudaMemcpyAsync(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
        cuda(cudaEventRecord(ready, stream));
        return p;
    }
    ArrowSchema* new_schema(const char* format, const char* name, int64_t flags = 0) {
        schemas.push_back(ArrowSchema{}); auto* s = &schemas.back();
        s->format = keep(format); s->name = keep(name); s->flags = flags; s->release = release_schema;
        return s;
    }
    void set_children(ArrowSchema* s, std::vector<ArrowSchema*> children) {
        schema_children.push_back(std::move(children));
        s->n_children = int64_t(schema_children.back().size()); s->children = schema_children.back().data();
    }
    ArrowArray* new_array(int64_t length, int64_t offset, std::vector<const void*> bufs, int64_t null_count = 0) {
        arrays.push_back(ArrowArray{}); auto* a = &arrays.back();
        buffers.push_back(std::move(bufs));
        a->length = length; a->offset = offset; a->null_count = null_count;
        a->n_buffers = int64_t(buffers.back().size()); a->buffers = buffers.back().data();
        a->release = release_array;
        return a;
    }
    void set_children(ArrowArray* a, std::vector<ArrowArray*> children) {
        array_children.push_back(std::move(children));
        a->n_children = int64_t(array_children.back().size()); a->children = array_children.back().data();
    }
    static std::string metadata_blob(const std::vector<std::pair<std::string, std::string>>& entries) {
        std::string out; auto i32 = [&](int32_t v) { out.append(reinterpret_cast<const char*>(&v), 4); };
        i32(int32_t(entries.size()));
        for (const auto& [k, v] : entries) { i32(int32_t(k.size())); out += k; i32(int32_t(v.size())); out += v; }
        return out;
    }
    void set_metadata(ArrowSchema* s, const std::vector<std::pair<std::string, std::string>>& entries) {
        s->metadata = keep(metadata_blob(entries));
    }
};

template<class T> std::vector<T> cast_offsets(const std::vector<int64_t>& logical, uint64_t pad, int64_t poison) {
    std::vector<T> out(pad, T(poison));
    for (auto v : logical) out.push_back(T(v));
    return out;
}

// Builds the coordinate array (struct or fixed_size_list) of n logical
// coordinates, sliced by child_pad at every array in it.
inline std::pair<ArrowSchema*, ArrowArray*> coordinate_array(Column& col, const std::vector<Coord>& coords,
                                                             const Options& o, uint64_t struct_offset) {
    const auto n = coords.size(); const auto k = ordinates_of(o.dimension);
    const uint64_t cp = o.child_pad;
    if (!o.interleaved) {
        auto* s = col.new_schema("+s", "", ARROW_FLAG_NULLABLE);
        const char* names[] = {"x", "y", o.dimension == CUGEO_GEOMETRY_CUDA_XYM ? "m" : "z", "m"};
        std::vector<ArrowSchema*> cs; std::vector<ArrowArray*> ca;
        const uint64_t length = struct_offset + n;
        for (unsigned j = 0; j < k; ++j) {
            cs.push_back(col.new_schema("g", names[j], ARROW_FLAG_NULLABLE));
            std::vector<double> values(cp + struct_offset, kNaN);
            for (const auto& c : coords) values.push_back(c[slot_of(o.dimension, j)]);
            ca.push_back(col.new_array(int64_t(length), int64_t(cp), {nullptr, col.upload(values)}));
        }
        col.set_children(s, cs);
        auto* a = col.new_array(int64_t(n), int64_t(struct_offset), {nullptr});
        col.set_children(a, ca);
        return {s, a};
    }
    const char* formats[] = {"", "", "+w:2", "+w:3", "+w:4"};
    const char* names[] = {"xy", "xyz", "xym", "xyzm"};
    auto* s = col.new_schema(formats[k], "", ARROW_FLAG_NULLABLE);
    col.set_children(s, {col.new_schema("g", names[o.dimension])});
    std::vector<double> values(cp + struct_offset * k, kNaN);
    for (const auto& c : coords) for (unsigned j = 0; j < k; ++j) values.push_back(c[slot_of(o.dimension, j)]);
    auto* child = col.new_array(int64_t((struct_offset + n) * k), int64_t(cp), {nullptr, col.upload(values)});
    auto* a = col.new_array(int64_t(n), int64_t(struct_offset), {nullptr});
    col.set_children(a, {child});
    return {s, a};
}

inline std::vector<uint8_t> bitmap(const std::vector<Row>& rows) {
    std::vector<uint8_t> out((rows.size() + 7) / 8);
    for (size_t i = 0; i < rows.size(); ++i) if (rows[i].valid) out[i / 8] |= uint8_t(1u << (i % 8));
    return out;
}

// all_rows includes o.pad poison rows at each end.
inline std::unique_ptr<Column> build(const std::vector<Row>& all_rows, const Options& o, bool with_validity = true) {
    auto col = std::make_unique<Column>();
    const auto depth = depth_of(o.family);
    const auto levels = flatten(all_rows, o.family);
    const int64_t rows = int64_t(all_rows.size() - 2 * o.pad);
    int64_t nulls = 0; for (uint64_t i = o.pad; i < all_rows.size() - o.pad; ++i) nulls += !all_rows[i].valid;
    const void* validity = with_validity ? col->upload(bitmap(all_rows)) : nullptr;
    ArrowSchema* top_schema; ArrowArray* top_array;
    if (depth == 0) {
        // Row slicing is the coordinate array's own offset.
        std::tie(top_schema, top_array) = coordinate_array(*col, levels.coordinates, o, 0);
        top_array->buffers[0] = validity;
        top_array->length = rows; top_array->offset = int64_t(o.pad); top_array->null_count = with_validity ? nulls : 0;
        // coordinate_array made the struct cover every row from offset 0.
    } else {
        auto [cs, ca] = coordinate_array(*col, levels.coordinates, o, o.child_pad);
        ArrowSchema* child_schema = cs; ArrowArray* child_array = ca;
        for (int level = int(depth) - 1; level >= 0; --level) {
            const bool top = level == 0;
            const auto width = o.widths[level];
            const uint64_t pad = top ? 0 : o.child_pad;
            const auto& logical = levels.offsets[level];
            const void* offsets = width == 8 ? col->upload(cast_offsets<int64_t>(logical, pad, 1ll << 40))
                                             : col->upload(cast_offsets<int32_t>(logical, pad, 0x7fffff00));
            auto* s = col->new_schema(width == 8 ? "+L" : "+l", top ? "geometry" : "", ARROW_FLAG_NULLABLE);
            col->set_children(s, {child_schema});
            const int64_t count = int64_t(logical.size() - 1);
            auto* a = top ? col->new_array(rows, int64_t(o.pad), {validity, offsets}, with_validity ? nulls : 0)
                          : col->new_array(count, int64_t(pad), {nullptr, offsets});
            col->set_children(a, {child_array});
            child_schema = s; child_array = a;
        }
        top_schema = child_schema; top_array = child_array;
    }
    std::vector<std::pair<std::string, std::string>> metadata{{"ARROW:extension:name", extension_of(o.family)}};
    if (o.has_extension_metadata) metadata.push_back({"ARROW:extension:metadata", o.extension_metadata});
    col->set_metadata(top_schema, metadata);
    col->schema = top_schema;
    col->device_array.array = *top_array;
    col->device_array.device_type = ARROW_DEVICE_CUDA;
    col->device_array.device_id = 0;
    col->publish();
    return col;
}

// A binary/large_binary geoarrow.wkb column of the given records, sliced by
// pad poison records at each end.
inline std::unique_ptr<Column> wkb_column(const std::vector<std::vector<uint8_t>>& records, const std::vector<bool>& valid,
                                   bool large = true, uint64_t pad = 0) {
    auto col = std::make_unique<Column>();
    std::vector<uint8_t> payload; std::vector<int64_t> offsets{0}; std::vector<Row> validity_rows;
    const std::vector<uint8_t> poison{1, 9, 9, 9, 9};
    auto add = [&](const std::vector<uint8_t>& r, bool v) {
        payload.insert(payload.end(), r.begin(), r.end()); offsets.push_back(int64_t(payload.size()));
        Row row; row.valid = v; validity_rows.push_back(row);
    };
    for (uint64_t i = 0; i < pad; ++i) add(poison, true);
    for (size_t i = 0; i < records.size(); ++i) add(records[i], valid[i]);
    for (uint64_t i = 0; i < pad; ++i) add(poison, true);
    const void* off = large ? col->upload(cast_offsets<int64_t>(offsets, 0, 0)) : col->upload(cast_offsets<int32_t>(offsets, 0, 0));
    auto* s = col->new_schema(large ? "Z" : "z", "geometry", ARROW_FLAG_NULLABLE);
    col->set_metadata(s, {{"ARROW:extension:name", "geoarrow.wkb"}});
    int64_t nulls = 0; for (bool v : valid) nulls += !v;
    auto* a = col->new_array(int64_t(records.size()), int64_t(pad), {col->upload(bitmap(validity_rows)), off, col->upload(payload)}, nulls);
    col->schema = s; col->device_array.array = *a;
    col->device_array.device_type = ARROW_DEVICE_CUDA; col->device_array.device_id = 0;
    col->publish();
    return col;
}
// Expected normalized layout of the sliced rows: one part per Multi member,
// an EMPTY member a ringless part, and a row that is not NULL NONEMPTY
// exactly when it holds a vertex.
struct Normalized {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, dimensions, families;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
};
inline Normalized reference(const std::vector<Row>& rows, uint32_t family, uint32_t dimension) {
    Normalized n;
    const bool z = dimension == CUGEO_GEOMETRY_CUDA_XYZ || dimension == CUGEO_GEOMETRY_CUDA_XYZM, m = dimension == CUGEO_GEOMETRY_CUDA_XYM || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    auto vertex = [&](const Coord& c) {
        n.coordinates.insert(n.coordinates.end(), {c[0], c[1], z ? c[2] : 0.0, m ? c[3] : 0.0});
    };
    auto sequence = [&](const Seq& s) {
        for (const auto& c : s) vertex(c);
        n.ring_coordinates.push_back(n.coordinates.size() / 4);
    };
    for (const auto& row : rows) {
        n.dimensions.push_back(uint8_t(dimension));
        n.families.push_back(uint8_t(family));
        if (!row.valid) {
            n.states.push_back(CUGEO_GEOMETRY_CUDA_NULL);
            if (family == 1) vertex({0, 0, 0, 0});
            n.row_parts.push_back(n.part_rings.size() - 1);
            continue;
        }
        const auto vertices_before = n.coordinates.size();
        auto part = [&] { n.part_rings.push_back(n.ring_coordinates.size() - 1); };
        switch (family) {
        case 1: {
            const auto& c = row.v[0][0][0];
            if (std::isnan(c[0]) && std::isnan(c[1])) { n.states.push_back(CUGEO_GEOMETRY_CUDA_EMPTY); vertex({0, 0, 0, 0}); }
            else { n.states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY); vertex(c); }
            continue;
        }
        case 2:
            if (!row.v.empty() && !row.v[0].empty() && !row.v[0][0].empty()) { sequence(row.v[0][0]); part(); }
            break;
        case 4:
            if (!row.v.empty() && !row.v[0].empty())
                for (const auto& c : row.v[0][0]) {
                    if (!(std::isnan(c[0]) && std::isnan(c[1]))) sequence(Seq{c});
                    part();
                }
            break;
        case 3:
            if (!row.v.empty() && !row.v[0].empty()) { for (const auto& s : row.v[0]) sequence(s); part(); }
            break;
        case 5:
            if (!row.v.empty()) for (const auto& s : row.v[0]) { if (!s.empty()) sequence(s); part(); }
            break;
        default:
            for (const auto& p : row.v) { for (const auto& s : p) sequence(s); part(); }
            break;
        }
        n.states.push_back(n.coordinates.size() == vertices_before ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
        n.row_parts.push_back(n.part_rings.size() - 1);
    }
    return n;
}

// Little-endian ISO WKB of a supported XY row (families 1,2,3,6).
inline std::vector<uint8_t> wkb(const Row& row, uint32_t family) {
    std::vector<uint8_t> out;
    auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) out.push_back(uint8_t(v >> (8 * i))); };
    auto f64 = [&](double v) { uint64_t b; std::memcpy(&b, &v, 8); for (int i = 0; i < 8; ++i) out.push_back(uint8_t(b >> (8 * i))); };
    auto seq = [&](const Seq& s) { u32(uint32_t(s.size())); for (const auto& c : s) { f64(c[0]); f64(c[1]); } };
    auto poly = [&](const Poly& p) { out.push_back(1); u32(3); u32(uint32_t(p.size())); for (const auto& s : p) seq(s); };
    if (family == 1) { out.push_back(1); u32(1); f64(row.v[0][0][0][0]); f64(row.v[0][0][0][1]); return out; }
    if (family == 2) { out.push_back(1); u32(2); seq(row.v.empty() || row.v[0].empty() ? Seq{} : row.v[0][0]); return out; }
    if (family == 3) { poly(row.v.empty() ? Poly{} : row.v[0]); return out; }
    out.push_back(1); u32(6); u32(uint32_t(row.v.size())); for (const auto& p : row.v) poly(p);
    return out;
}
} // namespace geoarrow_fixture
