// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Private Shapefile decode kernels against the host reference layout: the
// multi-exterior regression (two exteriors are two Polygons), ESRI hole
// assignment, per-row LineString/MultiLineString, Z/M, Null and empty rows,
// misaligned records, a large file spanning many grid strides, every
// per-row status code of corrupt or truncated records, and layout parity with
// the WKB decoder on the same geometries.
#include "../../src/geometry/region_layout.h"
#include "../../src/io/shapefile_decode.h"
#include "../../src/io/wkb_decode.h"
#include "../../src/io/shapefile_index.hpp"
#include "shapefile_fixture.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <functional>
#include <random>
#include <tuple>
#include <limits>
#include <cmath>

using namespace shapefile_fixture;
namespace {
void cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void ok(int status, const char* what) { cuda(cudaError_t(status), what); }

struct Device {
    void* p = nullptr;
    explicit Device(uint64_t bytes) { if (bytes) cuda(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~Device() { if (p) cudaFree(p); }
    template <class T> T* as() const { return static_cast<T*>(p); }
};
template <class T> std::vector<T> down(const T* p, uint64_t n) {
    std::vector<T> out(n);
    if (n) cuda(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return out;
}

struct Decoded {
    Layout layout;
    uint64_t error = 0;          // complemented packed failure, 0 = none
    std::vector<uint32_t> status;
    cugeo_geometry_cuda_cpp_shp_counts totals{};
};

struct Limits {
    uint64_t record = CUGEO_GEOMETRY_CUDA_SHAPEFILE_RECORD_WORK_LIMIT, hole = CUGEO_GEOMETRY_CUDA_SHAPEFILE_HOLE_WORK_LIMIT;
};

// Mirrors the provider's orchestration over the private bridge. emit_ms, when
// given, receives the device time of the emit phase. A nonzero spans is the
// selected record span total the scan sees; the decode then stops after the
// scan with its totals and statuses.
Decoded decode(const Files& files, bool region_layout, cudaStream_t stream, Limits limits = {}, float* emit_ms = nullptr,
               uint64_t spans = 0) {
    cugeo_geometry_cuda::shapefile::Header header; std::vector<cugeo_geometry_cuda::shapefile::Entry> entries; std::string message;
    if (cugeo_geometry_cuda::shapefile::parse_index(files.shx.data(), files.shx.size(), header, entries, message) !=
        cugeo_geometry_cuda::shapefile::Rejection::kNone)
        throw std::runtime_error("fixture .shx rejected: " + message);
    const uint64_t rows = entries.size();
    std::vector<uint64_t> records(3 * rows);
    for (uint64_t i = 0; i < rows; ++i) records[3 * i] = entries[i].offset, records[3 * i + 1] = entries[i].content_bytes, records[3 * i + 2] = i + 1;
    Device shp(files.shp.size()), recs(records.size() * 8), status(rows * 4 + 4), evidence(sizeof(cugeo_geometry_cuda_cpp_shp_evidence));
    cuda(cudaMemcpy(shp.p, files.shp.data(), files.shp.size(), cudaMemcpyHostToDevice), "upload shp");
    if (rows) cuda(cudaMemcpy(recs.p, records.data(), records.size() * 8, cudaMemcpyHostToDevice), "upload records");
    cuda(cudaMemset(evidence.p, 0, sizeof(cugeo_geometry_cuda_cpp_shp_evidence)), "memset");
    cuda(cudaMemcpy(static_cast<uint8_t*>(evidence.p) + offsetof(cugeo_geometry_cuda_cpp_shp_evidence, spans), &spans, sizeof(spans),
                    cudaMemcpyHostToDevice), "upload spans");
    // The uploads run on the legacy stream, which a non-blocking stream does
    // not order after (a pageable H2D copy may return before its DMA lands).
    cuda(cudaDeviceSynchronize(), "upload sync");
    const int base = cugeo_geometry_cuda::shapefile::base_type(header.shape_type);
    cugeo_geometry_cuda_cpp_shp_column col{shp.as<uint8_t>(), files.shp.size(), recs.as<uint64_t>(), rows, header.shape_type,
                             uint32_t(base), cugeo_geometry_cuda::shapefile::has_z(header.shape_type) ? 1u : 0u,
                             cugeo_geometry_cuda::shapefile::is_m(header.shape_type) ? 1u : 0u};
    uint64_t launches = 0, calls = 0;
    Decoded out;
    auto* ev = evidence.as<cugeo_geometry_cuda_cpp_shp_evidence>();
    if (!region_layout) {
        Device coords(rows * 32), states(rows), dims(rows);
        ok(cugeo_geometry_cuda_cpp_shp_points(&col, coords.as<double>(), states.as<uint8_t>(), dims.as<uint8_t>(), status.as<uint32_t>(),
                                ev, stream, &launches), "points");
        cuda(cudaStreamSynchronize(stream), "points sync");
        const auto e = down(ev, 1)[0];
        out.error = e.error; out.status = down(status.as<uint32_t>(), rows);
        out.layout.coordinates = down(coords.as<double>(), rows * 4);
        out.layout.states = down(states.as<uint8_t>(), rows); out.layout.dimensions = down(dims.as<uint8_t>(), rows);
        out.layout.family_mask = e.family_mask ? e.family_mask : 0; out.layout.axes_mask = e.axes_mask;
        return out;
    }
    Device counts((rows + 1) * sizeof(cugeo_geometry_cuda_cpp_shp_counts)), sources(rows * sizeof(cugeo_geometry_cuda_cpp_shp_source));
    uint64_t scan_bytes = 0;
    ok(cugeo_geometry_cuda_cpp_shp_scan_scratch(rows + 1, &scan_bytes, stream), "scan scratch");
    Device scan(scan_bytes);
    auto* cn = counts.as<cugeo_geometry_cuda_cpp_shp_counts>();
    ok(cugeo_geometry_cuda_cpp_shp_scan_rows(&col, cn, sources.as<cugeo_geometry_cuda_cpp_shp_source>(), status.as<uint32_t>(), ev, stream, &launches), "scan");
    ok(cugeo_geometry_cuda_cpp_shp_exclusive_scan(cn, rows + 1, scan.p, scan_bytes, stream, &calls), "exclusive scan");
    cuda(cudaStreamSynchronize(stream), "scan sync");
    const auto totals = down(cn + rows, 1)[0];
    out.totals = totals;
    auto e = down(ev, 1)[0];
    if (spans) { out.error = e.error; out.status = down(status.as<uint32_t>(), rows); return out; }
    if (e.error) { out.error = e.error; out.status = down(status.as<uint32_t>(), rows); return out; }
    const bool polygons = base == 5;
    const uint64_t part_capacity = polygons ? totals.rings : totals.parts;
    Device coords(totals.vertices * 32), states(rows), dims(rows), fams(rows), rp((rows + 1) * 8),
        pr((part_capacity + 1) * 8), rc((totals.rings + 1) * 8);
    uint64_t poly_bytes = 0;
    if (polygons) ok(cugeo_geometry_cuda_cpp_shp_polygon_scratch(rows, totals.rings, &poly_bytes, stream), "polygon scratch");
    Device poly(poly_bytes);
    cudaEvent_t start{}, stop{};
    if (emit_ms) {
        cuda(cudaEventCreate(&start), "event"); cuda(cudaEventCreate(&stop), "event");
        cuda(cudaEventRecord(start, stream), "event record");
    }
    if (polygons)
        ok(cugeo_geometry_cuda_cpp_shp_emit_polygons(&col, cn, sources.as<cugeo_geometry_cuda_cpp_shp_source>(), coords.as<double>(), states.as<uint8_t>(),
                                       dims.as<uint8_t>(), fams.as<uint8_t>(), rp.as<uint64_t>(), pr.as<uint64_t>(),
                                       rc.as<uint64_t>(), totals.rings, totals.vertices, poly.p, poly_bytes, limits.record,
                                       limits.hole, status.as<uint32_t>(), ev, stream, &launches, &calls), "emit polygons");
    else
        ok(cugeo_geometry_cuda_cpp_shp_emit_lines(&col, cn, sources.as<cugeo_geometry_cuda_cpp_shp_source>(), coords.as<double>(), states.as<uint8_t>(),
                                    dims.as<uint8_t>(), fams.as<uint8_t>(), rp.as<uint64_t>(), pr.as<uint64_t>(), totals.parts,
                                    rc.as<uint64_t>(), totals.rings, totals.vertices, status.as<uint32_t>(), ev, stream,
                                    &launches), "emit lines");
    if (emit_ms) {
        cuda(cudaEventRecord(stop, stream), "event record");
        cuda(cudaEventSynchronize(stop), "event sync");
        cuda(cudaEventElapsedTime(emit_ms, start, stop), "event time");
        cudaEventDestroy(start); cudaEventDestroy(stop);
    }
    cuda(cudaStreamSynchronize(stream), "emit sync");
    e = down(ev, 1)[0];
    out.error = e.error; out.status = down(status.as<uint32_t>(), rows);
    const uint64_t parts = polygons ? e.parts : totals.parts;
    auto& l = out.layout;
    l.coordinates = down(coords.as<double>(), totals.vertices * 4);
    l.states = down(states.as<uint8_t>(), rows); l.dimensions = down(dims.as<uint8_t>(), rows);
    l.families = down(fams.as<uint8_t>(), rows);
    l.row_parts = down(rp.as<uint64_t>(), rows + 1); l.part_rings = down(pr.as<uint64_t>(), parts + 1);
    l.ring_coordinates = down(rc.as<uint64_t>(), totals.rings + 1);
    l.family_mask = e.family_mask; l.axes_mask = e.axes_mask;
    return out;
}

template <class T> void same(const std::vector<T>& a, const std::vector<T>& b, const std::string& what) {
    if (a.size() != b.size()) throw std::runtime_error(what + ": size " + std::to_string(a.size()) + " != " + std::to_string(b.size()));
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)))
            throw std::runtime_error(what + ": element " + std::to_string(i) + " differs");
}
void compare(const Layout& got, const Layout& want, bool region, const std::string& what) {
    same(got.states, want.states, what + " states");
    same(got.dimensions, want.dimensions, what + " dimensions");
    same(got.coordinates, want.coordinates, what + " coordinates");
    expect(got.axes_mask == want.axes_mask, what + " axes mask");
    if (!region) { expect(got.family_mask == want.family_mask, what + " family mask"); return; }
    same(got.families, want.families, what + " families");
    same(got.row_parts, want.row_parts, what + " row_parts");
    same(got.part_rings, want.part_rings, what + " part_rings");
    same(got.ring_coordinates, want.ring_coordinates, what + " ring_coordinates");
    expect(got.family_mask == want.family_mask, what + " family mask");
}
void check_valid(int32_t type, const std::vector<Record>& records, bool region, cudaStream_t stream, const std::string& what,
                 uint32_t gap = 0) {
    const auto files = build(type, records, gap);
    const auto got = decode(files, region, stream);
    if (got.error) {
        const auto packed = ~got.error;
        throw std::runtime_error(what + ": unexpected failure row " + std::to_string(packed >> 8) + " code " +
                                 std::to_string(packed & 0xff));
    }
    for (auto s : got.status) expect(s == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID, what + ": nonzero status");
    compare(got.layout, reference(type, records, region), region, what);
}

Record rec(int32_t type, std::vector<Ring> parts, bool m = true) { return Record{type, std::move(parts), m}; }
Record null_rec() { return Record{0, {}, true}; }
Ring line(std::initializer_list<std::pair<double, double>> points) {
    Ring r; for (auto [x, y] : points) r.push_back(c(x, y)); return r;
}

// One Polygon record whose two clockwise rings are both exteriors (the first
// with a hole). Keeping the rings in one Polygon would make ring 2 a second
// "hole"; ESRI semantics make it a two-part MultiPolygon [[A, hole], [B]].
void regression_multi_exterior(cudaStream_t stream) {
    const std::vector<Record> records{rec(5, {cw_square(0, 0, 10), ccw_square(2, 2, 2), cw_square(20, 0, 5)})};
    const auto got = decode(build(5, records), true, stream);
    expect(!got.error, "regression decode failed");
    const auto& l = got.layout;
    expect(l.families.at(0) == 6, "multi-exterior record must be a MultiPolygon, not a Polygon");
    expect(l.parts() == 2 && l.row_parts == std::vector<uint64_t>({0, 2}), "two polygon parts");
    expect(l.part_rings == std::vector<uint64_t>({0, 2, 3}), "part 0 = exterior + hole, part 1 = second exterior");
    expect(l.ring_coordinates == std::vector<uint64_t>({0, 5, 10, 15}), "ring vertex offsets");
    expect(l.coordinates[4 * 10] == 20 && l.coordinates[4 * 10 + 1] == 0, "second part starts at the second exterior");
    compare(l, reference(5, records, true), true, "regression");
}

std::vector<Record> polygon_rows(int32_t t, bool m) {
    const Ring island_lake_outer = cw_square(0, 0, 100), lake = ccw_square(10, 10, 80), island = cw_square(20, 20, 60),
               pond = ccw_square(40, 40, 10);
    // A hole whose first vertex touches the exterior boundary.
    const Ring touching = {c(0, 2), c(2, 2), c(2, 4), c(0, 2)};
    return {
        null_rec(),
        rec(t, {cw_square(0, 0, 4)}, m),
        rec(t, {cw_square(0, 0, 10), ccw_square(1, 1, 2), ccw_square(5, 5, 2)}, m),
        // Interleaved: A, B, hole of A, hole of B.
        rec(t, {cw_square(0, 0, 10), cw_square(20, 0, 10), ccw_square(1, 1, 2), ccw_square(21, 1, 2)}, m),
        // Island in a lake: the pond belongs to the island (smallest container).
        rec(t, {island_lake_outer, lake, island, pond}, m),
        // A lone counterclockwise ring is promoted to an exterior.
        rec(t, {ccw_square(3, 3, 3)}, m),
        // An exterior plus a disjoint orphan hole: two parts.
        rec(t, {cw_square(0, 0, 3), ccw_square(10, 10, 3)}, m),
        rec(t, {cw_square(0, 0, 10), touching}, m),
        rec(t, {}, m),
        null_rec(),
    };
}

void polygons(cudaStream_t stream) {
    for (int32_t t : {5, 15, 25})
    for (bool m : {true, false})
    for (uint32_t gap : {0u, 2u}) {
        if (t == 5 && !m) continue;
        check_valid(t, polygon_rows(t, m), true, stream,
                    "polygon type " + std::to_string(t) + " m " + std::to_string(m) + " gap " + std::to_string(gap), gap);
    }
    // Island-in-lake grouping, asserted directly.
    const auto got = decode(build(5, {polygon_rows(5, true)[4]}), true, stream);
    expect(got.layout.part_rings == std::vector<uint64_t>({0, 2, 4}) && got.layout.families[0] == 6, "island in lake");
}

// The structural scan walks no parts[] array once the selected spans exceed
// the record area: every row then counts nothing.
void refused_spans(cudaStream_t stream) {
    const auto files = build(5, polygon_rows(5, true));
    const uint64_t area = files.shp.size() - 100;
    const auto want = reference(5, polygon_rows(5, true), true);
    const auto fit = decode(files, true, stream, {}, nullptr, area);
    expect(!fit.error && fit.totals.rings == want.rings() && fit.totals.vertices == want.vertices(),
           "scan at the record area counts every ring");
    const auto over = decode(files, true, stream, {}, nullptr, area + 1);
    expect(!over.error && over.totals.parts == 0 && over.totals.rings == 0 && over.totals.vertices == 0,
           "scan over the record area counts nothing: rings " + std::to_string(over.totals.rings));
}

// Ring-grouping edges pinned literally, independent of the host reference:
// the same records as the shapefile "grouping" fixture, whose oracle is
// cross-checked against GDAL (generate.py --check-gdal records the two
// deliberate differences, "crossing" and "zero_area"). Each expected part
// lists source ring indices, exterior first.
void grouping(cudaStream_t stream) {
    auto ring = [](std::initializer_list<std::pair<double, double>> points) {
        Ring r; for (auto [x, y] : points) r.push_back(c(x, y)); return r;
    };
    struct Case { const char* name; std::vector<Ring> rings; std::vector<std::vector<size_t>> parts; };
    const std::vector<Case> cases{
        {"touch_edge", {cw_square(0, 0, 10), ccw_square(0, 4, 2), ccw_square(8, 8, 2)}, {{0, 1, 2}}},
        {"shared_edge", {cw_square(0, 0, 10), cw_square(10, 0, 10), ccw_square(10, 4, 2)}, {{0}, {1, 2}}},
        {"nested", {cw_square(0, 0, 100), cw_square(10, 10, 80), ccw_square(20, 20, 10)}, {{0}, {1, 2}}},
        {"tie", {cw_square(0, 0, 10), cw_square(0, 0, 10), ccw_square(2, 2, 2)}, {{0, 2}, {1}}},
        {"same_ring", {cw_square(0, 0, 10), ccw_square(0, 0, 10)}, {{0, 1}}},
        {"crossing", {cw_square(0, 0, 10), ccw_square(8, 4, 4)}, {{0}, {1}}},
        {"zero_area", {cw_square(0, 0, 10), ring({{2, 2}, {3, 3}, {4, 4}, {2, 2}}),
                       ring({{20, 0}, {21, 0}, {20, 0}, {20, 0}})}, {{0}, {1}, {2}}},
        {"order", {ccw_square(1, 1, 2), cw_square(30, 0, 5), cw_square(0, 0, 10), ccw_square(31, 1, 2)},
         {{1, 3}, {2, 0}}},
    };
    for (const auto& k : cases) {
        const std::vector<Record> rows{rec(5, k.rings)};
        const auto got = decode(build(5, rows), true, stream);
        expect(!got.error, std::string("grouping ") + k.name + " decodes");
        std::vector<uint64_t> part_rings{0};
        std::vector<double> coordinates;
        for (const auto& part : k.parts) {
            for (size_t index : part)
                for (const auto& p : k.rings[index]) coordinates.insert(coordinates.end(), {p[0], p[1], 0.0, 0.0});
            part_rings.push_back(part_rings.back() + part.size());
        }
        expect(got.layout.part_rings == part_rings, std::string("grouping ") + k.name + " parts");
        same(got.layout.coordinates, coordinates, std::string("grouping ") + k.name + " rings");
        expect(got.layout.families.at(0) == (k.parts.size() > 1 ? 6 : 3), std::string("grouping ") + k.name + " family");
        compare(got.layout, reference(5, rows, true), true, std::string("grouping ") + k.name + " reference");
    }
}

void lines(cudaStream_t stream) {
    for (int32_t t : {3, 13, 23})
    for (bool m : {true, false})
    for (uint32_t gap : {0u, 2u}) {
        const std::vector<Record> rows{
            rec(t, {line({{0, 0}, {1, 1}})}, m),
            rec(t, {line({{0, 0}, {1, 1}, {2, 0}}), line({{5, 5}, {6, 6}})}, m),
            null_rec(),
            rec(t, {}, m),
            rec(t, {line({{3, 3}, {4, 3}, {4, 4}})}, m),
        };
        const std::string what = "polyline type " + std::to_string(t) + " m " + std::to_string(m) + " gap " + std::to_string(gap);
        check_valid(t, rows, true, stream, what, gap);
        const auto got = decode(build(t, rows, gap), true, stream);
        // Row 2 is a Null record: the lowest family of the column's
        // LineString | MultiLineString evidence.
        expect(got.layout.families == std::vector<uint8_t>({2, 5, 2, 2, 2}), what + ": per-row line family");
    }
    // Every row single-part: no MultiLineString in the mask.
    const auto got = decode(build(3, {rec(3, {line({{0, 0}, {1, 1}})}), rec(3, {line({{2, 0}, {1, 1}})})}), true, stream);
    expect(got.layout.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING, "single-part polylines are LineStrings");
    for (int32_t t : {8, 18, 28})
    for (bool m : {true, false}) {
        const std::vector<Record> rows{rec(t, {line({{1, 2}})}, m), rec(t, {line({{0, 0}, {1, 1}, {2, 0}})}, m), null_rec(),
                                       rec(t, {}, m)};
        check_valid(t, rows, true, stream, "multipoint type " + std::to_string(t) + " m " + std::to_string(m), 2);
    }
}

void points(cudaStream_t stream) {
    for (int32_t t : {1, 11, 21})
    for (bool m : {true, false})
    for (uint32_t gap : {0u, 2u}) {
        if (t != 11 && !m) continue;
        const std::vector<Record> rows{rec(t, {line({{1, 2}})}, m), null_rec(), rec(t, {line({{-3.5, 1e300}})}, m),
                                       rec(t, {line({{0, 0}})}, m)};
        check_valid(t, rows, false, stream, "point type " + std::to_string(t) + " m " + std::to_string(m), gap);
    }
    // A Null-type file lays out as all-NULL points or regions.
    check_valid(0, {null_rec(), null_rec()}, false, stream, "null file (points)");
    check_valid(0, {null_rec(), null_rec()}, true, stream, "null file (regions)");
    check_valid(5, {}, true, stream, "empty polygon file");
    check_valid(1, {}, false, stream, "empty point file");
}

// Many records: grid-stride loops wrap, the ring sort spans many tiles, and
// ring orders are shuffled so holes precede their exteriors.
// --small (sanitizer runs) divides the sizes by 20.
int scale = 1;
void large(cudaStream_t stream) {
    std::mt19937_64 rng(20260929);
    std::vector<Record> rows;
    const int n = 120000 / scale;
    rows.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (i % 97 == 0) { rows.push_back(null_rec()); continue; }
        std::vector<Ring> rings;
        const int exteriors = 1 + int(rng() % 3);
        for (int e = 0; e < exteriors; ++e) {
            const double x = double(i % 1000) * 100 + e * 30, y = double(i / 1000) * 100;
            rings.push_back(cw_square(x, y, 20));
            const int holes = int(rng() % 3);
            for (int h = 0; h < holes; ++h) rings.push_back(ccw_square(x + 2 + 6 * h, y + 2, 4));
        }
        std::shuffle(rings.begin(), rings.end(), rng);
        rows.push_back(rec(15, std::move(rings), i % 2 == 0));
    }
    check_valid(15, rows, true, stream, "large PolygonZ", 0);
    std::vector<Record> pts;
    for (int i = 0; i < 300000 / scale; ++i) pts.push_back(i % 13 ? rec(11, {line({{double(i), -double(i)}})}, i % 3 == 0) : null_rec());
    check_valid(11, pts, false, stream, "large PointZ", 2);
    std::vector<Record> lns;
    for (int i = 0; i < 100000 / scale; ++i) {
        std::vector<Ring> parts{line({{double(i), 0}, {double(i), 1}, {double(i) + 1, 1}})};
        if (i % 5 == 0) parts.push_back(line({{0, double(i)}, {1, double(i)}}));
        lns.push_back(rec(3, std::move(parts)));
    }
    check_valid(3, lns, true, stream, "large PolyLine", 2);
}

// Corrupt records: the lowest failing row wins the packed slot and every row
// reports its own status.
struct Corruption { std::string name; unsigned code; };
void corrupt(cudaStream_t stream) {
    auto be32 = [](std::vector<uint8_t>& b, size_t at, uint32_t v) {
        for (int i = 0; i < 4; ++i) b[at + i] = uint8_t(v >> (24 - 8 * i));
    };
    auto le32 = [](std::vector<uint8_t>& b, size_t at, int32_t v) { std::memcpy(&b[at], &v, 4); };
    auto f64 = [](std::vector<uint8_t>& b, size_t at, double v) { std::memcpy(&b[at], &v, 8); };
    auto entry = [](const Files& f, size_t row) {
        const uint8_t* p = f.shx.data() + 100 + 8 * row;
        return uint64_t((uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3]) * 2;
    };
    const auto base_rows = [] {
        std::vector<Record> r;
        for (int i = 0; i < 10; ++i) r.push_back(rec(5, {cw_square(i, 0, 1)}));
        return r;
    };
    struct Case { const char* name; unsigned code; int32_t type; std::function<void(Files&, size_t)> mutate; };
    const std::vector<Case> cases{
        {"record bounds", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_BOUNDS, 5, [&](Files& f, size_t row) { be32(f.shx, 100 + 8 * row, 0x7ffffff0u); }},
        {"record number", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_HEADER, 5, [&](Files& f, size_t row) { be32(f.shp, entry(f, row), 99); }},
        {"record length", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_HEADER, 5, [&](Files& f, size_t row) {
             const auto at = entry(f, row) + 4; be32(f.shp, at, 7); }},
        {"shape type", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_SHAPE_TYPE, 5, [&](Files& f, size_t row) { le32(f.shp, entry(f, row) + 8, 3); }},
        {"truncated", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_TRUNCATED, 5, [&](Files& f, size_t row) {
             // Shrink the declared content by 8 bytes in both indexes.
             const auto at = entry(f, row);
             const uint32_t words = (uint32_t(f.shp[at + 4]) << 24 | uint32_t(f.shp[at + 5]) << 16 |
                                     uint32_t(f.shp[at + 6]) << 8 | f.shp[at + 7]) - 4;
             be32(f.shp, at + 4, words); be32(f.shx, 100 + 8 * row + 4, words); }},
        {"negative points", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_COUNTS, 5, [&](Files& f, size_t row) { le32(f.shp, entry(f, row) + 8 + 40, -5); }},
        {"parts without points", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_COUNTS, 5, [&](Files& f, size_t row) { le32(f.shp, entry(f, row) + 8 + 40, 0); }},
        {"parts not zero-based", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_PART_INDEX, 5, [&](Files& f, size_t row) { le32(f.shp, entry(f, row) + 8 + 44, 1); }},
        {"unclosed ring", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_UNCLOSED_RING, 5, [&](Files& f, size_t row) {
             f64(f.shp, entry(f, row) + 8 + 48 + 16 * 4, 0.25); }},
        {"nonfinite", CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_NONFINITE, 5, [&](Files& f, size_t row) {
             f64(f.shp, entry(f, row) + 8 + 48 + 16 * 2 + 8, std::numeric_limits<double>::infinity()); }},
    };
    for (const auto& cs : cases) {
        auto files = build(cs.type, base_rows());
        cs.mutate(files, 7);
        cs.mutate(files, 3);
        const auto got = decode(files, true, stream);
        expect(got.error != 0, std::string(cs.name) + ": corrupt file decoded");
        const auto packed = ~got.error;
        expect((packed >> 8) == 3 && (packed & 0xff) == cs.code,
               std::string(cs.name) + ": lowest row/code, got row " + std::to_string(packed >> 8) + " code " +
                   std::to_string(packed & 0xff));
        for (size_t i = 0; i < got.status.size(); ++i)
            expect(got.status[i] == ((i == 3 || i == 7) ? cs.code : 0u), std::string(cs.name) + ": row status " + std::to_string(i));
    }
    // Short parts and decreasing parts[] on multi-part records.
    {
        std::vector<Record> r{rec(3, {line({{0, 0}, {1, 1}}), line({{2, 2}, {3, 3}})}), rec(3, {line({{0, 0}, {1, 1}})})};
        auto files = build(3, r);
        le32(files.shp, entry(files, 0) + 8 + 48, 1); // parts = [0, 1]: a one-point part
        auto got = decode(files, true, stream);
        expect(got.error && ((~got.error) & 0xff) == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_SHORT && got.status[1] == 0, "short line part");
        files = build(3, r);
        le32(files.shp, entry(files, 0) + 8 + 48, 0); // parts = [0, 0]
        got = decode(files, true, stream);
        expect(got.error && ((~got.error) & 0xff) == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_PART_INDEX, "repeated part start");
        files = build(5, {rec(5, {line({{0, 0}, {1, 0}, {0, 0}})})});
        got = decode(files, true, stream);
        expect(got.error && ((~got.error) & 0xff) == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_SHORT, "three-point ring");
    }
    // A Point record keeps a NaN or infinite X or Y as a NONEMPTY Point;
    // a polyline vertex must be finite.
    {
        auto files = build(1, {rec(1, {line({{0, 0}})}), rec(1, {line({{0, 0}})}), rec(1, {line({{0, 0}})})});
        f64(files.shp, entry(files, 1) + 8 + 4, std::nan(""));
        f64(files.shp, entry(files, 2) + 8 + 4 + 8, -std::numeric_limits<double>::infinity());
        auto got = decode(files, false, stream);
        expect(!got.error && got.layout.states == std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY}) &&
                   std::isnan(got.layout.coordinates[4]) && got.layout.coordinates[5] == 0 &&
                   got.layout.coordinates[8] == 0 && got.layout.coordinates[9] == -std::numeric_limits<double>::infinity(),
               "non-finite Points");
        files = build(3, {rec(3, {line({{0, 0}, {1, 1}})}), rec(3, {line({{0, 0}, {1, 1}})})});
        f64(files.shp, entry(files, 1) + 8 + 48 + 16 + 8, std::nan(""));
        got = decode(files, true, stream);
        expect(got.error && ((~got.error) >> 8) == 1 && got.status[1] == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_NONFINITE, "nonfinite line");
        // A PointZ record with only XY is truncated.
        files = build(11, {rec(11, {line({{0, 0}})}, false)});
        const auto at = entry(files, 0);
        be32(files.shp, at + 4, 10); be32(files.shx, 104, 10);
        got = decode(files, false, stream);
        expect(got.error && got.status[0] == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_TRUNCATED, "PointZ without Z");
    }
}

// ESRI "no data" M values (any value below -1e38) decode as NaN; -1e38
// itself and ordinary M values are kept exactly.
void m_no_data(cudaStream_t stream) {
    auto with_m = [](Ring ring, std::initializer_list<double> ms) {
        auto it = ms.begin();
        for (auto& p : ring) { p[3] = *it; if (it + 1 != ms.end()) ++it; }
        return ring;
    };
    const double lowest = -std::numeric_limits<double>::max();
    const std::vector<Record> polygons{
        rec(25, {with_m(cw_square(0, 0, 4), {-1e39, lowest, -1e38, 5.0, -1e39})}),
        rec(15, {with_m(cw_square(0, 0, 4), {1.0, -2e38, 3.0})}),
    };
    check_valid(25, {polygons[0]}, true, stream, "PolygonM no-data M");
    check_valid(15, {polygons[1]}, true, stream, "PolygonZ no-data M");
    const auto got = decode(build(25, {polygons[0]}), true, stream);
    const auto& m = got.layout.coordinates;
    expect(std::isnan(m[3]) && std::isnan(m[4 + 3]) && m[8 + 3] == -1e38 && m[12 + 3] == 5.0 && std::isnan(m[16 + 3]),
           "no-data M decodes as NaN");
    std::vector<Record> points{rec(21, {with_m(line({{1, 2}}), {-1e300})}), rec(21, {with_m(line({{1, 2}}), {7.0})})};
    check_valid(21, points, false, stream, "PointM no-data M");
    const auto point = decode(build(21, points), false, stream);
    expect(std::isnan(point.layout.coordinates[3]) && point.layout.coordinates[4 + 3] == 7.0, "PointM no-data M is NaN");
}

// Hole assignment work bounds. One exterior and three strictly interior
// holes: each hole tests one box chunk of 4 rings and the exterior's 4 edges,
// 8 units per hole and 24 for the record. A bound is exceeded only when the
// complete work exceeds it.
void work_limits(cudaStream_t stream) {
    const std::vector<Record> rows{rec(5, {cw_square(0, 0, 1)}),
                                   rec(5, {cw_square(0, 0, 10), ccw_square(1, 1, 2), ccw_square(4, 4, 2), ccw_square(7, 7, 2)})};
    const auto files = build(5, rows);
    auto run = [&](uint64_t record, uint64_t hole) { return decode(files, true, stream, Limits{record, hole}); };
    auto passed = run(24, 8);
    expect(!passed.error, "work exactly at both bounds passes");
    compare(passed.layout, reference(5, rows, true), true, "work at bounds");
    for (const auto& [record, hole, what] : {std::tuple<uint64_t, uint64_t, const char*>{23, 8, "record bound"},
                                            std::tuple<uint64_t, uint64_t, const char*>{24, 7, "hole bound"},
                                            std::tuple<uint64_t, uint64_t, const char*>{0, 0, "zero bounds"}}) {
        const auto got = run(record, hole);
        expect(got.error && ((~got.error) >> 8) == 1 && ((~got.error) & 0xff) == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RING_WORK,
               std::string(what) + ": row 1 over its work bound");
        expect(got.status.at(0) == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID && got.status.at(1) == CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RING_WORK,
               std::string(what) + ": row statuses");
    }
}

// Stress: one record, one exterior with 50k holes and 20k islands (one per
// hole, inside it), interleaved in source order with the exterior last. Every
// hole searches past all 20k smaller islands before its container, so this
// is the lane-parallel candidate scan's worst ordinary case. --small divides
// the counts by 20. Reports the emit phase's device time.
void stress(cudaStream_t stream) {
    const int holes = 50000 / scale, islands = 20000 / scale, columns = 250;
    std::vector<Ring> rings;
    std::vector<Ring> hole_rings, island_rings;
    for (int i = 0; i < holes; ++i) {
        const double x = 10 + 400.0 * (i % columns), y = 10 + 400.0 * (i / columns);
        hole_rings.push_back(ccw_square(x, y, 200));
        rings.push_back(hole_rings.back());
        if (i < islands) { island_rings.push_back(cw_square(x + 50, y + 50, 100)); rings.push_back(island_rings.back()); }
    }
    const Ring exterior = cw_square(0, 0, 400.0 * columns + 20);
    rings.push_back(exterior);
    const std::vector<Record> rows{rec(5, rings)};
    float ms = 0;
    const auto got = decode(build(5, rows), true, stream, Limits{}, &ms);
    expect(!got.error, "stress record decodes");
    // Parts follow their exteriors' source order: every island, then the
    // exterior with its holes in source order.
    Layout want;
    auto push_ring = [&](const Ring& r) {
        for (const auto& p : r) want.coordinates.insert(want.coordinates.end(), {p[0], p[1], 0.0, 0.0});
    };
    std::vector<uint64_t> part_rings;
    uint64_t ring = 0;
    for (const auto& r : island_rings) { part_rings.push_back(ring++); push_ring(r); }
    part_rings.push_back(ring++); push_ring(exterior);
    for (const auto& r : hole_rings) { ++ring; push_ring(r); }
    part_rings.push_back(ring);
    expect(got.layout.part_rings == part_rings, "stress parts: islands, then the exterior with every hole");
    same(got.layout.coordinates, want.coordinates, "stress coordinates");
    expect(got.layout.families.at(0) == 6, "stress record is a MultiPolygon");
    std::printf("stress: 1 exterior, %d holes, %d islands: emit %.2f ms\n", holes, islands, ms);
}

void index_rules() {
    namespace s = cugeo_geometry_cuda::shapefile;
    auto files = build(5, {rec(5, {cw_square(0, 0, 1)})});
    s::Header h; std::vector<s::Entry> e; std::string m;
    expect(s::parse_index(files.shx.data(), files.shx.size(), h, e, m) == s::Rejection::kNone && e.size() == 1 &&
               e[0].offset == 100, "valid index");
    auto bad = files.shx; bad[3] = 0;
    expect(s::parse_index(bad.data(), bad.size(), h, e, m) == s::Rejection::kMalformed, "file code");
    bad = files.shx; bad[28] = 0;
    expect(s::parse_index(bad.data(), bad.size(), h, e, m) == s::Rejection::kMalformed, "version");
    bad = files.shx; bad.pop_back();
    expect(s::parse_index(bad.data(), bad.size(), h, e, m) == s::Rejection::kMalformed, "truncated .shx");
    bad = files.shx; bad[32] = 31;
    expect(s::parse_index(bad.data(), bad.size(), h, e, m) == s::Rejection::kUnsupported, "MultiPatch");
    bad = files.shx; bad[32] = 7;
    expect(s::parse_index(bad.data(), bad.size(), h, e, m) == s::Rejection::kMalformed, "unknown type");
    expect(s::parse_index(bad.data(), 50, h, e, m) == s::Rejection::kMalformed, "short header");
}
} // namespace

// ---- Shapefile vs WKB parity ------------------------------------------------
// The same records encoded as ISO WKB (Null records as NULL rows) must decode
// through the WKB bridge (CUGEO_GEOMETRY_CUDA_ANY) into the identical normalized layout:
// MultiPoint one part per point, PolyLine a LineString or one part per line,
// Polygon grouped rings, Z/M, EMPTY, NULL markers and both masks.

// Mirrors providers/cuda_cpp.cpp geometry_decode_wkb (CUGEO_GEOMETRY_CUDA_ANY, no PROJECT_XY).
Layout wkb_layout(int32_t type, const std::vector<Record>& records, cudaStream_t stream) {
    const uint64_t rows = records.size();
    std::vector<uint8_t> payload, bitmap((rows + 7) / 8 + 1, 0);
    std::vector<int64_t> offsets(rows + 1);
    for (uint64_t i = 0; i < rows; ++i) {
        offsets[i] = int64_t(payload.size());
        if (records[i].type == 0) continue;
        bitmap[i / 8] |= uint8_t(1u << (i % 8));
        const auto r = wkb_encode::record(type, records[i]);
        payload.insert(payload.end(), r.begin(), r.end());
    }
    offsets[rows] = int64_t(payload.size());
    Device d_payload(payload.size()), d_offsets(offsets.size() * 8), d_bitmap(bitmap.size());
    cuda(cudaMemcpy(d_payload.p, payload.data(), payload.size(), cudaMemcpyHostToDevice), "wkb payload");
    cuda(cudaMemcpy(d_offsets.p, offsets.data(), offsets.size() * 8, cudaMemcpyHostToDevice), "wkb offsets");
    cuda(cudaMemcpy(d_bitmap.p, bitmap.data(), bitmap.size(), cudaMemcpyHostToDevice), "wkb bitmap");
    cuda(cudaDeviceSynchronize(), "wkb upload sync");  // see decode()
    Device scratch((rows + 1) * sizeof(cugeo_geometry_cuda_cpp_wkb_counts) + sizeof(cugeo_geometry_cuda_cpp_wkb_status)), row_status(rows);
    auto* counts = scratch.as<cugeo_geometry_cuda_cpp_wkb_counts>();
    auto* status = reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_status*>(counts + rows + 1);
    ok(cugeo_geometry_cuda_cpp_wkb_status_init(status, stream, nullptr), "wkb status init");
    ok(cugeo_geometry_cuda_cpp_wkb_scan_rows(d_payload.as<uint8_t>(), payload.size(), d_offsets.p, 8, d_bitmap.as<uint8_t>(), 0, rows,
                               CUGEO_GEOMETRY_CUDA_ANY, 0, 0, counts, status, row_status.as<uint8_t>(), nullptr, stream, nullptr),
       "wkb scan");
    uint64_t scan_bytes = 0;
    ok(cugeo_geometry_cuda_cpp_wkb_scan_scratch(rows + 1, &scan_bytes, stream), "wkb scan scratch");
    Device scan(scan_bytes);
    ok(cugeo_geometry_cuda_cpp_wkb_exclusive_scan(counts, rows + 1, scan.p, scan_bytes, stream, nullptr), "wkb exclusive scan");
    cuda(cudaStreamSynchronize(stream), "wkb scan sync");
    const auto totals = down(counts + rows, 1)[0];
    const auto facts = down(status, 1)[0];
    const bool region = facts.family_mask & ~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
    expect(!(region && (facts.family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_POINT)), "parity fixture mixes Point and region rows");
    const uint64_t vertices = region ? totals.vertices : rows;
    Device coords(vertices * 32), states(rows), dims(rows), fams(rows), rp((rows + 1) * 8), pr((totals.parts + 1) * 8),
        rc((totals.rings + 1) * 8), sources(totals.rings * 8);
    if (region)
        ok(cugeo_geometry_cuda_cpp_wkb_decode_regions(d_payload.as<uint8_t>(), payload.size(), d_offsets.p, 8, rows, counts,
                                        coords.as<double>(), states.as<uint8_t>(), dims.as<uint8_t>(), fams.as<uint8_t>(),
                                        rp.as<uint64_t>(), pr.as<uint64_t>(), totals.parts, rc.as<uint64_t>(), totals.rings,
                                        vertices, sources.as<uint64_t>(), row_status.as<uint8_t>(), 0,
                                        cugeo_geometry_cuda::geometry::null_family(facts.family_mask, 3), stream, nullptr),
           "wkb regions");
    else
        ok(cugeo_geometry_cuda_cpp_wkb_decode_points(d_payload.as<uint8_t>(), payload.size(), d_offsets.p, 8, rows, coords.as<double>(),
                                       states.as<uint8_t>(), dims.as<uint8_t>(), row_status.as<uint8_t>(), 0, stream, nullptr),
           "wkb points");
    cuda(cudaStreamSynchronize(stream), "wkb decode sync");
    for (auto s : down(row_status.as<uint8_t>(), rows))
        expect(s < CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE, "parity WKB row rejected: status " + std::to_string(s));
    Layout l;
    l.coordinates = down(coords.as<double>(), vertices * 4);
    l.states = down(states.as<uint8_t>(), rows); l.dimensions = down(dims.as<uint8_t>(), rows);
    l.family_mask = facts.family_mask; l.axes_mask = facts.axes_mask();
    if (region) {
        l.families = down(fams.as<uint8_t>(), rows);
        l.row_parts = down(rp.as<uint64_t>(), rows + 1); l.part_rings = down(pr.as<uint64_t>(), totals.parts + 1);
        l.ring_coordinates = down(rc.as<uint64_t>(), totals.rings + 1);
    }
    return l;
}

void wkb_parity(cudaStream_t stream) {
    std::mt19937_64 rng(8);
    const size_t rows = std::max<size_t>(8, 2000 / scale);
    for (int32_t t : {1, 11, 21, 8, 18, 28, 3, 13, 23, 5, 15, 25}) {
        const int base = base_of(t);
        const auto records = random_records(t, rows, rng);
        const std::string what = "WKB parity type " + std::to_string(t);
        const auto got = decode(build(t, records), base != 1, stream);
        expect(!got.error, what + ": Shapefile decode failed");
        compare(got.layout, reference(t, records, base != 1), base != 1, what + " (reference)");
        compare(got.layout, wkb_layout(t, records, stream), base != 1, what);
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--small") scale = 20;
    try {
        cudaStream_t stream;
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        index_rules();
        regression_multi_exterior(stream);
        polygons(stream);
        refused_spans(stream);
        grouping(stream);
        lines(stream);
        points(stream);
        corrupt(stream);
        large(stream);
        m_no_data(stream);
        work_limits(stream);
        stress(stream);
        wkb_parity(stream);
        cuda(cudaStreamDestroy(stream), "stream destroy");
        std::cout << "shapefile decode layout: ok\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "shapefile decode layout: " << e.what() << "\n";
        return 1;
    }
}
