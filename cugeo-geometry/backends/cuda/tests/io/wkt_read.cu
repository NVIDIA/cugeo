// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/geometry/region_layout.h"
#include "../../src/io/wkt_read.h"
#include "../sdk/region_members_fixture.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime.h>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void cuda_check(int status, int line) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(cudaGetErrorString(cudaError_t(status))) + " at line " + std::to_string(line));
}
#define cuda_ok(status) cuda_check((status), __LINE__)
void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
uint64_t bits(double value) {
    uint64_t out;
    std::memcpy(&out, &value, 8);
    return out;
}
template <class T>
struct Device {
    T* data = nullptr;
    uint64_t count = 0;
    explicit Device(uint64_t n) : count(n) {
        if (n) cuda_ok(cudaMalloc(&data, n * sizeof(T)));
    }
    explicit Device(const std::vector<T>& host) : Device(host.size()) {
        if (count) cuda_ok(cudaMemcpy(data, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Device() {
        if (data) cudaFree(data);
    }
    std::vector<T> get(uint64_t n = UINT64_MAX) const {
        std::vector<T> out(n == UINT64_MAX ? count : n);
        if (!out.empty()) cuda_ok(cudaMemcpy(out.data(), data, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

struct Options {
    bool wide = false;
    uint64_t bit_offset = 0;
    uint64_t prefix = 0;  // garbage bytes before the first row (a sliced column)
    int32_t srid = 0;
    uint32_t kind = CUGEO_GEOMETRY_CUDA_ANY;
    std::vector<bool> valid;  // empty: no bitmap
    bool emit = true;
};
struct Decoded {
    std::vector<uint8_t> row_status, states, dimensions, families;
    cugeo_geometry_cuda_cpp_text_counts totals{};
    cugeo_geometry_cuda_cpp_text_status status{};
    uint32_t kind = 0;
    std::vector<uint64_t> row_parts, part_rings, ring_coordinates;
    std::vector<double> coordinates;
};

Decoded decode(const std::vector<std::string>& rows, const Options& o = {}) {
    const uint64_t n = rows.size();
    std::string chars(o.prefix, '#');
    std::vector<int64_t> offsets(n + 1);
    for (uint64_t i = 0; i < n; ++i) {
        offsets[i] = int64_t(chars.size());
        chars += rows[i];
    }
    offsets[n] = int64_t(chars.size());
    chars += "#)";  // bytes after the last row must never be read as part of it
    std::vector<uint8_t> offset_bytes;
    for (auto v : offsets) {
        if (o.wide) {
            offset_bytes.insert(offset_bytes.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 8);
        } else {
            const int32_t narrow = int32_t(v);
            offset_bytes.insert(offset_bytes.end(), reinterpret_cast<const uint8_t*>(&narrow),
                                reinterpret_cast<const uint8_t*>(&narrow) + 4);
        }
    }
    std::vector<uint8_t> bitmap;
    if (!o.valid.empty()) {
        bitmap.assign((o.bit_offset + n + 7) / 8 + 1, 0);
        for (uint64_t i = 0; i < n; ++i)
            if (o.valid[i]) bitmap[(o.bit_offset + i) / 8] |= uint8_t(1u << ((o.bit_offset + i) % 8));
    }
    const std::vector<uint8_t> char_bytes(chars.begin(), chars.end());
    Device<uint8_t> d_chars(char_bytes), d_offsets(offset_bytes), d_bitmap(bitmap);
    Device<uint8_t> row_status(n);
    Device<uint32_t> row_info(n);
    // counts[rows+1] followed by the status tail, as the provider lays it out.
    const uint64_t packet = (n + 1) * sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status);
    Device<uint8_t> scratch(packet);
    auto* counts = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(scratch.data);
    auto* status = reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts + n + 1);
    cuda_ok(cudaMemset(status, 0, sizeof(cugeo_geometry_cuda_cpp_text_status)));
    // The chars length passed excludes the trailing sentinel bytes.
    const uint64_t chars_bytes = uint64_t(offsets[n]);
    uint64_t launches = 0, plan_bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_text_plan_scratch(n, &plan_bytes, nullptr));
    Device<uint8_t> plan_scratch(plan_bytes);
    cuda_ok(cugeo_geometry_cuda_cpp_wkt_plan_rows(d_chars.data, chars_bytes, d_offsets.data, o.wide ? 8 : 4,
                                 bitmap.empty() ? nullptr : d_bitmap.data, o.bit_offset, n, o.srid, o.kind,
                                 row_status.data, row_info.data, counts, status, plan_scratch.data, plan_bytes,
                                 nullptr, &launches, 0));
    uint64_t scan_bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_text_scan_scratch(n + 1, &scan_bytes, nullptr));
    Device<uint8_t> scan(scan_bytes ? scan_bytes : 1);
    cuda_ok(cugeo_geometry_cuda_cpp_text_exclusive_scan(counts, n + 1, scan.data, scan_bytes, nullptr, nullptr));
    Decoded out;
    std::vector<uint8_t> tail(sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
    cuda_ok(cudaMemcpy(tail.data(), counts + n, tail.size(), cudaMemcpyDeviceToHost));
    std::memcpy(&out.totals, tail.data(), sizeof out.totals);
    std::memcpy(&out.status, tail.data() + sizeof out.totals, sizeof out.status);
    out.row_status = row_status.get();
    if (!o.emit || out.status.offset_error) return out;
    // Emission always proceeds here; rejected rows are emitted as NULL.
    const uint32_t point_bit = 1u, region_bits = out.status.family_mask & ~point_bit;
    expect(!(region_bits && (out.status.family_mask & point_bit)), "fixture mixes Point and region rows");
    out.kind = region_bits || (!out.status.family_mask && out.totals.parts) ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
    if (!out.status.family_mask) out.kind = CUGEO_GEOMETRY_CUDA_REGION;
    if (out.status.family_mask == point_bit) out.kind = CUGEO_GEOMETRY_CUDA_POINT;
    const bool region = out.kind == CUGEO_GEOMETRY_CUDA_REGION;
    const uint64_t vertices = region ? out.totals.vertices : n;
    Device<double> coordinates(vertices * 4);
    Device<uint8_t> states(n), dimensions(n), families(n);
    Device<uint64_t> row_parts(n + 1), part_rings(out.totals.parts + 1), ring_coordinates(out.totals.rings + 1);
    uint64_t emit_bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_text_emit_scratch(vertices, out.status.exact_slots, &emit_bytes, nullptr));
    Device<uint8_t> emit_scratch(emit_bytes);
    cuda_ok(cugeo_geometry_cuda_cpp_wkt_emit(d_chars.data, chars_bytes, d_offsets.data, o.wide ? 8 : 4, n, row_info.data, counts,
                            out.kind, coordinates.data, vertices, states.data, dimensions.data,
                            region ? families.data : nullptr, cugeo_geometry_cuda::geometry::null_family(out.status.family_mask, 3),
                            region ? row_parts.data : nullptr, region ? part_rings.data : nullptr, out.totals.parts,
                            region ? ring_coordinates.data : nullptr, out.totals.rings, out.status.exact_slots,
                            emit_scratch.data, emit_bytes, nullptr, &launches));
    cuda_ok(cudaDeviceSynchronize());
    out.states = states.get();
    out.dimensions = dimensions.get();
    out.coordinates = coordinates.get();
    if (region) {
        out.families = families.get();
        out.row_parts = row_parts.get();
        out.part_rings = part_rings.get();
        out.ring_coordinates = ring_coordinates.get();
    }
    return out;
}

// Status taxonomy, one column: every row's status, the rejection count and
// the first rejection packed as in the planning packet.
struct StatusCase {
    const char* wkt;
    uint8_t status;
};
void test_statuses() {
    const StatusCase cases[] = {
        // Valid forms, whitespace and case variants.
        {"POINT(1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"point(1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"Point (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"\tPOINT\n(\r1\t2 )\n", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"  LINESTRING  (  0   0 ,1 1)  ", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"LineString(0 0,1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"POLYGON((0 0, 1 0, 1 1, 0 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"MultiPoint((0 0), (1 1))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"MULTIPOINT (0 0, 1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"MULTIPOINT ((0 0), 1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"MULTILINESTRING((0 0, 1 1), (2 2, 3 3))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"multipolygon(((0 0, 1 0, 1 1, 0 0)), ((2 2, 3 2, 3 3, 2 2)))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POINT (+1 .5)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"POINT (.5 2.)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POINT (1e+2 -3E-1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"POINT (-.5 +.25)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POINT Z (1 2 3)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"POINT ZM (1 2 3 4)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POINTZ(1 2 3)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"POINTZM(1 2 3 4)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POINT M(1 2 3)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"pointm (1 2 3)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POINT (1 2 3)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"POINT (1 2 3 4)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"LINESTRING Z (0 0 0, 1 1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        // Ring closure compares XY bitwise (so -0 differs from 0), Z and M ignored.
        {"POLYGON ((0 0, 1 0, 1 1, -0 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING},
        {"POLYGON ((0 0, 1 0, 1 1, 0 -0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING},
        {"POLYGON ((0.0 0, 1 0, 1 1, 0e5 0.000))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POLYGON Z ((0 0 0, 1 0 0, 1 1 0, 0 0 5))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POLYGON ((0 0 0, 1 0 0, 1 1 0, 0 0 5))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POLYGON ZM ((0 0 0 1, 1 0 0 1, 1 1 0 1, 0 0 5 9))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POLYGON M ((0 0 1, 1 0 1, 1 1 1, 0 0 9))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"MULTIPOLYGON Z (((0 0 0, 1 0 0, 1 1 0, 0 0 5)))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POLYGON Z ((0 0 0, 1 0 0, 1 1 0, -0 0 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING},
        {"POINT (1e-400 0)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"POINT (1.7976931348623157e308 0)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"SRID=4326;POINT(1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"srid=4326; POINT(1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"SRID=4326;POLYGON((0 0, 1 0, 1 1, 0 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        // EMPTY.
        {"POINT EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY}, {"point empty", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY}, {"POINT Z EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY},
        {"POINTZM EMPTY ", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY}, {"LINESTRING EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY},
        {"POLYGON EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY}, {"MULTIPOINT EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY},
        {"MULTILINESTRING EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY}, {"MULTIPOLYGON EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY},
        // Malformed nesting and coordinates.
        {"POINT (1 2, 3 4)", CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY}, {"POINT (1, 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION},
        {"POINT ((1 2))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT (1 2", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT (1 2))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT (1 2) trailing", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT EMPTY trailing", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT (1e 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_INVALID_NUMBER},
        {"POINT (--1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_INVALID_NUMBER}, {"POINT (1..2 3)", CUGEO_GEOMETRY_CUDA_WKT_ROW_INVALID_NUMBER},
        {"POINT (1e+ 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_INVALID_NUMBER}, {"POINT (+ 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_INVALID_NUMBER},
        {"POINT (1e2e3 4)", CUGEO_GEOMETRY_CUDA_WKT_ROW_INVALID_NUMBER}, {"POINT (1-2 3)", CUGEO_GEOMETRY_CUDA_WKT_ROW_INVALID_NUMBER},
        {"POINT (1x 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINTXYZ (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT FOO (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"MULTIPOINT ((0 0, 1 1))", CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY},
        {"LINESTRING (0 0 1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY}, {"MULTILINESTRING ((0 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY},
        {"MULTIPOLYGON ((0 0, 1 0, 0 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT (,1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT (1 2,)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT (1 2,,)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"LINESTRING (,0 0,1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"LINESTRING (0 0,1 1,)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"LINESTRING (0 0,,1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"MULTIPOINT (,0 0,1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"MULTIPOINT (0 0,1 1,)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"MULTIPOINT ((,0 0),(1 1))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POLYGON ((,0 0,1 0,1 1,0 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POLYGON ((0 0,1 0,1 1,0 0,))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"MULTILINESTRING ((,0 0,1 1),(2 2,3 3))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"MULTILINESTRING ((0 0,1 1),,(2 2,3 3))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"MULTIPOLYGON (((,0 0,1 0,1 1,0 0)))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"MULTIPOLYGON (((0 0,1 0,1 1,0 0)),)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"MULTILINESTRING ((),(0 0,1 1))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"MULTIPOLYGON ((,))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POLYGON ((0 0, 1 0, 1 1, 0 1))", CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING},
        {"MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1)))", CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING},
        {"LINESTRING(5 10)", CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY},
        // EWKT prefixes.
        {"SRXX;POINT (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"SRID=abc;POINT (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"SRID=;POINT (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"SRID=4326 POINT (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"SRID=3857;POINT (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH},
        {"SRID=99999999999999;POINT (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH},
        // WKB's precedence: body structure, then the SRID, then closure and finiteness.
        {"SRID=3857;POINT (1 2", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"SRID=3857;LINESTRING (0 0)", CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY},
        {"SRID=3857;POLYGON ((0 0, 1 0, 1 1, 0 1))", CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH},
        {"SRID=3857;POINT (1e999 0)", CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH},
        {"SRID=3857;GEOMETRYCOLLECTION EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_GEOMETRY_COLLECTION},
        {"SRID=3857;MULTIPOINT EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH},
        {"SRID=3857;MULTIPOINT (EMPTY)", CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH},
        {"SRID=3857;MULTIPOINT (EMPTY, 1 1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION},
        // Nesting, dimensions and cardinality.
        {"", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"   ", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT()", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT (", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {")", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT EMPTYX", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT ZZ (1 2 3)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT Z M (1 2 3 4)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT MZ (1 2 3 4)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT (nan 0)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT (inf 0)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT (1 2 3 4 5)", CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION}, {"POINT Z (1 2)", CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION},
        {"POINT M (1 2 3 4)", CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION}, {"LINESTRING (0 0, 1 1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION},
        {"POLYGON ((0 0, 1 0, 0 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY}, {"POLYGON (0 0, 1 0, 1 1, 0 0)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"LINESTRING ((0 0, 1 1))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"MULTIPOINT ((0 0) (1 1))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POLYGON ((0 0, 1 0, 1 1, 0 0) (0 0, 1 0, 1 1, 0 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT (1 2)(3 4)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED}, {"POINT (1 2) ,", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"POINT (1e309 0)", CUGEO_GEOMETRY_CUDA_WKT_ROW_NONFINITE}, {"POINT (0 -1e309)", CUGEO_GEOMETRY_CUDA_WKT_ROW_NONFINITE},
        {"POINT (1.7976931348623159e308 0)", CUGEO_GEOMETRY_CUDA_WKT_ROW_NONFINITE},
        // Typed rejections.
        {"GEOMETRYCOLLECTION(POINT(1 2))", CUGEO_GEOMETRY_CUDA_WKT_ROW_GEOMETRY_COLLECTION},
        {"GEOMETRYCOLLECTION EMPTY", CUGEO_GEOMETRY_CUDA_WKT_ROW_GEOMETRY_COLLECTION},
        {"MULTIPOINT (EMPTY, 1 1)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"MULTIPOINT ((1 1), EMPTY)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"MULTIPOLYGON (EMPTY, ((0 0,1 0,1 1,0 0)))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"MULTILINESTRING ((0 0, 1 1), empty)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID}, {"MULTIPOINT (EMPTY)", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY},
        {"MULTIPOLYGON Z (EMPTY, EMPTY)", CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY}, {"POLYGON (EMPTY)", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        // Ring closure through Eisel-Lemire (more than 19 digits, settled by
        // w and w+1) and through the exact pass (exact halfway cases).
        {"POLYGON ((0.10000000000000000555 0, 1 0, 1 1, 0.1 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POLYGON ((0.1 0, 1 0, 1 1, 0.10000000000000002 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING},
        {"POLYGON ((1.00000000000000011102230246251565404236316680908203125 0, 2 0, 2 2, 1 0))", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POLYGON ((1.00000000000000011102230246251565404236316680908203126 0, 2 0, 2 2, 1 0))",
         CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING},
        {"MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((1 5, 6 5, 6 6, 1.00000000000000011102230246251565404236316680908203125 5)))",
         CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
        {"POINT (1.00000000000000011102230246251565404236316680908203126 1e-1000)", CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
    };
    std::vector<std::string> rows;
    for (const auto& c : cases) rows.push_back(c.wkt);
    for (bool wide : {false, true}) {
        Options o;
        o.wide = wide;
        o.srid = 4326;
        o.kind = CUGEO_GEOMETRY_CUDA_ANY;
        o.emit = false;
        const Decoded d = decode(rows, o);
        uint64_t rejected = 0, first = UINT64_MAX;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (d.row_status[i] != cases[i].status)
                throw std::runtime_error("row " + std::to_string(i) + " \"" + rows[i] + "\": status " +
                                         std::to_string(d.row_status[i]) + ", expected " +
                                         std::to_string(cases[i].status));
            if (cases[i].status >= CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED) {
                ++rejected;
                if (first == UINT64_MAX) first = i;
            }
        }
        expect(d.status.rejected_rows == rejected, "rejected row count");
        expect(~d.status.row_error == ((first << 8) | cases[first].status), "first rejected row");
        expect(!d.status.offset_error, "no offset error");
        expect(d.status.exact_rows == 4 && d.status.exact_slots == 4, "exact-pass rows and slots");
    }
}

std::vector<double> xyzm(std::initializer_list<double> values) { return values; }
void expect_coordinates(const Decoded& d, const std::vector<double>& want, const std::string& what) {
    expect(d.coordinates.size() == want.size(), what + ": coordinate count");
    for (size_t i = 0; i < want.size(); ++i)
        if (bits(d.coordinates[i]) != bits(want[i]))
            throw std::runtime_error(what + ": slot " + std::to_string(i) + " = " + std::to_string(d.coordinates[i]) +
                                     ", expected " + std::to_string(want[i]));
}

void test_points() {
    const std::vector<std::string> rows = {
        "POINT(1.5 -2.3)", "POINT Z (1 2 3)", "POINT M (1 2 4)", "POINT ZM (1 2 3 4)", "POINT (5 6 7)",
        "POINT (5 6 7 8)", "POINT EMPTY", "POINT (9 9)", "POINT (1)", "SRID=4326;POINT(-80.92302345678 25.12345678901)",
        "LINESTRING (0 0, 1 1)", "MULTIPOINT (1 1)"};
    for (bool wide : {false, true}) {
        Options o;
        o.wide = wide;
        o.srid = 4326;
        o.bit_offset = 5;
        o.kind = CUGEO_GEOMETRY_CUDA_POINT;
        o.valid = {true, true, true, true, true, true, true, false, true, true, true, true};
        const Decoded d = decode(rows, o);
        expect(d.kind == CUGEO_GEOMETRY_CUDA_POINT, "point layout");
        expect(d.status.family_mask == 1u && d.status.rejected_rows == 3, "point packet");
        expect(d.row_status[10] == CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY && d.row_status[11] == CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY,
               "families outside the Point kind");
        expect(d.status.axes_mask == ((1u << CUGEO_GEOMETRY_CUDA_XY) | (1u << CUGEO_GEOMETRY_CUDA_XYZ) | (1u << CUGEO_GEOMETRY_CUDA_XYM) | (1u << CUGEO_GEOMETRY_CUDA_XYZM)),
               "point axes");
        expect(d.states == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                                CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NULL,
                                                CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NULL},
               "point states");
        expect(d.dimensions == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_XYM, CUGEO_GEOMETRY_CUDA_XYZM, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_XYZM,
                                                    CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY},
               "point dimensions");
        expect(d.row_status[7] == CUGEO_GEOMETRY_CUDA_WKT_ROW_NULL && d.row_status[8] == CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION, "point statuses");
        expect_coordinates(d, {1.5, -2.3, 0, 0, 1, 2, 3, 0, 1, 2, 0, 4, 1, 2, 3, 4, 5, 6, 7, 0, 5, 6, 7, 8, 0, 0, 0, 0,
                               0, 0, 0, 0, 0, 0, 0, 0, -80.92302345678, 25.12345678901, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                           "points");
    }
    // As for WKB, the keyword decides a family the kind does not admit before
    // the body or the SRID is examined.
    Options o;
    o.srid = 4326;
    o.kind = CUGEO_GEOMETRY_CUDA_POINT;
    o.emit = false;
    const Decoded d = decode({"LINESTRING (0 0", "SRID=3857;MULTIPOINT (1 1)", "SRID=3857;POINT (1 2)"}, o);
    expect(d.row_status == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY, CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY,
                                                CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH},
           "family admission precedes the body and the SRID");
}

void test_regions() {
    const std::vector<std::string> rows = {
        "LINESTRING(0 0, 1 1, 2 2)",
        "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0),(2 2, 8 2, 8 8, 2 8, 2 2))",
        "MULTIPOLYGON(((0 0, 1 0, 1 1, 0 0)), ((2 2, 3 2, 3 3, 2 2), (2.1 2.1, 2.2 2.1, 2.2 2.2, 2.1 2.1)))",
        "MULTIPOINT((0 0), (1 1))",
        "MULTIPOINT (3 3, 4 4, 5 5)",
        "MULTILINESTRING((0 0, 1 1), (2 2, 3 3, 4 4))",
        "LINESTRING EMPTY",
        "POLYGON((0 0, 1 0, 1 1, 0 0))",
        "POLYGON EMPTY",
        "LINESTRING Z (1 2 3, 4 5 6)",
        "LINESTRING M (1 2 3, 4 5 6)",
        "POLYGON ZM ((0 0 1 2, 1 0 3 4, 1 1 5 6, 0 0 7 8))",
        "MULTIPOLYGON EMPTY",
    };
    for (uint32_t kind : {uint32_t(CUGEO_GEOMETRY_CUDA_ANY), uint32_t(CUGEO_GEOMETRY_CUDA_REGION)}) {
        Options o;
        o.prefix = 13;
        o.valid = std::vector<bool>(rows.size(), true);
        o.valid[7] = false;
        o.kind = kind;
        const Decoded d = decode(rows, o);
        expect(d.kind == CUGEO_GEOMETRY_CUDA_REGION && !d.status.rejected_rows, "region layout");
        // MultiPoint and MultiLineString are admitted under CUGEO_GEOMETRY_CUDA_REGION as for WKB.
        expect(d.status.family_mask == 0x3eu, "region families");
        expect(d.states[6] == CUGEO_GEOMETRY_CUDA_EMPTY && d.states[7] == CUGEO_GEOMETRY_CUDA_NULL && d.states[8] == CUGEO_GEOMETRY_CUDA_EMPTY && d.states[12] == CUGEO_GEOMETRY_CUDA_EMPTY,
               "region states");
        // The NULL row holds the lowest family of the column, LineString.
        expect(d.families == std::vector<uint8_t>{2, 3, 6, 4, 4, 5, 2, 2, 3, 2, 2, 3, 6}, "region families per row");
        expect(d.dimensions[9] == CUGEO_GEOMETRY_CUDA_XYZ && d.dimensions[10] == CUGEO_GEOMETRY_CUDA_XYM && d.dimensions[11] == CUGEO_GEOMETRY_CUDA_XYZM,
               "region dimensions");
        // Parts: LS 1, P 1, MP 2, MPt 2, MPt 3, MLS 2, empty 0, NULL 0, empty 0, LS 1, LS 1, P 1, empty 0.
        expect(d.row_parts == std::vector<uint64_t>{0, 1, 2, 4, 6, 9, 11, 11, 11, 11, 12, 13, 14, 14}, "row_parts");
        expect(d.part_rings == std::vector<uint64_t>{0, 1, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, "part_rings");
        expect(d.ring_coordinates ==
                   std::vector<uint64_t>{0, 3, 8, 13, 17, 21, 25, 26, 27, 28, 29, 30, 32, 35, 37, 39, 43},
               "ring_coordinates");
        expect(d.totals.vertices == 43 && d.totals.rings == 16 && d.totals.parts == 14, "region totals");
        // Spot-check ordinates, including the unused-slot policy.
        const auto& c = d.coordinates;
        auto vertex = [&](uint64_t v) { return std::vector<double>(c.begin() + 4 * v, c.begin() + 4 * v + 4); };
        expect(vertex(2) == xyzm({2, 2, 0, 0}), "linestring vertex");
        expect(vertex(8) == xyzm({2, 2, 0, 0}), "polygon hole vertex");
        expect(vertex(21) == xyzm({2.1, 2.1, 0, 0}), "multipolygon hole vertex");
        expect(vertex(26) == xyzm({1, 1, 0, 0}) && vertex(29) == xyzm({5, 5, 0, 0}), "multipoint vertices");
        expect(vertex(34) == xyzm({4, 4, 0, 0}), "multilinestring vertex");
        expect(vertex(36) == xyzm({4, 5, 6, 0}), "linestring Z vertex");
        expect(vertex(37) == xyzm({1, 2, 0, 3}), "linestring M vertex");
        expect(vertex(42) == xyzm({0, 0, 7, 8}), "polygon ZM vertex");
    }
}

void test_empty_members() {
    using namespace region_members;
    const auto cases =
        read_text_cases(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/empty-members-text.tsv", "wkt");
    std::vector<std::string> rows;
    std::vector<bool> valid;
    std::vector<Row> want_rows;
    std::vector<uint8_t> want_status;
    uint64_t rejected = 0, ringless = 0;
    for (const auto& c : cases) {
        // The decoder routes a column mixing Point and region rows; this harness emits one kind.
        if (c.message.empty() && c.row.family == 1) continue;
        rows.push_back(c.text);
        valid.push_back(true);
        want_rows.push_back(c.row);
        want_status.push_back(!c.message.empty()                ? rejection_status(c.message)
                              : c.row.state == CUGEO_GEOMETRY_CUDA_EMPTY       ? uint8_t(CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY)
                                                                 : uint8_t(CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID));
        rejected += !c.message.empty();
        for (const auto& member : c.row.members) ringless += c.row.family >= 4 && member.empty();
        if (rows.size() % 9 == 4) {
            rows.push_back("MULTIPOINT (EMPTY, 1 1)");
            valid.push_back(false);
            want_rows.emplace_back();
            want_status.push_back(CUGEO_GEOMETRY_CUDA_WKT_ROW_NULL);
        }
    }
    expect(rejected != 0 && ringless != 0, "empty-member fixture lacks cases");
    const Layout want(decoded_rows(want_rows));
    for (bool wide : {false, true}) {
        Options o;
        o.wide = wide;
        o.bit_offset = 3;
        o.valid = valid;
        o.kind = CUGEO_GEOMETRY_CUDA_ANY;
        const Decoded d = decode(rows, o);
        for (size_t i = 0; i < rows.size(); ++i)
            if (d.row_status[i] != want_status[i])
                throw std::runtime_error("EMPTY members: \"" + rows[i] + "\": status " + std::to_string(d.row_status[i]) +
                                         ", expected " + std::to_string(want_status[i]));
        expect(d.status.rejected_rows == rejected && d.kind == CUGEO_GEOMETRY_CUDA_REGION, "EMPTY members: packet");
        cugeo_geometry_cuda_geometry_desc got = want.desc(cugeo_geometry_cuda_geometry_identity{});
        got.coordinates = d.coordinates.data();
        got.coordinates_bytes = d.coordinates.size() * sizeof(double);
        got.states = d.states.data();
        got.dimensions = d.dimensions.data();
        got.families = d.families.data();
        got.states_bytes = d.states.size();
        got.dimensions_bytes = d.dimensions.size();
        got.families_bytes = d.families.size();
        got.row_parts = d.row_parts.data();
        got.part_rings = d.part_rings.data();
        got.ring_coordinates = d.ring_coordinates.data();
        got.row_parts_bytes = d.row_parts.size() * 8;
        got.part_rings_bytes = d.part_rings.size() * 8;
        got.ring_coordinates_bytes = d.ring_coordinates.size() * 8;
        const std::string differs = span_difference(want.desc(cugeo_geometry_cuda_geometry_identity{}), got);
        expect(differs.empty(), "EMPTY members: " + differs + " differ from PostGIS's member lists");
    }
}

void test_offsets() {
    // Bad offsets fail the column through the separate offset slot, whatever
    // the rows' content; offsets of NULL rows are never read.
    const std::vector<std::string> rows = {"POINT (1 2)", "POINT (3 4)"};
    for (bool wide : {false, true}) {
        std::vector<int64_t> bad_values[] = {{0, 11, 999}, {0, 11, 5}, {-1, 11, 22}};
        for (auto& values : bad_values) {
            std::string chars = rows[0] + rows[1];
            std::vector<uint8_t> offset_bytes;
            for (auto v : values) {
                if (wide) offset_bytes.insert(offset_bytes.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 8);
                else {
                    int32_t narrow = int32_t(v);
                    offset_bytes.insert(offset_bytes.end(), reinterpret_cast<uint8_t*>(&narrow), reinterpret_cast<uint8_t*>(&narrow) + 4);
                }
            }
            Device<uint8_t> d_chars(std::vector<uint8_t>(chars.begin(), chars.end())), d_offsets(offset_bytes);
            Device<uint8_t> row_status(2);
            Device<uint32_t> row_info(2);
            Device<uint8_t> packet(3 * sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
            auto* counts = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(packet.data);
            auto* status = reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts + 3);
            cuda_ok(cudaMemset(status, 0, sizeof *status));
            const uint8_t bitmap_bits[] = {uint8_t(values[0] < 0 ? 2 : 3)};  // a negative start row is NULL
            Device<uint8_t> bitmap(std::vector<uint8_t>(bitmap_bits, bitmap_bits + 1));
            uint64_t plan_bytes = 0;
            cuda_ok(cugeo_geometry_cuda_cpp_text_plan_scratch(2, &plan_bytes, nullptr));
            Device<uint8_t> plan_scratch(plan_bytes);
            cuda_ok(cugeo_geometry_cuda_cpp_wkt_plan_rows(d_chars.data, chars.size(), d_offsets.data, wide ? 8 : 4, bitmap.data, 0, 2, 0,
                                         CUGEO_GEOMETRY_CUDA_ANY, row_status.data, row_info.data, counts, status, plan_scratch.data,
                                         plan_bytes, nullptr, nullptr, 0));
            cugeo_geometry_cuda_cpp_text_status s{};
            cuda_ok(cudaMemcpy(&s, status, sizeof s, cudaMemcpyDeviceToHost));
            const auto st = row_status.get();
            if (values[0] < 0) {
                // Row 0 is NULL, so its negative start is never read; row 1 is fine.
                expect(!s.offset_error && st[0] == CUGEO_GEOMETRY_CUDA_WKT_ROW_NULL && st[1] == CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID, "NULL row offsets unread");
            } else {
                expect(~s.offset_error == ((1ull << 8) | CUGEO_GEOMETRY_CUDA_WKT_ROW_BAD_OFFSETS) && st[1] == CUGEO_GEOMETRY_CUDA_WKT_ROW_BAD_OFFSETS &&
                           st[0] == CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID && !s.row_error,
                       "bad offsets");
            }
        }
    }
    // Planning refuses an unknown offset width.
    Device<uint8_t> packet(sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
    auto* counts = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(packet.data);
    expect(cugeo_geometry_cuda_cpp_wkt_plan_rows(nullptr, 0, nullptr, 2, nullptr, 0, 0, 0, CUGEO_GEOMETRY_CUDA_ANY, nullptr, nullptr, counts,
                                   reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts + 1), nullptr, 0, nullptr, nullptr, 0) ==
               cudaErrorInvalidValue,
           "offset width");
    expect(cugeo_geometry_cuda_cpp_wkt_plan_rows(nullptr, 0, nullptr, 4, nullptr, 0, 0, 0, 9, nullptr, nullptr, counts,
                                   reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts + 1), nullptr, 0, nullptr, nullptr, 0) ==
               cudaErrorInvalidValue,
           "unknown kind");
}

void test_empty_column() {
    const Decoded d = decode({});
    expect(d.row_status.empty() && !d.totals.parts && !d.totals.vertices && !d.status.family_mask, "empty column");
    expect(d.kind == CUGEO_GEOMETRY_CUDA_REGION && d.row_parts == std::vector<uint64_t>{0} && d.part_rings == std::vector<uint64_t>{0} &&
               d.ring_coordinates == std::vector<uint64_t>{0},
           "empty column endpoints");
}

// Values: random tokens, the exact-bits list and long tokens, as
// Point rows (slot conversion) and as polygon rings (closure and slots).
void test_values() {
    std::vector<std::string> tokens = {
        "1.234567890123456789", "9007199254740993", "2.2250738585072014e-308", "4.9406564584124654e-324",
        "1.7976931348623157e308", "0.1000000000000000055511151231257827021181583404541015625",
        "1.00000000000000011102230246251565404236316680908203125",
        "1.00000000000000011102230246251565404236316680908203126",
        "2.4703282292062327208828439643411068618252990130716e-324", "1000000000000000128", "1e-1000000",
        "-1e-1000000", "0e1000000", "-0e1000000", "0e-1000000", "-0e-1000000", "-80.123", "27.456", "1.5e2",
        "-2.3E-4", "+.5", "5.", "-0", "1e22", "1e23"};
    tokens.push_back("1." + std::string(767, '0') + "1");
    tokens.push_back("1." + std::string(900, '0') + "1");
    std::mt19937_64 rng(7);
    for (int i = 0; i < 30000; ++i) {
        char buffer[64];
        uint64_t b = rng() & 0x7fefffffffffffffull;
        if (i % 3 == 0) b = bits(double(int64_t(rng() % 3600000) - 1800000) / 10000.0);  // geographic
        if (rng() & 1) b |= 1ull << 63;
        double value;
        std::memcpy(&value, &b, 8);
        std::snprintf(buffer, sizeof buffer, "%.*g", 1 + int(rng() % 17), value);
        if (std::isfinite(std::strtod(buffer, nullptr))) tokens.push_back(buffer);
        if (i % 5 == 0) {
            std::string long_token = std::to_string(rng() % 1000000) + "." + std::to_string(rng()) + std::to_string(rng());
            tokens.push_back(long_token);
        }
    }
    std::vector<std::string> points;
    for (size_t i = 0; i < tokens.size(); ++i) points.push_back("POINT (" + tokens[i] + " " + tokens[tokens.size() - 1 - i] + ")");
    for (bool wide : {false, true}) {
        Options o;
        o.wide = wide;
        const Decoded d = decode(points, o);
        expect(!d.status.rejected_rows && d.kind == CUGEO_GEOMETRY_CUDA_POINT, "value rows admitted");
        for (size_t i = 0; i < tokens.size(); ++i) {
            const double x = std::strtod(tokens[i].c_str(), nullptr), y = std::strtod(tokens[tokens.size() - 1 - i].c_str(), nullptr);
            if (bits(d.coordinates[4 * i]) != bits(x) || bits(d.coordinates[4 * i + 1]) != bits(y))
                throw std::runtime_error("value row " + std::to_string(i) + " " + points[i].substr(0, 80));
        }
    }
    // Rings: each ring closes with a differently spelled equal value.
    std::vector<std::string> rings;
    std::vector<std::vector<double>> expected;
    for (size_t i = 0; i + 1 < tokens.size() && rings.size() < 5000; i += 7) {
        const std::string& a = tokens[i];
        const double value = std::strtod(a.c_str(), nullptr);
        if (!std::isfinite(value)) continue;
        char spelled[64];
        std::snprintf(spelled, sizeof spelled, "%.17e", value);
        rings.push_back("POLYGON ((" + a + " 0, 1 " + tokens[i + 1] + ", 2 2, " + spelled + " 0))");
        expected.push_back({value, 0, std::strtod(tokens[i + 1].c_str(), nullptr), std::strtod(spelled, nullptr)});
    }
    const Decoded d = decode(rings);
    expect(!d.status.rejected_rows, "value rings admitted");
    for (size_t r = 0; r < rings.size(); ++r) {
        const double* ring = d.coordinates.data() + 16 * r;
        if (bits(ring[0]) != bits(expected[r][0]) || bits(ring[5]) != bits(expected[r][2]) ||
            bits(ring[12]) != bits(expected[r][3]))
            throw std::runtime_error("value ring " + std::to_string(r) + " " + rings[r].substr(0, 100));
    }
}
}  // namespace

int main() {
    try {
        cuda_ok(cudaSetDevice(0));
        cuda_ok(cugeo_geometry_cuda_cpp_wkt_ready());
        test_statuses();
        test_points();
        test_regions();
        test_empty_members();
        test_offsets();
        test_empty_column();
        test_values();
        std::puts("wkt_read: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "wkt_read: %s\n", e.what());
        return 1;
    }
}
