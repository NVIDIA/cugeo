// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/geometry/region_layout.h"
#include "../../src/io/geojson_frame.h"
#include "../../src/io/geojson_read.h"
#include "../../src/io/wkt_read.h"
#include "../sdk/region_members_fixture.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <chrono>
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
        std::vector<T> out(n < count ? n : count);
        if (!out.empty()) cuda_ok(cudaMemcpy(out.data(), data, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
// Exactly sized device copy of a text (no terminator), so the sanitizer sees
// any read past its end.
Device<uint8_t> upload(const std::string& text) { return Device<uint8_t>(std::vector<uint8_t>(text.begin(), text.end())); }

// ---- Geometry rows ----------------------------------------------------------------
struct Format {
    decltype(&cugeo_geometry_cuda_cpp_wkt_plan_rows) plan;
    decltype(&cugeo_geometry_cuda_cpp_wkt_emit) emit;
};
const Format GEOJSON{cugeo_geometry_cuda_cpp_geojson_plan_rows, cugeo_geometry_cuda_cpp_geojson_emit};
const Format WKT{cugeo_geometry_cuda_cpp_wkt_plan_rows, cugeo_geometry_cuda_cpp_wkt_emit};

struct Options {
    uint32_t width = 8;         // 4, 8 (offsets) or 16 (spans, rows placed in reverse order)
    uint64_t bit_offset = 0;
    int32_t srid = 4326;
    uint32_t kind = CUGEO_GEOMETRY_CUDA_ANY;
    std::vector<bool> valid;    // offsets only; empty: no bitmap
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

Decoded decode(const Format& format, const std::vector<std::string>& rows, const Options& o = {}) {
    const uint64_t n = rows.size();
    std::string chars;
    std::vector<uint8_t> addressing;
    auto append = [&](const void* p, size_t bytes) {
        addressing.insert(addressing.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + bytes);
    };
    if (o.width == 16) {
        std::vector<uint64_t> spans(2 * n);
        chars = "#";
        for (uint64_t k = n; k-- > 0;) {
            spans[2 * k] = chars.size();
            chars += rows[k];
            spans[2 * k + 1] = chars.size();
            chars += "#";
        }
        append(spans.data(), spans.size() * 8);
    } else {
        chars = "#";  // a sliced column: the first row starts past 0
        std::vector<int64_t> offsets(n + 1);
        for (uint64_t i = 0; i < n; ++i) {
            offsets[i] = int64_t(chars.size());
            chars += rows[i];
        }
        offsets[n] = int64_t(chars.size());
        for (int64_t v : offsets) {
            const int32_t narrow = int32_t(v);
            if (o.width == 8) append(&v, 8);
            else append(&narrow, 4);
        }
    }
    std::vector<uint8_t> bitmap;
    if (!o.valid.empty()) {
        bitmap.assign((o.bit_offset + n + 7) / 8 + 1, 0);
        for (uint64_t i = 0; i < n; ++i)
            if (o.valid[i]) bitmap[(o.bit_offset + i) / 8] |= uint8_t(1u << ((o.bit_offset + i) % 8));
    }
    Device<uint8_t> d_chars = upload(chars), d_rows(addressing), d_bitmap(bitmap);
    Device<uint8_t> row_status(n);
    Device<uint32_t> row_info(n);
    Device<uint8_t> packet((n + 1) * sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
    auto* counts = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(packet.data);
    auto* status = reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts + n + 1);
    cuda_ok(cudaMemset(status, 0, sizeof(cugeo_geometry_cuda_cpp_text_status)));
    uint64_t plan_bytes = 0, scan_bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_text_plan_scratch(n, &plan_bytes, nullptr));
    Device<uint8_t> plan_scratch(plan_bytes);
    cuda_ok(format.plan(d_chars.data, chars.size(), d_rows.data, o.width, bitmap.empty() ? nullptr : d_bitmap.data,
                        o.bit_offset, n, o.srid, o.kind, row_status.data, row_info.data, counts, status,
                        plan_scratch.data, plan_bytes, nullptr, nullptr, 0));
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
    const uint32_t point_bit = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
    expect(!(out.status.family_mask & point_bit) || out.status.family_mask == point_bit,
           "fixture mixes Point and region rows");
    out.kind = out.status.family_mask == point_bit || (o.kind == CUGEO_GEOMETRY_CUDA_POINT) ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
    const bool region = out.kind == CUGEO_GEOMETRY_CUDA_REGION;
    const uint64_t vertices = region ? out.totals.vertices : n;
    Device<double> coordinates(vertices * 4);
    Device<uint8_t> states(n), dimensions(n), families(n);
    Device<uint64_t> row_parts(n + 1), part_rings(out.totals.parts + 1), ring_coordinates(out.totals.rings + 1);
    uint64_t emit_bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_text_emit_scratch(vertices, out.status.exact_slots, &emit_bytes, nullptr));
    Device<uint8_t> emit_scratch(emit_bytes);
    cuda_ok(format.emit(d_chars.data, chars.size(), d_rows.data, o.width, n, row_info.data, counts, out.kind,
                        coordinates.data, vertices, states.data, dimensions.data, region ? families.data : nullptr,
                        cugeo_geometry_cuda::geometry::null_family(out.status.family_mask, 3), region ? row_parts.data : nullptr,
                        region ? part_rings.data : nullptr, out.totals.parts,
                        region ? ring_coordinates.data : nullptr, out.totals.rings, out.status.exact_slots,
                        emit_scratch.data, emit_bytes, nullptr, nullptr));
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

std::string point(const std::string& coordinates) {
    return "{\"type\":\"Point\",\"coordinates\":" + coordinates + "}";
}
std::string geometry(const std::string& type, const std::string& coordinates, const std::string& extra = "") {
    return "{\"type\":\"" + type + "\",\"coordinates\":" + coordinates + extra + "}";
}
const std::string CRS84 = "{\"type\":\"name\",\"properties\":{\"name\":\"urn:ogc:def:crs:OGC:1.3:CRS84\"}}";
const std::string CRS84_SHORT = "{\"properties\":{\"name\":\"urn:ogc:def:crs:OGC::CRS84\"},\"type\":\"name\"}";
const std::string EPSG4326 = "{\"type\":\"name\",\"properties\":{\"name\":\"EPSG:4326\"}}";

struct StatusCase {
    std::string json;
    uint8_t status;
};
void test_statuses() {
    const std::string square = "[[[0,0],[1,0],[1,1],[0,0]]]";
    std::string deep = "[1,2]";
    for (int i = 0; i < 130; ++i) deep = "[" + deep + "]";
    std::string nested_ok = "0", nested_bad = "0";
    for (int i = 0; i < 127; ++i) nested_ok = "[" + nested_ok + "]";  // member value: 127 levels
    for (int i = 0; i < 128; ++i) nested_bad = "[" + nested_bad + "]";
    const std::vector<StatusCase> cases = {
        // Admitted rows: every family, whitespace, member order, foreign
        // members, escapes, numbers, 3D and the null literal.
        {point("[1,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {" \t\r\n{ \"type\" :\t\"Point\" ,\n \"coordinates\" : [ 1 ,\r2 ] }\n ", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {"{\"coordinates\":[1,2],\"type\":\"Point\"}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {"{\"typ\\u0065\":\"Po\\u0069nt\",\"coord\\u0069nates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {"{\"type\":\"Point\",\"bbox\":[0,0,1,1],\"coordinates\":[1,2],\"geometries\":[1],"
         "\"properties\":{\"type\":\"Polygon\",\"coordinates\":[[\"x\"]]},\"x\":{\"coordinates\":null},\"y\":\"\\\"}\"}",
         CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {point("[-0,0.0]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID}, {point("[1E2,-2.5e-3]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {point("[1e+2,0e0]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {point("[123456789012345678901234567890,1.7976931348623157e308]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {point("[1e-400,-0.0e-9999]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID}, {point("[1,2,3]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("LineString", "[[0,0],[1,1]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("LineString", "[[179.5,0],[-179.5,1]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("Polygon", "[[[0,0],[10,0],[10,10],[0,0]],[[2,2],[3,2],[3,3],[2,2]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("MultiPoint", "[[0,0],[1,1]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("MultiLineString", "[[[0,0],[1,1]],[[2,2],[3,3]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("MultiPolygon", "[" + square + "," + square + "]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("Polygon", "[[[0,0,0],[1,0,0],[1,1,0],[0,0,5]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("Point", "[1,2]", ",\"crs\":null"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("Point", "[1,2]", ",\"crs\":" + CRS84), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("Point", "[1,2]", ",\"crs\":" + CRS84_SHORT), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("Point", "[1,2]", ",\"p\":" + nested_ok), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {"null", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NULL}, {" \n null\t", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NULL},
        // EMPTY.
        {point("[]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY}, {geometry("LineString", "[ ]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY},
        {geometry("Polygon", "[\n]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY}, {geometry("MultiPoint", "[]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY},
        {geometry("MultiLineString", "[]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY},
        {geometry("MultiPolygon", "[]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY},
        // RFC 8259 syntax.
        {"", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {"  ", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {"nul", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"null x", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {"nullnull", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"[1,2]", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {"\"Point\"", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {"{\"type\":\"Point\",\"coordinates\":[1,2]", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {point("[1,2]") + "}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {point("[1,2]") + ",", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {point("[1,2]") + point("[1,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\" \"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{'type':'Point','coordinates':[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{type:\"Point\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\"=\"Point\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Po\\qnt\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"x\":\"\\u12\"}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"x\":\"a\nb\"}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"x\":\"\xff\"}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"x\":\"\xc0\xaf\"}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"x\":\"\xed\xa0\x80\"}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"x\":\"\xe2\x82\"}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"x\":\"\xe2\x82\xac \xf0\x9f\x98\x80\"}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"x\":tru}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":[1,2]}\f", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        // Numbers outside the JSON grammar are JSON syntax errors.
        {point("[+1,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {point("[.5,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {point("[5.,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {point("[01,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {point("[1e,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {point("[-,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {point("[NaN,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {point("[Infinity,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {point("[0x10,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {point("[1 2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {point("[1,,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {point("[,1,2]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {point("[1,2,]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {point("[1,\"2\"]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {point("[1,null]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        // Nesting (the object is one level; member values may nest 127).
        {point(deep), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NESTING},
        {geometry("Point", "[1,2]", ",\"p\":" + nested_bad), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NESTING},
        // Duplicates, then type, then GeometryCollection, then coordinates.
        {"{\"type\":\"Point\",\"type\":\"Point\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DUPLICATE_MEMBER},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DUPLICATE_MEMBER},
        {"{\"type\":\"Point\",\"coordinates\":[1,2],\"crs\":null,\"cr\\u0073\":null}",
         CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DUPLICATE_MEMBER},
        {"{\"type\":\"Pointless\",\"type\":\"Point\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DUPLICATE_MEMBER},
        {"{\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE}, {"{}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE},
        {"{\"type\":\"point\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE},
        {"{\"type\":\"POINT\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE},
        {"{\"type\":\"Point \",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE},
        {"{\"type\":1,\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE},
        {"{\"type\":null,\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE},
        {"{\"type\":\"Feature\",\"geometry\":null}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE},
        {"{\"type\":\"GeometryCollection\",\"geometries\":[" + point("[0,0]") + "]}",
         CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_GEOMETRY_COLLECTION},
        {"{\"type\":\"GeometryCollection\",\"geometries\":[],\"crs\":" + EPSG4326 + "}",
         CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_GEOMETRY_COLLECTION},
        {"{\"type\":\"Point\"}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":null}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":{}}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {"{\"type\":\"Point\",\"coordinates\":1}", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        // Coordinates structure per family.
        {point("[[1,2]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED}, {point("[1,[2]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {geometry("LineString", "[0,0]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {geometry("LineString", "[[[0,0],[1,1]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {geometry("LineString", "[[0,0],1]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {geometry("LineString", "[[0,0][1,1]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {geometry("Polygon", "[[0,0],[1,0],[1,1],[0,0]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {geometry("MultiPolygon", "[[[0,0],[1,0],[1,1],[0,0]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {geometry("MultiPoint", "[0,0]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        // Dimensions: 2 or 3 numbers, the same for every position.
        {point("[1]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION}, {point("[1,2,3,4]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION},
        {geometry("LineString", "[[0,0],[1,1,1]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION},
        {geometry("LineString", "[[0,0,0],[1,1]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION},
        {geometry("MultiPoint", "[[0,0],[1,1,1]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION},
        {geometry("MultiPolygon", "[" + square + ",[[[0,0,1],[1,0,1],[1,1,1],[0,0,1]]]]"),
         CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION},
        {geometry("LineString", "[[0,0],[]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION},
        // Cardinality and empty members.
        {geometry("LineString", "[[0,0]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CARDINALITY},
        {geometry("MultiLineString", "[[[0,0],[1,1]],[[2,2]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CARDINALITY},
        {geometry("Polygon", "[[[0,0],[1,0],[0,0]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CARDINALITY},
        {geometry("Polygon", "[[]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CARDINALITY},
        {geometry("MultiPolygon", "[[[]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CARDINALITY},
        {geometry("MultiPoint", "[[]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY},
        {geometry("MultiPoint", "[[0,0],[]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("MultiLineString", "[[[0,0],[1,1]],[]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("MultiPolygon", "[[]," + square + "]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("MultiPolygon", "[[],[]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY},
        {geometry("MultiPoint", "[[],[1]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION},
        {geometry("MultiPoint", "[[][1,1]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED},
        {geometry("MultiLineString", "[[[0,0],[1,1]],[],[[2,2]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CARDINALITY},
        // Closure is XY bitwise (-0 differs from 0; Z is not compared).
        {geometry("Polygon", "[[[0,0],[1,0],[1,1],[0,1]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNCLOSED_RING},
        {geometry("Polygon", "[[[0,0],[1,0],[1,1],[-0,0]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNCLOSED_RING},
        {geometry("Polygon", "[[[0.0,0],[1,0],[1,1],[0e5,0.000]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("Polygon", "[[[0.1,0],[1,0],[1,1],[0.10000000000000000555,0]]]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("Polygon", "[[[1.00000000000000011102230246251565404236316680908203125,0],[2,0],[2,2],[1,0]]]"),
         CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
        {geometry("Polygon", "[[[1.00000000000000011102230246251565404236316680908203126,0],[2,0],[2,2],[1,0]]]"),
         CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNCLOSED_RING},
        {point("[1e309,0]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NONFINITE}, {point("[0,-1e309]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NONFINITE},
        {point("[1.7976931348623159e308,0]"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NONFINITE},
        // Legacy crs: only null or OGC CRS84 (under SRID 4326), decided after
        // the coordinates' structure and before closure and finiteness.
        {geometry("Point", "[1,2]", ",\"crs\":" + EPSG4326), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS},
        {geometry("Point", "[1,2]", ",\"crs\":\"urn:ogc:def:crs:OGC:1.3:CRS84\""), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS},
        {geometry("Point", "[1,2]", ",\"crs\":{\"type\":\"link\",\"properties\":{\"href\":\"x\"}}"),
         CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS},
        {geometry("Point", "[1,2]",
                  ",\"crs\":{\"type\":\"name\",\"properties\":{\"name\":\"urn:ogc:def:crs:OGC:1.3:CRS84\",\"x\":1}}"),
         CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS},
        {geometry("Point", "[1,2]", ",\"crs\":{}"), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS},
        {geometry("LineString", "[[0,0]]", ",\"crs\":" + EPSG4326), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CARDINALITY},
        {geometry("Polygon", "[[[0,0],[1,0],[1,1],[0,1]]]", ",\"crs\":" + EPSG4326), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS},
        {geometry("Point", "[1e999,0]", ",\"crs\":" + EPSG4326), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS},
        {geometry("MultiPoint", "[]", ",\"crs\":" + EPSG4326), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS},
        {geometry("MultiPoint", "[[],[]]", ",\"crs\":" + EPSG4326), CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS},
    };
    std::vector<std::string> rows;
    for (const auto& c : cases) rows.push_back(c.json);
    for (uint32_t width : {4u, 8u, 16u}) {
        Options o;
        o.width = width;
        o.emit = false;
        const Decoded d = decode(GEOJSON, rows, o);
        uint64_t rejected = 0, first = UINT64_MAX;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (d.row_status[i] != cases[i].status)
                throw std::runtime_error("row " + std::to_string(i) + " `" + rows[i].substr(0, 160) + "`: status " +
                                         std::to_string(d.row_status[i]) + ", expected " +
                                         std::to_string(cases[i].status) + " (width " + std::to_string(width) + ")");
            if (cases[i].status >= CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED) {
                ++rejected;
                if (first == UINT64_MAX) first = i;
            }
        }
        expect(d.status.rejected_rows == rejected, "rejected row count");
        expect(~d.status.row_error == ((first << 8) | cases[first].status), "first rejected row");
        expect(!d.status.offset_error, "no offset error");
    }
    // The grammar never compares CRS84 with the column SRID (the provider
    // pins it to 4326): a CRS84, crs-free or null-crs row is the same row.
    Options o;
    o.srid = 3857;
    o.emit = false;
    const Decoded d = decode(GEOJSON,
                             {geometry("Point", "[1,2]", ",\"crs\":" + CRS84), point("[1,2]"),
                              geometry("Point", "[1,2]", ",\"crs\":null")},
                             o);
    expect(d.row_status == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
           "CRS84 is never a mismatch");
    // The kind decides admission after the JSON and the members' presence,
    // before the coordinates' structure and the crs.
    o = Options{};
    o.kind = CUGEO_GEOMETRY_CUDA_POINT;
    o.emit = false;
    const Decoded k = decode(GEOJSON,
                             {geometry("LineString", "[[0,0]"), geometry("LineString", "7"),
                              "{\"type\":\"LineString\",\"type\":\"LineString\"}", geometry("LineString", "[[0,0]]"),
                              geometry("MultiPoint", "[]", ",\"crs\":" + EPSG4326), point("[1,2]")},
                             o);
    expect(k.row_status == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED,
                                                CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DUPLICATE_MEMBER, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNSUPPORTED_FAMILY,
                                                CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNSUPPORTED_FAMILY, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
           "family admission precedence");
}

void same_layout(const Decoded& g, const Decoded& w, const std::string& what) {
    expect(g.row_status == w.row_status, what + ": row statuses");
    expect(g.kind == w.kind && g.status.family_mask == w.status.family_mask && g.status.axes_mask == w.status.axes_mask &&
               g.status.rejected_rows == w.status.rejected_rows,
           what + ": packet");
    expect(g.totals.parts == w.totals.parts && g.totals.rings == w.totals.rings &&
               g.totals.vertices == w.totals.vertices,
           what + ": totals");
    expect(g.states == w.states && g.dimensions == w.dimensions && g.families == w.families, what + ": rows");
    expect(g.row_parts == w.row_parts && g.part_rings == w.part_rings && g.ring_coordinates == w.ring_coordinates,
           what + ": offsets");
    expect(g.coordinates.size() == w.coordinates.size(), what + ": coordinate count");
    for (size_t i = 0; i < g.coordinates.size(); ++i)
        if (bits(g.coordinates[i]) != bits(w.coordinates[i]))
            throw std::runtime_error(what + ": coordinate slot " + std::to_string(i));
}

// Equivalent GeoJSON and WKT rows give the same normalized layout.
void test_layouts() {
    struct Pair {
        std::string geojson, wkt;
    };
    const std::vector<Pair> regions = {
        {geometry("LineString", "[[0,0],[1,1],[2,2]]"), "LINESTRING (0 0, 1 1, 2 2)"},
        {geometry("Polygon", "[[[0,0],[10,0],[10,10],[0,10],[0,0]],[[2,2],[8,2],[8,8],[2,8],[2,2]]]"),
         "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 8 2, 8 8, 2 8, 2 2))"},
        {geometry("MultiPolygon",
                  "[[[[0,0],[1,0],[1,1],[0,0]]],[[[2,2],[3,2],[3,3],[2,2]],[[2.1,2.1],[2.2,2.1],[2.2,2.2],[2.1,2.1]]]]"),
         "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((2 2, 3 2, 3 3, 2 2), (2.1 2.1, 2.2 2.1, 2.2 2.2, 2.1 2.1)))"},
        {geometry("MultiPoint", "[[0,0],[1,1],[2,2]]"), "MULTIPOINT ((0 0), (1 1), (2 2))"},
        {geometry("MultiLineString", "[[[0,0],[1,1]],[[2,2],[3,3],[4,4]]]"),
         "MULTILINESTRING ((0 0, 1 1), (2 2, 3 3, 4 4))"},
        {geometry("LineString", "[]"), "LINESTRING EMPTY"},
        {"null", "POLYGON EMPTY"},  // a NULL row either way (the WKT row's validity bit is clear)
        {geometry("Polygon", "[]"), "POLYGON EMPTY"},
        {geometry("LineString", "[[1,2,3],[4,5,6]]"), "LINESTRING Z (1 2 3, 4 5 6)"},
        {geometry("Polygon", "[[[0,0,1],[1,0,3],[1,1,5],[0,0,7]]]"), "POLYGON Z ((0 0 1, 1 0 3, 1 1 5, 0 0 7))"},
        {geometry("MultiPoint", "[[1,2,3]]"), "MULTIPOINT Z ((1 2 3))"},
        // The antimeridian is not normalized: coordinates are stored as read.
        {geometry("LineString", "[[179.99999999999997,-0.5],[-179.99999999999997,0.5],[180,90],[-180,-90]]"),
         "LINESTRING (179.99999999999997 -0.5, -179.99999999999997 0.5, 180 90, -180 -90)"},
        {geometry("MultiPolygon", "[[[[170,10],[180,10],[180,20],[170,10]]],[[[-180,10],[-170,10],[-170,20],[-180,10]]]]"),
         "MULTIPOLYGON (((170 10, 180 10, 180 20, 170 10)), ((-180 10, -170 10, -170 20, -180 10)))"},
        {geometry("MultiPolygon", "[]"), "MULTIPOLYGON EMPTY"},
        {geometry("LineString", "[[0,0],[0,0]]", ",\"crs\":" + EPSG4326), "SRID=3857;LINESTRING (0 0, 0 0)"},
        {geometry("Polygon", "[[[0,0],[1,0],[1,1],[0,1]]]"), "POLYGON ((0 0, 1 0, 1 1, 0 1))"},
    };
    const std::vector<Pair> points = {
        {point("[1.5,-2.3]"), "POINT (1.5 -2.3)"}, {point("[1,2,3]"), "POINT Z (1 2 3)"},
        {point("[]"), "POINT EMPTY"}, {"null", "POINT (9 9)"},
        {point("[-80.92302345678,25.12345678901]"), "POINT (-80.92302345678 25.12345678901)"},
        {point("[-0,5e-324]"), "POINT (-0 5e-324)"}, {point("[1]"), "POINT (1)"},
        {point("[-180,90]"), "POINT (-180 90)"},
    };
    for (const auto* set : {&regions, &points}) {
        std::vector<std::string> g, w;
        std::vector<bool> valid;
        for (const auto& p : *set) {
            g.push_back(p.geojson);
            w.push_back(p.wkt);
            valid.push_back(p.geojson != "null");
        }
        Options wo;
        wo.valid = valid;
        wo.bit_offset = 3;
        const Decoded want = decode(WKT, w, wo);
        expect(want.status.rejected_rows == 2 || set == &points, "fixture rejections");
        for (uint32_t width : {4u, 8u, 16u}) {
            Options go;
            go.width = width;
            if (width != 16) {
                // A validity bit and (for spans) the null literal give the same NULL row.
                go.valid = valid;
                go.bit_offset = 3 + width;
            }
            const Decoded got = decode(GEOJSON, g, go);
            same_layout(got, want, std::string(set == &points ? "points" : "regions") + " width " +
                                       std::to_string(width));
        }
    }
    // Point columns take any mix of 2D and 3D rows; a Point kind rejects
    // region rows.
    Options o;
    o.kind = CUGEO_GEOMETRY_CUDA_POINT;
    const Decoded d = decode(GEOJSON, {point("[1,2]"), point("[1,2,3]"), geometry("LineString", "[[0,0],[1,1]]")}, o);
    expect(d.kind == CUGEO_GEOMETRY_CUDA_POINT && d.dimensions == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_XY} &&
               d.row_status[2] == CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNSUPPORTED_FAMILY &&
               d.status.axes_mask == ((1u << CUGEO_GEOMETRY_CUDA_XY) | (1u << CUGEO_GEOMETRY_CUDA_XYZ)),
           "mixed-dimension point column");
}

void test_empty_members() {
    using namespace region_members;
    const auto cases = read_text_cases(
        std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/empty-members-text.tsv", "geojson");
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
        want_status.push_back(!c.message.empty()          ? rejection_status(c.message)
                              : c.row.state == CUGEO_GEOMETRY_CUDA_EMPTY ? uint8_t(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY)
                                                           : uint8_t(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID));
        rejected += !c.message.empty();
        for (const auto& member : c.row.members) ringless += c.row.family >= 4 && member.empty();
        if (rows.size() % 9 == 4) {
            rows.push_back("null");
            valid.push_back(false);
            want_rows.emplace_back();
            want_status.push_back(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NULL);
        }
    }
    expect(rejected != 0 && ringless != 0, "empty-member fixture lacks cases");
    const Layout want(decoded_rows(want_rows));
    for (uint32_t width : {4u, 8u, 16u}) {
        Options o;
        o.width = width;
        if (width != 16) {
            o.valid = valid;
            o.bit_offset = 3;
        }
        const Decoded d = decode(GEOJSON, rows, o);
        for (size_t i = 0; i < rows.size(); ++i)
            if (d.row_status[i] != want_status[i])
                throw std::runtime_error("EMPTY members: `" + rows[i] + "`: status " + std::to_string(d.row_status[i]) +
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
        expect(differs.empty(), "EMPTY members, width " + std::to_string(width) + ": " + differs +
                                    " differ from PostGIS's member lists");
    }
}

// Values: JSON number tokens bit for bit against strtod, as Point rows and
// as closing ring vertices (the fast path, Eisel-Lemire and the exact pass).
void test_values() {
    std::vector<std::string> tokens = {
        "1.234567890123456789", "9007199254740993", "2.2250738585072014e-308", "4.9406564584124654e-324",
        "1.7976931348623157e308", "0.1000000000000000055511151231257827021181583404541015625",
        "1.00000000000000011102230246251565404236316680908203125",
        "1.00000000000000011102230246251565404236316680908203126",
        "2.4703282292062327208828439643411068618252990130716e-324", "1000000000000000128", "1e-1000000",
        "-1e-1000000", "0e1000000", "-0e1000000", "-0", "-0.0", "0", "-80.123", "27.456", "1.5e2", "-2.3E-4",
        "1E+22", "1e23", "123456789012345678901234567890e-10", "27.810000000000002", "-82.41799999999999",
        "79097.48514162877e-2", "1.5e-4"};
    tokens.push_back("1." + std::string(767, '0') + "1");
    tokens.push_back("-1." + std::string(900, '0') + "1");
    std::mt19937_64 rng(11);
    for (int i = 0; i < 30000; ++i) {
        char buffer[64];
        uint64_t b = rng() & 0x7fefffffffffffffull;
        if (i % 3 == 0) b = bits(double(int64_t(rng() % 3600000) - 1800000) / 10000.0);
        if (rng() & 1) b |= 1ull << 63;
        double value;
        std::memcpy(&value, &b, 8);
        std::snprintf(buffer, sizeof buffer, i % 2 ? "%.*g" : "%.*e", 1 + int(rng() % 17), value);
        if (std::isfinite(std::strtod(buffer, nullptr))) tokens.push_back(buffer);
        if (i % 5 == 0) tokens.push_back(std::to_string(rng() % 1000000) + "." + std::to_string(rng()) + std::to_string(rng()));
    }
    std::vector<std::string> rows;
    for (size_t i = 0; i < tokens.size(); ++i)
        rows.push_back(point("[" + tokens[i] + ", " + tokens[tokens.size() - 1 - i] + "]"));
    for (uint32_t width : {8u, 16u}) {
        Options o;
        o.width = width;
        const Decoded d = decode(GEOJSON, rows, o);
        expect(!d.status.rejected_rows && d.kind == CUGEO_GEOMETRY_CUDA_POINT, "value rows admitted");
        for (size_t i = 0; i < tokens.size(); ++i) {
            const double x = std::strtod(tokens[i].c_str(), nullptr),
                         y = std::strtod(tokens[tokens.size() - 1 - i].c_str(), nullptr);
            if (bits(d.coordinates[4 * i]) != bits(x) || bits(d.coordinates[4 * i + 1]) != bits(y))
                throw std::runtime_error("value row " + std::to_string(i) + " " + rows[i].substr(0, 100));
        }
    }
    std::vector<std::string> rings;
    std::vector<std::vector<double>> expected;
    for (size_t i = 0; i + 1 < tokens.size() && rings.size() < 5000; i += 7) {
        const double value = std::strtod(tokens[i].c_str(), nullptr);
        char spelled[64];
        std::snprintf(spelled, sizeof spelled, "%.17e", value);
        rings.push_back(geometry("Polygon", "[[[" + tokens[i] + ",0],[1," + tokens[i + 1] + "],[2,2],[" + spelled +
                                                ",0]]]"));
        expected.push_back({value, std::strtod(tokens[i + 1].c_str(), nullptr), std::strtod(spelled, nullptr)});
    }
    const Decoded d = decode(GEOJSON, rings);
    expect(!d.status.rejected_rows, "value rings admitted");
    for (size_t r = 0; r < rings.size(); ++r) {
        const double* ring = d.coordinates.data() + 16 * r;
        if (bits(ring[0]) != bits(expected[r][0]) || bits(ring[5]) != bits(expected[r][1]) ||
            bits(ring[12]) != bits(expected[r][2]))
            throw std::runtime_error("value ring " + std::to_string(r) + " " + rings[r].substr(0, 100));
    }
}

void test_bridge_arguments() {
    Device<uint8_t> packet(sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
    auto* counts = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(packet.data);
    auto* status = reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts + 1);
    for (uint32_t width : {0u, 2u, 12u, 32u})
        expect(cugeo_geometry_cuda_cpp_geojson_plan_rows(nullptr, 0, nullptr, width, nullptr, 0, 0, 4326, CUGEO_GEOMETRY_CUDA_ANY, nullptr,
                                           nullptr, counts, status, nullptr, 0, nullptr, nullptr, 0) == cudaErrorInvalidValue,
               "row width");
    expect(cugeo_geometry_cuda_cpp_geojson_plan_rows(nullptr, 0, nullptr, 8, nullptr, 0, 0, 4326, 9, nullptr, nullptr, counts, status,
                                       nullptr, 0, nullptr, nullptr, 0) == cudaErrorInvalidValue,
           "kind");
    // Spans with a validity bitmap are refused (spans carry null literals).
    const uint8_t one = 1;
    Device<uint8_t> bitmap(std::vector<uint8_t>{one});
    Device<uint64_t> spans(std::vector<uint64_t>{0, 4});
    Device<uint8_t> chars = upload("null");
    Device<uint8_t> row_status(1), scratch(1 << 16);
    Device<uint32_t> row_info(1);
    Device<uint8_t> packet2(2 * sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
    auto* counts2 = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(packet2.data);
    expect(cugeo_geometry_cuda_cpp_geojson_plan_rows(chars.data, 4, spans.data, 16, bitmap.data, 0, 1, 4326, CUGEO_GEOMETRY_CUDA_ANY,
                                       row_status.data, row_info.data, counts2,
                                       reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts2 + 2), scratch.data, 1 << 16,
                                       nullptr, nullptr, 0) == cudaErrorInvalidValue,
           "spans with validity");
    // A span outside the buffer, or reversed, is BAD_OFFSETS for its row only.
    Device<uint8_t> text = upload("null " + point("[1,2]"));
    for (auto bad : {std::vector<uint64_t>{0, 4, 5, 99}, std::vector<uint64_t>{0, 4, 9, 5}}) {
        Options o;
        Device<uint64_t> d_spans(bad);
        Device<uint8_t> status_bytes(2);
        Device<uint32_t> info(2);
        Device<uint8_t> pk(3 * sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
        auto* c = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(pk.data);
        auto* st = reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(c + 3);
        cuda_ok(cudaMemset(st, 0, sizeof *st));
        uint64_t plan_bytes = 0;
        cuda_ok(cugeo_geometry_cuda_cpp_text_plan_scratch(2, &plan_bytes, nullptr));
        Device<uint8_t> ps(plan_bytes);
        cuda_ok(cugeo_geometry_cuda_cpp_geojson_plan_rows(text.data, text.count, d_spans.data, 16, nullptr, 0, 2, 4326, CUGEO_GEOMETRY_CUDA_ANY,
                                            status_bytes.data, info.data, c, st, ps.data, plan_bytes, nullptr, nullptr, 0));
        cugeo_geometry_cuda_cpp_text_status s{};
        cuda_ok(cudaMemcpy(&s, st, sizeof s, cudaMemcpyDeviceToHost));
        const auto rs = status_bytes.get();
        expect(rs[0] == CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NULL && rs[1] == CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_BAD_OFFSETS &&
                   ~s.offset_error == ((1ull << 8) | CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_BAD_OFFSETS),
               "bad span");
    }
}

// ---- Documents -------------------------------------------------------------------
struct Framed {
    cugeo_geometry_cuda_cpp_geojson_frame_state state{};
    uint64_t capacity = 0;
    std::vector<uint64_t> feature, geometry, properties, id;
    unsigned status() const {
        const uint64_t packed = std::min(state.feature_error, state.root_error);
        return packed == UINT64_MAX ? 0u : unsigned(packed & 0xff);
    }
    uint64_t offset() const { return std::min(state.feature_error, state.root_error) >> 8; }
};
// capacity UINT64_MAX: a size query first, then max(count, 1).
Framed frame(const std::string& doc, uint32_t mode, uint64_t capacity = UINT64_MAX) {
    Device<uint8_t> chars = upload(doc);
    Device<cugeo_geometry_cuda_cpp_geojson_frame_state> state(1);
    auto run = [&](uint64_t cap, uint64_t* f, uint64_t* g, uint64_t* p, uint64_t* i) {
        uint64_t bytes = 0, launches = 0;
        cuda_ok(cugeo_geometry_cuda_cpp_geojson_frame_scratch(doc.size(), cap, &bytes, nullptr));
        Device<uint8_t> scratch(bytes);
        cuda_ok(cugeo_geometry_cuda_cpp_geojson_frame(chars.data, doc.size(), mode, cap, f, g, p, i, state.data, scratch.data, bytes,
                                        nullptr, &launches));
        cuda_ok(cudaDeviceSynchronize());
        const auto framed = state.get()[0];
        // As the provider: the duplicate-name pass when members exist.
        if (cap && framed.features <= cap && framed.members > 1) {
            uint64_t duplicate_bytes = 0;
            cuda_ok(cugeo_geometry_cuda_cpp_geojson_duplicates_scratch(framed.members, cap, &duplicate_bytes, nullptr));
            Device<uint8_t> duplicates(duplicate_bytes);
            cuda_ok(cugeo_geometry_cuda_cpp_geojson_duplicates(chars.data, doc.size(), cap, scratch.data, bytes, state.data,
                                                 framed.members, duplicates.data, duplicate_bytes, nullptr, &launches));
            cuda_ok(cudaDeviceSynchronize());
        }
        return state.get()[0];
    };
    Framed out;
    if (capacity == UINT64_MAX) {
        const auto query = run(0, nullptr, nullptr, nullptr, nullptr);
        capacity = std::max<uint64_t>(query.features, 1);
    }
    out.capacity = capacity;
    if (!capacity) {
        out.state = run(0, nullptr, nullptr, nullptr, nullptr);
        return out;
    }
    const uint64_t guard = 0xa5a5a5a5a5a5a5a5ull;
    Device<uint64_t> f(std::vector<uint64_t>(2 * capacity + 2, guard)), g(std::vector<uint64_t>(2 * capacity + 2, guard)),
        p(std::vector<uint64_t>(2 * capacity + 2, guard)), i(std::vector<uint64_t>(2 * capacity + 2, guard));
    out.state = run(capacity, f.data, g.data, p.data, i.data);
    out.feature = f.get();
    out.geometry = g.get();
    out.properties = p.get();
    out.id = i.get();
    for (const auto* spans : {&out.feature, &out.geometry, &out.properties, &out.id})
        expect((*spans)[2 * capacity] == guard && (*spans)[2 * capacity + 1] == guard, "span write past capacity");
    return out;
}
std::string span(const std::string& doc, const std::vector<uint64_t>& spans, uint64_t k) {
    const uint64_t b = spans[2 * k], e = spans[2 * k + 1];
    expect(b <= e && e <= doc.size(), "span " + std::to_string(k) + " in range");
    return doc.substr(b, e - b);
}
const char* status_name(unsigned s) {
    static const char* names[] = {"OK", "MALFORMED", "NESTING", "NOT_FEATURE_COLLECTION", "FEATURES",
                                  "NOT_FEATURE", "FEATURE_MEMBER", "DUPLICATE_MEMBER", "CRS"};
    return s < 9 ? names[s] : "?";
}

std::string feature(const std::string& geometry, const std::string& properties = "{}", const std::string& extra = "") {
    return "{\"type\":\"Feature\",\"properties\":" + properties + ",\"geometry\":" + geometry + extra + "}";
}
std::string collection(const std::vector<std::string>& features, const std::string& extra = "") {
    std::string out = "{\"type\":\"FeatureCollection\"" + extra + ",\"features\":[";
    for (size_t i = 0; i < features.size(); ++i) out += (i ? ",\n" : "\n") + features[i];
    return out + "\n]}";
}

// Structural oracles, framed then decoded through the geometry spans.
void test_structural_oracles() {
    const std::string square = "[[[0,0],[1,0],[1,1],[0,1],[0,0]]]";
    const std::vector<std::string> features = {
        feature(geometry("Polygon", square), "{\"description\":\"The key \\\"coordinates\\\": is in this string\"}"),
        feature(geometry("Polygon", square), "{\"label\":\"He said \\\\\\\"hello\\\\\\\"\"}"),
        feature(point("[1.0,2.0]"), "{\"desc\":\"The \\\"type\\\": is in this string\"}"),
        feature(point("[99,100]"),
                "{\"note\":\"embedded {\\\"geometry\\\": {\\\"type\\\": \\\"Point\\\", \\\"coordinates\\\": [99, 100]}}\","
                "\"geometry\":{\"type\":\"Point\",\"coordinates\":[99.0,100.0]}}"),
        feature("null", "{\"id\":1,\"label\":\"null\"}"),
        feature(geometry("Polygon", "[]"), "{\"id\":1}"),
        feature(point("[27.81,-82.496]")),
        feature(point("[27.810000000000002,-82.41799999999999]")),
        feature(point("[1.5e-4,79097.48514162877e-2]")),
        feature(geometry("LineString", "[[0,0],[1,1],[2,0]]")),
        feature(geometry("Polygon", "[[[0,0],[10,0],[10,10],[0,10],[0,0]],[[2,2],[8,2],[8,8],[2,8],[2,2]]]")),
        feature(geometry("MultiPoint", "[[0,0],[1,1],[2,2]]")),
        feature(geometry("MultiLineString", "[[[0,0],[1,1]],[[2,2],[3,3],[4,4]]]")),
        feature(geometry("MultiPolygon", "[" + square + ",[[[5,5],[6,5],[6,6],[5,5]]]]")),
        feature("{\"type\":\"GeometryCollection\",\"geometries\":[{\"type\":\"Point\",\"coordinates\":[0,0]}]}"),
        "{\"type\":\"Feature\",\"properties\" : {\"id\":2},\"geometry\":{\"type\":\"Point\",\"coordinates\":[1,1]}}",
    };
    const std::string doc = collection(features);
    const Framed f = frame(doc, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION);
    expect(f.status() == 0 && f.state.features == features.size(), "oracle document framed");
    for (size_t k = 0; k < features.size(); ++k) expect(span(doc, f.feature, k) == features[k], "oracle feature span");
    expect(span(doc, f.properties, 3).find("\"note\"") == 1 && span(doc, f.geometry, 3) == point("[99,100]"),
           "a geometry key inside properties");
    expect(span(doc, f.geometry, 4) == "null", "null geometry span");
    // Decode the geometry spans (the provider's CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_SPANS path).
    Device<uint8_t> chars = upload(doc);
    Device<uint64_t> spans(std::vector<uint64_t>(f.geometry.begin(), f.geometry.begin() + 2 * features.size()));
    const uint64_t n = features.size();
    Device<uint8_t> row_status(n);
    Device<uint32_t> row_info(n);
    Device<uint8_t> pk((n + 1) * sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
    auto* counts = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(pk.data);
    auto* st = reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts + n + 1);
    cuda_ok(cudaMemset(st, 0, sizeof *st));
    uint64_t plan_bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_text_plan_scratch(n, &plan_bytes, nullptr));
    Device<uint8_t> ps(plan_bytes);
    cuda_ok(cugeo_geometry_cuda_cpp_geojson_plan_rows(chars.data, doc.size(), spans.data, 16, nullptr, 0, n, 4326, CUGEO_GEOMETRY_CUDA_ANY,
                                        row_status.data, row_info.data, counts, st, ps.data, plan_bytes, nullptr,
                                        nullptr, 0));
    const auto rs = row_status.get();
    const std::vector<uint8_t> want = {1, 1, 1, 1, 0, 2, 1, 1, 1, 1, 1, 1, 1, 1, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_GEOMETRY_COLLECTION, 1};
    expect(rs == want, "oracle geometry statuses");
    // The float-precision oracle: the Point rows alone, bit for bit.
    Options o;
    o.width = 16;
    const Decoded d = decode(GEOJSON, {span(doc, f.geometry, 6), span(doc, f.geometry, 7), span(doc, f.geometry, 8)}, o);
    const double want_xy[] = {27.81, -82.496, 27.810000000000002, -82.41799999999999, 1.5e-4, 79097.48514162877e-2};
    for (int i = 0; i < 3; ++i)
        expect(bits(d.coordinates[4 * i]) == bits(want_xy[2 * i]) && bits(d.coordinates[4 * i + 1]) == bits(want_xy[2 * i + 1]),
               "oracle float bits");
}

struct DocumentCase {
    std::string doc;
    uint32_t mode;
    unsigned status;
    uint64_t features;  // the framed count (UINT64_MAX: not checked)
};
void test_documents() {
    const uint32_t FC = CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION, SEQ = CUGEO_GEOMETRY_CUDA_GEOJSON_SEQUENCE;
    const std::string f1 = feature(point("[1,2]"), "{\"a\":1}"), f2 = feature("null", "null", ",\"id\":\"x\"");
    const std::string bom = "\xEF\xBB\xBF";
    // A Feature member value may nest 127 levels: properties {"deep": 126}.
    std::string deep_ok = "0", deep_bad = "0", deep_root = "0";
    for (int i = 0; i < 126; ++i) deep_ok = "[" + deep_ok + "]";
    for (int i = 0; i < 127; ++i) deep_bad = "[" + deep_bad + "]";
    for (int i = 0; i < 128; ++i) deep_root = "[" + deep_root + "]";
    const std::vector<DocumentCase> cases = {
        {collection({}), FC, 0, 0},
        {collection({f1, f2}), FC, 0, 2},
        {"{\"features\":[" + f1 + "],\"type\":\"FeatureCollection\"}", FC, 0, 1},
        {"{\"bbox\":[0,0,1,1],\"type\":\"Feature\\u0043ollection\",\"x\":{\"features\":[1]},\"features\":[" + f1 +
             "],\"y\":[{\"type\":\"Feature\"}]}",
         FC, 0, 1},
        {" \t\r\n{ \"type\" : \"FeatureCollection\" , \"features\" : [ \n" + f1 + " \t, \r\n" + f2 + " ] } \n", FC, 0,
         2},
        {bom + collection({f1}), FC, 0, 1},
        {collection({f1}, ",\"crs\":null"), FC, 0, 1},
        {collection({f1}, ",\"crs\":" + CRS84), FC, 0, 1},
        {collection({feature(point("[1,2]"), "{}", ",\"crs\":" + CRS84_SHORT)}), FC, 0, 1},
        {collection({feature(point("[1,2]"), "{\"deep\":" + deep_ok + "}")}), FC, 0, 1},
        {collection({feature(point("[1,2]"), "{\"s\":\"{[}]\\\\\",\"t\":\"\\\"{\\\"\",\"n\":{\"a\":{\"b\":[{},[]]}}}")}),
         FC, 0, 1},
        {collection({feature(point("[1,2]"), "{\"big\":123456789012345678901234567890,\"e\":-1.5E+300,\"z\":-0,"
                                             "\"u\":\"\\u00e9\\ud83d\\ude00\xe2\x82\xac\",\"esc\":\"\\/\\b\\f\\n\\r\\t\"}")}),
         FC, 0, 1},
        {collection({feature(point("[1,2]"), "{}", ",\"id\":\"a\""), feature(point("[1,2]"), "{}", ",\"id\":-1.5e3")}),
         FC, 0, 2},
        {collection({"{\"type\":\"Feature\",\"geometry\":null}"}), FC, 0, 1},
        // Root defects.
        {"", FC, 1, 0}, {"   ", FC, 1, 0}, {"[]", FC, 3, 0}, {"null", FC, 3, 0}, {"[", FC, 1, 0},
        {"{\"type\":\"FeatureCollection\"}", FC, 4, 0},
        {"{\"type\":\"FeatureCollection\",\"features\":{}}", FC, 4, 0},
        {"{\"type\":\"FeatureCollection\",\"features\":null}", FC, 4, 0},
        {"{\"type\":\"Feature\",\"features\":[]}", FC, 3, 0},
        {"{\"type\":\"featurecollection\",\"features\":[]}", FC, 3, 0},
        {"{\"features\":[]}", FC, 3, 0},
        {"{\"type\":\"FeatureCollection\",\"features\":[],\"features\":[]}", FC, 7, 0},
        {"{\"type\":\"FeatureCollection\",\"type\":\"FeatureCollection\",\"features\":[]}", FC, 7, 0},
        {"{\"features\":[],\"type\":\"FeatureCollection\",\"type\":\"FeatureCollection\"}", FC, 7, 0},
        {collection({}, ",\"crs\":null,\"crs\":null"), FC, 7, 0},
        {collection({f1}, ",\"crs\":" + EPSG4326), FC, 8, 0},  // a root defect before "features" stops framing
        {collection({}) + " x", FC, 1, 0}, {collection({}) + "}", FC, 1, 0}, {collection({f1}) + collection({}), FC, 1, 1},
        {"{\"type\":\"FeatureCollection\",\"features\":[]", FC, 1, 0},
        {"{\"type\":\"FeatureCollection\",\"features\":[" + f1, FC, 1, 1},
        {"{\"type\":\"FeatureCollection\",\"features\":[" + f1 + "}", FC, 1, 1},
        {"{\"type\":\"FeatureCollection\",\"features\":[\"" + f1 + "]}", FC, 1, UINT64_MAX},
        {"{\"type\":\"FeatureCollection\",\"x\":" + deep_root + ",\"features\":[]}", FC, 2, 0},
        {"{\"type\":\"FeatureCollection\",\"features\":[],\"x\":tru}", FC, 1, 0},
        {"{\"type\":\"FeatureCollection\",\"features\":[]}\f", FC, 1, 0},
        {"\xEF\xBB" + collection({}), FC, 1, 0},
        {bom + bom + collection({}), FC, 1, 0},
        {" " + bom + collection({}), FC, 1, 0},
        // Feature and separator defects.
        {collection({"1"}), FC, 5, 0}, {collection({"[" + f1 + "]"}), FC, 5, 0}, {collection({"null"}), FC, 5, 0},
        {collection({f1, "\"x\""}), FC, 5, 1},
        {"{\"type\":\"FeatureCollection\",\"features\":[" + f1 + ",]}", FC, 1, 1},
        {"{\"type\":\"FeatureCollection\",\"features\":[," + f1 + "]}", FC, 1, 1},
        {"{\"type\":\"FeatureCollection\",\"features\":[" + f1 + f1 + "]}", FC, 1, 2},
        {"{\"type\":\"FeatureCollection\",\"features\":[" + f1 + ",," + f1 + "]}", FC, 1, 2},
        {"{\"type\":\"FeatureCollection\",\"features\":[" + f1 + ";" + f1 + "]}", FC, 1, 2},
        {collection({"{\"geometry\":null}"}), FC, 5, 1},
        {collection({"{\"type\":\"feature\",\"geometry\":null}"}), FC, 5, 1},
        {collection({"{\"type\":\"FeatureCollection\",\"features\":[]}"}), FC, 5, 1},
        {collection({"{}"}), FC, 5, 1},
        {collection({"{\"type\":\"Feature\"}"}), FC, 6, 1},
        {collection({feature("[1]")}), FC, 6, 1}, {collection({feature("\"x\"")}), FC, 6, 1},
        {collection({feature("null", "[]")}), FC, 6, 1}, {collection({feature("null", "1")}), FC, 6, 1},
        {collection({feature("null", "{}", ",\"id\":true")}), FC, 6, 1},
        {collection({feature("null", "{}", ",\"id\":{}")}), FC, 6, 1},
        {collection({feature("null", "{}", ",\"id\":null")}), FC, 6, 1},
        {collection({feature("null", "{}", ",\"geometry\":null")}), FC, 7, 1},
        {collection({feature("null", "{}", ",\"propert\\u0069es\":null")}), FC, 7, 1},
        {collection({feature("null", "{}", ",\"id\":1,\"id\":2")}), FC, 7, 1},
        {collection({feature("null", "{}", ",\"type\":\"Feature\"")}), FC, 7, 1},
        {collection({feature("null", "{}", ",\"crs\":null,\"crs\":null")}), FC, 7, 1},
        {collection({feature("null", "{}", ",\"crs\":" + EPSG4326)}), FC, 8, 1},
        // Property names are unique after unescaping (they become columns).
        {collection({feature("null", "{\"a\":1,\"a\":2}")}), FC, 7, 1},
        {collection({feature("null", "{\"a\":1,\"b\":2,\"\\u0061\":3}")}), FC, 7, 1},
        {collection({feature("null", "{\"\\u00e9\":1,\"\xc3\xa9\":2}")}), FC, 7, 1},
        {collection({feature("null", "{\"\\ud83d\\ude00\":1,\"\xf0\x9f\x98\x80\":2}")}), FC, 7, 1},
        {collection({feature("null", "{\"a\":{\"a\":1,\"b\":[{\"a\":1}]},\"b\":{\"a\":2},\"ab\":0,\"\\ud83d\":1}")}),
         FC, 0, 1},
        // The parallel name pass keeps the walker's precedence: a repeat
        // outranks later defects of its Feature and of later Features, and
        // earlier defects outrank it.
        {collection({feature("null", "{\"a\":1,\"a\":2}", ",\"id\":{}")}), FC, 7, 1},
        {collection({"{\"type\":\"Feature\",\"id\":{},\"geometry\":null,\"properties\":{\"a\":1,\"a\":2}}"}), FC, 6, 1},
        {collection({feature("null", "{\"a\":1,\"a\":2}"), feature("null", "{}", ",\"id\":{}")}), FC, 7, 2},
        {collection({feature("null", "{}", ",\"id\":{}"), feature("null", "{\"a\":1,\"a\":2}")}), FC, 6, 2},
        {collection({feature("null", "{\"b\":1,\"b\":2}"), feature("null", "{}"), feature("null", "{\"a\":1,\"a\":2}")}),
         FC, 7, 3},
        {collection({feature("null", "{\"a\":1}"), feature("null", "null"), feature("null", "{\"a\":1,\"b\":1}")}),
         FC, 0, 3},
        {collection({feature("null", "{\"a\":1,\"a\":2,}")}), FC, 1, 1},
        {collection({f1, feature("null", "{\"deep\":" + deep_bad + "}")}), FC, 2, 2},
        {collection({feature("null", "{\"a\":1,}")}), FC, 1, 1},
        {collection({feature("null", "{\"a\":\"\xff\"}")}), FC, 1, 1},
        {collection({feature("null", "{\"a\":\"\\x\"}")}), FC, 1, 1},
        {collection({feature("{\"type\":\"Point\",\"coordinates\":[1,2]")}), FC, 1, 1},
        // Sequences: RFC 8142 (RS) and newline-delimited.
        {"", SEQ, 0, 0}, {"\n\n \r\n", SEQ, 0, 0}, {"\x1e\n", SEQ, 0, 0},
        {f1, SEQ, 0, 1}, {f1 + "\n" + f2 + "\n", SEQ, 0, 2}, {f1 + "\r\n" + f2, SEQ, 0, 2},
        {"\x1e" + f1 + "\n\x1e" + f2 + "\n", SEQ, 0, 2}, {"\x1e" + f1 + "\x1e" + f2, SEQ, 0, 2},
        {"\n\n" + f1 + "\n\n\n" + f2 + "\n\n", SEQ, 0, 2}, {bom + f1 + "\n" + f2, SEQ, 0, 2},
        {f1 + " \t\n \t" + f2, SEQ, 0, 2},
        {f1 + f2, SEQ, 1, 2}, {f1 + " " + f2, SEQ, 1, 2}, {f1 + "\n," + f2, SEQ, 1, 2}, {f1 + "\n}", SEQ, 1, 1},
        {"x", SEQ, 1, 0}, {"[1]", SEQ, 5, 0}, {f1 + "\n[1]\n", SEQ, 5, 1}, {f1 + "\n\"x\"", SEQ, 5, 1},
        {f1 + "\n" + collection({f1}), SEQ, 5, 2},
        {f1 + "\n{", SEQ, 1, 2}, {"{\"type\":\"Feature\",\"geometry\":null", SEQ, 1, 1},
        {collection({f1}), SEQ, 5, 1},
        {f1 + "\n" + feature("null", "{}", ",\"crs\":" + EPSG4326), SEQ, 8, 2},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& c = cases[i];
        const Framed f = frame(c.doc, c.mode);
        const std::string what = "document case " + std::to_string(i) + " `" + c.doc.substr(0, 120) + "`";
        if (f.status() != c.status)
            throw std::runtime_error(what + ": status " + status_name(f.status()) + " at " +
                                     std::to_string(f.offset()) + ", expected " + status_name(c.status));
        if (c.status) expect(f.offset() <= c.doc.size(), what + ": error offset in range");
        if (c.features != UINT64_MAX)
            expect(f.state.features == c.features,
                   what + ": " + std::to_string(f.state.features) + " features, expected " + std::to_string(c.features));
        if (!c.status)
            for (uint64_t k = 0; k < f.state.features; ++k) {
                const std::string text = span(c.doc, f.feature, k);
                expect(text.front() == '{' && text.back() == '}', what + ": feature span");
                const std::string g = span(c.doc, f.geometry, k);
                expect(g == "null" || g.front() == '{', what + ": geometry span");
                span(c.doc, f.properties, k);
                span(c.doc, f.id, k);
            }
    }
    // Flags, spans of absent members, and error locations.
    Framed f = frame(bom + collection({f2, feature(point("[1,2]"), "{}", ",\"crs\":" + CRS84)}), FC);
    expect(f.state.flags == (CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_BOM | CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS84), "BOM and CRS84 flags");
    const std::string doc = collection({"{\"type\":\"Feature\",\"geometry\":null}", f2});
    f = frame(doc, FC);
    expect(f.properties[0] == f.feature[1] && f.properties[1] == f.feature[1] && f.id[0] == f.feature[1] &&
               f.id[1] == f.feature[1],
           "absent members are empty spans at the Feature's end");
    expect(span(doc, f.properties, 1) == "null" && span(doc, f.id, 1) == "\"x\"", "present members");
    const std::string bad = collection({f1, f1, feature("null", "{}", ",\"id\":true"), feature("[1]")});
    f = frame(bad, FC);
    expect(f.status() == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURE_MEMBER && f.state.feature_index == 2 &&
               f.offset() == bad.find("true"),
           "first defective Feature and its offset");
}

// Prefixes and structural deletions expose reads beyond the advertised input span.
void test_truncations_and_deletions(size_t step) {
    const std::string doc =
        "\xEF\xBB\xBF{\"type\":\"FeatureCollection\",\"crs\":null,\"features\":[\n"
        "{\"type\":\"Feature\",\"id\":\"k\",\"properties\":{\"a\":\"x\",\"b\":{\"c\":true,\"d\":null}},\"geometry\":null},\n"
        "{\"type\":\"Feature\",\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[1]}}\n]}";
    expect(frame(doc, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION).status() == 0, "truncation base document");
    for (size_t n = 0; n < doc.size(); n += step) {
        const std::string prefix = doc.substr(0, n);
        const Framed f = frame(prefix, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION);
        if (f.status() == 0 || f.status() > 8 || f.offset() > prefix.size())
            throw std::runtime_error("prefix " + std::to_string(n) + ": status " + std::to_string(f.status()));
    }
    // Every quote, and every bracket, colon and comma outside strings (the
    // document has no number arrays a deleted comma could merge).
    bool in_string = false, escaped = false;
    size_t structural_bytes = 0;
    for (size_t i = 3; i < doc.size(); ++i) {
        const char c = doc[i];
        bool structural = false;
        if (in_string) {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') in_string = false, structural = true;
        } else if (c == '"') {
            in_string = structural = true;
        } else {
            structural = std::strchr("{}[]:,", c) != nullptr;
        }
        if (!structural || structural_bytes++ % step) continue;
        const std::string mutated = doc.substr(0, i) + doc.substr(i + 1);
        const Framed f = frame(mutated, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION);
        if (f.status() == 0 || f.status() > 8 || f.offset() > mutated.size())
            throw std::runtime_error("deleting byte " + std::to_string(i) + " ('" + std::string(1, c) +
                                     "'): status " + std::to_string(f.status()));
    }
    // Sequences: a truncation inside a record is invalid, at a boundary valid.
    const std::string rec = "{\"type\":\"Feature\",\"properties\":{\"s\":\"}\\n{\"},\"geometry\":null}";
    const std::string seq = rec + "\n" + rec + "\n";
    for (size_t n = 0; n <= seq.size(); ++n) {
        const bool boundary = n == 0 || n == rec.size() || n == rec.size() + 1 || n == 2 * rec.size() + 1 ||
                              n == seq.size();
        if (!boundary && n % step) continue;
        const Framed f = frame(seq.substr(0, n), CUGEO_GEOMETRY_CUDA_GEOJSON_SEQUENCE);
        if ((f.status() == 0) != boundary || f.status() > 8)
            throw std::runtime_error("sequence prefix " + std::to_string(n) + ": status " + std::to_string(f.status()));
    }
}

void test_capacity() {
    const std::string f1 = feature(point("[1,2]"));
    const std::string doc = collection({f1, f1, f1, f1, f1});
    const Framed query = frame(doc, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION, 0);
    expect(query.state.features == 5 && query.status() == 0, "size query count");
    // A size query validates only the root up to "features".
    const Framed lax = frame(collection({f1, "1"}) + "x", CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION, 0);
    expect(lax.state.features == 1 && lax.status() == 0, "size query validates the prefix only");
    const Framed root = frame("{\"type\":\"Feature\",\"features\":[" + f1 + "]}", CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION, 0);
    expect(root.status() == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE_COLLECTION, "size query root check");
    // A short capacity stores only its entries (frame() checks the guard)
    // and reports the full count.
    const Framed shortf = frame(doc, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION, 3);
    expect(shortf.state.features == 5, "count beyond capacity");
    for (uint64_t k = 0; k < 3; ++k) expect(span(doc, shortf.feature, k) == f1, "spans within capacity");
    // Mode and argument checks.
    uint64_t bytes = 0;
    expect(cugeo_geometry_cuda_cpp_geojson_frame_scratch(uint64_t(1) << 56, 1, &bytes, nullptr) == cudaErrorInvalidValue,
           "offset domain");
    Device<cugeo_geometry_cuda_cpp_geojson_frame_state> state(1);
    Device<uint8_t> scratch(1 << 20);
    expect(cugeo_geometry_cuda_cpp_geojson_frame(nullptr, 0, 3, 0, nullptr, nullptr, nullptr, nullptr, state.data, scratch.data,
                                   1 << 20, nullptr, nullptr) == cudaErrorInvalidValue,
           "unknown mode");
    Device<uint8_t> chars = upload(doc);
    expect(cugeo_geometry_cuda_cpp_geojson_frame(chars.data, doc.size(), 1, 5, nullptr, nullptr, nullptr, nullptr, state.data,
                                   scratch.data, 16, nullptr, nullptr) == cudaErrorInvalidValue,
           "short scratch");
}

// The combined time bound rejects quadratic duplicate-name checking;
// sanitizer cases omit it because instrumentation dominates runtime.
void test_many_properties(bool small) {
    const uint64_t members = small ? 10000 : 150000;
    std::string props = "{";
    for (uint64_t k = 0; k < members; ++k) props += (k ? ",\"p" : "\"p") + std::to_string(k) + "\":" + std::to_string(k);
    const std::string unique = collection({feature(point("[1,2]"), props + "}")});
    // The same name as member 3, as the last member (spelled with an escape).
    const std::string repeat_key = "\"\\u0070" + std::to_string(3) + "\"";
    const std::string repeated = collection({feature(point("[1,2]"), props + "," + repeat_key + ":0}")});
    std::string same = "{";
    for (uint64_t k = 0; k < members; ++k) same += (k ? ",\"x\":" : "\"x\":") + std::to_string(k);
    const std::string all_same = collection({feature(point("[1,2]"), same + "}")});
    const auto start = std::chrono::steady_clock::now();
    const Framed a = frame(unique, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION);
    expect(a.status() == 0 && a.state.features == 1 && a.state.members == members, "unique property names");
    const Framed b = frame(repeated, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION);
    expect(b.status() == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_DUPLICATE_MEMBER && b.offset() == repeated.rfind(repeat_key) &&
               b.state.feature_index == 0,
           "a repeated name after every member, at its key");
    const Framed c = frame(all_same, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION);
    expect(c.status() == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_DUPLICATE_MEMBER && c.offset() == all_same.find(",\"x\"") + 1,
           "repeats of one name: the second key");
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("geojson_read: three %llu-member documents framed in %.3f s\n",
                static_cast<unsigned long long>(members), seconds);
    expect(small || seconds < 30.0, "duplicate-name check in bounded time");
}

// One Feature holding one Polygon of about 1M vertices: framed (the walker
// validates a Feature on one thread) and decoded (planning and emission of a
// row are serial), each timed, then checked bit for bit against strtod.
void test_huge_feature(uint64_t vertices) {
    std::mt19937_64 rng(11);
    std::vector<std::pair<std::string, std::string>> xy;
    xy.reserve(vertices);
    char x[40], y[40];
    std::string ring = "[";
    for (uint64_t k = 0; k + 1 < vertices; ++k) {
        std::snprintf(x, sizeof x, "%.17g", (double(rng() >> 11) / 9007199254740992.0 - 0.5) * 360.0);
        std::snprintf(y, sizeof y, "%.15g", (double(rng() >> 11) / 9007199254740992.0 - 0.5) * 180.0);
        ring += (k ? ",[" : "[") + std::string(x) + "," + y + "]";
        xy.emplace_back(x, y);
    }
    xy.push_back(xy.front());
    ring += ",[" + xy.front().first + "," + xy.front().second + "]]";
    const std::string polygon = geometry("Polygon", "[" + ring + "]");
    const std::string doc = collection({feature(polygon, "{\"n\":1}")});
    auto start = std::chrono::steady_clock::now();
    const Framed framed = frame(doc, CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION, 1);
    const double frame_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    expect(framed.status() == 0 && framed.state.features == 1 && span(doc, framed.geometry, 0) == polygon,
           "huge Feature framed");
    start = std::chrono::steady_clock::now();
    const Decoded d = decode(GEOJSON, {polygon}, Options{16});
    const double decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    expect(!d.status.rejected_rows && d.kind == CUGEO_GEOMETRY_CUDA_REGION && d.totals.vertices == vertices &&
               d.totals.parts == 1 && d.totals.rings == 1 && d.families == std::vector<uint8_t>{3} &&
               d.status.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON &&
               d.row_parts == std::vector<uint64_t>{0, 1} && d.part_rings == std::vector<uint64_t>{0, 1} &&
               d.ring_coordinates == std::vector<uint64_t>{0, vertices},
           "huge Polygon layout");
    for (uint64_t i = 0; i < vertices; ++i)
        if (bits(d.coordinates[4 * i]) != bits(std::strtod(xy[i].first.c_str(), nullptr)) ||
            bits(d.coordinates[4 * i + 1]) != bits(std::strtod(xy[i].second.c_str(), nullptr)))
            throw std::runtime_error("huge Polygon vertex " + std::to_string(i));
    std::printf("geojson_read: one Feature, Polygon of %llu vertices, %llu bytes: framed in %.3f s, "
                "decoded in %.3f s\n",
                static_cast<unsigned long long>(vertices), static_cast<unsigned long long>(doc.size()),
                frame_seconds, decode_seconds);
}

// A FeatureCollection larger than the framer's 64 MiB depth chunk: framed,
// then every geometry decoded through its span and checked against strtod.
void test_large(uint64_t target_bytes) {
    std::mt19937_64 rng(2026);
    std::string doc = "{\"type\":\"FeatureCollection\",\"features\":[\n";
    std::vector<std::pair<std::string, std::string>> xy;
    xy.reserve(target_bytes / 90);
    char x[40], y[40];
    while (doc.size() < target_bytes) {
        std::snprintf(x, sizeof x, "%.17g", (double(rng() >> 11) / 9007199254740992.0 - 0.5) * 360.0);
        std::snprintf(y, sizeof y, "%.15g", (double(rng() >> 11) / 9007199254740992.0 - 0.5) * 180.0);
        if (!xy.empty()) doc += ",\n";
        doc += "{\"type\":\"Feature\",\"properties\":{\"k\":" + std::to_string(xy.size()) +
               ",\"s\":\"[{\\\"\"},\"geometry\":{\"type\":\"Point\",\"coordinates\":[" + x + "," + y + "]}}";
        xy.emplace_back(x, y);
    }
    doc += "\n]}\n";
    const uint64_t n = xy.size();
    Device<uint8_t> chars = upload(doc);
    Device<cugeo_geometry_cuda_cpp_geojson_frame_state> state(1);
    uint64_t bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_geojson_frame_scratch(doc.size(), n, &bytes, nullptr));
    Device<uint64_t> geometry(2 * n);
    {
        Device<uint8_t> scratch(bytes);
        cuda_ok(cugeo_geometry_cuda_cpp_geojson_frame(chars.data, doc.size(), CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION, n, nullptr,
                                        geometry.data, nullptr, nullptr, state.data, scratch.data, bytes, nullptr,
                                        nullptr));
        cuda_ok(cudaDeviceSynchronize());
    }
    const auto s = state.get()[0];
    expect(s.features == n && s.feature_error == UINT64_MAX && s.root_error == UINT64_MAX, "large document framed");
    Device<uint8_t> row_status(n);
    Device<uint32_t> row_info(n);
    Device<uint8_t> pk((n + 1) * sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
    auto* counts = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(pk.data);
    auto* st = reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts + n + 1);
    cuda_ok(cudaMemset(st, 0, sizeof *st));
    uint64_t plan_bytes = 0, emit_bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_text_plan_scratch(n, &plan_bytes, nullptr));
    Device<uint8_t> ps(plan_bytes);
    cuda_ok(cugeo_geometry_cuda_cpp_geojson_plan_rows(chars.data, doc.size(), geometry.data, 16, nullptr, 0, n, 4326, CUGEO_GEOMETRY_CUDA_POINT,
                                        row_status.data, row_info.data, counts, st, ps.data, plan_bytes, nullptr,
                                        nullptr, 0));
    cugeo_geometry_cuda_cpp_text_status status{};
    cuda_ok(cudaMemcpy(&status, st, sizeof status, cudaMemcpyDeviceToHost));
    expect(!status.rejected_rows && !status.offset_error && status.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
           "large document rows admitted");
    Device<double> coordinates(4 * n);
    Device<uint8_t> states(n), dimensions(n);
    cuda_ok(cugeo_geometry_cuda_cpp_text_emit_scratch(n, status.exact_slots, &emit_bytes, nullptr));
    Device<uint8_t> es(emit_bytes);
    cuda_ok(cugeo_geometry_cuda_cpp_geojson_emit(chars.data, doc.size(), geometry.data, 16, n, row_info.data, counts, CUGEO_GEOMETRY_CUDA_POINT,
                                   coordinates.data, n, states.data, dimensions.data, nullptr, 0, nullptr, nullptr, 0,
                                   nullptr, 0, status.exact_slots, es.data, emit_bytes, nullptr, nullptr));
    const auto c = coordinates.get();
    for (uint64_t i = 0; i < n; ++i)
        if (bits(c[4 * i]) != bits(std::strtod(xy[i].first.c_str(), nullptr)) ||
            bits(c[4 * i + 1]) != bits(std::strtod(xy[i].second.c_str(), nullptr)))
            throw std::runtime_error("large document row " + std::to_string(i));
    std::printf("geojson_read: large document %llu bytes, %llu Features\n", static_cast<unsigned long long>(doc.size()),
                static_cast<unsigned long long>(n));
}
}  // namespace

// Usage: cugeo_geometry_cuda_geojson_read [small|sampled]   (the sanitizer lanes
// skip the multi-chunk document; racecheck's `sampled` also checks every
// eighth truncation and deletion)
int main(int argc, char** argv) {
    try {
        const bool sampled = argc > 1 && std::strcmp(argv[1], "sampled") == 0;
        const bool small = sampled || (argc > 1 && std::strcmp(argv[1], "small") == 0);
        cuda_ok(cudaSetDevice(0));
        cuda_ok(cugeo_geometry_cuda_cpp_geojson_ready());
        cuda_ok(cugeo_geometry_cuda_cpp_geojson_frame_ready());
        cuda_ok(cugeo_geometry_cuda_cpp_wkt_ready());
        test_statuses();
        test_layouts();
        test_empty_members();
        test_values();
        test_bridge_arguments();
        test_structural_oracles();
        test_documents();
        test_truncations_and_deletions(sampled ? 8 : 1);
        test_capacity();
        test_many_properties(small);
        if (!small) test_huge_feature(1000000);
        if (!small) test_large((uint64_t(64) << 20) + (uint64_t(9) << 20));
        std::puts("geojson_read: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "geojson_read: %s\n", e.what());
        return 1;
    }
}
