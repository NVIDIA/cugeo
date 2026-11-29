// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Usage: cugeo_geometry_cuda_geojson_decode [small] (accepted for sanitizer runs).
#include "../sdk/region_members_fixture.hpp"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
void cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& d) {
    if (status) throw std::runtime_error(d.message);
}
template <class T>
T* device_copy(const std::vector<T>& host, cudaStream_t stream) {
    T* out = nullptr;
    if (host.empty()) return out;
    cuda(cudaMalloc(&out, host.size() * sizeof(T)));
    cuda(cudaMemcpyAsync(out, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    cuda(cudaStreamSynchronize(stream));
    return out;
}
template <class T>
std::vector<T> host_copy(const T* device, uint64_t n) {
    std::vector<T> out(n);
    if (n) cuda(cudaMemcpy(out.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

cugeo_geometry_cuda_context* g_context = nullptr;
cudaStream_t g_stream = nullptr;

struct Document {
    std::string text;
    uint8_t* chars = nullptr;
    uint64_t *features = nullptr, *geometry = nullptr, *properties = nullptr, *id = nullptr;
    uint64_t capacity = 0;
    Document(std::string t, uint64_t cap) : text(std::move(t)), capacity(cap) {
        chars = device_copy(std::vector<uint8_t>(text.begin(), text.end()), g_stream);
        if (capacity)
            for (uint64_t** p : {&features, &geometry, &properties, &id}) cuda(cudaMalloc(p, capacity * 16));
    }
    ~Document() {
        for (void* p : {static_cast<void*>(chars), static_cast<void*>(features), static_cast<void*>(geometry),
                        static_cast<void*>(properties), static_cast<void*>(id)})
            if (p) cudaFree(p);
    }
    cugeo_geometry_cuda_cuda_geojson_frame_desc describe(uint32_t mode) const {
        cugeo_geometry_cuda_cuda_geojson_frame_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geojson_frame_desc);
        input.mode = mode;
        input.chars = chars;
        input.chars_bytes = text.size();
        input.capacity = capacity;
        input.feature_spans = features;
        input.geometry_spans = geometry;
        input.properties_spans = properties;
        input.id_spans = id;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(g_context, &input.cuda_context, &input.device_ordinal, &d), d);
        input.producer_stream = g_stream;
        return input;
    }
    std::string at(const uint64_t* spans, uint64_t k) const {
        const auto s = host_copy(spans + 2 * k, 2);
        expect(s[0] <= s[1] && s[1] <= text.size(), "span in range");
        return text.substr(s[0], s[1] - s[0]);
    }
    Document(const Document&) = delete;
    Document& operator=(const Document&) = delete;
};

uint64_t owned_bytes() {
    cugeo_geometry_cuda_memory_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_get_memory_info(g_context, &info, &d), d);
    return info.owned_device_bytes;
}
// Framing reads its state record once, and again after the property-name
// duplicate pass when the framed Features hold two or more property members.
cugeo_geometry_cuda_geojson_frame_report frame(const cugeo_geometry_cuda_cuda_geojson_frame_desc& input, uint64_t reads = 1) {
    cugeo_geometry_cuda_geojson_frame_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geojson_frame_report);
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto before = owned_bytes();
    check(cugeo_geometry_cuda_geojson_frame_device(g_context, &input, &report, &stats, &d), d);
    expect(report.status == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_OK && report.error_feature == UINT64_MAX && !report.error_offset,
           "framed report");
    expect(stats.h2d_bytes == 0 && stats.d2h_bytes == 72 * reads && stats.scalar_reads == reads,
           "framing reads its state record: " + std::to_string(stats.d2h_bytes) + " bytes, " +
               std::to_string(stats.scalar_reads) + " reads, expected " + std::to_string(reads));
    expect(owned_bytes() == before, "framing retained scratch");
    return report;
}
cugeo_geometry_cuda_geojson_frame_report frame_failure(const cugeo_geometry_cuda_cuda_geojson_frame_desc& input, cugeo_geometry_cuda_status expected,
                                         const char* message) {
    cugeo_geometry_cuda_geojson_frame_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geojson_frame_report);
    report.features = 77;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto before = owned_bytes();
    const auto status = cugeo_geometry_cuda_geojson_frame_device(g_context, &input, &report, nullptr, &d);
    if (!(status == expected && std::strstr(d.message, message)))
        throw std::runtime_error(std::string("frame failure: expected ") + message + " (" + std::to_string(expected) +
                                 "), got " + std::to_string(status) + " " + d.message);
    expect(owned_bytes() == before, "failed framing retained scratch");
    return report;
}

cugeo_geometry_cuda_geometry_identity identity(uint64_t version, int32_t srid = 4326) {
    cugeo_geometry_cuda_geometry_identity out{};
    out.hi = out.assurance_hi = version;
    out.lo = out.assurance_lo = version + 1;
    out.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    out.srid = srid;
    return out;
}
// Geometry spans of a framed document.
cugeo_geometry_cuda_cuda_geojson_column_desc spans_column(const Document& doc, uint64_t rows, uint8_t* row_status, uint64_t version) {
    cugeo_geometry_cuda_cuda_geojson_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geojson_column_desc);
    input.kind = CUGEO_GEOMETRY_CUDA_ANY;
    input.flags = CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_SPANS;
    input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    input.rows = rows;
    input.chars = doc.chars;
    input.chars_bytes = doc.text.size();
    input.offsets = doc.geometry;
    input.offsets_bytes = rows * 16;
    input.row_status = row_status;
    input.row_status_bytes = row_status ? rows : 0;
    input.identity = identity(version);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(g_context, &input.cuda_context, &input.device_ordinal, &d), d);
    input.producer_stream = g_stream;
    return input;
}
cugeo_geometry_cuda_geometry* decode(const cugeo_geometry_cuda_cuda_geojson_column_desc& input) {
    cugeo_geometry_cuda_geometry* out = nullptr;
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_decode_geojson_device(g_context, &input, &out, &stats, &d), d);
    expect(out && stats.h2d_bytes == 0, "GeoJSON decode copied text through the host");
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    check(cugeo_geometry_cuda_geometry_get_info(g_context, out, &info, &d), d);
    // A region output with parts also reads its empty-part count.
    const bool counted = info.kind == CUGEO_GEOMETRY_CUDA_REGION && info.parts != 0;
    expect(stats.d2h_bytes == (counted ? 88u : 80u) && stats.scalar_reads == (counted ? 2u : 1u),
           "GeoJSON decode reads one planning packet and its empty-part count");
    return out;
}
void decode_failure(const cugeo_geometry_cuda_cuda_geojson_column_desc& input, cugeo_geometry_cuda_status expected, const char* message) {
    const auto before = owned_bytes();
    cugeo_geometry_cuda_geometry* out = nullptr;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto status = cugeo_geometry_cuda_geometry_decode_geojson_device(g_context, &input, &out, nullptr, &d);
    if (!(status == expected && !out && std::strstr(d.message, message)))
        throw std::runtime_error(std::string("GeoJSON failure: expected ") + message + " (" +
                                 std::to_string(expected) + "), got " + std::to_string(status) + " " + d.message);
    expect(owned_bytes() == before, "failed GeoJSON decode retained provider allocation");
}
cugeo_geometry_cuda_geometry_info info_of(cugeo_geometry_cuda_geometry* geometry) {
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(g_context, geometry, &info, &d), d);
    return info;
}
std::vector<uint8_t> row_states(cugeo_geometry_cuda_geometry* geometry) {
    cugeo_geometry_cuda_cuda_geometry_row_state_view view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry, g_stream, &view, &lease, &d), d);
    std::vector<uint8_t> out(view.length);
    if (view.length) cuda(cudaMemcpyAsync(out.data(), view.states, view.length, cudaMemcpyDeviceToHost, g_stream));
    cuda(cudaStreamSynchronize(g_stream));
    check(cugeo_geometry_cuda_device_lease_release(lease, &d), d);
    return out;
}

std::string feature(const std::string& geometry, const std::string& extra = "") {
    return "{\"type\":\"Feature\",\"properties\":{\"name\":\"a \\\"b\\\" {c}\"},\"geometry\":" + geometry + extra + "}";
}
std::string point(const std::string& xy) { return "{\"type\":\"Point\",\"coordinates\":[" + xy + "]}"; }

// Strings column of Geometry objects (int32 offsets, optional bitmap).
struct Column {
    uint8_t *chars = nullptr, *validity = nullptr, *row_status = nullptr;
    int32_t* offsets = nullptr;
    uint64_t rows = 0, chars_bytes = 0;
    Column(const std::vector<std::string>& values, const std::vector<bool>& valid) : rows(values.size()) {
        std::string text;
        std::vector<int32_t> off;
        for (const auto& v : values) {
            off.push_back(int32_t(text.size()));
            text += v;
        }
        off.push_back(int32_t(text.size()));
        chars_bytes = text.size();
        chars = device_copy(std::vector<uint8_t>(text.begin(), text.end()), g_stream);
        offsets = device_copy(off, g_stream);
        if (!valid.empty()) {
            std::vector<uint8_t> bits((rows + 7) / 8, 0);
            for (uint64_t i = 0; i < rows; ++i)
                if (valid[i]) bits[i / 8] |= uint8_t(1u << (i % 8));
            validity = device_copy(bits, g_stream);
        }
        cuda(cudaMalloc(&row_status, rows ? rows : 1));
    }
    ~Column() {
        for (void* p : {static_cast<void*>(chars), static_cast<void*>(validity), static_cast<void*>(row_status),
                        static_cast<void*>(offsets)})
            if (p) cudaFree(p);
    }
    cugeo_geometry_cuda_cuda_geojson_column_desc describe(uint64_t version) const {
        cugeo_geometry_cuda_cuda_geojson_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geojson_column_desc);
        input.kind = CUGEO_GEOMETRY_CUDA_ANY;
        input.rows = rows;
        input.chars = chars;
        input.chars_bytes = chars_bytes;
        input.offsets = offsets;
        input.offsets_bytes = (rows + 1) * 4;
        input.validity_encoding = validity ? CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP : CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
        input.validity = validity;
        input.validity_bytes = validity ? (rows + 7) / 8 : 0;
        input.row_status = row_status;
        input.row_status_bytes = rows;
        input.identity = identity(version);
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(g_context, &input.cuda_context, &input.device_ordinal, &d), d);
        input.producer_stream = g_stream;
        return input;
    }
    std::vector<uint8_t> statuses() const { return host_copy(row_status, rows); }
    Column(const Column&) = delete;
    Column& operator=(const Column&) = delete;
};
}  // namespace

int main() {
    try {
        cuda(cudaSetDevice(0));
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = 512ull << 20;

        options.host_output_bytes = 16ull << 20;
        options.output_rows = 1024;
        options.point_tile = 128;
        options.work_per_launch = 1024;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &g_context, &d), d);
        cuda(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));

        // A FeatureCollection: size query, framing, then its Point geometries.
        const std::vector<std::string> point_features = {
            feature(point("1,1"), ",\"id\":7"), feature(point("10,10")), feature("null", ",\"id\":\"x\""),
            feature("{\"type\":\"Point\",\"coordinates\":[]}"), feature(point("3,3"))};
        std::string text = "\xEF\xBB\xBF{\"type\":\"FeatureCollection\",\"crs\":{\"type\":\"name\",\"properties\":"
                           "{\"name\":\"urn:ogc:def:crs:OGC:1.3:CRS84\"}},\"features\":[";
        for (size_t i = 0; i < point_features.size(); ++i) text += (i ? ",\n" : "\n") + point_features[i];
        text += "]}\n";
        cugeo_geometry_cuda_geometry* points = nullptr;
        {
            Document query(text, 0);
            const auto counted = frame(query.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION));
            expect(counted.features == 5, "size query count");
            Document doc(text, counted.features);
            const auto report = frame(doc.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION), 2);
            expect(report.features == 5 &&
                       report.flags == (CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_BOM | CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS84),
                   "FeatureCollection report");
            for (uint64_t k = 0; k < 5; ++k) expect(doc.at(doc.features, k) == point_features[k], "feature span");
            expect(doc.at(doc.id, 0) == "7" && doc.at(doc.id, 1).empty() && doc.at(doc.id, 2) == "\"x\"", "id spans");
            expect(doc.at(doc.properties, 1) == "{\"name\":\"a \\\"b\\\" {c}\"}", "properties span");
            uint8_t* row_status = nullptr;
            cuda(cudaMalloc(&row_status, 5));
            points = decode(spans_column(doc, 5, row_status, 1));
            expect(host_copy(row_status, 5) ==
                       std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NULL,
                                            CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
                   "point row statuses");
            cudaFree(row_status);
        }
        auto info = info_of(points);
        expect(info.kind == CUGEO_GEOMETRY_CUDA_POINT && info.rows == 5 && info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
                   info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY && info.identity.srid == 4326,
               "point geometry info");
        expect(row_states(points) ==
                   std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY},
               "point row states");

        // A GeoJSON text sequence (RS and LF) of one Polygon, as the region
        // operand of a predicate over the points.
        cugeo_geometry_cuda_geometry* square = nullptr;
        {
            const std::string seq = "\x1e" + feature("{\"type\":\"Polygon\",\"coordinates\":[[[0,0],[5,0],[5,5],[0,5],[0,0]]]}") +
                                    "\n";
            Document doc(seq, 1);
            const auto report = frame(doc.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_SEQUENCE));
            expect(report.features == 1 && !report.flags, "sequence report");
            square = decode(spans_column(doc, 1, nullptr, 2));
        }
        {
            cugeo_geometry_cuda_pairing_request request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
            request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
            request.mode = CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION;
            request.pair_count = 5;
            cugeo_geometry_cuda_result* result = nullptr;
            check(cugeo_geometry_cuda_evaluate_pairing(g_context, points, square, &request, &result, nullptr, &d), d);
            std::vector<uint8_t> values(5), validity(5);
            check(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), 5, &d), d);
            cugeo_geometry_cuda_result_release(result);
            expect(values[0] == 1 && values[1] == 0 && validity[2] == 0 && values[3] == 0 && values[4] == 1,
                   "decoded GeoJSON predicate results");
        }

        // Document failures: typed status, offset and Feature index.
        {
            const std::string bad = "{\"type\":\"FeatureCollection\",\"features\":[" + feature(point("1,1")) + ",\n" +
                                    feature("null", ",\"id\":true") + "]}";
            Document doc(bad, 4);
            auto report = frame_failure(doc.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                                        "(Feature 1): Feature geometry missing");
            expect(report.status == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURE_MEMBER && report.error_feature == 1 &&
                       report.error_offset == bad.find("true") && report.features == 2,
                   "Feature defect report");
            Document crs("{\"type\":\"FeatureCollection\",\"crs\":{\"type\":\"name\",\"properties\":{\"name\":"
                         "\"EPSG:3857\"}},\"features\":[]}",
                         1);
            report = frame_failure(crs.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION), CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                                   "legacy crs member");
            expect(report.status == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS && report.error_feature == UINT64_MAX &&
                       report.error_offset == 34,
                   "root CRS report");
            Document seq(feature("null") + feature("null"), 2);
            report = frame_failure(seq.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_SEQUENCE), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "malformed JSON");
            expect(report.status == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED && report.error_feature == 0, "sequence report");
            Document root("[]", 1);
            report = frame_failure(root.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                                   "not a FeatureCollection");
            expect(report.status == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE_COLLECTION && report.error_offset == 0,
                   "root report");
            // Capacity below the count.
            Document shortdoc(text, 2);
            report = frame_failure(shortdoc.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION), CUGEO_GEOMETRY_CUDA_CAPACITY,
                                   "5 Features; capacity is 2");
            expect(report.features == 5 && report.status == 0, "capacity report");
        }
        // Frame descriptor admission (the report is cleared before any check).
        {
            Document doc(text, 5);
            const auto base = doc.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION);
            auto mutate = [&](auto change, cugeo_geometry_cuda_status expected, const char* message) {
                auto input = base;
                change(input);
                const auto report = frame_failure(input, expected, message);
                expect(report.features == 0 && report.error_feature == UINT64_MAX, "report cleared");
            };
            mutate([](auto& i) { i.flags = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "flags or reserved");
            mutate([](auto& i) { i.reserved0 = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "flags or reserved");
            mutate([](auto& i) { i.reserved[3] = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved");
            mutate([](auto& i) { i.mode = 0; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "mode");
            mutate([](auto& i) { i.mode = 3; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "mode");
            mutate([](auto& i) { i.chars = nullptr; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "character buffer");
            mutate([](auto& i) { i.chars_bytes = uint64_t(1) << 56; }, CUGEO_GEOMETRY_CUDA_CAPACITY, "offset domain");
            mutate([](auto& i) { i.capacity = 0; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "without capacity");
            mutate([](auto& i) { i.id_spans = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(i.id_spans) + 4); },
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "misaligned");
            mutate([](auto& i) { i.device_ordinal += 1; }, CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "context/device");
            cugeo_geometry_cuda_geojson_frame_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geojson_frame_report);
            expect(cugeo_geometry_cuda_geojson_frame_device(g_context, &base, nullptr, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                   "missing report");
            report.struct_size = 8;
            expect(cugeo_geometry_cuda_geojson_frame_device(g_context, &base, &report, nullptr, &d) != CUGEO_GEOMETRY_CUDA_SUCCESS,
                   "short report");
        }

        // Strings column: rejected rows fail naming the lowest row; row_status
        // reports every row; INVALID_AS_NULL admits them as NULL.
        {
            Column column({point("1,2"), point("1,2"), "{\"type\":\"Point\"}", point("1e999,0"), "null",
                           point("3,4")},
                          {true, false, true, true, true, true});
            auto input = column.describe(10);
            decode_failure(input, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "invalid GeoJSON row 2: not a GeoJSON geometry object");
            expect(column.statuses() == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NULL,
                                                             CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NONFINITE,
                                                             CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NULL, CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID},
                   "strings column statuses");
            input.flags |= CUGEO_GEOMETRY_CUDA_GEOJSON_INVALID_AS_NULL;
            cugeo_geometry_cuda_geometry* admitted = decode(input);
            expect(row_states(admitted) == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NULL,
                                                                CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY},
                   "invalid rows admitted as NULL");
            cugeo_geometry_cuda_geometry_release(admitted);
        }
        auto one = [&](const std::string& json, cugeo_geometry_cuda_status expected, const char* message, int32_t srid = 4326) {
            Column column({json}, {});
            auto input = column.describe(20);
            input.identity.srid = srid;
            decode_failure(input, expected, message);
        };
        one("{\"type\":\"GeometryCollection\",\"geometries\":[]}", CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "GeometryCollection");
        one("{\"type\":\"Point\",\"coordinates\":[1,2],\"crs\":{\"type\":\"name\",\"properties\":{\"name\":\"EPSG:4326\"}}}",
            CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "legacy crs");
        // RFC 7946: the only binding is SRID 4326, with or without a crs.
        one("{\"type\":\"Point\",\"coordinates\":[1,2],\"crs\":{\"type\":\"name\",\"properties\":{\"name\":"
            "\"urn:ogc:def:crs:OGC::CRS84\"}}}",
            CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "identity.srid must be 4326", 3857);
        one("{\"type\":\"Point\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "identity.srid must be 4326", 3857);
        one("{\"type\":\"Point\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "identity.srid must be 4326", 0);
        one("{\"type\":\"LineString\",\"coordinates\":[[0,0],[1,1,1]]}", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "mixed dimensions");
        one("{\"type\":\"Polygon\",\"coordinates\":[[[0,0],[1,0],[1,1],[0,1]]]}", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "not XY-closed");
        {
            using namespace region_members;
            const auto cases = read_text_cases(
                std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/empty-members-text.tsv", "geojson");
            std::vector<std::string> texts;
            std::vector<bool> valid;
            std::vector<Row> rows;
            std::vector<uint8_t> statuses;
            uint64_t first_rejected = UINT64_MAX;
            for (const auto& c : cases) {
                if (!c.message.empty() && first_rejected == UINT64_MAX) first_rejected = texts.size();
                texts.push_back(c.text);
                valid.push_back(true);
                rows.push_back(c.row);
                statuses.push_back(!c.message.empty()          ? rejection_status(c.message)
                                   : c.row.state == CUGEO_GEOMETRY_CUDA_EMPTY ? uint8_t(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY)
                                                                : uint8_t(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID));
                if (texts.size() % 9 == 4) {
                    texts.push_back(point("1,2"));
                    valid.push_back(false);
                    rows.emplace_back();
                    statuses.push_back(CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NULL);
                }
            }
            expect(first_rejected != UINT64_MAX, "the fixture lists a rejected GeoJSON");
            const Layout want(decoded_rows(rows));
            uint64_t ringless = 0;
            for (size_t p = 0; p + 1 < want.part_rings.size(); ++p) ringless += want.part_rings[p] == want.part_rings[p + 1];
            expect(ringless != 0, "the fixture lists an EMPTY member");
            Column column(texts, valid);
            auto input = column.describe(25);
            decode_failure(input, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                           ("invalid GeoJSON row " + std::to_string(first_rejected) + ":").c_str());
            input.flags |= CUGEO_GEOMETRY_CUDA_GEOJSON_INVALID_AS_NULL;
            cugeo_geometry_cuda_geometry* members = decode(input);
            const auto got_statuses = column.statuses();
            for (size_t i = 0; i < texts.size(); ++i)
                expect(got_statuses[i] == statuses[i], "EMPTY members: `" + texts[i] + "`: status " +
                                                           std::to_string(got_statuses[i]) + ", expected " +
                                                           std::to_string(statuses[i]));
            const auto i = info_of(members);
            expect(i.kind == CUGEO_GEOMETRY_CUDA_REGION && i.empty_parts == ringless, "EMPTY members: empty_parts");
            const auto stored = host_storage(members, g_stream);
            const auto differs = span_difference(want.desc(cugeo_geometry_cuda_geometry_identity{}), stored.desc);
            expect(differs.empty(), "EMPTY members: " + differs + " differ from PostGIS's member lists");
            cugeo_geometry_cuda_geometry_release(members);
        }
        one("{\"type\":\"point\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "geometry type");
        one("{\"type\":\"Point\",\"type\":\"Point\",\"coordinates\":[1,2]}", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "duplicate");
        {
            // A crs-free column is SRID 4326, with per-row dimensions.
            Column column({point("1,2"), point("1,2,3")}, {});
            cugeo_geometry_cuda_geometry* declared = decode(column.describe(21));
            expect(info_of(declared).identity.srid == 4326 &&
                       info_of(declared).axes_mask == (CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ),
                   "SRID 4326, per-row dimensions");
            cugeo_geometry_cuda_geometry_release(declared);
        }
        // MultiPoint/MultiLineString decode (inspectable, not executable).
        {
            Column column({"{\"type\":\"MultiPoint\",\"coordinates\":[[1,2],[3,4]]}",
                           "{\"type\":\"MultiLineString\",\"coordinates\":[[[0,0],[1,1]],[[2,2],[3,3],[4,4]]]}"},
                          {});
            cugeo_geometry_cuda_geometry* multi = decode(column.describe(22));
            const auto multi_info = info_of(multi);
            expect(multi_info.kind == CUGEO_GEOMETRY_CUDA_REGION && multi_info.parts == 4 && multi_info.rings == 4 &&
                       multi_info.vertices == 7 &&
                       multi_info.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING),
                   "multi geometry info");
            cugeo_geometry_cuda_geometry_release(multi);
        }
        // Decode descriptor admission, row spans included.
        {
            Document doc(text, 5);
            frame(doc.describe(CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION), 2);
            const auto base = spans_column(doc, 5, nullptr, 30);
            auto mutate = [&](auto change, cugeo_geometry_cuda_status expected, const char* message) {
                auto input = base;
                change(input);
                decode_failure(input, expected, message);
            };
            mutate([](auto& i) { i.flags |= 1u << 5; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown GeoJSON column flags");
            mutate([](auto& i) { i.reserved0 = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved");
            mutate([](auto& i) { i.reserved1 = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved");
            mutate([](auto& i) { i.kind = 4; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "kind");
            mutate([](auto& i) { i.flags |= CUGEO_GEOMETRY_CUDA_GEOJSON_OFFSETS_INT64; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row spans take");
            mutate([](auto& i) { i.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                   "row spans take");
            mutate([](auto& i) { i.offsets_bytes = 64; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row-span array");
            mutate([](auto& i) { i.offsets = static_cast<const uint8_t*>(i.offsets) + 4; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                   "misaligned row spans");
            mutate([](auto& i) { i.chars = nullptr; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "character buffer");
            mutate([](auto& i) { i.device_ordinal += 1; }, CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "context/device");
            // A span past the buffer always fails.
            const uint64_t bad[2] = {0, doc.text.size() + 1};
            cuda(cudaMemcpyAsync(doc.geometry, bad, sizeof bad, cudaMemcpyHostToDevice, g_stream));
            auto input = base;
            input.flags |= CUGEO_GEOMETRY_CUDA_GEOJSON_INVALID_AS_NULL;
            decode_failure(input, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row offsets outside the character buffer");
        }
        cugeo_geometry_cuda_geometry_release(points);
        cugeo_geometry_cuda_geometry_release(square);
        cuda(cudaStreamDestroy(g_stream));
        cugeo_geometry_cuda_context_release(g_context);
        std::cout << "geojson_decode: ok\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "geojson_decode: " << e.what() << '\n';
        return 1;
    }
}
