// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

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

struct DeviceColumn {
    uint8_t* chars = nullptr;
    void* offsets = nullptr;
    uint8_t* validity = nullptr;
    uint8_t* row_status = nullptr;
    uint64_t rows = 0, chars_bytes = 0, validity_bytes = 0, bit_offset = 0;
    bool wide = false;
    DeviceColumn(const std::vector<std::string>& values, const std::vector<bool>& valid, bool wide_offsets,
                 uint64_t validity_bit_offset, cudaStream_t stream)
        : rows(values.size()), bit_offset(validity_bit_offset), wide(wide_offsets) {
        std::string text = "leading bytes)";  // a sliced column: offsets[0] != 0
        std::vector<int64_t> host_offsets(rows + 1);
        for (uint64_t i = 0; i < rows; ++i) {
            host_offsets[i] = int64_t(text.size());
            text += values[i];
        }
        host_offsets[rows] = int64_t(text.size());
        chars_bytes = text.size();
        cuda(cudaMalloc(&chars, chars_bytes));
        cuda(cudaMemcpyAsync(chars, text.data(), chars_bytes, cudaMemcpyHostToDevice, stream));
        if (wide) {
            cuda(cudaMalloc(&offsets, (rows + 1) * 8));
            cuda(cudaMemcpyAsync(offsets, host_offsets.data(), (rows + 1) * 8, cudaMemcpyHostToDevice, stream));
        } else {
            narrow.assign(host_offsets.begin(), host_offsets.end());
            cuda(cudaMalloc(&offsets, (rows + 1) * 4));
            cuda(cudaMemcpyAsync(offsets, narrow.data(), (rows + 1) * 4, cudaMemcpyHostToDevice, stream));
        }
        if (!valid.empty()) {
            validity_bytes = (bit_offset + rows + 7) / 8;
            host_validity.assign(validity_bytes, 0);
            for (uint64_t i = 0; i < rows; ++i)
                if (valid[i]) host_validity[(bit_offset + i) / 8] |= uint8_t(1u << ((bit_offset + i) % 8));
            cuda(cudaMalloc(&validity, validity_bytes));
            cuda(cudaMemcpyAsync(validity, host_validity.data(), validity_bytes, cudaMemcpyHostToDevice, stream));
        }
        if (rows) cuda(cudaMalloc(&row_status, rows));
        cuda(cudaStreamSynchronize(stream));
    }
    ~DeviceColumn() {
        cudaFree(chars);
        cudaFree(offsets);
        if (validity) cudaFree(validity);
        if (row_status) cudaFree(row_status);
    }
    std::vector<uint8_t> statuses() const {
        std::vector<uint8_t> out(rows);
        if (rows) cuda(cudaMemcpy(out.data(), row_status, rows, cudaMemcpyDeviceToHost));
        return out;
    }
    std::vector<int32_t> narrow;
    std::vector<uint8_t> host_validity;
    DeviceColumn(const DeviceColumn&) = delete;
    DeviceColumn& operator=(const DeviceColumn&) = delete;
};

cugeo_geometry_cuda_geometry_identity identity(uint64_t version, int32_t srid = 4326) {
    cugeo_geometry_cuda_geometry_identity out{};
    out.hi = out.assurance_hi = version;
    out.lo = out.assurance_lo = version + 1;
    out.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    out.srid = srid;
    return out;
}
cugeo_geometry_cuda_cuda_wkt_column_desc describe(cugeo_geometry_cuda_context* context, const DeviceColumn& column, cudaStream_t stream,
                                    uint64_t version, bool with_status = true) {
    cugeo_geometry_cuda_cuda_wkt_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkt_column_desc);
    input.kind = CUGEO_GEOMETRY_CUDA_ANY;
    input.flags = column.wide ? CUGEO_GEOMETRY_CUDA_WKT_OFFSETS_INT64 : 0;
    input.rows = column.rows;
    input.chars = column.chars;
    input.chars_bytes = column.chars_bytes;
    input.offsets = column.offsets;
    input.offsets_bytes = (column.rows + 1) * (column.wide ? 8 : 4);
    if (column.validity) {
        input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
        input.validity = column.validity;
        input.validity_bytes = column.validity_bytes;
        input.validity_bit_offset = column.bit_offset;
    } else {
        input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    }
    if (with_status) {
        input.row_status = column.row_status;
        input.row_status_bytes = column.rows;
    }
    input.identity = identity(version);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context, &input.cuda_context, &input.device_ordinal, &d), d);
    input.producer_stream = stream;
    return input;
}
uint64_t owned_bytes(cugeo_geometry_cuda_context* context) {
    cugeo_geometry_cuda_memory_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_get_memory_info(context, &info, &d), d);
    return info.owned_device_bytes;
}
cugeo_geometry_cuda_geometry* decode(cugeo_geometry_cuda_context* context, const cugeo_geometry_cuda_cuda_wkt_column_desc& input) {
    cugeo_geometry_cuda_geometry* out = nullptr;
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_decode_wkt_device(context, &input, &out, &stats, &d), d);
    expect(out && stats.h2d_bytes == 0, "WKT decode copied text through the host");
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    check(cugeo_geometry_cuda_geometry_get_info(context, out, &info, &d), d);
    // A region output with parts also reads its empty-part count.
    const bool counted = info.kind == CUGEO_GEOMETRY_CUDA_REGION && info.parts != 0;
    expect(stats.d2h_bytes == (counted ? 88u : 80u) && stats.scalar_reads == (counted ? 2u : 1u),
           "WKT decode reads one planning packet and its empty-part count");
    return out;
}
void expect_failure(cugeo_geometry_cuda_context* context, const cugeo_geometry_cuda_cuda_wkt_column_desc& input, cugeo_geometry_cuda_status expected,
                    const char* message) {
    const auto before = owned_bytes(context);
    cugeo_geometry_cuda_geometry* out = nullptr;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto status = cugeo_geometry_cuda_geometry_decode_wkt_device(context, &input, &out, nullptr, &d);
    if (!(status == expected && !out && std::strstr(d.message, message)))
        throw std::runtime_error(std::string("WKT failure: expected ") + message + " (" + std::to_string(expected) +
                                 "), got " + std::to_string(status) + " " + d.message);
    expect(owned_bytes(context) == before, "failed WKT decode retained provider allocation");
}
cugeo_geometry_cuda_geometry_info info_of(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry) {
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context, geometry, &info, &d), d);
    return info;
}
// One decode of `column` under `flags`, keeping its geometry, row statuses,
// stats and diagnostic.
struct Kept {
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    cugeo_geometry_cuda_diagnostic d{};
    cugeo_geometry_cuda_stats stats{};
    cugeo_geometry_cuda_geometry* geometry = nullptr;
    std::vector<uint8_t> row_status;
    Kept() = default;
    Kept(const Kept&) = delete;
    Kept& operator=(const Kept&) = delete;
    ~Kept() {
        if (geometry) cugeo_geometry_cuda_geometry_release(geometry);
    }
};
void decode_kept(Kept& out, cugeo_geometry_cuda_context* context, const DeviceColumn& column, uint32_t kind, uint32_t flags,
                 cudaStream_t stream, uint64_t version, int32_t srid = 4326) {
    auto input = describe(context, column, stream, version);
    input.kind = kind;
    input.flags |= flags;
    input.identity.srid = srid;
    if (column.rows) cuda(cudaMemsetAsync(column.row_status, 0xcc, column.rows, stream));
    out.d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    out.stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    const auto before = owned_bytes(context);
    out.status = cugeo_geometry_cuda_geometry_decode_wkt_device(context, &input, &out.geometry, &out.stats, &out.d);
    expect((out.status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out.geometry != nullptr), "WKT decode output/status agreement");
    if (!out.geometry) expect(owned_bytes(context) == before, "rejected WKT decode retained provider allocation");
    out.row_status = column.statuses();
}
void expect_same_decode(cugeo_geometry_cuda_context* context, cudaStream_t stream, const Kept& got, const Kept& want,
                        const std::string& what) {
    expect(got.geometry && want.geometry, what + ": both decodes succeed");
    const auto a = info_of(context, got.geometry), b = info_of(context, want.geometry);
    expect(a.kind == b.kind && a.family_mask == b.family_mask && a.axes_mask == b.axes_mask && a.rows == b.rows &&
               a.parts == b.parts && a.rings == b.rings && a.vertices == b.vertices &&
               a.empty_parts == b.empty_parts && a.identity.srid == b.identity.srid,
           what + ": info: family " + std::to_string(a.family_mask) + " want " + std::to_string(b.family_mask) +
               ", axes " + std::to_string(a.axes_mask) + " want " + std::to_string(b.axes_mask) + ", vertices " +
               std::to_string(a.vertices) + " want " + std::to_string(b.vertices));
    expect(region_members::host_storage(got.geometry, stream).spans ==
               region_members::host_storage(want.geometry, stream).spans,
           what + ": storage spans");
}
// CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED. The oracle of each admitted decode is the decode,
// without the flag, of the same text with the rejected rows' validity
// cleared. The rejected rows include ones planning rejects (malformed text,
// an inconsistent dimension, an unclosed ring, a non-finite ordinate) and
// one the exact pass rejects (a ring whose closure only exact conversion
// decides), each the only row of its family or dimension, so a fact that
// counted them would differ.
void admit_rejected(cugeo_geometry_cuda_context* context, cudaStream_t stream) {
    const std::string square = "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))";
    const std::vector<std::string> region_text{
        square,
        "POLYGON Z ((0 0 1, 3 0 1, 3 3 1, 0 3 1, 0 1 1))",
        "",
        "POLYGON ((0 0, 2 0",
        "MULTIPOLYGON (((5 5, 6 5, 6 6, 5 6, 5 5)))",
        "LINESTRING (0 0, 1e400 1)",
        "MULTILINESTRING M ((0 0 1, 1 1))",
        // 2^53 + 1 + 1e-19 lies just above a binary64 midpoint, so no fast
        // path converts it: the exact pass decides this ring is not closed.
        "POLYGON M ((9007199254740993.0000000000000000001 0 1, 9007199254740999 0 1, 9007199254740999 1 1, "
        "9007199254740992 1 1, 9007199254740992 0 1))"};
    const std::vector<bool> region_valid{true, true, false, true, true, true, true, true},
        region_kept{true, false, false, false, true, false, false, false};
    const std::vector<uint8_t> region_statuses{
        CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID,     CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING, CUGEO_GEOMETRY_CUDA_WKT_ROW_NULL,      CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED,
        CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID,     CUGEO_GEOMETRY_CUDA_WKT_ROW_NONFINITE,     CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION, CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING};
    auto any_text = region_text;
    any_text.push_back("POINT (7 7)");
    auto any_valid = region_valid, any_kept = region_kept;
    any_valid.push_back(true);
    any_kept.push_back(true);
    auto any_statuses = region_statuses;
    any_statuses.push_back(CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID);
    const std::vector<std::string> point_text{"POINT (1 1)", "POINT (1", "", "POINT (1e999 1)", "POINT (2 2)",
                                              "POINT Z (1 2)"};
    const std::vector<bool> point_valid{true, true, false, true, true, true},
        point_kept{true, false, false, false, true, false};
    const std::vector<uint8_t> point_statuses{CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID,     CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED,
                                              CUGEO_GEOMETRY_CUDA_WKT_ROW_NULL,      CUGEO_GEOMETRY_CUDA_WKT_ROW_NONFINITE,
                                              CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID,     CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION};
    struct Column {
        const char* name;
        uint32_t kind;
        const std::vector<std::string>* text;
        const std::vector<bool>* valid;
        const std::vector<bool>* kept;
        const std::vector<uint8_t>* statuses;
        const char* message;
    };
    const Column columns[] = {
        {"region", CUGEO_GEOMETRY_CUDA_REGION, &region_text, &region_valid, &region_kept, &region_statuses,
         "invalid WKT row 1: polygon ring is not XY-closed (5 rejected rows)"},
        {"region under CUGEO_GEOMETRY_CUDA_ANY", CUGEO_GEOMETRY_CUDA_ANY, &region_text, &region_valid, &region_kept, &region_statuses,
         "invalid WKT row 1: polygon ring is not XY-closed (5 rejected rows)"},
        {"mixed CUGEO_GEOMETRY_CUDA_ANY", CUGEO_GEOMETRY_CUDA_ANY, &any_text, &any_valid, &any_kept, &any_statuses,
         "invalid WKT row 1: polygon ring is not XY-closed (5 rejected rows)"},
        {"point", CUGEO_GEOMETRY_CUDA_POINT, &point_text, &point_valid, &point_kept, &point_statuses,
         "invalid WKT row 1: malformed WKT (3 rejected rows)"}};
    uint64_t version = 4000;
    for (const auto& column : columns) {
        const std::string what = std::string("admitted ") + column.name;
        DeviceColumn source(*column.text, *column.valid, false, 3, stream);
        DeviceColumn cleared(*column.text, *column.kept, false, 3, stream);
        Kept failed, admitted, oracle;
        decode_kept(failed, context, source, column.kind, 0, stream, version++);
        expect(failed.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && std::string(failed.d.message) == column.message,
               what + ": without the flag the decode fails: " + std::to_string(failed.status) + " " + failed.d.message);
        expect(failed.row_status == *column.statuses, what + ": row_status without the flag");
        decode_kept(admitted, context, source, column.kind, CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED, stream, version++);
        expect(admitted.status == CUGEO_GEOMETRY_CUDA_SUCCESS && admitted.d.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
               what + ": status " + std::to_string(admitted.status) + " " + admitted.d.message);
        expect(std::string(admitted.d.message) == failed.d.message,
               what + ": diagnostic " + admitted.d.message + ", want " + failed.d.message);
        expect(admitted.row_status == *column.statuses, what + ": row_status");
        decode_kept(oracle, context, cleared, column.kind, 0, stream, version++);
        expect(oracle.status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": oracle " + oracle.d.message);
        expect_same_decode(context, stream, admitted, oracle, what);
        // Admitting rows reads the refusal slots after the planning packet.
        expect(admitted.stats.d2h_bytes == oracle.stats.d2h_bytes + 16 &&
                   admitted.stats.scalar_reads == oracle.stats.scalar_reads + 1,
               what + ": the reads of the cleared column and one refusal read");
    }
    // Capability and CRS rejections still fail, with what the decode of the
    // column with the malformed rows' validity cleared fails with.
    struct Failing {
        const char* name;
        uint32_t kind;
        std::vector<std::string> text;
        cugeo_geometry_cuda_status status;
        const char* message;
    };
    const Failing failing[] = {
        {"GeometryCollection", CUGEO_GEOMETRY_CUDA_REGION,
         {"POLYGON ((0 0, 2 0", square, "GEOMETRYCOLLECTION (POINT (1 1))", "GEOMETRYCOLLECTION EMPTY"},
         CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "invalid WKT row 2: unsupported geometry family GeometryCollection (2 rejected rows)"},
        {"family not requested", CUGEO_GEOMETRY_CUDA_POINT, {"POINT (1", square, "POINT (1 1)"}, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
         "invalid WKT row 1: geometry family not admitted by the requested kind (1 rejected rows)"},
        {"SRID mismatch", CUGEO_GEOMETRY_CUDA_POINT, {"POINT (1", "POINT (1 1)", "SRID=3857;POINT (2 2)"}, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
         "invalid WKT row 2: EWKT SRID differs from the column SRID (1 rejected rows)"}};
    for (const auto& column : failing) {
        const std::string what = std::string("admitted with ") + column.name;
        std::vector<bool> kept(column.text.size(), true);
        kept[0] = false;
        DeviceColumn source(column.text, {}, false, 0, stream);
        DeviceColumn cleared(column.text, kept, false, 0, stream);
        Kept failed, admitted, oracle;
        decode_kept(failed, context, source, column.kind, 0, stream, version++);
        expect(failed.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && std::strstr(failed.d.message, "invalid WKT row 0: malformed"),
               what + ": without the flag row 0 fails first: " + failed.d.message);
        decode_kept(admitted, context, source, column.kind, CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED, stream, version++);
        decode_kept(oracle, context, cleared, column.kind, 0, stream, version++);
        expect(admitted.status == column.status && std::string(admitted.d.message) == column.message &&
                   admitted.status == oracle.status && std::string(admitted.d.message) == oracle.d.message,
               what + ": " + std::to_string(admitted.status) + " " + admitted.d.message + ", want " +
                   oracle.d.message);
        expect(admitted.row_status == failed.row_status && admitted.row_status[0] == CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED,
               what + ": row_status names every row's own rejection");
    }
    // A column without a rejected row decodes with the same work and the same
    // geometry with or without the flag.
    {
        DeviceColumn clean({square, "", "MULTIPOLYGON (((5 5, 6 5, 6 6, 5 6, 5 5)))", "LINESTRING (0 0, 1 1)"},
                           {true, false, true, true}, false, 0, stream);
        Kept plain, flagged;
        decode_kept(plain, context, clean, CUGEO_GEOMETRY_CUDA_REGION, 0, stream, version++);
        decode_kept(flagged, context, clean, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED, stream, version++);
        expect(plain.status == CUGEO_GEOMETRY_CUDA_SUCCESS && flagged.status == CUGEO_GEOMETRY_CUDA_SUCCESS && !flagged.d.message[0],
               "clean column under the flag");
        expect_same_decode(context, stream, flagged, plain, "clean column under the flag");
        expect(flagged.stats.kernel_launches == plain.stats.kernel_launches &&
                   flagged.stats.primitive_calls == plain.stats.primitive_calls &&
                   flagged.stats.d2h_bytes == plain.stats.d2h_bytes &&
                   flagged.stats.scalar_reads == plain.stats.scalar_reads &&
                   flagged.stats.scratch_bytes == plain.stats.scratch_bytes,
               "clean column under the flag: same work");
    }
    // Rows whose offsets leave the character buffer fail under the flag.
    {
        DeviceColumn column({"POINT (1", "POINT (1 1)"}, {}, false, 0, stream);
        auto input = describe(context, column, stream, version++);
        input.flags |= CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED;
        std::vector<int32_t> offsets(column.narrow);
        offsets[2] = int32_t(column.chars_bytes) + 1;
        int32_t* bad = nullptr;
        cuda(cudaMalloc(&bad, offsets.size() * 4));
        cuda(cudaMemcpyAsync(bad, offsets.data(), offsets.size() * 4, cudaMemcpyHostToDevice, stream));
        cuda(cudaStreamSynchronize(stream));
        input.offsets = bad;
        expect_failure(context, input, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row offsets outside the character buffer");
        cuda(cudaFree(bad));
    }
    std::cout << "admitted WKT rejections PASS\n";
}
std::vector<uint8_t> row_states(cugeo_geometry_cuda_geometry* geometry, cudaStream_t stream) {
    cugeo_geometry_cuda_cuda_geometry_row_state_view view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry, stream, &view, &lease, &d), d);
    std::vector<uint8_t> out(view.length);
    if (view.length) cuda(cudaMemcpyAsync(out.data(), view.states, view.length, cudaMemcpyDeviceToHost, stream));
    cuda(cudaStreamSynchronize(stream));
    check(cugeo_geometry_cuda_device_lease_release(lease, &d), d);
    return out;
}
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
        cugeo_geometry_cuda_context* context = nullptr;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d), d);
        cudaStream_t stream = nullptr;
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        // Points: int64 offsets, a validity bit offset, Z/M, EMPTY, NULL.
        cugeo_geometry_cuda_geometry* points = nullptr;
        {
            DeviceColumn column({"POINT (1 1)", "point(10 10)", "POINT Z (1 1 5)", "POINT M EMPTY", "", "SRID=4326;POINT(0.5 0.5)"},
                                {true, true, true, true, false, true}, true, 3, stream);
            points = decode(context, describe(context, column, stream, 1));
            expect(column.statuses() == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID, CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID, CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID,
                                                             CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY, CUGEO_GEOMETRY_CUDA_WKT_ROW_NULL, CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
                   "point row statuses");
        }
        auto info = info_of(context, points);
        expect(info.kind == CUGEO_GEOMETRY_CUDA_POINT && info.rows == 6 && info.vertices == 6 && info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
                   info.axes_mask == (CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYM) &&
                   info.owned_device_bytes != 0,
               "point geometry info");
        expect(row_states(points, stream) == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                                                  CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY},
               "point row states");

        // Regions: int32 offsets, no bitmap, no row-status span.
        cugeo_geometry_cuda_geometry* regions = nullptr;
        {
            DeviceColumn column({"POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))",
                                 "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((5 5, 6 5, 6 6, 5 5), (5.1 5.1, 5.2 5.1, 5.2 5.2, 5.1 5.1)))",
                                 "LINESTRING (0 0, 3 3)", "POLYGON EMPTY"},
                                {}, false, 0, stream);
            regions = decode(context, describe(context, column, stream, 10, false));
        }
        info = info_of(context, regions);
        expect(info.kind == CUGEO_GEOMETRY_CUDA_REGION && info.rows == 4 && info.parts == 4 && info.rings == 5 && info.vertices == 19 &&
                   info.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING) &&
                   info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
               "region geometry info");

        // The decoded geometry drives a predicate: XY points against one polygon.
        cugeo_geometry_cuda_geometry *xy_points = nullptr, *square = nullptr;
        {
            DeviceColumn p({"POINT (1 1)", "POINT (10 10)", "POINT EMPTY", "POINT (3 3)"}, {true, true, true, false}, false, 0, stream);
            xy_points = decode(context, describe(context, p, stream, 20));
            DeviceColumn r({"POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"}, {}, true, 0, stream);
            square = decode(context, describe(context, r, stream, 21));
        }
        {
            cugeo_geometry_cuda_pairing_request request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
            request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
            request.mode = CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION;
            request.pair_count = 4;
            cugeo_geometry_cuda_result* result = nullptr;
            check(cugeo_geometry_cuda_evaluate_pairing(context, xy_points, square, &request, &result, nullptr, &d), d);
            std::vector<uint8_t> values(4), validity(4);
            check(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), 4, &d), d);
            cugeo_geometry_cuda_result_release(result);
            expect(values == std::vector<uint8_t>{1, 0, 0, 0} && validity == std::vector<uint8_t>{1, 1, 1, 0},
                   "decoded WKT predicate results");
        }

        // Rejected rows: the call fails naming the lowest row, and row_status
        // still reports every row; INVALID_AS_NULL admits them as NULL.
        {
            DeviceColumn column({"POINT (1 2)", "POINT (1 2", "POINT (1e999 0)", "POINT (3 4)"}, {}, false, 0, stream);
            auto input = describe(context, column, stream, 30);
            expect_failure(context, input, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "invalid WKT row 1: malformed WKT (2 rejected rows)");
            expect(column.statuses() == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID, CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED,
                                                             CUGEO_GEOMETRY_CUDA_WKT_ROW_NONFINITE, CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
                   "rejected row statuses");
            input.flags |= CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL;
            cugeo_geometry_cuda_geometry* admitted = decode(context, input);
            expect(row_states(admitted, stream) == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY},
                   "invalid rows admitted as NULL");
            cugeo_geometry_cuda_geometry_release(admitted);
        }
        // Typed failures.
        auto one = [&](const char* wkt, cugeo_geometry_cuda_status expected, const char* message, uint32_t flags = 0) {
            DeviceColumn column({wkt}, {}, false, 0, stream);
            auto input = describe(context, column, stream, 40);
            input.flags |= flags;
            expect_failure(context, input, expected, message);
        };
        one("GEOMETRYCOLLECTION (POINT (1 2))", CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "GeometryCollection");
        one("SRID=3857;POINT (1 2)", CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "SRID");
        one("POLYGON ((0 0, 1 0, 1 1, 0 1))", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "not XY-closed");
        one("POLYGON ((0 0, 1 0, 1 1, -0 0))", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "not XY-closed");
        {
            using namespace region_members;
            const auto cases = read_text_cases(
                std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/empty-members-text.tsv", "wkt");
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
                                   : c.row.state == CUGEO_GEOMETRY_CUDA_EMPTY ? uint8_t(CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY)
                                                                : uint8_t(CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID));
                if (texts.size() % 9 == 4) {
                    texts.push_back("MULTIPOINT (EMPTY, 1 1)");
                    valid.push_back(false);
                    rows.emplace_back();
                    statuses.push_back(CUGEO_GEOMETRY_CUDA_WKT_ROW_NULL);
                }
            }
            expect(first_rejected != UINT64_MAX, "the fixture lists a rejected WKT");
            const Layout want(decoded_rows(rows));
            uint64_t ringless = 0;
            for (size_t p = 0; p + 1 < want.part_rings.size(); ++p) ringless += want.part_rings[p] == want.part_rings[p + 1];
            expect(ringless != 0, "the fixture lists an EMPTY member");
            DeviceColumn column(texts, valid, true, 5, stream);
            auto input = describe(context, column, stream, 46);
            expect_failure(context, input, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                           ("invalid WKT row " + std::to_string(first_rejected) + ":").c_str());
            input.flags |= CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL;
            cugeo_geometry_cuda_geometry* members = decode(context, input);
            const auto got_statuses = column.statuses();
            for (size_t i = 0; i < texts.size(); ++i)
                expect(got_statuses[i] == statuses[i], "EMPTY members: \"" + texts[i] + "\": status " +
                                                           std::to_string(got_statuses[i]) + ", expected " +
                                                           std::to_string(statuses[i]));
            const auto i = info_of(context, members);
            expect(i.kind == CUGEO_GEOMETRY_CUDA_REGION && i.empty_parts == ringless, "EMPTY members: empty_parts");
            const auto stored = host_storage(members, stream);
            const auto differs = span_difference(want.desc(cugeo_geometry_cuda_geometry_identity{}), stored.desc);
            expect(differs.empty(), "EMPTY members: " + differs + " differ from PostGIS's member lists");
            cugeo_geometry_cuda_geometry_release(members);
        }
        // CUGEO_GEOMETRY_CUDA_ANY over a Point+region mix: the region layout, the Point row
        // one part of one single-vertex sequence (its layout against WKB is
        // the text differential's).
        {
            DeviceColumn column({"POINT (1 2)", "POLYGON ((0 0, 1 0, 1 1, 0 0))", "POINT EMPTY"}, {}, false, 0, stream);
            cugeo_geometry_cuda_geometry* mixed = decode(context, describe(context, column, stream, 41));
            const auto i = info_of(context, mixed);
            expect(i.kind == CUGEO_GEOMETRY_CUDA_REGION && i.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON) &&
                       i.parts == 2 && i.rings == 2 && i.vertices == 5,
                   "Point+region mix region layout");
            expect(row_states(mixed, stream) == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY},
                   "Point+region mix states");
            cugeo_geometry_cuda_geometry_release(mixed);
        }
        // An explicit kind makes the other side's rows per-row rejections, so
        // INVALID_AS_NULL can null them; Multi* rows are region rows, as for WKB.
        {
            DeviceColumn column({"POINT (1 2)", "POLYGON ((0 0, 1 0, 1 1, 0 0))", "MULTIPOINT (1 1)", "POINT EMPTY"}, {},
                                false, 0, stream);
            auto input = describe(context, column, stream, 44);
            input.kind = CUGEO_GEOMETRY_CUDA_REGION;
            expect_failure(context, input, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "invalid WKT row 0: geometry family not admitted");
            input.flags |= CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL;
            cugeo_geometry_cuda_geometry* regions_only = decode(context, input);
            expect(column.statuses() == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY, CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID,
                                                             CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID, CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY},
                   "region-kind row statuses");
            expect(info_of(context, regions_only).kind == CUGEO_GEOMETRY_CUDA_REGION &&
                       row_states(regions_only, stream) ==
                           std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL},
                   "region kind admits only region rows");
            cugeo_geometry_cuda_geometry_release(regions_only);
            input.kind = CUGEO_GEOMETRY_CUDA_POINT;
            cugeo_geometry_cuda_geometry* points_only = decode(context, input);
            expect(info_of(context, points_only).kind == CUGEO_GEOMETRY_CUDA_POINT &&
                       row_states(points_only, stream) ==
                           std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY},
                   "point kind admits only Point rows");
            cugeo_geometry_cuda_geometry_release(points_only);
        }
        // MultiPoint/MultiLineString decode into the WKB region layout and
        // carry the same executable gate: inspectable, never an operand.
        {
            DeviceColumn column({"MULTIPOINT ((1 2), (3 4))", "MULTILINESTRING ((0 0, 1 1), (2 2, 3 3, 4 4))",
                                 "MULTIPOINT Z EMPTY", "MULTIPOINT (5 6, 7 8, 9 10)"},
                                {}, false, 0, stream);
            cugeo_geometry_cuda_geometry* multi = decode(context, describe(context, column, stream, 45));
            expect(column.statuses() == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID, CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID, CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY,
                                                             CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
                   "multi row statuses");
            const auto multi_info = info_of(context, multi);
            // Parts: 2 points, 2 line strings, none, 3 points; one ring per part.
            expect(multi_info.kind == CUGEO_GEOMETRY_CUDA_REGION && multi_info.rows == 4 && multi_info.parts == 7 &&
                       multi_info.rings == 7 && multi_info.vertices == 10 &&
                       multi_info.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING) &&
                       multi_info.axes_mask == (CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ),
                   "multi geometry info");
            expect(row_states(multi, stream) == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY,
                                                                     CUGEO_GEOMETRY_CUDA_NONEMPTY},
                   "multi row states");
            cugeo_geometry_cuda_pairing_request request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
            request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
            request.mode = CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION;
            request.pair_count = 4;
            cugeo_geometry_cuda_result* result = nullptr;
            const auto status = cugeo_geometry_cuda_evaluate_pairing(context, xy_points, multi, &request, &result, nullptr, &d);
            expect(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !result && std::strstr(d.message, "not executable"),
                   "MultiPoint/MultiLineString geometry is not an operand");
            cugeo_geometry_cuda_geometry_release(multi);
            // The Point kind still rejects them per row.
            DeviceColumn point_column({"MULTIPOINT (1 1)"}, {}, false, 0, stream);
            auto input = describe(context, point_column, stream, 46);
            input.kind = CUGEO_GEOMETRY_CUDA_POINT;
            expect_failure(context, input, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "invalid WKT row 0: geometry family not admitted");
        }
        // SRID policy (WKB's): a row without an EWKT SRID inherits
        // identity.srid, an equal one is admitted, a differing one is
        // SRID_MISMATCH and fails with CUGEO_GEOMETRY_CUDA_CRS_MISMATCH.
        {
            DeviceColumn column({"SRID=3857;POINT (1 2)", "POINT (3 4)", "SRID=4326;POINT (5 6)", "srid=3857; POINT EMPTY"},
                                {}, false, 0, stream);
            auto input = describe(context, column, stream, 47);
            input.identity.srid = 3857;
            expect_failure(context, input, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                           "invalid WKT row 2: EWKT SRID differs from the column SRID (1 rejected rows)");
            expect(column.statuses() == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID, CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID,
                                                             CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH, CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY},
                   "SRID row statuses");
            input.flags |= CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL;
            cugeo_geometry_cuda_geometry* admitted = decode(context, input);
            expect(info_of(context, admitted).identity.srid == 3857 &&
                       row_states(admitted, stream) ==
                           std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY},
                   "SRID mismatch admitted as NULL");
            cugeo_geometry_cuda_geometry_release(admitted);
            for (auto const srid : {0, 3857, 4326}) {
                input.flags = CUGEO_GEOMETRY_CUDA_WKT_EXPLICIT_SRID;
                input.identity = identity(100 + srid, srid);
                auto* labeled = decode(context, input);
                auto const labeled_info = info_of(context, labeled);
                expect(labeled_info.identity.srid == srid && labeled_info.rows == 4 &&
                           labeled_info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
                           row_states(labeled, stream) ==
                               std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY},
                       "explicit SRID preserves every row while overriding EWKT labels");
                cugeo_geometry_cuda_geometry_release(labeled);
            }
        }
        for (auto const srid : {0, 3857, 4326}) {
            DeviceColumn column({"SRID=2147483648;POINT (1 2)", "SRID=99999999999999;POINT (1 2)"},
                                {}, false, 0, stream);
            auto input = describe(context, column, stream, 200 + srid);
            input.flags = CUGEO_GEOMETRY_CUDA_WKT_EXPLICIT_SRID;
            input.identity.srid = srid;
            auto* labeled = decode(context, input);
            auto const labeled_info = info_of(context, labeled);
            expect(labeled_info.identity.srid == srid && labeled_info.rows == 2 &&
                       labeled_info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
                       column.statuses() == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID, CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID},
                   "explicit labels ignore the numeric range of the consumed EWKT prefix");
            cugeo_geometry_cuda_geometry_release(labeled);
        }
        // Offsets outside the buffer fail even when invalid rows are admitted.
        {
            DeviceColumn column({"POINT (1 2)"}, {}, false, 0, stream);
            const int32_t bad[2] = {14, 1000};
            cuda(cudaMemcpyAsync(column.offsets, bad, sizeof bad, cudaMemcpyHostToDevice, stream));
            cuda(cudaStreamSynchronize(stream));
            auto input = describe(context, column, stream, 42);
            input.flags |= CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL;
            expect_failure(context, input, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row offsets outside the character buffer");
        }
        // Descriptor admission.
        {
            DeviceColumn column({"POINT (1 2)"}, {true}, false, 0, stream);
            const auto base = describe(context, column, stream, 43);
            auto mutate = [&](auto change, cugeo_geometry_cuda_status expected, const char* message) {
                auto input = base;
                change(input);
                expect_failure(context, input, expected, message);
            };
            mutate([](auto& i) { i.flags |= 1u << 7; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown WKT column flags");
            mutate([](auto& i) { i.flags |= CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL | CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED; },
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "exclude each other");
            mutate([](auto& i) { i.reserved0 = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved");
            mutate([](auto& i) { i.reserved1 = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved");
            mutate([](auto& i) { i.kind = 0; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "kind");
            mutate([](auto& i) { i.kind = 4; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "kind");
            mutate([](auto& i) { i.reserved[2] = 1; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved");
            mutate([](auto& i) { i.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "validity encoding");
            mutate([](auto& i) { i.offsets_bytes = 12; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "offsets span");
            mutate([](auto& i) { i.flags |= CUGEO_GEOMETRY_CUDA_WKT_OFFSETS_INT64; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "offsets span");
            mutate([](auto& i) { i.offsets = static_cast<const uint8_t*>(i.offsets) + 2; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                   "misaligned");
            mutate([](auto& i) { i.row_status_bytes = 2; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row-status");
            mutate([](auto& i) { i.row_status = nullptr; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row-status");
            mutate([](auto& i) { i.validity_bytes = 0; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "validity bitmap");
            mutate([](auto& i) { i.chars = nullptr; }, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "character buffer");
            mutate([](auto& i) { i.device_ordinal += 1; }, CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "context/device");
        }
        // An empty column is a Point geometry with no rows.
        {
            DeviceColumn column({}, {}, false, 0, stream);
            cugeo_geometry_cuda_geometry* empty = decode(context, describe(context, column, stream, 50));
            info = info_of(context, empty);
            expect(info.kind == CUGEO_GEOMETRY_CUDA_POINT && info.rows == 0 && info.vertices == 0 && info.axes_mask == 0, "empty column");
            cugeo_geometry_cuda_geometry_release(empty);
        }
        admit_rejected(context, stream);
        cugeo_geometry_cuda_geometry_release(points);
        cugeo_geometry_cuda_geometry_release(regions);
        cugeo_geometry_cuda_geometry_release(xy_points);
        cugeo_geometry_cuda_geometry_release(square);
        cuda(cudaStreamDestroy(stream));
        cugeo_geometry_cuda_context_release(context);
        std::cout << "wkt_decode: ok\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "wkt_decode: " << e.what() << '\n';
        return 1;
    }
}
