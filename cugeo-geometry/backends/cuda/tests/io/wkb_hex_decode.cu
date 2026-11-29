// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Public ABI of hexadecimal WKB/EWKB text (CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX): the same
// records decode identically from hex text and from binary (geometry info,
// row statuses, row SRIDs and the report) under every kind and offset width;
// malformed text is a typed INVALID_HEX/INVALID_OFFSETS row; an EWKB SRID
// that differs from the column SRID is CUGEO_GEOMETRY_CUDA_CRS_MISMATCH; the fail-closed
// diagnostic names the lowest failing row. Argument: random point count
// (default 200000).
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
extern "C" uint64_t wkb_test_d2h_bytes();
extern "C" uint64_t wkb_test_d2h_copies();
struct Copies {
    uint64_t bytes = 0;
    uint64_t copies = 0;
};
Copies recorded() {
    return {wkb_test_d2h_bytes(), wkb_test_d2h_copies()};
}
void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
void cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Little-endian (or big-endian) WKB builder.
struct Wkb {
    std::vector<uint8_t> bytes;
    bool big = false;
    void u8(uint8_t v) { bytes.push_back(v); }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) bytes.push_back(uint8_t(big ? v >> (24 - 8 * i) : v >> (8 * i)));
    }
    void f64(double value) {
        uint64_t v;
        std::memcpy(&v, &value, 8);
        for (int i = 0; i < 8; ++i) bytes.push_back(uint8_t(big ? v >> (56 - 8 * i) : v >> (8 * i)));
    }
    void header(uint32_t type, bool srid = false, uint32_t srid_value = 0) {
        u8(big ? 0 : 1);
        u32(srid ? type | 0x20000000u : type);
        if (srid) u32(srid_value);
    }
};
std::vector<uint8_t> point(double x, double y, bool big = false, int32_t srid = -1) {
    Wkb w;
    w.big = big;
    w.header(1, srid >= 0, uint32_t(srid));
    w.f64(x);
    w.f64(y);
    return w.bytes;
}
std::vector<uint8_t> line(std::vector<std::pair<double, double>> xy, bool big = false, int32_t srid = -1) {
    Wkb w;
    w.big = big;
    w.header(2, srid >= 0, uint32_t(srid));
    w.u32(uint32_t(xy.size()));
    for (auto [x, y] : xy) {
        w.f64(x);
        w.f64(y);
    }
    return w.bytes;
}
std::vector<uint8_t> square(double x, double y, double size) {
    Wkb w;
    w.header(3);
    w.u32(1);
    w.u32(5);
    const double xs[] = {x, x + size, x + size, x, x}, ys[] = {y, y, y + size, y + size, y};
    for (int i = 0; i < 5; ++i) {
        w.f64(xs[i]);
        w.f64(ys[i]);
    }
    return w.bytes;
}
std::string hex(const std::vector<uint8_t>& bytes, bool upper) {
    const char* digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    std::string out;
    for (auto b : bytes) {
        out += digits[b >> 4];
        out += digits[b & 15];
    }
    return out;
}

struct Rows {
    std::vector<std::string> values;  // bytes (binary) or text (hex)
    std::vector<bool> valid;
};
// Device inputs uploaded on the decode's producer stream: a pageable
// cudaMemcpy may return before its DMA lands, and the legacy default stream
// does not order a non-blocking producer stream.
struct Device {
    uint8_t* payload = nullptr;
    void* offsets = nullptr;
    uint8_t* validity = nullptr;
    uint8_t* status = nullptr;
    int32_t* srid = nullptr;
    uint64_t rows = 0, bytes = 0, validity_bytes = 0;
    bool wide = false;
    Device(const Rows& input, bool wide_offsets, cudaStream_t stream) : rows(input.values.size()), wide(wide_offsets) {
        std::string all;
        std::vector<int64_t> host(rows + 1);
        for (uint64_t i = 0; i < rows; ++i) {
            host[i] = int64_t(all.size());
            all += input.values[i];
        }
        host[rows] = int64_t(all.size());
        bytes = all.size();
        cuda(cudaMalloc(&payload, bytes ? bytes : 1));
        if (bytes) cuda(cudaMemcpyAsync(payload, all.data(), bytes, cudaMemcpyHostToDevice, stream));
        if (wide) {
            cuda(cudaMalloc(&offsets, (rows + 1) * 8));
            cuda(cudaMemcpyAsync(offsets, host.data(), (rows + 1) * 8, cudaMemcpyHostToDevice, stream));
        } else {
            std::vector<int32_t> narrow(host.begin(), host.end());
            cuda(cudaMalloc(&offsets, (rows + 1) * 4));
            cuda(cudaMemcpyAsync(offsets, narrow.data(), (rows + 1) * 4, cudaMemcpyHostToDevice, stream));
        }
        validity_bytes = (rows + 7) / 8;
        std::vector<uint8_t> bits(validity_bytes, 0);
        for (uint64_t i = 0; i < rows; ++i)
            if (input.valid[i]) bits[i / 8] |= uint8_t(1u << (i % 8));
        if (validity_bytes) {
            cuda(cudaMalloc(&validity, validity_bytes));
            cuda(cudaMemcpyAsync(validity, bits.data(), validity_bytes, cudaMemcpyHostToDevice, stream));
        }
        if (rows) {
            cuda(cudaMalloc(&status, rows));
            cuda(cudaMalloc(&srid, rows * 4));
        }
    }
    ~Device() {
        cudaFree(payload);
        cudaFree(offsets);
        if (validity) cudaFree(validity);
        if (status) cudaFree(status);
        if (srid) cudaFree(srid);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

struct Outcome {
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    std::string message;
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    Copies copied;
    cugeo_geometry_cuda_geometry_info info{};
    cugeo_geometry_cuda_cuda_wkb_decode_report report{};
    std::vector<uint8_t> row_status;
    std::vector<int32_t> row_srid;
};

struct Harness {
    cugeo_geometry_cuda_context* context = nullptr;
    cudaStream_t stream = nullptr;
    CUcontext cuda_context = nullptr;
    int32_t ordinal = 0;
    Harness() {
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = 1ull << 30;

        options.host_output_bytes = 16ull << 20;
        options.output_rows = 1024;
        options.point_tile = 128;
        options.work_per_launch = 1024;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        if (cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d)) throw std::runtime_error(d.message);
        if (cugeo_geometry_cuda_context_cuda_identity(context, &cuda_context, &ordinal, &d)) throw std::runtime_error(d.message);
        cuda(cudaSetDevice(ordinal));
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~Harness() {
        cudaStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
    }
    Outcome decode(const Rows& rows, bool hex, uint32_t kind, bool wide, int32_t srid = 4326,
                   uint32_t extra_flags = 0) {
        Device device(rows, wide, stream);
        cugeo_geometry_cuda_cuda_wkb_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
        input.kind = kind;
        input.flags = (wide ? CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 : 0) | (hex ? CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX : 0) | extra_flags;
        input.rows = device.rows;
        input.payload = device.payload;
        input.payload_bytes = device.bytes;
        input.offsets = static_cast<const int32_t*>(device.offsets);
        input.offsets_bytes = (device.rows + 1) * (wide ? 8 : 4);
        if (device.validity_bytes) {
            input.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
            input.validity = device.validity;
            input.validity_bytes = device.validity_bytes;
        }
        input.identity.hi = input.identity.assurance_hi = 7;
        input.identity.lo = input.identity.assurance_lo = 8;
        input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        input.identity.srid = srid;
        input.cuda_context = cuda_context;
        input.device_ordinal = ordinal;
        input.producer_stream = stream;
        input.row_status = device.status;
        input.row_status_bytes = device.rows;
        input.row_srid = device.srid;
        input.row_srid_bytes = device.rows * 4;
        Outcome out;
        out.report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
        input.report = &out.report;
        cugeo_geometry_cuda_geometry* geometry = nullptr;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        const auto before = recorded();
        out.status = cugeo_geometry_cuda_geometry_decode_wkb_device(context, &input, &geometry, &out.stats, &d);
        const auto after = recorded();
        out.copied = {after.bytes - before.bytes, after.copies - before.copies};
        out.message = d.message;
        if (geometry) {
            out.info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
            if (cugeo_geometry_cuda_geometry_get_info(context, geometry, &out.info, &d)) throw std::runtime_error(d.message);
            cugeo_geometry_cuda_geometry_release(geometry);
        }
        out.row_status.resize(device.rows);
        out.row_srid.resize(device.rows);
        if (device.rows && out.report.row_statuses_final) {
            cuda(cudaMemcpy(out.row_status.data(), device.status, device.rows, cudaMemcpyDeviceToHost));
            cuda(cudaMemcpy(out.row_srid.data(), device.srid, device.rows * 4, cudaMemcpyDeviceToHost));
        }
        return out;
    }
};

void same(const Outcome& a, const Outcome& b, const std::string& what) {
    expect(a.status == b.status, what + ": status " + std::to_string(a.status) + " (" + a.message + ") vs " +
                                     std::to_string(b.status) + " (" + b.message + ")");
    expect(a.info.rows == b.info.rows && a.info.parts == b.info.parts && a.info.rings == b.info.rings &&
               a.info.vertices == b.info.vertices && a.info.kind == b.info.kind &&
               a.info.family_mask == b.info.family_mask && a.info.axes_mask == b.info.axes_mask,
           what + ": geometry info");
    expect(a.row_status == b.row_status, what + ": row statuses");
    expect(a.row_srid == b.row_srid, what + ": row SRIDs");
    expect(a.report.failed_rows == b.report.failed_rows && a.report.family_mask == b.report.family_mask &&
               a.report.srid_min == b.report.srid_min && a.report.srid_max == b.report.srid_max,
           what + ": report");
}

// cugeo_geometry_cuda_geometry_decode_wkb_device in wkb.h specifies the hex planning-read unit.
void accounting(const Outcome& hex, const Outcome& binary, const std::string& what) {
    expect(hex.status == CUGEO_GEOMETRY_CUDA_SUCCESS && binary.status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": successful decodes");
    expect(hex.copied.copies > binary.copied.copies && binary.copied.copies > 0,
           what + ": recorder observed both decode calls and the hex planning read");
    expect(hex.stats.d2h_bytes == hex.copied.bytes && binary.stats.d2h_bytes == binary.copied.bytes,
           what + ": decode-call D2H bytes agree with recorded copies (hex " +
               std::to_string(hex.stats.d2h_bytes) + "/" + std::to_string(hex.copied.bytes) +
               ", binary " + std::to_string(binary.stats.d2h_bytes) + "/" +
               std::to_string(binary.copied.bytes) + ")");
    expect(hex.stats.scalar_reads == binary.stats.scalar_reads + 1,
           what + ": hex planning adds one decoder-reported scalar read unit");
}

Rows as_binary(const std::vector<std::vector<uint8_t>>& records, const std::vector<bool>& valid) {
    Rows rows;
    for (size_t i = 0; i < records.size(); ++i) rows.values.emplace_back(records[i].begin(), records[i].end());
    rows.valid = valid;
    return rows;
}
Rows as_hex(const std::vector<std::vector<uint8_t>>& records, const std::vector<bool>& valid) {
    Rows rows;
    for (size_t i = 0; i < records.size(); ++i) rows.values.push_back(hex(records[i], i % 2 == 0));
    rows.valid = valid;
    return rows;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const uint64_t count = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 200000;
        Harness harness;
        // Regions: mixed byte orders, an EWKB SRID equal to the column's, NULL.
        const std::vector<std::vector<uint8_t>> regions{
            line({{0, 0}, {1, 1}}), square(2, 2, 1), {}, line({{5, 5}, {6, 7}, {8, 9}}, true, 4326),
            square(-10, -10, 3)};
        const std::vector<bool> region_valid{true, true, false, true, true};
        for (bool wide : {false, true}) {
            for (uint32_t kind : {CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY}) {
                const auto h = harness.decode(as_hex(regions, region_valid), true, kind, wide);
                const auto b = harness.decode(as_binary(regions, region_valid), false, kind, wide);
                same(h, b, "regions");
                accounting(h, b, "regions");
            }
        }
        // Points, large: hex and binary agree row for row.
        std::mt19937_64 random(0xc5f);
        std::uniform_real_distribution<double> lon(-180, 180), lat(-90, 90);
        std::vector<std::vector<uint8_t>> points;
        std::vector<bool> point_valid;
        for (uint64_t i = 0; i < count; ++i) {
            points.push_back(point(lon(random), lat(random), i % 3 == 0, i % 5 == 0 ? 4326 : -1));
            point_valid.push_back(i % 11 != 0);
        }
        for (bool wide : {false, true}) {
            const auto h = harness.decode(as_hex(points, point_valid), true, CUGEO_GEOMETRY_CUDA_POINT, wide);
            expect(h.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "hex points decode: " + h.message);
            const auto b = harness.decode(as_binary(points, point_valid), false, CUGEO_GEOMETRY_CUDA_POINT, wide);
            same(h, b, "points");
            accounting(h, b, "points");
        }
        // CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX is independent of CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID: hex
        // text alone inherits the column SRID for a record without an EWKB
        // SRID (the CSV reader's semantics), and with CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID both
        // encodings read that record as SRID 0.
        {
            const std::vector<std::vector<uint8_t>> plain{point(1, 2), point(3, 4, true), point(5, 6)};
            const std::vector<bool> plain_valid{true, false, true};
            const auto inherited = harness.decode(as_hex(plain, plain_valid), true, CUGEO_GEOMETRY_CUDA_POINT, false, 3857);
            expect(inherited.status == CUGEO_GEOMETRY_CUDA_SUCCESS && inherited.row_srid[0] == 3857 && inherited.row_srid[2] == 3857,
                   "hex records without an EWKB SRID inherit the column SRID: " + inherited.message);
            same(inherited, harness.decode(as_binary(plain, plain_valid), false, CUGEO_GEOMETRY_CUDA_POINT, false, 3857),
                 "hex vs binary without CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID");
            for (int32_t srid : {0, 3857}) {
                const auto h = harness.decode(as_hex(plain, plain_valid), true, CUGEO_GEOMETRY_CUDA_POINT, false, srid,
                                              CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID);
                expect((h.status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (srid == 0),
                       "CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID reads an SRID-less hex record as SRID 0: " + h.message);
                same(h, harness.decode(as_binary(plain, plain_valid), false, CUGEO_GEOMETRY_CUDA_POINT, false, srid,
                                       CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID),
                     "hex vs binary with CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID");
            }
        }
        // Malformed text: typed statuses, lowest row named, fail closed.
        Rows bad;
        bad.values = {hex(point(1, 2), true), hex(point(1, 2), false) + "0", "01010000G0" + hex(point(1, 2), false).substr(10),
                      " " + hex(point(3, 4), false), "", hex(point(5, 6, false, 3857), true), "zz",
                      hex(point(7, 8, true, 4326), false)};
        bad.valid = {true, true, true, true, true, true, false, true};
        for (bool wide : {false, true}) {
            const auto out = harness.decode(bad, true, CUGEO_GEOMETRY_CUDA_POINT, wide);
            expect(out.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "malformed hex fails closed");
            expect(out.message.rfind("invalid WKB row 1: invalid hexadecimal WKB text (5 failing rows)", 0) == 0,
                   "diagnostic: " + out.message);
            expect(out.report.row_statuses_final == 1 && out.report.failed_rows == 5 &&
                       out.report.first_failure_row == 1 &&
                       out.report.first_failure_status == CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX,
                   "report");
            const std::vector<uint8_t> expected{CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN, CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX,
                                                CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX, CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX,
                                                CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED, CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH,
                                                CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL, CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN};
            expect(out.row_status == expected, "malformed row statuses");
            expect(out.row_srid == std::vector<int32_t>({4326, 0, 0, 0, 0, 3857, 0, 4326}), "malformed row SRIDs");
        }
        // An SRID mismatch alone is CUGEO_GEOMETRY_CUDA_CRS_MISMATCH.
        Rows crs;
        crs.values = {hex(point(1, 2, false, 4326), false), hex(point(1, 2, false, 3857), false)};
        crs.valid = {true, true};
        const auto mismatch = harness.decode(crs, true, CUGEO_GEOMETRY_CUDA_POINT, false);
        expect(mismatch.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
                   mismatch.message.rfind("invalid WKB row 1: EWKB SRID differs", 0) == 0,
               "SRID mismatch: " + mismatch.message);
        // A family outside the kind is a capability gap, as for binary WKB.
        Rows family;
        family.values = {hex(line({{0, 0}, {1, 1}}), true)};
        family.valid = {true};
        expect(harness.decode(family, true, CUGEO_GEOMETRY_CUDA_POINT, false).status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "family not requested");
        // Offsets past the text: INVALID_OFFSETS on the offending row.
        {
            Rows one;
            one.values = {hex(point(1, 2), true)};
            one.valid = {true};
            Device device(one, false, harness.stream);
            const int32_t broken[] = {0, int32_t(device.bytes) + 2};
            cuda(cudaMemcpyAsync(device.offsets, broken, 8, cudaMemcpyHostToDevice, harness.stream));
            cugeo_geometry_cuda_cuda_wkb_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
            input.kind = CUGEO_GEOMETRY_CUDA_POINT;
            input.flags = CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX;
            input.rows = 1;
            input.payload = device.payload;
            input.payload_bytes = device.bytes;
            input.offsets = static_cast<const int32_t*>(device.offsets);
            input.offsets_bytes = 8;
            input.identity.hi = input.identity.assurance_hi = 1;
            input.identity.lo = input.identity.assurance_lo = 2;
            input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
            input.cuda_context = harness.cuda_context;
            input.device_ordinal = harness.ordinal;
            input.producer_stream = harness.stream;
            input.row_status = device.status;
            input.row_status_bytes = 1;
            cugeo_geometry_cuda_geometry* geometry = nullptr;
            cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            expect(cugeo_geometry_cuda_geometry_decode_wkb_device(harness.context, &input, &geometry, nullptr, &d) ==
                           CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                       !geometry && std::string(d.message).rfind("invalid WKB row 0: invalid offset", 0) == 0,
                   std::string("text offsets past the buffer: ") + d.message);
        }
        // Empty column.
        Rows none;
        expect(harness.decode(none, true, CUGEO_GEOMETRY_CUDA_ANY, true).status == CUGEO_GEOMETRY_CUDA_SUCCESS, "empty hex column");
        std::cout << "hex WKB decode: " << count << " points and malformed cases match\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "hex WKB decode test failed: " << error.what() << '\n';
        return 1;
    }
}
