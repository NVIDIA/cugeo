// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Private hex-WKB bridge (src/io/wkb_hex.cu) against a host reference:
// statuses, decoded offsets and decoded bytes for random rows of every
// length (warp striding past 32 digits), mixed-case digits, odd lengths,
// non-hex bytes at random positions, NULL rows, present rows whose offsets
// leave the buffer, int32/int64 offsets and a sliced validity bitmap.
// Argument: row count (default 50000).
#include "../../src/io/wkb_hex.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void cuda(int status) { cuda(static_cast<cudaError_t>(status)); }
void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}

struct Row {
    std::vector<uint8_t> bytes;  // decoded reference (valid rows)
    std::string text;
    bool present = true;
    uint8_t status = 0;
    bool out_of_range = false;
};

void run(uint64_t count, bool wide, uint64_t bit_offset, std::mt19937_64& random) {
    static const char digits_lower[] = "0123456789abcdef", digits_upper[] = "0123456789ABCDEF";
    std::uniform_int_distribution<int> length(0, 300), byte(0, 255), kind(0, 19);
    std::vector<Row> rows(count);
    for (uint64_t index = 0; index < count; ++index) {
        auto& row = rows[index];
        const int n = length(random);
        for (int i = 0; i < n; ++i) {
            const uint8_t b = uint8_t(byte(random));
            row.bytes.push_back(b);
            const char* digits = (random() & 1) ? digits_upper : digits_lower;
            row.text += digits[b >> 4];
            row.text += digits[b & 15];
        }
        const int choice = kind(random);
        if (choice == 0) {
            row.present = false;
            row.text = "zz not hex, but NULL";
        } else if (choice == 1) {
            row.text += "a";  // odd length
            row.status = CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX;
        } else if (choice == 2 && !row.text.empty()) {
            const char bad[] = {'g', 'G', ' ', '\n', 'x', '-', '\0', char(0xc3)};
            row.text[size_t(random() % row.text.size())] = bad[random() % sizeof(bad)];
            row.status = CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX;
        } else if (choice == 3 && index + 1 == count) {
            // Only a last row can end past the buffer with valid Arrow offsets.
            row.out_of_range = true;
            row.status = CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS;
        }
        if (row.status || !row.present) row.bytes.clear();
    }
    std::string chars = "@@@";  // sliced
    std::vector<int64_t> offsets(count + 1);
    for (uint64_t i = 0; i < count; ++i) {
        offsets[i] = int64_t(chars.size());
        chars += rows[i].text;
    }
    offsets[count] = int64_t(chars.size());
    if (count && rows[count - 1].out_of_range) offsets[count] += 17;
    std::vector<uint8_t> validity((bit_offset + count + 7) / 8 + 1, 0);
    for (uint64_t i = 0; i < count; ++i)
        if (rows[i].present) validity[(bit_offset + i) / 8] |= uint8_t(1u << ((bit_offset + i) % 8));

    uint8_t *d_chars, *d_validity, *d_status, *d_payload;
    void* d_offsets;
    int64_t* d_decoded;
    cuda(cudaMalloc(&d_chars, chars.size()));
    cuda(cudaMemcpy(d_chars, chars.data(), chars.size(), cudaMemcpyHostToDevice));
    if (wide) {
        cuda(cudaMalloc(&d_offsets, (count + 1) * 8));
        cuda(cudaMemcpy(d_offsets, offsets.data(), (count + 1) * 8, cudaMemcpyHostToDevice));
    } else {
        std::vector<int32_t> narrow(offsets.begin(), offsets.end());
        cuda(cudaMalloc(&d_offsets, (count + 1) * 4));
        cuda(cudaMemcpy(d_offsets, narrow.data(), (count + 1) * 4, cudaMemcpyHostToDevice));
    }
    cuda(cudaMalloc(&d_validity, validity.size()));
    cuda(cudaMemcpy(d_validity, validity.data(), validity.size(), cudaMemcpyHostToDevice));
    cuda(cudaMalloc(&d_status, count ? count : 1));
    cuda(cudaMalloc(&d_decoded, (count + 1) * 8));
    uint64_t scan_bytes = 0;
    cuda(cugeo_geometry_cuda_cpp_wkb_hex_scan_scratch(count, &scan_bytes, nullptr));
    void* scratch;
    cuda(cudaMalloc(&scratch, scan_bytes ? scan_bytes : 1));
    cudaStream_t stream;
    cuda(cudaStreamCreate(&stream));
    cuda(cugeo_geometry_cuda_cpp_wkb_hex_plan(d_chars, chars.size(), d_offsets, wide ? 8 : 4, d_validity, bit_offset, count,
                                d_status, d_decoded, scratch, scan_bytes, stream, nullptr, nullptr));
    std::vector<int64_t> decoded(count + 1);
    cuda(cudaMemcpyAsync(decoded.data(), d_decoded, (count + 1) * 8, cudaMemcpyDeviceToHost, stream));
    cuda(cudaStreamSynchronize(stream));
    cuda(cudaMalloc(&d_payload, decoded[count] ? decoded[count] : 1));
    cuda(cugeo_geometry_cuda_cpp_wkb_hex_decode(d_chars, d_offsets, wide ? 8 : 4, count, d_status, d_decoded, d_payload, stream,
                                  nullptr));
    std::vector<uint8_t> status(count);
    std::vector<uint8_t> payload(static_cast<size_t>(decoded[count]));
    cuda(cudaMemcpyAsync(status.data(), d_status, count, cudaMemcpyDeviceToHost, stream));
    cuda(cudaMemcpyAsync(payload.data(), d_payload, payload.size(), cudaMemcpyDeviceToHost, stream));
    cuda(cudaStreamSynchronize(stream));
    int64_t expected_offset = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const auto& row = rows[i];
        const uint8_t expected_status = row.present ? row.status : 0;
        expect(status[i] == expected_status, "row " + std::to_string(i) + " status " + std::to_string(status[i]) +
                                                 " expected " + std::to_string(expected_status));
        expect(decoded[i] == expected_offset, "row " + std::to_string(i) + " decoded offset");
        for (size_t b = 0; b < row.bytes.size(); ++b)
            expect(payload[size_t(expected_offset) + b] == row.bytes[b], "row " + std::to_string(i) + " byte");
        expected_offset += int64_t(row.bytes.size());
    }
    expect(decoded[count] == expected_offset, "decoded total");
    // The status merge after a structural scan.
    std::vector<uint8_t> row_status(count, CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
    std::vector<int32_t> srid(count, 4326);
    uint8_t* d_row_status;
    int32_t* d_srid;
    cuda(cudaMalloc(&d_row_status, count ? count : 1));
    cuda(cudaMalloc(&d_srid, (count ? count : 1) * 4));
    cuda(cudaMemcpy(d_row_status, row_status.data(), count, cudaMemcpyHostToDevice));
    cuda(cudaMemcpy(d_srid, srid.data(), count * 4, cudaMemcpyHostToDevice));
    cuda(cugeo_geometry_cuda_cpp_wkb_hex_apply(d_status, count, d_row_status, d_srid, stream, nullptr));
    cuda(cudaMemcpyAsync(row_status.data(), d_row_status, count, cudaMemcpyDeviceToHost, stream));
    cuda(cudaMemcpyAsync(srid.data(), d_srid, count * 4, cudaMemcpyDeviceToHost, stream));
    cuda(cudaStreamSynchronize(stream));
    for (uint64_t i = 0; i < count; ++i) {
        expect(row_status[i] == (status[i] ? status[i] : CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED), "merged status");
        expect(srid[i] == (status[i] ? 0 : 4326), "merged SRID");
    }
    cudaFree(d_row_status);
    cudaFree(d_srid);
    cudaFree(d_chars);
    cudaFree(d_offsets);
    cudaFree(d_validity);
    cudaFree(d_status);
    cudaFree(d_decoded);
    cudaFree(d_payload);
    cudaFree(scratch);
    cudaStreamDestroy(stream);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const uint64_t count = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 50000;
        std::mt19937_64 random(0x4e5bu);
        run(count, false, 0, random);
        run(count, true, 3, random);
        run(1, false, 0, random);
        run(0, true, 0, random);
        std::cout << "hex WKB bridge: " << count << " rows match the host reference\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "hex WKB bridge test failed: " << error.what() << '\n';
        return 1;
    }
}
