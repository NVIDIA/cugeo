// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "wkb_hex.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

namespace {

constexpr unsigned warp = 32;
constexpr unsigned block = 256;
constexpr unsigned warps_per_block = block / warp;

__device__ __forceinline__ bool valid(const uint8_t* bitmap, uint64_t bit) {
    return !bitmap || ((bitmap[bit >> 3] >> (bit & 7)) & 1u);
}
__device__ __forceinline__ int nibble(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    const uint8_t lower = c | 0x20;
    if (lower >= 'a' && lower <= 'f') return lower - 'a' + 10;
    return -1;
}
inline unsigned blocks(uint64_t items, unsigned per_block, uint64_t cap = 65535) {
    const uint64_t b = (items + per_block - 1) / per_block;
    return static_cast<unsigned>(b > cap ? cap : b ? b : 1);
}

// One warp per row: lanes test the row's bytes in strides of 32 and vote.
// Lane 0 writes the status and the decoded length (the scan input).
template <class Offset>
__global__ void __launch_bounds__(block) plan_rows(const uint8_t* chars, uint64_t chars_bytes, const Offset* offsets,
                                                   const uint8_t* validity, uint64_t validity_bit_offset,
                                                   uint64_t rows, uint8_t* hex_status, int64_t* lengths) {
    const unsigned lane = threadIdx.x % warp;
    const uint64_t first = uint64_t(blockIdx.x) * warps_per_block + threadIdx.x / warp;
    const uint64_t stride = uint64_t(gridDim.x) * warps_per_block;
    for (uint64_t row = first; row < rows; row += stride) {
        uint8_t status = 0;
        int64_t length = 0;
        if (valid(validity, validity_bit_offset + row)) {
            const int64_t begin = int64_t(offsets[row]), end = int64_t(offsets[row + 1]);
            if (begin < 0 || end < begin || uint64_t(end) > chars_bytes) {
                status = CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS;
            } else if ((end - begin) & 1) {
                status = CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX;
            } else {
                bool bad = false;
                for (int64_t p = begin + lane; p < end; p += warp) bad |= nibble(chars[p]) < 0;
                if (__any_sync(0xffffffffu, bad)) status = CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX;
                else length = (end - begin) / 2;
            }
        }
        if (lane == 0) {
            hex_status[row] = status;
            lengths[row] = length;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) lengths[rows] = 0;
}

template <class Offset>
__global__ void __launch_bounds__(block) decode_rows(const uint8_t* chars, const Offset* offsets, uint64_t rows,
                                                     const uint8_t* hex_status, const int64_t* decoded_offsets,
                                                     uint8_t* payload) {
    const unsigned lane = threadIdx.x % warp;
    const uint64_t first = uint64_t(blockIdx.x) * warps_per_block + threadIdx.x / warp;
    const uint64_t stride = uint64_t(gridDim.x) * warps_per_block;
    for (uint64_t row = first; row < rows; row += stride) {
        const int64_t out = decoded_offsets[row], bytes = decoded_offsets[row + 1] - out;
        if (hex_status[row] || bytes <= 0) continue;
        const int64_t begin = int64_t(offsets[row]);
        for (int64_t i = lane; i < bytes; i += warp)
            payload[out + i] = uint8_t((nibble(chars[begin + 2 * i]) << 4) | nibble(chars[begin + 2 * i + 1]));
    }
}

__global__ void __launch_bounds__(block) apply_rows(const uint8_t* hex_status, uint64_t rows, uint8_t* row_status,
                                                    int32_t* row_srid) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const uint8_t status = hex_status[row];
        if (!status) continue;
        row_status[row] = status;
        if (row_srid) row_srid[row] = 0;
    }
}

template <class Offset> const Offset* typed(const void* offsets) { return static_cast<const Offset*>(offsets); }

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_wkb_hex_scan_scratch(uint64_t rows, uint64_t* bytes, void* stream) {
    if (!bytes || rows >= (uint64_t(1) << 62)) return cudaErrorInvalidValue;
    size_t value = 0;
    const auto status = cub::DeviceScan::ExclusiveSum(nullptr, value, static_cast<int64_t*>(nullptr),
                                                      static_cast<int64_t*>(nullptr), int64_t(rows + 1),
                                                      static_cast<cudaStream_t>(stream));
    *bytes = value;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_hex_plan(const uint8_t* chars, uint64_t chars_bytes, const void* offsets,
                                      uint32_t offset_width, const uint8_t* validity, uint64_t validity_bit_offset,
                                      uint64_t rows, uint8_t* hex_status, int64_t* decoded_offsets, void* scratch,
                                      uint64_t scratch_bytes, void* stream, uint64_t* launches,
                                      uint64_t* primitive_calls) {
    if ((offset_width != 4 && offset_width != 8) || !decoded_offsets || (rows && !hex_status))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    // Always launched (a grid of one for an empty column): it writes the endpoint.
    const unsigned grid = blocks(rows, warps_per_block);
    if (offset_width == 8)
        plan_rows<int64_t><<<grid, block, 0, s>>>(chars, chars_bytes, typed<int64_t>(offsets), validity,
                                                  validity_bit_offset, rows, hex_status, decoded_offsets);
    else
        plan_rows<int32_t><<<grid, block, 0, s>>>(chars, chars_bytes, typed<int32_t>(offsets), validity,
                                                  validity_bit_offset, rows, hex_status, decoded_offsets);
    if (launches) ++*launches;
    if (const auto e = cudaGetLastError()) return e;
    size_t temp = scratch_bytes;
    const auto e = cub::DeviceScan::ExclusiveSum(scratch, temp, decoded_offsets, decoded_offsets, int64_t(rows + 1), s);
    if (e == cudaSuccess && primitive_calls) ++*primitive_calls;
    return e;
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_hex_decode(const uint8_t* chars, const void* offsets, uint32_t offset_width,
                                        uint64_t rows, const uint8_t* hex_status, const int64_t* decoded_offsets,
                                        uint8_t* payload, void* stream, uint64_t* launches) {
    if (offset_width != 4 && offset_width != 8) return cudaErrorInvalidValue;
    if (!rows) return 0;
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned grid = blocks(rows, warps_per_block);
    if (offset_width == 8)
        decode_rows<int64_t><<<grid, block, 0, s>>>(chars, typed<int64_t>(offsets), rows, hex_status,
                                                    decoded_offsets, payload);
    else
        decode_rows<int32_t><<<grid, block, 0, s>>>(chars, typed<int32_t>(offsets), rows, hex_status,
                                                    decoded_offsets, payload);
    if (launches) ++*launches;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_hex_apply(const uint8_t* hex_status, uint64_t rows, uint8_t* row_status,
                                       int32_t* row_srid, void* stream, uint64_t* launches) {
    if (!rows) return 0;
    if (!hex_status || !row_status) return cudaErrorInvalidValue;
    apply_rows<<<blocks(rows, block), block, 0, static_cast<cudaStream_t>(stream)>>>(hex_status, rows, row_status,
                                                                                    row_srid);
    if (launches) ++*launches;
    return cudaGetLastError();
}
