// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "decimal_column.h"
#include "text/decimal.cuh"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cuda_runtime.h>
#include <atomic>

namespace {
using namespace cugeo_geometry_cuda::text;

// A row the fast paths declined carries this internal status until the
// exact pass settles it; it never survives a parse.
constexpr uint8_t pending_exact = 0xff;

__device__ __forceinline__ bool valid(const uint8_t* bitmap, uint64_t bit) {
    return !bitmap || ((bitmap[bit >> 3] >> (bit & 7)) & 1u);
}
// PostgreSQL's float8 input trims isspace() on both sides.
__device__ __forceinline__ bool trim_space(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}
__device__ __forceinline__ void fail(uint64_t* slot, uint64_t row, unsigned code) {
    atomicMax(reinterpret_cast<unsigned long long*>(slot), static_cast<unsigned long long>(~((row << 8) | code)));
}
__device__ __forceinline__ void reject(cugeo_geometry_cuda_cpp_decimal_status* status, uint64_t row, unsigned code) {
    fail(code == CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_BAD_OFFSETS ? &status->offset_error : &status->row_error, row, code);
    atomicAdd(reinterpret_cast<unsigned long long*>(&status->rejected_rows), 1ull);
}
struct Span {
    uint64_t begin, end;
};
template <class Offset>
__device__ __forceinline__ Span trimmed(const uint8_t* chars, const Offset* offsets, uint64_t row) {
    uint64_t begin = uint64_t(offsets[row]), end = uint64_t(offsets[row + 1]);
    while (begin < end && trim_space(chars[begin])) ++begin;
    while (end > begin && trim_space(chars[end - 1])) --end;
    return {begin, end};
}

template <class Offset>
__global__ void __launch_bounds__(256) parse_rows(const uint8_t* chars, uint64_t chars_bytes, const Offset* offsets,
                                                  const uint8_t* validity, uint64_t validity_bit_offset,
                                                  uint64_t rows, double* values, uint8_t* row_status,
                                                  cugeo_geometry_cuda_cpp_decimal_status* status) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        double value = 0.0;
        uint8_t state = CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NULL;
        if (valid(validity, validity_bit_offset + row)) {
            const int64_t begin = int64_t(offsets[row]), end = int64_t(offsets[row + 1]);
            if (begin < 0 || end < begin || uint64_t(end) > chars_bytes) {
                state = CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_BAD_OFFSETS;
            } else {
                const Span span = trimmed(chars, offsets, row);
                const DecimalToken token = scan_decimal(chars, span.begin, span.end);
                if (span.begin == span.end || !token.valid || token.end != span.end)
                    state = CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER;
                else if (decimal_overflows(chars, span.begin, token))
                    state = CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NONFINITE;
                else if (parse_fast(chars, span.begin, token.end, value))
                    state = CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_VALID;
                else
                    state = pending_exact;
            }
            if (state >= CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_FIRST_FAILURE && state != pending_exact) reject(status, row, state);
        }
        row_status[row] = state;
        if (values) values[row] = state == CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_VALID ? value : 0.0;
    }
}

// The exact pass over the compacted pending rows, one row per thread, each
// with its own shared-memory workspace (so the kernel needs no stack). The
// row count is read on the device.
constexpr unsigned resolve_block = 32;
constexpr uint64_t exact_grid_cap = 4096;
template <class Offset>
__global__ void __launch_bounds__(resolve_block) resolve_rows(const uint8_t* chars, const Offset* offsets,
                                                              const uint64_t* list, const uint64_t* listed,
                                                              double* values, uint8_t* row_status,
                                                              cugeo_geometry_cuda_cpp_decimal_status* status) {
    __shared__ ExactWorkspace workspace[resolve_block];
    const uint64_t n = *listed;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t row = list[i];
        const Span span = trimmed(chars, offsets, row);
        const DecimalToken token = scan_decimal(chars, span.begin, span.end);
        double value = 0.0;
        if (parse_exact(chars, span.begin, token.end, token, workspace[threadIdx.x], value)) {
            row_status[row] = CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_VALID;
            if (values) values[row] = value;
        } else {
            row_status[row] = CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER;
            reject(status, row, CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER);
        }
    }
}

inline unsigned blocks(uint64_t n, unsigned block = 256, uint64_t cap = 65535) {
    const uint64_t b = (n + block - 1) / block;
    return static_cast<unsigned>(b > cap ? cap : b ? b : 1);
}
template <class Offset> const Offset* typed(const void* offsets) { return static_cast<const Offset*>(offsets); }

struct RowPending {
    const uint8_t* row_status;
    __host__ __device__ bool operator()(uint64_t row) const { return row_status[row] == pending_exact; }
};
cudaError_t select_pending(void* scratch, size_t& bytes, const uint8_t* row_status, uint64_t rows, uint64_t* out,
                           uint64_t* selected, cudaStream_t s) {
    const auto flags = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), RowPending{row_status});
    return cub::DeviceSelect::Flagged(scratch, bytes, thrust::counting_iterator<uint64_t>(0), flags, out, selected,
                                      int64_t(rows), s);
}
constexpr uint64_t align256(uint64_t n) { return (n + 255) & ~uint64_t(255); }
// Scratch: [selected count | list rows*8 | CUB temp], each 256-byte aligned.
struct Scratch {
    uint64_t list_offset, temp_offset, temp_bytes, bytes;
};
cudaError_t scratch_layout(uint64_t rows, Scratch& out, cudaStream_t s) {
    size_t temp = 0;
    if (const auto e = select_pending(nullptr, temp, nullptr, rows, nullptr, nullptr, s)) return e;
    out.list_offset = 256;
    out.temp_offset = out.list_offset + align256(rows * 8);
    out.temp_bytes = temp;
    out.bytes = out.temp_offset + align256(temp);
    return cudaSuccess;
}

template <class Offset>
int parse(const uint8_t* chars, uint64_t chars_bytes, const void* offsets, const uint8_t* validity,
          uint64_t validity_bit_offset, uint64_t rows, double* values, uint8_t* row_status,
          cugeo_geometry_cuda_cpp_decimal_status* status, uint8_t* scratch, uint64_t scratch_bytes, cudaStream_t s,
          uint64_t* launches, uint64_t* primitive_calls) {
    if (!rows) return 0;
    parse_rows<Offset><<<blocks(rows), 256, 0, s>>>(chars, chars_bytes, typed<Offset>(offsets), validity,
                                                    validity_bit_offset, rows, values, row_status, status);
    if (launches) ++*launches;
    if (const auto e = cudaGetLastError()) return e;
    Scratch layout;
    if (const auto e = scratch_layout(rows, layout, s)) return e;
    if (!scratch || scratch_bytes < layout.bytes) return cudaErrorInvalidValue;
    auto* listed = reinterpret_cast<uint64_t*>(scratch);
    auto* list = reinterpret_cast<uint64_t*>(scratch + layout.list_offset);
    size_t temp = layout.temp_bytes;
    if (const auto e = select_pending(scratch + layout.temp_offset, temp, row_status, rows, list, listed, s)) return e;
    if (primitive_calls) ++*primitive_calls;
    resolve_rows<Offset><<<blocks(rows, resolve_block, exact_grid_cap), resolve_block, 0, s>>>(
        chars, typed<Offset>(offsets), list, listed, values, row_status, status);
    if (launches) ++*launches;
    return cudaGetLastError();
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_decimal_ready() {
    static std::atomic<int> ready[128];
    int device = 0;
    if (const auto e = cudaGetDevice(&device)) return e;
    const bool cacheable = device >= 0 && device < 128;
    if (cacheable && ready[device].load(std::memory_order_acquire)) return 0;
    const void* kernels[] = {
        reinterpret_cast<const void*>(parse_rows<int32_t>), reinterpret_cast<const void*>(parse_rows<int64_t>),
        reinterpret_cast<const void*>(resolve_rows<int32_t>), reinterpret_cast<const void*>(resolve_rows<int64_t>)};
    for (const void* kernel : kernels) {
        cudaFuncAttributes attributes{};
        if (const auto e = cudaFuncGetAttributes(&attributes, kernel)) return e;
        if (attributes.localSizeBytes) return cudaErrorInvalidConfiguration;
    }
    if (cacheable) ready[device].store(1, std::memory_order_release);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_decimal_scratch(uint64_t rows, uint64_t* bytes, void* stream) {
    if (!bytes || rows > UINT64_MAX / 16) return cudaErrorInvalidValue;
    Scratch layout;
    if (const auto e = scratch_layout(rows, layout, static_cast<cudaStream_t>(stream))) return e;
    *bytes = layout.bytes;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_decimal_parse(const uint8_t* chars, uint64_t chars_bytes, const void* offsets,
                                       uint32_t offset_width, const uint8_t* validity, uint64_t validity_bit_offset,
                                       uint64_t rows, double* values, uint8_t* row_status,
                                       cugeo_geometry_cuda_cpp_decimal_status* status, void* scratch, uint64_t scratch_bytes,
                                       void* stream, uint64_t* launches, uint64_t* primitive_calls) {
    if ((offset_width != 4 && offset_width != 8) || !status || (rows && (!row_status || !offsets)))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    auto* bytes = static_cast<uint8_t*>(scratch);
    return offset_width == 8
               ? parse<int64_t>(chars, chars_bytes, offsets, validity, validity_bit_offset, rows, values, row_status,
                                status, bytes, scratch_bytes, s, launches, primitive_calls)
               : parse<int32_t>(chars, chars_bytes, offsets, validity, validity_bit_offset, rows, values, row_status,
                                status, bytes, scratch_bytes, s, launches, primitive_calls);
}
