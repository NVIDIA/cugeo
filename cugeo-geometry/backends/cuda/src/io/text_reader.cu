// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Format-independent entry points of the plan-then-emit text geometry
// readers (text_reader.h).
#include "text_reader.h"
#include "text/geometry_reader.cuh"

namespace {
using namespace cugeo_geometry_cuda::text::reader;
struct CountsSum {
    __host__ __device__ cugeo_geometry_cuda_cpp_text_counts operator()(const cugeo_geometry_cuda_cpp_text_counts& a,
                                                         const cugeo_geometry_cuda_cpp_text_counts& b) const {
        return {a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};
// See wkb_decode.cu: a 24-byte struct scan has at least one warp of items per
// tile, so INT_MAX tiles cover INT_MAX*32 items.
static_assert(CUGEO_GEOMETRY_CUDA_CPP_TEXT_SCAN_COUNT_LIMIT == uint64_t{INT_MAX} * 32, "struct-scan tile floor");
}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_text_scan_scratch(uint64_t count, uint64_t* bytes, void* stream) {
    if (!bytes || count > CUGEO_GEOMETRY_CUDA_CPP_TEXT_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    size_t value = 0;
    // int64_t(count) fixes CUB's offset type; the real launch uses the same.
    const auto status = cub::DeviceScan::ExclusiveScan(
        nullptr, value, static_cast<cugeo_geometry_cuda_cpp_text_counts*>(nullptr), static_cast<cugeo_geometry_cuda_cpp_text_counts*>(nullptr),
        CountsSum{}, cugeo_geometry_cuda_cpp_text_counts{0, 0, 0}, int64_t(count), static_cast<cudaStream_t>(stream));
    *bytes = value;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_text_exclusive_scan(cugeo_geometry_cuda_cpp_text_counts* values, uint64_t count, void* scratch,
                                             uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls) {
    if (count > CUGEO_GEOMETRY_CUDA_CPP_TEXT_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    size_t bytes = scratch_bytes;
    const auto status = cub::DeviceScan::ExclusiveScan(scratch, bytes, values, values, CountsSum{},
                                                       cugeo_geometry_cuda_cpp_text_counts{0, 0, 0}, int64_t(count),
                                                       static_cast<cudaStream_t>(stream));
    if (status == cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_text_emit_scratch(uint64_t vertices, uint64_t exact_slots, uint64_t* bytes, void* stream) {
    if (!bytes || exact_slots > vertices * 4) return cudaErrorInvalidValue;
    EmitScratch layout;
    if (const auto e = emit_scratch(vertices, exact_slots, layout, static_cast<cudaStream_t>(stream))) return e;
    *bytes = layout.bytes;
    return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_text_plan_scratch(uint64_t rows, uint64_t* bytes, void* stream) {
    if (!bytes || rows > UINT64_MAX / 16) return cudaErrorInvalidValue;
    ExactScratch layout;
    if (const auto e = exact_scratch<RowPending>(rows, rows, layout, static_cast<cudaStream_t>(stream))) return e;
    *bytes = layout.bytes;
    return 0;
}
