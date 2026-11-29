// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "intersects_operand.h"

#include "../fragments/kernel_residency.cuh"
#include "../io/wkb_walk.cuh"

#include <cuda_runtime.h>

namespace {

__device__ void put32(uint8_t* out, uint32_t value, uint8_t order) {
    for (unsigned i = 0; i < 4; ++i) out[order ? i : 3 - i] = uint8_t(value >> (8 * i));
}
__device__ void put_header(uint8_t* out, uint8_t order, uint32_t family, unsigned dimension) {
    out[0] = order;
    put32(out + 1, family + 1000u * dimension, order);
}
__device__ void copy(uint8_t* out, const uint8_t* in, uint64_t bytes) {
    for (uint64_t i = 0; i < bytes; ++i) out[i] = in[i];
}

// The walk of a root that is imaged: counts, and with `out` set writes, the
// Polygon member of each nonempty leaf after the root's 9 header bytes.
// `unrepresentable` is set when a ring's vertex count or the member count
// exceeds the UInt32 count fields of WKB; `point_body` is the offset of the last
// nonempty Point leaf's coordinates and `point_order` its byte order.
struct ImagePolicy : PrivatePolicy {
    const uint8_t* base = nullptr;
    uint8_t* out = nullptr;
    unsigned leaf_dimension = 0;
    uint64_t leaf_stride = 0, bytes = 0, members = 0, point_body = 0;
    uint8_t point_order = 0;
    bool unrepresentable = false;
    __device__ void component(uint64_t header, uint64_t end, uint32_t family, bool nonempty) {
        if (!nonempty) return;
        const uint8_t order = base[header];
        const uint64_t body = header + 5 + wkb_type(u32(base + header + 1, order)).srid_bytes;
        if (family == 1) {
            point_body = body;
            point_order = order;
        }
        uint64_t size = 0;
        if (family == 3) {
            size = 5 + (end - body);
            if (out) {
                put_header(out + bytes, order, 3, leaf_dimension);
                copy(out + bytes + 5, base + body, end - body);
            }
        } else {
            const uint64_t points = family == 2 ? u32(base + body, order) : 1;
            const uint64_t ring = family == 2 ? 2 * points : 4;
            const uint8_t* first = base + body + (family == 2 ? 4 : 0);
            const uint64_t stride = leaf_stride;
            if (ring > UINT32_MAX) unrepresentable = true;
            size = 13 + ring * stride;
            if (out) {
                uint8_t* at = out + bytes;
                put_header(at, order, 3, leaf_dimension);
                put32(at + 5, 1, order);
                put32(at + 9, uint32_t(ring), order);
                at += 13;
                if (family == 2) {
                    copy(at, first, points * stride);
                    at += points * stride;
                    for (uint64_t v = points; v-- > 0; at += stride)
                        copy(at, first + v * stride, stride);
                } else {
                    for (unsigned k = 0; k < 4; ++k) copy(at + k * stride, first, stride);
                }
            }
        }
        bytes += size;
        if (++members > UINT32_MAX) unrepresentable = true;
    }
};

struct Row {
    bool present = false, whole = false;
    uint64_t start = 0, end = 0;
    uint8_t order = 0;
    WkbType type{};
};

__device__ Row row_of(const cugeo_geometry_cuda_cpp_intersects_operand_request& r, uint64_t i) {
    Row row;
    const auto& in = r.input;
    if ((r.selected && !r.selected[i]) || in.states[i] == CUGEO_GEOMETRY_CUDA_NULL) return row;
    row.present = true;
    row.start = uint64_t(in.offsets[i]);
    row.end = uint64_t(in.ends ? in.ends[i] : in.offsets[i + 1]);
    row.order = in.payload[row.start];
    row.type = wkb_type(u32(in.payload + row.start + 1, row.order));
    row.whole = row.type.family <= 3 || row.type.family == 6;
    return row;
}

// Walks imaged root `row`, writing its members at `out` when set.
__device__ Walk<ImagePolicy> image(const cugeo_geometry_cuda_cpp_intersects_operand_request& r, const Row& row,
                                   uint8_t* out) {
    Walk<ImagePolicy> walk{};
    walk.exceptions = r.input.nan_points;
    walk.next = cugeo_geometry_cuda_cpp_wkb_claim_begin(r.input, row.start);
    walk.last = cugeo_geometry_cuda_cpp_wkb_claim_begin(r.input, row.end);
    walk.base = walk.payload = r.input.payload;
    walk.out = out;
    walk.cursor = row.start + 5 + row.type.srid_bytes;
    walk.end = row.end;
    walk.dimension = walk.leaf_dimension = row.type.dimension;
    walk.stride = walk.leaf_stride = uint64_t(ordinates(row.type.dimension)) * 8;
    const uint64_t vertices = walk.vertices;
    bool mixed = false;
    if (walk.body(row.type.family, row.order, row.start)) {
        if (row.type.family == 1)
            walk.component(row.start, walk.cursor, 1, walk.vertices != vertices);
        while ((walk.leaves || walk.pending) && walk.member(row.order, mixed)) {}
    }
    return walk;
}

// A MultiPoint root with one nonempty Point, which becomes that Point.
__device__ bool one_point(const Row& row, const Walk<ImagePolicy>& walk) {
    return row.type.family == 4 && walk.members == 1;
}

__global__ void plan_rows(cugeo_geometry_cuda_cpp_intersects_operand_request r, uint64_t* bytes,
                          cugeo_geometry_cuda_cpp_intersects_operand_facts* facts) {
    const auto lowest = [](uint64_t* row, uint64_t i) {
        atomicMin(reinterpret_cast<unsigned long long*>(row), i);
    };
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < r.input.rows;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const Row row = row_of(r, i);
        if (!row.present || row.whole) {
            bytes[i] = row.present ? row.end - row.start : 0;
            continue;
        }
        lowest(&facts->imaged_row, i);
        const auto walk = image(r, row, nullptr);
        bytes[i] = one_point(row, walk) ? 5 + walk.leaf_stride : 9 + walk.bytes;
        if (walk.unrepresentable) lowest(&facts->unrepresentable_row, i);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) bytes[r.input.rows] = 0;
}

__global__ void write_rows(cugeo_geometry_cuda_cpp_intersects_operand_request r, const uint64_t* offsets,
                           cugeo_geometry_cuda_cpp_wkb_view out, uint8_t* source_families) {
    auto* payload = const_cast<uint8_t*>(out.payload);
    auto* states = const_cast<uint8_t*>(out.states);
    auto* dimensions = const_cast<uint8_t*>(out.dimensions);
    auto* families = const_cast<uint8_t*>(out.families);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < r.input.rows;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const_cast<int64_t*>(out.offsets)[i] = int64_t(offsets[i]);
        const Row row = row_of(r, i);
        source_families[i] = !row.present ? 0 : r.source_families
                ? r.source_families[r.source_rows.slot(i)] : uint8_t(row.type.family);
        if (!row.present) {
            states[i] = CUGEO_GEOMETRY_CUDA_NULL;
            dimensions[i] = CUGEO_GEOMETRY_CUDA_XY;
            families[i] = 0;
            continue;
        }
        dimensions[i] = uint8_t(row.type.dimension);
        uint8_t* at = payload + offsets[i];
        if (row.whole) {
            copy(at, r.input.payload + row.start, row.end - row.start);
            states[i] = r.input.states[i];
            families[i] = uint8_t(row.type.family);
            continue;
        }
        if (const auto counted = image(r, row, nullptr); one_point(row, counted)) {
            put_header(at, counted.point_order, 1, row.type.dimension);
            copy(at + 5, r.input.payload + counted.point_body, counted.leaf_stride);
            states[i] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
            families[i] = 1;
            continue;
        }
        const auto walk = image(r, row, at + 9);
        put_header(at, 1, 6, row.type.dimension);
        put32(at + 5, uint32_t(walk.members), 1);
        states[i] = walk.members ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
        families[i] = 6;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
        const_cast<int64_t*>(out.offsets)[r.input.rows] = int64_t(offsets[r.input.rows]);
}

constexpr unsigned kBlock = 256;
template <auto Kernel, class... Args>
int launch_rows(uint64_t rows, void* stream, uint64_t* launches, Args... args) {
    constexpr decltype(Kernel) variants[] = {Kernel};
    static cugeo_geometry_cuda::fragments::KernelResidency<decltype(Kernel), 1> residency(variants, kBlock);
    typename decltype(residency)::Launch launch;
    if (const auto error = residency.launch(launch)) return error;
    launch.kernel<<<residency.grid(launch, rows), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        args...);
    if (launches) ++*launches;
    return cudaGetLastError();
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_intersects_operand_plan(cugeo_geometry_cuda_cpp_intersects_operand_request request,
                                                 uint64_t* bytes,
                                                 cugeo_geometry_cuda_cpp_intersects_operand_facts* facts,
                                                 void* stream, uint64_t* launches) {
    if (!bytes || !facts) return cudaErrorInvalidValue;
    if (const auto status =
            cudaMemsetAsync(facts, 0xff, sizeof(*facts), static_cast<cudaStream_t>(stream)))
        return status;
    return launch_rows<plan_rows>(request.input.rows, stream, launches, request, bytes, facts);
}

extern "C" int cugeo_geometry_cuda_cpp_intersects_operand_write(cugeo_geometry_cuda_cpp_intersects_operand_request request,
                                                  const uint64_t* offsets,
                                                  cugeo_geometry_cuda_cpp_wkb_view output,
                                                  uint8_t* source_families, void* stream,
                                                  uint64_t* launches) {
    if (!offsets || (request.input.rows && !source_families)) return cudaErrorInvalidValue;
    return launch_rows<write_rows>(request.input.rows, stream, launches, request, offsets, output,
                                   source_families);
}
