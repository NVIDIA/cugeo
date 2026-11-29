// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_make_line.h"
#include "segments/primitives.cuh"
#include "../io/geometry_wkb_row.cuh"
#include "../fragments/kernel_residency.cuh"

namespace cugeo_geometry_cuda::make_line {
namespace {
constexpr unsigned kBlock = 256;
__device__ uint64_t index(const uint64_t* map, uint64_t row) { return map ? map[row] : row; }
__device__ bool present(Input in, uint64_t a, uint64_t b) {
    return a != UINT64_MAX && b != UINT64_MAX &&
        in.left.states[a] != CUGEO_GEOMETRY_CUDA_NULL && in.right.states[b] != CUGEO_GEOMETRY_CUDA_NULL;
}
__device__ bool point(cugeo_geometry_cuda_cpp_export_geometry g, uint64_t row) {
    return g.dimensions[row] == CUGEO_GEOMETRY_CUDA_XY && (g.kind == CUGEO_GEOMETRY_CUDA_POINT || g.families[row] == 1);
}
__global__ void __launch_bounds__(kBlock) counts(Input in, uint64_t* offsets, uint64_t* control) {
    for (auto i = segments::thread_index(); i <= in.count; i += segments::thread_count()) {
        offsets[i] = 0;
        if (i == in.count) continue;
        const auto a = index(in.left_rows, i), b = index(in.right_rows, i);
        if ((a != UINT64_MAX && a >= in.left.rows) || (b != UINT64_MAX && b >= in.right.rows)) {
            atomicMin(reinterpret_cast<unsigned long long*>(control), i);
            continue;
        }
        if (!present(in, a, b)) continue;
        if (!point(in.left, a) || !point(in.right, b)) {
            atomicMin(reinterpret_cast<unsigned long long*>(control + 1), i);
            continue;
        }
        atomicAdd(reinterpret_cast<unsigned long long*>(control + 2), 1ull);
        offsets[i] = 9 + 16 * (uint64_t(in.left.states[a] == CUGEO_GEOMETRY_CUDA_NONEMPTY) +
                                uint64_t(in.right.states[b] == CUGEO_GEOMETRY_CUDA_NONEMPTY));
    }
}
__device__ uint64_t ordinate(cugeo_geometry_cuda_cpp_export_geometry g, uint64_t row, unsigned axis) {
    if (g.kind == CUGEO_GEOMETRY_CUDA_WKB)
        return cugeo_geometry_cuda_export_wkb::record_ordinate(g.wkb.payload + g.wkb.offsets[row], axis);
    auto vertex = row;
    if (g.kind != CUGEO_GEOMETRY_CUDA_POINT)
        vertex = g.ring_coordinates[g.part_rings[g.row_parts[row]]];
    return reinterpret_cast<const uint64_t*>(g.coordinates)[4 * vertex + axis];
}
__device__ void word(uint8_t* p, uint64_t bits, unsigned n) {
    for (unsigned j = 0; j < n; ++j) p[j] = uint8_t(bits >> (8 * j));
}
// Fuses topology assembly, bit-preserving coordinate copies and row metadata.
__global__ void __launch_bounds__(kBlock) records(Input in, cugeo_geometry_cuda_cpp_wkb_view out) {
    for (auto i = segments::thread_index(); i < in.count; i += segments::thread_count()) {
        const auto a = index(in.left_rows, i), b = index(in.right_rows, i);
        const bool p = present(in, a, b);
        const auto n = p ? (out.offsets[i + 1] - out.offsets[i] - 9) / 16 : 0;
        const_cast<uint8_t*>(out.states)[i] = !p ? CUGEO_GEOMETRY_CUDA_NULL : n ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
        const_cast<uint8_t*>(out.dimensions)[i] = CUGEO_GEOMETRY_CUDA_XY;
        const_cast<uint8_t*>(out.families)[i] = p ? 2 : 0;
        if (!p) continue;
        auto* record = const_cast<uint8_t*>(out.payload) + out.offsets[i];
        record[0] = 1; word(record + 1, 2, 4); word(record + 5, n, 4);
        auto* xy = record + 9;
        if (in.left.states[a] == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            word(xy, ordinate(in.left, a, 0), 8); word(xy + 8, ordinate(in.left, a, 1), 8);
            xy += 16;
        }
        if (in.right.states[b] == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            word(xy, ordinate(in.right, b, 0), 8); word(xy + 8, ordinate(in.right, b, 1), 8);
        }
    }
}
}
int plan(Input in, uint64_t* offsets, uint64_t* control, segments::Workspace& ws) {
    auto e = cudaMemsetAsync(control, 255, 16, ws.stream);
    if (e != cudaSuccess) return int(e);
    e = cudaMemsetAsync(control + 2, 0, 8, ws.stream);
    if (e != cudaSuccess) return int(e);
    constexpr decltype(&counts) variants[] = {counts};
    static fragments::KernelResidency<decltype(&counts), 1> residency(variants, kBlock);
    decltype(residency)::Launch launch;
    if (const auto error = residency.launch(launch)) return error;
    launch.kernel<<<residency.grid(launch, in.count + 1), kBlock, 0, ws.stream>>>(in, offsets, control);
    if ((e = cudaGetLastError()) != cudaSuccess) return int(e);
    ++ws.launches;
    return segments::exclusive_sum(offsets, in.count + 1, ws);
}
int write(Input in, cugeo_geometry_cuda_cpp_wkb_view out, segments::Workspace& ws) {
    constexpr decltype(&records) variants[] = {records};
    static fragments::KernelResidency<decltype(&records), 1> residency(variants, kBlock);
    decltype(residency)::Launch launch;
    if (const auto error = residency.launch(launch)) return error;
    launch.kernel<<<residency.grid(launch, in.count), kBlock, 0, ws.stream>>>(in, out);
    ++ws.launches;
    return int(cudaGetLastError());
}
}
