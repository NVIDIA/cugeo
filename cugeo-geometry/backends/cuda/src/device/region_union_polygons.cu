// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_union_internal.cuh"
#include "region_union_noder.cuh"

#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_for.cuh>
#include <cub/device/device_radix_sort.cuh>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

struct DecimalRingPoints {
    const Ring* rings;
    uint64_t count;
    const uint64_t* offsets;
    const double* scales;
    Point* points;
    __device__ void operator()(uint64_t i) const {
        const auto ring = segments::last_at_most(offsets, count, i);
        points[i] = CoordinateFrame{nullptr, scales}.world(points[i], rings[ring].row);
    }
};

__global__ void row_shells_kernel(const Ring* rings, const uint64_t* shells,
                                  const uint64_t* shell_count, uint64_t rows,
                                  uint64_t* row_shells) {
    const uint64_t count = *shell_count;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        row_shells[row] = segments::first_at_least(
            0, count, row, [&](uint64_t i) { return rings[shells[i]].row; });
    }
}

// label_shells[label] = the shells of each maximal ring; label_shell[label]
// = one of them (the shell when there is exactly one).
__global__ void label_rings_kernel(const Ring* rings, uint64_t count, uint32_t* label_shells,
                                   uint64_t* label_shell) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < count;
         r += uint64_t(gridDim.x) * blockDim.x) {
        const Ring& ring = rings[r];
        if (ring.hole) continue;
        if (atomicAdd(label_shells + ring.max_label, 1u) == 0) label_shell[ring.max_label] = r;
    }
}

// key[r] = 4 * r for a shell and 4 * its maximal ring's shell + 1 for a hole
// placed by its maximal ring; a free hole's key is 4 * r + free_key until
// place_free_holes places it. A maximal ring with several shells fails its
// row.
__global__ void keys_kernel(const Ring* rings, uint64_t count, const uint32_t* label_shells,
                            const uint64_t* label_shell, uint64_t free_key, uint64_t* key,
                            Failures failure) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < count;
         r += uint64_t(gridDim.x) * blockDim.x) {
        const Ring& ring = rings[r];
        const uint32_t shells = label_shells[ring.max_label];
        if (!ring.hole) {
            if (shells > 1) fail(failure, ring.row, kSeveralShells);
            key[r] = 4 * r + kShellKey;
        } else {
            key[r] = shells > 0 ? 4 * label_shell[ring.max_label] + kOwnHoleKey
                                : 4 * r + free_key;
        }
    }
}

struct Iota {
    uint64_t* values;
    __device__ void operator()(int64_t i) const { values[i] = uint64_t(i); }
};

__global__ void ring_sizes_kernel(const Ring* rings, const uint64_t* order, uint64_t count,
                                  uint64_t* sizes) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i <= count;
         i += uint64_t(gridDim.x) * blockDim.x)
        sizes[i] = i == count ? 0 : rings[order[i]].count;
}

__global__ void part_of_ring_kernel(const uint64_t* shells, uint64_t count,
                                    uint64_t* part_of_ring) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < count;
         p += uint64_t(gridDim.x) * blockDim.x)
        part_of_ring[shells[p]] = p;
}

__device__ bool multi_family(const uint64_t* row_shells, const uint32_t* row_lines,
                             uint64_t row) {
    const uint64_t parts = row_shells[row + 1] - row_shells[row];
    const uint32_t lines = row_lines ? row_lines[row] : 0;
    return parts + lines > 1;
}

// CUGEO_GEOMETRY_CUDA_FAMILY_* bits of every row's family (a NULL row counts as the
// Polygon or MultiPolygon its shells and lines make) ORed into *family_mask.
// The loop is warp-uniform, so the ballots span full warps.
__global__ void families_kernel(const uint64_t* row_shells, const uint32_t* row_lines,
                                const uint8_t* states, uint64_t rows, uint32_t* family_mask,
                                uint32_t* present_mask) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x; base < rows; base += stride) {
        const uint64_t row = base + threadIdx.x;
        const bool here = row < rows;
        const bool multi = here && multi_family(row_shells, row_lines, row);
        const bool present = here && (states == nullptr || states[row] != CUGEO_GEOMETRY_CUDA_NULL);
        const unsigned polygons = __ballot_sync(0xffffffffu, here && !multi);
        const unsigned multis = __ballot_sync(0xffffffffu, multi);
        const unsigned present_polygons = __ballot_sync(0xffffffffu, present && !multi);
        const unsigned present_multis = __ballot_sync(0xffffffffu, present && multi);
        if ((threadIdx.x & 31) == 0 && (polygons | multis))
            atomicOr(family_mask, (polygons ? CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON : 0u) |
                                      (multis ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON : 0u));
        if ((threadIdx.x & 31) == 0 && (present_polygons | present_multis))
            atomicOr(present_mask, (present_polygons ? CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON : 0u) |
                                       (present_multis ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON : 0u));
    }
}

__global__ void rows_kernel(const uint64_t* row_shells, const uint32_t* row_lines, uint64_t rows,
                            const uint8_t* states, const uint32_t* row_status,
                            uint64_t shell_count, Output out) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        if (row == rows) {
            out.row_parts[rows] = shell_count;
            continue;
        }
        const uint64_t parts = row_shells[row + 1] - row_shells[row];
        const uint8_t family = multi_family(row_shells, row_lines, row) ? 6 : 3;
        out.row_parts[row] = row_shells[row];
        const bool null = (states != nullptr && states[row] == CUGEO_GEOMETRY_CUDA_NULL) ||
                          row_status[row] != kRowOk;
        // Every assembled shell is a closed ring of at least four vertices, so
        // a row holds a vertex exactly when it holds a shell.
        out.states[row] = null ? CUGEO_GEOMETRY_CUDA_NULL : (parts ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY);
        out.families[row] = family;
        out.dimensions[row] = 0;
    }
}

__global__ void rings_kernel(const Ring* rings, const Point* points, const uint64_t* order,
                             uint64_t count, const uint64_t* offsets,
                             const uint64_t* part_of_ring, uint64_t shell_count, Output out) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t i = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; i <= count;
         i += warps) {
        if (i == count) {
            if (lane == 0) {
                out.ring_coordinates[count] = offsets[count];
                out.part_rings[shell_count] = count;
            }
            continue;
        }
        const uint64_t r = order[i];
        const Ring ring = rings[r];
        if (lane == 0) {
            out.ring_coordinates[i] = offsets[i];
            if (!ring.hole) out.part_rings[part_of_ring[r]] = i;
        }
        for (uint64_t k = lane; k < ring.count; k += 32) {
            const Point p = points[ring.begin + k];
            double* c = out.coordinates + 4 * (offsets[i] + k);
            c[0] = p.x;
            c[1] = p.y;
            c[2] = 0.0;
            c[3] = 0.0;
        }
    }
}

}  // namespace

int row_shell_offsets(const Ring* rings, const uint64_t* shells, const uint64_t* shell_count,
                      uint64_t rows, uint64_t* row_shells, cudaStream_t stream,
                      uint64_t* launches) {
    row_shells_kernel<<<grid(rows + 1, kThreads), kThreads, 0, stream>>>(rings, shells,
                                                                         shell_count, rows,
                                                                         row_shells);
    ++*launches;
    return int(cudaGetLastError());
}

int row_families(const uint64_t* row_shells, const uint32_t* row_lines, const uint8_t* states,
                 uint64_t rows, uint32_t* family_mask, uint32_t* present_mask,
                 cudaStream_t stream, uint64_t* launches) {
    if (!rows) return 0;
    families_kernel<<<grid(rows, kThreads), kThreads, 0, stream>>>(row_shells, row_lines, states,
                                                                   rows, family_mask,
                                                                   present_mask);
    ++*launches;
    return int(cudaGetLastError());
}

int label_rings(const Ring* rings, uint64_t ring_count, uint32_t* label_shells,
                uint64_t* label_shell, cudaStream_t stream, uint64_t* launches) {
    if (!ring_count) return 0;
    label_rings_kernel<<<grid(ring_count, kThreads), kThreads, 0, stream>>>(
        rings, ring_count, label_shells, label_shell);
    ++*launches;
    return int(cudaGetLastError());
}

int hole_keys(const Ring* rings, uint64_t ring_count, const uint32_t* label_shells,
              const uint64_t* label_shell, OrderingPolicy ordering, uint64_t* key,
              Failures failure, cudaStream_t stream, uint64_t* launches) {
    if (!ring_count) return 0;
    keys_kernel<<<grid(ring_count, kThreads), kThreads, 0, stream>>>(
        rings, ring_count, label_shells, label_shell, free_hole_key(ordering), key, failure);
    ++*launches;
    return int(cudaGetLastError());
}

int sort_rings(uint64_t* key, uint64_t* order, uint64_t count, Workspace& workspace) {
    if (!count) return 0;
    auto* key_out = static_cast<uint64_t*>(workspace.allocate(2 * count * sizeof(uint64_t)));
    uint64_t* index = key_out + count;
    if (const auto status =
            cub::DeviceFor::Bulk(int64_t(count), Iota{index}, workspace.stream);
        status != cudaSuccess) {
        workspace.release(key_out);
        return int(status);
    }
    ++workspace.primitive_calls;
    int end_bit = 1;
    while (end_bit < 64 && (uint64_t(1) << end_bit) <= 4 * count) ++end_bit;
    const int status = segments::cub_call(workspace, [&](void* temp, size_t& bytes) {
        return cub::DeviceRadixSort::SortPairs(temp, bytes, key, key_out, index, order,
                                               int64_t(count), 0, end_bit, workspace.stream);
    });
    workspace.release(key_out);
    return status;
}

int ring_sizes(const Ring* rings, const uint64_t* order, uint64_t count, uint64_t* sizes,
               cudaStream_t stream, uint64_t* launches) {
    ring_sizes_kernel<<<grid(count + 1, kThreads), kThreads, 0, stream>>>(rings, order, count,
                                                                          sizes);
    ++*launches;
    return int(cudaGetLastError());
}

int part_of_rings(const uint64_t* shells, uint64_t shell_count, uint64_t* part_of_ring,
                  cudaStream_t stream, uint64_t* launches) {
    if (!shell_count) return 0;
    part_of_ring_kernel<<<grid(shell_count, kThreads), kThreads, 0, stream>>>(
        shells, shell_count, part_of_ring);
    ++*launches;
    return int(cudaGetLastError());
}

int unscale_decimal_ring_points(const Ring* rings, uint64_t count, const uint64_t* offsets,
                                uint64_t points, const double* scales, Point* xy, Workspace& ws) {
    if (!points) return 0;
    const auto status = cub::DeviceFor::Bulk(int64_t(points),
        DecimalRingPoints{rings, count, offsets, scales, xy}, ws.stream);
    if (status == cudaSuccess) ++ws.primitive_calls;
    return int(status);
}

int write_polygons(const Ring* rings, const Point* points, const uint64_t* order,
                   uint64_t ring_count, const uint64_t* offsets, const uint64_t* shells,
                   uint64_t shell_count, const uint64_t* row_shells, const uint32_t* row_lines,
                   uint64_t rows, const uint8_t* states, const uint32_t* row_status,
                   const Output& out, uint64_t* part_of_ring, cudaStream_t stream,
                   uint64_t* launches) {
    if (int status = part_of_rings(shells, shell_count, part_of_ring, stream, launches))
        return status;
    rows_kernel<<<grid(rows + 1, kThreads), kThreads, 0, stream>>>(
        row_shells, row_lines, rows, states, row_status, shell_count, out);
    rings_kernel<<<grid(ring_count + 1, kThreads / 32), kThreads, 0, stream>>>(
        rings, points, order, ring_count, offsets, part_of_ring, shell_count, out);
    *launches += 2;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::region_union::detail
