// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the region overlay's output column: each row's structure counts
// from its plan, their scan, and the rows written from their sources (the
// engine's row, a verbatim operand row, or both operands' parts without
// their ringless ones as one MultiPolygon). Copied rows keep their exact
// coordinates, Z and M slots, family and dimension; a row that is not NULL is
// NONEMPTY exactly when it holds a vertex.
// Does not own: the plans (region_overlay_rows.cu) or allocation
// (providers/geometry_overlay.cpp).
#include "region_overlay.h"

#include "../geometry/region_layout.h"
#include "segments/primitives.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_scan.cuh>

namespace cugeo_geometry_cuda::overlay {
namespace {

using segments::grid;
using segments::kThreads;
using segments::thread_count;
using segments::thread_index;

constexpr unsigned kFull = 0xffffffffu;

__device__ Counts counts_of(const GeometryColumn& z, uint64_t row) {
    const uint64_t p0 = z.row_parts[z.operand_rows.offset(row, false)], p1 = z.row_parts[z.operand_rows.offset(row, true)];
    const uint64_t r0 = z.part_rings[p0], r1 = z.part_rings[p1];
    return {p1 - p0, r1 - r0, z.ring_coordinates[r1] - z.ring_coordinates[r0]};
}

__device__ uint32_t family_bit(uint8_t family) { return family >= 1 ? 1u << (family - 1) : 0u; }

__global__ void count_kernel(Sources sources, const Plan* plans, uint64_t rows, Counts* counts,
                             uint32_t* masks) {
    for (uint64_t i = thread_index(); i < rows; i += thread_count()) {
        if (i == 0) counts[rows] = {0, 0, 0};
        const Plan plan = plans[i];
        Counts c{0, 0, 0};
        uint32_t family = 1u << 2;  // a NULL row counts as an XY Polygon
        uint32_t axes = 1u << CUGEO_GEOMETRY_CUDA_XY;
        if (plan.kind != kNullRow) {
            const int segments = plan.kind == kConcat ? 2 : 1;
            for (int s = 0; s < segments; ++s) {
                const Counts part = counts_of(sources.zone[plan.source[s]], plan.row[s]);
                c.parts += part.parts;
                c.rings += part.rings;
                c.vertices += part.vertices;
            }
            const auto& source=sources.zone[plan.source[0]];
            const auto slot=source.operand_rows.slot(plan.row[0]);
            family = plan.kind == kConcat
                         ? family_bit(6)
                         : family_bit(source.families[slot]);
            axes = 1u << source.dimensions[slot];
        }
        counts[i] = c;
        atomicOr(masks, family);
        atomicOr(masks + 1, axes);
        if (plan.kind != kNullRow) {
            atomicOr(masks + 2, family);
            atomicOr(masks + 3, axes);
            if (family == CUGEO_GEOMETRY_CUDA_FAMILY_POINT) atomicOr(masks + 4, axes);
        }
    }
}

// A warp per kConcat or kCopy row: subtracts a kConcat row's operands'
// ringless parts from the parts count_kernel gave it, and adds a kCopy row's
// to *empty_parts.
__global__ void ringless_kernel(Sources sources, const Plan* plans, uint64_t rows,
                                Counts* counts, unsigned long long* empty_parts) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t i = thread_index() >> 5; i < rows; i += warps) {
        const Plan plan = plans[i];
        if (plan.kind != kConcat && plan.kind != kCopy) continue;
        uint64_t ringless = 0;
        for (int s = 0; s < (plan.kind == kConcat ? 2 : 1); ++s) {
            const GeometryColumn& z = sources.zone[plan.source[s]];
            const uint64_t p0 = z.row_parts[z.operand_rows.offset(plan.row[s], false)], p1 = z.row_parts[z.operand_rows.offset(plan.row[s], true)];
            for (uint64_t p = p0 + lane; p - lane < p1; p += 32)
                ringless += __popc(
                    __ballot_sync(kFull, p < p1 && geometry::ringless_part(z.part_rings, p)));
        }
        if (lane == 0 && plan.kind == kConcat) counts[i].parts -= ringless;
        if (lane == 0 && plan.kind == kCopy && ringless) atomicAdd(empty_parts, ringless);
    }
}

struct AddCounts {
    __device__ Counts operator()(const Counts& a, const Counts& b) const {
        return {a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};

// A warp per output row: lane 0 writes the row bytes and offsets, every lane
// copies coordinates.
__global__ void fill_kernel(Sources sources, const Plan* plans, uint64_t rows,
                            const Counts* bases, Columns out) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t i = thread_index() >> 5; i < rows; i += warps) {
        const Plan plan = plans[i];
        Counts base = bases[i];
        if (lane == 0) {
            out.row_parts[i] = base.parts;
            if (i + 1 == rows) {
                const Counts end = bases[rows];
                out.row_parts[rows] = end.parts;
                out.part_rings[end.parts] = end.rings;
                out.ring_coordinates[end.rings] = end.vertices;
            }
        }
        if (plan.kind == kNullRow) {
            if (lane == 0) {
                out.states[i] = CUGEO_GEOMETRY_CUDA_NULL;
                out.families[i] = 3;
                out.dimensions[i] = CUGEO_GEOMETRY_CUDA_XY;
            }
            continue;
        }
        const int segments = plan.kind == kConcat ? 2 : 1;
        const bool drop = sources.ringless && plan.kind == kConcat;
        if (lane == 0) {
            const GeometryColumn& z = sources.zone[plan.source[0]];
            out.states[i] = cugeo_geometry_cuda::geometry::occupancy_state(bases[i + 1].vertices - base.vertices);
            out.families[i] = plan.kind == kConcat ? uint8_t(6) : z.families[z.operand_rows.slot(plan.row[0])];
            out.dimensions[i] = z.dimensions[z.operand_rows.slot(plan.row[0])];
        }
        for (int s = 0; s < segments; ++s) {
            const GeometryColumn& z = sources.zone[plan.source[s]];
            const uint64_t row = plan.row[s];
            const uint64_t p0 = z.row_parts[z.operand_rows.offset(row, false)], p1 = z.row_parts[z.operand_rows.offset(row, true)];
            const uint64_t r0 = z.part_rings[p0], r1 = z.part_rings[p1];
            const uint64_t v0 = z.ring_coordinates[r0], v1 = z.ring_coordinates[r1];
            uint64_t parts = p1 - p0;
            if (drop) {
                // The kept parts in order: a lane's slot is the kept parts
                // before it in its batch of 32 and in the batches before.
                parts = 0;
                for (uint64_t p = p0 + lane; p - lane < p1; p += 32) {
                    const bool kept = p < p1 && !geometry::ringless_part(z.part_rings, p);
                    const unsigned batch = __ballot_sync(kFull, kept);
                    if (kept)
                        out.part_rings[base.parts + parts + __popc(batch & ((1u << lane) - 1))] =
                            base.rings + (z.part_rings[p] - r0);
                    parts += __popc(batch);
                }
            } else {
                for (uint64_t p = p0 + lane; p < p1; p += 32)
                    out.part_rings[base.parts + (p - p0)] = base.rings + (z.part_rings[p] - r0);
            }
            for (uint64_t r = r0 + lane; r < r1; r += 32)
                out.ring_coordinates[base.rings + (r - r0)] =
                    base.vertices + (z.ring_coordinates[r] - v0);
            for (uint64_t v = 4 * v0 + lane; v < 4 * v1; v += 32)
                out.coordinates[4 * base.vertices + (v - 4 * v0)] = z.coordinates[v];
            base.parts += parts;
            base.rings += r1 - r0;
            base.vertices += v1 - v0;
        }
    }
}

}  // namespace

int count_rows(const Sources& sources, const Plan* plans, uint64_t rows, Counts* counts,
               uint32_t* masks, uint64_t* empty_parts, cudaStream_t stream, uint64_t* launches) {
    if (!rows) return int(cudaMemsetAsync(counts, 0, sizeof(Counts), stream));
    count_kernel<<<grid(rows), kThreads, 0, stream>>>(sources, plans, rows, counts, masks);
    ++*launches;
    if (int status = int(cudaGetLastError())) return status;
    if (!sources.ringless) return 0;
    ringless_kernel<<<grid(rows, kThreads / 32), kThreads, 0, stream>>>(
        sources, plans, rows, counts, reinterpret_cast<unsigned long long*>(empty_parts));
    ++*launches;
    return int(cudaGetLastError());
}

int scan_counts(Counts* counts, uint64_t items, region_union::Workspace& workspace) {
    return segments::exclusive_scan(counts, items, AddCounts{}, Counts{0, 0, 0}, workspace);
}

int fill_rows(const Sources& sources, const Plan* plans, uint64_t rows, const Counts* bases,
              const Columns& out, cudaStream_t stream, uint64_t* launches) {
    if (!rows) {
        return int(cudaMemsetAsync(out.row_parts, 0, sizeof(uint64_t), stream)) ||
               int(cudaMemsetAsync(out.part_rings, 0, sizeof(uint64_t), stream)) ||
               int(cudaMemsetAsync(out.ring_coordinates, 0, sizeof(uint64_t), stream));
    }
    fill_kernel<<<grid(rows, kThreads / 32), kThreads, 0, stream>>>(sources, plans, rows, bases,
                                                                    out);
    ++*launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::overlay
