// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the device passes of the CONVEX_HULL derivation: hull candidates,
// their segmented order, the per-row hull in PostGIS's vertex order (the
// parallel strategy's candidate points, the sequential strategy's per-row
// chains) and the output rows.
// Does not own: validation, allocation or publication
// (providers/geometry_hull.cpp), the row accessor (function_rows.cuh) or
// building a hull (segments/convex_hulls.h, geometry/monotone_hull.cuh).
#include "geometry_hull.h"

#include "function_rows.cuh"

#include "../geometry/monotone_hull.cuh"
#include "segments/primitives.cuh"

#include <cub/device/device_segmented_sort.cuh>
#include <cub/device/device_transform.cuh>
#include <cub/version.cuh>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

static_assert(CUB_VERSION >= 300300 && CUB_VERSION < 400000,
              "the convex hull order requires CCCL >=3.3,<4");
#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "The convex hull order forbids CUB debug synchronization"
#endif

namespace {

using cugeo_geometry_cuda::functions::report_present_row;
using cugeo_geometry_cuda::functions::report_row;
using cugeo_geometry_cuda::functions::Rows;
using cugeo_geometry_cuda::functions::rows_of;
using cugeo_geometry_cuda::segments::grid;
using cugeo_geometry_cuda::segments::kThreads;
namespace monotone_hull = cugeo_geometry_cuda::geometry::monotone_hull;

// The rings of `part` that hold hull candidates. PostGIS reads only a
// Polygon's shell (GEOS's Surface::convexHull is its exterior ring's hull),
// and every ring of a MultiPolygon, holes included.
__device__ uint64_t candidate_ring_end(const cugeo_geometry_cuda_rt_zones& z, uint64_t part, bool shell) {
    const auto first = z.part_rings[part], last = z.part_rings[part + 1];
    return shell && last > first ? first + 1 : last;
}

__global__ void candidate_counts(Rows rows, uint64_t* candidates, uint64_t* longest,
                                 cugeo_geometry_cuda_cpp_function_control* control) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t row = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         row <= rows.s.rows; row += warps) {
        if (row == rows.s.rows) {
            if (lane == 0) candidates[row] = 0;
            continue;
        }
        uint64_t count = 0;
        if (rows.state(row) == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            if (!rows.s.region) {
                count = 1;
                if (lane == 0 && !(isfinite(rows.x(row)) && isfinite(rows.y(row))))
                    atomicMin(reinterpret_cast<unsigned long long*>(&control->nonfinite_row),
                              static_cast<unsigned long long>(row));
            } else {
                const auto& z = rows.s.zones;
                const bool shell = rows.family(row) == 3;
                for (auto part = z.row_parts[z.operand_rows.offset(row, false)] + lane;
                     part < z.row_parts[z.operand_rows.offset(row, true)];
                     part += 32) {
                    const auto first = z.part_rings[part];
                    const auto end = candidate_ring_end(z, part, shell);
                    count += z.ring_coordinates[end] - z.ring_coordinates[first];
                }
                for (unsigned offset = 16; offset; offset >>= 1)
                    count += __shfl_xor_sync(0xffffffffu, count, offset);
            }
            const auto dimension = rows.dimension(row);
            if (lane == 0 && (dimension == CUGEO_GEOMETRY_CUDA_XYZ || dimension == CUGEO_GEOMETRY_CUDA_XYZM))
                atomicMin(reinterpret_cast<unsigned long long*>(&control->refused_row),
                          static_cast<unsigned long long>(row));
        }
        if (lane == 0) {
            candidates[row] = count;
            atomicMax(reinterpret_cast<unsigned long long*>(longest),
                      static_cast<unsigned long long>(count));
        }
    }
}

__global__ void fill_candidates(Rows rows, const uint64_t* offsets, uint64_t* values) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t row = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         row < rows.s.rows; row += warps) {
        auto position = offsets[row];
        if (position == offsets[row + 1]) continue;
        if (!rows.s.region) {
            if (lane == 0) values[position] = row;
            continue;
        }
        const auto& z = rows.s.zones;
        const bool shell = rows.family(row) == 3;
        for (auto part = z.row_parts[z.operand_rows.offset(row, false)];
             part < z.row_parts[z.operand_rows.offset(row, true)]; ++part) {
            const auto first = z.ring_coordinates[z.part_rings[part]];
            const auto last = z.ring_coordinates[candidate_ring_end(z, part, shell)];
            for (auto vertex = first + lane; vertex < last; vertex += 32)
                values[position + (vertex - first)] = vertex;
            position += last - first;
        }
    }
}

template <int Axis>
struct OrdinateKey {
    Rows rows;
    __device__ uint64_t operator()(uint64_t vertex) const {
        return monotone_hull::order_key(Axis == 0 ? rows.x(vertex) : rows.y(vertex));
    }
};

__global__ void candidate_points(Rows rows, const uint64_t* ordered, uint64_t total, double* x,
                                 double* y) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t vertex = ordered[i];
        x[i] = rows.x(vertex);
        y[i] = rows.y(vertex);
    }
}

// The points of ordered candidate positions (monotone_hull's accessor).
struct OrderedPoints {
    const Rows& rows;
    const uint64_t* ordered;
    __device__ double x(uint64_t position) const { return rows.x(ordered[position]); }
    __device__ double y(uint64_t position) const { return rows.y(ordered[position]); }
};

// The sequential strategy, one thread per row: the row's monotone chains
// over its ordered candidates into chains[2 * offsets[row] ...] (two slots
// per candidate) and its ring into ring[offsets[row] + row ...].
__global__ void sequential_hulls(Rows rows, const uint64_t* offsets, const uint64_t* ordered,
                                 uint64_t* chains, uint64_t* ring,
                                 cugeo_geometry_cuda::segments::HullCounts* hulls) {
    const OrderedPoints p{rows, ordered};
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows.s.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t first = offsets[row], end = offsets[row + 1];
        if (first == end) {
            hulls[row] = {0, 0, 0};
            continue;
        }
        auto* lower = chains + 2 * first;
        auto* upper = lower + (end - first);
        uint64_t distinct = 0;
        const uint64_t m = monotone_hull::half_chain<1>(p, first, first, end, lower, &distinct);
        const uint64_t r = monotone_hull::half_chain<-1>(p, first, first, end, upper, &distinct);
        const monotone_hull::RingOrder order{monotone_hull::lowest(p, lower, m), m, r};
        order.write(lower, upper, ring + first + row);
        hulls[row] = {order.vertices(), distinct, order.lower_slot(0)};
    }
}

// A hull of one vertex is a Point, of two a LineString, else a Polygon.
__device__ uint8_t output_family(uint64_t vertices) {
    return vertices == 1 ? 1 : (vertices == 2 ? 2 : 3);
}

// Two distinct points are a LineString in vertex order: the ring has the
// lowest first, so a later-occurring lowest swaps with the other.
template <bool Members>
__global__ void hull_rows(Rows rows, const uint64_t* offsets, const uint64_t* ordered,
                          uint64_t* ring, const cugeo_geometry_cuda::segments::HullCounts* hulls,
                          cugeo_geometry_cuda_cpp_gather_counts* counts, cugeo_geometry_cuda_cpp_function_control* control) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= rows.s.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        if (row == rows.s.rows) {
            counts[row] = {0, 0, 0};
            continue;
        }
        const auto state = rows.state(row);
        const auto hull = hulls ? hulls[row] : cugeo_geometry_cuda::segments::HullCounts{0, 0, 0};
        if (state == CUGEO_GEOMETRY_CUDA_NONEMPTY && hull.vertices != 0) {
            auto* vertices = ring + offsets[row] + row;
            if (hull.vertices == 2 && hull.distinct == 2 &&
                ordered[vertices[0]] > ordered[vertices[1]]) {
                const auto first = vertices[0];
                vertices[0] = vertices[1];
                vertices[1] = first;
            }
            const auto written = hull.vertices > 2 ? hull.vertices + 1 : hull.vertices;
            counts[row] = {1, 1, written};
            report_row(control, output_family(written), CUGEO_GEOMETRY_CUDA_XY);
            report_present_row(control, output_family(written), CUGEO_GEOMETRY_CUDA_XY);
            continue;
        }
        uint64_t members = 0;
        if (Members && state == CUGEO_GEOMETRY_CUDA_EMPTY && rows.s.region) {
            const auto& z = rows.s.zones;
            members = cugeo_geometry_cuda::geometry::ringless_parts(z.part_rings, z.row_parts[z.operand_rows.offset(row, false)],
                                                      z.row_parts[z.operand_rows.offset(row, true)]);
        }
        counts[row] = {members, 0, 0};
        if (members)
            atomicAdd(reinterpret_cast<unsigned long long*>(&control->empty_parts),
                      static_cast<unsigned long long>(members));
        report_row(control, rows.family(row), rows.dimension(row));
        if (state != CUGEO_GEOMETRY_CUDA_NULL) report_present_row(control, rows.family(row), rows.dimension(row));
    }
}

__global__ void hull_fill(Rows rows, const cugeo_geometry_cuda_cpp_gather_counts* bases,
                          cugeo_geometry_cuda_cpp_gather_rows out, uint64_t* row_parts, uint64_t* part_rings,
                          uint64_t* ring_coordinates) {
    const uint64_t count = rows.s.rows;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= count;
         row += uint64_t(gridDim.x) * blockDim.x) {
        const auto base = bases[row];
        if (row == count) {
            row_parts[count] = base.parts;
            part_rings[base.parts] = base.rings;
            ring_coordinates[base.rings] = base.vertices;
            continue;
        }
        row_parts[row] = base.parts;
        const auto vertices = bases[row + 1].vertices - base.vertices;
        const auto state = rows.state(row);
        out.states[row] =
            vertices ? CUGEO_GEOMETRY_CUDA_NONEMPTY : (state == CUGEO_GEOMETRY_CUDA_NULL ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY);
        out.families[row] = vertices ? output_family(vertices) : rows.family(row);
        out.dimensions[row] = vertices ? CUGEO_GEOMETRY_CUDA_XY : rows.dimension(row);
        for (auto part = base.parts; part < bases[row + 1].parts; ++part)
            part_rings[part] = base.rings;
        if (vertices) ring_coordinates[base.rings] = base.vertices;
    }
}

// One thread per output vertex: vertex k of its row's ring.
__global__ void hull_coordinates(Rows source, const uint64_t* offsets, const uint64_t* ordered,
                                 const uint64_t* ring, const cugeo_geometry_cuda_cpp_gather_counts* bases,
                                 uint64_t vertices, double* coordinates) {
    const uint64_t rows = source.s.rows;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < vertices;
         v += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t row =
            cugeo_geometry_cuda::segments::first_at_least(0, rows + 1, v + 1, [&](uint64_t i) {
                return bases[i].vertices;
            }) - 1;
        const uint64_t vertex = ordered[ring[offsets[row] + row + (v - bases[row].vertices)]];
        double* target = coordinates + 4 * v;
        target[0] = source.x(vertex);
        target[1] = source.y(vertex);
        target[2] = 0.0;
        target[3] = 0.0;
    }
}

// Offsets are uint64_t, for which DeviceSegmentedSort's offset type is
// int64_t: item and segment counts and each segment's size are 64-bit.
cudaError_t stable_sort(void* scratch, size_t& bytes, cub::DoubleBuffer<uint64_t>& keys,
                        cub::DoubleBuffer<uint64_t>& values, uint64_t total, uint64_t rows,
                        const uint64_t* offsets, cudaStream_t stream) {
    return cub::DeviceSegmentedSort::StableSortPairs(scratch, bytes, keys, values,
                                                     static_cast<int64_t>(total),
                                                     static_cast<int64_t>(rows), offsets,
                                                     offsets + 1, stream);
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_hull_candidate_counts(cugeo_geometry_cuda_cpp_function_source source,
                                               uint64_t* candidates, uint64_t* longest,
                                               cugeo_geometry_cuda_cpp_function_control* control, void* stream,
                                               uint64_t* launches) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (auto status = cudaMemsetAsync(longest, 0, sizeof(*longest), s)) return int(status);
    candidate_counts<<<grid(source.rows + 1, kThreads / 32), kThreads, 0, s>>>(
        rows_of(source), candidates, longest, control);
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_hull_order_scratch(uint64_t total, uint64_t rows,
                                            const uint64_t* offsets, uint64_t* bytes) {
    if (total > uint64_t(INT64_MAX) || rows > uint64_t(INT64_MAX)) return cudaErrorInvalidValue;
    cub::DoubleBuffer<uint64_t> keys(nullptr, nullptr), values(nullptr, nullptr);
    size_t scratch = 0;
    const auto status = stable_sort(nullptr, scratch, keys, values, total, rows, offsets, nullptr);
    *bytes = scratch;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_hull_order(cugeo_geometry_cuda_cpp_function_source source, const uint64_t* offsets,
                                    uint64_t total, uint64_t* values[2], uint64_t* keys[2],
                                    void* scratch, uint64_t scratch_bytes, uint64_t** ordered,
                                    void* stream, uint64_t* launches, uint64_t* primitive_calls) {
    const auto s = static_cast<cudaStream_t>(stream);
    const auto rows = rows_of(source);
    fill_candidates<<<grid(source.rows, kThreads / 32), kThreads, 0, s>>>(rows, offsets,
                                                                          values[0]);
    ++*launches;
    if (auto status = cudaGetLastError()) return int(status);
    cub::DoubleBuffer<uint64_t> key_buffer(keys[0], keys[1]), value_buffer(values[0], values[1]);
    // Least-significant key first: input order, then Y, then X, each sort
    // stable.
    for (int axis = 1; axis >= 0; --axis) {
        const auto keyed =
            axis == 1 ? cub::DeviceTransform::Transform(value_buffer.Current(), key_buffer.Current(),
                                                        int64_t(total), OrdinateKey<1>{rows},
                                                        cuda::stream_ref{s})
                      : cub::DeviceTransform::Transform(value_buffer.Current(), key_buffer.Current(),
                                                        int64_t(total), OrdinateKey<0>{rows},
                                                        cuda::stream_ref{s});
        if (keyed != cudaSuccess) return int(keyed);
        ++*primitive_calls;
        size_t bytes = scratch_bytes;
        if (auto status = stable_sort(scratch, bytes, key_buffer, value_buffer, total,
                                      source.rows, offsets, s))
            return int(status);
        ++*primitive_calls;
        // The next pass's keys are built from the values; they stay paired.
        if (key_buffer.selector != value_buffer.selector) return int(cudaErrorInvalidValue);
    }
    *ordered = value_buffer.Current();
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_hull_rows(cugeo_geometry_cuda_cpp_function_source source, bool members,
                                   const uint64_t* offsets, uint64_t total, uint64_t longest,
                                   uint64_t chunk, const uint64_t* ordered, uint64_t* keys,
                                   uint64_t* ring, cugeo_geometry_cuda::segments::HullCounts* hulls,
                                   void* hull_scratch, uint64_t hull_scratch_bytes,
                                   cugeo_geometry_cuda_cpp_gather_counts* counts,
                                   cugeo_geometry_cuda_cpp_function_control* control, void* stream,
                                   uint64_t* launches, uint64_t* primitive_calls) {
    const auto s = static_cast<cudaStream_t>(stream);
    const auto rows = rows_of(source);
    if (total == 0) {
        hulls = nullptr;
    } else if (chunk) {
        auto* x = reinterpret_cast<double*>(keys);
        candidate_points<<<grid(total), kThreads, 0, s>>>(rows, ordered, total, x, x + total);
        ++*launches;
        if (auto status = cudaGetLastError()) return int(status);
        if (const int status = cugeo_geometry_cuda::segments::convex_hulls(
                x, x + total, offsets, offsets + 1, source.rows, total, longest, chunk, ring,
                hulls, hull_scratch, hull_scratch_bytes, s, launches, primitive_calls))
            return status;
    } else {
        sequential_hulls<<<grid(source.rows, kThreads), kThreads, 0, s>>>(rows, offsets, ordered,
                                                                         keys, ring, hulls);
        ++*launches;
        if (auto status = cudaGetLastError()) return int(status);
    }
    const auto blocks = grid(source.rows + 1, kThreads);
    if (members) {
        hull_rows<true><<<blocks, kThreads, 0, s>>>(rows, offsets, ordered, ring, hulls, counts,
                                                    control);
    } else {
        hull_rows<false><<<blocks, kThreads, 0, s>>>(rows, offsets, ordered, ring, hulls, counts,
                                                     control);
    }
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_hull_fill(cugeo_geometry_cuda_cpp_function_source source, const uint64_t* offsets,
                                   const uint64_t* ordered, const uint64_t* ring,
                                   const cugeo_geometry_cuda_cpp_gather_counts* bases, uint64_t vertices,
                                   cugeo_geometry_cuda_cpp_gather_rows rows, uint64_t* row_parts,
                                   uint64_t* part_rings, uint64_t* ring_coordinates,
                                   double* coordinates, void* stream, uint64_t* launches) {
    const auto s = static_cast<cudaStream_t>(stream);
    hull_fill<<<grid(source.rows + 1, kThreads), kThreads, 0, s>>>(
        rows_of(source), bases, rows, row_parts, part_rings, ring_coordinates);
    ++*launches;
    if (auto status = cudaGetLastError()) return int(status);
    if (vertices == 0) return 0;
    hull_coordinates<<<grid(vertices, kThreads), kThreads, 0, s>>>(
        rows_of(source), offsets, ordered, ring, bases, vertices, coordinates);
    ++*launches;
    return int(cudaGetLastError());
}
