// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the row chunks of a buffer derivation (geometry_buffer.h): a range
// of an operand's rows as an operand of its own (offsets rebased into
// workspace memory with cub::DeviceTransform, every other array a view);
// the selected rows of an operand gathered into a column of their own (a
// scan of each row's counts, then a thread per selected row, part, ring and
// vertex); the lowest row a buffer reads that is neither NULL nor EMPTY
// (cub::DeviceReduce).
// Does not own: when a column is chunked or how large a chunk is
// (providers/geometry_buffer.cpp), the append of the chunks' outputs
// (region_union::append_output), the curves or the union.
#include "buffer_internal.cuh"

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_transform.cuh>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/stream_ref>

namespace cugeo_geometry_cuda::buffer {
namespace {

using detail::Scope;
using segments::grid;
using segments::kThreads;
using segments::last_at_most;

// The first and one-past-last part, ring and vertex of rows [begin, end).
struct Span {
    uint64_t parts[2], rings[2], vertices[2];
};

__global__ void span_kernel(geometry::GeometryColumn zones, uint64_t begin, uint64_t end,
                            Span* span) {
    Span s;
    s.parts[0] = zones.row_parts[begin];
    s.parts[1] = zones.row_parts[end];
    s.rings[0] = zones.part_rings[s.parts[0]];
    s.rings[1] = zones.part_rings[s.parts[1]];
    s.vertices[0] = zones.ring_coordinates[s.rings[0]];
    s.vertices[1] = zones.ring_coordinates[s.rings[1]];
    *span = s;
}

struct Shift {
    uint64_t delta;
    __device__ uint64_t operator()(uint64_t value) const { return value + delta; }
};

// out[i] = in[i] + delta (modulo 2^64) for i < count.
int shift(const uint64_t* in, uint64_t count, uint64_t delta, uint64_t* out,
          cudaStream_t stream, uint64_t* primitive_calls) {
    if (!count) return 0;
    const auto status = cub::DeviceTransform::Transform(in, out, int64_t(count), Shift{delta},
                                                        cuda::stream_ref{stream});
    if (status != cudaSuccess) return int(status);
    ++*primitive_calls;
    return 0;
}

// A row's own index when it is read and NONEMPTY, else `none`.
struct NonemptyRow {
    detail::Source source;
    uint64_t none;
    bool nonfinite;
    __device__ uint64_t operator()(uint64_t row) const {
        if (source.state(row) != CUGEO_GEOMETRY_CUDA_NONEMPTY) return none;
        if (!nonfinite) return row;
        const auto xy = source.vertex(row);
        return isfinite(xy.x) && isfinite(xy.y) ? none : row;
    }
};

// A row's rows, parts, rings and vertices when it is selected, else zero;
// scanned, a row's place in the gathered column.
struct Counts {
    uint64_t rows, parts, rings, vertices;
};
struct AddCounts {
    __device__ Counts operator()(const Counts& a, const Counts& b) const {
        return {a.rows + b.rows, a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};

// The gathered column and, for a region source, the source row, part and
// ring of each gathered row, part and ring.
struct Gather {
    detail::Source in;
    geometry::GeometryColumn out;
    const Counts* at;   // scanned counts, rows + 1
    uint64_t* row_of;   // per gathered row: its source row
    uint64_t* part_of;  // per gathered part: its source part
    uint64_t* ring_of;  // per gathered ring: its source ring
    double* coordinates;
    uint64_t *row_parts, *part_rings, *ring_coordinates;
    uint8_t *states, *families, *dimensions;
};

__global__ void count_kernel(detail::Source source, Counts* counts) {
    const auto& z = source.s.column;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= z.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        Counts c{0, 0, 0, 0};
        if (row < z.rows && (!source.s.selected || source.s.selected[row] != 0)) {
            c = {1, 1, 1, 1};
            if (source.s.region) {
                const uint64_t p0 = z.row_parts[z.operand_rows.offset(row, false)];
                const uint64_t p1 = z.row_parts[z.operand_rows.offset(row, true)];
                const uint64_t r0 = z.part_rings[p0], r1 = z.part_rings[p1];
                c = {1, p1 - p0, r1 - r0, z.ring_coordinates[r1] - z.ring_coordinates[r0]};
            }
        }
        counts[row] = c;
    }
}

__global__ void gather_rows_kernel(Gather g) {
    const auto& z = g.in.s.column;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= z.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        const Counts at = g.at[row];
        if (row == z.rows) {
            if (g.in.s.region) g.row_parts[at.rows] = at.parts;
            continue;
        }
        if (g.in.s.selected && g.in.s.selected[row] == 0) continue;
        const auto slot = z.operand_rows.slot(row);
        g.states[at.rows] = z.states[slot];
        if (g.dimensions) g.dimensions[at.rows] = z.dimensions[slot];
        if (!g.in.s.region) {
            for (int k = 0; k < 4; ++k)
                g.coordinates[4 * at.rows + k] = z.coordinates[4 * slot + k];
            continue;
        }
        g.families[at.rows] = z.families[slot];
        g.row_parts[at.rows] = at.parts;
        g.row_of[at.rows] = row;
    }
}

__global__ void gather_parts_kernel(Gather g) {
    const auto& z = g.in.s.column;
    for (uint64_t part = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; part <= g.out.parts;
         part += uint64_t(gridDim.x) * blockDim.x) {
        if (part == g.out.parts) {
            g.part_rings[part] = g.out.rings;
            continue;
        }
        const uint64_t local = last_at_most(g.row_parts, g.out.rows, part);
        const uint64_t row = g.row_of[local];
        const auto first = z.row_parts[z.operand_rows.offset(row, false)];
        const uint64_t p = first + (part - g.row_parts[local]);
        g.part_rings[part] = g.at[row].rings + (z.part_rings[p] - z.part_rings[first]);
        g.part_of[part] = p;
    }
}

__global__ void gather_rings_kernel(Gather g) {
    const auto& z = g.in.s.column;
    for (uint64_t ring = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; ring <= g.out.rings;
         ring += uint64_t(gridDim.x) * blockDim.x) {
        if (ring == g.out.rings) {
            g.ring_coordinates[ring] = g.out.vertices;
            continue;
        }
        const uint64_t part = last_at_most(g.part_rings, g.out.parts, ring);
        const uint64_t row = g.row_of[last_at_most(g.row_parts, g.out.rows, part)];
        const uint64_t r = z.part_rings[g.part_of[part]] + (ring - g.part_rings[part]);
        const auto begin = z.row_parts[z.operand_rows.offset(row, false)];
        const uint64_t first = z.ring_coordinates[z.part_rings[begin]];
        g.ring_coordinates[ring] = g.at[row].vertices + (z.ring_coordinates[r] - first);
        g.ring_of[ring] = r;
    }
}

__global__ void gather_vertices_kernel(Gather g) {
    const auto& z = g.in.s.column;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < g.out.vertices;
         v += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t ring = last_at_most(g.ring_coordinates, g.out.rings, v);
        const uint64_t from = z.ring_coordinates[g.ring_of[ring]] + (v - g.ring_coordinates[ring]);
        for (int k = 0; k < 4; ++k) g.coordinates[4 * v + k] = z.coordinates[4 * from + k];
    }
}

}  // namespace

int detail::select_rows(const Operand& operand, Scope& rank_scope, Scope& scope,
                        Selected& out) {
    out = {operand, nullptr};
    if ((!operand.selected && !operand.ranged) || operand.column.rows == 0) return 0;
    Workspace& workspace = scope.workspace();
    const cudaStream_t stream = workspace.stream;
    const auto& z = operand.column;
    Scope count_scope(workspace);
    auto* counts = count_scope.get<Counts>(z.rows + 1);
    count_kernel<<<grid(z.rows + 1), kThreads, 0, stream>>>(detail::Source{operand}, counts);
    ++workspace.launches;
    int status = int(cudaGetLastError());
    if (status == 0)
        status = segments::exclusive_scan(counts, z.rows + 1, AddCounts{}, Counts{0, 0, 0, 0},
                                          workspace);
    if (status != 0) return status;
    Counts total{};
    workspace.download(&total, counts + z.rows, sizeof(total));
    // Gathering costs 32 bytes per read vertex and saves the curve passes'
    // 56 bytes per vertex of every unread row, and their time.
    if (!operand.ranged && 2 * total.vertices > (operand.region ? z.vertices : z.rows)) return 0;

    Gather g{};
    g.in = detail::Source{operand};
    g.at = counts;
    auto& c = g.out;
    c = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
         total.rows, total.parts, total.rings, total.vertices};
    g.coordinates = scope.get<double>(4 * total.vertices);
    g.states = scope.get<uint8_t>(total.rows);
    if (z.dimensions != nullptr) g.dimensions = scope.get<uint8_t>(total.rows);
    if (operand.region) {
        g.families = scope.get<uint8_t>(total.rows);
        g.row_parts = scope.get<uint64_t>(total.rows + 1);
        g.part_rings = scope.get<uint64_t>(total.parts + 1);
        g.ring_coordinates = scope.get<uint64_t>(total.rings + 1);
        g.row_of = count_scope.get<uint64_t>(total.rows);
        g.part_of = count_scope.get<uint64_t>(total.parts);
        g.ring_of = count_scope.get<uint64_t>(total.rings);
    }
    gather_rows_kernel<<<grid(z.rows + 1), kThreads, 0, stream>>>(g);
    ++workspace.launches;
    if (operand.region) {
        gather_parts_kernel<<<grid(total.parts + 1), kThreads, 0, stream>>>(g);
        gather_rings_kernel<<<grid(total.rings + 1), kThreads, 0, stream>>>(g);
        gather_vertices_kernel<<<grid(total.vertices), kThreads, 0, stream>>>(g);
        workspace.launches += 3;
    }
    if ((status = int(cudaGetLastError())) != 0) return status;
    auto* rank = rank_scope.get<uint64_t>(z.rows + 1);
    if ((status = int(cudaMemcpy2DAsync(rank, sizeof(uint64_t), counts, sizeof(Counts),
                                        sizeof(uint64_t), z.rows + 1, cudaMemcpyDeviceToDevice,
                                        stream))) != 0)
        return status;
    c.coordinates = g.coordinates;
    c.row_parts = g.row_parts;
    c.part_rings = g.part_rings;
    c.ring_coordinates = g.ring_coordinates;
    c.states = g.states;
    c.families = g.families;
    c.dimensions = g.dimensions;
    out = {Operand{c, nullptr, operand.region}, rank};
    return 0;
}

int first_nonempty_row(const Operand& operand, Workspace& workspace, uint64_t& row,
                       bool nonfinite) {
    const uint64_t rows = operand.column.rows;
    row = rows;
    if (rows == 0) return 0;
    Scope scope(workspace);
    auto* lowest = scope.get<uint64_t>(1);
    const auto keys = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                    NonemptyRow{{operand}, rows, nonfinite});
    const int status = segments::cub_call(workspace, [&](void* temp, size_t& bytes) {
        return cub::DeviceReduce::Reduce(temp, bytes, keys, lowest, int64_t(rows),
                                         cuda::minimum<uint64_t>{}, rows, workspace.stream);
    });
    if (status != 0) return status;
    workspace.download(&row, lowest, sizeof(row));
    return 0;
}

int slice_rows(const Operand& operand, uint64_t begin, uint64_t end, Workspace& workspace,
               RowRange& out) {
    out = {operand, nullptr};
    auto& s = out.operand;
    auto& z = s.column;
    const uint64_t rows = end - begin;
    z.rows = rows;
    if (s.selected != nullptr) s.selected += begin;
    if (z.operand_rows.keys) {
        z.operand_rows.first += begin;
        s.ranged = true;
        return 0;
    }
    if (!operand.region) {
        z.coordinates += 4 * begin;
        z.states += begin;
        if (z.dimensions != nullptr) z.dimensions += begin;
        return 0;
    }
    const cudaStream_t stream = workspace.stream;
    Span span{};
    {
        Scope scope(workspace);
        auto* device_span = scope.get<Span>(1);
        span_kernel<<<1, 1, 0, stream>>>(operand.column, begin, end, device_span);
        ++workspace.launches;
        if (const auto status = cudaGetLastError(); status != cudaSuccess) return int(status);
        workspace.download(&span, device_span, sizeof(Span));
    }
    z.parts = span.parts[1] - span.parts[0];
    z.rings = span.rings[1] - span.rings[0];
    z.vertices = span.vertices[1] - span.vertices[0];
    out.offsets = static_cast<uint64_t*>(
        workspace.allocate(8 * ((rows + 1) + (z.parts + 1) + (z.rings + 1))));
    uint64_t* row_parts = out.offsets;
    uint64_t* part_rings = row_parts + rows + 1;
    uint64_t* ring_coordinates = part_rings + z.parts + 1;
    uint64_t* calls = &workspace.primitive_calls;
    const auto& in = operand.column;
    if (int status = shift(in.row_parts + begin, rows + 1, 0 - span.parts[0], row_parts, stream,
                           calls))
        return status;
    if (int status = shift(in.part_rings + span.parts[0], z.parts + 1, 0 - span.rings[0],
                           part_rings, stream, calls))
        return status;
    if (int status = shift(in.ring_coordinates + span.rings[0], z.rings + 1, 0 - span.vertices[0],
                           ring_coordinates, stream, calls))
        return status;
    z.row_parts = row_parts;
    z.part_rings = part_rings;
    z.ring_coordinates = ring_coordinates;
    z.coordinates += 4 * span.vertices[0];
    z.states += begin;
    if (z.families != nullptr) z.families += begin;
    if (z.dimensions != nullptr) z.dimensions += begin;
    return 0;
}

void release_rows(RowRange& range, Workspace& workspace) {
    if (range.offsets != nullptr) workspace.release(range.offsets);
    range.offsets = nullptr;
}

}  // namespace cugeo_geometry_cuda::buffer
