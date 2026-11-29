// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the edge rings of the region union, built from result directed
// edges: the ends of every result edge
// sorted by direction around their node, maximal rings
// (each incoming edge to the next outgoing one counterclockwise), minimal
// rings (to the next outgoing one of the same maximal ring clockwise),
// cycle labels by pointer jumping, each ring's points from its start edge
// and its orientation (planar::counterclockwise: a hole) and box, by a
// thread per ring or, past kSerialRingPoints, by segments::ring_chunk_facts.
// Does not own: which edges are in the result (region_union_depth.cu),
// which edge starts each ring and the rings' order (the ordering policy,
// region_union_order.cu) or placing holes and writing polygons
// (region_union_polygons.cu).
#include "region_union_internal.cuh"
#include "segments/chunk_list.cuh"

#include <cub/device/device_merge_sort.cuh>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;

// The k-th point of edge e taken in its result direction.
struct Directed {
    const Point* points;
    uint64_t begin, count;
    bool forward;
    __device__ Point operator[](uint64_t k) const {
        return points[forward ? begin + k : begin + count - 1 - k];
    }
};

__device__ Directed directed(const Lines& runs, const uint64_t* edges, const int8_t* direction,
                             uint64_t e) {
    const uint64_t run = edges[e];
    const uint64_t begin = runs.line_points[run];
    return {runs.xy, begin, runs.line_points[run + 1] - begin, direction[run] > 0};
}

__global__ void ends_kernel(Lines runs, const uint64_t* edges, uint64_t count,
                            const int8_t* direction, End* ends) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
         e += uint64_t(gridDim.x) * blockDim.x) {
        const auto d = directed(runs, edges, direction, e);
        const uint64_t row = runs.row_of(edges[e]);
        const Point first = d[0], second = d[1];
        const Point last = d[d.count - 1], before = d[d.count - 2];
        ends[2 * e] = {row, first.x, first.y, second.x, second.y, e, 0u, 0u};
        ends[2 * e + 1] = {row, last.x, last.y, before.x, before.y, e, 1u, 0u};
    }
}

__device__ int quadrant(double dx, double dy) {
    if (dx >= 0.0) return dy >= 0.0 ? 0 : 3;
    return dy >= 0.0 ? 1 : 2;
}

struct EndLess {
    __device__ bool operator()(const End& a, const End& b) const {
        if (a.row != b.row) return a.row < b.row;
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        const double adx = a.next_x - a.x, ady = a.next_y - a.y;
        const double bdx = b.next_x - b.x, bdy = b.next_y - b.y;
        if (adx != bdx || ady != bdy) {
            const int qa = quadrant(adx, ady), qb = quadrant(bdx, bdy);
            if (qa != qb) return qa < qb;
            const int turn = planar::orientation_index(b.x, b.y, b.next_x, b.next_y, a.next_x,
                                                     a.next_y);
            if (turn != 0) return turn < 0;
        }
        if (a.in != b.in) return a.in < b.in;
        return a.edge < b.edge;
    }
};

__device__ bool same_node(const End& a, const End& b) {
    return a.row == b.row && a.x == b.x && a.y == b.y;
}

// The node group starting at `first` (ends [first, last)), or false when
// `first` does not start one.
__device__ bool group(const End* ends, uint64_t count, uint64_t first, uint64_t& last) {
    if (first > 0 && same_node(ends[first - 1], ends[first])) return false;
    last = first + 1;
    while (last < count && same_node(ends[first], ends[last])) ++last;
    return true;
}

__global__ void link_maximal_kernel(const End* ends, uint64_t count, uint64_t* next,
                                    Failures failure) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t last = 0;
        if (!group(ends, count, i, last)) continue;
        const uint64_t degree = last - i;
        bool alternating = degree % 2 == 0;
        for (uint64_t k = 0; k < degree && alternating; ++k)
            alternating = ends[i + k].in != ends[i + (k + 1) % degree].in;
        if (!alternating) {
            fail(failure, ends[i].row, kUnlinkedNode);
            continue;
        }
        for (uint64_t k = 0; k < degree; ++k)
            if (ends[i + k].in) next[ends[i + k].edge] = ends[i + (k + 1) % degree].edge;
    }
}

__global__ void link_minimal_kernel(const End* ends, uint64_t count, const uint64_t* max_label,
                                    uint64_t* next, Failures failure) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t last = 0;
        if (!group(ends, count, i, last)) continue;
        const uint64_t degree = last - i;
        for (uint64_t k = 0; k < degree; ++k) {
            const End& in = ends[i + k];
            if (!in.in) continue;
            const uint64_t ring = max_label[in.edge];
            uint64_t found = kNone64;
            for (uint64_t step = 1; step <= degree && found == kNone64; ++step) {
                const End& out = ends[i + (k + degree - step) % degree];
                if (!out.in && max_label[out.edge] == ring) found = out.edge;
            }
            if (found == kNone64) fail(failure, in.row, kUnlinkedNode);
            else next[in.edge] = found;
        }
    }
}

__global__ void labels_init(const uint64_t* next, uint64_t count, uint64_t* label,
                            uint64_t* jump) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
         e += uint64_t(gridDim.x) * blockDim.x) {
        label[e] = e;
        jump[e] = next[e];
    }
}

__global__ void labels_step(uint64_t count, const uint64_t* label, const uint64_t* jump,
                            uint64_t* label_out, uint64_t* jump_out) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
         e += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t j = jump[e];
        if (j >= count) {
            label_out[e] = label[e];
            jump_out[e] = j;
            continue;
        }
        label_out[e] = label[j] < label[e] ? label[j] : label[e];
        jump_out[e] = jump[j];
    }
}

__device__ uint64_t edge_points(const Lines& runs, const uint64_t* edges, uint64_t e) {
    return runs.line_points[edges[e] + 1] - runs.line_points[edges[e]];
}

__global__ void walk_kernel(Lines runs, const uint64_t* edges, const uint64_t* leaders,
                            uint64_t ring_count, const uint64_t* next, const uint64_t* min_label,
                            uint64_t* edge_offset, uint64_t* ring_points, uint8_t* chunked,
                            uint64_t* chunk_total, uint64_t* ring_of, uint64_t edge_count,
                            Failures failure) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r <= ring_count;
         r += uint64_t(gridDim.x) * blockDim.x) {
        if (r == ring_count) {
            ring_points[r] = 0;
            continue;
        }
        const uint64_t leader = leaders[r];
        ring_of[min_label[leader]] = r;
        uint64_t e = leader, offset = 0, steps = 0;
        do {
            edge_offset[e] = offset;
            offset += edge_points(runs, edges, e) - 1;
            e = next[e];
        } while (e != leader && e < edge_count && ++steps <= edge_count);
        if (e != leader) {
            fail(failure, runs.row_of(edges[leader]), kUnlinkedNode);
            offset = 0;
        }
        const uint64_t n = offset + 1;
        ring_points[r] = n;
        chunked[r] = n > kSerialRingPoints;
        if (chunked[r])
            atomicAdd(reinterpret_cast<unsigned long long*>(chunk_total),
                      static_cast<unsigned long long>(segments::chunks_of(n)));
    }
}

// Each edge writes its directed points but one at its offset: all but its
// last, or with `second` all but its first, so that the ring starts at its
// start edge's second point and the start edge's first point comes last
// before the closing point (the ordering policy of starts_at_second_point).
// An edge of more than kSerialEdgePoints such points is listed for
// ring_chunks_kernel.
__global__ void ring_points_kernel(Lines runs, const uint64_t* edges, uint64_t count,
                                   const int8_t* direction, const uint64_t* min_label,
                                   const uint64_t* ring_of, const uint64_t* starts, bool second,
                                   const uint64_t* ring_offsets, const uint64_t* edge_offset,
                                   Point* points, segments::ChunkList long_edges) {
    const uint64_t skip = second ? 1 : 0;
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
         e += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t ring = ring_of[min_label[e]];
        const uint64_t base = ring_offsets[ring];
        const auto d = directed(runs, edges, direction, e);
        if (e == starts[ring]) points[ring_offsets[ring + 1] - 1] = d[skip];
        if (d.count > kSerialEdgePoints + 1) {
            segments::list_item(long_edges, e, d.count - 1);
            continue;
        }
        Point* out = points + base + edge_offset[e];
        for (uint64_t k = 0; k + 1 < d.count; ++k) out[k] = d[k + skip];
    }
}

// A warp per 32-point chunk of a listed edge, as ring_points_kernel writes
// it.
__global__ void ring_chunks_kernel(Lines runs, const uint64_t* edges, const int8_t* direction,
                                   const uint64_t* min_label, const uint64_t* ring_of,
                                   bool second, const uint64_t* ring_offsets,
                                   const uint64_t* edge_offset, Point* points,
                                   segments::ChunkList long_edges) {
    const auto all = segments::listed(long_edges);
    for (uint64_t w = segments::thread_index() >> 5; w < all.chunks;
         w += segments::thread_count() >> 5) {
        const auto chunk = segments::listed_chunk(long_edges, all, w);
        const uint64_t k = chunk.first + (threadIdx.x & 31);
        if (k >= chunk.points) continue;
        const uint64_t e = chunk.item;
        const auto d = directed(runs, edges, direction, e);
        const uint64_t base = ring_offsets[ring_of[min_label[e]]] + edge_offset[e];
        points[base + k] = d[k + (second ? 1 : 0)];
    }
}

struct RingPoints {
    const Point* p;
    __device__ Point operator[](uint64_t i) const { return p[i]; }
};

// A chunked ring's box and peak come from ring_chunk_facts;
// every other ring's box is the fold of its points in order.
__global__ void classify_kernel(Lines runs, const uint64_t* edges, const uint64_t* leaders,
                                uint64_t ring_count, const uint64_t* max_label,
                                const uint64_t* ring_offsets, const Point* points,
                                const uint8_t* chunked, const segments::Box* box,
                                const segments::Peak* peak, Ring* rings, Failures failure) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < ring_count;
         r += uint64_t(gridDim.x) * blockDim.x) {
        Ring ring{};
        ring.leader = leaders[r];
        ring.row = runs.row_of(edges[ring.leader]);
        ring.max_label = max_label[ring.leader];
        ring.begin = ring_offsets[r];
        ring.count = ring_offsets[r + 1] - ring.begin;
        const Point* p = points + ring.begin;
        if (chunked[r]) {
            const segments::Box b = box[r];
            ring.min_x = b.min_x;
            ring.min_y = b.min_y;
            ring.max_x = b.max_x;
            ring.max_y = b.max_y;
            ring.hole =
                segments::counterclockwise_from(RingPoints{p}, ring.count, peak[r], ring.begin);
        } else {
            ring.min_x = ring.min_y = INFINITY;
            ring.max_x = ring.max_y = -INFINITY;
            for (uint64_t i = 0; i < ring.count; ++i) {
                ring.min_x = fmin(ring.min_x, p[i].x);
                ring.min_y = fmin(ring.min_y, p[i].y);
                ring.max_x = fmax(ring.max_x, p[i].x);
                ring.max_y = fmax(ring.max_y, p[i].y);
            }
            if (ring.count < 4) fail(failure, ring.row, kCollapsedRing);
            else ring.hole = planar::counterclockwise(RingPoints{p}, ring.count) ? 1u : 0u;
        }
        rings[r] = ring;
    }
}

// Every run of a failed row loses its direction.
__global__ void drop_kernel(Lines runs, const uint32_t* row_status, int8_t* direction) {
    for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < runs.lines;
         k += uint64_t(gridDim.x) * blockDim.x)
        if (direction[k] != 0 && row_status[runs.row_of(k)] != kRowOk) direction[k] = 0;
}

}  // namespace

int write_ends(const Lines& runs, const uint64_t* edges, uint64_t edge_count,
               const int8_t* direction, End* ends, cudaStream_t stream, uint64_t* launches) {
    if (!edge_count) return 0;
    ends_kernel<<<grid(edge_count, kThreads), kThreads, 0, stream>>>(runs, edges, edge_count,
                                                                     direction, ends);
    ++*launches;
    return int(cudaGetLastError());
}

int drop_rows(const Lines& runs, const uint32_t* row_status, int8_t* direction,
              cudaStream_t stream, uint64_t* launches) {
    if (!runs.lines) return 0;
    drop_kernel<<<grid(runs.lines, kThreads), kThreads, 0, stream>>>(runs, row_status,
                                                                     direction);
    ++*launches;
    return int(cudaGetLastError());
}

int sort_ends(End* ends, uint64_t count, Workspace& workspace) {
    if (count < 2) return 0;
    return segments::cub_call(workspace, [&](void* temp, size_t& bytes) {
        return cub::DeviceMergeSort::SortKeys(temp, bytes, ends, int64_t(count), EndLess{},
                                              workspace.stream);
    });
}

int link_maximal(const End* ends, uint64_t count, uint64_t* next, Failures failure,
                 cudaStream_t stream, uint64_t* launches) {
    if (!count) return 0;
    link_maximal_kernel<<<grid(count, kThreads), kThreads, 0, stream>>>(ends, count, next,
                                                                        failure);
    ++*launches;
    return int(cudaGetLastError());
}

int link_minimal(const End* ends, uint64_t count, const uint64_t* max_label, uint64_t* next,
                 Failures failure, cudaStream_t stream, uint64_t* launches) {
    if (!count) return 0;
    link_minimal_kernel<<<grid(count, kThreads), kThreads, 0, stream>>>(ends, count, max_label,
                                                                        next, failure);
    ++*launches;
    return int(cudaGetLastError());
}

int cycle_labels(const uint64_t* next, uint64_t count, uint64_t* label, Workspace& workspace) {
    if (!count) return 0;
    auto* scratch = static_cast<uint64_t*>(workspace.allocate(3 * count * sizeof(uint64_t)));
    uint64_t* jump = scratch;
    uint64_t* label_b = scratch + count;
    uint64_t* jump_b = scratch + 2 * count;
    const auto stream = workspace.stream;
    labels_init<<<grid(count, kThreads), kThreads, 0, stream>>>(next, count, label, jump);
    ++workspace.launches;
    uint64_t span = 1;
    bool in_label = true;
    while (span < count) {
        if (in_label)
            labels_step<<<grid(count, kThreads), kThreads, 0, stream>>>(count, label, jump,
                                                                        label_b, jump_b);
        else
            labels_step<<<grid(count, kThreads), kThreads, 0, stream>>>(count, label_b, jump_b,
                                                                        label, jump);
        ++workspace.launches;
        in_label = !in_label;
        span *= 2;
    }
    if (!in_label)
        cudaMemcpyAsync(label, label_b, count * sizeof(uint64_t), cudaMemcpyDeviceToDevice,
                        stream);
    const int status = int(cudaGetLastError());
    workspace.release(scratch);
    return status;
}

int walk_rings(const Lines& runs, const uint64_t* edges, const uint64_t* starts,
               uint64_t ring_count, const uint64_t* next, const uint64_t* min_label,
               uint64_t* edge_offset, uint64_t* ring_points, uint8_t* chunked,
               uint64_t* chunk_total, uint64_t* ring_of, uint64_t edge_count, Failures failure,
               cudaStream_t stream, uint64_t* launches) {
    walk_kernel<<<grid(ring_count + 1, kThreads), kThreads, 0, stream>>>(
        runs, edges, starts, ring_count, next, min_label, edge_offset, ring_points, chunked,
        chunk_total, ring_of, edge_count, failure);
    ++*launches;
    return int(cudaGetLastError());
}

// The edges that write more than kSerialEdgePoints points each are at most
// runs.points / (kSerialEdgePoints + 1), as each is a distinct run.
int write_ring_points(const Lines& runs, const uint64_t* edges, uint64_t edge_count,
                      const int8_t* direction, const uint64_t* min_label,
                      const uint64_t* ring_of, const uint64_t* starts, bool second_point,
                      const uint64_t* ring_offsets, const uint64_t* edge_offset, Point* points,
                      Workspace& ws) {
    if (!edge_count) return 0;
    const uint64_t most = runs.points / (kSerialEdgePoints + 1) + 1;
    segments::ScopedChunkList long_edges(most < edge_count ? most : edge_count, runs.points, ws);
    const segments::ChunkList& list = long_edges.list();
    ring_points_kernel<<<grid(edge_count, kThreads), kThreads, 0, ws.stream>>>(
        runs, edges, edge_count, direction, min_label, ring_of, starts, second_point,
        ring_offsets, edge_offset, points, list);
    ++ws.launches;
    if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    ring_chunks_kernel<<<grid(list.chunks, kThreads / 32), kThreads, 0, ws.stream>>>(
        runs, edges, direction, min_label, ring_of, second_point, ring_offsets, edge_offset,
        points, list);
    ++ws.launches;
    return int(cudaGetLastError());
}

int classify_rings(const Lines& runs, const uint64_t* edges, const uint64_t* leaders,
                   uint64_t ring_count, const uint64_t* max_label, const uint64_t* ring_offsets,
                   const Point* points, const uint8_t* chunked, uint64_t chunks, Ring* rings,
                   Failures failure, Workspace& workspace) {
    if (!ring_count) return 0;
    segments::RingFacts facts;
    int status = 0;
    if (chunks) {
        const segments::RingColumn column{reinterpret_cast<const double*>(points), ring_offsets,
                                          ring_count, 2};
        status = segments::ring_chunks(column, chunked, facts, workspace, &workspace.launches);
        facts.chunks = chunks;
        if (status == 0)
            status = segments::ring_chunk_facts(column, segments::empty_box(), facts, workspace,
                                                &workspace.launches, segments::Extent::kBoxes);
    }
    if (status == 0) {
        classify_kernel<<<grid(ring_count, kThreads), kThreads, 0, workspace.stream>>>(
            runs, edges, leaders, ring_count, max_label, ring_offsets, points, chunked,
            facts.box, facts.peak, rings, failure);
        ++workspace.launches;
        status = int(cudaGetLastError());
    }
    segments::release(facts, workspace);
    return status;
}

}  // namespace cugeo_geometry_cuda::region_union::detail
