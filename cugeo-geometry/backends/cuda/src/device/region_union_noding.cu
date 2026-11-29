// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the noding passes of the region union: every pair of segments of a row
// whose boxes overlap is tested with planar::intersect, lower segment first,
// and each intersection point is added to both segments as a node, unless the
// pair is trivial: one point shared by segments at consecutive positions of
// one curve (a closed curve's last and first segments are not consecutive;
// their point is the curve's endpoint node anyway). Pairs come from the row's segment
// tree (its candidate pairs, a thread per pair: which meet; then the hits
// sorted by their segments, lower first, and their nodes written in that
// order), or (NodingStrategy::kBlocks) from row-aligned blocks of 32
// segments with boxes (a warp per block over the row's later overlapping
// blocks, which writes nodes in the same order). Segments whose boxes are
// disjoint do not intersect, so both find the same nodes in the same order,
// and the stable sort that makes them unique keeps the same node of those
// equal but for the sign of a zero. Also: curve endpoints; the
// node order and its collapsed vertices; and the noded edges
// (a run between consecutive nodes of one line: the first node, the line's
// vertices after its vertex through the second node's, then the second node,
// each dropped when planar::same as the point kept before it).
// Does not own: the tolerance noder's events (region_union_tolerance.cuh);
// their sequence (the noder, region_union_noder.cu), depth or
// rings (region_union_depth.cu, region_union_rings.cu) or the planar
// primitives (geometry/planar_numerics.cuh).
#include "region_union_noder.cuh"
#include "segments/chunk_list.cuh"

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <utility>
#include <vector>

namespace cugeo_geometry_cuda::region_union::detail {

namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;
constexpr unsigned kFull = 0xffffffffu;

__global__ void assign_lines_kernel(const uint64_t* line_points, uint64_t lines, uint64_t points,
                                    uint64_t* line_of) {
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < points;
         v += uint64_t(gridDim.x) * blockDim.x)
        line_of[v] = last_at_most(line_points, lines + 1, v);
}

__global__ void count_blocks_kernel(Lines lines, uint64_t* counts) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= lines.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        if (row == lines.rows || !lines.present(row)) {
            counts[row] = 0;
            continue;
        }
        const uint64_t n = lines.row_point_begin(row + 1) - lines.row_point_begin(row);
        counts[row] = (n + 31) / 32;
    }
}

__global__ void build_blocks_kernel(Lines lines, const uint64_t* row_blocks, uint64_t blocks,
                                    Block* out) {
    for (uint64_t b = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; b < blocks;
         b += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t row = last_at_most(row_blocks, lines.rows + 1, b);
        const uint64_t begin = lines.row_point_begin(row) + 32 * (b - row_blocks[row]);
        const uint64_t end = lines.row_point_begin(row + 1);
        Block block{begin, end - begin < 32 ? end - begin : 32, row_blocks[row + 1],
                    INFINITY, INFINITY, -INFINITY, -INFINITY};
        for (uint64_t v = begin; v < begin + block.count; ++v) {
            if (!lines.segment(v)) continue;
            for (uint64_t u = v; u <= v + 1; ++u) {
                const Point p = lines.xy[u];
                block.min_x = fmin(block.min_x, p.x);
                block.min_y = fmin(block.min_y, p.y);
                block.max_x = fmax(block.max_x, p.x);
                block.max_y = fmax(block.max_y, p.y);
            }
        }
        out[b] = block;
    }
}

__device__ __forceinline__ bool overlap(const Block& a, const Block& b) {
    return !(a.min_x > b.max_x || b.min_x > a.max_x || a.min_y > b.max_y || b.min_y > a.max_y);
}

// One segment as a lane holds it.
struct Segment {
    Point p0, p1;
    uint64_t v, line;
    int valid;
};

__device__ Segment load_segment(const Lines& c, const Block& block, unsigned lane) {
    Segment s{};
    s.v = block.first + lane;
    s.valid = lane < block.count && c.segment(s.v);
    if (s.valid) {
        s.p0 = c.xy[s.v];
        s.p1 = c.xy[s.v + 1];
        s.line = c.line_of[s.v];
    }
    return s;
}

__device__ Segment shuffle(const Segment& s, unsigned source) {
    Segment t;
    t.p0.x = __shfl_sync(kFull, s.p0.x, source);
    t.p0.y = __shfl_sync(kFull, s.p0.y, source);
    t.p1.x = __shfl_sync(kFull, s.p1.x, source);
    t.p1.y = __shfl_sync(kFull, s.p1.y, source);
    t.v = __shfl_sync(kFull, static_cast<unsigned long long>(s.v), source);
    t.line = __shfl_sync(kFull, static_cast<unsigned long long>(s.line), source);
    t.valid = __shfl_sync(kFull, s.valid, source);
    return t;
}

// A contact that adds no node: one point shared by segments at consecutive
// positions (a before b), which lie on one curve.
__device__ __forceinline__ bool trivial(const Segment& a, const Segment& b, int count) {
    return count == 1 && b.v == a.v + 1;
}

template <bool kWrite>
__global__ void intersections_kernel(Lines c, const Block* blocks, uint64_t block_count,
                                     uint64_t* lane_counts, const uint64_t* lane_offsets,
                                     Node* nodes, Crossings crossings) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t b = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; b < block_count;
         b += warps) {
        const Block block = blocks[b];
        const Segment mine = load_segment(c, block, lane);
        uint64_t count = 0;
        uint64_t at = kWrite ? lane_offsets[32 * b + lane] : 0;
        for (uint64_t b2 = b; b2 < block.row_end; ++b2) {
            const Block other = blocks[b2];
            if (!overlap(block, other)) continue;
            const Segment theirs = load_segment(c, other, lane);
            for (unsigned t = 0; t < 32; ++t) {
                const Segment s = shuffle(theirs, t);
                if (!mine.valid || !s.valid || (b2 == b && t <= lane)) continue;
                const auto li =
                    planar::intersect<kWrite>(mine.p0, mine.p1, s.p0, s.p1, crossings.mode);
                if (li.count == 0 || trivial(mine, s, li.count)) continue;
                if (!kWrite && li.proper && crossings.proper) {
                    crossings.proper[mine.line] = 1;
                    crossings.proper[s.line] = 1;
                }
                for (int k = 0; k < li.count; ++k) {
                    if (kWrite) {
                        nodes[at++] = node_on(mine.v, mine.p0, mine.p1, li.at(k));
                        nodes[at++] = node_on(s.v, s.p0, s.p1, li.at(k));
                    } else {
                        count += 2;
                    }
                }
            }
        }
        if (!kWrite) lane_counts[32 * b + lane] = count;
    }
    if (!kWrite && blockIdx.x == 0 && threadIdx.x == 0) lane_counts[32 * block_count] = 0;
}

__device__ Segment segment_at(const Lines& c, uint64_t v) {
    Segment s{};
    s.v = v;
    s.valid = 1;
    s.p0 = c.xy[v];
    s.p1 = c.xy[v + 1];
    s.line = c.line_of[v];
    return s;
}

// A candidate pair as its segments' first points, the lower one in the
// high half: the order the block pass meets pairs in.
__device__ uint64_t pair_key(const SegmentIndex& index, uint2 pair) {
    const uint64_t u = index.leaf_vertex[pair.x], v = pair.y;
    return u < v ? (u << 32) | v : (v << 32) | u;
}

// The segments of a pair key, lower first, and their planar::intersect
// result (a proper crossing's point only with kPoint); false when they do
// not meet or meet trivially.
template <bool kPoint>
__device__ bool key_meets(const Lines& c, uint64_t key, planar::Crossing mode, Segment& a,
                          Segment& b, planar::Intersection& li) {
    a = segment_at(c, key >> 32);
    b = segment_at(c, key & 0xffffffffull);
    li = planar::intersect<kPoint>(a.p0, a.p1, b.p0, b.p1, mode);
    return li.count != 0 && !trivial(a, b, li.count);
}

// Per candidate pair: whether its segments meet other than trivially.
__global__ void hit_kernel(Lines c, SegmentIndex index, const uint2* pairs, uint64_t count,
                           uint8_t* hit, Crossings crossings) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < count;
         p += uint64_t(gridDim.x) * blockDim.x) {
        Segment a, b;
        planar::Intersection li;
        hit[p] = key_meets<false>(c, pair_key(index, pairs[p]), crossings.mode, a, b, li);
        if (hit[p] && li.proper && crossings.proper) {
            crossings.proper[a.line] = 1;
            crossings.proper[b.line] = 1;
        }
    }
}

__global__ void keys_kernel(SegmentIndex index, const uint2* pairs, uint64_t count,
                            uint64_t* keys) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < count;
         p += uint64_t(gridDim.x) * blockDim.x)
        keys[p] = pair_key(index, pairs[p]);
}

// Per hit (in key order) its node count (hits + 1 entries), then the nodes
// at the scanned offsets: each intersection point on both segments, the
// lower one first.
template <bool kWrite>
__global__ void hit_nodes_kernel(Lines c, const uint64_t* hits, uint64_t count, uint64_t* counts,
                                 Node* nodes, planar::Crossing mode) {
    for (uint64_t h = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; h <= count;
         h += uint64_t(gridDim.x) * blockDim.x) {
        if (h == count) {
            if (!kWrite) counts[count] = 0;
            continue;
        }
        Segment a, b;
        planar::Intersection li;
        key_meets<kWrite>(c, hits[h], mode, a, b, li);
        if (!kWrite) {
            counts[h] = 2 * uint64_t(li.count);
            continue;
        }
        uint64_t at = counts[h];
        for (int k = 0; k < li.count; ++k) {
            nodes[at++] = node_on(a.v, a.p0, a.p1, li.at(k));
            nodes[at++] = node_on(b.v, b.p0, b.p1, li.at(k));
        }
    }
}

__global__ void endpoints_kernel(Lines c, Node* nodes) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < c.lines;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t begin = c.line_points[i], end = c.line_points[i + 1];
        if (end - begin < 2 || (c.states && !c.present(c.row_of(i)))) {
            nodes[2 * i] = nodes[2 * i + 1] = {kNone64, 0.0, 0.0, 0u, 0u};
            continue;
        }
        const Point a = c.xy[begin], z = c.xy[end - 1];
        nodes[2 * i] = {begin, a.x, a.y, 0u, 0u};
        nodes[2 * i + 1] = {end - 1, z.x, z.y, 0u, 0u};
    }
}

// Node order: the segment index, then the position along the segment.
struct NodeLess {
    __device__ bool operator()(const Node& a, const Node& b) const {
        if (a.vertex != b.vertex) return a.vertex < b.vertex;
        if (a.x == b.x && a.y == b.y) return false;
        if (!a.interior) return true;
        if (!b.interior) return false;
        return planar::along_compare(int(a.octant), {a.x, a.y}, {b.x, b.y}) < 0;
    }
};

__device__ bool real(const Node& n) { return n.vertex != kNone64; }

// `count` is the nodes' number, or, with device_count, a bound of it.
template <bool kWrite>
__global__ void collapsed_kernel(Lines c, const Node* nodes, uint64_t count,
                                 const uint64_t* device_count, unsigned long long* counter,
                                 Node* out) {
    if (device_count != nullptr) count = *device_count;
    const uint64_t items = c.points > count ? c.points : count;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < items;
         i += uint64_t(gridDim.x) * blockDim.x) {
        // Collapse from existing vertices: p[i] == p[i + 2].
        if (i < c.points && c.segment(i) && i + 2 < c.line_points[c.line_of[i] + 1] &&
            planar::same(c.xy[i], c.xy[i + 2])) {
            const Point p = c.xy[i + 1];
            const auto slot = atomicAdd(counter, 1ull);
            if (kWrite) out[slot] = {i + 1, p.x, p.y, 0u, 0u};
        }
        // Collapse from inserted nodes: equal nodes one vertex apart.
        if (i >= 1 && i < count) {
            const Node a = nodes[i - 1], b = nodes[i];
            if (!real(a) || !real(b) || c.line_of[a.vertex] != c.line_of[b.vertex]) continue;
            if (!(a.x == b.x && a.y == b.y)) continue;
            uint64_t between = b.vertex - a.vertex;
            if (!b.interior) --between;
            if (between != 1) continue;
            const Point p = c.xy[a.vertex + 1];
            const auto slot = atomicAdd(counter, 1ull);
            if (kWrite) out[slot] = {a.vertex + 1, p.x, p.y, 0u, 0u};
        }
    }
}

// The candidates of the run from node a to node b of one line, in order: a,
// xy[a.vertex + 1 .. b.vertex], then b; size = b.vertex - a.vertex + 2 for
// every run. A candidate is kept when it is not planar::same as the one
// before it, which keeps the same points, bit for bit, as comparing with the
// last kept one. Candidate i is readable on its own, for the chunk passes.
struct RunSpan {
    Point first, last;
    const Point* xy;  // xy + a.vertex
    uint64_t size;
    __device__ Point operator[](uint64_t i) const {
        return i == 0 ? first : i + 1 == size ? last : xy[i];
    }
    // The one-thread pass: emit(j, p) for the j-th kept candidate p; returns
    // the number kept.
    template <class Emit>
    __device__ uint64_t for_each_kept(Emit emit) const {
        Point before = first;
        emit(0, before);
        uint64_t n = 1;
        for (uint64_t i = 1; i < size; ++i) {
            const Point p = i + 1 == size ? last : xy[i];
            if (!planar::same(p, before)) emit(n++, p);
            before = p;
        }
        return n;
    }
};

__device__ RunSpan run_span(const Lines& c, const Node& a, const Node& b) {
    return {{a.x, a.y}, {b.x, b.y}, c.xy + a.vertex, b.vertex - a.vertex + 2};
}

__device__ bool run_pair(const Lines& c, const Node* nodes, uint64_t count, uint64_t k) {
    if (k + 1 >= count) return false;
    const Node a = nodes[k], b = nodes[k + 1];
    return real(a) && real(b) && c.line_of[a.vertex] == c.line_of[b.vertex];
}

// A run's span longer than kSerialRunPoints is listed for the chunk passes
// and counted 0 here.
__global__ void count_runs_kernel(Lines c, const Node* nodes, uint64_t bound,
                                  const uint64_t* device_count, uint64_t* counts,
                                  segments::ChunkList long_runs) {
    const uint64_t count = device_count ? *device_count : bound;
    for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; k <= bound;
         k += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t n = 0;
        if (run_pair(c, nodes, count, k)) {
            const RunSpan s = run_span(c, nodes[k], nodes[k + 1]);
            if (s.size > kSerialRunPoints) segments::list_item(long_runs, k, s.size);
            else n = s.for_each_kept([](uint64_t, Point) {});
        }
        counts[k] = n >= 2 ? n : 0;
    }
}

__global__ void write_runs_kernel(Lines c, const Node* nodes, uint64_t count,
                                  const uint64_t* offsets, Point* points, uint64_t* run_curve,
                                  segments::ChunkList long_runs) {
    for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < count;
         k += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t begin = offsets[k];
        const bool run = offsets[k + 1] > begin;
        run_curve[k] = run ? c.line_of[nodes[k].vertex] : kNone64;
        if (!run) continue;
        const RunSpan s = run_span(c, nodes[k], nodes[k + 1]);
        if (s.size > kSerialRunPoints) segments::list_item(long_runs, k, s.size);
        else s.for_each_kept([&](uint64_t i, Point p) { points[begin + i] = p; });
    }
}

// A warp per chunk of a listed run: lane l takes span point first + l, kept
// when it differs from the span point before it, as for_each_kept keeps it.
// The chunk's kept points are added to counts[run] or, without counts,
// stored as chunk_kept[chunk], 0 from the chunk total to `chunks`.
__global__ void kept_chunks_kernel(Lines c, const Node* nodes, segments::ChunkList long_runs,
                                   uint64_t chunks, uint64_t* counts, uint64_t* chunk_kept) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = segments::thread_count() >> 5;
    const auto all = segments::listed(long_runs);
    for (uint64_t w = segments::thread_index() >> 5; w < chunks; w += warps) {
        if (w >= all.chunks) {
            if (counts == nullptr && lane == 0) chunk_kept[w] = 0;
            continue;
        }
        const auto chunk = segments::listed_chunk(long_runs, all, w);
        const RunSpan s = run_span(c, nodes[chunk.item], nodes[chunk.item + 1]);
        const uint64_t i = chunk.first + lane;
        const bool keep = i < s.size && (i == 0 || !planar::same(s[i], s[i - 1]));
        const unsigned kept = __popc(__ballot_sync(kFull, keep));
        if (lane != 0) continue;
        if (counts != nullptr)
            atomicAdd(reinterpret_cast<unsigned long long*>(&counts[chunk.item]),
                      static_cast<unsigned long long>(kept));
        else chunk_kept[w] = kept;
    }
}

// A listed run of fewer than 2 points after repeated points are removed
// counts 0, as count_runs_kernel counts a short one.
__global__ void finish_runs_kernel(segments::ChunkList long_runs, uint64_t* counts) {
    const uint64_t listed = segments::listed(long_runs).items;
    for (uint64_t j = segments::thread_index(); j < listed; j += segments::thread_count())
        if (counts[long_runs.item[j]] < 2) counts[long_runs.item[j]] = 0;
}

// A warp per chunk of a listed run: its kept points at the run's offset
// plus the kept points of the run's earlier chunks (chunk_kept scanned) and
// of the chunk's earlier lanes.
__global__ void write_run_chunks_kernel(Lines c, const Node* nodes, const uint64_t* offsets,
                                        segments::ChunkList long_runs,
                                        const uint64_t* chunk_kept, Point* points) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = segments::thread_count() >> 5;
    const auto all = segments::listed(long_runs);
    for (uint64_t w = segments::thread_index() >> 5; w < all.chunks; w += warps) {
        const auto chunk = segments::listed_chunk(long_runs, all, w);
        const RunSpan s = run_span(c, nodes[chunk.item], nodes[chunk.item + 1]);
        const uint64_t i = chunk.first + lane;
        Point p{};
        bool keep = false;
        if (i < s.size) {
            p = s[i];
            keep = i == 0 || !planar::same(p, s[i - 1]);
        }
        const unsigned kept = __ballot_sync(kFull, keep);
        if (!keep) continue;
        const uint64_t rank = chunk_kept[w] - chunk_kept[chunk.first_chunk] +
                              __popc(kept & ((1u << lane) - 1u));
        points[offsets[chunk.item] + rank] = p;
    }
}

__global__ void row_runs_kernel(Lines c, const Node* nodes, uint64_t count, uint64_t* row_runs) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= c.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        if (row == c.rows) {
            row_runs[row] = count;
            continue;
        }
        row_runs[row] = segments::first_at_least(
            0, count, c.row_point_begin(row), [&](uint64_t i) { return nodes[i].vertex; });
    }
}

// The capacity of a list for the runs of more than kSerialRunPoints span
// points: each has at least kSerialRunPoints - 1 vertices after its first
// node's, and the runs of a line cover distinct vertices of it, so they are
// at most points / (kSerialRunPoints - 1), and their spans total at most
// long_run_points(): 2 points more each than those vertices.
uint64_t long_run_capacity(const Lines& curves, uint64_t count) {
    const uint64_t most = curves.points / (kSerialRunPoints - 1) + 1;
    return most < count ? most : count;
}
uint64_t long_run_points(const Lines& curves, uint64_t capacity) {
    return curves.points + 2 * capacity;
}

}  // namespace

int assign_lines(const uint64_t* line_points, uint64_t lines, uint64_t points, uint64_t* line_of,
                 cudaStream_t stream, uint64_t* launches) {
    if (!points) return 0;
    assign_lines_kernel<<<grid(points, kThreads), kThreads, 0, stream>>>(line_points, lines,
                                                                         points, line_of);
    ++*launches;
    return int(cudaGetLastError());
}

int count_blocks(const Lines& lines, uint64_t* counts, cudaStream_t stream, uint64_t* launches) {
    count_blocks_kernel<<<grid(lines.rows + 1, kThreads), kThreads, 0, stream>>>(lines, counts);
    ++*launches;
    return int(cudaGetLastError());
}

int build_blocks(const Lines& lines, const uint64_t* row_blocks, uint64_t blocks, Block* out,
                 cudaStream_t stream, uint64_t* launches) {
    if (!blocks) return 0;
    build_blocks_kernel<<<grid(blocks, kThreads), kThreads, 0, stream>>>(lines, row_blocks,
                                                                         blocks, out);
    ++*launches;
    return int(cudaGetLastError());
}

int row_blocks(const Lines& lines, Scope& scope, RowBlocks& out) {
    Workspace& ws = scope.workspace();
    out.row_blocks = scope.get<uint64_t>(lines.rows + 1);
    if (int s = count_blocks(lines, out.row_blocks, ws.stream, &ws.launches)) return s;
    if (int s = exclusive_sum(out.row_blocks, lines.rows + 1, ws, out.count)) return s;
    return build_row_blocks(lines, scope, out);
}

int count_row_blocks(const Lines& lines, RowBlocks& out, Workspace& ws) {
    if (int s = count_blocks(lines, out.row_blocks, ws.stream, &ws.launches)) return s;
    return exclusive_sum(out.row_blocks, lines.rows + 1, ws);
}

int build_row_blocks(const Lines& lines, Scope& scope, RowBlocks& out) {
    Workspace& ws = scope.workspace();
    out.blocks = scope.get<Block>(out.count);
    return build_blocks(lines, out.row_blocks, out.count, out.blocks, ws.stream, &ws.launches);
}

int count_intersections(const Lines& curves, const Block* blocks, uint64_t block_count,
                        Crossings crossings, uint64_t* lane_counts, cudaStream_t stream,
                        uint64_t* launches) {
    intersections_kernel<false><<<grid(block_count, kThreads / 32), kThreads, 0, stream>>>(
        curves, blocks, block_count, lane_counts, nullptr, nullptr, crossings);
    ++*launches;
    return int(cudaGetLastError());
}

int write_intersections(const Lines& curves, const Block* blocks, uint64_t block_count,
                        planar::Crossing mode, const uint64_t* lane_offsets, Node* nodes,
                        cudaStream_t stream, uint64_t* launches) {
    if (!block_count) return 0;
    intersections_kernel<true><<<grid(block_count, kThreads / 32), kThreads, 0, stream>>>(
        curves, blocks, block_count, nullptr, lane_offsets, nodes, Crossings{mode, nullptr});
    ++*launches;
    return int(cudaGetLastError());
}

int tree_intersections(const Lines& curves, const SegmentIndex& index, uint64_t chunk_pairs,
                       Crossings mode, uint64_t extra, Scope& scope, Node*& nodes,
                       uint64_t& crossings) {
    Workspace& ws = scope.workspace();
    const auto stream = ws.stream;
    // The keys of the pairs that meet, chunk by chunk (each chunk's in a list
    // of its own until all are known).
    Scope found(ws);
    std::vector<std::pair<const uint64_t*, uint64_t>> lists;
    uint64_t hits = 0;
    auto* counter = found.get<uint64_t>(1);
    int status = for_each_pair_chunk(
        curves, index, nullptr, chunk_pairs, ws, [&](const uint2* pairs, uint64_t count) {
            Scope temp(ws);
            auto* hit = temp.get<uint8_t>(count);
            hit_kernel<<<grid(count, kThreads), kThreads, 0, stream>>>(curves, index, pairs, count,
                                                                       hit, mode);
            ++ws.launches;
            if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
            auto* selected_pairs = temp.get<uint2>(count);
            uint64_t selected = 0;
            if (int s = segments::select_flagged(pairs, hit, count, selected_pairs, counter, ws,
                                                 selected))
                return s;
            auto* list = found.get<uint64_t>(selected);
            if (selected) {
                keys_kernel<<<grid(selected, kThreads), kThreads, 0, stream>>>(
                    index, selected_pairs, selected, list);
                ++ws.launches;
                if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
            }
            lists.emplace_back(list, selected);
            hits += selected;
            return 0;
        });
    if (status) return status;
    // Every hit in one list, sorted by key: the order the block pass writes
    // nodes in, so that of nodes equal but for the sign of a zero, the same
    // one survives sort_unique (and, as there, NaN keys meet the same order).
    cub::DoubleBuffer<uint64_t> all(found.get<uint64_t>(hits), found.get<uint64_t>(hits));
    uint64_t at = 0;
    for (const auto& [list, count] : lists) {
        if (count &&
            (status = int(cudaMemcpyAsync(all.Current() + at, list, count * sizeof(uint64_t),
                                          cudaMemcpyDeviceToDevice, stream))))
            return status;
        at += count;
    }
    if (hits > 1 && (status = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
                         return cub::DeviceRadixSort::SortKeys(temp, bytes, all, int64_t(hits), 0,
                                                               64, stream);
                     })))
        return status;
    auto* counts = found.get<uint64_t>(hits + 1);
    hit_nodes_kernel<false><<<grid(hits + 1, kThreads), kThreads, 0, stream>>>(
        curves, all.Current(), hits, counts, nullptr, mode.mode);
    ++ws.launches;
    if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    if ((status = exclusive_sum(counts, hits + 1, ws, crossings))) return status;
    nodes = scope.get<Node>(crossings + extra);
    if (hits) {
        hit_nodes_kernel<true><<<grid(hits, kThreads), kThreads, 0, stream>>>(
            curves, all.Current(), hits, counts, nodes, mode.mode);
        ++ws.launches;
    }
    return int(cudaGetLastError());
}

int write_endpoints(const Lines& curves, Node* nodes, cudaStream_t stream, uint64_t* launches) {
    if (!curves.lines) return 0;
    endpoints_kernel<<<grid(curves.lines, kThreads), kThreads, 0, stream>>>(curves, nodes);
    ++*launches;
    return int(cudaGetLastError());
}

int sort_nodes(Node* nodes, uint64_t count, Workspace& workspace) {
    if (count < 2) return 0;
    return segments::cub_call(workspace, [&](void* temp, size_t& bytes) {
        return cub::DeviceMergeSort::SortKeys(temp, bytes, nodes, int64_t(count), NodeLess{},
                                              workspace.stream);
    });
}

int collapsed_nodes(const Lines& curves, const Node* nodes, uint64_t count,
                    const uint64_t* device_count, uint64_t* counter, Node* out,
                    cudaStream_t stream, uint64_t* launches) {
    const uint64_t items = curves.points > count ? curves.points : count;
    if (!items) return 0;
    auto* c = reinterpret_cast<unsigned long long*>(counter);
    if (out == nullptr)
        collapsed_kernel<false><<<grid(items, kThreads), kThreads, 0, stream>>>(
            curves, nodes, count, device_count, c, out);
    else
        collapsed_kernel<true><<<grid(items, kThreads), kThreads, 0, stream>>>(
            curves, nodes, count, device_count, c, out);
    ++*launches;
    return int(cudaGetLastError());
}

int count_runs(const Lines& curves, const Node* nodes, uint64_t count,
               const uint64_t* device_count, uint64_t* counts, Workspace& ws) {
    const uint64_t capacity = long_run_capacity(curves, count + 1);
    segments::ScopedChunkList long_runs(capacity, long_run_points(curves, capacity), ws);
    const segments::ChunkList& list = long_runs.list();
    count_runs_kernel<<<grid(count + 1, kThreads), kThreads, 0, ws.stream>>>(
        curves, nodes, count, device_count, counts, list);
    ++ws.launches;
    if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    kept_chunks_kernel<<<grid(list.chunks, kThreads / 32), kThreads, 0, ws.stream>>>(
        curves, nodes, list, list.chunks, counts, nullptr);
    finish_runs_kernel<<<grid(list.capacity, kThreads), kThreads, 0, ws.stream>>>(list, counts);
    ws.launches += 2;
    return int(cudaGetLastError());
}

int write_runs(const Lines& curves, const Node* nodes, uint64_t count, const uint64_t* offsets,
               Point* points, uint64_t* run_curve, Workspace& ws) {
    if (!count) return 0;
    const uint64_t capacity = long_run_capacity(curves, count);
    segments::ScopedChunkList long_runs(capacity, long_run_points(curves, capacity), ws);
    const segments::ChunkList& list = long_runs.list();
    write_runs_kernel<<<grid(count, kThreads), kThreads, 0, ws.stream>>>(
        curves, nodes, count, offsets, points, run_curve, list);
    ++ws.launches;
    if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    Scope scope(ws);
    auto* chunk_kept = scope.get<uint64_t>(list.chunks + 1);
    kept_chunks_kernel<<<grid(list.chunks + 1, kThreads / 32), kThreads, 0, ws.stream>>>(
        curves, nodes, list, list.chunks + 1, nullptr, chunk_kept);
    ++ws.launches;
    if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    if (int s = exclusive_sum(chunk_kept, list.chunks + 1, ws)) return s;
    write_run_chunks_kernel<<<grid(list.chunks, kThreads / 32), kThreads, 0, ws.stream>>>(
        curves, nodes, offsets, list, chunk_kept, points);
    ++ws.launches;
    return int(cudaGetLastError());
}

int row_runs(const Lines& curves, const Node* nodes, uint64_t count, uint64_t* row_runs_out,
             cudaStream_t stream, uint64_t* launches) {
    row_runs_kernel<<<grid(curves.rows + 1, kThreads), kThreads, 0, stream>>>(curves, nodes,
                                                                              count, row_runs_out);
    ++*launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::region_union::detail
