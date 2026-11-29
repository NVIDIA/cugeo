// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_union_operand_sides.cuh"
#include "region_union_stars.cuh"

#include "../geometry/grid_predicates.cuh"

#include <cub/device/device_segmented_reduce.cuh>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

namespace planar = geometry::planar;
constexpr unsigned kFull = 0xffffffffu;

struct NonemptyEdge {
    Lines runs;
    const uint8_t* states;
    const uint32_t* status;
    __device__ bool operator()(uint64_t k) const {
        return runs.line_points[k + 1] - runs.line_points[k] >= 2 &&
               (!states || states[runs.row_of(k)] != 0) && status[runs.row_of(k)] == kRowOk;
    }
};

struct RepresentativeEnd {
    const Star* stars;
    const uint64_t* copy_of;
    __device__ bool operator()(uint64_t i) const {
        return copy_of[stars[i].run()] == stars[i].run();
    }
};

__device__ bool less(Point a, Point b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

__device__ bool canonical(const Lines& runs, const Star& s) {
    const uint64_t begin = runs.line_points[s.run()], end = runs.line_points[s.run() + 1];
    const Point a = runs.xy[begin], b = runs.xy[end - 1];
    const bool forward = planar::same(a, b) ? less(runs.xy[begin + 1], runs.xy[end - 2])
                                         : less(a, b);
    return forward != bool(s.in());
}

__global__ void wanted_kernel(Lines source, const uint8_t* states, const uint32_t* status,
                              uint8_t* wanted) {
    for (uint64_t c = segments::thread_index(); c < source.lines; c += segments::thread_count())
        wanted[c] = (!states || states[source.row_of(c)] != 0) &&
                    status[source.row_of(c)] == kRowOk;
}

struct CurveRing {
    const Point* points;
    __device__ Point operator[](uint64_t i) const { return points[i]; }
};

__global__ void delta_kernel(Lines source, const uint8_t* wanted, const segments::Peak* peak,
                              const RingRole* role, int8_t* delta) {
    for (uint64_t c = segments::thread_index(); c < source.lines; c += segments::thread_count()) {
        if (!wanted[c]) { delta[c] = 0; continue; }
        const auto begin = source.line_points[c], size = source.line_points[c + 1] - begin;
        const bool ccw = size >= 4 && segments::counterclockwise_from(
            CurveRing{source.xy + begin}, size, peak[c], begin);
        const int shell_delta = ccw ? -1 : 1;
        delta[c] = int8_t(role[c] == RingRole::kHole ? -shell_delta : shell_delta);
    }
}

__global__ void init_kernel(uint64_t edges, OperandSides out) {
    for (uint64_t k = segments::thread_index(); k < edges; k += segments::thread_count()) {
        out.sides[2 * k] = OperandSide{};
        out.sides[2 * k + 1] = OperandSide{};
        out.copy_of[k] = kNone64;
        out.sense[k] = 0;
    }
}

// Each equal-direction group is visited once. Proper noding makes its first
// segment identical in every copy; a shorter overlapping edge requires a
// further noding attempt. Only the canonical end writes the edge's labels.
__global__ void merge_kernel(Lines runs, const uint64_t* run_curve, const Star* stars,
                              uint64_t count, OperandLayout operands, const int8_t* delta,
                              OperandSides out, uint32_t* row_operands, Failures failure) {
    for (uint64_t i = segments::thread_index(); i < count; i += segments::thread_count()) {
        if (i && same_node(stars[i - 1], stars[i]) &&
            compare_direction<Composition::kOperandSides>(stars[i - 1], stars[i]) == 0) continue;
        if (!canonical(runs, stars[i])) continue;
        uint64_t end = i + 1, representative = stars[i].run();
        uint32_t representative_in = stars[i].in();
        OperandSide merged[2];
        while (end < count && same_node(stars[i], stars[end]) &&
               compare_direction<Composition::kOperandSides>(stars[i], stars[end]) == 0) ++end;
        for (uint64_t j = i; j < end; ++j) {
            const Star s = stars[j];
            if (s.next_x != stars[i].next_x || s.next_y != stars[i].next_y ||
                !canonical(runs, s)) {
                fail(failure, s.row, kNodingMismatch);
                continue;
            }
            const uint64_t c = run_curve[s.run()];
            const unsigned operand = c >= operands.middle[s.row];
            merged[operand].delta += s.in() ? -delta[c] : delta[c];
            merged[operand].present = 1;
            merged[operand].hole &= operands.role[c] == RingRole::kHole;
            if (s.run() < representative) {
                representative = s.run();
                representative_in = s.in();
            }
        }
        for (unsigned operand = 0; operand < 2; ++operand) {
            auto label = merged[operand];
            if (representative_in) label.delta = -label.delta;
            if (label.delta) {
                label.left = label.delta < 0;
                label.right = label.delta > 0;
            }
            out.sides[2 * representative + operand] = label;
            if (label.present) atomicOr(row_operands + stars[i].row, 1u << operand);
        }
        for (uint64_t j = i; j < end; ++j) {
            out.copy_of[stars[j].run()] = representative;
            out.sense[stars[j].run()] = stars[j].in() == representative_in ? 1 : -1;
        }
    }
}

__global__ void gather_stars_kernel(const Star* source, const uint64_t* at,
                                     uint64_t count, Star* out) {
    for (uint64_t i = segments::thread_index(); i < count; i += segments::thread_count())
        out[i] = source[at[i]];
}

__device__ bool node_start(const Star* stars, uint64_t i) {
    return i == 0 || !same_node(stars[i - 1], stars[i]);
}

__global__ void node_locations_kernel(const Star* stars, uint64_t count, OperandSides labels,
                                       int8_t* endpoint, Failures failure) {
    for (uint64_t begin = segments::thread_index(); begin < count;
         begin += segments::thread_count()) {
        if (!node_start(stars, begin)) continue;
        uint64_t end = begin + 1;
        while (end < count && same_node(stars[begin], stars[end])) ++end;
        if (end - begin == 1) continue;
        uint64_t anchor = begin;
        for (uint64_t j = begin + 1; j < end; ++j)
            if (stars[j].run_in < stars[anchor].run_in) anchor = j;
        for (unsigned operand = 0; operand < 2; ++operand) {
            uint64_t seed = anchor, searched = 0;
            while (searched < end - begin &&
                   !labels.sides[2 * stars[seed].run() + operand].delta) {
                seed = seed + 1 == end ? begin : seed + 1;
                ++searched;
            }
            if (searched == end - begin) continue;
            const Star first = stars[seed];
            const auto initial = labels.sides[2 * first.run() + operand];
            int8_t location = first.in() ? initial.left : initial.right;
            for (uint64_t step = 0; step < end - begin; ++step) {
                const uint64_t j = begin + (seed - begin + step) % (end - begin);
                const Star s = stars[j];
                const auto label = labels.sides[2 * s.run() + operand];
                if (label.delta) {
                    const int8_t right = s.in() ? label.left : label.right;
                    if (right != location) fail(failure, s.row, kInvalidOperand);
                    location = s.in() ? label.right : label.left;
                } else {
                    endpoint[4 * s.run() + 2 * s.in() + operand] = location;
                }
            }
        }
    }
}

__global__ void endpoint_locations_kernel(uint64_t edges, OperandSides labels,
                                           const int8_t* endpoint, Lines runs, Failures failure) {
    for (uint64_t k = segments::thread_index(); k < edges; k += segments::thread_count()) {
        if (labels.copy_of[k] != k) continue;
        for (unsigned operand = 0; operand < 2; ++operand) {
            auto& label = labels.sides[2 * k + operand];
            if (label.delta) continue;
            const auto out = endpoint[4 * k + operand], in = endpoint[4 * k + 2 + operand];
            if (out != kUnknownLocation && in != kUnknownLocation && out != in)
                fail(failure, runs.row_of(k), kInvalidOperand);
            label.line = out != kUnknownLocation ? out : in;
        }
    }
}

__device__ uint64_t load(const uint64_t* p) {
    return atomicAdd(reinterpret_cast<unsigned long long*>(const_cast<uint64_t*>(p)), 0ull);
}

__device__ uint64_t root_of(uint64_t k, const uint64_t* parent) {
    for (;;) {
        const auto next = load(parent + k);
        if (next == k) return k;
        k = next;
    }
}

__device__ void join(uint64_t a, uint64_t b, uint64_t* parent) {
    for (;;) {
        a = root_of(a, parent);
        b = root_of(b, parent);
        if (a == b) return;
        const uint64_t low = min(a, b), high = max(a, b);
        if (atomicCAS(reinterpret_cast<unsigned long long*>(parent + high), high, low) == high)
            return;
    }
}

__global__ void parents_kernel(uint64_t edges, OperandSides labels, unsigned operand,
                                uint64_t* parent) {
    for (uint64_t k = segments::thread_index(); k < edges; k += segments::thread_count()) {
        const auto label = labels.sides[2 * k + operand];
        parent[k] = labels.copy_of[k] == k && !label.delta && label.line == kUnknownLocation
                      ? k : kNone64;
    }
}

__global__ void join_nodes_kernel(const Star* stars, uint64_t count, uint64_t* parent) {
    for (uint64_t begin = segments::thread_index(); begin < count;
         begin += segments::thread_count()) {
        if (!node_start(stars, begin)) continue;
        uint64_t anchor = kNone64;
        for (uint64_t j = begin; j < count && same_node(stars[begin], stars[j]); ++j) {
            const auto k = stars[j].run();
            if (load(parent + k) == kNone64) continue;
            if (anchor == kNone64) anchor = k;
            else join(anchor, k, parent);
        }
    }
}

__global__ void compress_kernel(uint64_t count, uint64_t* parent) {
    for (uint64_t k = segments::thread_index(); k < count; k += segments::thread_count()) {
        const auto p = load(parent + k);
        if (p != kNone64)
            atomicExch(reinterpret_cast<unsigned long long*>(parent + k), load(parent + p));
    }
}

__global__ void component_seeds_kernel(const Star* stars, uint64_t count, OperandSides labels,
                                        unsigned operand, const uint64_t* parent,
                                        uint64_t* seeds) {
    for (uint64_t begin = segments::thread_index(); begin < count;
         begin += segments::thread_count()) {
        if (!node_start(stars, begin)) continue;
        uint64_t seed = kNone64;
        uint64_t end = begin;
        for (; end < count && same_node(stars[begin], stars[end]); ++end) {
            const auto k = stars[end].run();
            const auto label = labels.sides[2 * k + operand];
            if (label.present && !label.delta && label.line != kUnknownLocation)
                seed = min(seed, uint64_t(k));
        }
        if (seed == kNone64) continue;
        for (uint64_t j = begin; j < end; ++j) {
            const auto k = stars[j].run();
            if (parent[k] != kNone64)
                atomicMin(reinterpret_cast<unsigned long long*>(seeds + parent[k]),
                          static_cast<unsigned long long>(seed));
        }
    }
}

__global__ void linear_locations_kernel(Lines runs, unsigned operand, OperandSides labels,
                                         const uint64_t* parent, const uint64_t* seeds) {
    for (uint64_t k = segments::thread_index(); k < runs.lines; k += segments::thread_count()) {
        if (parent[k] == kNone64) continue;
        const auto seed = seeds[parent[k]];
        if (seed != kNone64)
            labels.sides[2 * k + operand].line = labels.sides[2 * seed + operand].line;
    }
}

__global__ void collapse_locations_kernel(uint64_t count, OperandSides labels) {
    for (uint64_t k = segments::thread_index(); k < count; k += segments::thread_count()) {
        if (labels.copy_of[k] != k) continue;
        for (unsigned operand = 0; operand < 2; ++operand) {
            auto& label = labels.sides[2 * k + operand];
            if (label.present && !label.delta && label.line == kUnknownLocation)
                label.line = label.hole ? 1 : 0;
        }
    }
}

__device__ bool locate(const Lines& source, const SegmentIndex& index,
                        const RowBlocks& blocks, bool tree, OperandLayout operands,
                        uint64_t row, unsigned operand, Point p, unsigned lane,
                        uint32_t* open) {
    planar::RayCrossings counter;
    auto visit = [&](uint64_t v) {
        const uint64_t curve = source.line_of[v];
        if (unsigned(curve >= operands.middle[row]) == operand)
            counter.add(source.xy[v], source.xy[v + 1], p);
    };
    if (tree) {
        const Box ray = relative_box(index.row_origin[row], p.x, p.y, INFINITY, p.y);
        for_each_segment_warp(index, row, [&](const Box& box) { return box_meets(ray, box); },
            [&](uint32_t, uint32_t v) { visit(v); }, open, lane);
    } else {
        for (uint64_t b = blocks.row_blocks[row]; b < blocks.row_blocks[row + 1]; ++b) {
            const auto block = blocks.blocks[b];
            if (block.max_x < p.x || block.min_y > p.y || block.max_y < p.y) continue;
            const auto v = block.first + lane;
            if (lane < block.count && source.segment(v)) visit(v);
        }
    }
    const bool on = __any_sync(kFull, counter.on);
    unsigned crossings = counter.crossings;
    for (unsigned offset = 16; offset; offset >>= 1)
        crossings += __shfl_xor_sync(kFull, crossings, offset);
    return on || (crossings & 1u);
}

__global__ void disconnected_kernel(Lines source, NodedEdges edges, SegmentIndex index,
                                     RowBlocks blocks, OperandLayout operands, Options options,
                                     const uint32_t* row_operands, OperandSides labels) {
    __shared__ uint32_t open_nodes[kThreads / 32][64];
    const unsigned lane = threadIdx.x & 31;
    const auto& runs = edges.runs;
    for (uint64_t k = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         k < runs.lines; k += (uint64_t(gridDim.x) * blockDim.x) >> 5) {
        if (labels.copy_of[k] != k) continue;
        const auto row = runs.row_of(k);
        const auto begin = runs.line_points[k], end = runs.line_points[k + 1];
        const auto a = edges.frame.world(runs.xy[begin], row);
        const auto b = edges.frame.world(runs.xy[end - 1], row);
        const bool tree = index.usable && options.depth != DepthStrategy::kBlockRays &&
            runs.line_points[runs.row_lines[row + 1]] - runs.row_point_begin(row) >
                options.ray_row_points;
        for (unsigned operand = 0; operand < 2; ++operand) {
            const auto label = labels.sides[2 * k + operand];
            if (label.delta || label.line != kUnknownLocation) continue;
            bool inside = false;
            if (row_operands[row] & (1u << operand)) {
                const bool first = locate(source, index, blocks, tree, operands, row, operand,
                    a, lane, open_nodes[threadIdx.x >> 5]);
                const bool last = locate(source, index, blocks, tree, operands, row, operand,
                    b, lane, open_nodes[threadIdx.x >> 5]);
                inside = first && last;
            }
            if (lane == 0) labels.sides[2 * k + operand].line = inside;
        }
    }
}

__global__ void directions_kernel(uint64_t count, OperandSides labels, int8_t* direction,
                                   int8_t* depths) {
    for (uint64_t k = segments::thread_index(); k < count; k += segments::thread_count()) {
        const auto rep = labels.copy_of[k];
        direction[k] = 0;
        int8_t left = 0, right = 0;
        if (rep != kNone64) {
            const auto a = labels.sides[2 * rep], b = labels.sides[2 * rep + 1];
            left = (a.delta ? a.left : a.line) == 1 || (b.delta ? b.left : b.line) == 1;
            right = (a.delta ? a.right : a.line) == 1 || (b.delta ? b.right : b.line) == 1;
            if (labels.sense[k] < 0) { const auto t = left; left = right; right = t; }
            if (rep == k && (a.delta || b.delta)) direction[k] = int8_t(right - left);
        }
        if (depths) { depths[2 * k] = left; depths[2 * k + 1] = right; }
    }
}

struct ResultLine {
    OperandSides labels;
    __device__ uint32_t operator()(uint64_t k) const {
        if (labels.copy_of[k] != k) return 0;
        const auto a = labels.sides[2 * k], b = labels.sides[2 * k + 1];
        return !a.delta && !b.delta && a.line != 1 && b.line != 1;
    }
};

int launched(Workspace& ws) { ++ws.launches; return int(cudaGetLastError()); }

}  // namespace

int count_result_lines(const Lines& runs, const OperandSides& labels, uint32_t* row_lines,
                       Workspace& ws) {
    if (!runs.rows) return 0;
    const auto lines = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                     ResultLine{labels});
    return segments::cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceSegmentedReduce::Sum(temp, bytes, lines, row_lines,
            int64_t(runs.rows), runs.row_lines, runs.row_lines + 1, ws.stream);
    });
}

int propagate_operand_lines(const Star* stars, uint64_t count, const Lines& runs,
                              OperandSides labels, Scope& scope) {
    auto& ws = scope.workspace();
    const auto edges = runs.lines;
    auto* parent = scope.get<uint64_t>(edges);
    auto* seeds = scope.get<uint64_t>(edges);
    for (unsigned operand = 0; operand < 2; ++operand) {
        parents_kernel<<<grid(edges), kThreads, 0, ws.stream>>>(edges, labels, operand, parent);
        if (int s = launched(ws)) return s;
        join_nodes_kernel<<<grid(count), kThreads, 0, ws.stream>>>(stars, count, parent);
        if (int s = launched(ws)) return s;
        for (uint64_t span = 1; span < edges; span <<= 1) {
            compress_kernel<<<grid(edges), kThreads, 0, ws.stream>>>(edges, parent);
            if (int s = launched(ws)) return s;
        }
        if (auto e = cudaMemsetAsync(seeds, 0xff, edges * sizeof(uint64_t), ws.stream);
            e != cudaSuccess) return int(e);
        component_seeds_kernel<<<grid(count), kThreads, 0, ws.stream>>>(
            stars, count, labels, operand, parent, seeds);
        if (int s = launched(ws)) return s;
        linear_locations_kernel<<<grid(edges), kThreads, 0, ws.stream>>>(
            runs, operand, labels, parent, seeds);
        if (int s = launched(ws)) return s;
    }
    return 0;
}

namespace {

struct Facts {
    segments::RingFacts facts;
    Workspace& ws;
    ~Facts() { segments::release(facts, ws); }
};

}  // namespace

int probe_operand_sides(const Curves& input, const Lines& source, const NodedEdges& edges,
                        const OperandLayout& operands, const Options& options, Scope& scope,
                        OperandSides& labels, int8_t* direction, int8_t* depths,
                        Failures failure) {
    auto& ws = scope.workspace();
    const auto& runs = edges.runs;
    if (!runs.lines) return 0;
    labels = {scope.get<OperandSide>(2 * runs.lines), scope.get<uint64_t>(runs.lines),
              scope.get<int8_t>(runs.lines)};
    init_kernel<<<grid(runs.lines), kThreads, 0, ws.stream>>>(runs.lines, labels);
    if (int s = launched(ws)) return s;
    auto* list = scope.get<uint64_t>(runs.lines);
    auto* word = scope.get<uint64_t>(1);
    uint64_t count = 0;
    if (int s = segments::select_indices(runs.lines, NonemptyEdge{runs, input.states, failure.row_status},
                                         list, word, ws, count)) return s;
    if (!count) {
        if (auto e = cudaMemsetAsync(direction, 0, runs.lines, ws.stream); e != cudaSuccess)
            return int(e);
        return depths ? int(cudaMemsetAsync(depths, 0, 2 * runs.lines, ws.stream)) : 0;
    }
    auto* delta = scope.get<int8_t>(source.lines);
    auto* row_operands = scope.get<uint32_t>(source.rows);
    if (auto e = cudaMemsetAsync(row_operands, 0, source.rows * sizeof(uint32_t), ws.stream);
        e != cudaSuccess) return int(e);
    {
        Scope facts_scope(ws);
        auto* wanted = facts_scope.get<uint8_t>(source.lines);
        wanted_kernel<<<grid(source.lines), kThreads, 0, ws.stream>>>(
            source, input.states, failure.row_status, wanted);
        if (int s = launched(ws)) return s;
        Facts facts{{}, ws};
        facts.facts.rings = source.lines;
        const segments::RingColumn column{reinterpret_cast<const double*>(source.xy),
                                           source.line_points, source.lines, 2};
        if (int s = segments::ring_chunks(column, wanted, facts.facts, ws, &ws.launches)) return s;
        facts.facts.chunks = source.points / segments::kChunkPoints + source.lines;
        if (int s = segments::ring_chunk_facts(column, segments::empty_box(), facts.facts, ws,
                                               &ws.launches, segments::Extent::kBoxes)) return s;
        delta_kernel<<<grid(source.lines), kThreads, 0, ws.stream>>>(source, wanted,
            facts.facts.peak, operands.role, delta);
        if (int s = launched(ws)) return s;
    }
    Star* stars = scope.get<Star>(2 * count);
    uint64_t ends = 0;
    const uint64_t chunk_runs = options.sector_chunk_runs ? options.sector_chunk_runs : 1;
    for (uint64_t begin = 0; begin < count;) {
        uint64_t end = count;
        if (count - begin > chunk_runs)
            if (int s = star_chunk_end(runs, list, count, begin + chunk_runs, word, ws, end)) return s;
        Scope merging(ws);
        Star* all = nullptr;
        const uint64_t span = end - begin;
        if (int s = sort_stars(runs, list + begin, span, Composition::kOperandSides,
                                merging, ws, all)) return s;
        merge_kernel<<<grid(2 * span), kThreads, 0, ws.stream>>>(runs, edges.run_curve, all,
            2 * span, operands, delta, labels, row_operands, failure);
        if (int s = launched(ws)) return s;
        auto* at = merging.get<uint64_t>(2 * span);
        uint64_t kept = 0;
        if (int s = segments::select_indices(2 * span, RepresentativeEnd{all, labels.copy_of},
                                             at, word, ws, kept)) return s;
        if (kept) {
            gather_stars_kernel<<<grid(kept), kThreads, 0, ws.stream>>>(all, at, kept, stars + ends);
            if (int s = launched(ws)) return s;
        }
        ends += kept;
        begin = end;
    }
    if (ends) {
        auto* endpoint = scope.get<int8_t>(4 * runs.lines);
        if (auto e = cudaMemsetAsync(endpoint, 0xff, 4 * runs.lines, ws.stream); e != cudaSuccess)
            return int(e);
        node_locations_kernel<<<grid(ends), kThreads, 0, ws.stream>>>(stars, ends, labels,
                                                                      endpoint, failure);
        if (int s = launched(ws)) return s;
        endpoint_locations_kernel<<<grid(runs.lines), kThreads, 0, ws.stream>>>(
            runs.lines, labels, endpoint, runs, failure);
        if (int s = launched(ws)) return s;
        {
            Scope linear(ws);
            if (int s = propagate_operand_lines(stars, ends, runs, labels, linear)) return s;
        }
        collapse_locations_kernel<<<grid(runs.lines), kThreads, 0, ws.stream>>>(runs.lines, labels);
        if (int s = launched(ws)) return s;
        {
            Scope linear(ws);
            if (int s = propagate_operand_lines(stars, ends, runs, labels, linear)) return s;
        }
        {
            Scope location(ws);
            SegmentIndex index;
            RowBlocks blocks;
            if (options.depth != DepthStrategy::kBlockRays && source.points > options.ray_row_points)
                if (int s = build_segment_index(source, location, index)) return s;
            if (int s = row_blocks(source, location, blocks)) return s;
            disconnected_kernel<<<grid(runs.lines, kThreads / 32), kThreads, 0, ws.stream>>>(
                source, edges, index, blocks, operands, options, row_operands, labels);
            if (int s = launched(ws)) return s;
        }
    }
    directions_kernel<<<grid(runs.lines), kThreads, 0, ws.stream>>>(runs.lines, labels,
                                                                    direction, depths);
    return launched(ws);
}

}  // namespace cugeo_geometry_cuda::region_union::detail
