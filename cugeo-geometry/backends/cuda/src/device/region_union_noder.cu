// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: FloatingNoder (region_union_noder.cuh): the sequence of the noding
// passes on the workspace's stream, the strategy's intersections (tree
// pairs or block pairs) and the curve endpoints sorted into node order
// and made unique, collapsed vertices added and sorted again, then the
// curves split at the nodes into noded edges.
// Does not own: the passes (region_union_noding.cu), the validation and
// certification (region_union_certify.cu) or the index
// (region_union_index.cu).
#include "region_union_noder.cuh"

#include "segments/readback.h"
#include "region_union_tolerance.cuh"
#include "region_union_snap.cuh"

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

// The nodes sorted in node order and made unique, into `unique`
// (allocated in `scope`); their number into *unique_count (device).
int sort_unique(Node* nodes, uint64_t count, Scope& scope, uint64_t* unique_count,
                Node*& unique) {
    Workspace& ws = scope.workspace();
    unique = scope.get<Node>(count);
    if (int s = sort_nodes(nodes, count, ws)) return s;
    return segments::select_unique(nodes, count, unique, unique_count, ws);
}

}  // namespace

// The nodes of every segment pair of a row whose boxes overlap, in
// nodes[0, count), followed by room for the 2 endpoint nodes of each curve:
// through the rows' segment trees, or, for kBlocks and for curves of at
// most block_points_ points (few blocks per row, no tree to build), over
// every two overlapping blocks of a row.
int FloatingNoder::intersections(const Lines& curves, uint8_t* proper, Scope& noding,
                                 Node*& nodes, uint64_t& count) const {
    Workspace& ws = noding.workspace();
    const Crossings crossings{crossing_, proper};
    if (strategy_ == NodingStrategy::kTree && curves.points > block_points_) {
        SegmentIndex index;
        if (int s = build_segment_index(curves, noding, index)) return s;
        if (!index.usable) return int(cudaErrorInvalidValue);  // over Options::max_points
        return tree_intersections(curves, index, chunk_pairs_, crossings, 2 * curves.lines,
                                  noding, nodes, count);
    }
    RowBlocks blocks;
    if (int s = row_blocks(curves, noding, blocks)) return s;
    auto* lanes = noding.get<uint64_t>(32 * blocks.count + 1);
    if (int s = count_intersections(curves, blocks.blocks, blocks.count, crossings, lanes,
                                    ws.stream, &ws.launches))
        return s;
    if (int s = exclusive_sum(lanes, 32 * blocks.count + 1, ws, count)) return s;
    nodes = noding.get<Node>(count + 2 * curves.lines);
    return write_intersections(curves, blocks.blocks, blocks.count, crossing_, lanes, nodes,
                               ws.stream, &ws.launches);
}

namespace {

template <class Find>
int split_edges(const Lines& curves, const CoordinateFrame& frame, Scope& keep,
                 NodedEdges& out, Find&& find) {
    Workspace& ws = keep.workspace();
    const auto stream = ws.stream;
    // The unique nodes outlive the intersections' scope, until the split.
    Scope nodes(ws);
    // Word 0: the unique nodes; word 1: the collapsed vertices among them;
    // word 2: the split's points as if none collapsed; read together.
    segments::Readback read(ws);
    Node* unique = nullptr;
    uint64_t node_count = 0, points = 0, collapsed = 0;
    uint64_t* offsets = nullptr;
    {
        Scope noding(ws);
        Node* found = nullptr;
        uint64_t crossings = 0;
        if (int s = find(noding, found, crossings)) return s;
        if (int s = write_endpoints(curves, found + crossings, stream, &ws.launches)) return s;
        const uint64_t bound = crossings + 2 * curves.lines;
        if (int s = sort_unique(found, bound, nodes, read.word(0), unique)) return s;
        // Collapsed nodes, counted over the unique nodes
        // whose number is still on the device.
        if (int s = read.fill(1, 1, 0)) return s;
        if (int s = collapsed_nodes(curves, unique, bound, read.word(0), read.word(1), nullptr,
                                    stream, &ws.launches))
            return s;
        // The split's counts over the unique nodes as they are, which is the
        // split when no vertex collapses (the common case), so that its total
        // comes with the counts above. They take the sorted nodes' memory,
        // dead once made unique (bound + 1 words in 4 * bound; the entries
        // past the unique nodes are 0), so they cost no memory of their own.
        auto* split = bound ? reinterpret_cast<uint64_t*>(found) : noding.get<uint64_t>(1);
        if (int s = count_runs(curves, unique, bound, read.word(0), split, ws))
            return s;
        if (int s = exclusive_sum(split, bound + 1, ws)) return s;
        if (int s = read.copy(2, split + bound)) return s;
        read.fetch();
        node_count = read[0];
        collapsed = read[1];
        points = read[2];
        // Kept when nothing collapsed. The copy holds node_count + 1 words,
        // less than the merge sort's key buffer (bound nodes), which the
        // fetch has released, so the noding stage's peak does not grow.
        if (!collapsed) {
            offsets = keep.get<uint64_t>(node_count + 1);
            if (auto e = cudaMemcpyAsync(offsets, split, (node_count + 1) * sizeof(uint64_t),
                                         cudaMemcpyDeviceToDevice, stream);
                e != cudaSuccess)
                return int(e);
        }
    }
    if (collapsed) {
        // The collapsed vertices added and the nodes sorted again: the split
        // counted over them.
        const uint64_t merged = node_count + collapsed;
        auto* all = nodes.get<Node>(merged);
        if (auto e = cudaMemcpyAsync(all, unique, node_count * sizeof(Node),
                                     cudaMemcpyDeviceToDevice, stream);
            e != cudaSuccess)
            return int(e);
        if (int s = read.fill(1, 1, 0)) return s;
        if (int s = collapsed_nodes(curves, unique, node_count, nullptr, read.word(1),
                                    all + node_count, stream, &ws.launches))
            return s;
        if (int s = sort_unique(all, merged, nodes, read.word(0), unique)) return s;
        read.fetch();
        node_count = read[0];
        offsets = keep.get<uint64_t>(node_count + 1);
        if (int s = count_runs(curves, unique, node_count, nullptr, offsets, ws))
            return s;
        if (int s = exclusive_sum(offsets, node_count + 1, ws, points)) return s;
    }
    // The split: edge k between nodes k and k + 1 of one curve.
    auto* xy = keep.get<Point>(points);
    out.run_curve = keep.get<uint64_t>(node_count);
    auto* row_lines = keep.get<uint64_t>(curves.rows + 1);
    auto* line_of = keep.get<uint64_t>(points);
    if (int s = write_runs(curves, unique, node_count, offsets, xy, out.run_curve, ws))
        return s;
    if (int s = row_runs(curves, unique, node_count, row_lines, stream, &ws.launches)) return s;
    if (int s = assign_lines(offsets, node_count, points, line_of, stream, &ws.launches))
        return s;
    out.runs = {xy, offsets, row_lines, line_of, curves.rows, node_count, points, curves.states};
    out.frame = frame;
    return 0;
}

}  // namespace

int FloatingNoder::node(const Lines& curves, const CoordinateFrame& frame, Scope& keep,
                         NodedEdges& out, uint8_t* proper) const {
    return split_edges(curves, frame, keep, out,
        [&](Scope& noding, Node*& nodes, uint64_t& count) {
            return intersections(curves, proper, noding, nodes, count);
        });
}

int FloatingNoder::node_tolerance(const Lines& curves, const double* tolerance, Failures failures,
                                   Scope& keep, NodedEdges& out) const {
    Workspace& ws = keep.workspace();
    Scope prepared(ws);
    auto representatives = std::make_unique<Scope>(ws);
    Lines numeric{}, snapped{};
    tolerance_detail::Representatives reps;
    if (int s = tolerance_detail::numeric_input(curves, tolerance, failures, prepared, numeric, options_)) return s;
    if (int s = tolerance_detail::prepare_vertices(numeric, tolerance, prepared,
                                                   *representatives, snapped, reps, options_)) return s;
    return split_edges(snapped, {}, keep, out,
        [&](Scope& noding, Node*& nodes, uint64_t& count) {
            const int status = tolerance_detail::intersections(snapped, tolerance, failures, reps,
                                                               noding, nodes, count, options_);
            representatives.reset();
            return status;
        });
}

int SnapRounder::node_decimal(const Lines& curves, const double* scale, Failures failures,
                              Scope& keep, NodedEdges& out) const {
    Workspace& ws = keep.workspace();
    Scope prepared(ws);
    auto* owned = keep.get<double>(curves.rows);
    auto* nearness = prepared.get<double>(curves.rows);
    if (int s = decimal_frames(curves, scale, owned, nearness, ws, options_)) return s;
    Lines numeric{}, rounded{};
    if (int s = tolerance_detail::numeric_input(curves, nearness, failures, prepared, numeric, options_)) return s;
    Node* found = nullptr;
    uint64_t found_count = 0;
    if (int s = decimal_snap(numeric, scale, nearness, failures, prepared,
                              rounded, found, found_count, options_)) return s;
    return split_edges(rounded, {nullptr, owned}, keep, out,
        [&](Scope&, Node*& nodes, uint64_t& count) {
            nodes = found;
            count = found_count;
            return 0;
        });
}

}  // namespace cugeo_geometry_cuda::region_union::detail
