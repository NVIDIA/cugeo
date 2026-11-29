// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the sequence of the buffer curve stages declared in
// geometry_buffer.h and the memory each holds: the gathered selected rows
// (buffer_rows.cu), per stored vertex and per ring (buffer_rings.cu:
// repeated points, ring facts, the curve slots of every part), per
// simplifier triple (buffer_simplify.cu), and per curve vertex and
// candidate point (buffer_points.cu). The gathered rows and ring facts are
// released once the slots are chosen, the simplified sequences once the
// candidates are written, the deduplicated sequences (the inverted-curve
// test reads them) and the candidates once the curves are.
// Does not own: the stages themselves or the per-item curve units
// (geometry/buffer_curve.cuh).
#include "buffer_internal.cuh"

#include <cmath>
#include <optional>

namespace cugeo_geometry_cuda::buffer {
namespace {

using namespace detail;

// Every row of `operand` and its first curve slot: that of its row of
// `source` (rank[row], or the row itself without a rank).
__global__ void row_curves_kernel(Source operand, Source source, const uint64_t* rank,
                                  uint64_t* row_curves, uint8_t* states) {
    const uint64_t rows = operand.s.column.rows;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        if (row < rows) states[row] = operand.state(row);
        const uint64_t at = rank ? rank[row] : row;
        uint64_t ring = at;
        if (source.s.region)
            ring = at == source.s.column.rows
                       ? source.s.column.rings
                       : source.s.column.part_rings[source.s.column.row_parts[
                             source.s.column.operand_rows.offset(at, false)]];
        row_curves[row] = 2 * ring;
    }
}

struct Shape {
    uint64_t rings, vertices;
};

Shape shape_of(const Operand& source) {
    if (source.region) return {source.column.rings, source.column.vertices};
    return {source.column.rows, source.column.rows};
}

// Repeated-point removal and the ring facts of a region source; the slots
// of every part.
int choose(const Operand& source, const Params& params, const Shape& shape,
           Point* deduplicated, Slot* slots, Workspace& workspace) {
    const cudaStream_t stream = workspace.stream;
    uint64_t* launches = &workspace.launches;
    Scope scope(workspace);
    RingFacts* facts = nullptr;
    if (source.region) {
        auto* position = scope.get<uint64_t>(shape.vertices + 1);
        auto* folds = scope.get<RingFold>(shape.rings);
        facts = scope.get<RingFacts>(shape.rings);
        int status = mark_repeats(source, shape.vertices, position, stream, launches);
        if (status == 0) status = exclusive_sum(position, shape.vertices + 1, workspace);
        if (status == 0)
            status = write_deduplicated(source, shape.vertices, position, deduplicated, stream,
                                        launches);
        Tails tails;
        if (status == 0)
            status = fold_rings(source, position, deduplicated, folds, tails, scope, workspace);
        if (status == 0)
            status = ring_facts(source, shape.rings, params.distance, position, deduplicated,
                                folds, tails, facts, stream, launches);
        if (status != 0) return status;
    }
    return choose_slots(source, params, facts, deduplicated, slots, stream, launches);
}

}  // namespace

int make_curves(const Operand& operand, const Params& params,
                Workspace& workspace, Curves& out) {
    out = {};
    out.rows = operand.column.rows;
    std::optional<Scope> rank_scope(std::in_place, workspace);
    std::optional<Scope> gathered_scope(std::in_place, workspace);
    Selected selected{};
    int status = select_rows(operand, *rank_scope, *gathered_scope, selected);
    if (status != 0) return status;
    const Operand& source = selected.operand;
    const auto shape = shape_of(source);
    out.curves = 2 * shape.rings;
    out.curve_points = static_cast<uint64_t*>(workspace.allocate(8 * (out.curves + 1)));
    out.row_curves = static_cast<uint64_t*>(workspace.allocate(8 * (out.rows + 1)));
    out.states = static_cast<uint8_t*>(workspace.allocate(out.rows ? out.rows : 1));
    row_curves_kernel<<<grid(out.rows + 1), kThreads, 0, workspace.stream>>>(
        Source{operand}, Source{source}, selected.rank, out.row_curves, out.states);
    ++workspace.launches;
    if ((status = int(cudaGetLastError())) != 0) return status;
    rank_scope.reset();

    Scope slot_scope(workspace);
    auto* slots = slot_scope.get<Slot>(out.curves);
    Scope deduplicated_scope(workspace);
    Point* deduplicated = source.region ? deduplicated_scope.get<Point>(shape.vertices) : nullptr;
    std::optional<Scope> simplified_scope(std::in_place, workspace);
    Point* simplified = source.region ? simplified_scope->get<Point>(2 * shape.vertices) : nullptr;
    if ((status = choose(source, params, shape, deduplicated, slots, workspace)) != 0) return status;
    gathered_scope.reset();
    if ((status = simplify_slots(slots, out.curves, deduplicated, simplified, workspace,
                                   &out.simplify_passes)) != 0)
        return status;
    Scope candidate_scope(workspace);
    Candidates candidates{};
    if ((status = write_candidates(params, slots, out.curves, deduplicated, simplified,
                                   candidates, candidate_scope)) != 0)
        return status;
    simplified_scope.reset();
    return write_curves(params, slots, out.curves, candidates, deduplicated, out.curve_points,
                        &out.xy, &out.points, workspace);
}

void release_curves(Curves& curves, Workspace& workspace) {
    for (void* p : {static_cast<void*>(curves.xy), static_cast<void*>(curves.curve_points),
                    static_cast<void*>(curves.row_curves), static_cast<void*>(curves.states)})
        if (p != nullptr) workspace.release(p);
    curves = {};
}

}  // namespace cugeo_geometry_cuda::buffer
