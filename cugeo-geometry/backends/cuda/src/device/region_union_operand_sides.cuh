// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "region_union_noder.cuh"

namespace cugeo_geometry_cuda::region_union::detail {

struct Star;

constexpr int8_t kUnknownLocation = -1;

// One operand's label on a representative noded edge. delta is the sum of
// its signed coincident ring contributions, in that edge's direction.
// Locations are exterior (0), interior (1), or unknown during labelling.
struct OperandSide {
    long long delta = 0;
    int8_t left = kUnknownLocation, right = kUnknownLocation, line = kUnknownLocation;
    uint8_t present = 0, hole = 1;
};

// Two labels per noded edge, allocated in the caller's scope. copy_of maps
// every nonempty edge to its representative; sense is its relative direction.
struct OperandSides {
    OperandSide* sides = nullptr;
    uint64_t* copy_of = nullptr;
    int8_t* sense = nullptr;
};

// Propagate known operand line/collapse locations across incident unknown
// edges, using the first eligible source edge when seeds disagree. Stars contain
// representative ends grouped by node; runs and labels share their edge IDs.
// Allocations and all queued uses belong to scope's stream and lifetime.
int propagate_operand_lines(const Star* stars, uint64_t count, const Lines& runs,
                              OperandSides labels, Scope& scope);

// Label and select the union's sides. source is the current attempt's input
// in world coordinates; edges carries its noded coordinates and frame.
// Operand partition and ring roles refer to source's curves. All allocations
// use scope's Workspace. Failure recording and stream ordering match the
// weighted depth passes. Labels remain valid for scope's lifetime.
int probe_operand_sides(const Curves& input, const Lines& source, const NodedEdges& edges,
                        const OperandLayout& operands, const Options& options, Scope& scope,
                        OperandSides& labels, int8_t* direction, int8_t* depths,
                        Failures failure);

// row_lines[row] = the row's union result lines in probed labels, for every
// row of runs (a CUB segmented sum over runs.row_lines): ST_Union emits
// one line per noded edge that is a collapse of an operand, on neither
// operand's boundary and in neither operand's interior. A NULL or failed
// row's count is unspecified. Queued on ws's stream while labels live.
int count_result_lines(const Lines& runs, const OperandSides& labels, uint32_t* row_lines,
                       Workspace& ws);

}  // namespace cugeo_geometry_cuda::region_union::detail
