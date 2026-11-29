// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../io/filegdb_decode.h"
#include "segments/workspace.h"

namespace cugeo_geometry_cuda::filegdb {
// Assemble successfully decoded, closed, finite-XY polygon ring sequences.
// Input/output buffers are disjoint, borrowed through workspace.stream completion.
// Output capacities: input ring and vertex totals, at most input parts, and rows+1.
// Reorders whole rings without changing ordinates; NULL/EMPTY have zero members.
// Uses caller-owned Workspace scratch and synchronous count downloads. Returns
// CUDA errors; allocation failures retain the Workspace's classification.
// index_rings bounds each index allocation, not the admitted row/ring count.
//
// Containment refinement is bounded in outer-ring edges tested (each probe
// costs the outer ring's edge count and each index box tested one): one
// ring's tests across every index chunk at most limits.ring, all rings of
// one row together at most limits.row. Past either bound, exhausted is set,
// the output is unspecified and the call returns 0. The outcome does not
// depend on thread scheduling.
struct RefineLimits { uint64_t ring, row; };
int assemble_polygons(const Column&, const Counts* scanned, Output input, Counts total,
                      Output output, segments::Workspace&, uint64_t& parts, RefineLimits limits,
                      bool& exhausted, uint64_t index_rings = (uint64_t{1} << 31) - 1);
}
