// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the device evaluation of the closure-demand rows (distance::rows on
// hand-built columns, one warp per case) and of the orientation filter
// region_region::certain, for the host checks in traversal_policy.cu.
// Does not own: the cases or their grading (traversal_policy.cu).

#include "traversal_policy_harness.cuh"

__global__ void evaluate_closure(const ClosureCase* cases, ClosureResult* results) {
    const ClosureCase& c = cases[blockIdx.x];
    const double value = cugeo_geometry_cuda::distance::rows(c.left, c.left_row, c.right, c.right_row,
                                               {c.stop, c.prune}, threadIdx.x & 31u);
    if (threadIdx.x == 0) results[blockIdx.x].value = value;
}

__global__ void evaluate_certain(const double* o, const double* b, uint8_t* accepted,
                                 unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) accepted[i] = cugeo_geometry_cuda::geometry::region_region::certain(o[i], b[i]);
}
