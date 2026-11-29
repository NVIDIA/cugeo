// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the out-of-line segment primitives of primitives.cuh (the in-place
// exclusive sum of offsets), compiled once for every pass that scans.
// Does not own: the passes that call them.
#include "primitives.cuh"

namespace cugeo_geometry_cuda::segments {

int exclusive_sum(uint64_t* values, uint64_t items, Workspace& workspace) {
    return cub_call(workspace, [&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, values, values, int64_t(items),
                                             workspace.stream);
    });
}

int exclusive_sum(uint64_t* values, uint64_t items, Workspace& workspace, uint64_t& last) {
    const int status = exclusive_sum(values, items, workspace);
    if (status != 0) return status;
    workspace.download(&last, values + items - 1, sizeof(uint64_t));
    return 0;
}

}  // namespace cugeo_geometry_cuda::segments
