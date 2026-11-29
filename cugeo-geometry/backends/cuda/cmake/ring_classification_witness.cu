// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "cugeo/geometry/cuda/device/ring_classification.cuh"

struct RingVertices {
    const double2* coordinates;
    __device__ double2 operator()(uint64_t i) const { return coordinates[i]; }
};

__global__ void ring_classification_witness(const double2* coordinates, uint64_t count,
                                          cugeo::geometry::cuda::device::PointLocation* result) {
    *result = cugeo::geometry::cuda::device::classify_ring_binary64(count, RingVertices{coordinates}, 0, 0);
}
