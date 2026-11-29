// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace cugeo_geometry_cuda::geography {
__device__ inline double fold_longitude(double value) {
    if (!isfinite(value) || (value >= -180.0 && value <= 180.0)) return value;
    value = fmod(value, 360.0);
    if (value > 180.0) value -= 360.0;
    if (value < -180.0) value += 360.0;
    return value;
}

__device__ inline void normalize_xy(double& longitude, double& latitude) {
    longitude = fold_longitude(longitude);
    latitude = fold_longitude(latitude);
    if (latitude > 90.0) latitude = 180.0 - latitude;
    if (latitude < -90.0) latitude = -180.0 - latitude;
}
}
