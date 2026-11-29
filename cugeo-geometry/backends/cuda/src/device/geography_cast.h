// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/geometry/cuda/cuda_interop.h"

// Writes the Geography coordinates of Point or packed Region `input` into
// `coordinates`, a span of the input's coordinate layout, on `stream`: XY
// folded by cugeo_geometry_cuda::geography::normalize_xy, Z/M copied where the row's
// dimension holds them and NaN where it does not; NULL and EMPTY Point rows
// write NaN. The caller owns every other span of the output. Returns the
// launch's CUDA error.
int cugeo_geometry_cuda_geography_cast_coordinates(const cugeo_geometry_cuda_geometry_desc& input, double* coordinates,
                                     void* stream, uint64_t* launches) noexcept;
