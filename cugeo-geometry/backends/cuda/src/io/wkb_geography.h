// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "wkb_states.h"

// Writes the Geography XY of every present row of validated WKB `input` into
// `output`, an independently owned copy of its spans with the same offsets,
// on `stream`. XY uses the shared Geography normalization; headers, SRID
// words, Z/M, NULL/EMPTY rows and members keep their copied bytes. A row
// whose transform fails, which a validated record of equal extent cannot,
// takes an invalid state. Returns the launch's CUDA error.
int cugeo_geometry_cuda_cpp_wkb_geography_transform(const cugeo_geometry_cuda_cpp_wkb_view& input,
    const cugeo_geometry_cuda_cpp_wkb_view& output,void* stream,uint64_t* launches) noexcept;
