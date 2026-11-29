// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../io/geometry_export.h"
#include "segments/workspace.h"

namespace cugeo_geometry_cuda::make_line {
struct Input {
    cugeo_geometry_cuda_cpp_export_geometry left, right;
    const uint64_t *left_rows, *right_rows;
    uint64_t count;
};
// control: lowest out-of-range occurrence, lowest non-XY/Point occurrence,
// present pair count. Counts are scanned into exact Int64 WKB offsets.
int plan(Input, uint64_t* offsets, uint64_t* control, segments::Workspace&);
int write(Input, cugeo_geometry_cuda_cpp_wkb_view, segments::Workspace&);
}
