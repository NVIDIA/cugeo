// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../io/geometry_export.h"
#include "segments/workspace.h"

namespace cugeo_geometry_cuda::collect_groups {

struct Facts {
    uint64_t present, fields, bytes;
    uint32_t families, nonempty;
};

// control[0..2]: lowest invalid offset, unsupported member and oversized
// group's WKB member count, UINT64_MAX for none. summary starts at zero.
// Reduction reads no source/group offset until the offset check succeeds
// on device; admission and summary finish before the caller's size readback.
int check(cugeo_geometry_cuda_cpp_export_geometry source, const uint64_t* offsets, uint64_t groups,
          uint64_t* control, cugeo_geometry_cuda_cpp_wkb_summary* summary, segments::Workspace& workspace);
int reduce(cugeo_geometry_cuda_cpp_export_geometry source, const uint64_t* sizes, const uint64_t* offsets, uint64_t groups,
           Facts* facts, uint64_t* control, cugeo_geometry_cuda_cpp_wkb_summary* summary,
           segments::Workspace& workspace);
// Input is its complete little-endian ISO WKB image. Output has room for
// that payload plus 9 bytes per group, Int64 group offsets, row metadata
// and the same number of NaN-Point claims. All borrows retire on the stream.
int write(cugeo_geometry_cuda_cpp_wkb_view input, const uint64_t* offsets, uint64_t groups,
          const Facts* facts, cugeo_geometry_cuda_cpp_wkb_view output,
          segments::Workspace& workspace);

}
