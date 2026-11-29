// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "filegdb_decode.h"
#include "../device/segments/workspace.h"
#include "cugeo/geometry/cuda/cuda_interop/leases.h"

namespace cugeo_geometry_cuda::filegdb {
struct Evidence {
    uint64_t failure = UINT64_MAX;
    uint32_t families = 0, axes = 0;
};
int prepare(const cugeo_geometry_cuda_cuda_filegdb_desc&, Span*, void* stream);
int summarize(const RowStatus*, Output, uint64_t rows,
              Evidence*, segments::Workspace&, bool admit_rejected = false);
int publish(Output, const cugeo_geometry_cuda_geometry_desc&, uint8_t null_family, void* stream);
}
