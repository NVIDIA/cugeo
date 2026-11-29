// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/geometry/cuda/api.h"
namespace cugeo_geometry_cuda::metadata_test {
enum class Kind { Pairing,DWithinPairs,Prepared,Cursor };
// Test-only bridge; compiled with the package sources, never installed/exported.
// out is a metadata receipt, not a result or prepared request ownership token.
cugeo_geometry_cuda_status stage(Kind,cugeo_geometry_cuda_context*,cugeo_geometry_cuda_geometry*,cugeo_geometry_cuda_geometry*,cugeo_geometry_cuda_index*,
    const void*,uint64_t* out,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void private_contracts(cugeo_geometry_cuda_context*,cugeo_geometry_cuda_geometry*,cugeo_geometry_cuda_index*,const cugeo_geometry_cuda_prepared_request&);
}
