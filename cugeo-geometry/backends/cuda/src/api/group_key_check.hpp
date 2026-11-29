// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// The rules of a cugeo_geometry_cuda_group_keys descriptor. cugeo_geometry_cuda_index_prepare and
// cugeo_geometry_cuda_index_prepare_selected apply them before they allocate anything, so
// an invalid descriptor is refused as CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR whatever memory
// is available; preparation reads only descriptors that passed.
#include "cugeo/geometry/cuda/api.h"

#include <cstdint>

namespace cugeo_geometry_cuda::group_keys {

struct Check {
    cugeo_geometry_cuda_status status;
    const char* message;
};

// CUGEO_GEOMETRY_CUDA_SUCCESS with a null message, or CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR naming the
// first rule broken: a form other than VALUES or ROW_ORDINALS, a nonzero
// reserved0, or rows other than the geometry's `rows`. VALUES: values and
// validity are present when rows is nonzero, values are 8-byte aligned and
// every validity byte is 0 or 1. ROW_ORDINALS: values, validity, version_hi
// and version_lo are zero. Reads every validity byte of VALUES keys.
Check check(const cugeo_geometry_cuda_group_keys& keys, uint64_t rows) noexcept;

}  // namespace cugeo_geometry_cuda::group_keys
