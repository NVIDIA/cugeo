// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/cuda_interop.h"
_Static_assert(_Generic(&cugeo_geometry_cuda_evaluate_selected_region_pairs_device,
    cugeo_geometry_cuda_status(*)(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_operation,
        const cugeo_geometry_cuda_cuda_region_pair_selection_desc*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*):1,
    default:0), "selected Region C11 signature");
int main(void) {
    cugeo_geometry_cuda_result* out = (cugeo_geometry_cuda_result*)(uintptr_t)1;
    return cugeo_geometry_cuda_evaluate_selected_region_pairs_device(0,0,0,CUGEO_GEOMETRY_CUDA_INTERSECTS,0,&out,0,0)
        != CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR || out != 0;
}
