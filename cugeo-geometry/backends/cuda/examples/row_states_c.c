// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/cuda/cuda_interop.h>
#include <stddef.h>
int main(void) {
    cugeo_geometry_cuda_cuda_geometry_row_state_view view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
    cugeo_geometry_cuda_status (*borrow)(cugeo_geometry_cuda_geometry*,CUstream,cugeo_geometry_cuda_cuda_geometry_row_state_view*,cugeo_geometry_cuda_device_lease**,cugeo_geometry_cuda_diagnostic*)=&cugeo_geometry_cuda_geometry_borrow_row_states_device;
    return sizeof(view)==96 && offsetof(cugeo_geometry_cuda_cuda_geometry_row_state_view,states)==40 &&
           CUGEO_GEOMETRY_CUDA_GEOMETRY_ROW_STATE_U8==1 && borrow ? 0 : 1;
}
