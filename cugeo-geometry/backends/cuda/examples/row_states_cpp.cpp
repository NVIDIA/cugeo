// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/cuda/cuda_interop.h>
#include <type_traits>
static_assert(sizeof(cugeo_geometry_cuda_cuda_geometry_row_state_view)==96);
static_assert(std::is_standard_layout_v<cugeo_geometry_cuda_cuda_geometry_row_state_view>);
int main() {
    cugeo_geometry_cuda_cuda_geometry_row_state_view view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
    auto borrow=&cugeo_geometry_cuda_geometry_borrow_row_states_device;
    return view.struct_size==sizeof(view) && borrow ? 0 : 1;
}
