# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_geometry_row_state_adapter_test
  tests/geometry_row_state_adapter_test.cpp src/cugeo_geometry_cuda_table_adapter.cpp
  OBJECTS record_core INCLUDES include src GENERATED_INCLUDES private
  LINK cugeo::geometry_cuda CUDA::cuda_driver ${CMAKE_DL_LIBS} NATIVE)
