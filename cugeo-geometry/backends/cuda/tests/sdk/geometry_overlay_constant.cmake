# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# One large right operand row selected for every output row: the results and
# the scratch per row. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_overlay_constant SOURCES tests/sdk/geometry_overlay_constant.cpp
  LANGUAGE CXX INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include" SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk geometry RUN_SERIAL TIMEOUT 120)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_overlay_constant TARGET cugeo_geometry_cuda_sdk_geometry_overlay_constant
  SANITIZERS memcheck initcheck synccheck LEAK_CHECK LABELS gpu sdk geometry TIMEOUT 600)
