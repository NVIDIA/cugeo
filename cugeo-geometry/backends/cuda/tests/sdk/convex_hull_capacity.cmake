# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_convex_hull_capacity SOURCES tests/sdk/convex_hull_capacity.cpp
  LANGUAGE CXX INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include"
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
    ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
  LABELS gpu sdk point-hull RUN_SERIAL TIMEOUT 120)
