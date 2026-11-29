# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_region_pair_area_overlay SOURCES tests/sdk/region_pair_area_overlay.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include" SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  LABELS gpu sdk geometry region-area RUN_SERIAL TIMEOUT 180)
