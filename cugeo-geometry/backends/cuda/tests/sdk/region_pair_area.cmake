# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_region_pair_area SOURCES tests/sdk/region_pair_area.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver cugeo::geometry_cuda_test_support
  LABELS gpu sdk region-area RUN_SERIAL TIMEOUT 180)
