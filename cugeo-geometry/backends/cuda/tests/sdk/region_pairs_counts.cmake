# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo_geometry_cuda_stats of the per-pair region evaluator against the kernels and
# device-to-host reads the preparation faults interposer counts.
# Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_region_pairs_counts SOURCES tests/sdk/region_pairs_counts.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
  LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 180
  ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_preparation_faults>")
