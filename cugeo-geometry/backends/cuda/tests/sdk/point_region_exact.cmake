# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Point/region predicates on pairs whose rounded orientation determinant has
# another sign than the exact one, through every Point/Region topology entry.
# Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_exact SOURCES tests/sdk/point_region_exact.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda cugeo::geometry_cuda_test_support CUDA::cuda_driver CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/point-region-exact/near-boundary.tsv"
  LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 120)
