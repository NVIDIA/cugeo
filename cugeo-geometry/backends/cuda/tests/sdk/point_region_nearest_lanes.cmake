# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The nearest cursor's pages at point_tile, at the device's resident query
# lanes and at a forced widened tile (contracts/point-region-nearest.md,
# "Bounded indexed execution"). Tier: every merge, the full domain, and the
# reduced one under memcheck (leak checked) for the assemble scans.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_nearest_lanes
  SOURCES tests/sdk/point_region_nearest_lanes.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  PROPERTIES ENABLE_EXPORTS ON LABELS gpu sdk nearest cursor RUN_SERIAL TIMEOUT 120)
cugeo_geometry_cuda_add_test(NAME sdk_point_region_nearest_lanes_small
  TARGET cugeo_geometry_cuda_sdk_point_region_nearest_lanes
  SANITIZERS memcheck LEAK_CHECK ARGS --small LABELS gpu sdk nearest TIMEOUT 300)
