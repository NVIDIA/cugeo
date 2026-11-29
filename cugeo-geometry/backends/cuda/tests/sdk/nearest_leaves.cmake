# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Filter-then-refine against the forced BVH search
# (contracts/point-region-nearest.md, "Filter then refine"). Tier: every
# merge, the full differential, and the reduced set under memcheck (leak
# checked), initcheck, racecheck and synccheck of the overlay, coarse and
# refine kernels.
cugeo_geometry_cuda_add_test(NAME sdk_nearest_leaves SOURCES tests/sdk/nearest_leaves.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  LABELS gpu sdk nearest cursor RUN_SERIAL TIMEOUT 120)
cugeo_geometry_cuda_add_test(NAME sdk_nearest_leaves_small TARGET cugeo_geometry_cuda_sdk_nearest_leaves
  SANITIZERS memcheck initcheck racecheck synccheck LEAK_CHECK ARGS --small
  LABELS gpu sdk nearest TIMEOUT 300)
