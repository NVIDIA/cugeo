# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tier: every merge. Header-only production comparison against sealed isometric minima.
cugeo_geometry_cuda_add_test(NAME spheroid_radius_symmetry SOURCES tests/device/spheroid_radius_symmetry.cu
  LANGUAGE CUDA SDK_OPTIONS INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}"
  LINK CUDA::cudart LABELS gpu device geography TIMEOUT 60 RUN_SERIAL)
cugeo_geometry_cuda_add_test(NAME spheroid_radius_axis_limit TARGET cugeo_geometry_cuda_spheroid_radius_symmetry
  SANITIZERS memcheck initcheck LEAK_CHECK ARGS --axis-limit LABELS gpu device geography TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME spheroid_radius_opposite TARGET cugeo_geometry_cuda_spheroid_radius_symmetry
  ARGS --opposite LABELS gpu device geography TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME spheroid_radius_opposite TARGET cugeo_geometry_cuda_spheroid_radius_symmetry
  SANITIZERS memcheck initcheck LEAK_CHECK ARGS --opposite LABELS gpu device geography TIMEOUT 60)
