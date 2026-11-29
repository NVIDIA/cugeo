# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tier: every merge. Header-only evaluator graded against independent SLERP.
set(_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/device/fixtures/spheroid-arc-precision/rows.tsv")
cugeo_geometry_cuda_add_test(NAME spheroid_arc_precision SOURCES tests/device/spheroid_arc_precision.cu
  LANGUAGE CUDA SDK_OPTIONS INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}"
  LINK CUDA::cudart ARGS "${_rows}" LABELS gpu device geography TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME spheroid_arc_precision TARGET cugeo_geometry_cuda_spheroid_arc_precision
  SANITIZERS memcheck initcheck LEAK_CHECK ARGS "${_rows}" LABELS gpu device geography TIMEOUT 60)
