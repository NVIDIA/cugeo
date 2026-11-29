# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo_geometry_cuda_stats of packed-STR and quadtree region-pair cursors against the
# launches and device-to-host reads the preparation faults interposer
# counts, and a cursor that selects packed STR against one forced onto it:
# one more facts read and stream synchronization on the index's first use,
# the same work on reuse, and a forced BVH's work one probe below the rule.
# Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_counts SOURCES tests/sdk/region_pair_cursor_counts.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 180
  ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_preparation_faults>")
