# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The candidate-index seam's lifetimes and telemetry, and the packed STR
# and quadtree batch cursors' cooperative limits.
cugeo_geometry_cuda_add_test(NAME candidate_index_policy
  SOURCES tests/index/candidate_index.cpp $<TARGET_OBJECTS:cugeo_geometry_cuda_candidate_index_objects>
  LANGUAGE CXX INCLUDES include LABELS host index policy)
