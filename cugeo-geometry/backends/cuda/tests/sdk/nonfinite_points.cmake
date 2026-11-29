# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Point/region predicates, DWithin, distance and nearest over Points whose X
# or Y is NaN or infinite, against the pinned reference and, where it
# differs, the exact answer. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_nonfinite_points SOURCES tests/sdk/nonfinite_points.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/nonfinite-points/nonfinite_points_postgis.tsv"
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/point-region-exact/divergences.tsv"
  LABELS gpu sdk region-predicate proximity RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_nonfinite_points SANITIZERS memcheck
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/nonfinite-points/nonfinite_points_postgis.tsv"
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/point-region-exact/divergences.tsv"
  LABELS gpu sdk region-predicate proximity TIMEOUT 1800)
