# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME grouped_point_hull_differential
  SOURCES tests/geometry/grouped_point_hull.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_grouped_point_hull_objects>
    $<TARGET_OBJECTS:cugeo_geometry_cuda_convex_hull_objects>
  LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" SDK_OPTIONS
  LINK CUDA::cudart LABELS gpu geometry point-hull RUN_SERIAL TIMEOUT 180)
cugeo_geometry_cuda_add_test(NAME grouped_point_hull_differential SANITIZERS memcheck initcheck racecheck synccheck
  LABELS gpu geometry point-hull TIMEOUT 300)
