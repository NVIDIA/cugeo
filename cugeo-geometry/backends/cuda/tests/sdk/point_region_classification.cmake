# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_point_region_classification SOURCES tests/sdk/point_region_classification.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda_test_support cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  LABELS gpu sdk RUN_SERIAL TIMEOUT 120)
# A case name the program does not have must fail it, not pass with nothing run.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_classification_rejects_unknown_case COMMAND
  "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=unknown case no_such_case"
  -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" -- $<TARGET_FILE:cugeo_geometry_cuda_sdk_point_region_classification> no_such_case
  LABELS gpu sdk TIMEOUT 60)
# The classification's page passes, with kept and overflowing extras, under
# each sanitizer: the classifier uses warp collectives. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_classification_page_passes TARGET cugeo_geometry_cuda_sdk_point_region_classification
  SANITIZERS memcheck initcheck racecheck synccheck LEAK_CHECK ARGS page_passes_small LABELS gpu sdk TIMEOUT 1800)
# The warp-group classification of 20,000 Points over complex Polygons
# against the single-Point path, sized for the sanitizers. Tier: every merge,
# except racecheck, far over the 60 s merge budget: nightly.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_classification_polygon_differential_small TARGET cugeo_geometry_cuda_sdk_point_region_classification
  SANITIZERS memcheck initcheck racecheck synccheck LEAK_CHECK ARGS polygon_differential_small LABELS gpu sdk TIMEOUT 1800)
set_property(TEST sdk_point_region_classification_polygon_differential_small_racecheck APPEND PROPERTY LABELS "tier:nightly")
# The present-prefix claim and next-group prefetch over NULL and EMPTY runs
# and top-right-corner Points, under each sanitizer. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_classification_present_prefix TARGET cugeo_geometry_cuda_sdk_point_region_classification
  SANITIZERS memcheck initcheck racecheck synccheck LEAK_CHECK ARGS present_prefix LABELS gpu sdk TIMEOUT 1800)
