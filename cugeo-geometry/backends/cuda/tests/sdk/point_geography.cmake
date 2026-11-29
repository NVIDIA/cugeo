# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tier: every merge. Published WGS84 inverse mathematics on the public pair path.
set(_geography_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/point_geography.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_point_geography SOURCES tests/sdk/point_geography.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  ARGS "${_geography_rows}" LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_geography TARGET cugeo_geometry_cuda_sdk_point_geography
  SANITIZERS memcheck initcheck LEAK_CHECK ARGS "${_geography_rows}"
  LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_geography TARGET cugeo_geometry_cuda_sdk_point_geography
  SANITIZERS racecheck synccheck ARGS "${_geography_rows}"
  LABELS gpu sdk tier:nightly TIMEOUT 300)
set(_within_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/point_geography_within.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_point_geography_dwithin TARGET cugeo_geometry_cuda_sdk_point_geography
  ARGS --within "${_within_rows}" LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_geography_dwithin TARGET cugeo_geometry_cuda_sdk_point_geography
  SANITIZERS memcheck initcheck LEAK_CHECK ARGS --within "${_within_rows}"
  LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_geography_dwithin_scalar TARGET cugeo_geometry_cuda_sdk_point_geography
  ARGS --within-full "${_within_rows}" LABELS gpu sdk tier:nightly TIMEOUT 900)
cugeo_geometry_cuda_add_test(NAME sdk_point_geography_dwithin_scalar TARGET cugeo_geometry_cuda_sdk_point_geography
  SANITIZERS memcheck initcheck LEAK_CHECK ARGS --within-full "${_within_rows}"
  LABELS gpu sdk tier:nightly TIMEOUT 900)
set(_threshold_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/point-within/rows.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_point_geography_threshold TARGET cugeo_geometry_cuda_sdk_point_geography
  ARGS --thresholds "${_threshold_rows}" LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_geography_threshold TARGET cugeo_geometry_cuda_sdk_point_geography
  SANITIZERS memcheck initcheck LEAK_CHECK ARGS --thresholds "${_threshold_rows}"
  LABELS gpu sdk TIMEOUT 60)
