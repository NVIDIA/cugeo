# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(BUILD_TESTING)
  # Header-only algorithm graded against independent frozen models. Tier: merge.
  set(_spheroid_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/spheroid-arcs/cases.tsv")
  cugeo_geometry_cuda_add_test(NAME spheroid_arc SOURCES tests/device/spheroid_arc.cu
    LANGUAGE CXX CUDA SDK_OPTIONS INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}"
    LINK CUDA::cudart ARGS "${_spheroid_rows}" LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spheroid_arc SANITIZERS memcheck LEAK_CHECK
    ARGS "${_spheroid_rows}" LABELS gpu device geography TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME spheroid_arc SANITIZERS initcheck
    ARGS "${_spheroid_rows}" LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spheroid_arc SANITIZERS racecheck synccheck
    ARGS "${_spheroid_rows}" LABELS gpu device geography tier:nightly TIMEOUT 300)
  set(_equator_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/spheroid-arcs/equator.tsv")
  cugeo_geometry_cuda_add_test(NAME geography_equator SOURCES tests/device/geography_equator.cu
    LANGUAGE CUDA SDK_OPTIONS INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include"
    LINK CUDA::cudart ARGS "${_equator_rows}" LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME geography_equator SANITIZERS memcheck initcheck LEAK_CHECK
    ARGS "${_equator_rows}" LABELS gpu device geography TIMEOUT 60)
  set(_meridian_args "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/spheroid-arcs/meridian.tsv"
    --meridian "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/spheroid-arcs/meridian-outside.tsv")
  cugeo_geometry_cuda_add_test(NAME geography_meridian TARGET cugeo_geometry_cuda_geography_equator
    ARGS ${_meridian_args} LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME geography_meridian TARGET cugeo_geometry_cuda_geography_equator
    SANITIZERS memcheck initcheck LEAK_CHECK ARGS ${_meridian_args} LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spheroid_radius SOURCES tests/device/spheroid_radius.cu
    LANGUAGE CXX CUDA SDK_OPTIONS INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}"
    LINK CUDA::cudart LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spheroid_radius SANITIZERS memcheck initcheck LEAK_CHECK
    LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spheroid_radius SANITIZERS racecheck synccheck
    LABELS gpu device geography tier:nightly TIMEOUT 300)
endif()
