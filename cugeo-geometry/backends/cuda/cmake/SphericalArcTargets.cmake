# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(BUILD_TESTING)
  # The fast path of the correctly rounded trigonometry against its full evaluation. Tier: merge.
  cugeo_geometry_cuda_add_test(NAME rounded_trig_fast_path SOURCES tests/geometry/rounded_trig.cu
    LANGUAGE CUDA SDK_OPTIONS INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}"
    LINK CUDA::cudart LABELS gpu device geography RUN_SERIAL TIMEOUT 120)

  # Header-only primitive against frozen native and analytic oracles. Tier: merge.
  cugeo_geometry_cuda_add_test(NAME spherical_arc SOURCES tests/device/spherical_arc.cu
    LANGUAGE CXX CUDA SDK_OPTIONS
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
    LINK CUDA::cudart LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spherical_arc SANITIZERS memcheck LEAK_CHECK
    LABELS gpu device geography TIMEOUT 60)

  # Header-only crossing topology against an exact binary64 degree model. Tier: merge.
  cugeo_geometry_cuda_add_test(NAME spherical_arc_crossing SOURCES tests/device/spherical_arc_crossing.cu
    LANGUAGE CUDA SDK_OPTIONS INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
    LINK CUDA::cudart LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spherical_arc_crossing SANITIZERS memcheck initcheck
    LABELS gpu device geography TIMEOUT 60)

  cugeo_geometry_cuda_add_test(NAME spherical_ring SOURCES tests/device/spherical_ring.cu
    LANGUAGE CXX CUDA SDK_OPTIONS
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
    LINK CUDA::cudart LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spherical_ring SANITIZERS memcheck LEAK_CHECK
    LABELS gpu device geography TIMEOUT 60)
  set(_arc_threshold_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/geography-arc-thresholds/rows.tsv")
  set(_spheroid_axis_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/geography-spheroid-axis/rows.tsv")
  cugeo_geometry_cuda_add_test(NAME spherical_arc_threshold SOURCES tests/device/spherical_arc_threshold.cu
    LANGUAGE CUDA SDK_OPTIONS INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
    LINK CUDA::cudart ARGS "${_arc_threshold_rows}" "${_spheroid_axis_rows}" LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spherical_arc_threshold SANITIZERS memcheck initcheck LEAK_CHECK
    ARGS "${_arc_threshold_rows}" "${_spheroid_axis_rows}" LABELS gpu device geography TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME spherical_arc_threshold SANITIZERS racecheck synccheck
    ARGS "${_arc_threshold_rows}" "${_spheroid_axis_rows}" LABELS gpu device geography tier:nightly TIMEOUT 60)
endif()
