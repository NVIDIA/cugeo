# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_sdk_geography_families SOURCES tests/sdk/geography_families.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda cugeo::geometry_cuda_test_support CUDA::cuda_driver CUDA::cudart NO_TEST)
# The family corpus lives in the enclosing cugeo-geometry project; the witness
# modes below read only fixtures this SDK ships.
if(CUGEO_GEOMETRY_CUDA_GEOMETRY_PROJECT)
  set(_families "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/geography-families/sdk.tsv")
  set(_hemispheres "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/geography-rings/sdk.tsv")
  cugeo_geometry_cuda_add_test(NAME sdk_geography_families
    ARGS "${_families}" "${_hemispheres}" LABELS gpu sdk TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME sdk_geography_families SANITIZERS memcheck LEAK_CHECK
    ARGS "${_families}" "${_hemispheres}" LABELS gpu sdk tier:nightly TIMEOUT 300)
endif()
foreach(witness oblique polar)
  foreach(layout packed wkb)
    cugeo_geometry_cuda_add_test(NAME sdk_geography_${witness}_${layout} TARGET cugeo_geometry_cuda_sdk_geography_families
      ARGS --${witness}-${layout} LABELS gpu sdk geography TIMEOUT 60 RUN_SERIAL)
  endforeach()
  cugeo_geometry_cuda_add_test(NAME sdk_geography_${witness}_wkb TARGET cugeo_geometry_cuda_sdk_geography_families
    SANITIZERS memcheck initcheck LEAK_CHECK ARGS --${witness}-wkb LABELS gpu sdk geography tier:nightly TIMEOUT 300)
endforeach()
