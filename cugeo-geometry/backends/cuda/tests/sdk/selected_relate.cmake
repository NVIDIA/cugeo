# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set(_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/selected-relate/rows.tsv")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/selected-relate/manifest.json" _manifest)
string(JSON _expected GET "${_manifest}" sha256 rows.tsv)
file(SHA256 "${_fixture}" _observed)
if(NOT _observed STREQUAL _expected)
  message(FATAL_ERROR "selected relation capture differs from its independent receipt")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_fixture}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/selected-relate/manifest.json")
cugeo_geometry_cuda_add_test(NAME sdk_selected_relate SOURCES tests/sdk/selected_relate.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda cugeo::geometry_cuda_test_support CUDA::cuda_driver CUDA::cudart Threads::Threads
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" ARGS "${_fixture}" LABELS gpu sdk relate RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_selected_relate TARGET cugeo_geometry_cuda_sdk_selected_relate
  ARGS "${_fixture}" SANITIZERS memcheck LEAK_CHECK LABELS gpu sdk relate RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_selected_relate TARGET cugeo_geometry_cuda_sdk_selected_relate
  ARGS "${_fixture}" SANITIZERS initcheck LABELS gpu sdk relate tier:nightly RUN_SERIAL TIMEOUT 300)
foreach(_control cell row)
  cugeo_geometry_cuda_add_test(NAME sdk_selected_relate_${_control} TARGET cugeo_geometry_cuda_sdk_selected_relate
    LAUNCHER "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=valid_shared_vertex_reverse stored matrix cells"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" --
    ARGS "${_fixture}" "${_control}" LABELS gpu sdk relate RUN_SERIAL TIMEOUT 60)
endforeach()
cugeo_geometry_cuda_add_test(NAME sdk_selected_relate_faults TARGET cugeo_geometry_cuda_sdk_selected_relate
  LAUNCHER "${CMAKE_COMMAND}" -E env "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_runtime_faults>"
  ARGS "${_fixture}" faults LABELS gpu sdk relate ownership RUN_SERIAL TIMEOUT 60)
