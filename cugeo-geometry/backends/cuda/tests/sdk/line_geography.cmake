# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_line_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/geography-lines/sdk.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_line_geography SOURCES tests/sdk/line_geography.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  ARGS "${_line_rows}" LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_line_geography SANITIZERS memcheck initcheck racecheck synccheck LEAK_CHECK
  ARGS "${_line_rows}" LABELS gpu sdk TIMEOUT 60)

cmake_path(GET CUDAToolkit_BIN_DIR PARENT_PATH _line_toolkit)
cugeo_geometry_cuda_add_test(NAME sdk_installed_line_geography
  COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
    "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-line-geography" "-DCONFIG=$<CONFIG>"
    "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/line_geography/CMakeLists.txt"
    "-DCASES=installed_line_geography" "-DGENERATOR=${CMAKE_GENERATOR}"
    "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}" "-DC_COMPILER=${CMAKE_C_COMPILER}"
    "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}" "-DCUDA_TOOLKIT_ROOT=${_line_toolkit}"
    "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake"
  LABELS gpu sdk TIMEOUT 60)
