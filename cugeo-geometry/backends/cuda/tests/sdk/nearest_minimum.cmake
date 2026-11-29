# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_minimum_fixtures
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/fixtures/nearest-minimum/witnesses.txt"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/fixtures/nearest-minimum/nearest.jsonl")
cugeo_geometry_cuda_add_test(NAME sdk_nearest_minimum SOURCES tests/sdk/nearest_minimum.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  ARGS ${_minimum_fixtures} PROPERTIES ENABLE_EXPORTS ON
  LABELS gpu sdk nearest cursor oracle RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_nearest_minimum_cost TARGET cugeo_geometry_cuda_sdk_nearest_minimum
  ARGS --cost LABELS gpu sdk nearest cursor performance RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_nearest_minimum TARGET cugeo_geometry_cuda_sdk_nearest_minimum
  ARGS ${_minimum_fixtures} SANITIZERS memcheck initcheck synccheck LEAK_CHECK
  LABELS gpu sdk nearest cursor RUN_SERIAL TIMEOUT 300)
# Racecheck runs the stored cases and the page checks in two entries,
# within the per-entry budget.
foreach(_part stored pages)
  cugeo_geometry_cuda_add_test(NAME sdk_nearest_minimum_${_part} TARGET cugeo_geometry_cuda_sdk_nearest_minimum
    ARGS ${_minimum_fixtures} ${_part} SANITIZERS racecheck
    LABELS gpu sdk nearest cursor RUN_SERIAL TIMEOUT 300)
endforeach()
