# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geography_cast SOURCES tests/sdk/geography_cast.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/geography_cast.tsv" LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_geography_cast SANITIZERS memcheck LEAK_CHECK
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/geography_cast.tsv" LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_geography_cast SANITIZERS initcheck
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/geography_cast.tsv" LABELS gpu sdk TIMEOUT 60
  ENVIRONMENT "CUGEO_GEOMETRY_CUDA_TEST_COPY_SYNCHRONIZES=1")
cugeo_geometry_cuda_add_test(NAME sdk_geography_cast SANITIZERS racecheck synccheck
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/geography_cast.tsv" LABELS gpu sdk
  tier:nightly TIMEOUT 120)
