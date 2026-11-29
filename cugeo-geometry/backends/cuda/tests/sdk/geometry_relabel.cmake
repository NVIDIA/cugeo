# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_relabel SOURCES tests/sdk/geometry_relabel.cpp
  LANGUAGE CXX INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include"
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
    ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
  LABELS gpu sdk RUN_SERIAL TIMEOUT 120)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_relabel SANITIZERS memcheck LEAK_CHECK
  LABELS gpu sdk TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_relabel SANITIZERS racecheck synccheck
  LABELS gpu sdk TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_relabel SANITIZERS initcheck
  LABELS gpu sdk TIMEOUT 300 ENVIRONMENT "CUGEO_GEOMETRY_CUDA_TEST_COPY_SYNCHRONIZES=1")
