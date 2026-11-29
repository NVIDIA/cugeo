# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_touches_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/point-region-touches/cases.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_point_region_touches SOURCES tests/sdk/point_region_touches.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda cugeo::geometry_cuda_test_support CUDA::cuda_driver CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
  ARGS "${_touches_fixture}" LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_region_touches SANITIZERS memcheck racecheck synccheck
  ARGS "${_touches_fixture}" --focus LABELS gpu sdk region-predicate TIMEOUT 600)
