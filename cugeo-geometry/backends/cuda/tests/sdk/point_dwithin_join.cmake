# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include("${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/point-dwithin-srid/cases.cmake")

# The host oracle must round every binary64 operation separately.
cugeo_geometry_cuda_add_test(NAME sdk_point_dwithin_join SOURCES tests/sdk/point_dwithin_join.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_BINARY_DIR}" OPTIONS -ffp-contract=off LINK cugeo::geometry_cuda CUDA::cuda_driver
  LABELS gpu sdk point-metric RUN_SERIAL TIMEOUT 300)
