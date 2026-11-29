# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Exports the test's device-to-host copy counters in front of the CUDA
# entry points libcugeo_geometry_cuda imports. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_conversion_counters
  SOURCES tests/sdk/point_region_conversion_counters.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
  PROPERTIES ENABLE_EXPORTS ON LABELS gpu sdk RUN_SERIAL TIMEOUT 120)
