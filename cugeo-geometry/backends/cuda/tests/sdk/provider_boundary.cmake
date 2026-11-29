# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_provider_boundary SOURCES tests/sdk/provider_boundary.cpp
  $<TARGET_OBJECTS:cugeo_geometry_cuda_api_boundary_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_pair_descriptor_objects>
  LANGUAGE CXX INCLUDES include ${CUDAToolkit_INCLUDE_DIRS} LINK Threads::Threads cugeo::geometry_cuda_test_support
  LABELS host sdk)
