# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_overlay SOURCES tests/sdk/geometry_overlay.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include" SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk geometry RUN_SERIAL TIMEOUT 180)
# The cases with EMPTY members: the assembly's count, ringless-part and
# fill passes over them. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_overlay_members TARGET cugeo_geometry_cuda_sdk_geometry_overlay
  SANITIZERS memcheck initcheck ARGS members LABELS gpu sdk geometry TIMEOUT 600)
# The cases whose results have lines or points: the edge labels, their
# collection and the WKB output. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_overlay_lower TARGET cugeo_geometry_cuda_sdk_geometry_overlay
  SANITIZERS memcheck initcheck ARGS lower LABELS gpu sdk geometry TIMEOUT 600)
