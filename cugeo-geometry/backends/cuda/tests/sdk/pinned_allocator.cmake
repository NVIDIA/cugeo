# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_pinned_allocator SOURCES tests/sdk/pinned_allocator.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
  LABELS gpu sdk memory cursor RUN_SERIAL TIMEOUT 180)
# No block leaks: the context returns what it lends except the block it
# quarantines, which the test frees after the context. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_pinned_allocator_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cuda_sdk_pinned_allocator>
  LABELS gpu sdk memory cursor sanitizer RUN_SERIAL TIMEOUT 300)
