# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# copy_recorder.hpp's entry points must be in the executable's dynamic symbols.
cugeo_geometry_cuda_add_test(NAME sdk_pinned_mirror_reuse SOURCES tests/sdk/pinned_mirror_reuse.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
  PROPERTIES ENABLE_EXPORTS ON LABELS gpu sdk memory cursor RUN_SERIAL TIMEOUT 300)
# Every block each mirror user pins is freed once, by its context or by the
# failed call that pinned it. Tier: every merge.
cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_sdk_pinned_mirror_reuse NAME sdk_pinned_mirror_reuse
  SANITIZERS memcheck LEAK_CHECK LABELS gpu sdk memory cursor RUN_SERIAL TIMEOUT 900)
