# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Any libcudf default pool the probe creates reserves nothing.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_pinned_staging_router_test
  tests/pinned_staging_router_test.cpp src/pinned_staging_router.cpp
  src/host_allocator_resource.cpp src/pinned_host_fallback.cpp INCLUDES include src
  LINK cudf::cudf rmm::rmm cugeo::geometry_cuda cugeo::geometry_cuda_test_support
    CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS} NATIVE
  LABELS gpu memory TIMEOUT 120 RUN_SERIAL
  ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0)
# The test defines the driver queries it interposes, so the linker drops
# libcuda as unneeded wherever --as-needed is in effect; setting it on every
# host checks the interposers' driver lookup without libcuda in NEEDED.
target_link_options(cugeo_geometry_cudf_pinned_staging_router_test PRIVATE "LINKER:--as-needed")
