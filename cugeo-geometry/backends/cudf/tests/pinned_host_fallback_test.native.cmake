# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Refusals are injected in-process; no libcudf default pool is reserved.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_pinned_host_fallback_test
  tests/pinned_host_fallback_test.cpp src/pinned_host_fallback.cpp
  src/pinned_staging_router.cpp src/host_allocator_resource.cpp INCLUDES include src
  LINK cudf::cudf rmm::rmm cugeo::geometry_cuda cugeo::geometry_cuda_test_support
    CUDA::cuda_driver CUDA::cudart NATIVE
  LABELS gpu TIMEOUT 120 RUN_SERIAL
  ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_pinned_host_fallback_integrated_test
  COMMAND cugeo_geometry_cudf_pinned_host_fallback_test integrated
  LABELS gpu TIMEOUT 120 RUN_SERIAL
  ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0
    LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION=ON)
