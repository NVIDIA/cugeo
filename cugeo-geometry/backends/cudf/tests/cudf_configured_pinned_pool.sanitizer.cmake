# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_libcudf_configured_pinned_pool
  tests/cudf_configured_pinned_pool.cpp LINK cudf::cudf CUDA::cudart NO_TEST)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_libcudf_configured_pinned_pool_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_PINNED_POOL_MEMCHECK_COMMAND} --expect-pool-leak
          --configured-4096 "${CMAKE_CURRENT_BINARY_DIR}/cugeo-geometry-cudf-build-identity.json"
          -- ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_libcudf_configured_pinned_pool>
  LABELS gpu sanitizer TIMEOUT 300 RUN_SERIAL
  DEFAULT_PINNED_POOL
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
