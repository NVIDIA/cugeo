# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Failed construction recovers by creating the configured 4096-byte default
# pool. Its one 4360-byte upstream allocation is admitted only for each approved
# image pair with its own configured-initialization prefix; other findings
# retain their sanitizer status. Invalid identities fail before execution;
# valid other images run strictly without an allowance or removal expectation.
# Remove this allowance when cuDF owns/releases the pool and the case runs clean.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_pinned_pool_construction_failure_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_PINNED_POOL_MEMCHECK_COMMAND} --expect-pool-leak
          --configured-4096 "${CMAKE_CURRENT_BINARY_DIR}/cugeo-geometry-cudf-build-identity.json"
          -- ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_pinned_pool_reservation_test> construction-failure
  LABELS gpu sanitizer TIMEOUT 300
  ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cudf_pinned_pool_construction_fault>"
  DEFAULT_PINNED_POOL
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_pinned_pool_construction_retry_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_pinned_pool_reservation_test> construction-retry
  LABELS gpu sanitizer TIMEOUT 300
  ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cudf_pinned_pool_construction_fault>"
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
