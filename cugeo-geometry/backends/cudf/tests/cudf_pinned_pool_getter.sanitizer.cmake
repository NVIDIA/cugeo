# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_libcudf_pinned_pool_getter tests/cudf_pinned_pool_getter.cpp
  LINK cudf::cudf NO_TEST)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_libcudf_pinned_pool_leak_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_PINNED_POOL_MEMCHECK_COMMAND} --expect-pool-leak
          -- ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_libcudf_pinned_pool_getter>
  LABELS gpu sanitizer TIMEOUT 300
  DEFAULT_PINNED_POOL
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
