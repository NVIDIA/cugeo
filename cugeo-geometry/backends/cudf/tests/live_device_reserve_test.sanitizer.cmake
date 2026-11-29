# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck over the idle release of the process pool's reserve: executions
# on two contexts, each starting while the other's release is in flight or
# armed, and processes that exit with a release armed or in flight (children
# of the test, so every process is a target).
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_device_reserve_two_contexts_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_device_reserve_test> two_contexts
  LABELS gpu sanitizer TIMEOUT 1200 RUN_SERIAL
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_device_reserve_exit_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          --target-processes all $<TARGET_FILE:cugeo_geometry_cudf_live_device_reserve_test> exit
  LABELS gpu sanitizer TIMEOUT 1200
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
