# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_io_pinned_cache_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --target-processes all --error-exitcode 9 --check-exit-code yes
          $<TARGET_FILE:cugeo_geometry_cudf_io_pinned_cache_test>
  LABELS gpu sanitizer tier:on-demand TIMEOUT 300
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
