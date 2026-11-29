# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck of Point consumers over region-layout rows: the Point-layout
# gather of a merged column's, a NULL-only chunk's and Point-only region
# rows' evaluated rows, a conversion declined by an injected
# CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED or host allocation failure and ended by a device
# fault, and the
# Point kernels and any-family evaluators over them. Tier: every merge.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_breaker_region_test_point_operand_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_breaker_region_test> point_operand_merged
          null_chunk_points region_points point_operand_capacity_merge
  LABELS gpu sanitizer TIMEOUT 1200 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
# memcheck of the same conversion with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED injected at
# every spatial call. Tier: nightly, as the unsanitized sweep.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_breaker_region_test_point_operand_capacity_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_breaker_region_test> point_operand_capacity
  LABELS gpu sanitizer TIMEOUT 1800 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
set_property(TEST cugeo_geometry_cudf_live_stage_breaker_region_test_point_operand_capacity_memcheck
  APPEND PROPERTY LABELS tier:nightly)
