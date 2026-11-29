# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The selection lease stays live through Point position conversion and
# Region membership mapping, in both preserved-side orientations.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_semi_join_existence_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_semi_join_test> existence_memcheck
  LABELS gpu sanitizer TIMEOUT 300 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_semi_join_existence_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_semi_join_test> existence_memcheck
  LABELS gpu sanitizer TIMEOUT 300 ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
