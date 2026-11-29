# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_hull_aggregate_test_labels_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_hull_aggregate_test> per_value_labels
  LABELS gpu sanitizer TIMEOUT 900 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_hull_aggregate_test_labels_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_hull_aggregate_test> per_value_labels
  LABELS gpu sanitizer TIMEOUT 900 ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
