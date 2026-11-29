# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck with leak checking over KNN_JOIN target partitions: each
# partition's search and target index, the candidates and the target rows
# they retain across partitions, the selected pages, and a stream of no
# partition. About 17 minutes, so nightly.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_knn_join_test_target_partitions_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_knn_join_test>
          target_partitions_reduced
  LABELS gpu sanitizer tier:nightly TIMEOUT 2400
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_live_stage_test(cugeo_geometry_cudf_live_stage_knn_join_test SUFFIX _int64_text
  ENVIRONMENT "CUGEO_GEOMETRY_CUDF_TEST_INT64_TEXT=1"
  SKIP_GROUPS ${_cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_knn_join_test})
cugeo_geometry_cudf_add_router_coverage(cugeo_geometry_cudf_live_stage_knn_join_test
  PATHS ordered_chained ordered_tie_order)
