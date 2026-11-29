# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_live_stage_test(cugeo_geometry_cudf_live_stage_join_test SUFFIX _int64_text
  ENVIRONMENT "CUGEO_GEOMETRY_CUDF_TEST_INT64_TEXT=1"
  SKIP_GROUPS ${_cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_join_test})
cugeo_geometry_cudf_add_router_coverage(cugeo_geometry_cudf_live_stage_join_test
  PATHS chained_joins chains constant_cycle constant_operands dwithin_join empty_operand_sides
    limit_early_stop not_executable oracle_consumers oracle_ordered oracle_pairs_and_selections
    oracle_two_consumers pair_results qual_order_leniency sparse_sides srid_constant_sides)
