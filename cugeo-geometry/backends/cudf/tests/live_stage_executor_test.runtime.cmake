# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_live_stage_test(cugeo_geometry_cudf_live_stage_executor_test SUFFIX _int64_text
  ENVIRONMENT "CUGEO_GEOMETRY_CUDF_TEST_INT64_TEXT=1"
  SKIP_GROUPS ${_cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_executor_test})
cugeo_geometry_cudf_add_router_coverage(cugeo_geometry_cudf_live_stage_executor_test
  PATHS decode_proof evaluate_once oracle_cases p4_sums p5_comparisons post_retirement_rejection
    review_fixes streaming uniform_srid_filters zero_or_one)
target_compile_definitions(cugeo_geometry_cudf_live_stage_executor_test PRIVATE CUGEO_GEOMETRY_CUDF_TEST_PINNED_CENSUS=1)
# The executor's cases return BOOLEAN columns, whose device export the mode compares.
cugeo_geometry_cudf_add_live_stage_test(cugeo_geometry_cudf_live_stage_executor_test
  SUFFIX _application_resource
  ENVIRONMENT "CUGEO_GEOMETRY_CUDF_TEST_APPLICATION_RESOURCE=1" "CUGEO_GEOMETRY_CUDF_TEST_REQUIRE_BOOLEAN_EXPORT=1"
    "CUGEO_GEOMETRY_CUDF_TEST_REQUIRE_HOST_STAGING=1"
  SKIP_GROUPS ${_cugeo_geometry_cudf_application_resource_skip_cugeo_geometry_cudf_live_stage_executor_test})
