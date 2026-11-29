# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_live_stage_test(cugeo_geometry_cudf_live_stage_grouped_region_test SUFFIX _int64_text
  ENVIRONMENT "CUGEO_GEOMETRY_CUDF_TEST_INT64_TEXT=1"
  SKIP_GROUPS ${_cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_grouped_region_test})
cugeo_geometry_cudf_add_router_coverage(cugeo_geometry_cudf_live_stage_grouped_region_test
  PATHS aggregate_types canonical_shapes declines input_reclaim other_geometry_selected_index
    other_geometry_whole_index)
