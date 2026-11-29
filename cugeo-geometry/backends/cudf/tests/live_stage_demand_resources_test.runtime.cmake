# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_demand_resources_test
  "metadata_clean=metadata_clean" "metadata_equi=metadata_equi"
  "spatial_preserving_resident=spatial_preserving_resident"
  "spatial_preserving_streamed=spatial_preserving_streamed"
  "equi_preserving_resident=equi_preserving_resident"
  "equi_preserving_streamed=equi_preserving_streamed" "subset_payload=subset_payload"
  "metric_subset_fields=metric_subset_fields"
  "spatial_membership_0=spatial_membership_0" "spatial_membership_1=spatial_membership_1"
  "equi_membership=equi_membership"
  "column_error_topk=column_error_topk")
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_demand_resources_test
  tests/live_stage_demand_resources_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
target_link_libraries(cugeo_geometry_cudf_live_stage_demand_resources_test PRIVATE cugeo::geometry_cuda_test_support)
set_target_properties(cugeo_geometry_cudf_live_stage_demand_resources_test PROPERTIES ENABLE_EXPORTS ON)
