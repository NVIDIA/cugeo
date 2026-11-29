# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Device lease lifetimes of the stage runtime: allocation failures while a
# stage holds an SDK lease, and failed lease releases the SDK's runtime fault
# seam injects, retained, retried and released again when their context
# retires (tests/live_stage_lease_test.cpp).
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_lease_test tests/live_stage_lease_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
cugeo_geometry_cuda_runtime_faults_test(cugeo_geometry_cudf_live_stage_lease_test)
set_property(TEST cugeo_geometry_cudf_live_stage_lease_test_release_retry
  cugeo_geometry_cudf_live_stage_lease_test_release_retry_existence
  cugeo_geometry_cudf_live_stage_lease_test_release_retry_metric_top_k
  cugeo_geometry_cudf_live_stage_lease_test_retire_recovered
  cugeo_geometry_cudf_live_stage_lease_test_retire_abandoned
  APPEND PROPERTY ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_runtime_faults>")
