# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_left_join_test tests/live_stage_left_join_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
add_dependencies(cugeo_geometry_cudf_live_stage_left_join_test cugeo_geometry_cudf_cuda_launch_faults)
set_property(TEST cugeo_geometry_cudf_live_stage_left_join_test_launch_faults
                  cugeo_geometry_cudf_live_stage_left_join_test_launch_faults_every_call
  APPEND PROPERTY ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cudf_cuda_launch_faults>")
