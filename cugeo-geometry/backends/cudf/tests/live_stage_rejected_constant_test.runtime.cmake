# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_rejected_constant_test
  tests/live_stage_rejected_constant_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private
  LABELS gpu TIMEOUT 120)
target_link_libraries(cugeo_geometry_cudf_live_stage_rejected_constant_test PRIVATE cugeo::geometry_cuda_test_support)
set_target_properties(cugeo_geometry_cudf_live_stage_rejected_constant_test PROPERTIES ENABLE_EXPORTS ON)
