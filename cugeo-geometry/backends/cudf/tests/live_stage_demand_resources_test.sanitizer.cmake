# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_demand_membership_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_demand_resources_test>
          spatial_membership_0 spatial_membership_1 equi_membership
  LABELS gpu sanitizer tier:nightly TIMEOUT 3600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
