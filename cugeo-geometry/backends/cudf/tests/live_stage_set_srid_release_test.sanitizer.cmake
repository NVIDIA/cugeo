# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck with leak checking of ST_SetSRID operands released while their
# relabel copies wait behind held producer streams: the SDK frees their
# storage in stream order after the copies.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_set_srid_release_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_set_srid_release_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
