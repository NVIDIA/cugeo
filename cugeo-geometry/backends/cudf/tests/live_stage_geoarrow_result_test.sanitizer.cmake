# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck of the GeoArrow results a constant or an empty relation decides:
# the NULL column, the repeat kernel over Point, Polygon and MultiPolygon
# rows and the zero-row export free and touch only their own buffers.
# Tier: merge, the one memcheck run of the repeat kernel family.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_geoarrow_result_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_geoarrow_result_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
