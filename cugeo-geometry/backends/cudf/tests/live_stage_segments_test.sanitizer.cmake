# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The chains' device work: cub::DeviceSelect::Flagged turning each FILTER's
# condition into kept positions, the lazy gathers through them, TOP_K
# selection over the kept rows and AggregateState folding them.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_segments_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_segments_test>
  LABELS gpu sanitizer tier:nightly TIMEOUT 3600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_segments_test_racecheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool racecheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_segments_test>
  LABELS gpu sanitizer tier:nightly TIMEOUT 3600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_segments_test_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          --check-api-memory-access no
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_segments_test>
  LABELS gpu sanitizer tier:nightly TIMEOUT 3600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
