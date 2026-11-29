# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The calendar stage calls, EXTRACT and date_part included: julian's
# per-row text lengths, offsets and characters, the extract kernels over
# NULL rows whose payloads are never read, and their columns released.
# Host API checks stay off for the same libcudf copy_bitmask padding as
# the derivation's initcheck above.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_calendar_test_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          --check-api-memory-access no
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_calendar_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_calendar_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_calendar_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
