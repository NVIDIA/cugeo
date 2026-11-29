# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The incremental import's failed, finished and released states free
# their batches with no leak.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_incremental_import_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_incremental_import_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
# Calls whose context pop fails after they built their outputs: each failed
# call releases what it built, so no device allocation leaks.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_incremental_import_finish_publication_failures_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_incremental_import_test> finish_publication_failures
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
