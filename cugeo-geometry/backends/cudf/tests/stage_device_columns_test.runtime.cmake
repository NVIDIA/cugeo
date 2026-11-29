# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_stage_device_columns_test
  tests/stage_device_columns_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private
  CXX_FLAGS -UNDEBUG -Wall -Wextra -Werror
  LABELS gpu relational TIMEOUT 120)
# The same test under memcheck: its kernels' accesses stay inside the
# buffers they own, row flags of a count that is no whole number of
# 4-byte words included.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_stage_device_columns_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_stage_device_columns_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
# Initcheck of fixed-width copy_column with Host API checks on: it reads no value
# under a NULL row and no mask byte past the logical bits, and libcudf's
# deep copy of it then reads only bytes the copy wrote, mask padding
# included.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_stage_device_columns_test_column_copies_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_stage_device_columns_test> fixed_width_copies
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
# Initcheck of true_positions over a borrowed nullable BOOL8 view: it reads
# no payload byte under a NULL row, and the unwritten ones would be flagged.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_stage_device_columns_test_true_positions_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_stage_device_columns_test> true_positions
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
