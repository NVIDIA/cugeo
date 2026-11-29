# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The NUMERIC order and equality keys and their tails, below, at and
# above libcudf's large-strings threshold.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_sort_keys_numeric_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_sort_keys_test>
          numeric_order_key_unit numeric_text_offsets
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
