# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_table_materialization_policy
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_table_materialization_policy.py"
    "${CMAKE_CURRENT_SOURCE_DIR}")
