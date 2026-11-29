# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_checked_gather_policy
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_checked_gather_policy.py"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT}" "${CUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_COMMIT}"
  SKIP_RETURN_CODE 77)
