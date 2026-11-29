# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_cudf_26_12_forward_port_contract
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_cudf_forward_port_contract.py"
    "${CUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_SOURCE_DIR}" "${CUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_COMMIT}"
  SKIP_RETURN_CODE 77)
