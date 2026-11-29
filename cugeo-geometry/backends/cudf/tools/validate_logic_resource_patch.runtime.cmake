# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_cudf_26_12_logic_resource_patch_contract
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/validate_logic_resource_patch.py"
    --checkout "${CUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_SOURCE_DIR}"
    --commit "${CUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_COMMIT}"
    --prerequisite-patch
    "${CMAKE_CURRENT_SOURCE_DIR}/patches/cudf-26.12-binary-equality-explicit-resources.patch"
    --patch
    "${CMAKE_CURRENT_SOURCE_DIR}/patches/cudf-26.12-nullable-logic-explicit-resources.patch")
