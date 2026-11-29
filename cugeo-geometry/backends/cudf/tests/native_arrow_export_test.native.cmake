# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_native_arrow_export_test tests/native_arrow_export_test.cpp
  RUNTIME INCLUDES include src GENERATED_INCLUDES include private
  DEFINITIONS
    CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED=${CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED})
