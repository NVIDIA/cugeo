# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sizing decoded Parquet decimals to their native width: the initcheck
# run fails on any read of a NULL row's unwritten payload.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_parquet_decimal_sizing_test
  tests/parquet_decimal_sizing_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  LABELS gpu TIMEOUT 120)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_parquet_decimal_sizing_test_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_parquet_decimal_sizing_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
