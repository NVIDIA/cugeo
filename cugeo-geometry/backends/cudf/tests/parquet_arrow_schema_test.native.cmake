# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_parquet_arrow_schema_test
  tests/parquet_arrow_schema_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private)
