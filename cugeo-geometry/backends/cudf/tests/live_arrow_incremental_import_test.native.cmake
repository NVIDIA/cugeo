# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_arrow_incremental_import_test
  tests/live_arrow_incremental_import_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  LABELS gpu io TIMEOUT 120)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_incremental_import_finish_publication_failures
  COMMAND cugeo_geometry_cudf_live_arrow_incremental_import_test finish_publication_failures
  LABELS gpu io TIMEOUT 120)
