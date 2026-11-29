# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_parquet_wkb_statistics_test
  tests/live_parquet_wkb_statistics_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  CXX_FLAGS -UNDEBUG -Wall -Wextra -Werror
  LABELS gpu io TIMEOUT 120)
