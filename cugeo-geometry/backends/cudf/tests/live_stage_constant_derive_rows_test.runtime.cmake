# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_constant_derive_rows_test
  tests/live_stage_constant_derive_rows_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private
  LABELS gpu TIMEOUT 120)
