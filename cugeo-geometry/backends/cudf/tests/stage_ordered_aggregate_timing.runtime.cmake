# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_stage_ordered_aggregate_timing
  tests/stage_ordered_aggregate_timing.cpp
  RUNTIME INCLUDES include src tests GENERATED_INCLUDES include private NO_TEST)
