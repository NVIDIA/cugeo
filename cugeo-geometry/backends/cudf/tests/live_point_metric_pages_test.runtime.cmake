# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_point_metric_pages_test
  tests/live_point_metric_pages_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  LABELS gpu relational TIMEOUT 120 RUN_SERIAL)
