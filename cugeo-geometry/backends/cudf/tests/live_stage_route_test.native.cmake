# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_route_test tests/live_stage_route_test.cpp
  tests/support/host_io_test.cpp tests/support/native_test_context_test.cpp RUNTIME INCLUDES include src tests GENERATED_INCLUDES include private
  LABELS gpu TIMEOUT 120)
