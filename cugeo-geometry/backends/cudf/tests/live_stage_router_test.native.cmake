# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The device memory router: the coverage verdict's escape check and the
# attribution of concurrent contexts' temporaries (merge), and its cost per
# allocation and on host allocations beside running queries (on demand).
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_router_test tests/live_stage_router_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private
  DEFINITIONS CUGEO_GEOMETRY_CUDF_ROUTER_PARQUET="${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/spatialbench-q1-local-files/trip.parquet"
  LIVE_STAGE)
foreach(_section cost host_overhead)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_router_test_${_section}
    COMMAND cugeo_geometry_cudf_live_stage_router_test ${_section}
    LABELS gpu tier:on-demand TIMEOUT 1800 RUN_SERIAL)
endforeach()
