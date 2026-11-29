# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# SPATIAL_JOIN's region reduction over a partitioned region input vs resident.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_partitioned_region_test
  tests/live_stage_partitioned_region_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
