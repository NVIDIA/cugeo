# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Timing probes over the stage runtime, run by hand and not ctests: an
# equality join over SpatialBench Parquet, and the ORDERED Float8 AVG
# aggregate state over repeated and new groups.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_stage_equi_join_timing tests/stage_equi_join_timing.cpp
  RUNTIME INCLUDES include src tests GENERATED_INCLUDES include private NO_TEST)
