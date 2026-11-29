# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_breaker_geometry_test
  tests/live_stage_breaker_geometry_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
# Tier: every merge. One GPU: the sections that carry geometry through
# libcudf's ordered searches and sorts, with every libcudf copy made
# through its exported copy functions reading a host source late
# (cudf-interop's tests/support/late_h2d_cudf.cpp); each run delays at
# least one forwarded copy.
foreach(_section geometry_through_breakers metric_top_k_geometry)
  cugeo_geometry_cuda_late_h2d_test(cugeo_geometry_cudf_live_stage_breaker_geometry_test_late_h2d_${_section}
    cugeo_geometry_cudf_live_stage_breaker_geometry_test ARGS ${_section}
    FORWARDER cugeo_geometry_cudf_late_h2d_cudf FORWARDED libcudf LABELS gpu TIMEOUT 1800)
endforeach()
