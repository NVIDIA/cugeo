# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include("${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/point-dwithin-srid/cases.cmake")

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_error_parity_test tests/live_stage_error_parity_test.cpp
  RUNTIME INCLUDES include src tests GENERATED_INCLUDES . include private LIVE_STAGE)
