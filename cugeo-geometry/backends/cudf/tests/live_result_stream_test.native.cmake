# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_result_stream_test
  "held=large_join,held_to_end,held_refusal"
  rest)
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_result_stream_test tests/live_result_stream_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
