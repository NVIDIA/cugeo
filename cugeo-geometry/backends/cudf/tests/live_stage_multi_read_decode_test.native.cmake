# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Two Reads of one input decoding different geometry columns.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_multi_read_decode_test
  tests/live_stage_multi_read_decode_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
