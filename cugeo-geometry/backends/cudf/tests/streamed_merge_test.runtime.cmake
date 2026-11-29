# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_streamed_merge_test tests/streamed_merge_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  CXX_FLAGS -UNDEBUG -Wall -Wextra -Werror
  LABELS gpu TIMEOUT 120)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_streamed_merge_test_refusal_sweep
  COMMAND cugeo_geometry_cudf_streamed_merge_test refusal_sweep
  LABELS gpu tier:nightly TIMEOUT 600)
