# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The release of retained WKB exports when a streamed chunk retires, before
# the next chunk's producer runs, against the SDK context's owned bytes.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_streamed_export_release_test
  tests/live_stage_streamed_export_release_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
