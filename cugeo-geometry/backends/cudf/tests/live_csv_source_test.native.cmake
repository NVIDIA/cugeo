# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_csv_source_test tests/live_csv_source_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
# The CSV reader faults raise CUDA errors from a separate hidden-visibility
# library, as libcudf does.
target_link_libraries(cugeo_geometry_cudf_live_csv_source_test PRIVATE
  cugeo_geometry_cudf_cuda_error_producer)
