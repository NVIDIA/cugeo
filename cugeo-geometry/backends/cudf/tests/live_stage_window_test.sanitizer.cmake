# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_window_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_window_test>
          win_ntile_zero win_ntile_zero_streamed
          win_range_negative win_range_negative_streamed
          win_running win_running_streamed win_empty win_empty_streamed
          win_sum_overflow win_sum_overflow_streamed
          win_sum_overflow_rows win_sum_overflow_rows_streamed
          win_range_dates_out_of_range win_range_dates_out_of_range_streamed
          positional_rank_join
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
