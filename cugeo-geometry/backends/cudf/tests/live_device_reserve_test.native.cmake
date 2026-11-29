# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The process owner's reservation of the process pool through the public
# call, with "refused" a refused one trimmed back, and with "unreadable" one
# whose usage reading after the growth fails. Each run reserves up to 4 GiB of
# device 0. "idle", "two_contexts" and "exit" check the idle release of the
# pool's reserve between executions, beside another context's executions and
# at process exit.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_device_reserve_test tests/live_device_reserve_test.cpp
  RUNTIME INCLUDES include src tests GENERATED_INCLUDES include private
  LABELS gpu TIMEOUT 600 RUN_SERIAL SKIP_RETURN_CODE 77)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_device_reserve_refused_test
  COMMAND $<TARGET_FILE:cugeo_geometry_cudf_live_device_reserve_test> refused LABELS gpu TIMEOUT 600 RUN_SERIAL)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_device_reserve_unreadable_test
  COMMAND $<TARGET_FILE:cugeo_geometry_cudf_live_device_reserve_test> unreadable LABELS gpu TIMEOUT 600 RUN_SERIAL)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_device_reserve_idle_test
  COMMAND $<TARGET_FILE:cugeo_geometry_cudf_live_device_reserve_test> idle LABELS gpu TIMEOUT 600 RUN_SERIAL)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_device_reserve_two_contexts_test
  COMMAND $<TARGET_FILE:cugeo_geometry_cudf_live_device_reserve_test> two_contexts LABELS gpu TIMEOUT 600
  RUN_SERIAL)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_device_reserve_exit_test
  COMMAND $<TARGET_FILE:cugeo_geometry_cudf_live_device_reserve_test> exit LABELS gpu TIMEOUT 900 RUN_SERIAL)
