# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_keyed_spool_host_failure_test tests/live_keyed_spool_host_failure_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
# libcudf's pinned resource without a pool; the test's contract states why.
set_property(TEST cugeo_geometry_cudf_live_keyed_spool_host_failure_test APPEND PROPERTY ENVIRONMENT
  LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0)
