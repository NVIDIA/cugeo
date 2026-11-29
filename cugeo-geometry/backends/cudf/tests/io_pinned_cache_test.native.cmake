# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_io_pinned_cache_test tests/io_pinned_cache_test.cpp
  LINK cugeo_geometry_cudf kvikio::kvikio CUDA::cuda_driver LABELS gpu tier:on-demand TIMEOUT 120
  DEFINITIONS
    CUGEO_GEOMETRY_CUDF_IO_CACHE_INPUT="${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/spatialbench-q8-local-files/trip.parquet")
