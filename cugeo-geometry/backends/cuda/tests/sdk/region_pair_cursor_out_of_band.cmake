# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Out-of-band ST_Intersects pairs against the sequential classifier, run
# on the device as the oracle with the SDK's floating-point model. The
# sanitizers run the designed rows only, racecheck only their designed
# pairs, each with first match on two representative rows; refine's warp
# collectives make racecheck and synccheck part of every merge. Memcheck of
# first match over every designed row is nightly.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_out_of_band SOURCES tests/sdk/region_pair_cursor_out_of_band.cu
  LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" SDK_OPTIONS
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_out_of_band SANITIZERS memcheck synccheck
  ARGS --designed LABELS gpu sdk region-predicate TIMEOUT 1200)
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_out_of_band SANITIZERS racecheck
  ARGS --designed-pairs LABELS gpu sdk region-predicate TIMEOUT 1200)
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_out_of_band_first_match
  TARGET cugeo_geometry_cuda_sdk_region_pair_cursor_out_of_band SANITIZERS memcheck
  ARGS --designed-first-match LABELS gpu sdk region-predicate tier:nightly TIMEOUT 1200)
