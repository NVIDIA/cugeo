# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# MakeValid against the captured ST_MakeValid rows (wkb_result_records.hpp,
# generated in IoTargets.cmake).
cugeo_geometry_cuda_add_test(NAME sdk_makevalid SOURCES tests/sdk/makevalid.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}"
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk geometry RUN_SERIAL TIMEOUT 300)
# The warp-collective crossing and WKB writer passes and the region union
# engine behind the repair. Tier: every merge, except the full racecheck,
# over the 60 s merge budget: nightly; every merge racecheck runs every
# check but the budget sweep, whose repairs run the same kernels, in two
# entries.
cugeo_geometry_cuda_add_test(NAME sdk_makevalid SANITIZERS memcheck initcheck racecheck synccheck LEAK_CHECK
  LABELS gpu sdk geometry TIMEOUT 1800)
set_property(TEST sdk_makevalid_racecheck APPEND PROPERTY LABELS tier:nightly)
cugeo_geometry_cuda_add_test(NAME sdk_makevalid_reference TARGET cugeo_geometry_cuda_sdk_makevalid SANITIZERS racecheck
  ARGS --only reference admission LABELS gpu sdk geometry TIMEOUT 1800)
cugeo_geometry_cuda_add_test(NAME sdk_makevalid_gathered TARGET cugeo_geometry_cuda_sdk_makevalid SANITIZERS racecheck
  ARGS --only gathered refusals LABELS gpu sdk geometry TIMEOUT 1800)
