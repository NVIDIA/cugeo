# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The corpus cases (tools/geometry_union_aggregate_oracle.py) and the
# contract's refusals, ownership and producer-stream wait. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_union_groups SOURCES tests/sdk/geometry_union_groups.cpp
  LANGUAGE CXX INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include" SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  LABELS gpu sdk geometry union RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_union_groups SANITIZERS memcheck initcheck synccheck LEAK_CHECK
  LABELS gpu sdk geometry union TIMEOUT 900)
# Racecheck runs each part in an entry of its own, within the per-entry
# budget: the corpus's cases alone in two shares, and all its groups in one
# call.
foreach(_mode peak corpus_0 corpus_1 corpus_whole contract)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_union_groups_${_mode} TARGET cugeo_geometry_cuda_sdk_geometry_union_groups
    SANITIZERS racecheck ARGS ${_mode} LABELS gpu sdk geometry union TIMEOUT 900)
endforeach()
