# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_validity_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/validity"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/validity_known_differences.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_validity_fixture SOURCES tests/sdk/validity_fixture.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart Threads::Threads cugeo::geometry_cuda_test_support
  ARGS ${_validity_fixture}
  LABELS gpu sdk region-predicate validity RUN_SERIAL TIMEOUT 300)
# The shell boxes, pair refinement, relate items, literal filter and
# measures use warp collectives, and the shell boxes are read by a later
# pass. Tier: memcheck and synccheck every merge; racecheck and initcheck,
# over the 60 s merge budget, nightly.
cugeo_geometry_cuda_add_test(NAME sdk_validity_fixture SANITIZERS memcheck synccheck
  ARGS ${_validity_fixture} LABELS gpu sdk validity TIMEOUT 1800)
cugeo_geometry_cuda_add_test(NAME sdk_validity_fixture SANITIZERS racecheck initcheck
  ARGS ${_validity_fixture} LABELS gpu sdk validity tier:nightly TIMEOUT 1800)
