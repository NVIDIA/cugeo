# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION against the retained ST_UnaryUnion
# answers (contracts/areal-unary-union.md).
set(_unary_union_corpus "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures")
cugeo_geometry_cuda_add_test(NAME sdk_geometry_unary_union SOURCES tests/sdk/geometry_unary_union.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  ARGS "${_unary_union_corpus}" LABELS gpu sdk union RUN_SERIAL TIMEOUT 300)
# Tier: the merge-tier memcheck runs records alone sampled, every eighth of
# each outcome, within the per-entry budget; the column, suppression,
# refusal, producer-order and lifetime checks run whole. The nightly entry
# runs every record.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_unary_union_sampled TARGET cugeo_geometry_cuda_sdk_geometry_unary_union
  SANITIZERS memcheck LEAK_CHECK ARGS "${_unary_union_corpus}" --sampled LABELS gpu sdk union TIMEOUT 900)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_unary_union SANITIZERS memcheck LEAK_CHECK
  ARGS "${_unary_union_corpus}" LABELS gpu sdk union tier:nightly TIMEOUT 900)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_unary_union SANITIZERS initcheck
  ARGS "${_unary_union_corpus}" LABELS gpu sdk union TIMEOUT 900)
