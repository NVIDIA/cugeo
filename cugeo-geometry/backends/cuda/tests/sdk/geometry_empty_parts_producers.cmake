# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_empty_members_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/empty-members-oracle.tsv")
# Exports the test's device-to-host copy counters in front of the CUDA
# entry points libcugeo_geometry_cuda imports.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_empty_parts_producers SOURCES tests/sdk/geometry_empty_parts_producers.cpp
  LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
  PROPERTIES ENABLE_EXPORTS ON ARGS "${_empty_members_fixture}" LABELS gpu sdk RUN_SERIAL TIMEOUT 120)
# Every producer's empty-part count and occupancy states. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_empty_parts_producers SANITIZERS memcheck initcheck
  ARGS "${_empty_members_fixture}" LABELS gpu sdk TIMEOUT 600)
