# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_empty_members_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/empty-members-oracle.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_geometry_empty_members SOURCES tests/sdk/geometry_empty_members.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver ARGS "${_empty_members_fixture}"
  LABELS gpu sdk RUN_SERIAL TIMEOUT 120)
# The validator's empty-part count is read after the fill, and the gather's
# after its empty-part pass. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_empty_members SANITIZERS memcheck initcheck
  ARGS "${_empty_members_fixture}" LABELS gpu sdk TIMEOUT 600)
