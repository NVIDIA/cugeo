# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_grouped_point_hull SOURCES tests/sdk/grouped_point_hull.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
  LABELS gpu sdk point-hull grouped RUN_SERIAL TIMEOUT 180)
# Exit 77 means "not enough free device memory": reported as skipped, not passed.
cugeo_geometry_cuda_add_test(NAME sdk_grouped_point_hull_large_group TARGET cugeo_geometry_cuda_sdk_grouped_point_hull
  ARGS large-group LABELS gpu sdk point-hull grouped large tier:on-demand RUN_SERIAL
  TIMEOUT 3600 SKIP_RETURN_CODE 77)
# The per-value label pass, a shared-memory block reduction per group, under
# the sanitizers. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_grouped_point_hull_per_value_labels TARGET cugeo_geometry_cuda_sdk_grouped_point_hull
  SANITIZERS memcheck racecheck synccheck ARGS per-value-labels LABELS gpu sdk point-hull grouped TIMEOUT 300)
