# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Translation units of the two index strategies, both linked into the SDK.
set(CUGEO_GEOMETRY_CUDA_PACKED_STR_SOURCES
  src/index/packed_str_batch.cu
  src/index/packed_str_build.cu
  src/index/packed_str_cursor.cu
  src/index/packed_str_pack.cu
  src/index/packed_str_requirements.cu)
set(CUGEO_GEOMETRY_CUDA_QUADTREE_SOURCES
  src/index/quadtree_batch.cu
  src/index/quadtree_build.cu
  src/index/quadtree_cursor.cu)

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_candidate_index_objects
  src/index/candidate_index.cpp
  src/index/selection.cpp)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_packed_str_objects ${CUGEO_GEOMETRY_CUDA_PACKED_STR_SOURCES})
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_quadtree_objects ${CUGEO_GEOMETRY_CUDA_QUADTREE_SOURCES})

if(BUILD_TESTING)
  cugeo_geometry_cuda_include_registrations(tests/index)
endif()
