# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The quadtree's own copy: the host model and the host-compiled header
# round each midpoint as the device does (--fmad=false), so no host
# compiler fuses them.
cugeo_geometry_cuda_add_test(NAME index_quadtree TARGET cugeo_geometry_cuda_quadtree
  SOURCES tests/index/quadtree.cu ${CUGEO_GEOMETRY_CUDA_QUADTREE_SOURCES}
          $<TARGET_OBJECTS:cugeo_geometry_cuda_candidate_index_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
  LANGUAGE CUDA INCLUDES include src SDK_OPTIONS OPTIONS $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
  LINK CUDA::cudart CUDA::cuda_driver
  LABELS gpu index TIMEOUT 120 RUN_SERIAL)
