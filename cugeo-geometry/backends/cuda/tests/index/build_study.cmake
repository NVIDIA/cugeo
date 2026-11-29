# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Construction and update study (tests/index/build_study.cu): prototype
# mechanisms against the quadtree build. Tier: smoke, self-test
# and the sanitizer runs of the smoke fixtures every merge; the measured
# study on demand.
cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_index_build_study
  SOURCES tests/index/build_study.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_quadtree_objects>
          $<TARGET_OBJECTS:cugeo_geometry_cuda_candidate_index_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
  LANGUAGE CUDA INCLUDES include src SDK_OPTIONS LINK CUDA::cudart CUDA::cuda_driver NO_TEST)
foreach(_mode smoke self-test)
  cugeo_geometry_cuda_add_test(NAME index_build_study_${_mode} TARGET cugeo_geometry_cuda_index_build_study ARGS --${_mode}
    LABELS gpu index RUN_SERIAL TIMEOUT 300)
endforeach()
# memcheck covers the study's own kernels and buffers and skips the batch
# cursor queries, whose kernels index_traversal_differential_memcheck
# covers; initcheck also runs the cursors over the study's built trees.
cugeo_geometry_cuda_add_test(NAME index_build_study SANITIZERS memcheck ARGS --smoke --no-cursors
  LABELS gpu index TIMEOUT 600)
cugeo_geometry_cuda_add_test(NAME index_build_study SANITIZERS initcheck ARGS --smoke
  LABELS gpu index TIMEOUT 600)
cugeo_geometry_cuda_add_test(NAME index_build_study ARGS --runs 5
  LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
