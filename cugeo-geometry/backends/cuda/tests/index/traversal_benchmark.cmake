# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The candidate-query benchmark (benchmarks/index-traversal).
cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_index_traversal_benchmark
  SOURCES benchmarks/index-traversal/traversal_benchmark.cu
          benchmarks/index-traversal/fixtures.cu
          $<TARGET_OBJECTS:cugeo_geometry_cuda_packed_str_objects>
          $<TARGET_OBJECTS:cugeo_geometry_cuda_quadtree_objects>
          $<TARGET_OBJECTS:cugeo_geometry_cuda_candidate_index_objects>
          $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
  LANGUAGE CUDA INCLUDES include src SDK_OPTIONS LINK CUDA::cudart CUDA::cuda_driver NO_TEST)
# Tiny fixed-size run so the benchmark and its oracle checks cannot rot.
cugeo_geometry_cuda_add_test(NAME index_traversal_benchmark_smoke TARGET cugeo_geometry_cuda_index_traversal_benchmark
  ARGS --smoke LABELS gpu index RUN_SERIAL TIMEOUT 300)
# The packed STR single-query cursor rows: one whole-domain query, point
# queries on 20K- and 1M-row trees, box queries. Tier: on demand.
cugeo_geometry_cuda_add_test(NAME index_traversal_benchmark_cursors TARGET cugeo_geometry_cuda_index_traversal_benchmark
  ARGS --runs 3 --only "whole-domain" --only "x 1K points" --only "1M boxes x 1M boxes"
  LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
# The quadtree single-query cursor rows: wide queries (the root box, a
# quarter, a line) over uniform and clustered points, and region queries on
# 1M- and 6M-point trees. Tier: on demand.
cugeo_geometry_cuda_add_test(NAME index_traversal_benchmark_quadtree_cursors TARGET cugeo_geometry_cuda_index_traversal_benchmark
  ARGS --runs 5 --only "quadtree 1M uniform, one" --only "quadtree 1M clustered, one"
       --only "quadtree 1M points x 100 regions" --only "quadtree 1M points x 1K regions"
       --only "quadtree 6M points x 1K regions"
  LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
# The batch cursors' rows: the automatic schedule and each forced walk form
# on every packed STR and quadtree scenario, and the schedule sweep around
# the walk-form limits, under continuation paging and, for candidate
# results, under the region-pair cursor's planned paging. Tier: on demand.
# The batch rows take over 1800 s on an A16 (L = 15,360).
cugeo_geometry_cuda_add_test(NAME index_traversal_benchmark_batch TARGET cugeo_geometry_cuda_index_traversal_benchmark
  ARGS --runs 5 --no-cursors LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 5400)
cugeo_geometry_cuda_add_test(NAME index_traversal_benchmark_sweep TARGET cugeo_geometry_cuda_index_traversal_benchmark
  ARGS --runs 5 --sweep LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
