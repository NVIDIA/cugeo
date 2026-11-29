# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Point/region ST_DWithin against the region-pair cursor's forced BVH and
# packed STR over the Point column's own index (benchmarks/index-traversal/
# point_dwithin_passes.cu), pair bags checked. Tier: the smoke grid, its
# bags equal row by row and to the host oracle, every merge, no timing
# asserted; the full grid on demand in windows of one n each: q from 2^10
# to 2^17, q from 2^18 to 2^20, and each radius at q = 2^22, so that each
# window fits 1800 s on the slowest device timed.
cugeo_geometry_cuda_add_test(NAME index_point_dwithin_passes_smoke TARGET cugeo_geometry_cuda_point_dwithin_passes
  SOURCES benchmarks/index-traversal/point_dwithin_passes.cu LANGUAGE CUDA SOURCE_DIR
  INCLUDES include src SDK_OPTIONS
  LINK cugeo::geometry_cuda CUDA::cudart CUDA::cuda_driver
  ARGS --grid smoke --allocators pooled-device --reps 1 LABELS gpu index RUN_SERIAL TIMEOUT 300)
foreach(_n_log2 16 18 20 22)
  math(EXPR _n "1 << ${_n_log2}")
  cugeo_geometry_cuda_add_test(NAME index_point_dwithin_passes_n${_n_log2}_q10_17
    TARGET cugeo_geometry_cuda_point_dwithin_passes
    ARGS --grid full --allocators pooled-device --n ${_n} --q 1024,4096,8192,16384,32768,65536,131072
    LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
  cugeo_geometry_cuda_add_test(NAME index_point_dwithin_passes_n${_n_log2}_q18_20
    TARGET cugeo_geometry_cuda_point_dwithin_passes
    ARGS --grid full --allocators pooled-device --n ${_n} --q 262144,524288,1048576
    LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
  foreach(_radius 0.1 0.5 2)
    string(REPLACE "." "_" _radius_name "${_radius}")
    cugeo_geometry_cuda_add_test(NAME index_point_dwithin_passes_n${_n_log2}_q22_r${_radius_name}
      TARGET cugeo_geometry_cuda_point_dwithin_passes
      ARGS --grid full --allocators pooled-device --n ${_n} --q 4194304 --radii ${_radius}
      LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
  endforeach()
endforeach()
