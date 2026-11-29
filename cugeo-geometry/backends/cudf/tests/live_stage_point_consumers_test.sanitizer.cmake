# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck of the Point-layout conversion of region-layout Point rows by
# each consumer taking a Point operand (the point-pair metric, the grouped
# hull area, the fused ST_DWithin TopK and region count, the grouped region
# aggregate, the Point x Point join, the indexed residual, KNN's AVG TopK,
# ST_Distance, a topology predicate of two per-row operands, a two-join
# count, and the keyed self-join's Point equality join, those with a general
# path also declining every
# conversion), of the region count's conversion declined by an injected
# CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED or host allocation failure and ended by a device
# fault, of the grouped hull area's refused for capacity and split by its
# member retry, of the Point x Point join over an upstream join's pages, inner and
# LEFT, switching to its region-pair strategy at a later page's declined
# conversion, and of its negative radius over EMPTY rows with that conversion
# declined. Tier: every merge, in three entries: the joins' pages and the
# pair consumers, the region counts, and the rest.
#
# compute-sanitizer memcheck stops cub::DeviceTopK with an illegal
# instruction in sm_103 code from nvcc 13.2 or newer
# (KnnAverageSanitizerTests.cmake). Where that defect applies, the entries
# run every section but knn, KNN's AVG TopK, which the unsanitized test
# still runs. The exclusion lasts while the gate's compute-sanitizer has the
# defect.
cugeo_geometry_cudf_topk_memcheck_defect(_topk_memcheck_defect
  CUDA_VERSION "${CMAKE_CUDA_COMPILER_VERSION}"
  ARCHITECTURES ${CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES})
foreach(_point_consumers IN ITEMS
        "memcheck;metric,hull,metric_top_k,region_count,grouped_region,point_join,residual,knn,point_operand_capacity,hull_conversion_capacity,point_join_negative_empty,distance"
        "pages_memcheck;point_join_pages,point_join_pages_left,pair_predicate,region_pairs"
        "join_chain_memcheck;join_chain")
  list(GET _point_consumers 0 _suffix)
  list(GET _point_consumers 1 _sections)
  string(REPLACE "," ";" _sections "${_sections}")
  if(_topk_memcheck_defect)
    list(REMOVE_ITEM _sections knn)
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_point_consumers_test_${_suffix}
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cudf_live_stage_point_consumers_test> ${_sections}
    LABELS gpu sanitizer TIMEOUT 1200 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
endforeach()
