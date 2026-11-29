# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set_source_files_properties(src/device/point_pair_metric.cu PROPERTIES
  COMPILE_OPTIONS "--fmad=true")

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_sdk_objects
  src/api/csv_structure.cpp
  src/api/decimal_parse.cpp
  src/api/device_free_memory.cpp
  src/api/distance_pairs.cpp
  src/api/geojson.cpp
  src/api/geometry_collect_groups.cpp
  src/api/geometry_constructors.cpp
  src/api/geometry_make_line.cpp
  src/api/geometry_export.cpp
  src/api/geometry_fill.cpp
  src/api/geometry_functions.cpp
  src/api/geometry_gather.cpp
  src/api/geometry_geography.cpp
  src/api/geometry_relabel.cpp
  src/api/point_gather.cpp
  src/api/point_metric.cpp
  src/api/point_pair_metric.cpp
  src/api/region_pair_cursor.cpp
  src/api/region_pairs.cpp
  src/api/wkb_states.cpp
  src/api/wkt_decode.cpp
  src/device/collection_extract.cu
  src/device/distance_pairs.cu
  src/device/geography_cast.cu
  src/device/geometry_boundary.cu
  src/device/geometry_collect_groups.cu
  src/device/geometry_constructors.cu
  src/device/geometry_make_line.cu
  src/device/geometry_functions.cu
  src/device/geometry_gather.cu
  src/device/geometry_hull.cu
  src/device/intersects_operand.cu
  src/device/nearest_leaves.cu
  src/device/nearest_search.cu
  src/device/pair_rows.cu
  src/device/point_gather.cu
  src/device/point_metric_filter.cu
  src/device/point_pair_metric.cu
  src/device/point_region_nearest.cu
  src/device/point_regions.cu
  src/device/region_pair_candidates.cu
  src/device/region_selection.cu
  src/device/selected_relate.cu
  src/device/selected_region_pairs.cu
  src/io/csv_structure.cu
  src/io/decimal_column.cu
  src/io/geometry_export.cu
  src/io/geometry_order_key.cu
  src/io/geometry_wkt.cu
  src/io/wkb_states.cu
  src/providers/candidate_strategy.cpp
  src/providers/csv_structure.cpp
  src/providers/cuda_cpp.cpp
  src/providers/decimal_parse.cpp
  src/providers/distance_pairs.cpp
  src/providers/flatgeobuf_decode.cpp
  src/providers/geoarrow_import.cpp
  src/providers/geojson_frame.cpp
  src/providers/geometry_boundary.cpp
  src/providers/geometry_buffer.cpp
  src/providers/geometry_collection_extract.cpp
  src/providers/geometry_collect_groups.cpp
  src/providers/geometry_constructors.cpp
  src/providers/geometry_make_line.cpp
  src/providers/geometry_export.cpp
  src/providers/geometry_fill.cpp
  src/providers/geometry_functions.cpp
  src/providers/geometry_gather.cpp
  src/providers/geometry_hull.cpp
  src/providers/geometry_intersects_operand.cpp
  src/providers/geometry_make_valid.cpp
  src/providers/geometry_overlay.cpp
  src/providers/geometry_relabel.cpp
  src/providers/geometry_unary_union.cpp
  src/providers/geometry_union_groups.cpp
  src/providers/group_keys.cpp
  src/providers/grouped_point_hull.cpp
  src/providers/nearest_leaves.cpp
  src/providers/paired.cpp
  src/providers/point_gather.cpp
  src/providers/point_metric_cursor.cpp
  src/providers/point_pair_metric_cursor.cpp
  src/providers/point_region_knn_bound.cpp
  src/providers/point_region_nearest_cursor.cpp
  src/providers/point_region_reduction.cpp
  src/providers/region_pair_area.cpp
  src/providers/region_pair_cursor.cpp
  src/providers/region_pairs.cpp
  src/providers/region_selection.cpp
  src/providers/region_source.cpp
  src/providers/selected_index.cpp
  src/providers/selected_relate.cpp
  src/providers/selected_region_pairs.cpp
  src/providers/shapefile_decode.cpp
  src/providers/text_decode.cpp
  src/providers/validation.cu
  src/providers/wkb_host_ingress.cpp
  src/providers/wkb_states.cpp)
# The public entry points, with no provider: the provider-boundary test links
# them against its own provider table.
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_api_boundary_objects
  src/api/api.cpp
  src/api/cursor.cpp
  src/api/group_key_check.cpp
  src/api/grouped_point_hull.cpp
  src/api/jobs.cpp
  src/api/point_region_classification.cpp
  src/api/point_region_knn_bound.cpp
  src/api/point_region_nearest.cpp
  src/api/point_region_reduction.cpp
  src/api/proximity.cpp
  src/api/region_pair_area.cpp
  src/api/region_selection.cpp
  src/api/selected_relate.cpp
  src/api/selected_region_pairs.cpp)
# Decoders the IO tests drive through their private bridges.
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_wkb_decode_objects
  src/io/wkb_decode.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_wkt_read_objects
  src/io/text_reader.cu
  src/io/wkt_read.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_geojson_read_objects
  src/io/geojson_read.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_geojson_frame_objects
  src/io/geojson_frame.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_geoarrow_import_objects
  src/io/geoarrow_import.cu
  src/io/geoarrow_schema.cpp)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_shapefile_decode_objects
  src/io/shapefile_decode.cu
  src/io/shapefile_index.cpp)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_flatgeobuf_decode_objects
  src/io/flatgeobuf_decode.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_wkb_hex_objects
  src/io/wkb_hex.cu)
# Device passes their tests drive through internal entry points.
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_point_region_knn_bound_objects
  src/device/point_region_knn_bound.cu
  src/device/point_region_knn_bound_order.cu
  src/device/point_region_knn_bound_walk.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_region_pair_cursor_objects
  src/device/region_pair_cursor.cu
  src/device/region_pair_relate.cu
  src/device/region_pairs.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_empty_parts_objects
  src/device/empty_parts.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_region_pair_area_objects
  src/device/region_pair_area.cu)
# The segmented convex hull pass the scalar and grouped hulls share, and the
# grouped Point hull: each linked into the SDK and into the tests of its passes.
foreach(hull_objects IN ITEMS convex_hull:src/device/segments/convex_hulls.cu
                              grouped_point_hull:src/device/grouped_point_hull.cu)
  string(REPLACE ":" ";" hull_objects "${hull_objects}")
  list(GET hull_objects 0 hull_name)
  list(GET hull_objects 1 hull_source)
  add_library(cugeo_geometry_cuda_${hull_name}_objects OBJECT ${hull_source})
  cugeo_geometry_cuda_follow_properties(cugeo_geometry_cuda_${hull_name}_objects)
  target_include_directories(cugeo_geometry_cuda_${hull_name}_objects PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(cugeo_geometry_cuda_${hull_name}_objects PRIVATE
    "$<TARGET_PROPERTY:cugeo_geometry_cuda,COMPILE_OPTIONS>")
  target_link_libraries(cugeo_geometry_cuda_${hull_name}_objects PRIVATE ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
  target_sources(cugeo_geometry_cuda PRIVATE $<TARGET_OBJECTS:cugeo_geometry_cuda_${hull_name}_objects>)
endforeach()
# The point-region reduction with the proximity query lanes its DWithin
# continuation is sized by: one compilation, linked into the SDK and into the
# test of its resident-lane contract.
add_library(cugeo_geometry_cuda_point_region_reduction_objects OBJECT
  src/device/point_region_reduction.cu
  src/fragments/proximity_query.cu)
cugeo_geometry_cuda_follow_properties(cugeo_geometry_cuda_point_region_reduction_objects)
target_include_directories(cugeo_geometry_cuda_point_region_reduction_objects PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(cugeo_geometry_cuda_point_region_reduction_objects PRIVATE
  "$<TARGET_PROPERTY:cugeo_geometry_cuda,COMPILE_OPTIONS>")
target_link_libraries(cugeo_geometry_cuda_point_region_reduction_objects PRIVATE CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
target_sources(cugeo_geometry_cuda PRIVATE $<TARGET_OBJECTS:cugeo_geometry_cuda_point_region_reduction_objects>)
# The whole-domain Point order, its own objects so the coverage proof links them.
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_point_region_order_objects
  src/device/point_region_order.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_point_region_classification_objects
  src/api/point_dwithin_join.cpp
  src/device/point_dwithin_join.cu
  src/device/point_region_classification.cu
  src/providers/point_dwithin_join.cpp
  src/providers/point_region_classification.cpp
  src/providers/point_region_order.cpp)
include(cmake/ClassificationTargets.cmake)
include(cmake/FragmentTargets.cmake)
include(cmake/ProximityTargets.cmake)
include(cmake/ResourceTargets.cmake)
include(cmake/AllocationTargets.cmake)
target_link_libraries(cugeo_geometry_cuda PRIVATE Threads::Threads)
set_target_properties(cugeo_geometry_cuda PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
option(CUGEO_GEOMETRY_CUDA_BUILD_EXAMPLES "Build direct C/C++ SDK consumers" ON)
if(CUGEO_GEOMETRY_CUDA_BUILD_EXAMPLES)
  cugeo_geometry_cuda_include_registrations(tests/sdk/examples)
endif()
if(BUILD_TESTING)
  cugeo_geometry_cuda_include_registrations(tests/sdk)
endif()
include(cmake/ProximitySdkTargets.cmake)
include(cmake/NearestTargets.cmake)
include(cmake/DeviceKernelTargets.cmake)
include(cmake/IoTargets.cmake)
install(DIRECTORY examples/ DESTINATION "${CMAKE_INSTALL_DATADIR}/cugeo-geometry-cuda/examples")
install(FILES
  tests/sdk/literal_region_filter.cpp
  tests/sdk/literal_region_filter_abi.c
  DESTINATION "${CMAKE_INSTALL_DATADIR}/cugeo-geometry-cuda/examples")
