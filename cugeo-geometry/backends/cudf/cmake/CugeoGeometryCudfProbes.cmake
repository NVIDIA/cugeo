# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

function(cugeo_geometry_cudf_add_probe target source)
  add_executable("${target}" "${source}")
  target_compile_features("${target}" PRIVATE cxx_std_20)
  target_compile_options("${target}" PRIVATE -Wall -Wextra -Wpedantic)
  target_link_libraries("${target}" PRIVATE ${ARGN})
endfunction()

cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_probe probes/pair_pipeline.cpp
                       cudf::cudf cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart)
target_include_directories(cugeo_geometry_cudf_probe PRIVATE
                           "${CUGEO_GEOMETRY_CUDA_PREFIX}/share/cugeo-geometry-cuda/examples")
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_pair_lifetime_failure_probe
                       probes/pair_lifetime_failure.cpp cudf::cudf
                       cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart Threads::Threads)
target_include_directories(cugeo_geometry_cudf_pair_lifetime_failure_probe PRIVATE
                           "${CUGEO_GEOMETRY_CUDA_PREFIX}/share/cugeo-geometry-cuda/examples")

add_executable(cugeo_geometry_cudf_stream_calibration probes/stream_calibration.cu)
target_compile_features(cugeo_geometry_cudf_stream_calibration PRIVATE cuda_std_20)
target_link_libraries(cugeo_geometry_cudf_stream_calibration PRIVATE CUDA::cudart)

cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_allocator_probe probes/allocator_routing.cpp
                       cudf::cudf CUDA::cudart)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_minmax_failure_probe probes/minmax_failure.cpp
                       cudf::cudf CUDA::cudart)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_boolean_probe probes/boolean_semantics.cpp
                       cudf::cudf CUDA::cudart)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_float_equality_probe probes/float_equality.cpp
                       cudf::cudf CUDA::cudart)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_float_conversion_probe probes/float_conversion.cpp
                       cudf::cudf CUDA::cudart)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_wide_count_probe probes/wide_count.cpp
                       cudf::cudf CUDA::cudart)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_mask_boundaries_probe probes/mask_copy_boundaries.cpp
                       cudf::cudf CUDA::cudart)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_validity_copy_probe probes/validity_copy.cpp
                       cudf::cudf CUDA::cudart)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_minmax_resources_probe probes/minmax_resources.cpp
                       cudf::cudf CUDA::cudart)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_minmax_concurrent_resources_probe
                       probes/minmax_concurrent_resources.cpp cudf::cudf CUDA::cudart
                       Threads::Threads)
cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_filter_resources_probe probes/filter_resources.cpp
                       cudf::cudf CUDA::cudart)

option(CUGEO_GEOMETRY_CUDF_RESOURCE_PATCH_PROBES "Build probes of patched descriptor APIs" OFF)
if(CUGEO_GEOMETRY_CUDF_RESOURCE_PATCH_PROBES)
  add_executable(cugeo_geometry_cudf_descriptor_resources_probe probes/descriptor_resources.cu)
  target_compile_features(cugeo_geometry_cudf_descriptor_resources_probe
                          PRIVATE cxx_std_20 cuda_std_20)
  target_link_libraries(cugeo_geometry_cudf_descriptor_resources_probe
                        PRIVATE cudf::cudf CUDA::cudart)
endif()

option(CUGEO_GEOMETRY_CUDF_GROUPBY_RESOURCE_PROBES
       "Build probes of explicit streaming resources" OFF)
if(CUGEO_GEOMETRY_CUDF_GROUPBY_RESOURCE_PROBES)
  cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_streaming_resources_probe
                         probes/streaming_resources.cpp cudf::cudf CUDA::cudart)
  cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_streaming_concurrent_resources_probe
                         probes/streaming_concurrent_resources.cpp cudf::cudf CUDA::cudart
                         Threads::Threads)
  cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_aggregation_semantics_probe
                         probes/aggregation_semantics.cpp cudf::cudf CUDA::cudart)
endif()

option(CUGEO_GEOMETRY_CUDF_Q5_RESOURCE_PROBES
       "Build the Q5 dependency resource-routing probe" OFF)
if(CUGEO_GEOMETRY_CUDF_Q5_RESOURCE_PROBES AND NOT CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING)
  message(FATAL_ERROR
    "CUGEO_GEOMETRY_CUDF_Q5_RESOURCE_PROBES needs the patched libcudf: it calls "
    "sorted_order_with_resources, partition_with_resources, "
    "streaming_hash_join::inner_join_with_max_output_size and "
    "streaming_groupby::finalize(stream, memory_resources), which stock libcudf lacks, "
    "and asserts that no temporary reaches a zero-budget current resource, which stock "
    "libcudf does not guarantee. Use a build whose manifest lists every "
    "CUGEO_GEOMETRY_CUDF_STRICT_ROUTING_PATCH_IDS patch")
endif()
if(CUGEO_GEOMETRY_CUDF_Q5_RESOURCE_PROBES)
  cugeo_geometry_cudf_add_probe(cugeo_geometry_cudf_q5_explicit_resources_probe
                         probes/q5_explicit_resources.cpp cudf::cudf CUDA::cudart
                         Threads::Threads)
  target_compile_options(cugeo_geometry_cudf_q5_explicit_resources_probe PRIVATE -Werror)
  if(CUGEO_GEOMETRY_CUDF_BUILD_TESTS)
    add_test(NAME cugeo_geometry_cudf_q5_explicit_resources
             COMMAND cugeo_geometry_cudf_q5_explicit_resources_probe)
    set_tests_properties(cugeo_geometry_cudf_q5_explicit_resources PROPERTIES TIMEOUT 300)
  endif()
endif()

if(CUGEO_GEOMETRY_CUDF_BUILD_TESTS)
  add_test(NAME cugeo_geometry_cudf_pair_pipeline COMMAND cugeo_geometry_cudf_probe)
  set_tests_properties(cugeo_geometry_cudf_pair_pipeline PROPERTIES TIMEOUT 180)
  add_test(NAME cugeo_geometry_cudf_allocator_routing COMMAND cugeo_geometry_cudf_allocator_probe)
  set_tests_properties(cugeo_geometry_cudf_allocator_routing PROPERTIES TIMEOUT 180)
  foreach(_budget IN ITEMS 0 256 512 768 1024)
    add_test(NAME cugeo_geometry_cudf_minmax_failure_${_budget}
             COMMAND cugeo_geometry_cudf_minmax_failure_probe ${_budget})
    set_tests_properties(cugeo_geometry_cudf_minmax_failure_${_budget} PROPERTIES TIMEOUT 180)
  endforeach()
  add_test(NAME cugeo_geometry_cudf_boolean_semantics COMMAND cugeo_geometry_cudf_boolean_probe)
  add_test(NAME cugeo_geometry_cudf_float_equality COMMAND cugeo_geometry_cudf_float_equality_probe)
  foreach(_mode IN ITEMS direct gather gather-zero-padding)
    add_test(NAME cugeo_geometry_cudf_validity_copy_${_mode}
             COMMAND cugeo_geometry_cudf_validity_copy_probe ${_mode})
  endforeach()
  set_tests_properties(cugeo_geometry_cudf_boolean_semantics cugeo_geometry_cudf_float_equality
    cugeo_geometry_cudf_validity_copy_direct cugeo_geometry_cudf_validity_copy_gather
    cugeo_geometry_cudf_validity_copy_gather-zero-padding PROPERTIES TIMEOUT 180)
endif()
