# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_selected_regions_objects src/preparation/selected_regions.cu)

if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME preparation_point_region_y_policy SOURCES tests/preparation/point_region_y_policy.cpp
    LANGUAGE CXX INCLUDES src/preparation LABELS host preparation)
  cugeo_geometry_cuda_add_test(NAME preparation_point_region_y_key SOURCES tests/preparation/point_region_y_key.cpp
    LANGUAGE CXX INCLUDES src/preparation LABELS host preparation)
  # Include src/runtime/query.cu only for internal-linkage helpers or conflicting kernel
  # definitions. Reference-graded clients must link the SDK objects.
  function(cugeo_geometry_cuda_preparation_query_target suffix source)
    cmake_parse_arguments(PARSE_ARGV 2 _query "PRIVATE_QUERY_BUILD" "" "LINK")
    set(_query_objects $<TARGET_OBJECTS:cugeo_geometry_cuda_query_objects>)
    set(_query_definitions "")
    if(_query_PRIVATE_QUERY_BUILD)
      set(_query_objects ${CMAKE_CURRENT_SOURCE_DIR}/src/device/region_pair_facts.cu)
      set(_query_definitions CUGEO_GEOMETRY_CUDA_PREPARATION_QUERY_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/query.cu")
    endif()
    cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_preparation_${suffix}
      SOURCES ${source} $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects> ${_query_objects}
              $<TARGET_OBJECTS:cugeo_geometry_cuda_free_memory_objects> LANGUAGE CUDA
      DEFINITIONS ${_query_definitions} INCLUDES include src SDK_OPTIONS
      LINK CUDA::cudart CUDA::cuda_driver Threads::Threads ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET} ${_query_LINK}
      ${_query_UNPARSED_ARGUMENTS})
  endfunction()
  # Launches src/runtime/query.cu's internal-linkage start_points and match_step kernels.
  cugeo_geometry_cuda_preparation_query_target(count_contracts tests/preparation/count_contracts.cu PRIVATE_QUERY_BUILD
    NAME preparation_count_contracts LABELS gpu preparation RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME preparation_count_contracts SANITIZERS memcheck initcheck racecheck synccheck
    LABELS gpu preparation TIMEOUT 600)
  foreach(_proof IN ITEMS group_dictionary radix_range)
    cugeo_geometry_cuda_add_test(NAME preparation_${_proof} SOURCES tests/preparation/${_proof}.cu LANGUAGE CUDA
      INCLUDES src/preparation SDK_OPTIONS LINK CUDA::cudart ${CMAKE_DL_LIBS}
      LABELS gpu preparation RUN_SERIAL TIMEOUT 180)
  endforeach()
  set(_preparation_faults "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_preparation_faults>")
  cugeo_geometry_cuda_add_test(NAME preparation_integration SOURCES tests/preparation/integration.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
    LABELS gpu preparation RUN_SERIAL TIMEOUT 180 ENVIRONMENT "${_preparation_faults}")
  cugeo_geometry_cuda_preparation_query_target(device_grouping tests/preparation/device_grouping.cu
    LINK ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support NAME preparation_device_grouping
    LABELS gpu preparation RUN_SERIAL TIMEOUT 180 ENVIRONMENT "${_preparation_faults}")
  # Launches query.cu's internal-linkage pad_order and parents kernels.
  cugeo_geometry_cuda_preparation_query_target(tree_bounds tests/preparation/tree_bounds.cu PRIVATE_QUERY_BUILD
    NAME preparation_tree_bounds LABELS gpu preparation RUN_SERIAL TIMEOUT 180)
  # Calls query.cu's internal-linkage local_check, and drives region_bounds.cuh,
  # which defines singleton_group with external linkage as query.cu's objects do.
  cugeo_geometry_cuda_preparation_query_target(bounds_grouping tests/preparation/bounds_grouping.cu PRIVATE_QUERY_BUILD
    NAME preparation_bounds_grouping LABELS gpu preparation RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME preparation_region_bounds_oracle SOURCES tests/preparation/region_bounds_oracle.cu
    LANGUAGE CUDA INCLUDES include src SDK_OPTIONS LINK CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
    LABELS gpu preparation index RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME preparation_region_bounds_oracle SANITIZERS memcheck initcheck racecheck synccheck
    LABELS gpu preparation index TIMEOUT 900)
  cugeo_geometry_cuda_preparation_query_target(point_region_y_adversarial tests/preparation/point_region_y_adversarial.cu
    LINK ${CMAKE_DL_LIBS} NAME preparation_point_region_y_adversarial
    LABELS gpu preparation region-predicate RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_preparation_query_target(superblock_adversarial tests/preparation/superblock_adversarial.cu
    LINK ${CMAKE_DL_LIBS} NAME preparation_superblock_adversarial
    LABELS gpu preparation region-predicate RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_preparation_query_target(point_region_coverage tests/preparation/point_region_coverage.cu
    LINK ${CMAKE_DL_LIBS} NAME preparation_point_region_coverage
    LABELS gpu preparation region-predicate RUN_SERIAL TIMEOUT 900)
  target_sources(cugeo_geometry_cuda_preparation_point_region_coverage PRIVATE
    $<TARGET_OBJECTS:cugeo_geometry_cuda_point_region_order_objects>)
  cugeo_geometry_cuda_add_test(NAME preparation_point_region_carrier_claim_ahead
    TARGET cugeo_geometry_cuda_preparation_point_region_coverage ARGS --carrier-claim-ahead
    LABELS gpu preparation region-predicate RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME preparation_point_region_carrier_claim_ahead
    TARGET cugeo_geometry_cuda_preparation_point_region_coverage ARGS --carrier-claim-ahead
    SANITIZERS memcheck initcheck racecheck synccheck LEAK_CHECK
    LABELS gpu preparation region-predicate RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_preparation_query_target(nonfinite_points tests/preparation/nonfinite_points.cu
    NAME preparation_nonfinite_points
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/nonfinite-points/nonfinite_points_postgis.tsv"
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/point-region-exact/divergences.tsv"
    LABELS gpu preparation region-predicate RUN_SERIAL TIMEOUT 180)
  target_sources(cugeo_geometry_cuda_preparation_nonfinite_points PRIVATE
    $<TARGET_OBJECTS:cugeo_geometry_cuda_point_region_objects>)
  cugeo_geometry_cuda_add_test(NAME preparation_nonfinite_points SANITIZERS memcheck
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/nonfinite-points/nonfinite_points_postgis.tsv"
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/point-region-exact/divergences.tsv"
    LABELS gpu preparation region-predicate TIMEOUT 600)
  cugeo_geometry_cuda_preparation_query_target(selected_regions tests/preparation/selected_regions.cu
    NAME preparation_selected_regions LABELS gpu preparation region-predicate RUN_SERIAL TIMEOUT 180)
  target_sources(cugeo_geometry_cuda_preparation_selected_regions PRIVATE
    $<TARGET_OBJECTS:cugeo_geometry_cuda_selected_regions_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_fragment_query_objects>)
  target_compile_definitions(cugeo_geometry_cuda_preparation_selected_regions PRIVATE
    CUGEO_GEOMETRY_CUDA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_library(cugeo_geometry_cuda_preparation_sanitizer_budget SHARED tests/preparation/sanitizer_budget.cpp)
  target_include_directories(cugeo_geometry_cuda_preparation_sanitizer_budget PRIVATE include)
  target_compile_features(cugeo_geometry_cuda_preparation_sanitizer_budget PRIVATE cxx_std_17)
  target_link_libraries(cugeo_geometry_cuda_preparation_sanitizer_budget PRIVATE CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support)
  # Calls query.cu's internal-linkage launch and primitive helpers, and drives
  # metadata.cuh, which defines materialize with external linkage as query.cu's
  # objects do.
  cugeo_geometry_cuda_preparation_query_target(import tests/preparation/import_contracts.cu PRIVATE_QUERY_BUILD
    NAME preparation_import_contracts LABELS gpu preparation RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME preparation_import_contracts TARGET cugeo_geometry_cuda_preparation_import
    SANITIZERS initcheck LABELS gpu preparation TIMEOUT 600)
  add_library(cugeo_geometry_cuda_preparation_faults SHARED tests/preparation/import_faults.cpp)
  cugeo_geometry_cuda_fault_injector(cugeo_geometry_cuda_preparation_faults)
  target_include_directories(cugeo_geometry_cuda_preparation_faults PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_features(cugeo_geometry_cuda_preparation_faults PRIVATE cxx_std_17)
  target_link_libraries(cugeo_geometry_cuda_preparation_faults PRIVATE CUDA::cudart ${CMAKE_DL_LIBS} Threads::Threads cugeo::geometry_cuda_test_support)
  cugeo_geometry_cuda_preparation_query_target(ownership tests/preparation/ownership.cu
    LINK ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support NAME preparation_ownership
    LABELS gpu preparation ownership RUN_SERIAL TIMEOUT 180 ENVIRONMENT "${_preparation_faults}")
  cugeo_geometry_cuda_preparation_query_target(cub_counters tests/preparation/cub_counters.cu
    LINK ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support NAME preparation_cub_counters
    LABELS gpu preparation RUN_SERIAL TIMEOUT 180 ENVIRONMENT "${_preparation_faults}")
  cugeo_geometry_cuda_add_test(NAME preparation_cub_counters SANITIZERS memcheck
    LABELS gpu preparation TIMEOUT 600 ENVIRONMENT "${_preparation_faults}")
  cugeo_geometry_cuda_preparation_query_target(box_facts tests/preparation/box_facts.cu LINK ${CMAKE_DL_LIBS}
    NAME preparation_box_facts LABELS gpu preparation RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME preparation_box_facts SANITIZERS memcheck initcheck
    LABELS gpu preparation TIMEOUT 600)
  # The restoration experiment binds its artifacts to the preparation sources
  # this build compiles; changing, adding or removing one reconfigures.
  file(GLOB _restoration_layout_sources CONFIGURE_DEPENDS src/runtime/query.cu src/runtime/query_internal.h src/runtime/query_kernels.cuh src/preparation/* src/geometry/*)
  list(SORT _restoration_layout_sources)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_restoration_layout_sources})
  set(_restoration_layout "")
  foreach(_file IN LISTS _restoration_layout_sources)
    file(SHA256 "${_file}" _digest)
    string(APPEND _restoration_layout "${_digest}")
  endforeach()
  string(SHA256 _restoration_layout "${_restoration_layout}")
  cugeo_geometry_cuda_preparation_query_target(restoration benchmarks/prepared-restoration/probe.cu NO_TEST)
  target_sources(cugeo_geometry_cuda_preparation_restoration PRIVATE $<TARGET_OBJECTS:cugeo_geometry_cuda_wkb_decode_objects>)
  target_compile_definitions(cugeo_geometry_cuda_preparation_restoration PRIVATE CUGEO_GEOMETRY_CUDA_RESTORATION_LAYOUT="${_restoration_layout}")
  cugeo_geometry_cuda_add_test(NAME preparation_restoration_smoke TARGET cugeo_geometry_cuda_preparation_restoration
    ARGS smoke ${CMAKE_CURRENT_BINARY_DIR}/preparation-restoration/smoke
    LABELS gpu preparation RUN_SERIAL TIMEOUT 300)
  foreach(_tool memcheck initcheck synccheck)
    cugeo_geometry_cuda_add_test(NAME preparation_restoration_smoke TARGET cugeo_geometry_cuda_preparation_restoration
      SANITIZERS ${_tool} ARGS smoke ${CMAKE_CURRENT_BINARY_DIR}/preparation-restoration/smoke-${_tool}
      LABELS gpu preparation tier:nightly TIMEOUT 1800)
  endforeach()
  set(CUGEO_GEOMETRY_CUDA_RESTORATION_BENCH_REGIONS 1000000 CACHE STRING
    "Regions of the on-demand prepared-index restoration benchmark fixture")
  cugeo_geometry_cuda_add_test(NAME preparation_restoration_benchmark TARGET cugeo_geometry_cuda_preparation_restoration
    ARGS benchmark ${CMAKE_CURRENT_BINARY_DIR}/preparation-restoration/benchmark
         ${CUGEO_GEOMETRY_CUDA_RESTORATION_BENCH_REGIONS} 200000 5 4 cold,warm
    LABELS gpu preparation tier:on-demand RUN_SERIAL TIMEOUT 3600)
  # Host FMA contraction would change the generated workloads' last bits.
  cugeo_geometry_cuda_preparation_query_target(leaf_order benchmarks/leaf-order/leaf_order.cu NO_TEST
    OPTIONS $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
  cugeo_geometry_cuda_add_test(NAME preparation_leaf_order_smoke TARGET cugeo_geometry_cuda_preparation_leaf_order
    ARGS --smoke LABELS gpu preparation tier:nightly RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME preparation_leaf_order_benchmark TARGET cugeo_geometry_cuda_preparation_leaf_order
    ARGS --runs 3 --prepare-runs 5 LABELS gpu preparation tier:on-demand RUN_SERIAL TIMEOUT 3600)
  # Instrumented copies count evaluator work; every verdict must equal shipped production refinement.
  include(benchmarks/coverage-study/instrument.cmake)
  include(benchmarks/coverage-study/relate_instrument.cmake)
  cugeo_geometry_cuda_preparation_query_target(coverage_study benchmarks/coverage-study/probe.cu NO_TEST
    OPTIONS $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
  target_sources(cugeo_geometry_cuda_preparation_coverage_study PRIVATE
    benchmarks/coverage-study/relate_observed.cu
    $<TARGET_OBJECTS:cugeo_geometry_cuda_wkb_decode_objects>
    $<TARGET_OBJECTS:cugeo_geometry_cuda_region_pair_cursor_objects>)
  target_include_directories(cugeo_geometry_cuda_preparation_coverage_study PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" src/geometry src/device "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study")
  set(_coverage_fixture "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study/fixtures")
  cugeo_geometry_cuda_add_test(NAME preparation_coverage_study TARGET cugeo_geometry_cuda_preparation_coverage_study
    ARGS "${_coverage_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/coverage-smoke.tsv" lt 3 "${_coverage_fixture}/oracle.tsv" --require-paths
    LABELS gpu preparation RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME preparation_coverage_study TARGET cugeo_geometry_cuda_preparation_coverage_study
    ARGS "${_coverage_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/coverage-smoke-sanitizer.tsv" lt 3 "${_coverage_fixture}/oracle.tsv" --require-paths
    SANITIZERS memcheck initcheck LEAK_CHECK LABELS gpu preparation TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME preparation_coverage_study_warp TARGET cugeo_geometry_cuda_preparation_coverage_study
    ARGS "${_coverage_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/coverage-smoke-warp.tsv" lt 3 "${_coverage_fixture}/oracle.tsv" --require-paths
    SANITIZERS racecheck synccheck LABELS gpu preparation tier:nightly TIMEOUT 180)
  set(_replay_fixture "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study/replay-fixture")
  cugeo_geometry_cuda_add_test(NAME preparation_pair_replay TARGET cugeo_geometry_cuda_preparation_coverage_study
    ARGS "${_replay_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/pair-replay.tsv" replay 3 "${_replay_fixture}/pairs.tsv" "${_replay_fixture}/oracle.tsv"
    LABELS gpu preparation RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME preparation_pair_replay TARGET cugeo_geometry_cuda_preparation_coverage_study
    ARGS "${_replay_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/pair-replay-sanitizer.tsv" replay 3 "${_replay_fixture}/oracle.tsv"
    SANITIZERS memcheck initcheck LEAK_CHECK LABELS gpu preparation TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME preparation_pair_replay_warp TARGET cugeo_geometry_cuda_preparation_coverage_study
    ARGS "${_replay_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/pair-replay-warp.tsv" replay 3 "${_replay_fixture}/oracle.tsv"
    SANITIZERS racecheck synccheck LABELS gpu preparation tier:nightly TIMEOUT 180)
  find_program(CUGEO_GEOMETRY_CUDA_TEST_UV uv REQUIRED)
  find_program(CUGEO_GEOMETRY_CUDA_TEST_PYTHON NAMES python3 REQUIRED)
  cugeo_geometry_cuda_add_test(NAME preparation_pair_replay_protocol
    COMMAND "${CUGEO_GEOMETRY_CUDA_TEST_UV}" run --no-project --no-config
      --python "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study/replay_checks.py"
      "$<TARGET_FILE:cugeo_geometry_cuda_preparation_coverage_study>" "${_replay_fixture}"
    LABELS gpu preparation RUN_SERIAL TIMEOUT 60)
  set(_point_fixture "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study/point-fixture")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_point_fixture}/manifest.json")
  file(READ "${_point_fixture}/manifest.json" _point_manifest)
  string(JSON _point_rows GET "${_point_manifest}" point_rows)
  cugeo_geometry_cuda_add_test(NAME preparation_point_replay_protocol
    COMMAND "${CUGEO_GEOMETRY_CUDA_TEST_UV}" run --no-project --no-config
      --python "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study/point_checks.py"
      "$<TARGET_FILE:cugeo_geometry_cuda_preparation_coverage_study>" "${_point_fixture}"
    LABELS gpu preparation RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME preparation_point_replay TARGET cugeo_geometry_cuda_preparation_coverage_study
    ARGS "${_point_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/point-replay-sanitizer.tsv" point-replay 65536 "${_point_fixture}/oracle.tsv" "${_point_rows}"
    SANITIZERS memcheck initcheck LEAK_CHECK LABELS gpu preparation TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME preparation_point_replay_warp TARGET cugeo_geometry_cuda_preparation_coverage_study
    ARGS "${_point_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/point-replay-warp.tsv" point-replay 65536 "${_point_fixture}/oracle.tsv" "${_point_rows}"
    SANITIZERS racecheck synccheck LABELS gpu preparation tier:nightly TIMEOUT 180)
  set(_relate_fixture "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study/relate-fixture")
  cugeo_geometry_cuda_add_test(NAME preparation_relate_replay_protocol
    COMMAND "${CUGEO_GEOMETRY_CUDA_TEST_UV}" run --no-project --no-config
      --python "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study/relate_checks.py"
      "$<TARGET_FILE:cugeo_geometry_cuda_preparation_coverage_study>" "${_relate_fixture}"
    LABELS gpu preparation RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME preparation_relate_replay_concurrency
    COMMAND "${CUGEO_GEOMETRY_CUDA_TEST_UV}" run --no-project --no-config
      --python "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study/relate_concurrency.py"
      "$<TARGET_FILE:cugeo_geometry_cuda_preparation_coverage_study>" "${_relate_fixture}"
    LABELS gpu preparation tier:on-demand RUN_SERIAL TIMEOUT 240)
  cugeo_geometry_cuda_add_test(NAME preparation_relate_observer_namespace
    COMMAND "${CUGEO_GEOMETRY_CUDA_TEST_UV}" run --no-project --no-config
      --python "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CUGEO_GEOMETRY_CUDA_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/coverage-study/relate_namespace.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
    LABELS gpu preparation tier:on-demand RUN_SERIAL TIMEOUT 30)
  foreach(_predicate contains touches)
    cugeo_geometry_cuda_add_test(NAME preparation_relate_${_predicate} TARGET cugeo_geometry_cuda_preparation_coverage_study
      ARGS --relate-predicate ${_predicate} "${_relate_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/relate-${_predicate}.tsv"
        relate-replay 65536 "${_relate_fixture}/pairs.tsv" "${_relate_fixture}/intersects.tsv" "${_relate_fixture}/${_predicate}.tsv"
      LABELS gpu preparation RUN_SERIAL TIMEOUT 60)
    cugeo_geometry_cuda_add_test(NAME preparation_relate_${_predicate} TARGET cugeo_geometry_cuda_preparation_coverage_study
      ARGS --relate-predicate ${_predicate} "${_relate_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/relate-${_predicate}-sanitizer.tsv"
        relate-replay 65536 "${_relate_fixture}/pairs.tsv" "${_relate_fixture}/intersects.tsv" "${_relate_fixture}/${_predicate}.tsv"
      SANITIZERS memcheck initcheck racecheck LEAK_CHECK LABELS gpu preparation TIMEOUT 60)
    cugeo_geometry_cuda_add_test(NAME preparation_relate_${_predicate}_warp TARGET cugeo_geometry_cuda_preparation_coverage_study
      ARGS --relate-predicate ${_predicate} "${_relate_fixture}/rows.tsv" "${CMAKE_CURRENT_BINARY_DIR}/relate-${_predicate}-warp.tsv"
        relate-replay 65536 "${_relate_fixture}/pairs.tsv" "${_relate_fixture}/intersects.tsv" "${_relate_fixture}/${_predicate}.tsv"
      SANITIZERS synccheck LABELS gpu preparation tier:nightly TIMEOUT 180)
  endforeach()
endif()
