# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_fragment_query_objects src/fragments/query.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_fragment_cursor_objects src/providers/fragments.cpp src/providers/cursor.cpp)
if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME fragment_checked_metrics TARGET cugeo_geometry_cuda_fragment_metrics
    SOURCES tests/fragments/metrics.cu LANGUAGE CUDA INCLUDES include LINK CUDA::cudart
    LABELS gpu fragments TIMEOUT 60 RUN_SERIAL)
  cugeo_geometry_cuda_add_test(NAME fragment_topology_index TARGET cugeo_geometry_cuda_topology_index
    SOURCES tests/fragments/topology_index.cu LANGUAGE CUDA INCLUDES include src SDK_OPTIONS LINK CUDA::cudart
    LABELS gpu fragments TIMEOUT 60 RUN_SERIAL)
  cugeo_geometry_cuda_add_test(NAME fragment_y_bin_topology TARGET cugeo_geometry_cuda_y_bin_topology
    SOURCES tests/fragments/y_bin_topology.cu LANGUAGE CUDA INCLUDES include src SDK_OPTIONS LINK CUDA::cudart
    LABELS gpu fragments TIMEOUT 60 RUN_SERIAL)
  cugeo_geometry_cuda_add_test(NAME geometry_edge_step_keys TARGET cugeo_geometry_cuda_edge_step_keys
    SOURCES tests/geometry/edge_step_keys.cu LANGUAGE CUDA INCLUDES include src SDK_OPTIONS LINK CUDA::cudart
    LABELS gpu geometry TIMEOUT 60 RUN_SERIAL)
  cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_fragment_timing SOURCES tests/fragments/timing.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda NO_TEST)
  cugeo_geometry_cuda_add_test(NAME fragment_row_id_corpus TARGET cugeo_geometry_cuda_row_corpus
    SOURCES tests/fragments/row_corpus.cpp LANGUAGE CXX LINK cugeo::geometry_cuda
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fragments/postgis-rows.bin"
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/point-region-exact/divergences.tsv"
    LABELS gpu fragments TIMEOUT 180 RUN_SERIAL)
  cugeo_geometry_cuda_add_test(NAME fragment_selections_cursor TARGET cugeo_geometry_cuda_fragment_consumers
    SOURCES tests/fragments/consumers.cpp LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver
    LABELS gpu fragments TIMEOUT 120 RUN_SERIAL)
  # One entry per matrix, run side by side (each owns its own context).
  cugeo_geometry_cuda_add_test(NAME fragment_pair_lanes TARGET cugeo_geometry_cuda_pair_lanes
    SOURCES tests/fragments/pair_lanes.cpp LANGUAGE CXX INCLUDES src LINK cugeo::geometry_cuda
    CASES tight_small_pages tight_large_pages tile1 work1 wide LABELS gpu fragments TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME fragment_kernel_residency TARGET cugeo_geometry_cuda_kernel_residency
    SOURCES tests/fragments/kernel_residency.cu LANGUAGE CUDA INCLUDES src LINK CUDA::cudart Threads::Threads
    LABELS gpu fragments TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME fragment_point_region_reduction_lanes TARGET cugeo_geometry_cuda_point_region_reduction_lanes
    SOURCES tests/fragments/point_region_reduction_lanes.cpp
            $<TARGET_OBJECTS:cugeo_geometry_cuda_point_region_reduction_objects>
    LANGUAGE CXX INCLUDES include src LINK CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET} LABELS gpu fragments TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME fragment_pair_lane_policy TARGET cugeo_geometry_cuda_pair_lane_policy
    SOURCES tests/fragments/pair_lane_policy.cpp LANGUAGE CXX INCLUDES src LABELS fragments TIMEOUT 30)
  cugeo_geometry_cuda_add_test(NAME fragment_pair_domains TARGET cugeo_geometry_cuda_pair_domains
    SOURCES tests/fragments/pairing.cpp LANGUAGE CXX LINK cugeo::geometry_cuda
    LABELS gpu fragments TIMEOUT 60 RUN_SERIAL)
  cugeo_geometry_cuda_add_test(NAME fragment_prepared_counts TARGET cugeo_geometry_cuda_prepared_fragments
    SOURCES tests/fragments/prepared.cpp LANGUAGE CXX LINK cugeo::geometry_cuda
    LABELS gpu fragments TIMEOUT 60 RUN_SERIAL)
  foreach(_mode IN ITEMS aligned indexed device)
    cugeo_geometry_cuda_add_test(NAME fragment_${_mode}_corpus TARGET cugeo_geometry_cuda_classification_corpus
      ARGS --${_mode} ${_classification_corpus} LABELS gpu fragments TIMEOUT 180 RUN_SERIAL)
  endforeach()
  cugeo_geometry_cuda_add_test(NAME fragment_pair_domains_device TARGET cugeo_geometry_cuda_pair_domains_device
    SOURCES tests/fragments/pairing_device.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda cugeo::geometry_cuda_test_support CUDA::cudart Threads::Threads
    LABELS gpu fragments TIMEOUT 120 RUN_SERIAL)
  # Tier: memcheck every merge; the range pass and the classifier use no
  # shared memory or warp operations, so racecheck and synccheck go nightly.
  cugeo_geometry_cuda_add_test(NAME fragment_pair_domains_device TARGET cugeo_geometry_cuda_pair_domains_device
    SANITIZERS memcheck LABELS gpu fragments TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME fragment_pair_domains_device TARGET cugeo_geometry_cuda_pair_domains_device
    SANITIZERS racecheck synccheck LABELS gpu fragments tier:nightly TIMEOUT 900)
endif()

if(BUILD_TESTING)
  target_link_libraries(cugeo_geometry_cuda_row_corpus PRIVATE cugeo_geometry_cuda_fixture_identity)
endif()

if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME fragment_empty_corpus TARGET cugeo_geometry_cuda_row_corpus
    LAUNCHER "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=row fixture declares no comparison datasets"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" --
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/fixture-identity/empty-rows.bin"
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/point-region-exact/divergences.tsv"
    LABELS gpu fragments RUN_SERIAL TIMEOUT 60)
  set_property(TEST fragment_empty_corpus PROPERTY FIXTURES_REQUIRED fixture_empty_rows)
endif()
