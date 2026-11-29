# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_proximity_provider_objects src/providers/proximity.cpp src/providers/proximity_cursor.cpp src/providers/proximity_metadata.cpp src/device/proximity_morton.cu src/providers/proximity_morton.cpp)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_proximity_objects src/device/proximity.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_proximity_metadata_objects src/fragments/proximity_metadata.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_pair_descriptor_objects src/fragments/radius.cpp src/fragments/pair_domain.cpp)
if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME proximity_index_metadata TARGET cugeo_geometry_cuda_proximity_metadata
    SOURCES tests/proximity/index_metadata.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_proximity_metadata_objects>
    LANGUAGE CUDA INCLUDES include LINK CUDA::cudart CUDA::cuda_driver LABELS gpu proximity RUN_SERIAL TIMEOUT 60)
  set(_numerical_arguments)
  foreach(_corpus IN ITEMS moderate adversarial sentinel)
    set(_corpus_record "${CMAKE_CURRENT_SOURCE_DIR}/tests/proximity/postgis-${_corpus}.json")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_corpus_record}")
    file(READ "${_corpus_record}" _corpus_json)
    string(JSON _corpus_observations GET "${_corpus_json}" observations)
    list(APPEND _numerical_arguments "${CMAKE_CURRENT_SOURCE_DIR}/tests/proximity/postgis-${_corpus}.bin"
      "${_corpus_observations}")
  endforeach()
  cugeo_geometry_cuda_add_test(NAME proximity_numerical_oracle TARGET cugeo_geometry_cuda_proximity_numerical
    SOURCES tests/proximity/numerical.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_proximity_objects>
    LANGUAGE CUDA INCLUDES include src LINK CUDA::cudart CUDA::cuda_driver
    ARGS ${_numerical_arguments} LABELS gpu proximity RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME proximity_sdk_oracle TARGET cugeo_geometry_cuda_proximity_corpus
    SOURCES tests/proximity/sdk_corpus.cpp LANGUAGE CXX LINK cugeo::geometry_cuda
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/proximity/postgis-moderate.bin"
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/proximity/postgis-adversarial.bin"
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/proximity/postgis-sentinel.bin"
    LABELS gpu proximity RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME proximity_host_descriptors TARGET cugeo_geometry_cuda_proximity_descriptors
    SOURCES tests/proximity/descriptors.cpp $<TARGET_OBJECTS:cugeo_geometry_cuda_pair_descriptor_objects>
    LANGUAGE CXX INCLUDES include LABELS host proximity)
  cugeo_geometry_cuda_add_test(NAME proximity_sdk_contracts TARGET cugeo_geometry_cuda_proximity_sdk
    SOURCES tests/proximity/sdk.cpp LANGUAGE CXX INCLUDES src LINK cugeo::geometry_cuda
    LABELS gpu proximity RUN_SERIAL TIMEOUT 120)
  foreach(_tool IN ITEMS memcheck racecheck synccheck)
    cugeo_geometry_cuda_add_test(NAME proximity_explicit_pairs_${_tool}
      COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool ${_tool} --error-exitcode 1
              $<TARGET_FILE:cugeo_geometry_cuda_proximity_sdk> --explicit
      LABELS gpu proximity sanitizer RUN_SERIAL TIMEOUT 180)
    if(NOT _tool STREQUAL "memcheck")
      set_property(TEST proximity_explicit_pairs_${_tool} APPEND PROPERTY LABELS "tier:nightly")
    endif()
  endforeach()
  cugeo_geometry_cuda_add_test(NAME proximity_flags_allocation_faults TARGET cugeo_geometry_cuda_proximity_flags_faults
    SOURCES tests/proximity/flags_allocation_faults.cpp LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cudart
    LABELS gpu proximity allocation RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME proximity_traversal_policy
    SOURCES tests/proximity/traversal_policy.cu tests/proximity/traversal_policy_underflow.cu
            tests/proximity/traversal_policy_membership.cu tests/proximity/traversal_policy_membership_overflow.cu
            tests/proximity/traversal_policy_decisions.cu
    LANGUAGE CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src" SDK_OPTIONS
    LINK CUDA::cudart LABELS gpu proximity nearest RUN_SERIAL TIMEOUT 60)
endif()

if(BUILD_TESTING)
  target_link_libraries(cugeo_geometry_cuda_proximity_numerical PRIVATE cugeo_geometry_cuda_fixture_identity)
  target_link_libraries(cugeo_geometry_cuda_proximity_corpus PRIVATE cugeo_geometry_cuda_fixture_identity)
endif()

if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME proximity_empty_numerical TARGET cugeo_geometry_cuda_proximity_numerical
    LAUNCHER "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=fixture declares no comparison rows"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" --
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/fixture-identity/empty-proximity.bin" 1
    LABELS gpu proximity RUN_SERIAL TIMEOUT 60)
  set_property(TEST proximity_empty_numerical PROPERTY FIXTURES_REQUIRED fixture_empty_proximity)
  cugeo_geometry_cuda_add_test(NAME proximity_empty_corpus TARGET cugeo_geometry_cuda_proximity_corpus
    LAUNCHER "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=fixture declares no comparison rows"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" --
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/fixture-identity/empty-proximity.bin"
    LABELS gpu proximity RUN_SERIAL TIMEOUT 60)
  set_property(TEST proximity_empty_corpus PROPERTY FIXTURES_REQUIRED fixture_empty_proximity)
endif()
