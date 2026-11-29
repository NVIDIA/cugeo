# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_point_region_objects src/device/point_region.cu)
if(BUILD_TESTING)
  set(_classification_corpus
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/classification/postgis-pairs.bin"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/classification/postgis-adversarial.bin"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/classification/postgis-bounds.bin"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/classification/postgis-multipart.bin"
    --divergences "${CMAKE_CURRENT_SOURCE_DIR}/tests/preparation/fixtures/point-region-exact/divergences.tsv")
  cugeo_geometry_cuda_add_test(NAME classification_postgis_corpus TARGET cugeo_geometry_cuda_classification_corpus
    SOURCES tests/classification/corpus.cpp LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cudart
    ARGS ${_classification_corpus} LABELS gpu classification RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME classification_giant_skew TARGET cugeo_geometry_cuda_classification_corpus
    ARGS --giant-skew LABELS gpu classification RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME classification_corpus_requires_file TARGET cugeo_geometry_cuda_classification_corpus
    LAUNCHER "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=corpus mode needs at least one corpus file"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" --
    ARGS --aligned LABELS gpu classification RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME classification_contracts SOURCES tests/classification/contracts.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda LABELS gpu classification RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_classification_timing SOURCES tests/classification/timing.cpp
    LANGUAGE CXX LINK cugeo::geometry_cuda NO_TEST)
endif()

if(BUILD_TESTING)
  target_link_libraries(cugeo_geometry_cuda_classification_corpus PRIVATE cugeo_geometry_cuda_fixture_identity)
endif()

if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME classification_empty_corpus TARGET cugeo_geometry_cuda_classification_corpus
    LAUNCHER "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=empty corpus declares zero rows"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" --
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/fixture-identity/empty-classification.bin"
    LABELS gpu classification RUN_SERIAL TIMEOUT 60)
  set_property(TEST classification_empty_corpus PROPERTY FIXTURES_REQUIRED fixture_empty_classification)
endif()
