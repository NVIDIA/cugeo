# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ctest registration of the tests over the built library: the record core
# units, the test support module and the tests that load it, the live tests
# through the Rust public DSO, the export and nanoarrow binding checks, and
# the installed-client and configure checks.
include_guard(GLOBAL)

set(_abi_boundary_definitions)
set(_abi_boundary_links cugeo_geometry_cudf)
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  set(_abi_boundary_definitions DEFINITIONS CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API=1)
  list(APPEND _abi_boundary_links CUDA::cudart)
endif()
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_abi_boundary_test tests/abi_boundary_test.cpp
  LINK ${_abi_boundary_links} ${_abi_boundary_definitions})
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_external_owner_test tests/external_owner_test.cpp
  LINK cugeo_geometry_cudf)
foreach(_test IN ITEMS program_core program_digest program_validation program_binding_schema
                       program_execution_schema table_core table_validation failure_injection
                       lifetime)
  cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_${_test}_test tests/${_test}_test.cpp
    INCLUDES include src tests GENERATED_INCLUDES private LINK cugeo_geometry_cudf_record_core)
endforeach()
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_field_index_scaling_test tests/field_index_scaling_test.cpp
  INCLUDES include src tests GENERATED_INCLUDES private LINK cugeo_geometry_cudf_record_core
  TIMEOUT 15)

add_library(cugeo_geometry_cudf_test_support MODULE src/test_support.cpp
            $<TARGET_OBJECTS:cugeo_geometry_cudf_record_core>
            $<TARGET_OBJECTS:cugeo_geometry_cudf_api_common>
            $<TARGET_OBJECTS:cugeo_geometry_cudf_runtime>)
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  target_sources(cugeo_geometry_cudf_test_support PRIVATE
    src/test_support_host_copy_failures.cpp
    src/test_support_result_failures.cpp)
  target_compile_definitions(cugeo_geometry_cudf_test_support PRIVATE
    CUGEO_GEOMETRY_CUDF_NATIVE_TEST_SUPPORT=1)
  target_link_libraries(cugeo_geometry_cudf_test_support PRIVATE
    cudf::cudf rmm::rmm cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS}
    ${CUGEO_GEOMETRY_CUDF_RUNTIME_OBJECT_LINK})
  _cugeo_geometry_cudf_native_test_link_closure(cugeo_geometry_cudf_test_support)
  # The support module carries its own copy of the runtime kernels; it gets
  # the same shared-runtime, never-unmapped residency as libcugeo_geometry_cudf.
  set_target_properties(cugeo_geometry_cudf_test_support PROPERTIES
    CUDA_ARCHITECTURES "${CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Shared)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(cugeo_geometry_cudf_test_support PRIVATE "LINKER:-z,nodelete")
  endif()
endif()
target_include_directories(cugeo_geometry_cudf_test_support PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests" "${CMAKE_CURRENT_BINARY_DIR}/private")
set_target_properties(cugeo_geometry_cudf_test_support PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  PREFIX "" OUTPUT_NAME "cugeo_geometry_cudf_test_support")
target_compile_options(cugeo_geometry_cudf_test_support PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
if(UNIX AND NOT APPLE)
  target_link_options(cugeo_geometry_cudf_test_support PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/test-exports.map")
  set_property(TARGET cugeo_geometry_cudf_test_support APPEND PROPERTY LINK_DEPENDS
               "${CMAKE_CURRENT_SOURCE_DIR}/cmake/test-exports.map")
endif()
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  # The router coverage image: libcugeo_geometry_cudf's objects, linked as it is,
  # and a counter of its router's allocations
  # (tests/support/router_coverage_image.cpp).
  add_library(cugeo_geometry_cudf_router_coverage MODULE
    tests/support/router_coverage_image.cpp
    $<TARGET_OBJECTS:cugeo_geometry_cudf_record_core>
    $<TARGET_OBJECTS:cugeo_geometry_cudf_api_common>
    $<TARGET_OBJECTS:cugeo_geometry_cudf_runtime>)
  target_include_directories(cugeo_geometry_cudf_router_coverage PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
  target_link_libraries(cugeo_geometry_cudf_router_coverage PRIVATE
    cudf::cudf rmm::rmm cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS}
    ${CUGEO_GEOMETRY_CUDF_RUNTIME_OBJECT_LINK})
  _cugeo_geometry_cudf_native_test_link_closure(cugeo_geometry_cudf_router_coverage)
  set_target_properties(cugeo_geometry_cudf_router_coverage PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
    CUDA_ARCHITECTURES "${CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Shared
    PREFIX "" OUTPUT_NAME "cugeo_geometry_cudf_router_coverage")
  target_compile_options(cugeo_geometry_cudf_router_coverage PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(cugeo_geometry_cudf_router_coverage PRIVATE "LINKER:-z,nodelete"
      "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map")
    set_property(TARGET cugeo_geometry_cudf_router_coverage APPEND PROPERTY LINK_DEPENDS
                 "${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map")
  endif()
  # The Rust and SQL query tier on that image, each graded against its own
  # oracle: the checked-in SpatialBench files in one entry; streamed and
  # resident inputs and the CSV, Shapefile and FlatGeobuf readers in another.
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_router_coverage_sql_spatialbench
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_router_coverage_sql_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --library "$<TARGET_FILE:cugeo_geometry_cudf_router_coverage>"
      spatialbench::spatialbench_q1_local_file_live::checked_in_q1_files_execute_exactly_through_geometry_query
      spatialbench::spatialbench_q3_local_file_live::checked_in_q3_files_execute_exactly_through_geometry_query
      spatialbench::spatialbench_q5_local_file_live::checked_in_q5_files_execute_exactly_through_geometry_query
      spatialbench::spatialbench_q6_local_file_live::checked_in_q6_files_execute_exactly_through_geometry_query
      spatialbench::spatialbench_q7_local_file_live::checked_in_q7_files_execute_exactly_through_geometry_query
      spatialbench::spatialbench_q9_local_file_live::checked_in_q9_files_execute_exactly_through_geometry_query
      spatialbench::spatialbench_q10_local_file_live::checked_in_q10_files_execute_exactly_through_geometry_query
      spatialbench::spatialbench_q12_local_file_live::checked_in_q12_files_execute_exactly_through_geometry_query
    LABELS gpu TIMEOUT 900 RUN_SERIAL)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_router_coverage_sql_live
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_router_coverage_sql_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --library "$<TARGET_FILE:cugeo_geometry_cudf_router_coverage>"
      live::streamed_resident_side_live::a_stream_beside_a_resident_row_side_matches_postgis
      live::prepared_geometry_streamed_live::a_prepared_column_beside_another_geometry_column_streams_on_every_query
      live::lateral_knn_live::lateral_nearest_neighbors_match_postgis
      live::materialized_joins_live::joins_over_resident_pairs_match_postgis
      live::window_functions_live::window_functions_match_postgresql
      live::csv_query_live::csv_points_join_wkt_and_hex_wkb_zones
      live::shapefile_query_live::shapefile_text_equality_filters_after_a_complete_read
      live::flatgeobuf_query_live::flatgeobuf_box_query_matches_with_and_without_an_index
    LABELS gpu TIMEOUT 900 RUN_SERIAL)
  # Nightly: about 500 s in the debug test profile, where the streamed top-k
  # shapes make 2 million routed allocations.
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_router_coverage_sql_streamed_top_k
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_router_coverage_sql_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --library "$<TARGET_FILE:cugeo_geometry_cudf_router_coverage>"
      live::streamed_top_k_live::streamed_top_k_shapes_match_complete_inputs
    LABELS gpu tier:nightly TIMEOUT 1800 RUN_SERIAL)

  cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_current_resource_observer_test
    tests/current_resource_observer_test.cpp INCLUDES include tests
    LINK CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS}
    DEFINITIONS CUGEO_GEOMETRY_CUDF_NATIVE_TEST_SUPPORT=1
      PRODUCTION_LIBRARY_PATH="$<TARGET_FILE:cugeo_geometry_cudf>"
      TEST_SUPPORT_LIBRARY_PATH="$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
    BUILD_DEPENDS cugeo_geometry_cudf cugeo_geometry_cudf_test_support
    LABELS gpu phase4 TIMEOUT 60)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Not linked to CUDA: it must observe only the runtime the images select.
    cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_dso_residency_test tests/dso_residency_test.cpp
      LINK ${CMAKE_DL_LIBS} BUILD_DEPENDS cugeo_geometry_cudf cugeo_geometry_cudf_test_support
      ARGS "$<TARGET_FILE:cugeo_geometry_cudf>" "$<TARGET_FILE:cugeo_geometry_cudf_test_support>" LABELS phase4
      TIMEOUT 60)
  endif()

  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_rust_public_dso
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
    LABELS gpu TIMEOUT 300)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_flatgeobuf_public_dso_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --flatgeobuf-only
    LABELS gpu io TIMEOUT 300)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_direct_projection_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --live-execution-only
    LABELS gpu p3-g-live TIMEOUT 300 ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_geometry_is_null_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --geometry-is-null-live-only
    LABELS gpu phase5 TIMEOUT 300)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_equality_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --equality-live-only
    LABELS gpu phase5 TIMEOUT 300 RUN_SERIAL)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_boolean_logic_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --build-identity "${CMAKE_CURRENT_BINARY_DIR}/cugeo-geometry-cudf-build-identity.json"
      --candidate-manifest "${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}"
      --logic-receipt "${CMAKE_CURRENT_BINARY_DIR}/logic-public-sentinel-receipt.json"
      --public-library "$<TARGET_FILE:cugeo_geometry_cudf>"
      --expected-backend-digest "${CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_SHA256}"
      --logic-live-only
    LABELS gpu phase5 TIMEOUT 300 RUN_SERIAL)
  set(_cugeo_geometry_cudf_to_int64_candidate_manifest
      "${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}")
  set(_cugeo_geometry_cudf_to_int64_public_library "$<TARGET_FILE:cugeo_geometry_cudf>")
  set(_cugeo_geometry_cudf_to_int64_backend_digest
      "${CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_SHA256}")
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_to_int64_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --build-identity "${CMAKE_CURRENT_BINARY_DIR}/cugeo-geometry-cudf-build-identity.json"
      --candidate-manifest "${_cugeo_geometry_cudf_to_int64_candidate_manifest}"
      --to-int64-receipt "${CMAKE_CURRENT_BINARY_DIR}/to-int64-public-sentinel-receipt.json"
      --public-library "${_cugeo_geometry_cudf_to_int64_public_library}"
      --expected-backend-digest "${_cugeo_geometry_cudf_to_int64_backend_digest}"
      --to-int64-live-only
    LABELS gpu phase5 TIMEOUT 300 RUN_SERIAL)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_grouped_topology_matrix_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --topology-matrix-only
    LABELS gpu phase4 TIMEOUT 300 ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_grouped_result_state_matrix_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --grouped-result-state-matrix-only
    LABELS gpu phase4 TIMEOUT 300 ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_grouped_arrow_ownership_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --grouped-arrow-ownership-only
    LABELS gpu phase4 TIMEOUT 300 ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_grouped_arrow_early_context_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --grouped-arrow-early-context-only
    LABELS gpu phase4 TIMEOUT 300 ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_early_context_release_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_RELEASE_CONTEXT_BEFORE_CONSUMERS=1)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_early_all_callers_release_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_RELEASE_ALL_CALLERS_BEFORE_CONSUMERS=1)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_host_event_record_quarantine_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_HOST_EVENT_RECORD_QUARANTINE=1)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_host_event_synchronize_quarantine_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_HOST_EVENT_SYNCHRONIZE_QUARANTINE=1)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_host_temporary_free_quarantine_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_HOST_TEMPORARY_FREE_QUARANTINE=1)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_host_cleanup_event_record_quarantine_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_HOST_CLEANUP_EVENT_RECORD_QUARANTINE=1)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_host_cleanup_event_synchronize_quarantine_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_HOST_CLEANUP_EVENT_SYNCHRONIZE_QUARANTINE=1)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_host_cleanup_event_destroy_quarantine_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_HOST_CLEANUP_EVENT_DESTROY_QUARANTINE=1)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_host_reservation_release_quarantine_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_HOST_RESERVATION_RELEASE_QUARANTINE=1)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_host_context_pop_quarantine_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_HOST_CONTEXT_POP_QUARANTINE=1)
  set(_cugeo_geometry_cudf_result_failure_names
    construction_event_create_rollback
    construction_event_record_rollback
    construction_context_pop_quarantine
    retirement_context_entry_quarantine
    retirement_stream_synchronize_quarantine
    retirement_event_destroy_quarantine
    retirement_context_pop_quarantine)
  set(_cugeo_geometry_cudf_result_failure_stages 1 2 3 4 5 6 7)
  foreach(_failure_name _failure_stage IN ZIP_LISTS
      _cugeo_geometry_cudf_result_failure_names
      _cugeo_geometry_cudf_result_failure_stages)
    set(_test_name "cugeo_geometry_cudf_live_result_${_failure_name}_test")
    cugeo_geometry_cudf_add_test_command(${_test_name}
      COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
        --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
        --direct-projection-only
      LABELS gpu p3-g-live TIMEOUT 300
      ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
        CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAILURE_STAGE=${_failure_stage})
  endforeach()
  unset(_test_name)
  unset(_cugeo_geometry_cudf_result_failure_stages)
  unset(_cugeo_geometry_cudf_result_failure_names)
  cugeo_geometry_cudf_add_test_command(
    cugeo_geometry_cudf_live_arrow_retirement_schema_release_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIREMENT_FAILURE_STAGE=1)
  # Negative control: with no stage injected the seam reports its injection
  # unobserved, which the test requires.
  cugeo_geometry_cudf_add_test_command(
    cugeo_geometry_cudf_live_arrow_retirement_no_failure_negative_control_test
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
      --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
      --direct-projection-only
    LABELS gpu p3-g-live TIMEOUT 300
    ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
      CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIREMENT_FAILURE_STAGE=0)
  set(_cugeo_geometry_cudf_arrow_retirement_failure_names
    context_entry
    consumer_event_record
    consumer_stream_synchronize
    consumer_event_destroy
    device_root_release
    allocation_event_record
    allocation_stream_synchronize
    allocation_event_destroy
    reservation_release
    context_pop)
  set(_cugeo_geometry_cudf_arrow_retirement_failure_stages
    2 3 4 5 6 7 8 9 10 11)
  foreach(_failure_name _failure_stage IN ZIP_LISTS
      _cugeo_geometry_cudf_arrow_retirement_failure_names
      _cugeo_geometry_cudf_arrow_retirement_failure_stages)
    set(_test_name
      "cugeo_geometry_cudf_live_arrow_retirement_${_failure_name}_quarantine_test")
    cugeo_geometry_cudf_add_test_command(${_test_name}
      COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rust_public_dso_test.py"
        --root "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        --test-support "$<TARGET_FILE:cugeo_geometry_cudf_test_support>"
        --direct-projection-only
      LABELS gpu p3-g-live TIMEOUT 300
      ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES=67109128
        CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIREMENT_FAILURE_STAGE=${_failure_stage})
  endforeach()
  unset(_test_name)
  unset(_cugeo_geometry_cudf_arrow_retirement_failure_stages)
  unset(_cugeo_geometry_cudf_arrow_retirement_failure_names)
endif()
if(UNIX AND NOT APPLE AND CMAKE_NM)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_export_allowlist
    COMMAND "${CMAKE_COMMAND}"
      -DNM=${CMAKE_NM}
      -DLIBRARY=$<TARGET_FILE:cugeo_geometry_cudf>
      -DALLOWLIST=${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map
      -DAPI_HEADER=${CMAKE_CURRENT_SOURCE_DIR}/include/cugeo/geometry/cudf/api.h
      -DREQUIRE_SHARED_STATICS=$<NOT:$<BOOL:${CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY}>>
      -DVALIDATE_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/ValidateExportAllowlist.cmake
      -DCHECK_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckExportedSymbols.cmake
      -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/export-validation-cases
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckExportValidation.cmake)
  if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
    get_target_property(_nanoarrow_include cugeo_geometry_cudf_nanoarrow_ipc
                        CUGEO_GEOMETRY_CUDF_NANOARROW_HEADER_DIRS)
    list(GET _nanoarrow_include 0 _nanoarrow_include)
    foreach(_library IN ITEMS cugeo_geometry_cudf cugeo_geometry_cudf_test_support)
      cugeo_geometry_cudf_add_test_command(${_library}_nanoarrow_binding
        COMMAND "${CMAKE_COMMAND}"
          -DNM=${CMAKE_NM}
          -DLIBRARY=$<TARGET_FILE:${_library}>
          -DNANOARROW_INCLUDE=${_nanoarrow_include}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckNanoarrowBinding.cmake)
    endforeach()
    unset(_library)
    # Fixture libraries of tests/nanoarrow_binding_check_cases.cmake.
    set(_fixture_root "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/nanoarrow_binding")
    set(_fixture_targets "")
    foreach(_case IN ITEMS foreign_cudf foreign_underscore foreign_unprefixed
                           unlinked_vendored bound no_undefined no_vendored_copy)
      add_library(cugeo_geometry_cudf_nanoarrow_fixture_${_case} SHARED
        "${_fixture_root}/binding_fixture.c")
      list(APPEND _fixture_targets cugeo_geometry_cudf_nanoarrow_fixture_${_case})
    endforeach()
    target_compile_definitions(cugeo_geometry_cudf_nanoarrow_fixture_foreign_cudf PRIVATE
      FIXTURE_NEEDS=cudfArrowSchemaInit FIXTURE_DEFINES_VENDORED)
    target_compile_definitions(cugeo_geometry_cudf_nanoarrow_fixture_foreign_underscore PRIVATE
      FIXTURE_NEEDS=other_ArrowSchemaInit FIXTURE_DEFINES_VENDORED)
    target_compile_definitions(cugeo_geometry_cudf_nanoarrow_fixture_foreign_unprefixed PRIVATE
      FIXTURE_NEEDS=ArrowSchemaInit FIXTURE_DEFINES_VENDORED)
    target_compile_definitions(cugeo_geometry_cudf_nanoarrow_fixture_unlinked_vendored PRIVATE
      FIXTURE_NEEDS=CugeoGeometryCudfArrowSchemaInit FIXTURE_DEFINES_VENDORED)
    target_compile_definitions(cugeo_geometry_cudf_nanoarrow_fixture_bound PRIVATE
      FIXTURE_NEEDS=fixture_elsewhere FIXTURE_DEFINES_VENDORED)
    target_compile_definitions(cugeo_geometry_cudf_nanoarrow_fixture_no_undefined PRIVATE
      FIXTURE_DEFINES_VENDORED)
    # Without the C runtime's start files the library needs no symbol at all.
    target_link_options(cugeo_geometry_cudf_nanoarrow_fixture_no_undefined PRIVATE -nostdlib)
    target_compile_definitions(cugeo_geometry_cudf_nanoarrow_fixture_no_vendored_copy PRIVATE
      FIXTURE_NEEDS=fixture_elsewhere)
    add_library(cugeo_geometry_cudf_nanoarrow_fixture_mangled SHARED
      "${_fixture_root}/mangled_fixture.cpp")
    list(APPEND _fixture_targets cugeo_geometry_cudf_nanoarrow_fixture_mangled)
    set_target_properties(${_fixture_targets} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/nanoarrow-binding-fixtures"
      PREFIX "lib" SUFFIX ".so")
    cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_nanoarrow_binding_check_cases
      COMMAND "${CMAKE_COMMAND}"
        -DCHECK=${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckNanoarrowBinding.cmake
        -DNM=${CMAKE_NM}
        -DNANOARROW_INCLUDE=${_nanoarrow_include}
        -DFIXTURE_DIR=${CMAKE_CURRENT_BINARY_DIR}/nanoarrow-binding-fixtures
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/nanoarrow_binding_check_cases.cmake)
    unset(_case)
    unset(_fixture_root)
    unset(_fixture_targets)
    unset(_nanoarrow_include)
    cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_test_export_allowlist
      COMMAND "${CMAKE_COMMAND}"
        -DNM=${CMAKE_NM}
        -DLIBRARY=$<TARGET_FILE:cugeo_geometry_cudf_test_support>
        -DALLOWLIST=${CMAKE_CURRENT_SOURCE_DIR}/cmake/test-exports.map
        -DAPI_HEADER=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_support.h
        -DAPI_MACRO=CUGEO_GEOMETRY_CUDF_TEST_API
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckExportedSymbols.cmake)
  endif()
endif()
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_build_identity_differential
  COMMAND "${CMAKE_COMMAND}"
    -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/identity-differential
    -DGENERATOR=${CMAKE_GENERATOR}
    -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckIdentityDifference.cmake)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_forbidden_cudf_checkout
  COMMAND "${CMAKE_COMMAND}"
    -DFORBIDDEN_ROOT=${_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT}
    -DVERIFY_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyNativeDependencies.cmake
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckForbiddenPath.cmake)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_cccl_one_root
  COMMAND "${CMAKE_COMMAND}"
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cccl-one-root
    -DVERIFY_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyNativeDependencies.cmake
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckCcclRoots.cmake)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_stock_libcudf_published
  COMMAND "${CMAKE_COMMAND}"
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/stock-libcudf-published
    -DVERIFY_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyNativeDependencies.cmake
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckStockLibcudf.cmake)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_prebuilt_provenance
  COMMAND "${CMAKE_COMMAND}"
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/prebuilt-provenance
    -DVERIFY_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyNativeDependencies.cmake
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckPrebuiltProvenance.cmake)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_prebuilt_package_record
  COMMAND "${CMAKE_COMMAND}"
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/prebuilt-package-record
    -DVERIFY_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyNativeDependencies.cmake
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckPackageRecord.cmake)
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  # Reruns this build's configure over changed copies of a prebuilt package's
  # record; exits 77 on a source-built candidate and on a record with no
  # packages.
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_prebuilt_provenance_configure
    COMMAND "${Python3_EXECUTABLE}"
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_prebuilt_provenance_configure.py
      --cache ${CMAKE_BINARY_DIR}/CMakeCache.txt --source ${CMAKE_CURRENT_SOURCE_DIR}
      --work-dir ${CMAKE_CURRENT_BINARY_DIR}/prebuilt-provenance-configure
      --cmake ${CMAKE_COMMAND}
    TIMEOUT 900 SKIP_RETURN_CODE 77)
  # Reruns this build's configure over copies of its manifest with an
  # unknown patch ID and a mismatched patch digest; exits 77 when the
  # candidate records no applied patches.
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_applied_patches_configure
    COMMAND "${Python3_EXECUTABLE}"
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_applied_patches_configure.py
      --cache ${CMAKE_BINARY_DIR}/CMakeCache.txt --source ${CMAKE_CURRENT_SOURCE_DIR}
      --work-dir ${CMAKE_CURRENT_BINARY_DIR}/applied-patches-configure
      --cmake ${CMAKE_COMMAND}
    TIMEOUT 900 SKIP_RETURN_CODE 77)
endif()
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_dependency_identity_mutation
  COMMAND "${CMAKE_COMMAND}"
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/dependency-identity-mutation
    -DIDENTITY_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/IdentityInputs.cmake
    -DGENERATOR=${CMAKE_GENERATOR}
    -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckDependencyIdentityMutation.cmake)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_core_allocation_policy
  COMMAND "${CMAKE_COMMAND}"
    -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
    -DSOURCE_FILES_PIPE=${_cugeo_geometry_cudf_allocation_policy_sources_arg}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckCoreAllocationPolicy.cmake)

if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  add_library(cugeo_geometry_cudf_extraction_readbacks SHARED tests/support/extraction_readbacks.cpp)
  target_link_libraries(cugeo_geometry_cudf_extraction_readbacks PRIVATE
    cugeo::geometry_cuda_test_support "-Wl,--no-as-needed" cugeo::geometry_cuda CUDA::cudart)
  set_target_properties(cugeo_geometry_cudf_extraction_readbacks PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
  target_link_options(cugeo_geometry_cudf_extraction_readbacks PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/extraction-readbacks.map")
  set_property(TARGET cugeo_geometry_cudf_extraction_readbacks APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/extraction-readbacks.map")
endif()
