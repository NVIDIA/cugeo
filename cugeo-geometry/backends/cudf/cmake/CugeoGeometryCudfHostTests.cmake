# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ctest registration of the tests every cugeo-geometry-cudf build runs, the
# descriptor-validation build included: identity fixtures, ABI pins,
# dependency and patch policy, and the host units over the record and
# source formats.
include_guard(GLOBAL)

if(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  get_filename_component(_sdk_source "${CMAKE_CURRENT_SOURCE_DIR}/../cuda" REALPATH)
  set(_sdk_generated "${CMAKE_CURRENT_BINARY_DIR}/sdk-contract-include")
  include("${_sdk_source}/cmake/ContractDigest.cmake")
  cugeo_geometry_cuda_contract_digest("${_sdk_source}" _sdk_digest _sdk_inputs)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_sdk_inputs}
    "${_sdk_source}/cmake/ContractDigest.cmake" "${_sdk_source}/cmake/contract_digest.h.in")
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DSOURCE_ROOT=${_sdk_source}"
    "-DOUTPUT_HEADER=${_sdk_generated}/cugeo/geometry/cuda/contract_digest.h"
    -P "${_sdk_source}/cmake/ContractDigest.cmake"
    RESULT_VARIABLE _sdk_result OUTPUT_VARIABLE _sdk_stdout ERROR_VARIABLE _sdk_stderr)
  if(NOT _sdk_result EQUAL 0 OR NOT _sdk_stdout STREQUAL "" OR
     NOT _sdk_stderr STREQUAL "CONTRACT_DIGEST=${_sdk_digest}\n")
    message(FATAL_ERROR "SDK contract header staging failed: ${_sdk_stdout}${_sdk_stderr}")
  endif()
  target_include_directories(cugeo_geometry_cudf_interop_headers INTERFACE "${_sdk_generated}")
endif()

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_native_contract_digest_test
  tests/native_contract_digest_test.cpp src/native_authority.cpp
  INCLUDES include src ../cuda/include LINK cugeo_geometry_cudf_interop_headers
  NO_TEST)
foreach(_contract_case null wrong matching)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_native_contract_digest_${_contract_case}
    COMMAND cugeo_geometry_cudf_native_contract_digest_test ${_contract_case})
endforeach()

if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_native_free_contract_test
    tests/native_contract_digest_test.cpp
    INCLUDES include src LINK cugeo_geometry_cudf cugeo::geometry_cuda CUDA::cuda_driver
    DEFINITIONS CUGEO_GEOMETRY_CUDF_TEST_FREE_CONTRACT=1 NO_TEST)
  foreach(_contract_case null wrong matching)
    cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_native_free_contract_${_contract_case}
      COMMAND cugeo_geometry_cudf_native_free_contract_test ${_contract_case}
      LABELS host TIMEOUT 30)
  endforeach()
endif()

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_identity_fixture_vectors
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_identity_fixtures.py"
    --fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/identity-fixtures.json"
    --generator "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/generate_cugeo_geometry_cudf_identity_fixtures.py"
    --work-dir "${CMAKE_CURRENT_BINARY_DIR}/identity-fixture-verification")
# Compile-time pins of the public ABI (struct layout and CUGEO_GEOMETRY_CUDF_* values),
# generated from api.h by tools/abi_mirrors.py.
add_executable(cugeo_geometry_cudf_abi_layout_test "${CUGEO_GEOMETRY_CUDF_GENERATED_DIR}/cugeo_geometry_cudf_layout_pins.c")
add_dependencies(cugeo_geometry_cudf_abi_layout_test cugeo_geometry_cudf_generated)
target_include_directories(cugeo_geometry_cudf_abi_layout_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}/include")
target_include_directories(cugeo_geometry_cudf_abi_layout_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include")
set_target_properties(cugeo_geometry_cudf_abi_layout_test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
target_compile_options(cugeo_geometry_cudf_abi_layout_test PRIVATE
  $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_abi_layout_test COMMAND cugeo_geometry_cudf_abi_layout_test)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_dependency_version_policy
  COMMAND "${CMAKE_COMMAND}"
    -DVERIFY_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyNativeDependencies.cmake
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/CheckDependencyVersionPolicy.cmake)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_candidate_source_manifest_contract
  COMMAND "${CMAKE_COMMAND}"
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/candidate-source-manifest-contract
    -DVERIFY_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyNativeDependencies.cmake
    -DSOURCE_INVENTORY_VERIFIER=${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}
    -DPYTHON=${Python3_EXECUTABLE}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckCandidateSourceManifest.cmake)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_applied_patch_resolution
  COMMAND "${CMAKE_COMMAND}"
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/applied-patch-resolution
    -DREPOSITORY_PATCH_DIRECTORY=${CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY}
    -DVERIFY_MODULE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyNativeDependencies.cmake
    -DSOURCE_INVENTORY_VERIFIER=${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}
    -DPYTHON=${Python3_EXECUTABLE}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/installed-client/CheckAppliedPatches.cmake)
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_exact_aggregate_arithmetic_test
  tests/exact_aggregate_arithmetic_test.cpp src/exact_aggregate_arithmetic.cpp INCLUDES src
  CXX_FLAGS -UNDEBUG -Wall -Wextra -Werror -pedantic-errors -frounding-math -fno-fast-math)
# UBSan applies only where the toolchain compiles and links it; without it the
# test's static_asserts still reject an INT32 overflow at compile time.
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_FLAGS "-fsanitize=undefined -fno-sanitize-recover=undefined")
set(CMAKE_REQUIRED_LINK_OPTIONS -fsanitize=undefined)
set(CMAKE_REQUIRED_QUIET TRUE)
check_cxx_source_compiles("int main(int argc, char**) { return argc + 1 > 0 ? 0 : 1; }"
  CUGEO_GEOMETRY_CUDF_CXX_LINKS_UBSAN)
cmake_pop_check_state()
if(CUGEO_GEOMETRY_CUDF_CXX_LINKS_UBSAN)
  message(STATUS "cugeo_geometry_cudf_page_end_test: UBSan on")
  cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_page_end_test tests/page_end_test.cpp INCLUDES src
    CXX_FLAGS -UNDEBUG -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=undefined
    PROPERTIES LINK_OPTIONS -fsanitize=undefined)
else()
  message(STATUS "cugeo_geometry_cudf_page_end_test: UBSan off, the toolchain does not link -fsanitize=undefined")
  cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_page_end_test tests/page_end_test.cpp INCLUDES src
    CXX_FLAGS -UNDEBUG -Wall -Wextra -Werror)
endif()
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_spatial_status_test tests/spatial_status_test.cpp
  INCLUDES include src ../cuda/include LINK cugeo_geometry_cudf_interop_headers)
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_failing_resource_test tests/support/failing_resource_test.cpp)
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_provider_lifecycle_test tests/provider_lifecycle_test.cpp
  INCLUDES include src LINK cugeo_geometry_cudf_shared_test_support)
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_row_family_read_test tests/row_family_read_test.cpp
  INCLUDES include src LINK cugeo_geometry_cudf_shared_test_support)
if(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  target_include_directories(cugeo_geometry_cudf_provider_lifecycle_test PRIVATE ../cuda/include)
  target_include_directories(cugeo_geometry_cudf_row_family_read_test PRIVATE ../cuda/include)
endif()
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_date_trunc_test tests/date_trunc_test.cpp src/date_trunc.cpp
  INCLUDES include src)
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_timestamp_interval_test tests/timestamp_interval_test.cpp
  INCLUDES include src)
# CPU-only: stage programs from tests/stage_program_builder.hpp must pass PV,
# the StagePlan validator and the execution/binding schemas.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_stage_program_builder_test
  tests/stage_program_builder_test.cpp tests/stage_program_builder_join_test.cpp
  tests/stage_program_builder_region_test.cpp tests/stage_program_builder_knn_test.cpp
  tests/stage_program_builder_segments_test.cpp
  ${_cugeo_geometry_cudf_cpu_admission_stage_plan_sources} OBJECTS record_core
  INCLUDES include src tests GENERATED_INCLUDES include private)
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_sha256_identity_test tests/sha256_identity_test.cpp
  INCLUDES include src GENERATED_INCLUDES private LINK cugeo_geometry_cudf_record_core
  CXX_FLAGS -UNDEBUG)

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_build_identity_test tests/build_identity_test.cpp
  INCLUDES include src GENERATED_INCLUDES private include LINK cugeo_geometry_cudf_record_core
  CXX_FLAGS -UNDEBUG
  DEFINITIONS CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY=${CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY})

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_arrow_schema_metadata_test
  tests/arrow_schema_metadata_test.cpp tests/support/expect_status_test.cpp INCLUDES include src GENERATED_INCLUDES private
  LINK cugeo_geometry_cudf_record_core)

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_geoarrow_schema_test tests/geoarrow_schema_test.cpp
  INCLUDES include src LINK cugeo_geometry_cudf_record_core)

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_parquet_source_descriptor_test
  tests/parquet_source_descriptor_test.cpp INCLUDES include src LINK cugeo_geometry_cudf_record_core)

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_dbf_format_test tests/dbf_format_test.cpp src/dbf_format.cpp
  INCLUDES include src)
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_fgb_format_test tests/fgb_format_test.cpp src/fgb_format.cpp
  INCLUDES include src
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/flatgeobuf")

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_parquet_bbox_prune_test tests/parquet_bbox_prune_test.cpp
  INCLUDES src)

# Metadata discovery is also compiled without CUDA or cuDF.
add_library(cugeo_geometry_cudf_filegdb_host OBJECT
  src/filegdb_format.cpp src/filegdb_catalog.cpp src/dbf_format.cpp src/identity.cpp src/sha256.cpp)
target_compile_features(cugeo_geometry_cudf_filegdb_host PUBLIC cxx_std_20)
set_target_properties(cugeo_geometry_cudf_filegdb_host PROPERTIES CXX_EXTENSIONS NO)
target_include_directories(cugeo_geometry_cudf_filegdb_host PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_BINARY_DIR}/include")
target_compile_options(cugeo_geometry_cudf_filegdb_host PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-UNDEBUG;-Wall;-Wextra;-Werror;-pedantic-errors>)
find_program(CUGEO_GEOMETRY_CUDF_FILEGDB_UV uv REQUIRED)
set(CUGEO_GEOMETRY_CUDF_FILEGDB_PYTHON "${CUGEO_GEOMETRY_CUDF_FILEGDB_UV}" run --project "${CMAKE_CURRENT_SOURCE_DIR}/../.." --frozen --no-sync python)
set(CUGEO_GEOMETRY_CUDF_FILEGDB_FIXTURE "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/filegdb")
foreach(_kind schema offsets catalog)
  set(_test cugeo_geometry_cudf_filegdb_${_kind}_test)
  cugeo_geometry_cudf_add_test(${_test} tests/filegdb_${_kind}_test.cpp
    OBJECTS filegdb_host INCLUDES include src tests GENERATED_INCLUDES include NO_TEST)
  cugeo_geometry_cudf_add_test_command(${_test}
    COMMAND ${CUGEO_GEOMETRY_CUDF_FILEGDB_PYTHON} "${CMAKE_CURRENT_SOURCE_DIR}/tests/filegdb_${_kind}_oracle.py"
      $<TARGET_FILE:${_test}> "${CUGEO_GEOMETRY_CUDF_FILEGDB_FIXTURE}"
    LABELS host io TIMEOUT 120)
endforeach()
