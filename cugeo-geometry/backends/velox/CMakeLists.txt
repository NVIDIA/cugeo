# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(cugeo-geometry-velox LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(VELOX_SOURCE_DIR "" CACHE PATH "Velox source checkout")
set(CUGEO_GEOMETRY_CUDA_PREFIX "" CACHE PATH "Installed CugeoGeometryCuda SDK")
option(CUGEO_VELOX_ENABLE_PARQUET "Enable the native Velox Parquet reader (requires FBThrift)" OFF)
set(CUGEO_VELOX_RAPIDS_PREFIX "" CACHE PATH "Installed cuDF prefix (no RAPIDS fetching)")
set(CUGEO_VELOX_CUDF_IDENTITY "" CACHE FILEPATH "cudf.identity.json of the patched cuDF (tools/build-cudf.sh)")
if(NOT EXISTS "${VELOX_SOURCE_DIR}/velox/exec/Operator.h")
  message(FATAL_ERROR "Set VELOX_SOURCE_DIR to a Velox checkout")
endif()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
# The snapshot and the linked cuDF must be the manifest's; a change to the
# manifest, a patch or either identity file reruns this check.
cmake_path(SET CUGEO_VELOX_SNAPSHOT NORMALIZE "${VELOX_SOURCE_DIR}")
if(CUGEO_VELOX_SNAPSHOT MATCHES "/$")
  string(REGEX REPLACE "/$" "" CUGEO_VELOX_SNAPSHOT "${CUGEO_VELOX_SNAPSHOT}")
endif()
file(GLOB CUGEO_VELOX_PATCH_FILES "${CMAKE_CURRENT_SOURCE_DIR}/patches/*.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/patches/manifest.json" ${CUGEO_VELOX_PATCH_FILES}
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/prepare-velox.py"
  "${CUGEO_VELOX_SNAPSHOT}.identity.json" "${CUGEO_VELOX_CUDF_IDENTITY}")
execute_process(
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/prepare-velox.py" check
    --velox-source "${CUGEO_VELOX_SNAPSHOT}" --cudf-identity "${CUGEO_VELOX_CUDF_IDENTITY}"
  RESULT_VARIABLE CUGEO_VELOX_IDENTITY_STATUS ERROR_VARIABLE CUGEO_VELOX_IDENTITY_ERROR)
if(NOT CUGEO_VELOX_IDENTITY_STATUS EQUAL 0)
  message(FATAL_ERROR "cugeo-geometry-velox: the Velox snapshot or the cuDF closure is not the one "
    "patches/manifest.json pins (prepare-velox.py check exit ${CUGEO_VELOX_IDENTITY_STATUS}):\n"
    "${CUGEO_VELOX_IDENTITY_ERROR}")
endif()
foreach(opt BUILD_TESTING BUILD_RUNNER ENABLE_HIVE_CONNECTOR ENABLE_TPCH_CONNECTOR
    ENABLE_TPCDS_CONNECTOR ENABLE_PRESTO_FUNCTIONS ENABLE_SPARK_FUNCTIONS
    ENABLE_ICEBERG_FUNCTIONS ENABLE_PARQUET ENABLE_GEO ENABLE_CUDF ENABLE_WAVE
    ENABLE_EXAMPLES ENABLE_AGGREGATES)
  set(VELOX_${opt} OFF CACHE BOOL "Minimal Velox build" FORCE)
endforeach()
if(NOT IS_DIRECTORY "${CUGEO_VELOX_RAPIDS_PREFIX}/include/cudf")
  message(FATAL_ERROR "Set CUGEO_VELOX_RAPIDS_PREFIX to an installed cuDF prefix with headers")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${CUGEO_VELOX_RAPIDS_PREFIX}")
# Never download a second RAPIDS closure behind the caller's installed SDK.
set(cudf_SOURCE SYSTEM CACHE STRING "Installed RAPIDS only" FORCE)
set(VELOX_ENABLE_CUDF ON CACHE BOOL "" FORCE)
set(VELOX_ENABLE_HIVE_CONNECTOR ON CACHE BOOL "" FORCE)
set(VELOX_ENABLE_ICEBERG_FUNCTIONS ON CACHE BOOL "" FORCE)
set(VELOX_ENABLE_PARQUET ${CUGEO_VELOX_ENABLE_PARQUET} CACHE BOOL "" FORCE)
# A changed explicit prefix must replace a cached package with the same SONAME.
unset(cudf_DIR CACHE)
unset(cudf_DIR)
find_package(cudf CONFIG REQUIRED PATHS "${CUGEO_VELOX_RAPIDS_PREFIX}" NO_DEFAULT_PATH)
find_package(rmm CONFIG REQUIRED)
# The range is that of the patched cuDF closure the manifest pins, which
# provides cudf::apply_retention_mask; a stock libcudf is not supported.
if(CUDF_VERSION VERSION_LESS 26.08 OR NOT CUDF_VERSION VERSION_LESS 27)
  message(FATAL_ERROR "Unsupported cuDF version ${CUDF_VERSION}")
endif()
string(REGEX MATCH "^[0-9]+[.][0-9]+" CUDF_SERIES "${CUDF_VERSION}")
string(REGEX MATCH "^[0-9]+[.][0-9]+" RMM_SERIES "${RMM_VERSION}")
if(NOT CUDF_SERIES STREQUAL RMM_SERIES)
  message(FATAL_ERROR "cuDF/RMM series mismatch: ${CUDF_VERSION} / ${RMM_VERSION}")
endif()
message(STATUS "cuGeo installed RAPIDS: cuDF ${CUDF_VERSION} (${cudf_DIR}); RMM ${RMM_VERSION} (${rmm_DIR})")
set(VELOX_ENABLE_EXEC ON CACHE BOOL "" FORCE)
set(VELOX_MONO_LIBRARY OFF CACHE BOOL "" FORCE)
add_subdirectory("${VELOX_SOURCE_DIR}" velox EXCLUDE_FROM_ALL)
# FileConnectorUtil includes DWRF Config even when native Parquet is off.
# That target owns the generated proto include root and generation ordering.
target_link_libraries(velox_hive_connector PRIVATE velox_dwio_dwrf_common)
find_package(CUDAToolkit 13 REQUIRED)
# Switching the explicit install must not keep headers from a cached package
# while the runtime loader selects the new library with the same SONAME.
unset(cugeo_geometry_cuda_DIR CACHE)
unset(cugeo_geometry_cuda_DIR)
find_package(cugeo_geometry_cuda CONFIG REQUIRED COMPONENTS ewkb_effective_srids contract_digest wkb_decode_dimensions geoarrow_declared_type
  geometry_npoints_omit_ring_closures geometry_centroid_empty_as_null
  PATHS "${CUGEO_GEOMETRY_CUDA_PREFIX}" NO_DEFAULT_PATH)
get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(CUGEO_GEOMETRY_METADATA_BUILD_TESTS ON CACHE BOOL "Shared metadata checks" FORCE)
if(NOT TARGET cugeo::geometry_metadata)
  add_subdirectory("${REPO_ROOT}/common/metadata" metadata)
endif()
if(NOT TARGET cugeo::geometry_cudf_interop)
  add_subdirectory("${REPO_ROOT}/backends/cudf-interop" cudf-interop)
endif()
if(NOT TARGET cugeo::geometry_execution_c)
  add_subdirectory("${REPO_ROOT}/crates/execution-c" cugeo-geometry-execution-c)
endif()
enable_testing()
add_test(NAME velox_adapter_architecture
  COMMAND "${Python3_EXECUTABLE}" "${REPO_ROOT}/tools/adapter_layers.py"
  --root "${CMAKE_CURRENT_SOURCE_DIR}")
add_library(cugeo_geometry_velox_gpu STATIC
  src/exec/passthrough.cpp src/registration/registration.cpp src/registration/join.cpp
  src/exec/join_state.cpp src/exec/join_build.cpp src/exec/join_probe.cpp
  src/interop/columns.cpp src/interop/function_values.cpp src/interop/null_payloads.cu src/registration/function.cpp src/exec/function.cpp
  src/registration/source.cpp src/registration/rewrite.cpp src/errors/errors.cpp
  src/runtime/resource.cpp)
target_include_directories(cugeo_geometry_velox_gpu PUBLIC include "${VELOX_SOURCE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}/velox")
# Velox sets SIMD/ABI flags in its subdirectory, not on the external host
# target. Use the same public-header compilation environment in the adapter.
get_directory_property(VELOX_HEADER_FLAGS DIRECTORY "${VELOX_SOURCE_DIR}"
  DEFINITION CMAKE_CXX_FLAGS)
separate_arguments(VELOX_HEADER_FLAGS NATIVE_COMMAND "${VELOX_HEADER_FLAGS}")
target_compile_options(cugeo_geometry_velox_gpu PUBLIC $<$<COMPILE_LANGUAGE:CXX>:${VELOX_HEADER_FLAGS}>)
target_link_libraries(cugeo_geometry_velox_gpu PUBLIC cugeo::geometry_metadata velox_cudf_exec velox_exec xsimd
  cugeo::geometry_cudf_interop cugeo::geometry_cuda CUDA::cuda_driver
  cugeo::geometry_execution_c)
add_executable(cugeo_geometry_velox_refusal_contract examples/refusal_contract.cpp)
target_link_libraries(cugeo_geometry_velox_refusal_contract PRIVATE cugeo_geometry_velox_gpu)
add_test(NAME velox_refusal_contract COMMAND cugeo_geometry_velox_refusal_contract)
set_tests_properties(velox_refusal_contract PROPERTIES TIMEOUT 120 ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
add_executable(cugeo_geometry_velox_session_contract examples/session_contract.cpp)
target_link_libraries(cugeo_geometry_velox_session_contract PRIVATE cugeo_geometry_velox_gpu)
foreach(_contract_case null wrong matching)
  add_test(NAME velox_session_contract_${_contract_case}
    COMMAND cugeo_geometry_velox_session_contract ${_contract_case})
  set_tests_properties(velox_session_contract_${_contract_case} PROPERTIES
    TIMEOUT 60 ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
endforeach()
add_executable(cugeo_geometry_velox_cudf_smoke examples/cudf_smoke.cpp
  "${VELOX_SOURCE_DIR}/velox/functions/prestosql/aggregates/CountAggregate.cpp")
target_link_libraries(cugeo_geometry_velox_cudf_smoke PRIVATE cugeo_geometry_velox_gpu
  velox_functions_aggregates velox_is_null_functions)
add_test(NAME velox_cudf_extension COMMAND cugeo_geometry_velox_cudf_smoke)
set_tests_properties(velox_cudf_extension PROPERTIES LABELS "gpu" TIMEOUT 120)
add_executable(cugeo_geometry_velox_arrow_bitmap_contract examples/arrow_bitmap_contract.cpp)
target_link_libraries(cugeo_geometry_velox_arrow_bitmap_contract PRIVATE cugeo_geometry_velox_gpu CUDA::cudart)
add_test(NAME velox_arrow_bitmap_contract COMMAND cugeo_geometry_velox_arrow_bitmap_contract)
set_tests_properties(velox_arrow_bitmap_contract PROPERTIES LABELS "gpu" TIMEOUT 120)
# Tier: every merge.
add_executable(cugeo_geometry_velox_engine_resource_contract examples/engine_resource_contract.cpp)
target_link_libraries(cugeo_geometry_velox_engine_resource_contract PRIVATE cugeo_geometry_velox_gpu CUDA::cudart)
add_test(NAME velox_engine_resource_contract COMMAND cugeo_geometry_velox_engine_resource_contract)
set_tests_properties(velox_engine_resource_contract PROPERTIES LABELS "gpu" TIMEOUT 120)
add_executable(cugeo_geometry_velox_cudf_benchmark examples/cudf_benchmark.cpp
  "${VELOX_SOURCE_DIR}/velox/functions/prestosql/aggregates/CountAggregate.cpp")
target_link_libraries(cugeo_geometry_velox_cudf_benchmark PRIVATE cugeo_geometry_velox_gpu
  velox_functions_aggregates CUDA::cudart)
add_test(NAME velox_cudf_benchmark_validation COMMAND cugeo_geometry_velox_cudf_benchmark --validate)
set_tests_properties(velox_cudf_benchmark_validation PROPERTIES LABELS "gpu" TIMEOUT 120)
add_executable(cugeo_geometry_velox_cudf_join examples/cudf_join.cpp
  "${VELOX_SOURCE_DIR}/velox/functions/prestosql/aggregates/CountAggregate.cpp")
target_link_libraries(cugeo_geometry_velox_cudf_join PRIVATE cugeo_geometry_velox_gpu
  velox_functions_aggregates CUDA::cudart)
add_test(NAME velox_cudf_spatial_join COMMAND cugeo_geometry_velox_cudf_join)
set_tests_properties(velox_cudf_spatial_join PROPERTIES LABELS "gpu" TIMEOUT 120)
add_executable(cugeo_geometry_velox_cudf_join_contract examples/cudf_join_contract.cpp)
target_link_libraries(cugeo_geometry_velox_cudf_join_contract PRIVATE cugeo_geometry_velox_gpu CUDA::cudart)
add_test(NAME velox_cudf_spatial_join_contract COMMAND cugeo_geometry_velox_cudf_join_contract)
set_tests_properties(velox_cudf_spatial_join_contract PROPERTIES LABELS "gpu" TIMEOUT 120)
add_test(NAME velox_cudf_spatial_join_contract_split_resource COMMAND cugeo_geometry_velox_cudf_join_contract async cuda)
add_test(NAME velox_cudf_spatial_join_contract_pool_resource COMMAND cugeo_geometry_velox_cudf_join_contract pool)
set_tests_properties(velox_cudf_spatial_join_contract_split_resource velox_cudf_spatial_join_contract_pool_resource
  PROPERTIES LABELS "gpu" TIMEOUT 120)
add_executable(cugeo_geometry_velox_cudf_functions examples/cudf_functions.cpp)
target_link_libraries(cugeo_geometry_velox_cudf_functions PRIVATE cugeo_geometry_velox_gpu CUDA::cudart)
add_test(NAME velox_cudf_spatial_functions COMMAND cugeo_geometry_velox_cudf_functions)
set_tests_properties(velox_cudf_spatial_functions PROPERTIES LABELS "gpu" TIMEOUT 120)
include("${REPO_ROOT}/backends/cuda/cmake/ComputeSanitizer.cmake")
cugeo_geometry_cuda_sanitizer_command(CUGEO_VELOX_SANITIZER MIN_VERSION 2026.3)
# Optional SANITIZER_ARGS precede the checker's own flags; the remaining arguments reach the target.
function(cugeo_geometry_velox_sanitizer_test name tool target)
  cmake_parse_arguments(PARSE_ARGV 3 test "" "" "SANITIZER_ARGS")
  set(leak_args)
  if(tool STREQUAL "memcheck")
    set(leak_args --leak-check full)
  endif()
  add_test(NAME ${name} COMMAND ${CUGEO_VELOX_SANITIZER} --tool ${tool} ${test_SANITIZER_ARGS}
    --error-exitcode 9 ${leak_args} $<TARGET_FILE:${target}> ${test_UNPARSED_ARGUMENTS})
  set_tests_properties(${name} PROPERTIES LABELS "gpu;sanitizer" TIMEOUT 600)
  if(CUGEO_VELOX_SANITIZER_SKIPS)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endfunction()
foreach(tool memcheck initcheck)
  cugeo_geometry_velox_sanitizer_test(velox_cudf_strict_and_${tool} ${tool}
    cugeo_geometry_velox_cudf_functions --strict-and)
  cugeo_geometry_velox_sanitizer_test(velox_engine_resource_contract_${tool} ${tool}
    cugeo_geometry_velox_engine_resource_contract)
endforeach()
# Initcheck 2026.3 and 2026.4 intermittently report bytes a kernel wrote, read after stream
# synchronization, while other host threads launch concurrently, as the full run's parallel Velox
# drivers do; a CUDA-only program reproduces it (not filed upstream). Blocking launches keep every
# check and report. Drop the flag when a sanitizer release records those writes.
cugeo_geometry_velox_sanitizer_test(velox_cudf_spatial_functions_initcheck initcheck cugeo_geometry_velox_cudf_functions
  SANITIZER_ARGS --force-blocking-launches)
foreach(mode default split_resource pool_resource)
  set(resource_args)
  if(mode STREQUAL "split_resource")
    set(resource_args async cuda)
  elseif(mode STREQUAL "pool_resource")
    set(resource_args pool)
  endif()
  cugeo_geometry_velox_sanitizer_test(velox_cudf_spatial_join_contract_${mode}_memcheck memcheck
    cugeo_geometry_velox_cudf_join_contract ${resource_args})
endforeach()
add_executable(cugeo_geometry_velox_embedding_contract examples/embedding_contract.cpp)
target_link_libraries(cugeo_geometry_velox_embedding_contract PRIVATE cugeo_geometry_velox_gpu CUDA::cudart)
add_test(NAME velox_embedding_contract COMMAND cugeo_geometry_velox_embedding_contract)
set_tests_properties(velox_embedding_contract PROPERTIES LABELS "gpu" TIMEOUT 120)
add_test(NAME velox_embedding_uncertain_cancellation
  COMMAND cugeo_geometry_velox_embedding_contract --exceptional-cancellation)
set_tests_properties(velox_embedding_uncertain_cancellation PROPERTIES LABELS "gpu" TIMEOUT 120)
foreach(tool memcheck initcheck)
  cugeo_geometry_velox_sanitizer_test(velox_embedding_contract_${tool} ${tool} cugeo_geometry_velox_embedding_contract)
endforeach()
add_executable(cugeo_geometry_velox_cudf_validity examples/cudf_validity.cpp)
target_link_libraries(cugeo_geometry_velox_cudf_validity PRIVATE cugeo_geometry_velox_gpu CUDA::cudart)
add_test(NAME velox_cudf_validity_fixture COMMAND cugeo_geometry_velox_cudf_validity
  "${CMAKE_CURRENT_SOURCE_DIR}/../cuda/tests/validity")
set_tests_properties(velox_cudf_validity_fixture PROPERTIES LABELS "gpu" TIMEOUT 120)
add_executable(cugeo_geometry_velox_cudf_file examples/cudf_file.cpp
  "${VELOX_SOURCE_DIR}/velox/functions/prestosql/aggregates/CountAggregate.cpp")
target_link_libraries(cugeo_geometry_velox_cudf_file PRIVATE cugeo_geometry_velox_gpu velox_cudf_hive_connector
  velox_functions_aggregates CUDA::cudart)
add_test(NAME velox_cudf_file_fixture COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/file-fixture.py" "${CMAKE_CURRENT_BINARY_DIR}/file-fixtures")
set_tests_properties(velox_cudf_file_fixture PROPERTIES FIXTURES_SETUP velox_file_source)
add_test(NAME velox_cudf_file_composition COMMAND cugeo_geometry_velox_cudf_file "${CMAKE_CURRENT_BINARY_DIR}/file-fixtures")
set_tests_properties(velox_cudf_file_composition PROPERTIES LABELS "gpu" TIMEOUT 120 FIXTURES_REQUIRED velox_file_source)
include("${REPO_ROOT}/backends/cuda/cmake/TestTiers.cmake")
spatial_assign_test_tiers("${CMAKE_CURRENT_SOURCE_DIR}")
