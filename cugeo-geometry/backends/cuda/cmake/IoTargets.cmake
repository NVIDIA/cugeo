# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_filegdb_objects
  src/io/filegdb_decode.cu src/io/filegdb_bridge.cu src/device/filegdb_polygons.cu)
target_sources(cugeo_geometry_cuda PRIVATE src/api/filegdb.cpp src/providers/filegdb_decode.cpp)

include(cmake/WkbLeafTargets.cmake)

set(_filegdb_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
if(BUILD_TESTING AND CUGEO_GEOMETRY_CUDA_GEOMETRY_PROJECT)
  cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_filegdb_decode NO_TEST
    SOURCES tests/io/filegdb_decode.cu LANGUAGE CUDA
    LINK cugeo::geometry_cuda cugeo_geometry_cuda_filegdb_objects cugeo_geometry_cuda_buffer_objects cugeo_geometry_cuda_test_support CUDA::cudart)
  find_program(_filegdb_uv uv REQUIRED)
  set(_filegdb_fixture "${_filegdb_root}/tests/fixtures/filegdb")
  set(_filegdb_cases)
  foreach(_family points lines polygons)
    list(APPEND _filegdb_cases
      "${CMAKE_CURRENT_BINARY_DIR}/filegdb_${_family}.cases"
      "${CMAKE_CURRENT_BINARY_DIR}/filegdb_${_family}_small.cases")
  endforeach()
  file(GLOB_RECURSE _filegdb_inputs CONFIGURE_DEPENDS "${_filegdb_fixture}/*")
  add_custom_command(OUTPUT ${_filegdb_cases}
    COMMAND "${_filegdb_uv}" run --project "${_filegdb_root}" --frozen --no-sync python
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/io/filegdb_oracle.py"
      "${_filegdb_fixture}" "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/io/filegdb_oracle.py" ${_filegdb_inputs}
    VERBATIM)
  add_custom_target(cugeo_geometry_cuda_filegdb_cases DEPENDS ${_filegdb_cases})
  add_dependencies(cugeo_geometry_cuda_filegdb_decode cugeo_geometry_cuda_filegdb_cases)
  foreach(_family points lines polygons)
    cugeo_geometry_cuda_add_test(NAME sdk_filegdb_${_family} TARGET cugeo_geometry_cuda_filegdb_decode
      ARGS "${CMAKE_CURRENT_BINARY_DIR}/filegdb_${_family}.cases"
      LABELS gpu sdk io TIMEOUT 300 RUN_SERIAL)
    cugeo_geometry_cuda_add_test(NAME sdk_filegdb_${_family} TARGET cugeo_geometry_cuda_filegdb_decode
      SANITIZERS memcheck LEAK_CHECK
      ARGS "${CMAKE_CURRENT_BINARY_DIR}/filegdb_${_family}_small.cases"
      LABELS gpu sdk io TIMEOUT 600 RUN_SERIAL)
  endforeach()
endif()

if(BUILD_TESTING)
  set(_wkb_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/makevalid")
  file(READ "${_wkb_fixture}/manifest.json" _wkb_manifest)
  string(JSON _wanted GET "${_wkb_manifest}" sha256 cases.json)
  file(SHA256 "${_wkb_fixture}/cases.json" _actual)
  if(NOT _actual STREQUAL _wanted)
    message(FATAL_ERROR "WKB fixture identity differs")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_wkb_fixture}/cases.json" "${_wkb_fixture}/manifest.json")
  file(READ "${_wkb_fixture}/cases.json" _wkb_json)
  string(JSON _wkb_count LENGTH "${_wkb_json}")
  if(_wkb_count LESS 1)
    message(FATAL_ERROR "Empty WKB fixture")
  endif()
  math(EXPR _wkb_last "${_wkb_count} - 1")
  set(_wkb_control_names reverse areal xy collection translated)
  set(_wkb_header "static const Record records[] = {\n")
  foreach(_row RANGE ${_wkb_last})
    string(JSON _state GET "${_wkb_json}" ${_row} sqlstate)
    set(_wkb_values "")
    foreach(_field IN ITEMS name scope sqlstate input output)
      if(NOT _state STREQUAL "00000" AND _field MATCHES "^(input|output)$")
        string(APPEND _wkb_values "nullptr,")
      else()
        string(JSON _kind TYPE "${_wkb_json}" ${_row} ${_field})
        string(JSON _value GET "${_wkb_json}" ${_row} ${_field})
        if(_kind STREQUAL "NULL")
          string(APPEND _wkb_values "nullptr,")
        else()
          string(APPEND _wkb_values "R\"wkb(${_value})wkb\",")
        endif()
      endif()
    endforeach()
    string(APPEND _wkb_header "{${_wkb_values}{")
    if(_state STREQUAL "00000")
      string(JSON _control_count LENGTH "${_wkb_json}" ${_row} controls)
      if(NOT _control_count EQUAL 5)
        message(FATAL_ERROR "WKB fixture controls length differs at row ${_row}")
      endif()
      foreach(_control RANGE 0 4)
        list(GET _wkb_control_names ${_control} _expected_control)
        string(JSON _control_name GET "${_wkb_json}" ${_row} controls ${_control} name)
        if(NOT _control_name STREQUAL _expected_control)
          message(FATAL_ERROR "WKB fixture control name/order differs at row ${_row}, control ${_control}")
        endif()
        string(JSON _kind TYPE "${_wkb_json}" ${_row} controls ${_control} wkb)
        if(_kind STREQUAL "NULL")
          string(APPEND _wkb_header "nullptr,")
        else()
          string(JSON _value GET "${_wkb_json}" ${_row} controls ${_control} wkb)
          string(APPEND _wkb_header "\"${_value}\",")
        endif()
      endforeach()
    else()
      string(JSON _message GET "${_wkb_json}" ${_row} message)
      if(_message STREQUAL "")
        message(FATAL_ERROR "Missing captured error diagnostic")
      endif()
    endif()
    string(APPEND _wkb_header "}},\n")
  endforeach()
  file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/wkb_result_records.hpp" CONTENT "${_wkb_header}};\n" @ONLY)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_result_fixture TARGET cugeo_geometry_cuda_sdk_wkb_result_fixture
    SOURCES tests/sdk/wkb_result_fixture.cpp LANGUAGE CXX INCLUDES "${CMAKE_CURRENT_BINARY_DIR}"
    LABELS host sdk io TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_spans TARGET cugeo_geometry_cuda_sdk_geometry_spans
    SOURCES tests/sdk/geometry_spans_host.cpp LANGUAGE CXX INCLUDES include ${CUDAToolkit_INCLUDE_DIRS}
    LABELS host sdk io TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_decode TARGET cugeo_geometry_cuda_wkb_decode SOURCES tests/io/wkb_decode.cu LANGUAGE CUDA
    SOURCE_DIR LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk io RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_decode_admit TARGET cugeo_geometry_cuda_wkb_decode SANITIZERS memcheck initcheck
    LEAK_CHECK ARGS --admit LABELS gpu sdk io TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_decode_differential TARGET cugeo_geometry_cuda_wkb_decode_differential
    SOURCES tests/io/wkb_decode_differential.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_wkb_decode_objects> LANGUAGE CUDA
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" SOURCE_DIR LINK CUDA::cudart
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 1500)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_states TARGET cugeo_geometry_cuda_wkb_states SOURCES tests/io/wkb_states.cu
    LANGUAGE CUDA LINK cugeo::geometry_cuda CUDA::cudart LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_states_admit TARGET cugeo_geometry_cuda_wkb_states ARGS --admit
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_decode_large TARGET cugeo_geometry_cuda_wkb_decode_large
    SOURCES tests/io/wkb_decode_large.cu LANGUAGE CUDA LINK cugeo::geometry_cuda CUDA::cudart
    LABELS gpu sdk io large RUN_SERIAL TIMEOUT 120 SKIP_RETURN_CODE 77)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_decode_oob TARGET cugeo_geometry_cuda_wkb_decode_oob
    SOURCES tests/io/wkb_decode_oob.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_wkb_decode_objects> LANGUAGE CUDA
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" LINK CUDA::cudart LABELS gpu sdk io RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME sdk_geoarrow_import_layout TARGET cugeo_geometry_cuda_geoarrow_import_layout
    SOURCES tests/io/geoarrow_import_layout.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_geoarrow_import_objects>
    LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" SOURCE_DIR LINK CUDA::cudart
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_geoarrow_import TARGET cugeo_geometry_cuda_geoarrow_import
    SOURCES tests/io/geoarrow_import.cu LANGUAGE CUDA SOURCE_DIR
    LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_geoarrow_unaligned_coordinates TARGET cugeo_geometry_cuda_geoarrow_import
    ARGS unaligned_coordinates SANITIZERS memcheck initcheck LEAK_CHECK
    LABELS gpu sdk io TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_geoarrow_import_zero_row_wkb TARGET cugeo_geometry_cuda_geoarrow_import
    ARGS zero_row_ordered_wkb SANITIZERS memcheck initcheck LABELS gpu sdk io TIMEOUT 300)
  set(_text_objects_wkt_read $<TARGET_OBJECTS:cugeo_geometry_cuda_wkt_read_objects>)
  set(_text_objects_geojson_read $<TARGET_OBJECTS:cugeo_geometry_cuda_wkt_read_objects>
    $<TARGET_OBJECTS:cugeo_geometry_cuda_geojson_read_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_geojson_frame_objects>)
  set(_text_objects_text_differential $<TARGET_OBJECTS:cugeo_geometry_cuda_wkt_read_objects>
    $<TARGET_OBJECTS:cugeo_geometry_cuda_geojson_read_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_wkb_decode_objects>)
  foreach(text_test decimal_binary64 text_scan wkt_read geojson_read text_differential)
    cugeo_geometry_cuda_add_test(NAME sdk_${text_test} TARGET cugeo_geometry_cuda_${text_test}
      SOURCES tests/io/${text_test}.cu ${_text_objects_${text_test}} LANGUAGE CUDA
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" SDK_OPTIONS SOURCE_DIR LINK CUDA::cudart
      LABELS gpu sdk io RUN_SERIAL TIMEOUT 600)
  endforeach()
  cugeo_geometry_cuda_add_test(NAME sdk_wkt_decode TARGET cugeo_geometry_cuda_wkt_decode SOURCES tests/io/wkt_decode.cu
    LANGUAGE CUDA SOURCE_DIR LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME sdk_geojson_decode TARGET cugeo_geometry_cuda_geojson_decode SOURCES tests/io/geojson_decode.cu
    LANGUAGE CUDA SOURCE_DIR LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_shapefile_decode_layout TARGET cugeo_geometry_cuda_shapefile_decode_layout
    SOURCES tests/io/shapefile_decode_layout.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_shapefile_decode_objects>
            $<TARGET_OBJECTS:cugeo_geometry_cuda_wkb_decode_objects>
    LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" LINK CUDA::cudart
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_shapefile_decode TARGET cugeo_geometry_cuda_shapefile_decode
    SOURCES tests/io/shapefile_decode.cu LANGUAGE CUDA LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_shapefile_decode_admit TARGET cugeo_geometry_cuda_shapefile_decode SANITIZERS memcheck
    initcheck LEAK_CHECK ARGS --admit LABELS gpu sdk io TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_export TARGET cugeo_geometry_cuda_geometry_export
    SOURCES tests/io/geometry_export.cu LANGUAGE CUDA SOURCE_DIR
    LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS}
         cugeo::geometry_cuda_test_support
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_export_point_allocation TARGET cugeo_geometry_cuda_geometry_export
    ARGS --point-allocation LABELS gpu sdk io RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_export_point_allocation TARGET cugeo_geometry_cuda_geometry_export
    SANITIZERS memcheck initcheck LEAK_CHECK ARGS --point-allocation-small LABELS gpu sdk io TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_export_effective_srids TARGET cugeo_geometry_cuda_geometry_export
    ARGS --effective-srids LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_export_effective_srids TARGET cugeo_geometry_cuda_geometry_export
    SANITIZERS memcheck initcheck racecheck synccheck LEAK_CHECK ARGS --effective-srids
    LABELS gpu sdk io TIMEOUT 900)
  add_library(cugeo_geometry_cuda_stream_wait_faults SHARED tests/io/stream_wait_faults.cpp)
  cugeo_geometry_cuda_fault_injector(cugeo_geometry_cuda_stream_wait_faults)
  target_compile_features(cugeo_geometry_cuda_stream_wait_faults PRIVATE cxx_std_17)
  target_include_directories(cugeo_geometry_cuda_stream_wait_faults PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(cugeo_geometry_cuda_stream_wait_faults PRIVATE ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_export_dropped_producer_wait TARGET cugeo_geometry_cuda_geometry_export
    ARGS --drop-producer-wait LABELS gpu sdk io RUN_SERIAL TIMEOUT 120
    ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_stream_wait_faults>")
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_order_key TARGET cugeo_geometry_cuda_geometry_order_key
    SOURCES tests/io/geometry_order_key.cu LANGUAGE CUDA
    LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_order_key TARGET cugeo_geometry_cuda_geometry_order_key SANITIZERS memcheck
    LABELS gpu sdk io TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_order_key TARGET cugeo_geometry_cuda_geometry_order_key SANITIZERS initcheck
    LABELS gpu sdk io tier:nightly TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_wkt TARGET cugeo_geometry_cuda_geometry_wkt
    SOURCES tests/io/geometry_wkt.cu LANGUAGE CUDA
    LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_wkt TARGET cugeo_geometry_cuda_geometry_wkt SANITIZERS memcheck
    LABELS gpu sdk io TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_wkt TARGET cugeo_geometry_cuda_geometry_wkt SANITIZERS initcheck
    LABELS gpu sdk io tier:nightly TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME sdk_flatgeobuf_decode_layout TARGET cugeo_geometry_cuda_flatgeobuf_decode_layout
    SOURCES tests/io/flatgeobuf_decode_layout.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_flatgeobuf_decode_objects>
            $<TARGET_OBJECTS:cugeo_geometry_cuda_wkb_decode_objects>
    LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" LINK CUDA::cudart
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_flatgeobuf_decode TARGET cugeo_geometry_cuda_flatgeobuf_decode
    SOURCES tests/io/flatgeobuf_decode.cu LANGUAGE CUDA LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_flatgeobuf_decode_admit TARGET cugeo_geometry_cuda_flatgeobuf_decode SANITIZERS memcheck
    initcheck LEAK_CHECK ARGS --admit LABELS gpu sdk io TIMEOUT 600)
  foreach(public_test decimal_parse csv_structure)
    cugeo_geometry_cuda_add_test(NAME sdk_${public_test} TARGET cugeo_geometry_cuda_${public_test}
      SOURCES tests/io/${public_test}.cu LANGUAGE CUDA LINK cugeo::geometry_cuda CUDA::cudart
      LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  endforeach()
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_hex_decode TARGET cugeo_geometry_cuda_wkb_hex_decode
    SOURCES tests/io/wkb_hex_decode.cu tests/io/wkb_hex_decode_copies.cpp LANGUAGE CXX CUDA
    LINK cugeo::geometry_cuda CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
    PROPERTIES ENABLE_EXPORTS ON LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_hex_bridge TARGET cugeo_geometry_cuda_wkb_hex_bridge
    SOURCES tests/io/wkb_hex_bridge.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_wkb_hex_objects> LANGUAGE CUDA
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" LINK CUDA::cudart LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  # Delayed writes expose missing producer dependencies; allocations can
  # synchronize and hide them. RunLateH2d.cmake requires proof that a
  # test-originated write was delayed.
  add_library(cugeo_geometry_cuda_late_h2d_copies SHARED tests/io/late_h2d_copies.cpp)
  cugeo_geometry_cuda_fault_injector(cugeo_geometry_cuda_late_h2d_copies)
  target_compile_features(cugeo_geometry_cuda_late_h2d_copies PRIVATE cxx_std_17)
  target_link_libraries(cugeo_geometry_cuda_late_h2d_copies PRIVATE CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support)
  install(FILES tests/io/late_h2d_copies.cpp cmake/injector-exports.map
    DESTINATION "${CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR}/src")
  install(FILES cmake/LateH2dTests.cmake cmake/RunLateH2d.cmake
    DESTINATION "${CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR}/cmake")
  cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_late_h2d_probe SOURCES tests/io/late_h2d_probe.cu LANGUAGE CUDA
    LINK CUDA::cudart CUDA::cuda_driver cugeo::geometry_cuda_test_support NO_TEST)
  # Both entry points require CUDA 13.2 and driver support. Their link probe
  # must agree with the toolkit version to reject mixed headers/libraries.
  include(CMakePushCheckState)
  include(CheckCXXSourceCompiles)
  unset(CUGEO_GEOMETRY_CUDA_TOOLKIT_HAS_MEMCPY_WITH_ATTRIBUTES CACHE)
  unset(CUGEO_GEOMETRY_CUDA_TOOLKIT_HAS_MEMCPY_WITH_ATTRIBUTES)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_LIBRARIES CUDA::cudart CUDA::cuda_driver)
  check_cxx_source_compiles([=[
#include <cuda.h>
#include <cuda_runtime_api.h>
int main(int argc, char**) {
  if (argc > 1) return cudaMemcpyWithAttributesAsync(nullptr, nullptr, 0, nullptr, nullptr) != cudaSuccess;
  return cuMemcpyWithAttributesAsync(0, 0, 0, nullptr, nullptr) != CUDA_SUCCESS;
}
]=] CUGEO_GEOMETRY_CUDA_TOOLKIT_HAS_MEMCPY_WITH_ATTRIBUTES)
  cmake_pop_check_state()
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.2 AND NOT CUGEO_GEOMETRY_CUDA_TOOLKIT_HAS_MEMCPY_WITH_ATTRIBUTES)
    message(FATAL_ERROR "CUDA ${CUDAToolkit_VERSION} provides cudaMemcpyWithAttributesAsync and "
      "cuMemcpyWithAttributesAsync, but a program using them did not compile and link against "
      "${CUDAToolkit_INCLUDE_DIRS} and ${CUDA_cudart_LIBRARY}; see ${CMAKE_BINARY_DIR}/CMakeFiles/CMakeConfigureLog.yaml "
      "and configure with headers, libraries and flags from one CUDA toolkit (CUDAToolkit_ROOT)")
  endif()
  if(CUDAToolkit_VERSION VERSION_LESS 13.2 AND CUGEO_GEOMETRY_CUDA_TOOLKIT_HAS_MEMCPY_WITH_ATTRIBUTES)
    message(FATAL_ERROR "CUDA ${CUDAToolkit_VERSION} predates cudaMemcpyWithAttributesAsync and "
      "cuMemcpyWithAttributesAsync, but a program using them compiled and linked against "
      "${CUDAToolkit_INCLUDE_DIRS} and ${CUDA_cudart_LIBRARY}; configure with headers and libraries from one "
      "CUDA toolkit (CUDAToolkit_ROOT)")
  endif()
  if(CUGEO_GEOMETRY_CUDA_TOOLKIT_HAS_MEMCPY_WITH_ATTRIBUTES)
    target_compile_definitions(cugeo_geometry_cuda_late_h2d_probe PRIVATE CUGEO_GEOMETRY_CUDA_LATE_H2D_ATTRIBUTE_COPIES=1)
  else()
    target_compile_definitions(cugeo_geometry_cuda_late_h2d_probe PRIVATE CUGEO_GEOMETRY_CUDA_LATE_H2D_ATTRIBUTE_COPIES=0)
  endif()
  include(cmake/LateH2dTests.cmake)
  cugeo_geometry_cuda_late_h2d_test(sdk_late_h2d_probe cugeo_geometry_cuda_late_h2d_probe
    LABELS gpu sdk TIMEOUT 300 ENVIRONMENT "CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_US=50000")
  if(CUGEO_GEOMETRY_CUDA_TOOLKIT_HAS_MEMCPY_WITH_ATTRIBUTES)
    cugeo_geometry_cuda_late_h2d_test(sdk_late_h2d_probe_attributes cugeo_geometry_cuda_late_h2d_probe ARGS --attributes
      SKIP_EXIT 77 LABELS gpu sdk TIMEOUT 300 ENVIRONMENT "CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_US=50000")
  else()
    cugeo_geometry_cuda_add_test(NAME sdk_late_h2d_probe_attributes COMMAND /bin/sh -c
      "echo \"SKIP CUDA ${CUDAToolkit_VERSION} is before 13.2, which adds cudaMemcpyWithAttributesAsync and cuMemcpyWithAttributesAsync\" && exit 77"
      LABELS gpu sdk TIMEOUT 60 SKIP_RETURN_CODE 77)
  endif()
  foreach(form cudaMemcpy3DBatchAsync cuMemcpy3DBatchAsync cudaMemcpy_ptds cuGetProcAddress)
    cugeo_geometry_cuda_late_h2d_test(sdk_late_h2d_refuses_${form} cugeo_geometry_cuda_late_h2d_probe
      ARGS --refuse ${form} EXPECT_EXIT 71 LABELS gpu sdk TIMEOUT 120)
  endforeach()
  foreach(late_test geoarrow_import wkb_decode wkb_hex_decode csv_structure decimal_parse wkb_states geojson_decode
                    flatgeobuf_decode wkt_decode geometry_export sdk_geometry_storage sdk_geometry_overlay
                    sdk_region_pair_area_overlay sdk_geometry_overlay_order sdk_makevalid)
    string(REGEX REPLACE "^sdk_" "" late_name "${late_test}")
    cugeo_geometry_cuda_late_h2d_test(sdk_${late_name}_late_h2d cugeo_geometry_cuda_${late_test} LABELS gpu sdk TIMEOUT 300)
  endforeach()
  cugeo_geometry_cuda_late_h2d_test(sdk_validity_fixture_late_h2d cugeo_geometry_cuda_sdk_validity_fixture
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/validity"
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/validity_known_differences.tsv"
    LABELS gpu sdk validity tier:nightly TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_decode_oob TARGET cugeo_geometry_cuda_wkb_decode_oob SANITIZERS memcheck
    LABELS gpu sdk io TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_decode TARGET cugeo_geometry_cuda_wkb_decode SANITIZERS initcheck
    LABELS gpu sdk io TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_functions SANITIZERS initcheck ARGS --centroid-oracle named
    LABELS gpu sdk TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_functions SANITIZERS memcheck synccheck
    ARGS --centroid-oracle named LABELS gpu sdk TIMEOUT 600)
  # Racecheck runs the convex hulls and the other functions in separate
  # entries within the per-entry budget. The merge-tier convex hull entry
  # repeats the hull cases sampled; the nightly entry repeats them in full.
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_functions_convex_hulls_sampled
    TARGET cugeo_geometry_cuda_sdk_geometry_functions SANITIZERS racecheck
    EXTERNAL_DEFECTS racecheck-cub-warpspeed-scan ARGS --convex-hulls --sampled
    LABELS gpu sdk TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_functions_convex_hulls TARGET cugeo_geometry_cuda_sdk_geometry_functions
    SANITIZERS racecheck EXTERNAL_DEFECTS racecheck-cub-warpspeed-scan ARGS --convex-hulls
    LABELS gpu sdk tier:nightly TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_functions SANITIZERS racecheck
    EXTERNAL_DEFECTS racecheck-cub-warpspeed-scan ARGS --centroid-oracle named --no-convex-hulls
    LABELS gpu sdk TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_decode_divergent TARGET cugeo_geometry_cuda_wkb_decode_differential
    SANITIZERS memcheck racecheck synccheck ARGS --divergent LABELS gpu sdk io TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_states TARGET cugeo_geometry_cuda_wkb_states SANITIZERS memcheck racecheck synccheck
    ARGS --small LABELS gpu sdk io TIMEOUT 1800)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_states_admit TARGET cugeo_geometry_cuda_wkb_states SANITIZERS memcheck initcheck
    LEAK_CHECK ARGS --admit --small LABELS gpu sdk io TIMEOUT 1800)
  cugeo_geometry_cuda_add_test(NAME sdk_shapefile_decode_layout TARGET cugeo_geometry_cuda_shapefile_decode_layout
    SANITIZERS memcheck racecheck initcheck ARGS --small LABELS gpu sdk io TIMEOUT 1800)
  # Import racecheck covers CUB scan only; import kernels use no shared/warp collectives.
  cugeo_geometry_cuda_add_test(NAME sdk_geoarrow_import_layout TARGET cugeo_geometry_cuda_geoarrow_import_layout
    SANITIZERS memcheck racecheck initcheck LABELS gpu sdk io TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_export TARGET cugeo_geometry_cuda_geometry_export
    SANITIZERS memcheck initcheck LABELS gpu sdk io TIMEOUT 1800)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_export TARGET cugeo_geometry_cuda_geometry_export
    SANITIZERS racecheck ARGS --sampled LABELS gpu sdk io TIMEOUT 1800)
  set_property(TEST sdk_geoarrow_import_layout_racecheck APPEND PROPERTY LABELS tier:on-demand)
  # Text-scan racecheck covers CUB, not hand-written shared-memory collectives.
  # Hex decode uses a warp vote covered by synccheck.
  set(_text_runs decimal_binary64 2000 text_scan 60000 text_differential 400
    geojson_decode small wkt_read "" wkt_decode "" decimal_parse 3000 wkb_hex_decode 3000 wkb_hex_bridge 3000
    csv_structure 300)
  while(_text_runs)
    list(POP_FRONT _text_runs _text_test _text_argument)
    set(_text_racecheck racecheck)
    if(_text_test STREQUAL "decimal_binary64")
      set(_text_racecheck)
      cugeo_geometry_cuda_add_test(NAME sdk_${_text_test} TARGET cugeo_geometry_cuda_${_text_test}
        SANITIZERS racecheck ARGS ${_text_argument} 8 LABELS gpu sdk io TIMEOUT 1800)
    endif()
    # The CSV structure racecheck scans its random cases in two shares.
    if(_text_test STREQUAL "csv_structure")
      set(_text_racecheck)
      foreach(_share 0 1)
        cugeo_geometry_cuda_add_test(NAME sdk_${_text_test}_${_share} TARGET cugeo_geometry_cuda_${_text_test}
          SANITIZERS racecheck ARGS ${_text_argument} ${_share}/2 LABELS gpu sdk io TIMEOUT 1800)
      endforeach()
    endif()
    cugeo_geometry_cuda_add_test(NAME sdk_${_text_test} TARGET cugeo_geometry_cuda_${_text_test}
      SANITIZERS memcheck ${_text_racecheck} initcheck synccheck LEAK_CHECK ARGS ${_text_argument}
      LABELS gpu sdk io TIMEOUT 1800)
  endwhile()
  set_property(TEST sdk_text_scan_racecheck sdk_wkb_hex_decode_racecheck sdk_wkb_hex_bridge_racecheck
    APPEND PROPERTY LABELS tier:on-demand)
  cugeo_geometry_cuda_add_test(NAME sdk_geojson_read TARGET cugeo_geometry_cuda_geojson_read
    SANITIZERS memcheck initcheck synccheck LEAK_CHECK ARGS small LABELS gpu sdk io TIMEOUT 1800)
  cugeo_geometry_cuda_add_test(NAME sdk_geojson_read TARGET cugeo_geometry_cuda_geojson_read
    SANITIZERS racecheck ARGS sampled LABELS gpu sdk io TIMEOUT 1800)
  cugeo_geometry_cuda_add_test(NAME sdk_flatgeobuf_decode_layout TARGET cugeo_geometry_cuda_flatgeobuf_decode_layout
    SANITIZERS memcheck racecheck initcheck ARGS --small LABELS gpu sdk io TIMEOUT 900)
endif()

if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME sdk_filegdb_api TARGET cugeo_geometry_cuda_filegdb_api
    SOURCES examples/filegdb.c LANGUAGE C
    LINK cugeo::geometry_cuda CUDA::cuda_driver LABELS gpu sdk io TIMEOUT 120
    SANITIZERS memcheck initcheck LEAK_CHECK)
  cugeo_geometry_cuda_add_test(NAME sdk_filegdb_api TARGET cugeo_geometry_cuda_filegdb_api LABELS gpu sdk io TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME sdk_filegdb_cpp TARGET cugeo_geometry_cuda_filegdb_cpp
    SOURCES examples/filegdb.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda CUDA::cuda_driver LABELS gpu sdk io TIMEOUT 120)
endif()
