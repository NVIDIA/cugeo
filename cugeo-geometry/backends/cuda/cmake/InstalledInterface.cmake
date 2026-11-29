# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The installed interface: the public headers this package installs and the
# header capabilities they provide. cugeo_geometry_cudaConfig.cmake carries the
# capabilities; cugeo_geometry_cudaHeaders.cmake, written by the install step, carries
# the SHA-256 of each header as installed. A consumer of an installed prefix
# requires a capability with
# find_package(cugeo_geometry_cuda CONFIG REQUIRED COMPONENTS <capability>...), and the
# package refuses a prefix whose SDK headers differ from the installed set.
#
# Each entry is <capability>|<witness>. The witness is a C expression whose
# sizeof is valid after #include "cugeo/geometry/cuda/cuda_interop.h", or the path of
# a CUDA source witness ending in .cu. cugeo_geometry_cuda depends on the C and CUDA
# header capability targets, which compile every witness, so
# no build of the library ships a list naming a capability its headers lack.
set(CUGEO_GEOMETRY_CUDA_HEADER_CAPABILITIES
  "geometry_to_geography_device|&cugeo_geometry_cuda_geometry_to_geography_device"
  "point_geography_distance|CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE + CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID + sizeof(((cugeo_geometry_cuda_cuda_distance_pairs_desc*)0)->distance_mode)"
  "line_geography_distance|CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE + CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID + sizeof(((cugeo_geometry_cuda_cuda_distance_pairs_desc*)0)->distance_mode)"
  "per_pair_geography_distance|CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR + sizeof(((cugeo_geometry_cuda_cuda_distance_pairs_desc*)0)->modes)"
  "nearest_all_minimum|CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM + CUGEO_GEOMETRY_CUDA_NEAREST_HAS_CUTOFF + sizeof(((cugeo_geometry_cuda_point_region_nearest_request*)0)->max_distance)"
  "geometry_perimeter|CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER"
  "geometry_npoints_omit_ring_closures|CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES"
  "geometry_centroid_empty_as_null|CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL"
  "geometry_box_measure|CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX"
  "point_pair_metric_sphere|CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY"
  "ring_classification|cmake/ring_classification_witness.cu"
  "geometry_constructors_device|&cugeo_geometry_cuda_geometry_construct_device"
  "geometry_make_line|&cugeo_geometry_cuda_geometry_make_line_device"
  "contract_digest|&cugeo_geometry_cuda_contract_digest"
  "filegdb_decode|&cugeo_geometry_cuda_geometry_decode_filegdb_device"
  "filegdb_admit_rejected|CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED"
  "wkb_decode_dimensions|CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY"
  "wkb_hex_input|CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX"
  "wkb_explicit_srid|CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID"
  "wkb_admit_rejected|CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED"
  "wkb_row_states|&cugeo_geometry_cuda_geometry_wkb_states_device"
  "selected_relate|sizeof(&cugeo_geometry_cuda_evaluate_selected_relate_device) + sizeof(cugeo_geometry_cuda_relate_request) + sizeof(&cugeo_geometry_cuda_result_copy_relations_host) + sizeof(&cugeo_geometry_cuda_result_export_relate_arrow_device)"
  "selected_region_pairs|&cugeo_geometry_cuda_evaluate_selected_region_pairs_device"
  "wkb_declared_family|((cugeo_geometry_cuda_cuda_wkb_column_desc*)0)->declared_family_mask"
  "geoarrow_declared_type|((cugeo_geometry_cuda_cuda_geometry_export_desc*)0)->geometry_type"
  "geoarrow_stream_ordered|&cugeo_geometry_cuda_stream_failure_status"
  "ewkb_effective_srids|((cugeo_geometry_cuda_cuda_geometry_export_desc*)0)->effective_srids"
  "geometry_export_wkt|((cugeo_geometry_cuda_cuda_geometry_export_desc*)0)->decimal_digits"
  "index_retained_host_bytes|((cugeo_geometry_cuda_index_info*)0)->retained_host_bytes"
  "geometry_storage_evidence|((cugeo_geometry_cuda_cuda_geometry_desc*)0)->family_mask"
  "geometry_wkb_storage|CUGEO_GEOMETRY_CUDA_WKB + CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION + sizeof(((cugeo_geometry_cuda_geometry_desc*)0)->wkb_offsets) + sizeof(((cugeo_geometry_cuda_geometry_desc*)0)->wkb_payload) + sizeof(((cugeo_geometry_cuda_geometry_desc*)0)->wkb_nan_points) + sizeof(((cugeo_geometry_cuda_geometry_info*)0)->wkb_payload_bytes)"
  "region_pairs_device|&cugeo_geometry_cuda_evaluate_region_pairs_device"
  "make_valid_device|&cugeo_geometry_cuda_geometry_make_valid_device"
  "geometry_derive_boundary|CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BOUNDARY + CUGEO_GEOMETRY_CUDA_GEOMETRY_COLLECTION_ROOTS_EMPTY + sizeof(((cugeo_geometry_cuda_geometry_info*)0)->storage_facts)"
  "geometry_derive_unary_union|CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION"
  "geometry_derive_intersects_operand|CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND + CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS"
  "geometry_derive_convex_hull|CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL"
  "collection_extract_device|&cugeo_geometry_cuda_geometry_collection_extract_device"
  "geometry_union_groups|&cugeo_geometry_cuda_geometry_union_groups_device"
  "geometry_collect_groups|&cugeo_geometry_cuda_geometry_collect_groups_device"
  "collection_extract_stream_ordered|((cugeo_geometry_cuda_cuda_geometry_collection_extract_desc*)0)->failure"
  "geoarrow_wkb_stream_ordered|((cugeo_geometry_cuda_cuda_geoarrow_desc*)0)->wkb_payload_bytes"
  "geometry_gather_wkb_mixed|&cugeo_geometry_cuda_geometry_gather_device"
  "geometry_gather_region_layout|CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT"
  "geometry_gather_point_layout|CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT"
  "geometry_relabel_device|&cugeo_geometry_cuda_geometry_relabel_device"
  "geometry_source_label|(CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE | CUGEO_GEOMETRY_CUDA_GEOMETRY_STORAGE_EXPLICIT_SRID)"
  "device_free_memory|&cugeo_geometry_cuda_device_free_memory_get"
  "host_memory|&cugeo_geometry_cuda_host_memory_get")

file(GLOB_RECURSE _cugeo_geometry_cuda_public_headers CONFIGURE_DEPENDS LIST_DIRECTORIES false
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/*")
list(FILTER _cugeo_geometry_cuda_public_headers EXCLUDE REGEX "(^|/)device_arena\\.hpp$")
list(SORT _cugeo_geometry_cuda_public_headers)
list(APPEND _cugeo_geometry_cuda_public_headers "cugeo/geometry/cuda/contract_digest.h")
foreach(_header IN LISTS _cugeo_geometry_cuda_public_headers)
  if(_header MATCHES "[|;\"\\\\$]")
    message(FATAL_ERROR "public header path cannot be listed in the package inventory: ${_header}")
  endif()
  get_filename_component(_directory "${_header}" DIRECTORY)
  if(_header STREQUAL "cugeo/geometry/cuda/contract_digest.h")
    install(FILES "${CUGEO_GEOMETRY_CUDA_GENERATED_INCLUDE}/${_header}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${_directory}")
  else()
    install(FILES "include/${_header}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${_directory}")
  endif()
endforeach()
# Hashes the headers the rules above just installed, so the inventory always
# describes the bytes of this install.
install(CODE "set(_cugeo_geometry_cuda_headers \"${_cugeo_geometry_cuda_public_headers}\")
set(_cugeo_geometry_cuda_include_dir \"${CMAKE_INSTALL_INCLUDEDIR}\")
set(_cugeo_geometry_cuda_package_dir \"${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_geometry_cuda\")
set(_cugeo_geometry_cuda_inventory_name cugeo_geometry_cudaHeaders.cmake)
include(\"${CMAKE_CURRENT_SOURCE_DIR}/cmake/WriteHeaderInventory.cmake\")")

set(CUGEO_GEOMETRY_CUDA_CAPABILITY_NAMES "")
set(_device_witnesses "")
set(_witness "#include \"cugeo/geometry/cuda/cuda_interop.h\"\n")
foreach(_entry IN LISTS CUGEO_GEOMETRY_CUDA_HEADER_CAPABILITIES)
  if(NOT _entry MATCHES "^([a-z0-9_]+)\\|(.+)$")
    message(FATAL_ERROR "malformed header capability entry: ${_entry}")
  endif()
  list(APPEND CUGEO_GEOMETRY_CUDA_CAPABILITY_NAMES "${CMAKE_MATCH_1}")
  set(_capability "${CMAKE_MATCH_1}")
  set(_declaration "${CMAKE_MATCH_2}")
  if(_declaration MATCHES "\\.cu$")
    list(APPEND _device_witnesses "${_declaration}")
  else()
    string(APPEND _witness "_Static_assert(sizeof(${_declaration}) > 0, \"${_capability}\");\n")
  endif()
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/header_capabilities.c" CONTENT "${_witness}" @ONLY)
add_library(cugeo_geometry_cuda_header_capabilities OBJECT "${CMAKE_CURRENT_BINARY_DIR}/header_capabilities.c")
set_target_properties(cugeo_geometry_cuda_header_capabilities PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_include_directories(cugeo_geometry_cuda_header_capabilities PRIVATE "${CUGEO_GEOMETRY_CUDA_GENERATED_INCLUDE}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(cugeo_geometry_cuda_header_capabilities PRIVATE CUDA::cuda_driver)
add_dependencies(cugeo_geometry_cuda cugeo_geometry_cuda_header_capabilities)
if(_device_witnesses)
  add_library(cugeo_geometry_cuda_device_header_capabilities OBJECT ${_device_witnesses})
  target_compile_features(cugeo_geometry_cuda_device_header_capabilities PRIVATE cuda_std_17)
  set_target_properties(cugeo_geometry_cuda_device_header_capabilities PROPERTIES
    CUDA_ARCHITECTURES "${CUGEO_GEOMETRY_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared)
  target_include_directories(cugeo_geometry_cuda_device_header_capabilities PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(cugeo_geometry_cuda_device_header_capabilities PRIVATE ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
  add_dependencies(cugeo_geometry_cuda cugeo_geometry_cuda_device_header_capabilities)
endif()

if(BUILD_TESTING)
  list(JOIN CUGEO_GEOMETRY_CUDA_CAPABILITY_NAMES "|" _capabilities)
  cmake_path(GET CUDAToolkit_BIN_DIR PARENT_PATH _toolkit_root)
  add_test(NAME sdk_installed_interface
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-interface" "-DCONFIG=$<CONFIG>"
      "-DCONSUMER_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/capabilities"
      "-DCAPABILITIES=${_capabilities}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledInterface.cmake")
  set_tests_properties(sdk_installed_interface PROPERTIES LABELS "host;sdk" TIMEOUT 300)
  add_test(NAME sdk_installed_consumers
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-consumers" "-DCONFIG=$<CONFIG>"
      "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CMakeLists.txt"
      "-DCASES=installed_c11|installed_cpp17"
      "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}" "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake")
  set_tests_properties(sdk_installed_consumers PROPERTIES LABELS "gpu;sdk" TIMEOUT 600 RUN_SERIAL TRUE)
  add_test(NAME sdk_installed_ewkb_consumers
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-ewkb" "-DCONFIG=$<CONFIG>"
      "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/ewkb/CMakeLists.txt"
      "-DCASES=installed_ewkb_c|installed_ewkb_cpp|installed_ewkb_families"
      "-DCONFIGURE_ARGS=-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}|-DCMAKE_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER}|-DCMAKE_CUDA_ARCHITECTURES=${CUGEO_GEOMETRY_CUDA_ARCHITECTURES}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}" "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake")
  set_tests_properties(sdk_installed_ewkb_consumers PROPERTIES LABELS "gpu;sdk" TIMEOUT 600 RUN_SERIAL TRUE)
  add_test(NAME sdk_installed_filegdb
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-filegdb" "-DCONFIG=$<CONFIG>"
      "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CMakeLists.txt"
      "-DCASES=installed_filegdb_c|installed_filegdb_cpp"
      "-DCONFIGURE_ARGS=-DCUGEO_GEOMETRY_CUDA_TEST_FILEGDB=ON"
      "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}" "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake")
  set_tests_properties(sdk_installed_filegdb PROPERTIES LABELS "gpu;sdk;io" TIMEOUT 600 RUN_SERIAL TRUE)
  # A cache file preserves the architecture list across the runner's argument lists.
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/installed-architectures.cmake"
    "set(CMAKE_CUDA_ARCHITECTURES \"${CUGEO_GEOMETRY_CUDA_ARCHITECTURES}\" CACHE STRING \"CUDA architecture targets\")\n")
  add_test(NAME sdk_installed_ring_classification
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-ring-classification" "-DCONFIG=$<CONFIG>"
      "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/ring_classification/CMakeLists.txt"
      "-DCASES=installed_ring_classification"
      "-DCONFIGURE_ARGS=-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}|-DCMAKE_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER}|-C|${CMAKE_CURRENT_BINARY_DIR}/installed-architectures.cmake"
      "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}" "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake")
  set_tests_properties(sdk_installed_ring_classification PROPERTIES LABELS "gpu;sdk" TIMEOUT 300 RUN_SERIAL TRUE)
  add_test(NAME sdk_installed_selected_region_pairs
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-selected-region-pairs" "-DCONFIG=$<CONFIG>"
      "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CMakeLists.txt"
      "-DCASES=installed_selected_region_pairs|installed_selected_region_pairs_c11"
      "-DCONFIGURE_ARGS=-DCUGEO_GEOMETRY_CUDA_TEST_SELECTED_REGION_PAIRS=ON|-DCCCL_DIR:PATH=${CCCL_DIR}"
      "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}" "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake")
  set_tests_properties(sdk_installed_selected_region_pairs
    PROPERTIES LABELS "gpu;sdk" TIMEOUT 600 RUN_SERIAL TRUE)
  add_test(NAME sdk_installed_selected_relate
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-selected-relate" "-DCONFIG=$<CONFIG>"
      "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CMakeLists.txt"
      "-DCASES=installed_selected_relate|installed_selected_relate_c11"
      "-DCONFIGURE_ARGS=-DCUGEO_GEOMETRY_CUDA_TEST_SELECTED_RELATE=ON"
      "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}" "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake")
  set_tests_properties(sdk_installed_selected_relate
    PROPERTIES LABELS "gpu;sdk" TIMEOUT 600 RUN_SERIAL TRUE)
  add_test(NAME sdk_installed_boundary
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-boundary" "-DCONFIG=$<CONFIG>"
      "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CMakeLists.txt"
      "-DCASES=installed_boundary" "-DCONFIGURE_ARGS=-DCUGEO_GEOMETRY_CUDA_TEST_BOUNDARY=ON"
      "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}" "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake")
  set_tests_properties(sdk_installed_boundary PROPERTIES LABELS "gpu;sdk;boundary" TIMEOUT 600 RUN_SERIAL TRUE)
  add_test(NAME sdk_installed_unary_union
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-unary-union" "-DCONFIG=$<CONFIG>"
      "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CMakeLists.txt"
      "-DCASES=installed_unary_union" "-DCONFIGURE_ARGS=-DCUGEO_GEOMETRY_CUDA_TEST_UNARY_UNION=ON"
      "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}" "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake")
  set_tests_properties(sdk_installed_unary_union PROPERTIES LABELS "gpu;sdk" TIMEOUT 600 RUN_SERIAL TRUE)
  add_test(NAME sdk_installed_nearest_minimum
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed-nearest-minimum" "-DCONFIG=$<CONFIG>"
      "-DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CMakeLists.txt"
      "-DCASES=installed_nearest_minimum" "-DCONFIGURE_ARGS=-DCUGEO_GEOMETRY_CUDA_TEST_NEAREST_MINIMUM=ON"
      "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}" "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCUDA_TOOLKIT_ROOT=${_toolkit_root}"
      "-DCTEST=${CMAKE_CTEST_COMMAND}" "-DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>" "-DOBJDUMP=${CMAKE_OBJDUMP}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed/CheckInstalledConsumers.cmake")
  set_tests_properties(sdk_installed_nearest_minimum PROPERTIES LABELS "gpu;sdk" TIMEOUT 600 RUN_SERIAL TRUE)
endif()
