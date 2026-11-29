# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared native test support: the header-only helpers of tests/support/ (the
# stream gate, the fault-seam lookups, the copy recorder, the lease fake, the
# SDK setup helpers and the pair digest) as the INTERFACE target cugeo::geometry_cuda_test_support, for
# the SDK's tests and, through the installed package, for the tests of every
# component built against an installed SDK. Consumers link the CUDA runtime
# themselves, and the SDK when they include lease.hpp or sdk.hpp.
# copy_recorder.hpp defines CUDA entry points, so one translation unit of an
# executable with ENABLE_EXPORTS includes it.
#
# Only a build with BUILD_TESTING defines and installs it, and everything it
# installs lies under <datadir>/cugeo-geometry-cuda/test-support: the headers in
# include/, their inventory cugeo_geometry_cudaTestSupportHeaders.cmake and the
# exported cugeo_geometry_cudaTestSupportTargets.cmake in cmake/. The rest of the
# install, the package config included, does not depend on BUILD_TESTING, so
# an identity that hashes the SDK prefix without that directory
# (CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED in tools/native/source_inventory.py) does
# not either. The package component test_support
# (find_package(cugeo_geometry_cuda CONFIG REQUIRED COMPONENTS test_support)) checks
# that inventory and loads the targets file.
set(CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR "${CMAKE_INSTALL_DATADIR}/cugeo-geometry-cuda/test-support")
if(NOT BUILD_TESTING)
  return()
endif()
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/classification/FixtureIdentity.cmake")
cugeo_geometry_cuda_fixture_identity_target("${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/fixture-identity")

add_library(cugeo_geometry_cuda_test_support INTERFACE)
add_library(cugeo::geometry_cuda_test_support ALIAS cugeo_geometry_cuda_test_support)
set_target_properties(cugeo_geometry_cuda_test_support PROPERTIES EXPORT_NAME geometry_cuda_test_support)
target_include_directories(cugeo_geometry_cuda_test_support INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/tests/support>
  $<INSTALL_INTERFACE:${CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR}/include>)
target_compile_features(cugeo_geometry_cuda_test_support INTERFACE cxx_std_17)
target_link_libraries(cugeo_geometry_cuda_test_support INTERFACE ${CMAKE_DL_LIBS})

# cugeo_geometry_cuda_fault_injector(<target>): links the preloaded fault library
# <target> with cmake/injector-exports.map, which keeps every C++ (_Z) symbol
# out of its dynamic symbol table, so a preload replaces only the C-linkage
# functions it defines. tools/native/native_suite.py (INJECTORS) names
# the libraries a test may preload.
function(cugeo_geometry_cuda_fault_injector target)
  target_link_options(${target} PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_FUNCTION_LIST_DIR}/injector-exports.map")
  set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/injector-exports.map")
endfunction()

file(GLOB_RECURSE _cugeo_geometry_cuda_test_support_headers CONFIGURE_DEPENDS LIST_DIRECTORIES false
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/tests/support" "${CMAKE_CURRENT_SOURCE_DIR}/tests/support/*.hpp")
list(SORT _cugeo_geometry_cuda_test_support_headers)
foreach(_header IN LISTS _cugeo_geometry_cuda_test_support_headers)
  if(_header MATCHES "[|;\"\\\\$]")
    message(FATAL_ERROR "test support header path cannot be listed in the package inventory: ${_header}")
  endif()
  get_filename_component(_directory "${_header}" DIRECTORY)
  install(FILES "tests/support/${_header}" DESTINATION "${CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR}/include/${_directory}")
endforeach()
install(CODE "set(_cugeo_geometry_cuda_headers \"${_cugeo_geometry_cuda_test_support_headers}\")
set(_cugeo_geometry_cuda_include_dir \"${CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR}/include\")
set(_cugeo_geometry_cuda_package_dir \"${CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR}/cmake\")
set(_cugeo_geometry_cuda_inventory_name cugeo_geometry_cudaTestSupportHeaders.cmake)
include(\"${CMAKE_CURRENT_SOURCE_DIR}/cmake/WriteHeaderInventory.cmake\")")
install(TARGETS cugeo_geometry_cuda_test_support EXPORT CugeoGeometryCudaTestSupportTargets)
install(EXPORT CugeoGeometryCudaTestSupportTargets NAMESPACE cugeo::
  FILE cugeo_geometry_cudaTestSupportTargets.cmake DESTINATION "${CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR}/cmake")

# Tier: every merge. The helpers' own guarantees.
cugeo_geometry_cuda_add_test(NAME sdk_test_support_stream_gate TARGET cugeo_geometry_cuda_test_support_stream_gate
  SOURCES tests/support/stream_gate_test.cpp LINK cugeo::geometry_cuda_test_support CUDA::cudart LABELS gpu sdk TIMEOUT 60)
# copy_recorder.hpp's entry points must be in the executable's dynamic symbols.
cugeo_geometry_cuda_add_test(NAME sdk_test_support_interposer TARGET cugeo_geometry_cuda_test_support_interposer
  SOURCES tests/support/interposer_test.cpp
  LINK cugeo::geometry_cuda_test_support cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  PROPERTIES ENABLE_EXPORTS ON LABELS host sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_test_support_driver_symbol TARGET cugeo_geometry_cuda_test_support_driver_symbol
  SOURCES tests/support/driver_symbol_test.cpp LINK cugeo::geometry_cuda_test_support LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_test_support_lease TARGET cugeo_geometry_cuda_test_support_lease
  SOURCES tests/support/lease_test.cpp INCLUDES include ${CUDAToolkit_INCLUDE_DIRS} LINK cugeo::geometry_cuda_test_support
  LABELS host sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_test_support_pair_digest TARGET cugeo_geometry_cuda_test_support_pair_digest
  SOURCES tests/support/pair_digest_test.cpp LINK cugeo::geometry_cuda_test_support LABELS host sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_test_support_sdk TARGET cugeo_geometry_cuda_test_support_sdk
  SOURCES tests/support/sdk_test.cpp
  LINK cugeo::geometry_cuda_test_support cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_fixture_identity
  SOURCES tests/classification/fixture_identity_test.cpp LANGUAGE CXX
  LINK cugeo_geometry_cuda_fixture_identity LABELS host sdk TIMEOUT 60)

foreach(_family IN ITEMS classification proximity rows)
  cugeo_geometry_cuda_add_test(NAME fixture_empty_${_family} TARGET cugeo_geometry_cuda_sdk_fixture_identity
    ARGS --write-empty ${_family} "${CMAKE_CURRENT_BINARY_DIR}/fixture-identity/empty-${_family}.bin"
    LABELS host sdk TIMEOUT 60)
  set_property(TEST fixture_empty_${_family} PROPERTY FIXTURES_SETUP fixture_empty_${_family})
endforeach()
