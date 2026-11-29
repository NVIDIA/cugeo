# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
project(cugeo_geometry_cuda VERSION 0.1.0 LANGUAGES C CXX CUDA)
find_package(CUDAToolkit 13.0 REQUIRED)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
include(cmake/CudaArchitectures.cmake)
cugeo_geometry_cuda_default_architectures(CUGEO_GEOMETRY_CUDA_ARCHITECTURES)
include(cmake/Dependencies.cmake)
include(cmake/ContractDigest.cmake)
cugeo_geometry_cuda_contract_digest("${CMAKE_CURRENT_SOURCE_DIR}" CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST _contract_inputs)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_contract_inputs})
set(CUGEO_GEOMETRY_CUDA_GENERATED_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/generated")
configure_file(cmake/contract_digest.h.in "${CUGEO_GEOMETRY_CUDA_GENERATED_INCLUDE}/cugeo/geometry/cuda/contract_digest.h" @ONLY)
include_directories("${CUGEO_GEOMETRY_CUDA_GENERATED_INCLUDE}")
add_library(cugeo_geometry_cuda SHARED "${CMAKE_CURRENT_BINARY_DIR}/identity.cpp")
add_library(cugeo::geometry_cuda ALIAS cugeo_geometry_cuda)
target_compile_features(cugeo_geometry_cuda PRIVATE cxx_std_17 cuda_std_17)
target_include_directories(cugeo_geometry_cuda PUBLIC
  $<BUILD_INTERFACE:${CUGEO_GEOMETRY_CUDA_GENERATED_INCLUDE}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(cugeo_geometry_cuda PRIVATE CUDA::cuda_driver CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
set_target_properties(cugeo_geometry_cuda PROPERTIES CUDA_ARCHITECTURES "${CUGEO_GEOMETRY_CUDA_ARCHITECTURES}"
  CUDA_RUNTIME_LIBRARY Shared OUTPUT_NAME cugeo_geometry_cuda EXPORT_NAME geometry_cuda
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
target_compile_options(cugeo_geometry_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true;-lineinfo;-Xptxas=-v>)
if(UNIX AND NOT APPLE)
  target_link_options(cugeo_geometry_cuda PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map")
  set_property(TARGET cugeo_geometry_cuda APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map")
  # dlclose must not unmap the SDK: CUDA 13.1's shared runtime keeps stale
  # registrations for never-used kernels of an unloaded image. Link-time layer
  # of the design in README.md "Image residency" (load-time layer:
  # cugeo_geometry_cuda::open_resident_image); tests/host/dso_residency.cpp checks it.
  target_link_options(cugeo_geometry_cuda PRIVATE "LINKER:-z,nodelete")
endif()
# The properties, besides include directories, definitions and options, that
# decide how cugeo_geometry_cuda compiles a source.
set(CUGEO_GEOMETRY_CUDA_BUILD_PROPERTIES COMPILE_FEATURES C_STANDARD CXX_STANDARD CUDA_STANDARD
  C_STANDARD_REQUIRED CXX_STANDARD_REQUIRED CUDA_STANDARD_REQUIRED C_EXTENSIONS CXX_EXTENSIONS CUDA_EXTENSIONS CUDA_ARCHITECTURES CUDA_RUNTIME_LIBRARY
  POSITION_INDEPENDENT_CODE C_VISIBILITY_PRESET CXX_VISIBILITY_PRESET CUDA_VISIBILITY_PRESET
  VISIBILITY_INLINES_HIDDEN)
# Gives target cugeo_geometry_cuda's value of each named property, unset where
# cugeo_geometry_cuda leaves it unset.
function(cugeo_geometry_cuda_copy_properties target)
  foreach(_property IN LISTS ARGN)
    get_target_property(_value cugeo_geometry_cuda ${_property})
    if(_value STREQUAL "_value-NOTFOUND")
      set_property(TARGET ${target} PROPERTY ${_property})
    else()
      set_property(TARGET ${target} PROPERTY ${_property} "${_value}")
    endif()
  endforeach()
endfunction()
# Gives target cugeo_geometry_cuda's build properties once configure has set them all.
function(cugeo_geometry_cuda_follow_properties target)
  set_property(GLOBAL APPEND PROPERTY CUGEO_GEOMETRY_CUDA_FOLLOWERS ${target})
endfunction()
function(cugeo_geometry_cuda_copy_to_followers)
  get_property(_targets GLOBAL PROPERTY CUGEO_GEOMETRY_CUDA_FOLLOWERS)
  foreach(_target IN LISTS _targets)
    cugeo_geometry_cuda_copy_properties(${_target} ${CUGEO_GEOMETRY_CUDA_BUILD_PROPERTIES})
  endforeach()
endfunction()
cmake_language(DEFER CALL cugeo_geometry_cuda_copy_to_followers)
# Compiles SDK sources once, with cugeo_geometry_cuda's compile settings, into an
# OBJECT library linked into the SDK. A test that drives their internal entry
# points links these objects, so it runs the code the SDK ships.
function(cugeo_geometry_cuda_objects name)
  add_library(${name} OBJECT ${ARGN})
  cugeo_geometry_cuda_follow_properties(${name})
  target_include_directories(${name} PRIVATE "$<TARGET_PROPERTY:cugeo_geometry_cuda,INCLUDE_DIRECTORIES>")
  target_compile_definitions(${name} PRIVATE cugeo_geometry_cuda_EXPORTS "$<TARGET_PROPERTY:cugeo_geometry_cuda,COMPILE_DEFINITIONS>")
  target_compile_options(${name} PRIVATE "$<TARGET_PROPERTY:cugeo_geometry_cuda,COMPILE_OPTIONS>")
  target_link_libraries(${name} PRIVATE "$<TARGET_PROPERTY:cugeo_geometry_cuda,LINK_LIBRARIES>" ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
  target_sources(cugeo_geometry_cuda PRIVATE $<TARGET_OBJECTS:${name}>)
endfunction()
# Preparation reduces the box facts candidate selection reads
# (src/device/region_pair_facts.h), so the query objects carry the reduction.
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_query_objects src/runtime/query.cu src/device/region_pair_facts.cu)
# The SDK's free-memory reading, which the query objects and the providers use.
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_free_memory_objects src/runtime/device_free_memory.cpp src/runtime/host_meminfo.cpp)
if(BUILD_TESTING)
  include(cmake/ComputeSanitizer.cmake)
endif()
include(cmake/TestRegistration.cmake)
include(cmake/TestSupportTargets.cmake)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SdkTargets.cmake")
  include(cmake/SdkTargets.cmake)
endif()
include(cmake/PrimitivesTargets.cmake)
include(cmake/CurveCodeTargets.cmake)
include(cmake/RegionLayoutTargets.cmake)
include(cmake/PreparationTargets.cmake)
include(cmake/IndexTargets.cmake)
include(cmake/RegionPredicateTargets.cmake)
include(cmake/BufferTargets.cmake)
if(BUILD_TESTING)
  add_executable(cugeo_geometry_cuda_cccl_probe tests/host/cccl_probe.cu)
  set_target_properties(cugeo_geometry_cuda_cccl_probe PROPERTIES CUDA_ARCHITECTURES "${CUGEO_GEOMETRY_CUDA_ARCHITECTURES}" CUDA_STANDARD 17 CUDA_RUNTIME_LIBRARY Shared)
  target_link_libraries(cugeo_geometry_cuda_cccl_probe PRIVATE CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
  add_test(NAME cugeo_geometry_cuda_cccl_probe COMMAND cugeo_geometry_cuda_cccl_probe)
  set_tests_properties(cugeo_geometry_cuda_cccl_probe PROPERTIES LABELS "gpu;dependency" TIMEOUT 60 RUN_SERIAL TRUE)
  include(cmake/CudaLibrariesTest.cmake)
  cugeo_geometry_cuda_add_cuda_libraries_test(cugeo_geometry_cuda_cuda_libraries
    $<TARGET_FILE:cugeo_geometry_cuda_cccl_probe> $<TARGET_FILE:cugeo_geometry_cuda>)
  add_test(NAME cugeo_geometry_cuda_cuda_libraries_cases COMMAND "${CMAKE_COMMAND}"
    -DCHECK=${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_cuda_libraries.cmake
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cuda-libraries-cases
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/host/check_cuda_libraries_cases.cmake)
  set_tests_properties(cugeo_geometry_cuda_cuda_libraries_cases PROPERTIES LABELS "gpu;dependency" TIMEOUT 60)
  # Free device memory is queried only through src/runtime/device_free_memory.cpp.
  add_test(NAME cugeo_geometry_cuda_free_memory_reads COMMAND "${CMAKE_COMMAND}"
    -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/host/free_memory_reads.cmake)
  add_test(NAME cugeo_geometry_cuda_free_memory_reads_cases COMMAND "${CMAKE_COMMAND}"
    -DCHECK=${CMAKE_CURRENT_SOURCE_DIR}/tests/host/free_memory_reads.cmake
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/free-memory-reads-cases
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/host/free_memory_reads_cases.cmake)
  set_tests_properties(cugeo_geometry_cuda_free_memory_reads cugeo_geometry_cuda_free_memory_reads_cases
    PROPERTIES LABELS "host;source" TIMEOUT 60)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(NAME cugeo_geometry_cuda_export_surface COMMAND "${CMAKE_COMMAND}"
      -DNM=${CMAKE_NM} -DLIBRARY=$<TARGET_FILE:cugeo_geometry_cuda>
      -DINCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/host/export_surface.cmake)
    set_tests_properties(cugeo_geometry_cuda_export_surface PROPERTIES LABELS "host;abi" TIMEOUT 60)
    # Deliberately not linked to CUDA: the probe must observe the SDK image's
    # own runtime dependency, not one it pinned itself.
    add_executable(cugeo_geometry_cuda_dso_residency tests/host/dso_residency.cpp)
    target_compile_features(cugeo_geometry_cuda_dso_residency PRIVATE cxx_std_17)
    target_link_libraries(cugeo_geometry_cuda_dso_residency PRIVATE ${CMAKE_DL_LIBS})
    add_dependencies(cugeo_geometry_cuda_dso_residency cugeo_geometry_cuda)
    add_test(NAME cugeo_geometry_cuda_dso_residency COMMAND cugeo_geometry_cuda_dso_residency "$<TARGET_FILE:cugeo_geometry_cuda>")
    set_tests_properties(cugeo_geometry_cuda_dso_residency PROPERTIES LABELS "dependency" TIMEOUT 60)
  endif()
endif()
include(cmake/MetadataTargets.cmake)
include(cmake/ConstructorTargets.cmake)
include(cmake/WkbOperandTargets.cmake)
include(cmake/WkbPrivateTargets.cmake)
include(cmake/HostAllocatorTargets.cmake)
include(cmake/IndexVariantTargets.cmake)
include(cmake/Identity.cmake)
install(TARGETS cugeo_geometry_cuda EXPORT CugeoGeometryCudaTargets LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
include(cmake/InstalledInterface.cmake)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/contract.json" "${CMAKE_CURRENT_BINARY_DIR}/build-manifest.json"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/cugeo-geometry-cuda")
install(DIRECTORY third_party/ DESTINATION "${CMAKE_INSTALL_DATADIR}/cugeo-geometry-cuda/third_party")
install(DIRECTORY contracts/ DESTINATION "${CMAKE_INSTALL_DATADIR}/cugeo-geometry-cuda/contracts")
install(FILES README.md LICENSE NOTICE DESTINATION "${CMAKE_INSTALL_DATADIR}/cugeo-geometry-cuda")
configure_package_config_file(cmake/CugeoGeometryCudaConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudaConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_geometry_cuda"
  PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudaConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(EXPORT CugeoGeometryCudaTargets NAMESPACE cugeo:: DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_geometry_cuda")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudaConfig.cmake" "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudaConfigVersion.cmake"
  cmake/CcclHeaderDigest.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_geometry_cuda")

include(cmake/TestTiers.cmake)
spatial_assign_test_tiers("${CMAKE_CURRENT_SOURCE_DIR}")
spatial_require_cccl_targets("${CMAKE_CURRENT_SOURCE_DIR}")
set(_registered_sources_directories)
set(_unregistered_sources)
if(BUILD_TESTING)
  list(APPEND _registered_sources_directories tests/sdk tests/index)
  # Compiled by tests/installed against the installed package, not by this build.
  list(APPEND _unregistered_sources tests/sdk/selected_region_pairs_abi.c)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Registered by Linux-only registration files.
    list(APPEND _unregistered_sources tests/sdk/contract_digest.c tests/sdk/device_allocator.cpp
      tests/sdk/host_allocator_preload.cpp)
  endif()
  if(NOT CUGEO_GEOMETRY_CUDA_GEOMETRY_PROJECT)
    # Registered only inside the cugeo-geometry project, whose fixtures it reads.
    list(APPEND _unregistered_sources tests/sdk/geography_wkb.cpp)
  endif()
endif()
if(CUGEO_GEOMETRY_CUDA_BUILD_EXAMPLES)
  list(APPEND _registered_sources_directories examples)
  if(NOT BUILD_TESTING)
    # Targets of IoTargets.cmake, which builds them only with BUILD_TESTING.
    list(APPEND _unregistered_sources examples/filegdb.c examples/filegdb.cpp)
  endif()
endif()
if(_registered_sources_directories)
  cugeo_geometry_cuda_require_registered_sources(${_registered_sources_directories} EXEMPT ${_unregistered_sources})
endif()
if(BUILD_TESTING)
  cugeo_geometry_cuda_sanitizer_skips("${CMAKE_CURRENT_SOURCE_DIR}")
endif()
