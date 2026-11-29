# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(cugeo_geometry_cudf_interop VERSION 0.1.0 LANGUAGES CXX)
option(CUGEO_GEOMETRY_CUDF_INTEROP_BUILD_TESTS "Build the cudf-interop checks" ${PROJECT_IS_TOP_LEVEL})
option(CUGEO_GEOMETRY_CUDF_INTEROP_INSTALL "Install the library, headers and CMake package" ${PROJECT_IS_TOP_LEVEL})
option(CUGEO_GEOMETRY_CUDF_INTEROP_WITH_CUGEO_PROJ
  "Build cugeo::geometry_cudf_interop_coordinates, the cugeo-proj coordinate operations, over the installed cugeo::proj" OFF)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(cmake/CudfApi.cmake)
find_package(CUDAToolkit 13 REQUIRED)
# A consumer that already found an installed cuDF or SDK keeps its packages.
if(NOT TARGET cudf::cudf)
  find_package(cudf CONFIG REQUIRED)
endif()
# geometry_export declares the GeoArrow type, enqueues stream-ordered WKB
# exports and exports WKT; the checks use the SDK's shared test support
# (cugeo::geometry_cuda_test_support).
set(_cugeo_geometry_cudf_interop_sdk_components contract_digest geoarrow_declared_type geoarrow_stream_ordered
  geometry_export_wkt geometry_wkb_storage geometry_constructors_device ewkb_effective_srids)
if(CUGEO_GEOMETRY_CUDF_INTEROP_BUILD_TESTS)
  list(APPEND _cugeo_geometry_cudf_interop_sdk_components test_support)
endif()
find_package(cugeo_geometry_cuda CONFIG REQUIRED COMPONENTS ${_cugeo_geometry_cudf_interop_sdk_components})
cugeo_geometry_cudf_interop_check_cudf()
add_library(cugeo_geometry_cudf_interop STATIC
  src/runtime/identity.cpp src/runtime/resource.cpp src/runtime/session.cpp src/runtime/stream.cpp
  src/interop/bytes.cpp src/interop/columns.cpp src/interop/geometry_export.cpp src/interop/pairs.cpp
  src/interop/wkb.cpp src/interop/construct.cpp)
add_library(cugeo::geometry_cudf_interop ALIAS cugeo_geometry_cudf_interop)
# The failure class of each SDK status, generated from the SDK header and its
# status-class table by tools/abi_mirrors.py, which writes the depfile.
find_package(Python3 3.12 COMPONENTS Interpreter REQUIRED)
set(_cugeo_geometry_cudf_interop_generated "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
set(_cugeo_geometry_cudf_interop_status_classes
  "${_cugeo_geometry_cudf_interop_generated}/cugeo/geometry/cudf_interop/contracts/status_classes.hpp")
add_custom_command(OUTPUT "${_cugeo_geometry_cudf_interop_status_classes}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/abi_mirrors.py"
    "${_cugeo_geometry_cudf_interop_generated}" cugeo/geometry/cudf_interop/contracts/status_classes.hpp
    --depfile "${_cugeo_geometry_cudf_interop_generated}/status_classes.d"
  DEPFILE "${_cugeo_geometry_cudf_interop_generated}/status_classes.d"
  COMMENT "Generating cugeo/geometry/cudf_interop/contracts/status_classes.hpp" VERBATIM)
add_custom_target(cugeo_geometry_cudf_interop_status_classes DEPENDS "${_cugeo_geometry_cudf_interop_status_classes}")
add_dependencies(cugeo_geometry_cudf_interop cugeo_geometry_cudf_interop_status_classes)
target_include_directories(cugeo_geometry_cudf_interop PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${_cugeo_geometry_cudf_interop_generated}>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_features(cugeo_geometry_cudf_interop PUBLIC cxx_std_20)
target_compile_definitions(cugeo_geometry_cudf_interop PRIVATE
  CUGEO_GEOMETRY_CUDF_INTEROP_NULL_COUNT_RESOURCE=${CUGEO_GEOMETRY_CUDF_INTEROP_NULL_COUNT_RESOURCE})
target_compile_options(cugeo_geometry_cudf_interop PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror>)
set_target_properties(cugeo_geometry_cudf_interop PROPERTIES POSITION_INDEPENDENT_CODE YES
  EXPORT_NAME geometry_cudf_interop)
target_link_libraries(cugeo_geometry_cudf_interop PUBLIC cudf::cudf cugeo::geometry_cuda
  CUDA::cuda_driver CUDA::cudart)

if(CUGEO_GEOMETRY_CUDF_INTEROP_WITH_CUGEO_PROJ)
  if(NOT TARGET cugeo::proj)
    find_package(cugeo_proj CONFIG REQUIRED)
  endif()
  add_library(cugeo_geometry_cudf_interop_coordinates STATIC src/runtime/coordinate_operation.cpp)
  add_library(cugeo::geometry_cudf_interop_coordinates ALIAS cugeo_geometry_cudf_interop_coordinates)
  target_include_directories(cugeo_geometry_cudf_interop_coordinates PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
  target_compile_features(cugeo_geometry_cudf_interop_coordinates PUBLIC cxx_std_20)
  target_compile_options(cugeo_geometry_cudf_interop_coordinates PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror>)
  set_target_properties(cugeo_geometry_cudf_interop_coordinates PROPERTIES POSITION_INDEPENDENT_CODE YES
    EXPORT_NAME geometry_cudf_interop_coordinates)
  target_link_libraries(cugeo_geometry_cudf_interop_coordinates PUBLIC rmm::rmm CUDA::cuda_driver
    PRIVATE cugeo::proj)
endif()

if(CUGEO_GEOMETRY_CUDF_INTEROP_INSTALL)
  set(CUGEO_GEOMETRY_CUDF_INTEROP_PACKAGE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_geometry_cudf_interop")
  install(TARGETS cugeo_geometry_cudf_interop EXPORT cugeo_geometry_cudf_interop_targets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  if(CUGEO_GEOMETRY_CUDF_INTEROP_WITH_CUGEO_PROJ)
    install(TARGETS cugeo_geometry_cudf_interop_coordinates EXPORT cugeo_geometry_cudf_interop_targets
      ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  endif()
  install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(FILES "${_cugeo_geometry_cudf_interop_status_classes}"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cugeo/geometry/cudf_interop/contracts")
  install(EXPORT cugeo_geometry_cudf_interop_targets NAMESPACE cugeo::
    FILE cugeo_geometry_cudf_interop-targets.cmake DESTINATION "${CUGEO_GEOMETRY_CUDF_INTEROP_PACKAGE_DIR}")
  configure_package_config_file(cmake/cugeo_geometry_cudf_interop-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudf_interop-config.cmake"
    INSTALL_DESTINATION "${CUGEO_GEOMETRY_CUDF_INTEROP_PACKAGE_DIR}")
  write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudf_interop-config-version.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudf_interop-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudf_interop-config-version.cmake"
    cmake/CudfApi.cmake DESTINATION "${CUGEO_GEOMETRY_CUDF_INTEROP_PACKAGE_DIR}")
endif()

if(CUGEO_GEOMETRY_CUDF_INTEROP_BUILD_TESTS)
  enable_testing()
  get_filename_component(CUGEO_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
  if(NOT TARGET cugeo::geometry_cuda_test_support)
    message(FATAL_ERROR "the cudf-interop checks need cugeo::geometry_cuda_test_support: "
      "use an SDK built and installed with BUILD_TESTING")
  endif()
  # Shared cuDF/RMM-level test support (tests/support/): fakes and resources
  # the checks of cudf-interop and of its consumers share.
  add_library(cugeo_geometry_cudf_interop_test_support INTERFACE)
  add_library(cugeo::geometry_cudf_interop_test_support ALIAS cugeo_geometry_cudf_interop_test_support)
  target_include_directories(cugeo_geometry_cudf_interop_test_support INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/support")
  target_link_libraries(cugeo_geometry_cudf_interop_test_support INTERFACE
    cugeo::geometry_cudf_interop cugeo::geometry_cuda_test_support)
  # Tier: every merge. CPU only.
  add_test(NAME cugeo_geometry_cudf_interop_layers
    COMMAND "${Python3_EXECUTABLE}" "${CUGEO_REPO_ROOT}/tools/adapter_layers.py"
    --root "${CMAKE_CURRENT_SOURCE_DIR}")
  # Tier: every merge. CPU only: failure classes, the lifecycle owners over
  # fake operation tables, and identity minting.
  foreach(check failure lifecycle identity)
    add_executable(cugeo_geometry_cudf_interop_${check}_test tests/${check}_test.cpp)
    target_link_libraries(cugeo_geometry_cudf_interop_${check}_test PRIVATE cugeo::geometry_cudf_interop_test_support)
    target_compile_options(cugeo_geometry_cudf_interop_${check}_test PRIVATE
      $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror>)
    add_test(NAME cudf_interop_${check} COMMAND cugeo_geometry_cudf_interop_${check}_test)
    set_tests_properties(cudf_interop_${check} PROPERTIES TIMEOUT 60 ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
  endforeach()
  # Tier: every merge. A separate process guarantees uninitialized retention.
  add_test(NAME cugeo_geometry_cudf_interop_lifecycle_first_use
    COMMAND cugeo_geometry_cudf_interop_lifecycle_test --retainer-first-use)
  set_tests_properties(cugeo_geometry_cudf_interop_lifecycle_first_use PROPERTIES
    TIMEOUT 60 ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
  # Tier: every merge. Self-tests of tests/support: the lifecycle fakes on the
  # CPU, CountingResource on one GPU.
  foreach(check lifecycle_fakes counting_resource)
    add_executable(cugeo_geometry_cudf_interop_${check}_test tests/support/${check}_test.cpp)
    target_link_libraries(cugeo_geometry_cudf_interop_${check}_test PRIVATE cugeo::geometry_cudf_interop_test_support)
    target_compile_options(cugeo_geometry_cudf_interop_${check}_test PRIVATE
      $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror>)
    add_test(NAME cudf_interop_${check} COMMAND cugeo_geometry_cudf_interop_${check}_test)
  endforeach()
  set_tests_properties(cudf_interop_lifecycle_fakes PROPERTIES TIMEOUT 60 ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
  add_executable(cugeo_geometry_cudf_interop_session_contract_test tests/session_contract_test.cpp)
  target_link_libraries(cugeo_geometry_cudf_interop_session_contract_test PRIVATE cugeo::geometry_cudf_interop)
  foreach(_contract_case null wrong matching)
    add_test(NAME cugeo_geometry_cudf_interop_session_contract_${_contract_case}
      COMMAND cugeo_geometry_cudf_interop_session_contract_test ${_contract_case})
    set_tests_properties(cugeo_geometry_cudf_interop_session_contract_${_contract_case} PROPERTIES
      TIMEOUT 60 ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
  endforeach()
  set_tests_properties(cudf_interop_counting_resource PROPERTIES LABELS gpu TIMEOUT 120)
  # Tier: every merge. One GPU: the self-test of tests/support/late_h2d_cudf.cpp
  # under the SDK's late host-to-device write library, and the runner's
  # refusal of a run in which the shim forwarded no copy.
  include(tests/support/LateH2dCudf.cmake)
  cugeo_geometry_cudf_interop_late_h2d_cudf(cugeo_geometry_cudf_interop_late_h2d_cudf)
  add_executable(cugeo_geometry_cudf_interop_late_h2d_cudf_test tests/support/late_h2d_cudf_test.cpp)
  target_link_libraries(cugeo_geometry_cudf_interop_late_h2d_cudf_test PRIVATE cugeo::geometry_cudf_interop_test_support)
  target_compile_options(cugeo_geometry_cudf_interop_late_h2d_cudf_test PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror>)
  cugeo_geometry_cuda_late_h2d_test(cugeo_geometry_cudf_interop_late_h2d_cudf cugeo_geometry_cudf_interop_late_h2d_cudf_test
    FORWARDER cugeo_geometry_cudf_interop_late_h2d_cudf FORWARDED libcudf LABELS gpu TIMEOUT 120)
  cugeo_geometry_cuda_late_h2d_test(cugeo_geometry_cudf_interop_late_h2d_cudf_unforwarded cugeo_geometry_cudf_interop_late_h2d_cudf_test
    ARGS --device-only FORWARDER cugeo_geometry_cudf_interop_late_h2d_cudf FORWARDED libcudf LABELS gpu TIMEOUT 120)
  set_tests_properties(cugeo_geometry_cudf_interop_late_h2d_cudf_unforwarded PROPERTIES
    PASS_REGULAR_EXPRESSION "no copy forwarded from libcudf was delayed")
  # Tier: every merge. CPU only: session_options initializers that must not
  # compile.
  add_test(NAME cugeo_geometry_cudf_interop_session_options_compile
    COMMAND "${CMAKE_COMMAND}" "-DCXX=${CMAKE_CXX_COMPILER}"
      "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/session_options_compile.cpp"
      "-DINCLUDES=${CMAKE_CURRENT_SOURCE_DIR}/include|$<JOIN:$<TARGET_PROPERTY:cugeo::geometry_cuda,INTERFACE_INCLUDE_DIRECTORIES>,|>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/session_options_compile.cmake")
  set_tests_properties(cugeo_geometry_cudf_interop_session_options_compile PROPERTIES TIMEOUT 120)
  # Tier: every merge. One GPU. Buffer and stream checks also follow the
  # AGENTS.md sanitizer validation gate; intentional Driver errors run ordinarily.
  foreach(check bytes wkb_column pair_gather stream_order driver_status)
    add_executable(cugeo_geometry_cudf_interop_${check}_test tests/${check}_test.cpp)
    target_link_libraries(cugeo_geometry_cudf_interop_${check}_test PRIVATE cugeo::geometry_cudf_interop_test_support)
    target_compile_options(cugeo_geometry_cudf_interop_${check}_test PRIVATE
      $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror>)
    add_test(NAME cudf_interop_${check} COMMAND cugeo_geometry_cudf_interop_${check}_test)
    set_tests_properties(cudf_interop_${check} PROPERTIES LABELS gpu TIMEOUT 120)
  endforeach()
  # Tier: every merge. One GPU: initcheck of the WKB column and pair-gather
  # tests, Host API checks included, so a byte libcudf reads from an SDK
  # export's buffers, such as the padding of a validity bitmap libcudf reads
  # in 64-byte blocks, fails them unless the SDK wrote it. librmm and libcudf
  # copy with cudaMemcpyBatchAsync on non-default streams, whose writes
  # compute-sanitizer records from 2026.3 on, so the entries need 2026.3.
  # initcheck misses writes to device memory while another process uses the
  # GPU: libcudf's count_set_bits_kernel then reads, as uninitialized, the
  # device pointer array batch_count_set_bits filled. The label whole-gpu
  # runs these entries with the GPU to themselves (README.md, "Sanitizer
  # checks").
  include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda/cmake/ComputeSanitizer.cmake")
  cugeo_geometry_cuda_sanitizer_command(cugeo_geometry_cudf_interop_initcheck_command MIN_VERSION 2026.3)
  foreach(check wkb_column pair_gather)
    add_test(NAME cudf_interop_${check}_initcheck
      COMMAND ${cugeo_geometry_cudf_interop_initcheck_command} --tool initcheck --error-exitcode 9
              $<TARGET_FILE:cugeo_geometry_cudf_interop_${check}_test>)
    set_tests_properties(cudf_interop_${check}_initcheck PROPERTIES LABELS "gpu;sanitizer;whole-gpu"
      RUN_SERIAL TRUE TIMEOUT 600)
    if(cugeo_geometry_cudf_interop_initcheck_command_SKIPS)
      set_tests_properties(cudf_interop_${check}_initcheck PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endforeach()
  if(CUGEO_GEOMETRY_CUDF_INTEROP_INSTALL)
    # Tier: every merge. CPU only: installs this build into a scratch prefix,
    # then configures, builds and runs tests/package_consumer against it with
    # find_package(cugeo_geometry_cudf_interop).
    set(package_root "${CMAKE_CURRENT_BINARY_DIR}/package-check")
    get_filename_component(cuda_root "${CUDAToolkit_BIN_DIR}" DIRECTORY)
    add_test(NAME cugeo_geometry_cudf_interop_package_install
      COMMAND "${CMAKE_COMMAND}" --install "${CMAKE_BINARY_DIR}" --prefix "${package_root}/prefix")
    set_tests_properties(cugeo_geometry_cudf_interop_package_install PROPERTIES LABELS package
      FIXTURES_SETUP cugeo_geometry_cudf_interop_package)
    add_test(NAME cugeo_geometry_cudf_interop_package_consumer
      COMMAND "${CMAKE_CTEST_COMMAND}" --build-and-test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/package_consumer" "${package_root}/consumer"
        --build-generator "${CMAKE_GENERATOR}" --build-makeprogram "${CMAKE_MAKE_PROGRAM}"
        --build-options
          "-DCMAKE_PREFIX_PATH=${package_root}/prefix;${CMAKE_PREFIX_PATH}"
          "-Dcudf_DIR=${cudf_DIR}" "-Dcugeo_geometry_cuda_DIR=${cugeo_geometry_cuda_DIR}"
          "-DCUDAToolkit_ROOT=${cuda_root}"
          "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
          "-DCMAKE_EXE_LINKER_FLAGS=${CMAKE_EXE_LINKER_FLAGS}"
          "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
        --test-command cugeo_geometry_cudf_interop_package_consumer)
    set_tests_properties(cugeo_geometry_cudf_interop_package_consumer PROPERTIES LABELS package TIMEOUT 600
      FIXTURES_REQUIRED cugeo_geometry_cudf_interop_package)
    # Tier: every merge where a second RAPIDS series is installed. The
    # consumer must fail to configure, naming the recorded series, when only
    # libcudf and RMM of another series are on its search path; CMake's own
    # install prefix, which may hold a RAPIDS env, is left off that path.
    set(CUGEO_GEOMETRY_CUDF_INTEROP_MISMATCHED_PREFIX "" CACHE STRING
      "Prefixes holding libcudf and RMM of another series, for the package mismatch check")
    if(CUGEO_GEOMETRY_CUDF_INTEROP_MISMATCHED_PREFIX)
      # CMake wraps the package's reason at spaces.
      string(REPLACE " " "[ \n]+" mismatch_reason
        "was built against libcudf ${CUGEO_GEOMETRY_CUDF_INTEROP_CUDF_SERIES} and RMM ${CUGEO_GEOMETRY_CUDF_INTEROP_RMM_SERIES} and links only with")
      add_test(NAME cugeo_geometry_cudf_interop_package_mismatch
        COMMAND "${CMAKE_COMMAND}" --fresh -S "${CMAKE_CURRENT_SOURCE_DIR}/tests/package_consumer"
          -B "${package_root}/mismatch" -G "${CMAKE_GENERATOR}"
          "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}" "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
          "-DCMAKE_PREFIX_PATH=${package_root}/prefix;${CUGEO_GEOMETRY_CUDF_INTEROP_MISMATCHED_PREFIX}"
          "-Dcugeo_geometry_cuda_DIR=${cugeo_geometry_cuda_DIR}" "-DCUDAToolkit_ROOT=${cuda_root}"
          -DCMAKE_FIND_USE_CMAKE_SYSTEM_PATH=OFF -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
          -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF)
      set_tests_properties(cugeo_geometry_cudf_interop_package_mismatch PROPERTIES LABELS package TIMEOUT 600
        FIXTURES_REQUIRED cugeo_geometry_cudf_interop_package
        PASS_REGULAR_EXPRESSION "${mismatch_reason}")
    endif()
  endif()
  include("${CUGEO_REPO_ROOT}/backends/cuda/cmake/TestTiers.cmake")
  spatial_assign_test_tiers("${CMAKE_CURRENT_SOURCE_DIR}")
endif()
