# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A package-private measurement executable needs the real hidden Prepared view
# getter. Link the SDK's objects and compile its generated identity source with
# the SDK's compile properties; do not export a benchmark callback or
# substitute a test provider/getter.
option(CUGEO_GEOMETRY_CUDA_BUILD_METADATA_STAGE "Build package-private request metadata stage fixture" OFF)
function(cugeo_geometry_cuda_private_runtime target)
  get_target_property(_metadata_sources cugeo_geometry_cuda SOURCES)
  add_executable(${target} ${ARGN} ${_metadata_sources})
  cugeo_geometry_cuda_copy_properties(${target} INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS)
  cugeo_geometry_cuda_follow_properties(${target})
  # CMake uses PIE for executables even with POSITION_INDEPENDENT_CODE. Match
  # the shared library's final host code generation mode explicitly.
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-fPIC> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>)
  target_compile_definitions(${target} PRIVATE cugeo_geometry_cuda_EXPORTS)
  target_link_libraries(${target} PRIVATE $<TARGET_PROPERTY:cugeo_geometry_cuda,LINK_LIBRARIES> ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
endfunction()
if(CUGEO_GEOMETRY_CUDA_BUILD_METADATA_STAGE)
  cugeo_geometry_cuda_private_runtime(cugeo_geometry_cuda_metadata_stage tests/metadata/stage.cpp tests/metadata/stage_bridge.cpp)
  if(BUILD_TESTING)
    cugeo_geometry_cuda_add_test(NAME sdk_request_metadata_contracts TARGET cugeo_geometry_cuda_metadata_stage ARGS --contracts
      LABELS gpu sdk metadata RUN_SERIAL TIMEOUT 60)
  endif()
endif()

# A private runtime whose provider copies, fences, diagnostics, frees and
# readiness events forward through the SDK's fence-fault owner
# (tests/sdk/fence_faults.cpp, tests/metadata/README.md).
function(cugeo_geometry_cuda_private_fence_runtime target)
  cugeo_geometry_cuda_private_runtime(${target} ${ARGN} tests/sdk/fence_faults.cpp)
  set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
  target_compile_definitions(${target} PRIVATE CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE)
  target_link_libraries(${target} PRIVATE cugeo::geometry_cuda_test_support Threads::Threads)
  foreach(_symbol IN ITEMS cugeo_geometry_cuda_rt_runtime_copy cugeo_geometry_cuda_rt_runtime_stream_sync cugeo_geometry_cuda_rt_query_error cugeo_geometry_cuda_rt_runtime_free
      cuStreamSynchronize cuEventCreate cuEventDestroy_v2 cuEventRecord)
    target_link_options(${target} PRIVATE "LINKER:--wrap=${_symbol}")
  endforeach()
endfunction()

if(BUILD_TESTING)
  cugeo_geometry_cuda_private_fence_runtime(cugeo_geometry_cuda_private_runtime_fault_binding
    tests/metadata/runtime_fault_binding.cpp)
  foreach(_symbol IN ITEMS cudaDeviceGetAttribute cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
      cudaLaunchKernel __cudaLaunchKernel cugeo_geometry_cuda_cpp_wkb_validate
      cugeo_geometry_cuda_cpp_wkb_gather_counts_scan cugeo_geometry_cuda_cpp_wkb_gather_fill)
    target_link_options(cugeo_geometry_cuda_private_runtime_fault_binding PRIVATE "LINKER:--wrap=${_symbol}")
  endforeach()
  target_link_options(cugeo_geometry_cuda_private_runtime_fault_binding PRIVATE
    "LINKER:-Map,${CMAKE_CURRENT_BINARY_DIR}/private-runtime-fault-binding.map")
  cugeo_geometry_cuda_add_test(NAME private_runtime_fault_binding LABELS gpu sdk ownership private-runtime TIMEOUT 60
    RUN_SERIAL)
  cugeo_geometry_cuda_add_test(NAME private_runtime_fault_binding SANITIZERS memcheck LEAK_CHECK
    LABELS gpu sdk ownership private-runtime TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME private_runtime_fault_binding SANITIZERS initcheck ARGS --after-copy
    LABELS gpu sdk ownership private-runtime TIMEOUT 180)
endif()

# The per-row areal unary union's provider helper on the actual runtime
# (contracts/areal-unary-union.md): the retained corpus, lifetime, allocation
# and retirement controls.
if(BUILD_TESTING)
  cugeo_geometry_cuda_private_fence_runtime(cugeo_geometry_cuda_private_unary_union tests/geometry/private_unary_union.cpp)
  target_include_directories(cugeo_geometry_cuda_private_unary_union PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  # Observes whether a call reaches the scalar cascade.
  target_link_options(cugeo_geometry_cuda_private_unary_union PRIVATE
    "LINKER:--wrap=_ZN19cugeo_geometry_cuda20grouped_region_union11run_cascadeERKNS_8geometry14GeometryColumnEPKmmRNS_8segments9WorkspaceERNS_12region_union10OutputSinkERKNSA_7OptionsE")
  set(_unary_union_fixtures "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures")
  cugeo_geometry_cuda_add_test(NAME private_unary_union ARGS "${_unary_union_fixtures}"
    LABELS gpu geometry union private-runtime RUN_SERIAL TIMEOUT 300)
  # The merge-tier memcheck runs sampled, one entry per part, within the
  # per-entry budget; the nightly entry runs every part unsampled.
  foreach(_part IN ITEMS rows wkb resources)
    cugeo_geometry_cuda_add_test(NAME private_unary_union_${_part} TARGET cugeo_geometry_cuda_private_unary_union
      SANITIZERS memcheck LEAK_CHECK ARGS "${_unary_union_fixtures}" --part ${_part} --sampled
      LABELS gpu geometry union private-runtime TIMEOUT 300)
  endforeach()
  cugeo_geometry_cuda_add_test(NAME private_unary_union_unsampled TARGET cugeo_geometry_cuda_private_unary_union
    SANITIZERS memcheck LEAK_CHECK ARGS "${_unary_union_fixtures}"
    LABELS gpu geometry union private-runtime tier:nightly TIMEOUT 1800)
  cugeo_geometry_cuda_add_test(NAME private_unary_union SANITIZERS initcheck
    ARGS "${_unary_union_fixtures}" --sampled --after-copy LABELS gpu geometry union private-runtime TIMEOUT 900)
endif()

if(BUILD_TESTING)
  cugeo_geometry_cuda_private_fence_runtime(cugeo_geometry_cuda_private_selected_relate tests/metadata/selected_relate.cpp)
  target_include_directories(cugeo_geometry_cuda_private_selected_relate PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  set(_selected_relate_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/selected-relate/rows.tsv")
  cugeo_geometry_cuda_add_test(NAME private_selected_relate ARGS "${_selected_relate_fixture}"
    LABELS gpu sdk relate private-runtime RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME private_selected_relate SANITIZERS memcheck LEAK_CHECK ARGS "${_selected_relate_fixture}"
    LABELS gpu sdk relate private-runtime RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME private_selected_relate SANITIZERS initcheck ARGS "${_selected_relate_fixture}" --after-copy
    LABELS gpu sdk relate private-runtime RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME private_selected_relate_extra_read TARGET cugeo_geometry_cuda_private_selected_relate
    LAUNCHER "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=selected relation requires one control read and checked wait"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" --
    ARGS "${_selected_relate_fixture}" --extra-read LABELS gpu sdk relate private-runtime RUN_SERIAL TIMEOUT 60)
endif()
