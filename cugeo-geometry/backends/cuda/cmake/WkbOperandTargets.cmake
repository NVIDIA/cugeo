# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

target_sources(cugeo_geometry_cuda_sdk_objects PRIVATE src/providers/wkb_operand.cpp)
if(NOT BUILD_TESTING)
  return()
endif()
cugeo_geometry_cuda_private_runtime(cugeo_geometry_cuda_private_wkb_operand tests/metadata/wkb_operand.cpp tests/sdk/fence_faults.cpp)
set_target_properties(cugeo_geometry_cuda_private_wkb_operand PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(cugeo_geometry_cuda_private_wkb_operand PRIVATE cugeo::geometry_cuda_test_support Threads::Threads)
target_include_directories(cugeo_geometry_cuda_private_wkb_operand PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
cugeo_geometry_cuda_add_test(NAME private_wkb_operand TARGET cugeo_geometry_cuda_private_wkb_operand
  LABELS gpu sdk io private-runtime RUN_SERIAL TIMEOUT 180)
cugeo_geometry_cuda_add_test(NAME private_wkb_operand TARGET cugeo_geometry_cuda_private_wkb_operand
  SANITIZERS memcheck LEAK_CHECK LABELS gpu sdk io private-runtime TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME private_wkb_operand TARGET cugeo_geometry_cuda_private_wkb_operand
  SANITIZERS initcheck LABELS gpu sdk io private-runtime TIMEOUT 300
  ENVIRONMENT "CUGEO_GEOMETRY_CUDA_TEST_FENCE_AFTER_COPY=1")
cugeo_geometry_cuda_add_test(NAME private_wkb_operand TARGET cugeo_geometry_cuda_private_wkb_operand
  SANITIZERS racecheck LABELS gpu sdk io private-runtime tier:nightly TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME private_wkb_operand TARGET cugeo_geometry_cuda_private_wkb_operand
  SANITIZERS synccheck LABELS gpu sdk io private-runtime TIMEOUT 300)
target_compile_definitions(cugeo_geometry_cuda_private_wkb_operand PRIVATE CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE CUGEO_GEOMETRY_CUDA_TEST_PRODUCER_GATE
  CUGEO_GEOMETRY_CUDA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
cugeo_geometry_cuda_add_test(NAME sdk_geometry_wkb_operands TARGET cugeo_geometry_cuda_private_wkb_operand
  ARGS --public LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_wkb_operands TARGET cugeo_geometry_cuda_private_wkb_operand
  SANITIZERS memcheck LEAK_CHECK ARGS --public LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_wkb_operands TARGET cugeo_geometry_cuda_private_wkb_operand
  SANITIZERS initcheck ARGS --public LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
foreach(_symbol IN ITEMS cugeo_geometry_cuda_rt_runtime_copy cugeo_geometry_cuda_rt_runtime_stream_sync cugeo_geometry_cuda_rt_query_error
    cugeo_geometry_cuda_rt_runtime_free cudaDeviceGetAttribute cuStreamSynchronize cuEventCreate cuEventDestroy_v2 cuEventRecord cuStreamWaitEvent)
  target_link_options(cugeo_geometry_cuda_private_wkb_operand PRIVATE "LINKER:--wrap=${_symbol}")
endforeach()

cugeo_geometry_cuda_add_test(NAME sdk_wkb_point_windows SOURCES tests/sdk/wkb_point_windows.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  cugeo::geometry_cuda_test_support ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET} LABELS gpu sdk io RUN_SERIAL TIMEOUT 180)
target_compile_definitions(cugeo_geometry_cuda_sdk_wkb_point_windows PRIVATE
  CUGEO_GEOMETRY_CUDA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
cugeo_geometry_cuda_add_test(NAME sdk_wkb_point_windows TARGET cugeo_geometry_cuda_sdk_wkb_point_windows
  SANITIZERS memcheck initcheck synccheck LEAK_CHECK LABELS gpu sdk io RUN_SERIAL TIMEOUT 600)
# Racecheck over 8,193 rows, which the 1 MiB budget splits into windows; one
# entry per operation (Intersects, Touches, DWithin).
foreach(_operation RANGE 2)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_point_windows_operation_${_operation} TARGET cugeo_geometry_cuda_sdk_wkb_point_windows
    SANITIZERS racecheck ARGS --rows 8193 --operation ${_operation} LABELS gpu sdk io RUN_SERIAL TIMEOUT 600)
endforeach()
# Budgets that shrink the windows to 262,144 Points and order each in row pages.
cugeo_geometry_cuda_add_test(NAME sdk_wkb_point_windows_paged_order TARGET cugeo_geometry_cuda_sdk_wkb_point_windows
  ARGS --paged-order LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_wkb_point_windows_paged_order TARGET cugeo_geometry_cuda_sdk_wkb_point_windows
  ARGS --paged-order SANITIZERS memcheck LEAK_CHECK LABELS gpu sdk io RUN_SERIAL TIMEOUT 900)
# Budgets of a call's outputs and per-row state plus 2 MiB over 1,048,576 Points.
cugeo_geometry_cuda_add_test(NAME sdk_wkb_point_windows_late_demand TARGET cugeo_geometry_cuda_sdk_wkb_point_windows
  ARGS --late-demand LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_wkb_point_windows_memory TARGET cugeo_geometry_cuda_sdk_wkb_point_windows
  ARGS --measure 10000000 65536 LABELS gpu sdk io benchmark tier:on-demand RUN_SERIAL TIMEOUT 600)
foreach(_cursor IN ITEMS join nearest bound)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_window_${_cursor} TARGET cugeo_geometry_cuda_private_wkb_operand
    ARGS --cursor-memory ${_cursor} LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_window_${_cursor} TARGET cugeo_geometry_cuda_private_wkb_operand
    ARGS --cursor-memory ${_cursor} SANITIZERS memcheck racecheck synccheck LEAK_CHECK
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 600)
endforeach()
foreach(_rows IN ITEMS 1 8 9)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_point_windows_zero_${_rows} TARGET cugeo_geometry_cuda_sdk_wkb_point_windows
    ARGS --measure ${_rows} 1 LABELS gpu sdk io RUN_SERIAL TIMEOUT 60)
endforeach()
cugeo_geometry_cuda_add_test(NAME sdk_wkb_window_room TARGET cugeo_geometry_cuda_private_wkb_operand
  ARGS --window-room LABELS gpu sdk io RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_wkb_window_room TARGET cugeo_geometry_cuda_private_wkb_operand
  ARGS --window-room SANITIZERS memcheck LEAK_CHECK LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_wkb_selected_window_reload TARGET cugeo_geometry_cuda_private_wkb_operand
  ARGS --selected-window-reload LABELS gpu sdk io RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_wkb_selected_window_reload TARGET cugeo_geometry_cuda_private_wkb_operand
  ARGS --selected-window-reload SANITIZERS memcheck initcheck racecheck synccheck LEAK_CHECK
  LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
foreach(_mode IN ITEMS count mask)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_scalar_window_family_${_mode} TARGET cugeo_geometry_cuda_private_wkb_operand
    ARGS --scalar-window-family ${_mode} LABELS gpu sdk io RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME sdk_wkb_scalar_window_family_${_mode} TARGET cugeo_geometry_cuda_private_wkb_operand
    ARGS --scalar-window-family ${_mode} SANITIZERS memcheck LEAK_CHECK
    LABELS gpu sdk io RUN_SERIAL TIMEOUT 300)
endforeach()
