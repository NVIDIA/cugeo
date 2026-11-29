# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_pinned_pool_reservation_test
  tests/pinned_pool_reservation_test.cpp INCLUDES include GENERATED_INCLUDES include
  LINK ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
  DEFINITIONS TEST_LIBRARY_PATH="$<TARGET_FILE:cugeo_geometry_cudf>"
  BUILD_DEPENDS cugeo_geometry_cudf NO_TEST)
add_library(cugeo_geometry_cudf_pinned_pool_construction_fault MODULE
  tests/pinned_pool_construction_fault.cpp)
target_link_libraries(cugeo_geometry_cudf_pinned_pool_construction_fault PRIVATE
  cudf::cudf cugeo::geometry_cuda_test_support ${CMAKE_DL_LIBS})
_cugeo_geometry_cudf_native_test_link_closure(cugeo_geometry_cudf_pinned_pool_construction_fault)
set_target_properties(cugeo_geometry_cudf_pinned_pool_construction_fault PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_compile_options(cugeo_geometry_cudf_pinned_pool_construction_fault PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
add_dependencies(cugeo_geometry_cudf_pinned_pool_reservation_test
  cugeo_geometry_cudf_pinned_pool_construction_fault)
foreach(_mode retry failure)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_pinned_pool_construction_${_mode}_test
    COMMAND cugeo_geometry_cudf_pinned_pool_reservation_test construction-${_mode}
    LABELS gpu TIMEOUT 120 RUN_SERIAL
    ENVIRONMENT
      "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cudf_pinned_pool_construction_fault>")
endforeach()
# 2^60 bytes: the reservation fails at once and pins nothing.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_pinned_pool_reservation_env_test
  COMMAND cugeo_geometry_cudf_pinned_pool_reservation_test env
  LABELS gpu TIMEOUT 120 RUN_SERIAL
  ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=1152921504606846976
    LIBCUDF_PINNED_POOL_MAX_SIZE=1152921504606846976)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_pinned_pool_reservation_configured_test
  COMMAND cugeo_geometry_cudf_pinned_pool_reservation_test configured
  LABELS gpu TIMEOUT 120 RUN_SERIAL)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_pinned_pool_reservation_rejected_test
  COMMAND cugeo_geometry_cudf_pinned_pool_reservation_test rejected
  LABELS gpu TIMEOUT 120 RUN_SERIAL ENVIRONMENT LIBCUDF_PINNED_POOL_MAX_SIZE=4096)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_pinned_pool_reservation_invalid_env_test
  COMMAND cugeo_geometry_cudf_pinned_pool_reservation_test invalid-env
  LABELS gpu TIMEOUT 120 RUN_SERIAL
  ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=8192 LIBCUDF_PINNED_POOL_MAX_SIZE=4096)
