# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

# Test-only: a CCCL-pool host allocator a query tool can load
# (tests/host_allocator_library.cpp).
add_library(cugeo_geometry_cudf_test_host_allocator SHARED tests/host_allocator_library.cpp)
target_include_directories(cugeo_geometry_cudf_test_host_allocator PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  $<TARGET_PROPERTY:rmm::rmm,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(cugeo_geometry_cudf_test_host_allocator PRIVATE CUDA::cudart CUDA::cuda_driver)
set_target_properties(cugeo_geometry_cudf_test_host_allocator PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO CXX_VISIBILITY_PRESET hidden)
# A CUDA error raised by another shared library: the producer is built
# with hidden visibility, as libcudf is, so it holds its own Thrust CUDA
# category object.
add_library(cugeo_geometry_cudf_cuda_error_producer SHARED tests/cuda_error_producer.cpp)
target_link_libraries(cugeo_geometry_cudf_cuda_error_producer PRIVATE cudf::cudf CUDA::cudart)
set_target_properties(cugeo_geometry_cudf_cuda_error_producer PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
target_compile_options(cugeo_geometry_cudf_cuda_error_producer PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
# The kernel launch and attribute-query fault seam (tests/cuda_launch_faults.cpp)
# is preloaded in front of libcudart by the left-join launch_faults and
# launch_faults_every_call entries and the KNN AVG seed-sizing entries.
add_library(cugeo_geometry_cudf_cuda_launch_faults SHARED tests/cuda_launch_faults.cpp)
target_include_directories(cugeo_geometry_cudf_cuda_launch_faults PRIVATE
  $<TARGET_PROPERTY:CUDA::cudart,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(cugeo_geometry_cudf_cuda_launch_faults PRIVATE ${CMAKE_DL_LIBS}
  cugeo::geometry_cuda_test_support)
set_target_properties(cugeo_geometry_cudf_cuda_launch_faults PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_compile_options(cugeo_geometry_cudf_cuda_launch_faults PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
include("${_CUGEO_GEOMETRY_CUDF_SHARED_INTEROP_ROOT}/tests/support/LateH2dCudf.cmake")
cugeo_geometry_cudf_interop_late_h2d_cudf(cugeo_geometry_cudf_late_h2d_cudf)
find_package(kvikio CONFIG REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/CugeoGeometryCudfSourcePublicationCases.cmake")
include(cmake/CugeoGeometryCudfLiveStageTests.cmake)

cugeo_geometry_cudf_include_registrations(native)
