# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo_geometry_cudf_interop_late_h2d_cudf(<target>) defines <target>, the shared
# library of late_h2d_cudf.cpp beside this file: the preload that forwards
# libcudf's copies to the SDK's late host-to-device write library. Its version
# script exports only the libcudf functions it replaces and the shim's call
# counter; -Wmissing-declarations makes a definition libcudf no longer
# declares a compile error. The tests of cudf-interop and of cugeo-geometry-cudf
# build it from this file, and pass it to cugeo_geometry_cuda_late_h2d_test as
# FORWARDER with FORWARDED libcudf.
function(cugeo_geometry_cudf_interop_late_h2d_cudf target)
  add_library(${target} SHARED "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/late_h2d_cudf.cpp")
  target_link_libraries(${target} PRIVATE cudf::cudf cugeo::geometry_cuda_test_support CUDA::cudart)
  target_compile_features(${target} PRIVATE cxx_std_20)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror;-Wmissing-declarations>)
  target_link_options(${target} PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_FUNCTION_LIST_DIR}/late_h2d_cudf.map")
  set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/late_h2d_cudf.map")
endfunction()
