# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Defines cugeo::geometry_execution_c_headers: an INTERFACE target that carries
# include/ (<cugeo/geometry/fragment.h>, <cugeo/geometry/function.h>) and links nothing. Include
# this file to compile against the declarations without cargo or the Rust
# archive; cugeo::geometry_execution_c links it. Including it twice is a no-op.
if(NOT TARGET cugeo_geometry_execution_c_headers)
  add_library(cugeo_geometry_execution_c_headers INTERFACE)
  get_filename_component(CUGEO_GEOMETRY_EXECUTION_C_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/../include" ABSOLUTE)
  target_include_directories(cugeo_geometry_execution_c_headers INTERFACE "${CUGEO_GEOMETRY_EXECUTION_C_INCLUDE_DIR}")
  add_library(cugeo::geometry_execution_c_headers ALIAS cugeo_geometry_execution_c_headers)
endif()
