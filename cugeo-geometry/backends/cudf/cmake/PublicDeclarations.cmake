# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

function(cugeo_geometry_cudf_public_declarations api_header api_macro out_var)
  file(READ "${api_header}" _api)
  string(REGEX MATCHALL "${api_macro}[^;]+;" _declarations "${_api}")
  set(_declared_names "")
  foreach(_declaration IN LISTS _declarations)
    string(REGEX MATCH "cugeo_geometry_cudf_[a-z0-9_]+[ \t\n\r]*\\(" _name "${_declaration}")
    string(REGEX REPLACE "[ \t\n\r]*\\($" "" _name "${_name}")
    if(_name)
      list(APPEND _declared_names "${_name}")
    endif()
  endforeach()
  set(${out_var} "${_declared_names}" PARENT_SCOPE)
endfunction()
