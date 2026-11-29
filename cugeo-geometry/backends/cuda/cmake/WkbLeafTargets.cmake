# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_wkb_geography_objects src/io/wkb_geography.cu)

if(NOT BUILD_TESTING OR NOT CUGEO_GEOMETRY_CUDA_GEOMETRY_PROJECT)
  return()
endif()
set(_leaf_inputs "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/geography-families/inputs.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_leaf_inputs}")
file(READ "${_leaf_inputs}" _leaf_json)
string(JSON _leaf_count LENGTH "${_leaf_json}" shapes)
if(_leaf_count LESS 1)
  message(FATAL_ERROR "Empty geography leaf fixture")
endif()
math(EXPR _leaf_last "${_leaf_count} - 1")
set(_leaf_header "static const FixtureRow fixture_rows[] = {\n")
foreach(_i RANGE ${_leaf_last})
  string(JSON _name MEMBER "${_leaf_json}" shapes ${_i})
  string(JSON _kind TYPE "${_leaf_json}" shapes "${_name}" ewkb)
  string(JSON _family GET "${_leaf_json}" shapes "${_name}" family)
  string(JSON _occupied GET "${_leaf_json}" shapes "${_name}" occupied_leaves)
  if(_kind STREQUAL "NULL")
    set(_hex "nullptr")
  else()
    string(JSON _value GET "${_leaf_json}" shapes "${_name}" ewkb)
    set(_hex "\"${_value}\"")
  endif()
  string(APPEND _leaf_header "{\"${_name}\",${_hex},${_family},${_occupied}},\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/wkb_leaf_records.hpp" CONTENT "${_leaf_header}};\n" @ONLY)
# Tier: every merge. The cursor is a private device header; this target
# compiles its actual implementation without an additional SDK entry point.
cugeo_geometry_cuda_add_test(NAME sdk_wkb_leaf TARGET cugeo_geometry_cuda_wkb_leaf
  SOURCES tests/io/wkb_leaf.cu LANGUAGE CUDA SDK_OPTIONS
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}"
  LINK CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
  LABELS gpu sdk io RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_wkb_leaf TARGET cugeo_geometry_cuda_wkb_leaf
  SANITIZERS memcheck initcheck LEAK_CHECK LABELS gpu sdk io RUN_SERIAL TIMEOUT 60)
