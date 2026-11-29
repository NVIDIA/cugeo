# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Captured SQL oracle: tests/geometry/fixtures/collection-extract and point-rule.json.
set(_extract_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/collection-extract")
file(READ "${_extract_fixture}/manifest.json" _extract_manifest)
foreach(_extract_file IN ITEMS cases.json point-rule.json)
  string(JSON _extract_wanted GET "${_extract_manifest}" sha256 ${_extract_file})
  file(SHA256 "${_extract_fixture}/${_extract_file}" _extract_actual)
  if(NOT _extract_actual STREQUAL _extract_wanted)
    message(FATAL_ERROR "collection extract fixture identity differs: ${_extract_file}")
  endif()
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_extract_fixture}/cases.json" "${_extract_fixture}/point-rule.json"
  "${_extract_fixture}/manifest.json")
file(READ "${_extract_fixture}/point-rule.json" _rule_json)
string(JSON _rule_count LENGTH "${_rule_json}" rows)
math(EXPR _rule_last "${_rule_count} - 1")
set(_rule_header "static const PointRuleRow point_rule_rows[] = {\n")
foreach(_row RANGE ${_rule_last})
  string(JSON _rule_name GET "${_rule_json}" rows ${_row} name)
  string(JSON _rule_answers GET "${_rule_json}" intersects ${_row})
  string(JSON _kind TYPE "${_rule_json}" rows ${_row} ndr)
  if(_kind STREQUAL "NULL")
    set(_rule_ndr "nullptr")
  else()
    string(JSON _rule_ndr GET "${_rule_json}" rows ${_row} ndr)
    set(_rule_ndr "\"${_rule_ndr}\"")
  endif()
  string(APPEND _rule_header "{\"${_rule_name}\",${_rule_ndr},\"${_rule_answers}\"},\n")
endforeach()
string(APPEND _rule_header "};\nstatic const char* const point_rule_stored[] = {\n")
foreach(_predicate IN ITEMS ST_Contains ST_Within ST_Covers ST_CoveredBy)
  string(JSON _stored GET "${_rule_json}" stored ${_predicate})
  string(APPEND _rule_header "\"${_stored}\",\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/collection_point_rule.hpp"
  CONTENT "${_rule_header}};\n" @ONLY)
file(READ "${_extract_fixture}/cases.json" _extract_json)
string(JSON _extract_count LENGTH "${_extract_json}")
if(_extract_count LESS 1)
  message(FATAL_ERROR "Empty collection extract fixture")
endif()
math(EXPR _extract_last "${_extract_count} - 1")
set(_extract_header "static const Record records[] = {\n")
foreach(_row RANGE ${_extract_last})
  set(_extract_values "")
  foreach(_field IN ITEMS name input ndr xdr point linestring polygon)
    string(JSON _kind TYPE "${_extract_json}" ${_row} ${_field})
    if(_kind STREQUAL "NULL")
      string(APPEND _extract_values "nullptr,")
    else()
      string(JSON _value GET "${_extract_json}" ${_row} ${_field})
      string(APPEND _extract_values "\"${_value}\",")
    endif()
  endforeach()
  foreach(_field IN ITEMS srid empty point_vertices linestring_vertices polygon_vertices area)
    string(JSON _kind TYPE "${_extract_json}" ${_row} ${_field})
    if(_kind STREQUAL "NULL")
      string(APPEND _extract_values "-1,")
    else()
      string(JSON _value GET "${_extract_json}" ${_row} ${_field})
      string(REPLACE "ON" "1" _value "${_value}")
      string(REPLACE "OFF" "0" _value "${_value}")
      string(APPEND _extract_values "${_value},")
    endif()
  endforeach()
  string(APPEND _extract_header "{${_extract_values}},\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/collection_extract_records.hpp"
  CONTENT "${_extract_header}};\n" @ONLY)
cugeo_geometry_cuda_add_test(NAME sdk_collection_extract SOURCES tests/sdk/collection_extract.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}"
  LINK cugeo::geometry_cuda cugeo::geometry_cuda_test_support CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS}
  PROPERTIES ENABLE_EXPORTS ON LABELS gpu sdk geometry RUN_SERIAL TIMEOUT 120)
cugeo_geometry_cuda_add_test(NAME sdk_collection_extract SANITIZERS memcheck initcheck synccheck LEAK_CHECK
  LABELS gpu sdk geometry TIMEOUT 900)
# Racecheck of every group is nightly. The merge tier racechecks the
# extraction and intersects-operand paths once each: the reference corpus,
# mapped row ids, the operand, Point-rule pairs, gathered rows, measures,
# image predicates and the Point pairs of one transport and the identity row
# mapping. The other groups repeat those kernels over 64 pages, pending
# inputs, unresolved row maps, more rows than one grid and the full Point-pair
# transport and row-mapping matrix.
cugeo_geometry_cuda_add_test(NAME sdk_collection_extract SANITIZERS racecheck
  LABELS gpu sdk geometry tier:nightly TIMEOUT 900)
cugeo_geometry_cuda_add_test(NAME sdk_collection_extract_kernels TARGET cugeo_geometry_cuda_sdk_collection_extract
  SANITIZERS racecheck ARGS reference per_value mapped operand point_rule rows measures point_pairs_reduced
  LABELS gpu sdk geometry TIMEOUT 120)
