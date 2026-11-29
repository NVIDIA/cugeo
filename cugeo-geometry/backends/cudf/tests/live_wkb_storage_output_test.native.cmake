# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tier: every merge.
set(_wkb_storage_manifest
  "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/wkb-output/manifest.json")
file(READ "${_wkb_storage_manifest}" _wkb_storage_json)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_wkb_storage_manifest}")
string(JSON _wkb_storage_count LENGTH "${_wkb_storage_json}" imported)
if(_wkb_storage_count EQUAL 0)
  message(FATAL_ERROR "imported WKB records are empty")
endif()
math(EXPR _wkb_storage_last "${_wkb_storage_count}-1")
set(_wkb_storage_records "static const Record records[] = {\n")
foreach(_row RANGE ${_wkb_storage_last})
  string(JSON _srid GET "${_wkb_storage_json}" imported ${_row} srid)
  set(_cells "")
  foreach(_field IN ITEMS input as_binary as_binary_xdr as_ewkb as_ewkb_xdr)
    string(JSON _kind TYPE "${_wkb_storage_json}" imported ${_row} ${_field})
    if(_kind STREQUAL "NULL")
      list(APPEND _cells "nullptr")
    else()
      string(JSON _hex GET "${_wkb_storage_json}" imported ${_row} ${_field})
      list(APPEND _cells "\"${_hex}\"")
    endif()
  endforeach()
  list(POP_FRONT _cells _input)
  list(JOIN _cells "," _outputs)
  string(APPEND _wkb_storage_records "{${_srid},${_input},{${_outputs}}},\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/private/wkb_storage_records.hpp"
  CONTENT "${_wkb_storage_records}};\n" @ONLY)
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_wkb_storage_output_test tests/live_wkb_storage_output_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
