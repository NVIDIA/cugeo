# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_kml_source_test
  tests/live_kml_source_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private NO_TEST)
foreach(_case ordinary layers namespaces namespace-identity untyped elevation collections empty-point unnamed
    scalar-coercions schema-layers lenient-coordinates raw-description invalid capabilities changed nonregular
    bounded-work)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_kml_${_case}_test
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/kml_source_oracle.py"
      $<TARGET_FILE:cugeo_geometry_cudf_live_kml_source_test>
      "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/kml" "${_case}"
    LABELS gpu io TIMEOUT 60)
endforeach()
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_kml_large_offsets_test
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/kml_source_oracle.py"
    $<TARGET_FILE:cugeo_geometry_cudf_live_kml_source_test>
    "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/kml" ordinary
  LABELS gpu io TIMEOUT 60
  ENVIRONMENT LIBCUDF_LARGE_STRINGS_THRESHOLD=1 CUGEO_KML_EXPECT_INT64_OFFSETS=1)
