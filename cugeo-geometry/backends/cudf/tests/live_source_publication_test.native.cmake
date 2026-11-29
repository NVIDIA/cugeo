# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_source_publication_test
  tests/live_source_publication_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private NO_TEST)
target_link_libraries(cugeo_geometry_cudf_live_source_publication_test PRIVATE kvikio::kvikio)
# One entry per file source call that publishes a table, a source or a
# geometry, run with each pop of its primary context failing in turn.
foreach(_case IN LISTS CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_CASES)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_source_publication_${_case}
    COMMAND cugeo_geometry_cudf_live_source_publication_test ${_case}
            "${CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_FIXTURES_${_case}}"
    LABELS gpu io TIMEOUT 120)
endforeach()
