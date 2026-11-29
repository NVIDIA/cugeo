# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_stage_transform_test tests/live_stage_transform_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private LIVE_STAGE)
# The transform cases run in an image built with cugeo-proj; every image runs
# the compile-time refusals and status_rows, and one without cugeo-proj then
# exits 77 when the selection holds a transform section.
if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
  target_compile_definitions(cugeo_geometry_cudf_live_stage_transform_test PRIVATE
    CUGEO_GEOMETRY_CUDF_TEST_WITH_CUGEO_PROJ=1)
  # producer_abi compares the loaded library's ABI with the built header's.
  target_link_libraries(cugeo_geometry_cudf_live_stage_transform_test PRIVATE cugeo::proj)
else()
  target_compile_definitions(cugeo_geometry_cudf_live_stage_transform_test PRIVATE
    CUGEO_GEOMETRY_CUDF_TEST_WITH_CUGEO_PROJ=0)
  set_tests_properties(cugeo_geometry_cudf_live_stage_transform_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
