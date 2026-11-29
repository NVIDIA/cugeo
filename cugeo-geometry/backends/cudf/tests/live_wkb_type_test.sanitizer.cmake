# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_wkb_type_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_wkb_type_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
# The 64-byte Host API copy reads mask padding that no kernel writes.
# Remove when cugeo_geometry_cudf_libcudf_defect_copy-bitmask fails with
# "libcudf no longer shows".
cugeo_geometry_cuda_sanitizer_external_defect(libcudf-copy-bitmask-padding TOOL initcheck EXIT 9
  SIGNATURE
    ${CUGEO_GEOMETRY_CUDF_COPY_BITMASK_SIGNATURES}
    [=[^=========         Host Frame: cugeo::geometry::cudf::detail::stage::result_columns\(cugeo::geometry::cudf::detail::stage::Env&, cugeo::geometry::cudf::detail::stage::Frame const&, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>, cugeo::geometry::cudf::detail::stage::MixedGeometryEncoding\) \[0x[0-9a-fA-F]+\] in cugeo_geometry_cudf_live_wkb_type_test$]=]
    [=[^=========         Host Frame: cugeo::geometry::cudf::detail::stage::StageRuntime::finish\(cugeo::geometry::cudf::detail::ProgramTableBinding const&, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>\) \[0x[0-9a-fA-F]+\] in cugeo_geometry_cudf_live_wkb_type_test$]=]
    [=[^=========         Host Frame: cugeo::geometry::cudf::detail::run_stage_program\(cugeo::geometry::cudf::detail::AdmittedStageProgram&, cugeo::geometry::cudf::detail::NativeResultOps const&, cugeo::geometry::cudf::detail::stage::ResultSink\*\) \[0x[0-9a-fA-F]+\] in cugeo_geometry_cudf_live_wkb_type_test$]=]
    [=[^=========         Host Frame: cugeo::geometry::cudf::detail::execute_stage_program\(cugeo_geometry_cudf_context\*, cugeo_geometry_cudf_program\*, cugeo_geometry_cudf_execute_desc const\*, cugeo_geometry_cudf_table_chunk_stream const\*, std::span<cugeo_geometry_cudf_table_partition_stream const, 18446744073709551615ul>, cugeo::geometry::cudf::detail::NativeResultOps const&\) \[0x[0-9a-fA-F]+\] in cugeo_geometry_cudf_live_wkb_type_test$]=]
    [=[^=========         Host Frame: cugeo::geometry::cudf::detail::runtime_execute\(cugeo_geometry_cudf_context\*, cugeo_geometry_cudf_program\*, cugeo_geometry_cudf_execute_desc const\*, cugeo_geometry_cudf_result\*\*, cugeo_geometry_cudf_diagnostic\*\) \[0x[0-9a-fA-F]+\] in cugeo_geometry_cudf_live_wkb_type_test$]=]
    [=[^=========         Host Frame: \(anonymous namespace\)::Executor::run\(cugeo::geometry::cudf::test::stage_builder::StageProgramBuilder&, std::vector<\(anonymous namespace\)::Input, std::allocator<\(anonymous namespace\)::Input> >, \(anonymous namespace\)::Chunks\*, \(anonymous namespace\)::Chunks\*\) \[clone \.constprop\.0\] \[0x[0-9a-fA-F]+\] in cugeo_geometry_cudf_live_wkb_type_test$]=]
    [=[^=========         Host Frame: \(anonymous namespace\)::transported_types\(\(anonymous namespace\)::Context const&, int, bool&, bool&, bool&\) \[0x[0-9a-fA-F]+\] in cugeo_geometry_cudf_live_wkb_type_test$]=]
    [=[^=========         Host Frame: main \[0x[0-9a-fA-F]+\] in cugeo_geometry_cudf_live_wkb_type_test$]=]
    [=[^transported WKB native TYPE PASS$]=]
    [=[^========= ERROR SUMMARY: 4 errors$]=]
)
cugeo_geometry_cuda_sanitizer_command(_wkb_type_initcheck MIN_VERSION 2026.3
  EXTERNAL_DEFECT libcudf-copy-bitmask-padding TOOL initcheck)
set(_wkb_type_initcheck_skip)
if(_wkb_type_initcheck_SKIPS)
  set(_wkb_type_initcheck_skip SKIP_RETURN_CODE 77)
endif()
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_wkb_type_test_initcheck
  COMMAND ${_wkb_type_initcheck} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_wkb_type_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${_wkb_type_initcheck_skip})
