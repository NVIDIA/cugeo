// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The stage route through the public C ABI on a live context. A stage
// program compiles and takes the stage executor; a Unit with PAIRS output or a
// region that does not match its implementation is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
// Out-of-range implementations and output kinds are
// refused at compile, and PAIRS is refused as the output kind of every
// non-join implementation.
#include "program_fixtures.hpp"
#include "stage_program_builder.hpp"
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/native_test_context.hpp"
#include "support/self_test.hpp"

#include <cuda.h>

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <iostream>
#include <string>
#include <string_view>

namespace {

constexpr std::uint64_t kMiB = 1024 * 1024;

cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

using Context = cugeo::geometry::cudf::test::NativeContext;

cugeo_geometry_cudf_status compile(Context const& context, cugeo_geometry_cudf_program_desc descriptor,
                     cugeo_geometry_cudf_program** program) {
  descriptor.required_backend_digest = context.backend;
  auto diag = diagnostic();
  *program = nullptr;
  auto const status =
      cugeo_geometry_cudf_program_compile_records(context.value, &descriptor, program, &diag);
  assert(diag.status == status);
  assert((status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (*program != nullptr));
  return status;
}

cugeo_geometry_cudf_execute_desc execute_desc(cugeo_geometry_cudf_program* program) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_info);
  auto info_diag = diagnostic();
  assert(cugeo_geometry_cudf_program_get_info(program, &info, &info_diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
  desc.expected_program_identity = info.program_identity;
  desc.result_version = {1, 2};
  desc.result_owner = {3, 4};
  desc.result_row_domain_version = {5, 6};
  desc.result_row_domain_owner = {7, 8};

  desc.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
  desc.result_contract.result_contract = info.result_contract_digest;
  desc.result_contract.physical_program_seal = info.physical_program_seal;
  return desc;
}

cugeo_geometry_cudf_status execute(Context const& context, cugeo_geometry_cudf_program* program,
                     cugeo_geometry_cudf_diagnostic& diag) {
  auto desc = execute_desc(program);
  cugeo_geometry_cudf_result* result = nullptr;
  diag = diagnostic();
  auto const status = cugeo_geometry_cudf_execute(context.value, program, &desc, &result, &diag);
  assert(result == nullptr || status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  if (result != nullptr) cugeo_geometry_cudf_result_release(result);
  return status;
}

// A host-resident four-row nullable Int32 "value" column (field 100) for the
// merged fixture's "input" Read.
cugeo_geometry_cudf_table* import_input(Context const& context) {
  static constexpr std::int32_t values[] = {1, 2, 3, 4};
  auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
  column.field_id = 100;
  column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
  column.nullable = 1;
  column.type_digest = cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
  column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
  column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  column.field_name = bytes("value");
  column.row_count = std::size(values);
  column.values = values;
  column.values_bytes = sizeof(values);
  column.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
  column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
  column.column_version = {10, 11};
  column.column_owner = {20, 21};
  auto table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
  table.input_id = bytes("input");
  table.row_domain_name = bytes("rows");
  table.row_count = std::size(values);
  table.column_count = 1;
  table.columns = &column;
  table.table_version = {30, 31};
  table.table_owner = {40, 41};
  table.row_domain_version = {50, 51};
  table.row_domain_owner = {60, 61};
  cugeo_geometry_cudf_table* output = nullptr;
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_table_import(context.value, &table, &output, &diag);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << diag.message << '\n';
  assert(status == CUGEO_GEOMETRY_CUDF_SUCCESS && output != nullptr);
  return output;
}

// The stage route never pulls a chunk while every implementation is refused.
cugeo_geometry_cudf_status refuse_chunk(void*, cugeo_geometry_cudf_table**, std::uint64_t*, cugeo_geometry_cudf_diagnostic*) {
  std::abort();
}

template <typename Fixture>
void stage_program_is_not_executable(Context const& context) {
  Fixture fixture;
  cugeo_geometry_cudf_program* program = nullptr;
  assert(compile(context, fixture.descriptor, &program) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto diag = diagnostic();
  assert(execute(context, program, diag) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  // Rejection is repeatable and leaves the program usable.
  assert(execute(context, program, diag) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  cugeo_geometry_cudf_program_release(program);
}

void stage_programs_compile_and_are_not_executable(Context const& context) {
  namespace sb = cugeo::geometry::cudf::test::stage_builder;
  sb::StageProgramBuilder builder;
  auto const unit = builder.unit();
  builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  builder.result(builder.project(unit, {builder.literal(sb::int64(false), true, 7)},
      {{1, "v", sb::int64(false)}}));
  auto descriptor = builder.finish();
  std::vector<cugeo_geometry_cudf_program_stage> stages(descriptor.stages, descriptor.stages + descriptor.stage_count);
  stages.front().output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS;
  descriptor.stages = stages.data();
  cugeo_geometry_cudf_program* program{};
  assert(compile(context, descriptor, &program) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto diag = diagnostic();
  assert(execute(context, program, diag) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  cugeo_geometry_cudf_program_release(program);
  stage_program_is_not_executable<cugeo::geometry::cudf::test::StageMergedProgramFixture>(context);
}

// cugeo_geometry_cudf_execute_streamed takes the same stage route after its chunk-stream
// header check, without pulling a chunk.
void streamed_stage_program_is_not_executable(Context const& context) {
  cugeo::geometry::cudf::test::StageMergedProgramFixture fixture;
  cugeo_geometry_cudf_program* program = nullptr;
  assert(compile(context, fixture.descriptor, &program) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto* table = import_input(context);
  auto input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
  input.input_id = bytes("input");
  input.read_id = fixture.operations[0].subject_id;
  input.table = table;
  input.table_version = {30, 31};
  input.table_owner = {40, 41};
  auto desc = execute_desc(program);
  desc.input_count = 1;
  desc.inputs = &input;
  auto stream = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_chunk_stream);
  stream.replay = CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY;
  stream.input_ordinal = 0;
  stream.total_rows = 8;
  stream.first_source_row = 0;
  stream.next = refuse_chunk;
  cugeo_geometry_cudf_result* result = nullptr;
  auto diag = diagnostic();
  auto const status =
      cugeo_geometry_cudf_execute_streamed(context.value, program, &desc, &stream, nullptr, 0, &result, &diag);
  if (status != CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) std::cerr << diag.message << '\n';
  assert(status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  assert(result == nullptr);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  cugeo_geometry_cudf_table_release(table);
  cugeo_geometry_cudf_program_release(program);
}

// The records admit this implementation and output kind, but this
// fixture's operations form no such region. Both execution routes refuse
// before pulling a chunk.
void v8_implementations_compile_and_are_not_executable(Context const& context) {
  struct Case {
    std::uint64_t implementation;
    std::uint64_t output_kind;
  };
  Case const cases[] = {
      {CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS},
  };
  for (auto const& item : cases) {
    cugeo::geometry::cudf::test::StageMergedProgramFixture fixture;
    fixture.stages[0].implementation = item.implementation;
    fixture.stages[0].output_kind = item.output_kind;
    cugeo_geometry_cudf_program* program = nullptr;
    assert(compile(context, fixture.descriptor, &program) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto diag = diagnostic();
    assert(execute(context, program, diag) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
    assert(diag.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);

    auto* table = import_input(context);
    auto input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
    input.input_id = bytes("input");
    input.read_id = fixture.operations[0].subject_id;
    input.table = table;
    input.table_version = {30, 31};
    input.table_owner = {40, 41};
    auto desc = execute_desc(program);
    desc.input_count = 1;
    desc.inputs = &input;
    auto stream = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_chunk_stream);
    stream.replay = CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY;
    stream.input_ordinal = 0;
    stream.total_rows = 8;
    stream.first_source_row = 0;
    stream.next = refuse_chunk;
    cugeo_geometry_cudf_result* result = nullptr;
    diag = diagnostic();
    auto const status =
        cugeo_geometry_cudf_execute_streamed(context.value, program, &desc, &stream, nullptr, 0, &result, &diag);
    if (status != CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) std::cerr << diag.message << '\n';
    assert(status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && result == nullptr);
    assert(diag.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
    cugeo_geometry_cudf_table_release(table);
    cugeo_geometry_cudf_program_release(program);
  }
  cugeo_geometry_cudf_program* program = nullptr;
  {
    cugeo::geometry::cudf::test::StageMergedProgramFixture fixture;
    fixture.stages[0].implementation = CUGEO_GEOMETRY_CUDF_IMPL_UNIT + 1;
    assert(compile(context, fixture.descriptor, &program) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::StageMergedProgramFixture fixture;
    fixture.stages[0].output_kind = 9;
    assert(compile(context, fixture.descriptor, &program) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::StageMergedProgramFixture fixture;
    fixture.descriptor.contract_digest[0] ^= 1;
    assert(compile(context, fixture.descriptor, &program) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::StageMergedProgramFixture fixture;
    fixture.descriptor.struct_size = 7u;
    assert(compile(context, fixture.descriptor, &program) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
}

// PAIRS is the output kind of the join implementations only: a FILTER stage that is
// otherwise executable and declares PAIRS compiles and
// is refused by the stage validator for its output kind, on execute and
// execute_streamed, without pulling a chunk. Declaring ROWS, the same program
// passes the stage validator and reaches the execute preflight (this test's
// descriptor carries no memory envelopes, so the preflight refuses it with
// a status other than NOT_EXECUTABLE).
void pairs_is_refused_on_existing_implementations(Context const& context) {
  namespace sb = cugeo::geometry::cudf::test::stage_builder;
  for (auto const output_kind : {CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS}) {
    sb::StageProgramBuilder b;
    auto const read = b.read("input", "rows", {{100, "value", sb::int32(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, output_kind);
    auto const condition = sb::is_null(b, b.field_in(read, 100));
    auto const filtered = b.filter(read, condition);
    b.result(filtered);
    auto descriptor = b.finish();
    cugeo_geometry_cudf_program* program = nullptr;
    assert(compile(context, descriptor, &program) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto* table = import_input(context);
    auto input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
    input.input_id = bytes("input");
    input.read_id = read;
    input.table = table;
    input.table_version = {30, 31};
    input.table_owner = {40, 41};
    auto desc = execute_desc(program);
    desc.input_count = 1;
    desc.inputs = &input;
    cugeo_geometry_cudf_result* result = nullptr;
    auto diag = diagnostic();
    auto status = cugeo_geometry_cudf_execute(context.value, program, &desc, &result, &diag);
    if (output_kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS) {
      if (status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) std::cerr << diag.message << '\n';
      assert(status != CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && status != CUGEO_GEOMETRY_CUDF_SUCCESS && result == nullptr);
      assert(std::strcmp(diag.message, "execute envelope count") == 0);
    } else {
      constexpr char message[] =
          "stage program not executable: stage 1 FILTER: stage output kind";
      if (std::strcmp(diag.message, message) != 0) {
        std::cerr << "message: " << diag.message << '\n';
      }
      assert(status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && result == nullptr);
      assert(std::strcmp(diag.message, message) == 0);
      auto stream = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_chunk_stream);
      stream.replay = CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY;
      stream.input_ordinal = 0;
      stream.total_rows = 8;
      stream.first_source_row = 0;
      stream.next = refuse_chunk;
      diag = diagnostic();
      status =
          cugeo_geometry_cudf_execute_streamed(context.value, program, &desc, &stream, nullptr, 0, &result, &diag);
      assert(status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && result == nullptr);
      assert(std::strcmp(diag.message, message) == 0);
    }
    cugeo_geometry_cudf_table_release(table);
    cugeo_geometry_cudf_program_release(program);
  }
}

// Implementation and output kind 0 name nothing: every stage names one.
void unnamed_stage_implementation_is_refused_at_compile(Context const& context) {
  cugeo_geometry_cudf_program* program = nullptr;
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.stages[0].implementation = 0;
    assert(compile(context, fixture.descriptor, &program) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.stages[0].output_kind = 0;
    assert(compile(context, fixture.descriptor, &program) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
}

}

int main() {
  cugeo::geometry::cudf::test::host_io_self_test();
  cugeo::geometry::cudf::test::native_test_context_self_test();
  assert(cuInit(0) == CUDA_SUCCESS);
  Context context{{.maximum_rows = 1024, .input_device_bytes = 8 * kMiB}};
  stage_programs_compile_and_are_not_executable(context);
  streamed_stage_program_is_not_executable(context);
  v8_implementations_compile_and_are_not_executable(context);
  pairs_is_refused_on_existing_implementations(context);
  unnamed_stage_implementation_is_refused_at_compile(context);
  std::cout << "S2 stage route: stage programs compile, execute and execute_streamed "
               "as NOT_EXECUTABLE; PAIRS only for "
               "joins; unnamed implementations refused: PASS\n";
}
