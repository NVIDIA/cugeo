// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "direct_projection_fixture.hpp"
#include "execute_preflight.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"
#include "result_dispatch_fixture.hpp"
#include "support/failing_resource.hpp"
#include "table_records.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <string_view>
#include <utility>

namespace {

using cugeo::geometry::cudf::detail::BindingNativeOps;
using cugeo::geometry::cudf::detail::ColumnPreflight;
using cugeo::geometry::cudf::detail::ExecutePreflight;
using cugeo::geometry::cudf::detail::ProgramExecutionResult;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::detail::TableFieldIndexEntry;
using cugeo::geometry::cudf::detail::TablePreflight;

struct FakeNativeState {
  std::uint32_t marker{0xc0ffee};
};

void destroy_native(void* state) noexcept {
  delete static_cast<FakeNativeState*>(state);
}

bool ordinary_coherent(void const* state, std::size_t ordinal,
                       ColumnPreflight const& column) noexcept {
  auto const* native = static_cast<FakeNativeState const*>(state);
  return native != nullptr && native->marker == 0xc0ffee && ordinal == 0 &&
         column.field_id == 100;
}

bool no_geometry(void const*, std::size_t,
                 cugeo::geometry::cudf::detail::VerifiedGeometryFacts*) noexcept {
  return false;
}

constexpr BindingNativeOps kNativeOps{ordinary_coherent, no_geometry};
constexpr cugeo::geometry::cudf::detail::StageProgramBinder kTestBinder{
    nullptr, [](void const*, cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
                cugeo_geometry_cudf_execute_desc const& descriptor, std::pmr::memory_resource* resource,
                BindingNativeOps const& native_ops) {
      return cugeo::geometry::cudf::test::bind_test_tables(context, program, descriptor, resource,
                                                  native_ops);
    }};

cugeo::geometry::cudf::detail::TableTextIndex append(TablePreflight& table,
                                             std::string_view value) {
  cugeo::geometry::cudf::detail::TableTextIndex range{table.text.size(), value.size()};
  table.text.insert(table.text.end(), value.begin(), value.end());
  return range;
}

using cugeo::geometry::cudf::test::FailingResource;

cugeo_geometry_cudf_status status(auto&& call) {
  try {
    call();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  } catch (std::bad_alloc const&) {
    return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  }
}

struct Fixture final {
  cugeo::geometry::cudf::test::ExpressionProgramFixture program_fixture;
  cugeo_geometry_cudf_context* context{};
  cugeo_geometry_cudf_program* program{};
  cugeo_geometry_cudf_table* table{};
  std::array<cugeo_geometry_cudf_execution_input, 1> inputs{};
  std::array<cugeo_geometry_cudf_memory_envelope, 4> envelopes{};
  std::array<cugeo_geometry_cudf_parameter_value, 2> parameters{};
  std::array<char, 5> parameter_name{{'l', 'i', 'm', 'i', 't'}};
  std::array<char, 4> second_parameter_name{{'f', 'l', 'a', 'g'}};
  cugeo_geometry_cudf_execute_desc descriptor{};

  Fixture() {
    using namespace cugeo::geometry::cudf::detail;
    auto const& authority =
        cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    std::memcpy(program_fixture.fields[0].type_digest.bytes,
                authority.bytes, 32);
    cugeo::geometry::cudf::test::store_digest_words(
        program_fixture.semantics[5].arguments + 3,
        program_fixture.fields[0].type_digest);
    program_fixture.stages[3].input_count = 1;
    program_fixture.stages[4].input_offset = 3;
    program_fixture.stage_inputs[2] = 0;
    program_fixture.stage_inputs[3] = 3;
    program_fixture.descriptor.stage_input_count = 4;
    program_fixture.operations[3].operation_kind = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
    program_fixture.operations[3].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER;
    program_fixture.operations[3].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    program_fixture.operations[3].nullable = 1;
    program_fixture.operations[3].semantic_name = cugeo::geometry::cudf::test::bytes(
        second_parameter_name.data(), second_parameter_name.size());
    program_fixture.operations[3].semantic_detail = {};
    program_fixture.operations[3].input0 = 0;
    program_fixture.operations[3].reference_count = 0;
    program_fixture.operations[3].semantic_count = 2;
    program_fixture.operations[4].reference_offset = 0;
    program_fixture.descriptor.reference_count = 0;
    program_fixture.descriptor.references = nullptr;
    auto& second_capability = program_fixture.semantics[14];
    second_capability.tag = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
    second_capability.arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
    second_capability.arguments[7] = 1;
    auto& second_output = program_fixture.semantics[15];
    second_output.kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT;
    second_output.arguments[0] = 0;
    second_output.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    second_output.arguments[2] = 1;
    std::array<cugeo_geometry_cudf_semantic_record, 7> result_records{};
    std::copy_n(program_fixture.semantics.data() + 18, result_records.size(),
                result_records.data());
    std::copy(result_records.begin(), result_records.end(),
              program_fixture.semantics.begin() + 16);
    program_fixture.boundaries[4].semantic_offset = 16;
    program_fixture.operations[4].semantic_offset = 17;
    program_fixture.descriptor.semantic_count = 23;
    cugeo::geometry::cudf::test::install_dispatch_exact_primitive_types(program_fixture);

    context = create_test_context(program_fixture.backend, std::pmr::get_default_resource());
    auto& context_info = const_cast<cugeo_geometry_cudf_context_info&>(context->info());
    context_info.maximum_rows = 100;
    context_info.input_device_bytes = 100;
    context_info.spatial_device_bytes = 200;
    context_info.relational_device_bytes = 300;
    context_info.export_device_bytes = 400;
    context_info.composite_device_bytes = 1000;
    auto preflight = validate_program(*context, program_fixture.descriptor,
                                      std::pmr::get_default_resource());
    program = copy_program(context, program_fixture.descriptor, preflight,
                           std::pmr::get_default_resource());

    TablePreflight table_metadata(std::pmr::get_default_resource());
    table_metadata.input_id = append(table_metadata, "input");
    table_metadata.row_domain_name = append(table_metadata, "rows");
    table_metadata.row_count = 7;
    table_metadata.table_version = {10, 11};
    table_metadata.table_owner = {12, 13};
    table_metadata.row_domain_version = {14, 15};
    table_metadata.row_domain_owner = {16, 17};
    ColumnPreflight column{};
    column.field_id = 100;
    column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    column.nullable = true;
    column.type_digest = program_fixture.fields[0].type_digest;
    column.field_name = append(table_metadata, "value");
    column.row_count = 7;
    table_metadata.columns.push_back(column);
    table_metadata.field_index.emplace(100, TableFieldIndexEntry{false, 0});
    table = copy_table(context, table_metadata, std::pmr::get_default_resource(),
                       new FakeNativeState, destroy_native);

    inputs[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
    inputs[0].input_id = cugeo::geometry::cudf::test::bytes(
        program_fixture.source.data(), program_fixture.source.size());
    inputs[0].read_id = program_fixture.operations[0].subject_id;
    inputs[0].table = table;
    inputs[0].table_version = table_metadata.table_version;
    inputs[0].table_owner = table_metadata.table_owner;
    for (std::size_t index = 0; index < envelopes.size(); ++index) {
      envelopes[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_memory_envelope);
      envelopes[index].domain = CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + index;
      envelopes[index].bytes = 10 * (index + 1);
    }
    parameters[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parameter_value);
    parameters[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    parameters[0].nullable = program_fixture.operations[2].nullable;
    parameters[0].type_digest = program_fixture.operations[2].type_digest;
    parameters[0].valid = 1;
    parameters[0].name = cugeo::geometry::cudf::test::bytes(parameter_name.data(),
                                                   parameter_name.size());
    parameters[0].value_bits = 23;
    parameters[1] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parameter_value);
    parameters[1].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    parameters[1].nullable = program_fixture.operations[3].nullable;
    parameters[1].type_digest = program_fixture.operations[3].type_digest;
    parameters[1].valid = 0;
    parameters[1].name = cugeo::geometry::cudf::test::bytes(
        second_parameter_name.data(), second_parameter_name.size());

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
    descriptor.input_count = inputs.size();
    descriptor.inputs = inputs.data();
    descriptor.envelope_count = envelopes.size();
    descriptor.envelopes = envelopes.data();
    descriptor.parameter_count = parameters.size();
    descriptor.parameters = parameters.data();
    descriptor.expected_program_identity = program->info().program_identity;
    descriptor.result_version = {21, 22};
    descriptor.result_owner = {23, 24};
    descriptor.result_row_domain_version = table_metadata.row_domain_version;
    descriptor.result_row_domain_owner = table_metadata.row_domain_owner;

    descriptor.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
    descriptor.result_contract.result_contract =
        program_fixture.descriptor.result_contract_digest;
    descriptor.result_contract.physical_program_seal =
        program_fixture.descriptor.physical_program_seal;
  }

  Fixture(Fixture const&) = delete;
  Fixture& operator=(Fixture const&) = delete;
  ~Fixture() {
    cugeo::geometry::cudf::detail::release_table(table);
    program->release();
    context->release();
  }

  std::unique_ptr<ExecutePreflight> run(
      std::pmr::memory_resource* resource = std::pmr::get_default_resource()) {
    return cugeo::geometry::cudf::detail::validate_execute(
        context, program, &descriptor, resource, kNativeOps, &kTestBinder);
  }
};

void success_copies_metadata_and_retains_dependencies() {
  Fixture fixture;
  std::swap(fixture.parameters[0], fixture.parameters[1]);
  auto result = fixture.run();
  assert(result->binding().program() == fixture.program);
  assert(result->binding().inputs().size() == 1);
  assert(result->binding().inputs()[0].table == fixture.table);
  assert(result->parameters().size() == 2);
  assert(result->parameters()[0].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32);
  assert(result->parameters()[0].valid);
  assert(result->parameters()[0].value_bits == 23);
  assert(result->parameters()[1].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
  assert(!result->parameters()[1].valid);
  auto name = result->text(result->parameters()[0].name);
  assert(std::string_view(reinterpret_cast<char const*>(name.data()), name.size()) ==
         "limit");
  assert((result->envelopes() ==
          std::array<std::uint64_t, 4>{10, 20, 30, 40}));
  assert(result->result_rows_known() && result->result_rows() == 7);
  assert(fixture.program->reference_count_for_test() == 2);
  assert(fixture.table->reference_count_for_test() == 2);
  fixture.parameter_name.fill('x');
  fixture.parameters[1].value_bits = 99;
  name = result->text(result->parameters()[0].name);
  assert(std::string_view(reinterpret_cast<char const*>(name.data()), name.size()) ==
         "limit");
  assert(result->parameters()[0].value_bits == 23);
  result.reset();
  assert(fixture.program->reference_count_for_test() == 1);
  assert(fixture.table->reference_count_for_test() == 1);
}

void direct_projection_shape_passes_cpu_preflight() {
  using namespace cugeo::geometry::cudf::detail;
  cugeo::geometry::cudf::test::DirectProjectionProgramFixture fixture;
  auto const& authority =
        cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
  for (auto& field : fixture.fields) {
    std::memcpy(field.type_digest.bytes, authority.bytes, 32);
  }
  cugeo::geometry::cudf::test::store_digest_words(fixture.semantics[5].arguments + 3,
                                         fixture.fields[0].type_digest);
  cugeo::geometry::cudf::test::install_dispatch_exact_primitive_types(fixture);
  auto* context = create_test_context(fixture.backend, std::pmr::get_default_resource());
  auto& info = const_cast<cugeo_geometry_cudf_context_info&>(context->info());
  info.maximum_rows = 100;
  info.input_device_bytes = info.spatial_device_bytes =
      info.relational_device_bytes = info.export_device_bytes = 100;
  info.composite_device_bytes = 400;
  auto program_preflight = validate_program(
      *context, fixture.descriptor, std::pmr::get_default_resource());
  auto* program = copy_program(context, fixture.descriptor, program_preflight,
                               std::pmr::get_default_resource());

  TablePreflight metadata(std::pmr::get_default_resource());
  metadata.input_id = append(metadata, "input");
  metadata.row_domain_name = append(metadata, "rows");
  metadata.row_count = 7;
  metadata.table_version = {31, 32}; metadata.table_owner = {33, 34};
  metadata.row_domain_version = {35, 36}; metadata.row_domain_owner = {37, 38};
  ColumnPreflight column{};
  column.field_id = 100; column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
  column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  column.nullable = true; column.field_name = append(metadata, "value");
  column.type_digest = fixture.fields[0].type_digest;
  column.row_count = 7;
  metadata.columns.push_back(column);
  metadata.field_index.emplace(100, TableFieldIndexEntry{false, 0});
  auto* table = copy_table(context, metadata, std::pmr::get_default_resource(),
                           new FakeNativeState, destroy_native);

  auto input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
  input.input_id = cugeo::geometry::cudf::test::bytes(fixture.source.data(),
                                             fixture.source.size());
  input.read_id = fixture.operations[0].subject_id;
  input.table = table; input.table_version = metadata.table_version;
  input.table_owner = metadata.table_owner;
  std::array<cugeo_geometry_cudf_memory_envelope, 4> envelopes{};
  for (std::size_t index = 0; index < envelopes.size(); ++index) {
    envelopes[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_memory_envelope);
    envelopes[index].domain = CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + index;
  }
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
  descriptor.input_count = 1; descriptor.inputs = &input;
  descriptor.envelope_count = envelopes.size(); descriptor.envelopes = envelopes.data();
  descriptor.expected_program_identity = program->info().program_identity;
  descriptor.result_version = {41, 42}; descriptor.result_owner = {43, 44};
  descriptor.result_row_domain_version = metadata.row_domain_version;
  descriptor.result_row_domain_owner = metadata.row_domain_owner;

  descriptor.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
  descriptor.result_contract.result_contract = fixture.descriptor.result_contract_digest;
  descriptor.result_contract.physical_program_seal =
      fixture.descriptor.physical_program_seal;
  auto result = validate_execute(context, program, &descriptor,
                                 std::pmr::get_default_resource(), kNativeOps,
                                 &kTestBinder);
  assert(result->result_rows_known() && result->result_rows() == 7);
  result.reset();

  auto const int32_max = static_cast<std::uint64_t>(
      std::numeric_limits<std::int32_t>::max());
  info.maximum_rows = int32_max;
  auto& stored = const_cast<TablePreflight&>(table->metadata());
  stored.row_count = int32_max;
  stored.columns[0].row_count = int32_max;
  result = validate_execute(context, program, &descriptor,
                            std::pmr::get_default_resource(), kNativeOps,
                                 &kTestBinder);
  assert(result->result_rows_known() && result->result_rows() == int32_max);
  result.reset();

  auto* schema = const_cast<ProgramExecutionSchema*>(program->execution_schema());
  auto fields = schema->result_fields();
  assert(!fields.empty());
  auto& first = const_cast<ProgramExecutionField&>(fields.front());
  auto const saved = first;
  auto expect_result_type = [&](cugeo_geometry_cudf_status expected, std::uint32_t logical_type,
                                std::uint32_t layout,
                                std::int32_t decimal_precision = 0,
                                std::int32_t decimal_scale = 0,
                                std::uint32_t time_unit =
                                    CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
                                std::uint32_t adjusted =
                                    CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE) {
    first = saved;
    first.logical_type = logical_type;
    first.layout = layout;
    first.decimal_precision = decimal_precision;
    first.decimal_scale = decimal_scale;
    first.time_unit = time_unit;
    first.timestamp_adjusted_to_utc = adjusted;
    if (auto const digest = canonical_value_type_digest(
            logical_type, decimal_precision, decimal_scale, time_unit,
            adjusted, first.nullable)) {
      first.type_digest = *digest;
    }
    assert(status([&] {
      (void)validate_execute(context, program, &descriptor,
                             std::pmr::get_default_resource(), kNativeOps,
                                 &kTestBinder);
    }) == expected);
  };
  expect_result_type(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, 15, 5);
  expect_result_type(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, 18, 5);
  expect_result_type(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, 19, 5);
  expect_result_type(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, 38, 38);
  expect_result_type(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, 39, 5);
  expect_result_type(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT, 15, 5);
  expect_result_type(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT);
  expect_result_type(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
  expect_result_type(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, 0, 0,
                     CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
                     CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);
  expect_result_type(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
  expect_result_type(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, 0, 0,
                     CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND);
  expect_result_type(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT, 0, 0,
                     CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND);
  // A relation's geometry is EWKB under the GEOMETRY_SIDECAR layout.
  expect_result_type(CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR);
  expect_result_type(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                     CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL);
  first = saved;
  release_table(table);
  program->release();
  context->release();
}

void frozen_status_precedence_and_contracts() {
  {
    Fixture fixture;
    fixture.descriptor.expected_program_identity = {};
    fixture.inputs[0].struct_size = 0;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY);
  }
  {
    Fixture fixture;
    fixture.descriptor.expected_program_identity.lo ^= 1;
    fixture.inputs[0].struct_size = 0;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_STALE_DATA);
  }
  {
    Fixture fixture;
    fixture.inputs[0].struct_size = 0;
    fixture.envelopes[0].domain = CUGEO_GEOMETRY_CUDF_MEMORY_EXPORT;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    Fixture fixture;
    fixture.inputs[0].table_version.lo ^= 1;
    fixture.envelopes[0].domain = CUGEO_GEOMETRY_CUDF_MEMORY_EXPORT;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_STALE_DATA);
  }
  {
    Fixture fixture;
    fixture.envelopes[0].domain = CUGEO_GEOMETRY_CUDF_MEMORY_EXPORT;
    fixture.parameters[0].struct_size = 0;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.parameters[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    fixture.descriptor.result_contract.result_contract.bytes[0] ^= 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.descriptor.result_contract.result_contract.bytes[0] ^= 1;
    fixture.descriptor.result_contract.physical_program_seal.bytes[0] ^= 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.descriptor.result_contract.physical_program_seal.bytes[0] ^= 1;
    fixture.descriptor.result_row_domain_version.lo ^= 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.descriptor.result_row_domain_version.lo ^= 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
}

void envelope_and_parameter_edge_cases() {
  {
    Fixture fixture;
    fixture.descriptor.reserved[0] = 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    Fixture fixture;
    fixture.descriptor.input_count = 0;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.descriptor.result_owner = {};
    fixture.inputs[0].struct_size = 0;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY);
  }
  {
    Fixture fixture;
    fixture.descriptor.result_contract.algorithm = 0;
    fixture.inputs[0].struct_size = 0;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.descriptor.envelope_count = 3;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  }
  {
    Fixture fixture;
    fixture.descriptor.envelope_count = 3;
    fixture.descriptor.result_owner = {};
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY);
  }
  {
    Fixture fixture;
    fixture.descriptor.envelope_count = 3;
    fixture.descriptor.envelopes = nullptr;
    fixture.descriptor.result_owner = {};
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.envelopes[0].bytes = 101;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  }
  {
    Fixture fixture;
    fixture.descriptor.parameter_count = 0;
    fixture.descriptor.parameters = nullptr;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    Fixture fixture;
    std::array<cugeo_geometry_cudf_parameter_value, 2> duplicate{
        fixture.parameters[0], fixture.parameters[0]};
    duplicate[1].struct_size = 0;
    fixture.descriptor.parameter_count = duplicate.size();
    fixture.descriptor.parameters = duplicate.data();
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    duplicate[1] = fixture.parameters[0];
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD);
  }
  {
    Fixture fixture;
    fixture.parameters[0].valid = 0;
    fixture.parameters[0].value_bits = 0;
    assert(status([&] { (void)fixture.run(); }) ==
           CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.parameters[0].value_bits = 0x0000000080000000ull;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    Fixture fixture;
    std::vector<char> first_text(
        CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES - fixture.parameter_name.size(), 'x');
    std::array<char, 1> second_text{{'y'}};
    std::array<cugeo_geometry_cudf_parameter_value, 2> supplied{
        fixture.parameters[0], fixture.parameters[1]};
    supplied[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    supplied[0].value_bits = 0;
    supplied[0].text = cugeo::geometry::cudf::test::bytes(first_text.data(),
                                                 first_text.size());
    supplied[1].struct_size = 0;
    supplied[1].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    supplied[1].valid = 1;
    supplied[1].text = cugeo::geometry::cudf::test::bytes(second_text.data(),
                                                 second_text.size());
    fixture.descriptor.parameters = supplied.data();
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    Fixture fixture;
    fixture.parameters[0].reserved[0] = 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    Fixture fixture;
    fixture.parameters[0].name = cugeo::geometry::cudf::test::bytes("other", 5);
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    Fixture fixture;
    auto malformed = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parameter_value);
    malformed.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    malformed.valid = 1;
    malformed.name = cugeo::geometry::cudf::test::bytes("extra", 5);
    malformed.value_bits = 2;
    std::array<cugeo_geometry_cudf_parameter_value, 3> supplied{
        fixture.parameters[0], fixture.parameters[1], malformed};
    fixture.descriptor.parameter_count = supplied.size();
    fixture.descriptor.parameters = supplied.data();
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    Fixture fixture;
    auto int64_value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parameter_value);
    int64_value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    int64_value.valid = 1;
    int64_value.name = cugeo::geometry::cudf::test::bytes("int64", 5);
    int64_value.value_bits = std::numeric_limits<std::uint64_t>::max();
    auto float64_value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parameter_value);
    float64_value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    float64_value.valid = 1;
    float64_value.name = cugeo::geometry::cudf::test::bytes("float64", 7);
    float64_value.value_bits = 0x7ff8000000000042ull;
    auto text_value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parameter_value);
    text_value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    text_value.valid = 1;
    text_value.name = cugeo::geometry::cudf::test::bytes("text", 4);
    text_value.text = cugeo::geometry::cudf::test::bytes("hello", 5);
    std::array<cugeo_geometry_cudf_parameter_value, 5> supplied{
        text_value, fixture.parameters[1], int64_value,
        fixture.parameters[0], float64_value};
    fixture.descriptor.parameter_count = supplied.size();
    fixture.descriptor.parameters = supplied.data();
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
}

void result_shape_limits_and_unsupported_geometry() {
  {
    Fixture fixture;
    fixture.parameters[0].type_digest.bytes[0] ^= 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.parameters[0].decimal_precision = 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.parameters[0].decimal_scale = 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.parameters[0].time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.parameters[0].timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    Fixture fixture;
    fixture.parameters[0].nullable ^= 1;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH);
  }
  {
    Fixture fixture;
    const_cast<cugeo_geometry_cudf_context_info&>(fixture.context->info()).maximum_rows = 6;
    assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  }
  {
    Fixture fixture;
    auto* schema = const_cast<cugeo::geometry::cudf::detail::ProgramExecutionSchema*>(
        fixture.program->execution_schema());
    auto& result = const_cast<ProgramExecutionResult&>(schema->result());
    auto const saved = result.scalar_value;
    result.scalar_value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    result.scalar_value.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
    assert(status([&] { (void)fixture.run(); }) ==
           CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
    result.scalar_value = saved;
  }
}

void every_preflight_allocation_rolls_back_retains() {
  Fixture fixture;
  fixture.descriptor.result_contract.result_contract.bytes[0] ^= 1;
  assert(status([&] { (void)fixture.run(); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  assert(fixture.program->reference_count_for_test() == 1);
  assert(fixture.table->reference_count_for_test() == 1);
  fixture.descriptor.result_contract.result_contract.bytes[0] ^= 1;
  bool succeeded = false;
  std::size_t successful_requests{};
  std::size_t refused_runs = 0;
  for (std::size_t fail_at = 0; fail_at < 128 && !succeeded; ++fail_at) {
    FailingResource resource(fail_at);
    {
      std::unique_ptr<ExecutePreflight> result;
      auto actual = status([&] { result = fixture.run(&resource); });
      if (actual == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        succeeded = true;
        successful_requests = resource.requests();
        assert(resource.refusals() == 0);
      } else {
        assert(actual == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && resource.refusals() != 0);
        ++refused_runs;
      }
    }
    assert(fixture.program->reference_count_for_test() == 1);
    assert(fixture.table->reference_count_for_test() == 1);
    assert(resource.outstanding() == 0);
  }
  assert(succeeded && successful_requests > 5 && refused_runs != 0);
}

}

int main() {
  success_copies_metadata_and_retains_dependencies();
  direct_projection_shape_passes_cpu_preflight();
  frozen_status_precedence_and_contracts();
  envelope_and_parameter_edge_cases();
  result_shape_limits_and_unsupported_geometry();
  every_preflight_allocation_rolls_back_retains();
}
