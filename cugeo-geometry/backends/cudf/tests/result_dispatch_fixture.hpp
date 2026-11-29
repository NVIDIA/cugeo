// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "program_fixtures.hpp"
#include "context_core.hpp"
#include "execution_binding.hpp"
#include "program_records.hpp"
#include "table_records.hpp"
#include "test_table_binding.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <memory_resource>
#include <vector>

namespace cugeo::geometry::cudf::test {

// Read(two fields) -> Field + Field -> Project(three occurrences) -> Result.
// Project order is B, A, B so dispatch must preserve both reordering and aliasing.
struct ResultDispatchProgramFixture final {
  std::array<char, 5> source{{'i', 'n', 'p', 'u', 't'}};
  std::array<char, 4> row_domain{{'r', 'o', 'w', 's'}};
  std::array<char, 4> same_name{{'s', 'a', 'm', 'e'}};
  std::array<char, 8> contract{{'c','o','n','t','r','a','c','t'}};
  std::array<char, 4> seal{{'s','e','a','l'}};
  std::array<cugeo_geometry_cudf_program_stage, 5> stages{};
  std::array<std::uint32_t, 6> stage_inputs{{0, 0, 0, 1, 2, 3}};
  std::array<cugeo_geometry_cudf_program_boundary, 5> boundaries{};
  std::vector<cugeo_geometry_cudf_program_field> fields;
  std::array<cugeo_geometry_cudf_program_operation, 5> operations{};
  std::vector<cugeo_geometry_cudf_program_reference> references;
  std::vector<cugeo_geometry_cudf_semantic_record> semantics;
  std::vector<std::array<std::uint8_t, 64>> semantic_type_digests;
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{digest(0x22)};

  explicit ResultDispatchProgramFixture(std::size_t output_count = 3)
      : fields(2 + 2 * output_count), references(output_count),
        semantics(23 + 4 * output_count),
        semantic_type_digests(23 + 4 * output_count) {
    for (std::size_t index = 0; index < stages.size(); ++index) {
      stages[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[index].stage_id = static_cast<std::uint32_t>(index);
      stages[index].output_boundary_id = static_cast<std::uint32_t>(index);
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
    }
    stages[1].input_count = 1;
    stages[2].input_offset = 1; stages[2].input_count = 1;
    stages[3].input_offset = 2; stages[3].input_count = 3;
    stages[4].input_offset = 5; stages[4].input_count = 1;

    for (std::size_t index = 0; index < boundaries.size(); ++index) {
      boundaries[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[index].boundary_id = static_cast<std::uint32_t>(index);
      boundaries[index].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[index].domain_digest = digest(static_cast<std::uint8_t>(0x30 + index));
    }
    boundaries[0].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[0].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[0].domain0 = 10;
    boundaries[0].field_count = 2;
    boundaries[0].semantic_count = 2;
    boundaries[1].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
    boundaries[1].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[1].field_offset = 2;
    boundaries[1].semantic_offset = 8;
    boundaries[1].semantic_count = 1;
    boundaries[2] = boundaries[1];
    boundaries[2].boundary_id = 2;
    boundaries[2].semantic_offset = 12;
    boundaries[2].domain_digest = digest(0x32);
    boundaries[3].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[3].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    boundaries[3].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[3].boundary_id = 3;
    boundaries[3].domain0 = 30;
    boundaries[3].field_offset = 2;
    boundaries[3].field_count = output_count;
    boundaries[3].semantic_offset = 16;
    boundaries[3].semantic_count = 2;
    boundaries[3].domain_digest = digest(0x33);
    boundaries[4] = boundaries[3];
    boundaries[4].boundary_id = 4;
    boundaries[4].field_offset = 2 + output_count;
    boundaries[4].semantic_offset = 19 + 2 * output_count;
    boundaries[4].domain_digest = digest(0x34);

    auto set_field = [&](std::size_t ordinal, std::uint32_t id) {
      fields[ordinal] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
      fields[ordinal].field_id = id;
      fields[ordinal].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      fields[ordinal].nullable = 1;
      fields[ordinal].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      fields[ordinal].name = bytes(same_name.data(), same_name.size());
      auto const& authority = fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
      std::memcpy(fields[ordinal].type_digest.bytes,
                  authority.bytes, 32);
    };
    set_field(0, 100); set_field(1, 101);
    for (std::size_t index = 0; index < output_count; ++index) {
      set_field(2 + index, static_cast<std::uint32_t>(200 + index));
      set_field(2 + output_count + index,
                static_cast<std::uint32_t>(200 + index));
    }

    for (std::size_t index = 0; index < operations.size(); ++index) {
      operations[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[index].stage_id = static_cast<std::uint32_t>(index);
      operations[index].semantic_digest = digest(static_cast<std::uint8_t>(0x50 + index));
    }
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[0].semantic_name = bytes(source.data(), source.size());
    operations[0].subject_id = 10;
    operations[0].semantic_offset = 2;
    operations[0].semantic_count = 6;
    operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
    operations[1].subject_id = 20;
    operations[1].input0 = 100;
    operations[1].semantic_offset = 9;
    operations[1].semantic_count = 3;
    operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
    operations[2].subject_id = 21;
    operations[2].input0 = 101;
    operations[2].semantic_offset = 13;
    operations[2].semantic_count = 3;
    operations[3].operation_kind = CUGEO_GEOMETRY_CUDF_OP_PROJECT;
    operations[3].subject_id = 30;
    operations[3].input0 = 10;
    operations[3].input1 = references.size();
    operations[3].reference_count = references.size();
    operations[3].semantic_offset = 18;
    operations[3].semantic_count = 1 + 2 * output_count;
    operations[4].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[4].input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION;
    operations[4].subject_id = 30;
    operations[4].reference_offset = references.size();
    operations[4].semantic_offset = 21 + 2 * output_count;
    operations[4].semantic_count = 2 + 2 * output_count;

    for (auto& reference : references) {
      reference = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference);
      reference.kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
    }
    for (std::size_t index = 0; index < references.size(); ++index) {
      references[index].id = index % 2 == 0 ? 21 : 20;
    }

    for (auto& record : semantics) record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    auto domain = [&](std::size_t index) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
      semantics[index].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[index].arguments[0] = 10;
    };
    auto capability = [&](std::size_t index, std::uint32_t operation,
                          std::uint32_t ordering, std::uint32_t row_behavior,
                          std::uint32_t inputs, std::uint32_t outputs,
                          bool caller = false) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      semantics[index].tag = operation;
      semantics[index].arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[index].arguments[1] = ordering;
      semantics[index].arguments[2] = row_behavior;
      semantics[index].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
      semantics[index].arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
      semantics[index].arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
          (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
          (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                                : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
      semantics[index].arguments[7] =
          (std::uint64_t{inputs} << 32) | outputs;
    };
    auto value = [&](std::size_t index, std::uint32_t kind,
                     std::uint32_t ordinal) {
      set_value_type(index, kind, ordinal, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    };

    domain(0);
    semantics[1].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    semantics[1].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
    semantics[1].arguments[0] = 10;
    semantics[1].text0 = bytes(source.data(), source.size());
    semantics[1].text1 = bytes(row_domain.data(), row_domain.size());
    capability(2, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE, 0, 2);
    value(3, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
    value(4, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 1);
    set_read_binding(semantics.data() + 5, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
                     bytes(source.data(), source.size()),
                     bytes(row_domain.data(), row_domain.size()),
                     std::span<cugeo_geometry_cudf_program_field const>{fields.data(), 2});
    domain(8);
    capability(9, CUGEO_GEOMETRY_CUDF_OP_FIELD, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN, 1, 1);
    value(10, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0);
    value(11, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
    domain(12);
    capability(13, CUGEO_GEOMETRY_CUDF_OP_FIELD, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN, 1, 1);
    value(14, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0);
    value(15, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
    domain(16);
    semantics[16].arguments[0] = 30;
    semantics[17].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    semantics[17].tag = CUGEO_GEOMETRY_CUDF_ROW_PRESERVE;
    semantics[17].arguments[0] = 10;
    capability(18, CUGEO_GEOMETRY_CUDF_OP_PROJECT, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
               static_cast<std::uint32_t>(output_count),
               static_cast<std::uint32_t>(output_count));
    for (std::uint32_t index = 0; index < output_count; ++index) {
      value(19 + index, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, index);
      value(19 + output_count + index, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, index);
    }
    semantics[19 + 2 * output_count] = semantics[16];
    semantics[20 + 2 * output_count] = semantics[17];
    capability(21 + 2 * output_count, CUGEO_GEOMETRY_CUDF_OP_RESULT,
               CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
               static_cast<std::uint32_t>(output_count),
               static_cast<std::uint32_t>(output_count), true);
    for (std::uint32_t index = 0; index < output_count; ++index) {
      value(22 + 2 * output_count + index, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, index);
      value(22 + 3 * output_count + index, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, index);
    }
    auto& result_contract = semantics[22 + 4 * output_count];
    result_contract.kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    result_contract.tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    result_contract.arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    result_contract.text0 = bytes(contract.data(), contract.size());
    result_contract.text1 = bytes(seal.data(), seal.size());

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor.stage_count = stages.size(); descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size();
    descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size();
    descriptor.boundaries = boundaries.data();
    descriptor.field_count = fields.size(); descriptor.fields = fields.data();
    descriptor.operation_count = operations.size();
    descriptor.operations = operations.data();
    descriptor.reference_count = references.size();
    descriptor.references = references.data();
    descriptor.semantic_count = semantics.size();
    descriptor.semantics = semantics.data();
    descriptor.canonical_plan_digest = digest(0x71);
    descriptor.declaration_digest = digest(0x72);
    descriptor.physical_program_seal = digest(0x74);
    descriptor.result_contract_digest = digest(0x75);
    descriptor.required_backend_digest = backend;
    assign_single_operation_stages(stages, operations);
  }

  void set_value_type(std::size_t index, std::uint32_t kind,
                      std::uint32_t ordinal, std::uint32_t logical_type,
                      std::uint32_t nullable) {
    auto const& authority = fixture_type_digest(logical_type, nullable);
    cugeo_geometry_cudf_digest256 digest{};
    std::memcpy(digest.bytes, authority.bytes, 32);
    set_value_contract(semantics[index], semantic_type_digests[index], kind,
                       ordinal, logical_type, nullable,
                       logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                         ? CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT
                         : CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                       digest);
  }
};

// Canonical primitive value-type digest text (Decimal(15,5), Timestamp(ms),
// Duration(us) where a precision or unit applies).
inline cugeo_geometry_cudf_bytes dispatch_type_digest_text(std::uint32_t logical_type,
                                             std::uint32_t nullable) {
  return fixture_type_digest_text(logical_type, nullable);
}

template <class Fixture>
inline void install_dispatch_exact_primitive_types(Fixture& fixture) {
  for (auto& field : fixture.fields) {
    auto const& authority = fixture_type_digest(
      field.logical_type, field.nullable);
    std::memcpy(field.type_digest.bytes, authority.bytes, 32);
  }
  for (auto& operation : fixture.operations) {
    if (operation.logical_type == 0) continue;
    auto const& authority = fixture_type_digest(
      operation.logical_type, operation.nullable);
    std::memcpy(operation.type_digest.bytes, authority.bytes, 32);
  }
  for (auto& record : fixture.semantics) {
    if (record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT ||
        record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT) {
      record.text0 = dispatch_type_digest_text(
        static_cast<std::uint32_t>(record.arguments[1]),
        static_cast<std::uint32_t>(record.arguments[2]));
      continue;
    }
    if (record.kind != CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD) continue;
    auto const field_id = static_cast<std::uint32_t>(record.arguments[2]);
    auto const found = std::find_if(
      fixture.fields.begin(), fixture.fields.end(),
      [&](auto const& field) { return field.field_id == field_id; });
    if (found != fixture.fields.end()) {
      store_digest_words(record.arguments + 3, found->type_digest);
    }
  }
}

struct ResultDispatchNativeState final {
  std::uint32_t marker{0xc0ffee};
};

inline void destroy_result_dispatch_native(void* state) noexcept {
  delete static_cast<ResultDispatchNativeState*>(state);
}

inline bool result_dispatch_ordinary(void const* state, std::size_t ordinal,
                                     detail::ColumnPreflight const& column) noexcept {
  auto const* native = static_cast<ResultDispatchNativeState const*>(state);
  return native != nullptr && native->marker == 0xc0ffee && ordinal < 2 &&
         column.field_id == 100 + ordinal;
}

inline bool result_dispatch_geometry(void const*, std::size_t,
                                     detail::VerifiedGeometryFacts*) noexcept {
  return false;
}

inline detail::TableTextIndex append_result_dispatch_text(
  detail::TablePreflight& table, std::string_view value) {
  detail::TableTextIndex range{table.text.size(), value.size()};
  table.text.insert(table.text.end(), value.begin(), value.end());
  return range;
}

struct ResultDispatchRuntimeFixture final {
  ResultDispatchProgramFixture fixture;
  cugeo_geometry_cudf_context* context{};
  cugeo_geometry_cudf_program* program{};
  cugeo_geometry_cudf_table* table{};
  cugeo_geometry_cudf_execution_input input{};
  cugeo_geometry_cudf_execute_desc execute{};

  explicit ResultDispatchRuntimeFixture(std::size_t output_count = 3)
      : fixture(output_count) {
    using namespace detail;
    auto const& authority = fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    for (auto& field : fixture.fields) {
      std::memcpy(field.type_digest.bytes, authority.bytes, 32);
    }
    store_digest_words(fixture.semantics[6].arguments + 3,
                       fixture.fields[0].type_digest);
    store_digest_words(fixture.semantics[7].arguments + 3,
                       fixture.fields[1].type_digest);

    context = create_test_context(fixture.backend, std::pmr::get_default_resource());
    auto program_preflight = validate_program(
      *context, fixture.descriptor, std::pmr::get_default_resource());
    program = copy_program(context, fixture.descriptor, program_preflight,
                           std::pmr::get_default_resource());

    TablePreflight metadata(std::pmr::get_default_resource());
    metadata.input_id = append_result_dispatch_text(metadata, "input");
    metadata.row_domain_name = append_result_dispatch_text(metadata, "rows");
    metadata.row_count = 7;
    metadata.table_version = {31, 32}; metadata.table_owner = {33, 34};
    metadata.row_domain_version = {35, 36}; metadata.row_domain_owner = {37, 38};
    for (std::size_t ordinal = 0; ordinal < 2; ++ordinal) {
      ColumnPreflight column{};
      column.field_id = 100 + ordinal;
      column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      column.nullable = true;
      column.type_digest = fixture.fields[ordinal].type_digest;
      column.field_name = append_result_dispatch_text(metadata, "same");
      column.row_count = metadata.row_count;
      metadata.columns.push_back(column);
      metadata.field_index.emplace(column.field_id,
                                   TableFieldIndexEntry{false, ordinal});
    }
    table = copy_table(context, metadata, std::pmr::get_default_resource(),
                       new ResultDispatchNativeState,
                       destroy_result_dispatch_native);

    input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
    input.input_id = bytes(fixture.source.data(), fixture.source.size());
    input.read_id = fixture.operations[0].subject_id;
    input.table = table;
    input.table_version = metadata.table_version;
    input.table_owner = metadata.table_owner;
    execute = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
    execute.input_count = 1;
    execute.inputs = &input;
    execute.expected_program_identity = program->info().program_identity;
    execute.result_version = {41, 42}; execute.result_owner = {43, 44};
    execute.result_row_domain_version = metadata.row_domain_version;
    execute.result_row_domain_owner = metadata.row_domain_owner;

    execute.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
    execute.result_contract.result_contract = fixture.descriptor.result_contract_digest;
    execute.result_contract.physical_program_seal =
      fixture.descriptor.physical_program_seal;
  }

  ResultDispatchRuntimeFixture(ResultDispatchRuntimeFixture const&) = delete;
  ResultDispatchRuntimeFixture& operator=(ResultDispatchRuntimeFixture const&) = delete;

  ~ResultDispatchRuntimeFixture() {
    detail::release_table(table);
    program->release();
    context->release();
  }

  [[nodiscard]] std::unique_ptr<detail::ProgramTableBinding> bind(
    std::pmr::memory_resource* resource = std::pmr::get_default_resource()) {
    constexpr detail::BindingNativeOps native_ops{
      result_dispatch_ordinary, result_dispatch_geometry};
    return test::bind_test_tables(context, program, execute, resource, native_ops);
  }
};

// Read -> Field + Literal -> Project(Literal, Field, Literal) -> Result.
// This fixture exercises CPU-only planning for one fixed-width literal at a
// time. Production authority binds its typed literal contract independently
// of the payload bits while the normalized program digest remains exact.
struct LiteralProjectionRuntimeFixture final {
  ResultDispatchProgramFixture fixture{3};
  cugeo_geometry_cudf_context* context{};
  cugeo_geometry_cudf_program* program{};
  cugeo_geometry_cudf_table* table{};
  cugeo_geometry_cudf_execution_input input{};
  cugeo_geometry_cudf_execute_desc execute{};

  LiteralProjectionRuntimeFixture(std::uint32_t logical_type,
                                  std::uint32_t nullable,
                                  std::uint32_t valid,
                                  std::uint64_t bits,
                                  bool parameter = false) {
    using namespace detail;
    auto const& input_authority = fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    for (std::size_t index = 0; index < 2; ++index) {
      std::memcpy(fixture.fields[index].type_digest.bytes,
                  input_authority.bytes, 32);
    }
    store_digest_words(fixture.semantics[6].arguments + 3,
                       fixture.fields[0].type_digest);
    store_digest_words(fixture.semantics[7].arguments + 3,
                       fixture.fields[1].type_digest);

    auto& literal = fixture.operations[2];
    literal.operation_kind = parameter ? CUGEO_GEOMETRY_CUDF_OP_PARAMETER : CUGEO_GEOMETRY_CUDF_OP_LITERAL;
    literal.semantic_kind = parameter ? CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER
                                      : CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
    literal.semantic_name = parameter
      ? bytes(fixture.same_name.data(), fixture.same_name.size())
      : cugeo_geometry_cudf_bytes{};
    literal.logical_type = logical_type;
    literal.nullable = nullable;
    literal.value_valid = parameter ? 0 : valid;
    literal.value_bits = parameter ? 0 : bits;
    literal.input0 = 0;
    literal.semantic_count = 2;
    fixture.semantics[13].tag = literal.operation_kind;
    fixture.semantics[13].arguments[7] = 1;
    fixture.semantics.erase(fixture.semantics.begin() + 14);
    for (std::size_t index : {std::size_t{3}, std::size_t{4}}) {
      --fixture.boundaries[index].semantic_offset;
    }
    --fixture.operations[3].semantic_offset;
    --fixture.operations[4].semantic_offset;

    auto const& literal_authority =
      fixture_type_digest(logical_type, nullable);
    std::memcpy(literal.type_digest.bytes, literal_authority.bytes, 32);
    for (std::size_t index : {std::size_t{2}, std::size_t{4},
                              std::size_t{5}, std::size_t{7}}) {
      fixture.fields[index].logical_type = logical_type;
      fixture.fields[index].nullable = nullable;
      std::memcpy(fixture.fields[index].type_digest.bytes,
                  literal_authority.bytes, 32);
    }
    auto set_value_type = [&](std::size_t index, std::uint32_t type,
                              std::uint32_t is_nullable) {
      auto const kind = fixture.semantics[index].kind;
      auto const ordinal = static_cast<std::uint32_t>(
        fixture.semantics[index].arguments[0]);
      fixture.set_value_type(index, kind, ordinal, type, is_nullable);
    };
    set_value_type(14, logical_type, nullable);
    // Project inputs/outputs and Result inputs/outputs are Literal, Field,
    // Literal in order. Repeated references retain one occurrence identity.
    for (std::size_t base : {std::size_t{18}, std::size_t{21},
                             std::size_t{27}, std::size_t{30}}) {
      set_value_type(base, logical_type, nullable);
      set_value_type(base + 1, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
      set_value_type(base + 2, logical_type, nullable);
    }
    fixture.descriptor.semantic_count = fixture.semantics.size();
    fixture.descriptor.semantics = fixture.semantics.data();

    context = create_test_context(fixture.backend, std::pmr::get_default_resource());
    auto program_preflight = validate_program(
      *context, fixture.descriptor, std::pmr::get_default_resource());
    program = copy_program(context, fixture.descriptor, program_preflight,
                           std::pmr::get_default_resource());

    TablePreflight metadata(std::pmr::get_default_resource());
    metadata.input_id = append_result_dispatch_text(metadata, "input");
    metadata.row_domain_name = append_result_dispatch_text(metadata, "rows");
    metadata.row_count = 7;
    metadata.table_version = {31, 32}; metadata.table_owner = {33, 34};
    metadata.row_domain_version = {35, 36}; metadata.row_domain_owner = {37, 38};
    for (std::size_t ordinal = 0; ordinal < 2; ++ordinal) {
      ColumnPreflight column{};
      column.field_id = 100 + ordinal;
      column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      column.nullable = true;
      column.type_digest = fixture.fields[ordinal].type_digest;
      column.field_name = append_result_dispatch_text(metadata, "same");
      column.row_count = metadata.row_count;
      metadata.columns.push_back(column);
      metadata.field_index.emplace(column.field_id,
                                   TableFieldIndexEntry{false, ordinal});
    }
    table = copy_table(context, metadata, std::pmr::get_default_resource(),
                       new ResultDispatchNativeState,
                       destroy_result_dispatch_native);
    input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
    input.input_id = bytes(fixture.source.data(), fixture.source.size());
    input.read_id = fixture.operations[0].subject_id;
    input.table = table;
    input.table_version = metadata.table_version;
    input.table_owner = metadata.table_owner;
    execute = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
    execute.input_count = 1;
    execute.inputs = &input;
    execute.expected_program_identity = program->info().program_identity;
    execute.result_version = {41, 42}; execute.result_owner = {43, 44};
    execute.result_row_domain_version = metadata.row_domain_version;
    execute.result_row_domain_owner = metadata.row_domain_owner;

    execute.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
    execute.result_contract.result_contract = fixture.descriptor.result_contract_digest;
    execute.result_contract.physical_program_seal =
      fixture.descriptor.physical_program_seal;
  }

  LiteralProjectionRuntimeFixture(LiteralProjectionRuntimeFixture const&) = delete;
  LiteralProjectionRuntimeFixture& operator=(LiteralProjectionRuntimeFixture const&) = delete;

  ~LiteralProjectionRuntimeFixture() {
    detail::release_table(table);
    if (program != nullptr) program->release();
    if (context != nullptr) context->release();
  }

  [[nodiscard]] std::unique_ptr<detail::ProgramTableBinding> bind() {
    constexpr detail::BindingNativeOps native_ops{
      result_dispatch_ordinary, result_dispatch_geometry};
    return test::bind_test_tables(context, program, execute,
                                  std::pmr::get_default_resource(), native_ops);
  }
};

struct ZeroColumnProgramFixture final {
  std::array<char, 5> source{{'i', 'n', 'p', 'u', 't'}};
  std::array<char, 4> row_domain{{'r', 'o', 'w', 's'}};
  std::array<char, 8> contract{{'c','o','n','t','r','a','c','t'}};
  std::array<char, 4> seal{{'s','e','a','l'}};
  std::array<cugeo_geometry_cudf_program_stage, 2> stages{};
  std::array<std::uint32_t, 1> stage_inputs{{0}};
  std::array<cugeo_geometry_cudf_program_boundary, 2> boundaries{};
  std::array<cugeo_geometry_cudf_program_operation, 2> operations{};
  std::array<cugeo_geometry_cudf_semantic_record, 8> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{digest(0x22)};

  ZeroColumnProgramFixture() {
    for (std::size_t index = 0; index < 2; ++index) {
      stages[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[index].stage_id = index;
      stages[index].output_boundary_id = index;
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
      boundaries[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[index].boundary_id = index;
      boundaries[index].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
      boundaries[index].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[index].ordering = index == 0 ? CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED
                                               : CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
      boundaries[index].domain0 = 10;
      boundaries[index].semantic_offset = index == 0 ? 0 : 4;
      boundaries[index].semantic_count = 2;
      boundaries[index].domain_digest = digest(static_cast<std::uint8_t>(0x31 + index));
      operations[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[index].stage_id = index;
      operations[index].semantic_digest = digest(static_cast<std::uint8_t>(0x50 + index));
    }
    stages[1].input_count = 1;
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[0].semantic_name = bytes(source.data(), source.size());
    operations[0].subject_id = 10;
    operations[0].semantic_offset = 2;
    operations[0].semantic_count = 2;
    operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[1].input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION;
    operations[1].subject_id = 10;
    operations[1].semantic_offset = 6;
    operations[1].semantic_count = 2;

    for (auto& record : semantics) record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    auto domain = [&](std::size_t index) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
      semantics[index].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[index].arguments[0] = 10;
    };
    auto row = [&](std::size_t index) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
      semantics[index].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
      semantics[index].arguments[0] = 10;
      semantics[index].text0 = bytes(source.data(), source.size());
      semantics[index].text1 = bytes(row_domain.data(), row_domain.size());
    };
    auto capability = [&](std::size_t index, std::uint32_t operation,
                          std::uint32_t ordering, std::uint32_t row_behavior,
                          bool caller) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      semantics[index].tag = operation;
      semantics[index].arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[index].arguments[1] = ordering;
      semantics[index].arguments[2] = row_behavior;
      semantics[index].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
      semantics[index].arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
      semantics[index].arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
        (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
        (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                              : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
    };
    domain(0); row(1);
    capability(2, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE, false);
    set_read_binding(semantics.data() + 3, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
                     bytes(source.data(), source.size()),
                     bytes(row_domain.data(), row_domain.size()), {});
    domain(4); row(5);
    capability(6, CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT, true);
    semantics[7].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    semantics[7].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    semantics[7].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    semantics[7].text0 = bytes(contract.data(), contract.size());
    semantics[7].text1 = bytes(seal.data(), seal.size());

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor.stage_count = stages.size(); descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size();
    descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size();
    descriptor.boundaries = boundaries.data();
    descriptor.operation_count = operations.size();
    descriptor.operations = operations.data();
    descriptor.semantic_count = semantics.size();
    descriptor.semantics = semantics.data();
    descriptor.canonical_plan_digest = digest(0x71);
    descriptor.declaration_digest = digest(0x72);
    descriptor.physical_program_seal = digest(0x74);
    descriptor.result_contract_digest = digest(0x75);
    descriptor.required_backend_digest = backend;
    assign_single_operation_stages(stages, operations);
  }
};

struct ZeroColumnRuntimeFixture final {
  ZeroColumnProgramFixture fixture;
  cugeo_geometry_cudf_context* context{};
  cugeo_geometry_cudf_program* program{};
  cugeo_geometry_cudf_table* table{};
  cugeo_geometry_cudf_execution_input input{};
  cugeo_geometry_cudf_execute_desc execute{};

  ZeroColumnRuntimeFixture() {
    using namespace detail;
    context = create_test_context(fixture.backend, std::pmr::get_default_resource());
    auto preflight = validate_program(*context, fixture.descriptor,
                                      std::pmr::get_default_resource());
    program = copy_program(context, fixture.descriptor, preflight,
                           std::pmr::get_default_resource());
    TablePreflight metadata(std::pmr::get_default_resource());
    metadata.input_id = append_result_dispatch_text(metadata, "input");
    metadata.row_domain_name = append_result_dispatch_text(metadata, "rows");
    metadata.row_count = 19;
    metadata.table_version = {31, 32}; metadata.table_owner = {33, 34};
    metadata.row_domain_version = {35, 36}; metadata.row_domain_owner = {37, 38};
    table = copy_table(context, metadata, std::pmr::get_default_resource(),
                       new ResultDispatchNativeState,
                       destroy_result_dispatch_native);
    input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
    input.input_id = bytes(fixture.source.data(), fixture.source.size());
    input.read_id = fixture.operations[0].subject_id;
    input.table = table;
    input.table_version = metadata.table_version;
    input.table_owner = metadata.table_owner;
    execute = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
    execute.input_count = 1; execute.inputs = &input;
    execute.expected_program_identity = program->info().program_identity;
    execute.result_version = {41, 42}; execute.result_owner = {43, 44};
    execute.result_row_domain_version = metadata.row_domain_version;
    execute.result_row_domain_owner = metadata.row_domain_owner;

    execute.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
    execute.result_contract.result_contract = fixture.descriptor.result_contract_digest;
    execute.result_contract.physical_program_seal = fixture.descriptor.physical_program_seal;
  }

  ~ZeroColumnRuntimeFixture() {
    detail::release_table(table);
    program->release();
    context->release();
  }

  [[nodiscard]] std::unique_ptr<detail::ProgramTableBinding> bind() {
    constexpr detail::BindingNativeOps native_ops{
      result_dispatch_ordinary, result_dispatch_geometry};
    return test::bind_test_tables(context, program, execute,
                                  std::pmr::get_default_resource(), native_ops);
  }
};

}
