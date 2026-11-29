// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "program_fixtures.hpp"
#include "program_records.hpp"

#include <array>
#include <cstring>
#include <memory>
#include <memory_resource>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::test {

enum class EqualityOperandForm { field, literal, parameter, to_int64 };
enum class BooleanBinaryCallForm { equal, logical_and, logical_or, is_null };

// Read -> two Field/Literal operands -> Equal -> Project(Equal, Equal) ->
// Result. This fixture is intentionally closed over the primitive equality
// types and explicitly enumerated structural negative forms below. ToInt64 is
// the canonical Int32-to-Int64 scalar dependency used by native execution;
// Float64, Parameter, and pair-domain variants exercise closed validation and
// dispatch boundaries. The repeated projection deliberately preserves one call
// occurrence; the optional reversed references exercise ordered provenance.
struct EqualityProjectionProgramFixture final {
  std::array<char, 5> source{{'i', 'n', 'p', 'u', 't'}};
  std::array<char, 4> row_domain{{'r', 'o', 'w', 's'}};
  std::array<char, 5> field_name{{'v', 'a', 'l', 'u', 'e'}};
  std::array<char, 5> parameter_name{{'r', 'i', 'g', 'h', 't'}};
  std::array<char, 10> equal_name{{'c', 'o', 'r', 'e', ':', 'e', 'q', 'u', 'a', 'l'}};
  std::array<char, 8> and_name{{'c', 'o', 'r', 'e', ':', 'a', 'n', 'd'}};
  std::array<char, 7> or_name{{'c', 'o', 'r', 'e', ':', 'o', 'r'}};
  std::array<char, 12> is_null_name{
    {'c', 'o', 'r', 'e', ':', 'i', 's', '_', 'n', 'u', 'l', 'l'}};
  std::array<char, 11> typed_value_detail{
    {'t', 'y', 'p', 'e', 'd', '_', 'v', 'a', 'l', 'u', 'e'}};
  std::array<char, 13> to_int64_name{{'c', 'o', 'r', 'e', ':', 't', 'o', '_', 'i', 'n', 't', '6', '4'}};
  std::array<char, 16> to_int64_detail{{'i', 'n', 't', 'e', 'g', 'e', 'r', '_', 't', 'o', '_', 'i', 'n', 't', '6', '4'}};
  std::array<char, 8> contract{{'c', 'o', 'n', 't', 'r', 'a', 'c', 't'}};
  std::array<char, 4> seal{{'s', 'e', 'a', 'l'}};
  std::array<char, 7> bool_detail{{'b', 'o', 'o', 'l', 'e', 'a', 'n'}};
  std::array<char, 5> int32_detail{{'i', 'n', 't', '3', '2'}};
  std::array<char, 5> int64_detail{{'i', 'n', 't', '6', '4'}};
  std::array<char, 7> float64_detail{{'f', 'l', 'o', 'a', 't', '6', '4'}};
  std::array<cugeo_geometry_cudf_program_stage, 6> stages{};
  std::array<std::uint32_t, 8> stage_inputs{{0, 0, 0, 1, 2, 0, 3, 4}};
  std::array<cugeo_geometry_cudf_program_boundary, 6> boundaries{};
  std::array<cugeo_geometry_cudf_program_field, 6> fields{};
  std::array<cugeo_geometry_cudf_program_operation, 6> operations{};
  std::vector<cugeo_geometry_cudf_program_reference> references;
  std::vector<cugeo_geometry_cudf_semantic_record> semantics;
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{digest(0x22)};

  EqualityProjectionProgramFixture(
      std::uint32_t logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32,
      std::uint32_t left_nullable = 1,
      std::uint32_t right_nullable = 0,
      EqualityOperandForm right_form = EqualityOperandForm::field,
      bool reverse = false,
      bool same_source = false,
      std::uint32_t result_nullable_override = UINT32_MAX,
      std::uint64_t occurrence_bias = 0,
      bool left_literal = false,
      bool pair_domain = false,
      bool duplicate_call_references = false,
      BooleanBinaryCallForm call_form = BooleanBinaryCallForm::equal) {
    auto const known_type = logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ||
                            logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
                            logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ||
                            logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    auto const known_form = right_form == EqualityOperandForm::field ||
                            right_form == EqualityOperandForm::literal ||
                            right_form == EqualityOperandForm::parameter ||
                            right_form == EqualityOperandForm::to_int64;
    if (!known_type || !known_form || left_nullable > 1 ||
        right_nullable > 1 ||
        (result_nullable_override != UINT32_MAX &&
         result_nullable_override > 1)) {
      throw std::invalid_argument("equality fixture input outside closed test domain");
    }
    if ((call_form == BooleanBinaryCallForm::logical_and ||
         call_form == BooleanBinaryCallForm::logical_or) &&
        logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
      throw std::invalid_argument("Boolean logic fixture operand type");
    }
    auto const nested = right_form == EqualityOperandForm::to_int64;
    auto const input_type = nested
      ? static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_TYPE_INT32) : logical_type;
    auto const output_type = nested
      ? static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_TYPE_INT64) : logical_type;
    auto const result_nullable = result_nullable_override == UINT32_MAX
      ? static_cast<std::uint32_t>(
          call_form == BooleanBinaryCallForm::is_null ? false
          : nested ? right_nullable != 0
                   : left_nullable != 0 || right_nullable != 0)
      : result_nullable_override;

    for (std::size_t index = 0; index < stages.size(); ++index) {
      stages[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[index].stage_id = static_cast<std::uint32_t>(index);
      stages[index].output_boundary_id = static_cast<std::uint32_t>(index);
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
    }
    stages[1].input_count = 1;
    stages[2].input_offset = 1;
    stages[2].input_count = 1;
    stages[3].input_offset = 2;
    stages[3].input_count = 3;
    stages[4].input_offset = 5;
    stages[4].input_count = 2;
    stages[5].input_offset = 7;
    stages[5].input_count = 1;
    if (call_form == BooleanBinaryCallForm::is_null) {
      stage_inputs = {0, 0, 0, 1, 0, 3, 4, 0};
      stages[3].input_count = 2;
      stages[4].input_offset = 4;
      stages[5].input_offset = 6;
    }
    if (nested) {
      stages[2].input_count = 2;
      stages[3].input_offset = 3;
      stages[3].input_count = 2;
      stages[4].input_offset = 5;
      stages[5].input_offset = 7;
      stage_inputs[2] = 1;
      stage_inputs[3] = 0;
      stage_inputs[4] = 2;
      stage_inputs[5] = 0;
      stage_inputs[6] = 3;
      stage_inputs[7] = 4;
    }

    for (std::size_t index = 0; index < boundaries.size(); ++index) {
      boundaries[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[index].boundary_id = static_cast<std::uint32_t>(index);
      boundaries[index].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[index].domain_digest = digest(
        static_cast<std::uint8_t>(0x30 + index));
    }

    auto set_field = [&](std::size_t ordinal, std::uint32_t id,
                         std::uint32_t type, std::uint32_t nullable,
                         cugeo_geometry_cudf_digest256 type_digest) {
      fields[ordinal] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
      fields[ordinal].field_id = id;
      fields[ordinal].logical_type = type;
      fields[ordinal].nullable = nullable;
      fields[ordinal].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      fields[ordinal].name = bytes(field_name.data(), field_name.size());
      fields[ordinal].type_digest = fixture_type_digest(type, nullable);
      (void)type_digest;
    };
    set_field(0, 100, input_type, left_nullable, digest(0x40));
    set_field(1, 101, input_type, right_nullable, digest(0x41));
    set_field(2, 200, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, result_nullable, digest(0x42));
    set_field(3, 201, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, result_nullable, digest(0x43));
    set_field(4, 200, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, result_nullable, digest(0x42));
    set_field(5, 201, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, result_nullable, digest(0x43));

    for (std::size_t index = 0; index < operations.size(); ++index) {
      operations[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[index].stage_id = static_cast<std::uint32_t>(index);
      operations[index].semantic_digest = digest(
        static_cast<std::uint8_t>(0x50 + index));
    }
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[0].semantic_name = bytes(source.data(), source.size());
    operations[0].subject_id = 10;
    operations[1].subject_id = 20 + occurrence_bias;
    if (left_literal) {
      operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
      operations[1].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
      operations[1].logical_type = output_type;
      operations[1].nullable = left_nullable;
      operations[1].value_valid = 1;
      operations[1].value_bits = output_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ? 0 : 3;
    } else {
      operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
      operations[1].input0 = 100;
    }
    operations[2].subject_id = 21 + occurrence_bias;
    if (right_form == EqualityOperandForm::field) {
      operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
      operations[2].input0 = same_source ? 100 : 101;
    } else if (right_form == EqualityOperandForm::literal) {
      operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
      operations[2].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
      operations[2].logical_type = output_type;
      operations[2].nullable = right_nullable;
      operations[2].value_valid = 1;
      operations[2].value_bits = output_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ? 1 : 7;
    } else if (right_form == EqualityOperandForm::parameter) {
      operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
      operations[2].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER;
      operations[2].logical_type = output_type;
      operations[2].nullable = right_nullable;
      operations[2].semantic_name = bytes(parameter_name.data(), parameter_name.size());
    } else {
      operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
      operations[2].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL;
      operations[2].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
      operations[2].nullable = right_nullable;
      operations[2].semantic_name = bytes(to_int64_name.data(), to_int64_name.size());
      operations[2].semantic_detail = bytes(to_int64_detail.data(), to_int64_detail.size());
      operations[2].input0 = 1;
    }
    operations[3].operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    operations[3].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL;
    operations[3].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    operations[3].nullable = result_nullable;
    operations[3].semantic_name = call_form == BooleanBinaryCallForm::equal
      ? bytes(equal_name.data(), equal_name.size())
      : call_form == BooleanBinaryCallForm::logical_and
          ? bytes(and_name.data(), and_name.size())
          : call_form == BooleanBinaryCallForm::logical_or
              ? bytes(or_name.data(), or_name.size())
              : bytes(is_null_name.data(), is_null_name.size());
    auto detail = output_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
      ? bytes(bool_detail.data(), bool_detail.size())
      : output_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32
          ? bytes(int32_detail.data(), int32_detail.size())
          : output_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64
              ? bytes(int64_detail.data(), int64_detail.size())
              : bytes(float64_detail.data(), float64_detail.size());
    operations[3].semantic_detail = call_form == BooleanBinaryCallForm::is_null
      ? bytes(typed_value_detail.data(), typed_value_detail.size()) : detail;
    operations[3].subject_id = 22 + occurrence_bias;
    operations[3].input0 = call_form == BooleanBinaryCallForm::is_null ? 1 : 2;
    operations[4].operation_kind = CUGEO_GEOMETRY_CUDF_OP_PROJECT;
    operations[4].subject_id = 30;
    operations[4].input0 = 10;
    operations[4].input1 = 2;
    operations[5].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[5].input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION;
    operations[5].subject_id = 30;
    for (auto& operation : operations) {
      if (operation.logical_type != 0) {
        operation.type_digest =
            fixture_type_digest(operation.logical_type, operation.nullable);
      }
    }

    references.reserve(nested ? 5 : 4);
    auto append_reference = [&](std::uint64_t id) {
      auto reference = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference);
      reference.kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
      reference.id = id;
      references.push_back(reference);
    };
    if (nested) {
      operations[2].reference_offset = references.size();
      operations[2].reference_count = 1;
      append_reference(20 + occurrence_bias);
    }
    operations[3].reference_offset = references.size();
    operations[3].reference_count =
      call_form == BooleanBinaryCallForm::is_null ? 1 : 2;
    auto const left_id = (nested ? std::uint64_t{21} : std::uint64_t{20}) +
                         occurrence_bias;
    auto const right_id = std::uint64_t{21} + occurrence_bias;
    auto const ordered_left = reverse ? right_id : left_id;
    auto const ordered_right = reverse ? left_id : right_id;
    append_reference(ordered_left);
    if (call_form != BooleanBinaryCallForm::is_null) {
      append_reference(duplicate_call_references ? ordered_left : ordered_right);
    }
    operations[4].reference_offset = references.size();
    operations[4].reference_count = 2;
    append_reference(22 + occurrence_bias);
    append_reference(22 + occurrence_bias);
    operations[5].reference_offset = references.size();

    semantics.reserve(48);
    auto domain_rows = [&](std::uint64_t relation_id = 10) {
      auto record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
      record.kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
      record.tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      record.arguments[0] = relation_id;
      semantics.push_back(record);
    };
    auto row = [&](std::uint64_t tag, std::uint64_t source_id) {
      auto record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
      record.kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
      record.tag = static_cast<std::uint32_t>(tag);
      record.arguments[0] = source_id;
      semantics.push_back(record);
    };
    auto capability = [&](std::uint32_t operation, std::uint32_t inputs,
                          std::uint32_t outputs, std::uint32_t row_behavior,
                          std::uint32_t null_behavior, bool caller = false) {
      auto record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
      record.kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      record.tag = operation;
      record.arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      record.arguments[1] = operation == CUGEO_GEOMETRY_CUDF_OP_READ
        ? CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED : CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
      record.arguments[2] = row_behavior;
      record.arguments[4] = null_behavior;
      record.arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
      record.arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
        (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
        (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                              : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
      record.arguments[7] = (std::uint64_t{inputs} << 32) | outputs;
      semantics.push_back(record);
    };
    auto value = [&](std::uint32_t kind, std::uint32_t ordinal,
                     std::uint32_t type, std::uint32_t nullable) {
      auto record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
      record.kind = kind;
      record.tag = 2;
      record.arguments[0] = ordinal;
      record.arguments[1] = type;
      record.arguments[2] = nullable;
      record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      record.arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      record.text0 = fixture_type_digest_text(type, nullable);
      semantics.push_back(record);
    };
    auto start_boundary = [&](std::size_t boundary, bool relation) {
      boundaries[boundary].field_offset = 2;
      boundaries[boundary].domain_kind = relation
        ? CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS : CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
      boundaries[boundary].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
      boundaries[boundary].semantic_offset = semantics.size();
      domain_rows(relation ? boundaries[boundary].domain0 : 10);
      if (relation) row(CUGEO_GEOMETRY_CUDF_ROW_PRESERVE, boundary == 0 ? 10 : 10);
      boundaries[boundary].semantic_count = relation ? 2 : 1;
    };

    boundaries[0].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[0].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[0].domain0 = 10;
    boundaries[0].field_count = 2;
    boundaries[0].semantic_offset = semantics.size();
    domain_rows(10);
    row(CUGEO_GEOMETRY_CUDF_ROW_SOURCE, 10);
    semantics.back().text0 = bytes(source.data(), source.size());
    semantics.back().text1 = bytes(row_domain.data(), row_domain.size());
    boundaries[0].semantic_count = 2;
    operations[0].semantic_offset = semantics.size();
    capability(CUGEO_GEOMETRY_CUDF_OP_READ, 0, 2, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE,
               CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY);
    value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, input_type, left_nullable);
    value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 1, input_type, right_nullable);
    auto const read_binding = semantics.size();
    semantics.resize(semantics.size() + 3);
    for (std::size_t index = read_binding; index < semantics.size(); ++index) {
      semantics[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    }
    set_read_binding(semantics.data() + read_binding, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
                     bytes(source.data(), source.size()),
                     bytes(row_domain.data(), row_domain.size()),
                     std::span<cugeo_geometry_cudf_program_field const>{fields.data(), 2});
    operations[0].semantic_count = semantics.size() - operations[0].semantic_offset;

    start_boundary(1, false);
    operations[1].semantic_offset = semantics.size();
    if (left_literal) {
      capability(CUGEO_GEOMETRY_CUDF_OP_LITERAL, 0, 1,
                 CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
                 CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY);
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, output_type, left_nullable);
    } else {
      capability(CUGEO_GEOMETRY_CUDF_OP_FIELD, 1, 1, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
                 CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY);
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, input_type, left_nullable);
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, input_type, left_nullable);
    }
    operations[1].semantic_count = semantics.size() - operations[1].semantic_offset;

    start_boundary(2, false);
    operations[2].semantic_offset = semantics.size();
    if (right_form == EqualityOperandForm::field) {
      capability(CUGEO_GEOMETRY_CUDF_OP_FIELD, 1, 1, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
                 CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY);
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, input_type, right_nullable);
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, input_type, right_nullable);
    } else if (right_form == EqualityOperandForm::literal ||
               right_form == EqualityOperandForm::parameter) {
      capability(operations[2].operation_kind, 0, 1,
                 CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
                 CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY);
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, output_type, right_nullable);
    } else {
      capability(CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL, 1, 1,
                 CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
                 CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT);
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, right_nullable);
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_INT64, right_nullable);
    }
    operations[2].semantic_count = semantics.size() - operations[2].semantic_offset;

    if (pair_domain) {
      boundaries[3].field_offset = 2;
      boundaries[3].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
      boundaries[3].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
      boundaries[3].semantic_offset = semantics.size();
      auto domain = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
      domain.kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
      domain.tag = CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR;
      domain.arguments[0] = 10;
      domain.arguments[1] = 10;
      domain.arguments[2] = 1;
      domain.arguments[3] = 1;
      semantics.push_back(domain);
      auto policy = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
      policy.kind = CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY;
      policy.tag = CUGEO_GEOMETRY_CUDF_PAIR_POSITIONAL;
      semantics.push_back(policy);
      boundaries[3].semantic_count = 2;
    } else {
      start_boundary(3, false);
    }
    operations[3].semantic_offset = semantics.size();
    capability(CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL,
               call_form == BooleanBinaryCallForm::is_null ? 1 : 2, 1,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
               call_form == BooleanBinaryCallForm::equal
                 ? CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT
                 : CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED);
    value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, output_type,
          nested ? right_nullable : left_nullable);
    if (call_form != BooleanBinaryCallForm::is_null) {
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1, output_type, right_nullable);
    }
    value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, result_nullable);
    if (pair_domain) {
      semantics[operations[3].semantic_offset].arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR;
    }
    operations[3].semantic_count = semantics.size() - operations[3].semantic_offset;

    boundaries[4].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[4].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[4].domain0 = 30;
    boundaries[4].field_offset = 2;
    boundaries[4].field_count = 2;
    start_boundary(4, true);
    operations[4].semantic_offset = semantics.size();
    capability(CUGEO_GEOMETRY_CUDF_OP_PROJECT, 2, 2, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY);
    for (std::uint32_t ordinal = 0; ordinal < 2; ++ordinal)
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, ordinal, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, result_nullable);
    for (std::uint32_t ordinal = 0; ordinal < 2; ++ordinal)
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, ordinal, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, result_nullable);
    operations[4].semantic_count = semantics.size() - operations[4].semantic_offset;

    boundaries[5] = boundaries[4];
    boundaries[5].boundary_id = 5;
    boundaries[5].field_offset = 4;
    boundaries[5].semantic_offset = semantics.size();
    domain_rows(30);
    row(CUGEO_GEOMETRY_CUDF_ROW_PRESERVE, 10);
    boundaries[5].semantic_count = 2;
    operations[5].semantic_offset = semantics.size();
    capability(CUGEO_GEOMETRY_CUDF_OP_RESULT, 2, 2, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, true);
    for (std::uint32_t ordinal = 0; ordinal < 2; ++ordinal)
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, ordinal, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, result_nullable);
    for (std::uint32_t ordinal = 0; ordinal < 2; ++ordinal)
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, ordinal, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, result_nullable);
    auto result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    result.kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    result.tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    result.arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    result.text0 = bytes(contract.data(), contract.size());
    result.text1 = bytes(seal.data(), seal.size());
    semantics.push_back(result);
    operations[5].semantic_count = semantics.size() - operations[5].semantic_offset;

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor.stage_count = stages.size();
    descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size();
    descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size();
    descriptor.boundaries = boundaries.data();
    descriptor.field_count = fields.size();
    descriptor.fields = fields.data();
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
};

}
