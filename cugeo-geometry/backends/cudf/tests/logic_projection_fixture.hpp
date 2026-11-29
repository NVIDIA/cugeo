// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "equality_projection_fixture.hpp"

#include <array>
#include <initializer_list>
#include <vector>

namespace cugeo::geometry::cudf::test {

enum class LogicOuterCallForm { logical_not, is_null, equal };

// Read -> Boolean fields -> inner scalar -> outer scalar -> repeated Project
// -> Result. The default remains AND -> NOT. Focused variants construct fully
// valid IsNull/Equal consumers over Equal/IsNull/logic producers. The first
// scalar is intentionally not a projected terminal: it proves that the native
// planner follows the reachable DAG and preserves topological reuse.
struct LogicProjectionProgramFixture final {
  EqualityProjectionProgramFixture base;
  std::array<char, 8> not_name{{'c', 'o', 'r', 'e', ':', 'n', 'o', 't'}};
  std::vector<cugeo_geometry_cudf_program_stage> stages;
  std::vector<std::uint32_t> stage_inputs;
  std::vector<cugeo_geometry_cudf_program_boundary> boundaries;
  std::vector<cugeo_geometry_cudf_program_field> fields;
  std::vector<cugeo_geometry_cudf_program_operation> operations;
  std::vector<cugeo_geometry_cudf_program_reference> references;
  std::vector<cugeo_geometry_cudf_semantic_record> semantics;
  cugeo_geometry_cudf_program_desc descriptor{};

  explicit LogicProjectionProgramFixture(
      BooleanBinaryCallForm form = BooleanBinaryCallForm::logical_and,
      LogicOuterCallForm outer_form = LogicOuterCallForm::logical_not)
      : base(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 1, 1, EqualityOperandForm::field, false,
             false, UINT32_MAX, 0, false, false, false, form) {
    auto const outer_equal = outer_form == LogicOuterCallForm::equal;
    auto const outer_is_null = outer_form == LogicOuterCallForm::is_null;
    auto const inner_is_null = form == BooleanBinaryCallForm::is_null;
    auto const inner_nullable = static_cast<std::uint32_t>(!inner_is_null);
    auto const outer_nullable = static_cast<std::uint32_t>(
      !outer_is_null && (outer_equal || !inner_is_null));
    stages.assign(base.stages.begin(), base.stages.end());
    boundaries.assign(base.boundaries.begin(), base.boundaries.end());
    fields.assign(base.fields.begin(), base.fields.end());
    operations.assign(base.operations.begin(), base.operations.end());
    semantics = base.semantics;
    auto const logic_semantic_offset = base.boundaries[4].semantic_offset;

    stages.insert(stages.begin() + 4,
                  CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage));
    boundaries.insert(boundaries.begin() + 4,
                      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary));
    operations.insert(operations.begin() + 4,
                      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation));

    for (std::size_t index = 0; index < stages.size(); ++index) {
      stages[index].stage_id = static_cast<std::uint32_t>(index);
      stages[index].output_boundary_id = static_cast<std::uint32_t>(index);
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
    }
    auto append_stage_inputs = [&](std::size_t stage,
                                   std::initializer_list<std::uint32_t> inputs) {
      stages[stage].input_offset = stage_inputs.size();
      stages[stage].input_count = inputs.size();
      stage_inputs.insert(stage_inputs.end(), inputs.begin(), inputs.end());
    };
    append_stage_inputs(1, {0});
    append_stage_inputs(2, {0});
    if (inner_is_null) {
      append_stage_inputs(3, {0, 1});
    } else {
      append_stage_inputs(3, {0, 1, 2});
    }
    if (outer_equal) {
      append_stage_inputs(4, {0, 1, 3});
    } else {
      append_stage_inputs(4, {0, 3});
    }
    append_stage_inputs(5, {0, 4});
    append_stage_inputs(6, {5});

    for (std::size_t index = 0; index < boundaries.size(); ++index) {
      boundaries[index].boundary_id = static_cast<std::uint32_t>(index);
    }
    boundaries[4] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
    boundaries[4].boundary_id = 4;
    boundaries[4].field_offset = 2;
    boundaries[4].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
    boundaries[4].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    boundaries[4].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[4].domain_digest = digest(0x39);
    boundaries[4].semantic_offset = logic_semantic_offset;
    auto domain = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    domain.kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
    domain.tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    domain.arguments[0] = 10;
    boundaries[4].semantic_count = 1;

    operations[4] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
    operations[4].stage_id = 4;
    operations[4].operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    operations[4].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL;
    operations[4].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    operations[4].nullable = outer_nullable;
    operations[4].semantic_name = outer_equal
      ? bytes(base.equal_name.data(), base.equal_name.size())
      : outer_is_null
          ? bytes(base.is_null_name.data(), base.is_null_name.size())
          : bytes(not_name.data(), not_name.size());
    operations[4].semantic_detail = outer_is_null
      ? bytes(base.typed_value_detail.data(), base.typed_value_detail.size())
      : bytes(base.bool_detail.data(), base.bool_detail.size());
    operations[4].subject_id = 23;
    operations[4].input0 = outer_equal ? 2 : 1;
    operations[4].semantic_digest = digest(0x58);
    operations[5].stage_id = 5;
    operations[6].stage_id = 6;

    references = base.references;
    auto const outer_reference_offset = base.operations[4].reference_offset;
    auto outer_reference = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference);
    outer_reference.kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
    outer_reference.id = 22;
    references.insert(
      references.begin() + static_cast<std::ptrdiff_t>(outer_reference_offset),
      outer_reference);
    if (outer_equal) {
      outer_reference.id = 20;
      references.insert(
        references.begin() +
          static_cast<std::ptrdiff_t>(outer_reference_offset + 1),
        outer_reference);
    }
    operations[4].reference_offset = outer_reference_offset;
    operations[4].reference_count = outer_equal ? 2 : 1;
    operations[5].reference_offset =
      base.operations[4].reference_offset + operations[4].reference_count;
    operations[5].reference_count = 2;
    references[operations[5].reference_offset].id = 23;
    references[operations[5].reference_offset + 1].id = 23;
    operations[6].reference_offset = references.size();

    operations[4].semantic_offset = logic_semantic_offset + 1;
    auto capability = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    capability.kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
    capability.tag = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    capability.arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    capability.arguments[1] = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    capability.arguments[2] = CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN;
    capability.arguments[4] = outer_equal
      ? CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT : CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED;
    capability.arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
    capability.arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
      (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
      (std::uint64_t{CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
    capability.arguments[7] =
      (std::uint64_t{outer_equal ? 2u : 1u} << 32) | 1;
    auto value = [&](std::uint32_t kind, std::uint32_t ordinal,
                     std::uint32_t nullable) {
      auto record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
      record.kind = kind;
      record.tag = 2;
      record.arguments[0] = ordinal;
      record.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
      record.arguments[2] = nullable;
      record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      record.arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      record.text0 = fixture_type_digest_text(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, nullable);
      return record;
    };
    std::vector<cugeo_geometry_cudf_semantic_record> added_semantics{
      domain, capability,
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, inner_nullable)};
    if (outer_equal) {
      added_semantics.push_back(value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1, 1));
    }
    added_semantics.push_back(
      value(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, outer_nullable));
    semantics.insert(semantics.begin() +
                       static_cast<std::ptrdiff_t>(logic_semantic_offset),
                     added_semantics.begin(), added_semantics.end());
    operations[4].semantic_count = outer_equal ? 4 : 3;
    for (auto index : {std::size_t{5}, std::size_t{6}}) {
      operations[index].semantic_offset += added_semantics.size();
      boundaries[index].semantic_offset += added_semantics.size();
    }
    for (std::size_t index = 2; index < fields.size(); ++index) {
      fields[index].nullable = outer_nullable;
    }
    for (auto operation_index : {std::size_t{5}, std::size_t{6}}) {
      auto const begin = operations[operation_index].semantic_offset;
      auto const end = begin + operations[operation_index].semantic_count;
      for (auto index = begin; index < end; ++index) {
        if (semantics[index].kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT ||
            semantics[index].kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT) {
          semantics[index].arguments[2] = outer_nullable;
        }
      }
    }

    descriptor = base.descriptor;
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
    assign_single_operation_stages(stages, operations);
  }

  cugeo_geometry_cudf_digest256 const& backend() const noexcept { return base.backend; }
};

}
