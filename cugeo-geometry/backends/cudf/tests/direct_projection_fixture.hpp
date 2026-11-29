// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <string.h>
#pragma once

#include "program_fixtures.hpp"

namespace cugeo::geometry::cudf::test {

// Minimal dispatch-shaped Read -> Result relation. It is intentionally free of
// CUDA objects so execution admission and later dispatch planning can be tested
// through CPU-only native seams.
struct DirectProjectionProgramFixture {
  std::array<char, 5> source{{'i','n','p','u','t'}};
  std::array<char, 4> row_domain{{'r','o','w','s'}};
  std::array<char, 5> field_name{{'v','a','l','u','e'}};
  std::array<char, 8> contract{{'c','o','n','t','r','a','c','t'}};
  std::array<char, 4> seal{{'s','e','a','l'}};
  std::array<cugeo_geometry_cudf_program_stage, 2> stages{};
  std::array<std::uint32_t, 1> stage_inputs{{0}};
  std::array<cugeo_geometry_cudf_program_boundary, 2> boundaries{};
  std::array<cugeo_geometry_cudf_program_field, 2> fields{};
  std::array<cugeo_geometry_cudf_program_operation, 2> operations{};
  std::array<cugeo_geometry_cudf_semantic_record, 12> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{digest(0x22)};

  DirectProjectionProgramFixture() {
    for (std::size_t index = 0; index < stages.size(); ++index) {
      stages[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[index].stage_id = static_cast<std::uint32_t>(index);
      stages[index].output_boundary_id = static_cast<std::uint32_t>(index);
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
    }
    stages[1].input_count = 1;

    for (std::size_t index = 0; index < boundaries.size(); ++index) {
      boundaries[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[index].boundary_id = static_cast<std::uint32_t>(index);
      boundaries[index].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
      boundaries[index].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[index].domain0 = 10;
      boundaries[index].field_offset = index;
      boundaries[index].field_count = 1;
      boundaries[index].domain_digest = digest(
          static_cast<std::uint8_t>(0x31 + index));
      boundaries[index].semantic_offset = index == 0 ? 0 : 6;
      boundaries[index].semantic_count = 2;
    }
    boundaries[0].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[1].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;

    for (auto& field : fields) {
      field = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
      field.field_id = 100;
      field.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      field.nullable = 1;
      field.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      field.name = bytes(field_name.data(), field_name.size());
      field.type_digest = fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    }

    operations[0] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[0].semantic_name = bytes(source.data(), source.size());
    operations[0].subject_id = 10;
    operations[0].semantic_offset = 2;
    operations[0].semantic_count = 4;
    operations[0].semantic_digest = digest(0x50);
    operations[1] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
    operations[1].stage_id = 1;
    operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[1].input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION;
    operations[1].subject_id = 10;
    operations[1].semantic_offset = 8;
    operations[1].semantic_count = 4;
    operations[1].semantic_digest = digest(0x51);

    for (auto& record : semantics) {
      record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    }
    auto domain = [&](std::size_t index) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
      semantics[index].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[index].arguments[0] = 10;
    };
    auto capability = [&](std::size_t index, std::uint32_t operation,
                          std::uint32_t ordering, std::uint32_t row,
                          bool caller) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      semantics[index].tag = operation;
      semantics[index].arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[index].arguments[1] = ordering;
      semantics[index].arguments[2] = row;
      semantics[index].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
      semantics[index].arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
      semantics[index].arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
          (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
          (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                                : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
      semantics[index].arguments[7] = caller ?
          (std::uint64_t{1} << 32) | 1 : 1;
    };
    auto value = [&](std::size_t index, std::uint32_t kind) {
      semantics[index].kind = kind;
      semantics[index].tag = 2;
      semantics[index].arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      semantics[index].arguments[2] = 1;
      semantics[index].arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      semantics[index].arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      semantics[index].text0 = fixture_type_digest_text(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    };
    domain(0);
    semantics[1].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    semantics[1].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
    semantics[1].arguments[0] = 10;
    semantics[1].text0 = bytes(source.data(), source.size());
    semantics[1].text1 = bytes(row_domain.data(), row_domain.size());
    capability(2, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE, false);
    value(3, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT);
    set_read_binding(semantics.data() + 4, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
                     bytes(source.data(), source.size()),
                     bytes(row_domain.data(), row_domain.size()),
                     std::span<cugeo_geometry_cudf_program_field const>{fields.data(), 1});
    domain(6);
    semantics[7] = semantics[1];
    capability(8, CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT, true);
    value(9, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT);
    value(10, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT);
    semantics[11].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    semantics[11].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    semantics[11].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    semantics[11].text0 = bytes(contract.data(), contract.size());
    semantics[11].text1 = bytes(seal.data(), seal.size());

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
