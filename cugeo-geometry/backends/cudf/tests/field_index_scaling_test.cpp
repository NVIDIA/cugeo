// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <string.h>
#include "context_core.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <memory_resource>
#include <vector>

namespace {

struct WideFields {
  static constexpr char source[] = "wide";
  static constexpr char row_domain[] = "rows";
  static constexpr char field_name[] = "x";
  static constexpr char contract[] = "contract";
  static constexpr char seal[] = "seal";
  std::vector<cugeo_geometry_cudf_program_stage> stages;
  std::vector<std::uint32_t> stage_inputs;
  std::vector<cugeo_geometry_cudf_program_boundary> boundaries;
  std::vector<cugeo_geometry_cudf_program_field> fields;
  std::vector<cugeo_geometry_cudf_program_operation> operations;
  std::vector<cugeo_geometry_cudf_semantic_record> semantics;
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{cugeo::geometry::cudf::test::digest(0x22)};

  explicit WideFields(std::size_t count)
      : stages(count + 2), stage_inputs(count + 1), boundaries(count + 2),
        fields(count), operations(count + 2), semantics(11 + 6 * count) {
    assert(count > 0);
    for (auto& record : semantics) record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    for (std::size_t i = 0; i < stages.size(); ++i) {
      stages[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[i].stage_id = static_cast<std::uint32_t>(i);
      stages[i].output_boundary_id = static_cast<std::uint32_t>(i);
      stages[i].operation_offset = i;
      stages[i].operation_count = 1;
      boundaries[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[i].boundary_id = static_cast<std::uint32_t>(i);
      boundaries[i].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[i].domain_digest = cugeo::geometry::cudf::test::digest(0x31);
      operations[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[i].stage_id = static_cast<std::uint32_t>(i);
      operations[i].semantic_digest = cugeo::geometry::cudf::test::digest(0x41);
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
      fields[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
      fields[i].field_id = static_cast<std::uint32_t>(i + 1);
      fields[i].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      fields[i].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      fields[i].name = cugeo::geometry::cudf::test::bytes(field_name, sizeof(field_name) - 1);
      fields[i].type_digest =
          cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0);
    }
    auto domain = [&](std::size_t index) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
      semantics[index].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[index].arguments[0] = 10;
    };
    auto capability = [&](std::size_t index, std::uint32_t op, std::uint64_t ordering,
                          std::uint64_t row, std::uint64_t nulls,
                          std::uint32_t inputs, std::uint32_t outputs, bool caller = false) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      semantics[index].tag = op;
      semantics[index].arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[index].arguments[1] = ordering;
      semantics[index].arguments[2] = row;
      semantics[index].arguments[4] = nulls;
      semantics[index].arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
      semantics[index].arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
          (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
          (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                                : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16);
      semantics[index].arguments[7] = (std::uint64_t{inputs} << 32) | outputs;
    };
    auto value = [&](std::size_t index, std::uint32_t kind, std::uint64_t ordinal) {
      semantics[index].kind = kind;
      semantics[index].tag = 2;
      semantics[index].arguments[0] = ordinal;
      semantics[index].arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      semantics[index].arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      semantics[index].arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      semantics[index].text0 =
          cugeo::geometry::cudf::test::fixture_type_digest_text(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0);
    };

    boundaries[0].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[0].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[0].domain0 = 10;
    boundaries[0].field_count = count;
    boundaries[0].semantic_count = 2;
    domain(0);
    semantics[1].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    semantics[1].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
    semantics[1].arguments[0] = 10;
    semantics[1].text0 = cugeo::geometry::cudf::test::bytes(source, sizeof(source) - 1);
    semantics[1].text1 = cugeo::geometry::cudf::test::bytes(row_domain, sizeof(row_domain) - 1);
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[0].semantic_name = cugeo::geometry::cudf::test::bytes(source, sizeof(source) - 1);
    operations[0].subject_id = 10;
    operations[0].semantic_offset = 2;
    operations[0].semantic_count = 2 + 2 * count;
    capability(2, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE,
               CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 0, static_cast<std::uint32_t>(count));
    for (std::size_t i = 0; i < count; ++i) {
      value(3 + i, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, i);
    }
    cugeo::geometry::cudf::test::set_read_binding(
        semantics.data() + 3 + count, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        cugeo::geometry::cudf::test::bytes(source, sizeof(source) - 1),
        cugeo::geometry::cudf::test::bytes(row_domain, sizeof(row_domain) - 1), fields);

    std::size_t semantic_cursor = 4 + 2 * count;
    for (std::size_t i = 0; i < count; ++i) {
      auto stage = i + 1;
      stages[stage].input_offset = i;
      stages[stage].input_count = 1;
      stage_inputs[i] = 0;
      boundaries[stage].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
      boundaries[stage].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
      boundaries[stage].field_offset = count;
      boundaries[stage].semantic_offset = semantic_cursor;
      boundaries[stage].semantic_count = 1;
      domain(semantic_cursor);
      operations[stage].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
      operations[stage].subject_id = 1000 + i;
      operations[stage].input0 = i + 1;
      operations[stage].semantic_offset = semantic_cursor + 1;
      operations[stage].semantic_count = 3;
      capability(semantic_cursor + 1, CUGEO_GEOMETRY_CUDF_OP_FIELD, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
                 CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 1, 1);
      value(semantic_cursor + 2, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0);
      value(semantic_cursor + 3, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
      semantic_cursor += 4;
    }

    auto result_stage = count + 1;
    stages[result_stage].input_offset = count;
    stages[result_stage].input_count = 1;
    stage_inputs[count] = static_cast<std::uint32_t>(count);
    boundaries[result_stage].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
    boundaries[result_stage].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[result_stage].field_offset = count;
    boundaries[result_stage].semantic_offset = semantic_cursor;
    boundaries[result_stage].semantic_count = 1;
    domain(semantic_cursor);
    operations[result_stage].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[result_stage].input0 = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
    operations[result_stage].subject_id = 999 + count;
    operations[result_stage].semantic_offset = semantic_cursor + 1;
    operations[result_stage].semantic_count = 6;
    capability(semantic_cursor + 1, CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 1, 1, true);
    value(semantic_cursor + 2, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0);
    value(semantic_cursor + 3, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
    semantics[semantic_cursor + 4].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    semantics[semantic_cursor + 4].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    semantics[semantic_cursor + 4].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR;
    semantics[semantic_cursor + 4].text0 = cugeo::geometry::cudf::test::bytes(contract, sizeof(contract) - 1);
    semantics[semantic_cursor + 4].text1 = cugeo::geometry::cudf::test::bytes(seal, sizeof(seal) - 1);
    domain(semantic_cursor + 5);
    semantics[semantic_cursor + 6].kind = CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION;
    semantics[semantic_cursor + 6].tag = CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE;

    descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_desc);
    memcpy(descriptor.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);

    descriptor.stage_count = stages.size(); descriptor.stages = stages.data();
    descriptor.stage_input_count = stage_inputs.size(); descriptor.stage_inputs = stage_inputs.data();
    descriptor.boundary_count = boundaries.size(); descriptor.boundaries = boundaries.data();
    descriptor.field_count = fields.size(); descriptor.fields = fields.data();
    descriptor.operation_count = operations.size(); descriptor.operations = operations.data();
    descriptor.semantic_count = semantics.size(); descriptor.semantics = semantics.data();
    descriptor.canonical_plan_digest = cugeo::geometry::cudf::test::digest(0x71);
    descriptor.declaration_digest = cugeo::geometry::cudf::test::digest(0x72);
    descriptor.physical_program_seal = cugeo::geometry::cudf::test::digest(0x74);
    descriptor.result_contract_digest = cugeo::geometry::cudf::test::digest(0x75);
    descriptor.required_backend_digest = backend;
    cugeo::geometry::cudf::test::assign_single_operation_stages(stages, operations);
  }
};

}

int main() {
  constexpr std::size_t field_count = 20000;
  WideFields fixture(field_count);
  auto start = std::chrono::steady_clock::now();
  auto* context = cugeo::geometry::cudf::detail::create_test_context(
      fixture.backend, std::pmr::get_default_resource());
  (void)cugeo::geometry::cudf::detail::validate_program(
      *context, fixture.descriptor, std::pmr::get_default_resource());
  context->release();
  auto elapsed = std::chrono::steady_clock::now() - start;
  assert(elapsed < std::chrono::seconds(10));
}
