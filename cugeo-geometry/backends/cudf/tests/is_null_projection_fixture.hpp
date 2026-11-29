// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "equality_projection_fixture.hpp"

#include <vector>

namespace cugeo::geometry::cudf::test {

// Read -> Field -> IsNull -> Project(IsNull, IsNull) -> Result.
struct IsNullProjectionProgramFixture final {
  EqualityProjectionProgramFixture base{
    CUGEO_GEOMETRY_CUDF_TYPE_INT64, 1, 1, EqualityOperandForm::field, false, false,
    UINT32_MAX, 0, false, false, false, BooleanBinaryCallForm::is_null};
  std::vector<cugeo_geometry_cudf_program_stage> stages;
  std::vector<std::uint32_t> stage_inputs;
  std::vector<cugeo_geometry_cudf_program_boundary> boundaries;
  std::vector<cugeo_geometry_cudf_program_field> fields;
  std::vector<cugeo_geometry_cudf_program_operation> operations;
  std::vector<cugeo_geometry_cudf_program_reference> references;
  std::vector<cugeo_geometry_cudf_semantic_record> semantics;
  cugeo_geometry_cudf_program_desc descriptor{};

  IsNullProjectionProgramFixture() {
    stages.assign(base.stages.begin(), base.stages.end());
    boundaries.assign(base.boundaries.begin(), base.boundaries.end());
    fields.assign(base.fields.begin(), base.fields.end());
    operations.assign(base.operations.begin(), base.operations.end());
    references = base.references;
    semantics = base.semantics;

    auto const removed_semantic_begin = boundaries[2].semantic_offset;
    auto const removed_semantic_end =
      operations[2].semantic_offset + operations[2].semantic_count;
    auto const removed_semantics = removed_semantic_end - removed_semantic_begin;
    semantics.erase(
      semantics.begin() + static_cast<std::ptrdiff_t>(removed_semantic_begin),
      semantics.begin() + static_cast<std::ptrdiff_t>(removed_semantic_end));
    stages.erase(stages.begin() + 2);
    boundaries.erase(boundaries.begin() + 2);
    operations.erase(operations.begin() + 2);
    stage_inputs = {0, 0, 1, 0, 2, 3};
    for (std::size_t index = 0; index < stages.size(); ++index) {
      stages[index].stage_id = static_cast<std::uint32_t>(index);
      stages[index].output_boundary_id = static_cast<std::uint32_t>(index);
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
      boundaries[index].boundary_id = static_cast<std::uint32_t>(index);
      operations[index].stage_id = static_cast<std::uint32_t>(index);
      if (boundaries[index].semantic_offset >= removed_semantic_end) {
        boundaries[index].semantic_offset -= removed_semantics;
      }
      if (operations[index].semantic_offset >= removed_semantic_end) {
        operations[index].semantic_offset -= removed_semantics;
      }
    }
    stages[1].input_offset = 0;
    stages[1].input_count = 1;
    stages[2].input_offset = 1;
    stages[2].input_count = 2;
    stages[3].input_offset = 3;
    stages[3].input_count = 2;
    stages[4].input_offset = 5;
    stages[4].input_count = 1;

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
  }
};

}
