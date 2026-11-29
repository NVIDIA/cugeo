// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "equality_projection_fixture.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"

#include <cassert>
#include <cstring>
#include <limits>

namespace {

bool equal(cugeo_geometry_cudf_digest256 const& left, cugeo_geometry_cudf_digest256 const& right) {
  return std::memcmp(left.bytes, right.bytes, sizeof(left.bytes)) == 0;
}

}

int main() {
  using cugeo::geometry::cudf::detail::normalized_program_digest;
  cugeo::geometry::cudf::test::UnitProgramFixture fixture;
  auto original = normalized_program_digest(fixture.descriptor);
  fixture.descriptor.contract_digest[0] ^= 1;
  assert(!equal(original, normalized_program_digest(fixture.descriptor)));
  fixture.descriptor.contract_digest[0] ^= 1;

  fixture.descriptor.canonical_plan_digest.bytes[0] ^= 1;
  fixture.descriptor.declaration_digest.bytes[0] ^= 1;
  fixture.operations[0].semantic_digest.bytes[0] ^= 1;
  fixture.boundaries[0].domain_digest.bytes[0] ^= 1;
  assert(equal(original, normalized_program_digest(fixture.descriptor)));

  fixture.stages[1].input_offset = 99;
  fixture.stages[1].operation_offset = 99;
  fixture.boundaries[1].field_offset = 99;
  fixture.boundaries[1].semantic_offset = 99;
  fixture.operations[1].reference_offset = 99;
  fixture.operations[1].semantic_offset = 99;
  assert(equal(original, normalized_program_digest(fixture.descriptor)));

  fixture.stages[1].input_offset = 0;
  fixture.stages[1].operation_offset = 1;
  fixture.boundaries[1].field_offset = 0;
  fixture.boundaries[1].semantic_offset = 3;
  fixture.operations[1].reference_offset = 0;
  fixture.operations[1].semantic_offset = 5;
  fixture.operations[1].subject_id ^= 1;
  assert(!equal(original, normalized_program_digest(fixture.descriptor)));
  fixture.operations[1].subject_id ^= 1;
  fixture.semantics[6].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR;
  assert(!equal(original, normalized_program_digest(fixture.descriptor)));

  {
    // The digest binds each stage's implementation and output kind.
    cugeo::geometry::cudf::test::UnitProgramFixture stage;
    auto const stage_original = normalized_program_digest(stage.descriptor);
    stage.stages[0].implementation = CUGEO_GEOMETRY_CUDF_IMPL_FILTER;
    assert(!equal(stage_original, normalized_program_digest(stage.descriptor)));
    stage.stages[0].implementation = CUGEO_GEOMETRY_CUDF_IMPL_PROJECT;
    stage.stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS;
    assert(!equal(stage_original, normalized_program_digest(stage.descriptor)));
    stage.stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS;
    assert(equal(stage_original, normalized_program_digest(stage.descriptor)));
  }

  cugeo::geometry::cudf::test::ExpressionProgramFixture rich;
  auto rich_original = normalized_program_digest(rich.descriptor);
  rich.boundaries[0].field_offset = std::numeric_limits<std::uint64_t>::max();
  for (std::size_t i = 1; i < rich.boundaries.size(); ++i) {
    rich.boundaries[i].field_offset = 0xdeadbeef00000000ull + i;
  }
  // Transport offsets are excluded and hostile values cannot select memory.
  assert(equal(rich_original, normalized_program_digest(rich.descriptor)));
  rich.fields[0].field_id ^= 1;
  assert(!equal(rich_original, normalized_program_digest(rich.descriptor)));
  rich.fields[0].field_id ^= 1;
  rich.fields[0].decimal_precision = 15;
  assert(!equal(rich_original, normalized_program_digest(rich.descriptor)));
  rich.fields[0].decimal_precision = 0;
  rich.fields[0].decimal_scale = 5;
  assert(!equal(rich_original, normalized_program_digest(rich.descriptor)));
  rich.fields[0].decimal_scale = 0;
  rich.fields[0].time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  assert(!equal(rich_original, normalized_program_digest(rich.descriptor)));
  rich.fields[0].time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE;
  rich.fields[0].timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
  assert(!equal(rich_original, normalized_program_digest(rich.descriptor)));
  rich.fields[0].timestamp_adjusted_to_utc =
      CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
  rich.fields[0].type_digest.bytes[0] ^= 1;
  assert(!equal(rich_original, normalized_program_digest(rich.descriptor)));
  rich.fields[0].type_digest.bytes[0] ^= 1;
  // Ordinary scalar fields carry no SRID meaning.
  rich.fields[0].srid = 4326;
  assert(equal(rich_original, normalized_program_digest(rich.descriptor)));
  rich.fields[0].srid = 0;
  rich.fields[0].srid_source = CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS;
  assert(equal(rich_original, normalized_program_digest(rich.descriptor)));
  rich.fields[0].srid_source = CUGEO_GEOMETRY_CUDF_SRID_DECLARED;
  auto const original_layout = rich.fields[0].layout;
  for (auto const layout : {CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
                            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
                            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB}) {
    rich.fields[0].layout = layout;
    auto const without = normalized_program_digest(rich.descriptor);
    rich.fields[0].srid = 4326;
    auto const with = normalized_program_digest(rich.descriptor);
    rich.fields[0].srid = 3857;
    assert(!equal(without, with) && !equal(with, normalized_program_digest(rich.descriptor)));
    rich.fields[0].srid = 0;
    rich.fields[0].srid_source = CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS;
    assert(equal(without, normalized_program_digest(rich.descriptor)) ==
           (layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR));
    rich.fields[0].srid_source = CUGEO_GEOMETRY_CUDF_SRID_DECLARED;
  }
  rich.fields[0].layout = original_layout;
  assert(equal(rich_original, normalized_program_digest(rich.descriptor)));

  auto& exact_operation = rich.operations[2];
  auto const exact_original = normalized_program_digest(rich.descriptor);
  exact_operation.decimal_precision = 15;
  assert(!equal(exact_original, normalized_program_digest(rich.descriptor)));
  exact_operation.decimal_precision = 0;
  exact_operation.decimal_scale = 5;
  assert(!equal(exact_original, normalized_program_digest(rich.descriptor)));
  exact_operation.decimal_scale = 0;
  exact_operation.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
  assert(!equal(exact_original, normalized_program_digest(rich.descriptor)));
  exact_operation.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE;
  exact_operation.timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
  assert(!equal(exact_original, normalized_program_digest(rich.descriptor)));
  exact_operation.timestamp_adjusted_to_utc =
      CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
  exact_operation.type_digest.bytes[0] ^= 1;
  assert(!equal(exact_original, normalized_program_digest(rich.descriptor)));

  cugeo::geometry::cudf::test::EqualityProjectionProgramFixture first_literal{
    CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0, 0,
    cugeo::geometry::cudf::test::EqualityOperandForm::literal};
  cugeo::geometry::cudf::test::EqualityProjectionProgramFixture second_literal{
    CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0, 0,
    cugeo::geometry::cudf::test::EqualityOperandForm::literal};
  second_literal.operations[2].value_bits = 42;
  assert(!equal(normalized_program_digest(first_literal.descriptor),
                normalized_program_digest(second_literal.descriptor)));
}
